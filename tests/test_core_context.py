"""
Tier 2: the recipe -> namespace -> compile machinery, every layer on every
backend present.

Checks parametrized over taichi/quadrants/cupy:

  test_kernel_param_modes  one Kernel reading a const, a scalar and a field
                           parameter plus two data arguments; the same recipe
                           compiled again against a new scalar gives a new
                           result.
  test_helper_part         a Kernel with a Helper part, called as ctx.h(...),
                           the helper's parameter read from the namespace.
  test_sequence            a Sequence chaining two kernels over one buffer,
                           compiled to one callable; run(n, unroll).
  test_sequence_host_loop  a Sequence loop whose predicate reads a scalar
                           Parameter with .read() on the host.
  test_contracts           an unresolvable ctx chain, an unresolved name, a
                           wrong value kind, a write to a const, set() on a
                           const Parameter.
  test_const_literals_keep_their_dtype
                           f64 consts 0.1, inf, nan and a u32 const above
                           2**31 reach the device exactly.
  test_group_names_resolve_in_their_group_and_trace
                           a Group-declared name missing from its namespace
                           group raises; trace / resolved() / requirements
                           report renames, groups, aliases, lower-case and
                           .handle.
  test_closed_kernel_refuses_launch
                           launching a closed kernel raises.
  test_loop_check_every    `until` read after every `check_every`
                           iterations, eager and through captured graphs.
  test_segments_between_host_steps_match_eager
                           launches between host steps, eager and as
                           captured segment graphs, give the same counts.
  test_lower_case_fallback_is_ambiguous_when_both_exist
                           a name whose spelling and lower case are both
                           values raises.

cupy only:

  test_cupy_helper_text_is_one_device_function
                           a Helper text that is not one __device__
                           function (plus __constant__ declarations) raises.
  test_cupy_background_build
                           wait=False returns before the module is built;
                           the first launch waits; a build failure is a
                           CompileError naming the kernel, at wait(), at
                           launch, or at compile with wait=True.

Author: B.G (11/2026)
"""

import importlib
import sys

import numpy as np
import pytest

from pyfastflow.core import Backend, new_uid
from pyfastflow.core.model import (CompileError, Group, Helper, Kernel, Namespace, RecipeError, Requirement,
                                   Resolution, Sequence, compile_sequence, requirements)

_BACKENDS = ("taichi", "quadrants", "cupy")


def _available(name: str) -> bool:
    try:
        mod = importlib.import_module(name)
    except Exception:
        return False
    if name == "cupy":
        try:
            return mod.cuda.runtime.getDeviceCount() > 0
        except Exception:
            return False
    return True


@pytest.fixture(params=_BACKENDS)
def backend(request):
    name = request.param
    if not _available(name):
        pytest.skip(f"{name} not available")
    if name == "taichi":
        import taichi as ti

        ti.init(arch=ti.gpu)
    elif name == "quadrants":
        import quadrants as qd

        # qd.init fails with a device-side assert ("Out of CUDA pre-allocated
        # memory") while any cupy allocation is live in the shared context
        cp = sys.modules.get("cupy")
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
        qd.init(arch=qd.gpu)
    return name


def _env(name):
    bk = Backend.from_name(name)
    if name == "taichi":
        from pyfastflow.core.pool.taichi_pool import TaichiPool as P

        T = bk.module.template()
    elif name == "quadrants":
        from pyfastflow.core.pool.quadrants_pool import QuadrantsPool as P

        T = bk.module.Tensor
    else:
        from pyfastflow.core.pool.cupy_pool import CupyPool as P

        T = None
    return bk, P(), bk.ParameterCls, bk.dtypes, T


def _closure(name):
    return name in ("taichi", "quadrants")


# ---------------------------------------------------------------------------


def test_kernel_param_modes(backend):
    bk, pool, Param, dt, T = _env(backend)
    f32 = dt["f32"]
    n = 1024

    if _closure(backend):
        def tmpl(ctx, arr: T, out: T):
            for i in arr:
                out[i] = arr[i] * ctx.K.get(0) + ctx.S.get(0) + ctx.F.get(i)
        template = tmpl
    else:
        t = f"pf{new_uid()}"
        template = f"""
extern "C" __global__ void {t}_k(const float* arr, float* out) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    out[i] = arr[i] * $ctx.K.get(0)$ + $ctx.S.get(0)$ + $ctx.F.get(i)$;
}}
"""

    kernel = Kernel(template, domain="arr")
    assert kernel.params == {"K", "S", "F"} and kernel.data == ("arr", "out")

    arr_np = np.arange(n, dtype=np.float32)
    fld_np = np.arange(n, dtype=np.float32) * 0.5
    arr = pool.get_data(f32, (n,))
    out = pool.get_data(f32, (n,))
    arr.from_numpy(arr_np)

    kp = Param("K", dtype="f32", mode="const", value=2.0, pool=pool)
    sp = Param("S", dtype="f32", mode="scalar", value=10.0, pool=pool)
    fp = Param("F", dtype="f32", mode="field", value=fld_np, pool=pool, shape=(n,))

    run = compile_sequence(kernel, bk, Namespace({"K": kp, "S": sp, "F": fp, "arr": arr, "out": out}))
    run()
    assert np.allclose(out.to_numpy(), arr_np * 2.0 + 10.0 + fld_np, rtol=1e-5)

    # a scalar is read at run time: set() needs no recompile
    sp.set(20.0)
    run()
    assert np.allclose(out.to_numpy(), arr_np * 2.0 + 20.0 + fld_np, rtol=1e-5)

    # the recipe is not consumed: compile it again against another scalar
    sp2 = Param("S", dtype="f32", mode="scalar", value=100.0, pool=pool)
    run2 = compile_sequence(kernel, bk, Namespace({"K": kp, "S": sp2, "F": fp, "arr": arr, "out": out}))
    run2()
    assert np.allclose(out.to_numpy(), arr_np * 2.0 + 100.0 + fld_np, rtol=1e-5)

    run.close()
    run2.close()
    pool.clear_all(force=True)


def test_helper_part(backend):
    bk, pool, Param, dt, T = _env(backend)
    f32 = dt["f32"]
    n = 1024

    if _closure(backend):
        def bump_tmpl(ctx, x):
            return x + ctx.B.get(0)

        def k_tmpl(ctx, arr: T, out: T):
            for i in arr:
                out[i] = ctx.h(arr[i])
        helper = Helper(bump_tmpl)
        ktemplate = k_tmpl
    else:
        t = f"pf{new_uid()}"
        helper = Helper(f"__device__ float {t}_bump(float x) {{ return x + $ctx.B.get(0)$; }}")
        ktemplate = f"""
extern "C" __global__ void {t}_k(const float* arr, float* out) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    out[i] = $ctx.h(arr[i])$;
}}
"""

    kernel = Kernel(ktemplate, domain="arr", h=helper)
    assert helper.params == {"B"} and kernel.params == frozenset()

    arr_np = np.arange(n, dtype=np.float32)
    arr = pool.get_data(f32, (n,))
    out = pool.get_data(f32, (n,))
    arr.from_numpy(arr_np)

    bp = Param("B", dtype="f32", mode="scalar", value=7.0, pool=pool)
    run = compile_sequence(kernel, bk, Namespace({"B": bp, "arr": arr, "out": out}))
    run()
    assert np.allclose(out.to_numpy(), arr_np + 7.0, rtol=1e-5)
    run.close()
    pool.clear_all(force=True)


def test_sequence(backend):
    bk, pool, Param, dt, T = _env(backend)
    i32 = dt["i32"]
    n = 1024

    if _closure(backend):
        def add1_tmpl(ctx, buf: T):
            for i in buf:
                buf[i] += 1

        def mul3_tmpl(ctx, buf: T):
            for i in buf:
                buf[i] *= 3
        add1, mul3 = add1_tmpl, mul3_tmpl
    else:
        t = f"pf{new_uid()}"
        add1 = f"""
extern "C" __global__ void {t}_add1(int* buf) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    buf[i] += 1;
}}
"""
        mul3 = f"""
extern "C" __global__ void {t}_mul3(int* buf) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    buf[i] *= 3;
}}
"""

    seq = Sequence().add("add1", Kernel(add1, domain="buf")).add("mul3", Kernel(mul3, domain="buf"))

    buf = pool.get_data(i32, (n,))
    buf.from_numpy(np.full(n, 5, dtype=np.int32))

    run = compile_sequence(seq, bk, Namespace({"buf": buf}))
    assert run.device_only
    run()
    assert np.array_equal(buf.to_numpy(), np.full(n, (5 + 1) * 3, dtype=np.int32))
    # run(n, unroll): captured graphs of 2 and 1 runs on cupy, a loop on the
    # closure backends
    buf.from_numpy(np.full(n, 5, dtype=np.int32))
    run.run(3, unroll=2)
    assert np.array_equal(buf.to_numpy(), np.full(n, 174, dtype=np.int32))  # 5 -> 18 -> 57 -> 174
    run.close()
    pool.clear_all(force=True)


def test_sequence_host_loop(backend):
    bk, pool, Param, dt, T = _env(backend)

    if _closure(backend):
        def bump_tmpl(ctx):
            ctx.CNT.set_node(0, ctx.CNT.get(0) + 1)
        bump = bump_tmpl
    else:
        t = f"pf{new_uid()}"
        bump = f"""
extern "C" __global__ void {t}_bump() {{
    int cur = $ctx.CNT.get(0)$;
    $ctx.CNT.set_node(0, cur + 1)$;
}}
"""

    body = Sequence().add("bump", Kernel(bump, domain=1, block=1))
    seq = Sequence().loop("count", body, 10, until=lambda ns: int(ns.CNT.read()) >= 3)

    cnt = Param("CNT", dtype="i32", mode="scalar", value=0, pool=pool)
    compiled = compile_sequence(seq, bk, Namespace({"CNT": cnt}))
    assert not compiled.device_only
    compiled()

    assert int(cnt.read()) == 3
    assert compiled.last_trip_counts == {"count": (3,)}
    compiled.close()
    pool.clear_all(force=True)


def test_contracts(backend):
    bk, pool, Param, dt, T = _env(backend)
    f32 = dt["f32"]
    n = 256

    # a root used as a bare call, not a part: no recipe
    if _closure(backend):
        def bad_tmpl(ctx, arr: T):
            for i in arr:
                arr[i] = ctx.foo(i)
        bad = bad_tmpl

        def ok_tmpl(ctx, arr: T):
            for i in arr:
                arr[i] = ctx.Z.get(0)
        ok = ok_tmpl

        def write_tmpl(ctx, arr: T):
            for i in arr:
                ctx.Z.set_node(0, arr[i])
        write = write_tmpl
    else:
        t = f"pf{new_uid()}"
        bad = f'extern "C" __global__ void {t}_bad(float* arr) {{ arr[0] = $ctx.foo(0)$; }}'
        ok = f'extern "C" __global__ void {t}_ok(float* arr) {{ arr[0] = $ctx.Z.get(0)$; }}'
        write = f'extern "C" __global__ void {t}_w(float* arr) {{ $ctx.Z.set_node(0, arr[0])$; }}'

    with pytest.raises(RecipeError):
        Kernel(bad, domain="arr")

    kernel = Kernel(ok, domain="arr")
    arr = pool.get_data(f32, (n,))
    # Z resolves to no value
    with pytest.raises(CompileError, match="resolves to no value"):
        compile_sequence(kernel, bk, Namespace({"arr": arr}))
    # a parameter name resolving to a handle, a data name to a Parameter
    zp = Param("Z", dtype="f32", mode="const", value=1.0, pool=pool)
    with pytest.raises(CompileError, match="not a Parameter"):
        compile_sequence(kernel, bk, Namespace({"arr": arr, "Z": arr}))
    with pytest.raises(CompileError, match="not a DataHandle"):
        compile_sequence(kernel, bk, Namespace({"arr": zp, "Z": zp}))
    # a write to a const parameter
    with pytest.raises(CompileError, match="const"):
        compile_sequence(Kernel(write, domain="arr"), bk, Namespace({"arr": arr, "Z": zp}))

    # set() on a const Parameter
    with pytest.raises(Exception):
        zp.set(2.0)

    pool.clear_all(force=True)


def test_const_literals_keep_their_dtype(backend):
    """f64 consts are exact (0.1, inf, nan), u32 keeps values above 2**31."""
    bk, pool, Param, dt, T = _env(backend)

    if _closure(backend):
        def tmpl(ctx, outf: T, outu: T):
            for i in outu:
                outf[0] = ctx.D.get(0)
                outf[1] = ctx.I.get(0)
                outf[2] = ctx.N.get(0)
                outu[i] = ctx.U.get(0)
        template = tmpl
    else:
        t = f"pf{new_uid()}"
        template = f"""
extern "C" __global__ void {t}_c(double* outf, unsigned int* outu) {{
    outf[0] = $ctx.D.get(0)$; outf[1] = $ctx.I.get(0)$; outf[2] = $ctx.N.get(0)$;
    outu[0] = $ctx.U.get(0)$;
}}
"""
    params = {"D": Param("D", dtype="f64", mode="const", value=0.1, pool=pool),
              "I": Param("I", dtype="f64", mode="const", value=float("inf"), pool=pool),
              "N": Param("N", dtype="f64", mode="const", value=float("nan"), pool=pool),
              "U": Param("U", dtype="u32", mode="const", value=4000000001, pool=pool)}
    assert params["D"].read() == 0.1 and params["U"].read() == 4000000001
    outf = pool.get_data(dt["f64"], (3,))
    outu = pool.get_data(dt["u32"], (1,))
    run = compile_sequence(Kernel(template, domain=1, block=1), bk, Namespace({**params, "outf": outf, "outu": outu}))
    run()
    f = outf.to_numpy()
    assert f[0] == 0.1 and f[1] == np.inf and np.isnan(f[2])
    assert int(outu.to_numpy()[0]) == 4000000001
    run.close()
    pool.clear_all(force=True)


def test_group_names_resolve_in_their_group_and_trace(backend):
    """A name a Group declares must be in its namespace group; ``trace`` and
    ``resolved()`` tell which rules a name went through."""
    bk, pool, Param, dt, T = _env(backend)

    if _closure(backend):
        def tmpl(ctx, arr: T):
            for i in arr:
                arr[i] = ctx.grid.DX.get(0)
        template = tmpl
    else:
        t = f"pf{new_uid()}"
        template = f'extern "C" __global__ void {t}_g(float* arr) {{ arr[0] = $ctx.grid.DX.get(0)$; }}'
    kernel = Kernel(template, domain=1, block=1, grid=Group(params=("DX",)))
    arr = pool.get_data(dt["f32"], (1,))
    flat = Param("dx", dtype="f32", mode="const", value=99.0, pool=pool)
    with pytest.raises(CompileError, match="is not in the namespace group 'grid'"):
        compile_sequence(kernel, bk, Namespace({"dx": flat, "arr": arr}, groups={"grid": {}}))

    dx = Param("GDX", dtype="f32", mode="const", value=1.5, pool=pool)
    run = compile_sequence(Sequence().add("g", kernel, arr="buf"), bk,
                           Namespace({"buf": arr}, groups={"grid": {"DX": dx}}))
    run()
    assert arr.to_numpy()[0] == 1.5
    res = run.resolved()["g"]
    assert res["grid.DX"] == Resolution("grid.DX", ("group grid",), "const f32")
    assert res["arr"].key == "buf" and res["arr"].rules == ("rename arr -> buf",)
    assert requirements(Sequence().add("g", kernel, arr="buf")) == {
        "buf": Requirement("data", None, None), "grid.DX": Requirement("param", None, "grid")}

    scalar = Param("s", dtype="f32", mode="scalar", value=2.0, pool=pool)
    ns = Namespace({"zeta": arr, "s": scalar, "data": arr}, alias={"Z": "zeta"})
    assert ns.view({"A": "Z"}).trace("A") == ("zeta", arr, ("rename A -> Z", "alias Z -> zeta"))
    assert ns.trace("S")[2] == ("lower-case S -> s",)
    key, handle, rules = ns.trace("s.handle")
    assert key == "s.handle" and handle is scalar.handle() and rules == ("handle",)
    assert ns["data"] is arr
    run.close()
    pool.clear_all(force=True)


def test_closed_kernel_refuses_launch(backend):
    bk, pool, Param, dt, T = _env(backend)

    if _closure(backend):
        def tmpl(ctx, arr: T):
            for i in arr:
                arr[i] = 1.0
        template = tmpl
    else:
        t = f"pf{new_uid()}"
        template = f'extern "C" __global__ void {t}_one(float* arr) {{ arr[0] = 1.0f; }}'
    arr = pool.get_data(dt["f32"], (1,))
    run = compile_sequence(Kernel(template, domain=1, block=1), bk, Namespace({"arr": arr}))
    kernel = run.kernels[0]
    run.close()
    with pytest.raises(CompileError, match="after close"):
        kernel()
    pool.clear_all(force=True)


def _bump(backend, name="CNT"):
    """A one-thread kernel adding 1 to the scalar ``name``."""
    if _closure(backend):
        def bump_tmpl(ctx):
            ctx.CNT.set_node(0, ctx.CNT.get(0) + 1)
        return Kernel(bump_tmpl, domain=1, block=1)
    t = f"pf{new_uid()}"
    return Kernel(f"""
extern "C" __global__ void {t}_bump() {{
    int cur = $ctx.CNT.get(0)$;
    $ctx.CNT.set_node(0, cur + 1)$;
}}
""", domain=1, block=1)


@pytest.mark.parametrize("graphs", [False, True])
def test_loop_check_every(backend, graphs):
    bk, pool, Param, dt, T = _env(backend)
    cnt = Param("CNT", dtype="i32", mode="scalar", value=0, pool=pool)
    body = Sequence().add("bump", _bump(backend))
    seq = (Sequence()
           .loop("early", body, 10, until=lambda ns: int(ns.CNT.read()) >= 3, check_every=4)
           .loop("full", body, 10, until=lambda ns: False, check_every=4))
    compiled = compile_sequence(seq, bk, Namespace({"CNT": cnt}))
    if graphs:
        compiled.run(1, unroll=4)  # each block of iterations one captured graph on cupy
    else:
        compiled()
    # 'early' runs 4 iterations before its first check, 'full' blocks of 4, 4 and 2
    assert compiled.last_trip_counts == {"early": (4,), "full": (10,)}
    assert int(cnt.read()) == 14
    with pytest.raises(Exception, match="check_every"):
        Sequence().loop("bad", body, 10, check_every=0)
    compiled.close()
    pool.clear_all(force=True)


def test_segments_between_host_steps_match_eager(backend):
    bk, pool, Param, dt, T = _env(backend)
    cnt = Param("CNT", dtype="i32", mode="scalar", value=0, pool=pool)
    seen = []
    k = _bump(backend)
    seq = (Sequence().add("a", k).add("b", k).add("c", k)
           .host("read", lambda ns: seen.append(int(ns.CNT.read())))
           .add("d", k).add("e", k))
    compiled = compile_sequence(seq, bk, Namespace({"CNT": cnt}))
    assert not compiled.device_only
    compiled()                     # eager
    compiled.run(2, unroll=4)      # segments as captured graphs on cupy
    assert seen == [3, 8, 13] and int(cnt.read()) == 15
    compiled.close()
    pool.clear_all(force=True)


def test_lower_case_fallback_is_ambiguous_when_both_exist(backend):
    bk, pool, Param, dt, T = _env(backend)
    upper = Param("K", dtype="i32", mode="scalar", value=1, pool=pool)
    lower = Param("k", dtype="i32", mode="scalar", value=2, pool=pool)
    ns = Namespace({"K": upper, "k": lower})
    with pytest.raises(CompileError, match="ambiguous"):
        ns.param("K")
    assert Namespace({"k": lower}).param("K") is lower
    pool.clear_all(force=True)


def test_cupy_helper_text_is_one_device_function():
    for text in ("float f(float x) { return x; }",
                 "__device__ float f(float x) { return x; }\n__device__ float g(float x) { return x; }",
                 "__device__ float f(float x) { return x; "):
        with pytest.raises(RecipeError, match="Helper"):
            Helper(text)
    Helper("__constant__ float W[2] = {1.0f, 2.0f};\n__device__ float f(int i) { return W[i]; }")


def test_cupy_background_build():
    if not _available("cupy"):
        pytest.skip("cupy not available")
    bk, pool, Param, dt, T = _env("cupy")
    t = f"pf{new_uid()}"
    arr = pool.get_data(dt["f32"], (4,))
    arr.from_numpy(np.zeros(4, dtype=np.float32))
    good = Kernel(f'extern "C" __global__ void {t}_ok(float* arr) {{ arr[threadIdx.x] = 2.0f; }}',
                  domain=4, block=4)
    bad = Kernel(f'extern "C" __global__ void {t}_bad(float* arr) {{ arr[0] = ; }}', domain=1, block=1)
    run = compile_sequence(good, bk, Namespace({"arr": arr}), wait=False)
    run()                                         # the first launch waits for the build
    assert np.array_equal(arr.to_numpy(), np.full(4, 2.0, dtype=np.float32))
    pending = compile_sequence(bad, bk, Namespace({"arr": arr}), wait=False)
    with pytest.raises(CompileError, match=f"{t}_bad"):
        pending.wait()
    with pytest.raises(CompileError, match=f"{t}_bad"):
        pending()
    pending.close()
    with pytest.raises(CompileError, match=f"{t}_bad"):
        compile_sequence(bad, bk, Namespace({"arr": arr}))
    assert arr._bound_by == 1                     # the failed compile released its holds
    run.close()
    pool.clear_all(force=True)
