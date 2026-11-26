"""
Unit 4: launch domain declared once on the kernel. A cupy kernel built with
`domain=<a DATA arg>` computes its grid from that buffer's length at every
launch, so `__call__()` takes no grid/block and a swap() to a shorter buffer
launches only the shorter extent.

cupy-only (the closure backends range over the template's own loop, so a
domain is inert there); skipped when no CUDA device is present. `block=1` is
used so the launched thread count equals the extent exactly, isolating the
grid-from-domain behaviour from within-block bounds handling.

Author: B.G (09/2026)
"""

import importlib

import pytest


def _cupy_available() -> bool:
    try:
        cp = importlib.import_module("cupy")
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cupy_available(), reason="cupy/CUDA device not available")

_TMPL = (
    'extern "C" __global__ void fill(int* out) {\n'
    "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
    "  int guard = $ctx.N.get(0)$;\n"  # a PARAM so the kernel has a contract; value 0
    "  if (i < 1000000 + guard) out[i] = 7;\n"
    "}"
)


def _bound(domain):
    from pyfastflow.core.context.backends import Backend
    from pyfastflow.core.context.builder import KernelBuilder

    bk = Backend.from_name("cupy")
    b = KernelBuilder(_TMPL, domain=domain, block=1).freeze().build()
    b.bind("N", bk.ParameterCls("N", dtype="i32", mode="const", value=0, pool=None))
    return b


def test_domain_launch_no_grid_block_and_swap_shortens_extent():
    import cupy as cp
    from pyfastflow.core.context.backends import Backend

    b = _bound("out")
    pool = Backend.from_name("cupy").pool()
    big = pool.get_data("i32", (64,))
    big.from_numpy(cp.zeros(64, dtype=cp.int32))
    b.bind("out", big)
    run = b.compile()  # backend inferred from the bound parameter/handle

    run()
    cp.cuda.runtime.deviceSynchronize()
    assert int((big.array != 0).sum()) == 64  # grid sized from the 64-long buffer

    small = pool.get_data("i32", (16,))
    small.from_numpy(cp.zeros(16, dtype=cp.int32))
    run.swap("out", small)
    run()
    cp.cuda.runtime.deviceSynchronize()
    assert int((small.array != 0).sum()) == 16  # only the shorter extent launched
    run.close()
    b.close()
    pool.clear_all(force=True)


def test_int_domain_fixes_extent():
    import cupy as cp
    from pyfastflow.core.context.backends import Backend

    b = _bound(8)  # fixed extent 8
    pool = Backend.from_name("cupy").pool()
    buf = pool.get_data("i32", (64,))
    buf.from_numpy(cp.zeros(64, dtype=cp.int32))
    b.bind("out", buf)
    run = b.compile()
    run()
    cp.cuda.runtime.deviceSynchronize()
    assert int((buf.array != 0).sum()) == 8  # only the fixed extent launched
    run.close()
    b.close()
    pool.clear_all(force=True)


def test_routine_graphs_follow_swap():
    import cupy as cp
    from pyfastflow.core.context.backends import Backend
    from pyfastflow.core.context.builder import KernelBuilder
    from pyfastflow.core.context.routine import RoutineBuilder

    bk = Backend.from_name("cupy")
    frozen = RoutineBuilder().step("fill", KernelBuilder(_TMPL, domain="out", block=1).freeze()).freeze()
    b = frozen.build()
    b.bind(("fill", "N"), bk.ParameterCls("N", dtype="i32", mode="const", value=0, pool=None))
    pool = bk.pool()
    big = pool.get_data("i32", (64,))
    big.from_numpy(cp.zeros(64, dtype=cp.int32))
    b.bind(("fill", "out"), big)
    run = b.compile()

    run.run(5, unroll=4)  # graphs of 4 and 1 launches
    cp.cuda.runtime.deviceSynchronize()
    assert int((big.array != 0).sum()) == 64
    assert len(run._graphs) == 1 and sorted(c for _, c in next(iter(run._graphs.values()))) == [1, 4]

    small = pool.get_data("i32", (16,))
    small.from_numpy(cp.zeros(16, dtype=cp.int32))
    big.from_numpy(cp.zeros(64, dtype=cp.int32))
    run.swap("fill.out", small)
    run.run(3, unroll=4)  # new buffer key: new graphs of 2 and 1 launches
    cp.cuda.runtime.deviceSynchronize()
    assert int((small.array != 0).sum()) == 16
    assert int((big.array != 0).sum()) == 0  # the old graphs' buffer is untouched
    assert len(run._graphs) == 2
    run.close()
    assert not run._graphs
    b.close()
    pool.clear_all(force=True)
    pool.clear_all(force=True)


_COUNT = 'extern "C" __global__ void count(unsigned int* out) { atomicAdd(out, 1u); }'


def _extent_kernel(extent, block=32):
    from pyfastflow.core import KernelBuilder

    return KernelBuilder(_COUNT, domain=extent, block=block).freeze()


def test_extent_count_bucket_and_errors():
    import cupy as cp
    from pyfastflow.core import BindError, CompileError, Extent, RoutineBuilder
    from pyfastflow.core.context.backends import Backend

    be = Backend.from_name("cupy")
    out = cp.zeros(1, dtype=cp.uint32)
    frozen = _extent_kernel(Extent("e", per=1, bucket="quarter_octave", limit=1000))
    b = frozen.build()
    b.bind("out", be.wrap(out))
    run = b.compile(be)
    assert run.extent_names == ("e",)
    with pytest.raises(CompileError):
        run()  # never set
    for count, entries, threads in ((0, 0, 0), (5, 5, 32), (100, 112, 128), (1000, 1000, 1024)):
        out.fill(0)
        assert run.set_extent("e", count)
        run()
        cp.cuda.runtime.deviceSynchronize()
        assert run.extent_entries == entries
        assert int(out[0]) == threads  # grid = ceil(entries * per / block)
    assert not run.set_extent("other", 3)
    with pytest.raises(ValueError):
        run.set_extent("e", 1001)  # above the limit
    run.close()
    b.close()

    exact = _extent_kernel(Extent("e", per=64), block=64).build()
    exact.bind("out", be.wrap(out))
    one = exact.compile(be)
    out.fill(0)
    one.set_extent("e", 3)
    one()
    cp.cuda.runtime.deviceSynchronize()
    assert int(out[0]) == 3 * 64  # per = threads per entry
    one.close()
    exact.close()

    routine = RoutineBuilder().step("a", frozen).freeze().build()
    routine.bind(("a", "out"), be.wrap(out))
    rc = routine.compile(be)
    with pytest.raises(BindError):
        rc.set_extent("nope", 3)
    rc.close()
    routine.close()


def test_extent_graphs_follow_the_extent():
    import cupy as cp
    from pyfastflow.core import Extent, RoutineBuilder
    from pyfastflow.core.context.backends import Backend

    be = Backend.from_name("cupy")
    out = cp.zeros(1, dtype=cp.uint32)
    routine = RoutineBuilder().step("a", _extent_kernel(Extent("e", per=32), block=32)).freeze().build()
    routine.bind(("a", "out"), be.wrap(out))
    run = routine.compile(be)
    for count in (2, 7, 2):
        out.fill(0)
        run.set_extent("e", count)
        run.run(5, unroll=4)  # graphs of 4 and 1 launches per extent value
        cp.cuda.runtime.deviceSynchronize()
        assert int(out[0]) == 5 * count * 32
    graphs = next(iter(run._graphs.values()))
    assert len(graphs) == 4  # extents 2 and 7, counts 4 and 1; extent 2 replayed
    run.close()
    routine.close()


def test_extent_is_cupy_only():
    from pyfastflow.core import CompileError, Extent, KernelBuilder
    from pyfastflow.core.context.backends import Backend

    try:
        be = Backend.from_name("taichi")
    except Exception:
        pytest.skip("taichi not available")

    def tmpl(ctx):
        pass

    b = KernelBuilder(tmpl, domain=Extent("e")).freeze().build()
    with pytest.raises(CompileError, match="cupy only"):
        b.compile(be)
    b.close()
