"""
Unit 4: launch domain declared once on the kernel. A cupy kernel with
`domain=<a data arg>` computes its grid from that buffer's length at every
launch, so a call takes no grid/block and a swap() to a shorter buffer
launches only the shorter extent.

cupy-only (the closure backends range over the template's own loop, so a
domain is inert there); skipped when no CUDA device is present. `block=1` is
used so the launched thread count equals the extent exactly, isolating the
grid-from-domain behaviour from within-block bounds handling.

Author: B.G (11/2026)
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
    "  int guard = $ctx.N.get(0)$;\n"  # a parameter so the kernel has one; value 0
    "  if (i < 1000000 + guard) out[i] = 7;\n"
    "}"
)


def _setup():
    import cupy as cp

    from pyfastflow.core import Backend

    be = Backend.from_name("cupy")
    pool = be.pool()
    n = be.ParameterCls("N", dtype="i32", mode="const", value=0, pool=None)
    return cp, be, pool, n


def _compile(recipe, be, values):
    from pyfastflow.core.model import Namespace, compile_sequence

    return compile_sequence(recipe, be, Namespace(values))


def test_domain_launch_and_swap_shortens_extent():
    from pyfastflow.core.model import Kernel

    cp, be, pool, n = _setup()
    big = pool.get_data("i32", (64,))
    big.from_numpy(cp.zeros(64, dtype=cp.int32))
    run = _compile(Kernel(_TMPL, domain="out", block=1), be, {"N": n, "out": big})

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
    pool.clear_all(force=True)


def test_int_domain_fixes_extent():
    from pyfastflow.core.model import Kernel

    cp, be, pool, n = _setup()
    buf = pool.get_data("i32", (64,))
    buf.from_numpy(cp.zeros(64, dtype=cp.int32))
    run = _compile(Kernel(_TMPL, domain=8, block=1), be, {"N": n, "out": buf})
    run()
    cp.cuda.runtime.deviceSynchronize()
    assert int((buf.array != 0).sum()) == 8  # only the fixed extent launched
    run.close()
    pool.clear_all(force=True)


def test_cupy_kernel_needs_a_domain():
    from pyfastflow.core.model import CompileError, Kernel

    cp, be, pool, n = _setup()
    buf = pool.get_data("i32", (8,))
    with pytest.raises(CompileError, match="domain"):
        _compile(Kernel(_TMPL), be, {"N": n, "out": buf})
    pool.clear_all(force=True)


def test_sequence_graphs_follow_swap():
    from pyfastflow.core.model import Kernel, Sequence

    cp, be, pool, n = _setup()
    big = pool.get_data("i32", (64,))
    big.from_numpy(cp.zeros(64, dtype=cp.int32))
    run = _compile(Sequence().add("fill", Kernel(_TMPL, domain="out", block=1)), be, {"N": n, "out": big})

    run.run(5, unroll=4)  # graphs of 4 and 1 runs
    cp.cuda.runtime.deviceSynchronize()
    assert int((big.array != 0).sum()) == 64
    assert len(run._graphs) == 1 and sorted(c for _, c in next(iter(run._graphs.values()))) == [1, 4]

    small = pool.get_data("i32", (16,))
    small.from_numpy(cp.zeros(16, dtype=cp.int32))
    big.from_numpy(cp.zeros(64, dtype=cp.int32))
    run.swap("out", small)
    run.run(3, unroll=4)  # new buffer key: new graphs of 2 and 1 runs
    cp.cuda.runtime.deviceSynchronize()
    assert int((small.array != 0).sum()) == 16
    assert int((big.array != 0).sum()) == 0  # the old graphs' buffer is untouched
    assert len(run._graphs) == 2
    run.close()
    assert not run._graphs
    pool.clear_all(force=True)


_COUNT = 'extern "C" __global__ void count(unsigned int* out) { atomicAdd(out, 1u); }'


def test_extent_count_bucket_and_errors():
    from pyfastflow.core import Extent
    from pyfastflow.core.model import CompileError, Kernel, Sequence

    cp, be, pool, _ = _setup()
    out = cp.zeros(1, dtype=cp.uint32)
    kernel = Kernel(_COUNT, domain=Extent("e", per=1, bucket="quarter_octave", limit=1000), block=32)
    run = _compile(kernel, be, {"out": be.wrap(out)})
    assert run.extent_names == ("e",)
    with pytest.raises(CompileError, match="never set"):
        run()
    for count, entries, threads in ((0, 0, 0), (5, 5, 32), (100, 112, 128), (1000, 1000, 1024)):
        out.fill(0)
        assert run.set_extent("e", count)
        run()
        cp.cuda.runtime.deviceSynchronize()
        assert run.kernels[0].extent_entries == entries
        assert int(out[0]) == threads  # grid = ceil(entries * per / block)
    assert not run.set_extent("other", 3)
    with pytest.raises(ValueError):
        run.set_extent("e", 1001)  # above the limit
    run.close()

    one = _compile(Kernel(_COUNT, domain=Extent("e", per=64), block=64), be, {"out": be.wrap(out)})
    out.fill(0)
    one.set_extent("e", 3)
    one()
    cp.cuda.runtime.deviceSynchronize()
    assert int(out[0]) == 3 * 64  # per = threads per entry
    one.close()

    # every kernel of a sequence launching over the extent takes it
    two = _compile(Sequence().add("a", kernel).add("b", kernel), be, {"out": be.wrap(out)})
    out.fill(0)
    assert two.set_extent("e", 5)
    two()
    cp.cuda.runtime.deviceSynchronize()
    assert int(out[0]) == 2 * 32
    two.close()


def test_extent_graphs_follow_the_extent():
    from pyfastflow.core import Extent
    from pyfastflow.core.model import Kernel, Sequence

    cp, be, pool, _ = _setup()
    out = cp.zeros(1, dtype=cp.uint32)
    run = _compile(Sequence().add("a", Kernel(_COUNT, domain=Extent("e", per=32), block=32)), be,
                   {"out": be.wrap(out)})
    for count in (2, 7, 2):
        out.fill(0)
        run.set_extent("e", count)
        run.run(5, unroll=4)  # graphs of 4 and 1 runs per extent value
        cp.cuda.runtime.deviceSynchronize()
        assert int(out[0]) == 5 * count * 32
    graphs = next(iter(run._graphs.values()))
    assert len(graphs) == 4  # extents 2 and 7, counts 4 and 1; extent 2 replayed
    run.close()


def test_extent_is_cupy_only():
    from pyfastflow.core import Backend, Extent
    from pyfastflow.core.model import CompileError, Kernel, Namespace, compile_sequence

    try:
        be = Backend.from_name("taichi")
    except Exception:
        pytest.skip("taichi not available")
    import taichi as ti

    ti.init(arch=ti.cpu)

    def tmpl(ctx):
        pass

    with pytest.raises(CompileError, match="cupy only"):
        compile_sequence(Kernel(tmpl, domain=Extent("e")), be, Namespace({}))
