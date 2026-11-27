"""
Unit 6: destroy safety. A Parameter/handle is counted by every open compiled
kernel holding it (`_bound_by`); destroy()/release() refuse while that count
is non-zero, and close() (idempotent) is what decrements it. Covers a failed
compile holding nothing, a compiled sequence holding its values once per
kernel until close, swap moving the count to the new handle, and
destruction/release succeeding only after every owner has closed.

Author: B.G (11/2026)
"""

import importlib

import pytest
import taichi as ti

from pyfastflow.core import Backend
from pyfastflow.core.context.errors import ParameterError
from pyfastflow.core.model import CompileError, Kernel, Namespace, Sequence, compile_sequence
from pyfastflow.core.pool.base import PoolError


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


def _taichi():
    ti.init(arch=ti.gpu)
    from pyfastflow.core.pool.taichi_pool import TaichiPool

    return ti, Backend.from_name("taichi"), TaichiPool()


def _param(be, pool, name, mode="scalar", value=0):
    return be.ParameterCls(name, dtype="i32", mode=mode, value=value, pool=pool)


def _k(ctx, z: ti.template()):
    for i in z:
        z[i] = ctx.K.get(0)


def _bad(ctx, z: ti.template()):
    for i in z:
        z[i] = ctx.MISSING.get(0)


def test_close_releases_and_is_idempotent():
    ti, be, pool = _taichi()

    p = _param(be, pool, "K")
    z = pool.get_data(ti.i32, (8,))
    run = compile_sequence(Kernel(_k), be, Namespace({"K": p, "z": z}))
    assert p._bound_by == 1 and z._bound_by == 1
    with pytest.raises(ParameterError, match="still bound"):
        p.destroy()
    with pytest.raises(PoolError, match="still bound"):
        pool.release_data(z)
    run.close()
    run.close()  # idempotent
    assert p._bound_by == 0 and z._bound_by == 0
    p.destroy()  # now allowed
    pool.release_data(z)
    pool.clear_all(force=True)


def test_forced_clear_all_checks_held_handles_first():
    ti, be, pool = _taichi()

    p = _param(be, pool, "K")
    free = pool.get_data(ti.i32, (4,))
    z = pool.get_data(ti.i32, (8,))
    run = compile_sequence(Kernel(_k), be, Namespace({"K": p, "z": z}))
    before = pool.stats()
    with pytest.raises(PoolError, match="nothing was cleared"):
        pool.clear_all(force=True)
    assert pool.stats() == before and free.array is not None
    run.close()
    p.destroy()
    pool.clear_all(force=True)
    assert pool.stats()["total"] == 0


def test_failed_compile_holds_nothing():
    ti, be, pool = _taichi()

    p = _param(be, pool, "K")
    z = pool.get_data(ti.i32, (8,))
    seq = Sequence().add("good", Kernel(_k)).add("bad", Kernel(_bad))
    with pytest.raises(CompileError, match="MISSING"):
        compile_sequence(seq, be, Namespace({"K": p, "z": z}))
    assert p._bound_by == 0 and z._bound_by == 0
    p.destroy()
    pool.clear_all(force=True)


def test_compiled_sequence_retains_values_until_close():
    ti, be, pool = _taichi()

    k = Kernel(_k)
    p = _param(be, pool, "K", value=5)
    z1, z2 = pool.get_data(ti.i32, (8,)), pool.get_data(ti.i32, (8,))
    run = compile_sequence(Sequence().add("s1", k, z="z1").add("s2", k, z="z2"), be,
                           Namespace({"K": p, "z1": z1, "z2": z2}))
    assert p._bound_by == 2  # once per kernel
    assert z1._bound_by == 1 and z2._bound_by == 1
    with pytest.raises(ParameterError):
        p.destroy()
    run.close()
    assert p._bound_by == 0
    p.destroy()
    z1.release()
    z2.release()
    pool.clear_all(force=True)


@pytest.mark.skipif(not _available("cupy"), reason="cupy/CUDA device not available")
def test_swap_moves_the_count():
    be = Backend.from_name("cupy")
    pool = be.pool()
    tmpl = (
        'extern "C" __global__ void fill(int* out) {\n'
        "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
        "  if (i < $ctx.N.get(0)$) out[i] = 1;\n"
        "}"
    )
    n = be.ParameterCls("N", dtype="i32", mode="const", value=8, pool=None)
    h1 = pool.get_data(be.dtypes["i32"], (8,))
    run = compile_sequence(Kernel(tmpl, domain="out"), be, Namespace({"N": n, "out": h1}))
    assert h1._bound_by == 1
    h2 = pool.get_data(be.dtypes["i32"], (8,))
    assert run.swap("out", h2)  # decrements h1, increments h2
    assert h1._bound_by == 0 and h2._bound_by == 1
    assert not run.swap("nope", h1)
    run.close()
    assert h1._bound_by == 0 and h2._bound_by == 0
    pool.clear_all(force=True)
