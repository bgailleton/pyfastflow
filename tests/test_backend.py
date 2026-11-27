"""
Unit 5: the Backend object and backend consistency checked at compile.

Every parameter and data argument a kernel resolves must belong to the
backend it compiles on; covers a Parameter, a handle and a group parameter of
another backend, and a ``Backend`` given by name.

Author: B.G (11/2026)
"""

import importlib

import pytest

from pyfastflow.core import Backend
from pyfastflow.core.model import CompileError, Group, Helper, Kernel, Namespace, compile_sequence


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


needs_both = pytest.mark.skipif(not (_available("taichi") and _available("cupy")),
                                reason="needs both taichi and cupy")


def test_backend_object_identity_and_fields():
    if not _available("cupy"):
        pytest.skip("cupy not available")
    be = Backend.from_name("cupy")
    assert be.name == "cupy" and be.family == "cupy"
    assert be.default_block == 256 and be.tensor is None
    assert Backend.from_name("cupy") is be  # cached
    assert Backend.from_name(be) is be  # idempotent
    if _available("taichi"):
        assert be != Backend.from_name("taichi")


_CUDA = ('extern "C" __global__ void two(float* z) {\n'
         "  int i = blockIdx.x*blockDim.x+threadIdx.x;\n"
         "  if (i < 8) z[i] = $ctx.A.get(0)$ + $ctx.g.h(i)$;\n"
         "}")
_HELPER = "__device__ float nx_of(int i) { return $ctx.NX.get(0)$; }"


def _cupy_values():
    cbe = Backend.from_name("cupy")
    pool = cbe.pool()
    kernel = Kernel(_CUDA, domain=8, g=Group(params=("NX",), h=Helper(_HELPER)))
    a = cbe.ParameterCls("A", dtype="f32", mode="scalar", value=1.0, pool=pool)
    nx = cbe.ParameterCls("NX", dtype="f32", mode="scalar", value=2.0, pool=pool)
    return cbe, pool, kernel, a, nx, pool.get_data("f32", (8,))


@needs_both
def test_foreign_parameter_rejected():
    import taichi as ti

    ti.init(arch=ti.gpu)
    from pyfastflow.core.pool.taichi_pool import TaichiPool

    tbe = Backend.from_name("taichi")
    tpool = TaichiPool()
    cbe, pool, kernel, a, nx, z = _cupy_values()
    foreign = tbe.ParameterCls("A", dtype="f32", mode="scalar", value=1.0, pool=tpool)
    with pytest.raises(CompileError, match="'A' resolves to a 'taichi'-backend"):
        compile_sequence(kernel, cbe, Namespace({"A": foreign, "z": z}, groups={"g": {"NX": nx}}))
    assert z._bound_by == 0
    run = compile_sequence(kernel, cbe, Namespace({"A": a, "z": z}, groups={"g": {"NX": nx}}))
    run()
    assert float(z.to_numpy()[0]) == 3.0
    run.close()
    pool.clear_all(force=True)
    tpool.clear_all(force=True)


@needs_both
def test_foreign_group_parameter_and_handle_rejected():
    import taichi as ti

    ti.init(arch=ti.gpu)
    from pyfastflow.core.pool.taichi_pool import TaichiPool

    tbe = Backend.from_name("taichi")
    tpool = TaichiPool()
    cbe, pool, kernel, a, nx, z = _cupy_values()
    foreign_nx = tbe.ParameterCls("NX", dtype="f32", mode="scalar", value=2.0, pool=tpool)
    with pytest.raises(CompileError, match="'NX' resolves to a 'taichi'-backend"):
        compile_sequence(kernel, cbe, Namespace({"A": a, "z": z}, groups={"g": {"NX": foreign_nx}}))
    foreign_z = tpool.get_data(ti.f32, (8,))
    with pytest.raises(CompileError, match="'z' resolves to a 'taichi'-backend"):
        compile_sequence(kernel, cbe, Namespace({"A": a, "z": foreign_z}, groups={"g": {"NX": nx}}))
    pool.clear_all(force=True)
    tpool.clear_all(force=True)
