"""
Unit 7: the public surface. `pyfastflow.core` and `pyfastflow.core.model`
export exactly the agreed set of names, and every one resolves. Plus a host
step reading data: ``fn(ns)`` reads a handle as ``ns.<name>``.

Author: B.G (11/2026)
"""

import importlib

import pytest

_EXPECTED = {
    "Backend", "require_backend", "Parameter", "Pool", "DataHandle", "Extent", "new_uid",
    "Kernel", "Helper", "Group", "Sequence", "Namespace", "compile_kernel", "compile_sequence",
    "CompiledKernel", "CompiledSequence", "requirements", "Requirement", "Resolution",
    "Model", "Declarations", "Dim", "REQUIRED", "BorrowedParams",
    "PyFastFlowError", "ArgumentError", "BuildError", "ContractError", "RecipeError", "SequenceError", "DeclarationError",
    "CompileError", "ParameterError", "PoolError", "ProgramError",
}


def test_core_all_is_exact():
    import pyfastflow.core as core

    assert set(core.__all__) == _EXPECTED
    for name in core.__all__:
        assert getattr(core, name) is not None


_MODEL = {
    "BorrowedParams", "CompileError", "CompiledKernel", "CompiledSequence", "Declarations", "Dim",
    "GRAPH_UNROLL", "Group", "Helper", "Kernel", "Model", "Namespace", "REQUIRED", "RecipeError",
    "Requirement", "Resolution", "Sequence", "SequenceError", "compile_kernel", "compile_sequence", "requirements",
}


def test_core_model_all_is_exact():
    import pyfastflow.core.model as model

    assert set(model.__all__) == _MODEL
    for name in model.__all__:
        assert getattr(model, name) is not None


def test_cupy_mfd_topology_public_recipes():
    from pyfastflow.core import Backend
    from pyfastflow.flow import make_mfd_topology
    from pyfastflow.grid import make_grid_group

    be = Backend.from_name("cupy")
    grid = make_grid_group(be, topology="D8")
    surface = make_mfd_topology(be, grid, method="surface", n_flat=16)
    assert set(surface) == {"dirs_weights", "indegree_reset", "indegree_count"}

    ranked = make_mfd_topology(be, grid, method="cordonnier_rank", n_flat=16)
    assert set(ranked) == {
        "snapshot_receivers", "receiver_rank", "dirs_weights",
        "indegree_reset", "indegree_count",
    }
    rank = ranked["receiver_rank"]
    assert [step[1] for step in rank.steps] == ["init", "jumps"]
    assert "rec" in rank.steps[0][2].data
    forward, backward = rank.steps[1][2].steps
    assert forward[1] == "forward" and "ancestor_in" in forward[2].data
    assert backward[1] == "backward" and "rank_out" in backward[2].data
    for name in ("z", "rec_initial", "rec", "rank", "dirs", "mfd_w"):
        assert name in ranked["dirs_weights"].data

    with pytest.raises(ValueError, match="method must be one of"):
        make_mfd_topology(be, grid, method="unknown", n_flat=16)
    with pytest.raises(ValueError, match="cupy-only"):
        other = Backend.from_name("taichi")
        make_mfd_topology(other, make_grid_group(other), n_flat=16)


def _taichi_available():
    try:
        import taichi  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _taichi_available(), reason="taichi not available")
def test_host_step_reads_data():
    import numpy as np
    import taichi as ti

    ti.init(arch=ti.gpu)
    from pyfastflow.core import Backend
    from pyfastflow.core.model import Namespace, Sequence, compile_sequence

    be = Backend.from_name("taichi")
    pool = be.pool()

    def _count(ns):
        # counts is a DataHandle; the device->host copy is visible right here.
        ns.N.set(int(ns.counts.to_numpy().sum()))

    n_p = be.ParameterCls("N", dtype="i32", mode="scalar", value=0, pool=pool)
    counts = pool.get_data(ti.i32, (5,))
    counts.from_numpy(np.array([1, 2, 3, 4, 5], dtype="int32"))
    run = compile_sequence(Sequence().host("count", _count), be, Namespace({"N": n_p, "counts": counts}))
    run()
    assert int(n_p.read()) == 15
    run.close()
    counts.release()
    n_p.destroy()
    pool.clear_all(force=True)
