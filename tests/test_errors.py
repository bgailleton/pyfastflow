"""
Tier 1: the framework exception hierarchy.

Every exception the framework raises on purpose derives from the one root
`PyFastFlowError`, so a caller can catch any framework-level mistake with a
single except clause. This pins that invariant down against the phase bases
drifting off the root as later units move them around.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.bk import BkError
from pyfastflow.core.context.contract import ContractError
from pyfastflow.core.context.errors import ArgumentError, ParameterError, PyFastFlowError
from pyfastflow.core.context.errors import BuildError, ProgramError
from pyfastflow.core.model import CompileError, RecipeError, SequenceError
from pyfastflow.core.pool.base import PoolError

_ALL_FRAMEWORK_ERRORS = [
    BuildError,
    ContractError,
    RecipeError,
    SequenceError,
    CompileError,
    BkError,
    PoolError,
    ProgramError,
    ParameterError,
    ArgumentError,
]


def _data_template(ctx, z):
    return None


def test_every_framework_error_derives_from_root():
    for cls in _ALL_FRAMEWORK_ERRORS:
        assert issubclass(cls, PyFastFlowError), cls


def test_build_phase_errors_stay_under_build_error():
    for cls in (ContractError, RecipeError, SequenceError):
        assert issubclass(cls, BuildError), cls


def test_root_is_a_plain_exception():
    assert issubclass(PyFastFlowError, Exception)
    # not a TypeError: wrong-python-type bugs stay outside the framework tree.
    assert not issubclass(PyFastFlowError, TypeError)


def test_parameter_constructors_accept_short_dtype_tags_without_storage():
    """Const parameters resolve the public dtype tags on every backend."""
    from pyfastflow.core.context.cupy_backend import CupyParameter
    from pyfastflow.core.context.quadrants_backend import QuadrantsParameter
    from pyfastflow.core.context.taichi_backend import TaichiParameter

    for cls in (TaichiParameter, QuadrantsParameter, CupyParameter):
        param = cls("p", dtype="f32", mode="const", value=1.5, pool=None)
        assert param.value == 1.5


def test_data_rejects_raw_arrays_before_compile():
    """Data resolves to handles; raw storage is compiler-only."""
    import numpy as np
    import pytest

    from pyfastflow.core.model import Namespace

    with pytest.raises(CompileError, match="not a DataHandle"):
        Namespace({"z": np.zeros(1, dtype=np.float32)}).data("z")


def test_feature_factories_accept_backend_names():
    """A feature factory takes a Backend or its name, and rejects anything else."""
    import pytest
    import taichi as ti

    from pyfastflow.core import Backend
    from pyfastflow.grid import make_grid_group

    ti.init(arch=ti.cpu)
    assert make_grid_group("taichi").__class__.__name__ == "Group"
    with pytest.raises(TypeError, match="Backend"):
        make_grid_group(3)
    assert Backend.from_name("taichi") is Backend.from_name("taichi")


def test_feature_argument_errors_are_framework_errors():
    """A bad argument to a feature factory is an ArgumentError (a ValueError too)."""
    import pytest

    from pyfastflow.grid import make_grid_group

    with pytest.raises(ArgumentError) as info:
        make_grid_group("taichi", topology="D5")
    assert isinstance(info.value, ValueError) and isinstance(info.value, PyFastFlowError)
