"""The backend and value layer beneath ``core.model``: backends, Parameters,
backend intrinsics, template contracts, run-time extents and the error
hierarchy.

``backends`` (``Backend``, ``require_backend``) selects a backend and its
Parameter class, pool, dtypes and graph capture; ``parameter`` is the
``Parameter`` base and its modes, ``taichi_backend`` / ``quadrants_backend``
/ ``cupy_backend`` the per-backend Parameters (``_closure_backend`` the
Taichi/Quadrants device views, ``cupy_backend`` also the CUDA text utilities
``core.model.compile`` uses); ``bk`` the closure-backend intrinsics
``ctx.bk.*``, ``ctx`` the template's first-argument name, ``contract`` the
extraction of a template's ``ctx`` chains, ``extent`` the run-time
``Extent``, ``errors`` the exception hierarchy.

Author: B.G (11/2026)
"""

from ..pool.base import DataHandle, Pool, PoolError, new_uid
from .backends import Backend, require_backend
from .contract import ContractError
from .errors import (
    ArgumentError,
    BuildError,
    DeclarationError,
    ParameterError,
    ProgramError,
    PyFastFlowError,
)
from .extent import Extent
from .parameter import Parameter

__all__ = [
    "Backend", "require_backend", "Parameter", "Pool", "DataHandle", "Extent", "new_uid",
    "PyFastFlowError", "ArgumentError", "BuildError", "ContractError", "DeclarationError", "ParameterError", "PoolError",
    "ProgramError",
]
