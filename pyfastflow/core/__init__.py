"""The backend-agnostic core: recipes, sequences and models (``core.model``)
over backends and Parameters (``core.context``) and the device-buffer pool
(``core.pool``). Feature packages import these names from
``pyfastflow.core``.

Author: B.G (11/2026)
"""

from .context import (
    ArgumentError,
    Backend,
    BuildError,
    ContractError,
    DataHandle,
    DeclarationError,
    Extent,
    Parameter,
    ParameterError,
    Pool,
    PoolError,
    ProgramError,
    PyFastFlowError,
    new_uid,
    require_backend,
)
from .model import (
    REQUIRED,
    BorrowedParams,
    CompiledKernel,
    CompiledSequence,
    CompileError,
    Declarations,
    Dim,
    Group,
    Helper,
    Kernel,
    Model,
    Namespace,
    RecipeError,
    Requirement,
    Resolution,
    Sequence,
    SequenceError,
    compile_kernel,
    compile_sequence,
    requirements,
)

__all__ = [
    # backends / values / storage
    "Backend", "require_backend", "Parameter", "Pool", "DataHandle", "Extent", "new_uid",
    # recipes, sequences, compile
    "Kernel", "Helper", "Group", "Sequence", "Namespace", "compile_kernel", "compile_sequence",
    "CompiledKernel", "CompiledSequence", "requirements", "Requirement", "Resolution",
    # models
    "Model", "Declarations", "Dim", "REQUIRED", "BorrowedParams",
    # error hierarchy
    "PyFastFlowError", "ArgumentError", "BuildError", "ContractError", "RecipeError", "SequenceError", "DeclarationError",
    "CompileError", "ParameterError", "PoolError", "ProgramError",
]
