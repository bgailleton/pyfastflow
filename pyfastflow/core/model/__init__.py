"""Recipes, sequences and models.

``recipe`` holds the immutable ``Kernel`` / ``Helper`` / ``Group``
recipes, ``compile`` the ``Namespace`` their names resolve in and the
per-backend compile into a ``CompiledKernel``, ``sequence`` the ordered
``Sequence`` of kernel launches, host callables and loops (and
``requirements``, the names a recipe reads), ``model`` the
``Model`` base class owning parameters, data, groups, structures and
sequences. Parameters, backends, pools and extents come from
``core.context``.

Author: B.G (11/2026)
"""

from .compile import CompiledKernel, CompileError, Namespace, Resolution, compile_kernel
from .model import GRAPH_UNROLL, REQUIRED, BorrowedParams, Declarations, Dim, Model
from .recipe import Group, Helper, Kernel, RecipeError
from .sequence import (
    CompiledSequence,
    Requirement,
    Sequence,
    SequenceError,
    compile_sequence,
    requirements,
)

__all__ = [
    "BorrowedParams", "CompileError", "CompiledKernel", "CompiledSequence", "Declarations", "Dim",
    "GRAPH_UNROLL", "Group", "Helper", "Kernel", "Model", "Namespace", "REQUIRED", "RecipeError",
    "Requirement", "Resolution", "Sequence", "SequenceError", "compile_kernel", "compile_sequence", "requirements",
]
