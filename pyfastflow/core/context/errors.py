"""PyFastFlow exception root and phase bases.

``PyFastFlowError`` is the root of every exception the framework raises on
purpose. ``BuildError`` covers the recipe phase (a template contract, a
recipe, a sequence or a model declaration that is inconsistent:
``ContractError``, ``RecipeError``, ``SequenceError``, ``DeclarationError``).
``CompileError`` (``core.model.compile``) covers name resolution at compile.
``ProgramError`` is the misuse of a constructed model, ``ParameterError`` of
a Parameter, ``PoolError`` (``core.pool``) of the device-buffer pool.
``ArgumentError`` (also a ``ValueError``) is an invalid argument value to a
core constructor or function: a backend name, a dtype tag, a mode, a shape,
an extent. ``BkError`` (``core.context.bk``) is an unknown ``ctx.bk``
intrinsic. A wrong python type stays a plain ``TypeError``.

Author: B.G (11/2026)
"""


class PyFastFlowError(Exception):
    """Root of every exception the framework raises on purpose."""


class ArgumentError(PyFastFlowError, ValueError):
    """An invalid argument value to a core constructor or function (module docstring)."""


class ParameterError(PyFastFlowError):
    """
    Raised on host-facing Parameter misuse - writing a const, reading a field
    on the host, or destroying one while a compiled kernel still holds it.

    """


class BuildError(PyFastFlowError):
    """Base of the recipe-phase errors (module docstring)."""


class DeclarationError(BuildError):
    """An inconsistent model declaration (``Model.declare``), raised when the class is created."""


class ProgramError(PyFastFlowError):
    """Misuse of a constructed model: a missing or invalid argument, a closed model, a wrong state."""
