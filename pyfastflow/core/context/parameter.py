"""Typed model values used by PyFastFlow computations.

A Parameter is one named, typed value whose ``mode`` says where it lives:
``const`` (a literal in the generated code), ``scalar`` (one device cell) or
``field`` (one value per node). A template reads every mode the same way,
``ctx.X.get(i)`` (``$ctx.X.get(i)$`` in CUDA text), and writes a scalar or
field cell as ``ctx.X.set_node(i, v)``; the name ``X`` resolves to the
Parameter at compile (``core.model.compile``, ``Namespace``). A quantity can
therefore move between modes without touching a kernel.

Its name, dtype, mode and const value are fixed at construction; only device
storage is writable. ``set`` updates a scalar or field (the kernels read it
at run time, no recompile) and raises on a const: to change one, make a new
Parameter and compile again against it. ``value`` is a const's python value,
``handle()`` the DataHandle of a scalar or field, ``read()`` a host read of
a const or scalar (a scalar read synchronizes). Data arrays are separate
DataHandles passed to kernels as arguments.

Lifetime: every open compiled kernel holding a Parameter counts in
``_bound_by``; ``destroy()`` raises until each has closed.

Author: B.G (11/2026)
"""

from abc import ABC, abstractmethod
from typing import Any

from ..pool.base import new_uid

MODES = ("const", "scalar", "field")
"""The storage kinds a Parameter's `mode` may take, common to every backend."""


class Parameter(ABC):
    """One named, typed model value."""

    name: str
    dtype: Any

    def __init__(self):
        """Initialize the internal identity and storage mode."""
        self._uid = new_uid()
        self._mode: str | None = None
        # Open compiled kernels holding this Parameter (module docstring).
        self._bound_by = 0

    @property
    def uid(self) -> int:
        """Process-local identity of this Parameter."""
        return self._uid

    _BACKEND_NAME: str = None  # set by each concrete subclass

    @property
    def backend(self):
        """Backend that owns this Parameter."""
        from .backends import Backend

        return Backend.from_name(self._BACKEND_NAME)

    @property
    def mode(self) -> str:
        """Storage mode: ``const``, ``scalar``, or ``field``."""
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if self._mode is not None:
            raise AttributeError(
                f"{getattr(self, 'name', '?')}: Parameter.mode is immutable once set (already "
                f"{self._mode!r}); create a new Parameter instead"
            )
        self._mode = value

    @abstractmethod
    def _host_value(self):
        """Return a literal for ``const`` or a DataHandle for stored values."""
        ...

    def handle(self):
        """Return this scalar or field DataHandle."""
        from .errors import ParameterError

        if self.mode == "const":
            raise ParameterError(f"{self.name}: const has no handle() - it is a baked-in literal; use .value")
        return self._host_value()

    @property
    def value(self):
        """Return this constant's Python value."""
        from .errors import ParameterError

        if self.mode != "const":
            raise ParameterError(f"{self.name}: .value is const-only; {self.mode!r} lives in storage - use handle()/read()")
        return self._host_value()

    def _assert_unbound(self, action: str) -> None:
        """Reject destruction while a compiled kernel holds this Parameter."""
        from .errors import ParameterError

        if self._bound_by > 0:
            raise ParameterError(
                f"{self.name}: cannot {action} while still bound by {self._bound_by} object(s) - "
                f"close() every compiled object holding it first"
            )

    @abstractmethod
    def set(self, value) -> None:
        """Update a scalar or field value without recompiling its users."""
        ...

    def set_node(self, node, value) -> None:
        """
        Host-side single-cell write. scalar ignores node; const is read-only.
        Overridden by concrete backends; device-side writes go through
        device_view().set_node instead.

        """
        raise NotImplementedError(f"{type(self).__name__} does not implement host set_node")

    def device_view(self):
        """
        An object whose .get(node) / .set_node(node, val) work inside device
        code. Taichi and Quadrants compile one out of ti/qd funcs. cupy leaves
        this unimplemented, having no use for it: its parser substitutes
        parameters into the source directly.

        """
        raise NotImplementedError(f"{type(self).__name__} does not implement device_view")

    def read(self):
        """
        Host-side read of a const or scalar, returned as a plain python
        value (``handle()`` is the storage of a scalar or field).

        const mode: the stored python value, no device traffic.
        scalar mode: a device->host read that synchronizes. That sync is the
        whole cost model of any host-driven loop built on top of this - call
        it only where a step actually needs the value on the host.
        field mode: raises ParameterError; ``handle().to_numpy()`` copies a
        whole field to the host.

        """
        raise NotImplementedError(f"{type(self).__name__} does not implement read")

    @abstractmethod
    def destroy(self) -> None:
        """Release storage owned by this Parameter."""
        ...
