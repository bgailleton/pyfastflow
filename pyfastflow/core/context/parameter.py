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

import numpy as np

from ..pool.base import new_uid
from .dtypes import np_dtype
from .errors import ArgumentError, ParameterError

MODES = ("const", "scalar", "field")
"""The storage kinds a Parameter's `mode` may take, common to every backend."""


class Parameter(ABC):
    """One named, typed model value (module docstring). The storage of a
    scalar or field is a pooled DataHandle; a backend subclass gives the
    backend dtype of a tag (``_backend_dtype``) and the index of a scalar's
    one cell in its storage array (``_SCALAR_INDEX``)."""

    name: str
    dtype: str

    _BACKEND_NAME: str = None  # set by each concrete subclass
    _SCALAR_INDEX: Any = None  # set by each concrete subclass

    def __init__(self, name: str, *, dtype: str, mode: str, value, pool, shape: tuple = ()):
        """
        Declare one parameter and give it its initial value: ``dtype`` a
        short tag (``"f32"``, ...), ``mode`` one of MODES, ``value`` the
        initial value, ``pool`` the pool of the scalar and field storage,
        ``shape`` the field storage shape (required for a field). scalar and
        field take pooled storage straight away; const stays a python value.

        """
        if mode not in MODES:
            raise ArgumentError(f"{name}: mode must be one of {sorted(MODES)}, got {mode!r}")
        if not isinstance(dtype, str):
            raise TypeError(f"{name}: dtype must be a short tag string, got {type(dtype).__name__}")
        try:
            np_dtype(dtype)
        except ArgumentError as exc:
            raise ArgumentError(f"{name}: unknown dtype tag {dtype!r}") from exc
        shape = tuple(shape)
        if mode == "field" and not shape:
            raise ArgumentError(f"{name}: field mode requires shape=(...)")
        self._uid = new_uid()
        self._mode: str | None = None
        # Open compiled kernels holding this Parameter (module docstring).
        self._bound_by = 0
        self.name = name
        self.dtype = dtype
        self.backend_dtype = self._backend_dtype(dtype)
        self.mode = mode
        self._pool = pool
        self._const_value: Any = None
        self._handle = None
        if mode == "scalar":
            self._handle = pool.get_data(dtype, ())
        elif mode == "field":
            self._handle = pool.get_data(dtype, shape)
        self._store(value)

    @classmethod
    @abstractmethod
    def _backend_dtype(cls, tag: str):
        """This backend's dtype of ``tag``."""
        ...

    @property
    def uid(self) -> int:
        """Process-local identity of this Parameter."""
        return self._uid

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

    def _host_value(self):
        """The python value for const mode, the backing DataHandle otherwise."""
        return self._const_value if self.mode == "const" else self._handle

    def handle(self):
        """Return this scalar or field DataHandle."""
        if self.mode == "const":
            raise ParameterError(f"{self.name}: const has no handle() - it is a baked-in literal; use .value")
        return self._host_value()

    @property
    def value(self):
        """Return this constant's Python value."""
        if self.mode != "const":
            raise ParameterError(f"{self.name}: .value is const-only; {self.mode!r} lives in storage - use handle()/read()")
        return self._host_value()

    def _assert_unbound(self, action: str) -> None:
        """Reject destruction while a compiled kernel holds this Parameter."""
        if self._bound_by > 0:
            raise ParameterError(
                f"{self.name}: cannot {action} while still bound by {self._bound_by} object(s) - "
                f"close() every compiled object holding it first"
            )

    def set(self, value) -> None:
        """
        Overwrite the whole value: a device write for scalar, a full
        host->device copy for field. Raises ParameterError on a const (module
        docstring).

        """
        if self.mode == "const":
            raise ParameterError(
                f"{self.name}: const parameter is immutable; make a new Parameter and "
                f"compile again against it"
            )
        self._store(value)

    def _store(self, value) -> None:
        """
        Write ``value`` according to the mode, with no immutability check -
        the one path that may set a const, used by __init__ to place its
        initial value.

        """
        if self.mode == "const":
            self._const_value = np_dtype(self.dtype).type(value).item()
        elif self.mode == "scalar":
            self._handle.array[self._SCALAR_INDEX] = value
        else:  # field
            self._handle.from_numpy(np.asarray(value, dtype=np_dtype(self.dtype)).reshape(-1))

    def set_node(self, node, value) -> None:
        """
        Host-side single-cell write: scalar ignores ``node``; a const raises
        ParameterError. Device-side writes go through the template's
        ``ctx.X.set_node``.

        """
        if self.mode == "const":
            raise ParameterError(f"{self.name}: const parameter is read-only")
        if self.mode == "scalar":
            self._handle.array[self._SCALAR_INDEX] = value
        else:  # field
            self._handle.array[node] = value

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
        if self.mode == "const":
            return self._const_value
        if self.mode == "field":
            raise ParameterError(
                f"{self.name}: read() is for scalar/const only; a field is not meant to be "
                f"read back to the host as a whole"
            )
        return np_dtype(self.dtype).type(self._handle.to_numpy()).item()

    def destroy(self) -> None:
        """
        Return any pooled storage to the pool (const owns none). Raises
        ParameterError while a compiled kernel still holds this Parameter.

        """
        self._assert_unbound("destroy")
        if self._handle is not None:
            self._pool.release_data(self._handle)
            self._handle = None
