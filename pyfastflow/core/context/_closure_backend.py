"""Shared Parameter support for Python-template backends.

Author: B.G (11/2026)
"""

from types import FunctionType
from typing import Any, ClassVar

from .parameter import Parameter


def specialize_closure(template, globals_: dict[str, Any]) -> FunctionType:
    """
    Rebuild `template` as a new function whose globals carry `globals_`,
    leaving the original untouched.

    The code object is reused as-is; only the globals differ, which is what
    makes a name in the template body resolve to a bound object. Defaults,
    annotations and the rest are copied over so the result still introspects
    like the template it came from.

    Parameters
    ----------
    template : FunctionType
        Function to rebuild.
    globals_ : dict[str, Any]
        Names to inject into the rebuilt function's globals.

    Returns
    -------
    FunctionType
        A new function sharing `template`'s code object but with `globals_`
        merged into its globals.

    """
    source = getattr(template, "__wrapped__", template)
    func_globals = dict(source.__globals__)
    func_globals.update(globals_)

    specialised = FunctionType(
        source.__code__,
        func_globals,
        source.__name__,
        source.__defaults__,
        source.__closure__,
    )
    specialised.__kwdefaults__ = source.__kwdefaults__
    specialised.__annotations__ = dict(source.__annotations__)
    specialised.__doc__ = source.__doc__
    specialised.__qualname__ = source.__qualname__
    return specialised


class ClosureParamDeviceView:
    """
    What a Parameter looks like from inside device code.

    `.get` and `.set_node` are compiled device funcs, so a template body reads
    `p.get(i)` and writes `p.set_node(i, v)` the same way whatever the
    parameter's mode. A const parameter is read-only and carries no `.set_node`
    at all, which turns a write to one into a trace-time error.

    """

    def __init__(self, name: str, get_fn, set_fn=None):
        self._name = name
        self.get = get_fn
        if set_fn is not None:
            self.set_node = set_fn


class ClosureBackendParameter(Parameter):
    """
    Parameter backed by a const python value or by pooled device storage.

    Concrete backends subclass this and pin `_backend` to their module; the
    backend dtype and the device view are written once here against the
    names both modules share.

    """

    _backend: ClassVar[Any]
    _SCALAR_INDEX = None

    def __init__(self, name: str, *, dtype: str, mode: str, value, pool, shape: tuple = ()):
        self._device_view: ClosureParamDeviceView | None = None
        super().__init__(name, dtype=dtype, mode=mode, value=value, pool=pool, shape=shape)

    @classmethod
    def _backend_dtype(cls, tag: str):
        return getattr(cls._backend, tag)

    def destroy(self) -> None:
        """Parameter.destroy, dropping the cached device view, which closes
        over the released storage."""
        super().destroy()
        self._device_view = None

    def device_view(self) -> ClosureParamDeviceView:
        """
        This parameter's device accessor, built on first use and kept.

        The compiled funcs come out identical every time, so one view serves
        every kernel that reads this parameter, for the parameter's whole
        life. A const's literal is fixed at construction, and a scalar or
        field set() writes through the very storage the view already reads, so
        neither can stale it. Only destroy() drops the view, having released
        that storage - and that does not reach kernels compiled earlier, which
        still hold it (see parameter.py, "Lifetime").

        """
        if self._device_view is None:
            self._device_view = self._build_device_view()
        return self._device_view

    def _build_device_view(self) -> ClosureParamDeviceView:
        """
        Compile this parameter's device accessors as backend funcs.

        get(node) branches on the mode through `_backend.static`, which
        resolves at trace time, so only one arm survives into the generated
        code: a baked literal for const (cast to its dtype for u32, i64 and
        f64), HANDLE[None] for scalar, HANDLE[node] for field. set_node is
        built for scalar and field only. MODE, VALUE, HANDLE, TYPED and DTYPE
        are ordinary python values spliced in as globals.

        """
        backend = self._backend
        mode = self.mode
        value = self._const_value
        handle = self._handle.array if self._handle is not None else None

        # A u32, i64 or f64 const is typed: an untyped literal is i32 / the
        # default float, which cannot hold a u32 above 2**31 - 1 or an f64.
        typed = mode == "const" and self.dtype in ("u32", "i64", "f64")

        def get_template(node):
            if STATIC(MODE == "const"):  # noqa: F821 - spliced in by specialize_closure
                if STATIC(TYPED):  # noqa: F821 - spliced in by specialize_closure
                    return DTYPE(VALUE)  # noqa: F821 - spliced in by specialize_closure
                else:
                    return VALUE  # noqa: F821 - spliced in by specialize_closure
            elif STATIC(MODE == "scalar"):  # noqa: F821 - spliced in by specialize_closure
                return HANDLE[None]  # noqa: F821 - spliced in by specialize_closure
            else:
                return HANDLE[node]  # noqa: F821 - spliced in by specialize_closure

        get_fn = backend.func(
            specialize_closure(get_template, {"MODE": mode, "VALUE": value, "HANDLE": handle, "STATIC": backend.static,
                                              "TYPED": typed, "DTYPE": self.backend_dtype})
        )

        set_fn = None
        if mode != "const":

            def set_node_template(node, val):
                if STATIC(MODE == "scalar"):  # noqa: F821 - spliced in by specialize_closure
                    HANDLE[None] = val  # noqa: F821 - spliced in by specialize_closure
                else:
                    HANDLE[node] = val  # noqa: F821 - spliced in by specialize_closure

            set_fn = backend.func(
                specialize_closure(set_node_template, {"MODE": mode, "HANDLE": handle, "STATIC": backend.static})
            )

        return ClosureParamDeviceView(self.name, get_fn, set_fn)
