"""Build stateful, embeddable PyFastFlow programs from frozen nodes."""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .backends import require_backend
from .frozen import Node
from .host_block import FrozenHostBlock
from .routine import CompiledRoutine
from .slot import ProgramBuilderError, ProgramError

_NP_DTYPES = {
    "i32": np.int32, "i64": np.int64,
    "f32": np.float32, "f64": np.float64,
    "u8": np.uint8, "u32": np.uint32,
}
_REQUIRED = object()
REQUIRED = _REQUIRED  # A structure option, or config, with no default.
# Routine launches per captured graph in run() (CompiledRoutine.run; 0: no
# graphs). Applies on backends with graphs (cupy).
GRAPH_UNROLL = 64


class Dim:
    """A named symbolic shape dimension."""
    __slots__ = ("name",)
    def __init__(self, name): self.name = name
    def __mul__(self, other): return _Prod((self, other))
    def __rmul__(self, other): return _Prod((other, self))
    def __add__(self, other): return _Sum((self, other))
    def __radd__(self, other): return _Sum((other, self))
    def __repr__(self): return f"Dim({self.name!r})"


class _Prod:
    __slots__ = ("factors",)
    def __init__(self, factors):
        self.factors = tuple(x for f in factors for x in (f.factors if isinstance(f, _Prod) else (f,)))
    def __mul__(self, other): return _Prod(self.factors + (other,))
    def __rmul__(self, other): return _Prod((other,) + self.factors)


class _Sum:
    """A symbolic sum used by staggered-grid Program storage shapes."""
    __slots__ = ("terms",)
    def __init__(self, terms):
        self.terms = tuple(
            x for term in terms
            for x in (term.terms if isinstance(term, _Sum) else (term,))
        )
    def __add__(self, other): return _Sum(self.terms + (other,))
    def __radd__(self, other): return _Sum((other,) + self.terms)
    def __repr__(self): return " + ".join(repr(x) for x in self.terms)


def _axis_names(axis):
    if isinstance(axis, Dim): return {axis.name}
    if isinstance(axis, _Prod): return set().union(*(_axis_names(x) for x in axis.factors))
    if isinstance(axis, _Sum): return set().union(*(_axis_names(x) for x in axis.terms))
    if isinstance(axis, int): return set()
    raise ProgramBuilderError(f"shape axis must be a Dim, product, or int; got {type(axis).__name__}")


def _resolve_axis(axis, dims):
    if isinstance(axis, Dim): return int(dims[axis.name])
    if isinstance(axis, _Prod):
        n = 1
        for x in axis.factors: n *= _resolve_axis(x, dims)
        return n
    if isinstance(axis, _Sum):
        return sum(_resolve_axis(x, dims) for x in axis.terms)
    if isinstance(axis, int): return axis
    raise ProgramError(f"invalid shape axis {axis!r}")


def _resolve_shape(shape, dims): return tuple(_resolve_axis(x, dims) for x in shape)


def _spec_shape(spec, config, dims):
    """Resolve a fixed symbolic shape or a configuration-selected shape."""
    shape = spec.shape
    if callable(shape):
        shape = shape({**config, **dims})
    return tuple(_resolve_axis(axis, dims) for axis in shape)


class BorrowedParams(dict):
    """Bundle parameters owned by the caller: a Program binds them but never destroys them."""


@dataclass(frozen=True)
class _ParamSpec:
    name: str; mode: str; dtype: str; value: Any; shape: tuple; shape_source: bool; when: Any = None

@dataclass(frozen=True)
class _DataSpec:
    name: str; dtype: str; shape: tuple; lifetime: str; role: Any; flat: bool; shape_source: bool; when: Any = None; reset: Any = None

@dataclass(frozen=True)
class _BundleSpec:
    name: str; structure: Callable; params: Callable; dims: tuple; config: tuple

@dataclass(frozen=True)
class _SeqSpec:
    name: str; factory: Callable; bind: Any; alias: dict

@dataclass(frozen=True)
class _ConfigSpec:
    name: str; choices: Any; default: Any

@dataclass(frozen=True)
class _DispatchSpec:
    name: str; on: str; cases: dict

@dataclass(frozen=True)
class _PipelineSpec:
    name: str; steps: tuple

@dataclass(frozen=True)
class _StructureSpec:
    name: str; build: Callable; options: dict; dims: Any

@dataclass(frozen=True)
class _Recipe:
    name: str; dims: tuple; params: dict; data: dict; bundles: dict; sequences: dict; config: dict; dispatch: dict; pipelines: dict
    structures: dict; transfers: dict


class ProgramBuilder:
    """Author a Program recipe with declarative bundles and bind maps."""
    def __init__(self, name):
        self._name = name; self._dims = []; self._params = {}; self._data = {}
        self._bundles = {}; self._sequences = {}; self._config = {}; self._dispatch = {}; self._pipelines = {}
        self._structures = {}; self._transfers = {}

    def dim(self, name):
        if name in self._dims: raise ProgramBuilderError(f"dim {name!r} already declared")
        self._dims.append(name); return self

    def config(self, name, *, choices=None, default=_REQUIRED):
        choices = tuple(choices) if choices is not None else None
        if choices is not None and default is not _REQUIRED and default not in choices:
            raise ProgramBuilderError(f"config {name!r}: default {default!r} is not among {list(choices)}")
        self._config[name] = _ConfigSpec(name, choices, default); return self

    def param(self, name, mode, dtype, *, value=0, shape=(), shape_source=False, when=None):
        """Declare a parameter; ``when(config) -> bool`` (None: always)
        selects the configurations that own it: elsewhere it is neither
        allocated nor exposed, and a constructor value for it is ignored."""
        if mode not in ("auto", "const", "scalar", "field"): raise ProgramBuilderError(f"{name!r}: invalid parameter mode {mode!r}")
        if dtype not in _NP_DTYPES: raise ProgramBuilderError(f"{name!r}: unsupported dtype {dtype!r}")
        if mode not in ("auto", "field") and shape: raise ProgramBuilderError(f"{name!r}: only auto/field parameters have a shape")
        if shape_source and mode not in ("auto", "field"): raise ProgramBuilderError(f"{name!r}: shape_source requires an auto/field parameter")
        if shape_source and when is not None: raise ProgramBuilderError(f"{name!r}: a shape source cannot be conditional")
        self._params[name] = _ParamSpec(name, mode, dtype, value, tuple(shape), shape_source, when); return self

    def data(self, name, dtype, shape, *, lifetime="persistent", role=None, flat=True, shape_source=False, when=None, reset=None):
        """Declare data; ``when`` as for :meth:`param`; ``reset``: the value
        every entry takes at ``reset_data()`` (None: left as is)."""
        if not callable(dtype) and dtype not in _NP_DTYPES: raise ProgramBuilderError(f"{name!r}: unsupported dtype {dtype!r}")
        if lifetime not in ("persistent", "temp"): raise ProgramBuilderError(f"{name!r}: lifetime must be persistent or temp")
        if shape_source and lifetime == "temp": raise ProgramBuilderError(f"{name!r}: temp data cannot be a shape source")
        if shape_source and callable(shape):
            raise ProgramBuilderError(f"{name!r}: shape-source data cannot have a callable shape")
        if shape_source and when is not None: raise ProgramBuilderError(f"{name!r}: a shape source cannot be conditional")
        if reset is not None and lifetime == "temp": raise ProgramBuilderError(f"{name!r}: temp data has no reset value")
        normalized_shape = shape if callable(shape) else tuple(shape)
        self._data[name] = _DataSpec(name, dtype, normalized_shape, lifetime, role, flat, shape_source, when, reset); return self

    def structure(self, name, build, *, options=None, dims=None):
        """Declare a structure the Program builds and owns (a tree, a mesh).

        ``Program(be, ...)`` takes the ``options`` (name -> default,
        ``REQUIRED`` for none) out of its keyword arguments and calls
        ``build(be, pool, **options)`` with its pool, before resolving the
        config; the object is the config value ``name`` (bundles select it
        as a config) and the attribute ``name``; ``dims(obj)`` (None: no
        dims) gives a mapping of dims and configs it sets. ``close()``
        closes it after the data."""
        if name in self._config or name in self._structures: raise ProgramBuilderError(f"structure {name!r} already declared")
        self._structures[name] = _StructureSpec(name, build, dict(options or {}), dims)
        self._config[name] = _ConfigSpec(name, None, _REQUIRED); return self

    def transfer(self, structure, rules):
        """Append ``(data name, rule)`` pairs to what a change of
        ``structure`` moves, in that order; ``rule`` is passed to the
        structure as is, or, callable, called with the program first (to
        reach other arrays; None leaves the data out). See
        :meth:`Program.transfer_fields`."""
        self._transfers.setdefault(structure, []).extend((str(n), r) for n, r in rules); return self

    def bundle(self, name, structure, params, *, dims=(), config=()):
        self._bundles[name] = _BundleSpec(name, structure, params, tuple(dims), tuple(config)); return self

    def add(self, name, factory, *, bind="auto", alias=None):
        """Add a sequence. ``bind``: a mapping, a binding-plan callable, or
        ``"auto"``: an address ``... <bundle> <leaf>`` binds the bundle of
        that name, any other leaf ``X`` the program value ``alias.get(X, X)``
        or, failing that, its lower-case name."""
        if bind != "auto" and not isinstance(bind, dict) and not callable(bind):
            raise ProgramBuilderError(f"sequence {name!r}: bind must be a mapping, a declarative binding-plan callable or 'auto'")
        self._sequences[name] = _SeqSpec(name, factory, dict(bind) if isinstance(bind, dict) else bind, dict(alias or {})); return self

    def dispatch(self, name, *, on, cases):
        self._dispatch[name] = _DispatchSpec(name, on, dict(cases)); return self

    def pipeline(self, name, steps):
        """Expose an ordered composition of sequences/dispatches as one call."""
        self._pipelines[name] = _PipelineSpec(name, tuple(steps)); return self

    def freeze(self, bases=()):
        """The Program class of the recipe; ``bases``: classes it derives
        from ahead of the Program base (host methods of a feature program;
        their ``__init__`` reaches the Program one through ``super()``)."""
        dims = tuple(self._dims); dimset = set(dims); seen = {}
        for kind, names in (("dim", dims), ("param", self._params), ("data", self._data), ("bundle", self._bundles), ("sequence", self._sequences), ("dispatch", self._dispatch), ("pipeline", self._pipelines)):
            for name in names:
                if not name.isidentifier(): raise ProgramBuilderError(f"{kind} name {name!r} is not an identifier")
                if name in seen: raise ProgramBuilderError(f"name {name!r} declared twice ({seen[name]}, {kind})")
                seen[name] = kind
        for name in self._config:
            if not name.isidentifier(): raise ProgramBuilderError(f"config name {name!r} is not an identifier")
            if name in seen and seen[name] != "dim": raise ProgramBuilderError(f"name {name!r} declared twice ({seen[name]}, config)")
        for spec in list(self._params.values()) + list(self._data.values()):
            if callable(spec.shape):
                continue
            unknown = set().union(*(_axis_names(a) for a in spec.shape)) - dimset
            if unknown: raise ProgramBuilderError(f"{spec.name!r}: undeclared dims {sorted(unknown)}")
            if spec.shape_source and any(not isinstance(a, (Dim, int)) for a in spec.shape): raise ProgramBuilderError(f"{spec.name!r}: shape-source axes must be bare Dim or int")
        for spec in self._bundles.values():
            selected = set(spec.dims) | set(spec.config)
            if len(selected) != len(spec.dims) + len(spec.config): raise ProgramBuilderError(f"bundle {spec.name!r}: duplicate selected name")
            if set(spec.dims) - dimset or set(spec.config) - set(self._config): raise ProgramBuilderError(f"bundle {spec.name!r}: unknown dim/config selection")
        for spec in self._dispatch.values():
            if spec.on not in self._config or set(spec.cases.values()) - set(self._sequences): raise ProgramBuilderError(f"dispatch {spec.name!r}: invalid selector or case")
        options = {}
        for spec in self._structures.values():
            if not spec.name.isidentifier(): raise ProgramBuilderError(f"structure name {spec.name!r} is not an identifier")
            for o in spec.options:
                if o in seen or o in self._config or o in options: raise ProgramBuilderError(f"structure {spec.name!r}: option {o!r} is declared elsewhere")
                options[o] = spec.name
        for name, pairs in self._transfers.items():
            if name not in self._structures: raise ProgramBuilderError(f"transfer: unknown structure {name!r}")
            unknown = {n for n, _ in pairs} - set(self._data)
            if unknown: raise ProgramBuilderError(f"transfer {name!r}: unknown data {sorted(unknown)}")
        callable_names = set(self._sequences) | set(self._dispatch)
        for spec in self._pipelines.values():
            if not spec.steps: raise ProgramBuilderError(f"pipeline {spec.name!r}: steps are empty")
            unknown = set(spec.steps) - callable_names
            if unknown: raise ProgramBuilderError(f"pipeline {spec.name!r}: unknown steps {sorted(unknown)}")
        recipe = _Recipe(self._name, dims, dict(self._params), dict(self._data), dict(self._bundles), dict(self._sequences), dict(self._config), dict(self._dispatch), dict(self._pipelines),
                         dict(self._structures), {k: tuple(v) for k, v in self._transfers.items()})
        return type(self._name, tuple(bases) + (_Program,), {"_recipe": recipe})


class _Accessor:
    __slots__ = ("_prog", "_name", "_kind")
    def __init__(self, prog, name, kind): self._prog, self._name, self._kind = prog, name, kind
    def set(self, value):
        if self._kind == "const": raise ProgramError(f"{self._name!r} is a constant parameter and is immutable")
        if self._kind != "scalar": raise ProgramError(f"{self._name!r} is not a scalar parameter")
        self._prog._set_scalar(self._name, value)
    def read(self):
        self._prog._check_open()
        if self._kind not in ("const", "scalar"): raise ProgramError(f"{self._name!r} is not a scalar/constant parameter")
        return self._prog._read_scalar(self._name)
    def from_numpy(self, array):
        if self._kind not in ("field", "data"): raise ProgramError(f"{self._name!r} is not array storage")
        self._prog._set_array(self._name, array)
    def to_numpy(self):
        if self._kind not in ("field", "data"): raise ProgramError(f"{self._name!r} is not array storage")
        return self._prog._get_array(self._name)
    def adopt(self, array):
        if self._kind != "data": raise ProgramError(f"{self._name!r} is not persistent data")
        self._prog._adopt(self._name, array)
    @property
    def array(self):
        if self._kind == "field": return self._prog._field_handle(self._name).array
        return self._prog._handle(self._name).array
    @property
    def shape(self): return self._prog._host_shape(self._name)
    @property
    def dtype(self): return np.dtype(_NP_DTYPES[self._prog._dtype(self._name)])


class _SeqState:
    __slots__ = ("compiled", "bound", "temp_plan", "placeholders", "before", "after")
    def __init__(self): self.compiled = self.bound = None; self.temp_plan = []; self.placeholders = []; self.before = self.after = ""


class _BundleView(dict):
    """The mapping passed to an ``add`` factory.

    Normal mapping operations deliberately expose only frozen bundle Nodes, as
    promised by the public factory contract.  The two read-only helpers are
    for feature factories whose *structure* needs an already-owned Parameter
    (for example a host-loop counter); they do not bind anything and cannot
    expose raw backend arrays.
    """
    __slots__ = ("_program",)

    def __init__(self, program):
        super().__init__(program._bundles)
        self._program = program

    def param(self, name):
        try:
            return self._program._params[name]
        except KeyError as exc:
            raise ProgramError(f"no program parameter {name!r}") from exc

    def data(self, name):
        try:
            return self._program._data[name]
        except KeyError as exc:
            raise ProgramError(f"no persistent program data {name!r}") from exc

    def bundle_params(self, name):
        try:
            return dict(self._program._bundle_params[name])
        except KeyError as exc:
            raise ProgramError(f"no program bundle {name!r}") from exc


class _Program:
    _recipe: _Recipe
    def __init__(self, be, pool=None, *, graph_unroll=GRAPH_UNROLL, **options):
        self._be = require_backend(be); self._closed = False; self._owns_pool = pool is None
        self._graph_unroll = int(graph_unroll)
        self._extents = {}
        if pool is not None and not isinstance(pool, self._be.PoolCls): raise ProgramError(f"pool does not match {self._be.name!r}")
        self._pool = self._be.pool() if pool is None else pool
        self._structures = {}
        try:
            self._setup(self._build_structures(options))
        except BaseException:
            self._close_structures(); raise

    def _build_structures(self, options):
        for name, spec in self._recipe.structures.items():
            if name in options: raise ProgramError(f"structure {name!r} is built by the program, not passed")
            values = {}
            for o, default in spec.options.items():
                value = options.pop(o, default)
                if value is _REQUIRED: raise ProgramError(f"structure {name!r}: option {o!r} is required")
                values[o] = value
            obj = spec.build(self._be, self._pool, **values)
            self._structures[name] = obj; options[name] = obj
            for k, v in (dict(spec.dims(obj)) if spec.dims is not None else {}).items():
                if k in options: raise ProgramError(f"{k!r} is set by structure {name!r}")
                options[k] = v
        return options

    def _close_structures(self):
        for obj in reversed(tuple(self._structures.values())):
            try: obj.close()
            except Exception: pass
        self._structures.clear()

    def _setup(self, options):
        param_inputs = {n: options.pop(n) for n in tuple(options) if n in self._recipe.params}
        fixed = {n for n in param_inputs if self._recipe.params[n].mode != "auto"}
        if fixed: raise ProgramError(f"constructor parameters must be declared auto, got {sorted(fixed)}")
        self._config = self._resolve_config(options); self._dim_vals = {n: int(v) for n, v in self._config.items() if n in self._recipe.dims}
        live = lambda spec: spec.when is None or bool(spec.when(self._config))
        self._pspecs = {n: s for n, s in self._recipe.params.items() if live(s)}
        self._dspecs = {n: s for n, s in self._recipe.data.items() if live(s)}
        param_inputs = {n: v for n, v in param_inputs.items() if n in self._pspecs}
        self._param_modes = {}; self._param_initial = {}
        for name, spec in self._pspecs.items():
            if spec.mode == "auto" and name in param_inputs:
                value = np.asarray(param_inputs[name])
                mode = "const" if value.ndim == 0 else "field"
                if mode == "field" and not spec.shape:
                    raise ProgramError(f"{name!r}: an array requires a declared parameter shape")
                value = value.item() if mode == "const" else value
            else:
                mode, value = ("scalar", spec.value) if spec.mode == "auto" else (spec.mode, spec.value)
            self._param_modes[name] = mode; self._param_initial[name] = value
        self._params = {}; self._data = {}; self._data_dtypes = {}; self._bundles = {}; self._bundle_params = {}; self._owned_params = []; self._allocated = False
        self._pending_arrays = {}; self._pending_scalars = {}; self._states = {n: _SeqState() for n in self._recipe.sequences}
        self._install(); self._maybe_allocate()

    def _check_open(self):
        if self._closed: raise ProgramError("program is closed")
    def _resolve_config(self, supplied):
        extra = set(supplied) - set(self._recipe.config)
        if extra: raise ProgramError(f"unknown config {sorted(extra)}")
        out = {}
        for name, spec in self._recipe.config.items():
            value = supplied.get(name, spec.default)
            if value is _REQUIRED: raise ProgramError(f"config {name!r} is required")
            if spec.choices is not None and value not in spec.choices: raise ProgramError(f"config {name!r}={value!r} is invalid")
            out[name] = value
        return out
    def _install(self):
        # A name the class defines (a host-base property or method) keeps it;
        # accessor(name) reaches the parameter or data then.
        cls = type(self)
        for n in self._pspecs:
            if not hasattr(cls, n): object.__setattr__(self, n, _Accessor(self, n, self._param_modes[n]))
        for n, s in self._dspecs.items():
            if s.lifetime == "persistent" and s.role != "internal" and not hasattr(cls, n): object.__setattr__(self, n, _Accessor(self, n, "data"))
        for n in self._recipe.sequences:
            def _runner(n=1, _name=n):
                return self._run_sequence(_name, n)
            object.__setattr__(self, n, _runner)
        for n in self._recipe.dispatch:
            def _dispatcher(n=1, _name=n):
                return _Program.run(self, _name, n)
            object.__setattr__(self, n, _dispatcher)
        for n in self._recipe.pipelines:
            def _pipeline(n=1, _name=n):
                return _Program.run(self, _name, n)
            object.__setattr__(self, n, _pipeline)
    def __getattr__(self, name):
        if name in self._dim_vals: return self._dim_vals[name]
        if name in self._config: return self._config[name]
        if name in self._recipe.params or name in self._recipe.data:
            raise AttributeError(f"{name!r} is inactive in this configuration")
        raise AttributeError(name)
    def accessor(self, name):
        """The accessor of parameter or public persistent data ``name``,
        also when a host-base member of that name hides it."""
        if name in self._pspecs: return _Accessor(self, name, self._param_modes[name])
        s = self._dspecs.get(name)
        if s is not None and s.lifetime == "persistent" and s.role != "internal": return _Accessor(self, name, "data")
        raise ProgramError(f"no active parameter or public data {name!r}")
    def transfer_fields(self, structure):
        """``(flat array, rule)`` pairs of ``ProgramBuilder.transfer`` for
        ``structure``, active data only, in declared order, the callable
        rules called with the program (None: left out)."""
        if structure not in self._recipe.structures: raise ProgramError(f"no structure {structure!r}")
        flat = lambda a: a.reshape(-1) if hasattr(a, "reshape") else a
        pairs = [(n, r(self) if callable(r) else r) for n, r in self._recipe.transfers.get(structure, ())
                 if n in self._dspecs]
        return [(flat(self._handle(n).array), r) for n, r in pairs if r is not None]
    def get(self, name):
        if hasattr(self, name): return getattr(self, name)
        raise ProgramError(f"no public program member {name!r}")
    def _dtype(self, name):
        if name in self._pspecs: return self._pspecs[name].dtype
        if name not in self._data_dtypes:
            spec = self._dspecs[name]
            dtype = spec.dtype({**self._config, **self._dim_vals}) if callable(spec.dtype) else spec.dtype
            if dtype not in _NP_DTYPES: raise ProgramError(f"{name!r}: dtype selector returned unsupported dtype {dtype!r}")
            self._data_dtypes[name] = dtype
        return self._data_dtypes[name]
    def _spec(self, name): return self._pspecs.get(name) or self._dspecs.get(name)
    def _host_shape(self, name):
        self._check_open()
        if not self._allocated: raise ProgramError("shapes are unresolved")
        return _spec_shape(self._spec(name), self._config, self._dim_vals)
    def _device_shape(self, spec):
        shape = _spec_shape(spec, self._config, self._dim_vals)
        return (int(np.prod(shape)),) if spec.flat else shape
    def _bind_source_dims(self, name, arr):
        spec = self._spec(name)
        if callable(spec.shape):
            raise ProgramError(f"{name!r}: callable shape cannot bind dimensions")
        if len(arr.shape) != len(spec.shape): raise ProgramError(f"{name!r}: source rank mismatch")
        for axis, size in zip(spec.shape, arr.shape):
            if isinstance(axis, int):
                if size != axis: raise ProgramError(f"{name!r}: expected axis {axis}, got {size}")
            else:
                old = self._dim_vals.get(axis.name)
                if old is not None and old != size: raise ProgramError(f"dim {axis.name!r} conflicts ({old}, {size})")
                self._dim_vals[axis.name] = int(size)
    def _maybe_allocate(self):
        if not self._allocated and all(x in self._dim_vals for x in self._recipe.dims): self._allocate()
    def _allocate(self):
        for name, spec in self._recipe.bundles.items():
            selected = {x:self._dim_vals[x] for x in spec.dims}; selected.update({x:self._config[x] for x in spec.config})
            node = spec.structure(self._be, **selected)
            if not isinstance(node, Node): raise ProgramError(f"bundle {name!r} structure returned {type(node).__name__}, not Node")
            supplied = spec.params(self._be, self._pool, **selected); params = dict(supplied)
            self._bundles[name], self._bundle_params[name] = node, params
            if not isinstance(supplied, BorrowedParams): self._owned_params.extend(params.values())
        for name, spec in self._pspecs.items():
            mode = self._param_modes[name]
            logical_shape = _resolve_shape(spec.shape, self._dim_vals) if mode == "field" else ()
            shape = (int(np.prod(logical_shape)),) if mode == "field" else ()
            value = self._param_initial[name]
            value = value(self._dim_vals) if callable(value) else value
            if mode == "field":
                value = np.asarray(value)
                expected_dtype = np.dtype(_NP_DTYPES[spec.dtype])
                if value.ndim == 0:
                    value = np.full(shape, value.item(), dtype=expected_dtype)
                else:
                    if value.dtype != expected_dtype: raise ProgramError(f"{name!r}: dtype mismatch")
                    if tuple(value.shape) != logical_shape: raise ProgramError(f"{name!r}: expected shape {logical_shape}, got {tuple(value.shape)}")
                    value = value.reshape(-1)
            p = self._be.ParameterCls(name, dtype=spec.dtype, mode=mode, value=value, pool=self._pool, shape=shape)
            self._params[name] = p; self._owned_params.append(p)
        for name, spec in self._dspecs.items():
            if spec.lifetime == "persistent": self._data[name] = self._pool.get_data(self._be.dtypes[self._dtype(name)], self._device_shape(spec))
        self._allocated = True
        for name, arr in tuple(self._pending_arrays.items()): self._write_array(name, arr)
        self._pending_arrays.clear()
        for name, value in tuple(self._pending_scalars.items()): self._params[name].set(value)
        self._pending_scalars.clear()
    def _set_array(self, name, arr):
        self._check_open(); arr = np.asarray(arr)
        if arr.dtype != np.dtype(_NP_DTYPES[self._dtype(name)]): raise ProgramError(f"{name!r}: dtype mismatch")
        if self._spec(name).shape_source: self._bind_source_dims(name, arr); self._maybe_allocate()
        if not self._allocated: self._pending_arrays[name] = arr; return
        self._write_array(name, arr)
    def _write_array(self, name, arr):
        shape = self._host_shape(name)
        if tuple(arr.shape) != shape: raise ProgramError(f"{name!r}: expected shape {shape}, got {tuple(arr.shape)}")
        raw = arr.reshape(-1) if getattr(self._spec(name), "flat", True) else arr
        if name in self._params: self._params[name].set(raw)
        else: self._data[name].from_numpy(raw)
    def _get_array(self, name):
        self._check_open(); out = self._data[name].to_numpy() if name in self._data else self._params[name].handle().to_numpy()
        return out.reshape(self._host_shape(name)) if getattr(self._spec(name), "flat", True) else out
    def _handle(self, name):
        self._check_open()
        if name not in self._data: raise ProgramError(f"{name!r} is not persistent data")
        return self._data[name]
    def _field_handle(self, name):
        self._check_open()
        if not self._allocated: raise ProgramError(f"{name!r}: shapes are unresolved")
        return self._params[name].handle()
    def _set_scalar(self, name, value):
        self._check_open()
        if not self._allocated: self._pending_scalars[name] = value
        else: self._params[name].set(value)
    def _read_scalar(self, name):
        self._check_open()
        if not self._allocated:
            if self._param_modes[name] == "const" and not callable(self._param_initial[name]):
                return np.dtype(_NP_DTYPES[self._dtype(name)]).type(self._param_initial[name]).item()
            raise ProgramError("shapes are unresolved")
        return self._params[name].read()
    def _adopt(self, name, array):
        self._check_open()
        if not self._allocated: raise ProgramError("adopt requires resolved shapes")
        if any(s.compiled is not None for s in self._states.values()): raise ProgramError("adopt before compile; compiled objects retain bindings")
        h = self._be.wrap(array, owned=False); spec = self._dspecs[name]
        if h.dtype != self._dtype(name) or tuple(h.shape) != self._device_shape(spec): raise ProgramError(f"{name!r}: adopted buffer has incompatible dtype or shape")
        self._pool.release_data(self._data[name]); self._data[name] = h
    def _value(self, name):
        if isinstance(name, str) and name.endswith(".handle"):
            param_name = name[:-7]
            try:
                return self._params[param_name].handle()
            except KeyError as exc:
                raise ProgramError(f"bind map refers to unknown parameter {param_name!r}") from exc
        if name in self._params: return self._params[name]
        if name in self._data: return self._data[name]
        raise ProgramError(f"bind map refers to unknown program value {name!r}")
    def _bind_bundle(self, bound, root, name, used):
        try:
            actual = bound.root_at(root)
        except Exception:
            # A bundle's parameter may also be named directly when a feature
            # has deliberately collapsed its grid root with ``share(as_=...)``.
            # This is still an exact address, not a leaf-name heuristic.
            addr = tuple(root.split("."))
            params = self._bundle_params[name]
            if addr not in bound.addresses() or addr[-1] not in params:
                raise ProgramError(f"bundle bind {root!r}: not a root or a parameter leaf of bundle {name!r}")
            if addr in used: raise ProgramError(f"duplicate expanded target {root!r}")
            bound.bind(addr, params[addr[-1]])
            used.add(addr)
            return
        if actual is not self._bundles[name]: raise ProgramError(f"bundle bind {root!r} is not the program's {name!r} node")
        prefix = tuple(root.split(".")); params = self._bundle_params[name]
        # A bundle root may be re-rooted through share(as_=...) so its leaves
        # are not necessarily physically below ``root`` in addresses(): map
        # those collapsed paths back to their canonical bindable addresses.
        expanded = {addr for addr in bound.addresses() if addr[:len(prefix)] == prefix}
        expanded.update(canonical for source, canonical in bound._redirect.items() if source[:len(prefix)] == prefix)
        for addr in expanded:
            if addr in used: raise ProgramError(f"duplicate expanded target {'.'.join(addr)!r}")
            if addr[-1] not in params: raise ProgramError(f"bundle {name!r} lacks parameter {addr[-1]!r}")
            bound.bind(addr, params[addr[-1]]); used.add(addr)
    def _auto_plan(self, node, alias):
        """Bind map by convention (see ProgramBuilder.add)."""
        bound = node.build(); plan = {}
        try:
            for address in bound.addresses():
                target = ".".join(address)
                if len(address) >= 2 and address[-2] in self._bundles:
                    plan[target] = address[-2]; continue
                name = alias.get(address[-1], address[-1])
                for cand in (name, name.lower()):
                    if cand in self._pspecs or cand in self._dspecs:
                        plan[target] = cand; break
            return plan
        finally:
            bound.close()
    def _ensure_compiled(self, name):
        self._check_open(); state = self._states[name]
        if state.compiled is not None: return
        if not self._allocated: raise ProgramError("shapes are unresolved")
        spec = self._recipe.sequences[name]
        # Factories receive resolved dimensions alongside user configuration.
        factory_config = {**self._config, **self._dim_vals}
        node = spec.factory(self._be, _BundleView(self), factory_config)
        if not isinstance(node, Node): raise ProgramError(f"sequence {name!r} factory must return a frozen Node")
        if spec.bind == "auto": bindings = self._auto_plan(node, spec.alias)
        else: bindings = spec.bind(node, self._be) if callable(spec.bind) else spec.bind
        if not isinstance(bindings, dict):
            raise ProgramError(f"sequence {name!r}: binding plan returned {type(bindings).__name__}, expected dict")
        bound = node.build(); state.before = bound.inspect(); used = set(); temp_addrs = {}; temp_placeholders = {}
        try:
            for target, value_name in bindings.items():
                if value_name in self._bundles: self._bind_bundle(bound, target, value_name, used); continue
                addr = tuple(target.split("."))
                if addr in used: raise ProgramError(f"duplicate bind target {target!r}")
                data = self._dspecs.get(value_name)
                if data is not None and data.lifetime == "temp":
                    placeholder = temp_placeholders.get(value_name)
                    if placeholder is None:
                        placeholder = self._pool.get_data(self._be.dtypes[self._dtype(value_name)], self._device_shape(data))
                        temp_placeholders[value_name] = placeholder
                    bound.bind(addr, placeholder)
                    temp_addrs.setdefault(value_name, []).append(addr)
                else:
                    bound.bind(addr, self._value(value_name))
                used.add(addr)
            if bound.unmet(): raise ProgramError(f"sequence {name!r} has unmet bindings:\n{bound.inspect()}")
            for temp_name, addrs in temp_addrs.items():
                state.placeholders.append(temp_placeholders[temp_name]); state.temp_plan.append((temp_name, addrs))
            state.after = bound.inspect()
            state.compiled = bound.compile() if isinstance(node, FrozenHostBlock) else bound.compile(self._be)
            state.bound = bound
            for extent, count in self._extents.items():
                if extent in getattr(state.compiled, "extent_names", ()):
                    state.compiled.set_extent(extent, count)
        except Exception:
            bound.close()
            for h in state.placeholders: self._pool.release_data(h)
            state.placeholders.clear(); state.temp_plan.clear(); raise
    def _run_sequence(self, name, n=1):
        self._ensure_compiled(name); state = self._states[name]; acquired = []
        try:
            for (temp, addrs), placeholder in zip(state.temp_plan, state.placeholders):
                data = self._dspecs[temp]; h = self._pool.get_data(self._be.dtypes[self._dtype(temp)], self._device_shape(data)); acquired.append(h)
                for addr in addrs: state.compiled.swap(addr, h)
            if isinstance(state.compiled, CompiledRoutine): state.compiled.run(n, unroll=self._graph_unroll)
            else:
                for _ in range(max(0, int(n))): state.compiled()
        finally:
            for (_temp, addrs), placeholder in zip(state.temp_plan, state.placeholders):
                for addr in addrs: state.compiled.swap(addr, placeholder)
            for h in acquired: self._pool.release_data(h)
        return state.compiled
    def set_extent(self, name, count):
        """Set run-time extent ``name`` (``core.context.extent``) to
        ``count`` entries in every compiled sequence launching over it, and
        in the sequences compiled later."""
        self._check_open()
        for state in self._states.values():
            if state.compiled is not None and name in getattr(state.compiled, "extent_names", ()):
                state.compiled.set_extent(name, count)
        self._extents[name] = int(count)
    def reset_data(self):
        """Fill every live persistent data with its declared ``reset`` value
        (``ProgramBuilder.data``); data without one keep their content."""
        self._check_open()
        if not self._allocated: raise ProgramError("shapes are unresolved")
        for name, spec in self._dspecs.items():
            if spec.lifetime == "persistent" and spec.reset is not None:
                self._data[name].array.fill(spec.reset)
    def read_sequence(self, name, outputs, inputs=None):
        """Run sequence ``name`` once with fresh temporary data (those named
        in ``inputs``, a name -> array mapping, filled first) and return the
        temporaries named in ``outputs`` as numpy arrays of their host shape,
        read before they go back to the pool."""
        self._ensure_compiled(name); state = self._states[name]; acquired = {}
        try:
            for temp, addrs in state.temp_plan:
                h = self._pool.get_data(self._be.dtypes[self._dtype(temp)], self._device_shape(self._dspecs[temp])); acquired[temp] = h
                for addr in addrs: state.compiled.swap(addr, h)
            for temp, array in (inputs or {}).items():
                if temp not in acquired: raise ProgramError(f"{temp!r} is not a temporary of sequence {name!r}")
                acquired[temp].from_numpy(np.ascontiguousarray(array).reshape(-1))
            missing = [k for k in outputs if k not in acquired]
            if missing: raise ProgramError(f"{missing} are not temporaries of sequence {name!r}")
            state.compiled()
            return tuple(acquired[k].to_numpy().reshape(self._host_shape(k)) for k in outputs)
        finally:
            for (_temp, addrs), placeholder in zip(state.temp_plan, state.placeholders):
                for addr in addrs: state.compiled.swap(addr, placeholder)
            for h in acquired.values(): self._pool.release_data(h)
    def run(self, name, n=1):
        if name in self._recipe.sequences: return self._run_sequence(name, n)
        if name in self._recipe.dispatch:
            d = self._recipe.dispatch[name]; return self._run_sequence(d.cases[self._config[d.on]], n)
        if name in self._recipe.pipelines:
            result = None
            for _ in range(max(0, int(n))):
                for step in self._recipe.pipelines[name].steps:
                    result = _Program.run(self, step)
            return result
        raise ProgramError(f"unknown sequence {name!r}")
    def compile(self):
        self._check_open()
        if not self._allocated: raise ProgramError("shapes are unresolved")
        for name in self._states: self._ensure_compiled(name)
    def inspect(self): return "\n\n".join(f"[{n}]\n{s.after or s.before or '(not built)'}" for n, s in self._states.items())
    def describe(self): return f"{self._recipe.name}: config={list(self._recipe.config)}, params={list(self._recipe.params)}, data={list(self._recipe.data)}, bundles={list(self._recipe.bundles)}, sequences={list(self._recipe.sequences)}, pipelines={list(self._recipe.pipelines)}"
    def state(self):
        self._check_open()
        if not self._allocated: raise ProgramError("shapes are unresolved")
        return {
            "schema": self._recipe.name, "version": 1,
            "dims": dict(self._dim_vals),
            "params": {
                n: (self._read_scalar(n) if self._param_modes[n] == "scalar"
                    else self._get_array(n))
                for n in self._pspecs if self._param_modes[n] != "const"
            },
            "data": {n:self._get_array(n) for n,s in self._dspecs.items() if s.lifetime == "persistent"},
        }
    def load_state(self, payload):
        self._check_open()
        if payload.get("schema") != self._recipe.name or payload.get("version") != 1: raise ProgramError("state schema/version mismatch")
        if payload.get("dims") != self._dim_vals: raise ProgramError("state dimensions do not match this program")
        expected_data = {n for n, s in self._dspecs.items() if s.lifetime == "persistent"}
        expected_params = {n for n in self._pspecs if self._param_modes[n] != "const"}
        if (set(payload.get("data", ())) != expected_data
                or set(payload.get("params", ())) != expected_params):
            raise ProgramError("state names do not match this program")
        checked = []
        for n, arr in payload.get("data", {}).items():
            arr = np.asarray(arr)
            if n not in self._dspecs or arr.dtype != np.dtype(_NP_DTYPES[self._dtype(n)]) or tuple(arr.shape) != self._host_shape(n): raise ProgramError(f"invalid state data {n!r}")
            checked.append((n, arr))
        checked_fields = []
        for n, value in payload.get("params", {}).items():
            if self._param_modes[n] == "field":
                arr = np.asarray(value)
                if arr.dtype != np.dtype(_NP_DTYPES[self._dtype(n)]) or tuple(arr.shape) != self._host_shape(n): raise ProgramError(f"invalid state parameter field {n!r}")
                checked_fields.append((n, arr))
            elif np.asarray(value).ndim != 0:
                raise ProgramError(f"invalid scalar state parameter {n!r}")
        for n, arr in checked: self._write_array(n, arr)
        for n, arr in checked_fields: self._write_array(n, arr)
        for n, value in payload.get("params", {}).items():
            if self._param_modes[n] == "scalar": self._params[n].set(value)
    def close(self):
        if self._closed: return
        self._closed = True
        for state in self._states.values():
            if state.compiled is not None and hasattr(state.compiled, "close"): state.compiled.close()
            if state.bound is not None: state.bound.close()
            for h in state.placeholders:
                try: self._pool.release_data(h)
                except Exception: pass
        for p in self._owned_params:
            try: p.destroy()
            except Exception: pass
        for h in self._data.values():
            try: self._pool.release_data(h)
            except Exception:
                try: h.destroy()
                except Exception: pass
        self._params.clear(); self._data.clear()
        self._close_structures()
        if self._owns_pool:
            try: self._pool.clear_all(force=True)
            except Exception: pass
    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
    def __repr__(self): return f"{type(self).__name__}(backend={self._be.name!r}, {'closed' if self._closed else 'open'})"
