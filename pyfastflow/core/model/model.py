"""Models: classes that own their parameters, data, groups and sequences.

A model is a subclass of ``Model`` declaring what it holds in the
classmethod ``declare(cls, d)``; a subclass extends its base through
``super().declare(d)`` and may redeclare a name of the same kind (a config
default, a parameter value). Declarations on ``d``:

``d.dim(name)``
    A size, set at construction or by a shape source.
``d.config(name, *, choices=None, default=REQUIRED)``
    A construction option (a dim may also be a config).
``d.param(name, mode, dtype, *, value=0, shape=(), shape_source=False, when=None)``
    A ``Parameter``. ``mode`` const | scalar | field | auto: an ``auto``
    parameter given a scalar at construction is const, given an array a
    field (it needs ``shape``), not given a scalar holding ``value``. Only
    ``auto`` parameters are construction arguments. ``value`` may be
    ``fn(dims)``.
``d.data(name, dtype, shape, *, lifetime="persistent", role=None, flat=True, shape_source=False, when=None, reset=None)``
    A device array. ``dtype`` and ``shape`` may be ``fn(config)``; a
    shape is a tuple of ``Dim``, ints, their products and sums. ``temp``
    data are taken from the pool for each run of a sequence. ``role``
    "internal" hides it from attribute access. ``reset``: its value at
    ``reset_data()``.
``d.group(name, build, params)``
    A ``Group`` recipe ``build(be, **config)`` and its parameters
    ``params(be, pool, **config)`` (a ``BorrowedParams`` is not destroyed
    with the model), built once the dims are known; leaves named in the
    group under a part named ``name`` read these parameters.
``d.structure(name, build, *, options=None, dims=None)``
    An object the model builds and owns (a tree, a mesh): ``build(be,
    pool, **options)`` with ``options`` (name -> default, ``REQUIRED``)
    taken from the construction arguments, before the config resolves; it
    is the config value and the attribute ``name``; ``dims(obj)`` gives
    dims and configs it sets; closed with the model.
``d.transfer(structure, rules)``
    ``(data name, rule)`` pairs a change of ``structure`` moves
    (``transfer_fields``); a callable rule is called with the model.
``d.sequence(name, factory, *, alias=None)``
    ``factory(be, view, config)`` returning a ``Kernel`` or ``Sequence``,
    compiled on first use against the model's namespace: a name resolves to
    the group parameter (``Namespace``), else ``alias.get(X, X)`` or its
    lower case among the live parameters and data. ``view[g]`` is the
    group recipe ``g``, ``view.param(n)`` / ``view.data(n)`` /
    ``view.group_params(g)`` owned values; ``config`` includes the dims.
    The model gets a method ``name(n=1)`` running it ``n`` times.

``when(config) -> bool`` keeps a parameter or data out of the
configurations it is false in. Every declared name is one flat namespace
(dims and configs may share a name); clashes raise when the class is
created.

``Model(be, pool=None, *, graph_unroll=GRAPH_UNROLL, **arguments)``: the
arguments are the configs, dims, structure options and ``auto``
parameters. Parameters and public persistent data are attributes (unless
the class defines that name; ``accessor(name)`` then) with ``set`` /
``read`` (const, scalar) and ``from_numpy`` / ``to_numpy`` / ``array`` /
``shape`` / ``dtype`` / ``adopt`` (arrays); dims and configs read as
attributes. Storage is allocated once every dim is known.

Author: B.G (11/2026)
"""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..context.backends import require_backend
from ..context.slot import ProgramBuilderError, ProgramError
from .compile import Namespace
from .recipe import Group, Helper, Kernel
from .sequence import Sequence, compile_sequence

_NP_DTYPES = {"i32": np.int32, "i64": np.int64, "f32": np.float32, "f64": np.float64,
              "u8": np.uint8, "u32": np.uint32}
REQUIRED = object()
"""Default of a config or structure option that must be given."""
GRAPH_UNROLL = 64
"""Runs per captured graph of a device-only sequence (``CompiledSequence.run``)."""


class Dim:
    """A named symbolic size."""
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
    __slots__ = ("terms",)
    def __init__(self, terms):
        self.terms = tuple(x for t in terms for x in (t.terms if isinstance(t, _Sum) else (t,)))
    def __add__(self, other): return _Sum(self.terms + (other,))
    def __radd__(self, other): return _Sum((other,) + self.terms)
    def __repr__(self): return " + ".join(repr(x) for x in self.terms)


def _axis_names(axis):
    if isinstance(axis, Dim): return {axis.name}
    if isinstance(axis, _Prod): return set().union(*(_axis_names(x) for x in axis.factors))
    if isinstance(axis, _Sum): return set().union(*(_axis_names(x) for x in axis.terms))
    if isinstance(axis, int): return set()
    raise ProgramBuilderError(f"shape axis must be a Dim, product, sum or int; got {type(axis).__name__}")


def _axis(axis, dims):
    if isinstance(axis, Dim): return int(dims[axis.name])
    if isinstance(axis, _Prod): return int(np.prod([_axis(x, dims) for x in axis.factors]))
    if isinstance(axis, _Sum): return sum(_axis(x, dims) for x in axis.terms)
    if isinstance(axis, int): return axis
    raise ProgramError(f"invalid shape axis {axis!r}")


class BorrowedParams(dict):
    """Group parameters owned by the caller: bound by a model, never destroyed by it."""


@dataclass(frozen=True)
class _Param:
    name: str; mode: str; dtype: str; value: Any; shape: tuple; shape_source: bool; when: Any


@dataclass(frozen=True)
class _Data:
    name: str; dtype: Any; shape: Any; lifetime: str; role: Any; flat: bool; shape_source: bool; when: Any; reset: Any


@dataclass(frozen=True)
class _Config:
    name: str; choices: Any; default: Any


@dataclass(frozen=True)
class _Structure:
    name: str; build: Callable; options: dict; dims: Any


class Declarations:
    """What ``Model.declare`` fills (module docstring)."""

    def __init__(self, name):
        self.name = name
        self._dims, self._config, self._params, self._data = [], {}, {}, {}
        self._groups, self._structures, self._transfers, self._sequences = {}, {}, {}, {}

    def dim(self, name):
        if name not in self._dims: self._dims.append(name)
        return self

    def config(self, name, *, choices=None, default=REQUIRED):
        choices = tuple(choices) if choices is not None else None
        if choices is not None and default is not REQUIRED and default not in choices:
            raise ProgramBuilderError(f"config {name!r}: default {default!r} is not among {list(choices)}")
        self._config[name] = _Config(name, choices, default); return self

    def param(self, name, mode, dtype, *, value=0, shape=(), shape_source=False, when=None):
        if mode not in ("auto", "const", "scalar", "field"): raise ProgramBuilderError(f"{name!r}: invalid parameter mode {mode!r}")
        if dtype not in _NP_DTYPES: raise ProgramBuilderError(f"{name!r}: unsupported dtype {dtype!r}")
        if mode not in ("auto", "field") and shape: raise ProgramBuilderError(f"{name!r}: only auto/field parameters have a shape")
        if shape_source and mode not in ("auto", "field"): raise ProgramBuilderError(f"{name!r}: shape_source requires an auto/field parameter")
        if shape_source and when is not None: raise ProgramBuilderError(f"{name!r}: a shape source cannot be conditional")
        self._params[name] = _Param(name, mode, dtype, value, tuple(shape), shape_source, when); return self

    def data(self, name, dtype, shape, *, lifetime="persistent", role=None, flat=True, shape_source=False, when=None, reset=None):
        if not callable(dtype) and dtype not in _NP_DTYPES: raise ProgramBuilderError(f"{name!r}: unsupported dtype {dtype!r}")
        if lifetime not in ("persistent", "temp"): raise ProgramBuilderError(f"{name!r}: lifetime must be persistent or temp")
        if shape_source and (lifetime == "temp" or callable(shape) or when is not None):
            raise ProgramBuilderError(f"{name!r}: a shape source is persistent, unconditional, with a fixed shape")
        if reset is not None and lifetime == "temp": raise ProgramBuilderError(f"{name!r}: temp data has no reset value")
        self._data[name] = _Data(name, dtype, shape if callable(shape) else tuple(shape), lifetime, role, flat,
                                shape_source, when, reset); return self

    def group(self, name, build, params):
        self._groups[name] = (build, params); return self

    def structure(self, name, build, *, options=None, dims=None):
        self._structures[name] = _Structure(name, build, dict(options or {}), dims)
        self._config[name] = _Config(name, None, REQUIRED); return self

    def transfer(self, structure, rules):
        self._transfers.setdefault(structure, []).extend((str(n), r) for n, r in rules); return self

    def sequence(self, name, factory, *, alias=None):
        self._sequences[name] = (factory, dict(alias or {})); return self

    def check(self):
        """Raise on a clash, an undeclared dim or a malformed reference."""
        seen = {}
        for kind, names in (("dim", self._dims), ("param", self._params), ("data", self._data),
                            ("group", self._groups), ("sequence", self._sequences)):
            for name in names:
                if not name.isidentifier(): raise ProgramBuilderError(f"{kind} name {name!r} is not an identifier")
                if name in seen: raise ProgramBuilderError(f"name {name!r} declared twice ({seen[name]}, {kind})")
                seen[name] = kind
        for name in self._config:
            if not name.isidentifier(): raise ProgramBuilderError(f"config name {name!r} is not an identifier")
            if seen.get(name, "dim") != "dim": raise ProgramBuilderError(f"name {name!r} declared twice ({seen[name]}, config)")
        for spec in list(self._params.values()) + list(self._data.values()):
            if callable(spec.shape): continue
            unknown = set().union(*(_axis_names(a) for a in spec.shape)) - set(self._dims)
            if unknown: raise ProgramBuilderError(f"{spec.name!r}: undeclared dims {sorted(unknown)}")
            if spec.shape_source and any(not isinstance(a, (Dim, int)) for a in spec.shape):
                raise ProgramBuilderError(f"{spec.name!r}: shape-source axes must be bare Dim or int")
        options = set()
        for spec in self._structures.values():
            for o in spec.options:
                if o in seen or o in self._config or o in options:
                    raise ProgramBuilderError(f"structure {spec.name!r}: option {o!r} is declared elsewhere")
                options.add(o)
        for name, pairs in self._transfers.items():
            if name not in self._structures: raise ProgramBuilderError(f"transfer: unknown structure {name!r}")
            unknown = {n for n, _ in pairs} - set(self._data)
            if unknown: raise ProgramBuilderError(f"transfer {name!r}: unknown data {sorted(unknown)}")


class _Accessor:
    __slots__ = ("_m", "_name", "_kind")
    def __init__(self, model, name, kind): self._m, self._name, self._kind = model, name, kind
    def set(self, value):
        if self._kind != "scalar": raise ProgramError(f"{self._name!r} is a {self._kind}, not a scalar parameter")
        self._m._set_scalar(self._name, value)
    def read(self):
        if self._kind not in ("const", "scalar"): raise ProgramError(f"{self._name!r} is not a scalar/constant parameter")
        return self._m._read_scalar(self._name)
    def from_numpy(self, array):
        if self._kind not in ("field", "data"): raise ProgramError(f"{self._name!r} is not array storage")
        self._m._set_array(self._name, array)
    def to_numpy(self):
        if self._kind not in ("field", "data"): raise ProgramError(f"{self._name!r} is not array storage")
        return self._m._get_array(self._name)
    def adopt(self, array):
        if self._kind != "data": raise ProgramError(f"{self._name!r} is not persistent data")
        self._m._adopt(self._name, array)
    @property
    def array(self):
        if self._kind == "field": return self._m._allocated_or_raise()._params[self._name].handle().array
        return self._m._handle(self._name).array
    @property
    def shape(self): return self._m._host_shape(self._name)
    @property
    def dtype(self): return np.dtype(_NP_DTYPES[self._m._dtype(self._name)])


class _View(dict):
    """The groups mapping a sequence factory receives (``Declarations.sequence``)."""
    __slots__ = ("_m",)
    def __init__(self, model):
        super().__init__({n: g[0] for n, g in model._groups.items()}); self._m = model
    def param(self, name):
        if name not in self._m._params: raise ProgramError(f"no model parameter {name!r}")
        return self._m._params[name]
    def data(self, name):
        if name not in self._m._data: raise ProgramError(f"no persistent model data {name!r}")
        return self._m._data[name]
    def group_params(self, name):
        if name not in self._m._groups: raise ProgramError(f"no model group {name!r}")
        return dict(self._m._groups[name][1])


class _Values:
    """The live parameters and data of a model as a mapping; a temp data
    resolves to a placeholder of the sequence being compiled."""
    def __init__(self, model, temps): self._m, self._temps = model, temps
    def __contains__(self, name):
        m = self._m
        if name.endswith(".handle"): return name[:-7] in m._params
        return name in m._params or name in m._data or name in m._temp_specs
    def __getitem__(self, name):
        m = self._m
        if name.endswith(".handle"): return m._params[name[:-7]].handle()
        if name in m._params: return m._params[name]
        if name in m._data: return m._data[name]
        if name not in self._temps: self._temps[name] = m._take(name)
        return self._temps[name]


class _Compiled:
    __slots__ = ("seq", "placeholders")
    def __init__(self, seq, placeholders): self.seq, self.placeholders = seq, placeholders


class Model:
    """Base of every model (module docstring)."""

    _decl: Declarations = None

    @classmethod
    def declare(cls, d):
        """Fill ``d``; subclasses call ``super().declare(d)`` first."""

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        d = Declarations(cls.__name__)
        cls.declare(d)
        d.check()
        cls._decl = d

    def __init__(self, be, pool=None, *, graph_unroll=GRAPH_UNROLL, **arguments):
        self._be = require_backend(be); self._closed = False; self._owns_pool = pool is None
        self._graph_unroll = int(graph_unroll); self._extents = {}; self._structures = {}
        if pool is not None and not isinstance(pool, self._be.PoolCls): raise ProgramError(f"pool does not match {self._be.name!r}")
        self._pool = self._be.pool() if pool is None else pool
        try:
            self._setup(self._build_structures(arguments))
        except BaseException:
            self._close_structures(); raise

    # -------------------------------------------------------------- setup

    def _build_structures(self, arguments):
        for name, spec in self._decl._structures.items():
            if name in arguments: raise ProgramError(f"structure {name!r} is built by the model, not passed")
            values = {}
            for o, default in spec.options.items():
                value = arguments.pop(o, default)
                if value is REQUIRED: raise ProgramError(f"structure {name!r}: option {o!r} is required")
                values[o] = value
            obj = spec.build(self._be, self._pool, **values)
            self._structures[name] = obj; arguments[name] = obj
            for k, v in (dict(spec.dims(obj)) if spec.dims is not None else {}).items():
                if k in arguments: raise ProgramError(f"{k!r} is set by structure {name!r}")
                arguments[k] = v
        return arguments

    def _close_structures(self):
        for obj in reversed(tuple(self._structures.values())):
            try: obj.close()
            except Exception: pass
        self._structures.clear()

    def _setup(self, arguments):
        d = self._decl
        inputs = {n: arguments.pop(n) for n in tuple(arguments) if n in d._params}
        fixed = sorted(n for n in inputs if d._params[n].mode != "auto")
        if fixed: raise ProgramError(f"construction parameters must be declared auto, got {fixed}")
        extra = set(arguments) - set(d._config)
        if extra: raise ProgramError(f"unknown config {sorted(extra)}")
        self._config = {}
        for name, spec in d._config.items():
            value = arguments.get(name, spec.default)
            if value is REQUIRED: raise ProgramError(f"config {name!r} is required")
            if spec.choices is not None and value not in spec.choices: raise ProgramError(f"config {name!r}={value!r} is invalid")
            self._config[name] = value
        self._dim_vals = {n: int(v) for n, v in self._config.items() if n in d._dims}
        live = lambda spec: spec.when is None or bool(spec.when(self._config))
        self._pspecs = {n: s for n, s in d._params.items() if live(s)}
        self._dspecs = {n: s for n, s in d._data.items() if live(s) and s.lifetime == "persistent"}
        self._temp_specs = {n: s for n, s in d._data.items() if live(s) and s.lifetime == "temp"}
        self._modes, self._initial = {}, {}
        for name, spec in self._pspecs.items():
            if spec.mode == "auto" and name in inputs:
                value = np.asarray(inputs[name])
                mode = "const" if value.ndim == 0 else "field"
                if mode == "field" and not spec.shape: raise ProgramError(f"{name!r}: an array requires a declared parameter shape")
                value = value.item() if mode == "const" else value
            else:
                mode, value = ("scalar" if spec.mode == "auto" else spec.mode), spec.value
            self._modes[name], self._initial[name] = mode, value
        self._params, self._data, self._dtypes, self._groups, self._owned = {}, {}, {}, {}, []
        self._allocated = False; self._pending_arrays, self._pending_scalars = {}, {}
        self._compiled = {}
        cls = type(self)
        for n in self._pspecs:
            if not hasattr(cls, n): object.__setattr__(self, n, _Accessor(self, n, self._modes[n]))
        for n, s in self._dspecs.items():
            if s.role != "internal" and not hasattr(cls, n): object.__setattr__(self, n, _Accessor(self, n, "data"))
        for n in d._sequences:
            object.__setattr__(self, n, lambda times=1, _n=n: Model.run(self, _n, times))
        self._maybe_allocate()

    def __getattr__(self, name):
        if name.startswith("_"): raise AttributeError(name)
        if name in self._dim_vals: return self._dim_vals[name]
        if name in self._config: return self._config[name]
        if name in self._decl._params or name in self._decl._data: raise AttributeError(f"{name!r} is inactive in this configuration")
        raise AttributeError(name)

    # -------------------------------------------------------------- storage

    def _check_open(self):
        if self._closed: raise ProgramError("model is closed")

    def _allocated_or_raise(self):
        self._check_open()
        if not self._allocated: raise ProgramError("shapes are unresolved")
        return self

    def _dtype(self, name):
        if name in self._pspecs: return self._pspecs[name].dtype
        if name not in self._dtypes:
            spec = self._dspecs.get(name) or self._temp_specs[name]
            dtype = spec.dtype({**self._config, **self._dim_vals}) if callable(spec.dtype) else spec.dtype
            if dtype not in _NP_DTYPES: raise ProgramError(f"{name!r}: dtype selector returned unsupported dtype {dtype!r}")
            self._dtypes[name] = dtype
        return self._dtypes[name]

    def _spec(self, name): return self._pspecs.get(name) or self._dspecs.get(name) or self._temp_specs.get(name)

    def _shape(self, spec):
        shape = spec.shape({**self._config, **self._dim_vals}) if callable(spec.shape) else spec.shape
        return tuple(_axis(a, self._dim_vals) for a in shape)

    def _host_shape(self, name):
        self._allocated_or_raise(); return self._shape(self._spec(name))

    def _device_shape(self, spec):
        shape = self._shape(spec)
        return (int(np.prod(shape)),) if spec.flat else shape

    def _take(self, name):
        """A pool buffer for temp data ``name``."""
        return self._pool.get_data(self._be.dtypes[self._dtype(name)], self._device_shape(self._temp_specs[name]))

    def _maybe_allocate(self):
        if not self._allocated and all(x in self._dim_vals for x in self._decl._dims): self._allocate()

    def _allocate(self):
        cfg = {**self._config, **self._dim_vals}
        for name, (build, params) in self._decl._groups.items():
            node = build(self._be, **cfg)
            if not isinstance(node, (Group, Helper)): raise ProgramError(f"group {name!r} build returned {type(node).__name__}")
            supplied = params(self._be, self._pool, **cfg)
            self._groups[name] = (node, dict(supplied))
            if not isinstance(supplied, BorrowedParams): self._owned.extend(supplied.values())
        for name, spec in self._pspecs.items():
            mode, value = self._modes[name], self._initial[name]
            value = value(self._dim_vals) if callable(value) else value
            shape = ()
            if mode == "field":
                logical = tuple(_axis(a, self._dim_vals) for a in spec.shape)
                shape = (int(np.prod(logical)),)
                value, dtype = np.asarray(value), np.dtype(_NP_DTYPES[spec.dtype])
                if value.ndim == 0:
                    value = np.full(shape, value.item(), dtype=dtype)
                else:
                    if value.dtype != dtype: raise ProgramError(f"{name!r}: dtype mismatch")
                    if tuple(value.shape) != logical: raise ProgramError(f"{name!r}: expected shape {logical}, got {tuple(value.shape)}")
                    value = value.reshape(-1)
            p = self._be.ParameterCls(name, dtype=spec.dtype, mode=mode, value=value, pool=self._pool, shape=shape)
            self._params[name] = p; self._owned.append(p)
        for name, spec in self._dspecs.items():
            self._data[name] = self._pool.get_data(self._be.dtypes[self._dtype(name)], self._device_shape(spec))
        self._allocated = True
        for name, arr in tuple(self._pending_arrays.items()): self._write_array(name, arr)
        for name, value in tuple(self._pending_scalars.items()): self._params[name].set(value)
        self._pending_arrays.clear(); self._pending_scalars.clear()

    def _bind_source_dims(self, name, arr):
        spec = self._spec(name)
        if len(arr.shape) != len(spec.shape): raise ProgramError(f"{name!r}: source rank mismatch")
        for axis, size in zip(spec.shape, arr.shape):
            if isinstance(axis, int):
                if size != axis: raise ProgramError(f"{name!r}: expected axis {axis}, got {size}")
                continue
            old = self._dim_vals.get(axis.name)
            if old is not None and old != size: raise ProgramError(f"dim {axis.name!r} conflicts ({old}, {size})")
            self._dim_vals[axis.name] = int(size)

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
        self._check_open()
        out = self._data[name].to_numpy() if name in self._data else self._params[name].handle().to_numpy()
        return out.reshape(self._host_shape(name)) if getattr(self._spec(name), "flat", True) else out

    def _handle(self, name):
        self._check_open()
        if name not in self._data: raise ProgramError(f"{name!r} is not persistent data")
        return self._data[name]

    def _set_scalar(self, name, value):
        self._check_open()
        if not self._allocated: self._pending_scalars[name] = value
        else: self._params[name].set(value)

    def _read_scalar(self, name):
        self._check_open()
        if not self._allocated:
            if self._modes[name] == "const" and not callable(self._initial[name]):
                return np.dtype(_NP_DTYPES[self._dtype(name)]).type(self._initial[name]).item()
            raise ProgramError("shapes are unresolved")
        return self._params[name].read()

    def _adopt(self, name, array):
        self._allocated_or_raise()
        if self._compiled: raise ProgramError("adopt before the first run; compiled sequences hold their buffers")
        h = self._be.wrap(array, owned=False); spec = self._dspecs[name]
        if h.dtype != self._dtype(name) or tuple(h.shape) != self._device_shape(spec):
            raise ProgramError(f"{name!r}: adopted buffer has incompatible dtype or shape")
        self._pool.release_data(self._data[name]); self._data[name] = h

    # -------------------------------------------------------------- sequences

    def _sequence(self, name):
        self._allocated_or_raise()
        state = self._compiled.get(name)
        if state is not None: return state
        if name not in self._decl._sequences: raise ProgramError(f"unknown sequence {name!r}")
        factory, alias = self._decl._sequences[name]
        recipe = factory(self._be, _View(self), {**self._config, **self._dim_vals})
        if not isinstance(recipe, (Kernel, Sequence)): raise ProgramError(f"sequence {name!r}: factory returned {type(recipe).__name__}")
        temps = {}
        ns = Namespace(_Values(self, temps), {g: p for g, (_, p) in self._groups.items()}, alias)
        try:
            seq = compile_sequence(recipe, self._be, ns)
        except BaseException:
            for h in temps.values(): self._pool.release_data(h)
            raise
        for extent, count in self._extents.items(): seq.set_extent(extent, count)
        state = self._compiled[name] = _Compiled(seq, temps)
        return state

    def _fresh_temps(self, state):
        taken = {}
        for name in state.placeholders:
            taken[name] = h = self._take(name)
            state.seq.swap(name, h)
        return taken

    def _restore_temps(self, state, taken):
        for name, h in taken.items():
            state.seq.swap(name, state.placeholders[name]); self._pool.release_data(h)

    def run(self, name, n=1):
        """Run sequence ``name`` ``n`` times, with fresh temp data; returns its compiled sequence."""
        state = self._sequence(name); taken = {}
        try:
            taken = self._fresh_temps(state)
            state.seq.run(n, unroll=self._graph_unroll)
        finally:
            self._restore_temps(state, taken)
        return state.seq

    def read_sequence(self, name, outputs, inputs=None):
        """Run sequence ``name`` once with fresh temp data (``inputs``, name
        -> array, written first) and return the temp data ``outputs`` as
        numpy arrays of their host shape."""
        state = self._sequence(name); taken = {}
        try:
            taken = self._fresh_temps(state)
            for temp, array in (inputs or {}).items():
                if temp not in taken: raise ProgramError(f"{temp!r} is not a temp data of sequence {name!r}")
                taken[temp].from_numpy(np.ascontiguousarray(array).reshape(-1))
            missing = [k for k in outputs if k not in taken]
            if missing: raise ProgramError(f"{missing} are not temp data of sequence {name!r}")
            state.seq()
            return tuple(taken[k].to_numpy().reshape(self._shape(self._temp_specs[k])) for k in outputs)
        finally:
            self._restore_temps(state, taken)

    def compile(self):
        """Compile every sequence now."""
        for name in self._decl._sequences: self._sequence(name)

    def set_extent(self, name, count):
        """Set run-time extent ``name`` in every compiled sequence and those compiled later."""
        self._check_open()
        for state in self._compiled.values(): state.seq.set_extent(name, count)
        self._extents[name] = int(count)

    # -------------------------------------------------------------- state

    def accessor(self, name):
        """The accessor of a parameter or public persistent data, also when a class member hides it."""
        if name in self._pspecs: return _Accessor(self, name, self._modes[name])
        s = self._dspecs.get(name)
        if s is not None and s.role != "internal": return _Accessor(self, name, "data")
        raise ProgramError(f"no active parameter or public data {name!r}")

    def get(self, name):
        if hasattr(self, name): return getattr(self, name)
        raise ProgramError(f"no public model member {name!r}")

    def transfer_fields(self, structure):
        """``(flat array, rule)`` pairs of ``Declarations.transfer`` for ``structure``, live data only."""
        if structure not in self._decl._structures: raise ProgramError(f"no structure {structure!r}")
        flat = lambda a: a.reshape(-1) if hasattr(a, "reshape") else a
        pairs = [(n, r(self) if callable(r) else r) for n, r in self._decl._transfers.get(structure, ()) if n in self._dspecs]
        return [(flat(self._handle(n).array), r) for n, r in pairs if r is not None]

    def reset_data(self):
        """Fill every live persistent data with its declared ``reset`` value."""
        self._allocated_or_raise()
        for name, spec in self._dspecs.items():
            if spec.reset is not None: self._data[name].array.fill(spec.reset)

    def state(self):
        self._allocated_or_raise()
        return {"schema": self._decl.name, "version": 1, "dims": dict(self._dim_vals),
                "params": {n: (self._read_scalar(n) if self._modes[n] == "scalar" else self._get_array(n))
                           for n in self._pspecs if self._modes[n] != "const"},
                "data": {n: self._get_array(n) for n in self._dspecs}}

    def load_state(self, payload):
        self._allocated_or_raise()
        if payload.get("schema") != self._decl.name or payload.get("version") != 1: raise ProgramError("state schema/version mismatch")
        if payload.get("dims") != self._dim_vals: raise ProgramError("state dimensions do not match this model")
        params = {n for n in self._pspecs if self._modes[n] != "const"}
        if set(payload.get("data", ())) != set(self._dspecs) or set(payload.get("params", ())) != params:
            raise ProgramError("state names do not match this model")
        arrays = []
        for n, arr in list(payload["data"].items()) + [(n, v) for n, v in payload["params"].items() if self._modes[n] == "field"]:
            arr = np.asarray(arr)
            if arr.dtype != np.dtype(_NP_DTYPES[self._dtype(n)]) or tuple(arr.shape) != self._host_shape(n):
                raise ProgramError(f"invalid state value {n!r}")
            arrays.append((n, arr))
        for n, v in payload["params"].items():
            if self._modes[n] == "scalar" and np.asarray(v).ndim != 0: raise ProgramError(f"invalid scalar state parameter {n!r}")
        for n, arr in arrays: self._write_array(n, arr)
        for n, v in payload["params"].items():
            if self._modes[n] == "scalar": self._params[n].set(v)

    def inspect(self):
        """The kernels and data keys of every compiled sequence."""
        return "\n".join(f"[{n}] " + ", ".join(f"{k.name}({', '.join(map(str, k.keys))})" for k in s.seq.kernels)
                         for n, s in self._compiled.items())

    def close(self):
        if self._closed: return
        self._closed = True
        for state in self._compiled.values():
            state.seq.close()
            for h in state.placeholders.values():
                try: self._pool.release_data(h)
                except Exception: pass
        for p in self._owned:
            try: p.destroy()
            except Exception: pass
        for h in self._data.values():
            try: self._pool.release_data(h)
            except Exception:
                try: h.destroy()
                except Exception: pass
        self._params.clear(); self._data.clear(); self._compiled.clear()
        self._close_structures()
        if self._owns_pool:
            try: self._pool.clear_all(force=True)
            except Exception: pass

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()
    def __repr__(self): return f"{type(self).__name__}(backend={self._be.name!r}, {'closed' if self._closed else 'open'})"


__all__ = ["BorrowedParams", "Declarations", "Dim", "GRAPH_UNROLL", "Model", "REQUIRED"]
