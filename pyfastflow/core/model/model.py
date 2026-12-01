"""Models: classes that own their parameters, data, groups and sequences.

A model is a subclass of ``Model`` declaring what it holds in the
classmethod ``declare(cls, d)``; a subclass extends its base through
``super().declare(d)`` and may redeclare a name of the same kind (a config
default, a parameter value). Declarations on ``d``:

``d.dim(name)``
    A size, given at construction or set by a shape source.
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
    data are taken from the pool for each run of a sequence and returned
    after it; between runs the compiled kernels hold a one-element
    placeholder of the same dtype. ``role`` "internal" hides it from
    attribute access. ``reset``: its value at ``reset_data()``.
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
``d.sequence(name, factory, *, alias=None, when=None)``
    ``factory(be, view, config)`` returning a ``Kernel`` or ``Sequence``,
    compiled on first use against the model's namespace: a name resolves to
    the group parameter (``Namespace``), else ``alias.get(X, X)`` or its
    lower case among the live parameters and data. ``view[g]`` is the
    group recipe ``g``, ``view.param(n)`` / ``view.data(n)`` /
    ``view.group_params(g)`` owned values; ``config`` includes the dims.
    The model gets a method ``name(n=1)`` running it ``n`` times. A
    sequence compiles once per model; ``compile()`` compiles every active
    one at once, their cupy modules built together. A host step of it reading a temp
    data (``ns[name]``) gets the buffer of the current run.
``d.pipeline(name, steps)``
    The declared sequences and pipelines ``steps`` (names) run in order, as
    the method ``name(n=1)``; a sequence in several pipelines is one compiled
    sequence, and temp data has one placeholder per model.
``d.dispatch(name, on, cases)``
    The method ``name(n=1)`` running ``cases[config[on]]``, a declared
    sequence, pipeline or dispatch; it may be a pipeline step.

``when(config) -> bool`` keeps a parameter, data or sequence out of the
configurations it is false in (a sequence's ``when`` also sees the dims):
an inactive sequence (or a pipeline or dispatch running one) raises when
run, and ``compile()`` skips it. Every declared name is one flat namespace
(dims and configs may share a name); clashes raise when the class is
created, as does a sequence, pipeline or dispatch named like an attribute
of the class (``close``, ``state``, a method of the subclass) other than
``run``: a runnable named ``run`` replaces ``model.run`` on the instance,
and ``Model.run(model, name, n)`` stays the generic call.

``Model(be, pool=None, *, graph_unroll=GRAPH_UNROLL, **arguments)``: the
arguments are the configs, dims, structure options and ``auto``
parameters. ``model.config`` is the read-only mapping of the configs (dims
included), ``model.handle(name)`` the DataHandle of a persistent data,
``model.read_array(name)`` a numpy copy of a field parameter or data in its
host shape (also for ``role="internal"`` data). Parameters and public persistent data are attributes (unless
the class defines that name; ``accessor(name)`` then; ``parameter_names()``
the active ones, in declaration order) with ``set`` /
``read`` (const, scalar) and ``from_numpy`` / ``to_numpy`` / ``array`` /
``shape`` / ``dtype`` / ``adopt`` (arrays); dims and configs read as
attributes. Storage is allocated once every dim is known.
``Model.describe()`` (a classmethod) lists what a class declares; the
class's ``__signature__`` (``help``, ``inspect.signature``) lists the
constructor arguments. ``model.resolved(name)`` tells how every name the
kernels of a runnable read resolved, ``model.last_trip_counts(name)`` the
iterations of its loops on the last call.

Author: B.G (11/2026)
"""

import inspect
from types import MappingProxyType
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..context.backends import _ForeignDataHandle, require_backend
from ..context.dtypes import NP_TYPES
from ..context.errors import DeclarationError, ProgramError
from .compile import CompileError, Namespace
from .recipe import Group, Helper, Kernel
from .sequence import CompiledSequence, Sequence, _rebase, compile_sequence

_NP_DTYPES = NP_TYPES
REQUIRED = object()
"""Default of a config or structure option that must be given."""
GRAPH_UNROLL = 64
"""Runs per captured graph of a device-only sequence (``CompiledSequence.run``)."""


# ---------------------------------------------------------------- shapes


class Dim:
    """A named symbolic size."""

    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __mul__(self, other):
        return _Prod((self, other))

    def __rmul__(self, other):
        return _Prod((other, self))

    def __add__(self, other):
        return _Sum((self, other))

    def __radd__(self, other):
        return _Sum((other, self))

    def __repr__(self):
        return f"Dim({self.name!r})"


class _Prod:
    """A product of dims and ints."""

    __slots__ = ("factors",)

    def __init__(self, factors):
        self.factors = tuple(x for f in factors for x in (f.factors if isinstance(f, _Prod) else (f,)))

    def __mul__(self, other):
        return _Prod(self.factors + (other,))

    def __rmul__(self, other):
        return _Prod((other,) + self.factors)

    def __repr__(self):
        return " * ".join(repr(x) for x in self.factors)


class _Sum:
    """A sum of dims, ints and products."""

    __slots__ = ("terms",)

    def __init__(self, terms):
        self.terms = tuple(x for t in terms for x in (t.terms if isinstance(t, _Sum) else (t,)))

    def __add__(self, other):
        return _Sum(self.terms + (other,))

    def __radd__(self, other):
        return _Sum((other,) + self.terms)

    def __repr__(self):
        return " + ".join(repr(x) for x in self.terms)


def _axis_names(axis):
    """The dim names an axis expression uses."""
    if isinstance(axis, Dim):
        return {axis.name}
    if isinstance(axis, _Prod):
        return set().union(*(_axis_names(x) for x in axis.factors))
    if isinstance(axis, _Sum):
        return set().union(*(_axis_names(x) for x in axis.terms))
    if isinstance(axis, int):
        return set()
    raise DeclarationError(f"shape axis must be a Dim, product, sum or int; got {type(axis).__name__}")


def _axis(axis, dims):
    """The size of an axis expression for the dim values ``dims``."""
    if isinstance(axis, Dim):
        return int(dims[axis.name])
    if isinstance(axis, _Prod):
        return int(np.prod([_axis(x, dims) for x in axis.factors]))
    if isinstance(axis, _Sum):
        return sum(_axis(x, dims) for x in axis.terms)
    if isinstance(axis, int):
        return axis
    raise ProgramError(f"invalid shape axis {axis!r}")


class BorrowedParams(dict):
    """Group parameters owned by the caller: bound by a model, never destroyed by it."""


# ---------------------------------------------------------------- declarations


@dataclass(frozen=True)
class _Param:
    name: str
    mode: str
    dtype: str
    value: Any
    shape: tuple
    shape_source: bool
    when: Any


@dataclass(frozen=True)
class _Data:
    name: str
    dtype: Any
    shape: Any
    lifetime: str
    role: Any
    flat: bool
    shape_source: bool
    when: Any
    reset: Any


@dataclass(frozen=True)
class _Config:
    name: str
    choices: Any
    default: Any


@dataclass(frozen=True)
class _Structure:
    name: str
    build: Callable
    options: dict
    dims: Any


class Declarations:
    """What ``Model.declare`` fills (module docstring)."""

    def __init__(self, name):
        self.name = name
        self._dims = []
        self._config = {}
        self._params = {}
        self._data = {}
        self._groups = {}
        self._structures = {}
        self._transfers = {}
        self._sequences = {}
        self._pipelines = {}
        self._dispatches = {}
        self._order = []  # pipelines and dispatches, in declaration order

    def dim(self, name):
        if name not in self._dims:
            self._dims.append(name)
        return self

    def config(self, name, *, choices=None, default=REQUIRED):
        choices = tuple(choices) if choices is not None else None
        if choices is not None and default is not REQUIRED and default not in choices:
            raise DeclarationError(f"config {name!r}: default {default!r} is not among {list(choices)}")
        self._config[name] = _Config(name, choices, default)
        return self

    def param(self, name, mode, dtype, *, value=0, shape=(), shape_source=False, when=None):
        if mode not in ("auto", "const", "scalar", "field"):
            raise DeclarationError(f"{name!r}: invalid parameter mode {mode!r}")
        if dtype not in _NP_DTYPES:
            raise DeclarationError(f"{name!r}: unsupported dtype {dtype!r}")
        if mode not in ("auto", "field") and shape:
            raise DeclarationError(f"{name!r}: only auto/field parameters have a shape")
        if shape_source and mode not in ("auto", "field"):
            raise DeclarationError(f"{name!r}: shape_source requires an auto/field parameter")
        if shape_source and when is not None:
            raise DeclarationError(f"{name!r}: a shape source cannot be conditional")
        self._params[name] = _Param(name, mode, dtype, value, tuple(shape), shape_source, when)
        return self

    def data(self, name, dtype, shape, *, lifetime="persistent", role=None, flat=True, shape_source=False,
             when=None, reset=None):
        if not callable(dtype) and dtype not in _NP_DTYPES:
            raise DeclarationError(f"{name!r}: unsupported dtype {dtype!r}")
        if lifetime not in ("persistent", "temp"):
            raise DeclarationError(f"{name!r}: lifetime must be persistent or temp")
        if shape_source and (lifetime == "temp" or callable(shape) or when is not None):
            raise DeclarationError(f"{name!r}: a shape source is persistent, unconditional, with a fixed shape")
        if reset is not None and lifetime == "temp":
            raise DeclarationError(f"{name!r}: temp data has no reset value")
        self._data[name] = _Data(name, dtype, shape if callable(shape) else tuple(shape), lifetime, role, flat,
                                 shape_source, when, reset)
        return self

    def group(self, name, build, params):
        self._groups[name] = (build, params)
        return self

    def structure(self, name, build, *, options=None, dims=None):
        self._structures[name] = _Structure(name, build, dict(options or {}), dims)
        self._config[name] = _Config(name, None, REQUIRED)
        return self

    def transfer(self, structure, rules):
        self._transfers.setdefault(structure, []).extend((str(n), r) for n, r in rules)
        return self

    def sequence(self, name, factory, *, alias=None, when=None):
        self._sequences[name] = (factory, dict(alias or {}), when)
        return self

    def pipeline(self, name, steps):
        self._pipelines[name] = tuple(steps)
        self._order.append(name)
        return self

    def dispatch(self, name, on, cases):
        self._dispatches[name] = (on, dict(cases))
        self._order.append(name)
        return self

    def check(self, cls=None):
        """Raise on a clash, an undeclared dim, a malformed reference or a
        runnable name hiding an attribute of ``cls``."""
        seen = {}
        for kind, names in (("dim", self._dims), ("param", self._params), ("data", self._data),
                            ("group", self._groups), ("sequence", self._sequences),
                            ("pipeline", self._pipelines), ("dispatch", self._dispatches)):
            for name in names:
                if not name.isidentifier():
                    raise DeclarationError(f"{kind} name {name!r} is not an identifier")
                if name in seen:
                    raise DeclarationError(f"name {name!r} declared twice ({seen[name]}, {kind})")
                seen[name] = kind
        for name in self._config:
            if not name.isidentifier():
                raise DeclarationError(f"config name {name!r} is not an identifier")
            if seen.get(name, "dim") != "dim":
                raise DeclarationError(f"name {name!r} declared twice ({seen[name]}, config)")
        if cls is not None:
            for name in (*self._sequences, *self._order):
                if name != "run" and hasattr(cls, name):
                    raise DeclarationError(f"{self._decl_kind(name)} {name!r} would hide the attribute "
                                           f"{cls.__name__}.{name}")
        for spec in list(self._params.values()) + list(self._data.values()):
            if callable(spec.shape):
                continue
            unknown = set().union(*(_axis_names(a) for a in spec.shape)) - set(self._dims)
            if unknown:
                raise DeclarationError(f"{spec.name!r}: undeclared dims {sorted(unknown)}")
            if spec.shape_source and any(not isinstance(a, (Dim, int)) for a in spec.shape):
                raise DeclarationError(f"{spec.name!r}: shape-source axes must be bare Dim or int")
        declared = set(self._sequences)
        for name in self._order:
            if name in self._pipelines:
                steps = self._pipelines[name]
                unknown = [s for s in steps if s not in declared]
                if unknown or not steps:
                    raise DeclarationError(f"pipeline {name!r}: steps {unknown} are not sequences or earlier "
                                           f"pipelines/dispatches")
            else:
                on, cases = self._dispatches[name]
                unknown = [s for s in cases.values() if s not in declared]
                if on not in self._config or unknown:
                    raise DeclarationError(f"dispatch {name!r}: config {on!r} or cases {unknown} undeclared")
            declared.add(name)
        options = set()
        for spec in self._structures.values():
            for o in spec.options:
                if o in seen or o in self._config or o in options:
                    raise DeclarationError(f"structure {spec.name!r}: option {o!r} is declared elsewhere")
                options.add(o)
        for name, pairs in self._transfers.items():
            if name not in self._structures:
                raise DeclarationError(f"transfer: unknown structure {name!r}")
            unknown = {n for n, _ in pairs} - set(self._data)
            if unknown:
                raise DeclarationError(f"transfer {name!r}: unknown data {sorted(unknown)}")

    def _decl_kind(self, name):
        if name in self._sequences:
            return "sequence"
        return "pipeline" if name in self._pipelines else "dispatch"

    def signature(self):
        """The ``inspect.Signature`` of the constructor: ``be``, ``pool``,
        ``graph_unroll``, then keyword-only the configs (their default, none
        when required), the dims that are not configs (default None: set by
        a shape source), the structure options and the ``auto`` parameters
        (their ``value``)."""
        P = inspect.Parameter

        def default(value):
            return P.empty if value is REQUIRED else value

        params = [P("be", P.POSITIONAL_OR_KEYWORD), P("pool", P.POSITIONAL_OR_KEYWORD, default=None),
                  P("graph_unroll", P.KEYWORD_ONLY, default=GRAPH_UNROLL)]
        names = {"be", "pool", "graph_unroll"}

        def add(name, value):
            if name not in names:
                names.add(name)
                params.append(P(name, P.KEYWORD_ONLY, default=value))

        for c in self._config.values():
            if c.name not in self._structures:
                add(c.name, default(c.default))
        for name in self._dims:
            add(name, None)
        for spec in self._structures.values():
            for o, value in spec.options.items():
                add(o, default(value))
        for spec in self._params.values():
            if spec.mode == "auto":
                add(spec.name, None if callable(spec.value) else spec.value)
        return inspect.Signature(params)

    def describe(self):
        """A text listing of every declaration."""
        def default(value):
            return "required" if value is REQUIRED else repr(value)

        def shape(value):
            return "fn(config)" if callable(value) else "(" + ", ".join(
                a.name if isinstance(a, Dim) else repr(a) for a in value) + (",)" if len(value) == 1 else ")")

        lines = [f"{self.name}"]
        if self._dims:
            lines.append("  dims: " + ", ".join(self._dims))
        for c in self._config.values():
            if c.name in self._structures:
                continue
            choices = f" choices={list(c.choices)}" if c.choices is not None else ""
            lines.append(f"  config {c.name}: default={default(c.default)}{choices}")
        for s in self._structures.values():
            opts = ", ".join(f"{o}={default(v)}" for o, v in s.options.items())
            lines.append(f"  structure {s.name}({opts})")
        for p in self._params.values():
            extra = f" shape={shape(p.shape)}" if p.shape else ""
            value = "fn(dims)" if callable(p.value) else repr(p.value)
            when = " conditional" if p.when is not None else ""
            lines.append(f"  param {p.name}: {p.mode} {p.dtype} value={value}{extra}{when}")
        for d in self._data.values():
            dtype = "fn(config)" if callable(d.dtype) else d.dtype
            role = f" role={d.role}" if d.role is not None else ""
            when = " conditional" if d.when is not None else ""
            source = " shape_source" if d.shape_source else ""
            lines.append(f"  data {d.name}: {d.lifetime} {dtype} {shape(d.shape)}{role}{source}{when}")
        for g in self._groups:
            lines.append(f"  group {g}")
        for s, (_, _, when) in self._sequences.items():
            lines.append(f"  sequence {s}(){' conditional' if when is not None else ''}")
        for name in self._order:
            if name in self._pipelines:
                lines.append(f"  pipeline {name}(): {' -> '.join(self._pipelines[name])}")
            else:
                on, cases = self._dispatches[name]
                lines.append(f"  dispatch {name}() on {on}: {cases}")
        return "\n".join(lines)


# ---------------------------------------------------------------- host-facing views


class _Accessor:
    """The attribute of one parameter or persistent data of a model."""

    __slots__ = ("_m", "_name", "_kind")

    def __init__(self, model, name, kind):
        self._m, self._name, self._kind = model, name, kind

    def set(self, value):
        """Write a scalar parameter."""
        if self._kind != "scalar":
            raise ProgramError(f"{self._name!r} is a {self._kind}, not a scalar parameter")
        self._m._set_scalar(self._name, value)

    def read(self):
        """Read a const or scalar parameter on the host."""
        if self._kind not in ("const", "scalar"):
            raise ProgramError(f"{self._name!r} is not a scalar/constant parameter")
        return self._m._read_scalar(self._name)

    def from_numpy(self, array):
        """Write a field parameter or data from a numpy array of its host shape and dtype."""
        if self._kind not in ("field", "data"):
            raise ProgramError(f"{self._name!r} is not array storage")
        self._m._set_array(self._name, array)

    def to_numpy(self):
        """A numpy copy of a field parameter or data, in its host shape."""
        if self._kind not in ("field", "data"):
            raise ProgramError(f"{self._name!r} is not array storage")
        return self._m.read_array(self._name)

    def adopt(self, array):
        """Use caller-owned backend storage for this data (before the first run)."""
        if self._kind != "data":
            raise ProgramError(f"{self._name!r} is not persistent data")
        self._m._adopt(self._name, array)

    @property
    def array(self):
        """The backend array."""
        if self._kind == "field":
            return self._m._allocated_or_raise()._params[self._name].handle().array
        return self._m.handle(self._name).array

    @property
    def shape(self):
        """The host shape."""
        return self._m._host_shape(self._name)

    @property
    def dtype(self):
        """The numpy dtype."""
        return np.dtype(_NP_DTYPES[self._m._dtype(self._name)])


class _View(dict):
    """The groups mapping a sequence factory receives (``Declarations.sequence``)."""

    __slots__ = ("_m",)

    def __init__(self, model):
        super().__init__({n: g[0] for n, g in model._groups.items()})
        self._m = model

    def param(self, name):
        if name not in self._m._params:
            raise ProgramError(f"no model parameter {name!r}")
        return self._m._params[name]

    def data(self, name):
        if name not in self._m._data:
            raise ProgramError(f"no persistent model data {name!r}")
        return self._m._data[name]

    def group_params(self, name):
        if name not in self._m._groups:
            raise ProgramError(f"no model group {name!r}")
        return dict(self._m._groups[name][1])


class _Values:
    """The live parameters and data of a model as a mapping. A temp data
    resolves to the buffer of the current run, else to its placeholder (the
    temp names read are kept in ``used``)."""

    def __init__(self, model, used):
        self._m, self._used = model, used

    def __contains__(self, name):
        m = self._m
        return name in m._params or name in m._data or name in m._temp_specs

    def __getitem__(self, name):
        m = self._m
        if name in m._params:
            return m._params[name]
        if name in m._data:
            return m._data[name]
        if name in m._live_temps:
            return m._live_temps[name]
        if name not in m._temps:
            m._temps[name] = m._take(name, placeholder=True)
        self._used.add(name)
        return m._temps[name]


class _Compiled:
    """A compiled sequence and the placeholders of the temp data it reads."""

    __slots__ = ("seq", "placeholders")

    def __init__(self, seq, placeholders):
        self.seq, self.placeholders = seq, placeholders


# ---------------------------------------------------------------- model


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
        d.check(cls)
        cls._decl = d
        cls.__signature__ = d.signature()

    @classmethod
    def describe(cls):
        """A text listing of the class's declarations: dims, configs,
        structures, parameters, data, groups, sequences, pipelines and
        dispatches."""
        if cls._decl is None:
            return f"{cls.__name__}: no declarations"
        return cls._decl.describe()

    def __init__(self, be, pool=None, *, graph_unroll=GRAPH_UNROLL, **arguments):
        self._be = require_backend(be)
        self._closed = False
        self._owns_pool = pool is None
        self._graph_unroll = int(graph_unroll)
        self._extents = {}
        self._structures = {}
        if pool is not None and not isinstance(pool, self._be.PoolCls):
            raise ProgramError(f"pool does not match {self._be.name!r}")
        self._pool = self._be.pool() if pool is None else pool
        try:
            self._setup(self._build_structures(arguments))
        except BaseException:
            self._close_structures()
            raise

    # -------------------------------------------------------------- setup

    def _build_structures(self, arguments):
        for name, spec in self._decl._structures.items():
            if name in arguments:
                raise ProgramError(f"structure {name!r} is built by the model, not passed")
            values = {}
            for o, default in spec.options.items():
                value = arguments.pop(o, default)
                if value is REQUIRED:
                    raise ProgramError(f"structure {name!r}: option {o!r} is required")
                values[o] = value
            obj = spec.build(self._be, self._pool, **values)
            self._structures[name] = obj
            arguments[name] = obj
            for k, v in (dict(spec.dims(obj)) if spec.dims is not None else {}).items():
                if k in arguments:
                    raise ProgramError(f"{k!r} is set by structure {name!r}")
                arguments[k] = v
        return arguments

    def _close_structures(self, errors=None):
        """Close the structures; failures go to ``errors`` (ignored when None:
        a constructor that failed is already raising)."""
        for obj in reversed(tuple(self._structures.values())):
            try:
                obj.close()
            except Exception as exc:  # noqa: BLE001
                if errors is not None:
                    errors.append(exc)
        self._structures.clear()

    def _setup(self, arguments):
        d = self._decl
        inputs = {n: arguments.pop(n) for n in tuple(arguments) if n in d._params}
        fixed = sorted(n for n in inputs if d._params[n].mode != "auto")
        if fixed:
            raise ProgramError(f"construction parameters must be declared auto, got {fixed}")
        extra = set(arguments) - set(d._config) - set(d._dims)
        if extra:
            raise ProgramError(f"unknown argument(s) {sorted(extra)}; {type(self).__name__}.describe() lists "
                               f"the declarations")
        self._config = {}
        for name, spec in d._config.items():
            value = arguments.get(name, spec.default)
            if value is REQUIRED:
                raise ProgramError(f"config {name!r} is required")
            if spec.choices is not None and value not in spec.choices:
                raise ProgramError(f"config {name!r}={value!r} is not one of {list(spec.choices)}")
            self._config[name] = value
        self._dim_vals = {n: int(v) for n, v in self._config.items() if n in d._dims}
        self._dim_vals.update({n: int(arguments[n]) for n in d._dims if n in arguments and n not in d._config})

        def live(spec):
            return spec.when is None or bool(spec.when(self._config))

        self._pspecs = {n: s for n, s in d._params.items() if live(s)}
        self._dspecs = {n: s for n, s in d._data.items() if live(s) and s.lifetime == "persistent"}
        self._temp_specs = {n: s for n, s in d._data.items() if live(s) and s.lifetime == "temp"}
        self._modes, self._initial = {}, {}
        for name, spec in self._pspecs.items():
            if spec.mode == "auto" and name in inputs:
                value = np.asarray(inputs[name])
                mode = "const" if value.ndim == 0 else "field"
                if mode == "field" and not spec.shape:
                    raise ProgramError(f"{name!r}: an array requires a declared parameter shape")
                value = value.item() if mode == "const" else value
            else:
                mode, value = ("scalar" if spec.mode == "auto" else spec.mode), spec.value
            self._modes[name], self._initial[name] = mode, value
        self._params, self._data, self._dtypes, self._groups, self._owned = {}, {}, {}, {}, []
        self._allocated = False
        self._pending_arrays, self._pending_scalars = {}, {}
        self._compiled = {}
        self._temps = {}       # temp name -> placeholder handle the compiled kernels hold between runs
        self._live_temps = {}  # temp name -> buffer of the current run
        cls = type(self)
        for n in self._pspecs:
            if not hasattr(cls, n):
                object.__setattr__(self, n, _Accessor(self, n, self._modes[n]))
        for n, s in self._dspecs.items():
            if s.role != "internal" and not hasattr(cls, n):
                object.__setattr__(self, n, _Accessor(self, n, "data"))
        for n in (*d._sequences, *d._order):
            object.__setattr__(self, n, lambda n=1, _name=n: Model.run(self, _name, n))
        self._maybe_allocate()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._dim_vals:
            return self._dim_vals[name]
        if name in self._config:
            return self._config[name]
        if name in self._decl._params or name in self._decl._data:
            raise AttributeError(f"{name!r} is inactive in this configuration")
        raise AttributeError(name)

    @property
    def config(self):
        """The configs of this model (dims included), read-only."""
        return MappingProxyType(self._config)

    # -------------------------------------------------------------- storage

    def _check_open(self):
        if self._closed:
            raise ProgramError("model is closed")

    def _allocated_or_raise(self):
        self._check_open()
        if not self._allocated:
            missing = [x for x in self._decl._dims if x not in self._dim_vals]
            raise ProgramError(f"shapes are unresolved: dims {missing} are not set")
        return self

    def _dtype(self, name):
        if name in self._pspecs:
            return self._pspecs[name].dtype
        if name not in self._dtypes:
            spec = self._dspecs.get(name) or self._temp_specs[name]
            dtype = spec.dtype({**self._config, **self._dim_vals}) if callable(spec.dtype) else spec.dtype
            if dtype not in _NP_DTYPES:
                raise ProgramError(f"{name!r}: dtype selector returned unsupported dtype {dtype!r}")
            self._dtypes[name] = dtype
        return self._dtypes[name]

    def _spec(self, name):
        return self._pspecs.get(name) or self._dspecs.get(name) or self._temp_specs.get(name)

    def _shape(self, spec):
        shape = spec.shape({**self._config, **self._dim_vals}) if callable(spec.shape) else spec.shape
        return tuple(_axis(a, self._dim_vals) for a in shape)

    def _host_shape(self, name):
        self._allocated_or_raise()
        return self._shape(self._spec(name))

    def _device_shape(self, spec):
        shape = self._shape(spec)
        return (int(np.prod(shape)),) if spec.flat else shape

    def _take(self, name, placeholder=False):
        """A pool buffer for temp data ``name``; a placeholder has one element per axis."""
        spec = self._temp_specs[name]
        shape = self._device_shape(spec)
        if placeholder:
            shape = (1,) * len(shape)
        return self._pool.get_data(self._be.dtypes[self._dtype(name)], shape)

    def _maybe_allocate(self):
        if not self._allocated and all(x in self._dim_vals for x in self._decl._dims):
            self._allocate()

    def _allocate(self):
        cfg = {**self._config, **self._dim_vals}
        for name, (build, params) in self._decl._groups.items():
            node = build(self._be, **cfg)
            if not isinstance(node, (Group, Helper)):
                raise ProgramError(f"group {name!r} build returned {type(node).__name__}")
            supplied = params(self._be, self._pool, **cfg)
            self._groups[name] = (node, dict(supplied))
            if not isinstance(supplied, BorrowedParams):
                self._owned.extend(supplied.values())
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
                    if value.dtype != dtype:
                        raise ProgramError(f"{name!r}: expected dtype {dtype}, got {value.dtype}")
                    if tuple(value.shape) != logical:
                        raise ProgramError(f"{name!r}: expected shape {logical}, got {tuple(value.shape)}")
                    value = value.reshape(-1)
            p = self._be.ParameterCls(name, dtype=spec.dtype, mode=mode, value=value, pool=self._pool, shape=shape)
            self._params[name] = p
            self._owned.append(p)
        for name, spec in self._dspecs.items():
            self._data[name] = self._pool.get_data(self._be.dtypes[self._dtype(name)], self._device_shape(spec))
        self._allocated = True
        for name, arr in tuple(self._pending_arrays.items()):
            self._write_array(name, arr)
        for name, value in tuple(self._pending_scalars.items()):
            self._params[name].set(value)
        self._pending_arrays.clear()
        self._pending_scalars.clear()

    def _bind_source_dims(self, name, arr):
        spec = self._spec(name)
        if len(arr.shape) != len(spec.shape):
            raise ProgramError(f"{name!r}: expected a {len(spec.shape)}-d array, got {len(arr.shape)}-d")
        for axis, size in zip(spec.shape, arr.shape):
            if isinstance(axis, int):
                if size != axis:
                    raise ProgramError(f"{name!r}: expected axis {axis}, got {size}")
                continue
            old = self._dim_vals.get(axis.name)
            if old is not None and old != size:
                raise ProgramError(f"dim {axis.name!r} conflicts ({old}, {size})")
            self._dim_vals[axis.name] = int(size)

    def _set_array(self, name, arr):
        self._check_open()
        arr = np.asarray(arr)
        expected = np.dtype(_NP_DTYPES[self._dtype(name)])
        if arr.dtype != expected:
            raise ProgramError(f"{name!r}: expected dtype {expected}, got {arr.dtype}")
        if self._spec(name).shape_source:
            self._bind_source_dims(name, arr)
            self._maybe_allocate()
        if not self._allocated:
            self._pending_arrays[name] = arr
            return
        self._write_array(name, arr)

    def _write_array(self, name, arr):
        shape = self._host_shape(name)
        if tuple(arr.shape) != shape:
            raise ProgramError(f"{name!r}: expected shape {shape}, got {tuple(arr.shape)}")
        raw = arr.reshape(-1) if getattr(self._spec(name), "flat", True) else arr
        if name in self._params:
            self._params[name].set(raw)
        else:
            self._data[name].from_numpy(raw)

    def read_array(self, name):
        """A numpy copy of field parameter or data ``name`` in its host shape."""
        self._check_open()
        out = self._data[name].to_numpy() if name in self._data else self._params[name].handle().to_numpy()
        return out.reshape(self._host_shape(name)) if getattr(self._spec(name), "flat", True) else out

    def handle(self, name):
        """The DataHandle of persistent data ``name``."""
        self._check_open()
        if name not in self._data:
            raise ProgramError(f"{name!r} is not persistent data")
        return self._data[name]

    def _set_scalar(self, name, value):
        self._check_open()
        if not self._allocated:
            self._pending_scalars[name] = value
        else:
            self._params[name].set(value)

    def _read_scalar(self, name):
        self._check_open()
        if not self._allocated:
            if self._modes[name] == "const" and not callable(self._initial[name]):
                return np.dtype(_NP_DTYPES[self._dtype(name)]).type(self._initial[name]).item()
            self._allocated_or_raise()
        return self._params[name].read()

    def _adopt(self, name, array):
        self._allocated_or_raise()
        if self._compiled:
            raise ProgramError("adopt before the first run; compiled sequences hold their buffers")
        h = self._be.wrap(array, owned=False)
        spec = self._dspecs[name]
        if h.dtype != self._dtype(name) or tuple(h.shape) != self._device_shape(spec):
            raise ProgramError(f"{name!r}: adopted buffer has dtype {h.dtype} shape {tuple(h.shape)}, expected "
                               f"{self._dtype(name)} {self._device_shape(spec)}")
        self._pool.release_data(self._data[name])
        self._data[name] = h

    # -------------------------------------------------------------- sequences

    def runnable_active(self, name):
        """Whether runnable ``name`` runs in this configuration: a sequence
        whose ``when`` holds, a pipeline of active steps, a dispatch whose
        selected case is active."""
        d = self._decl
        if name in d._sequences:
            when = d._sequences[name][2]
            return when is None or bool(when({**self._config, **self._dim_vals}))
        if name in d._pipelines:
            return all(self.runnable_active(s) for s in d._pipelines[name])
        if name in d._dispatches:
            on, cases = d._dispatches[name]
            return self._config[on] in cases and self.runnable_active(cases[self._config[on]])
        raise ProgramError(f"unknown runnable {name!r}")

    def _sequence(self, name, wait=True):
        self._allocated_or_raise()
        state = self._compiled.get(name)
        if state is not None:
            return state
        if name in self._decl._sequences and not self.runnable_active(name):
            raise ProgramError(f"sequence {name!r} is inactive in this configuration")
        dispatch = self._decl._dispatches.get(name)
        if dispatch is not None:
            on, cases = dispatch
            if self._config[on] not in cases:
                raise ProgramError(f"dispatch {name!r}: no case for {on}={self._config[on]!r}")
            state = self._compiled[name] = self._sequence(cases[self._config[on]], wait)
            return state
        steps = self._decl._pipelines.get(name)
        if steps is not None:
            parts = [self._sequence(s, wait) for s in steps]
            kernels = list({id(k): k for p in parts for k in p.seq.kernels}.values())
            entries = [e for s, p in zip(steps, parts) for e in _rebase(p.seq._entries, (s,))]
            seq = CompiledSequence(entries, kernels, self._be)
            placeholders = {k: v for p in parts for k, v in p.placeholders.items()}
            state = self._compiled[name] = _Compiled(seq, placeholders)
            return state
        if name not in self._decl._sequences:
            raise ProgramError(f"unknown sequence {name!r}")
        factory, alias, _ = self._decl._sequences[name]
        recipe = factory(self._be, _View(self), {**self._config, **self._dim_vals})
        if not isinstance(recipe, (Kernel, Sequence)):
            raise ProgramError(f"sequence {name!r}: factory returned {type(recipe).__name__}")
        used, before = set(), set(self._temps)
        ns = Namespace(_Values(self, used), {g: p for g, (_, p) in self._groups.items()}, alias)
        try:
            seq = compile_sequence(recipe, self._be, ns, wait)
        except BaseException:
            for n in set(self._temps) - before:
                self._pool.release_data(self._temps.pop(n))
            raise
        for extent, count in self._extents.items():
            seq.set_extent(extent, count)
        state = self._compiled[name] = _Compiled(seq, {n: self._temps[n] for n in used})
        return state

    def _fresh_temps(self, state):
        """Swap a pool buffer for every temp of ``state`` in; returns them and the previous live temps."""
        taken, previous = {}, dict(self._live_temps)
        try:
            for name in state.placeholders:
                taken[name] = h = self._take(name)
                state.seq.swap(name, h)
        except BaseException:
            self._restore_temps(state, (taken, previous))
            raise
        self._live_temps.update(taken)
        return taken, previous

    def _restore_temps(self, state, temps):
        taken, previous = temps
        for name, h in taken.items():
            state.seq.swap(name, state.placeholders[name])
            self._pool.release_data(h)
        self._live_temps = previous

    def run(self, name, n=1):
        """Run sequence ``name`` ``n`` times, with fresh temp data."""
        state = self._sequence(name)
        temps = self._fresh_temps(state)
        try:
            state.seq.run(n, unroll=self._graph_unroll)
        finally:
            self._restore_temps(state, temps)

    def last_trip_counts(self, name):
        """``CompiledSequence.last_trip_counts`` of runnable ``name`` (its
        loops; in a pipeline, keyed under the name of each step)."""
        return dict(self._sequence(name).seq.last_trip_counts)

    def resolved(self, name):
        """``CompiledSequence.resolved()`` of runnable ``name``: for every
        kernel step, how each name it reads resolved (``Namespace.trace``)."""
        return self._sequence(name).seq.resolved()

    def read_sequence(self, name, outputs, inputs=None):
        """Run sequence ``name`` once with fresh temp data (``inputs``, name
        -> array, written first) and return the temp data ``outputs`` as
        numpy arrays of their host shape."""
        state = self._sequence(name)
        temps = self._fresh_temps(state)
        taken = temps[0]
        try:
            for temp, array in (inputs or {}).items():
                if temp not in taken:
                    raise ProgramError(f"{temp!r} is not a temp data of sequence {name!r}")
                taken[temp].from_numpy(np.ascontiguousarray(array).reshape(-1))
            missing = [k for k in outputs if k not in taken]
            if missing:
                raise ProgramError(f"{missing} are not temp data of sequence {name!r}")
            state.seq()
            return tuple(taken[k].to_numpy().reshape(self._shape(self._temp_specs[k])) for k in outputs)
        finally:
            self._restore_temps(state, temps)

    def compile(self):
        """Compile every runnable active in this configuration now, their
        cupy modules built together; a runnable that failed to build is
        dropped and the first failure raised."""
        names = [n for n in (*self._decl._sequences, *self._decl._order) if self.runnable_active(n)]
        for name in names:
            self._sequence(name, wait=False)
        failed = []
        for name in names:
            try:
                self._compiled[name].seq.wait()
            except CompileError as exc:
                failed.append((name, exc))
        for name, _ in failed:  # a pipeline or dispatch shares the kernels of its sequences
            state = self._compiled.pop(name)
            if name in self._decl._sequences:
                state.seq.close()
        if failed:
            raise failed[0][1]

    def set_extent(self, name, count):
        """Set run-time extent ``name`` in every compiled sequence and those compiled later."""
        self._check_open()
        for state in self._compiled.values():
            state.seq.set_extent(name, count)
        self._extents[name] = int(count)

    # -------------------------------------------------------------- state

    def accessor(self, name):
        """The accessor of a parameter or public persistent data, also when a class member hides it."""
        if name in self._pspecs:
            return _Accessor(self, name, self._modes[name])
        s = self._dspecs.get(name)
        if s is not None and s.role != "internal":
            return _Accessor(self, name, "data")
        raise ProgramError(f"no active parameter or public data {name!r}")

    def parameter_names(self):
        """Names of the parameters active in this configuration (their
        ``when`` true), in declaration order."""
        return tuple(self._pspecs)

    def get(self, name):
        """The public member ``name`` (accessor, dim, config or runnable)."""
        if hasattr(self, name):
            return getattr(self, name)
        raise ProgramError(f"no public model member {name!r}")

    def transfer_fields(self, structure):
        """``(flat array, rule)`` pairs of ``Declarations.transfer`` for ``structure``, live data only."""
        if structure not in self._decl._structures:
            raise ProgramError(f"no structure {structure!r}")
        pairs = [(n, r(self) if callable(r) else r)
                 for n, r in self._decl._transfers.get(structure, ()) if n in self._dspecs]
        out = []
        for n, r in pairs:
            if r is None:
                continue
            array = self.handle(n).array
            out.append((array.reshape(-1) if hasattr(array, "reshape") else array, r))
        return out

    def reset_data(self):
        """Fill every live persistent data with its declared ``reset`` value."""
        self._allocated_or_raise()
        for name, spec in self._dspecs.items():
            if spec.reset is not None:
                self._data[name].array.fill(spec.reset)

    def state(self):
        """The host copy of the model state: dims, non-const parameters,
        persistent data and the ``state()`` of every structure (no temp
        data, no host attributes of a mixin)."""
        self._allocated_or_raise()
        structures = {}
        for name, obj in self._structures.items():
            if not callable(getattr(obj, "state", None)):
                raise ProgramError(f"structure {name!r} ({type(obj).__name__}) has no state()")
            structures[name] = obj.state()
        params = {n: (self._read_scalar(n) if self._modes[n] == "scalar" else self.read_array(n))
                  for n in self._pspecs if self._modes[n] != "const"}
        return {"schema": self._decl.name, "version": 2, "dims": dict(self._dim_vals), "structures": structures,
                "params": params, "data": {n: self.read_array(n) for n in self._dspecs}}

    def _structures_loaded(self):
        """Called by ``load_state`` after the structures and values are written."""

    def load_state(self, payload):
        """Write a ``state()`` payload of the same class and dims back: the
        structures first (``obj.load_state``), then the values. Every value
        is checked before any is written; a structure checks its own
        payload before changing."""
        self._allocated_or_raise()
        if payload.get("schema") != self._decl.name or payload.get("version") != 2:
            raise ProgramError(f"state schema/version mismatch: expected {self._decl.name!r} version 2, got "
                               f"{payload.get('schema')!r} version {payload.get('version')!r}")
        if set(payload.get("structures", ())) != set(self._structures):
            raise ProgramError(f"state structures {sorted(payload.get('structures', ()))} do not match "
                               f"{sorted(self._structures)}")
        if payload.get("dims") != self._dim_vals:
            raise ProgramError("state dimensions do not match this model")
        params = {n for n in self._pspecs if self._modes[n] != "const"}
        if set(payload.get("data", ())) != set(self._dspecs) or set(payload.get("params", ())) != params:
            raise ProgramError("state names do not match this model")
        arrays = []
        fields = [(n, v) for n, v in payload["params"].items() if self._modes[n] == "field"]
        for n, arr in list(payload["data"].items()) + fields:
            arr = np.asarray(arr)
            if arr.dtype != np.dtype(_NP_DTYPES[self._dtype(n)]) or tuple(arr.shape) != self._host_shape(n):
                raise ProgramError(f"invalid state value {n!r}")
            arrays.append((n, arr))
        for n, v in payload["params"].items():
            if self._modes[n] == "scalar" and np.asarray(v).ndim != 0:
                raise ProgramError(f"invalid scalar state parameter {n!r}")
        for name, obj in self._structures.items():
            obj.load_state(payload["structures"][name])
        for n, arr in arrays:
            self._write_array(n, arr)
        for n, v in payload["params"].items():
            if self._modes[n] == "scalar":
                self._params[n].set(v)
        if self._structures:
            self._structures_loaded()

    def inspect(self):
        """The kernels and data keys of every compiled sequence."""
        return "\n".join(
            f"[{n}] " + ", ".join(f"{k.name}({', '.join(map(str, k.keys))})" for k in s.seq.kernels)
            for n, s in self._compiled.items())

    def close(self):
        """Close every compiled sequence, release the temp placeholders,
        destroy the owned parameters, release the data, close the
        structures and, when the model created its pool, clear it.
        Idempotent. Every step runs even when one fails; the failure (or a
        ``ProgramError`` listing several) is raised at the end."""
        if self._closed:
            return
        self._closed = True
        errors = []

        def attempt(fn, *args):
            try:
                fn(*args)
            except Exception as exc:  # noqa: BLE001 - collected, raised below
                errors.append(exc)

        for state in {id(s): s for s in self._compiled.values()}.values():
            attempt(state.seq.close)
        for h in self._temps.values():
            attempt(self._pool.release_data, h)
        self._temps.clear()
        for p in self._owned:
            attempt(p.destroy)
        for h in self._data.values():
            if isinstance(h, _ForeignDataHandle):
                attempt(h.destroy)
            else:
                attempt(self._pool.release_data, h)
        self._params.clear()
        self._data.clear()
        self._compiled.clear()
        self._close_structures(errors)
        if self._owns_pool:
            attempt(self._pool.clear_all, True)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ProgramError(f"close: {len(errors)} failures: "
                               + "; ".join(f"{type(e).__name__}: {e}" for e in errors)) from errors[0]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return f"{type(self).__name__}(backend={self._be.name!r}, {'closed' if self._closed else 'open'})"


__all__ = ["BorrowedParams", "Declarations", "Dim", "GRAPH_UNROLL", "Model", "REQUIRED"]
