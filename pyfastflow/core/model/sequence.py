"""Ordered schedules of kernels, host callables and host-driven loops.

``Sequence()`` collects steps, run in the order they were added:

``seq.add(name, kernel_or_sequence, **rename)``
    A ``Kernel`` launch, or the steps of another ``Sequence``. ``rename``
    maps names its recipes read to the names they resolve to in the
    namespace (``rec_jump="basin_route"``); renames of nested sequences
    apply first. A ``Sequence`` object added at several places with the
    same names compiles once.
``seq.host(name, fn)``
    ``fn(ns)`` called on the host with the namespace (``ns[name]``, or
    ``ns.<name>`` for a name that is not a ``Namespace`` member, is a value:
    ``ns["counter"].read()``, ``ns.h.to_numpy()``).
``seq.loop(name, body, times, until=None)``
    ``body`` (a ``Sequence``) run ``times`` times (an int, or ``fn(ns)``
    evaluated once on entry), stopping after an iteration for which
    ``until(ns)`` is true.

``compile_sequence(seq, be, ns)`` gives a ``CompiledSequence``. Calling it
runs every step once; ``run(n, unroll)`` runs it ``n`` times. A sequence of
kernel launches only (no host step, no loop) runs on a backend with graphs
(cupy) through captured graphs of ``count`` consecutive runs, ``count`` the
largest power of two at most ``min(remaining, unroll)``; graphs are kept per
set of buffers (the ``GRAPH_KEYS`` most recent) and per run-time extent
values. Parameter values are read by the kernels at run time and need no
new capture. Host readbacks (``Parameter.read()``) synchronize: that is the
cost of a host step or loop.

``swap(key, handle)`` re-points the data arguments of ``key`` in every
kernel, ``set_extent(name, count)`` sets a run-time extent on every kernel
launching over it, ``last_trip_counts`` are the iterations each loop took
on the last call: ``{path: (count, ...)}``, ``path`` the names of the
enclosing sequence steps and loops and of the loop itself joined by dots
(``"resolve"``, ``"outer.inner"``), one count per time the loop was entered
in that call; ``resolved()`` is ``{step path: CompiledKernel.resolved()}``
for every kernel step; ``close()`` closes every kernel.

``requirements(recipe)`` lists what a ``Kernel`` or ``Sequence`` reads from
the namespace it is compiled against, after the renames of its steps:
``{key: Requirement(kind, dtype, group)}`` with ``kind`` "data" (a kernel
data argument, ``dtype`` its required dtype or None) or "param" (``dtype``
None: a template does not fix it); a parameter read under a part that is a
``Group`` declaring it has ``group`` that part's name and the key
``"<group>.<name>"``. Names read by host steps are not listed.

Author: B.G (11/2026)
"""

from collections import namedtuple

from ..context.errors import BuildError
from .compile import CompileError, _params, _short, compile_kernel
from .recipe import Group, Kernel, RecipeError

GRAPH_KEYS = 4


class SequenceError(BuildError):
    """A step name reused, an empty sequence or loop, or a step of the wrong kind."""


class Sequence:
    """An ordered schedule of steps (module docstring)."""

    def __init__(self):
        self.steps = []  # ("kernel"|"sequence", name, recipe, rename) | ("host", name, fn) | ("loop", name, body, times, until)
        self._names = set()

    def _name(self, name):
        if name in self._names:
            raise SequenceError(f"step {name!r} is already in this sequence")
        self._names.add(name)

    def add(self, name, recipe, **rename):
        """Append a kernel launch or the steps of a sequence (module docstring)."""
        self._name(name)
        if isinstance(recipe, Kernel):
            self.steps.append(("kernel", name, recipe, rename))
        elif isinstance(recipe, Sequence):
            if not recipe.steps:
                raise SequenceError(f"step {name!r}: the sequence is empty")
            self.steps.append(("sequence", name, recipe, rename))
        else:
            raise SequenceError(f"step {name!r}: expected a Kernel or Sequence, got {type(recipe).__name__}")
        return self

    def host(self, name, fn):
        """Append a host callable ``fn(ns)``."""
        self._name(name)
        if not callable(fn):
            raise SequenceError(f"host step {name!r}: not callable")
        self.steps.append(("host", name, fn))
        return self

    def loop(self, name, body, times, until=None):
        """Append a host-driven loop over ``body`` (module docstring)."""
        self._name(name)
        if not isinstance(body, Sequence) or not body.steps:
            raise SequenceError(f"loop {name!r}: body must be a non-empty Sequence")
        if not (isinstance(times, int) or callable(times)) or (until is not None and not callable(until)):
            raise SequenceError(f"loop {name!r}: times is an int or fn(ns), until None or fn(ns)")
        self.steps.append(("loop", name, body, times, until))
        return self

    def __repr__(self):
        return f"Sequence({[s[1] for s in self.steps]})"


def _chain(ns):
    out = []
    while ns._base is not None:
        out.append(tuple(sorted(ns._rename.items())))
        ns = ns._base
    return id(ns), tuple(out)


def _rebase(entries, prefix):
    """``entries`` with every kernel and loop path (relative to their sequence) under ``prefix``."""
    out = []
    for entry in entries:
        if entry[0] == "kernel":
            entry = ("kernel", entry[1], prefix + entry[2])
        elif entry[0] == "loop":
            _, body, times, until, ns, path = entry
            entry = ("loop", _rebase(body, prefix), times, until, ns, prefix + path)
        out.append(entry)
    return out


def _flatten(seq, ns, be, out, kernels, cache):
    """Append the entries of ``seq``, kernel and loop paths relative to ``seq``."""
    for step in seq.steps:
        kind, name = step[0], step[1]
        if kind == "kernel":
            try:
                k = compile_kernel(step[2], be, ns.view(step[3]))
            except CompileError as exc:
                raise CompileError(f"step {name!r}: {exc}") from None
            kernels.append(k)
            out.append(("kernel", k, (name,)))
        elif kind == "sequence":
            view = ns.view(step[3])
            key = (id(step[2]), _chain(view))
            if key not in cache:
                cache[key] = []
                _flatten(step[2], view, be, cache[key], kernels, cache)
            out.extend(_rebase(cache[key], (name,)))
        elif kind == "host":
            out.append(("host", step[2], ns))
        else:
            body = []
            _flatten(step[2], ns, be, body, kernels, cache)
            out.append(("loop", _rebase(body, (name,)), step[3], step[4], ns, (name,)))


class CompiledSequence:
    """A runnable sequence (module docstring)."""

    def __init__(self, entries, kernels, be):
        self._entries = entries
        self._kernels = kernels
        self._be = be
        self._graphs = {}
        self.device_only = all(e[0] == "kernel" for e in entries)
        self.last_trip_counts = {}

    @property
    def kernels(self):
        return tuple(self._kernels)

    @property
    def keys(self):
        """Every data key its kernels hold."""
        return {key for k in self._kernels for key in k.keys}

    def swap(self, key, handle):
        hit = False
        for k in self._kernels:
            hit |= k.swap(key, handle)
        return hit

    @property
    def extent_names(self):
        return tuple(dict.fromkeys(n for k in self._kernels for n in k.extent_names))

    def set_extent(self, name, count):
        hit = False
        for k in self._kernels:
            hit |= k.set_extent(name, count)
        return hit

    def resolved(self):
        """``{step path: CompiledKernel.resolved()}`` for every kernel step,
        the path the names of its enclosing steps and its own joined by dots."""
        out = {}

        def walk(entries):
            for entry in entries:
                if entry[0] == "kernel":
                    out[".".join(entry[2])] = entry[1].resolved()
                elif entry[0] == "loop":
                    walk(entry[1])

        walk(self._entries)
        return out

    def _run(self, entries, trips):
        for entry in entries:
            if entry[0] == "kernel":
                entry[1]()
            elif entry[0] == "host":
                entry[1](entry[2])
            else:
                _, body, times, until, ns, path = entry
                times = int(times(ns)) if callable(times) else int(times)
                taken = 0
                for _ in range(max(0, times)):
                    self._run(body, trips)
                    taken += 1
                    if until is not None and bool(until(ns)):
                        break
                trips.setdefault(path, []).append(taken)

    def __call__(self):
        trips = {}
        self._run(self._entries, trips)
        self.last_trip_counts = {".".join(path): tuple(counts) for path, counts in trips.items()}

    def run(self, n=1, unroll=0):
        """Run ``n`` times, through captured graphs when possible (module docstring)."""
        n = max(0, int(n))
        be = self._be
        if int(unroll) <= 0 or not self.device_only or not be.graphs:
            for _ in range(n):
                self()
            return
        key = tuple(be.buffer_key(a) for k in self._kernels for a in k.launch_args())
        graphs = self._graphs.pop(key, None) or {}
        self._graphs[key] = graphs
        while len(self._graphs) > GRAPH_KEYS:
            self._graphs.pop(next(iter(self._graphs)))
        sizes = tuple(k.extent_entries for k in self._kernels)
        while n > 0:
            count = min(int(unroll), 1 << (n.bit_length() - 1))
            replay = graphs.get((sizes, count))
            if replay is None:
                def record(count=count):
                    for _ in range(count):
                        self()
                replay = graphs[(sizes, count)] = be.capture(record)
            replay()
            n -= count

    def close(self):
        self._graphs.clear()
        for k in self._kernels:
            k.close()

    def __repr__(self):
        return f"CompiledSequence(kernels={[k.name for k in self._kernels]})"


def compile_sequence(recipe, be, ns):
    """Compile a ``Sequence`` (or one ``Kernel``) on ``be`` against ``ns``."""
    if isinstance(recipe, Kernel):
        recipe = Sequence().add("kernel", recipe)
    if not isinstance(recipe, Sequence) or not recipe.steps:
        raise SequenceError(f"expected a non-empty Sequence or a Kernel, got {recipe!r}")
    entries, kernels = [], []
    try:
        _flatten(recipe, ns, be, entries, kernels, {})
    except BaseException:
        for k in kernels:
            k.close()
        raise
    return CompiledSequence(entries, kernels, be)


Requirement = namedtuple("Requirement", "kind dtype group")
"""One name a recipe reads (``requirements``)."""


def _declaring_group(kernel, name, scope):
    """The innermost part of ``scope`` that is a Group declaring ``name``, or None."""
    node, found = kernel, None
    for seg in scope:
        node = node.parts[seg]
        if isinstance(node, Group) and name in node.params:
            found = seg
    return found


def requirements(recipe):
    """What ``recipe`` (a Kernel or Sequence) reads from its namespace (module docstring)."""
    out = {}

    def add(key, req):
        old = out.get(key)
        if old is not None and old.kind != req.kind:
            raise RecipeError(f"requirements: {key!r} is read both as {old.kind} and as {req.kind}")
        if old is not None and None not in (old.dtype, req.dtype) and _short(old.dtype) != _short(req.dtype):
            raise RecipeError(f"requirements: data {key!r} is required as {old.dtype} and as {req.dtype}")
        if old is None or old.dtype is None:
            out[key] = req

    def walk(node, rename):
        if isinstance(node, Kernel):
            for name in node.data:
                add(rename(name), Requirement("data", node.dtypes.get(name), None))
            for name, scope in _params(node):
                group, target = _declaring_group(node, name, scope), rename(name)
                add(f"{group}.{target}" if group else target, Requirement("param", None, group))
            return
        for step in node.steps:
            if step[0] in ("kernel", "sequence"):
                inner = step[3]
                walk(step[2], lambda x, inner=inner: rename(inner.get(x, x)))
            elif step[0] == "loop":
                walk(step[2], rename)

    if not isinstance(recipe, (Kernel, Sequence)):
        raise SequenceError(f"requirements: expected a Kernel or Sequence, got {type(recipe).__name__}")
    walk(recipe, lambda x: x)
    return out


__all__ = ["CompiledSequence", "Requirement", "Sequence", "SequenceError", "compile_sequence", "requirements"]
