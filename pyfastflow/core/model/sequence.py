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
``seq.loop(name, body, times, until=None, check_every=1)``
    ``body`` (a ``Sequence``) run ``times`` times (an int, or ``fn(ns)``
    evaluated once on entry), stopping when ``until(ns)`` is true;
    ``until`` is evaluated after every ``check_every`` iterations (and
    after the last), so up to ``check_every - 1`` iterations may run past
    the one that satisfied it: meant for a body that changes nothing once
    converged.

``compile_sequence(seq, be, ns, wait=True)`` gives a ``CompiledSequence``
(its cupy modules built at once on a thread pool; with ``wait`` false it
returns before they are, ``wait()`` waits, the first launch too). Calling it
runs every step once; ``run(n, unroll)`` runs it ``n`` times. A sequence of
kernel launches only (no host step, no loop) runs on a backend with graphs
(cupy) through captured graphs of ``count`` consecutive runs, ``count`` the
largest power of two at most ``min(remaining, unroll)``; graphs are kept per
set of buffers (the ``GRAPH_KEYS`` most recent) and per run-time extent
values. Parameter values are read by the kernels at run time and need no
new capture. Otherwise, with ``unroll`` > 0 on a backend with graphs, each
run of consecutive kernel launches between host steps and loops (a
segment) of at least two launches runs as one captured graph, and a loop
whose body is one segment runs the iterations between two ``until``
checks (every iteration of a loop without ``until``) as one graph; these
graphs are kept per set of buffers and run-time extent values as above,
and per iteration count. The set of buffers is read again only after a data argument
of some compiled kernel changed (``CompiledKernel.swap``). Host readbacks (``Parameter.read()``) synchronize: that is the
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
from .compile import CompileError, _params, _short, compile_kernel, swap_count
from .recipe import Group, Kernel, RecipeError

GRAPH_KEYS = 4


class SequenceError(BuildError):
    """A step name reused, an empty sequence or loop, or a step of the wrong kind."""


class Sequence:
    """An ordered schedule of steps (module docstring)."""

    def __init__(self):
        self.steps = []  # ("kernel"|"sequence", name, recipe, rename) | ("host", name, fn) | ("loop", name, body, times, until, every)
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

    def loop(self, name, body, times, until=None, check_every=1):
        """Append a host-driven loop over ``body`` (module docstring)."""
        self._name(name)
        if not isinstance(body, Sequence) or not body.steps:
            raise SequenceError(f"loop {name!r}: body must be a non-empty Sequence")
        if not (isinstance(times, int) or callable(times)) or (until is not None and not callable(until)):
            raise SequenceError(f"loop {name!r}: times is an int or fn(ns), until None or fn(ns)")
        if not isinstance(check_every, int) or check_every < 1:
            raise SequenceError(f"loop {name!r}: check_every must be an int >= 1")
        self.steps.append(("loop", name, body, times, until, check_every))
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
            _, body, times, until, ns, path, every = entry
            entry = ("loop", _rebase(body, prefix), times, until, ns, prefix + path, every)
        out.append(entry)
    return out


def _flatten(seq, ns, be, out, kernels, cache):
    """Append the entries of ``seq``, kernel and loop paths relative to ``seq``."""
    for step in seq.steps:
        kind, name = step[0], step[1]
        if kind == "kernel":
            try:
                k = compile_kernel(step[2], be, ns.view(step[3]), wait=False)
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
            out.append(("loop", _rebase(body, (name,)), step[3], step[4], ns, (name,), step[5]))


MIN_SEGMENT = 2
"""Fewest launches of a segment run as a captured graph (one launch replays no faster)."""


class _Segment:
    """Consecutive kernel launches of a sequence, run eagerly or as captured
    graphs of ``count`` repetitions."""

    __slots__ = ("kernels", "graphs", "key", "key_swaps")

    def __init__(self, kernels):
        self.kernels = tuple(kernels)
        self.graphs = {}
        self.key = self.key_swaps = None

    def launch(self, be, count, graphs):
        if not graphs or (count == 1 and len(self.kernels) < MIN_SEGMENT):
            for _ in range(count):
                for k in self.kernels:
                    k()
            return
        if self.key_swaps != swap_count():
            self.key = tuple(be.buffer_key(a) for k in self.kernels for a in k.launch_args())
            self.key_swaps = swap_count()
        cached = self.graphs.pop(self.key, None) or {}
        self.graphs[self.key] = cached
        while len(self.graphs) > GRAPH_KEYS:
            self.graphs.pop(next(iter(self.graphs)))
        sub = (tuple(k.extent_entries for k in self.kernels), count)
        replay = cached.get(sub)
        if replay is None:
            def record():
                for _ in range(count):
                    for k in self.kernels:
                        k()
            replay = cached[sub] = be.capture(record)
        replay()


def _plan(entries):
    """``entries`` with every run of consecutive kernel entries one ``("segment", _Segment)``."""
    out, run = [], []
    for entry in entries:
        if entry[0] == "kernel":
            run.append(entry[1])
            continue
        if run:
            out.append(("segment", _Segment(run)))
            run = []
        if entry[0] == "loop":
            _, body, times, until, ns, path, every = entry
            entry = ("loop", _plan(body), times, until, ns, path, every)
        out.append(entry)
    if run:
        out.append(("segment", _Segment(run)))
    return out


class CompiledSequence:
    """A runnable sequence (module docstring)."""

    def __init__(self, entries, kernels, be):
        self._entries = entries
        self._kernels = kernels
        self._be = be
        self._graphs = {}
        self._key = self._key_swaps = None
        self.device_only = all(e[0] == "kernel" for e in entries)
        self._plan = _plan(entries)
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

    def _run(self, plan, trips, graphs):
        be = self._be
        for entry in plan:
            if entry[0] == "segment":
                entry[1].launch(be, 1, graphs)
            elif entry[0] == "host":
                entry[1](entry[2])
            else:
                _, body, times, until, ns, path, every = entry
                times = max(0, int(times(ns)) if callable(times) else int(times))
                block = every if until is not None else max(1, times)
                single = len(body) == 1 and body[0][0] == "segment"
                taken = 0
                while taken < times:
                    count = min(block, times - taken)
                    if single:
                        body[0][1].launch(be, count, graphs)
                    else:
                        for _ in range(count):
                            self._run(body, trips, graphs)
                    taken += count
                    if until is not None and bool(until(ns)):
                        break
                trips.setdefault(path, []).append(taken)

    def _call(self, graphs):
        trips = {}
        self._run(self._plan, trips, graphs)
        self.last_trip_counts = {".".join(path): tuple(counts) for path, counts in trips.items()}

    def __call__(self):
        self._call(False)

    def run(self, n=1, unroll=0):
        """Run ``n`` times, through captured graphs when possible (module docstring)."""
        n = max(0, int(n))
        be = self._be
        if int(unroll) <= 0 or not be.graphs:
            for _ in range(n):
                self()
            return
        if not self.device_only:
            for _ in range(n):
                self._call(True)
            return
        if self._key_swaps != swap_count():
            self._key = tuple(be.buffer_key(a) for k in self._kernels for a in k.launch_args())
            self._key_swaps = swap_count()
        key = self._key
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

    def wait(self):
        """Wait until every kernel's module is built (``CompiledKernel.wait``)."""
        for k in self._kernels:
            k.wait()

    def close(self):
        self._graphs.clear()

        def clear(plan):
            for entry in plan:
                if entry[0] == "segment":
                    entry[1].graphs.clear()
                elif entry[0] == "loop":
                    clear(entry[1])

        clear(self._plan)
        for k in self._kernels:
            k.close()

    def __repr__(self):
        return f"CompiledSequence(kernels={[k.name for k in self._kernels]})"


def compile_sequence(recipe, be, ns, wait=True):
    """Compile a ``Sequence`` (or one ``Kernel``) on ``be`` against ``ns``;
    with ``wait`` false, cupy modules may still be building (``wait()``)."""
    if isinstance(recipe, Kernel):
        recipe = Sequence().add("kernel", recipe)
    if not isinstance(recipe, Sequence) or not recipe.steps:
        raise SequenceError(f"expected a non-empty Sequence or a Kernel, got {recipe!r}")
    entries, kernels = [], []
    try:
        _flatten(recipe, ns, be, entries, kernels, {})
        if wait:
            for k in kernels:
                k.wait()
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
