"""Ordered schedules of kernels, host callables and host-driven loops.

``Sequence()`` collects steps, run in the order they were added:

``seq.add(name, kernel_or_sequence, **rename)``
    A ``Kernel`` launch, or the steps of another ``Sequence``. ``rename``
    maps names its recipes read to the names they resolve to in the
    namespace (``rec_jump="basin_route"``); renames of nested sequences
    apply first.
``seq.host(name, fn)``
    ``fn(ns)`` called on the host with the namespace (``ns.<name>`` is a
    value: ``ns.counter.read()``, ``ns.h.to_numpy()``).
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
on the last call, ``close()`` closes every kernel.

Author: B.G (11/2026)
"""

from ..context.slot import BuildError
from .compile import CompileError, compile_kernel
from .recipe import Kernel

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


def _flatten(seq, ns, be, out, kernels):
    for step in seq.steps:
        kind, name = step[0], step[1]
        if kind == "kernel":
            try:
                k = compile_kernel(step[2], be, ns.view(step[3]))
            except CompileError as exc:
                raise CompileError(f"step {name!r}: {exc}") from None
            kernels.append(k)
            out.append(("kernel", k))
        elif kind == "sequence":
            _flatten(step[2], ns.view(step[3]), be, out, kernels)
        elif kind == "host":
            out.append(("host", step[2], ns))
        else:
            body = []
            _flatten(step[2], ns, be, body, kernels)
            out.append(("loop", body, step[3], step[4], ns))


class CompiledSequence:
    """A runnable sequence (module docstring)."""

    def __init__(self, entries, kernels, be):
        self._entries = entries
        self._kernels = kernels
        self._be = be
        self._graphs = {}
        self.device_only = all(e[0] == "kernel" for e in entries)
        self.last_trip_counts = ()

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

    def _run(self, entries, trips):
        for entry in entries:
            if entry[0] == "kernel":
                entry[1]()
            elif entry[0] == "host":
                entry[1](entry[2])
            else:
                _, body, times, until, ns = entry
                times = int(times(ns)) if callable(times) else int(times)
                taken = 0
                for _ in range(max(0, times)):
                    self._run(body, trips)
                    taken += 1
                    if until is not None and bool(until(ns)):
                        break
                trips.append(taken)

    def __call__(self):
        trips = []
        self._run(self._entries, trips)
        self.last_trip_counts = tuple(trips)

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
        _flatten(recipe, ns, be, entries, kernels)
    except BaseException:
        for k in kernels:
            k.close()
        raise
    return CompiledSequence(entries, kernels, be)


__all__ = ["CompiledSequence", "Sequence", "SequenceError", "compile_sequence"]
