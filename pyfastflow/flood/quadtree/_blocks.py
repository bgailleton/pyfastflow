"""BlockSchedule: steps a QuadtreeFusw with ``blocks`` on the leaf blocks
still changing, for the steady state.

A leaf block is ``block_leaves`` consecutive leaves (Morton order, so a
compact patch). The active set is rebuilt every ``check`` steps: a block
is active when the largest change of depth per step of its leaves,
|rh + rain + source / dx^2| dt_i (``fusw._block_change_kernel``; order 2:
rh the mean of the two stages; dt_i the leaf's local step with
``time_stepping`` local), is above ``tau`` (m). The
update list S is the active blocks and the blocks linked to them (a leaf of
one has a face with a leaf of the other); the rate list R adds the blocks
linked to S (``QuadtreeFusw.set_blocks``), so a leaf of S sees fresh fluxes
on all its faces and a frozen leaf next to S gets its rate refreshed and
can wake up. The change is evaluated on R only: the rates outside it have
not changed since their block was found inactive. ``tau < 0``: every
block, every step.

With ``block_change`` net (a QuadtreeFusw option), a block of the current S
is tested on its net change instead, max |h - h_ref| / age > tau, h_ref a
snapshot of h ``window`` to 2 ``window`` steps old (two alternating
snapshots; the rate test until the first is ``window`` steps old), and any
other near block on the change of its r dt since it left S
(``blk_rref``), as ``pyfastflow.flood.fusw.TileSchedule`` does: order 2
keeps slow oscillations of thin flows that the rate test never lets go.

The first ``run`` (and the first after ``reset`` or a ``refine`` of the
tree) starts with one step over every block. Call ``reset`` after writing
h, u or v outside the schedule. ``log``: (step, fraction of the blocks in
S) per rebuild.

Use: ``QuadtreeFusw(..., time_stepping="local", blocks=True)`` (order 2 in
f32: ``bed_frame="relative"``, the default), then ``BlockSchedule(flood, tau, check).run(n)``.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
import cupy as cp

from .fusw import block_geometry


class BlockSchedule:
    """Active leaf-block schedule of a QuadtreeFusw (module docstring)."""

    def __init__(self, flood, tau=1.0e-6, check=50, window=1000):
        config = flood._config
        if block_geometry(config) is None:
            raise ArgumentError("BlockSchedule needs a QuadtreeFusw with blocks=True")
        if int(check) < 1:
            raise ArgumentError("BlockSchedule: check must be >= 1")
        self.net = config["block_change"] == "net"
        if self.net and int(window) < int(check):
            raise ArgumentError("BlockSchedule: window must be >= check")
        self.flood, self.tau, self.check, self.window = flood, float(tau), int(check), int(window)
        self.primed, self.since, self.log = False, 0, []
        self._near = None
        self._update = None
        self._steps = 0
        self._snap = None
        self._ref = None

    def reset(self):
        """Start the next ``run`` with a full step."""
        self.primed, self.since = False, 0
        self._snap = self._ref = self._update = None
        if self.net:
            self.flood._handle("blk_rref").array.fill(0)

    def _snapshots(self):
        """Net test: keep blk_href ``window`` to 2 ``window`` steps old."""
        h = self.flood._handle("h").array
        if self._snap is None:
            self._snap = (h.copy(), self._steps)
        elif self._steps - self._snap[1] >= self.window:
            self.flood._handle("blk_href").array[...] = self._snap[0]
            self._ref = self._snap[1]
            self._snap[0][...] = h
            self._snap = (self._snap[0], self._steps)

    def active(self):
        """Bool per block: the blocks of the rate list (every block after a
        full step) whose largest change per step is above ``tau``."""
        f = sw = self.flood
        nb = f.n_blocks
        if self.tau < 0.0:
            return cp.ones(nb, dtype=cp.bool_)
        rate = sw._handle("blk_rate").array
        rate.fill(0)
        near = cp.arange(nb, dtype=cp.int32) if self._near is None else self._near
        in_s = None
        if self.net:
            flag = sw._handle("blk_in_s").array
            flag.fill(0)
            if self._ref is not None and self._update is not None and self._update.size == nb:
                in_s = self._update
                flag[:nb] = in_s
        if near.size:
            sw._handle("blk_near").array[: near.size] = near
            sw._handle("blk_count").array[3] = near.size
            sw.set_extent("blk_near", near.size)
            sw._block_change()
        if in_s is None:
            return rate[:nb] > self.tau
        age = float(self._steps - self._ref)
        return rate[:nb] > cp.where(in_s, self.tau * age, self.tau)

    def _rebuild(self):
        f = self.flood
        update = f.dilate_blocks(self.active())
        rate = f.dilate_blocks(update)
        self._near = cp.flatnonzero(rate).astype(cp.int32)
        self._update = update
        return f.set_blocks(update) / f.n_blocks

    def run(self, n):
        """Advance ``n`` steps over the block lists, the set rebuilt every
        ``check`` steps."""
        left = int(n)
        if left <= 0:
            return
        f = self.flood
        if f._links is None:
            self.reset()
        steps = f.steps
        if not self.primed:
            f.set_blocks()
            f._step(1)
            left -= 1
            steps += 1
            self.primed, self.since, self._near = True, 0, None
        while left > 0:
            if self.since == 0:
                self._steps = steps
                if self.net:
                    self._snapshots()
                self.log.append((steps, self._rebuild()))
            k = min(left, self.check - self.since)
            f._step(k)
            left -= k
            steps += k
            self.since = (self.since + k) % self.check


__all__ = ["BlockSchedule"]
