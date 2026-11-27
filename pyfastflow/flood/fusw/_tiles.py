"""TileSchedule: steps a tiled FuswProgram (``tiles``) on the tiles still
changing, for the steady state.

The active set is rebuilt every ``check`` steps. A tile is active when the
largest change of depth per step of its cells, |r_i| dt_i, is above
``tau`` (m): r_i = rain + source / dx^2 + (div f1) / dx from the stored
face mass fluxes (order 2: the stage-averaged ``fx1m`` / ``fy1m``, so the
program needs ``mass_flux_mean`` or ``edges``), dt_i the cell's local step
(``time_stepping`` local) or the step dt (``_kernels.tile_change``). The
stage list S is the active tiles and their 8 neighbours (one tile of halo,
across a periodic wrap too), the flux list F follows from ``set_tiles``.
The change is evaluated on the near tiles only: S and its 8 neighbours at
the last rebuild (every tile after a full step); the faces of any other
tile have not changed since it was found inactive. Tiles outside S keep
their state; water crossing the outer faces of S is not given to the
frozen side until the next check, and the halo moves one tile per check,
so a wetting front advances at most ``tile_size`` cells per ``check``
steps. Dry tiles have no flux and are not active; a frozen tile becomes
active again when the water crossing its faces changes. Only the depth is
checked (not u, v). ``tau < 0``: every tile, every step.

With ``tile_change`` net (a FuswProgram config), the test of a tile of the
current S is its net change instead: max |h - h_ref| / age > tau, h_ref a
snapshot of h taken ``window`` to 2 ``window`` steps before (two snapshots,
alternating; the rate test until the first is ``window`` steps old), so a
tile whose depth oscillates without a trend (order 2: thin flows near
Fr 1 on steep slopes keep oscillations with periods of thousands of steps)
leaves S. Any other near tile is active when its r dt has changed by more
than tau on a cell since it left S (``tile_rref``; 0 for a tile never in S
under the net test, i.e. the rate test), so a frozen tile wakes up on a
change of what crosses its faces, not on its own frozen imbalance.

The first ``run`` (and the first after ``reset``) starts with one step over
every tile, so a state loaded before it is seen whole; call ``reset`` after
writing h, u or v outside the schedule. Each ``run`` call evaluates the
time factors once (``_prepare``) and then steps in chunks of at most
``check`` steps, with no host read between chunks but the rebuild. Without
infiltration only (its depth loss is not in r_i). ``log``: (step, fraction
of the tiles in S) per rebuild.

Use: ``FuswProgram(..., tiles=True, time_stepping="local")``, set ``z``,
``initialize()``, then ``TileSchedule(fusw, tau, check).run(n)``.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
import cupy as cp

from ._common import K_CFL_ERROR, mean_flux, periodic, tile_geometry


class TileSchedule:
    """Active tile schedule of a tiled FuswProgram (module docstring)."""

    def __init__(self, fusw, tau=1.0e-6, check=50, window=1000):
        config = fusw._config
        geo = tile_geometry(config)
        if geo is None:
            raise ArgumentError("TileSchedule needs a FuswProgram with tiles=True")
        if int(config["order"]) == 2 and not mean_flux(config):
            raise ArgumentError("TileSchedule: order 2 needs mass_flux_mean=True (or edges)")
        if config["infiltration"] != "none":
            raise ArgumentError("TileSchedule: not available with infiltration")
        if int(check) < 1:
            raise ArgumentError("TileSchedule: check must be >= 1")
        self.net = config["tile_change"] == "net"
        if self.net and int(window) < int(check):
            raise ArgumentError("TileSchedule: window must be >= check")
        self.fusw, self.tau, self.check, self.window = fusw, float(tau), int(check), int(window)
        self.ty, self.tx = geo[1], geo[2]
        self._px, self._py = periodic(config)
        self.primed, self.since, self.log = False, 0, []
        self._stage = None
        self._near = None
        self._steps = 0
        self._snap = None                    # (newest h snapshot, its step)
        self._ref = None                     # step of tile_href, None: not set
        if self.net:
            fusw._handle("tile_rref").array.fill(0)

    def reset(self):
        """Start the next ``run`` with a full step (the state was changed
        outside the schedule)."""
        self.primed, self.since = False, 0
        self._snap = self._ref = None
        if self.net:
            self.fusw._handle("tile_rref").array.fill(0)

    def _snapshots(self):
        """Net test: keep tile_href ``window`` to 2 ``window`` steps old."""
        f = self.fusw
        h = f._handle("h").array
        if self._snap is None:
            self._snap = (h.copy(), self._steps)
        elif self._steps - self._snap[1] >= self.window:
            f._handle("tile_href").array[...] = self._snap[0]
            self._ref = self._snap[1]
            self._snap[0][...] = h
            self._snap = (self._snap[0], self._steps)

    def _dilate(self, mask):
        """``mask`` (ty, tx) or-ed with its 8 neighbours (wrapping on a
        periodic axis)."""
        out = mask.copy()
        out[1:, :] |= mask[:-1, :]
        out[:-1, :] |= mask[1:, :]
        if self._py:
            out[0, :] |= mask[-1, :]
            out[-1, :] |= mask[0, :]
        rows = out.copy()
        out[:, 1:] |= rows[:, :-1]
        out[:, :-1] |= rows[:, 1:]
        if self._px:
            out[:, 0] |= rows[:, -1]
            out[:, -1] |= rows[:, 0]
        return out

    def active(self):
        """(ty, tx) bool: the near tiles whose largest change per step is
        above ``tau`` (module docstring)."""
        f = self.fusw
        if self.tau < 0.0:
            return cp.ones((self.ty, self.tx), dtype=cp.bool_)
        rate = f._handle("tile_rate").array
        rate.fill(0)
        near = cp.arange(self.ty * self.tx, dtype=cp.int32) if self._near is None else self._near
        in_s = None
        if self.net:
            flag = f._handle("tile_in_s").array
            flag.fill(0)
            if self._ref is not None and self._stage is not None:
                in_s = self._stage.reshape(-1)
                flag[...] = in_s
        if near.size:
            f._handle("tile_near").array[: near.size] = near
            f._handle("tile_count").array[3] = near.size
            f.set_extent("tile_near", near.size)
            f._tile_change()
        if in_s is None:
            return (rate > self.tau).reshape(self.ty, self.tx)
        age = float(self._steps - self._ref)
        return (rate > cp.where(in_s, self.tau * age, self.tau)).reshape(self.ty, self.tx)

    def _rebuild(self):
        stage = self._dilate(self.active())
        self._near = cp.flatnonzero(self._dilate(stage)).astype(cp.int32)
        self._stage = stage
        return self.fusw.set_tiles(stage) / (self.ty * self.tx)

    def run(self, n):
        """Advance ``n`` steps over the tile lists, the set rebuilt every
        ``check`` steps; raise on a CFL violation (fixed time step)."""
        left = int(n)
        if left <= 0:
            return
        f = self.fusw
        steps = int(f.steps)
        if not self.primed:
            f.set_tiles()
            f._prepare()
            f._step(1)
            left -= 1
            steps += 1
            self.primed, self.since = True, 0
            self._near = None
        else:
            f._prepare()
            if int(f.order) == 2 and self._stage is not None:
                f.set_tiles(self._stage)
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
        self._steps = steps
        if f._handle("control").to_numpy()[K_CFL_ERROR]:
            raise RuntimeError(f"TileSchedule: CFL condition violated (cfl > {f.cfl.read()}) "
                               f"with the fixed time step dt = {f.dt.read()}")


__all__ = ["TileSchedule"]
