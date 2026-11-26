"""What the quadtree flood solvers share: the tree they build (``build_quadtree``,
``TREE_OPTIONS``), rain over a changing footprint, the steady test.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from pyfastflow.core import REQUIRED
from pyfastflow.quadtree import DynamicQuadtree, hold_flags, split_priority, transfer

# Options of the tree a quadtree flood program builds (ProgramBuilder.structure).
TREE_OPTIONS = {"level_map": REQUIRED, "dx": REQUIRED, "max_level": None, "capacity": None,
                "outlet_mask": None, "nodata_mask": None}


def tree_options(dem, levels, dx, max_level, capacity, outlet_mask, nodata):
    """The TREE_OPTIONS of a flood on ``dem``: ``levels`` a uniform level or a level map."""
    level_map = levels if isinstance(levels, np.ndarray) else np.full(dem.shape, levels, np.int32)
    return dict(level_map=level_map, dx=dx, max_level=max_level, capacity=capacity,
                outlet_mask=outlet_mask, nodata_mask=nodata)


def build_quadtree(be, pool, *, level_map, dx, max_level, capacity, outlet_mask, nodata_mask):
    """D4 DynamicQuadtree of a flood: top level ``max_level`` (None: the
    largest of ``level_map``), ``capacity`` leaves (None: half the raster)."""
    top = int(level_map.max()) if max_level is None else int(max_level)
    capacity = level_map.size // 2 if capacity is None else int(capacity)
    options = {} if outlet_mask is None else {"outlet_mask": outlet_mask}
    if nodata_mask is not None:
        options["nodata_mask"] = nodata_mask
    return DynamicQuadtree(be, pool, level_map, dx, top, topology="D4", capacity=capacity, **options)


class RainBudget:
    """Rain and discharge sources of a solver whose active area changes with the tree.

    A leaf straddling the footprint counts whole until it is refined, so the
    area changes at refinements; the volume integrates it over time. A leaf's
    source is the sum of the raster cells it covers, so the total does not
    change with the tree.
    """

    source_map = None
    hold_map = None
    rain_param = "rainfall"  # The solver program's rain param.

    def set_rain(self, rain):
        """Set the rain rate (m/s) from now on; the rain volume counts the old rate until now."""
        self._rain_tree_changed()
        self.rain_rate = float(rain)
        self.accessor(self.rain_param).set(self.rain_rate)
        self._rain_flux = self.rain_total()

    def _rain_reset(self):
        self._rained, self._rain_from, self._rain_flux = 0.0, 0.0, self.rain_total()
        self._sourced, self._source_rate = 0.0, self.source_total()

    def _rain_tree_changed(self):
        now = self.time
        self._rained += self._rain_flux * (now - self._rain_from)
        self._sourced += self._source_rate * (now - self._rain_from)
        self._rain_from, self._rain_flux = now, self.rain_total()
        self._source_rate = self.source_total()

    def set_source(self, raster=None, hold=None):
        """Set the discharge entering the domain, from now on.

        Parameters
        ----------
        raster : ndarray, shape (ny, nx), optional
            Discharge per finest cell, in m3/s. ``None``: no source.
        hold : ndarray, shape (ny, nx), optional
            Non-zero cells: the leaves over them split down to level 0 at the
            next refinement and never merge.
        """
        tree = self.tree
        field = self._field("source")
        field[...] = 0
        self.source_map = None if raster is None else transfer.FromRaster(np.asarray(raster, np.float32), "sum")
        self.hold_map = None if hold is None else transfer.FromRaster(np.asarray(hold, np.float32), "max")
        if self.source_map is not None:
            field[: tree.n] = self.source_map.sample(tree, tree.level, tree.x, tree.y, self.real)
        self._rain_tree_changed()

    def _fit(self, flags):
        """``flags`` within the leaf capacity; ``left_unsplit`` tells how many splits did not fit."""
        flags, self.left_unsplit = self.tree.fit_flags(flags, lambda: split_priority(
            self.tree, self.quantity, self.criterion, self.threshold, self.hold_map))
        return flags

    def _held(self, flags):
        return flags if self.hold_map is None else hold_flags(self.tree, flags, self.hold_map)

    def source_total(self):
        """Discharge entering the domain now, in m3/s."""
        return float(self._field("source")[: self.tree.n][self.tree.active].astype(cp.float64).sum())

    def source_volume(self):
        """Volume brought in by the sources so far, in m3."""
        return self._sourced + self._source_rate * (self.time - self._rain_from)

    def active_area(self):
        """Area of the leaves that are not no-data, in m2."""
        return float(self.area()[self.tree.active].sum())

    def rain_total(self):
        """Rain entering the domain now, in m3/s: the rate over the active area."""
        return self.rain_rate * self.active_area()

    def rain_volume(self):
        """Volume rained so far, in m3."""
        return self._rained + self._rain_flux * (self.time - self._rain_from)


class SteadyState:
    """Tells when a transient flood has settled.

    Steady when the stored volume changes by at most ``balance`` of the rain and
    no leaf's depth by more than ``depth_change``, both held for ``held``
    simulated seconds. Past ``maximum`` simulated seconds since the first
    :meth:`update` after a :meth:`reset` it stops waiting. Needs rain. Call :meth:`reset` after a
    refinement: the leaves changed, so depths cannot be compared.

    Parameters
    ----------
    balance : float
        Share of the rain; 0.01 is 1 %.
    depth_change : float
        m per simulated minute.
    held, maximum : float
        Simulated seconds.

    Attributes
    ----------
    imbalance, rate, passing : float
        Last reading: share of the rain, m per simulated minute, seconds held.
    """

    def __init__(self, balance=0.01, depth_change=1.0e-4, held=300.0, maximum=21600.0):
        self.balance, self.depth_change = float(balance), float(depth_change)
        self.held, self.maximum = float(held), float(maximum)
        self.started = None
        self.reset()

    def reset(self):
        self.previous, self.volume, self.time, self.since = None, 0.0, 0.0, None
        self.started = None
        self.imbalance, self.rate, self.passing = float("inf"), float("inf"), 0.0

    def update(self, flood):
        """Compare with the last call; return ``"steady"``, ``"limit"`` or ``None``."""
        n, now = flood.tree.n, flood.time
        h, volume = flood.h[:n].copy(), flood.volume()
        if self.started is None:
            self.started = now
        if self.previous is not None and now > self.time:
            elapsed = now - self.time
            rain = max(flood.rain_total(), 1.0e-30)
            self.imbalance = abs(volume - self.volume) / elapsed / rain
            self.rate = float(cp.abs(h - self.previous).max()) / elapsed * 60.0
            if self.imbalance <= self.balance and self.rate <= self.depth_change:
                self.since = self.time if self.since is None else self.since
                self.passing = now - self.since
            else:
                self.since, self.passing = None, 0.0
        self.previous, self.volume, self.time = h, volume, now
        if self.since is not None and self.passing >= self.held:
            return "steady"
        return "limit" if now - self.started >= self.maximum else None
