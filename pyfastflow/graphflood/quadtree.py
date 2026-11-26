"""GraphFlood relaxation to steady state on a quadtree refined by its own results.

Advance the solver until it is steady, flag leaves from ``h`` or the velocity,
then refine them. The bed is re-aggregated from the source DEM and depth moves
with a flat water surface and its volume kept, so each solve starts from the
last.

:class:`QuadtreeFlood` is a GraphFloodRelax program that builds and owns its
tree (``ProgramBuilder.structure``); ``refine`` moves z and h by the
declared rules (``ProgramBuilder.transfer``).

Steadiness is read from :class:`WaterLeft`: the share of the water that still
has to move. An optional fast phase first refines ``fast_cycles`` times, every
``fast_iterations`` iterations at ``fast_relaxation``, without waiting for it.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from ..flood.quadtree._shared import TREE_OPTIONS, build_quadtree, tree_options
from ..quadtree import check_conditions, condition_flags, condition_names, footprint, hold_flags, split_priority, transfer
from ._convergence import ConvergenceRule
from .relax import finish_relax, relax_builder


class WaterLeft:
    """Share of the water still to move before ``h`` settles.

    A depth relaxed by ``r`` per iteration closes a fraction ``1 - (1 - r)**N``
    of its remaining distance in ``N`` iterations, so the distance left is the
    change seen over those iterations divided by that fraction:

        left = sum(area * |h - h_before|) / sum(area * h) / (1 - (1 - r)**N)

    A relaxation large enough for ``h`` to flicker leaves ``left`` on a floor,
    which the plateau rule catches.

    Parameters
    ----------
    relaxation : float
        Relaxation per iteration.
    iterations : int
        Iterations between two calls of :meth:`update`.
    tol : float
        Steady below this share; 0.02 is 2 % of the water.
    window, eps : int, float
        Steady as well without a new minimum, by a relative ``eps``, over the
        last ``window`` calls.
    """

    def __init__(self, relaxation, iterations, tol=0.02, window=10, eps=0.01):
        self.closed = 1.0 - (1.0 - float(relaxation)) ** int(iterations)
        self.rule = ConvergenceRule(tol=tol, metric="left", window=window, eps=eps)
        self.previous = None

    def update(self, h, area):
        """Return ``(left, reason)``; ``reason`` is ``None`` until steady."""
        h = h.astype(cp.float64)
        if self.previous is None:
            self.previous = h
            return float("inf"), None
        volume = float((h * area).sum())
        moved = float((cp.abs(h - self.previous) * area).sum())
        self.previous = h
        left = moved / max(volume, 1.0e-30) / self.closed
        return left, self.rule.update({"left": left})


class _QuadtreeFloodHost:
    """Steady-state flood solver alternating GraphFloodRelax and refinement.

    A GraphFloodRelax Program on a D4 tree it builds, ``tree``, from ``dem``
    and the tree options, and closes with ``close()``. ``h`` and ``z`` are
    device views; the GraphFlood parameters are attributes (``relaxation``,
    ``precipitation``, ...), the rain rate is ``rain_rate`` (m/s, ``set_rain``).

    Parameters
    ----------
    be : Backend
        ``cupy`` backend.
    dem : ndarray, shape (ny, nx)
        Finest-resolution bed elevation.
    dx : float
        Finest cell side.
    rain : float
        Rain rate, in m/s.
    levels : int or ndarray
        Starting uniform level, leaves having side ``dx * 2**levels``, or a
        ``(ny, nx)`` level map.
    max_level : int, optional
        Coarsest level of the tree; defaults to ``levels``.
    criterion : {"h", "q", "speed", "u", "v"} or sequence of them
        Quantity refined on, compared in absolute value, see
        :func:`pyfastflow.quadtree.condition_flags`. ``speed`` is
        ``Qo / (h * width)``; ``u`` and ``v`` are its x and y components along
        the MFD weights; ``q`` is speed times depth.
    threshold : float or sequence
        A leaf is flagged for refinement at or above this value, on any quantity.
    coarsen_below : float or sequence, optional
        A leaf is flagged for coarsening below this value, on every quantity.
    refine_neighbours : bool, default=False
        Flag the face neighbours of a leaf at or above a threshold as well.
    capacity : int, optional
        Largest leaf count; defaults to half the finest raster. Program cost
        follows this number, not the current leaf count.
    manning, relaxation, solver, local_minima
        GraphFloodRelax ``friction_coefficient``, ``relaxation``,
        ``analytical_solver`` and ``mfd_local_minima``.
    iterations_per_check, tol, window, eps
        Steady state, see :class:`WaterLeft`.
    fast_cycles, fast_relaxation, fast_iterations
        Fast phase: refinements done without a steady-state check, the
        relaxation used for them and the iterations between them.
    outlet_mask : ndarray, optional
        Outlet cells for the tree; defaults to the domain edges.
        :func:`pyfastflow.quadtree.footprint_outlets` gives the footprint's edges.
    bed_percentile : float, optional
        A leaf's bed is this percentile of its finest cells. ``None``: their mean.
    nodata_mask : ndarray, optional
        Non-zero marks a no-data cell, as does a NaN in ``dem``.
    """

    def __init__(self, be, dem, dx, rain, *, levels=5, max_level=None, criterion="h", threshold=0.05,
                 coarsen_below=None, refine_neighbours=False, capacity=None, manning=0.033, relaxation=0.1,
                 solver="bottom_up", local_minima="carve_cordonnier",
                 iterations_per_check=20, tol=0.02, window=10, eps=0.01,
                 fast_cycles=0, fast_relaxation=0.2, fast_iterations=5,
                 outlet_mask=None, nodata_mask=None, bed_percentile=None):
        check_conditions(criterion, threshold, coarsen_below)
        dem, nodata = footprint(np.asarray(dem, dtype=np.float32), nodata_mask)
        self._start(be, dem, rain, solver, local_minima, manning,
                    **tree_options(dem, levels, dx, max_level, capacity, outlet_mask, nodata))
        self._settings(dx, rain, criterion, threshold, coarsen_below, refine_neighbours, relaxation,
                       iterations_per_check, tol, window, eps, fast_cycles, fast_relaxation, fast_iterations)
        self.bed = transfer.bed_raster(dem, nodata is not None, bed_percentile)
        self._begin()

    def _start(self, be, dem, rain, solver, local_minima, manning, **options):
        """Build the program: its grid from ``options``, the rain as a per-leaf field."""
        leaves = dem.size // 2 if options.get("capacity") is None else int(options["capacity"])
        super().__init__(be, **options, analytical_solver=solver, mfd_local_minima=local_minima,
                         precipitation=np.full((1, leaves), float(rain), np.float32),
                         friction_coefficient=manning)

    def _settings(self, dx, rain, criterion, threshold, coarsen_below, refine_neighbours, relaxation,
                  iterations_per_check, tol, window, eps, fast_cycles, fast_relaxation, fast_iterations):
        self.criterion, self.threshold = criterion, threshold
        self.refine_neighbours = bool(refine_neighbours)
        self.coarsen_below = coarsen_below
        self.slow_relaxation, self.iterations_per_check = float(relaxation), int(iterations_per_check)
        self.tol, self.window, self.eps = tol, window, eps
        self.fast_cycles, self.fast_relaxation = int(fast_cycles), float(fast_relaxation)
        self.fast_iterations = int(fast_iterations)
        self.rain_rate, self.dx = float(rain), float(dx)
        self.source_map = None
        self.hold_map = None

    def _begin(self):
        self.z[...] = self._padded_bed()
        self.reset_h()
        self.stop_reason = None
        self.left_unsplit = 0
        self.iterations = 0
        self._fresh = True
        self._warm = False

    def set_source(self, raster=None, hold=None):
        """Set the discharge entering the domain, from the next solve on.

        Parameters
        ----------
        raster : ndarray, shape (ny, nx), optional
            Discharge per finest cell, in m3/s. ``None``: no source.
        hold : ndarray, shape (ny, nx), optional
            Non-zero cells: the leaves over them split down to level 0 at the
            next refinement and never merge.
        """
        self.source_map = None if raster is None else transfer.FromRaster(np.asarray(raster, np.float32), "sum")
        self.hold_map = None if hold is None else transfer.FromRaster(np.asarray(hold, np.float32), "max")
        self._apply_source()
        self._fresh = True

    def set_rain(self, rain):
        """Set the rain rate (m/s), from the next solve on: the steady state is sought again."""
        self.rain_rate = float(rain)
        self._apply_source()
        self._fresh = True

    def _apply_source(self):
        """A leaf rains its source over its area, on top of the rain."""
        tree = self.tree
        rate = cp.full(tree.capacity, self.rain_rate, dtype=cp.float32)
        if self.source_map is not None:
            area = (self.dx * self.dx) * 4.0 ** tree.level.astype(cp.float64)
            q = self.source_map.sample(tree, tree.level, tree.x, tree.y, cp.float64)
            rate[: tree.n] += (q / area).astype(cp.float32)
        dims = tree.dims
        self.precipitation.from_numpy(cp.asnumpy(rate).reshape(dims["ny"], dims["nx"]))

    def source_total(self):
        """Discharge entering the domain now, in m3/s."""
        if self.source_map is None:
            return 0.0
        tree = self.tree
        q = self.source_map.sample(tree, tree.level, tree.x, tree.y, cp.float64)
        return float(q[tree.active].sum())

    def _padded_bed(self):
        tree = self.tree
        out = cp.zeros(tree.capacity, cp.float32)
        out[: tree.n] = self.bed.sample(tree, tree.level, tree.x, tree.y, cp.float32)
        return out

    def reset(self):
        """Back to dry on the current tree, with no fast phase, as no refinement will end it."""
        self.reset_h()
        self.fast_cycles = 0
        self.stop_reason = None
        self.left_unsplit = 0
        self.iterations = 0
        self._fresh = True
        self._warm = False

    @property
    def h(self):
        """Water depth per leaf, as a device array of ``capacity`` entries."""
        return self._handle("h").array.reshape(-1)

    @property
    def z(self):
        """Bed elevation per leaf, as a device array of ``capacity`` entries."""
        return self._handle("z").array.reshape(-1)

    def to_raster(self, field):
        """Return a per-leaf field as a host array on the finest raster."""
        return self.tree.to_raster(field)

    def speed(self):
        """Return ``Qo / (h * width)`` per leaf, zero where dry."""
        h = self.h
        width = self._handle("flow_width").array.reshape(-1)
        q = self._handle("Qo").array.reshape(-1)
        wet = h > 1.0e-6
        return cp.where(wet, q / cp.where(wet, h * width, 1.0), 0.0)

    def velocity(self):
        """Return ``(u, v)`` per leaf: the speed along the MFD weights of the D4 faces."""
        speed = self.speed()
        w = self._handle("weights").array.reshape(self.tree.capacity, -1)
        return (speed * (w[:, 4] + w[:, 5] - w[:, 2] - w[:, 3]),
                speed * (w[:, 6] + w[:, 7] - w[:, 0] - w[:, 1]))

    def quantity(self, name):
        """Return the absolute value of a refinement quantity per current leaf."""
        n = self.tree.n
        if name == "h":
            return cp.abs(self.h[:n])
        if name == "speed":
            return cp.abs(self.speed()[:n])
        if name == "q":
            return cp.abs(self.speed()[:n] * self.h[:n])
        return cp.abs(self.velocity()[0 if name == "u" else 1][:n])

    def indicator(self):
        """Return the first refinement quantity per current leaf."""
        return self.quantity(condition_names(self.criterion)[0])

    def flags(self):
        """Return the per-leaf update flags for the current state."""
        flags = condition_flags(self.tree, self.quantity, self.criterion, self.threshold, self.coarsen_below,
                                self.refine_neighbours)
        return flags if self.hold_map is None else hold_flags(self.tree, flags, self.hold_map)

    def _cell_area(self):
        return (self.dx * self.dx) * 4.0 ** self.tree.level.astype(cp.float64)

    def advance(self):
        """Run one check's iterations; return ``(left, reason)``, see :class:`WaterLeft`."""
        if not self._warm:
            self.warmup()
            self._warm = True
        if self._fresh:
            self._fast = self.fast_cycles > 0
            relaxation = self.fast_relaxation if self._fast else self.slow_relaxation
            self._count = self.fast_iterations if self._fast else self.iterations_per_check
            self.relaxation.set(relaxation)
            self._check = WaterLeft(relaxation, self._count,
                                    tol=self.tol, window=self.window, eps=self.eps)
            self._area = self._cell_area()
            self._check.update(self.h[: self.tree.n], self._area)
            self.iterations = 0
            self._fresh = False
        self.run(self._count)
        self.iterations += self._count
        left, reason = self._check.update(self.h[: self.tree.n], self._area)
        return left, "fast" if self._fast else reason

    def refine(self):
        """Apply the flags; return the number of leaves added, or ``None`` when none could be."""
        flags, self.left_unsplit = self.tree.fit_flags(self.flags(), lambda: split_priority(
            self.tree, self.quantity, self.criterion, self.threshold, self.hold_map))
        before = self.tree.n
        self._fresh = True
        self.fast_cycles = max(self.fast_cycles - 1, 0)
        try:
            after = self.tree.adapt(flags, self.transfer_fields("tree"))
        except ValueError as error:
            if "exceed" not in str(error):
                raise
            self.stop_reason = str(error)
            self.fast_cycles = 0
            return None
        self._apply_source()
        if after == before:
            self.stop_reason = f"{self.left_unsplit} splits do not fit {self.tree.capacity} leaves" if self.left_unsplit else "no leaf changed"
            self.fast_cycles = 0
            return None
        return after - before


def _build_program():
    b = relax_builder("QuadtreeFlood", structure=(build_quadtree, TREE_OPTIONS))
    # What a tree update moves, in this order.
    b.transfer("tree", [("z", lambda f: f.bed), ("h", lambda f: transfer.Depth(f.z))])
    return finish_relax(b.freeze(bases=(_QuadtreeFloodHost,)))


QuadtreeFlood = _build_program()
QuadtreeFlood.__doc__ = _QuadtreeFloodHost.__doc__
