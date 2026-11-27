"""GraphFlood relaxation to steady state on a quadtree refined by its own results.

Advance the solver until it is steady, flag leaves from ``h`` or the velocity,
then refine them. The bed is re-aggregated from the source DEM and depth moves
with a flat water surface and its volume kept, so each solve starts from the
last.

:class:`QuadtreeFlood` is a GraphFloodRelax model on the mesh host
(``pyfastflow.flood.mesh.MeshHost``) that builds and owns its tree
(``Declarations.structure``); ``refine`` moves z and h by the declared rules
(``Declarations.transfer``). ``MeshGraphFlood`` holds what it shares with
:class:`pyfastflow.graphflood.VoronoiFlood`.

Steadiness is read from :class:`WaterLeft`: the share of the water that still
has to move. An optional fast phase first refines ``fast_cycles`` times, every
``fast_iterations`` iterations at ``fast_relaxation``, without waiting for it.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from ..core.model import Model
from ..flood.mesh import MeshHost, TreeGeometry
from ..quadtree import transfer
from ._convergence import ConvergenceRule
from .relax import RelaxHost, declare_relax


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


class MeshGraphFlood(MeshHost):
    """Steady-state GraphFlood alternating relaxation and mesh updates, the
    host of :class:`QuadtreeFlood` and :class:`pyfastflow.graphflood.VoronoiFlood`
    (each sets ``geometry`` and defines ``velocity``).

    The rain and the sources are the per-cell field ``precipitation``: a
    cell rains its source over its area, on top of the rain rate
    ``rain_rate`` (m/s, ``set_rain``).
    """

    def __init__(self, be, dem, dx, rain, *, levels=5, max_level=None, criterion="h", threshold=0.05,
                 coarsen_below=None, refine_neighbours=False, capacity=None, manning=0.033, relaxation=0.1,
                 solver="bottom_up", local_minima="carve_cordonnier",
                 iterations_per_check=20, tol=0.02, window=10, eps=0.01,
                 fast_cycles=0, fast_relaxation=0.2, fast_iterations=5,
                 outlet_mask=None, nodata_mask=None, bed_percentile=None, mesh=None):
        leaves = np.asarray(dem).size // 2 if capacity is None else int(capacity)
        super().__init__(be, dem, dx, levels=levels, max_level=max_level, capacity=capacity,
                         outlet_mask=outlet_mask, nodata_mask=nodata_mask, criterion=criterion,
                         threshold=threshold, coarsen_below=coarsen_below, refine_neighbours=refine_neighbours,
                         mesh={**(mesh or {}), "bed_percentile": bed_percentile},
                         config=dict(analytical_solver=solver, mfd_local_minima=local_minima,
                                     precipitation=np.full((1, leaves), float(rain), np.float32),
                                     friction_coefficient=manning))
        self.slow_relaxation, self.iterations_per_check = float(relaxation), int(iterations_per_check)
        self.tol, self.window, self.eps = tol, window, eps
        self.fast_cycles, self.fast_relaxation = int(fast_cycles), float(fast_relaxation)
        self.fast_iterations = int(fast_iterations)
        self.rain_rate = float(rain)
        self.reset_h()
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
            Non-zero cells: the cells over them split down to level 0 at the
            next refinement and never merge.
        """
        self.geometry.maps(self, raster, hold)
        self._apply_source()
        self._fresh = True

    def set_rain(self, rain):
        """Set the rain rate (m/s), from the next solve on: the steady state is sought again."""
        self.rain_rate = float(rain)
        self._apply_source()
        self._fresh = True

    def _apply_source(self):
        """A cell rains its source over its area, on top of the rain."""
        tree = self.tree
        rate = cp.full(tree.capacity, self.rain_rate, dtype=cp.float32)
        if self.source_map is not None:
            q = self.geometry.source(self, cp.float64)[: tree.n]
            rate[: tree.n] += (q / self.area()).astype(cp.float32)
        dims = tree.dims
        self.precipitation.from_numpy(cp.asnumpy(rate).reshape(dims["ny"], dims["nx"]))

    def source_total(self):
        """Discharge entering the domain now, in m3/s."""
        if self.source_map is None:
            return 0.0
        return float(self.geometry.source(self, cp.float64)[: self.tree.n][self.tree.active].sum())

    def reset(self):
        """Back to dry on the current mesh, with no fast phase, as no refinement will end it."""
        self.reset_h()
        self.fast_cycles = 0
        self.stop_reason = None
        self.left_unsplit = 0
        self.iterations = 0
        self._fresh = True
        self._warm = False

    def speed(self):
        """Return ``Qo / (h * width)`` per cell, zero where dry."""
        h = self.h
        width = self._handle("flow_width").array.reshape(-1)
        q = self._handle("Qo").array.reshape(-1)
        wet = h > 1.0e-6
        return cp.where(wet, q / cp.where(wet, h * width, 1.0), 0.0)

    def quantity(self, name):
        """Return the absolute value of a refinement quantity per current cell."""
        n = self.tree.n
        if name == "h":
            return cp.abs(self.h[:n])
        if name == "speed":
            return cp.abs(self.speed()[:n])
        if name == "q":
            return cp.abs(self.speed()[:n] * self.h[:n])
        return cp.abs(self.velocity()[0 if name == "u" else 1][:n])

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
            self._area = self.area()
            self._check.update(self.h[: self.tree.n], self._area)
            self.iterations = 0
            self._fresh = False
        self.run(self._count)
        self.iterations += self._count
        left, reason = self._check.update(self.h[: self.tree.n], self._area)
        return left, "fast" if self._fast else reason

    def refine(self):
        """Apply the flags; return the number of cells added, or ``None`` when none could be."""
        flags = self.flags()
        before = self.tree.n
        self._fresh = True
        self.fast_cycles = max(self.fast_cycles - 1, 0)
        if not bool(cp.any(flags)):
            self.left_unsplit = 0
            self.stop_reason = "no leaf changed"
            self.fast_cycles = 0
            return None
        if not self.geometry.update(self, flags):
            self.fast_cycles = 0
            return None
        self._apply_source()
        if self.tree.n == before:
            self.stop_reason = (f"{self.left_unsplit} splits do not fit {self.tree.capacity} leaves"
                                if self.left_unsplit else "no leaf changed")
            self.fast_cycles = 0
            return None
        return self.tree.n - before


class QuadtreeFlood(MeshGraphFlood, RelaxHost, Model):
    """Steady-state flood solver alternating GraphFloodRelax and refinement.

    A GraphFloodRelax model on a D4 tree it builds, ``tree``, from ``dem``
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
        Largest leaf count; defaults to half the finest raster. Model cost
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

    geometry = TreeGeometry()

    @classmethod
    def declare(cls, d):
        declare_relax(d, structure=(cls.geometry.build, cls.geometry.options))
        # What a tree update moves, in this order.
        d.transfer("tree", [("z", lambda f: f.bed), ("h", lambda f: transfer.Depth(f.z))])

    def velocity(self):
        """Return ``(u, v)`` per leaf: the speed along the MFD weights of the D4 faces."""
        speed = self.speed()
        w = self._handle("weights").array.reshape(self.tree.capacity, -1)
        return (speed * (w[:, 4] + w[:, 5] - w[:, 2] - w[:, 3]),
                speed * (w[:, 6] + w[:, 7] - w[:, 0] - w[:, 1]))


__all__ = ["MeshGraphFlood", "QuadtreeFlood", "WaterLeft"]
