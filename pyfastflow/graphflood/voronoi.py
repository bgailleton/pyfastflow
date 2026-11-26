"""GraphFlood relaxation to steady state on a Voronoi grid regridded from its results.

Advance the solver until it is steady, flag cells from ``h`` or the velocity,
then replace the grid. The bed is re-aggregated from the source DEM and depth
moves with a flat water surface and its volume kept, so each solve starts from
the last. Steadiness comes from :class:`pyfastflow.graphflood.WaterLeft`.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from ..quadtree import check_conditions, condition_flags, footprint, transfer
from ..voronoi import FilledRaster, Voronoi
from .quadtree import QuadtreeFlood, WaterLeft
from .relax import GraphFloodRelax


class VoronoiFlood(QuadtreeFlood):
    """Steady-state flood solver alternating GraphFloodRelax and regridding.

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
        Starting uniform level, or a ``(ny, nx)`` level map.
    max_level : int, optional
        Coarsest level of the grid; defaults to ``levels``.
    jitter, seed : float, int
        Site positions, see :class:`pyfastflow.voronoi.Voronoi`.
    slots : int, default=16
        Link slots per cell. Kernels loop over them and ``weights`` holds that
        many per cell. A regrid needing more sets ``stop_reason``.
    criterion : {"h", "q", "speed", "u", "v"} or sequence of them
        Quantity refined on, compared in absolute value, see
        :func:`pyfastflow.quadtree.condition_flags`. ``speed`` is
        ``Qo / (h * width)``; ``u`` and ``v`` are its components along the MFD
        weights and the link normals; ``q`` is speed times depth.
    threshold : float or sequence
        A cell is flagged for refinement at or above this value, on any quantity.
    coarsen_below : float or sequence, optional
        A cell is flagged for coarsening below this value, on every quantity.
    refine_neighbours : bool, default=False
        Flag the linked neighbours of a cell at or above a threshold as well.
    capacity : int, optional
        Largest cell count; defaults to half the finest raster. Program cost
        follows this number, not the current cell count.
    manning, relaxation, solver, local_minima
        GraphFloodRelax ``friction_coefficient``, ``relaxation``,
        ``analytical_solver`` and ``mfd_local_minima``.
    iterations_per_check, tol, window, eps
        Steady state, see :class:`pyfastflow.graphflood.WaterLeft`.
    fast_cycles, fast_relaxation, fast_iterations
        Fast phase: regrids done without a steady-state check, the relaxation
        used for them and the iterations between them.
    outlet_mask : ndarray, optional
        Outlet cells for the grid; defaults to the cells on a domain edge.
    bed_percentile : float, optional
        A cell's bed is this percentile of the finest cells it holds. ``None``: their mean.
    nodata_mask : ndarray, optional
        Non-zero marks a no-data cell, as does a NaN in ``dem``.
    """

    def __init__(self, be, dem, dx, rain, *, levels=5, max_level=None, jitter=0.5, seed=0, slots=16,
                 criterion="h", threshold=0.05, coarsen_below=None, refine_neighbours=False, capacity=None,
                 manning=0.033, relaxation=0.1, solver="bottom_up", local_minima="carve_cordonnier",
                 iterations_per_check=20, tol=0.02, window=10, eps=0.01,
                 fast_cycles=0, fast_relaxation=0.2, fast_iterations=5,
                 outlet_mask=None, nodata_mask=None, bed_percentile=None):
        check_conditions(criterion, threshold, coarsen_below)
        dem, nodata = footprint(np.asarray(dem, dtype=np.float32), nodata_mask)
        self.be, self.criterion, self.threshold = be, criterion, threshold
        self.refine_neighbours = bool(refine_neighbours)
        self.coarsen_below = coarsen_below
        self.relaxation, self.iterations_per_check = float(relaxation), int(iterations_per_check)
        self.tol, self.window, self.eps = tol, window, eps
        self.fast_cycles, self.fast_relaxation = int(fast_cycles), float(fast_relaxation)
        self.fast_iterations = int(fast_iterations)
        self.rain, self.dx = float(rain), float(dx)
        self.pool = be.PoolCls()
        capacity = dem.size // 2 if capacity is None else int(capacity)
        level_map = levels if isinstance(levels, np.ndarray) else np.full(dem.shape, levels, np.int32)
        top = int(level_map.max()) if max_level is None else int(max_level)
        options = {} if outlet_mask is None else {"outlet_mask": outlet_mask}
        if nodata is not None:
            options["nodata_mask"] = nodata
        self.tree = Voronoi(be, self.pool, level_map, dx, top, jitter=jitter, seed=seed, capacity=capacity,
                            slots=slots, faces=True, **options)
        dims = self.tree.dims
        self.gf = GraphFloodRelax(
            be, tree=self.tree, topology=self.tree.topology, analytical_solver=solver,
            mfd_local_minima=local_minima, precipitation=np.full((dims["ny"], dims["nx"]), self.rain, np.float32),
            friction_coefficient=manning, **dims,
        )
        if bed_percentile is not None:
            self.bed = transfer.FromRaster(dem, "percentile", q=float(bed_percentile))
        else:
            self.bed = transfer.FromRaster(dem, "mean") if nodata is None else FilledRaster(dem)
        self.gf.z.array[...] = self._padded_bed()
        self.gf.reset_h()
        self.stop_reason = None
        self.iterations = 0
        self._fresh = True
        self._warm = False
        self.source_map = None
        self.hold_map = None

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
        self.source_map = None if raster is None else np.asarray(raster, np.float32)
        self.hold_map = None if hold is None else np.asarray(hold, np.float32)
        self._apply_source()
        self._fresh = True

    def _source(self):
        return self.tree.from_raster(self.source_map, mode="sum", dtype=cp.float64)[: self.tree.n]

    def _area(self):
        return (self.dx * self.dx) * self.tree.area.astype(cp.float64)

    def _apply_source(self):
        """A cell rains its source over its area, on top of the rain."""
        tree = self.tree
        rate = cp.full(tree.capacity, self.rain, dtype=cp.float32)
        if self.source_map is not None:
            rate[: tree.n] += (self._source() / self._area()).astype(cp.float32)
        dims = tree.dims
        self.gf.precipitation.from_numpy(cp.asnumpy(rate).reshape(dims["ny"], dims["nx"]))

    def source_total(self):
        """Discharge entering the domain now, in m3/s."""
        if self.source_map is None:
            return 0.0
        return float(self._source()[self.tree.active].sum())

    def _padded_bed(self):
        return self.tree.from_raster(self.bed.raster, mode=self.bed.op, dtype=cp.float32, q=self.bed.q)

    def velocity(self):
        """Return ``(u, v)`` per cell: the speed along the MFD weights and link normals."""
        tree = self.tree
        n, slots = tree.n, tree.n_neighbours
        mask = tree._array("SLOTS")[:n].astype(cp.int64)
        start = tree._array("PTR")[:n].astype(cp.int64)
        speed = self.speed()
        weights = self.gf._handle("weights").array.reshape(tree.capacity, -1)
        u, v = cp.zeros(tree.capacity, cp.float32), cp.zeros(tree.capacity, cp.float32)
        offset = cp.zeros(n, cp.int64)
        for k in range(slots):
            rows = cp.nonzero((mask >> k) & 1)[0]
            links = start[rows] + offset[rows]
            cp.add.at(u, rows, weights[rows, k] * tree._array("NX")[links])
            cp.add.at(v, rows, weights[rows, k] * tree._array("NY")[links])
            offset[rows] += 1
        return speed * u, speed * v

    def flags(self):
        """Return the per-leaf update flags for the current state."""
        tree = self.tree
        flags = condition_flags(tree, self.quantity, self.criterion, self.threshold, self.coarsen_below,
                                self.refine_neighbours)
        if self.hold_map is not None:
            held = tree.from_raster(self.hold_map, mode="max", dtype=cp.float32)[: tree.n] != 0
            flags[held & (flags < 0)] = 0
            flags[held & (tree.level > 0) & tree.active] = 1
        return flags

    def advance(self):
        """Run one check's iterations; return ``(left, reason)``, see :class:`WaterLeft`."""
        if not self._warm:
            self.gf.warmup()
            self._warm = True
        if self._fresh:
            self._fast = self.fast_cycles > 0
            relaxation = self.fast_relaxation if self._fast else self.relaxation
            self._count = self.fast_iterations if self._fast else self.iterations_per_check
            self.gf.relaxation.set(relaxation)
            self._check = WaterLeft(relaxation, self._count, tol=self.tol, window=self.window, eps=self.eps)
            self._cell_area = self._area()
            self._check.update(self.h[: self.tree.n], self._cell_area)
            self.iterations = 0
            self._fresh = False
        self.gf.run(self._count)
        self.iterations += self._count
        left, reason = self._check.update(self.h[: self.tree.n], self._cell_area)
        return left, "fast" if self._fast else reason

    def refine(self):
        """Regrid from the flags; return the number of cells added, or ``None`` when none could be."""
        tree = self.tree
        flags = self.flags()
        before = tree.n
        self._fresh = True
        self.fast_cycles = max(self.fast_cycles - 1, 0)
        if not bool(cp.any(flags)):
            self.stop_reason = "no leaf changed"
            self.fast_cycles = 0
            return None
        field = cp.zeros(tree.capacity, cp.int32)
        field[: tree.n] = tree.level.astype(cp.int32) - flags.astype(cp.int32)
        try:
            tree.regrid_water(self.h, self.z, self.bed, tree.leaf_raster(field).astype(np.int32))
        except ValueError as error:
            if "exceed" not in str(error):
                raise
            self.stop_reason = str(error)
            self.fast_cycles = 0
            return None
        self._apply_source()
        if tree.n == before:
            self.stop_reason = "no leaf changed"
            self.fast_cycles = 0
            return None
        return tree.n - before
