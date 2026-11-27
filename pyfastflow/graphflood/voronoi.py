"""GraphFlood relaxation to steady state on a Voronoi grid regridded from its results.

Advance the solver until it is steady, flag cells from ``h`` or the velocity,
then replace the grid. The bed is re-aggregated from the source DEM and depth
moves with a flat water surface and its volume kept, so each solve starts from
the last. Steadiness comes from :class:`pyfastflow.graphflood.WaterLeft`.
:class:`VoronoiFlood` is a GraphFloodRelax model on the mesh host
(``pyfastflow.graphflood.quadtree.MeshGraphFlood``) that builds and owns its
grid (``Declarations.structure``).

Author: B.G (11/2026)
"""

import cupy as cp

from ..core.model import Model
from ..flood.mesh import VoronoiGeometry
from .quadtree import MeshGraphFlood
from .relax import RelaxHost, declare_relax


class VoronoiFlood(MeshGraphFlood, RelaxHost, Model):
    """Steady-state flood solver alternating GraphFloodRelax and regridding.

    A GraphFloodRelax model on a Voronoi grid it builds, ``tree``, from
    ``dem`` and the grid options, and closes with ``close()``.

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
        Largest cell count; defaults to half the finest raster. Model cost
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

    geometry = VoronoiGeometry(slots=16)

    @classmethod
    def declare(cls, d):
        declare_relax(d, structure=(cls.geometry.build, cls.geometry.options))

    def __init__(self, be, dem, dx, rain, *, jitter=0.5, seed=0, slots=16, **options):
        super().__init__(be, dem, dx, rain, mesh={"jitter": jitter, "seed": seed, "slots": slots}, **options)

    def velocity(self):
        """Return ``(u, v)`` per cell: the speed along the MFD weights and link normals."""
        tree = self.tree
        n, slots = tree.n, tree.n_neighbours
        mask = tree._array("SLOTS")[:n].astype(cp.int64)
        start = tree._array("PTR")[:n].astype(cp.int64)
        speed = self.speed()
        weights = self._handle("weights").array.reshape(tree.capacity, -1)
        u, v = cp.zeros(tree.capacity, cp.float32), cp.zeros(tree.capacity, cp.float32)
        offset = cp.zeros(n, cp.int64)
        for k in range(slots):
            rows = cp.nonzero((mask >> k) & 1)[0]
            links = start[rows] + offset[rows]
            cp.add.at(u, rows, weights[rows, k] * tree._array("NX")[links])
            cp.add.at(v, rows, weights[rows, k] * tree._array("NY")[links])
            offset[rows] += 1
        return speed * u, speed * v

    def _regrid(self, level_map):
        try:
            self.geometry.regrid_state(self, level_map)
        except ValueError as error:
            if "exceed" not in str(error):
                raise
            self.stop_reason = str(error)
            return False
        return True


__all__ = ["VoronoiFlood"]
