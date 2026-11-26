"""What the Voronoi flood solvers share: the grid they build (``build_voronoi``,
``VORONOI_OPTIONS``), sources and the state moved by a regrid.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from pyfastflow.flood.quadtree._shared import TREE_OPTIONS, RainBudget
from pyfastflow.quadtree import transfer
from pyfastflow.voronoi import Voronoi

# Options of the grid a Voronoi flood program builds (ProgramBuilder.structure).
VORONOI_OPTIONS = {**TREE_OPTIONS, "jitter": 0.5, "seed": 0}


def build_voronoi(be, pool, *, level_map, dx, max_level, capacity, outlet_mask, nodata_mask, jitter, seed):
    """Voronoi grid of a flood (32 neighbour slots, faces): top level
    ``max_level`` (None: the largest of ``level_map``), ``capacity`` cells
    (None: half the raster)."""
    top = int(level_map.max()) if max_level is None else int(max_level)
    capacity = level_map.size // 2 if capacity is None else int(capacity)
    options = {} if outlet_mask is None else {"outlet_mask": outlet_mask}
    if nodata_mask is not None:
        options["nodata_mask"] = nodata_mask
    return Voronoi(be, pool, level_map, dx, top, jitter=jitter, seed=seed, capacity=capacity,
                   slots=32, faces=True, **options)


class VoronoiBudget(RainBudget):
    """Rain and sources over a Voronoi grid, and the move of a state to a new grid.

    The solver names its grid ``tree``. A source is the sum of the raster cells
    whose centre lies in a cell.
    """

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
        self.source_map = None if raster is None else transfer.FromRaster(np.asarray(raster, np.float32), "sum")
        self.hold_map = None if hold is None else np.asarray(hold, np.float32)
        field[...] = 0 if raster is None else tree.from_raster(self.source_map.raster, mode="sum", dtype=self.real)
        self._rain_tree_changed()

    def _held(self, flags):
        if self.hold_map is None:
            return flags
        tree = self.tree
        held = tree.from_raster(self.hold_map, mode="max", dtype=cp.float32)[: tree.n] != 0
        flags[held & (flags < 0)] = 0
        flags[held & (tree.level > 0) & tree.active] = 1
        return flags

    def _level_map(self, flags):
        """Return the level raster a set of per-leaf update flags asks for."""
        tree = self.tree
        field = cp.zeros(tree.capacity, cp.int32)
        field[: tree.n] = tree.level.astype(cp.int32) - cp.asarray(flags).astype(cp.int32)
        return tree.leaf_raster(field).astype(np.int32)

    def _regrid_state(self, level_map, vectors):
        """Move depth and per-cell vectors to a new grid, see :meth:`Voronoi.regrid_water`."""
        moved, lost = self.tree.regrid_water(self.h, self.z, self.bed, level_map, vectors=vectors,
                                             fields=self.transfer_fields("tree"))
        self._field("budget")[self._CUT] += lost
        self._rain_tree_changed()
        return moved
