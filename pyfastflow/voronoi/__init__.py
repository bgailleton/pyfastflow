"""Voronoi grids for CuPy, usable by kernels written against a grid.

:class:`Voronoi` puts one site in each leaf of a balanced quadtree and takes the
Voronoi cells of those sites as its cells. Links are orthogonal to their faces at
every resolution change. Compose ``grid.group`` into a feature and bind
``grid.parameters``, as with :func:`pyfastflow.grid.make_grid_group`.

Author: B.G (11/2026)
"""

from ..core import Backend, FrozenGroup, GroupBuilder, require_backend, share_leaf

_LEAVES = ("N", "CAPACITY", "DX0", "N_NEIGHBOURS", "LEVEL", "FLAGS", "PTR", "ADJ", "SLOTS",
           "X", "Y", "OX", "OY", "WIDTH", "DIST", "AREA", "NX", "NY", "MX", "MY", "BORDER", "SCALE", "REACH")


def make_voronoi_group(be: Backend, *, nodata: bool = False) -> FrozenGroup:
    """Return reusable Voronoi grid helpers.

    Parameters
    ----------
    be : Backend
        Target backend; must be ``cupy``.
    nodata : bool, default=False
        Make ``neighbour`` return -1 for links touching a no-data cell.

    Returns
    -------
    FrozenGroup
        Helpers with a parameter slot for each of ``N``, ``CAPACITY``, ``DX0``,
        ``N_NEIGHBOURS``, ``LEVEL``, ``FLAGS``, ``PTR``, ``ADJ``, ``SLOTS``,
        ``X``, ``Y``, ``OX``, ``OY``, ``WIDTH``, ``DIST``, ``AREA``, ``NX``, ``NY``,
        ``MX``, ``MY``, ``BORDER``, ``SCALE`` and ``REACH``.

        Shared with the regular grid: ``n()``, the index-space size and length
        of every per-cell field; ``neighbour(i, k)`` for ``k < N_NEIGHBOURS``,
        -1 on an empty slot; ``neighbour_raw(i, k)``, the same without the
        no-data test; ``reverse(k)``, the slot of i seen from neighbour(i, k),
        which is ``k``; ``dx(i)``, the square root of the area; ``area(i)``;
        ``dist(i, k)``, site distance, ``dx(i)`` on an empty slot;
        ``width(i, k)`` and ``flow_width(i, k)``, face length, ``dx(i)`` on an
        empty slot; ``dist_between_nodes(i, j)``, -1 unless linked;
        ``neighbour_and_distance(i, k, &j, &d)``; ``can_out(i)``;
        ``is_active(i)``; ``nodata(i)``.

        Shared with the quadtree: ``n_leaves()``, the current cell count, at
        most ``n()``; entries from there on are isolated no-data outlets;
        ``level(i)``, the level of the leaf holding the site; ``cx(i)`` and
        ``cy(i)``, the site; ``nbr_begin(i)``, ``nbr_end(i)`` and ``nbr_at(p)``,
        the direct link loop, which also visits no-data cells.

        Voronoi only: ``nbr_dist(p)`` and ``nbr_width(p)``, the geometry of a
        link in the direct loop. With ``faces=True`` on the grid:
        ``nbr_nx(p)``, ``nbr_ny(p)``, the unit normal from the row's site to the
        neighbour's; ``nbr_mx(p)``, ``nbr_my(p)``, the face midpoint relative to
        the row's site; ``border(i)``, the cell's length on the domain edge;
        ``scale(i)``, 4 area / perimeter; ``reach(i)``, 2 / sqrt(sum(width / dist)
        / area). The last two are the side of a square cell.

        ``DX``, ``NX``, ``NY``, ``delta``, ``face``, ``is_on_edge`` and
        ``which_edge`` do not exist here: kernels relying on the raster fail
        at compile.
    """
    be = require_backend(be)
    if be.family != "cupy":
        raise ValueError(f"make_voronoi_group: cupy only, got backend family {be.family!r}")
    from . import _cupy_blocks as blocks

    group = GroupBuilder()
    for leaf in _LEAVES:
        group.param(leaf)
    blocks.build_group(group, nodata=nodata)
    for leaf in _LEAVES:
        share_leaf(group, leaf)
    return group.freeze()


from ._grid import Conserved, FilledRaster, Voronoi

__all__ = ["make_voronoi_group", "Voronoi", "Conserved", "FilledRaster"]
