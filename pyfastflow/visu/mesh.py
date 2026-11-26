"""Triangle meshes and cell outlines of a quadtree or Voronoi grid, for plotting.

Everything is host data in finest-cell units, independent of any plotting
library. Set a vertex elevation with ``field[mesh.vertex_cell]``.

Author: B.G (11/2026)
"""

from typing import NamedTuple

import numpy as np


class CellMesh(NamedTuple):
    """A triangulated rectangle holding one vertex per cell.

    Attributes
    ----------
    x, y : ndarray, shape (m,)
        Vertices: the cell centres, then a rim on the domain edge.
    triangles : ndarray, shape (t, 3)
        Vertex indices.
    vertex_cell : ndarray, shape (m,)
        Cell giving each vertex its value.
    rim : ndarray, shape (r,)
        Vertices around the domain edge, in order.
    triangulation : scipy.spatial.Delaunay or None
        What :func:`mesh_weights` searches; ``None`` on a raster mesh.
    """

    x: np.ndarray
    y: np.ndarray
    triangles: np.ndarray
    vertex_cell: np.ndarray
    rim: np.ndarray
    triangulation: object


def raster_mesh(nx, ny):
    """Return the mesh of a raster, with row-major cell indices, stretched to the domain edge."""
    xx, yy = np.meshgrid(np.linspace(0.0, nx, nx), np.linspace(0.0, ny, ny))
    ids = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel(), ids[1:, :-1].ravel()
    triangles = np.concatenate((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))
    rim = np.concatenate((ids[0, :], ids[1:, -1], ids[-1, -2::-1], ids[-2:0:-1, 0]))
    return CellMesh(xx.ravel(), yy.ravel(), triangles, ids.ravel(), rim, None)


def _centres(grid):
    import cupy as cp

    if hasattr(grid, "site_x"):
        return cp.asnumpy(grid.site_x).astype(np.float64), cp.asnumpy(grid.site_y).astype(np.float64)
    half = 0.5 * 2.0 ** cp.asnumpy(grid.level).astype(np.float64)
    return cp.asnumpy(grid.x) + half, cp.asnumpy(grid.y) + half


def cell_mesh(grid):
    """Return the Delaunay mesh of a grid's cells; a rim vertex holds the cell it touches."""
    import cupy as cp
    from scipy.spatial import Delaunay

    nx, ny = grid.nx, grid.ny
    cell = grid.to_raster(cp.arange(grid.capacity, dtype=cp.float32)).astype(np.int64)
    cx, cy = _centres(grid)
    along_x, along_y = np.arange(nx + 1), np.arange(1, ny)
    last_col = np.minimum(along_x, nx - 1)
    rim_x = np.concatenate((along_x, np.full(ny - 1, nx), along_x[::-1], np.zeros(ny - 1))).astype(np.float64)
    rim_y = np.concatenate((np.zeros(nx + 1), along_y, np.full(nx + 1, ny), along_y[::-1])).astype(np.float64)
    rim_cell = np.concatenate((cell[0, last_col], cell[along_y, nx - 1], cell[ny - 1, last_col[::-1]],
                               cell[along_y[::-1], 0]))
    x, y = np.concatenate((cx, rim_x)), np.concatenate((cy, rim_y))
    triangulation = Delaunay(np.stack((x, y), 1))
    return CellMesh(x, y, triangulation.simplices, np.concatenate((np.arange(cx.size), rim_cell)),
                    cx.size + np.arange(rim_x.size), triangulation)


def mesh_weights(mesh, points):
    """Return ``(vertices, weights)`` of shape (p, 3) interpolating the mesh at ``points``, shape (p, 2)."""
    simplex = np.maximum(mesh.triangulation.find_simplex(points), 0)
    transform = mesh.triangulation.transform[simplex]
    bary = np.einsum("ijk,ik->ij", transform[:, :2, :2], points - transform[:, 2, :])
    return mesh.triangles[simplex], np.column_stack((bary, 1.0 - bary.sum(1)))


def cell_edges(grid, min_level=0):
    """Return the cell outlines as segments, shape (s, 2, 2).

    A segment is left out when every cell it borders is finer than ``min_level``.
    Quadtree leaves give their four sides; Voronoi cells their faces inside the domain.
    """
    import cupy as cp

    level = cp.asnumpy(grid.level)
    if hasattr(grid, "site_x"):
        from scipy.spatial import Voronoi

        nx, ny = grid.nx, grid.ny
        sx, sy = _centres(grid)
        ids = np.arange(sx.size)
        west, east = sx < nx / 2, sx >= nx / 2
        images = (np.concatenate((sx, sx[west] + nx, sx[east] - nx, sx, sx)),
                  np.concatenate((sy, sy[west], sy[east], -sy, 2 * ny - sy)))
        site = np.concatenate((ids, ids[west], ids[east], ids, ids))
        cells = Voronoi(np.stack(images, 1))
        ridges = np.array(cells.ridge_vertices)
        finite = (ridges >= 0).all(1)
        ends = cells.vertices[ridges[finite]]
        inside = ((ends[..., 0] >= 0) & (ends[..., 0] <= nx) & (ends[..., 1] >= 0) & (ends[..., 1] <= ny)).all(1)
        return ends[inside & (level[site[cells.ridge_points[finite]]].max(1) >= min_level)]
    shown = level >= min_level
    x0, y0 = cp.asnumpy(grid.x)[shown].astype(np.float64), cp.asnumpy(grid.y)[shown].astype(np.float64)
    s = 2.0 ** level[shown]
    corners = [np.stack(c, 1) for c in ((x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s))]
    return np.concatenate([np.stack((corners[a], corners[(a + 1) % 4]), 1) for a in range(4)])


__all__ = ["CellMesh", "raster_mesh", "cell_mesh", "mesh_weights", "cell_edges"]
