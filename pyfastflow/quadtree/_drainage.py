"""Static quadtree level maps fitted to the drainage of a DEM and its
forcing (CuPy).

``drainage_discharge`` routes the input once on the bed: one pass of
``GraphFloodVanilla`` (D4, local minima carved, h = 0), precipitation
rain + source / dx^2, so Qi (m3/s) is the drainage area weighted by the
input (rain over its upstream cells plus any point inflow upstream).

``drainage_level_map`` turns it into the coarsest level allowed per cell:

  - drainage lines: Qi >= ``q_line`` (m3/s);
  - HAND, the height above the nearest line cell (Euclidean nearest);
  - flow distance: the length (m) of the D8 steepest-descent path (local
    minima carved, ``flow_distance``) from a cell down to the first line
    cell it reaches; infinite when the path leaves the domain first;
  - near cells, by ``near``: "hand" |HAND| <= ``hand_max`` (m), "flow" flow
    distance <= ``flow_max`` (m), "or" either, "and" both. HAND keeps the
    floodplains next to the lines fine (cells far below their nearest line
    cell belong to another valley and are not); the flow distance keeps the
    slopes that drain into a line within a short path, however high above
    it;
  - fine cells (level 0): the lines and the near cells;
  - away from the fine cells the level grows with the distance d to them
    (cells): level = floor(log2(1 + d / ``band``)), at most ``max_level``:
    ``band`` cells of level 0 around the fine cells, then about ``2 band``
    cells per level.

``drainage_levels`` does both for a DEM with no-data (NaN cells,
``footprint``): the routing takes the no-data cells as outlets at the
lowest valid bed, they are never lines nor fine; the outlets are
``outlet_mask`` (None: the edges) and the valid cells next to a no-data
cell (``footprint_outlets``). Its level map, outlets and no-data mask make
the tree (``Quadtree``, ``DynamicQuadtree`` or a flood solver's
``levels``, ``outlet_mask``, ``nodata_mask``).

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
from dataclasses import dataclass

import cupy as cp
import numpy as np

from ._ops import footprint, footprint_outlets
from ..core import require_backend


def drainage_discharge(be, z, dx, *, rain=0.0, source=None, outlet_mask=None, manning=0.033,
                       local_minima="carve_cordonnier", carve_slope_min=1.0e-4):
    """Qi (m3/s, device float64 (ny, nx)) of rain (m/s) plus ``source``
    (m3/s per cell) routed once on the bed (module docstring; ``z`` without
    NaN)."""
    be = require_backend(be)
    from pyfastflow.graphflood import GraphFloodVanilla

    z = np.ascontiguousarray(z, dtype=np.float32)
    ny, nx = z.shape
    precipitation = rain if source is None else (
        np.full((ny, nx), rain, dtype=np.float32) + np.asarray(source, np.float32) / dx ** 2)
    gf = GraphFloodVanilla(
        be, nx=nx, ny=ny, dx=float(dx), topology="D4",
        outlet="mask" if outlet_mask is not None else "edge",
        mfd_local_minima=local_minima, precipitation=precipitation,
        friction_coefficient=manning, friction_exponent=2.0 / 3.0,
        carve_slope_min=carve_slope_min, dt=0.0)
    try:
        if outlet_mask is not None:
            gf.outlet_mask.from_numpy(np.asarray(outlet_mask).astype(np.uint8))
        gf.z.from_numpy(z)
        gf.reset_h()
        gf.run(1)
        return gf.Qi.array.reshape(ny, nx).astype(cp.float64)
    finally:
        gf.close()


def flow_distance(be, z, dx, lines, *, outlet_mask=None):
    """Flow distance (m, device float64 (ny, nx)) from each cell down to the
    first ``lines`` cell on its D8 steepest-descent path, local minima
    carved (``SFDFlowProgram``, cordonnier_carve); inf when the path ends at
    an outlet (``outlet_mask``, None: the edges) without one. Pointer
    jumping on the receivers, the line cells as roots."""
    be = require_backend(be)
    from pyfastflow.flow import SFDFlowProgram

    z = np.ascontiguousarray(z, dtype=np.float32)
    ny, nx = z.shape
    flow = SFDFlowProgram(be, nx=nx, ny=ny, dx=float(dx), topology="D8",
                          local_minima="cordonnier_carve", accumulation="pointer_jump_push",
                          outlet="mask" if outlet_mask is not None else "edge")
    try:
        if outlet_mask is not None:
            flow.outlet_mask.from_numpy(np.asarray(outlet_mask).astype(np.uint8))
        flow.z.from_numpy(z)
        flow.route()
        flow.resolve_minima()
        rec = flow.rec.array.reshape(-1).astype(cp.int64)
    finally:
        flow.close()
    i = cp.arange(nx * ny, dtype=cp.int64)
    line = cp.asarray(lines, dtype=bool).reshape(-1)
    rec = cp.where(line, i, rec)
    step = float(dx) * cp.hypot((rec // nx - i // nx).astype(cp.float64),
                                (rec % nx - i % nx).astype(cp.float64))
    while True:
        nxt = rec[rec]
        if bool((nxt == rec).all()):
            break
        step = step + step[rec]
        rec = nxt
    return cp.where(line[rec], step, cp.inf).reshape(ny, nx)


def drainage_level_map(z, qi, *, q_line, hand_max, band, max_level, valid=None, near="hand",
                       flow_max=None, distance=None):
    """Level map (device int32 (ny, nx)) and the fine mask (module
    docstring); lines and fine cells among the ``valid`` cells only (bool
    (ny, nx), None: all). ``distance``: a callable of the line mask giving
    the flow distance (needed unless ``near`` is "hand")."""
    import cupyx.scipy.ndimage

    if near not in ("hand", "flow", "or", "and"):
        raise ArgumentError(f"drainage_level_map: near must be hand | flow | or | and, got {near!r}")
    z = cp.asarray(z, dtype=cp.float64)
    lines = cp.asarray(qi) >= float(q_line)
    valid = None if valid is None else cp.asarray(valid, dtype=bool)
    if valid is not None:
        lines &= valid
    if not bool(lines.any()):
        raise ArgumentError(f"drainage_level_map: no cell with Qi >= q_line = {q_line}")
    _, idx = cupyx.scipy.ndimage.distance_transform_edt(~lines, return_distances=True,
                                                        return_indices=True)
    by_hand = cp.abs(z - z[idx[0], idx[1]]) <= float(hand_max)
    if near == "hand":
        close = by_hand
    else:
        by_flow = distance(lines) <= float(flow_max)
        close = by_flow if near == "flow" else (by_hand | by_flow if near == "or" else by_hand & by_flow)
    fine = lines | close
    if valid is not None:
        fine &= valid
    d = cupyx.scipy.ndimage.distance_transform_edt(~fine)
    level = cp.floor(cp.log2(1.0 + d / float(band)))
    return cp.clip(level, 0, int(max_level)).astype(cp.int32), fine


@dataclass
class DrainageLevels:
    """Result of ``drainage_levels`` (host arrays, (ny, nx)): ``level_map``
    (int32), ``fine`` (bool), ``qi`` (m3/s), ``outlets`` (bool or None: the
    edges), ``nodata`` (bool or None), ``distance`` (m, None with ``near``
    hand), ``max_level``."""

    level_map: np.ndarray
    fine: np.ndarray
    qi: np.ndarray
    outlets: "np.ndarray | None"
    nodata: "np.ndarray | None"
    distance: "np.ndarray | None"
    max_level: int


def drainage_levels(be, z, dx, *, rain=0.0, source=None, outlet_mask=None, q_line=0.05,
                    hand_max=1.0, band=4, max_level=5, near="hand", flow_max=50.0,
                    manning=0.033):
    """Level map of a DEM fitted to its drainage (module docstring): ``z``
    (ny, nx, NaN: no-data), ``dx``, ``rain`` (m/s), ``source`` (m3/s per
    cell), ``outlet_mask`` (cells, None: the edges and the no-data
    borders), the level-map settings and the ``manning`` n of the routing.
    Returns a ``DrainageLevels``."""
    be = require_backend(be)
    z, nodata = footprint(np.asarray(z, dtype=np.float32))
    outlets = None if outlet_mask is None else np.asarray(outlet_mask) != 0
    z_route, route_out = z, outlets
    if nodata is not None:
        border = footprint_outlets(nodata)
        if outlets is None:
            outlets = border
        else:
            edge = np.zeros_like(border)
            edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
            outlets = (outlets & ~nodata) | (border & ~edge)
        z_route = np.where(nodata, np.nanmin(z), z).astype(np.float32)
        route_out = outlets | nodata
    qi = drainage_discharge(be, z_route, dx, rain=rain, source=source, outlet_mask=route_out,
                            manning=manning)
    found = {}

    def distance(lines):
        found["d"] = flow_distance(be, z_route, dx, lines, outlet_mask=route_out)
        return found["d"]

    level, fine = drainage_level_map(
        z_route, qi, q_line=q_line, hand_max=hand_max, band=band, max_level=max_level,
        valid=None if nodata is None else ~nodata, near=near, flow_max=flow_max, distance=distance)
    return DrainageLevels(cp.asnumpy(level), cp.asnumpy(fine), cp.asnumpy(qi), outlets, nodata,
                          cp.asnumpy(found["d"]) if "d" in found else None, int(max_level))


__all__ = ["DrainageLevels", "drainage_discharge", "drainage_level_map", "drainage_levels", "flow_distance"]
