"""Taichi and Quadrants templates for flow receivers."""

import math

from ._closure_shared import _tensor_annotation
from ..core.model import Helper, Kernel

_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# distance/slope helpers
# ---------------------------------------------------------------------------


def _dist_from_k_tmpl(ctx, i, k):
    return ctx.grid.dist(i, k)


def _dist_from_k_corrected_tmpl(ctx, i, k):
    d = ctx.grid.dist(i, k)
    if k == 0 or k == 2 or k == 5 or k == 7:
        d = d / _SQRT2
    return d


def _dist_between_nodes_tmpl(ctx, i, j):
    return ctx.grid.dist_between_nodes(i, j)


def _dist_between_nodes_corrected_tmpl(ctx, i, j):
    d = ctx.grid.dist_between_nodes(i, j)
    if d > ctx.grid.DX.get(0) * 1.1:
        d = d / _SQRT2
    return d


def _slope_from_values_k_tmpl(ctx, i, zi, hi, zj, hj, k):
    # (zi-zj)+(hi-hj) rather than (zi+hi)-(zj+hj) - avoids float cancellation
    # when z dominates h in magnitude.
    return ((zi - zj) + (hi - hj)) / ctx.dist_from_k_corrected(i, k)


def _slope_between_nodes_tmpl(ctx, vi, vj, i, j):
    return (vi - vj) / ctx.dist_between_nodes_corrected(i, j)


# ---------------------------------------------------------------------------
# rand_unit(i, k): hash_u32 mixing node, neighbour direction and seed
# ---------------------------------------------------------------------------


def _rand_unit_tmpl(ctx, i, k):
    key = ctx.bk.u32(ctx.SEED.get(0))
    key ^= ctx.bk.u32(i) * ctx.bk.u32(374761393)
    key ^= ctx.bk.u32(k) * ctx.bk.u32(668265263)
    hashed = ctx.hash_u32(key)
    return float(hashed) / 4294967296.0


def build_distance_slope_helpers(grid, *, topology: str, diagonal_partition_correction: bool):
    """
    dist_from_k_corrected/dist_between_nodes_corrected/slope_from_values_k/
    slope_between_nodes, each with ``grid`` as its part ``grid``.
    ``diagonal_partition_correction`` only changes anything
    when `topology == "D8"` - the "corrected" distance helpers otherwise
    simply call straight through to `grid`'s own dist_from_k/
    dist_between_nodes, no correction applied.

    Returns {name: Helper}.

    """
    d8 = topology == "D8"
    correct = diagonal_partition_correction and d8

    dist_from_k_tmpl = _dist_from_k_corrected_tmpl if correct else _dist_from_k_tmpl
    dist_between_tmpl = _dist_between_nodes_corrected_tmpl if correct else _dist_between_nodes_tmpl

    dist_from_k_corrected = Helper(dist_from_k_tmpl, grid=grid)
    dist_between_nodes_corrected = Helper(dist_between_tmpl, grid=grid)

    slope_from_values_k = (
        Helper(_slope_from_values_k_tmpl, dist_from_k_corrected=dist_from_k_corrected)
    )
    slope_between_nodes = (
        Helper(_slope_between_nodes_tmpl, dist_between_nodes_corrected=dist_between_nodes_corrected)
    )

    return {
        "dist_from_k_corrected": dist_from_k_corrected,
        "dist_between_nodes_corrected": dist_between_nodes_corrected,
        "slope_from_values_k": slope_from_values_k,
        "slope_between_nodes": slope_between_nodes,
    }


def build_rand_unit(hash_u32):
    """
    rand_unit(i, k) ``Helper``, reading the parameter `SEED`, with the
    caller-supplied ``hash_u32`` helper from :mod:`pyfastflow.noise` as a part.

    """
    return Helper(_rand_unit_tmpl, hash_u32=hash_u32)


def build_receivers(
    *,
    backend: str,
    backend_mod,
    grid,
    hash_u32,
    mode: str,
    topology: str,
    diagonal_partition_correction: bool,
    h_aware: bool,
):
    """
    Build one closure-backend `receivers` ``Kernel`` (data args (z, rec) or
    (z, h, rec) depending on `h_aware`) plus the distance/slope (and, for
    mode="stochastic", rand_unit) ``Helper`` recipes it is made of - picking one
    of four kernel body variants (mode x h_aware), never branching on either
    inside a single kernel body.

    `hash_u32` is the noise module's public hash_u32 ``Helper``, reused
    here rather than re-implemented, so rand_unit and noise's own white_unit
    share the exact same integer hash. Required, and only used, when
    mode="stochastic".

    `grid`'s parameters (NX/NY/DX/N_NEIGHBOURS, plus NODATA_MASK/
    OUTLET_MASK if `grid` has them) resolve in the namespace group ``grid``,
    one entry each for the kernel and every helper that has `grid` as a
    part.

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.
    grid : Group
    hash_u32 : Helper
        Required for randomized modes.
    mode : str
        "steepest", "stochastic", or "slope_weighted_fixed".
    topology : str
        "D4" or "D8".
    diagonal_partition_correction : bool
    h_aware : bool

    Returns
    -------
    dict
        {name: Helper/Kernel} - the distance/slope helpers
        plus "receivers", plus "rand_unit" when mode="stochastic".

    """
    out = build_distance_slope_helpers(grid, topology=topology, diagonal_partition_correction=diagonal_partition_correction)
    slope = out["slope_from_values_k"]
    T = _tensor_annotation(backend_mod, backend)

    if mode in ("stochastic", "slope_weighted_fixed"):
        out["rand_unit"] = build_rand_unit(hash_u32)

    if mode == "steepest" and not h_aware:

        def receivers_tmpl(ctx, z: T, rec: T):
            for i in z:
                if ctx.grid.can_out(i):
                    rec[i] = i
                    continue
                r = i
                sr = 0.0
                for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                    j = ctx.grid.neighbour(i, k)
                    valid = j != -1
                    tsr = -1.0
                    if valid:
                        tsr = ctx.slope(i, z[i], 0.0, z[j], 0.0, k)
                    better = valid and tsr > sr
                    sr = tsr if better else sr
                    r = j if better else r
                rec[i] = r

    elif mode == "steepest" and h_aware:

        def receivers_tmpl(ctx, z: T, h: T, rec: T):
            for i in z:
                if ctx.grid.can_out(i):
                    rec[i] = i
                    continue
                r = i
                sr = 0.0
                for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                    j = ctx.grid.neighbour(i, k)
                    valid = j != -1
                    tsr = -1.0
                    if valid:
                        tsr = ctx.slope(i, z[i], h[i], z[j], h[j], k)
                    better = valid and tsr > sr
                    sr = tsr if better else sr
                    r = j if better else r
                rec[i] = r

    elif mode == "stochastic" and not h_aware:

        def receivers_tmpl(ctx, z: T, rec: T):
            for i in z:
                if ctx.grid.can_out(i):
                    rec[i] = i
                    continue
                r = i
                sr = 0.0
                for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                    j = ctx.grid.neighbour(i, k)
                    valid = j != -1
                    tsr = -1.0
                    if valid:
                        tsr = ctx.slope(i, z[i], 0.0, z[j], 0.0, k)
                        if tsr > 0.0:
                            tsr = ctx.rand_unit(i, k) * ctx.bk.sqrt(tsr)
                    better = valid and tsr > sr
                    sr = tsr if better else sr
                    r = j if better else r
                rec[i] = r

    elif mode == "stochastic" and h_aware:

        def receivers_tmpl(ctx, z: T, h: T, rec: T):
            for i in z:
                if ctx.grid.can_out(i):
                    rec[i] = i
                    continue
                r = i
                sr = 0.0
                for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                    j = ctx.grid.neighbour(i, k)
                    valid = j != -1
                    tsr = -1.0
                    if valid:
                        tsr = ctx.slope(i, z[i], h[i], z[j], h[j], k)
                        if tsr > 0.0:
                            tsr = ctx.rand_unit(i, k) * ctx.bk.sqrt(tsr)
                    better = valid and tsr > sr
                    sr = tsr if better else sr
                    r = j if better else r
                rec[i] = r

    elif mode == "slope_weighted_fixed" and not h_aware:

        def receivers_tmpl(ctx, z: T, rec: T):
            for i in z:
                if ctx.grid.can_out(i):
                    rec[i] = i
                    continue
                total = 0.0
                for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                    j = ctx.grid.neighbour(i, k)
                    if j != -1:
                        slope = ctx.slope(i, z[i], 0.0, z[j], 0.0, k)
                        if slope > 0.0:
                            total += slope
                if total <= 0.0:
                    rec[i] = i
                    continue
                draw = ctx.rand_unit(i, 0) * total
                selected = i
                for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                    j = ctx.grid.neighbour(i, k)
                    if j == -1:
                        continue
                    weight = ctx.slope(i, z[i], 0.0, z[j], 0.0, k)
                    if weight <= 0.0:
                        continue
                    selected = j
                    if draw < weight:
                        break
                    draw -= weight
                rec[i] = selected

    else:  # slope_weighted_fixed and h_aware

        def receivers_tmpl(ctx, z: T, h: T, rec: T):
            for i in z:
                if ctx.grid.can_out(i):
                    rec[i] = i
                    continue
                total = 0.0
                for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                    j = ctx.grid.neighbour(i, k)
                    if j != -1:
                        slope = ctx.slope(i, z[i], h[i], z[j], h[j], k)
                        if slope > 0.0:
                            total += slope
                if total <= 0.0:
                    rec[i] = i
                    continue
                draw = ctx.rand_unit(i, 0) * total
                selected = i
                for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                    j = ctx.grid.neighbour(i, k)
                    if j == -1:
                        continue
                    weight = ctx.slope(i, z[i], h[i], z[j], h[j], k)
                    if weight <= 0.0:
                        continue
                    selected = j
                    if draw < weight:
                        break
                    draw -= weight
                rec[i] = selected

    parts = {"rand_unit": out["rand_unit"]} if mode in ("stochastic", "slope_weighted_fixed") else {}
    out["receivers"] = Kernel(receivers_tmpl, grid=grid, slope=slope, **parts)
    return out
