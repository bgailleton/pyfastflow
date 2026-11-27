"""
Tier 3: white-noise DEM -> reconstruction fill + flow correction -> MFD
drainage area via the persistent kernel, over every main grid combination.

cupy only: `persistent_mfd` has no closure-backend equivalent by design, and
the MFD topology / reconstruct-epsilon blocks it needs are cupy-only.

Per config (boundary normal/periodic_EW/periodic_NS x nodata off/on x outlet
edge/mask):
  1. white-noise DEM
  2. make_fill_reconstruct + solver -> filled / parent
  3. reconstruct-epsilon flow correction (hop-distance perturbation) ->
     dist
  4. build_mfd_topology(filled, dist) -> dirs / mfd_w / indegree
  5. make_accumulation(method="persistent_mfd"), source = 1.0

Checks:
  - accum finite and non-negative;
  - no stuck cell (every indegree drained to <= 0);
  - no interior MFD sink: every live cell with no outgoing direction is a
    can_out node;
  - mass balance across the outlets: accum summed over the can_out nodes ==
    number of live (non-nodata) cells, to a small relative tolerance (MFD
    weights are fractional f32).

Both `q_init` (nodata cells seed 0 source) and `dirs_weights` (nodata cells
get `dirs == 0`, no outgoing edges) gate on nodata, so no host-side
workaround is needed here - nodata cells are source-free no-ops.

Author: B.G (08/2026)
"""

import math

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no cupy device", allow_module_level=True)
except Exception:
    pytest.skip("no cupy device", allow_module_level=True)

from pyfastflow.core import Backend
from pyfastflow.flow._verify_depressions import make_noisy_terrain

DX = 1.0
SEED = 2024
SIDE = 128
BLOCK = 256
NN = 8

_CONFIGS = [
    (boundary, nodata, custom_outlet)
    for boundary in ("normal", "periodic_EW", "periodic_NS")
    for nodata in (False, True)
    for custom_outlet in (False, True)
]
_IDS = [f"{b}-{'nd' if nd else 'x'}-{'mask' if mo else 'edge'}" for b, nd, mo in _CONFIGS]


def _edge_can_out(boundary: str, nx: int, ny: int) -> np.ndarray:
    m = np.zeros((ny, nx), dtype=bool)
    if boundary in ("normal", "periodic_EW"):
        m[0, :] = True
        m[-1, :] = True
    if boundary in ("normal", "periodic_NS"):
        m[:, 0] = True
        m[:, -1] = True
    return m.ravel()


@pytest.mark.parametrize("boundary,nodata,custom_outlet", _CONFIGS, ids=_IDS)
def test_accum_mfd(boundary, nodata, custom_outlet):
    from pyfastflow.core.pool.cupy_pool import CupyPool
    from pyfastflow.flow import (
        make_accumulation,
        make_fill_reconstruct,
        make_fill_reconstruct_solver,
        make_mfd_topology,
    )
    from pyfastflow.core.model import Namespace, compile_sequence
    from pyfastflow.flow._cupy_mfd_accum import init_frontier_mfd
    from pyfastflow.flow import _cupy_reconstruct_epsilon
    from pyfastflow.grid import make_grid_group, make_grid_parameters

    bk = Backend.from_name("cupy")
    Param, dt = bk.ParameterCls, bk.dtypes
    i32, f32 = dt["i32"], dt["f32"]
    u8, u32 = np.dtype(np.uint8), np.dtype(np.uint32)
    nx = ny = SIDE
    n = nx * ny
    outlet_cfg = "mask" if custom_outlet else "edge"

    pool = CupyPool()
    grid = make_grid_group(bk, topology="D8", boundary=boundary, nodata=nodata, outlet=outlet_cfg)
    gp = make_grid_parameters(bk, pool, nx, ny, DX, topology="D8", nodata=nodata, outlet=outlet_cfg)

    z_np = make_noisy_terrain(nx, ny, SEED).copy()
    nodata_np = np.zeros(n, dtype=np.uint8)
    if nodata:
        blob = np.zeros((ny, nx), dtype=np.uint8)
        blob[ny // 4 : ny // 2, nx // 4 : nx // 2] = 1
        nodata_np = blob.ravel()
        z_np[nodata_np == 1] = 9999.0
        gp["NODATA_MASK"].set(nodata_np)
    if custom_outlet:
        om = np.zeros((ny, nx), dtype=np.uint8)
        om[0, :] = 1
        outlet_np = om.ravel()
        gp["OUTLET_MASK"].set(outlet_np)
        can_out = outlet_np.astype(bool)
    else:
        can_out = _edge_can_out(boundary, nx, ny)

    z = pool.get_data(f32, (n,))
    z.from_numpy(z_np)
    filled = pool.get_data(f32, (n,))
    parent = pool.get_data(i32, (n,))
    frontier = pool.get_data(i32, (2 * n,))
    max_passes = 4 * max(nx, ny)
    counters = pool.get_data(i32, (max_passes + 2,))
    queued_gen = pool.get_data(i32, (n,))
    counters.from_numpy(np.zeros(max_passes + 2, dtype=np.int32))
    queued_gen.from_numpy(np.full(n, -1, dtype=np.int32))
    pass_p = Param("PASS", dtype="i32", mode="scalar", value=0, pool=pool)
    active_p = Param("ACTIVE", dtype="i32", mode="scalar", value=0, pool=pool)

    recon = make_fill_reconstruct(bk, grid, nx=nx, ny=ny)
    def build(recipe, **values):
        return compile_sequence(recipe, bk, Namespace(values, groups={"grid": gp}))

    solver = build(make_fill_reconstruct_solver(bk, recon, nx=nx, ny=ny, max_passes=max_passes),
                   z=z, filled=filled, parent=parent, frontier=frontier, counters=counters,
                   queued_gen=queued_gen, pass_index=pass_p, active=active_p)
    solver()
    solver.close()

    # --- reconstruct-epsilon flow correction: dist ------------------------
    dist = pool.get_data(f32, (n,))
    dist2 = pool.get_data(f32, (n,))
    anc = pool.get_data(i32, (n,))
    anc2 = pool.get_data(i32, (n,))

    hops_init = build(_cupy_reconstruct_epsilon.build_hops_init(n_flat=n), parent=parent, filled=filled,
                      dist=dist, anc=anc)
    hj = _cupy_reconstruct_epsilon.build_hops_jump(n_flat=n)
    hops_fwd = build(hj, dist_in=dist, anc_in=anc, dist_out=dist2, anc_out=anc2)
    hops_bwd = build(hj, dist_in=dist2, anc_in=anc2, dist_out=dist, anc_out=anc)

    hops_rounds = math.ceil(math.log2(max(2, n))) + 1
    if hops_rounds % 2:
        hops_rounds += 1

    hops_init()
    for _ in range(hops_rounds // 2):
        hops_fwd()
        hops_bwd()

    # --- MFD topology on filled, with dist as the flat tie-break ---------
    dirs = pool.get_data(u8, (n,))
    mfd_w = pool.get_data(f32, (n * NN,))
    indegree = pool.get_data(i32, (n,))

    topo = make_mfd_topology(
        bk, grid, method="surface", n_flat=n, topology="D8",
        diagonal_partition_correction=True,
    )
    dirs_weights = build(topo["dirs_weights"], filled=filled, dist=dist, dirs=dirs, mfd_w=mfd_w)
    indegree_reset = build(topo["indegree_reset"], indegree=indegree)
    indegree_count = build(topo["indegree_count"], dirs=dirs, indegree=indegree)

    indegree_reset()
    dirs_weights()
    indegree_count()

    # --- persistent MFD accumulation, source = 1.0 ----------------------
    accum_h = pool.get_data(f32, (n,))
    frontier0 = pool.get_data(i32, (n,))
    frontier1 = pool.get_data(i32, (n,))
    count = pool.get_data(i32, (3,))
    barrier = pool.get_data(u32, (1,))

    source_p = Param("SRC", dtype="f32", mode="const", value=1.0, pool=pool)
    accum = make_accumulation(bk, grid, method="persistent_mfd", n_flat=n, n_neighbours=NN)

    q_init = build(accum["q_init"], SOURCE=source_p, accum=accum_h)
    q_init()

    n0 = init_frontier_mfd(indegree.array, frontier0.array)
    count.array[0] = n0
    count.array[1] = 0
    barrier.array[0] = 0

    persistent = build(accum["accum"], frontier0=frontier0, frontier1=frontier1, count=count,
                       barrier=barrier, dirs=dirs, mfd_w=mfd_w, accum=accum_h, indegree=indegree)
    persistent()

    got = accum_h.to_numpy().astype(np.float64)
    dirs_np = dirs.to_numpy()
    live = nodata_np == 0

    assert np.all(np.isfinite(got)), "non-finite accum"
    assert got.min() >= -1e-3, f"negative accum (min {got.min():.3e})"

    n_stuck = int((indegree.to_numpy() > 0).sum())
    assert n_stuck == 0, f"{n_stuck} stuck cell(s) - frontier stalled"

    interior_sinks = int(np.count_nonzero((dirs_np == 0) & live & ~can_out))
    assert interior_sinks == 0, f"{interior_sinks} live sink(s) that are not outlets"

    n_live = int(np.count_nonzero(live))
    outlet_mass = float(got[can_out].sum())
    assert outlet_mass == pytest.approx(n_live, rel=1e-4), (
        f"mass balance: {outlet_mass:.3f} at outlets vs {n_live} live cells"
    )

    for compiled in (hops_init, hops_fwd, hops_bwd, dirs_weights, indegree_reset,
                     indegree_count, q_init, persistent):
        compiled.close()
    pool.clear_all(force=True)
