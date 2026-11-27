"""Numerical verification for flow accumulation."""

from pyfastflow.core.context.errors import ArgumentError
import sys
from collections import deque

import numpy as np
from scipy.ndimage import gaussian_filter

DX = 1.0
SEED = 2024
# Grid side length; n_flat is always passed to make_accumulation explicitly
# throughout (make_grid_group's Group carries no parameter values to
# default it off - see flow/__init__.py's _resolve_n_flat).
# Override to a smaller power of two if this exhausts free GPU memory - the
# rake-compress donor buffers are n_flat*n_neighbours int32 each (two of
# them), the dominant cost.
SIDE = 1024


def numpy_topological_accum(rec: np.ndarray, source: np.ndarray) -> np.ndarray:
    """
    Reference accumulation: sum `source` along the receiver forest `rec`
    defines, in float64, via one indegree-driven topological pass (leaves
    first). O(n).

    """
    n = rec.shape[0]
    q = source.astype(np.float64).copy()
    indeg = np.zeros(n, dtype=np.int64)
    is_root = rec == np.arange(n)
    np.add.at(indeg, rec[~is_root], 1)
    dq = deque(int(i) for i in range(n) if indeg[i] == 0)
    while dq:
        i = dq.popleft()
        r = rec[i]
        if r != i:
            q[r] += q[i]
            indeg[r] -= 1
            if indeg[r] == 0:
                dq.append(int(r))
    return q


def make_smooth_terrain(nx: int, ny: int, seed: int) -> np.ndarray:
    """
    Spatially-correlated elevation: i.i.d. uniform noise passed through a
    Gaussian blur (sigma ~ 1% of the grid side). Plain i.i.d. per-cell noise
    makes ~1/(n_neighbours+1) of the interior nodes local minima independent
    of their surroundings, which packs pits so densely that every receiver
    chain is only a few hops long and no basin accumulates more than a
    handful of cells - not a real test of f32 summation order at scale. A
    Gaussian blur introduces the spatial correlation real topography has, so
    local minima are basin-scale rather than cell-scale and receiver chains
    actually run the width of a basin.

    """
    rng = np.random.default_rng(seed)
    raw = rng.random((ny, nx))
    sigma = max(nx, ny) * 0.02
    smooth = gaussian_filter(raw, sigma=sigma, mode="reflect")
    return smooth.astype(np.float32).ravel()


def max_chain_depth(rec: np.ndarray) -> int:
    """
    Longest root distance (number of receiver hops to reach a self-receiver)
    over the whole graph, via iterative path compression - O(n) amortized,
    no python recursion (which would blow the recursion limit on a
    million-node chain).

    """
    n = rec.shape[0]
    depth = np.full(n, -1, dtype=np.int64)
    depth[rec == np.arange(n)] = 0
    for i in range(n):
        if depth[i] != -1:
            continue
        path = []
        j = i
        while depth[j] == -1:
            path.append(j)
            j = rec[j]
        base = int(depth[j])
        for node in reversed(path):
            base += 1
            depth[node] = base
    return int(depth.max())


def run(backend: str):
    if backend == "taichi":
        import taichi as ti
        ti.init(arch=ti.gpu)
    elif backend == "quadrants":
        import quadrants as qd
        qd.init(arch=qd.gpu)
    elif backend != "cupy":
        raise ArgumentError(f"unknown backend {backend!r}")

    from ..core import Backend
    from ..grid import make_grid_group, make_grid_parameters
    from ..core.model import Namespace, compile_sequence
    from . import make_accumulation, make_receivers

    _bk = Backend.from_name(backend); ParamCls, dtypes = _bk.ParameterCls, _bk.dtypes
    i32, f32 = dtypes["i32"], dtypes["f32"]

    nx = ny = SIDE
    n = nx * ny
    nn = 8  # D8

    def upload(handle, arr):
        handle.from_numpy(arr)

    def download(handle):
        return handle.to_numpy()

    pool = _bk.pool()
    grid_group = make_grid_group(_bk, topology="D8", boundary="normal", outlet="edge")
    grid_params = make_grid_parameters(_bk, pool, nx, ny, DX, topology="D8", outlet="edge")

    z_np = make_smooth_terrain(nx, ny, SEED)
    source_np = np.ones(n, dtype=np.float32)

    z = pool.get_data(f32, (n,))
    rec = pool.get_data(i32, (n,))
    upload(z, z_np)


    recv = make_receivers(_bk, grid_group, topology="D8", mode="steepest")
    recv_kernel = compile_sequence(recv["receivers"], _bk,
                                   Namespace({"z": z, "rec": rec}, groups={"grid": grid_params}))
    recv_kernel()

    rec_np = download(rec).astype(np.int64)
    depth = max_chain_depth(rec_np)
    ref = numpy_topological_accum(rec_np, source_np)
    max_q_ref = float(ref.max())

    def make_source_param(mode, array):
        if mode in ("const", "scalar"):
            return ParamCls("SRC", dtype="f32", mode=mode, value=1.0, pool=pool)
        return ParamCls("SRC", dtype="f32", mode="field", value=array, pool=pool, shape=(n,))

    def _run_once(recipe, **values):
        # compile, run once, then release the compiled object's hold on its
        # Parameters so the source/iteration Parameters can be destroyed afterwards.
        c = compile_sequence(recipe, _bk, Namespace(values, groups={"grid": grid_params}))
        c()
        c.close()

    def run_atomic(source_p):
        accum = make_accumulation(_bk, grid_group, method="atomic", n_flat=n)
        q = pool.get_data(f32, (n,))
        if "q_init" in accum:
            _run_once(accum["q_init"], SOURCE=source_p, q=q)
        _run_once(accum["accum"], SOURCE=source_p, rec=rec, q=q)
        got = download(q).astype(np.float64)
        pool.release_data(q)
        return got

    def run_rake_compress(source_p):
        iteration_p = ParamCls("ITER", dtype="i32", mode="scalar", value=0, pool=pool)
        accum = make_accumulation(_bk, grid_group, method="rake_compress", n_flat=n, n_neighbours=nn)
        q = pool.get_data(f32, (n,))
        donors = pool.get_data(i32, (n * nn,))
        ndonors = pool.get_data(i32, (n,))
        donors_alt = pool.get_data(i32, (n * nn,))
        ndonors_alt = pool.get_data(i32, (n,))
        q_alt = pool.get_data(f32, (n,))
        src = pool.get_data(i32, (n,))

        _run_once(accum["sequence"], rec=rec, q=q, donors=donors, ndonors=ndonors,
                  donors_alt=donors_alt, ndonors_alt=ndonors_alt, q_alt=q_alt, src=src,
                  SOURCE=source_p, ITER=iteration_p)

        got = download(q).astype(np.float64)

        for h in (q, donors, ndonors, donors_alt, ndonors_alt, q_alt, src):
            pool.release_data(h)
        iteration_p.destroy()
        return got

    def run_pointer_jump_push(source_p):
        accum = make_accumulation(_bk, grid_group, method="pointer_jump_push", n_flat=n)
        q = pool.get_data(f32, (n,))
        work = pool.get_data(i32, (n,))
        work2 = pool.get_data(i32, (n,))
        q_work = pool.get_data(f32, (n,))

        _run_once(accum["sequence"], SOURCE=source_p, q=q, work=work, work2=work2, q_work=q_work, rec=rec)

        got = download(q).astype(np.float64)
        for h in (q, work, work2, q_work):
            pool.release_data(h)
        return got

    modes = ["const", "scalar", "field"] if backend == "taichi" else ["field"]
    rows = []
    for mode in modes:
        source_p = make_source_param(mode, source_np)
        got_atomic = run_atomic(source_p)
        got_rake = run_rake_compress(source_p)
        got_pjp = run_pointer_jump_push(source_p)
        source_p.destroy()

        for name, got in (("atomic", got_atomic), ("rake_compress", got_rake), ("pointer_jump_push", got_pjp)):
            abs_diff = float(np.max(np.abs(got - ref)))
            rel_diff = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1.0)))
            rows.append((mode, name, abs_diff, rel_diff, float(got.max())))

        rows.append((mode, "atomic_vs_rake", float(np.max(np.abs(got_atomic - got_rake))),
                     float(np.max(np.abs(got_atomic - got_rake) / np.maximum(np.abs(got_atomic), 1.0))), None))
        rows.append((mode, "atomic_vs_pjp", float(np.max(np.abs(got_atomic - got_pjp))),
                     float(np.max(np.abs(got_atomic - got_pjp) / np.maximum(np.abs(got_atomic), 1.0))), None))

    # source=1.0 makes every partial sum an exact integer, and f32 represents
    # every integer up to 2**24 exactly regardless of summation order - so
    # the block above is expected to show 0.0 deviation everywhere as long as
    # max_q_reference stays under 2**24, no matter how deep or wide the
    # receiver graph is. This second, non-integer source pass is the direct
    # check of that: same receiver graph, weights that cannot all land on
    # exact binary fractions, so the three summation orders' rounding should
    # actually separate.
    rng2 = np.random.default_rng(SEED + 1)
    source_noninteger_np = (rng2.random(n).astype(np.float32) * 2.0 + 0.1)
    ref_noninteger = numpy_topological_accum(rec_np, source_noninteger_np)
    source_p = make_source_param("field", source_noninteger_np)
    got_atomic = run_atomic(source_p)
    got_rake = run_rake_compress(source_p)
    got_pjp = run_pointer_jump_push(source_p)
    source_p.destroy()
    for name, got in (("atomic", got_atomic), ("rake_compress", got_rake), ("pointer_jump_push", got_pjp)):
        abs_diff = float(np.max(np.abs(got - ref_noninteger)))
        rel_diff = float(np.max(np.abs(got - ref_noninteger) / np.maximum(np.abs(ref_noninteger), 1.0)))
        rows.append(("noninteger", name, abs_diff, rel_diff, float(got.max())))
    rows.append(("noninteger", "atomic_vs_rake", float(np.max(np.abs(got_atomic - got_rake))),
                 float(np.max(np.abs(got_atomic - got_rake) / np.maximum(np.abs(got_atomic), 1.0))), None))
    rows.append(("noninteger", "atomic_vs_pjp", float(np.max(np.abs(got_atomic - got_pjp))),
                 float(np.max(np.abs(got_atomic - got_pjp) / np.maximum(np.abs(got_atomic), 1.0))), None))

    recv_kernel.close()
    pool.release_data(z)
    pool.release_data(rec)
    return n, depth, max_q_ref, rows


# ---------------------------------------------------------------------------
# persistent_mfd (cupy-only) - method="persistent_mfd" of make_accumulation.
#
# ``persistent_mfd`` accumulates over a supplied receiver mask and weight
# pair. This standalone verifier constructs a small topology directly in
# NumPy. ``_MFD_D8_DR`` and
# `_MFD_D8_DC` are the exact same 8 offsets, same k order, as grid's own
# `_delta` table (_cupy_blocks.py's build_helpers) - the persistent kernel
# calls `ctx.grid.neighbour_raw(u, k)` on the real grid to resolve a set mask
# bit, so the reference topology's own row/col arithmetic has to agree with
# the grid's or the two would silently walk to different cells. Restricting
# every candidate direction to a strictly-greater flat index (row-major)
# makes the fabricated graph acyclic by construction - no priority-flood /
# depression handling involved, this is a synthetic DAG, not a terrain.
# ---------------------------------------------------------------------------

_MFD_D8_DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int64)
_MFD_D8_DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int64)
MFD_SIDE = 256
MFD_KEEP_PROB = 0.6


def make_synthetic_mfd_topology(nx: int, ny: int, seed: int):
    """
    Fabricate an acyclic MFD receiver mask (u8, one bitmask/cell) + dense
    per-direction weights (f32, 8/cell, unset directions left 0.0) over an
    nx*ny D8 grid with "normal" (non-wrapping) boundaries - the same
    boundary convention this file's `run()` builds with elsewhere.

    Every direction whose neighbour would fall outside [0, nx)x[0, ny) is
    dropped (mirrors what a real MFD topology builder's own bounds check
    would do); every surviving candidate is independently kept with
    probability MFD_KEEP_PROB and restricted to a strictly greater flat
    index (row-major) - guaranteeing the whole graph is a DAG regardless of
    which candidates survive. A cell with no surviving candidate is a sink
    (mask 0) - fine, it just never propagates further, same as a
    self-receiver in the SFD convention.

    Returns (dirs: u8[n], mfd_w: f32[n*8], indegree: i64[n]) - all plain
    numpy, in this grid's own flat/row-major indexing.

    """
    n = nx * ny
    rng = np.random.default_rng(seed)
    rows = np.arange(n) // nx
    cols = np.arange(n) % nx

    dirs = np.zeros(n, dtype=np.uint8)
    mfd_w = np.zeros(n * 8, dtype=np.float32)
    indegree = np.zeros(n, dtype=np.int64)

    for i in range(n):
        r, c = int(rows[i]), int(cols[i])
        candidates = []
        for k in range(8):
            nr, nc = r + int(_MFD_D8_DR[k]), c + int(_MFD_D8_DC[k])
            if nr < 0 or nr >= ny or nc < 0 or nc >= nx:
                continue
            j = nr * nx + nc
            if j <= i:
                continue
            if rng.random() < MFD_KEEP_PROB:
                candidates.append((k, j))
        if not candidates:
            continue
        weights = rng.random(len(candidates)).astype(np.float64) + 0.1
        weights /= weights.sum()
        mask = 0
        for (k, j), w in zip(candidates, weights):
            mask |= (1 << k)
            mfd_w[i * 8 + k] = np.float32(w)
            indegree[j] += 1
        dirs[i] = np.uint8(mask)

    return dirs, mfd_w, indegree


def numpy_kahn_mfd_accum(dirs: np.ndarray, mfd_w: np.ndarray, indegree: np.ndarray, source: np.ndarray) -> np.ndarray:
    """
    Reference MFD accumulation: Kahn-queue topological pass (leaves first,
    i.e. indegree==0 first) over the fabricated (dirs, mfd_w, indegree)
    graph, in float64. O(n * 8).

    """
    n = dirs.shape[0]
    accum = source.astype(np.float64).copy()
    indeg = indegree.copy()
    dq = deque(int(i) for i in range(n) if indeg[i] == 0)
    while dq:
        u = dq.popleft()
        au = accum[u]
        mask = int(dirs[u])
        base = u * 8
        # neighbour indices are recomputed the same way the persistent
        # kernel's neighbour_raw does (row/col + D8 offset), since this
        # graph representation stores only the mask + weights, not the
        # resolved neighbour flat indices themselves.
        row, col = divmod(u, _MFD_NX[0])
        for k in range(8):
            if not (mask & (1 << k)):
                continue
            nr, nc = row + int(_MFD_D8_DR[k]), col + int(_MFD_D8_DC[k])
            j = nr * _MFD_NX[0] + nc
            accum[j] += au * mfd_w[base + k]
            indeg[j] -= 1
            if indeg[j] == 0:
                dq.append(int(j))
    return accum


# mutable 1-element box so numpy_kahn_mfd_accum (defined above run_mfd_cupy)
# can read the grid width without threading nx through every call in this
# already-fixed reference-function signature; set once in run_mfd_cupy.
_MFD_NX = [0]


def run_mfd_cupy():
    """
    cupy-only verification of method="persistent_mfd": builds a
    MFD_SIDE x MFD_SIDE synthetic DAG (make_synthetic_mfd_topology), runs
    the persistent-kernel accumulation with a unit source, and compares
    against numpy_kahn_mfd_accum. Returns (n_flat, max_abs, max_rel, max_got,
    max_ref, n_stuck).

    """
    from ..core import Backend
    from ..grid import make_grid_group, make_grid_parameters
    from ..core.model import Namespace, compile_sequence
    from . import make_accumulation
    from ._cupy_mfd_accum import init_frontier_mfd

    be = Backend.from_name("cupy")
    Param, Pool, i32, f32 = be.ParameterCls, be.pool, be.dtypes["i32"], be.dtypes["f32"]
    nx = ny = MFD_SIDE
    n = nx * ny
    _MFD_NX[0] = nx

    dirs_np, mfd_w_np, indegree_np = make_synthetic_mfd_topology(nx, ny, SEED + 2)
    source_np = np.ones(n, dtype=np.float32)
    ref = numpy_kahn_mfd_accum(dirs_np, mfd_w_np, indegree_np, source_np)

    pool = Pool()
    grid_group = make_grid_group(be, topology="D8", boundary="normal", outlet="edge")
    grid_params = make_grid_parameters(be, pool, nx, ny, DX, topology="D8", outlet="edge")
    source_p = Param("SRC", dtype="f32", mode="const", value=1.0, pool=pool)

    dirs = pool.get_data(np.dtype(np.uint8), (n,))
    mfd_w = pool.get_data(f32, (n * 8,))
    indegree = pool.get_data(i32, (n,))
    accum_h = pool.get_data(f32, (n,))
    frontier0 = pool.get_data(i32, (n,))
    frontier1 = pool.get_data(i32, (n,))
    count = pool.get_data(i32, (3,))
    barrier = pool.get_data(np.dtype(np.uint32), (1,))

    dirs.array.set(dirs_np)
    mfd_w.array.set(mfd_w_np)
    indegree.array.set(indegree_np.astype(np.int32))

    accum = make_accumulation(be, grid_group, method="persistent_mfd", n_flat=n, n_neighbours=8)

    def build(recipe, **values):
        return compile_sequence(recipe, be, Namespace(values, groups={"grid": grid_params}))

    _qc = build(accum["q_init"], SOURCE=source_p, accum=accum_h)
    _qc()
    _qc.close()

    n0 = init_frontier_mfd(indegree.array, frontier0.array)
    count.array[0] = n0
    count.array[1] = 0
    barrier.array[0] = 0

    accum_h_args = dict(frontier0=frontier0, frontier1=frontier1, count=count, barrier=barrier,
                        dirs=dirs, mfd_w=mfd_w, accum=accum_h, indegree=indegree)

    _ac = build(accum["accum"], **accum_h_args)
    _ac()
    _ac.close()

    got = accum_h.array.get().astype(np.float64)
    n_stuck = int((indegree.array.get() > 0).sum())

    max_abs = float(np.max(np.abs(got - ref)))
    max_rel = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1.0)))
    max_got = float(got.max())
    max_ref = float(ref.max())

    for h in (dirs, mfd_w, indegree, accum_h, frontier0, frontier1, count, barrier):
        pool.release_data(h)
    source_p.destroy()

    return n, max_abs, max_rel, max_got, max_ref, n_stuck


# ---------------------------------------------------------------------------
# make_mfd_topology (cupy-only) on a real terrain, then persistent_mfd.
#
# Per method, the GPU chain is the one MFDFlowProgram runs: steepest
# receivers, then for the Cordonnier methods the receiver snapshot, the
# optimized carve and the receiver rank / fill, then dirs_weights, the
# indegree and the persistent accumulation. Each stage is checked against
# numpy computed from the GPU's own inputs to that stage, so a mismatch
# points at the stage: rank and path-maximum fill from the carved `rec`;
# the receiver masks and weights from the same f32 formulas as the kernels
# (exact masks expected); the indegree from the masks; the accumulation by
# a Kahn pass over the GPU graph, plus the cells left with a positive
# indegree (a cycle) and the unit source arriving at the sinks.
# ---------------------------------------------------------------------------

MFD_TOPOLOGY_METHODS = ("surface", "cordonnier_rank", "cordonnier_fill")


def numpy_receiver_rank_fill(rec: np.ndarray, z: np.ndarray):
    """
    Number of receiver links from each node to its self-receiver, and the
    maximum of `z` along that path (the node and the root included).

    """
    n = rec.shape[0]
    rank = np.full(n, -1, dtype=np.int64)
    filled = z.astype(np.float32).copy()
    roots = rec == np.arange(n)
    rank[roots] = 0
    for i in range(n):
        if rank[i] != -1:
            continue
        path = []
        j = i
        while rank[j] == -1:
            path.append(j)
            j = int(rec[j])
        for node in reversed(path):
            r = int(rec[node])
            rank[node] = rank[r] + 1
            filled[node] = max(filled[node], filled[r])
    return rank, filled


def numpy_mfd_dirs_weights(method, nx, ny, z, rank=None, rec_initial=None, rec=None):
    """
    Receiver masks (u8) and weights (f32, 8 per cell) of `method` on a D8
    grid with edge outlets and no diagonal correction, in f32 with the
    kernels' operation order: slopes over the cell's neighbours in k order,
    weights slope / sum of slopes. `z` is the surface the slopes are taken
    on (`filled` for cordonnier_fill, the raw elevation otherwise, with a
    zero flat distance for surface).

    """
    n = nx * ny
    f = np.float32
    row, col = np.divmod(np.arange(n), nx)
    interior = (row > 0) & (row < ny - 1) & (col > 0) & (col < nx - 1)
    diag = f(f(DX) * f(np.sqrt(2.0)))
    slopes = np.zeros((n, 8), dtype=f)
    nbr = np.zeros((n, 8), dtype=np.int64)
    ulp = np.nextafter(z, f(1.0e30)) - z
    for k in range(8):
        j = np.where(interior, (row + _MFD_D8_DR[k]) * nx + col + _MFD_D8_DC[k], 0)
        nbr[:, k] = j
        d = diag if k in (0, 2, 5, 7) else f(DX)
        zj = z[j]
        if method == "cordonnier_fill":
            drop = np.where(z > zj, z - zj,
                            np.where((z == zj) & (rank > rank[j]), ulp * (rank - rank[j]).astype(f), f(0)))
            s = np.where(drop > 0, drop / d, f(0))
        else:
            s = ((z - zj) + f(0)) / d
            if method == "cordonnier_rank":
                s = np.where(rank[j] < rank, s, f(0))
            s = np.maximum(s, f(0))
        slopes[:, k] = np.where(interior, s, f(0))
    if method == "cordonnier_rank":
        forced = interior & (rec_initial != rec)
        hit = (nbr == rec[:, None]) & forced[:, None]
        first = hit & (np.cumsum(hit, axis=1) == 1)
        slopes[forced] = np.where(first[forced], f(1), f(0))
    total = np.zeros(n, dtype=f)
    for k in range(8):
        total = (total + slopes[:, k]).astype(f)
    weights = np.where(total[:, None] > 0, slopes / np.where(total > 0, total, f(1))[:, None], f(0)).astype(f)
    dirs = ((slopes > 0) * (1 << np.arange(8))).sum(axis=1).astype(np.uint8)
    return dirs, weights.ravel()


def run_mfd_topology_cupy(method: str):
    """
    cupy-only verification of make_mfd_topology(method) on a smooth
    MFD_SIDE x MFD_SIDE terrain, followed by persistent_mfd with a unit
    source. Returns a dict of the stage checks.

    """
    from ..core import Backend
    from ..core.model import Namespace, compile_sequence
    from ..grid import make_grid_group, make_grid_parameters
    from . import make_accumulation, make_depression_solver, make_depressions, make_mfd_topology, make_receivers
    from ._cupy_mfd_accum import init_frontier_mfd

    be = Backend.from_name("cupy")
    Param = be.ParameterCls
    f32, i32, i64, u8 = (be.dtypes[k] for k in ("f32", "i32", "i64", "u8"))
    u32 = np.dtype(np.uint32)
    nx = ny = MFD_SIDE
    n = nx * ny
    _MFD_NX[0] = nx

    pool = be.pool()
    grid = make_grid_group(be, topology="D8", boundary="normal", outlet="edge")
    grid_params = make_grid_parameters(be, pool, nx, ny, DX, topology="D8", outlet="edge")
    shapes = {
        f32: ("z", "z_prime", "filled", "filled_alt", "dist", "accum"),
        i32: ("rec", "rec_initial", "rec_jump", "rec_scratch", "bid", "basin_saddlenode", "basin_route", "b_rcv",
              "ancestor", "ancestor_alt", "rank", "rank_alt", "indegree", "frontier0", "frontier1"),
        i64: ("basin_saddle", "outlet"),
        u8: ("is_border", "tag", "tag_alt", "rerouted", "dirs"),
    }
    data = {k: pool.get_data(dtype, (n,)) for dtype, keys in shapes.items() for k in keys}
    data["mfd_w"] = pool.get_data(f32, (n * 8,))
    data["count"] = pool.get_data(i32, (3,))
    data["barrier"] = pool.get_data(u32, (1,))
    params = {"ndep": Param("NDEP", dtype="i32", mode="scalar", value=0, pool=pool),
              "SOURCE": Param("SRC", dtype="f32", mode="const", value=1.0, pool=pool)}
    ns = Namespace({**data, **params}, groups={"grid": grid_params})

    z_np = make_smooth_terrain(nx, ny, SEED + 3)
    data["z"].from_numpy(z_np)
    data["dist"].from_numpy(np.zeros(n, np.float32))

    topo = make_mfd_topology(be, grid, method=method, n_flat=n, topology="D8")
    steps = [make_receivers(be, grid, topology="D8", mode="steepest")["receivers"]]
    if method != "surface":
        if method == "cordonnier_rank":
            steps.append(topo["snapshot_receivers"])
        deps = make_depressions(be, grid, method="optimized", reroute="carve", n_flat=n)
        steps.append(make_depression_solver(be, deps, method="optimized", reroute="carve"))
        steps.append(topo["receiver_rank" if method == "cordonnier_rank" else "receiver_fill"])
    compiled = [compile_sequence(s, be, ns) for s in steps]
    for c in compiled:
        c()

    rec_np = data["rec"].to_numpy().astype(np.int64)
    out = {}
    if method == "surface":
        surface, rank_ref = z_np, None
    else:
        rank_ref, fill_ref = numpy_receiver_rank_fill(rec_np, z_np)
        rank_gpu = data["rank"].to_numpy().astype(np.int64)
        out["rank_mismatch"] = int((rank_gpu != rank_ref).sum())
        if method == "cordonnier_fill":
            surface = data["filled"].to_numpy()
            out["filled_mismatch"] = int((surface != fill_ref).sum())
        else:
            surface = z_np
        rank_ref = rank_gpu

    seq = (compile_sequence(topo["dirs_weights"], be, ns.view({"filled": "z"} if method == "surface" else {})),
           compile_sequence(topo["indegree_reset"], be, ns), compile_sequence(topo["indegree_count"], be, ns))
    compiled += seq
    for c in seq:
        c()
    dirs_gpu = data["dirs"].to_numpy()
    w_gpu = data["mfd_w"].to_numpy()
    dirs_ref, w_ref = numpy_mfd_dirs_weights(method, nx, ny, surface, rank=rank_ref,
                                             rec_initial=data["rec_initial"].to_numpy().astype(np.int64),
                                             rec=rec_np)
    out["dirs_mismatch"] = int((dirs_gpu != dirs_ref).sum())
    out["weight_max_abs"] = float(np.max(np.abs(w_gpu.astype(np.float64) - w_ref)))

    bits = (dirs_gpu[:, None] >> np.arange(8)) & 1
    row, col = np.divmod(np.arange(n), nx)
    indeg_ref = np.zeros(n, dtype=np.int64)
    for k in range(8):
        on = bits[:, k] == 1
        np.add.at(indeg_ref, (row[on] + _MFD_D8_DR[k]) * nx + col[on] + _MFD_D8_DC[k], 1)
    indeg_gpu = data["indegree"].to_numpy().astype(np.int64)
    out["indegree_mismatch"] = int((indeg_gpu != indeg_ref).sum())

    accum = make_accumulation(be, grid, method="persistent_mfd", n_flat=n, n_neighbours=8)
    q_init = compile_sequence(accum["q_init"], be, ns)
    run_accum = compile_sequence(accum["accum"], be, ns)
    compiled += [q_init, run_accum]
    q_init()
    data["count"].array[0] = init_frontier_mfd(data["indegree"].array, data["frontier0"].array)
    data["count"].array[1] = 0
    data["barrier"].array[0] = 0
    run_accum()

    got = data["accum"].to_numpy().astype(np.float64)
    ref = numpy_kahn_mfd_accum(dirs_gpu, w_gpu, indeg_ref, np.ones(n, np.float32))
    out["n_stuck"] = int((data["indegree"].to_numpy() > 0).sum())
    out["accum_max_abs"] = float(np.max(np.abs(got - ref)))
    out["accum_max_rel"] = float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1.0)))
    out["sinks"] = int((dirs_gpu == 0).sum())
    out["sink_sum_rel_error"] = float(abs(got[dirs_gpu == 0].sum() - n) / n)
    out["max_accum"] = float(got.max())

    for c in compiled:
        c.close()
    pool.clear_all(force=True)
    return out


if __name__ == "__main__" and __package__ in (None, ""):
    # Run as a plain path (`python .../_verify_accum.py taichi`): restore the
    # package context the deferred `from ..` / `from .` imports below need.
    import os

    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 2))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    __package__ = "pyfastflow.flow"


if __name__ == "__main__":
    backend_arg = sys.argv[1]
    n_flat, max_depth, max_q, rows = run(backend_arg)
    print(f"{backend_arg}: n_flat={n_flat} max_chain_depth={max_depth} max_q_reference={max_q:.6e}")
    for mode, name, abs_diff, rel_diff, max_got in rows:
        max_str = f" max_got={max_got:.6e}" if max_got is not None else ""
        print(f"{backend_arg} mode={mode:6s} {name:20s} max_abs={abs_diff:.6e} max_rel={rel_diff:.6e}{max_str}")

    if backend_arg == "cupy":
        mfd_n, mfd_abs, mfd_rel, mfd_got, mfd_ref, mfd_stuck = run_mfd_cupy()
        print(
            f"{backend_arg} persistent_mfd: n_flat={mfd_n} max_abs={mfd_abs:.6e} max_rel={mfd_rel:.6e} "
            f"max_got={mfd_got:.6e} max_ref={mfd_ref:.6e} n_stuck(indegree>0)={mfd_stuck}"
        )
        for method in MFD_TOPOLOGY_METHODS:
            checks = run_mfd_topology_cupy(method)
            print(f"{backend_arg} mfd_topology={method}: "
                  + " ".join(f"{k}={v:.6e}" if isinstance(v, float) else f"{k}={v}" for k, v in checks.items()))
