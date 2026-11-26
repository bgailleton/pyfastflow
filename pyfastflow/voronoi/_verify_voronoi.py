"""Verify the Voronoi grid against qhull, a KD-tree and numpy; raises on any mismatch.

Run with ``python -m pyfastflow.voronoi._verify_voronoi``. Needs scipy.

Checked: cells and links against qhull on uniform, graded, rectangular and
periodic grids, with jitter high enough to need the ring fallback; the slot
colouring; a jitter-free uniform grid against a D4 raster; every device helper
against numpy; no-data and outlet flags; ``to_raster`` against a KD-tree and
``from_raster`` against numpy; ``regrid`` against a fresh build, its failures and
its field rules, with a kernel compiled before it; second-order convergence of a
Poisson problem where a quadtree converges at first order;
``SFDFlowProgram(tree=...)`` receivers and drained area on all accumulation and
depression choices, across a regrid, with the grid surviving the Program.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from scipy.spatial import Voronoi as Qhull
from scipy.spatial import cKDTree

from pyfastflow.core import Backend, KernelBuilder
from pyfastflow.flow import MFDFlowProgram, SFDFlowProgram
from pyfastflow.graphflood import GraphFloodRelax
from pyfastflow.quadtree import DynamicQuadtree, Quadtree
from pyfastflow.quadtree.transfer import FromRaster
from pyfastflow.voronoi import Conserved, Voronoi

be = Backend.from_name("cupy")
pool = be.PoolCls()
PERIODIC = {"normal": (False, False), "periodic_EW": (True, False),
            "periodic_NS": (False, True), "periodic_EW_NS": (True, True)}


def host(arr):
    return cp.asnumpy(arr)


def sites_of(v):
    return host(v.site_x), host(v.site_y)


def stored_links(v):
    ptr = host(v._array("PTR"))[: v.n + 1]
    src = np.repeat(np.arange(v.n), np.diff(ptr))
    m = ptr[-1]
    return src, host(v._array("ADJ"))[:m], host(v._array("WIDTH"))[:m].astype(np.float64), host(v._array("DIST"))[:m].astype(np.float64)


def qhull_reference(px, py, nx, ny, periodic, band):
    """Return links, areas and border lengths with mirror or periodic images around the domain."""
    n = px.size
    pts, ids, kinds = [np.c_[px, py]], [np.arange(n)], [np.zeros(n, int)]

    def add(x, y, mask, kind):
        pts.append(np.c_[x[mask], y[mask]])
        ids.append(np.nonzero(mask)[0])
        kinds.append(np.full(int(mask.sum()), kind))

    base_x, base_y, base_ids = px, py, np.arange(n)
    if periodic[0]:
        for shift, mask in ((nx, px < band), (-nx, px > nx - band)):
            add(px + shift, py, mask, 2)
    else:
        add(-px, py, px < band, 1)
        add(2 * nx - px, py, px > nx - band, 1)
    if periodic[1]:
        all_x, all_y, all_ids = np.concatenate([p[:, 0] for p in pts]), np.concatenate([p[:, 1] for p in pts]), np.concatenate(ids)
        all_kinds = np.concatenate(kinds)
        for shift, mask in ((ny, all_y < band), (-ny, all_y > ny - band)):
            pts.append(np.c_[all_x[mask], all_y[mask] + shift])
            ids.append(all_ids[mask])
            kinds.append(np.maximum(all_kinds[mask], 2))
    else:
        all_x, all_y, all_ids = np.concatenate([p[:, 0] for p in pts]), np.concatenate([p[:, 1] for p in pts]), np.concatenate(ids)
        all_kinds = np.concatenate(kinds)
        for y_new, mask in ((-all_y, all_y < band), (2 * ny - all_y, all_y > ny - band)):
            pts.append(np.c_[all_x[mask], y_new[mask]])
            ids.append(all_ids[mask])
            kinds.append(np.ones(int(mask.sum()), int))
    points, owner, kind = np.concatenate(pts), np.concatenate(ids), np.concatenate(kinds)
    vor = Qhull(points)
    ridges, verts = vor.ridge_points, np.array(vor.ridge_vertices)
    good = (verts >= 0).all(1) & (ridges.min(1) < n)
    ridges, verts = ridges[good], verts[good]
    length = np.hypot(*(vor.vertices[verts[:, 0]] - vor.vertices[verts[:, 1]]).T)
    dist = np.hypot(*(points[ridges[:, 0]] - points[ridges[:, 1]]).T)
    area = np.zeros(n)
    border = np.zeros(n)
    for a, b in ((0, 1), (1, 0)):
        here = ridges[:, a] < n
        np.add.at(area, ridges[here, a], dist[here] * length[here] / 4)
        mirror = here & (kind[ridges[:, b]] == 1)
        np.add.at(border, ridges[mirror, a], length[mirror])
    linked = kind[ridges[:, 0]] != 1
    linked &= kind[ridges[:, 1]] != 1
    u, w, ln = owner[ridges[linked, 0]], owner[ridges[linked, 1]], length[linked]
    keep = u != w
    return u[keep], w[keep], ln[keep], area, border


def check_geometry(v, tag):
    src, dst, wid, dis = stored_links(v)
    px, py = sites_of(v)
    periodic = PERIODIC[v.boundary]
    band = 12.0 * (1 << v.levels)
    u, w, ln, area, border = qhull_reference(px, py, v.nx, v.ny, periodic, band)
    n = v.n
    scale = 1e-3

    stored = src.astype(np.int64) * n + dst
    assert np.unique(stored).size == stored.size, tag + " repeated link"
    assert (src != dst).all(), tag + " self link"
    rev = dst.astype(np.int64) * n + src
    assert np.isin(rev, stored).all(), tag + " asymmetric link"

    both = np.r_[u.astype(np.int64) * n + w, w.astype(np.int64) * n + u]
    lengths = np.r_[ln, ln]
    order = np.argsort(both)
    both, lengths = both[order], lengths[order]
    # Faces shorter than a fraction of the larger cell's radius are pruned.
    larger = np.sqrt(np.maximum(area[both // n], area[both % n]))
    wanted = lengths > scale * larger
    missing = ~np.isin(both[wanted], stored)
    assert not missing.any(), f"{tag}: {int(missing.sum())} links missing, longest {lengths[wanted][missing].max():.4g}"
    pos = np.searchsorted(both, stored)
    pos = np.minimum(pos, both.size - 1)
    known = both[pos] == stored
    extra = wid[~known] / np.sqrt(area)[src[~known]]
    assert known.all() or extra.max() < 1e-2, f"{tag}: {int((~known).sum())} extra links, longest {extra.max():.4g} of the cell side"
    cell_side = np.sqrt(area)
    width_err = (np.abs(wid[known] - lengths[pos[known]]) / cell_side[src[known]]).max()
    assert width_err < 1e-3, f"{tag}: face length error {width_err:.3g} of the cell side"

    sx, sy = px[src], py[src]
    dx, dy = np.abs(px[dst] - sx), np.abs(py[dst] - sy)
    if periodic[0]:
        dx = np.minimum(dx, v.nx - dx)
    if periodic[1]:
        dy = np.minimum(dy, v.ny - dy)
    assert np.allclose(dis, np.hypot(dx, dy), rtol=1e-5, atol=1e-5), tag + " distance"

    got = host(v.area).astype(np.float64)
    err = (np.abs(got - area) / area).max()
    assert err < 3e-4, f"{tag}: area error {err:.3g}"
    total = got.sum()
    assert abs(total - v.nx * v.ny) < 1e-4 * v.nx * v.ny, f"{tag}: total area {total}"

    # Each cell's area is a quarter of distance times face length over its faces.
    closed = np.bincount(src, dis * wid / 4, n)
    flags = host(v._array("FLAGS"))[:n]
    inner = border == 0
    assert (np.abs(closed - got)[inner] / got[inner]).max() < 3e-3, tag + " area closure"

    # Linear precision: the weights times the link vectors cancel on inner cells.
    weight = wid / dis
    lx = np.where(periodic[0] and True, ((px[dst] - sx + v.nx / 2) % v.nx) - v.nx / 2, px[dst] - sx)
    ly = np.where(periodic[1] and True, ((py[dst] - sy + v.ny / 2) % v.ny) - v.ny / 2, py[dst] - sy)
    fx, fy = np.bincount(src, weight * lx, n), np.bincount(src, weight * ly, n)
    moment = np.hypot(fx, fy)[inner] / np.sqrt(got[inner])
    assert moment.max() < 5e-3, f"{tag}: linear precision {moment.max():.3g}"

    if v._outlet_mask is None:
        on_border = (flags & 1) != 0
        assert (on_border == (border > 1e-3))[(border == 0) | (border > 1e-3)].all(), tag + " outlets"

    # A slot holds one link per cell, the same one on both sides.
    ptr = host(v._array("PTR"))[: n + 1]
    bits = host(v._array("SLOTS"))[:n]
    pops = np.array([bin(int(b)).count("1") for b in bits])
    assert (pops == np.diff(ptr)).all(), tag + " slot count"
    assert v.n_neighbours >= np.diff(ptr).max(), tag + " slots below valence"
    return {"n": n, "links": dst.size, "maxdeg": int(np.diff(ptr).max()), "slots": v.n_neighbours,
            "fallback": v.stats["fallback_cells"], "dropped": v.stats["dropped_links"],
            "width_err": float(width_err), "area_err": float(err)}


PROBE = r'''
extern "C" __global__ void probe(int* nb, int* nr, float* di, float* wi, float* fw, int* rv, float* dxo, float* ar,
    float* cxo, float* cyo, int* lv, int* co, int* ac, int* nd, float* db, int* jj, float* dd, int* ncnt, int* nsum,
    float* nw, float* nl, int* sizes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n()$) return;
    int ns = $ctx.grid.N_NEIGHBOURS.get(0)$;
    if (i == 0) { sizes[0] = $ctx.grid.n()$; sizes[1] = $ctx.grid.n_leaves()$; }
    for (int k = 0; k < ns; ++k) {
        int j = $ctx.grid.neighbour(i, k)$;
        int r = $ctx.grid.neighbour_raw(i, k)$;
        nb[i * ns + k] = j; nr[i * ns + k] = r;
        di[i * ns + k] = $ctx.grid.dist(i, k)$;
        wi[i * ns + k] = $ctx.grid.width(i, k)$;
        fw[i * ns + k] = $ctx.grid.flow_width(i, k)$;
        int back = $ctx.grid.reverse(k)$;
        rv[i * ns + k] = (r >= 0) ? $ctx.grid.neighbour_raw(r, back)$ : -1;
        db[i * ns + k] = $ctx.grid.dist_between_nodes(i, r)$;
        int oj; float od;
        $ctx.grid.neighbour_and_distance(i, k, &oj, &od)$;
        jj[i * ns + k] = oj; dd[i * ns + k] = od;
    }
    dxo[i] = $ctx.grid.dx(i)$; ar[i] = $ctx.grid.area(i)$; cxo[i] = $ctx.grid.cx(i)$; cyo[i] = $ctx.grid.cy(i)$;
    lv[i] = $ctx.grid.level(i)$; co[i] = $ctx.grid.can_out(i)$; ac[i] = $ctx.grid.is_active(i)$; nd[i] = $ctx.grid.nodata(i)$;
    int c = 0, s = 0; float w = 0.0f, l = 0.0f;
    for (int p = $ctx.grid.nbr_begin(i)$; p < $ctx.grid.nbr_end(i)$; ++p) {
        ++c; s += $ctx.grid.nbr_at(p)$; w += $ctx.grid.nbr_width(p)$; l += $ctx.grid.nbr_dist(p)$;
    }
    ncnt[i] = c; nsum[i] = s; nw[i] = w; nl[i] = l;
}
'''


def check_helpers(v, tag):
    cap, ns, n = v.capacity, v.n_neighbours, v.n
    k = KernelBuilder(PROBE, domain=cap).compose("grid", v.group).freeze().build()
    k.bind_leaf(v.parameters, prefix=("grid",))
    arrs = {}
    for name, dt, size in (("nb", "i32", cap * ns), ("nr", "i32", cap * ns), ("di", "f32", cap * ns), ("wi", "f32", cap * ns),
                           ("fw", "f32", cap * ns), ("rv", "i32", cap * ns), ("db", "f32", cap * ns), ("jj", "i32", cap * ns),
                           ("dd", "f32", cap * ns), ("dxo", "f32", cap), ("ar", "f32", cap), ("cxo", "f32", cap), ("cyo", "f32", cap),
                           ("lv", "i32", cap), ("co", "i32", cap), ("ac", "i32", cap), ("nd", "i32", cap), ("ncnt", "i32", cap),
                           ("nsum", "i32", cap), ("nw", "f32", cap), ("nl", "f32", cap), ("sizes", "i32", 2)):
        arrs[name] = pool.get_data(dt, (size,))
        k.bind(name, arrs[name])
    c = k.compile(be)
    c()
    o = {name: h.to_numpy() for name, h in arrs.items()}
    c.close()
    k.close()
    for h in arrs.values():
        pool.release_data(h)

    d0 = float(v.parameters["DX0"].read())
    assert tuple(o["sizes"]) == (cap, n), tag + " sizes"
    src, dst, wid, dis = stored_links(v)
    raw = o["nr"].reshape(-1, ns)[:n]
    r, kk = np.nonzero(raw >= 0)
    table = {(int(a), int(b)) for a, b in zip(src, dst)}
    assert r.size == src.size and all((int(a), int(raw[a, b])) in table for a, b in zip(r[::97], kk[::97])), tag + " neighbour_raw"
    # Links are stored by slot, so walking the slots walks the storage.
    assert (r == src).all() and (raw[r, kk] == dst).all(), tag + " link order"
    assert (o["rv"].reshape(-1, ns)[:n][r, kk] == r).all(), tag + " reverse"
    assert np.allclose(o["di"].reshape(-1, ns)[:n][r, kk], dis * d0, rtol=1e-6), tag + " dist"
    assert np.allclose(o["wi"].reshape(-1, ns)[:n][r, kk], wid * d0, rtol=1e-6), tag + " width"
    assert np.allclose(o["fw"].reshape(-1, ns)[:n][r, kk], wid * d0, rtol=1e-6), tag + " flow_width"
    assert np.allclose(o["db"].reshape(-1, ns)[:n][r, kk], dis * d0, rtol=1e-6), tag + " dist_between"
    area = host(v.area).astype(np.float64)
    assert np.allclose(o["ar"][:n], area * d0 * d0, rtol=1e-6), tag + " area"
    assert np.allclose(o["dxo"][:n], np.sqrt(area) * d0, rtol=1e-6), tag + " dx"
    empty = raw < 0
    expected_empty = np.repeat((np.sqrt(area) * d0)[:, None], ns, 1)[empty]
    assert np.allclose(o["di"].reshape(-1, ns)[:n][empty], expected_empty, rtol=1e-6), tag + " dist on empty slot"
    px, py = sites_of(v)
    assert np.allclose(o["cxo"][:n], px * d0, rtol=1e-5) and np.allclose(o["cyo"][:n], py * d0, rtol=1e-5), tag + " site"
    assert (o["lv"][:n] == host(v.level)).all(), tag + " level"
    flags = host(v._array("FLAGS"))
    assert (o["co"][:n] == (flags[:n] & 1)).all(), tag + " can_out"
    assert (o["nd"][:n] == ((flags[:n] >> 1) & 1)).all() and (o["ac"][:n] == 1 - o["nd"][:n]).all(), tag + " nodata"
    deg = np.diff(host(v._array("PTR"))[: n + 1])
    assert (o["ncnt"][:n] == deg).all() and (o["nsum"][:n] == np.bincount(src, dst, n).astype(np.int64)).all(), tag + " link loop"
    assert np.allclose(o["nw"][:n], np.bincount(src, wid * d0, n), rtol=1e-4, atol=1e-3), tag + " nbr_width"
    assert np.allclose(o["nl"][:n], np.bincount(src, dis * d0, n), rtol=1e-4, atol=1e-3), tag + " nbr_dist"
    nb = o["nb"].reshape(-1, ns)[:n]
    expected = raw.copy()
    if v._has_nodata:
        dead = ((flags[:n] >> 1) & 1) != 0
        expected[(expected >= 0) & (dead[np.maximum(expected, 0)] | dead[:, None])] = -1
    assert (nb == expected).all(), tag + " neighbour"
    assert (o["jj"].reshape(-1, ns)[:n] == nb).all(), tag + " neighbour_and_distance"
    if cap > n:
        assert (o["co"][n:] == 1).all() and (o["nd"][n:] == 1).all() and (o["ncnt"][n:] == 0).all(), tag + " tail"
        assert (o["nb"].reshape(-1, ns)[n:] == -1).all(), tag + " tail links"


def check_rasters(v, tag, raster):
    n, nx, ny = v.n, v.nx, v.ny
    px, py = sites_of(v)
    gy, gx = np.mgrid[:ny, :nx]
    cx, cy = gx.ravel() + 0.5, gy.ravel() + 0.5
    box = None
    periodic = PERIODIC[v.boundary]
    if all(periodic):
        box = [nx, ny]
    elif any(periodic):
        box = [nx if periodic[0] else 1e9, ny if periodic[1] else 1e9]
    tx, ty = (px % nx, py % ny) if box else (px, py)
    dist, _ = cKDTree(np.c_[tx, ty], boxsize=box).query(np.c_[cx, cy])
    own = v.to_raster(cp.arange(v.capacity, dtype=cp.int32)).ravel()
    dx, dy = np.abs(px[own] - cx), np.abs(py[own] - cy)
    if periodic[0]:
        dx = np.minimum(dx, nx - dx)
    if periodic[1]:
        dy = np.minimum(dy, ny - dy)
    worst = np.abs(np.hypot(dx, dy) - dist).max()
    assert worst < 1e-3, f"{tag}: to_raster picks a farther site by {worst:.3g}"
    flat = raster.ravel().astype(np.float64)
    count = np.bincount(own, minlength=n)
    under = raster[np.clip(py.astype(int), 0, ny - 1), np.clip(px.astype(int), 0, nx - 1)].astype(np.float64)
    for mode in ("mean", "sum", "min", "max"):
        got = host(v.from_raster(raster, mode=mode, dtype=cp.float64))
        if mode == "mean":
            want = np.bincount(own, flat, n) / np.maximum(count, 1)
        elif mode == "sum":
            want = np.bincount(own, flat, n)
        else:
            want = np.full(n, np.inf if mode == "min" else -np.inf)
            (np.minimum if mode == "min" else np.maximum).at(want, own, flat)
        fill = under * host(v.area) if mode == "sum" else under
        want = np.where(count > 0, want, fill)
        assert np.allclose(got[:n], want, rtol=1e-5, atol=1e-3), f"{tag}: from_raster {mode}"
        assert (got[n:] == 0).all(), f"{tag}: from_raster tail"
    plane = (0.25 * gx + 0.5 * gy + 3.0).astype(np.float32)
    site = host(v.from_raster(plane, mode="site", dtype=cp.float64))[:n]
    inner = (px > 1) & (px < nx - 1) & (py > 1) & (py < ny - 1)
    want = 0.25 * (px - 0.5) + 0.5 * (py - 0.5) + 3.0
    assert np.allclose(site[inner], want[inner], atol=1e-2), f"{tag}: from_raster site"
    holes = raster.copy().astype(np.float32)
    holes[: ny // 4, : nx // 4] = np.nan
    got = host(v.from_raster(holes, mode="nanmean", dtype=cp.float64))[:n]
    valid = np.isfinite(holes.ravel())
    cnt = np.bincount(own[valid], minlength=n)
    want = np.bincount(own[valid], holes.ravel()[valid].astype(np.float64), n) / np.maximum(cnt, 1)
    assert np.allclose(got[cnt > 0], want[cnt > 0], rtol=1e-5, atol=1e-3) and np.isnan(got[cnt == 0]).all(), f"{tag}: nanmean"
    return int((count == 0).sum())


def graded_map(ny, nx, levels, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:ny, :nx]
    out = np.full((ny, nx), levels, dtype=np.int32)
    for _ in range(4):
        cx, cy, r = rng.random() * nx, rng.random() * ny, rng.random() * min(nx, ny) / 3
        out[np.abs(np.hypot(x - cx, y - cy) - r) < 2.5] = 0
    return out


rng = np.random.default_rng(0)
smooth = np.cumsum(np.cumsum(rng.normal(size=(512, 512)), 0), 1).astype(np.float32)

print("geometry against qhull")
cases = [("uniform 256", np.zeros((256, 256), np.int32), 0, "normal"),
         ("rectangular 300x170", np.zeros((170, 300), np.int32), 0, "normal"),
         ("graded 512", graded_map(512, 512, 5), 5, "normal"),
         ("graded 384x256", graded_map(256, 384, 4, 1), 4, "normal"),
         ("periodic 256", np.zeros((256, 256), np.int32), 0, "periodic_EW_NS"),
         ("periodic EW graded 256", graded_map(256, 256, 4, 2), 4, "periodic_EW"),
         ("periodic NS graded 256", graded_map(256, 256, 4, 3), 4, "periodic_NS"),
         ("periodic both graded 512", graded_map(512, 512, 5, 4), 5, "periodic_EW_NS")]
fallback_seen = 0
for name, lm, levels, boundary in cases:
    for jitter in (0.0, 0.1, 0.5, 0.9, 0.99):
        v = Voronoi(be, pool, lm, 1.0, levels, jitter=jitter, boundary=boundary, seed=3)
        tag = f"{name} jitter {jitter}"
        info = check_geometry(v, tag)
        check_helpers(v, tag)
        fallback_seen += info["fallback"]
        if name in ("graded 512", "periodic both graded 512", "rectangular 300x170") and jitter in (0.5, 0.99):
            ny, nx = lm.shape
            empty = check_rasters(v, tag, smooth[:ny, :nx])
            info["cells without a pixel centre"] = empty
        print(" ", tag, info, flush=True)
        v.close()
assert fallback_seen > 0, "no case exercised the ring fallback"
print("  cells through the fallback over all cases:", fallback_seen)

print("uniform jitter-free grid is a D4 raster")
v = Voronoi(be, pool, np.zeros((64, 64), np.int32), 2.0, 0, jitter=0.0)
src, dst, wid, dis = stored_links(v)
px, py = sites_of(v)
assert np.allclose(np.abs(px[src] - px[dst]) + np.abs(py[src] - py[dst]), 1.0), "D4 links"
assert np.allclose(wid, 1.0, atol=1e-5) and np.allclose(dis, 1.0), "D4 geometry"
assert src.size == 2 * (2 * 64 * 63), f"D4 link count {src.size}"
check_helpers(v, "dx 2")
v.close()

print("no-data and outlets")
lm = graded_map(256, 256, 4, 5)
mask = np.zeros((256, 256), np.int32)
mask[100:164, 100:164] = 1
exits = np.zeros((256, 256), np.int32)
exits[0, :16] = 1
v = Voronoi(be, pool, lm, 1.0, 4, nodata_mask=mask, outlet_mask=exits, dx_mode="scalar")
check_helpers(v, "masks")
flags = host(v._array("FLAGS"))[: v.n]
lev, xs, ys = host(v.level), host(v.x), host(v.y)
side_ = 1 << lev
dead = np.array([mask[y:y + s, x:x + s].all() for x, y, s in zip(xs, ys, side_)])
out = np.array([exits[y:y + s, x:x + s].any() for x, y, s in zip(xs, ys, side_)])
assert (((flags >> 1) & 1) != 0).tolist() == dead.tolist(), "no-data flags"
assert ((flags & 1) != 0).tolist() == out.tolist(), "outlet flags"
assert dead.any() and not dead.all()
v.parameters["DX0"].set(3.0)
check_helpers(v, "scalar dx")
v.close()

print("regrid")
first, second = graded_map(512, 512, 5, 6), graded_map(512, 512, 5, 7)
v = Voronoi(be, pool, first, 1.0, 5, capacity=60000, slots=16)
tail = KernelBuilder('''extern "C" __global__ void total(const float* src, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n()$) return;
    float s = 0.0f;
    for (int k = 0; k < $ctx.grid.N_NEIGHBOURS.get(0)$; ++k) { if ($ctx.grid.neighbour(i, k)$ >= 0) s += $ctx.grid.width(i, k)$ * src[i]; }
    out[i] = s;
}''', domain=v.capacity).compose("grid", v.group).freeze().build()
tail.bind_leaf(v.parameters, prefix=("grid",))
ones, totals = pool.get_data("f32", (v.capacity,)), pool.get_data("f32", (v.capacity,))
ones.array[:] = 1.0
tail.bind("src", ones)
tail.bind("out", totals)
compiled = tail.compile(be)
try:
    v.close()
    raise SystemExit("grid closed while bound")
except SystemExit:
    raise
except Exception as err:
    print("  close while bound rejected:", str(err)[:70])
before = host(v.area).copy()
small = Voronoi(be, pool, first, 1.0, 5)
for label, level_map in (("capacity", np.zeros((512, 512), np.int32)),):
    n0 = small.n
    try:
        small.regrid(level_map)
        raise SystemExit("regrid past capacity accepted")
    except ValueError as err:
        print("  rejected:", str(err)[:80])
    assert small.n == n0 and (host(small.area) == before).all(), "failed regrid changed the grid"
small.close()
tight = Voronoi(be, pool, first, 1.0, 5, jitter=0.0, capacity=60000, slots=9)
n0 = tight.n
a0 = host(tight.area).copy()
tight.jitter = 0.99
try:
    tight.regrid(second)
    print("  slot limit not reached by this map")
except ValueError as err:
    print("  rejected:", str(err)[:80])
    assert tight.n == n0 and (host(tight.area) == a0).all(), "failed regrid changed the grid"
tight.close()

field = cp.zeros(v.capacity, dtype=cp.float32)
y_, x_ = np.mgrid[:512, :512]
wet = ((x_ - 256) ** 2 + (y_ - 256) ** 2 < 150 ** 2).astype(np.float32)
field[: v.n] = v.from_raster(wet, mode="mean", dtype=cp.float32)[: v.n]
count = cp.zeros(v.capacity, dtype=cp.float32)
count[: v.n] = 1.0
bed = cp.zeros(v.capacity, dtype=cp.float32)
leaf_area = lambda g: (4.0 ** host(g.level)).astype(np.float64)
mean_leaf0 = (host(field)[: v.n] * leaf_area(v)).sum()
polygon0 = (host(field)[: v.n].astype(np.float64) * host(v.area)).sum()
sum0 = host(count)[: v.n].sum()
depth = field.copy()
n1 = v.regrid(second, [(field, "mean"), (count, "sum"), (bed, FromRaster(smooth, "mean")), (depth, Conserved())])
kept = (host(depth)[: n1].astype(np.float64) * host(v.area)).sum()
assert abs(kept - polygon0) < 1e-5 * polygon0, f"Conserved moved the volume by {(kept - polygon0) / polygon0:+.3e}"
fresh = Voronoi(be, pool, second, 1.0, 5, capacity=60000, slots=16)
for name in ("PTR", "ADJ", "SLOTS", "FLAGS", "OX", "OY", "WIDTH", "DIST", "AREA", "X", "Y", "LEVEL"):
    assert (host(v._array(name)) == host(fresh._array(name))).all(), f"regrid differs from a fresh build on {name}"
assert np.allclose(host(bed)[: n1], host(fresh.from_raster(smooth, mode="mean", dtype=cp.float32))[: n1], rtol=1e-5, atol=1e-3), "FromRaster"
mean_leaf1 = (host(field)[: n1] * leaf_area(v)).sum()
assert abs(mean_leaf1 - mean_leaf0) < 1e-3 * mean_leaf0, "mean over leaves"
assert abs(host(count)[: n1].sum() - sum0) < 1e-2 * sum0, "sum"
polygon1 = (host(field)[: n1].astype(np.float64) * host(v.area)).sum()
print(f"  cells {n1}; volume over polygons moved by {(polygon1 - polygon0) / polygon0:+.3e}, over leaves by {(mean_leaf1 - mean_leaf0) / mean_leaf0:+.3e}")
compiled()
src, dst, wid, dis = stored_links(v)
want = np.bincount(src, wid, n1)
assert np.allclose(totals.to_numpy()[: n1], want, rtol=1e-4, atol=1e-3), "kernel compiled before regrid"
check_helpers(v, "after regrid")
check_geometry(v, "after regrid")
try:
    v.adapt(np.zeros(v.n, np.int32))
    raise SystemExit("adapt accepted")
except NotImplementedError:
    pass
compiled.close()
tail.close()
pool.release_data(ones)
pool.release_data(totals)
fresh.close()
v.close()


print("Poisson convergence, L2 error")


def poisson(n, u, w, weight, area, x, y, boundary):
    def exact(a, b):
        return np.sin(3 * np.pi * a) * np.cos(2 * np.pi * b) + a * a

    def forcing(a, b):
        return 13 * np.pi ** 2 * np.sin(3 * np.pi * a) * np.cos(2 * np.pi * b) - 2

    off = sparse.csr_matrix((np.r_[weight, weight], (np.r_[u, w], np.r_[w, u])), shape=(n, n))
    mat = sparse.diags(np.asarray(off.sum(1)).ravel()) - off
    free = np.nonzero(~boundary)[0]
    held = np.nonzero(boundary)[0]
    sol = np.zeros(n)
    sol[held] = exact(x[held], y[held])
    sol[free] = sparse_linalg.spsolve(mat[free][:, free].tocsc(), area[free] * forcing(x[free], y[free]) - mat[free][:, held] @ sol[held])
    err = sol - exact(x, y)
    return np.sqrt((err[free] ** 2 * area[free]).sum() / area[free].sum())


rows = []
for size in (256, 512, 1024):
    yy, xx = np.mgrid[:size, :size]
    level_map = np.where(np.abs(np.hypot(xx - size * 0.6, yy - size * 0.4) - size * 0.25) < 0.03 * size, 0, 3).astype(np.int32)
    scale = 1.0 / size
    tree = Quadtree(be, pool, level_map, 1.0, 3, topology="D4")
    s = (1 << host(tree.level)).astype(np.float64)
    tx, ty = host(tree.x) + s / 2, host(tree.y) + s / 2
    ptr = host(tree._array("PTR"))[: tree.n + 1]
    adj = host(tree._array("ADJ"))[: ptr[-1]]
    src = np.repeat(np.arange(tree.n), np.diff(ptr))
    up = src < adj
    u, w = src[up], adj[up]
    tree_err = poisson(tree.n, u, w, np.minimum(s[u], s[w]) / np.hypot(tx[u] - tx[w], ty[u] - ty[w]), s * s * scale * scale,
                       tx * scale, ty * scale, (host(tree._array("FLAGS"))[: tree.n] & 1) != 0)
    tree.close()
    errs = [tree_err]
    for jitter in (0.0, 0.5):
        v = Voronoi(be, pool, level_map, 1.0, 3, jitter=jitter)
        src, dst, wid, dis = stored_links(v)
        up = src < dst
        px, py = sites_of(v)
        errs.append(poisson(v.n, src[up], dst[up], wid[up] / dis[up], host(v.area).astype(np.float64) * scale * scale,
                            px * scale, py * scale, (host(v._array("FLAGS"))[: v.n] & 1) != 0))
        v.close()
    rows.append(errs)
    print(f"  N {size}: quadtree {errs[0]:.3e}, jitter 0 {errs[1]:.3e}, jitter 0.5 {errs[2]:.3e}", flush=True)
orders = np.log2(np.array(rows[1]) / np.array(rows[2]))
print("  order over the last doubling: quadtree %.2f, jitter 0 %.2f, jitter 0.5 %.2f" % tuple(orders))
assert orders[1] > 1.7 and orders[2] > 1.7, "Voronoi lost second order"


print("SFDFlowProgram")
size = 512
dem = np.cumsum(np.cumsum(np.random.default_rng(9).normal(size=(size, size)), 0), 1)
dem = ((dem - dem.min()) / (dem.max() - dem.min()) * 500.0).astype(np.float32)
map_a, map_b = graded_map(size, size, 4, 8), graded_map(size, size, 4, 9)


def run_sfd(flow, grid, zz):
    n, cap = grid.n, grid.capacity
    z_cap = np.zeros(cap, np.float32)
    z_cap[:n] = zz[:n]
    flow.z.from_numpy(z_cap.reshape(1, -1))
    src_field = np.zeros(cap, np.float32)
    src_field[:n] = host(grid.area)
    flow.source.from_numpy(src_field.reshape(1, -1))
    flow.route()
    direct = flow.rec.to_numpy().ravel().copy()
    src, dst, wid, dis = stored_links(grid)
    slope = (z_cap[src] - z_cap[dst]) / dis.astype(np.float32)
    best = np.zeros(n, np.float64)
    np.maximum.at(best, src, slope)
    flags = host(grid._array("FLAGS"))
    ids = np.arange(cap)
    inner = (flags[:n] & 1) == 0
    assert (direct[:n][~inner] == ids[:n][~inner]).all(), "outlet receiver"
    moved = (direct[:n] != ids[:n]) & inner
    link = {(int(a), int(b)): s for a, b, s in zip(src, dst, slope)}
    chosen = np.array([link[(int(i), int(direct[i]))] for i in np.nonzero(moved)[0]])
    assert np.allclose(chosen, best[moved], rtol=1e-5, atol=1e-7), "receiver is not the steepest link"
    assert (moved == ((best[:n] > 0) & inner)).all(), "receiver presence"
    flow.resolve_minima()
    flow.accumulate()
    rec, q = flow.rec.to_numpy().ravel(), flow.drainage.to_numpy().ravel()
    assert not ((rec == ids) & ((flags & 1) == 0)).any(), "pits left"
    assert (rec[n:] == ids[n:]).all(), "tail receivers"
    # Accumulation against a topological pass over the same receivers.
    expected = src_field.astype(np.float64).copy()
    pending = np.bincount(rec[rec != ids], minlength=cap)
    stack = list(np.nonzero(pending == 0)[0])
    seen = 0
    while stack:
        i = stack.pop()
        seen += 1
        r = rec[i]
        if r != i:
            expected[r] += expected[i]
            pending[r] -= 1
            if pending[r] == 0:
                stack.append(r)
    assert seen == cap, "receiver cycle"
    assert np.allclose(q[:n], expected[:n], rtol=2e-3, atol=1.0), "accumulation"
    out = rec[:n] == ids[:n]
    total = q[:n][out].astype(np.float64).sum()
    assert abs(total - size * size) < 1e-3 * size * size, f"drained {total}"
    return total


for accumulation in ("pointer_jump_push", "rake_compress"):
    for minima in ("cordonnier_carve", "cordonnier_jump"):
        grid = Voronoi(be, pool, map_a, 1.0, 4, capacity=40000, slots=16, seed=1)
        flow = SFDFlowProgram(be, tree=grid, topology=grid.topology, accumulation=accumulation, local_minima=minima,
                              source=np.ones((1, grid.capacity), np.float32), **grid.dims)
        zz = host(grid.from_raster(dem, mode="site", dtype=cp.float32))
        a = run_sfd(flow, grid, zz)
        grid.regrid(map_b)
        zz = host(grid.from_raster(dem, mode="mean", dtype=cp.float32))
        b = run_sfd(flow, grid, zz)
        flow.close()
        check_helpers(grid, "after program close")
        grid.close()
        print(f"  {accumulation} {minima}: drained {a:.0f} and {b:.0f} of {size * size}", flush=True)

print("MFDFlowProgram")


def check_mfd(flow, grid, tag, zz, quantized):
    n, cap, ns = grid.n, grid.capacity, grid.n_neighbours
    z_cap = np.zeros(cap, np.float32)
    z_cap[:n] = zz[:n]
    flow.z.from_numpy(z_cap.reshape(1, -1))
    area = np.zeros(cap, np.float32)
    area[:n] = host(grid.area) if hasattr(grid, "site_x") else 4.0 ** host(grid.level)
    flow.source.from_numpy(area.reshape(1, -1))
    flow.route()
    flow.snapshot_receivers()
    flow.resolve_minima()
    flow.prepare_mfd_surface()
    flow.build_topology()
    flow.accumulate()
    q = flow.drainage.to_numpy().ravel()
    dirs = host(flow._handle("directions").array).ravel().astype(np.int64)
    weights = host(flow._handle("weights").array).ravel().astype(np.float64)[: cap * ns].reshape(cap, ns)
    flags = host(grid._array("FLAGS"))
    src, dst, slot = [], [], []
    table = np.full((n, ns), -1, np.int64)
    ptr = host(grid._array("PTR"))[: n + 1]
    adj = host(grid._array("ADJ"))
    bits = host(grid._array("SLOTS"))[:n].astype(np.int64)
    for i in range(n):
        p = ptr[i]
        for k in range(ns):
            if (bits[i] >> k) & 1:
                table[i, k] = adj[p]
                p += 1
    rows, ks = np.nonzero((dirs[:n, None] >> np.arange(ns)) & 1)
    receivers = table[rows, ks]
    assert (receivers >= 0).all(), tag + ": a direction bit without a link"
    w = weights[rows, ks]
    total = np.bincount(rows, w, n)
    expected = area[:n].astype(np.float64)
    pending = np.bincount(receivers, minlength=n)
    stack = list(np.nonzero(pending == 0)[0])
    start = np.zeros(n + 1, np.int64)
    start[1:] = np.cumsum(np.bincount(rows, minlength=n))
    seen = 0
    while stack:
        i = stack.pop()
        seen += 1
        for e in range(start[i], start[i + 1]):
            r = receivers[e]
            expected[r] += expected[i] * w[e] / total[i]
            pending[r] -= 1
            if pending[r] == 0:
                stack.append(r)
    assert seen == n, f"{tag}: {n - seen} cells on a cycle of the MFD graph"
    assert np.allclose(q[:n], expected, rtol=2e-3, atol=1.0), f"{tag}: accumulation against numpy"
    terminal = np.bincount(rows, minlength=n) == 0
    assert not (terminal & ((flags[:n] & 1) == 0)).any(), f"{tag}: interior sinks left"
    drained = q[:n][terminal].astype(np.float64).sum()
    assert abs(drained - area.sum(dtype=np.float64)) < 2e-3 * area.sum(dtype=np.float64), f"{tag}: drained {drained}"
    return drained


for minima in ("cordonnier_carve", "fill_cordonnier"):
    for quantized in (True, False):
        grid = Voronoi(be, pool, map_a, 1.0, 4, seed=2)
        flow = MFDFlowProgram(be, tree=grid, local_minima=minima, quantized_weight=quantized,
                              source=np.ones((1, grid.capacity), np.float32), **grid.dims)
        drained = check_mfd(flow, grid, f"voronoi {minima} {quantized}", host(grid.from_raster(dem, mode="mean", dtype=cp.float32)), quantized)
        print(f"  voronoi, {grid.n_neighbours} slots, {minima}, quantized {quantized}: drained {drained:.0f} of {size * size}", flush=True)
        flow.close()
        grid.close()
for topology in ("D4", "D8"):
    tree = Quadtree(be, pool, map_a, 1.0, 4, topology=topology)
    flow = MFDFlowProgram(be, tree=tree, local_minima="cordonnier_carve", quantized_weight=False,
                          source=np.ones((1, tree.capacity), np.float32), **tree.dims)
    drained = check_mfd(flow, tree, f"quadtree {topology}", host(tree.from_raster(dem, mode="mean", dtype=cp.float32)), False)
    print(f"  quadtree {topology}, {tree.n_neighbours} slots: drained {drained:.0f} of {size * size}", flush=True)
    flow.close()
    tree.close()

print("GraphFloodRelax")


def run_graphflood(grid, solver, minima):
    """Run to 600 iterations; return the 99th percentile depth and a line to print."""
    n = grid.n
    area = host(grid.area) if isinstance(grid, Voronoi) else 4.0 ** host(grid.level)
    gf = GraphFloodRelax(be, tree=grid, topology=grid.topology, analytical_solver=solver, mfd_local_minima=minima,
                         precipitation=np.full((1, grid.capacity), RAIN, np.float32), **grid.dims)
    gf.z.from_numpy(host(grid.from_raster(dem, mode="mean", dtype=cp.float32)).reshape(1, -1))
    gf.reset_h()
    gf.warmup()
    gf.run(600)
    h = gf.h.to_numpy().ravel()[:n]
    assert np.isfinite(h).all() and (h >= 0).all(), "depth not finite or negative"
    outlets = (host(grid._array("FLAGS"))[:n] & 1) != 0
    leaving = gf.Qi.to_numpy().ravel()[:n][outlets].astype(np.float64).sum()
    total = RAIN * area.astype(np.float64).sum()
    gf.close()
    assert abs(leaving - total) < 2e-3 * total, f"discharge at the outlets is {leaving / total:.4f} of the rain"
    q99 = float(np.quantile(h, 0.99))
    return q99, f"h max {h.max():.3f}, q99 {q99:.4f}, wet {(h > 0.01).mean():.1%}, outlet Q / rain {leaving / total:.5f}"


RAIN = 1.0e-5
for solver in ("local", "bottom_up"):
    for minima in ("carve_cordonnier", "fill_cordonnier"):
        tree = Quadtree(be, pool, map_a, 1.0, 4, topology="D4")
        reference, line = run_graphflood(tree, solver, minima)
        tree.close()
        print(f"  quadtree D4, {solver}, {minima}: {line}", flush=True)
        tree = Quadtree(be, pool, map_a, 1.0, 4, topology="D8")
        print(f"  quadtree D8, {solver}, {minima}: {run_graphflood(tree, solver, minima)[1]}", flush=True)
        tree.close()
        for jitter in (0.0, 0.5):
            grid = Voronoi(be, pool, map_a, 1.0, 4, jitter=jitter, seed=2)
            q99, line = run_graphflood(grid, solver, minima)
            print(f"  voronoi {jitter}, {grid.n_neighbours} slots, {solver}, {minima}: {line}", flush=True)
            assert q99 < 2.0 * reference, f"q99 {q99} against the quadtree's {reference}"
            grid.close()

print("all checks passed")
