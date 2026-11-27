"""Device construction of Voronoi cells from the sites of a D8 quadtree.

Each cell starts as a box around its site and is cut by the bisector towards
every candidate site, in a kernel run per cell. Coordinates are relative to the
site and built from integer leaf corners and f32 offsets, so precision does not
depend on the position in the domain.

The candidates of a leaf are the leaves within ``r`` D8 hops, and a cell is exact
once no other site can cut it. Two tests prove that.

A quick one. Let ``m_r`` be the smallest side among the leaf and those leaves.
Every point closer than ``m_1 + ... + m_r`` to the leaf, in the max norm, lies in
one of them: a neighbouring leaf touching a leaf of side ``s`` extends at least
``min(s, its own side)`` away from it, on aligned quadtree coordinates. Any other
site is then at least ``rho``, the distance from the site to the leaf edge plus
that sum, away. A cell of farthest vertex ``R`` is exact when ``2 R <= rho``, since
a bisector at that distance misses the cell.

A sharp one, run where the quick one fails. A bisector cuts a cell only if its
site lies in the circle around a vertex through the cell's site. Consecutive
leaves along a straight line touch, so a line from a leaf within one hop to a site
beyond two hops crosses a leaf at exactly two hops. A vertex in a leaf within one
hop, with every leaf at two hops outside its circle, is then safe.

The kernel uses two hops; the cells failing both tests are recomputed from
host-built candidate lists, nearest first, with growing ``r``.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
import cupy as cp
import numpy as np

from ..core.model import Kernel
from ..core.model.compile import Namespace
from ..core.model.sequence import compile_sequence
from ..quadtree._ops import morton, side

MAX_VERTICES = 32
CUT_TOL = "2e-6f"
PRUNE = "1e-4f"
BOX = 8.0
INSIDE_TOL = "1e-8f"


def _source_common(table, periodic_x, periodic_y, width, height):
    return f"""
struct VorCell {{
    float vx[{MAX_VERTICES}], vy[{MAX_VERTICES}], wx[{MAX_VERTICES}], wy[{MAX_VERTICES}], sv[{MAX_VERTICES}];
    int eb[{MAX_VERTICES}], fb[{MAX_VERTICES}];
    int nv, ovf;
    float r2;
}};

__device__ inline float vor_wrap_x(float d) {{
    {f"if (d > {width / 2}f) d -= {width}.0f; else if (d < -{width / 2}f) d += {width}.0f;" if periodic_x else ""}
    return d;
}}

__device__ inline float vor_wrap_y(float d) {{
    {f"if (d > {height / 2}f) d -= {height}.0f; else if (d < -{height / 2}f) d += {height}.0f;" if periodic_y else ""}
    return d;
}}

// Squared distance from a point to a box, both relative to the same origin.
__device__ inline float vor_box_d2(float cx, float cy, float half, float px, float py) {{
    float dx = fmaxf(fabsf(px - cx) - half, 0.0f), dy = fmaxf(fabsf(py - cy) - half, 0.0f);
    return dx * dx + dy * dy;
}}

__device__ inline void vor_radius(VorCell* c) {{
    float r2 = 0.0f;
    for (int k = 0; k < c->nv; ++k) {{
        float q = c->vx[k] * c->vx[k] + c->vy[k] * c->vy[k];
        if (q > r2) r2 = q;
    }}
    c->r2 = r2;
}}

// Domain sides are face -1, the temporary box sides are face -2.
__device__ inline void vor_start(VorCell* c, int xi, int yi, float ox, float oy, float box) {{
    float x0 = -box, x1 = box, y0 = -box, y1 = box;
    int ex0 = -2, ex1 = -2, ey0 = -2, ey1 = -2;
    if ({0 if periodic_x else 1}) {{
        float lo = -((float)xi + ox), hi = (float)({width} - xi) - ox;
        if (lo >= x0) {{ x0 = lo; ex0 = -1; }}
        if (hi <= x1) {{ x1 = hi; ex1 = -1; }}
    }}
    if ({0 if periodic_y else 1}) {{
        float lo = -((float)yi + oy), hi = (float)({height} - yi) - oy;
        if (lo >= y0) {{ y0 = lo; ey0 = -1; }}
        if (hi <= y1) {{ y1 = hi; ey1 = -1; }}
    }}
    c->vx[0] = x0; c->vy[0] = y0; c->eb[0] = ey0;
    c->vx[1] = x1; c->vy[1] = y0; c->eb[1] = ex1;
    c->vx[2] = x1; c->vy[2] = y1; c->eb[2] = ey1;
    c->vx[3] = x0; c->vy[3] = y1; c->eb[3] = ex0;
    c->nv = 4;
    c->ovf = 0;
    vor_radius(c);
}}

__device__ inline void vor_cut(VorCell* c, int j, float dx, float dy) {{
    float d2 = dx * dx + dy * dy;
    if (d2 >= 4.0f * c->r2) return;
    float h = 0.5f * d2, tol = {CUT_TOL} * d2;
    int outside = 0;
    for (int k = 0; k < c->nv; ++k) {{
        c->sv[k] = c->vx[k] * dx + c->vy[k] * dy - h;
        if (c->sv[k] > tol) outside = 1;
    }}
    if (!outside) return;
    int m = 0;
    for (int k = 0; k < c->nv; ++k) {{
        int b = (k + 1 == c->nv) ? 0 : k + 1;
        float sa = c->sv[k], sb = c->sv[b];
        if (sa <= 0.0f) {{
            if (m < {MAX_VERTICES}) {{ c->wx[m] = c->vx[k]; c->wy[m] = c->vy[k]; c->fb[m] = c->eb[k]; ++m; }} else c->ovf = 1;
        }}
        if ((sa <= 0.0f) != (sb <= 0.0f)) {{
            float t = sa / (sa - sb);
            if (m < {MAX_VERTICES}) {{
                c->wx[m] = c->vx[k] + t * (c->vx[b] - c->vx[k]);
                c->wy[m] = c->vy[k] + t * (c->vy[b] - c->vy[k]);
                c->fb[m] = (sa <= 0.0f) ? j : c->eb[k];
                ++m;
            }} else c->ovf = 1;
        }}
    }}
    c->nv = m;
    for (int k = 0; k < m; ++k) {{ c->vx[k] = c->wx[k]; c->vy[k] = c->wy[k]; c->eb[k] = c->fb[k]; }}
    vor_radius(c);
}}

// Flag bit 0: more faces or vertices than storage. Bit 1: not exact yet. Bit 2: a box side remains.
__device__ inline void vor_emit(VorCell* c, int i, float rho, int* e_nb, float* e_len, float* e_mx, float* e_my, float* area, float* bnd, int* flag) {{
    float a = 0.0f, border = 0.0f, r = sqrtf(c->r2);
    int count = 0, inexact = (2.0f * r > rho) ? 1 : 0, ovf = c->ovf, boxed = 0;
    for (int k = 0; k < c->nv; ++k) {{
        int b = (k + 1 == c->nv) ? 0 : k + 1;
        a += c->vx[k] * c->vy[b] - c->vx[b] * c->vy[k];
        float len = hypotf(c->vx[b] - c->vx[k], c->vy[b] - c->vy[k]);
        int f = c->eb[k];
        if (f == -2) {{ inexact = 1; boxed = 1; }}
        if (f == -1) border += len;
        if (f >= 0 && len > {PRUNE} * r) {{
            if (count < {table}) {{ e_nb[i * {table} + count] = f; e_len[i * {table} + count] = len; e_mx[i * {table} + count] = 0.5f * (c->vx[k] + c->vx[b]); e_my[i * {table} + count] = 0.5f * (c->vy[k] + c->vy[b]); ++count; }}
            else ovf = 1;
        }}
    }}
    for (int k = count; k < {table}; ++k) e_nb[i * {table} + k] = -1;
    area[i] = 0.5f * a;
    bnd[i] = border;
    flag[i] = ovf | (inexact << 1) | (boxed << 2);
}}
"""


def _rho_cap(periodic_x, periodic_y, width, height):
    cap = []
    if periodic_x:
        cap.append(f"if (rho > {width / 2}f) rho = {width / 2}f;")
    if periodic_y:
        cap.append(f"if (rho > {height / 2}f) rho = {height / 2}f;")
    return " ".join(cap)


def _rings_source(n, table, periodic_x, periodic_y, width, height):
    px, py = int(periodic_x), int(periodic_y)
    return _source_common(table, periodic_x, periodic_y, width, height) + f"""
extern "C" __global__ void vor_clip_rings(
    const int* PTR, const int* ADJ, const int* X, const int* Y, const unsigned char* LEVEL,
    const float* OX, const float* OY,
    int* e_nb, float* e_len, float* e_mx, float* e_my, float* area, float* bnd, int* flag) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    int xi = X[i], yi = Y[i];
    float ox = OX[i], oy = OY[i];
    int s = 1 << LEVEL[i];
    VorCell c;
    vor_start(&c, xi, yi, ox, oy, {BOX}f * (float)s);
    int p0 = PTR[i], p1 = PTR[i + 1], m1 = s;
    for (int p = p0; p < p1; ++p) {{
        int j = ADJ[p];
        if (j == i) continue;
        vor_cut(&c, j, vor_wrap_x((float)(X[j] - xi) + OX[j] - ox), vor_wrap_y((float)(Y[j] - yi) + OY[j] - oy));
        int sj = 1 << LEVEL[j];
        if (sj < m1) m1 = sj;
    }}
    int m2 = m1;
    for (int p = p0; p < p1; ++p) {{
        int a = ADJ[p], q1 = PTR[a + 1];
        for (int q = PTR[a]; q < q1; ++q) {{
            int j = ADJ[q];
            if (j == i) continue;
            vor_cut(&c, j, vor_wrap_x((float)(X[j] - xi) + OX[j] - ox), vor_wrap_y((float)(Y[j] - yi) + OY[j] - oy));
            int sj = 1 << LEVEL[j];
            if (sj < m2) m2 = sj;
        }}
    }}
    float e = 1.0e30f;
    if ({px} || xi > 0) e = fminf(e, ox);
    if ({px} || xi + s < {width}) e = fminf(e, (float)s - ox);
    if ({py} || yi > 0) e = fminf(e, oy);
    if ({py} || yi + s < {height}) e = fminf(e, (float)s - oy);
    float rho = e + (float)(m1 + m2);
    {_rho_cap(periodic_x, periodic_y, width, height)}
    if (4.0f * c.r2 > rho * rho) {{
        int safe = 1;
        for (int k = 0; k < c.nv && safe; ++k) {{
            float vx = c.vx[k], vy = c.vy[k], r2 = vx * vx + vy * vy;
            float half = 0.5f * (float)s;
            int inside = vor_box_d2(half - ox, half - oy, half, vx, vy) <= {INSIDE_TOL} * half * half;
            for (int p = p0; p < p1 && !inside; ++p) {{
                int j = ADJ[p];
                float hj = 0.5f * (float)(1 << LEVEL[j]);
                float cx = vor_wrap_x((float)(X[j] - xi) + hj - ox), cy = vor_wrap_y((float)(Y[j] - yi) + hj - oy);
                inside = vor_box_d2(cx, cy, hj, vx, vy) <= {INSIDE_TOL} * hj * hj;
            }}
            if (!inside) {{ safe = 0; break; }}
            for (int p = p0; p < p1 && safe; ++p) {{
                int a = ADJ[p], q1 = PTR[a + 1];
                for (int q = PTR[a]; q < q1; ++q) {{
                    int j = ADJ[q];
                    if (j == i) continue;
                    int near = 0;
                    for (int t = p0; t < p1; ++t) if (ADJ[t] == j) {{ near = 1; break; }}
                    if (near) continue;
                    float hj = 0.5f * (float)(1 << LEVEL[j]);
                    float cx = vor_wrap_x((float)(X[j] - xi) + hj - ox), cy = vor_wrap_y((float)(Y[j] - yi) + hj - oy);
                    if (vor_box_d2(cx, cy, hj, vx, vy) < r2) {{ safe = 0; break; }}
                }}
            }}
        }}
        if (safe) rho = 1.0e30f;
    }}
    vor_emit(&c, i, rho, e_nb, e_len, e_mx, e_my, area, bnd, flag);
}}
"""


def _list_source(domain, table, periodic_x, periodic_y, width, height):
    return _source_common(table, periodic_x, periodic_y, width, height) + f"""
extern "C" __global__ void vor_clip_list(
    const int* X, const int* Y, const unsigned char* LEVEL, const float* OX, const float* OY,
    const int* cells, const int* cand_ptr, const int* cand, const float* cell_rho, const float* box, const int* count,
    int* e_nb, float* e_len, float* e_mx, float* e_my, float* area, float* bnd, int* flag) {{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= {domain} || r >= count[0]) return;
    int i = cells[r];
    int xi = X[i], yi = Y[i];
    float ox = OX[i], oy = OY[i];
    VorCell c;
    vor_start(&c, xi, yi, ox, oy, box[0] * (float)(1 << LEVEL[i]));
    for (int p = cand_ptr[r]; p < cand_ptr[r + 1]; ++p) {{
        int j = cand[p];
        if (j == i) continue;
        vor_cut(&c, j, vor_wrap_x((float)(X[j] - xi) + OX[j] - ox), vor_wrap_y((float)(Y[j] - yi) + OY[j] - oy));
    }}
    vor_emit(&c, i, cell_rho[r], e_nb, e_len, e_mx, e_my, area, bnd, flag);
}}
"""


def _nearest_source(n_pixels, nx, periodic_x, periodic_y, width, height):
    px, py = int(periodic_x), int(periodic_y)
    return _source_common(16, periodic_x, periodic_y, width, height) + f"""
extern "C" __global__ void vor_nearest(
    const int* PTR, const int* ADJ, const int* X, const int* Y, const unsigned char* LEVEL,
    const float* OX, const float* OY, const int* leaf, int* nearest, unsigned char* inexact) {{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= {n_pixels}) return;
    int py = g / {nx}, px = g - py * {nx};
    int i = leaf[g];
    int s = 1 << LEVEL[i];
    float best = 1.0e30f;
    int found = i;
    #define VOR_TRY(J) {{ int cand_ = (J); float dx_ = vor_wrap_x((float)(X[cand_] - px) + OX[cand_] - 0.5f); float dy_ = vor_wrap_y((float)(Y[cand_] - py) + OY[cand_] - 0.5f); float d_ = dx_ * dx_ + dy_ * dy_; if (d_ < best) {{ best = d_; found = cand_; }} }}
    VOR_TRY(i);
    int p0 = PTR[i], p1 = PTR[i + 1], m1 = s;
    for (int p = p0; p < p1; ++p) {{
        int a = ADJ[p];
        VOR_TRY(a);
        int sa = 1 << LEVEL[a];
        if (sa < m1) m1 = sa;
    }}
    int m2 = m1;
    for (int p = p0; p < p1; ++p) {{
        int a = ADJ[p], q1 = PTR[a + 1];
        for (int q = PTR[a]; q < q1; ++q) {{
            int b = ADJ[q];
            VOR_TRY(b);
            int sb = 1 << LEVEL[b];
            if (sb < m2) m2 = sb;
        }}
    }}
    #undef VOR_TRY
    float e = 1.0e30f, fx = (float)(px - X[i]) + 0.5f, fy = (float)(py - Y[i]) + 0.5f;
    if ({px} || X[i] > 0) e = fminf(e, fx);
    if ({px} || X[i] + s < {width}) e = fminf(e, (float)s - fx);
    if ({py} || Y[i] > 0) e = fminf(e, fy);
    if ({py} || Y[i] + s < {height}) e = fminf(e, (float)s - fy);
    float rho = e + (float)(m1 + m2);
    {_rho_cap(periodic_x, periodic_y, width, height)}
    if (best > rho * rho) {{
        // A line from this pixel to a site beyond two hops crosses a leaf at exactly two hops.
        float shortest = 1.0e30f;
        for (int p = p0; p < p1; ++p) {{
            int a = ADJ[p], q1 = PTR[a + 1];
            for (int q = PTR[a]; q < q1; ++q) {{
                int b = ADJ[q];
                if (b == i) continue;
                int near = 0;
                for (int t = p0; t < p1; ++t) if (ADJ[t] == b) {{ near = 1; break; }}
                if (near) continue;
                float hb = 0.5f * (float)(1 << LEVEL[b]);
                float cx = vor_wrap_x((float)(X[b] - px) + hb - 0.5f), cy = vor_wrap_y((float)(Y[b] - py) + hb - 0.5f);
                shortest = fminf(shortest, vor_box_d2(cx, cy, hb, 0.0f, 0.0f));
            }}
        }}
        rho = sqrtf(shortest);
        {_rho_cap(periodic_x, periodic_y, width, height)}
    }}
    nearest[g] = found;
    inexact[g] = (best > rho * rho) ? 1 : 0;
}}
"""


def _colour_kernel():
    from numba import njit

    @njit(cache=True)
    def greedy(u, v, n):
        mask = np.zeros(n, dtype=np.uint64)
        colour = np.zeros(u.size, dtype=np.int32)
        for e in range(u.size):
            a, b = u[e], v[e]
            used = mask[a] | mask[b]
            c = 0
            while (used >> np.uint64(c)) & np.uint64(1):
                c += 1
            colour[e] = c
            bit = np.uint64(1) << np.uint64(c)
            mask[a] |= bit
            mask[b] |= bit
        return colour

    return greedy


_greedy = None


def colour_edges(u, v, n):
    """Return a slot per undirected link: links sharing a cell differ."""
    global _greedy
    if _greedy is None:
        _greedy = _colour_kernel()
    return _greedy(cp.asnumpy(u).astype(np.int64), cp.asnumpy(v).astype(np.int64), int(n))


class _Temps:
    """Pool buffers released together."""

    def __init__(self, pool):
        self.pool, self.items = pool, []

    def get(self, dtype, size):
        h = self.pool.get_data(dtype, (int(size),))
        self.items.append(h)
        return h

    def release(self):
        for h in self.items:
            self.pool.release_data(h)
        self.items = []


def _run(be, source, domain, binds):
    c = compile_sequence(Kernel(source, domain=domain), be, Namespace(dict(binds)))
    try:
        c()
    finally:
        c.close()


def _tree_handles(tree):
    return {name: tree.parameters[name].handle() for name in ("PTR", "ADJ", "X", "Y", "LEVEL")}


def _edge_distance(tree, x, y, s, lx, ly):
    """Return the distance from local points to the non-domain sides of their leaves."""
    dom = tree._dom
    e = cp.full(x.shape, 1.0e30, dtype=cp.float32)
    e = cp.where((x > 0) | dom.periodic_x, cp.minimum(e, lx), e)
    e = cp.where((x + s < dom.nx) | dom.periodic_x, cp.minimum(e, s - lx), e)
    e = cp.where((y > 0) | dom.periodic_y, cp.minimum(e, ly), e)
    e = cp.where((y + s < dom.ny) | dom.periodic_y, cp.minimum(e, s - ly), e)
    return e


class _Rings:
    """Growing D8 rings of a list of leaves, as sorted ``(row, leaf)`` pairs."""

    def __init__(self, tree, leaves):
        self.tree, self.leaves = tree, leaves
        self.ptr = tree.parameters["PTR"].handle().array
        self.adj = tree.parameters["ADJ"].handle().array
        self.sides = side(tree.level.astype(cp.int32)).astype(cp.float32)
        self.rows = cp.arange(leaves.size, dtype=cp.int64)
        self.cand = leaves.astype(cp.int64)
        self.m = self.sides[leaves]
        self.reach = cp.zeros(leaves.size, dtype=cp.float32)
        self.complete = cp.zeros(leaves.size, dtype=bool)
        self.size = cp.ones(leaves.size, dtype=cp.int64)

    def grow(self):
        """Add one ring and update ``reach``, the covered distance around each leaf."""
        count = self.ptr[self.cand + 1] - self.ptr[self.cand]
        rows = cp.repeat(self.rows, count)
        total = int(rows.size)
        firsts = cp.cumsum(count) - count
        pos = cp.repeat(self.ptr[self.cand].astype(cp.int64) - firsts, count) + cp.arange(total, dtype=cp.int64)
        new = self.adj[pos].astype(cp.int64)
        m = self.m.copy()
        cp.minimum.at(m, rows, self.sides[new])
        self.m = m
        self.reach += m
        cap = int(self.tree.n) + 1
        keys = cp.unique(cp.concatenate((self.rows * cap + self.cand, rows * cap + new)))
        self.rows, self.cand = keys // cap, keys % cap
        size = cp.bincount(self.rows, minlength=self.leaves.size)
        self.complete = size == self.size
        self.size = size

    def csr(self, ox, oy):
        """Return each leaf's candidates, nearest to its site first."""
        dom, x, y = self.tree._dom, self.tree.x.astype(cp.float64) + ox, self.tree.y.astype(cp.float64) + oy
        dx, dy = cp.abs(x[self.cand] - x[self.leaves[self.rows]]), cp.abs(y[self.cand] - y[self.leaves[self.rows]])
        if dom.periodic_x:
            dx = cp.minimum(dx, dom.nx - dx)
        if dom.periodic_y:
            dy = cp.minimum(dy, dom.ny - dy)
        order = cp.lexsort(cp.stack((dx * dx + dy * dy, self.rows.astype(cp.float64))))
        ptr = cp.zeros(self.leaves.size + 1, dtype=cp.int32)
        ptr[1:] = cp.cumsum(self.size).astype(cp.int32)
        return ptr, self.cand[order].astype(cp.int32)


def build_cells(be, pool, tree, ox, oy, table=16):
    """Return ``(nb, length, mid_x, mid_y, area, border, stats)`` of the cells around the tree's sites.

    ``nb``, ``length`` and the face midpoints, relative to the site, hold ``table``
    faces per cell, -1 in ``nb`` past its last face.
    Raises when a cell does not fit in ``table`` faces or in the vertex storage.
    """
    n, dom = tree.n, tree._dom
    if n > ox.size:
        raise ArgumentError(f"build_cells: {n} leaves, {ox.size} sites")
    args = (dom.periodic_x, dom.periodic_y, dom.nx, dom.ny)
    temps = _Temps(pool)
    try:
        h = {"OX": temps.get("f32", n), "OY": temps.get("f32", n)}
        h["OX"].array[:] = ox[:n]
        h["OY"].array[:] = oy[:n]
        out = {"e_nb": temps.get("i32", n * table), "e_len": temps.get("f32", n * table),
               "e_mx": temps.get("f32", n * table), "e_my": temps.get("f32", n * table),
               "area": temps.get("f32", n), "bnd": temps.get("f32", n), "flag": temps.get("i32", n)}
        base = {**_tree_handles(tree), **h, **out}
        _run(be, _rings_source(n, table, *args), n, base)
        flag = out["flag"].array
        fallback_cells = 0
        box = 2.0 * BOX
        pending = cp.nonzero((flag & 2) != 0)[0]
        if pending.size:
            fallback_cells = int(pending.size)
            rings = _Rings(tree, pending)
            rings.grow()
            rings.grow()
            sides = rings.sides[pending]
            ex = _edge_distance(tree, tree.x[pending], tree.y[pending], sides, cp.asarray(ox)[pending], cp.asarray(oy)[pending])
        while pending.size:
            rings.grow()
            rho = ex + rings.reach
            rho = cp.where(rings.complete, cp.full(rho.shape, 1.0e30, dtype=cp.float32), rho)
            if dom.periodic_x:
                rho = cp.minimum(rho, dom.nx / 2)
            if dom.periodic_y:
                rho = cp.minimum(rho, dom.ny / 2)
            cand_ptr, cand = rings.csr(ox, oy)
            capacity = 1 << int(np.ceil(np.log2(max(int(pending.size), 256))))
            local = _Temps(pool)
            try:
                lists = {"cells": local.get("i32", capacity), "cand_ptr": local.get("i32", capacity + 1),
                         "cand": local.get("i32", cand.size), "cell_rho": local.get("f32", capacity),
                         "box": local.get("f32", 1), "count": local.get("i32", 1)}
                lists["cells"].array[: pending.size] = pending.astype(cp.int32)
                lists["cand_ptr"].array[: pending.size + 1] = cand_ptr
                lists["cand"].array[:] = cand
                lists["cell_rho"].array[: pending.size] = rho.astype(cp.float32)
                lists["box"].array[0] = box
                lists["count"].array[0] = int(pending.size)
                binds = {k: v for k, v in base.items() if k not in ("PTR", "ADJ")}
                _run(be, _list_source(capacity, table, *args), capacity, {**binds, **lists})
            finally:
                local.release()
            still = (flag[pending] & 2) != 0
            if not bool(still.any()):
                break
            boxed = (flag[pending] & 4) != 0
            if bool(boxed.any()):
                if box > 4.0 * max(dom.nx, dom.ny):
                    raise RuntimeError(f"Voronoi: {int(boxed.sum())} cells stay open, sites may coincide")
                box *= 2.0
            elif bool(rings.complete[still].all()):
                raise RuntimeError(f"Voronoi: {int(still.sum())} cells stay inexact with every site seen")
            keep = cp.nonzero(still)[0]
            pending = pending[keep]
            ex = ex[keep]
            old = rings
            rings = _Rings(tree, pending)
            rings.m, rings.reach = old.m[keep], old.reach[keep]
            selected = cp.zeros(old.leaves.size, dtype=bool)
            selected[keep] = True
            kept = selected[old.rows]
            remap = cp.cumsum(selected) - 1
            rings.rows, rings.cand = remap[old.rows[kept]], old.cand[kept]
            rings.size = old.size[keep]
        overflow = int(((flag & 1) != 0).sum())
        if overflow:
            raise OverflowError(f"{overflow} cells exceed {table} faces or {MAX_VERTICES} vertices")
        return (out["e_nb"].array.copy(), out["e_len"].array.copy(), out["e_mx"].array.copy(),
                out["e_my"].array.copy(), out["area"].array.copy(),
                out["bnd"].array.copy(), {"fallback_cells": fallback_cells})
    finally:
        temps.release()


def links_from_cells(nb, length, mid_x, mid_y, table, n):
    """Return ``(u, v, width, mids, dropped)``: links both of their cells report, ``u < v``.

    ``mids`` is ``(ux, uy, vx, vy)``: the face midpoint relative to each of the two sites.
    """
    src = cp.repeat(cp.arange(n, dtype=cp.int64), table)
    dst = nb.astype(cp.int64)
    present = dst >= 0
    src, dst, ln = src[present], dst[present], length[present].astype(cp.float64)
    mx, my = mid_x[present].astype(cp.float64), mid_y[present].astype(cp.float64)
    lo, hi = cp.minimum(src, dst), cp.maximum(src, dst)
    key = (lo * n + hi) * 2 + (src > dst)
    order = cp.argsort(key)
    key, ln, mx, my = key[order], ln[order], mx[order], my[order]
    first = cp.ones(key.shape, dtype=bool)
    first[1:] = key[1:] != key[:-1]
    group = cp.cumsum(first) - 1
    uniq = key[first]
    summed = cp.zeros(uniq.shape, dtype=cp.float64)
    moment_x = cp.zeros(uniq.shape, dtype=cp.float64)
    moment_y = cp.zeros(uniq.shape, dtype=cp.float64)
    cp.add.at(summed, group, ln)
    cp.add.at(moment_x, group, ln * mx)
    cp.add.at(moment_y, group, ln * my)
    pair = uniq // 2
    mutual = pair[:-1] == pair[1:]
    at = cp.nonzero(mutual)[0]
    width = 0.5 * (summed[at] + summed[at + 1])
    mids = (moment_x[at] / summed[at], moment_y[at] / summed[at],
            moment_x[at + 1] / summed[at + 1], moment_y[at + 1] / summed[at + 1])
    pair = pair[at]
    return pair // n, pair % n, width, mids, int(uniq.size) - 2 * int(at.size)


def csr_from_links(u, v, width, dist, colour, n, sided=()):
    """Return ``(ptr, adj, width, dist, slots, *values)`` with each cell's links by increasing slot.

    ``sided`` holds per-link ``(seen from u, seen from v)`` pairs, returned per directed link.
    """
    colour = cp.asarray(colour).astype(cp.int64)
    src = cp.concatenate((u, v))
    order = cp.argsort(src * 64 + cp.concatenate((colour, colour)))
    src = src[order]
    adj = cp.concatenate((v, u))[order]
    bits = cp.left_shift(cp.ones_like(colour), colour)
    bits = cp.concatenate((bits, bits))[order]
    ptr = cp.zeros(n + 1, dtype=cp.int64)
    ptr[1:] = cp.cumsum(cp.bincount(src, minlength=n))
    total = cp.zeros(int(src.size) + 1, dtype=cp.int64)
    total[1:] = cp.cumsum(bits)
    slots = total[ptr[1:]] - total[ptr[:-1]]
    values = [cp.concatenate(pair)[order] for pair in sided]
    return (ptr, adj, cp.concatenate((width, width))[order], cp.concatenate((dist, dist))[order], slots, *values)


def nearest_sites(be, pool, tree, ox, oy):
    """Return, per raster pixel, the cell holding its centre, as a device array."""
    dom = tree._dom
    gy, gx = cp.meshgrid(cp.arange(dom.ny, dtype=cp.int32), cp.arange(dom.nx, dtype=cp.int32), indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    leaf = cp.searchsorted(tree._key, morton(gx, gy), side="right") - 1
    n_pixels = dom.nx * dom.ny
    temps = _Temps(pool)
    try:
        hx, hy = temps.get("f32", tree.n), temps.get("f32", tree.n)
        hx.array[:], hy.array[:] = ox[: tree.n], oy[: tree.n]
        hl, hn, hf = temps.get("i32", n_pixels), temps.get("i32", n_pixels), temps.get("u8", n_pixels)
        hl.array[:] = leaf.astype(cp.int32)
        args = (dom.periodic_x, dom.periodic_y, dom.nx, dom.ny)
        _run(be, _nearest_source(n_pixels, dom.nx, *args), n_pixels,
             {**_tree_handles(tree), "OX": hx, "OY": hy, "leaf": hl, "nearest": hn, "inexact": hf})
        nearest = hn.array.copy()
        pending = cp.nonzero(hf.array)[0]
    finally:
        temps.release()
    if pending.size:
        _settle_nearest(tree, ox, oy, gx, gy, leaf, nearest, pending)
    return nearest


def _settle_nearest(tree, ox, oy, gx, gy, leaf, nearest, pending):
    """Finish the pixels whose nearest site was not proven by two rings."""
    dom = tree._dom
    ox, oy = cp.asarray(ox), cp.asarray(oy)
    x, y = tree.x.astype(cp.int32), tree.y.astype(cp.int32)
    sides = side(tree.level.astype(cp.int32)).astype(cp.float32)
    lf = leaf[pending]
    rings = _Rings(tree, lf)
    px, py = gx[pending], gy[pending]
    ex = _edge_distance(tree, x[lf], y[lf], sides[lf], (px - x[lf]) + 0.5, (py - y[lf]) + 0.5)
    solved = cp.zeros(pending.shape, dtype=bool)
    while not bool(solved.all()):
        rings.grow()
        rows, cand = rings.rows, rings.cand
        dx = (x[cand] - px[rows]).astype(cp.float32) + ox[cand] - 0.5
        dy = (y[cand] - py[rows]).astype(cp.float32) + oy[cand] - 0.5
        if dom.periodic_x:
            dx = cp.where(dx > dom.nx / 2, dx - dom.nx, cp.where(dx < -dom.nx / 2, dx + dom.nx, dx))
        if dom.periodic_y:
            dy = cp.where(dy > dom.ny / 2, dy - dom.ny, cp.where(dy < -dom.ny / 2, dy + dom.ny, dy))
        d2 = dx * dx + dy * dy
        best = cp.full(pending.shape, cp.inf, dtype=d2.dtype)
        cp.minimum.at(best, rows, d2)
        rho = ex + rings.reach
        if dom.periodic_x:
            rho = cp.minimum(rho, dom.nx / 2)
        if dom.periodic_y:
            rho = cp.minimum(rho, dom.ny / 2)
        solved = (cp.sqrt(best) <= rho) | rings.complete
    hit = cp.nonzero(d2 == best[rows])[0]
    nearest[pending[rows[hit]]] = cand[hit].astype(nearest.dtype)
