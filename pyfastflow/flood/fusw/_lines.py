"""Boundary-line kernels of FuswProgram (``_kernels.py``): ``fusw_lines``
(inflow lines), ``fusw_rc`` (``Rc`` units) and ``fusw_rp`` (``Rp`` units),
one block of ``LINE_BLOCK`` threads per line or unit.

Author: B.G (10/2026)
"""

from pyfastflow.core.model import Kernel

from . import _edges as em
from ._common import (C_DT, C_INFLOW, block_reduce_text, n_lines, periodic, real_type)
from ._edges import rp_geometry_text

LINE_BLOCK = 256


def line_kernel(view, config, helpers):
    real = real_type(config)
    count = n_lines(config)
    text = block_reduce_text() + f'''
__device__ double fusw_line_q(const {real}* z, const int* cells, int a, int e,
                              double eta, double slope, double* shared) {{
    double sum = 0.0;
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) {{
        int i = cells[f];
        sum += (double)$ctx.uniform(({real})fmax(eta - (double)z[i], 0.0), ({real})slope, i)$;
    }}
    return fusw_block_sum(sum, shared);
}}

extern "C" __global__ void fusw_lines(
        const {real}* z, const int* line_cells, const int* line_offsets,
        const double* line_q, const double* line_slope, double* line_last,
        const int* line_series, const double* clock, {real}* inflow_q, {real}* inflow_depth) {{
    __shared__ double shared[{LINE_BLOCK // 32}];
    int l = blockIdx.x;
    if (l >= {count}) return;
    int a = line_offsets[l], e = line_offsets[l + 1];
    double q_total = line_q[l] * (line_series[l] ? clock[{C_INFLOW}] : 1.0);
    if (q_total == line_last[l] || e <= a) return;
    double dx = (double)$ctx.grid.DX.get(0)$;
    double slope = line_slope[l];
    double zmin = 1.0e300;
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) zmin = fmin(zmin, (double)z[line_cells[f]]);
    zmin = fusw_block_min(zmin, shared);
    double eta = zmin, total = 0.0;
    if (q_total > 0.0) {{
        double target = q_total / dx;
        double lo = zmin, hi = zmin + 1.0;
        for (int it = 0; it < 64 && fusw_line_q(z, line_cells, a, e, hi, slope, shared) < target; ++it) {{
            lo = hi;
            hi = zmin + 2.0 * (hi - zmin);
        }}
        for (int it = 0; it < 64; ++it) {{
            double mid = 0.5 * (lo + hi);
            if (fusw_line_q(z, line_cells, a, e, mid, slope, shared) < target) lo = mid; else hi = mid;
        }}
        eta = hi;
        total = fusw_line_q(z, line_cells, a, e, eta, slope, shared);
    }}
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) {{
        int i = line_cells[f];
        double d = fmax(eta - (double)z[i], 0.0);
        double q = 0.0;
        if (q_total > 0.0)
            q = total > 0.0
                ? (double)$ctx.uniform(({real})d, ({real})slope, i)$ * q_total / (total * dx)
                : q_total / ((double)(e - a) * dx);
        inflow_q[i] = ({real})q;
        inflow_depth[i] = ({real})d;
    }}
    if (threadIdx.x == 0) line_last[l] = q_total;
}}
'''
    return Kernel(text, domain=count * LINE_BLOCK, block=LINE_BLOCK, grid=view["grid"], uniform=helpers["uniform"])


def rc_kernel(view, config, helpers):
    """``fusw_rc``: one block per unit; on an ``Rc`` unit the faces of its
    line take, from the line discharge, the share of the relaxed smoothed
    outflow pattern of the source at their position (``_edges.py``), and
    the normal depth of that share."""
    real = real_type(config)
    nx, ny = int(config["nx"]), int(config["ny"])
    units = em.n_units(config)
    px, py = periodic(config)
    base = (0, nx, nx + ny, 2 * nx + ny)
    text = block_reduce_text() + f'''
extern "C" __global__ void fusw_rc(
        const int* edge_meta, const double* edge_param, const int* edge_index,
        const double* edge_out_pos, double* rc_pattern, const int* line_cells,
        const int* line_offsets, const double* line_q, const double* line_slope,
        const double* clock, {real}* inflow_q, {real}* inflow_depth) {{
    __shared__ double shared[{LINE_BLOCK // 32}];
    int u = blockIdx.x;
    if (u >= {units}) return;
    const int* m = edge_meta + u * {em.N_META};
    if (m[{em.M_LETTER}] != {em.CODE["Rc"]}) return;
    const double* pp = edge_param + u * {em.N_PARAM};
    int l = m[{em.M_LINE}], side = m[{em.M_SIDE}], src = m[{em.M_SOURCE}];
    int sside = (side + 2) % 4;
    const int bases[4] = {{{base[0]}, {base[1]}, {base[2]}, {base[3]}}};
    bool along_x = side == 0 || side == 2;
    int len = along_x ? {nx} : {ny};
    bool wrap = along_x ? {str(px).lower()} : {str(py).lower()};
    int a = line_offsets[l], e = line_offsets[l + 1];
    double sigma = pp[{em.P_SIGMA}], relax = pp[{em.P_RELAX}];
    double dt = clock[{C_DT}];
    double w = relax > 0.0 ? fmin(dt / relax, 1.0) : 1.0;
    int kk = (int)ceil(3.0 * sigma);
    double part = 0.0;
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) {{
        int i = line_cells[f];
        int p = along_x ? i % {nx} : i / {nx};
        double t = 0.0;
        for (int k = -kk; k <= kk; ++k) {{
            int q = p + k;
            if (q < 0 || q >= len) {{
                if (!wrap) continue;
                q = (q + len) % len;
            }}
            int ts = bases[sside] + q;
            if (edge_index[ts] != src) continue;
            double g = sigma > 0.0 ? exp(-0.5 * (double)(k * k) / (sigma * sigma)) : 1.0;
            t += g * edge_out_pos[ts];
        }}
        double* pat = rc_pattern + bases[side] + p;
        *pat += w * (t - *pat);
        part += *pat;
    }}
    double sum = fusw_block_sum(part, shared);
    if (!(sum > 0.0)) return;
    double dx = (double)$ctx.grid.DX.get(0)$;
    double slope = line_slope[l];
    double qt = line_q[l];
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) {{
        int i = line_cells[f];
        int p = along_x ? i % {nx} : i / {nx};
        double q = qt > 0.0 ? qt * rc_pattern[bases[side] + p] / (sum * dx) : 0.0;
        double d = 0.0;
        if (q > 0.0) {{
            double lo = 0.0, hi = 1.0;
            for (int it = 0; it < 64 && (double)$ctx.uniform(({real})hi, ({real})slope, i)$ < q; ++it) {{
                lo = hi;
                hi *= 2.0;
            }}
            for (int it = 0; it < 60; ++it) {{
                double mid = 0.5 * (lo + hi);
                if ((double)$ctx.uniform(({real})mid, ({real})slope, i)$ < q) lo = mid; else hi = mid;
            }}
            d = hi;
        }}
        inflow_q[i] = ({real})q;
        inflow_depth[i] = ({real})d;
    }}
}}
'''
    return Kernel(text, domain=units * LINE_BLOCK, block=LINE_BLOCK, grid=view["grid"], uniform=helpers["uniform"])


def rp_kernel(view, config):
    """``fusw_rp``: one block per unit; on an ``Rp`` unit, the water added
    to the cells of its edge after the step (``_edges.py``): (f - 1) times
    the unit discharge that entered through each wrap face (the
    stage-averaged flux with order 2) plus, with ``mode="fixed"`` while
    none entered, ``q`` spread evenly, times dt / dx, the depth kept at
    least 0 and the velocities kept; the added discharge goes to the unit's
    in (out when negative) sum and the entered one to its ``S_Q``."""
    real = real_type(config)
    nx, ny = int(config["nx"]), int(config["ny"])
    units = em.n_units(config)
    fx, fy = em._flux_names(config)
    text = rp_geometry_text(config) + block_reduce_text() + f'''
extern "C" __global__ void fusw_rp(
        {real}* h, const {real}* {fx}, const {real}* {fy}, const int* edge_meta,
        const double* edge_param, double* edge_state, const double* clock) {{
    __shared__ double shared[{LINE_BLOCK // 32}];
    int un = blockIdx.x;
    if (un >= {units}) return;
    const int* m = edge_meta + un * {em.N_META};
    if (m[{em.M_LETTER}] != {em.CODE["Rp"]}) return;
    const double* pp = edge_param + un * {em.N_PARAM};
    int side = m[{em.M_SIDE}];
    int len = (side == 0 || side == 2) ? {nx} : {ny};
    double dx = (double)$ctx.grid.DX.get(0)$;
    double dt = clock[{C_DT}];
    double part = 0.0;
    for (int p = (int)threadIdx.x; p < len; p += {LINE_BLOCK}) {{
        int f, cell;
        bool xf;
        double sgn;
        fusw_rp_at(side, p, &f, &xf, &sgn, &cell);
        if (!$ctx.grid.is_active(cell)$) continue;
        part += fmax(sgn * (double)(xf ? {fx}[f] : {fy}[f]), 0.0) * dx;
    }}
    double qin = fusw_block_sum(part, shared);
    bool fixed = m[{em.M_MODE}] == 0;
    double qt = pp[{em.P_Q}] * clock[{C_INFLOW}];
    double fe = fixed ? (qin > 0.0 ? qt / qin : 1.0) : pp[{em.P_FACTOR}];
    double even = fixed && !(qin > 0.0) ? qt / ((double)len * dx) : 0.0;
    part = 0.0;
    for (int p = (int)threadIdx.x; p < len; p += {LINE_BLOCK}) {{
        int f, cell;
        bool xf;
        double sgn;
        fusw_rp_at(side, p, &f, &xf, &sgn, &cell);
        if (!$ctx.grid.is_active(cell)$) continue;
        double qf = fmax(sgn * (double)(xf ? {fx}[f] : {fy}[f]), 0.0);
        double add = ((fe - 1.0) * qf + even) * dt / dx;
        if (add == 0.0) continue;
        {real} ho = h[cell];
        {real} hn = ({real})fmax((double)ho + add, 0.0);
        h[cell] = hn;
        part += ((double)hn - (double)ho) * dx * dx;
    }}
    double added = fusw_block_sum(part, shared);
    if (threadIdx.x == 0) {{
        double* st = edge_state + un * {em.N_STATE};
        double rate = dt > 0.0 ? added / dt : 0.0;
        if (rate > 0.0) st[{em.S_ACC_IN}] += rate;
        else if (rate < 0.0) st[{em.S_ACC_OUT}] -= rate;
        st[{em.S_Q}] = qin + rate;
    }}
}}
'''
    return Kernel(text, domain=units * LINE_BLOCK, block=LINE_BLOCK, grid=view["grid"])
