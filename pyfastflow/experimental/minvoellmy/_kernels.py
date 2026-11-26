"""Kernels and routines of MinVoellmyProgram (layout and scheme in the
``program`` module docstring).

  - ``mv_flags``: wet flags of the state per tile;
  - ``mv_cfl_*``: largest Courant sum to ``control``, near-wet test to
    ``flag_near``;
  - ``mv_dt``: dt, time, step count to ``clock``;
  - ``mv_step_*``: advection then sources of one step, per tile; with open
    faces, the volume leaving through each to ``clock`` (total) and to
    ``edge_out`` (per edge unit);
  - ``mv_copy``: second buffer back to the state (odd step counts).

Author: B.G (11/2026)
"""

from pyfastflow.core import KernelBuilder, RoutineBuilder
from pyfastflow.flood.fusw._common import literal
from pyfastflow.flow._program_cupy import _cupy_only

from ._helpers import NT, TX, TY, helpers, outflow, real_of, tiles, uf_call

# clock (f64): time, dt, steps, volume out through open faces (m3)
C_TIME, C_DT, C_STEPS, C_OUT = range(4)
N_CLOCK = 4

_A = ("h", "uh", "vh", "wh", "flag_a")
_B = ("h1", "uh1", "vh1", "wh1", "flag_b")


def _n(config):
    return int(config["nx"]) * int(config["ny"])


def _check(config):
    if int(config["nx"]) < 3 or int(config["ny"]) < 3:
        raise ValueError("MinVoellmyProgram needs nx, ny >= 3")


def _tile_kernel(text, bundles, config, hp, names):
    tx_n, ty_n = tiles(config)
    kb = KernelBuilder(text, domain=tx_n * ty_n * NT, block=NT).compose("grid", bundles["grid"])
    for name in names:
        kb = kb.compose(name, hp[name])
    return kb.freeze()


def _tile_head(config):
    """Tile of the block: first row r0, first column c0."""
    tx_n = tiles(config)[0]
    return f'''
    int r0 = (blockIdx.x / {tx_n}) * {TY}, c0 = (blockIdx.x % {tx_n}) * {TX};'''


def _warp_max(real):
    return f'''
__device__ __forceinline__ {real} mv_warp_max({real} v) {{
    for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}}
'''


def flags_kernel(bundles, config, hp):
    """Wet flags of (h, uh, vh, wh) per tile to ``flag_a`` (any value != 0),
    ``flag_b`` set (the second buffer is unknown)."""
    real = real_of(config)
    nx, ny = int(config["nx"]), int(config["ny"])
    text = f'''
extern "C" __global__ void mv_flags(const {real}* h, const {real}* uh, const {real}* vh,
                                    const {real}* wh, unsigned char* flag_a,
                                    unsigned char* flag_b) {{{_tile_head(config)}
    int r = r0 + threadIdx.x / {TX}, c = c0 + threadIdx.x % {TX};
    int wet = 0;
    if (r < {ny} && c < {nx}) {{
        int i = r * {nx} + c;
        wet = h[i] != 0 || uh[i] != 0 || vh[i] != 0 || wh[i] != 0;
    }}
    wet = __syncthreads_or(wet);
    if (threadIdx.x == 0) {{
        flag_a[blockIdx.x] = wet ? 1 : 0;
        flag_b[blockIdx.x] = 1;
    }}
}}
'''
    return _tile_kernel(text, bundles, config, hp, ())


def cfl_kernel(bundles, config, hp, src):
    """Largest Courant sum of the state ``src`` (names h, uh, vh, flag) to
    ``control``; tiles with no wet tile within 2 cells skipped, that test
    stored to ``flag_near``. Cell velocities of the tile and 1 cell around
    it in shared memory."""
    real = real_of(config)
    c = literal(real)
    nx, ny = int(config["nx"]), int(config["ny"])
    H, U, V, F = src
    rx, ry = TX + 2, TY + 2
    open_ = outflow(config)

    def uf(q, a, b, axis):
        return uf_call(config, f"{q}[{a}]", f"sg[{a}]", f"{q}[{b}]", f"sg[{b}]", axis)

    edge = f'''
        if (sg[o - 1] < 0 || sg[o - {rx}] < 0) {{
            {real} uw = {uf("vx", "o - 1", "o", 0)}, vn = {uf("vy", f"o - {rx}", "o", 1)};
            v = fmax(v, $ctx.per_dx(fabs(uw), dx, idx)$ + $ctx.per_dx(fabs(vn), dx, idx)$);
        }}''' if open_ else ""
    of_arg = ", const unsigned char* open_faces" if open_ else ""
    text = _warp_max(real) + f'''
extern "C" __global__ void mv_cfl_{H}(const {real}* {H}, const {real}* {U}, const {real}* {V},
                                    const unsigned char* {F}, unsigned char* flag_near,
                                    long long* control{of_arg}) {{{_tile_head(config)}
    __shared__ {real} vx[{ry * rx}], vy[{ry * rx}];
    __shared__ int sg[{ry * rx}];
    int t = threadIdx.x;
    int go = __syncthreads_or($ctx.near({F}, r0, c0, t)$);
    if (t == 0) flag_near[blockIdx.x] = go ? 1 : 0;
    if (!go) return;
    for (int k = t; k < {ry * rx}; k += {NT}) {{
        int g = $ctx.cell(r0 + k / {rx} - 1, c0 + k % {rx} - 1)$;
        sg[k] = g;
        {real} hg = g >= 0 ? {H}[g] : {c(0)};
        vx[k] = $ctx.vel(hg, g >= 0 ? {U}[g] : {c(0)})$;
        vy[k] = $ctx.vel(hg, g >= 0 ? {V}[g] : {c(0)})$;
    }}
    __syncthreads();
    int ly = t / {TX}, lx = t % {TX};
    {real} v = {c(0)};
    if (r0 + ly < {ny} && c0 + lx < {nx}) {{
        {real} dx = ({real})$ctx.grid.DX.get(0)$;
        int o = (ly + 1) * {rx} + lx + 1;
        {real} idx = {c(1)} / dx;
        {real} ue = {uf("vx", "o", "o + 1", 0)}, vs = {uf("vy", "o", f"o + {rx}", 1)};
        v = $ctx.per_dx(fabs(ue), dx, idx)$ + $ctx.per_dx(fabs(vs), dx, idx)$;{edge}
    }}
    v = mv_warp_max(v);
    if ((t & 31) == 0 && v > {c(0)}) atomicMax(&control[0], __double_as_longlong((double)v));
}}
'''
    return _tile_kernel(text, bundles, config, hp, ("cell", "near", "vel", "uf", "per_dx"))


def dt_kernel(config):
    cfl = config["time_step"] == "cfl"
    limit = '''
    double c = __longlong_as_double(control[0]);
    if (c > 0.0) {
        double dtinv = c / (double)$ctx.CFL.get(0)$;
        if (dtinv > 1.0 / dt) dt = 1.0 / dtinv;
    }
    control[0] = 0;''' if cfl else "\n    (void)control;"
    return KernelBuilder(f'''
extern "C" __global__ void mv_dt(double* clock, long long* control) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    double dt = (double)$ctx.DT_MAX.get(0)$;{limit}
    clock[{C_DT}] = dt;
    clock[{C_TIME}] += dt;
    clock[{C_STEPS}] += 1.0;
}}
''', domain=1).freeze()


def step_kernel(bundles, config, hp, src, dst):
    """One time step from the state ``src`` to ``dst`` (names h, uh, vh,
    wh, flag): advection then sources, fused per tile."""
    real = real_of(config)
    c = literal(real)
    nx, ny = int(config["nx"]), int(config["ny"])
    sH, sU, sV, sW, fs = src
    dH, dU, dV, dW, fd = dst
    hx, hy, rx, ry = TX + 4, TY + 4, TX + 2, TY + 2
    open_ = outflow(config)
    if config["time_step"] == "cfl":
        near_arg = ", const unsigned char* flag_near"
        go = f"if (!__syncthreads_or(t == 0 && (flag_near[blockIdx.x] || {fd}[blockIdx.x]))) return;"
    else:
        near_arg = ""
        go = (f"if (!__syncthreads_or((t == 25 && {fd}[blockIdx.x]) "
              f"|| $ctx.near({fs}, r0, c0, t)$)) return;")
    open_arg = (", const unsigned char* open_faces, const int* edge_index, double* edge_out"
                if open_ else "")

    def faces(k):
        return f'''
        {real} uw = fx[{k} + {k} / {rx}], ue = fx[{k} + {k} / {rx} + 1];
        {real} vn = fy[{k}], vs = fy[{k} + {rx}];'''

    def up(q, o, side):
        a, b, v = {"w": (f"{o} - 1", o, "uw"), "e": (o, f"{o} + 1", "ue"),
                   "n": (f"{o} - {hx}", o, "vn"), "s": (o, f"{o} + {hx}", "vs")}[side]
        return f"$ctx.upq({v}, sg[{a}], sg[{b}], {q}[{a}], {q}[{b}])$"

    def per_dx(x):
        return f"({x}) / dx" if config["math"] == "exact" else f"({x}) * idx"

    def advect(q, o):
        ex = f"{up(q, o, 'e')} * ue - {up(q, o, 'w')} * uw"
        ey = f"{up(q, o, 's')} * vs - {up(q, o, 'n')} * vn"
        return f"{q}[{o}] - dt * ({per_dx(ex)} + {per_dx(ey)})"

    out = ""
    if open_:
        # edge positions: N col, E nx + row, S nx + ny + col, W 2 nx + ny + row
        out = f'''
        {real} fe = sg[o + 1] < 0 ? {up("sh", "o", "e")} * ue : {c(0)};
        {real} fw = sg[o - 1] < 0 ? {up("sh", "o", "w")} * uw : {c(0)};
        {real} fs_ = sg[o + {hx}] < 0 ? {up("sh", "o", "s")} * vs : {c(0)};
        {real} fn = sg[o - {hx}] < 0 ? {up("sh", "o", "n")} * vn : {c(0)};
        {real} lost = fe - fw + fs_ - fn;
        if (lost != {c(0)}) {{
            double sc = (double)dt * (double)dx;
            atomicAdd(&clock[{C_OUT}], (double)lost * sc);
            if (fn != {c(0)}) atomicAdd(&edge_out[edge_index[cc]], -(double)fn * sc);
            if (fe != {c(0)}) atomicAdd(&edge_out[edge_index[{nx} + r]], (double)fe * sc);
            if (fs_ != {c(0)}) atomicAdd(&edge_out[edge_index[{nx + ny} + cc]], (double)fs_ * sc);
            if (fw != {c(0)}) atomicAdd(&edge_out[edge_index[{2 * nx + ny} + r]], -(double)fw * sc);
        }}'''

    def uf(ua, ga, ub, gb, axis):
        return uf_call(config, ua, ga, ub, gb, axis)

    text = f'''
extern "C" __global__ void mv_step_{dH}(
        const {real}* {sH}, const {real}* {sU}, const {real}* {sV}, const {real}* {sW},
        const {real}* b, {real}* {dH}, {real}* {dU}, {real}* {dV}, {real}* {dW},
        unsigned char* stat, const unsigned char* {fs}, unsigned char* {fd}{near_arg},
        double* clock{open_arg}) {{{_tile_head(config)}
    __shared__ {real} sh[{hy * hx}], su[{hy * hx}], sv[{hy * hx}], sw[{hy * hx}];
    __shared__ {real} s1[{ry * rx}], fx[{ry * (rx + 1)}], fy[{(ry + 1) * rx}];
    __shared__ int sg[{hy * hx}];
    int t = threadIdx.x;
    {real} dt = ({real})clock[{C_DT}];
    {go}

    // state on the tile and 2 cells around it
    for (int k = t; k < {hy * hx}; k += {NT}) {{
        int g = $ctx.cell(r0 + k / {hx} - 2, c0 + k % {hx} - 2)$;
        sg[k] = g;
        sh[k] = g >= 0 ? {sH}[g] : {c(0)};
        su[k] = g >= 0 ? {sU}[g] : {c(0)};
        sv[k] = g >= 0 ? {sV}[g] : {c(0)};
        sw[k] = g >= 0 ? {sW}[g] : {c(0)};
    }}
    __syncthreads();
    {real} dx = ({real})$ctx.grid.DX.get(0)$;
    {real} idx = {c(1)} / dx;
    (void)idx;

    // face velocities around the tile and 1 cell around it: x faces west
    // of rows 1..{ry} columns 1..{rx + 1} of the halo arrays, y faces north
    // of rows 1..{ry + 1} columns 1..{rx}
    for (int k = t; k < {ry * (rx + 1) + (ry + 1) * rx}; k += {NT}) {{
        if (k < {ry * (rx + 1)}) {{
            int o = (k / {rx + 1} + 1) * {hx} + k % {rx + 1} + 1;
            {real} ua = $ctx.vel(sh[o - 1], su[o - 1])$, ub = $ctx.vel(sh[o], su[o])$;
            fx[k] = {uf("ua", "sg[o - 1]", "ub", "sg[o]", 0)};
        }} else {{
            int j = k - {ry * (rx + 1)};
            int o = (j / {rx} + 1) * {hx} + j % {rx} + 1;
            {real} ua = $ctx.vel(sh[o - {hx}], sv[o - {hx}])$, ub = $ctx.vel(sh[o], sv[o])$;
            fy[j] = {uf("ua", f"sg[o - {hx}]", "ub", "sg[o]", 1)};
        }}
    }}
    __syncthreads();

    // advected thickness on the tile and 1 cell around it
    for (int k = t; k < {ry * rx}; k += {NT}) {{
        int o = (k / {rx} + 1) * {hx} + k % {rx} + 1;
        if (sg[o] < 0) {{
            s1[k] = {c(0)};
            continue;
        }}{faces("k")}
        s1[k] = {advect("sh", "o")};
    }}
    __syncthreads();

    int ly = t / {TX}, lx = t % {TX};
    int r = r0 + ly, cc = c0 + lx;
    {real} hi = {c(0)};
    if (r < {ny} && cc < {nx}) {{
        int o = (ly + 2) * {hx} + lx + 2;
        int k1 = (ly + 1) * {rx} + lx + 1;
        int i = sg[o];{faces("k1")}
        {real} qx = {advect("su", "o")};
        {real} qy = {advect("sv", "o")};
        {real} qz = {advect("sw", "o")};{out}
        hi = s1[k1];
        {real} gx, gy, cb;
        $ctx.bed(b, r, cc, &gx, &gy, &cb)$;

        // centripetal step: momentum parallel to the bed, norm kept
        {real} ma = sqrt(qx * qx + qy * qy + qz * qz);
        {real} hc = (qx * gx + qy * gy - qz) * cb;
        qx -= hc * gx * cb;
        qy -= hc * gy * cb;
        qz += hc * cb;
        {real} mp = sqrt(qx * qx + qy * qy + qz * qz);
        if (mp > {c(0)}) {{
            {real} f = ma / mp;
            qx *= f; qy *= f; qz *= f;
        }}

        // gravity
        int l = sg[o - 1], rr = sg[o + 1], nn = sg[o - {hx}], ss = sg[o + {hx}];
        {real} sx = $ctx.slope(s1[k1 - 1], hi, s1[k1 + 1], l >= 0 ? b[l] : {c(0)}, b[i],
                               rr >= 0 ? b[rr] : {c(0)}, l, rr, dx, idx)$;
        {real} sy = $ctx.slope(s1[k1 - {rx}], hi, s1[k1 + {rx}], nn >= 0 ? b[nn] : {c(0)}, b[i],
                               ss >= 0 ? b[ss] : {c(0)}, nn, ss, dx, idx)$;
        {real} sigma = sx * gx + sy * gy;
        {real} p = $ctx.pressure(hi, cb, sigma)$;
        qx -= dt * p * sx;
        qy -= dt * p * sy;
        qz -= dt * p * sigma;

        // friction, stop
        {real} m = sqrt(qx * qx + qy * qy + qz * qz);
        unsigned char st;
        {real} mn = $ctx.friction(hi, cb, p, hc, ma, m, dt, i, &st)$;
        if (!(hi > ({real})$ctx.HMIN.get(0)$) || !(mn > {c(0)})) {{
            mn = {c(0)};
            st = 0;
        }}
        {real} f = mn / fmax(m, {c(1e-10)});
        {dH}[i] = hi;
        {dU}[i] = qx * f;
        {dV}[i] = qy * f;
        {dW}[i] = qz * f;
        stat[i] = st;
    }}
    int wet = __syncthreads_or(hi != {c(0)});
    if (t == 0) {fd}[blockIdx.x] = wet ? 1 : 0;
}}
'''
    return _tile_kernel(text, bundles, config, hp,
                        ("cell", "near", "vel", "uf", "upq", "bed", "slope", "pressure", "friction"))


def copy_kernel(config):
    """Second buffer and its flags back to the state (odd step counts)."""
    real, n = real_of(config), _n(config)
    nt = tiles(config)[0] * tiles(config)[1]
    return KernelBuilder(f'''
extern "C" __global__ void mv_copy(const {real}* h1, const {real}* uh1, const {real}* vh1,
                                   const {real}* wh1, {real}* h, {real}* uh, {real}* vh,
                                   {real}* wh, const unsigned char* flag_b,
                                   unsigned char* flag_a) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < {nt}) flag_a[i] = flag_b[i];
    if (i >= {n}) return;
    h[i] = h1[i];
    uh[i] = uh1[i];
    vh[i] = vh1[i];
    wh[i] = wh1[i];
}}
''', domain=max(n, nt)).freeze()


def _half(rb, bundles, config, hp, src, dst, tag):
    if config["time_step"] == "cfl":
        rb = rb.step(f"cfl_{tag}", cfl_kernel(bundles, config, hp, src[:3] + src[4:]))
    return (rb.step(f"dt_{tag}", dt_kernel(config))
            .step(f"step_{tag}", step_kernel(bundles, config, hp, src, dst)))


def pair_factory(be, bundles, config):
    """Routine of two steps: state -> second buffer -> state."""
    _cupy_only(be)
    _check(config)
    hp = helpers(bundles, config)
    rb = _half(RoutineBuilder(), bundles, config, hp, _A, _B, "ab")
    return _half(rb, bundles, config, hp, _B, _A, "ba").freeze()


def single_factory(be, bundles, config):
    """Routine of one step: state -> second buffer, copied back."""
    _cupy_only(be)
    _check(config)
    hp = helpers(bundles, config)
    rb = _half(RoutineBuilder(), bundles, config, hp, _A, _B, "ab")
    return rb.step("copy", copy_kernel(config)).freeze()


def flags_factory(be, bundles, config):
    _cupy_only(be)
    return RoutineBuilder().step(
        "flags", flags_kernel(bundles, config, helpers(bundles, config))).freeze()
