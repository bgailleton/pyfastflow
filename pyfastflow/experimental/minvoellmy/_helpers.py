"""Device helpers of MinVoellmyProgram (``HelperBuilder`` recipes).

  - ``mv_cell(r, c)``: flat index of the cell at row r, column c, wrapped
    across a periodic edge, -1 beyond any other edge;
  - ``mv_bed(b, r, c, &gx, &gy, &cb)``: grad b (central differences, 0
    along an axis with a missing neighbour) and cos(beta);
  - ``mv_cbrt(x)``, ``mv_per_dx(x, dx, idx)``: x^(1/3) and x / dx after
    ``math``;
  - ``mv_vel(h, q)``: q / max(h, 1e-10);
  - ``mv_uf(ua, ga, ub, gb[, of, axis])``: face velocity (module docstring
    of ``program``); with open faces, ``of`` the per-cell open-face bits
    and ``axis`` 0 for x faces (ga west, gb east), 1 for y faces (ga
    north, gb south);
  - ``mv_upq(uf, ga, gb, qa, qb)``: upstream value of a face;
  - ``mv_slope(...)``: surface gradient along one axis;
  - ``mv_near_wet(flag, r0, c0, k)``: wet flag of the k-th tile probed
    around a tile;
  - ``mv_pressure(h, cb, sigma)``, ``mv_friction(...)``: bed pressure and
    rheology.

Author: B.G (11/2026)
"""

from pyfastflow.core import HelperBuilder
from pyfastflow.flood.fusw._common import literal

PRECISIONS = {"f32": "float", "f64": "double"}
RHEOLOGIES = ("min_voellmy", "voellmy", "coulomb")
PRESSURES = ("modified", "original")
# tile of one block (TX columns x TY rows, NT = TX TY threads)
TX, TY = 32, 8
NT = TX * TY
# open-face bits of a cell (face k: 0 N, 1 W, 2 E, 3 S)
BIT_N, BIT_W, BIT_E, BIT_S = 1, 2, 4, 8


def real_of(config):
    return PRECISIONS[config["precision"]]


def tiles(config):
    """Tiles along x and y."""
    return (-(-int(config["nx"]) // TX), -(-int(config["ny"]) // TY))


def outflow(config):
    """Some edge face is open (an ``O`` letter in ``edges`` / ``segments``)."""
    return "O" in str(config["edges"]).upper() or any(
        str(s[3]).upper() == "O" for s in config["segments"])


def make_cell(config):
    nx, ny = int(config["nx"]), int(config["ny"])
    b = config["boundary"]
    pr = b in ("periodic_NS", "periodic_EW_NS")
    pc = b in ("periodic_EW", "periodic_EW_NS")
    row = f"r = (r + {ny}) % {ny};" if pr else "return -1;"
    col = f"c = (c + {nx}) % {nx};" if pc else "return -1;"
    return HelperBuilder(f'''
__device__ int mv_cell(int r, int c) {{
    if (r < 0 || r >= {ny}) {{ {row} }}
    if (c < 0 || c >= {nx}) {{ {col} }}
    return r * {nx} + c;
}}
''').freeze()


def make_bed(grid, cell, per_dx, real):
    c = literal(real)
    return HelperBuilder(f'''
__device__ void mv_bed(const {real}* b, int r, int c, {real}* gx, {real}* gy, {real}* cb) {{
    {real} dx2 = {c(2)} * ({real})$ctx.grid.DX.get(0)$;
    {real} idx2 = {c(1)} / dx2;
    int w = $ctx.cell(r, c - 1)$, e = $ctx.cell(r, c + 1)$;
    int n = $ctx.cell(r - 1, c)$, s = $ctx.cell(r + 1, c)$;
    *gx = (w >= 0 && e >= 0) ? $ctx.per_dx(b[e] - b[w], dx2, idx2)$ : {c(0)};
    *gy = (n >= 0 && s >= 0) ? $ctx.per_dx(b[s] - b[n], dx2, idx2)$ : {c(0)};
    *cb = {c(1)} / sqrt({c(1)} + *gx * *gx + *gy * *gy);
}}
''').compose("grid", grid).compose("cell", cell).compose("per_dx", per_dx).freeze()


def make_cbrt(math, real):
    c = literal(real)
    body = f"pow(x, {c(1.0 / 3.0)})" if math == "exact" else "cbrt(x)"
    return HelperBuilder(f"__device__ {real} mv_cbrt({real} x) {{ return {body}; }}\n").freeze()


def make_per_dx(math, real):
    body = "(void)idx; return x / dx;" if math == "exact" else "(void)dx; return x * idx;"
    return HelperBuilder(
        f"__device__ {real} mv_per_dx({real} x, {real} dx, {real} idx) {{ {body} }}\n").freeze()


def make_velocity(real):
    c = literal(real)
    return HelperBuilder(f'''
__device__ {real} mv_vel({real} h, {real} q) {{
    return q / fmax(h, {c(1e-10)});
}}
''').freeze()


def make_face(real, open_):
    """Mean of the two normal velocities; a face without a neighbour: 0, or
    (``open_``) the outward velocity of the cell when that face is open."""
    c = literal(real)
    if open_:
        return HelperBuilder(f'''
__device__ {real} mv_uf({real} ua, int ga, {real} ub, int gb, const unsigned char* of,
                        int axis) {{
    if (ga >= 0 && gb >= 0) return (ua + ub) / {c(2)};
    if (gb < 0 && ga >= 0 && (of[ga] & (axis ? {BIT_S} : {BIT_E}))) return fmax(ua, {c(0)});
    if (ga < 0 && gb >= 0 && (of[gb] & (axis ? {BIT_N} : {BIT_W}))) return fmin(ub, {c(0)});
    return {c(0)};
}}
''').freeze()
    return HelperBuilder(f'''
__device__ {real} mv_uf({real} ua, int ga, {real} ub, int gb) {{
    if (ga >= 0 && gb >= 0) return (ua + ub) / {c(2)};
    return {c(0)};
}}
''').freeze()


def uf_call(config, ua, ga, ub, gb, axis):
    """Device call text of ``mv_uf`` for this configuration."""
    extra = f", open_faces, {axis}" if outflow(config) else ""
    return f"$ctx.uf({ua}, {ga}, {ub}, {gb}{extra})$"


def make_upstream(real):
    c = literal(real)
    return HelperBuilder(f'''
__device__ {real} mv_upq({real} uf, int ga, int gb, {real} qa, {real} qb) {{
    return (uf >= {c(0)} && ga >= 0) || gb < 0 ? qa : qb;
}}
''').freeze()


def make_slope(per_dx, real):
    c = literal(real)
    tiny = c(1e-10)
    return HelperBuilder(f'''
__device__ {real} mv_slope({real} hl, {real} hi, {real} hr, {real} bl, {real} bi, {real} br,
                         int l, int r, {real} dx, {real} idx) {{
    {real} si = bi + hi;
    {real} d1 = l >= 0 ? $ctx.per_dx(si - (bl + hl), dx, idx)$ : {c(0)};
    {real} d2 = r >= 0 ? $ctx.per_dx((br + hr) - si, dx, idx)$ : {c(0)};
    {real} wl = (l >= 0 ? (hl + hi) / {c(2)} : {c(0)}) + {tiny};
    {real} wr = (r >= 0 ? (hi + hr) / {c(2)} : {c(0)}) + {tiny};
    if (d1 > {c(0)} && d2 < {c(0)}) {{
        if (d1 < -d2) wl = {tiny};
        else wr = {tiny};
    }}
    return (d1 * wl + d2 * wr) / (wl + wr);
}}
''').compose("per_dx", per_dx).freeze()


def make_near(cell, config):
    """The tiles holding the cells 0, 1, 2 rows / columns before the tile
    and 1, 2 after it (k = 5 a + e < 25; 0 beyond a closed edge or for
    k >= 25)."""
    nx = int(config["nx"])
    tx_n = tiles(config)[0]
    return HelperBuilder(f'''
__device__ int mv_near_wet(const unsigned char* flag, int r0, int c0, int k) {{
    if (k >= 25) return 0;
    int a = k / 5, e = k % 5;
    int r = a < 3 ? r0 + a - 2 : r0 + {TY - 3} + a;
    int c = e < 3 ? c0 + e - 2 : c0 + {TX - 3} + e;
    int g = $ctx.cell(r, c)$;
    return g >= 0 && flag[(g / {nx} / {TY}) * {tx_n} + (g % {nx}) / {TX}];
}}
''').compose("cell", cell).freeze()


def make_pressure(pressure, real):
    if pressure not in PRESSURES:
        raise ValueError(f"pressure must be one of {PRESSURES}, got {pressure!r}")
    c = literal(real)
    g = f"({real})$ctx.GRAVITY.get(0)$"
    body = (f"(void)sigma; return {g} * h * (cb * cb);" if pressure == "modified"
            else f"(void)cb; return {g} * h / fmax({c(1)} + sigma, ({real})$ctx.DMIN.get(0)$);")
    return HelperBuilder(
        f"__device__ {real} mv_pressure({real} h, {real} cb, {real} sigma) {{\n    {body}\n}}\n"
    ).freeze()


def make_rheology(rheology, centripetal, cbrt, real):
    """|m| after the friction of ``rheology`` from |m| = ``m`` after
    gravity, ``ma`` after advection, the pressure ``p``, the removed normal
    momentum ``hc`` (dt h c); sets the flow status. The stop at h <= HMIN
    is the caller's."""
    if rheology not in RHEOLOGIES:
        raise ValueError(f"rheology must be one of {RHEOLOGIES}, got {rheology!r}")
    c = literal(real)
    g = f"({real})$ctx.GRAVITY.get(0)$"
    cent = (f"\n    p = fmax(p + hc * cb / dt, {c(0)});" if centripetal
            else "\n    (void)hc;")
    if rheology == "coulomb":
        body = f'''(void)ma;{cent}
    *stat = 1;
    return m - ({real})$ctx.MU.get(i)$ * p / cb * dt;'''
    else:
        vc = f"({real})$ctx.VC.get(i)$" if rheology == "min_voellmy" else c(0)
        body = f'''{real} vc = {vc};
    {real} xi = ({real})$ctx.XI.get(i)$;
    {real} mu = ({real})$ctx.MU.get(i)$;
    bool turb = h > ({real})$ctx.HMIN.get(0)$ && ma >= vc * h * $ctx.cbrt(h * cb)$;
    if (turb) {{
        {real} f = xi * (h * h) * cb / ({c(2)} * {g} * dt);
        m = fmax(sqrt(f * f + {c(2)} * f * m) - f, {c(0)});
    }}{cent}
    if (vc > {c(0)}) *stat = turb ? 2 : 1;
    else *stat = m * m > mu * p * xi * (h * h) / {g} ? 2 : 1;
    if (!turb || vc <= {c(0)}) m -= mu * p / cb * dt;
    return m;'''
    return HelperBuilder(f'''
__device__ {real} mv_friction({real} h, {real} cb, {real} p, {real} hc, {real} ma,
                              {real} m, {real} dt, int i, unsigned char* stat) {{
    {body}
}}
''').compose("cbrt", cbrt).freeze()


def helpers(bundles, config):
    """Every helper of the kernels, by the name they are composed under."""
    real = real_of(config)
    grid = bundles["grid"]
    cell = make_cell(config)
    per_dx = make_per_dx(config["math"], real)
    return {
        "per_dx": per_dx,
        "cell": cell,
        "near": make_near(cell, config),
        "bed": make_bed(grid, cell, per_dx, real),
        "vel": make_velocity(real),
        "uf": make_face(real, outflow(config)),
        "upq": make_upstream(real),
        "slope": make_slope(per_dx, real),
        "pressure": make_pressure(config["pressure"], real),
        "friction": make_rheology(config["rheology"], bool(config["centripetal"]),
                                  make_cbrt(config["math"], real), real),
    }
