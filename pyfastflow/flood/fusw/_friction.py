"""Semi-implicit friction laws of the shallow-water update (FullSWOF).

``make_friction(law, real)`` returns a helper

    real fusw_friction(real h, real speed, real dt, int i)

giving the divisor D of the updated discharges, q <- q / D, from the new
depth h, the velocity norm ``speed`` of the stage input and the step dt,
with c = FRICTION(i) and g = GRAVITY:

  - ``none``: D = 1;
  - ``manning``: D = 1 + c^2 g speed dt / h^(4/3) (c: Manning n);
  - ``darcy_weisbach``: D = 1 + c speed dt / (8 h) (c: friction factor f);
  - ``laminar``: D = 1 + c dt / h^2.

D = 1 on a dry cell (h <= 0).

``make_uniform(law, real)`` returns a helper

    real fusw_uniform_q(real h, real slope, int i)

giving the unit discharge (m2/s) of uniform flow of depth h on the energy
slope ``slope`` under the same law (0 for h <= 0):

  - ``none``: critical flow, sqrt(g) h^(3/2) (slope unused);
  - ``manning``: h^(5/3) sqrt(slope) / c;
  - ``darcy_weisbach``: sqrt(8 g slope / c) h^(3/2);
  - ``laminar``: g slope h^3 / c.

``make_bank(config, grid, real)`` returns a helper

    void fusw_bank(real den, real hn, real dx, const real* z,
                   const unsigned char* code, const unsigned char* fmask,
                   int i, real* denx, real* deny)

turning the divisor ``den`` of cell i (new depth hn, bed z, boundary codes
and face masks) into the divisors ``denx`` / ``deny`` of its x / y
discharges, config ``bank_friction``:

  - ``none``: denx = deny = den;
  - ``area``: the bed friction acts on the true bed area,
    den <- 1 + (den - 1) sqrt(1 + (dz/dx)^2 + (dz/dy)^2), centred bed
    differences (a missing neighbour gives the cell's own z);
  - ``riser``: each interior face whose neighbour bed z_j is above z_i
    adds a wall of wetted height w = min(z_j - z_i, hn) under the cell's
    bed law (same coefficient, depth and velocity norm), resisting the
    discharge parallel to it: denx = 1 + (den - 1) (1 + (w_N + w_S) / dx),
    deny = 1 + (den - 1) (1 + (w_W + w_E) / dx). A boundary face (domain
    edge or closed neighbour) acting as a wall (code wall or face not
    selected) is a wall of height w = hn; other boundary faces carry none.

Across a periodic wrap with a bed drop the neighbour bed is read in the
frame of the cell (``_common.zoff``).

``declare(b, shape)`` declares on the ProgramBuilder ``b`` the configs
``friction`` and ``bank_friction`` and the per-cell parameter
``friction_coefficient`` (``shape``: the cell shape).

Author: B.G (10/2026)
"""

from pyfastflow.core import FrozenHelper, HelperBuilder

from ._common import BOUNDARY_CODES, literal, zoff

FRICTIONS = ("none", "manning", "darcy_weisbach", "laminar")
BANK_FRICTIONS = ("none", "area", "riser")


def declare(b, shape):
    b.config("friction", choices=FRICTIONS, default="manning")
    b.config("bank_friction", choices=BANK_FRICTIONS, default="none")
    b.param("friction_coefficient", "auto", "f32", value=0.033, shape=shape)


def make_bank(config, grid, real: str) -> FrozenHelper:
    mode = config["bank_friction"]
    if mode not in BANK_FRICTIONS:
        raise ValueError(f"bank_friction must be one of {BANK_FRICTIONS}, got {mode!r}")
    c = literal(real)
    signature = f'''
__device__ void fusw_bank({real} den, {real} hn, {real} dx, const {real}* z,
                          const unsigned char* boundary_type, const unsigned char* boundary_faces,
                          int i, {real}* denx, {real}* deny) {{'''
    if mode == "none":
        return HelperBuilder(signature + f'''
    (void)hn; (void)dx; (void)z; (void)boundary_type; (void)boundary_faces; (void)i;
    *denx = den; *deny = den;
}}
''').freeze()
    shift = zoff(config, real, "i", "j")
    if mode == "area":
        body = f'''
    (void)hn; (void)boundary_type; (void)boundary_faces;
    {real} zb[4];
    for (int k = 0; k < 4; ++k) {{
        int j = $ctx.grid.neighbour(i, k)$;
        zb[k] = j >= 0 ? z[j] + {shift} : z[i];
    }}
    {real} gx = (zb[2] - zb[1]) / ({c(2)} * dx);
    {real} gy = (zb[3] - zb[0]) / ({c(2)} * dx);
    den = {c(1)} + (den - {c(1)}) * sqrt({c(1)} + gx * gx + gy * gy);
    *denx = den; *deny = den;
}}
'''
    else:
        body = f'''
    {real} wb[4];
    for (int k = 0; k < 4; ++k) {{
        int j = $ctx.grid.neighbour(i, k)$;
        if (j >= 0) wb[k] = fmin(fmax(z[j] + {shift} - z[i], {c(0)}), fmax(hn, {c(0)}));
        else {{
            int code = ((boundary_faces[i] >> k) & 1) ? (int)boundary_type[i] : 0;
            wb[k] = code == {BOUNDARY_CODES["wall"]} ? fmax(hn, {c(0)}) : {c(0)};
        }}
    }}
    *denx = {c(1)} + (den - {c(1)}) * ({c(1)} + (wb[0] + wb[3]) / dx);
    *deny = {c(1)} + (den - {c(1)}) * ({c(1)} + (wb[1] + wb[2]) / dx);
}}
'''
    return HelperBuilder(signature + body).compose("grid", grid).freeze()


def make_friction(law: str, real: str) -> FrozenHelper:
    if law not in FRICTIONS:
        raise ValueError(f"friction must be one of {FRICTIONS}, got {law!r}")
    c = literal(real)
    term = {
        "none": None,
        "manning": f"cf * cf * ({real})$ctx.GRAVITY.get(0)$ * speed * dt / pow(h, {c(4.0 / 3.0)})",
        "darcy_weisbach": f"cf * speed * dt / ({c(8)} * h)",
        "laminar": "cf * dt / (h * h)",
    }[law]
    if term is None:
        body = f"(void)h; (void)speed; (void)dt; (void)i; return {c(1)};"
    else:
        body = f'''if (!(h > {c(0)})) return {c(1)};
    {real} cf = ({real})$ctx.FRICTION.get(i)$;
    return {c(1)} + {term};'''
    return HelperBuilder(
        f"__device__ {real} fusw_friction({real} h, {real} speed, {real} dt, int i) {{\n    {body}\n}}\n"
    ).freeze()


def make_uniform(law: str, real: str) -> FrozenHelper:
    if law not in FRICTIONS:
        raise ValueError(f"friction must be one of {FRICTIONS}, got {law!r}")
    c = literal(real)
    g = f"({real})$ctx.GRAVITY.get(0)$"
    q = {
        "none": f"(void)slope; (void)i; return sqrt({g}) * h * sqrt(h);",
        "manning": f"return pow(h, {c(5.0 / 3.0)}) * sqrt(slope) / ({real})$ctx.FRICTION.get(i)$;",
        "darcy_weisbach": f"return sqrt({c(8)} * {g} * slope / ({real})$ctx.FRICTION.get(i)$) * h * sqrt(h);",
        "laminar": f"return {g} * slope * h * h * h / ({real})$ctx.FRICTION.get(i)$;",
    }[law]
    return HelperBuilder(
        f"__device__ {real} fusw_uniform_q({real} h, {real} slope, int i) {{\n"
        f"    if (!(h > {c(0)})) return {c(0)};\n    {q}\n}}\n"
    ).freeze()
