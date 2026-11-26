"""Point-wise physics terms of the FUSW stage update, as helper slots.

The stage kernel (``_kernels._stage_kernel``) calls one helper per slot,
each with a fixed signature, at a fixed place of the update:

  - ``infiltration`` (``_infiltration.make_infiltration``, config
    ``infiltration``), after the mass update h*:

        real fusw_infiltration(real h, real infiltrated, real dt, int i)

    the depth infiltrated over dt, taken from h*;
  - ``momentum`` (``make_momentum``), after the explicit discharges q*:

        void fusw_momentum(real h, real u, real v, real dt, real gd, int i,
                           real* qx, real* qy)

    explicit momentum source added to q* (h, u, v the stage input state,
    gd = g / 2); ``slope``: q += dt 2 gd h (SLOPE_X, SLOPE_Y), the body
    force of a driving slope (``slope_x`` / ``slope_y``, 0 by default);
  - ``friction`` (``_friction.make_friction``, config ``friction``):

        real fusw_friction(real h, real speed, real dt, int i)

    the semi-implicit divisor D of the discharges from the new depth and
    the input velocity norm;
  - ``bank`` (``_friction.make_bank``, config ``bank_friction``):

        void fusw_bank(real den, real hn, real dx, const real* z,
                       const unsigned char* code, const unsigned char* fmask,
                       int i, real* denx, real* deny)

    the divisors of the x / y discharges from D; then q <- q / D_x,y.

Two helpers of the point-wise update that follows, shared by the raster
(``_kernels``) and the tree (``flood/quadtree/fusw.py``) updates:

  - ``velocity`` (``make_velocity``):

        bool fusw_velocity(real* hn, real qx, real qy, real he, real ve,
                           real* un, real* vn, real* cut)

    u = q / h above HE_CA; else (dry cut, returns true, ``cut`` the depth
    removed) h = u = v = 0; then |u|, |v| <= VE_CA -> 0;
  - ``heun`` (``make_heun``):

        real fusw_heun(real ho, real uo, real vo, real he, real ve,
                       real* hn, real* un, real* vn)

    the Heun average of the new state with the step-start state (ho, uo,
    vo): h <- (ho + h) / 2, q <- (ho uo + h u) / 2 when that mean is at
    least HE_CA (then the VE_CA cuts), else dry; returns the mean depth.

The callers add the cut volumes to their own budgets.

``stage_helpers(grid, config, real)`` returns the helpers of a config.
``declare_terms(b, shape)`` declares on a ProgramBuilder the configs,
parameters and data of the physics terms: friction and bank friction,
infiltration, slope, turbulence and secondary flow (each module's
``declare``; the last two act on the face fluxes and on a transported
state, not through these slots).

Author: B.G (11/2026)
"""

from pyfastflow.core import FrozenHelper, HelperBuilder

from . import _friction, _infiltration, _secondary, _turbulence
from ._common import literal


def make_momentum(real: str) -> FrozenHelper:
    c = literal(real)
    return HelperBuilder(f'''
__device__ void fusw_momentum({real} h, {real} u, {real} v, {real} dt, {real} gd, int i,
                              {real}* qx, {real}* qy) {{
    (void)u; (void)v; (void)i;
    *qx += dt * {c(2)} * gd * h * ({real})$ctx.SLOPE_X.get(0)$;
    *qy += dt * {c(2)} * gd * h * ({real})$ctx.SLOPE_Y.get(0)$;
}}
''').freeze()


def make_velocity(real: str) -> FrozenHelper:
    c = literal(real)
    return HelperBuilder(f'''
__device__ bool fusw_velocity({real}* hn, {real} qx, {real} qy, {real} he, {real} ve,
                              {real}* un, {real}* vn, {real}* cut) {{
    bool dry = false;
    *un = {c(0)}; *vn = {c(0)};
    if (*hn > he) {{ *un = qx / *hn; *vn = qy / *hn; }}
    else {{ dry = true; *cut = *hn; *hn = {c(0)}; }}
    if (fabs(*un) <= ve) *un = {c(0)};
    if (fabs(*vn) <= ve) *vn = {c(0)};
    return dry;
}}
''').freeze()


def make_heun(real: str) -> FrozenHelper:
    c = literal(real)
    return HelperBuilder(f'''
__device__ {real} fusw_heun({real} ho, {real} uo, {real} vo, {real} he, {real} ve,
                           {real}* hn, {real}* un, {real}* vn) {{
    {real} mean = {c(0.5)} * (ho + *hn);
    if (mean >= he) {{
        {real} qa = {c(0.5)} * (ho * uo + *hn * *un);
        {real} qb = {c(0.5)} * (ho * vo + *hn * *vn);
        *un = qa / mean; *vn = qb / mean; *hn = mean;
        if (fabs(*un) <= ve) *un = {c(0)};
        if (fabs(*vn) <= ve) *vn = {c(0)};
    }} else {{
        *hn = {c(0)}; *un = {c(0)}; *vn = {c(0)};
    }}
    return mean;
}}
''').freeze()


def declare_slope(b):
    b.param("slope_x", "auto", "f32", value=0.0)
    b.param("slope_y", "auto", "f32", value=0.0)


def stage_helpers(grid, config, real: str) -> dict:
    return {
        "infiltration": _infiltration.make_infiltration(config["infiltration"], real),
        "momentum": make_momentum(real),
        "friction": _friction.make_friction(config["friction"], real),
        "bank": _friction.make_bank(config, grid, real),
        "velocity": make_velocity(real),
        "heun": make_heun(real),
    }


def declare_terms(b, shape):
    _friction.declare(b, shape)
    _infiltration.declare(b, shape)
    declare_slope(b)
    _turbulence.declare(b, shape)
    _secondary.declare(b, shape)
