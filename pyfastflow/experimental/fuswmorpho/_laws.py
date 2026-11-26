"""Device text shared by the FuswMorphoProgram kernels.

``prelude(config, real)`` defines, for ``real`` (float | double):

  - ``fm_tau(h, sp2, cf, rho, g)``: magnitude of the bed shear stress (Pa)
    of the friction law of the flow (``friction``), cf the friction
    coefficient of the cell, sp2 = |u|^2: manning rho g c^2 sp2 / h^(1/3),
    darcy_weisbach rho c sp2 / 8, laminar rho c |u| / h, none 0 (dry:
    0). It is the stress the friction step of the flow removes from the
    momentum;
  - ``fm_rouse(h, sp2, cf, rho, g, ws, kappa)``: the near-bed fraction f_b
    of the load from the Rouse number P = ws / (kappa u*), u*^2 = tau / rho:
    0 below P = 0.8 (wash load), 1 above P = 2.5 (bed load), the smooth
    step x^2 (3 - 2 x), x = (P - 0.8) / 1.7, in between (1 without stress);
  - ``fm_gdrift(h, sp2, cf, rho, g, tc, mu)``: the speed (m/s) of the load
    down a bed of slope angle beta per unit sin(beta), |u| min(tau_c / tau,
    1) / mu: the gravity part of the force on a grain, (tau_c / mu)
    sin(beta), over the drag tau, times the flow speed (the deviation is
    at most the one at the threshold); mu = tan of ``friction_angle``;
  - ``fm_minmod(a, b)``: the smaller of a and b if of one sign, else 0;
  - ``fm_spiral(h, ux, uy, si, cf, rho, g, kappa, umin, w, &vx, &vy)``
    (``secondary_flow``): the velocity of the load due to the secondary
    flow, V_s = w A I e_n (m/s), e_n = (-uy, ux) / |u|, I = si the spiral
    intensity of the cell (``spiral``), A = (2 / kappa^2)(1 - alpha / 2),
    alpha = u* / (kappa |u|) clamped to [0, 1/2], u*^2 = ``fm_tau`` / rho:
    the deviation tan(delta) = A I / |u| of the bed shear stress towards
    the centre of curvature (``FuswProgram.secondary_angle``) times |u|,
    weighted by w = ``spiral_weight``; 0 where |u| < umin =
    ``secondary_umin`` or h <= 0;
  - ``fm_entrain(tau, h, sp, tc, e0, a)``: entrainment rate (m/s) of a
    bed under the shear stress tau (Pa), law ``entrainment_law``, for the
    flow depth h and speed sp and the parameters tc = ``tau_c``, e0 =
    ``entrainment_rate``, a = ``entrainment_exponent`` of the cell whose
    bed is eroded: excess e0 (tau / tc - 1)_+^a;
  - ``fm_deposit(h, ws)``: deposition rate constant (1/s, load -> bed per
    unit load), law ``deposition_law``, ws = ``settling_velocity`` of the
    cell: settling ws / h;
  - ``fm_side_z(z, i, k)``: the bed beyond face k (0 N, 1 W, 2 E, 3 S) of
    cell i: the neighbour's (in the frame of i across a periodic wrap with
    a bed drop, ``_common.zoff``); beyond the grid, the cell's own, on an ``Rc``
    face ``rc_zg[i]`` (the bed slope of the first ``slope_cells`` cells
    continued, ``_kernels.rc_kernel``), or on an outlet cell
    min(2 z_i - z_o, z_i), z_o the bed of the neighbour opposite the face
    (the ghost bed of the outlet laws); with an ``Rc`` unit it takes
    ``rc_cell`` (``Rc`` face bits per cell) and ``rc_zg`` after k;
  - ``fm_thick(z, zb)`` (``bedrock``): sediment thickness z - zb, 0 below
    8 rounding steps of z (smaller draws would be lost to the rounding of z
    and create sediment).

The helpers take values, not parameters (device helpers cannot read the
kernel's parameters): the kernels read every parameter at the cell it
belongs to and pass it.

Author: B.G (11/2026)
"""

from pyfastflow.flood.fusw._common import literal, zoff
from pyfastflow.flood.fusw._edges import has_rc

_TAU = {
    "manning": "rho * g * cf * cf * sp2 / cbrt(h)",
    "darcy_weisbach": "rho * cf * sp2 / {c8}",
    "laminar": "rho * cf * sqrt(sp2) / h",
    "none": None,
}


ENTRAINMENT_LAWS = {
    "excess": "if (!(x > {c0})) return {c0};\n    return e0 * pow(x, a);",
}
DEPOSITION_LAWS = {
    "settling": "return ws / h;",
}


def thick_eps(real):
    return "1.0e-6f" if real == "float" else "2.0e-15"


def prelude(config, real):
    c = literal(real)
    law = _TAU[config["friction"]]
    if law is None:
        tau = f"(void)h; (void)sp2; (void)cf; (void)rho; (void)g; return {c(0)};"
    else:
        tau = f'''if (!(h > {c(0)})) return {c(0)};
    (void)g;
    return {law.format(c8=c(8))};'''
    rock = f'''
__device__ __forceinline__ {real} fm_thick({real} z, {real} zb) {{
    {real} t = z - zb;
    return t > {thick_eps(real)} * fmax(fabs(z), {c(1)}) ? t : {c(0)};
}}''' if bool(config["bedrock"]) else ""
    rc = has_rc(config)
    rc_sig = f", const unsigned char* rc_cell, const {real}* rc_zg" if rc else ""
    rc_ret = "\n    if ((rc_cell[i] >> k) & 1) return rc_zg[i];" if rc else ""
    entrain = ENTRAINMENT_LAWS[config["entrainment_law"]].format(c0=c(0))
    spiral = f'''
__device__ __forceinline__ void fm_spiral({real} h, {real} ux, {real} uy, {real} si, {real} cf,
                                          {real} rho, {real} g, {real} kappa, {real} umin,
                                          {real} w, {real}* vx, {real}* vy) {{
    *vx = {c(0)};
    *vy = {c(0)};
    {real} sp = sqrt(ux * ux + uy * uy);
    if (!(h > {c(0)}) || !(sp >= umin) || !(sp > {c(0)})) return;
    {real} alpha = fmin(fmax(sqrt(fm_tau(h, sp * sp, cf, rho, g) / rho) / (kappa * sp), {c(0)}),
                        {c(0.5)});
    {real} s = w * {c(2)} / (kappa * kappa) * ({c(1)} - {c(0.5)} * alpha) * si / sp;
    *vx = -s * uy;
    *vy = s * ux;
}}''' if config.get("secondary_flow", "none") != "none" else ""
    deposit = DEPOSITION_LAWS[config["deposition_law"]]
    return f'''
__device__ __forceinline__ {real} fm_entrain({real} tau, {real} h, {real} sp, {real} tc,
                                              {real} e0, {real} a) {{
    (void)h; (void)sp;
    {real} x = tau / tc - {c(1)};
    {entrain}
}}
__device__ __forceinline__ {real} fm_deposit({real} h, {real} ws) {{
    {deposit}
}}
__device__ __forceinline__ {real} fm_tau({real} h, {real} sp2, {real} cf, {real} rho,
                                          {real} g) {{
    {tau}
}}
__device__ __forceinline__ {real} fm_rouse({real} h, {real} sp2, {real} cf, {real} rho,
                                             {real} g, {real} ws, {real} kappa) {{
    {real} tau = fm_tau(h, sp2, cf, rho, g);
    if (!(tau > {c(0)})) return {c(1)};
    {real} x = fmin(fmax((ws / (kappa * sqrt(tau / rho)) - {c(0.8)}) / {c(1.7)}, {c(0)}), {c(1)});
    return x * x * ({c(3)} - {c(2)} * x);
}}
__device__ __forceinline__ {real} fm_gdrift({real} h, {real} sp2, {real} cf, {real} rho,
                                              {real} g, {real} tc, {real} mu) {{
    {real} tau = fm_tau(h, sp2, cf, rho, g);
    {real} r = tau > tc ? tc / tau : {c(1)};
    return sqrt(sp2) * r / mu;
}}
__device__ __forceinline__ {real} fm_minmod({real} a, {real} b) {{
    return a * b > {c(0)} ? (fabs(a) < fabs(b) ? a : b) : {c(0)};
}}{spiral}
__device__ __forceinline__ {real} fm_side_z(const {real}* z, int i, int k{rc_sig}) {{
    int j = $ctx.grid.neighbour(i, k)$;
    if (j >= 0) return z[j] + {zoff(config, real, 'i', 'j')};{rc_ret}
    if (!$ctx.grid.can_out(i)$) return z[i];
    int o = $ctx.grid.neighbour(i, 3 - k)$;
    return fmin({c(2)} * z[i] - (o >= 0 ? z[o] : z[i]), z[i]);
}}{rock}
'''

