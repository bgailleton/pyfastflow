"""Curvature-induced secondary flow (spiral motion) of FuswProgram,
config ``secondary_flow`` = ``linear``: the Kalkwijk & Booij (1986)
spiral-motion model in the form of the Delft3D-FLOW manual (section 9.6,
eqs 9.151-9.167), without its Coriolis source and its horizontal diffusion
of I.

The spiral motion intensity I (m/s, state ``spiral``) is transported by the
depth-averaged flow and relaxes towards its equilibrium:

    d(h I)/dt + div(h U I) = -h (I - I_e) / T_a,
    I_e = h |U| / R_s,   T_a = L_a / |U|,   L_a = (1 - 2 alpha) h / (2 kappa^2 alpha),

alpha = sqrt(g) / (kappa C) = u* / (kappa |U|), u* the bed shear velocity
of the friction law (``_turbulence.py``), KAPPA = ``karman``. The signed
streamline curvature is

    1 / R_s = (u a_y - v a_x) / |U|^3,   a = (U . grad) U,

positive when the flow turns towards +e_n = (-v, u) / |U| (to its left in
the x / y frame); I > 0 then means a near-bed secondary flow towards +e_n
(the centre of curvature) and a near-surface one away from it. The
depth-averaged momentum gains div(h T), T the stresses of the
dispersion of the streamwise and secondary profiles (Delft3D 9.149-9.155),

    T_xx = -2 b u v,   T_xy = T_yx = b (u^2 - v^2),   T_yy = 2 b u v,
    b = beta* r / |U|,   r = I clamped to |r| <= 0.1 |U| (R_s* >= 10 h),
    beta* = BETA_C (5 alpha - 15.6 alpha^2 + 37.5 alpha^3),

i.e. the streamwise momentum flux beta* h |U| I across the streamlines,
towards -e_n (outer bank) for I > 0. alpha is clamped to [0, 1/2]; where
alpha >= 1/2 (L_a <= 0) I is set to I_e. |U| in the denominators of
1 / R_s and b is at least ``secondary_umin``. Dry or closed cells: I = 0,
no stress.

Numerics:

  - ``secondary_kernel`` (one thread per cell), before every flux
    evaluation: from the state (h, u, v, I) writes I_e (``sf_ie``), the
    relaxation rate 1 / T_a (``sf_rate``, -1 for instant) and the cell
    stresses T (``sf_txx``, ``sf_txy``, ``sf_tyy``, m2/s2); velocity
    gradients centred, a missing or dry neighbour giving the cell's value;
  - ``flux``: the face momentum fluxes lose hf times the mean of T of the
    two cells, hf = min of the two hydrostatic face depths as for the
    turbulent stress (a stress carried by the deeper side into a thin
    one would accelerate it without bound); none on boundary faces or
    when one side is dry: x faces F_x -= hf T_xx, F_y -= hf T_xy, y faces
    F_x -= hf T_xy, F_y -= hf T_yy;
    the face flux of h I (``fxs``, ``fys``) is the mass flux times the
    upwind I (first order), entering through a boundary face with the
    I_e of its cell (Delft3D: equilibrium at inflow boundaries);
  - ``stage``: h I* = h I - dt/dx div(f_I), then the relaxation implicit,
    I = (h I* + dt h I_e / T_a) / (h (1 + dt / T_a)), h the new depth;
    Heun average weighted by h like the discharges.

The bed shear stress deviates towards +e_n by tan(delta) = A I / |U|,
A = (2 / kappa^2)(1 - alpha / 2) (Delft3D 9.145), returned by
``FuswProgram.secondary_angle``.

``declare(b, shape)`` declares on the ProgramBuilder ``b`` the config
``secondary_flow`` and, with the model, the scalars ``beta_c`` and
``secondary_umin``, the spiral intensity ``spiral`` (output), its order-2
stage copy ``spiral_s``, the cell terms ``SECONDARY_OUT`` and the h I face
fluxes ``fxi`` / ``fyi`` (``shape``: the cell shape).

Author: B.G (11/2026)
"""

from pyfastflow.core import KernelBuilder

from ._common import compose, geometry, literal, real_type
from ._turbulence import _gradient_text

SECONDARY_FLOWS = ("none", "linear")
SECONDARY_OUT = ("sf_ie", "sf_rate", "sf_txx", "sf_txy", "sf_tyy")


def declare(b, shape):
    b.config("secondary_flow", choices=SECONDARY_FLOWS, default="none")
    on = lambda c: c["secondary_flow"] != "none"
    b.param("beta_c", "auto", "f32", value=0.5, when=on)
    b.param("secondary_umin", "auto", "f32", value=1.0e-3, when=on)
    real = lambda c: c["precision"]
    ny, nx = shape
    b.data("spiral", real, shape, role="output", when=on, reset=0)
    b.data("spiral_s", real, shape, role="internal",
           when=lambda c: on(c) and int(c["order"]) == 2, reset=0)
    for name in SECONDARY_OUT:
        b.data(name, real, shape, role="internal", when=on, reset=0)
    b.data("fxi", real, (ny, nx + 1), role="internal", when=on, reset=0)
    b.data("fyi", real, (ny + 1, nx), role="internal", when=on, reset=0)


def secondary_kernel(bundles, config, helpers, src, gate):
    """Kernel writing ``SECONDARY_OUT`` from the state ``src``
    (h, u, v, I names)."""
    nx, ny, n, px, py = geometry(config)
    real = real_type(config)
    c = literal(real)
    h, u, v, s = src
    outs = ", ".join(f"{real}* {name}" for name in SECONDARY_OUT)
    zero = " ".join(f"{name}[i] = {c(0)};" for name in SECONDARY_OUT)
    text = _gradient_text(real, c) + f'''
extern "C" __global__ void fusw_secondary(
        const {real}* {h}, const {real}* {u}, const {real}* {v}, const {real}* {s},
        {outs}, const unsigned int* control) {{
    {gate}
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    {real} he = ({real})$ctx.HE_CA.get(0)$;
    {real} hi = {h}[i];
    if (!$ctx.grid.is_active(i)$ || !(hi > he)) {{ {zero} return; }}
    {real} dx = ({real})$ctx.grid.DX.get(0)$;
    {real} kappa = ({real})$ctx.KAPPA.get(0)$;
    {real} umin = ({real})$ctx.SF_UMIN.get(0)$;
    {real} ui = {u}[i], vi = {v}[i];
    {real} speed = sqrt(ui * ui + vi * vi);
    {real} ug = fmax(speed, umin);
    {real} fr = $ctx.friction(hi, ug, {c(1)}, i)$ - {c(1)};
    {real} alpha = sqrt(fmax(fr, {c(0)}) * hi / ug) / kappa;
    {real} dudx = fusw_grad({u}, {h}, i, 1, 2, he, dx);
    {real} dudy = fusw_grad({u}, {h}, i, 0, 3, he, dx);
    {real} dvdx = fusw_grad({v}, {h}, i, 1, 2, he, dx);
    {real} dvdy = fusw_grad({v}, {h}, i, 0, 3, he, dx);
    {real} ax = ui * dudx + vi * dudy;
    {real} ay = ui * dvdx + vi * dvdy;
    sf_ie[i] = hi * (ui * ay - vi * ax) / (ug * ug);
    if (alpha >= {c(0.5)}) sf_rate[i] = {c(-1)};
    else if (alpha > {c(0)})
        sf_rate[i] = speed * {c(2)} * kappa * kappa * alpha / (({c(1)} - {c(2)} * alpha) * hi);
    else sf_rate[i] = {c(0)};
    {real} a = fmin(alpha, {c(0.5)});
    {real} beta = ({real})$ctx.BETA_C.get(0)$
                  * ({c(5)} * a - {c(15.6)} * a * a + {c(37.5)} * a * a * a);
    {real} r = fmax(fmin({s}[i], {c(0.1)} * ug), {c(-0.1)} * ug);
    {real} b = beta * r / ug;
    sf_txx[i] = {c(-2)} * b * ui * vi;
    sf_txy[i] = b * (ui * ui - vi * vi);
    sf_tyy[i] = {c(2)} * b * ui * vi;
}}
'''
    return compose(KernelBuilder(text, domain=n), bundles, helpers, ("friction",))


def dispersion_text(real):
    """Device function adding the dispersion stress and the upwind h I
    flux of face (a, b) (see the module docstring)."""
    c = literal(real)
    return f'''
__device__ void fusw_dispersion(const {real}* h, const {real}* s, const {real}* ie,
                                const {real}* txx, const {real}* txy, const {real}* tyy,
                                int a, int b, int axis, {real} he, {real} hf, {real} f1,
                                {real}* Fx, {real}* Fy, {real}* FI) {{
    {real} sa = a >= 0 ? s[a] : ie[b];
    {real} sb = b >= 0 ? s[b] : ie[a];
    *FI = f1 * (f1 > {c(0)} ? sa : sb);
    if (a < 0 || b < 0 || !(h[a] > he) || !(h[b] > he) || !(hf > he)) return;
    {real} k = {c(0.5)} * hf;
    if (axis == 0) {{
        *Fx -= k * (txx[a] + txx[b]);
        *Fy -= k * (txy[a] + txy[b]);
    }} else {{
        *Fx -= k * (txy[a] + txy[b]);
        *Fy -= k * (tyy[a] + tyy[b]);
    }}
}}
'''
