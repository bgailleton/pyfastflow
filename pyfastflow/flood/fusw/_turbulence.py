"""Horizontal turbulent (Reynolds) stresses of FuswProgram.

Depth-averaged momentum gains the divergence of h T_ij,

    T_ij = nu (dU_i/dx_j + dU_j/dx_i)          (full tensor, Boussinesq),

nu the eddy viscosity (m2/s) of the config ``turbulence``:

  - ``none``: no stress;
  - ``constant``: nu = NU0;
  - ``elder``: nu = NU0 + LAMBDA u* h (bed-generated turbulence);
  - ``smagorinsky``: nu = NU0 + (CS dx)^2 |S|;
  - ``mixing_length``: nu = NU0 + l^2 sqrt(|S|^2 + (CB u* / (KAPPA h))^2),
    l = KAPPA min(CM h, d_w) (Wu 2004; with CM = 1 / sqrt(6 CB) the bed
    term alone gives KAPPA u* h / 6), d_w the distance from the cell
    centre to the nearest wall within ``wall_search`` cells (config; 0:
    no wall limit): the nearest point of a dry (h <= HE_CA) or closed cell
    of the (2 wall_search + 1)^2 window (periodic axes wrap), or a domain
    edge whose face of the edge cell in the same row / column is a wall
    (code wall or face not selected); no wall within the window: no limit,

with |S|^2 = 2 (du/dx)^2 + 2 (dv/dy)^2 + (du/dy + dv/dx)^2 and
u*^2 = (D - 1) h |U| the bed shear velocity of the friction law (D the
friction divisor of ``_friction.py`` over a unit dt). nu = 0 on dry cells
(h <= HE_CA). Cell velocity gradients are centred differences; a neighbour
that is missing (edge, closed) or dry contributes the cell's own value.

``turbulence_kernel`` (one thread per cell) writes nu of a state into
``nu``. ``viscous_text`` is the device function adding the stress to a
face's momentum fluxes in ``flux``: on a face between cells a and b (a
west / north), with hf = min of the two hydrostatic face depths, nu_f the
mean of their nu, n the normal and t the tangential velocity,

    F_n -= hf nu_f 2 (n_b - n_a) / dx,
    F_t -= hf nu_f ((t_b - t_a) / dx + (dn/dt_a + dn/dt_b) / 2),

the second term of F_t the cross derivative of the normal velocity along
the face averaged over the two cells. Boundary faces carry no stress
(free slip). The face speed of the time step gains 6 nu_f / dx,
dt <= cfl / (c / dx + 6 nu / dx^2): explicit diffusion alone needs
dt <= dx^2 / (6 nu) (2 nu + nu on the normal and tangential second
derivatives of each component), and the dissipation of the Riemann flux
adds to it (with ``hll`` at cfl 0.5, nu = 0.5 m2/s, h = 1 m, dx = 1 m,
the larger of the two limits alone was unstable).

``declare(b, shape)`` declares on the ProgramBuilder ``b`` the configs
``turbulence`` and ``wall_search``, the scalar ``karman`` (also the von
Karman constant of ``_secondary.py``) and, each only with the models
reading it, the per-cell parameters ``nu0`` (every model) and
``elder_lambda`` (``elder``; ``shape``: the cell shape), the scalars
``smagorinsky_cs`` (``smagorinsky``), ``mixing_cm`` and ``mixing_cb``
(``mixing_length``), and the eddy viscosity ``nu`` (output).

Author: B.G (11/2026)
"""

import numpy as np

from pyfastflow.core import KernelBuilder

from ._common import BOUNDARY_CODES, compose, geometry, literal, real_type

TURBULENCES = ("none", "constant", "elder", "smagorinsky", "mixing_length")


def declare(b, shape):
    b.config("turbulence", choices=TURBULENCES, default="none")
    b.config("wall_search", default=3)
    model = lambda *names: lambda c: c["turbulence"] in names
    b.param("nu0", "auto", "f32", value=0.0, shape=shape, when=lambda c: c["turbulence"] != "none")
    b.param("elder_lambda", "auto", "f32", value=0.07, shape=shape, when=model("elder"))
    b.param("smagorinsky_cs", "auto", "f32", value=0.1, when=model("smagorinsky"))
    b.param("karman", "auto", "f32", value=0.41)
    for name, value in (("mixing_cm", 1.0 / np.sqrt(6.0 * 2.34)), ("mixing_cb", 2.34)):
        b.param(name, "auto", "f32", value=value, when=model("mixing_length"))
    b.data("nu", lambda c: c["precision"], shape, role="output",
           when=lambda c: c["turbulence"] != "none", reset=0)


def _gradient_text(real, c):
    """Device helper: centred difference of field f at cell i between
    neighbour slots km (minus side) and kp (plus side), dry or missing
    neighbours replaced by the cell."""
    return f'''
__device__ {real} fusw_grad(const {real}* f, const {real}* h, int i, int km, int kp,
                            {real} he, {real} dx) {{
    int jm = $ctx.grid.neighbour(i, km)$;
    int jp = $ctx.grid.neighbour(i, kp)$;
    {real} fm = (jm >= 0 && h[jm] > he) ? f[jm] : f[i];
    {real} fp = (jp >= 0 && h[jp] > he) ? f[jp] : f[i];
    return (fp - fm) / ({c(2)} * dx);
}}
'''


def _wall_text(config, real, c, h):
    """Text setting ``dw``, the wall distance of cell i (see the module
    docstring)."""
    nx, ny, n, px, py = geometry(config)
    r = int(config["wall_search"])
    if r <= 0:
        return f"\n            {real} dw = {c(1e30)};"

    def axis(var, size, periodic):
        if periodic:
            return f"{var} = ({var} % {size} + {size}) % {size};"
        return f"if ({var} < 0 || {var} >= {size}) continue;"

    def edge(near, distance, cell, bit):
        wall = BOUNDARY_CODES["wall"]
        return (f"\n            if ({near}) {{"
                f"\n                int e = {cell};"
                f"\n                int code = ((boundary_faces[e] >> {bit}) & 1) ? (int)boundary_type[e] : 0;"
                f"\n                if (code == {wall}) dw = fmin(dw, ({distance}) * dx);"
                f"\n            }}")

    edges = ""
    if not px:
        edges += edge(f"x < {r}", f"x + {c(0.5)}", f"y * {nx}", 1)
        edges += edge(f"x > {nx - 1 - r}", f"{nx} - x - {c(0.5)}", f"y * {nx} + {nx - 1}", 2)
    if not py:
        edges += edge(f"y < {r}", f"y + {c(0.5)}", "x", 0)
        edges += edge(f"y > {ny - 1 - r}", f"{ny} - y - {c(0.5)}", f"{n - nx} + x", 3)
    return f"""
            {real} dw = {c(1e30)};
            int x = i % {nx}, y = i / {nx};
            for (int oy = -{r}; oy <= {r}; ++oy) {{
                for (int ox = -{r}; ox <= {r}; ++ox) {{
                    if (ox == 0 && oy == 0) continue;
                    int xx = x + ox, yy = y + oy;
                    {axis("xx", nx, px)}
                    {axis("yy", ny, py)}
                    int j = yy * {nx} + xx;
                    if ($ctx.grid.is_active(j)$ && {h}[j] > he) continue;
                    {real} ex = fmax(fabs(({real})ox) - {c(0.5)}, {c(0)});
                    {real} ey = fmax(fabs(({real})oy) - {c(0.5)}, {c(0)});
                    dw = fmin(dw, sqrt(ex * ex + ey * ey) * dx);
                }}
            }}{edges}"""


def turbulence_kernel(bundles, config, helpers, src, gate):
    """Kernel writing nu of the state ``src`` (h, u, v names)."""
    model = config["turbulence"]
    nx, ny, n, px, py = geometry(config)
    real = real_type(config)
    c = literal(real)
    h, u, v = src
    ustar = f'''
            {real} speed = sqrt(ui * ui + vi * vi);
            {real} us2 = ($ctx.friction(hi, speed, {c(1)}, i)$ - {c(1)}) * hi * speed;
            {real} ustar = sqrt(fmax(us2, {c(0)}));'''
    strain = f'''
            {real} dudx = fusw_grad({u}, {h}, i, 1, 2, he, dx);
            {real} dudy = fusw_grad({u}, {h}, i, 0, 3, he, dx);
            {real} dvdx = fusw_grad({v}, {h}, i, 1, 2, he, dx);
            {real} dvdy = fusw_grad({v}, {h}, i, 0, 3, he, dx);
            {real} s2 = {c(2)} * dudx * dudx + {c(2)} * dvdy * dvdy
                      + (dudy + dvdx) * (dudy + dvdx);'''
    body = {
        "constant": "",
        "elder": ustar + f'''
            nut += ({real})$ctx.LAMBDA.get(i)$ * ustar * hi;''',
        "smagorinsky": strain + f'''
            {real} ls = ({real})$ctx.CS.get(0)$ * dx;
            nut += ls * ls * sqrt(s2);''',
        "mixing_length": ustar + strain + _wall_text(config, real, c, h) + f'''
            {real} kappa = ({real})$ctx.KAPPA.get(0)$;
            {real} l = kappa * fmin(({real})$ctx.CM.get(0)$ * hi, dw);
            {real} bed = ({real})$ctx.CB.get(0)$ * ustar / (kappa * hi);
            nut += l * l * sqrt(s2 + bed * bed);''',
    }[model]
    walls = ("\n        const unsigned char* boundary_type, const unsigned char* boundary_faces,"
             if model == "mixing_length" and int(config["wall_search"]) > 0 else "")
    text = _gradient_text(real, c) + f'''
extern "C" __global__ void fusw_turbulence(
        const {real}* {h}, const {real}* {u}, const {real}* {v}, {real}* nu,{walls}
        const unsigned int* control) {{
    {gate}
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    {real} he = ({real})$ctx.HE_CA.get(0)$;
    {real} hi = {h}[i];
    if (!$ctx.grid.is_active(i)$ || !(hi > he)) {{ nu[i] = {c(0)}; return; }}
    {real} dx = ({real})$ctx.grid.DX.get(0)$;
    {real} ui = {u}[i], vi = {v}[i];
    (void)ui; (void)vi; (void)dx;
    {real} nut = ({real})$ctx.NU0.get(i)$;{body}
    nu[i] = nut;
}}
'''
    return compose(KernelBuilder(text, domain=n), bundles, helpers,
                    ("friction",) if model in ("elder", "mixing_length") else ())


def viscous_text(real):
    """Device function adding the turbulent stress of face (a, b) to the
    normal (Fn) and tangential (Ft) momentum fluxes and raising the face
    speed C (see the module docstring)."""
    c = literal(real)
    return _gradient_text(real, c) + f'''
__device__ void fusw_viscous(const {real}* h, const {real}* u, const {real}* v,
                             const {real}* nu, int a, int b, int axis, {real} hf,
                             {real} he, {real} dx, {real}* Fn, {real}* Ft, {real}* C) {{
    if (a < 0 || b < 0) return;
    if (!(hf > he)) return;
    {real} nf = {c(0.5)} * (nu[a] + nu[b]);
    if (!(nf > {c(0)})) return;
    const {real}* n = axis == 0 ? u : v;
    const {real}* t = axis == 0 ? v : u;
    int km = axis == 0 ? 0 : 1, kp = axis == 0 ? 3 : 2;
    {real} cross = {c(0.5)} * (fusw_grad(n, h, a, km, kp, he, dx)
                               + fusw_grad(n, h, b, km, kp, he, dx));
    {real} k = hf * nf;
    *Fn -= k * {c(2)} * (n[b] - n[a]) / dx;
    *Ft -= k * ((t[b] - t[a]) / dx + cross);
    *C += {c(6)} * nf / dx;
}}
'''
