"""FullSWOF finite-volume shallow-water solver on a D4 quadtree (CuPy only).

The scheme of ``pyfastflow.flood.fusw`` with its Riemann fluxes, limiters and
friction laws: order 1, or MUSCL with Heun; hydrostatic reconstruction; a CFL
time step with the wave-speed growth and restarts. State h, u, v per leaf.

A side of a leaf (0 north, 1 west, 2 east, 3 south) holds the slots ``2 side``
and ``2 side + 1``: one neighbour of the same size or coarser, or two finer
ones. Each link is one face of length ``min(dx_i, dx_j)``:

  - ``slopes``: limited differences per axis. With d the distance between
    centres and two finer neighbours averaged, the one-sided differences are
    (h_i - h_j) dx_i / d, so a uniform tree gives the raster formula;
  - ``rhs``: fluxes, pressure and bed terms per leaf. Both leaves of a link
    evaluate its flux at the one call site, west or north side as left, so they
    get the same bits. Each subface carries its own hydrostatic cut;
  - ``dt``: min(dt_max, cfl / (growth max(c / dx_i))), over every leaf's links;
  - ``euler`` or ``first`` + ``second``: the update, with the point-wise
    terms of the raster update in its order (``pyfastflow.flood.fusw._terms``):
    rain and sources, ``infiltration`` (Green-Ampt, cumulative depth
    ``infiltrated``), the body force of ``slope_x`` / ``slope_y``, the
    semi-implicit ``friction`` with ``bank_friction`` (``tf_bank``, the raster
    law over the tree faces), then the ``velocity`` / ``heun`` helpers.

A side without a neighbour is a domain edge: on an outlet leaf the ``outlet_type``
ghost state of :mod:`pyfastflow.flood.fusw._boundary` (a sink absorbs the leaf's
water and its faces act as walls), a wall otherwise. With order 2 the state
beyond a wall (or sink) face is the mirror of the leaf's reconstructed face state
(h, -u_n, u_t, z), so no mass crosses it. Rain is the scalar ``rain``, or
with ``rain_map`` the per-leaf rate ``rain_leaf`` (the nan-mean of a finest
raster over the leaf, resampled on every refinement).

No-data leaves hold no water and take no rain; a neighbour that is no-data counts
as a domain edge on that face. A no-data leaf is one with no valid cell, so a
coarse leaf straddling the footprint is active as a whole until it is refined.

``outlet_type="neumann"`` copies the leaf depth above a ghost bed extrapolated
from the terrain: where the bed rises towards the edge this raises the ghost
water surface and feeds water into the domain. Prefer ``normal_depth`` or
``sink`` on a real DEM.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from pyfastflow.core import Extent, HelperBuilder, KernelBuilder, RoutineBuilder
from pyfastflow.core.context.program import Dim, ProgramBuilder
from pyfastflow.core.model.bridge import export
from pyfastflow.flood.fusw._boundary import make_ghost
from pyfastflow.flood.fusw._common import BOUNDARY_CODES, OUTLET_TYPES, PRECISIONS, literal, warp_reduce
from pyfastflow.flood.fusw import _friction, _infiltration
from pyfastflow.flood.fusw._friction import make_friction
from pyfastflow.flood.fusw._limiters import LIMITERS, make_limiter
from pyfastflow.flood.fusw._riemann import FLUXES, make_flux
from pyfastflow.flood.fusw._kernels import _infiltration_text
from pyfastflow.flood.fusw._terms import declare_slope, make_heun, make_momentum, make_velocity
from pyfastflow.quadtree import check_conditions, condition_flags, condition_names, footprint, transfer

from ._shared import TREE_OPTIONS, RainBudget, build_quadtree, tree_options

SHAPE = (Dim("ny"), Dim("nx"))
STATE = ("h", "u", "v")
STAGE_STATE = ("hs", "us", "vs")
SLOPES = ("sx_h", "sx_z", "sx_n", "sx_t", "sy_h", "sy_z", "sy_n", "sy_t")
RATES = ("rh", "rx", "ry")

C_TIME, C_DT, C_GROWTH = range(3)
K_RATE0, K_RATE1, K_REDO, K_RESTARTS, K_STEP = range(5)
# Out and in through the outlet faces apart, per stage: an inflow cannot hide in a net outflow.
S_OUT0, S_OUT1, S_THRESHOLD, S_SINK, S_IN0, S_IN1, S_INFILTRATION = range(7)
N_STEP_BUDGET = 7
B_OUT, B_THRESHOLD, B_IN, B_INFILTRATION = range(4)
SOIL = ("ks", "kc", "dtheta", "psi", "zcrust", "imax")

ALIAS = {"FRICTION": "friction_coefficient"}
"""Program names of the kernel PARAM slots not named by their lower case."""


def _real(config):
    return PRECISIONS[config["precision"]]


def _dtype(config):
    return config["precision"]


def _extent(config):
    return int(config["nx"]) * int(config["ny"])


def _order(config):
    return int(config["order"])


_INDEX = "int i = blockIdx.x * blockDim.x + threadIdx.x;"


def _local(config):
    return config.get("time_stepping", "global") == "local"


def _relative(config):
    """Order 2 with ``bed_frame`` relative: reconstructed beds as offsets from
    the leaf bed, neighbour beds as differences z_j - z_i (f32 keeps them
    exact; ``pyfastflow.flood.fusw._kernels``)."""
    return _order(config) == 2 and config.get("bed_frame", "relative") == "relative"


def block_geometry(config):
    """(B, number of blocks) of the leaf blocks with ``blocks``: B
    consecutive leaves (Morton order) per block; None without."""
    if not config.get("blocks", False):
        return None
    b = int(config["block_leaves"])
    return b, -(-_extent(config) // b)


def _block_check(config):
    b = int(config["block_leaves"])
    if b % 32 or b > 1024 or b < 32:
        raise ValueError(f"blocks: block_leaves {b} must be a multiple of 32, 32 to 1024")


def _leaf_index(config, apply, slopes=False):
    """Kernel arguments, leaf index text and launch keywords of ``rhs``
    (``apply`` False), ``apply`` or ``slopes``: one thread per leaf, or with
    ``blocks`` one CUDA block per leaf block of ``blk_list``, laid out as the
    update list S (``blk_count[1]`` blocks), the rest of the rate list R
    (``blk_count[0]`` in all, run-time extent "blocks") and the rest of the
    slope list L (``blk_count[2]``, extent "blk_slopes"): ``rhs`` runs over
    R, ``apply`` over S, ``slopes`` over L."""
    geo = block_geometry(config)
    if geo is None:
        return "", _INDEX, {"domain": _extent(config)}
    b, n_blocks = geo
    limit = 2 if slopes else 1 if apply else 0
    index = (f"if (blockIdx.x >= blk_count[{limit}]) return;\n"
             f"    int i = blk_list[blockIdx.x] * {b} + (int)threadIdx.x;")
    name = "blk_slopes" if slopes else "blocks"
    return ("const int* blk_list, const unsigned int* blk_count, ", index,
            {"domain": Extent(name, per=b, bucket="quarter_octave", limit=n_blocks), "block": b})


def _gate(gated):
    return f"if (control[{K_REDO}] == 0u) return;" if gated else ""


def _skip(config, cell):
    """Device condition, prefixed: ``cell`` is no-data. Empty without a mask."""
    return f" || $ctx.grid.nodata({cell})$" if config["tree"]._has_nodata else ""


def _neighbours_text(config):
    """Mean state and distance of the neighbours of a side, and the state beyond an edge."""
    real = _real(config)
    c = literal(real)
    code = BOUNDARY_CODES[config["outlet_type"]]
    return f'''
__device__ int tf_mean(const {real}* h, const {real}* u, const {real}* v, const {real}* z,
                       int i, int sd, {real}* hs, {real}* un, {real}* ut, {real}* zs, {real}* d) {{
    bool xa = (sd == 1 || sd == 2);
    {real} sh = {c(0)}, sn = {c(0)}, st = {c(0)}, sz = {c(0)}, sd2 = {c(0)};
    int count = 0;
    for (int t = 0; t < 2; ++t) {{
        int j = $ctx.grid.neighbour_raw(i, 2 * sd + t)$;
        if (j < 0{_skip(config, "j")}) continue;
        sh += h[j];
        sn += xa ? u[j] : v[j];
        st += xa ? v[j] : u[j];
        sz += z[j];
        sd2 += ({real})$ctx.grid.dx(j)$;
        ++count;
    }}
    if (count == 0) return 0;
    {real} w = {c(1)} / ({real})count;
    *hs = sh * w; *un = sn * w; *ut = st * w; *zs = sz * w;
    *d = {c(0.5)} * (({real})$ctx.grid.dx(i)$ + sd2 * w);
    return count;
}}
{_mean_rel_text(config) if _relative(config) else ""}
__device__ void tf_ghost(const {real}* h, const {real}* u, const {real}* v, const {real}* z,
                         int i, int sd, {real}* hs, {real}* un, {real}* ut, {real}* zs) {{
    bool xa = (sd == 1 || sd == 2);
    {real} zc = z[i], dx = ({real})$ctx.grid.dx(i)$, zopp = zc;
    {real} ho, no, to, zo, d;
    if (tf_mean(h, u, v, z, i, 3 - sd, &ho, &no, &to, &zo, &d) > 0) zopp = zc - (zc - zo) * dx / d;
    int edge = $ctx.grid.can_out(i)$ ? {code} : 0;
    $ctx.ghost(edge, i, sd >= 2 ? 1 : -1, h[i],
               xa ? u[i] : v[i], xa ? v[i] : u[i], zc, zopp, dx, {c(1)}, 1, hs, un, ut, zs)$;
}}
'''


def _mean_rel_text(config):
    """``tf_mean_rel``: ``tf_mean`` with the bed as the mean of z_j - z_i."""
    real = _real(config)
    c = literal(real)
    return f'''
__device__ int tf_mean_rel(const {real}* h, const {real}* u, const {real}* v, const {real}* z,
                           int i, int sd, {real}* hs, {real}* un, {real}* ut, {real}* zs, {real}* d) {{
    bool xa = (sd == 1 || sd == 2);
    {real} sh = {c(0)}, sn = {c(0)}, st = {c(0)}, sz = {c(0)}, sd2 = {c(0)};
    int count = 0;
    for (int t = 0; t < 2; ++t) {{
        int j = $ctx.grid.neighbour_raw(i, 2 * sd + t)$;
        if (j < 0{_skip(config, "j")}) continue;
        sh += h[j];
        sn += xa ? u[j] : v[j];
        st += xa ? v[j] : u[j];
        sz += z[j] - z[i];
        sd2 += ({real})$ctx.grid.dx(j)$;
        ++count;
    }}
    if (count == 0) return 0;
    {real} w = {c(1)} / ({real})count;
    *hs = sh * w; *un = sn * w; *ut = st * w; *zs = sz * w;
    *d = {c(0.5)} * (({real})$ctx.grid.dx(i)$ + sd2 * w);
    return count;
}}
'''


def _ghost(config):
    return export(make_ghost(_real(config), "discharge"))


def _slopes_kernel(bundles, config, src, gated):
    real, c = _real(config), literal(_real(config))
    h, u, v = src
    out = ", ".join(f"{real}* {name}" for name in SLOPES)

    rel = _relative(config)
    mean = "tf_mean_rel" if rel else "tf_mean"
    to_rel = " z0 -= z1;" if rel else ""
    to_rel2 = " z2 -= z1;" if rel else ""
    bed = ("$ctx.limiter(((h1 - h0) - z0) * a, ((h2 - h1) + z2) * b)$" if rel else
           "$ctx.limiter((h1 - h0 + z1 - z0) * a, (h2 - h1 + z2 - z1) * b)$")

    def axis(left, right, sh, sz, sn, st):
        return f'''
        {{
            {real} h0, n0, t0, z0, d0, h2, n2, t2, z2, d2;
            if ({mean}({h}, {u}, {v}, z, i, {left}, &h0, &n0, &t0, &z0, &d0) == 0) {{
                tf_ghost({h}, {u}, {v}, z, i, {left}, &h0, &n0, &t0, &z0);{to_rel}
                d0 = dx;
            }}
            if ({mean}({h}, {u}, {v}, z, i, {right}, &h2, &n2, &t2, &z2, &d2) == 0) {{
                tf_ghost({h}, {u}, {v}, z, i, {right}, &h2, &n2, &t2, &z2);{to_rel2}
                d2 = dx;
            }}
            {real} a = dx / d0, b = dx / d2;
            {real} n1 = {"u1" if left == 1 else "v1"}, t1 = {"v1" if left == 1 else "u1"};
            {sh}[i] = $ctx.limiter((h1 - h0) * a, (h2 - h1) * b)$;
            {sz}[i] = {bed};
            {sn}[i] = $ctx.limiter((n1 - n0) * a, (n2 - n1) * b)$;
            {st}[i] = $ctx.limiter((t1 - t0) * a, (t2 - t1) * b)$;
        }}'''

    list_args, index, launch = _leaf_index(config, False, slopes=True)
    text = _neighbours_text(config) + f'''
extern "C" __global__ void tf_slopes({list_args}const {real}* {h}, const {real}* {u}, const {real}* {v},
        const {real}* z, {out}, const unsigned int* control) {{
    {_gate(gated)}
    {index}
    if (i >= $ctx.grid.n_leaves()${_skip(config, "i")}) return;
    {real} dx = ({real})$ctx.grid.dx(i)$;
    {real} h1 = {h}[i], u1 = {u}[i], v1 = {v}[i], z1 = z[i];
    {axis(1, 2, "sx_h", "sx_z", "sx_n", "sx_t")}
    {axis(0, 3, "sy_h", "sy_z", "sy_n", "sy_t")}
}}
'''
    return (KernelBuilder(text, **launch).compose("grid", bundles["grid"])
            .compose("limiter", export(make_limiter(config["limiter"], real)))
            .compose("ghost", _ghost(config)).freeze())


def _rhs_kernel(bundles, config, src, rate_slot, out_slot, gated):
    real, c = _real(config), literal(_real(config))
    h, u, v = src
    second = _order(config) == 2
    rel = _relative(config)
    zs_text = (f"right ? {c(0.5)} * (dhz - dh) : {c(0.5)} * (dh - dhz)" if rel else
               f"right ? z1 + {c(0.5)} * (dhz - dh) : z1 + {c(0.5)} * (dh - dhz)")
    slopes_args = "".join(f", const {real}* {name}" for name in SLOPES) if second else ""
    slopes_pass = "".join(f", {name}" for name in SLOPES) if second else ""
    if second:
        recon = f'''
    bool right = sd >= 2, xa = (sd == 1 || sd == 2);
    {real} h1 = h[i], n1 = xa ? u[i] : v[i], t1 = xa ? v[i] : u[i], z1 = z[i];
    {real} dh = xa ? sx_h[i] : sy_h[i], dhz = xa ? sx_z[i] : sy_z[i];
    {real} dn = xa ? sx_n[i] : sy_n[i], dt = xa ? sx_t[i] : sy_t[i];
    {real} hr = h1 + dh * {c(0.5)}, hl = h1 - dh * {c(0.5)};
    *hs = right ? hr : hl;
    *zs = {zs_text};
    if (h1 > {c(0)}) {{
        *un = right ? n1 + hl * dn * {c(0.5)} / h1 : n1 - hr * dn * {c(0.5)} / h1;
        *ut = right ? t1 + hl * dt * {c(0.5)} / h1 : t1 - hr * dt * {c(0.5)} / h1;
    }} else {{
        *un = right ? n1 + dn * {c(0.5)} : n1 - dn * {c(0.5)};
        *ut = right ? t1 + dt * {c(0.5)} : t1 - dt * {c(0.5)};
    }}'''
        bed_x = f"gd * {c(2)} * {h}[i] * (sx_z[i] - sx_h[i])"
        bed_y = f"gd * {c(2)} * {h}[i] * (sy_z[i] - sy_h[i])"
    else:
        recon = f'''
    bool xa = (sd == 1 || sd == 2);
    *hs = h[i]; *un = xa ? u[i] : v[i]; *ut = xa ? v[i] : u[i]; *zs = z[i];'''
        bed_x = bed_y = c(0)
    reduce = (f'''
    rate = fusw_warp_max(rate);
    if ((threadIdx.x & 31) == 0 && rate > {c(0)})
        atomicMax(&control[{rate_slot}], __float_as_uint((float)rate));'''
              if rate_slot is not None else "")
    list_args, index, launch = _leaf_index(config, False)
    stores = _local(config) and tuple(src) == STATE
    rate_args = f", {real}* rate_leaf" if stores else ""
    rate_store = "\n        rate_leaf[i] = rate;" if stores else ""
    if _rh0(config) and tuple(src) == STATE:
        rate_args += f", {real}* rh0"
        rate_store += "\n        rh0[i] = rh[i];"
    mirror = ""
    if second:
        wall = ("true" if config["outlet_type"] == "sink" else f"!$ctx.grid.can_out(i)$")
        mirror = f"\n                    if ({wall}) {{ hb = ho; nb = -no; tb = to; zb = zo; }}"
    text = warp_reduce(real) + _neighbours_text(config) + f'''
__device__ void tf_recon(const {real}* h, const {real}* u, const {real}* v, const {real}* z{slopes_args},
                         int i, int sd, {real}* hs, {real}* un, {real}* ut, {real}* zs) {{{recon}
}}

extern "C" __global__ void tf_rhs({list_args}const {real}* {h}, const {real}* {u}, const {real}* {v}, const {real}* z{slopes_args},
        {real}* rh, {real}* rx, {real}* ry, unsigned int* control, double* step_budget{rate_args}) {{
    {_gate(gated)}
    {index}
    {real} rate = {c(0)};
    if (i < $ctx.grid.n_leaves()$ && !(false{_skip(config, "i")})) {{
        {real} dx = ({real})$ctx.grid.dx(i)$;
        {real} gd = {c(0.5)} * ({real})$ctx.GRAVITY.get(0)$;
        {real} mass = {c(0)}, mx = {c(0)}, my = {c(0)};
        double out = 0.0, back = 0.0;
        for (int sd = 0; sd < 4; ++sd) {{
            bool right = sd >= 2, xa = (sd == 1 || sd == 2);
            {real} s = right ? {c(1)} : {c(-1)};
            {real} ho, no, to, zo;
            tf_recon({h}, {u}, {v}, z{slopes_pass}, i, sd, &ho, &no, &to, &zo);
            int filled = 0;
            for (int t = 0; t < 2; ++t) {{
                int j = $ctx.grid.neighbour_raw(i, 2 * sd + t)$;
                if (j < 0 && (t == 0 || filled > 0)) continue;
                {real} hb, nb, tb, zb, width = dx;
                if (j >= 0) {{
                    ++filled;
                    width = fmin(dx, ({real})$ctx.grid.dx(j)$);
                }}
                bool open = !(j < 0{_skip(config, "j")});
                if (open) {{
                    tf_recon({h}, {u}, {v}, z{slopes_pass}, j, 3 - sd, &hb, &nb, &tb, &zb);{" zb += z[j] - z[i];" if rel else ""}
                }} else {{
                    tf_ghost({h}, {u}, {v}, z, i, sd, &hb, &nb, &tb, &zb);{" zb -= z[i];" if rel else ""}{mirror}
                }}
                {real} hL = right ? ho : hb, nL = right ? no : nb, tL = right ? to : tb, zL = right ? zo : zb;
                {real} hR = right ? hb : ho, nR = right ? nb : no, tR = right ? tb : to, zR = right ? zb : zo;
                {real} dz = zR - zL;
                {real} hl = fmax(hL - fmax(dz, {c(0)}), {c(0)});
                {real} hr = fmax(hR - fmax(-dz, {c(0)}), {c(0)});
                {real} f1, fn, ft, cw;
                $ctx.flux(hl, nL, tL, hr, nR, tR, &f1, &fn, &ft, &cw)$;
                {real} hy = right ? hl : hr;
                {real} w = width / dx;
                {real} normal = w * s * (fn + gd * (ho - hy) * (ho + hy));
                {real} tangent = w * s * ft;
                mass += w * s * f1;
                if (xa) {{ mx += normal; my += tangent; }} else {{ my += normal; mx += tangent; }}
                rate = fmax(rate, cw / dx);
                if (!open) {{
                    double gone = (double)width * (double)s * (double)f1;
                    if (gone > 0.0) out += gone; else back -= gone;
                }}
            }}
        }}
        rh[i] = -mass / dx;
        rx[i] = -(mx + {bed_x}) / dx;
        ry[i] = -(my + {bed_y}) / dx;{rate_store}
        if (out != 0.0) atomicAdd(&step_budget[{out_slot}], out);
        if (back != 0.0) atomicAdd(&step_budget[{out_slot + S_IN0 - S_OUT0}], back);
    }}{reduce}
}}
'''
    kb = (KernelBuilder(text, **launch).compose("grid", bundles["grid"])
          .compose("flux", export(make_flux(config["flux"], real))).compose("ghost", _ghost(config)))
    return kb.freeze()


def _dt_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    if config["time_step"] == "fixed":
        body = "clock[%d] = (double)$ctx.DT.get(0)$;" % C_DT
    else:
        body = f'''{real} rate = ({real})__uint_as_float(control[{K_RATE0}]);
    {real} cfl = ({real})$ctx.CFL.get(0)$;
    {real} top = ({real})$ctx.DT_MAX.get(0)$;
    if (top <= {c(0)}) top = cfl * ({real})$ctx.grid.DX0.get(0)$;
    {real} growth = fmax(({real})clock[{C_GROWTH}], {c(1)});
    clock[{C_DT}] = (double)(rate > {c(0)} ? fmin(top, cfl / (rate * growth)) : top);'''
    return KernelBuilder(f'''
extern "C" __global__ void tf_dt(double* clock, const unsigned int* control) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    {body}
}}
''', domain=1).compose("grid", bundles["grid"]).freeze()


def _infiltrates(config):
    return config.get("infiltration", "none") != "none"


def _rain_map(config):
    return bool(config.get("rain_map", False))


def _rain_text(config, real):
    """Rain rate of leaf i: ``rain_leaf[i]`` with ``rain_map``, else RAIN."""
    return "rain_leaf[i]" if _rain_map(config) else f"({real})$ctx.RAIN.get(0)$"


def _bank_helper(bundles, config):
    """``tf_bank``: the ``bank_friction`` divisors of a leaf, the raster law
    (``pyfastflow.flood.fusw._friction.make_bank``) over the tree faces:

        void tf_bank(real den, real hn, real dx, const real* z, int i,
                     real* denx, real* deny)

    ``area``: the gradients (z_E - z_W) / (d_W + d_E) and (z_S - z_N) /
    (d_N + d_S), z of a side the mean bed of its neighbours and d the
    distance between centres (no neighbour: z_i and dx). ``riser``: per side
    the sum over its faces of w width / dx, w = min(max(z_j - z_i, 0), hn),
    a domain edge (or a no-data neighbour) a wall w = hn unless the leaf is
    an outlet. A uniform tree gives the raster divisors.
    """
    real = _real(config)
    c = literal(real)
    mode = config["bank_friction"]
    signature = (f"__device__ void tf_bank({real} den, {real} hn, {real} dx, const {real}* z, int i, "
                 f"{real}* denx, {real}* deny) {{")
    if mode == "none":
        body = '''
    (void)hn; (void)dx; (void)z; (void)i;
    *denx = den; *deny = den;
}
'''
    elif mode == "area":
        body = f'''
    (void)hn;
    {real} zb[4], db[4];
    for (int sd = 0; sd < 4; ++sd) {{
        {real} sz = {c(0)}, sd2 = {c(0)};
        int count = 0;
        for (int t = 0; t < 2; ++t) {{
            int j = $ctx.grid.neighbour_raw(i, 2 * sd + t)$;
            if (j < 0{_skip(config, "j")}) continue;
            sz += z[j];
            sd2 += ({real})$ctx.grid.dx(j)$;
            ++count;
        }}
        if (count == 0) {{ zb[sd] = z[i]; db[sd] = dx; continue; }}
        {real} w = {c(1)} / ({real})count;
        zb[sd] = sz * w;
        db[sd] = {c(0.5)} * (dx + sd2 * w);
    }}
    {real} gx = (zb[2] - zb[1]) / (db[1] + db[2]);
    {real} gy = (zb[3] - zb[0]) / (db[0] + db[3]);
    den = {c(1)} + (den - {c(1)}) * sqrt({c(1)} + gx * gx + gy * gy);
    *denx = den; *deny = den;
}}
'''
    else:
        body = f'''
    {real} wet = fmax(hn, {c(0)});
    {real} wb[4];
    for (int sd = 0; sd < 4; ++sd) {{
        wb[sd] = {c(0)};
        int filled = 0;
        for (int t = 0; t < 2; ++t) {{
            int j = $ctx.grid.neighbour_raw(i, 2 * sd + t)$;
            if (j < 0 && (t == 0 || filled > 0)) continue;
            {real} width = dx;
            if (j >= 0) {{
                ++filled;
                width = fmin(dx, ({real})$ctx.grid.dx(j)$);
            }}
            {real} w;
            if (!(j < 0{_skip(config, "j")})) w = fmin(fmax(z[j] - z[i], {c(0)}), wet);
            else w = $ctx.grid.can_out(i)$ ? {c(0)} : wet;
            wb[sd] += w * (width / dx);
        }}
    }}
    *denx = {c(1)} + (den - {c(1)}) * ({c(1)} + (wb[0] + wb[3]) / dx);
    *deny = {c(1)} + (den - {c(1)}) * ({c(1)} + (wb[1] + wb[2]) / dx);
}}
'''
    return HelperBuilder(signature + body).compose("grid", bundles["grid"]).freeze()


def _apply_kernel(bundles, config, kind, gated):
    real, c = _real(config), literal(_real(config))
    src, dst = {"euler": (STATE, STATE), "first": (STATE, STAGE_STATE),
                "second": (STAGE_STATE, STATE)}[kind]
    sh, su, sv = src
    dh, du, dv = dst
    weight = "1.0" if kind == "euler" else "0.5"
    state = (f"{real}* h, {real}* u, {real}* v" if kind == "euler" else
             f"const {real}* {sh}, const {real}* {su}, const {real}* {sv}, {real}* {dh}, {real}* {du}, {real}* {dv}")
    average = "" if kind != "second" else f'''
    {real} ho = {dh}[i], uo = {du}[i], vo = {dv}[i];
    {real} mean = $ctx.heun(ho, uo, vo, he, ve, &hn, &un, &vn)$;
    if (!(mean >= he)) cut += (double)mean * (double)dx * (double)dx;'''
    sink = "" if kind == "first" or config["outlet_type"] != "sink" else f'''
    if ($ctx.grid.can_out(i)$) {{
        atomicAdd(&step_budget[{S_SINK}], (double)hn * (double)dx * (double)dx);
        hn = {c(0)}; un = {c(0)}; vn = {c(0)};
    }}'''
    list_args, index, launch = _leaf_index(config, True)
    infiltration_args, infiltration_text = _infiltration_text(config, kind, real, weight)
    rain_args = f", const {real}* rain_leaf" if _rain_map(config) else ""
    local_args, local_text = "", ""
    if _local(config):
        if kind == "second":
            local_args, local_text = f", const {real}* dt_leaf", "\n    dt = dt_leaf[i];"
        else:
            local_args = f", const {real}* rate_leaf, {real}* dt_leaf"
            local_text = f'''
    {{
        {real} cap = dt * ({real})$ctx.LOCAL_DT_RATIO.get(0)$;
        {real} r = rate_leaf[i];
        {real} dl = r > {c(0)} ? fmin(({real})$ctx.CFL.get(0)$ / r, cap) : cap;
        dt = fmax(dt, dl);
        dt_leaf[i] = dt;
    }}'''
    text = f'''
extern "C" __global__ void tf_apply({list_args}{state}, const {real}* rh, const {real}* rx, const {real}* ry,
        const {real}* z, const {real}* source{rain_args}, const double* clock, const unsigned int* control,
        double* step_budget{local_args}{infiltration_args}) {{
    {_gate(gated)}
    {index}
    if (i >= $ctx.grid.n_leaves()$) return;
    if (false{_skip(config, "i")}) {{ {dh}[i] = {c(0)}; {du}[i] = {c(0)}; {dv}[i] = {c(0)}; return; }}
    {real} dt = ({real})clock[{C_DT}];{local_text}
    {real} dx = ({real})$ctx.grid.dx(i)$;
    {real} area = dx * dx;
    {real} he = ({real})$ctx.HE_CA.get(0)$, ve = ({real})$ctx.VE_CA.get(0)$;
    {real} gd = {c(0.5)} * ({real})$ctx.GRAVITY.get(0)$;
    {real} hi = {sh}[i], ui = {su}[i], vi = {sv}[i];
    {real} hn = hi + dt * (rh[i] + {_rain_text(config, real)} + source[i] / (dx * dx));
    double vol_inf = 0.0;{infiltration_text}
    {real} qx = hi * ui + dt * rx[i];
    {real} qy = hi * vi + dt * ry[i];
    $ctx.momentum(hi, ui, vi, dt, gd, i, &qx, &qy)$;
    {real} den = $ctx.friction(hn, sqrt(ui * ui + vi * vi), dt, i)$;
    {real} denx, deny;
    $ctx.bank(den, hn, dx, z, i, &denx, &deny)$;
    qx /= denx;
    qy /= deny;
    {real} un, vn, hcut;
    double cut = 0.0;
    if ($ctx.velocity(&hn, qx, qy, he, ve, &un, &vn, &hcut)$)
        cut += {weight} * (double)hcut * (double)dx * (double)dx;{average}{sink}
    if (cut != 0.0) atomicAdd(&step_budget[{S_THRESHOLD}], cut);
    if (vol_inf != 0.0) atomicAdd(&step_budget[{S_INFILTRATION}], vol_inf);
    {dh}[i] = hn; {du}[i] = un; {dv}[i] = vn;
}}
'''
    kb = (KernelBuilder(text, **launch).compose("grid", bundles["grid"])
          .compose("momentum", export(make_momentum(real))).compose("bank", _bank_helper(bundles, config))
          .compose("friction", export(make_friction(config["friction"], real)))
          .compose("velocity", export(make_velocity(real))).compose("heun", export(make_heun(real))))
    if _infiltrates(config):
        kb = kb.compose("infiltration", export(_infiltration.make_infiltration(config["infiltration"], real)))
    return kb.freeze()


def _check_kernel(config, gated):
    real, c = _real(config), literal(_real(config))
    return KernelBuilder(f'''
extern "C" __global__ void tf_check(double* clock, unsigned int* control, double* step_budget) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    {_gate(gated)}
    {real} c0 = ({real})__uint_as_float(control[{K_RATE0}]);
    {real} c1 = ({real})__uint_as_float(control[{K_RATE1}]);
    {real} dt1 = ({real})clock[{C_DT}];
    {real} cfl = ({real})$ctx.CFL.get(0)$;
    {real} eps = ({real})$ctx.EPSILON.get(0)$;
    {real} dt2 = dt1;
    if (fabs(c1 * dt1) >= eps) dt2 = fmin(dt1, cfl / c1);
    {real} tol = ({real})$ctx.REDO_TOLERANCE.get(0)$;
    if (dt2 * ({c(1)} + tol) < dt1 && control[{K_RESTARTS}] < {int(config["max_restarts"])}u) {{
        clock[{C_DT}] = (double)dt2;
        control[{K_REDO}] = 1u;
        control[{K_RESTARTS}] += 1u;
        control[{K_RATE1}] = 0u;
        for (int b = 0; b < {N_STEP_BUDGET}; ++b) step_budget[b] = 0.0;
    }} else {{
        control[{K_REDO}] = 0u;
        clock[{C_GROWTH}] = c0 > {c(0)} && c1 > c0 ? (double)(c1 / c0) : 1.0;
    }}
}}
''', domain=1).freeze()


def _finalize_kernel(config):
    w0, w1 = ("1.0", "0.0") if _order(config) == 1 else ("0.5", "0.5")
    infiltration = (f"\n    budget[{B_INFILTRATION}] += step_budget[{S_INFILTRATION}];"
                    if _infiltrates(config) else "")
    return KernelBuilder(f'''
extern "C" __global__ void tf_finalize(double* clock, unsigned int* control, double* step_budget, double* budget) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    double dt = clock[{C_DT}];
    budget[{B_OUT}] += dt * ({w0} * step_budget[{S_OUT0}] + {w1} * step_budget[{S_OUT1}]) + step_budget[{S_SINK}];
    budget[{B_IN}] += dt * ({w0} * step_budget[{S_IN0}] + {w1} * step_budget[{S_IN1}]);
    budget[{B_THRESHOLD}] += step_budget[{S_THRESHOLD}];{infiltration}
    for (int b = 0; b < {N_STEP_BUDGET}; ++b) step_budget[b] = 0.0;
    clock[{C_TIME}] += dt;
    control[{K_STEP}] += 1u;
    control[{K_RATE0}] = 0u;
    control[{K_RATE1}] = 0u;
    control[{K_RESTARTS}] = 0u;
    control[{K_REDO}] = 0u;
}}
''', domain=1).freeze()


def _rh0(config):
    """Order 2 with ``blocks``: the first-stage rh kept in ``rh0``."""
    return _order(config) == 2 and block_geometry(config) is not None


def _block_change_kernel(bundles, config):
    """``tf_block_change``: per leaf block of ``blk_near[:blk_count[3]]``,
    the largest change of depth per step of its leaves,
    |rh + RAIN + source / dx^2| dt_i (0 on no-data leaves; dt_i
    ``dt_leaf`` or the step dt), into ``blk_rate``; run-time extent
    "blk_near". Order 2: rh is the mean 0.5 (rh0 + rh) of the two stages.

    ``block_change`` net: a block with ``blk_in_s`` set stores the signed
    r dt of each leaf in ``blk_rref`` and gives instead max |h - blk_href|
    (the caller divides by the age of ``blk_href``); any other block gives
    max |r dt - blk_rref| (``_blocks.py``).
    """
    real, c = _real(config), literal(_real(config))
    b, n_blocks = block_geometry(config)
    two = _order(config) == 2
    rate = f"{c(0.5)} * (rh0[i] + rh[i])" if two else "rh[i]"
    net = config.get("block_change", "rate") == "net"
    net_args = (f" const {real}* h, const {real}* blk_href, float* blk_rref, const unsigned char* blk_in_s,"
                if net else "")
    dt = "dt_leaf[i]" if _local(config) else f"({real})clock[{C_DT}]"
    rain = _rain_text(config, real)
    change = f"({rate} + {rain} + source[i] / (dx * dx)) * {dt}"
    if net:
        body = (f"float r = (float)({change});\n"
                f"        if (blk_in_s[k]) {{ v = fabsf((float)(h[i] - blk_href[i])); blk_rref[i] = r; }}\n"
                f"        else v = fabsf(r - blk_rref[i]);")
    else:
        body = f"v = (float)(fabs({rate} + {rain} + source[i] / (dx * dx)) * {dt});"
    text = f'''
extern "C" __global__ void tf_block_change(const int* blk_near, const unsigned int* blk_count,
        const {real}* rh,{f" const {real}* rh0," if two else ""} const {real}* source,{f" const {real}* rain_leaf," if _rain_map(config) else ""}{f" const {real}* dt_leaf," if _local(config) else ""}
        const double* clock,{net_args} float* blk_rate) {{
    __shared__ float m[{b}];
    if (blockIdx.x >= blk_count[3]) return;
    int k = blk_near[blockIdx.x];
    int i = k * {b} + (int)threadIdx.x;
    float v = 0.0f;
    if (i < $ctx.grid.n_leaves()$ && !(false{_skip(config, "i")})) {{
        {real} dx = ({real})$ctx.grid.dx(i)$;
        {body}
    }}
    m[threadIdx.x] = v;
    __syncthreads();
    for (int s = {b // 2}; s > 0; s >>= 1) {{
        if ((int)threadIdx.x < s) m[threadIdx.x] = fmaxf(m[threadIdx.x], m[threadIdx.x + s]);
        __syncthreads();
    }}
    if (threadIdx.x == 0) blk_rate[k] = m[0];
}}
'''
    return (KernelBuilder(text, domain=Extent("blk_near", per=b, bucket="quarter_octave", limit=n_blocks),
                          block=b).compose("grid", bundles["grid"]).freeze())


def _block_change_factory(be, bundles, config):
    if block_geometry(config) is None:
        raise ValueError("block change: needs blocks")
    return _block_change_kernel(bundles, config)


def _step_factory(be, bundles, config):
    if block_geometry(config) is not None:
        _block_check(config)
    rb = RoutineBuilder()
    if _order(config) == 1:
        rb.step("rhs", _rhs_kernel(bundles, config, STATE, K_RATE0, S_OUT0, False))
        rb.step("dt", _dt_kernel(bundles, config))
        rb.step("euler", _apply_kernel(bundles, config, "euler", False))
    else:
        rb.step("slopes", _slopes_kernel(bundles, config, STATE, False))
        rb.step("rhs", _rhs_kernel(bundles, config, STATE, K_RATE0, S_OUT0, False))
        rb.step("dt", _dt_kernel(bundles, config))
        rb.step("first", _apply_kernel(bundles, config, "first", False))
        rb.step("slopes_stage", _slopes_kernel(bundles, config, STAGE_STATE, False))
        rb.step("rhs_stage", _rhs_kernel(bundles, config, STAGE_STATE, K_RATE1, S_OUT1, False))
        # A fixed step is not cut, so there is nothing to check or redo.
        cuts = config["time_step"] == "cfl"
        if cuts:
            rb.step("check", _check_kernel(config, False))
        for r in range(int(config["max_restarts"]) if cuts else 0):
            rb.step(f"redo{r}_slopes", _slopes_kernel(bundles, config, STATE, True))
            rb.step(f"redo{r}_rhs", _rhs_kernel(bundles, config, STATE, None, S_OUT0, True))
            rb.step(f"redo{r}_first", _apply_kernel(bundles, config, "first", True))
            rb.step(f"redo{r}_slopes_stage", _slopes_kernel(bundles, config, STAGE_STATE, True))
            rb.step(f"redo{r}_rhs_stage", _rhs_kernel(bundles, config, STAGE_STATE, K_RATE1, S_OUT1, True))
            rb.step(f"redo{r}_check", _check_kernel(config, True))
        rb.step("second", _apply_kernel(bundles, config, "second", False))
    rb.step("finalize", _finalize_kernel(config))
    return rb.freeze()


def _build_program():
    b = ProgramBuilder("QuadtreeFusw")
    b.dim("ny").dim("nx")
    b.config("ny").config("nx")
    b.structure("tree", build_quadtree, options=TREE_OPTIONS, dims=lambda tree: tree.dims)
    b.config("precision", choices=tuple(PRECISIONS), default="f32")
    b.config("order", choices=(1, 2), default=2)
    b.config("limiter", choices=LIMITERS, default="minmod")
    b.config("flux", choices=FLUXES, default="hll")
    _friction.declare(b, SHAPE)
    _infiltration.declare(b, SHAPE)
    declare_slope(b)
    b.config("rain_map", choices=(False, True), default=False)
    b.config("max_restarts", default=2)
    b.config("time_step", choices=("cfl", "fixed"), default="cfl")
    b.config("outlet_type", choices=OUTLET_TYPES, default="normal_depth")
    b.config("time_stepping", choices=("global", "local"), default="global")
    b.config("blocks", choices=(False, True), default=False)
    b.config("block_leaves", default=256)
    b.config("bed_frame", choices=("absolute", "relative"), default="relative")
    b.config("block_change", choices=("rate", "net"), default="rate")
    b.param("local_dt_ratio", "auto", "f32", value=10.0)
    # Set during a run.
    for name, value in (("cfl", 0.5), ("dt", 1.0e-3), ("dt_max", 0.0), ("rain", 0.0)):
        b.param(name, "scalar", "f32", value=value)
    for name, value in (("gravity", 9.81), ("redo_tolerance", 0.0),
                        ("he_ca", 1.0e-12), ("ve_ca", 1.0e-12), ("epsilon", 1.0e-13),
                        ("stage", 0.0), ("inflow", 0.0), ("outlet_slope", 0.0), ("outlet_manning", 0.033),
                        ("rating_a", 0.0), ("rating_b", 1.5), ("rating_eta0", 0.0)):
        b.param(name, "auto", "f32", value=value)
    b.param("newton_iterations", "auto", "i32", value=100)
    second = lambda config: _order(config) == 2
    b.data("z", _dtype, SHAPE, role="input", shape_source=True)
    b.data("source", _dtype, SHAPE, role="input")
    b.data("rain_leaf", _dtype, SHAPE, role="input", when=_rain_map)
    for name in STATE:
        b.data(name, _dtype, SHAPE, role="state")
    for name in RATES:
        b.data(name, _dtype, SHAPE, role="internal")
    for name in STAGE_STATE + SLOPES:
        b.data(name, _dtype, lambda c: (c["ny"], c["nx"]) if second(c) else (0, 0), role="internal")
    b.data("clock", "f64", (3,), role="internal")
    b.data("control", "u32", (5,), role="internal")
    b.data("step_budget", "f64", (N_STEP_BUDGET,), role="internal")
    b.data("budget", "f64", (4,), role="output")
    local = _local
    blocks = lambda config: block_geometry(config) is not None
    n_blocks = lambda config: (block_geometry(config)[1],)
    for name in ("rate_leaf", "dt_leaf"):
        b.data(name, _dtype, SHAPE, role="internal", when=local)
    for name, dtype in (("blk_list", "i32"), ("blk_near", "i32"), ("blk_rate", "f32")):
        b.data(name, dtype, n_blocks, role="internal", when=blocks)
    b.data("blk_count", "u32", (4,), role="internal", when=blocks)
    b.data("rh0", _dtype, SHAPE, role="internal", when=_rh0)
    net = lambda config: blocks(config) and config["block_change"] == "net"
    b.data("blk_href", _dtype, SHAPE, role="internal", when=net)
    b.data("blk_rref", "f32", SHAPE, role="internal", when=net)
    b.data("blk_in_s", "u8", n_blocks, role="internal", when=net)
    b.bundle("grid", lambda be, *, tree, **_: tree.group,
             lambda be, pool, *, tree, **_: tree.parameters, dims=("nx", "ny"), config=("tree",))
    # What a tree update moves, in this order (u, v with the depth before h moves).
    b.transfer("tree", [("z", lambda f: f.bed), ("u", lambda f: transfer.Velocity(f.h)),
                        ("v", lambda f: transfer.Velocity(f.h)), ("h", lambda f: transfer.Depth(f.z)),
                        ("source", lambda f: f.source_map), ("rain_leaf", lambda f: f.rain_rule),
                        ("infiltrated", lambda f: transfer.Mean() if _infiltrates(f._config) else None)])
    b.add("_step", _step_factory, alias=ALIAS)
    b.add("_block_change", _block_change_factory, alias=ALIAS)
    return b.freeze(bases=(_QuadtreeFuswHost,))


class _QuadtreeFuswHost(RainBudget):
    """FullSWOF solver on a tree refined from its own solution.

    A Program (``ProgramBuilder.structure``): it builds its tree, ``tree``,
    from ``dem`` and the tree options and closes it with ``close()``;
    ``refine`` moves z, u, v, h, the sources, the rain map and the infiltrated
    depth (``ProgramBuilder.transfer``) and the soil rasters.
    ``h``, ``u``, ``v``, ``z`` are per-cell device views; the parameters are
    attributes (``accessor(name)`` where a view hides one), the rain rate
    ``rain_rate`` (m/s, ``set_rain``) and the program parameter ``rain``.

    Parameters
    ----------
    be : Backend
        ``cupy`` backend.
    dem : ndarray, shape (ny, nx)
        Finest-resolution bed elevation.
    dx : float
        Finest cell side.
    rain : float or ndarray
        Rain rate, in m/s; a finest raster with ``rain_map``.
    levels : int or ndarray
        Starting uniform level, or a ``(ny, nx)`` level map.
    max_level : int, optional
        Coarsest level of the tree; defaults to ``levels``.
    criterion : {"h", "q", "speed", "u", "v"} or sequence of them
        Quantity refined on, compared in absolute value, see
        :func:`pyfastflow.quadtree.condition_flags`. ``q`` is speed times depth.
    threshold : float or sequence
        A leaf is flagged for refinement at or above this value, on any quantity.
    coarsen_below : float or sequence, optional
        A leaf is flagged for coarsening below this value, on every quantity.
    refine_neighbours : bool, default=False
        Flag the face neighbours of a leaf at or above a threshold as well.
    capacity : int, optional
        Largest leaf count; defaults to half the finest raster.
    manning, cfl, dt_max, order, limiter, flux, friction, precision, max_restarts
        Solver settings, see :mod:`pyfastflow.flood.fusw`.
    time_step, dt
        ``"cfl"``: the ``dt`` line of the module docstring. ``"fixed"``: ``dt``, never cut,
        with no restarts.
    redo_tolerance : float
        Order 2, ``"cfl"``: relative excess of dt over the CFL dt of the
        intermediate state accepted without a redo (dt2 (1 + tol) < dt
        redoes); 1e-5 skips the redos of f32 rounding-level excesses.
    outlet_mask : ndarray, optional
        Outlet cells for the tree; defaults to the domain edges.
        :func:`pyfastflow.quadtree.footprint_outlets` gives the footprint's edges.
    bed_percentile : float, optional
        A leaf's bed is this percentile of its finest cells. ``None``: their mean.
    nodata_mask : ndarray, optional
        Non-zero marks a no-data cell, as does a NaN in ``dem``.
    outlet_type : str
        Law of the outlet faces, see :mod:`pyfastflow.flood.fusw._boundary`.
    outlet_slope, outlet_manning : float
        ``normal_depth``: energy slope (<= 0: the bed slope) and Manning n.
    time_stepping : {"global", "local"}
        ``"local"``: leaf i advances with dt_i = min(cfl / rate_i,
        ``local_dt_ratio`` dt), at least dt, rate_i its largest c / dx over
        its faces at the step start (both Heun stages use it). Same steady
        state; time and budgets are pseudo-time quantities.
    blocks : bool
        Leaf blocks of ``block_leaves`` consecutive (Morton) leaves: the
        rates are evaluated over the rate list R and the leaves updated over
        the update list S (``set_blocks``; :class:`BlockSchedule` chooses
        them for the steady state). The outlet budget counts the leaves of R
        only. Order 2: the slopes are evaluated over the slope list L (R and
        the blocks linked to it) and the leaves outside S keep the stage
        state equal to the state (``set_blocks``).
    block_change : {"rate", "net"}
        Activity test of :class:`BlockSchedule` (``"net"``: the net change
        over a window on the blocks of S, for order 2).
    bed_frame : {"relative", "absolute"}
        Order 2: ``"relative"`` (default) carries the reconstructed beds as
        offsets from the leaf bed, so f32 does not round them to the float
        spacing of z; ``"absolute"`` as beds (see
        :mod:`pyfastflow.flood.fusw._kernels`).
    bank_friction : {"none", "area", "riser"}
        Friction of steep banks, see :func:`pyfastflow.flood.fusw._friction.make_bank`;
        on the tree a side's bed is the mean of its neighbours, a riser is
        weighted by its face width, a domain edge is a wall unless the leaf is
        an outlet.
    slope_x, slope_y : float
        Driving slope: body force g h slope on the x / y discharge.
    rain_map : bool
        ``rain`` (and ``set_rain``) may be a finest raster of rates (m/s);
        a leaf rains the nan-mean of its cells. ``rain_rate`` is then None
        and ``rain_total()`` the rain entering the domain (m3/s).
    infiltration : {"none", "green_ampt"}
        Infiltration law, see :mod:`pyfastflow.flood.fusw._infiltration`.
        The cumulative depth ``infiltrated`` moves with the tree as a mean
        (volume kept); ``infiltrated_volume()`` is in the balance.
    soil : dict, optional
        Green-Ampt ``ks``, ``kc``, ``dtheta``, ``psi``, ``zcrust``, ``imax``
        (default 0): a scalar, or a finest raster that makes the parameter
        per leaf (nan-mean of its cells, resampled on every refinement);
        ``set_soil`` changes them.
    ie_ca : float
        Infiltration floor of the cumulative depth.
    """

    rain_param = "rain"

    def __init__(self, be, dem, dx, rain, *, levels=5, max_level=None, criterion="h", threshold=0.05,
                 coarsen_below=None, refine_neighbours=False, capacity=None, manning=0.033, cfl=0.4, dt=1.0e-3, dt_max=0.0, time_step="cfl", order=2,
                 redo_tolerance=0.0, limiter="minmod", flux="hll", friction="manning", precision="f32", max_restarts=2,
                 outlet_mask=None, outlet_type="normal_depth", outlet_slope=0.01, outlet_manning=0.033,
                 nodata_mask=None, bed_percentile=None, time_stepping="global", local_dt_ratio=10.0,
                 blocks=False, block_leaves=256, bed_frame="relative", block_change="rate",
                 bank_friction="none", slope_x=0.0, slope_y=0.0, rain_map=False, infiltration="none",
                 soil=None, ie_ca=1.0e-8):
        check_conditions(criterion, threshold, coarsen_below)
        dem, nodata = footprint(np.asarray(dem, dtype=np.float64 if precision == "f64" else np.float32), nodata_mask)
        soil = {} if soil is None else dict(soil)
        unknown = set(soil) - set(SOIL)
        if unknown:
            raise ValueError(f"soil: unknown names {sorted(unknown)}, expected some of {SOIL}")
        if soil and infiltration == "none":
            raise ValueError("soil needs an infiltration law")
        # A raster makes its parameter a per-leaf field: a placeholder of the leaf layout here.
        leaves = dem.size // 2 if capacity is None else int(capacity)
        maps = {name: np.zeros((1, leaves), np.float32) for name, value in soil.items() if np.ndim(value) > 0}
        super().__init__(
            be, **tree_options(dem, levels, dx, max_level, capacity, outlet_mask, nodata),
            order=order, limiter=limiter, flux=flux, friction=friction,
            precision=precision, max_restarts=max_restarts, time_step=time_step, gravity=9.81,
            redo_tolerance=float(redo_tolerance),
            friction_coefficient=manning, outlet_type=outlet_type,
            outlet_slope=outlet_slope, outlet_manning=outlet_manning, time_stepping=time_stepping,
            local_dt_ratio=float(local_dt_ratio), blocks=bool(blocks), block_leaves=int(block_leaves),
            bed_frame=bed_frame, block_change=block_change, bank_friction=bank_friction,
            slope_x=float(slope_x), slope_y=float(slope_y), rain_map=bool(rain_map),
            infiltration=infiltration, **maps)
        self.criterion, self.threshold = criterion, threshold
        self.refine_neighbours = bool(refine_neighbours)
        self.coarsen_below, self.dx = coarsen_below, float(dx)
        self.real = cp.float64 if precision == "f64" else cp.float32
        self.soil_maps = {}
        if _infiltrates(self._config):
            self.accessor("ie_ca").set(float(ie_ca))
            self.set_soil(**soil)
        self.rain_rule = None
        self._put_rain(rain)
        self.set_time_step(dt, cfl, dt_max)
        self.bed = transfer.bed_raster(dem, nodata is not None, bed_percentile)
        tree = self.tree
        z = cp.zeros(tree.capacity, self.real)
        z[: tree.n] = self.bed.sample(tree, tree.level, tree.x, tree.y, self.real)
        self._handle("z").array[...] = z.reshape(self._handle("z").array.shape)
        for name in STATE + STAGE_STATE + SLOPES + RATES + ("clock", "control", "step_budget", "budget", "source"):
            self._handle(name).array.fill(0)
        self._fill_infiltrated()
        self._links = None
        self._fill_local()
        self._dry = 1.0e-12
        self.stop_reason = None
        self.left_unsplit = 0
        self._rain_reset()
        if block_geometry(self._config) is not None:
            self.set_blocks()

    def _fill_infiltrated(self):
        if _infiltrates(self._config):
            for name in ("infiltrated", "infiltrated_stage"):
                self._handle(name).array.fill(0)

    def _put_rain(self, rain):
        """Rain from now on, no budget: a rate (m/s) or, with ``rain_map``,
        a finest raster of rates whose nan-mean over a leaf is its rate."""
        if np.ndim(rain) == 0:
            self.rain_rate = float(rain)
            self.rain.set(self.rain_rate)
            if _rain_map(self._config):
                self.rain_rule = transfer.Mean()
                self._field("rain_leaf")[...] = self.rain_rate
            return
        if not _rain_map(self._config):
            raise ValueError("a rain raster needs rain_map=True")
        tree = self.tree
        self.rain_rate = None
        self.rain_rule = transfer.FromRaster(np.asarray(rain, np.float32), "nanmean")
        field = self._field("rain_leaf")
        field[...] = 0
        field[: tree.n] = self.rain_rule.sample(tree, tree.level, tree.x, tree.y, self.real)

    def set_rain(self, rain):
        """Set the rain from now on (``_put_rain``); the rain volume counts
        the old rain until now."""
        self._rain_tree_changed()
        self._put_rain(rain)
        self._rain_flux = self.rain_total()

    def rain_total(self):
        """Rain entering the domain now, in m3/s."""
        if not _rain_map(self._config):
            return super().rain_total()
        active = self.tree.active
        rate = self._field("rain_leaf")[: self.tree.n][active].astype(cp.float64)
        return float((rate * self.area()[active]).sum())

    def set_soil(self, **values):
        """Set Green-Ampt soil parameters (``soil`` names): a scalar, or a
        finest raster (m, m/s) for a parameter made from a raster, whose
        nan-mean over a leaf is its value, resampled on every refinement."""
        tree = self.tree
        for name, value in values.items():
            if name not in SOIL:
                raise ValueError(f"set_soil: unknown name {name!r}, expected one of {SOIL}")
            param = self.accessor(name)
            if np.ndim(value) == 0:
                if name in self.soil_maps:
                    raise ValueError(f"set_soil: {name!r} is per leaf, give a raster")
                param.set(float(value))
                continue
            if name not in self.soil_maps and self._param_modes[name] != "field":
                raise ValueError(f"set_soil: {name!r} is a scalar; a raster needs soil={{{name!r}: raster}} at construction")
            rule = transfer.FromRaster(np.asarray(value, np.float32), "nanmean")
            self.soil_maps[name] = rule
            field = param.array.reshape(-1)
            field[...] = 0
            field[: tree.n] = rule.sample(tree, tree.level, tree.x, tree.y, field.dtype)

    def _fill_local(self):
        if _local(self._config):
            for name in ("rate_leaf", "dt_leaf"):
                self._handle(name).array.fill(0)

    @property
    def n_blocks(self):
        """Leaf blocks of the current tree (``blocks``)."""
        geo = block_geometry(self._config)
        if geo is None:
            raise ValueError("n_blocks needs blocks")
        return -(-self.tree.n // geo[0])

    def block_links(self):
        """(source, target) block pairs of the current tree: a leaf of the
        first block has a face with a leaf of the second (both directions,
        a block with itself included)."""
        if self._links is None:
            b = block_geometry(self._config)[0]
            tree, n = self.tree, self.tree.n
            nb = self.n_blocks
            ptr = tree._array("PTR")[: n + 1]
            adj = tree._array("ADJ")[: tree.n_links]
            rows = cp.repeat(cp.arange(n, dtype=cp.int64), (ptr[1:] - ptr[:-1]).astype(cp.int64))
            keep = adj >= 0
            pair = cp.unique((rows[keep] // b) * nb + adj[keep].astype(cp.int64) // b)
            self._links = ((pair // nb).astype(cp.int32), (pair % nb).astype(cp.int32))
        return self._links

    def dilate_blocks(self, mask):
        """Bool per block: ``mask`` or linked to a block of ``mask``."""
        src, dst = self.block_links()
        out = mask.copy()
        out[dst[mask[src]]] = True
        return out

    def set_blocks(self, update=None, rate=None):
        """Block lists of the step (``blocks``): ``update`` a bool per block
        (``n_blocks``) or block ids, the update list S; the rate list R is S,
        the blocks linked to it and ``rate`` (ids or bool); order 2, the
        slope list L is R and the blocks linked to it, and the leaves
        outside S get hs, us, vs = h, u, v. None: every block. Returns the
        number of blocks in S."""
        sw = self
        nb = self.n_blocks
        two = _order(sw._config) == 2
        lists = sw._handle("blk_list").array
        count = sw._handle("blk_count").array
        if update is None:
            lists[:nb] = cp.arange(nb, dtype=cp.int32)
            count[:3] = cp.asarray((nb, nb, nb), dtype=cp.uint32)
            sw.set_extent("blocks", nb)
            if two:
                sw.set_extent("blk_slopes", nb)
            return nb
        update = cp.asarray(update)
        if update.dtype == cp.bool_:
            if update.size != nb:
                raise ValueError(f"set_blocks: a mask needs {nb} blocks, got {update.size}")
            s = update.reshape(-1).copy()
        else:
            s = cp.zeros(nb, dtype=cp.bool_)
            s[update.astype(cp.int64)] = True
        r = self.dilate_blocks(s)
        if rate is not None:
            rate = cp.asarray(rate)
            if rate.dtype == cp.bool_:
                r |= rate.reshape(-1)
            else:
                r[rate.astype(cp.int64)] = True
        ids_s = cp.flatnonzero(s).astype(cp.int32)
        ids_x = cp.flatnonzero(r & ~s).astype(cp.int32)
        ns, nr = ids_s.size, ids_s.size + ids_x.size
        lists[:ns] = ids_s
        lists[ns:nr] = ids_x
        nl = nr
        if two:
            ids_l = cp.flatnonzero(self.dilate_blocks(r) & ~r).astype(cp.int32)
            nl = nr + ids_l.size
            lists[nr:nl] = ids_l
            b, n = block_geometry(sw._config)[0], self.tree.n
            frozen = cp.repeat(~s, b)[:n]
            for src, dst in zip(STATE, STAGE_STATE):
                a, d = self._field(src)[:n], self._field(dst)[:n]
                d[frozen] = a[frozen]
        count[:3] = cp.asarray((nr, ns, nl), dtype=cp.uint32)
        sw.set_extent("blocks", nr)
        if two:
            sw.set_extent("blk_slopes", nl)
        return int(ns)

    def set_time_step(self, dt=None, cfl=None, dt_max=None):
        """Change the time step's values, within the ``time_step`` the flood was made with."""
        for name, value in (("dt", dt), ("cfl", cfl), ("dt_max", dt_max)):
            if value is not None:
                self.accessor(name).set(float(value))

    def reset(self):
        """Back to dry at time zero on the current tree; the balance restarts."""
        for name in STATE + STAGE_STATE + SLOPES + RATES + ("clock", "control", "step_budget", "budget"):
            self._handle(name).array.fill(0)
        self._fill_local()
        self._fill_infiltrated()
        self.stop_reason = None
        self.left_unsplit = 0
        self._rain_reset()

    def _field(self, name):
        return self._handle(name).array.reshape(-1)

    @property
    def h(self):
        """Water depth per leaf, as a device array of ``capacity`` entries."""
        return self._field("h")

    @property
    def u(self):
        """Velocity along x per leaf."""
        return self._field("u")

    @property
    def v(self):
        """Velocity along y, towards growing rows, per leaf."""
        return self._field("v")

    @property
    def z(self):
        """Bed elevation per leaf."""
        return self._field("z")

    @property
    def time(self):
        """Simulated time, in s."""
        return float(self._field("clock")[C_TIME])

    @property
    def dt(self):
        """Last time step, in s."""
        return float(self._field("clock")[C_DT])

    @property
    def steps(self):
        """Time steps run."""
        return int(self._field("control")[K_STEP])

    def to_raster(self, field):
        """Return a per-leaf field as a host array on the finest raster."""
        return self.tree.to_raster(field)

    def run(self, n=1):
        """Advance ``n`` time steps."""
        self._step(int(n))

    def area(self):
        """Leaf areas, ``n`` entries."""
        return (self.dx * self.dx) * 4.0 ** self.tree.level.astype(cp.float64)

    def volume(self):
        """Water volume on the domain, in m3."""
        return float((self.h[: self.tree.n].astype(cp.float64) * self.area()).sum())

    def outflow(self):
        """Volume gone out through the outlet faces, in m3."""
        return float(self._field("budget")[B_OUT])

    def inflow(self):
        """Volume come in through the outlet faces, in m3."""
        return float(self._field("budget")[B_IN])

    def cut(self):
        """Volume removed by the dry cut, in m3 (negative: a negative depth was filled)."""
        return float(self._field("budget")[B_THRESHOLD])

    def quantity(self, name):
        """Return the absolute value of a refinement quantity per current leaf."""
        n = self.tree.n
        if name == "h":
            return cp.abs(self.h[:n])
        if name == "u":
            return cp.abs(self.u[:n])
        if name == "v":
            return cp.abs(self.v[:n])
        speed = cp.sqrt(self.u[:n] ** 2 + self.v[:n] ** 2)
        return speed * cp.abs(self.h[:n]) if name == "q" else speed

    def indicator(self):
        """Return the first refinement quantity per current leaf."""
        return self.quantity(condition_names(self.criterion)[0])

    def flags(self):
        """Return the per-leaf update flags for the current state."""
        return self._held(condition_flags(self.tree, self.quantity, self.criterion, self.threshold,
                                          self.coarsen_below, self.refine_neighbours))

    def refine(self, flags=None):
        """Update the tree from ``flags`` (default: the criterion); return the leaf count.

        Splits go by how far a leaf is over its conditions until the leaf capacity
        is full; ``left_unsplit`` counts those left out. When the links do not
        fit, the tree stays as it is and ``stop_reason`` tells why.
        """
        flags = self._fit(self.flags() if flags is None else flags)
        tree, h = self.tree, self.h
        try:
            soil = [(self.accessor(name).array.reshape(-1), rule) for name, rule in self.soil_maps.items()]
            tree.adapt(flags, self.transfer_fields("tree") + soil)
        except ValueError as error:
            if "exceed" not in str(error):
                raise
            self.stop_reason = str(error)
            return tree.n
        self._rain_tree_changed()
        self._links = None
        if block_geometry(self._config) is not None:
            self.set_blocks()
        dry = h[: tree.n] <= self._dry
        self.u[: tree.n][dry] = 0
        self.v[: tree.n][dry] = 0
        return tree.n

    def infiltrated_volume(self):
        """Volume infiltrated, in m3."""
        return float(self._field("budget")[B_INFILTRATION])

    def mass_error(self):
        """Return ``volume - rain - source - inflow + outflow + cut + infiltrated``, in m3; zero for a closed balance."""
        return (self.volume() - self.rain_volume() - self.source_volume() - self.inflow() + self.outflow()
                + self.cut() + self.infiltrated_volume())


QuadtreeFusw = _build_program()
QuadtreeFusw.__doc__ = _QuadtreeFuswHost.__doc__
