"""FullSWOF finite-volume shallow-water solver on a Voronoi grid (CuPy only).

The scheme of ``pyfastflow.flood.fusw`` with its Riemann fluxes, limiters and
friction laws: order 1, or MUSCL with Heun; hydrostatic reconstruction; a CFL
time step with the wave-speed growth and restarts. State h, u, v per cell.

Each link is one face, with the flux solved in the frame of its normal. Both
cells of a link evaluate it at one call site, lower index as left, so they get
the same bits.

  - ``slopes``: the least-squares gradients of h, h + z, u and v per cell. A
    cell with a domain edge or a no-data neighbour has none: it stays at order 1;
  - ``rhs``: a value at a face is ``q_i + limiter(2 grad(q_i).d - dq, dq) / 2``,
    with d and dq the vector and the difference to the neighbour. On a uniform
    raster this is the raster formula. The change of h is at most h, which the
    opposite faces of a raster cell impose by themselves, so a dry cell reconstructs
    no water. Velocity gets the raster's depth-weighted form, normal and tangential
    to the face. Fluxes, pressure and bed terms sum
    over the faces; pressure counts from the cell's own depth, so
    gd (h_face^2 - h^2) n, and the bed term is gd (h_face + h) (z_face - z) n:
    over any polygon the two cancel at rest;
  - ``dt``: min(dt_max, cfl / (growth max(c / scale))), ``scale = 4 area /
    perimeter``, over every face;
  - ``euler`` or ``first`` + ``second``: the update, with semi-implicit friction.

A cell's domain-edge faces act as one face: its width and normal are the sum of
their width times normal, exact for a uniform flux through a corner. On an outlet
cell it carries the ``outlet_type`` ghost state of
:mod:`pyfastflow.flood.fusw._boundary` (a sink absorbs the cell's water and its
faces act as walls), a wall otherwise. Rain is uniform.

No-data cells hold no water and take no rain; a neighbour that is no-data counts
as a domain edge on that face.

``outlet_type="neumann"`` copies the cell depth above a ghost bed extrapolated
from the terrain: where the bed rises towards the edge this raises the ghost
water surface and feeds water into the domain. Prefer ``normal_depth`` or
``sink`` on a real DEM.

The grid changes by :meth:`VoronoiFusw.regrid`, or :meth:`~VoronoiFusw.refine`
from the solution: see :meth:`pyfastflow.voronoi.Voronoi.regrid_water` for the depth. The
discharge vector moves as a mean over each new cell's pixels.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from pyfastflow.core import KernelBuilder, RoutineBuilder
from pyfastflow.core.context.program import Dim, ProgramBuilder
from pyfastflow.core.model.bridge import export
from pyfastflow.flood.fusw._boundary import make_ghost
from pyfastflow.flood.fusw._common import BOUNDARY_CODES, OUTLET_TYPES, PRECISIONS, literal, warp_reduce
from pyfastflow.flood.fusw._friction import FRICTIONS, make_friction
from pyfastflow.flood.fusw._limiters import LIMITERS, make_limiter
from pyfastflow.flood.fusw._riemann import FLUXES, make_flux
from pyfastflow.flood.quadtree.fusw import (
    B_IN, B_OUT, B_THRESHOLD, N_STEP_BUDGET, S_IN0, C_DT, C_TIME, K_RATE0, K_RATE1, K_STEP, RATES, S_OUT0, S_OUT1, S_SINK, S_THRESHOLD,
    ALIAS, SLOPES, STAGE_STATE, STATE, _check_kernel, _dt_kernel, _dtype, _extent, _finalize_kernel, _gate, _order,
    _real, _skip,
)
from pyfastflow.quadtree import check_conditions, condition_flags, condition_names, footprint, transfer
from pyfastflow.voronoi import FilledRaster

from pyfastflow.flood.quadtree._shared import tree_options

from ._shared import VORONOI_OPTIONS, VoronoiBudget, build_voronoi

SHAPE = (Dim("ny"), Dim("nx"))


def _slopes_kernel(bundles, config, src, gated):
    real, c = _real(config), literal(_real(config))
    h, u, v = src
    out = ", ".join(f"{real}* {name}" for name in SLOPES)
    closed = "" if not config["tree"]._has_nodata else "if ($ctx.grid.nodata(j)$) edge = true;"
    pairs = (("sx_h", "sy_h", f"{h}[j] - {h}[i]"), ("sx_z", "sy_z", f"{h}[j] + z[j] - {h}[i] - z[i]"),
             ("sx_n", "sy_n", f"{u}[j] - {u}[i]"), ("sx_t", "sy_t", f"{v}[j] - {v}[i]"))
    declare = " ".join(f"{real} bx{k} = {c(0)}, by{k} = {c(0)};" for k in range(4))
    gather = "\n        ".join(
        f"{{ {real} d = ({diff}) / length; bx{k} += nx * d; by{k} += ny * d; }}" for k, (_, _, diff) in enumerate(pairs))
    store = "\n    ".join(
        f"{sx}[i] = usable ? (myy * bx{k} - mxy * by{k}) / det : {c(0)}; "
        f"{sy}[i] = usable ? (mxx * by{k} - mxy * bx{k}) / det : {c(0)};" for k, (sx, sy, _) in enumerate(pairs))
    text = f'''
extern "C" __global__ void vf_slopes(const {real}* {h}, const {real}* {u}, const {real}* {v},
        const {real}* z, {out}, const unsigned int* control) {{
    {_gate(gated)}
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()${_skip(config, "i")}) return;
    {real} mxx = {c(0)}, mxy = {c(0)}, myy = {c(0)};
    {declare}
    bool edge = $ctx.grid.border(i)$ > 0.0f;
    int end = $ctx.grid.nbr_end(i)$;
    for (int p = $ctx.grid.nbr_begin(i)$; p < end; ++p) {{
        int j = $ctx.grid.nbr_at(p)$;
        {closed}
        {real} nx = ({real})$ctx.grid.nbr_nx(p)$, ny = ({real})$ctx.grid.nbr_ny(p)$;
        {real} length = ({real})$ctx.grid.nbr_dist(p)$;
        mxx += nx * nx; mxy += nx * ny; myy += ny * ny;
        {gather}
    }}
    {real} det = mxx * myy - mxy * mxy;
    bool usable = !edge && det > {c(1e-3)};
    {store}
}}
'''
    return KernelBuilder(text, domain=_extent(config)).compose("grid", bundles["grid"]).freeze()


def _recon_text(config):
    """Device text: the state of cell i at the face towards j, in the frame (n, t = (-ny, nx))."""
    real, c = _real(config), literal(_real(config))
    if _order(config) == 1:
        return f'''
__device__ void vf_recon(const {real}* h, const {real}* u, const {real}* v, const {real}* z,
                         int i, int j, {real} nx, {real} ny, {real} length,
                         {real}* hs, {real}* un, {real}* ut, {real}* zs) {{
    *hs = h[i]; *zs = z[i];
    *un = u[i] * nx + v[i] * ny;
    *ut = v[i] * nx - u[i] * ny;
}}
'''
    args = "".join(f", const {real}* {name}" for name in SLOPES)
    return f'''
__device__ void vf_recon(const {real}* h, const {real}* u, const {real}* v, const {real}* z{args},
                         int i, int j, {real} nx, {real} ny, {real} length,
                         {real}* hs, {real}* un, {real}* ut, {real}* zs) {{
    {real} h1 = h[i], h2 = h[j], e1 = h1 + z[i], e2 = h2 + z[j];
    {real} n1 = u[i] * nx + v[i] * ny, t1 = v[i] * nx - u[i] * ny;
    {real} n2 = u[j] * nx + v[j] * ny, t2 = v[j] * nx - u[j] * ny;
    {real} two = {c(2)} * length;
    {real} du = sx_n[i] * nx + sy_n[i] * ny, dv = sx_t[i] * nx + sy_t[i] * ny;
    {real} dh = $ctx.limiter(two * (sx_h[i] * nx + sy_h[i] * ny) - (h2 - h1), h2 - h1)$;
    dh = fmin(fmax(dh, {c(-2)} * h1), {c(2)} * h1);
    {real} de = $ctx.limiter(two * (sx_z[i] * nx + sy_z[i] * ny) - (e2 - e1), e2 - e1)$;
    {real} dn = $ctx.limiter(two * (du * nx + dv * ny) - (n2 - n1), n2 - n1)$;
    {real} dt = $ctx.limiter(two * (dv * nx - du * ny) - (t2 - t1), t2 - t1)$;
    *hs = h1 + {c(0.5)} * dh;
    *zs = z[i] + {c(0.5)} * (de - dh);
    {real} weight = h1 > {c(0)} ? (h1 - {c(0.5)} * dh) / h1 : {c(1)};
    *un = n1 + {c(0.5)} * weight * dn;
    *ut = t1 + {c(0.5)} * weight * dt;
}}
'''


def _rhs_kernel(bundles, config, src, rate_slot, out_slot, gated):
    real, c = _real(config), literal(_real(config))
    h, u, v = src
    second = _order(config) == 2
    slopes_args = "".join(f", const {real}* {name}" for name in SLOPES) if second else ""
    slopes_pass = "".join(f", {name}" for name in SLOPES) if second else ""
    code = BOUNDARY_CODES[config["outlet_type"]]
    bed = f" + gd * (ho + h1) * (zo - z1)" if second else ""
    reduce = (f'''
    rate = fusw_warp_max(rate);
    if ((threadIdx.x & 31) == 0 && rate > {c(0)})
        atomicMax(&control[{rate_slot}], __float_as_uint((float)rate));'''
              if rate_slot is not None else "")
    nodata_face = "" if not config["tree"]._has_nodata else f'''
            if ($ctx.grid.nodata(j)$) {{
                vf_edge({h}, {u}, {v}, z, i, nx0, ny0, width, gd, &mass, &mx, &my, &rate, &out);
                continue;
            }}'''
    text = warp_reduce(real) + _recon_text(config) + f'''
__device__ void vf_edge(const {real}* h, const {real}* u, const {real}* v, const {real}* z, int i,
                        {real} nx, {real} ny, {real} width, {real} gd, {real}* mass, {real}* mx, {real}* my,
                        {real}* rate, double* out) {{
    {real} h1 = h[i], z1 = z[i], scale = ({real})$ctx.grid.scale(i)$;
    {real} n1 = u[i] * nx + v[i] * ny, t1 = v[i] * nx - u[i] * ny;
    {real} zopp = z1, nearest = {c(0)};
    int end = $ctx.grid.nbr_end(i)$;
    for (int p = $ctx.grid.nbr_begin(i)$; p < end; ++p) {{
        int j = $ctx.grid.nbr_at(p)$;
        if ({"$ctx.grid.nodata(j)$" if config["tree"]._has_nodata else "false"}) continue;
        {real} toward = -(({real})$ctx.grid.nbr_nx(p)$ * nx + ({real})$ctx.grid.nbr_ny(p)$ * ny);
        if (toward > nearest) {{
            nearest = toward;
            zopp = z1 - (z1 - z[j]) * scale / ({real})$ctx.grid.nbr_dist(p)$;
        }}
    }}
    {real} hb, nb, tb, zb;
    int edge = $ctx.grid.can_out(i)$ ? {code} : 0;
    $ctx.ghost(edge, i, 1, h1, n1, t1, z1, zopp, scale, {c(1)}, 1, &hb, &nb, &tb, &zb)$;
    {real} dz = zb - z1;
    {real} hl = fmax(h1 - fmax(dz, {c(0)}), {c(0)});
    {real} hr = fmax(hb - fmax(-dz, {c(0)}), {c(0)});
    {real} f1, fn, ft, cw;
    $ctx.flux(hl, n1, t1, hr, nb, tb, &f1, &fn, &ft, &cw)$;
    {real} normal = fn - gd * hl * hl;
    *mass += width * f1;
    *mx += width * (normal * nx - ft * ny);
    *my += width * (normal * ny + ft * nx);
    *rate = fmax(*rate, cw / scale);
    *out += (double)width * (double)f1;
}}

extern "C" __global__ void vf_rhs(const {real}* {h}, const {real}* {u}, const {real}* {v}, const {real}* z{slopes_args},
        {real}* rh, {real}* rx, {real}* ry, unsigned int* control, double* step_budget) {{
    {_gate(gated)}
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    {real} rate = {c(0)};
    if (i < $ctx.grid.n_leaves()$ && !(false{_skip(config, "i")})) {{
        {real} gd = {c(0.5)} * ({real})$ctx.GRAVITY.get(0)$;
        {real} scale = ({real})$ctx.grid.scale(i)$;
        {real} h1 = {h}[i], z1 = z[i];
        {real} mass = {c(0)}, mx = {c(0)}, my = {c(0)};
        double ax = 0.0, ay = 0.0, out = 0.0;
        int end = $ctx.grid.nbr_end(i)$;
        for (int p = $ctx.grid.nbr_begin(i)$; p < end; ++p) {{
            int j = $ctx.grid.nbr_at(p)$;
            {real} width = ({real})$ctx.grid.nbr_width(p)$;
            {real} nx0 = ({real})$ctx.grid.nbr_nx(p)$, ny0 = ({real})$ctx.grid.nbr_ny(p)$;
            ax += (double)width * (double)nx0;
            ay += (double)width * (double)ny0;{nodata_face}
            bool first = i < j;
            {real} s = first ? {c(1)} : {c(-1)};
            int a = first ? i : j, b = first ? j : i;
            {real} nx = s * nx0, ny = s * ny0;
            {real} length = ({real})$ctx.grid.nbr_dist(p)$;
            {real} hL, nL, tL, zL, hR, nR, tR, zR;
            vf_recon({h}, {u}, {v}, z{slopes_pass}, a, b, nx, ny, length, &hL, &nL, &tL, &zL);
            vf_recon({h}, {u}, {v}, z{slopes_pass}, b, a, -nx, -ny, length, &hR, &nR, &tR, &zR);
            nR = -nR;
            tR = -tR;
            {real} dz = zR - zL;
            {real} hl = fmax(hL - fmax(dz, {c(0)}), {c(0)});
            {real} hr = fmax(hR - fmax(-dz, {c(0)}), {c(0)});
            {real} f1, fn, ft, cw;
            $ctx.flux(hl, nL, tL, hr, nR, tR, &f1, &fn, &ft, &cw)$;
            {real} ho = first ? hL : hR, zo = first ? zL : zR, hy = first ? hl : hr;
            {real} normal = fn - gd * hy * hy + gd * (ho - h1) * (ho + h1){bed};
            mass += width * s * f1;
            mx += width * s * (normal * nx - ft * ny);
            my += width * s * (normal * ny + ft * nx);
            rate = fmax(rate, cw / scale);
        }}
        if ($ctx.grid.border(i)$ > 0.0f) {{
            {real} bx = ({real})(-ax), by = ({real})(-ay);
            {real} width = sqrt(bx * bx + by * by);
            if (width > {c(1e-4)} * scale)
                vf_edge({h}, {u}, {v}, z, i, bx / width, by / width, width, gd, &mass, &mx, &my, &rate, &out);
        }}
        {real} area = ({real})$ctx.grid.area(i)$;
        rh[i] = -mass / area;
        rx[i] = -mx / area;
        ry[i] = -my / area;
        // One border face per cell: its sign says out or in.
        if (out > 0.0) atomicAdd(&step_budget[{out_slot}], out);
        else if (out < 0.0) atomicAdd(&step_budget[{out_slot + S_IN0 - S_OUT0}], -out);
    }}{reduce}
}}
'''
    kb = (KernelBuilder(text, domain=_extent(config)).compose("grid", bundles["grid"])
          .compose("flux", export(make_flux(config["flux"], real)))
          .compose("ghost", export(make_ghost(real, "discharge"))))
    if second:
        kb.compose("limiter", export(make_limiter(config["limiter"], real)))
    return kb.freeze()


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
    {real} mean = {c(0.5)} * (ho + hn);
    if (mean >= he) {{
        {real} qa = {c(0.5)} * (ho * uo + hn * un);
        {real} qb = {c(0.5)} * (ho * vo + hn * vn);
        un = qa / mean; vn = qb / mean; hn = mean;
        if (fabs(un) <= ve) un = {c(0)};
        if (fabs(vn) <= ve) vn = {c(0)};
    }} else {{
        cut += (double)mean * (double)area;
        hn = {c(0)}; un = {c(0)}; vn = {c(0)};
    }}'''
    sink = "" if kind == "first" or config["outlet_type"] != "sink" else f'''
    if ($ctx.grid.can_out(i)$) {{
        atomicAdd(&step_budget[{S_SINK}], (double)hn * (double)area);
        hn = {c(0)}; un = {c(0)}; vn = {c(0)};
    }}'''
    text = f'''
extern "C" __global__ void vf_apply({state}, const {real}* rh, const {real}* rx, const {real}* ry,
        const {real}* source, const double* clock, const unsigned int* control, double* step_budget) {{
    {_gate(gated)}
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()$) return;
    if (false{_skip(config, "i")}) {{ {dh}[i] = {c(0)}; {du}[i] = {c(0)}; {dv}[i] = {c(0)}; return; }}
    {real} dt = ({real})clock[{C_DT}];
    {real} area = ({real})$ctx.grid.area(i)$;
    {real} he = ({real})$ctx.HE_CA.get(0)$, ve = ({real})$ctx.VE_CA.get(0)$;
    {real} hi = {sh}[i], ui = {su}[i], vi = {sv}[i];
    {real} hn = hi + dt * (rh[i] + ({real})$ctx.RAIN.get(0)$ + source[i] / area);
    {real} qx = hi * ui + dt * rx[i];
    {real} qy = hi * vi + dt * ry[i];
    {real} den = $ctx.friction(hn, sqrt(ui * ui + vi * vi), dt, i)$;
    qx /= den;
    qy /= den;
    {real} un = {c(0)}, vn = {c(0)};
    double cut = 0.0;
    if (hn > he) {{ un = qx / hn; vn = qy / hn; }}
    else {{
        cut += {weight} * (double)hn * (double)area;
        hn = {c(0)}; un = {c(0)}; vn = {c(0)};
    }}
    if (fabs(un) <= ve) un = {c(0)};
    if (fabs(vn) <= ve) vn = {c(0)};{average}{sink}
    if (cut != 0.0) atomicAdd(&step_budget[{S_THRESHOLD}], cut);
    {dh}[i] = hn; {du}[i] = un; {dv}[i] = vn;
}}
'''
    return (KernelBuilder(text, domain=_extent(config)).compose("grid", bundles["grid"])
            .compose("friction", export(make_friction(config["friction"], real))).freeze())


def _step_factory(be, bundles, config):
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
        rb.step("check", _check_kernel(config, False))
        for r in range(int(config["max_restarts"])):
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
    b = ProgramBuilder("VoronoiFusw")
    b.dim("ny").dim("nx")
    b.config("ny").config("nx")
    b.structure("tree", build_voronoi, options=VORONOI_OPTIONS, dims=lambda tree: tree.dims)
    b.config("precision", choices=tuple(PRECISIONS), default="f32")
    b.config("time_step", choices=("cfl",), default="cfl")
    b.config("order", choices=(1, 2), default=2)
    b.config("limiter", choices=LIMITERS, default="minmod")
    b.config("flux", choices=FLUXES, default="hll")
    b.config("friction", choices=FRICTIONS, default="manning")
    b.config("max_restarts", default=2)
    b.config("outlet_type", choices=OUTLET_TYPES, default="normal_depth")
    b.param("friction_coefficient", "auto", "f32", value=0.033, shape=SHAPE)
    for name, value in (("rain", 0.0), ("gravity", 9.81), ("cfl", 0.5), ("dt_max", 0.0),
                        ("redo_tolerance", 0.0), ("he_ca", 1.0e-12), ("ve_ca", 1.0e-12), ("epsilon", 1.0e-13),
                        ("stage", 0.0), ("inflow", 0.0), ("outlet_slope", 0.0), ("outlet_manning", 0.033),
                        ("rating_a", 0.0), ("rating_b", 1.5), ("rating_eta0", 0.0)):
        b.param(name, "auto", "f32", value=value)
    b.param("newton_iterations", "auto", "i32", value=100)
    second = lambda config: _order(config) == 2
    b.data("z", _dtype, SHAPE, role="input", shape_source=True)
    b.data("source", _dtype, SHAPE, role="input")
    for name in STATE:
        b.data(name, _dtype, SHAPE, role="state")
    for name in RATES:
        b.data(name, _dtype, SHAPE, role="internal")
    for name in STAGE_STATE + SLOPES:
        b.data(name, _dtype, lambda c: (c["ny"], c["nx"]) if second(c) else (0, 0), role="internal")
    b.data("clock", "f64", (3,), role="internal")
    b.data("control", "u32", (5,), role="internal")
    b.data("step_budget", "f64", (N_STEP_BUDGET,), role="internal")
    b.data("budget", "f64", (3,), role="output")
    b.bundle("grid", lambda be, *, tree, **_: tree.group,
             lambda be, pool, *, tree, **_: tree.parameters, dims=("nx", "ny"), config=("tree",))
    b.add("_step", _step_factory, alias=ALIAS)
    # What a regrid moves besides the water (Voronoi.regrid_water).
    b.transfer("tree", [("source", lambda f: f.source_map)])
    return b.freeze(bases=(_VoronoiFuswHost,))


class _VoronoiFuswHost(VoronoiBudget):
    """FullSWOF solver on a Voronoi grid regridded from its own solution.

    A Program (``ProgramBuilder.structure``): it builds its grid, ``tree``,
    from ``dem`` and the grid options and closes it with ``close()``;
    ``regrid`` moves the water (``Voronoi.regrid_water``) and the sources
    (``ProgramBuilder.transfer``). ``h``, ``u``, ``v``, ``z`` are per-cell
    device views; the parameters are attributes (``accessor(name)`` where a
    view hides one), the rain rate ``rain_rate`` (m/s, ``set_rain``) and the
    program parameter ``rain``.

    Parameters
    ----------
    be : Backend
        ``cupy`` backend.
    dem : ndarray, shape (ny, nx)
        Finest-resolution bed elevation.
    dx : float
        Finest cell side.
    rain : float
        Rain rate, in m/s.
    levels : int or ndarray
        Starting uniform level, or a ``(ny, nx)`` level map.
    max_level : int, optional
        Coarsest level of the grid; defaults to ``levels``.
    jitter, seed : float, int
        Site positions, see :class:`pyfastflow.voronoi.Voronoi`.
    criterion : {"h", "q", "speed", "u", "v"} or sequence of them
        Quantity refined on, compared in absolute value, see
        :func:`pyfastflow.quadtree.condition_flags`. ``q`` is speed times depth.
    threshold : float or sequence
        A cell is flagged for refinement at or above this value, on any quantity.
    coarsen_below : float or sequence, optional
        A cell is flagged for coarsening below this value, on every quantity.
    refine_neighbours : bool, default=False
        Flag the linked neighbours of a cell at or above a threshold as well.
    capacity : int, optional
        Largest cell count; defaults to half the finest raster.
    manning, cfl, dt_max, order, limiter, flux, friction, precision, max_restarts
        Solver settings, see :mod:`pyfastflow.flood.fusw`.
    redo_tolerance : float
        Order 2: relative excess of dt over the CFL dt of the intermediate
        state accepted without a redo, see :class:`pyfastflow.flood.QuadtreeFusw`.
    outlet_mask : ndarray, optional
        Outlet cells for the grid; defaults to the cells on a domain edge.
    nodata_mask : ndarray, optional
        Non-zero marks a no-data cell, as does a NaN in ``dem``.
    outlet_type : str
        Law of the outlet faces, see :mod:`pyfastflow.flood.fusw._boundary`.
    outlet_slope, outlet_manning : float
        ``normal_depth``: energy slope (<= 0: the bed slope) and Manning n.
    """

    _CUT = B_THRESHOLD
    rain_param = "rain"

    def __init__(self, be, dem, dx, rain, *, levels=5, max_level=None, jitter=0.5, seed=0, criterion="h",
                 threshold=0.05, coarsen_below=None, refine_neighbours=False, capacity=None, manning=0.033,
                 cfl=0.4, dt_max=0.0, order=2, limiter="minmod", flux="hll", friction="manning", precision="f32",
                 max_restarts=2, redo_tolerance=0.0, outlet_mask=None, outlet_type="normal_depth",
                 outlet_slope=0.01, outlet_manning=0.033, nodata_mask=None):
        check_conditions(criterion, threshold, coarsen_below)
        dem, nodata = footprint(np.asarray(dem, dtype=np.float64 if precision == "f64" else np.float32), nodata_mask)
        super().__init__(
            be, **tree_options(dem, levels, dx, max_level, capacity, outlet_mask, nodata), jitter=jitter, seed=seed,
            order=order, limiter=limiter, flux=flux, friction=friction,
            precision=precision, max_restarts=max_restarts, gravity=9.81, cfl=cfl,
            redo_tolerance=float(redo_tolerance), dt_max=dt_max, friction_coefficient=manning, outlet_type=outlet_type,
            outlet_slope=outlet_slope, outlet_manning=outlet_manning)
        self.criterion, self.threshold = criterion, threshold
        self.refine_neighbours = bool(refine_neighbours)
        self.coarsen_below, self.rain_rate, self.dx = coarsen_below, float(rain), float(dx)
        self.rain.set(self.rain_rate)
        self.real = cp.float64 if precision == "f64" else cp.float32
        self.bed = transfer.FromRaster(dem, "mean") if nodata is None else FilledRaster(dem)
        for name in STATE + STAGE_STATE + SLOPES + RATES + ("clock", "control", "step_budget", "budget", "source"):
            self._handle(name).array.fill(0)
        self.z[...] = self.tree.from_raster(dem, mode=self.bed.op, dtype=self.real)
        self._dry = 1.0e-12
        self.stop_reason = None
        self._rain_reset()

    def reset(self):
        """Back to dry at time zero on the current grid; the balance restarts."""
        for name in STATE + STAGE_STATE + SLOPES + RATES + ("clock", "control", "step_budget", "budget"):
            self._handle(name).array.fill(0)
        self.stop_reason = None
        self._rain_reset()

    def _field(self, name):
        return self._handle(name).array.reshape(-1)

    @property
    def h(self):
        """Water depth per cell, as a device array of ``capacity`` entries."""
        return self._field("h")

    @property
    def u(self):
        """Velocity along x per cell."""
        return self._field("u")

    @property
    def v(self):
        """Velocity along y per cell."""
        return self._field("v")

    @property
    def z(self):
        """Bed elevation per cell."""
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
        """Return a per-cell field as a host array on the finest raster."""
        return self.tree.to_raster(field)

    def run(self, n=1):
        """Advance ``n`` time steps."""
        self._step(int(n))

    def area(self):
        """Cell areas, ``n`` entries."""
        return (self.dx * self.dx) * self.tree.area.astype(cp.float64)

    def volume(self):
        """Water volume on the domain, in m3."""
        return float((self.h[: self.tree.n].astype(cp.float64) * self.area()).sum())

    def outflow(self):
        """Volume gone through the outlets, in m3."""
        return float(self._field("budget")[B_OUT])

    def inflow(self):
        """Volume come in through the outlet faces, in m3."""
        return float(self._field("budget")[B_IN])

    def cut(self):
        """Volume removed by the dry threshold and regrids, in m3 (negative: added)."""
        return float(self._field("budget")[B_THRESHOLD])

    def mass_error(self):
        """Return ``volume - rain - source - inflow + outflow + cut``, in m3; zero for a closed balance."""
        return self.volume() - self.rain_volume() - self.source_volume() - self.inflow() + self.outflow() + self.cut()

    def quantity(self, name):
        """Return the absolute value of a refinement quantity per current cell."""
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
        """Return the first refinement quantity per current cell."""
        return self.quantity(condition_names(self.criterion)[0])

    def flags(self):
        """Return the per-leaf update flags for the current state."""
        return self._held(condition_flags(self.tree, self.quantity, self.criterion, self.threshold,
                                          self.coarsen_below, self.refine_neighbours))

    def refine(self, flags=None):
        """Regrid from ``flags`` (default: the criterion); return the cell count.

        When the update does not fit the capacity the grid stays as it is and
        ``stop_reason`` tells why.
        """
        return self.regrid(self._level_map(self.flags() if flags is None else flags))

    def regrid(self, level_map):
        """Replace the grid from a level map and move the state; return the cell count."""
        tree, h = self.tree, self.h
        qx, qy = cp.zeros(tree.capacity, self.real), cp.zeros(tree.capacity, self.real)
        qx[: tree.n], qy[: tree.n] = self.u[: tree.n] * h[: tree.n], self.v[: tree.n] * h[: tree.n]
        try:
            fx, fy = self._regrid_state(level_map, (qx, qy))
        except ValueError as error:
            if "exceed" not in str(error):
                raise
            self.stop_reason = str(error)
            return tree.n
        n = tree.n
        wet = h[:n] > self._dry
        safe = cp.where(wet, h[:n], 1.0)
        for target, field in ((self.u, fx), (self.v, fy)):
            target[...] = 0
            target[:n] = cp.where(wet, field[:n] / safe, 0.0).astype(self.real)
        return n


VoronoiFusw = _build_program()
VoronoiFusw.__doc__ = _VoronoiFuswHost.__doc__
