"""Stage kernel of FuswProgram (``fusw_stage``, ``_kernels.py``) and the
per-cell wave speed of the local time step (``fusw_wave``).

Author: B.G (10/2026)
"""

from ._common import (
    B_INFILTRATION, B_FACE, B_SINK, B_THRESHOLD, BOUNDARY_CODES, C_DT, C_GROWTH, C_INFLOW, C_RAIN,
    C_SOURCE, C_T_END, C_TIME, D_EAST, D_NORTH, D_SOUTH, D_WEST, K_CFL_ERROR, K_CMAX0, K_REDO,
    N_FACE_TERMS, SPIRAL, STATE, STAGE_STATE, cell_index, compose, east_south_faces, face_bed,
    geometry, literal, local, mean_flux, n_lines, real_type, relative, stored_face_bed, tile_geometry,
    warp_reduce, zoff,
)
from ._infiltration import infiltration_text
from pyfastflow.core.model import Kernel

def _mean_text(config, kind, real):
    """Stage kernel arguments and text keeping the stage-averaged mass flux:
    ``first`` copies f1 of the cell's west / north faces (and east / south
    on the last column / row of a non-periodic axis) into ``fx1m`` /
    ``fy1m``, ``second`` averages them with the intermediate f1."""
    if kind not in ("first", "second") or not mean_flux(config):
        return "", ""
    nx, ny, _, px, py = geometry(config)
    half = literal(real)(0.5)

    def keep(a, f):
        if kind == "first":
            return f"{a}m[{f}] = {a}[{f}];"
        return f"{a}m[{f}] = {half} * ({a}m[{f}] + {a}[{f}]);"

    east = "" if px else f"if (x0 == {nx - 1}) {{ {keep('fx1', 'fxw0 + 1')} }}"
    south = "" if py else f"if (y0 == {ny - 1}) {{ {keep('fy1', f'fyn0 + {nx}')} }}"
    text = f'''
      {{
        int x0 = i % {nx}, y0 = i / {nx};
        int fxw0 = y0 * {nx + 1} + x0, fyn0 = y0 * {nx} + x0;
        {keep("fx1", "fxw0")} {keep("fy1", "fyn0")}
        {east}
        {south}
      }}'''
    return f", {real}* fx1m, {real}* fy1m", text


def _dt_text(config, real, growth):
    """dt of the step from the step-start wave speed, times the predicted
    growth (``growth``), in ``real``; thread 0 (with ``tiles``, thread 0 of
    block 0) stores it."""
    c = literal(real)
    if config["time_step"] == "cfl":
        scale = f" * fmax(({real})clock[{C_GROWTH}], {c(1)})" if growth else ""
        base = f'''{real} dt = dt_max;
    if (fabs(c0 * dt_max / dxd) >= eps) dt = fmin(dt_max, cfl * dxd / (c0{scale}));'''
        error = ""
    else:
        base = f"{real} dt = ({real})$ctx.DT.get(0)$;"
        error = f"if (c0 * dt / dxd > cfl) control[{K_CFL_ERROR}] = 1u;"
    lead = "i == 0" if tile_geometry(config) is None else "blockIdx.x == 0 && threadIdx.x == 0"
    return f'''
    {real} dxd = ({real})$ctx.grid.DX.get(0)$;
    {real} cfl = ({real})$ctx.CFL.get(0)$;
    {real} eps = ({real})$ctx.EPSILON.get(0)$;
    {real} dt_max = ({real})$ctx.DT_MAX.get(0)$;
    if (!(dt_max > {c(0)})) dt_max = cfl * dxd;
    {real} c0 = ({real})__uint_as_float(control[{K_CMAX0}]);
    {base}
    if ({lead}) {{ {error} }}
    double t_end = clock[{C_T_END}];
    if (t_end > 0.0) dt = fmax(fmin(dt, ({real})(t_end - clock[{C_TIME}])), {c(0)});
    if ({lead}) clock[{C_DT}] = (double)dt;'''


def _wave_text(real, src):
    """Text setting ``cl``, the largest max(|u|, |v|) + sqrt(g h) of the
    state ``src`` over cell i and its D4 neighbours."""
    c = literal(real)
    sh, su, sv = src
    return f'''
            {real} g = ({real})$ctx.GRAVITY.get(0)$;
            {real} cl = {c(0)};
            for (int k = -1; k < 4; ++k) {{
                int j = k < 0 ? i : $ctx.grid.neighbour(i, k)$;
                if (j < 0) continue;
                {real} cw = sqrt(g * fmax({sh}[j], {c(0)}));
                cl = fmax(cl, fmax(fabs({su}[j]), fabs({sv}[j])) + cw);
            }}'''


def wave_kernel(view, config):
    """``fusw_wave`` (order 1, ``time_stepping`` local; after the flux, before
    the in-place stage, which would otherwise read neighbours it is
    overwriting): the wave speed c_i of ``_local_dt_text`` of the step-start
    state into ``dt_local``, over the cells of the flux kernel."""
    real = real_type(config)
    n = int(config["nx"]) * int(config["ny"])
    tile_args, index, launch = cell_index(config, False)
    text = f'''
extern "C" __global__ void fusw_wave(
        {tile_args}const {real}* h, const {real}* u, const {real}* v, {real}* dt_local) {{
    {index}
    if (i < {n}) {{{_wave_text(real, STATE)}
            dt_local[i] = cl;
    }}
}}
'''
    return Kernel(text, **launch, grid=view["grid"])


def _local_dt_text(config, real, kind, src):
    """Per-cell time step when the program declares ``time_stepping``
    "local": dt_i = min(cfl dx / c_i, LOCAL_DT_RATIO dt), at least dt (the
    global step), c_i the largest max(|u|, |v|) + sqrt(g h) over the cell and
    its neighbours at the step start (``euler``: written into ``dt_local`` by
    ``fusw_wave``; ``first``: from the state); the first (or euler) stage
    stores dt_i in ``dt_local``, the second stage reads it. Returns the extra
    kernel arguments and the text setting dt (both empty otherwise)."""
    if not local(config):
        return "", ""
    c = literal(real)
    if kind == "second":
        return f", const {real}* dt_local", "\n        dt = dt_local[i];"
    wave = (f"\n            {real} cl = dt_local[i];" if kind == "euler"
            else _wave_text(real, src))
    return f", {real}* dt_local", f'''
        {{{wave}
            {real} cap = dt * ({real})$ctx.LOCAL_DT_RATIO.get(0)$;
            {real} dl = cl > {c(0)}
                ? fmin(({real})$ctx.CFL.get(0)$ * dx / cl, cap) : cap;
            dt = fmax(dt, dl);
            dt_local[i] = dt;
        }}'''


_STAGES = {"euler": (STATE, STATE), "first": (STATE, STAGE_STATE), "second": (STAGE_STATE, STATE)}
"""Source and destination state of each stage kind."""


def _warp_add_text(var, slot):
    """Kernel text adding the double ``var`` of every thread to
    ``budget_step[slot]``, one atomic per warp, skipped on warps where it is
    all zero."""
    return f'''
    if (__any_sync(0xffffffffu, {var} != 0.0)) {{
        {var} = fusw_warp_sum({var});
        if ((threadIdx.x & 31) == 0 && {var} != 0.0) atomicAdd(&budget_step[{slot}], {var});
    }}'''


def _hydrostatic_text(config, real, sh, state, name, k, face, own_h, own_z):
    """Depth ``name`` of the cell on its face k: its own depth cut to the
    face bed zf of ``flux``, the same bits (the stored ``face``, or with
    order 1 and face_bed max from z of the neighbour or the ghost state,
    which does not read the depths that the in-place stage overwrites); the
    uncut depth on an inflow face."""
    c = literal(real)
    inflow = (f'''
            if (j < 0 && boundary_type[i] == {BOUNDARY_CODES["inflow"]} && ((boundary_faces[i] >> {k}) & 1))
                {name} = {own_h};''' if n_lines(config) > 0 else "")
    right = k in (D_EAST, D_SOUTH)
    if int(config["order"]) == 2 and relative(config):
        shift = (f" + (j >= 0 ? (z[j] - z[i]) + {zoff(config, real, 'i', 'j')} : {c(0)})"
                 if right else "")
        bed = f"{real} zf = {face}{shift};"
    elif stored_face_bed(config):
        shift = f" + (j >= 0 ? {zoff(config, real, 'i', 'j')} : {c(0)})" if right else ""
        bed = f"{real} zf = {face}{shift};"
    else:
        pair = f"{own_z}, zo, {own_h}, ho" if right else f"zo, {own_z}, ho, {own_h}"
        bed = f'''{real} zo, ho, r1, r2;
            if (j >= 0) {{ zo = z[j] + {zoff(config, real, 'i', 'j')}; ho = {sh}[j]; }}
            else $ctx.side({state}, i, {k}, dx, factor, &ho, &r1, &r2, &zo)$;
            {real} zf = fusw_face_bed({pair});'''
    return f'''
        {real} {name};
        {{
            int j = $ctx.grid.neighbour(i, {k})$;
            {bed}
            {name} = fmax({own_h} - (zf - {own_z}), {c(0)});{inflow}
        }}'''


def _reconstruction_text(config, real, sh, state):
    """Stage text of the cell's own face depths and beds along x (1) and y
    (2) (h1l, h1r, zl1, zr1, dzc1, ...) and its hydrostatic depths on its
    four faces (hwl, hwr, hnl, hsr)."""
    c = literal(real)
    if int(config["order"]) == 2:
        text = f'''
        {real} h1l, h1r, h2l, h2r, zl1, zr1, zl2, zr2, r0, r1, r2, r3;
        $ctx.axis({state}, i, 0, dx, factor, &h1l, &h1r, &r0, &r1, &r2, &r3, &zl1, &zr1)$;
        {real} dzc1 = zr1 - zl1;
        $ctx.axis({state}, i, 1, dx, factor, &h2l, &h2r, &r0, &r1, &r2, &r3, &zl2, &zr2)$;
        {real} dzc2 = zr2 - zl2;'''
    else:
        text = f'''
        {real} h1l = hi, h1r = hi, h2l = hi, h2r = hi;
        {real} zl1 = z[i], zr1 = zl1, zl2 = zl1, zr2 = zl1;
        {real} dzc1 = {c(0)}, dzc2 = {c(0)};'''
    for name, k, face, own_h, own_z in (("hwl", D_WEST, "zx[fxw]", "h1l", "zl1"),
                                        ("hwr", D_EAST, "zx[fxe]", "h1r", "zr1"),
                                        ("hnl", D_NORTH, "zy[fyn]", "h2l", "zl2"),
                                        ("hsr", D_SOUTH, "zy[fys]", "h2r", "zr2")):
        text += _hydrostatic_text(config, real, sh, state, name, k, face, own_h, own_z)
    return text


def _spiral_text(real, ss):
    """Stage text advancing the spiral intensity sn (``_secondary.py``)."""
    c = literal(real)
    return f'''
        {real} sn = {c(0)};
        if (hn > he) {{
            {real} hs_ = hi * {ss}[i] - tx * (fxi[fxe] - fxi[fxw]) - tx * (fyi[fys] - fyi[fyn]);
            {real} rate = sf_rate[i];
            sn = rate < {c(0)} ? sf_ie[i]
               : (hs_ + dt * hn * sf_ie[i] * rate) / (hn * ({c(1)} + dt * rate));
        }}'''


def _face_budget_text(real, weight):
    """Stage text adding, for each boundary face of the cell, its
    ``FACE_TERMS`` (volume, normal and tangential momentum out, pressure)
    times ``weight`` dt dx to the step budget of its code."""
    faces = ((D_WEST, "fx1[fxw]", "fx2[fxw]", "fx3[fxw]", "h1l", "hwl"),
             (D_EAST, "fx1[fxe]", "fx2[fxe]", "fx3[fxe]", "h1r", "hwr"),
             (D_NORTH, "fy1[fyn]", "fy3[fyn]", "fy2[fyn]", "h2l", "hnl"))
    select = "\n            else ".join(
        f"if (k == {k}) {{ f1 = {f1}; fn = {fn}; ft = {ft}; hside = {hs}; hhyd = {hh}; }}"
        for k, f1, fn, ft, hs, hh in faces)
    select += " else { f1 = fy1[fys]; fn = fy3[fys]; ft = fy2[fys]; hside = h2r; hhyd = hsr; }"
    terms = ("scale * s * (double)f1", "scale * (double)fn", "scale * s * (double)ft",
             "scale * (double)gd * (double)(hside * hside - hhyd * hhyd)")
    adds = "\n            ".join(f"atomicAdd({'bb' if t == 0 else f'bb + {t}'}, {term});"
                                for t, term in enumerate(terms))
    return f'''
        for (int k = 0; k < 4; ++k) {{
            if ($ctx.grid.neighbour(i, k)$ >= 0) continue;
            int code = ((boundary_faces[i] >> k) & 1) ? (int)boundary_type[i] : 0;
            double s = (k == {D_EAST} || k == {D_SOUTH}) ? 1.0 : -1.0;
            {real} f1, fn, ft, hside, hhyd;
            {select}
            double scale = {weight} * (double)dt * (double)dx;
            double* bb = budget_step + {B_FACE} + {N_FACE_TERMS} * code;
            {adds}
        }}'''


def _average_text(real, kind, dst, ds, secondary):
    """Stage text of the Heun average (``second``) of the new state with
    the step-start state ``dst``, dry below HE_CA."""
    if kind != "second":
        return ""
    c = literal(real)
    dh, du, dv = dst
    spiral = f"""
            {{
                {real} sm = {c(0.5)} * (ho + hn);
                if (sm >= he) sn = {c(0.5)} * (ho * {ds}[i] + hn * sn) / sm;
            }}""" if secondary else ""
    return f'''
        {{
            {real} ho = {dh}[i], uo = {du}[i], vo = {dv}[i];{spiral}
            {real} mean = $ctx.heun(ho, uo, vo, he, ve, &hn, &un, &vn)$;
            if (!(mean >= he)) {{
                vol_thr += (double)mean * (double)area;{" sn = " + c(0) + ";" if secondary else ""}
            }}
        }}'''


def _sink_text(real, kind, secondary):
    """Stage text absorbing the water of a sink cell (``euler``, ``second``)."""
    if kind == "first":
        return ""
    c = literal(real)
    return f'''
        if (boundary_type[i] == {BOUNDARY_CODES["sink"]}) {{
            atomicAdd(&budget_step[{B_SINK}], (double)hn * (double)area);
            hn = {c(0)}; un = {c(0)}; vn = {c(0)};{" sn = " + c(0) + ";" if secondary else ""}
        }}'''


def stage_kernel(view, config, helpers, kind, gated):
    nx, ny, n, px, py = geometry(config)
    real = real_type(config)
    c = literal(real)
    src, dst = _STAGES[kind]
    sh, su, sv = src
    dh, du, dv = dst
    weight = "1.0" if kind == "euler" else "0.5"
    secondary = config["secondary_flow"] != "none"
    ss, ds = SPIRAL[src], SPIRAL[dst]
    secondary_args = ""
    if secondary:
        secondary_args = (f", {real}* spiral" if kind == "euler" else
                          f", const {real}* {ss}, {real}* {ds}")
        secondary_args += (f", const {real}* fxi, const {real}* fyi, const {real}* sf_ie, "
                           f"const {real}* sf_rate")
    state_args = (f"{real}* h, {real}* u, {real}* v" if kind == "euler" else
                  f"const {real}* {sh}, const {real}* {su}, const {real}* {sv}, "
                  f"{real}* {dh}, {real}* {du}, {real}* {dv}")
    state = f"{sh}, {su}, {sv}, z, boundary_type, boundary_faces"
    stored = stored_face_bed(config)
    face_bed_args = f", const {real}* zx, const {real}* zy" if stored else ""
    infiltration_args, infiltration_body = infiltration_text(config, kind, real, weight)
    gate = f"if (control[{K_REDO}] == 0u) return;" if gated else ""
    dt_text = (f"\n    {real} dt = ({real})clock[{C_DT}];"
               if gated or kind == "second" else _dt_text(config, real, kind == "first"))
    local_args, local_text = _local_dt_text(config, real, kind, src)
    mean_args, mean_text = _mean_text(config, kind, real)
    tile_args, index, launch = cell_index(config, True)
    skip = "if (!in_s) {} else " if tile_args else ""
    reduce_inf = _warp_add_text("vol_inf", B_INFILTRATION) if infiltration_args else ""
    east, south = east_south_faces(config)

    text = warp_reduce(real) + face_bed(config["face_bed"], real) + f'''
extern "C" __global__ void fusw_stage(
        {tile_args}{state_args}, const {real}* z, const unsigned char* boundary_type,
        const unsigned char* boundary_faces,
        const {real}* fx1, const {real}* fx2, const {real}* fx3,
        const {real}* fy1, const {real}* fy2, const {real}* fy3{face_bed_args}{infiltration_args}{secondary_args},
        double* clock, unsigned int* control, double* budget_step{local_args}{mean_args}) {{
    {gate}
    {index}
    double vol_inf = 0.0, vol_thr = 0.0;{dt_text}
    if (i < {n}) {{{mean_text}
      {skip}if (!$ctx.grid.is_active(i)$) {{
        {dh}[i] = {c(0)}; {du}[i] = {c(0)}; {dv}[i] = {c(0)};{f" {ds}[i] = {c(0)};" if secondary else ""}
      }} else {{
        int x = i % {nx};
        int y = i / {nx};
        {real} dx = ({real})$ctx.grid.DX.get(0)$;
        {real} area = dx * dx;{local_text}
        {real} tx = dt / dx;
        {real} he = ({real})$ctx.HE_CA.get(0)$;
        {real} ve = ({real})$ctx.VE_CA.get(0)$;
        {real} gd = {c(0.5)} * ({real})$ctx.GRAVITY.get(0)$;
        {real} factor = ({real})clock[{C_INFLOW}];
        int fxw = y * {nx + 1} + x;
        int fxe = {east};
        int fyn = y * {nx} + x;
        int fys = {south};
        {real} hi = {sh}[i], ui = {su}[i], vi = {sv}[i];
        {real} rain = ({real})$ctx.RAIN.get(i)$ * ({real})clock[{C_RAIN}];
        {real} source = ({real})$ctx.SOURCE.get(i)$ * ({real})clock[{C_SOURCE}] / area;
        {real} hn = hi - tx * (fx1[fxe] - fx1[fxw]) - tx * (fy1[fys] - fy1[fyn])
                  + (rain + source) * dt;{infiltration_body}{_reconstruction_text(config, real, sh, state)}
        {real} qx = hi * ui - tx * (fx2[fxe] - fx2[fxw]
            + gd * ((hwl - h1l) * (hwl + h1l) + (h1r - hwr) * (h1r + hwr) + (h1l + h1r) * dzc1))
            - tx * (fy2[fys] - fy2[fyn]);
        {real} qy = hi * vi - tx * (fx3[fxe] - fx3[fxw])
            - tx * (fy3[fys] - fy3[fyn]
            + gd * ((hnl - h2l) * (hnl + h2l) + (h2r - hsr) * (h2r + hsr) + (h2l + h2r) * dzc2));
        $ctx.momentum(hi, ui, vi, dt, gd, i, &qx, &qy)$;
        {real} den = $ctx.friction(hn, sqrt(ui * ui + vi * vi), dt, i)$;
        {real} denx, deny;
        $ctx.bank(den, hn, dx, z, boundary_type, boundary_faces, i, &denx, &deny)$;
        qx /= denx;
        qy /= deny;
        {real} un, vn, hcut;
        if ($ctx.velocity(&hn, qx, qy, he, ve, &un, &vn, &hcut)$)
            vol_thr += {weight} * (double)hcut * (double)area;{_spiral_text(real, ss) if secondary else ""}{_face_budget_text(real, weight)}{_average_text(real, kind, dst, ds, secondary)}{_sink_text(real, kind, secondary)}
        {dh}[i] = hn; {du}[i] = un; {dv}[i] = vn;{f" {ds}[i] = sn;" if secondary else ""}
      }}
    }}
{reduce_inf}{_warp_add_text("vol_thr", B_THRESHOLD)}
}}
'''
    names = ("infiltration", "momentum", "friction", "bank", "velocity") + (
        ("heun",) if kind == "second" else ()) + (
        ("axis",) if int(config["order"]) == 2 else () if stored else ("side",))
    return compose(text, view, helpers, names, **launch)
