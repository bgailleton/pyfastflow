"""Face flux kernel of FuswProgram (``fusw_flux``, ``_kernels.py``).

Author: B.G (10/2026)
"""

from dataclasses import dataclass

from ._common import (BOUNDARY_CODES, D_EAST, D_NORTH, D_SOUTH, D_WEST, K_REDO, C_INFLOW, SPIRAL,
                      cell_index, compose, face_bed, geometry, literal, n_lines, real_type, relative,
                      stored_face_bed, warp_reduce, zoff)
from ._secondary import SECONDARY_OUT, dispersion_text
from ._turbulence import viscous_text

_LEFT = f"axis == 0 ? {D_WEST} : {D_NORTH}"
_RIGHT = f"axis == 0 ? {D_EAST} : {D_SOUTH}"
"""Device expressions of the left (west / north) and right (east / south)
face direction of an ``axis``."""


@dataclass(frozen=True)
class _FaceTerms:
    """What a flux evaluation of the state ``h``, ``u``, ``v`` carries:
    stored face beds (``bed``), inflow lines, turbulent stress, secondary
    flow (``spiral``: its intensity state) and, for either of the last two,
    the face depth ``HF``."""
    real: str
    h: str
    u: str
    v: str
    bed: bool
    lines: bool
    viscous: bool
    secondary: bool
    spiral: str

    @property
    def depth(self):
        return self.viscous or self.secondary

    @property
    def c(self):
        return literal(self.real)


def _inflow_face_text(t):
    """``fusw_face`` text of an inflow-line face: its imposed fluxes
    (``_boundary.make_inflow_face``) instead of the Riemann flux."""
    if not t.lines:
        return ""
    real, c, code = t.real, t.c, BOUNDARY_CODES["inflow"]
    return f'''
    int ic = -1, isg = 0;
    if (a < 0 && code[b] == {code} && ((fmask[b] >> ({_LEFT})) & 1)) {{
        ic = b; isg = -1;
    }} else if (b < 0 && code[a] == {code} && ((fmask[a] >> ({_RIGHT})) & 1)) {{
        ic = a; isg = 1;
    }}
    if (ic >= 0) {{
        {real} hc = isg < 0 ? hR : hL;
        {real} uc = isg < 0 ? nR : nL;
        {real} f1, fn, hb, cw;
        $ctx.inflow(h[ic], axis == 0 ? u[ic] : v[ic], isg, iq[ic], idp[ic], hc, uc,
                    &f1, &fn, &hb, &cw)$;
        *F1 = f1;
        *F2 = axis == 0 ? fn : {c(0)};
        *F3 = axis == 0 ? {c(0)} : fn;{" *Z = fusw_face_bed(zL, zR, hL, hR);" if t.bed else ""}
        *C = cw;{f"""
        *HF = {c(0)};""" if t.depth else ""}
        return;
    }}'''


def _face_frame_text(config, real):
    """``fusw_face`` text putting the two side beds in one frame (``bed_frame``,
    ``zoff`` across a wrap) and, with order 2, the mirror state beyond a wall
    or sink face."""
    if relative(config):
        frame = (f"if (b >= 0) zL = a >= 0 ? zL + ((z[a] - z[b]) + {zoff(config, real, 'b', 'a')}) : zL - z[b];\n"
                 f"    else zR = zR - z[a];")
    else:
        frame = f"if (a >= 0 && b >= 0) zL += {zoff(config, real, 'b', 'a')};"
    if int(config["order"]) == 2:
        wall, sink = BOUNDARY_CODES["wall"], BOUNDARY_CODES["sink"]
        frame += f'''
    if (b < 0) {{
        int gc = ((fmask[a] >> ({_RIGHT})) & 1) ? (int)code[a] : {wall};
        if (gc == {wall} || gc == {sink}) {{ hR = hL; nR = -nL; tR = tL; zR = zL; }}
    }} else if (a < 0) {{
        int gc = ((fmask[b] >> ({_LEFT})) & 1) ? (int)code[b] : {wall};
        if (gc == {wall} || gc == {sink}) {{ hL = hR; nL = -nR; tL = tR; zL = zR; }}
    }}'''
    return frame


def _face_function(config, t):
    """``fusw_face``: the fluxes of the face between cells a (left) and b
    (right) along ``axis``, either of them -1 beyond a boundary face."""
    real, c = t.real, t.c
    inflow_args = f", const {real}* iq, const {real}* idp" if t.lines else ""
    return f'''
__device__ void fusw_face(const {real}* h, const {real}* u, const {real}* v,
                          const {real}* z, const unsigned char* code,
                          const unsigned char* fmask{inflow_args}, int a, int b, int axis,
                          {real} dx, {real} factor,
                          {real}* F1, {real}* F2, {real}* F3,{f" {real}* Z," if t.bed else ""} {real}* C{f", {real}* HF" if t.depth else ""}) {{
    {real} hL, nL, tL, zL, hR, nR, tR, zR, d0, d1, d2, d3;
    if (a >= 0) $ctx.axis(h, u, v, z, code, fmask, a, axis, dx, factor,
                          &d0, &hL, &d1, &nL, &d2, &tL, &d3, &zL)$;
    else $ctx.side(h, u, v, z, code, fmask, b, {_LEFT}, dx, factor, &hL, &nL, &tL, &zL)$;
    if (b >= 0) $ctx.axis(h, u, v, z, code, fmask, b, axis, dx, factor,
                          &hR, &d0, &nR, &d1, &tR, &d2, &zR, &d3)$;
    else $ctx.side(h, u, v, z, code, fmask, a, {_RIGHT}, dx, factor, &hR, &nR, &tR, &zR)$;
    {_face_frame_text(config, real)}{_inflow_face_text(t)}
    {real} zf = fusw_face_bed(zL, zR, hL, hR);{" *Z = zf;" if t.bed else ""}
    {real} hl = fmax(hL - (zf - zL), {c(0)});
    {real} hr = fmax(hR - (zf - zR), {c(0)});
    {real} f1, fn, ft, cfl;
    $ctx.flux(hl, nL, tL, hr, nR, tR, &f1, &fn, &ft, &cfl)$;
    *F1 = f1;
    *F2 = axis == 0 ? fn : ft;
    *F3 = axis == 0 ? ft : fn;
    *C = cfl;{f"""
    *HF = fmin(hl, hr);""" if t.depth else ""}
}}
'''


def _face_names(t, axis):
    """Face arrays written for a face of ``axis``."""
    names = ("fx1", "fx2", "fx3") if axis == 0 else ("fy1", "fy2", "fy3")
    if t.bed:
        names += ("zx",) if axis == 0 else ("zy",)
    return names


def _face_store(t, a, b, axis, index):
    """Kernel text evaluating the face (a, b) of ``axis`` and storing it at
    face ``index``, with its turbulent / dispersion stresses."""
    h, u, v = t.h, t.u, t.v
    face_args = f"{h}, {u}, {v}, z, boundary_type, boundary_faces" + (
        ", inflow_q, inflow_depth" if t.lines else "")
    pointers = "&F2, &F3" if axis == 0 else "&F3, &F2"
    stress = (f'''
            fusw_viscous({h}, {u}, {v}, nu, {a}, {b}, {axis}, HF, he, dx, {pointers}, &C);'''
              if t.viscous else "")
    if t.secondary:
        stress += f'''
            fusw_dispersion({h}, {t.spiral}, sf_ie, sf_txx, sf_txy, sf_tyy, {a}, {b}, {axis}, he, HF, F1,
                            &F2, &F3, &FI);
            {"fxi" if axis == 0 else "fyi"}[{index}] = FI;'''
    stores = " ".join(f"{name}[{index}] = {value};"
                      for name, value in zip(_face_names(t, axis), ("F1", "F2", "F3", "Z")))
    return f'''fusw_face({face_args}, {a}, {b}, {axis}, dx, factor,
                      &F1, &F2, &F3,{" &Z," if t.bed else ""} &C{", &HF" if t.depth else ""});{stress}
            {stores}
            cmax = fmax(cmax, C);'''


def _face_zero(t, axis, index):
    """Kernel text zeroing face ``index`` of ``axis`` (no active cell)."""
    names = _face_names(t, axis) + ((("fxi",) if axis == 0 else ("fyi",)) if t.secondary else ())
    return " ".join(f"{name}[{index}] = {t.c(0)};" for name in names)


def flux_kernel(view, config, helpers, src, slot, gated):
    nx, ny, n, px, py = geometry(config)
    real = real_type(config)
    c = literal(real)
    h, u, v = src
    t = _FaceTerms(real=real, h=h, u=u, v=v, bed=stored_face_bed(config), lines=n_lines(config) > 0,
                   viscous=config["turbulence"] != "none",
                   secondary=config["secondary_flow"] != "none", spiral=SPIRAL[tuple(src)])
    gate = f"if (control[{K_REDO}] == 0u) return;" if gated else ""
    reduce = (f'''
    cmax = fusw_warp_max(cmax);
    if ((threadIdx.x & 31) == 0 && cmax > {c(0)})
        atomicMax(&control[{slot}], __float_as_uint((float)cmax));'''
              if slot is not None else "")
    inflow_args = (f", const {real}* inflow_q, const {real}* inflow_depth" if t.lines else "")
    secondary_args = (f"\n        const {real}* {t.spiral}, "
                      + ", ".join(f"const {real}* {name}" for name in SECONDARY_OUT)
                      + f", {real}* fxi, {real}* fyi," if t.secondary else "")
    tile_args, index, launch = cell_index(config, False)
    west_raw = f"x > 0 ? i - 1 : {f'i + {nx - 1}' if px else '-1'}"
    north_raw = f"y > 0 ? i - {nx} : {f'i + {n - nx}' if py else '-1'}"
    east = (f"{_face_zero(t, 0, 'fxw + 1')}" if px else
            f"if (act) {{ {_face_store(t, 'i', '-1', 0, 'fxw + 1')} }} else {{ {_face_zero(t, 0, 'fxw + 1')} }}")
    south = (f"{_face_zero(t, 1, f'fyn + {nx}')}" if py else
             f"if (act) {{ {_face_store(t, 'i', '-1', 1, f'fyn + {nx}')} }} else {{ {_face_zero(t, 1, f'fyn + {nx}')} }}")
    text = (warp_reduce(real) + face_bed(config["face_bed"], real)
            + (viscous_text(real) if t.viscous else "")
            + (dispersion_text(real) if t.secondary else "")) + _face_function(config, t) + f'''
extern "C" __global__ void fusw_flux(
        {tile_args}const {real}* {h}, const {real}* {u}, const {real}* {v}, const {real}* z,
        const unsigned char* boundary_type, const unsigned char* boundary_faces{inflow_args},{f" const {real}* nu," if t.viscous else ""}{secondary_args}
        {real}* fx1, {real}* fx2, {real}* fx3, {real}* fy1, {real}* fy2, {real}* fy3,{f" {real}* zx, {real}* zy," if t.bed else ""}
        const double* clock, unsigned int* control) {{
    {gate}
    {index}
    {real} cmax = {c(0)};
    if (i < {n}) {{
        int x = i % {nx};
        int y = i / {nx};
        {real} dx = ({real})$ctx.grid.DX.get(0)$;
        {real} factor = ({real})clock[{C_INFLOW}];{f"""
        {real} he = ({real})$ctx.HE_CA.get(0)$;""" if t.depth else ""}
        int fxw = y * {nx + 1} + x;
        int fyn = y * {nx} + x;
        bool act = $ctx.grid.is_active(i)$;
        {real} F1, F2, F3,{" Z," if t.bed else ""} C{", HF" if t.depth else ""}{", FI" if t.secondary else ""};
        int a = -1, b = -1;
        if (act) {{ b = i; a = $ctx.grid.neighbour(i, {D_WEST})$; }}
        else {{ int w = {west_raw}; if (w >= 0 && $ctx.grid.is_active(w)$) a = w; }}
        if (a >= 0 || b >= 0) {{ {_face_store(t, 'a', 'b', 0, 'fxw')} }} else {{ {_face_zero(t, 0, 'fxw')} }}
        if (x == {nx - 1}) {{ {east} }}
        a = -1; b = -1;
        if (act) {{ b = i; a = $ctx.grid.neighbour(i, {D_NORTH})$; }}
        else {{ int w = {north_raw}; if (w >= 0 && $ctx.grid.is_active(w)$) a = w; }}
        if (a >= 0 || b >= 0) {{ {_face_store(t, 'a', 'b', 1, 'fyn')} }} else {{ {_face_zero(t, 1, 'fyn')} }}
        if (y == {ny - 1}) {{ {south} }}
    }}{reduce}
}}
'''
    return compose(text, view, helpers,
                   ("axis", "side", "flux") + (("inflow",) if t.lines else ()), **launch)
