"""CuPy kernels of FuswProgram and the routine of one time step.

Faces: x faces (ny, nx + 1), face ``row (nx + 1) + col`` west of cell
(row, col); y faces (ny + 1, nx), face ``row nx + col`` north of it. A
periodic axis uses face 0 of the row (column) as the east (south) face of
its last cell and leaves the extra face at 0. Per face: mass flux f1,
x-momentum flux f2 and y-momentum flux f3 (m2/s, m3/s2) and, with order 2
or ``face_bed`` central (``_common.stored_face_bed``), the face bed z_f of
the states of its two sides (``zx``, ``zy``).

``bed_frame`` (order 2): ``absolute`` keeps the reconstructed and face beds
as beds; ``relative`` keeps them as offsets, the reconstructed beds from
the bed of their cell and z_f from the bed of the face's right (south)
cell, or of its only cell on a boundary face, neighbour beds entering as
differences z_j - z_i. In f32 the absolute beds round to the float spacing
of z (1.2e-4 m at 1300 m), enough to keep the order-2 steady state
oscillating at ~1e-5 m per step; the offsets do not. Same scheme, same
cost.

``flux`` (one thread per cell, its west and north faces, plus the east /
south face of the last column / row on a non-periodic axis): each side of a
face is the reconstruction of its cell (``_reconstruction.py``) or, beyond
a boundary face, the ghost state of the active cell (``_boundary.py``); with
order 2, beyond a wall or sink face, the mirror of the reconstructed face
state of the cell (h, -u_n, u_t, z), so no mass crosses it. The
hydrostatic reconstruction (Audusse et al. 2004) cuts the depths to the face
bed z_f (``face_bed``, ``_common.face_bed``: max(z_l, z_r), or central),
h_l <- max(h_l - (z_f - z_l), 0) and h_r <- max(h_r - (z_f - z_r), 0),
before the Riemann flux
(``_riemann.py``). With ``turbulence``, the momentum fluxes of every
interior face then carry the turbulent stress (``_turbulence.py``) from the
``nu`` written just before; with ``secondary_flow``, the dispersion stress
of the spiral motion and the face flux of h I (``fxi``, ``fyi``,
``_secondary.py``). The largest wave speed goes to a control slot.

``stage`` (one thread per cell) advances a state over dt (FullSWOF):

  h* = h - dt/dx (div f1) + (RAIN f_rain + SOURCE f_source / dx^2) dt,
  minus the ``infiltration`` slot,
  q*_x = h u - dt/dx (f2_E - f2_W + g/2 ((h_W' - h_l)(h_W' + h_l)
         + (h_r - h_E')(h_r + h_E') + (h_l + h_r) dzc)) - dt/dx (f2_S - f2_N),
  q*_y likewise along y,
  plus the ``momentum`` slot (q*_x += dt g h SLOPE_X, q*_y += dt g h
  SLOPE_Y, body force of a driving slope, h of the stage input state),

with h_l, h_r, dzc = z_r - z_l the cell's own reconstruction and h_W',
h_E' its hydrostatic depths on its west / east faces: its own reconstructed
depth cut to the face bed, max(h - (z_f - z_own), 0) (z_f stored by
``flux``, or with order 1 and ``face_bed`` max from z of the neighbour or
the ghost state), the same bits as in ``flux``; the
uncut depth on an inflow face. Then the divisors of the ``friction``
slot (input velocities) and of the ``bank`` slot (per discharge
component; the slots: ``_terms.py``), u = q / h above HE_CA, and
the cuts h <= HE_CA -> dry, |u| <= VE_CA -> 0; with ``secondary_flow`` the
spiral intensity I of the state (``spiral``, ``spiral_s``) is advanced with
the h I fluxes and relaxed (``_secondary.py``). Kinds:

  - ``euler`` (order 1): h, u, v in place;
  - ``first`` (order 2): h, u, v -> hs, us, vs;
  - ``second`` (order 2): hs, us, vs -> the Heun average with h, u, v,
    h <- (h + h*) / 2, q <- (h u + h* u*) / 2 (dry below HE_CA).

``euler`` and the ungated ``first`` take dt from the control: with
``time_step="cfl"`` dt = min(DT_MAX, CFL dx / (c_max g)) (DT_MAX <= 0 means
CFL dx, c_max the largest wave speed of the step-start fluxes, g = 1 for
``euler`` and for ``first`` the growth of the wave speed over the first
stage of the last step, at least 1, so that the intermediate state rarely
needs a smaller dt), with
``"fixed"`` dt = DT and a CFL error flag when c_max DT / dx > CFL; both
are cut at the end time. dt is evaluated in ``real`` by every thread and
stored by thread 0; ``check`` repeats the same expression so that equal
wave speeds give the same dt. Sinks absorb their water after ``euler`` and
``second``. Each stage adds its infiltrated and threshold volumes and its
boundary-face terms, weighted 1 / order, to the step budget (warp sums
skipped on warps where they are all zero); rain and source volumes, which
do not depend on the state, are added by ``finalize`` as dt times their
time factor times the rates of the active cells summed by ``prepare``.

``check`` (order 2, after the intermediate fluxes): with ``"cfl"``, when
dt2 = min(dt, CFL dx / c_max) of the intermediate state is below dt by
more than REDO_TOLERANCE, dt2 (1 + REDO_TOLERANCE) < dt, and fewer
than ``max_restarts`` redos ran in the step, it sets dt2, clears the
step budget and raises the redo flag; the gated ``flux`` / ``first`` /
``flux`` / ``check`` that follow then recompute the first stage from the
step-start state; otherwise it stores the growth c_max(intermediate) /
c_max(step start) of the step for the next one. With ``"fixed"`` it raises
the CFL error flag.

With ``edges``, after the stages: ``rp`` (``Rp`` edges, ``_rp_kernel``)
adds the water of the ``Rp`` units, outside the step budget (their edge
sums hold it), then ``edge_sums`` and ``edge_commit`` (``_edges.py``).
Across a periodic wrap with a bed drop, the bed of the other side is read
in the frame of the cell (``_common.zoff``) by the
side states, the hydrostatic depths and the face bed (stored in the frame
of the east / south cell of the face).

With ``secondary_flow`` / ``turbulence``, every flux evaluation is preceded
by ``secondary`` (the secondary-flow terms of its state) / ``turbulence``
(the eddy viscosity of its state).

Tiles (``tiles``, ``tile_size`` T; not with ``turbulence``,
``secondary_flow`` or an ``Rp`` edge): the grid is cut into T x T tiles,
tile ``t`` at tile row t / tx, column t % tx (``tile_geometry``). Every
flux and stage kernel of the step (first, intermediate and redo
evaluations) runs one block of T^2 threads per tile of the flux list F =
``tile_list[:tile_count[0]]``, whose first ``tile_count[1]`` entries are
the stage list S. The flux kernel evaluates the faces of the cells of F
as above; the stage kernel advances the cells of S only, on the tiles of
F outside S it keeps the stage-averaged mass flux (``fx1m`` / ``fy1m``)
of their faces and changes nothing else. The cells outside S keep their
state and their fluxes are those of their current state. With order 2
the intermediate flux reads the stage state of cells outside S, which must
equal their state: ``fusw_tile_sync`` (``_tile_sync``) copies h, u, v into
hs, us, vs over ``tile_sync[:tile_count[2]]``. The flux and stage kernels
are launched over the run-time extent "tiles" (``Extent``, the length of F
rounded up by quarter octaves, at least one block), the sync over
"tile_sync"; blocks past their list return at once. Every other kernel
runs over the whole grid. With every tile in S the step is the step without
tiles (same h, u, v, fluxes and dt; the budget atomics add in another
order).

``finalize`` (one thread per budget entry) commits the step budget plus the
rain and source volumes, then thread 0 advances time and the step counter,
clears the step flags and evaluates the time factors; ``record`` writes a
row (time, dt, probe h / u / v, budget) every RECORD_INTERVAL steps.

Author: B.G (10/2026)
"""

from dataclasses import dataclass

from pyfastflow.core import Extent, KernelBuilder, RoutineBuilder

from ._boundary import make_ghost, make_inflow_face
from . import _edges as em
from ._edges import (edge_commit_kernel, edge_lines_kernel, edge_sums_kernel,
                     has_edges, has_rc, has_rp, rp_geometry_text)
from ._common import (
    B_FACE, B_INFILTRATION, B_RAIN, B_SINK, B_SOURCE, B_THRESHOLD,
    BOUNDARY_CODES, C_DT, C_GROWTH, C_INFLOW, C_RAIN, C_RAIN_RATE, C_SOURCE,
    C_SOURCE_RATE, C_T_END, C_TIME,
    K_CFL_ERROR, K_CMAX0, K_CMAX1, K_REC_BASE, K_REC_OVERFLOW, K_REDO,
    K_RESTARTS, K_STEP, K_TOTAL_RESTARTS, N_BUDGET, N_FACE_TERMS,
    block_reduce_text, compose, cupy_only, east_south_faces, face_bed, geometry, literal,
    mean_flux, periodic, real_type, relative, stored_face_bed, tile_geometry, warp_reduce, zoff,
)
from ._friction import make_uniform
from ._limiters import make_limiter
from ._reconstruction import make_axis, make_side
from ._riemann import make_flux
from ._shear import cell_kernel, face_kernel
from ._terms import stage_helpers
from ._turbulence import turbulence_kernel, viscous_text
from ._secondary import SECONDARY_OUT, dispersion_text, secondary_kernel

FACES = ("fx1", "fx2", "fx3", "fy1", "fy2", "fy3", "zx", "zy")
STATE = ("h", "u", "v")
STAGE_STATE = ("hs", "us", "vs")
SPIRAL = {STATE: "spiral", STAGE_STATE: "spiral_s"}

PARAM_ALIAS = {
    "FRICTION": "friction_coefficient", "LAMBDA": "elder_lambda", "CS": "smagorinsky_cs",
    "KAPPA": "karman", "CM": "mixing_cm", "CB": "mixing_cb", "SF_UMIN": "secondary_umin",
}
"""Program names of the kernel PARAM slots not named by their lower case
(``ProgramBuilder.add`` alias; every other slot binds the program value of
its name or lower-case name, the grid slots the grid bundle)."""


def _lines(config):
    return int(config["inflow_lines"])


_INDEX = "int i = blockIdx.x * blockDim.x + threadIdx.x;"


def tile_check(config):
    """Raise when ``tiles`` is combined with what it does not support."""
    t = int(config["tile_size"])
    if t < 2 or (t * t) % 32 or t * t > 1024:
        raise ValueError(f"tiles: tile_size {t} needs tile_size**2 a multiple of 32, at most 1024")
    bad = [name for name, on in (("turbulence", config["turbulence"] != "none"),
                                 ("secondary_flow", config["secondary_flow"] != "none"),
                                 ("an Rp edge", has_rp(config))) if on]
    if bad:
        raise ValueError(f"tiles: not available with {', '.join(bad)}")


def _cell_index(config, stage):
    """Kernel arguments, cell index text and launch keywords of the flux
    (``stage`` False) or stage kernel: one thread per cell, or with
    ``tiles`` one block per tile of the flux list ``tile_list[:tile_count[0]]``,
    launched over the run-time extent "tiles" (``core`` ``Extent``, bucketed)
    (cells past the grid get i = n; block 0 always runs, without cells when
    the list is empty, so that the stage kernel stores dt); in the stage
    kernel ``in_s`` marks the blocks of the stage list, its first
    ``tile_count[1]`` entries."""
    n = int(config["nx"]) * int(config["ny"])
    geo = tile_geometry(config)
    if geo is None:
        return "", _INDEX, {"domain": n}
    t, ty, tx = geo
    nx, ny = int(config["nx"]), int(config["ny"])
    index = f'''if (blockIdx.x > 0 && blockIdx.x >= tile_count[0]) return;
    int i = {n};
    if (blockIdx.x < tile_count[0]) {{
        int t_ = tile_list[blockIdx.x];
        int r_ = (t_ / {tx}) * {t} + (int)threadIdx.x / {t};
        int c_ = (t_ % {tx}) * {t} + (int)threadIdx.x % {t};
        i = (r_ < {ny} && c_ < {nx}) ? r_ * {nx} + c_ : {n};
    }}'''
    if stage:
        index += "\n    bool in_s = blockIdx.x < tile_count[1];"
    return ("const int* tile_list, const unsigned int* tile_count,\n        ", index,
            {"domain": Extent("tiles", per=t * t, bucket="quarter_octave", limit=ty * tx),
             "block": t * t})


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


def _helpers(bundles, config):
    """Ghost, side, axis, flux, inflow and uniform-flow helpers, and the
    stage term slots (``_terms.stage_helpers``)."""
    real = real_type(config)
    grid = bundles["grid"]
    ghost = make_ghost(real, config["inflow_unit"])
    side = make_side(grid, ghost, real, lambda i, j: zoff(config, real, i, j))
    limiter = make_limiter(config["limiter"], real)
    axis = make_axis(int(config["order"]), grid, side, limiter, real, relative=relative(config))
    return {
        "side": side, "axis": axis, "flux": make_flux(config["flux"], real),
        "inflow": make_inflow_face(real),
        "uniform": make_uniform(config["friction"], real),
        **stage_helpers(grid, config, real),
    }


# ----------------------------------------------------------------------------
# face fluxes
# ----------------------------------------------------------------------------

D_NORTH, D_WEST, D_EAST, D_SOUTH = 0, 1, 2, 3
"""D4 directions k of the faces of a cell (``_reconstruction.py``): bit k
of ``boundary_faces``, ``grid.neighbour(i, k)``; axis 0 (x) holds the west
/ east faces, axis 1 (y) the north / south ones."""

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


def _flux_kernel(bundles, config, helpers, src, slot, gated):
    nx, ny, n, px, py = geometry(config)
    real = real_type(config)
    c = literal(real)
    h, u, v = src
    t = _FaceTerms(real=real, h=h, u=u, v=v, bed=stored_face_bed(config), lines=_lines(config) > 0,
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
    tile_args, index, launch = _cell_index(config, False)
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
    return compose(KernelBuilder(text, **launch), bundles, helpers,
                    ("axis", "side", "flux") + (("inflow",) if t.lines else ()))


# ----------------------------------------------------------------------------
# inflow lines
# ----------------------------------------------------------------------------

LINE_BLOCK = 256


def _line_kernel(bundles, config, helpers):
    real = real_type(config)
    n_lines = _lines(config)
    text = block_reduce_text() + f'''
__device__ double fusw_line_q(const {real}* z, const int* cells, int a, int e,
                              double eta, double slope, double* shared) {{
    double sum = 0.0;
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) {{
        int i = cells[f];
        sum += (double)$ctx.uniform(({real})fmax(eta - (double)z[i], 0.0), ({real})slope, i)$;
    }}
    return fusw_block_sum(sum, shared);
}}

extern "C" __global__ void fusw_lines(
        const {real}* z, const int* line_cells, const int* line_offsets,
        const double* line_q, const double* line_slope, double* line_last,
        const int* line_series, const double* clock, {real}* inflow_q, {real}* inflow_depth) {{
    __shared__ double shared[{LINE_BLOCK // 32}];
    int l = blockIdx.x;
    if (l >= {n_lines}) return;
    int a = line_offsets[l], e = line_offsets[l + 1];
    double q_total = line_q[l] * (line_series[l] ? clock[{C_INFLOW}] : 1.0);
    if (q_total == line_last[l] || e <= a) return;
    double dx = (double)$ctx.grid.DX.get(0)$;
    double slope = line_slope[l];
    double zmin = 1.0e300;
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) zmin = fmin(zmin, (double)z[line_cells[f]]);
    zmin = fusw_block_min(zmin, shared);
    double eta = zmin, total = 0.0;
    if (q_total > 0.0) {{
        double target = q_total / dx;
        double lo = zmin, hi = zmin + 1.0;
        for (int it = 0; it < 64 && fusw_line_q(z, line_cells, a, e, hi, slope, shared) < target; ++it) {{
            lo = hi;
            hi = zmin + 2.0 * (hi - zmin);
        }}
        for (int it = 0; it < 64; ++it) {{
            double mid = 0.5 * (lo + hi);
            if (fusw_line_q(z, line_cells, a, e, mid, slope, shared) < target) lo = mid; else hi = mid;
        }}
        eta = hi;
        total = fusw_line_q(z, line_cells, a, e, eta, slope, shared);
    }}
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) {{
        int i = line_cells[f];
        double d = fmax(eta - (double)z[i], 0.0);
        double q = 0.0;
        if (q_total > 0.0)
            q = total > 0.0
                ? (double)$ctx.uniform(({real})d, ({real})slope, i)$ * q_total / (total * dx)
                : q_total / ((double)(e - a) * dx);
        inflow_q[i] = ({real})q;
        inflow_depth[i] = ({real})d;
    }}
    if (threadIdx.x == 0) line_last[l] = q_total;
}}
'''
    return (KernelBuilder(text, domain=n_lines * LINE_BLOCK, block=LINE_BLOCK)
            .compose("grid", bundles["grid"]).compose("uniform", helpers["uniform"]).freeze())


def _rc_kernel(bundles, config, helpers):
    """``fusw_rc``: one block per unit; on an ``Rc`` unit the faces of its
    line take, from the line discharge, the share of the relaxed smoothed
    outflow pattern of the source at their position (``_edges.py``), and
    the normal depth of that share."""
    real = real_type(config)
    nx, ny = int(config["nx"]), int(config["ny"])
    units = em.n_units(config)
    px, py = periodic(config)
    base = (0, nx, nx + ny, 2 * nx + ny)
    text = block_reduce_text() + f'''
extern "C" __global__ void fusw_rc(
        const int* edge_meta, const double* edge_param, const int* edge_index,
        const double* edge_out_pos, double* rc_pattern, const int* line_cells,
        const int* line_offsets, const double* line_q, const double* line_slope,
        const double* clock, {real}* inflow_q, {real}* inflow_depth) {{
    __shared__ double shared[{LINE_BLOCK // 32}];
    int u = blockIdx.x;
    if (u >= {units}) return;
    const int* m = edge_meta + u * {em.N_META};
    if (m[{em.M_LETTER}] != {em.CODE["Rc"]}) return;
    const double* pp = edge_param + u * {em.N_PARAM};
    int l = m[{em.M_LINE}], side = m[{em.M_SIDE}], src = m[{em.M_SOURCE}];
    int sside = (side + 2) % 4;
    const int bases[4] = {{{base[0]}, {base[1]}, {base[2]}, {base[3]}}};
    bool along_x = side == 0 || side == 2;
    int len = along_x ? {nx} : {ny};
    bool wrap = along_x ? {str(px).lower()} : {str(py).lower()};
    int a = line_offsets[l], e = line_offsets[l + 1];
    double sigma = pp[{em.P_SIGMA}], relax = pp[{em.P_RELAX}];
    double dt = clock[{C_DT}];
    double w = relax > 0.0 ? fmin(dt / relax, 1.0) : 1.0;
    int kk = (int)ceil(3.0 * sigma);
    double part = 0.0;
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) {{
        int i = line_cells[f];
        int p = along_x ? i % {nx} : i / {nx};
        double t = 0.0;
        for (int k = -kk; k <= kk; ++k) {{
            int q = p + k;
            if (q < 0 || q >= len) {{
                if (!wrap) continue;
                q = (q + len) % len;
            }}
            int ts = bases[sside] + q;
            if (edge_index[ts] != src) continue;
            double g = sigma > 0.0 ? exp(-0.5 * (double)(k * k) / (sigma * sigma)) : 1.0;
            t += g * edge_out_pos[ts];
        }}
        double* pat = rc_pattern + bases[side] + p;
        *pat += w * (t - *pat);
        part += *pat;
    }}
    double sum = fusw_block_sum(part, shared);
    if (!(sum > 0.0)) return;
    double dx = (double)$ctx.grid.DX.get(0)$;
    double slope = line_slope[l];
    double qt = line_q[l];
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) {{
        int i = line_cells[f];
        int p = along_x ? i % {nx} : i / {nx};
        double q = qt > 0.0 ? qt * rc_pattern[bases[side] + p] / (sum * dx) : 0.0;
        double d = 0.0;
        if (q > 0.0) {{
            double lo = 0.0, hi = 1.0;
            for (int it = 0; it < 64 && (double)$ctx.uniform(({real})hi, ({real})slope, i)$ < q; ++it) {{
                lo = hi;
                hi *= 2.0;
            }}
            for (int it = 0; it < 60; ++it) {{
                double mid = 0.5 * (lo + hi);
                if ((double)$ctx.uniform(({real})mid, ({real})slope, i)$ < q) lo = mid; else hi = mid;
            }}
            d = hi;
        }}
        inflow_q[i] = ({real})q;
        inflow_depth[i] = ({real})d;
    }}
}}
'''
    return (KernelBuilder(text, domain=units * LINE_BLOCK, block=LINE_BLOCK)
            .compose("grid", bundles["grid"]).compose("uniform", helpers["uniform"]).freeze())


# ----------------------------------------------------------------------------
# stage update
# ----------------------------------------------------------------------------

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


def _rp_kernel(bundles, config):
    """``fusw_rp``: one block per unit; on an ``Rp`` unit, the water added
    to the cells of its edge after the step (``_edges.py``): (f - 1) times
    the unit discharge that entered through each wrap face (the
    stage-averaged flux with order 2) plus, with ``mode="fixed"`` while
    none entered, ``q`` spread evenly, times dt / dx, the depth kept at
    least 0 and the velocities kept; the added discharge goes to the unit's
    in (out when negative) sum and the entered one to its ``S_Q``."""
    real = real_type(config)
    nx, ny = int(config["nx"]), int(config["ny"])
    units = em.n_units(config)
    fx, fy = em._flux_names(config)
    text = rp_geometry_text(config) + block_reduce_text() + f'''
extern "C" __global__ void fusw_rp(
        {real}* h, const {real}* {fx}, const {real}* {fy}, const int* edge_meta,
        const double* edge_param, double* edge_state, const double* clock) {{
    __shared__ double shared[{LINE_BLOCK // 32}];
    int un = blockIdx.x;
    if (un >= {units}) return;
    const int* m = edge_meta + un * {em.N_META};
    if (m[{em.M_LETTER}] != {em.CODE["Rp"]}) return;
    const double* pp = edge_param + un * {em.N_PARAM};
    int side = m[{em.M_SIDE}];
    int len = (side == 0 || side == 2) ? {nx} : {ny};
    double dx = (double)$ctx.grid.DX.get(0)$;
    double dt = clock[{C_DT}];
    double part = 0.0;
    for (int p = (int)threadIdx.x; p < len; p += {LINE_BLOCK}) {{
        int f, cell;
        bool xf;
        double sgn;
        fusw_rp_at(side, p, &f, &xf, &sgn, &cell);
        if (!$ctx.grid.is_active(cell)$) continue;
        part += fmax(sgn * (double)(xf ? {fx}[f] : {fy}[f]), 0.0) * dx;
    }}
    double qin = fusw_block_sum(part, shared);
    bool fixed = m[{em.M_MODE}] == 0;
    double qt = pp[{em.P_Q}] * clock[{C_INFLOW}];
    double fe = fixed ? (qin > 0.0 ? qt / qin : 1.0) : pp[{em.P_FACTOR}];
    double even = fixed && !(qin > 0.0) ? qt / ((double)len * dx) : 0.0;
    part = 0.0;
    for (int p = (int)threadIdx.x; p < len; p += {LINE_BLOCK}) {{
        int f, cell;
        bool xf;
        double sgn;
        fusw_rp_at(side, p, &f, &xf, &sgn, &cell);
        if (!$ctx.grid.is_active(cell)$) continue;
        double qf = fmax(sgn * (double)(xf ? {fx}[f] : {fy}[f]), 0.0);
        double add = ((fe - 1.0) * qf + even) * dt / dx;
        if (add == 0.0) continue;
        {real} ho = h[cell];
        {real} hn = ({real})fmax((double)ho + add, 0.0);
        h[cell] = hn;
        part += ((double)hn - (double)ho) * dx * dx;
    }}
    double added = fusw_block_sum(part, shared);
    if (threadIdx.x == 0) {{
        double* st = edge_state + un * {em.N_STATE};
        double rate = dt > 0.0 ? added / dt : 0.0;
        if (rate > 0.0) st[{em.S_ACC_IN}] += rate;
        else if (rate < 0.0) st[{em.S_ACC_OUT}] -= rate;
        st[{em.S_Q}] = qin + rate;
    }}
}}
'''
    return (KernelBuilder(text, domain=units * LINE_BLOCK, block=LINE_BLOCK)
            .compose("grid", bundles["grid"]).freeze())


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


def _wave_kernel(bundles, config):
    """``fusw_wave`` (order 1, ``time_stepping`` local; after the flux, before
    the in-place stage, which would otherwise read neighbours it is
    overwriting): the wave speed c_i of ``_local_dt_text`` of the step-start
    state into ``dt_local``, over the cells of the flux kernel."""
    real = real_type(config)
    n = int(config["nx"]) * int(config["ny"])
    tile_args, index, launch = _cell_index(config, False)
    text = f'''
extern "C" __global__ void fusw_wave(
        {tile_args}const {real}* h, const {real}* u, const {real}* v, {real}* dt_local) {{
    {index}
    if (i < {n}) {{{_wave_text(real, STATE)}
            dt_local[i] = cl;
    }}
}}
'''
    return KernelBuilder(text, **launch).compose("grid", bundles["grid"]).freeze()


def _local_dt_text(config, real, kind, src):
    """Per-cell time step when the program declares ``time_stepping``
    "local": dt_i = min(cfl dx / c_i, LOCAL_DT_RATIO dt), at least dt (the
    global step), c_i the largest max(|u|, |v|) + sqrt(g h) over the cell and
    its neighbours at the step start (``euler``: written into ``dt_local`` by
    ``fusw_wave``; ``first``: from the state); the first (or euler) stage
    stores dt_i in ``dt_local``, the second stage reads it. Returns the extra
    kernel arguments and the text setting dt (both empty otherwise)."""
    if config.get("time_stepping", "global") != "local":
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


def _infiltration_text(config, kind, real, weight):
    """Stage arguments and text of the ``infiltration`` slot: the depth
    infiltrated over dt taken from hn, its volume into ``vol_inf``, the
    cumulative depth advanced (Heun average on ``second``)."""
    if config["infiltration"] == "none":
        return "", ""
    c = literal(real)
    args = {
        "euler": f", {real}* infiltrated",
        "first": f", const {real}* infiltrated, {real}* infiltrated_stage",
        "second": f", {real}* infiltrated, const {real}* infiltrated_stage",
    }[kind]
    base = "infiltrated_stage[i]" if kind == "second" else "infiltrated[i]"
    store = {
        "euler": "infiltrated[i] = base + inf;",
        "first": "infiltrated_stage[i] = base + inf;",
        "second": f"infiltrated[i] = {c(0.5)} * (infiltrated[i] + base + inf);",
    }[kind]
    return args, f'''
        {real} base = {base};
        {real} inf = $ctx.infiltration(hn, base, dt, i)$;
        hn -= inf;
        vol_inf += {weight} * (double)inf * (double)area;
        {store}'''


def _hydrostatic_text(config, real, sh, state, name, k, face, own_h, own_z):
    """Depth ``name`` of the cell on its face k: its own depth cut to the
    face bed zf of ``flux``, the same bits (the stored ``face``, or with
    order 1 and face_bed max from z of the neighbour or the ghost state,
    which does not read the depths that the in-place stage overwrites); the
    uncut depth on an inflow face."""
    c = literal(real)
    inflow = (f'''
            if (j < 0 && boundary_type[i] == {BOUNDARY_CODES["inflow"]} && ((boundary_faces[i] >> {k}) & 1))
                {name} = {own_h};''' if _lines(config) > 0 else "")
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


def _stage_kernel(bundles, config, helpers, kind, gated):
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
    infiltration_args, infiltration_text = _infiltration_text(config, kind, real, weight)
    gate = f"if (control[{K_REDO}] == 0u) return;" if gated else ""
    dt_text = (f"\n    {real} dt = ({real})clock[{C_DT}];"
               if gated or kind == "second" else _dt_text(config, real, kind == "first"))
    local_args, local_text = _local_dt_text(config, real, kind, src)
    mean_args, mean_text = _mean_text(config, kind, real)
    tile_args, index, launch = _cell_index(config, True)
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
                  + (rain + source) * dt;{infiltration_text}{_reconstruction_text(config, real, sh, state)}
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
    return compose(KernelBuilder(text, **launch), bundles, helpers, names)



# ----------------------------------------------------------------------------
# control kernels
# ----------------------------------------------------------------------------

def _check_kernel(bundles, config, again):
    real = real_type(config)
    gate = f"if (control[{K_REDO}] == 0u) return;" if again else ""
    if config["time_step"] == "cfl":
        body = f'''
    {real} dt2 = dt1;
    if (fabs(c1 * dt1 / dxd) >= eps) dt2 = fmin(dt1, cfl * dxd / c1);
    {real} tol = ({real})$ctx.REDO_TOLERANCE.get(0)$;
    if (dt2 * ({literal(real)(1)} + tol) < dt1 && control[{K_RESTARTS}] < {int(config["max_restarts"])}u) {{
        clock[{C_DT}] = (double)dt2;
        control[{K_REDO}] = 1u;
        control[{K_RESTARTS}] += 1u;
        control[{K_CMAX1}] = 0u;
        for (int b = 0; b < {N_BUDGET}; ++b) budget_step[b] = 0.0;
    }} else {{
        control[{K_REDO}] = 0u;
        {real} c0 = ({real})__uint_as_float(control[{K_CMAX0}]);
        clock[{C_GROWTH}] = c0 > {literal(real)(0)} && c1 > c0 ? (double)(c1 / c0) : 1.0;
    }}'''
    else:
        body = f'''
    (void)eps;
    if (c1 * ({real})$ctx.DT.get(0)$ / dxd > cfl) control[{K_CFL_ERROR}] = 1u;
    control[{K_REDO}] = 0u;'''
    text = f'''
extern "C" __global__ void fusw_check(double* clock, unsigned int* control, double* budget_step) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    {gate}
    {real} dxd = ({real})$ctx.grid.DX.get(0)$;
    {real} cfl = ({real})$ctx.CFL.get(0)$;
    {real} eps = ({real})$ctx.EPSILON.get(0)$;
    {real} c1 = ({real})__uint_as_float(control[{K_CMAX1}]);
    {real} dt1 = ({real})clock[{C_DT}];
    (void)dt1;{body}
}}
'''
    return KernelBuilder(text, domain=1).compose("grid", bundles["grid"]).freeze()


def _series_text(config):
    linear = "1" if config["series_interp"] == "linear" else "0"
    return f'''
__device__ double fusw_series(const double* table, int n, double t) {{
    if (n <= 0) return 1.0;
    if (t <= table[0]) return table[1];
    for (int k = 1; k < n; ++k) {{
        if (t < table[2 * k]) {{
            if ({linear}) {{
                double w = (t - table[2 * k - 2]) / (table[2 * k] - table[2 * k - 2]);
                return table[2 * k - 1] + w * (table[2 * k + 1] - table[2 * k - 1]);
            }}
            return table[2 * k - 1];
        }}
    }}
    return table[2 * n - 1];
}}
'''


def _factors_text(config):
    return f'''
    double t = clock[{C_TIME}];
    clock[{C_RAIN}] = fusw_series(rain_table, {int(config["rain_series"])}, t);
    clock[{C_INFLOW}] = fusw_series(inflow_table, {int(config["inflow_series"])}, t);
    clock[{C_SOURCE}] = fusw_series(source_table, {int(config["source_series"])}, t);'''


_SERIES_ARGS = "const double* rain_table, const double* inflow_table, const double* source_table"


FINALIZE_BLOCK = 32 * ((N_BUDGET + 31) // 32)


def _finalize_kernel(config):
    text = _series_text(config) + f'''
extern "C" __global__ void fusw_finalize(
        double* clock, unsigned int* control, double* budget, double* budget_step,
        {_SERIES_ARGS}) {{
    int b = threadIdx.x;
    if (b < {N_BUDGET}) {{
        double add = budget_step[b];
        if (b == {B_RAIN}) add += clock[{C_DT}] * clock[{C_RAIN}] * clock[{C_RAIN_RATE}];
        if (b == {B_SOURCE}) add += clock[{C_DT}] * clock[{C_SOURCE}] * clock[{C_SOURCE_RATE}];
        budget[b] += add;
        budget_step[b] = 0.0;
    }}
    __syncthreads();
    if (b != 0) return;
    clock[{C_TIME}] += clock[{C_DT}];
    control[{K_STEP}] += 1u;
    control[{K_TOTAL_RESTARTS}] += control[{K_RESTARTS}];
    control[{K_RESTARTS}] = 0u;
    control[{K_REDO}] = 0u;
    control[{K_CMAX0}] = 0u;
    control[{K_CMAX1}] = 0u;{_factors_text(config)}
}}
'''
    return KernelBuilder(text, domain=FINALIZE_BLOCK, block=FINALIZE_BLOCK).freeze()


def _refresh_kernel(config):
    text = _series_text(config) + f'''
extern "C" __global__ void fusw_refresh(double* clock, unsigned int* control, {_SERIES_ARGS}) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    control[{K_CMAX0}] = 0u;
    control[{K_CMAX1}] = 0u;
    control[{K_REDO}] = 0u;
    control[{K_RESTARTS}] = 0u;
    clock[{C_RAIN_RATE}] = 0.0;
    clock[{C_SOURCE_RATE}] = 0.0;{_factors_text(config)}
}}
'''
    return KernelBuilder(text, domain=1).freeze()


def record_width(config):
    return 2 + 3 * int(config["n_probes"]) + N_BUDGET


def _record_kernel(config):
    real = real_type(config)
    n_probes = int(config["n_probes"])
    capacity = int(config["record_capacity"])
    width = record_width(config)
    text = f'''
extern "C" __global__ void fusw_record(
        const {real}* h, const {real}* u, const {real}* v, const int* probe_index,
        const double* clock, unsigned int* control, const double* budget, double* records) {{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t > {n_probes}) return;
    int every = $ctx.RECORD_INTERVAL.get(0)$;
    unsigned int step = control[{K_STEP}];
    if (every <= 0 || step % (unsigned int)every != 0u) return;
    long long row = (long long)(step / (unsigned int)every) - (long long)control[{K_REC_BASE}] - 1;
    if (row < 0) return;
    if (row >= {capacity}) {{
        if (t == 0) control[{K_REC_OVERFLOW}] = 1u;
        return;
    }}
    double* r = records + row * {width};
    if (t == 0) {{
        r[0] = clock[{C_TIME}];
        r[1] = clock[{C_DT}];
        for (int b = 0; b < {N_BUDGET}; ++b) r[{2 + 3 * n_probes} + b] = budget[b];
    }} else {{
        int p = t - 1;
        int j = probe_index[p];
        r[2 + p] = (double)h[j];
        r[{2 + n_probes} + p] = (double)u[j];
        r[{2 + 2 * n_probes} + p] = (double)v[j];
    }}
}}
'''
    return KernelBuilder(text, domain=n_probes + 1).freeze()


def _prepare_kernel(bundles, config):
    real = real_type(config)
    c = literal(real)
    n = int(config["nx"]) * int(config["ny"])
    text = warp_reduce(real) + f'''
extern "C" __global__ void fusw_prepare({real}* h, {real}* u, {real}* v, double* clock) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double rain = 0.0, source = 0.0;
    if (i < {n}) {{
        {real} he = ({real})$ctx.HE_CA.get(0)$;
        {real} ve = ({real})$ctx.VE_CA.get(0)$;
        bool act = $ctx.grid.is_active(i)$;
        if (!act || h[i] <= he) {{
            h[i] = {c(0)}; u[i] = {c(0)}; v[i] = {c(0)};
        }} else {{
            if (fabs(u[i]) <= ve) u[i] = {c(0)};
            if (fabs(v[i]) <= ve) v[i] = {c(0)};
        }}
        if (act) {{
            double dx = (double)$ctx.grid.DX.get(0)$;
            rain = (double)$ctx.RAIN.get(i)$ * dx * dx;
            source = (double)$ctx.SOURCE.get(i)$;
        }}
    }}
    if (__any_sync(0xffffffffu, rain != 0.0 || source != 0.0)) {{
        rain = fusw_warp_sum(rain);
        source = fusw_warp_sum(source);
        if ((threadIdx.x & 31) == 0) {{
            if (rain != 0.0) atomicAdd(&clock[{C_RAIN_RATE}], rain);
            if (source != 0.0) atomicAdd(&clock[{C_SOURCE_RATE}], source);
        }}
    }}
}}
'''
    return KernelBuilder(text, domain=n).compose("grid", bundles["grid"]).freeze()


def _codes_kernel(bundles, config):
    n = int(config["nx"]) * int(config["ny"])
    outlet = BOUNDARY_CODES[config["outlet_type"]]
    text = f'''
extern "C" __global__ void fusw_codes(unsigned char* boundary_type) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    unsigned char code = {BOUNDARY_CODES["wall"]};
    if ($ctx.grid.is_active(i)$ && $ctx.grid.can_out(i)$) {{
        int faces = 0;
        for (int k = 0; k < 4; ++k) faces += $ctx.grid.neighbour(i, k)$ < 0 ? 1 : 0;
        code = faces > 0 ? {outlet} : {BOUNDARY_CODES["sink"]};
    }}
    boundary_type[i] = code;
}}
'''
    return KernelBuilder(text, domain=n).compose("grid", bundles["grid"]).freeze()


# ----------------------------------------------------------------------------
# sequence factories
# ----------------------------------------------------------------------------

def step_factory(be, bundles, config):
    """Routine of one time step (see the module docstring)."""
    return step_builder(be, bundles, config).freeze()


def step_builder(be, bundles, config):
    """Unfrozen RoutineBuilder of one time step, for programs appending
    their own steps after it."""
    cupy_only(be)
    if tile_geometry(config) is not None:
        tile_check(config)
    helpers = _helpers(bundles, config)
    rb = RoutineBuilder()
    edges = has_edges(config)
    viscous = config["turbulence"] != "none"
    secondary = config["secondary_flow"] != "none"
    gate = f"if (control[{K_REDO}] == 0u) return;"
    built = {}

    def flux(name, src, slot, gated):
        """Flux evaluation of the state ``src``, preceded by its
        secondary-flow terms and eddy viscosity; kernels built once per
        (state, slot, gate)."""
        key = (src, slot, gated)
        if key not in built:
            g = gate if gated else ""
            built[key] = (
                secondary_kernel(bundles, config, helpers, tuple(src) + (SPIRAL[src],), g)
                if secondary else None,
                turbulence_kernel(bundles, config, helpers, src, g) if viscous else None,
                _flux_kernel(bundles, config, helpers, src, slot, gated))
        sf, nu, fk = built[key]
        if sf is not None:
            rb.step(f"{name}_sf", sf)
        if nu is not None:
            rb.step(f"{name}_nu", nu)
        rb.step(name, fk)

    if edges and _lines(config) > 0:
        rb.step("edge_lines", edge_lines_kernel(config))
    if _lines(config) > 0:
        rb.step("lines", _line_kernel(bundles, config, helpers))
    if has_rc(config):
        rb.step("rc", _rc_kernel(bundles, config, helpers))
    if int(config["order"]) == 1:
        flux("flux", STATE, K_CMAX0, False)
        if config.get("time_stepping", "global") == "local":
            rb.step("wave", _wave_kernel(bundles, config))
        rb.step("stage", _stage_kernel(bundles, config, helpers, "euler", False))
    else:
        flux("flux", STATE, K_CMAX0, False)
        rb.step("first", _stage_kernel(bundles, config, helpers, "first", False))
        flux("flux_stage", STAGE_STATE, K_CMAX1, False)
        rb.step("check", _check_kernel(bundles, config, False))
        if config["time_step"] == "cfl" and int(config["max_restarts"]) > 0:
            redo_first = _stage_kernel(bundles, config, helpers, "first", True)
            redo_check = _check_kernel(bundles, config, True)
            for r in range(int(config["max_restarts"])):
                flux(f"redo{r}_flux", STATE, None, True)
                rb.step(f"redo{r}_first", redo_first)
                flux(f"redo{r}_flux_stage", STAGE_STATE, K_CMAX1, True)
                rb.step(f"redo{r}_check", redo_check)
        rb.step("second", _stage_kernel(bundles, config, helpers, "second", False))
    if has_rp(config):
        rb.step("rp", _rp_kernel(bundles, config))
    if edges:
        rb.step("edge_sums", edge_sums_kernel(bundles, config, real_type(config)))
        rb.step("edge_commit", edge_commit_kernel(config))
    rb.step("finalize", _finalize_kernel(config))
    if int(config["record_capacity"]) > 0:
        rb.step("record", _record_kernel(config))
    return rb


def prepare_factory(be, bundles, config):
    """Evaluate the time factors at the current time and clear the step flags
    and the rain / source rates, then cut h, u, v at HE_CA / VE_CA, dry the
    closed cells and sum the rain and source rates of the active cells."""
    cupy_only(be)
    return (RoutineBuilder().step("refresh", _refresh_kernel(config))
            .step("cells", _prepare_kernel(bundles, config)).freeze())


def _tile_sync_kernel(config):
    """``fusw_tile_sync``: h, u, v copied into hs, us, vs over the tiles of
    ``tile_sync[:tile_count[2]]``, launched over the run-time extent
    "tile_sync"."""
    t, ty, tx = tile_geometry(config)
    nx, ny = int(config["nx"]), int(config["ny"])
    real = real_type(config)
    text = f'''
extern "C" __global__ void fusw_tile_sync(
        const int* tile_sync, const unsigned int* tile_count,
        const {real}* h, const {real}* u, const {real}* v, {real}* hs, {real}* us, {real}* vs) {{
    if (blockIdx.x >= tile_count[2]) return;
    int t_ = tile_sync[blockIdx.x];
    int r_ = (t_ / {tx}) * {t} + (int)threadIdx.x / {t};
    int c_ = (t_ % {tx}) * {t} + (int)threadIdx.x % {t};
    if (r_ >= {ny} || c_ >= {nx}) return;
    int i = r_ * {nx} + c_;
    hs[i] = h[i]; us[i] = u[i]; vs[i] = v[i];
}}
'''
    return KernelBuilder(text, domain=Extent("tile_sync", per=t * t, bucket="quarter_octave",
                                             limit=ty * tx), block=t * t).freeze()


def tile_sync_factory(be, bundles, config):
    """The stage state set to the state over the ``tile_sync`` tiles
    (``tiles``, order 2)."""
    cupy_only(be)
    if tile_geometry(config) is None or int(config["order"]) != 2:
        raise ValueError("tile sync: needs tiles and order 2")
    return _tile_sync_kernel(config)


def _tile_change_kernel(bundles, config):
    """``fusw_tile_change``: per tile of ``tile_near[:tile_count[3]]``, the
    largest change of depth per step of its active cells,
    |RAIN f_rain + SOURCE f_source / dx^2 + (div f1) / dx| dt_i, into
    ``tile_rate`` (f1 the stored mass fluxes, order 2 the stage-averaged
    ``fx1m`` / ``fy1m``; dt_i ``dt_local`` or the step dt); launched over
    the run-time extent "tile_near".

    ``tile_change`` net: a tile with ``tile_in_s`` set stores the signed
    change per step r dt of each cell in ``tile_rref`` and gives instead
    max |h - tile_href| (the caller divides by the age of ``tile_href``);
    any other tile gives max |r dt - tile_rref|, the change of its rate
    since it left the stage list (``_tiles.py``)."""
    t, ty, tx = tile_geometry(config)
    nx, ny, n, px, py = geometry(config)
    real = real_type(config)
    fx, fy = ("fx1m", "fy1m") if int(config["order"]) == 2 else ("fx1", "fy1")
    local = config.get("time_stepping", "global") == "local"
    east, south = east_south_faces(config)
    if config.get("tile_change", "rate") == "net":
        net_args = (f"\n        const {real}* h, const {real}* tile_href, float* tile_rref,"
                    f" const unsigned char* tile_in_s,")
        net_text = '''
            float r = (float)(rate * dt);
            if (tile_in_s[t_]) { v = fabsf((float)(h[i] - tile_href[i])); tile_rref[i] = r; }
            else v = fabsf(r - tile_rref[i]);'''
    else:
        net_args, net_text = "", """
            v = (float)(fabs(rate) * dt);"""
    text = block_reduce_text() + f'''
extern "C" __global__ void fusw_tile_change(
        const int* tile_near, const unsigned int* tile_count,
        const {real}* {fx}, const {real}* {fy},{f" const {real}* dt_local," if local else ""}
        const double* clock,{net_args} float* tile_rate) {{
    __shared__ float m[{t * t // 32}];
    if (blockIdx.x >= tile_count[3]) return;
    int t_ = tile_near[blockIdx.x];
    int y = (t_ / {tx}) * {t} + (int)threadIdx.x / {t};
    int x = (t_ % {tx}) * {t} + (int)threadIdx.x % {t};
    float v = 0.0f;
    if (y < {ny} && x < {nx}) {{
        int i = y * {nx} + x;
        if ($ctx.grid.is_active(i)$) {{
            {real} dx = ({real})$ctx.grid.DX.get(0)$;
            int fxw = y * {nx + 1} + x;
            int fyn = y * {nx} + x;
            int fxe = {east};
            int fys = {south};
            {real} rate = ({real})$ctx.RAIN.get(i)$ * ({real})clock[{C_RAIN}]
                + ({real})$ctx.SOURCE.get(i)$ * ({real})clock[{C_SOURCE}] / (dx * dx)
                + ({fx}[fxw] - {fx}[fxe] + {fy}[fyn] - {fy}[fys]) / dx;
            {real} dt = {"dt_local[i]" if local else f"({real})clock[{C_DT}]"};
{net_text}
        }}
    }}
    v = fusw_block_maxf(v, m);
    if (threadIdx.x == 0) tile_rate[t_] = v;
}}
'''
    return (KernelBuilder(text, domain=Extent("tile_near", per=t * t, bucket="quarter_octave",
                                              limit=ty * tx), block=t * t)
            .compose("grid", bundles["grid"]).freeze())


def tile_change_factory(be, bundles, config):
    """Per-tile change of depth per step over ``tile_near`` (``tiles``)."""
    cupy_only(be)
    if tile_geometry(config) is None:
        raise ValueError("tile change: needs tiles")
    if int(config["order"]) == 2 and not mean_flux(config):
        raise ValueError("tile change: order 2 needs the stage-averaged flux (mass_flux_mean)")
    return _tile_change_kernel(bundles, config)


def codes_factory(be, bundles, config):
    """Boundary codes from the grid: outlet cells take ``outlet_type`` (sink
    when they have no boundary face), every other cell wall."""
    cupy_only(be)
    return _codes_kernel(bundles, config)


def shear_factory(location, method):
    """Factory of the shear stress kernel on ``location`` (cell | face) by
    ``method`` (``_shear.py``)."""
    def factory(be, bundles, config):
        cupy_only(be)
        kernel = cell_kernel if location == "cell" else face_kernel
        return kernel(bundles, config, _helpers(bundles, config), real_type(config), method)
    return factory


def diagnostic_factory(kernel):
    """Factory of one diagnostic kernel builder of ``_diagnostics.py``."""
    def factory(be, bundles, config):
        cupy_only(be)
        return kernel(bundles, config, _helpers(bundles, config), real_type(config))
    return factory
