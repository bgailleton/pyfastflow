"""Kernels of FuswMorphoProgram and the routine of one step.

The bed of a cell is a plane, z_i + grad z_i . (x - x_i), grad z_i the
minmod of its two one-sided slopes per axis (``gx``, ``gy``: the slope of
a smooth bed, 0 at an extremum or at the edge of a step). On its plane the
cell has the basal processes; where two planes do not meet at a face, the
step between them (the jump) has the lateral ones. On a plane bed the
jumps are 0; at a bank the jump is the bank; on a bed mode of two cells it
is the whole step.

Every bed change is a rate times dt (``morpho_factor`` mf times the
exchange with the load); every term between two cells is continuous in the
beds and vanishes with the jump or the slope; limits are positivity limits
only (``fm_cell``), scaling what leaves a cell.

One step is the FuswProgram step (``pyfastflow.flood.fusw``) followed by:

  - ``fm_lines`` (one thread): sediment discharge Qs_in of every inflow
    unit, ``factor`` times the sediment that left its source during the
    previous step (``mode="factor"``) or ``qs`` times the inflow time
    factor (``"fixed"``); its concentration Qs_in / Q_in (Q_in the water
    discharge of the line this step, at most 1 - p; 0 without water);
  - ``fm_rc`` (``Rc`` units, one block per unit): the sediment that left
    the source at each position (``sed_out_pos``, written by ``fm_scale``)
    smoothed over ``sigma`` cells and relaxed over ``relax`` s
    (``sed_pattern``) splits the unit's Qs_in; the concentration of each
    face (``sed_conc_pos``) is its share over the water imposed on the face
    (at most 1 - p; -1 until sediment has left: the line concentration
    then); ``rc_zg``, the bed beyond the face, z_i + (z_i - z_n) / n, z_n
    the bed ``slope_cells`` = n cells inward;
  - ``fm_slope`` (one thread per cell): ``gx``, ``gy`` (across a periodic
    wrap with a bed drop the bed of the other side is read in the frame of
    the cell, ``_common.zoff``, here and below; beyond the grid
    ``fm_side_z``); with ``stress_adaptation``, ``tau_s``, the stress the
    bed feels: tau_e relaxes along the flow towards the local tau over L =
    ``adaptation_length`` h, tau_s = w tau_in + (1 - w) tau, w = exp(-dx /
    L) (0 when dry), tau_in the mean of ``tau_e`` of the cells the water
    enters from, weighted by the water flux (tau where none enters or
    before the first step), ``tau_e`` <- ``tau_s`` in ``fm_update``: the
    response of the bed stress to a bed wave of length k is about 1 / (1 +
    i k L), so waves shorter than L hardly move it;
  - ``fm_faces`` (one thread per cell i, its west / north faces to the
    neighbour a, and its boundary faces), per interior face:
      - load discharge Q = f1 + q_d, f1 the water flux of the step
        (stage-averaged with order 2), q_d the mean of h D . n of the two
        cells when both are wet (else 0), D the drift of the load against
        the water (below); load flux F_s = Q c_out of the cell upwind of Q
        (``fsx``, ``fsy``; q_d in ``dsx``, ``dsy``);
      - lateral erosion (``lx``, ``ly``, m2/s, + from a to i): the jump J
        between the planes of a and i at the face; its submerged height
        J_w (from the bed of the lower cell L at the face up to the highest
        water surface of the wet cells of the two, at most |J|; L wet); the
        force on the step, |tau_l t + (tau_c / mu) sin(beta) n|, tau_l the
        drag of the flow of L along the face, tau(|u_L|) |u_t| / |u_L| (the
        riser drag of the flow, ``bank_friction="riser"``), beta = atan(|J|
        / dx), parameters of the higher cell H; rate ``lateral_factor``
        E(|force| / cos(beta)) J_w (``fm_entrain``), from the bed of H into
        the load of L; 0 when a or i has a fixed bed;
      - avalanche (``avx``, ``avy``, m2 of bed per unit face length moved
        this step, + from a to i), with ``avalanche``: the beds steeper than mu across the face,
        e = |z_a - z_i| - mu dx > 0 (mu of the higher), move w e dx / 2
        from the higher bed to the lower, w = min(mf dt /
        ``avalanche_time``, 1/4) (1/4 when ``avalanche_time`` is 0, the
        stability limit: an eighth of the excess per side per step), wet
        or dry, beyond min(|J|, Hc) with ``bank_failure``; with
        ``bank_failure``, plus an eighth of |J| - ``bank_residual`` Hc per
        side from the higher bed to the lower while the face fails (|J| >
        Hc, Hc = ``bank_height``, ``bank_height_wet`` when L is wet, of H;
        then until |J| is ``bank_residual`` Hc, state ``bfx`` / ``bfy``); with ``slope_flux``, plus the bed flux of a diffusivity D
        (``slope_diffusivity``, the mean of a and i, m2/s), mf dt D (z_a -
        z_i) / dx per unit face length (the factor mf dt D / dx^2 at most
        1/8, the stability limit); 0 when a or i has a fixed bed;
    on a boundary face: f1 c_out of the cell where the water leaves, f1
    times the line concentration where it enters through an inflow face,
    0 elsewhere;
  - ``fm_cell`` (one thread per cell): basal erosion ``eb`` (m/s) of a wet
    cell of free bed, E(|F| / cos(beta)) / cos(beta) (``fm_entrain``, law
    ``entrainment_law``), F = tau b + (tau_c / mu) sin(beta) s, tau the bed
    shear stress of the friction law of the flow at the cell's depth and
    velocity (``fm_tau``; ``tau_s`` with ``stress_adaptation``), b the direction of u + V_s (V_s of the
    secondary flow, ``fm_spiral``), s sin(beta) = -grad z / (1 + |grad
    z|^2)^(1/2) of the plane, mu = tan(``friction_angle``); a dry cell
    has none (gravity alone passes the threshold only above mu: the
    avalanche). Positivity limits: ``rl``, the share of the load fluxes
    leaving the cell that its load can give with its deposition this step
    (rate out <= hc k / (exp(k dt) - 1), k the deposition rate constant);
    with ``bedrock``, ``rb``, the share of the bed losses (basal, lateral
    out, avalanche out) the sediment above zb can give; ``eb`` is stored
    times ``rb``;
  - ``fm_scale`` (one thread per cell, its west / north and boundary
    faces): F_s times ``rl`` of the cell it leaves; with ``bedrock``, the
    lateral and avalanche terms times ``rb`` of the cell they leave; the
    out / in sediment discharge of the boundary faces summed per unit;
  - ``fm_rp`` (``Rp`` units, one block per unit): the sediment discharge
    entering / leaving through the wrap faces of the unit's edge (F_s,
    column by column) and the discharge added to the cells of the edge
    (``rp_sed``, m2/s per face), (f - 1) times the one entering through
    each face, f = ``factor`` (``mode="factor"``) or, with ``"fixed"``,
    ``qs`` times the inflow time factor over the one entering through the
    whole edge (``qs`` spread evenly over the edge while none enters), both
    to the unit's out / in sums (the added one in when positive, out when
    negative);
  - ``fm_update`` (one thread per cell): the load takes, over dt, the net
    flux A = -div F_s (plus ``rp_sed``) and the sources S = eb + the
    lateral erosion of its neighbours' beds into it, and deposits at the
    rate k hc (k = ``fm_deposit``, law ``deposition_law``), integrated
    exactly with A and S constant: hc' = hc + (A + S - k hc) dt (1 -
    exp(-k dt)) / (k dt); a dry cell deposits all its load. The deposited
    volume D = hc + (A + S) dt - hc'; the bed changes by mf (D - eb dt -
    lateral out dt) / (1 - p) plus the avalanche in - out (hc takes what
    the rounding of z left out, clamped at 0 only when that rounding alone
    makes it negative). Then the concentration leaving the cell, c_out,
    for the next step: along the flow path through the cell, at the load
    speed |V| = |u + D| (D = f_b V_s - f_b G cos(beta) grad z, f_b =
    ``fm_rouse``, G = ``fm_gdrift``; 0 when dry or of fixed bed), the steady
    profile from the inflow concentration c_in (load over load discharge
    through the faces where Q enters, rain and sources counting as clean
    water) with the sources S and the deposition k is exponential; c_out
    is the cell's mean concentration hc' / h plus the profile's outflow
    minus its mean, (S dx / (h |V|) - c_in phi) a(phi) / phi, phi = k dx /
    |V|, a = (1 - exp(-phi)) / phi - exp(-phi) (in [0, 1 - p]; 0 when dry):
    in a steady state, the outflow concentration of the steady path
    solution, exact for any ratio of dx to the transport length. Cells of
    fixed bed (outlets, and inflow cells with ``inlet_bed="fixed"``) only
    advect: hc' = max(hc + A dt, 0), c_out = hc' / h;
  - ``fm_outlet_bed`` (``outlet_bed="slope"``): an outlet cell takes the
    bed of the non-outlet neighbour opposite a boundary face, minus
    ``outlet_slope`` dx (not below zb), outside the sediment budget;
  - ``fm_commit`` (one thread): the out / in sums to the last step and,
    times dt, to the cumulative volumes.

With ``sediment_model="excess_only"`` (``excess_only``): ``fm_faces``
writes no lateral or avalanche term (0) and the drift D is 0 (V = u);
``fm_cell`` takes eb = E(tau), tau the bed shear stress alone (no
gravity term, no cos(beta)).

Sediment amounts are solid volumes per unit area (m), except the
avalanche (bed). ``morpho_factor`` multiplies the bed changes only (the
load evolves in real time): sediment is conserved at 1.

Author: B.G (11/2026)
"""

from pyfastflow.core.model import Kernel
from pyfastflow.flood.fusw import _edges as fe
from pyfastflow.flood.fusw._common import (C_DT, C_INFLOW, C_RAIN, C_SOURCE, block_reduce_text, literal,
                                           mean_flux, real_type, zoff)
from pyfastflow.flood.fusw._edges import has_rc, has_rp, rp_geometry_text
from pyfastflow.flood.fusw._kernels import step_factory as fusw_step_factory
from pyfastflow.flood.fusw._lines import LINE_BLOCK

from ._laws import prelude

# sediment unit tables: sed_param (f64, U x 3), sed_state (f64, U x 8)
(Q_QS, Q_FACTOR, Q_MODE) = range(3)
N_SED_PARAM = 3
(T_ACC_OUT, T_ACC_IN, T_OUT, T_IN, T_VOL_OUT, T_VOL_IN, T_QS, T_CONC) = range(8)
N_SED_STATE = 8

CELLS = ("cin", "cout", "gx", "gy", "eb", "rl")
X_FACES = ("fsx", "dsx", "lx", "avx")
Y_FACES = ("fsy", "dsy", "ly", "avy")


def _geom(config):
    nx, ny = int(config["nx"]), int(config["ny"])
    b = config["boundary"]
    return (nx, ny, nx * ny, b in ("periodic_EW", "periodic_EW_NS"),
            b in ("periodic_NS", "periodic_EW_NS"))


def _flux(config):
    return ("fx1m", "fy1m") if mean_flux(config) else ("fx1", "fy1")


def fixed(config, cell):
    """Device test: the bed of ``cell`` is fixed (an outlet cell, or with
    ``inlet_bed="fixed"`` a cell with an inflow face)."""
    out = f"$ctx.grid.can_out({cell})$"
    if config["inlet_bed"] == "fixed":
        free = f" && !rc_cell[{cell}]" if has_rc(config) else ""
        out = f"({out} || (boundary_type[{cell}] == {fe.BOUNDARY_CODES['inflow']}{free}))"
    return out


def rc_args(config, real):
    """Kernel arguments of the ``Rc`` data (empty without an ``Rc`` unit)."""
    return f", const unsigned char* rc_cell, const {real}* rc_zg" if has_rc(config) else ""


def side_z(config, i, k):
    """Device call of ``fm_side_z`` (``_laws.py``)."""
    return f"fm_side_z(z, {i}, {k}{', rc_cell, rc_zg' if has_rc(config) else ''})"


def _faces(config):
    """Device text: east and south face indices ``e``, ``so`` of cell i from
    its west / north ones ``fxw``, ``fyn`` (periodic edges wrap)."""
    nx, ny, _, px, py = _geom(config)
    east = f"(x == {nx - 1} ? y * {nx + 1} : fxw + 1)" if px else "fxw + 1"
    south = f"(y == {ny - 1} ? x : fyn + {nx})" if py else f"fyn + {nx}"
    return f"int e = {east}, so = {south};"


def mu_text(real, cell):
    """Device expression: mu = tan(``friction_angle``) of ``cell``."""
    return (f"tan(({real})$ctx.FRICTION_ANGLE.get({cell})$ * "
            f"{literal(real)(3.141592653589793 / 180.0)})")


def _kernel(text, n, view):
    return Kernel(text, domain=n, grid=view["grid"])


def lines_kernel(config):
    units = fe.n_units(config)
    text = f'''
extern "C" __global__ void fm_lines(
        const int* edge_meta, const double* edge_state, const double* sed_param,
        double* sed_state, const double* clock) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    double p = (double)$ctx.POROSITY.get(0)$;
    for (int u = 0; u < {units}; ++u) {{
        const int* m = edge_meta + u * {fe.N_META};
        double* st = sed_state + u * {N_SED_STATE};
        if (m[{fe.M_LINE}] < 0) continue;
        const double* sp = sed_param + u * {N_SED_PARAM};
        double qs = sp[{Q_QS}] * clock[{C_INFLOW}];
        if (sp[{Q_MODE}] > 0.5 && m[{fe.M_SOURCE}] >= 0)
            qs = sp[{Q_FACTOR}] * sed_state[m[{fe.M_SOURCE}] * {N_SED_STATE} + {T_OUT}];
        double q = edge_state[u * {fe.N_STATE} + {fe.S_Q}];
        st[{T_QS}] = qs;
        st[{T_CONC}] = q > 0.0 ? fmin(qs / q, 1.0 - p) : 0.0;
    }}
}}
'''
    return Kernel(text, domain=1)


def rc_kernel(view, config, real):
    """``fm_rc``: one block per unit; on an ``Rc`` unit (module docstring)
    the sediment concentration of each face of its line and the ghost bed
    ``rc_zg`` of its cells."""
    nx, ny, n, px, py = _geom(config)
    units = fe.n_units(config)
    base = (0, nx, nx + ny, 2 * nx + ny)
    text = block_reduce_text() + f'''
extern "C" __global__ void fm_rc(
        const int* edge_meta, const double* edge_param, const int* edge_index,
        const int* line_cells, const int* line_offsets, const double* sed_state,
        const double* sed_out_pos, double* sed_pattern, double* sed_conc_pos,
        const {real}* inflow_q, const {real}* z, {real}* rc_zg, const double* clock) {{
    __shared__ double shared[{LINE_BLOCK // 32}];
    int u = blockIdx.x;
    if (u >= {units}) return;
    const int* m = edge_meta + u * {fe.N_META};
    if (m[{fe.M_LETTER}] != {fe.CODE["Rc"]}) return;
    const double* pp = edge_param + u * {fe.N_PARAM};
    int l = m[{fe.M_LINE}], side = m[{fe.M_SIDE}], src = m[{fe.M_SOURCE}];
    int sside = (side + 2) % 4;
    const int bases[4] = {{{base[0]}, {base[1]}, {base[2]}, {base[3]}}};
    bool along_x = side == 0 || side == 2;
    int len = along_x ? {nx} : {ny};
    bool wrap = along_x ? {str(px).lower()} : {str(py).lower()};
    int span = along_x ? {ny} : {nx};
    int di = side == 0 ? {nx} : side == 2 ? -{nx} : side == 3 ? 1 : -1;
    int nc = min(m[{fe.M_CELLS}], span - 1);
    int a = line_offsets[l], e = line_offsets[l + 1];
    double sigma = pp[{fe.P_SIGMA}], relax = pp[{fe.P_RELAX}];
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
            t += g * sed_out_pos[ts];
        }}
        double* pat = sed_pattern + bases[side] + p;
        *pat += w * (t - *pat);
        part += *pat;
        rc_zg[i] = nc > 0 ? z[i] + (z[i] - z[i + nc * di]) / ({real})nc : z[i];
    }}
    double sum = fusw_block_sum(part, shared);
    double qs = sed_state[u * {N_SED_STATE} + {T_QS}];
    double cap = 1.0 - (double)$ctx.POROSITY.get(0)$;
    double dx = (double)$ctx.grid.DX.get(0)$;
    for (int f = a + (int)threadIdx.x; f < e; f += {LINE_BLOCK}) {{
        int i = line_cells[f];
        int p = along_x ? i % {nx} : i / {nx};
        double qw = (double)inflow_q[i] * dx;
        sed_conc_pos[bases[side] + p] = sum > 0.0
            ? (qw > 0.0 ? fmin(qs * sed_pattern[bases[side] + p] / (sum * qw), cap) : 0.0)
            : -1.0;
    }}
}}
'''
    return (Kernel(text, domain=units * LINE_BLOCK, block=LINE_BLOCK, grid=view["grid"]))


def rp_kernel(view, config, real):
    """``fm_rp``: one block per unit; on an ``Rp`` unit (module docstring)
    the sediment discharge through its wrap faces and the one added to
    the cells of its edge (``rp_sed``)."""
    nx, ny, _, _, _ = _geom(config)
    units = fe.n_units(config)
    text = rp_geometry_text(config) + block_reduce_text() + f'''
extern "C" __global__ void fm_rp(
        const int* edge_meta, const double* sed_param, double* sed_state,
        const {real}* fsx, const {real}* fsy, {real}* rp_sed, const double* clock) {{
    __shared__ double shared[{LINE_BLOCK // 32}];
    int un = blockIdx.x;
    if (un >= {units}) return;
    const int* m = edge_meta + un * {fe.N_META};
    if (m[{fe.M_LETTER}] != {fe.CODE["Rp"]}) return;
    const double* sp = sed_param + un * {N_SED_PARAM};
    int side = m[{fe.M_SIDE}];
    int len = (side == 0 || side == 2) ? {nx} : {ny};
    double dx = (double)$ctx.grid.DX.get(0)$;
    double pin = 0.0, pout = 0.0;
    for (int p = (int)threadIdx.x; p < len; p += {LINE_BLOCK}) {{
        int f, cell;
        bool xf;
        double sgn;
        fusw_rp_at(side, p, &f, &xf, &sgn, &cell);
        if (!$ctx.grid.is_active(cell)$) continue;
        double q = sgn * (double)(xf ? fsx[f] : fsy[f]);
        pin += fmax(q, 0.0) * dx;
        pout += fmax(-q, 0.0) * dx;
    }}
    double qin = fusw_block_sum(pin, shared);
    double qout = fusw_block_sum(pout, shared);
    bool fixed = !(sp[{Q_MODE}] > 0.5);
    double qt = sp[{Q_QS}] * clock[{C_INFLOW}];
    double fe = fixed ? (qin > 0.0 ? qt / qin : 1.0) : sp[{Q_FACTOR}];
    double even = fixed && !(qin > 0.0) ? qt / ((double)len * dx) : 0.0;
    double part = 0.0;
    for (int p = (int)threadIdx.x; p < len; p += {LINE_BLOCK}) {{
        int f, cell;
        bool xf;
        double sgn;
        fusw_rp_at(side, p, &f, &xf, &sgn, &cell);
        if (!$ctx.grid.is_active(cell)$) continue;
        double q = fmax(sgn * (double)(xf ? fsx[f] : fsy[f]), 0.0);
        {real} add = ({real})((fe - 1.0) * q + even);
        if (add == ({real})0) continue;
        atomicAdd(&rp_sed[cell], add);
        part += (double)add * dx;
    }}
    double added = fusw_block_sum(part, shared);
    if (threadIdx.x == 0) {{
        double* st = sed_state + un * {N_SED_STATE};
        st[{T_ACC_IN}] += qin + fmax(added, 0.0);
        st[{T_ACC_OUT}] += qout + fmax(-added, 0.0);
        st[{T_QS}] = qin + added;
    }}
}}
'''
    return (Kernel(text, domain=units * LINE_BLOCK, block=LINE_BLOCK, grid=view["grid"]))


def spirals(config):
    return config.get("secondary_flow", "none") != "none"


def excess_only(config):
    """``sediment_model="excess_only"``: basal excess-stress erosion, the
    load at the water velocity, no lateral or slope process."""
    return config.get("sediment_model", "generic") == "excess_only"


def spiral_text(config, real, cell, vx, vy):
    """Text computing the secondary-flow load velocity (``fm_spiral``) of
    ``cell`` into ``vx`` / ``vy`` (0 when dry or of fixed bed)."""
    c = literal(real)
    return f'''{real} {vx} = {c(0)}, {vy} = {c(0)};
    if (h[{cell}] > ({real})$ctx.HE_CA.get(0)$ && !{fixed(config, cell)})
        fm_spiral(h[{cell}], u[{cell}], v[{cell}], spiral[{cell}], ({real})$ctx.FRICTION.get({cell})$,
                  ({real})$ctx.RHO.get(0)$, ({real})$ctx.GRAVITY.get(0)$, ({real})$ctx.KAPPA.get(0)$,
                  ({real})$ctx.SF_UMIN.get(0)$, ({real})$ctx.SPIRAL_WEIGHT.get({cell})$, &{vx}, &{vy});'''

def drift_text(config, real, cell, vx, vy):
    """Device text: ``vx``, ``vy`` = the drift D of the load of ``cell``
    against the water, f_b V_s - f_b G cos(beta) grad z (module docstring;
    0 when dry or of fixed bed; 0 with ``excess_only``)."""
    c = literal(real)
    if excess_only(config):
        return f"{real} {vx} = {c(0)}, {vy} = {c(0)};"
    sec = ""
    if spirals(config):
        sec = f'''
        {real} s_x, s_y;
        fm_spiral(h[{cell}], u[{cell}], v[{cell}], spiral[{cell}], cf_, rho_, g_, kappa_,
                  ({real})$ctx.SF_UMIN.get(0)$, ({real})$ctx.SPIRAL_WEIGHT.get({cell})$, &s_x, &s_y);
        {vx} += fb_ * s_x;
        {vy} += fb_ * s_y;'''
    return f'''{real} {vx} = {c(0)}, {vy} = {c(0)};
    if (h[{cell}] > ({real})$ctx.HE_CA.get(0)$ && !{fixed(config, cell)}) {{
        {real} rho_ = ({real})$ctx.RHO.get(0)$, g_ = ({real})$ctx.GRAVITY.get(0)$;
        {real} kappa_ = ({real})$ctx.KAPPA.get(0)$;
        {real} cf_ = ({real})$ctx.FRICTION.get({cell})$;
        {real} sp2_ = u[{cell}] * u[{cell}] + v[{cell}] * v[{cell}];
        {real} fb_ = fm_rouse(h[{cell}], sp2_, cf_, rho_, g_,
                              ({real})$ctx.SETTLING_VELOCITY.get({cell})$, kappa_);
        {real} gx_ = gx[{cell}], gy_ = gy[{cell}];
        {real} gd_ = fb_ * fm_gdrift(h[{cell}], sp2_, cf_, rho_, g_,
                                     ({real})$ctx.TAU_C.get({cell})$, {mu_text(real, cell)})
                     / sqrt({c(1)} + gx_ * gx_ + gy_ * gy_);
        {vx} = -gd_ * gx_;
        {vy} = -gd_ * gy_;{sec}
    }}'''


def _spiral_arg(config, real):
    return f", const {real}* spiral" if spirals(config) else ""


def _boundary_meta(config):
    """Device text (in a loop over k with ``f``, ``x``, ``y``): ``unit`` and
    ``t``, the edge unit and edge position of boundary face k (-1 when the
    face is not on the edge of the grid)."""
    nx, ny, _, _, _ = _geom(config)
    return f'''bool edge = (k == 0 && y == 0) || (k == 3 && y == {ny - 1})
                 || (k == 1 && x == 0) || (k == 2 && x == {nx - 1});
        int unit = -1, t = -1;
        if (edge) {{
            t = k == 0 ? x : k == 2 ? {nx} + y : k == 3 ? {nx + ny} + x : {2 * nx + ny} + y;
            unit = edge_index[t];
        }}
        (void)t;'''


def adapts(config):
    return bool(config["stress_adaptation"])


def slope_kernel(view, config, real):
    """``fm_slope``: ``gx``, ``gy`` and, with ``stress_adaptation``,
    ``tau_s`` (module docstring)."""
    nx, _, n, _, _ = _geom(config)
    c = literal(real)
    fx, fy = _flux(config)
    adapt = adapts(config)
    args = (f", const {real}* h, const {real}* u, const {real}* v, const {real}* {fx}, "
            f"const {real}* {fy}, const {real}* tau_e, {real}* tau_s") if adapt else ""
    text_adapt = f'''
    {{
        int x = i % {nx}, y = i / {nx};
        int fxw = y * {nx + 1} + x, fyn = y * {nx} + x;
        {_faces(config)}
        {real} he = ({real})$ctx.HE_CA.get(0)$;
        {real} tl = h[i] > he
            ? fm_tau(h[i], u[i] * u[i] + v[i] * v[i], ({real})$ctx.FRICTION.get(i)$,
                     ({real})$ctx.RHO.get(0)$, ({real})$ctx.GRAVITY.get(0)$)
            : {c(0)};
        {real} qf[4] = {{{fy}[fyn], {fx}[fxw], -{fx}[e], -{fy}[so]}};
        {real} qi = {c(0)}, ti = {c(0)};
        for (int k = 0; k < 4; ++k) {{
            int j = $ctx.grid.neighbour(i, k)$;
            if (j < 0 || !(qf[k] > {c(0)})) continue;
            {real} te = tau_e[j];
            qi += qf[k];
            ti += qf[k] * (te < {c(0)} ? tl : te);
        }}
        {real} w = h[i] > he
            ? exp(-dx / (({real})$ctx.ADAPTATION_LENGTH.get(i)$ * h[i])) : {c(0)};
        tau_s[i] = w * (qi > {c(0)} ? ti / qi : tl) + ({c(1)} - w) * tl;
    }}''' if adapt else ""
    text = prelude(config, real) + f'''
extern "C" __global__ void fm_slope(const {real}* z, {real}* gx, {real}* gy{args}{rc_args(config, real)}) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    if (!$ctx.grid.is_active(i)$) {{ gx[i] = {c(0)}; gy[i] = {c(0)}; return; }}
    {real} dx = ({real})$ctx.grid.DX.get(0)$;
    gx[i] = fm_minmod({side_z(config, "i", 2)} - z[i], z[i] - {side_z(config, "i", 1)}) / dx;
    gy[i] = fm_minmod({side_z(config, "i", 3)} - z[i], z[i] - {side_z(config, "i", 0)}) / dx;{text_adapt}
}}
'''
    return _kernel(text, n, view)


def fails(config):
    return bool(config.get("bank_failure", False))


def faces_kernel(view, config, real):
    """``fm_faces``: load fluxes, lateral erosion and avalanche of the
    faces (module docstring)."""
    nx, ny, n, _, _ = _geom(config)
    c = literal(real)
    fx, fy = _flux(config)
    rc_conc = f"sed_state[unit * {N_SED_STATE} + {T_CONC}]"
    if has_rc(config):
        rc_conc = f"sed_conc_pos[t] >= 0.0 ? sed_conc_pos[t] : {rc_conc}"
    slope = f'''
            {{
                {real} dd = {c(0.5)} * (({real})$ctx.SLOPE_DIFFUSIVITY.get(a)$
                                       + ({real})$ctx.SLOPE_DIFFUSIVITY.get(i)$);
                av += fmin(mz * dt * dd / (dx * dx), {c(0.125)}) * dr * dx;
            }}''' if bool(config["slope_flux"]) else ""
    bank = fails(config)
    failure = f'''
            {real} side = ah ? {c(1)} : {c(-1)};
            {real} hcb = h[L] > he ? ({real})$ctx.BANK_HEIGHT_WET.get(H)$
                                   : ({real})$ctx.BANK_HEIGHT.get(H)$;
            {real} hres = ({real})$ctx.BANK_RESIDUAL.get(H)$ * hcb;
            {real} bfo = xf ? bfx[f] : bfy[f], bfn = {c(0)};
            if (aj > hres && (aj > hcb || bfo == side)) {{
                av += side * {c(0.125)} * (aj - hres) * dx;
                bfn = side;
            }}
            if (xf) bfx[f] = bfn; else bfy[f] = bfn;
            {real} stand = jump * dr > {c(0)} ? fmin(aj, hcb) : {c(0)};''' if bank else ""
    avalanche = f'''
            int hh = dr > {c(0)} ? a : i;
            {real} ex = fabs(dr) - {mu_text(real, "hh")} * dx{" - stand" if bank else ""};
            if (ex > {c(0)}) av = (dr > {c(0)} ? {c(0.5)} : {c(-0.5)}) * wav * ex * dx;''' \
        if bool(config["avalanche"]) else ""
    between = "" if excess_only(config) else f'''        if (!{fixed(config, "a")} && !{fixed(config, "i")}) {{
            {real} za = z[a] + {zoff(config, real, "i", "a")};
            {real} zaf = za + {c(0.5)} * (xf ? gx[a] : gy[a]) * dx;
            {real} zif = z[i] - {c(0.5)} * (xf ? gx[i] : gy[i]) * dx;
            {real} jump = zaf - zif, aj = fabs(jump);
            bool ah = jump > {c(0)};
            int H = ah ? a : i, L = ah ? i : a;
            if (aj > {c(0)} && h[L] > he) {{
                {real} eta = (ah ? z[i] : za) + h[L];
                if (h[H] > he) eta = fmax(eta, (ah ? za : z[i]) + h[H]);
                {real} jw = fmin(fmax(eta - (ah ? zif : zaf), {c(0)}), aj);
                if (jw > {c(0)}) {{
                    {real} sp2 = u[L] * u[L] + v[L] * v[L];
                    {real} sp = sqrt(sp2);
                    {real} tl = sp > {c(0)}
                        ? fm_tau(h[L], sp2, ({real})$ctx.FRICTION.get(L)$, rho, g)
                          * fabs(xf ? v[L] : u[L]) / sp
                        : {c(0)};
                    {real} s = aj / dx;
                    {real} cb = {c(1)} / sqrt({c(1)} + s * s);
                    {real} tc = ({real})$ctx.TAU_C.get(H)$;
                    {real} gr = tc / {mu_text(real, "H")} * s * cb;
                    {real} r = ({real})$ctx.LATERAL_FACTOR.get(H)$
                        * fm_entrain(sqrt(tl * tl + gr * gr) / cb, h[L], sp, tc,
                                     ({real})$ctx.ENTRAINMENT_RATE.get(H)$,
                                     ({real})$ctx.ENTRAINMENT_EXPONENT.get(H)$);
                    lat = ah ? r * jw : -r * jw;
                }}
            }}
            {real} dr = za - z[i];
{failure}{avalanche}{slope}
        }}
'''
    text = prelude(config, real) + f'''
extern "C" __global__ void fm_faces(
        const {real}* h, const {real}* u, const {real}* v, const {real}* z,
        const {real}* {fx}, const {real}* {fy}, const {real}* cout, const {real}* gx,
        const {real}* gy, const unsigned char* boundary_type, const unsigned char* boundary_faces,
        const int* edge_index, const double* sed_state, const double* clock,
        {real}* fsx, {real}* fsy, {real}* dsx, {real}* dsy, {real}* lx, {real}* ly,
        {real}* avx, {real}* avy{rc_args(config, real)}{", const double* sed_conc_pos" if has_rc(config) else ""}{_spiral_arg(config, real)}{f", {real}* bfx, {real}* bfy" if bank else ""}) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    int x = i % {nx}, y = i / {nx};
    int fxw = y * {nx + 1} + x, fyn = y * {nx} + x;
    for (int k = 0; k < 4; ++k) {{
        if (k >= 2 && $ctx.grid.neighbour(i, k)$ >= 0) continue;
        bool xf = k == 1 || k == 2;
        int f = k == 1 ? fxw : k == 2 ? fxw + 1 : k == 0 ? fyn : fyn + {nx};
        if (xf) {{ fsx[f] = {c(0)}; dsx[f] = {c(0)}; lx[f] = {c(0)}; avx[f] = {c(0)}; }}
        else {{ fsy[f] = {c(0)}; dsy[f] = {c(0)}; ly[f] = {c(0)}; avy[f] = {c(0)}; }}
    }}
    if (!$ctx.grid.is_active(i)$) return;
    {real} dx = ({real})$ctx.grid.DX.get(0)$;
    {real} dt = ({real})clock[{C_DT}];
    {real} he = ({real})$ctx.HE_CA.get(0)$;
    {real} rho = ({real})$ctx.RHO.get(0)$, g = ({real})$ctx.GRAVITY.get(0)$;
    {real} mz = ({real})$ctx.MORPHO_FACTOR.get(0)$;
    {real} tav = ({real})$ctx.AVALANCHE_TIME.get(0)$;
    {real} wav = tav > {c(0)} ? fmin(mz * dt / tav, {c(0.25)}) : {c(0.25)};
    {drift_text(config, real, "i", "dix", "diy")}
    for (int k = 0; k < 2; ++k) {{
        int a = $ctx.grid.neighbour(i, k)$;
        if (a < 0) continue;
        bool xf = k == 1;
        int f = xf ? fxw : fyn;
        {real} qd = {c(0)};
        if (h[a] > he && h[i] > he) {{
            {drift_text(config, real, "a", "dax", "day")}
            qd = {c(0.5)} * (h[a] * (xf ? dax : day) + h[i] * (xf ? dix : diy));
        }}
        {real} q = (xf ? {fx}[f] : {fy}[f]) + qd;
        {real} fs = q * cout[q > {c(0)} ? a : i];
        {real} lat = {c(0)}, av = {c(0)};
{between}        if (xf) {{ fsx[f] = fs; dsx[f] = qd; lx[f] = lat; avx[f] = av; }}
        else {{ fsy[f] = fs; dsy[f] = qd; ly[f] = lat; avy[f] = av; }}
    }}
    for (int k = 0; k < 4; ++k) {{
        if ($ctx.grid.neighbour(i, k)$ >= 0) continue;
        bool xf = k == 1 || k == 2;
        int f = k == 1 ? fxw : k == 2 ? fxw + 1 : k == 0 ? fyn : fyn + {nx};
        {_boundary_meta(config)}
        {real} f1 = xf ? {fx}[f] : {fy}[f];
        {real} out = ((k == 2 || k == 3) ? {c(1)} : {c(-1)}) * f1;
        {real} conc = {c(0)};
        if (out > {c(0)}) conc = cout[i];
        else if (out < {c(0)} && unit >= 0 && boundary_type[i] == {fe.BOUNDARY_CODES["inflow"]}
                 && ((boundary_faces[i] >> k) & 1))
            conc = ({real})({rc_conc});
        if (xf) fsx[f] = f1 * conc; else fsy[f] = f1 * conc;
    }}
}}
'''
    return _kernel(text, n, view)


def cell_kernel(view, config, real):
    """``fm_cell``: basal erosion and positivity limits (module
    docstring)."""
    nx, _, n, _, _ = _geom(config)
    c = literal(real)
    rock = bool(config["bedrock"])
    rock_args = (f", const {real}* z, const {real}* zb, {real}* rb, const {real}* lx, "
                 f"const {real}* ly, const {real}* avx, const {real}* avy") if rock else ""
    rock_text = f'''
    {{
        {real} lo = (fmax(-lx[fxw], {c(0)}) + fmax(lx[e], {c(0)}) + fmax(-ly[fyn], {c(0)})
                     + fmax(ly[so], {c(0)})) / dx;
        {real} ao = (fmax(-avx[fxw], {c(0)}) + fmax(avx[e], {c(0)}) + fmax(-avy[fyn], {c(0)})
                     + fmax(avy[so], {c(0)})) / dx;
        {real} loss = mz * dt * (ebi + lo) / ({c(1)} - p) + ao;
        {real} th = fm_thick(z[i], zb[i]);
        {real} r = loss > th ? th / loss : {c(1)};
        rb[i] = r;
        ebi *= r;
    }}''' if rock else ""
    basal = f'''        ebi = fm_entrain(tau, h[i], sqrt(sp2), ({real})$ctx.TAU_C.get(i)$,
                         ({real})$ctx.ENTRAINMENT_RATE.get(i)$,
                         ({real})$ctx.ENTRAINMENT_EXPONENT.get(i)$);
''' if excess_only(config) else f'''        {spiral_text(config, real, "i", "svx", "svy") if spirals(config) else f"{real} svx = {c(0)}, svy = {c(0)};"}
        {real} bx = u[i] + svx, by = v[i] + svy;
        {real} bs = sqrt(bx * bx + by * by);
        {real} gxi = gx[i], gyi = gy[i];
        {real} cb = {c(1)} / sqrt({c(1)} + gxi * gxi + gyi * gyi);
        {real} tc = ({real})$ctx.TAU_C.get(i)$;
        {real} gw = -tc / {mu_text(real, "i")} * cb;
        {real} fx_ = (bs > {c(0)} ? tau * bx / bs : {c(0)}) + gw * gxi;
        {real} fy_ = (bs > {c(0)} ? tau * by / bs : {c(0)}) + gw * gyi;
        ebi = fm_entrain(sqrt(fx_ * fx_ + fy_ * fy_) / cb, h[i], sqrt(sp2), tc,
                         ({real})$ctx.ENTRAINMENT_RATE.get(i)$,
                         ({real})$ctx.ENTRAINMENT_EXPONENT.get(i)$) / cb;
'''
    text = prelude(config, real) + f'''
extern "C" __global__ void fm_cell(
        const {real}* h, const {real}* u, const {real}* v, const {real}* hc,
        const {real}* fsx, const {real}* fsy, const {real}* gx, const {real}* gy,
        {real}* eb, {real}* rl, const unsigned char* boundary_type,
        const double* clock{rock_args}{f", const {real}* tau_s" if adapts(config) else ""}{rc_args(config, real)}{_spiral_arg(config, real)}) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    eb[i] = {c(0)};
    rl[i] = {c(1)};{"" if not rock else f"""
    rb[i] = {c(1)};"""}
    if (!$ctx.grid.is_active(i)$) return;
    int x = i % {nx}, y = i / {nx};
    int fxw = y * {nx + 1} + x, fyn = y * {nx} + x;
    {_faces(config)}
    {real} dx = ({real})$ctx.grid.DX.get(0)$;
    {real} dt = ({real})clock[{C_DT}];
    {real} he = ({real})$ctx.HE_CA.get(0)$;
    {real} p = ({real})$ctx.POROSITY.get(0)$;
    {real} mz = ({real})$ctx.MORPHO_FACTOR.get(0)$;
    (void)p; (void)mz;
    bool fr_ = !{fixed(config, "i")};
    bool wet = h[i] > he;
    {real} ebi = {c(0)};
    if (wet && fr_) {{
        {real} rho = ({real})$ctx.RHO.get(0)$, g = ({real})$ctx.GRAVITY.get(0)$;
        {real} sp2 = u[i] * u[i] + v[i] * v[i];
        {real} tau = {"tau_s[i]; (void)rho; (void)g" if adapts(config) else f"fm_tau(h[i], sp2, ({real})$ctx.FRICTION.get(i)$, rho, g)"};
{basal}    }}
    {real} out = (fmax(-fsx[fxw], {c(0)}) + fmax(fsx[e], {c(0)}) + fmax(-fsy[fyn], {c(0)})
                  + fmax(fsy[so], {c(0)})) / dx;
    {real} kx = wet && fr_
        ? fm_deposit(h[i], ({real})$ctx.SETTLING_VELOCITY.get(i)$) * dt : {c(0)};
    {real} avail = fmax(hc[i], {c(0)}) * (kx > {c(1.0e-4)} ? kx / expm1(kx) : {c(1)} - {c(0.5)} * kx);
    if (out * dt > avail) rl[i] = avail / (out * dt);{rock_text}
    eb[i] = ebi;
}}
'''
    return _kernel(text, n, view)


def scale_kernel(view, config, real):
    """``fm_scale``: the positivity limits on the faces and the boundary
    sums per unit (module docstring)."""
    nx, ny, n, _, _ = _geom(config)
    rock = bool(config["bedrock"])
    rock_args = (f", {real}* lx, {real}* ly, {real}* avx, {real}* avy, const {real}* rb"
                 if rock else "")
    rock_text = '''
        {
            real_t l = xf ? lx[f] : ly[f];
            real_t m = xf ? avx[f] : avy[f];
            l *= rb[l > 0 ? a : i];
            m *= rb[m > 0 ? a : i];
            if (xf) { lx[f] = l; avx[f] = m; } else { ly[f] = l; avy[f] = m; }
        }'''.replace("real_t", real) if rock else ""
    rc_out = ""
    if has_rc(config):
        rc_out = "\n            if (t >= 0) sed_out_pos[t] = fmax(qs, 0.0);"
    text = f'''
extern "C" __global__ void fm_scale(
        {real}* fsx, {real}* fsy, const {real}* rl, const int* edge_index,
        double* sed_state{rock_args}{", double* sed_out_pos" if has_rc(config) else ""}) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n} || !$ctx.grid.is_active(i)$) return;
    int x = i % {nx}, y = i / {nx};
    int fxw = y * {nx + 1} + x, fyn = y * {nx} + x;
    double dx = (double)$ctx.grid.DX.get(0)$;
    for (int k = 0; k < 2; ++k) {{
        int a = $ctx.grid.neighbour(i, k)$;
        if (a < 0) continue;
        bool xf = k == 1;
        int f = xf ? fxw : fyn;
        {real} fs = xf ? fsx[f] : fsy[f];
        fs *= rl[fs > 0 ? a : i];
        if (xf) fsx[f] = fs; else fsy[f] = fs;{rock_text}
    }}
    for (int k = 0; k < 4; ++k) {{
        if ($ctx.grid.neighbour(i, k)$ >= 0) continue;
        bool xf = k == 1 || k == 2;
        int f = k == 1 ? fxw : k == 2 ? fxw + 1 : k == 0 ? fyn : fyn + {nx};
        {_boundary_meta(config)}
        {real} s = (k == 2 || k == 3) ? ({real})1 : ({real})-1;
        {real} fs = xf ? fsx[f] : fsy[f];
        if (s * fs > 0) fs *= rl[i];
        if (xf) fsx[f] = fs; else fsy[f] = fs;
        if (unit >= 0) {{
            double qs = (double)(s * fs) * dx;{rc_out}
            if (qs > 0.0) atomicAdd(&sed_state[unit * {N_SED_STATE} + {T_ACC_OUT}], qs);
            else if (qs < 0.0) atomicAdd(&sed_state[unit * {N_SED_STATE} + {T_ACC_IN}], -qs);
        }}
    }}
}}
'''
    return _kernel(text, n, view)


def update_kernel(view, config, real):
    """``fm_update``: load and bed of the step, and c_out (module
    docstring)."""
    nx, _, n, _, _ = _geom(config)
    c = literal(real)
    fx, fy = _flux(config)
    rp = has_rp(config)
    rp_arg = f", {real}* rp_sed" if rp else ""
    rp_take = f"\n    {real} rps = rp_sed[i];\n    rp_sed[i] = {c(0)};" if rp else ""
    rp_div = " + rps / dx" if rp else ""
    rp_in = "\n    sin += rps;" if rp else ""
    text = prelude(config, real) + f'''
extern "C" __global__ void fm_update(
        const {real}* h, const {real}* u, const {real}* v, {real}* z, {real}* hc,
        const {real}* {fx}, const {real}* {fy}, const {real}* fsx, const {real}* fsy,
        const {real}* dsx, const {real}* dsy, const {real}* lx, const {real}* ly,
        const {real}* avx, const {real}* avy, const {real}* gx, const {real}* gy,
        const {real}* eb, {real}* cin, {real}* cout, const unsigned char* boundary_type,
        const double* clock{rc_args(config, real)}{rp_arg}{f", {real}* tau_e, const {real}* tau_s" if adapts(config) else ""}{_spiral_arg(config, real)}) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n} || !$ctx.grid.is_active(i)$) return;
    int x = i % {nx}, y = i / {nx};
    int fxw = y * {nx + 1} + x, fyn = y * {nx} + x;
    {_faces(config)}
    {real} dx = ({real})$ctx.grid.DX.get(0)$;
    {real} dt = ({real})clock[{C_DT}];
    {real} he = ({real})$ctx.HE_CA.get(0)$;
    {real} p = ({real})$ctx.POROSITY.get(0)$;
    {real} mz = ({real})$ctx.MORPHO_FACTOR.get(0)$;{rp_take}
    {real} adv = -(fsx[e] - fsx[fxw] + fsy[so] - fsy[fyn]) / dx{rp_div};
    {real} s0 = hc[i];{"""
    tau_e[i] = tau_s[i];""" if adapts(config) else ""}
    if ({fixed(config, "i")}) {{
        {real} s1 = fmax(s0 + adv * dt, {c(0)});
        hc[i] = s1;
        cout[i] = h[i] > he ? fmin(s1 / h[i], {c(1)} - p) : {c(0)};
        cin[i] = {c(0)};
        return;
    }}
    {real} src = ({real})$ctx.RAIN.get(i)$ * ({real})clock[{C_RAIN}]
               + ({real})$ctx.SOURCE.get(i)$ * ({real})clock[{C_SOURCE}] / (dx * dx);
    {real} win = fmax(src, {c(0)}) * dx, sin = {c(0)};
    {real} qw = {fx}[fxw] + dsx[fxw], qe = {fx}[e] + dsx[e];
    {real} qn = {fy}[fyn] + dsy[fyn], qs = {fy}[so] + dsy[so];
    if (qw > {c(0)}) {{ win += qw; sin += fsx[fxw]; }}
    if (qe < {c(0)}) {{ win -= qe; sin -= fsx[e]; }}
    if (qn > {c(0)}) {{ win += qn; sin += fsy[fyn]; }}
    if (qs < {c(0)}) {{ win -= qs; sin -= fsy[so]; }}{rp_in}
    {real} ci = win > {c(0)} ? fmax(sin, {c(0)}) / win : {c(0)};
    cin[i] = ci;
    {real} lin = (fmax(lx[fxw], {c(0)}) + fmax(-lx[e], {c(0)}) + fmax(ly[fyn], {c(0)})
                  + fmax(-ly[so], {c(0)})) / dx;
    {real} lout = (fmax(-lx[fxw], {c(0)}) + fmax(lx[e], {c(0)}) + fmax(-ly[fyn], {c(0)})
                   + fmax(ly[so], {c(0)})) / dx;
    {real} aio = (avx[fxw] - avx[e] + avy[fyn] - avy[so]) / dx;
    {real} ebi = eb[i];
    {real} S = ebi + lin;
    bool wet = h[i] > he;
    {real} kd = {c(0)}, s1 = {c(0)};
    if (wet) {{
        kd = fm_deposit(h[i], ({real})$ctx.SETTLING_VELOCITY.get(i)$);
        {real} kx = kd * dt;
        {real} fk = kx > {c(1.0e-4)} ? -expm1(-kx) / kx : {c(1)} - {c(0.5)} * kx;
        s1 = s0 + (adv + S - kd * s0) * dt * fk;
    }}
    {real} dep = s0 + (adv + S) * dt - s1;
    {real} dzb = mz * (dep - (ebi + lout) * dt) / ({c(1)} - p) + aio;
    {real} zo = z[i];
    {real} zn = zo + dzb;
    {real} sn = s1 - ((zn - zo) - dzb) * ({c(1)} - p) / mz;
    if (sn < {c(0)} && !(s1 < {c(0)})) {{
        zn = nextafter(zn, zn - {c(1)});
        sn = fmax(s1 - ((zn - zo) - dzb) * ({c(1)} - p) / mz, {c(0)});
    }}
    z[i] = zn;
    hc[i] = sn;
    {real} co = {c(0)};
    if (wet) {{
        co = sn / h[i];
        {drift_text(config, real, "i", "dvx", "dvy")}
        {real} vx = u[i] + dvx, vy = v[i] + dvy;
        {real} sp = sqrt(vx * vx + vy * vy);
        if (sp > {c(0)}) {{
            {real} phi = kd * dx / sp;
            {real} ap = phi < {c(1.0e-3)} ? {c(0.5)} - phi / {c(3)}
                      : (-expm1(-phi) / phi - exp(-phi)) / phi;
            co += (S * dx / (h[i] * sp) - ci * phi) * ap;
        }}
    }}
    cout[i] = fmin(fmax(co, {c(0)}), {c(1)} - p);
}}
'''
    return _kernel(text, n, view)


def outlet_bed_kernel(view, config, real):
    _, _, n, _, _ = _geom(config)
    c = literal(real)
    rock = bool(config["bedrock"])
    floor = "zn = fmax(zn, zb[i]);" if rock else ""
    text = f'''
extern "C" __global__ void fm_outlet_bed({real}* z{f", const {real}* zb" if rock else ""}) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n} || !$ctx.grid.is_active(i)$ || !$ctx.grid.can_out(i)$) return;
    {real} drop = fmax(({real})$ctx.OUTLET_SLOPE.get(i)$, {c(0)}) * ({real})$ctx.grid.DX.get(0)$;
    for (int k = 0; k < 4; ++k) {{
        if ($ctx.grid.neighbour(i, k)$ >= 0) continue;
        int o = $ctx.grid.neighbour(i, 3 - k)$;
        if (o < 0 || $ctx.grid.can_out(o)$) continue;
        {real} zn = z[o] - drop;
        {floor}
        z[i] = zn;
        break;
    }}
}}
'''
    return _kernel(text, n, view)


def commit_kernel(config):
    units = fe.n_units(config)
    text = f'''
extern "C" __global__ void fm_commit(double* sed_state, const double* clock) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    double dt = clock[{C_DT}];
    for (int u = 0; u < {units}; ++u) {{
        double* st = sed_state + u * {N_SED_STATE};
        st[{T_OUT}] = st[{T_ACC_OUT}];
        st[{T_IN}] = st[{T_ACC_IN}];
        st[{T_VOL_OUT}] += dt * st[{T_OUT}];
        st[{T_VOL_IN}] += dt * st[{T_IN}];
        st[{T_ACC_OUT}] = 0.0;
        st[{T_ACC_IN}] = 0.0;
    }}
}}
'''
    return Kernel(text, domain=1)


def step_factory(be, view, config):
    """The FuswProgram step, then the sediment kernels (module docstring)."""
    real = real_type(config)
    seq = fusw_step_factory(be, view, config)
    seq.add("fm_lines", lines_kernel(config))
    if has_rc(config):
        seq.add("fm_rc", rc_kernel(view, config, real))
    seq.add("fm_slope", slope_kernel(view, config, real))
    seq.add("fm_faces", faces_kernel(view, config, real))
    seq.add("fm_cell", cell_kernel(view, config, real))
    seq.add("fm_scale", scale_kernel(view, config, real))
    if has_rp(config):
        seq.add("fm_rp", rp_kernel(view, config, real))
    seq.add("fm_update", update_kernel(view, config, real))
    if config["outlet_bed"] == "slope":
        seq.add("fm_outlet_bed", outlet_bed_kernel(view, config, real))
    seq.add("fm_commit", commit_kernel(config))
    return seq


def flow_factory(be, view, config):
    """The FuswProgram step alone (bed and load frozen)."""
    return fusw_step_factory(be, view, config)
