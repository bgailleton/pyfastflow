"""Conservative CuPy local-inertia flood program on D4 or D8 grids.

``topology="D4"`` with the ``"bates"`` regulator keeps only the fixed bed,
depth, and two staggered cardinal flux grids: about 16 bytes per cell.
``topology="D8"`` additionally allocates the two unique diagonal link grids,
``qxy`` (south-east) and ``qyx`` (south-west), for about 24 bytes per cell.
The diffusive regulator modes allocate a second set of flux grids for the
provisional Bates update; D4 and D8 then use about 24 and 40 bytes per cell,
respectively. D4 never allocates diagonal grids.

All live-cell links are stored exactly once and contribute with opposite signs
to their two endpoints. D8 uses the requested regular-octagon convention:
every one of its eight links has width ``dx / 2``; cardinal and diagonal link
lengths are respectively ``dx`` and ``sqrt(2) * dx``. The depth control
volume remains ``dx * dx``.

``sparse=True`` launches the flux, regulator, inlet and depth kernels over
32x8-cell tiles and skips the inactive ones, for runs where few cells carry
water. A cell is live when it can change, or feed a link, on its own: depth
above ``min_flow_depth`` (or below ``min_depth``), non-zero rainfall, an inlet
or flux-mask cell, a top-row cell under ``top_inflow``, an outlet with a sink
or a depth constraint it does not satisfy, an edge outlet under
``boundary_flux``, or a non-active grid cell holding water. A tile is active
when it lies within ``TILE_MARGIN`` cells of a live cell. A link between two
non-live cells is zero, and a step moves liveness by at most one cell (two
with a regulator, which reads the parallel links), so refreshing the tiles
every ``TILE_MARGIN`` steps (``TILE_MARGIN / 2`` with a regulator) skips only
cells and links the dense update would leave unchanged: the result matches the
dense run. A tile leaving the active set has its own links zeroed. ``step(n)``
refreshes the tiles before its first step, so edits to ``h``, the masks or the
sources between calls are picked up; links edited by hand are not.
``active_tiles()`` returns the active fraction.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
from pyfastflow.core.model import Dim, Kernel, Model, Sequence
from pyfastflow.grid import make_grid_group, make_grid_parameters
from pyfastflow.grid._mask import GridMaskAccessor


TILE_W, TILE_H = 32, 8   # sparse tile, one 256-thread block
TILE_MARGIN = 8          # cells from a live cell kept active (<= TILE_H)


def _cupy_only(be) -> None:
    if be.name != "cupy":
        raise ArgumentError(f"InertialFloodProgram is cupy-only, got {be.name!r}")


def _NOOP(name):
    """An empty one-thread kernel, the stage of a feature that is off."""
    return Kernel(f'extern "C" __global__ void {name}() {{}}', domain=1)


def _diagonal_shape(config):
    """Allocate diagonal links only for the D8 recipe."""
    if config["topology"] == "D8":
        return (config["ny"], config["nx"])
    return (0, 0)


def _regulated_qx_shape(config):
    if config["regulator"] != "bates":
        return (config["ny"], config["nx"] + 1)
    return (0, 0)


def _regulated_qy_shape(config):
    if config["regulator"] != "bates":
        return (config["ny"] + 1, config["nx"])
    return (0, 0)


def _regulated_diagonal_shape(config):
    if config["regulator"] != "bates" and config["topology"] == "D8":
        return (config["ny"], config["nx"])
    return (0, 0)


def _inlet_cell_shape(config):
    """Per-cell inlet fields (mask + held depth); allocated only when inlet=True."""
    if config["inlet"]:
        return (config["ny"], config["nx"])
    return (0, 0)


def _inlet_qx_shape(config):
    if config["inlet"]:
        return (config["ny"], config["nx"] + 1)
    return (0, 0)


def _inlet_qy_shape(config):
    if config["inlet"]:
        return (config["ny"] + 1, config["nx"])
    return (0, 0)


def _tiles(config):
    """Sparse tile columns and rows."""
    return (-(-int(config["nx"]) // TILE_W), -(-int(config["ny"]) // TILE_H))


def _tile_shape(config):
    """One flag per tile, allocated only for the sparse recipe."""
    if config["sparse"]:
        tx, ty = _tiles(config)
        return (tx * ty,)
    return (0,)


def _launch(config):
    """Extra kernel argument, cell-index prologue and launch geometry.

    Dense: one thread per cell. Sparse: one block per tile, returning at
    once when ``tile_active`` is zero.
    """
    nx, ny = int(config["nx"]), int(config["ny"])
    n = nx * ny
    if not config["sparse"]:
        return ("", f'''int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;''', dict(domain=n))
    tx, ty = _tiles(config)
    return (", const unsigned char* tile_active", f'''if (!tile_active[blockIdx.x]) return;
            int tile_x = (blockIdx.x % {tx}) * {TILE_W} + threadIdx.x % {TILE_W};
            int tile_y = (blockIdx.x / {tx}) * {TILE_H} + threadIdx.x / {TILE_W};
            if (tile_x >= {nx} || tile_y >= {ny}) return;
            int i = tile_y * {nx} + tile_x;''',
            dict(domain=tx * ty * TILE_W * TILE_H, block=TILE_W * TILE_H))


def _reset_factory(be, view, config):
    nx, ny = int(config["nx"]), int(config["ny"])
    n = nx * ny
    nqx, nqy = ny * (nx + 1), (ny + 1) * nx
    diagonal = config["topology"] == "D8"
    args = ", float* qxy, float* qyx" if diagonal else ""
    clear_diagonal = f"if (i < {n}) qxy[i] = qyx[i] = 0.0f;" if diagonal else ""
    return Kernel(
        f'''extern "C" __global__ void inertial_reset(
                float* h, float* qx, float* qy{args}) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n}) h[i] = 0.0f;
            if (i < {nqx}) qx[i] = 0.0f;
            if (i < {nqy}) qy[i] = 0.0f;
            {clear_diagonal}
        }}''',
        domain=max(n, nqx, nqy),
    )


def _flux_factory(be, view, config):
    """Build the unfiltered Bates link update.

    Regulated variants write this provisional field to the existing ``*_reg``
    buffers.  A subsequent pass may smooth whole provisional link values, so
    the pressure-gradient and friction terms always remain a Bates update.
    """
    nx, ny = int(config["nx"]), int(config["ny"])
    n = nx * ny
    tile_arg, prologue, launch = _launch(config)
    d8 = config["topology"] == "D8"
    periodic_x = config["boundary"] == "periodic_EW"
    periodic_y = config["boundary"] == "periodic_NS"
    filtered = config["regulator"] != "bates"
    left_k, up_k = (3, 1) if d8 else (1, 0)
    q_type = "const float*" if filtered else "float*"
    diagonal_args = f", {q_type} qxy, {q_type} qyx" if d8 else ""
    regulated_args = (
        ", float* qx_reg, float* qy_reg"
        + (", float* qxy_reg, float* qyx_reg" if d8 else "")
        if filtered else ""
    )
    qx_out = "qx_reg" if filtered else "qx"
    qy_out = "qy_reg" if filtered else "qy"
    qxy_out = "qxy_reg" if filtered else "qxy"
    qyx_out = "qyx_reg" if filtered else "qyx"

    diagonal_update = f'''
            int se = $ctx.grid.neighbour(i, 7)$;
            if (se >= 0) {{
                float qxy_old = qxy[i];
                {qxy_out}[i] = inertial_update(qxy_old,
                    h[i], h[se], z[i], z[se],
                    dt, gravity, manning, froude_limit, transfer_fraction,
                    min_hflow, dx * 1.4142135623730951f, link_width, cell_area);
            }} else {{
                {qxy_out}[i] = ($ctx.grid.can_out(i)$ && (x == {nx - 1} || y == {ny - 1}))
                    ? boundary_flux : 0.0f;
            }}
            int sw = $ctx.grid.neighbour(i, 5)$;
            if (sw >= 0) {{
                float qyx_old = qyx[i];
                {qyx_out}[i] = inertial_update(qyx_old,
                    h[i], h[sw], z[i], z[sw],
                    dt, gravity, manning, froude_limit, transfer_fraction,
                    min_hflow, dx * 1.4142135623730951f, link_width, cell_area);
            }} else {{
                {qyx_out}[i] = ($ctx.grid.can_out(i)$ && (x == 0 || y == {ny - 1}))
                    ? boundary_flux : 0.0f;
            }}''' if d8 else ""
    inactive_clear = f"{qxy_out}[i] = {qyx_out}[i] = 0.0f;" if d8 else ""
    return Kernel(
        f'''__device__ __forceinline__ float inertial_update(
                float q_old, float h_a, float h_b,
                float z_a, float z_b,
                float dt, float gravity, float manning, float froude_limit,
                float transfer_fraction, float min_hflow, float link_length,
                float link_width, float cell_area) {{
            float hflow = 0.5f * (h_a + h_b);
            if (!(hflow > min_hflow)) return 0.0f;
            float slope = ((z_b + h_b) - (z_a + h_a)) / link_length;
            float h10_3 = hflow * hflow * hflow * cbrtf(hflow);
            float friction = 1.0f + gravity * hflow * dt * manning * manning
                * fabsf(q_old) / fmaxf(h10_3, 1.0e-12f);
            float q = (q_old - gravity * hflow * dt * slope) / friction;
            float q_froude = hflow * sqrtf(gravity * hflow) * froude_limit;
            q = fminf(fmaxf(q, -q_froude), q_froude);
            float donor_h = q >= 0.0f ? h_a : h_b;
            float q_transfer = transfer_fraction * donor_h * cell_area
                / (link_width * fmaxf(dt, 1.0e-12f));
            return fminf(fmaxf(q, -q_transfer), q_transfer);
        }}

        extern "C" __global__ void inertial_update_flux(
                const float* z, const float* h, {q_type} qx, {q_type} qy{diagonal_args}{regulated_args}{tile_arg}) {{
            {prologue}
            int x = i % {nx};
            int y = i / {nx};
            int fx = y * ({nx} + 1) + x;
            int fy = y * {nx} + x;
            if (!$ctx.grid.is_active(i)$) {{
                {qx_out}[fx] = {qy_out}[fy] = 0.0f;
                if (x == {nx - 1}) {qx_out}[fx + 1] = 0.0f;
                if (y == {ny - 1}) {qy_out}[fy + {nx}] = 0.0f;
                {inactive_clear}
                return;
            }}
            float dt = $ctx.dt.get(0)$;
            float gravity = $ctx.gravity.get(0)$;
            float manning = $ctx.manning.get(0)$;
            float froude_limit = $ctx.froude_limit.get(0)$;
            float transfer_fraction = $ctx.transfer_fraction.get(0)$;
            float min_hflow = $ctx.min_flow_depth.get(0)$;
            float boundary_flux = $ctx.boundary_flux.get(0)$;
            float dx = $ctx.grid.DX.get(0)$;
            float link_width = dx * {"0.5f" if d8 else "1.0f"};
            float cell_area = dx * dx;

            int west = $ctx.grid.neighbour(i, {left_k})$;
            if (west >= 0) {{
                float qx_old = qx[fx];
                {qx_out}[fx] = inertial_update(qx_old,
                    h[west], h[i], z[west], z[i],
                    dt, gravity, manning, froude_limit, transfer_fraction,
                    min_hflow, dx, link_width, cell_area);
            }} else {{
                {qx_out}[fx] = (x == 0 && $ctx.grid.can_out(i)$) ? -boundary_flux : 0.0f;
            }}
            if (x == {nx - 1}) {{
                {qx_out}[fx + 1] = {"0.0f" if periodic_x else "($ctx.grid.can_out(i)$ ? boundary_flux : 0.0f)"};
            }}

            int north = $ctx.grid.neighbour(i, {up_k})$;
            if (north >= 0) {{
                float qy_old = qy[fy];
                {qy_out}[fy] = inertial_update(qy_old,
                    h[north], h[i], z[north], z[i],
                    dt, gravity, manning, froude_limit, transfer_fraction,
                    min_hflow, dx, link_width, cell_area);
            }} else {{
                {qy_out}[fy] = (y == 0 && $ctx.grid.can_out(i)$) ? -boundary_flux : 0.0f;
            }}
            if (y == {ny - 1}) {{
                {qy_out}[fy + {nx}] = {"0.0f" if periodic_y else "($ctx.grid.can_out(i)$ ? boundary_flux : 0.0f)"};
            }}
            {diagonal_update}
        }}''',
        **launch, grid=view["grid"],
    )


def _regulate_flux_factory(be, view, config):
    """Optionally filter complete provisional link fluxes before continuity.

    ``q_upwind``/``q_centered`` weight the provisional link against its two
    parallel neighbours with one fixed ``regulator_theta`` (de Almeida et al.,
    2012). ``s_upwind``/``s_centered`` keep the same upwind/centered
    construction but replace that fixed weight with the per-interface adaptive
    factor ``theta = 1 - (dt / link_length) * min(|q| / hflow,
    sqrt(gravity * hflow))``, clamped to ``[0, 1]``, where ``hflow`` is the
    interface flow depth and ``q`` the provisional interface discharge
    (Sridharan et al., 2020).

    A parallel neighbour that is not a link (a closed edge, or an inactive
    cell on its far side) is replaced by the link itself, so walls do not
    damp the links next to them.

    Author: B.G (11/2026)
    """
    if config["regulator"] == "bates":
        return _NOOP("inertial_regulate_flux")
    nx, ny = int(config["nx"]), int(config["ny"])
    n = nx * ny
    tile_arg, prologue, launch = _launch(config)
    d8 = config["topology"] == "D8"
    periodic_x = config["boundary"] == "periodic_EW"
    periodic_y = config["boundary"] == "periodic_NS"
    regulator_mode = {"q_upwind": 1, "q_centered": 2,
                      "s_upwind": 1, "s_centered": 2}[config["regulator"]]
    adaptive = config["regulator"] in ("s_upwind", "s_centered")
    diag = "1.4142135623730951f"

    # s-schemes: adaptive per-interface theta from the local hydraulic state;
    # q-schemes: one fixed, clamped regulator_theta reused at every face.
    theta_helper = (f'''__device__ __forceinline__ float inertial_theta(
                float q, float hflow, float dt, float gravity, float link_length) {{
            if (!(hflow > 0.0f)) return 1.0f;
            float velocity = fabsf(q) / hflow;
            float celerity = sqrtf(gravity * hflow);
            float th = 1.0f - (dt / link_length) * fminf(velocity, celerity);
            return fminf(fmaxf(th, 0.0f), 1.0f);
        }}

        ''' if adaptive else "")
    h_arg = ", const float* h" if adaptive else ""
    if adaptive:
        theta_setup = ("float dt = $ctx.dt.get(0)$;\n"
                       "            float gravity = $ctx.gravity.get(0)$;\n"
                       "            float dx = $ctx.grid.DX.get(0)$;")
        theta_x = "inertial_theta(qx_reg[fx], 0.5f * (h[west] + h[i]), dt, gravity, dx)"
        theta_y = "inertial_theta(qy_reg[fy], 0.5f * (h[north] + h[i]), dt, gravity, dx)"
        theta_xy = f"inertial_theta(qxy_reg[i], 0.5f * (h[i] + h[se]), dt, gravity, dx * {diag})"
        theta_yx = f"inertial_theta(qyx_reg[i], 0.5f * (h[i] + h[sw]), dt, gravity, dx * {diag})"
    else:
        theta_setup = "float theta = fminf(fmaxf($ctx.regulator_theta.get(0)$, 0.0f), 1.0f);"
        theta_x = theta_y = theta_xy = theta_yx = "theta"

    diagonal_args = ", float* qxy, float* qyx, const float* qxy_reg, const float* qyx_reg" if d8 else ""
    diagonal_update = f'''
            int se = $ctx.grid.neighbour(i, 7)$;
            int nw = $ctx.grid.neighbour(i, 0)$;
            int sese = se >= 0 ? $ctx.grid.neighbour(se, 7)$ : -1;
            qxy[i] = se >= 0
                ? inertial_filter(qxy_reg[i],
                    inertial_link(nw) ? qxy_reg[nw] : qxy_reg[i],
                    inertial_link(sese) ? qxy_reg[se] : qxy_reg[i],
                    {theta_xy}, {regulator_mode})
                : qxy_reg[i];
            int sw = $ctx.grid.neighbour(i, 5)$;
            int ne = $ctx.grid.neighbour(i, 2)$;
            int swsw = sw >= 0 ? $ctx.grid.neighbour(sw, 5)$ : -1;
            qyx[i] = sw >= 0
                ? inertial_filter(qyx_reg[i],
                    inertial_link(ne) ? qyx_reg[ne] : qyx_reg[i],
                    inertial_link(swsw) ? qyx_reg[sw] : qyx_reg[i],
                    {theta_yx}, {regulator_mode})
                : qyx_reg[i];''' if d8 else ""
    inactive_clear = "qxy[i] = qyx[i] = 0.0f;" if d8 else ""
    return Kernel(
        f'''__device__ __forceinline__ float inertial_filter(
                float q, float q_previous, float q_next, float theta,
                int regulator_mode) {{
            float neighbour_q = regulator_mode == 1
                ? (q >= 0.0f ? q_previous : q_next)
                : 0.5f * (q_previous + q_next);
            return theta * q + (1.0f - theta) * neighbour_q;
        }}

        // Whether the far cell j of a parallel link exists and is active,
        // i.e. whether that parallel link is a link at all.
        #define inertial_link(j) ((j) >= 0 && $ctx.grid.is_active(j)$)

        {theta_helper}extern "C" __global__ void inertial_regulate_flux(
                float* qx, float* qy, const float* qx_reg, const float* qy_reg{diagonal_args}{h_arg}{tile_arg}) {{
            {prologue}
            int x = i % {nx};
            int y = i / {nx};
            int fx = y * ({nx} + 1) + x;
            int fy = y * {nx} + x;
            if (!$ctx.grid.is_active(i)$) {{
                qx[fx] = qy[fy] = 0.0f;
                if (x == {nx - 1}) qx[fx + 1] = 0.0f;
                if (y == {ny - 1}) qy[fy + {nx}] = 0.0f;
                {inactive_clear}
                return;
            }}
            {theta_setup}
            int west = $ctx.grid.neighbour(i, {3 if d8 else 1})$;
            int west2 = west >= 0 ? $ctx.grid.neighbour(west, {3 if d8 else 1})$ : -1;
            int east = $ctx.grid.neighbour(i, {4 if d8 else 2})$;
            qx[fx] = west >= 0
                ? inertial_filter(qx_reg[fx],
                    inertial_link(west2)
                        ? qx_reg[x > 0 ? fx - 1 : ({int(periodic_x)} ? fx + {nx - 1} : fx)]
                        : qx_reg[fx],
                    inertial_link(east)
                        ? qx_reg[x < {nx - 1} ? fx + 1 : ({int(periodic_x)} ? y * ({nx} + 1) : fx + 1)]
                        : qx_reg[fx],
                    {theta_x}, {regulator_mode})
                : qx_reg[fx];
            if (x == {nx - 1}) qx[fx + 1] = qx_reg[fx + 1];

            int north = $ctx.grid.neighbour(i, {1 if d8 else 0})$;
            int north2 = north >= 0 ? $ctx.grid.neighbour(north, {1 if d8 else 0})$ : -1;
            int south = $ctx.grid.neighbour(i, {6 if d8 else 3})$;
            qy[fy] = north >= 0
                ? inertial_filter(qy_reg[fy],
                    inertial_link(north2)
                        ? qy_reg[y > 0 ? fy - {nx} : ({int(periodic_y)} ? ({ny - 1}) * {nx} + x : fy)]
                        : qy_reg[fy],
                    inertial_link(south)
                        ? qy_reg[y < {ny - 1} ? fy + {nx} : ({int(periodic_y)} ? x : fy + {nx})]
                        : qy_reg[fy],
                    {theta_y}, {regulator_mode})
                : qy_reg[fy];
            if (y == {ny - 1}) qy[fy + {nx}] = qy_reg[fy + {nx}];
            {diagonal_update}
        }}''',
        **launch, grid=view["grid"],
    )


def _depth_factory(be, view, config):
    nx, ny = int(config["nx"]), int(config["ny"])
    n = nx * ny
    tile_arg, prologue, launch = _launch(config)
    d8 = config["topology"] == "D8"
    periodic_x = config["boundary"] == "periodic_EW"
    periodic_y = config["boundary"] == "periodic_NS"
    outlet_depth = config["outlet_depth"]
    outlet_sink = (
        "" if outlet_depth is not None else
        "h_new -= dt * $ctx.outlet_discharge.get(0)$ / (dx * dx);"
    )
    outlet_constraint = (
        f"if ($ctx.grid.can_out(i)$) h[i] = {float(outlet_depth):.9e}f;"
        if outlet_depth is not None else ""
    )
    diagonal_args = ", const float* qxy, const float* qyx" if d8 else ""
    inlet = config["inlet"]
    inlet_args = ", const float* inlet_mask, const float* inlet_depth" if inlet else ""
    # a band (inlet) cell is a prescribed boundary: its depth is HELD at the
    # parent's value, so it never runs the continuity update (its faces are the
    # fixed-flux inlet, stamped by inertial_apply_inlet).
    inlet_hold = ("if (inlet_mask[i] != 0.0f) { h[i] = inlet_depth[i]; return; }"
                  if inlet else "")
    diagonal_flux = '''
            int nw = $ctx.grid.neighbour(i, 0)$;
            int ne = $ctx.grid.neighbour(i, 2)$;
            float q_nw = nw >= 0 ? qxy[nw] : 0.0f;
            float q_ne = ne >= 0 ? qyx[ne] : 0.0f;
            divergence += 0.5f * dx * (q_nw + q_ne - qxy[i] - qyx[i]);''' if d8 else ""
    return Kernel(
        f'''extern "C" __global__ void inertial_update_depth(
                float* h, const float* qx, const float* qy{diagonal_args}{inlet_args}{tile_arg}) {{
            {prologue}
            if (!$ctx.grid.is_active(i)$) {{
                h[i] = 0.0f;
                return;
            }}
            {inlet_hold}
            int x = i % {nx};
            int y = i / {nx};
            float dx = $ctx.grid.DX.get(0)$;
            float q_w = qx[y * ({nx} + 1) + x];
            float q_e = (x == {nx - 1} && {int(periodic_x)})
                ? qx[y * ({nx} + 1)] : qx[y * ({nx} + 1) + x + 1];
            float q_n = qy[y * {nx} + x];
            float q_s = (y == {ny - 1} && {int(periodic_y)})
                ? qy[x] : qy[(y + 1) * {nx} + x];
            float divergence = dx * (q_w - q_e + q_n - q_s);
            {diagonal_flux}
            float dt = $ctx.dt.get(0)$;
            float h_new = h[i] + dt * (divergence / (dx * dx))
                + dt * $ctx.rainfall.get(i)$;
            if (y == 0) {{
                h_new += dt * $ctx.top_inflow.get(0)$ / (dx * dx);
            }}
            if ($ctx.grid.can_out(i)$) {{
                {outlet_sink}
            }}
            h[i] = fmaxf(h_new, $ctx.min_depth.get(0)$);
            {outlet_constraint}
        }}''',
        **launch, grid=view["grid"],
    )


def _apply_inlet_factory(be, view, config):
    """Stamp the prescribed inlet fluxes onto every face touching a band (inlet)
    cell, AFTER the flux + regulator passes and BEFORE continuity, so the depth
    update sees exactly the parent's qx/qy across the band. No-op when inlet is
    off. This is the per-face fixed-flux inlet BC: a band cell contributes its
    parent-computed momentum to the child, nothing else."""
    if not config["inlet"]:
        return _NOOP("inertial_apply_inlet")
    nx, ny = int(config["nx"]), int(config["ny"])
    n = nx * ny
    tile_arg, prologue, launch = _launch(config)
    d8 = config["topology"] == "D8"
    left_k, up_k = (3, 1) if d8 else (1, 0)
    return Kernel(
        f'''extern "C" __global__ void inertial_apply_inlet(
                float* qx, float* qy, const float* qx_fix, const float* qy_fix,
                const float* inlet_mask, const float* flux_mask{tile_arg}) {{
            {prologue}
            if (!$ctx.grid.is_active(i)$) return;
            int x = i % {nx};
            int y = i / {nx};
            int fx = y * ({nx} + 1) + x;
            int fy = y * {nx} + x;
            // a face is stamped if either side is a prescribed-flux cell -- band
            // (inlet_mask, depth also HELD) or lateral source (flux_mask, depth
            // FREE to relax from its Manning seed).
            bool me = inlet_mask[i] != 0.0f || flux_mask[i] != 0.0f;
            int west = $ctx.grid.neighbour(i, {left_k})$;
            bool wbc = west >= 0 && (inlet_mask[west] != 0.0f || flux_mask[west] != 0.0f);
            if (me || wbc) qx[fx] = qx_fix[fx];
            if (me && x == {nx - 1}) qx[fx + 1] = qx_fix[fx + 1];
            int north = $ctx.grid.neighbour(i, {up_k})$;
            bool nbc = north >= 0 && (inlet_mask[north] != 0.0f || flux_mask[north] != 0.0f);
            if (me || nbc) qy[fy] = qy_fix[fy];
            if (me && y == {ny - 1}) qy[fy + {nx}] = qy_fix[fy + {nx}];
        }}''',
        **launch, grid=view["grid"],
    )


def _flag_tiles_factory(be, view, config):
    """Write ``tile_live``: 1 for a tile holding a live cell (see module
    docstring). Scans every tile. No-op unless sparse.

    Author: B.G (11/2026)
    """
    if not config["sparse"]:
        return _NOOP("inertial_flag_tiles")
    nx, ny = int(config["nx"]), int(config["ny"])
    tx, ty = _tiles(config)
    inlet = config["inlet"]
    inlet_args = ", const float* inlet_mask, const float* flux_mask" if inlet else ""
    inlet_live = ("\n                    || inlet_mask[i] != 0.0f || flux_mask[i] != 0.0f"
                  if inlet else "")
    outlet_depth = config["outlet_depth"]
    outlet_live = (f"hi != {float(outlet_depth):.9e}f" if outlet_depth is not None
                   else "$ctx.outlet_discharge.get(0)$ != 0.0f")
    return Kernel(
        f'''extern "C" __global__ void inertial_flag_tiles(
                const float* h{inlet_args}, unsigned char* tile_live) {{
            int x = (blockIdx.x % {tx}) * {TILE_W} + threadIdx.x % {TILE_W};
            int y = (blockIdx.x / {tx}) * {TILE_H} + threadIdx.x / {TILE_W};
            int live = 0;
            if (x < {nx} && y < {ny}) {{
                int i = y * {nx} + x;
                float hi = h[i];
                if (!$ctx.grid.is_active(i)$) {{
                    live = hi != 0.0f;
                }} else {{
                    bool out = $ctx.grid.can_out(i)$;
                    bool edge = x == 0 || x == {nx - 1} || y == 0 || y == {ny - 1};
                    live = hi > $ctx.min_flow_depth.get(0)$
                        || hi < $ctx.min_depth.get(0)$
                        || $ctx.rainfall.get(i)$ != 0.0f
                        || (y == 0 && $ctx.top_inflow.get(0)$ != 0.0f)
                        || (out && ({outlet_live}))
                        || (out && edge && $ctx.boundary_flux.get(0)$ != 0.0f){inlet_live};
                }}
            }}
            live = __syncthreads_or(live);
            if (threadIdx.x == 0) tile_live[blockIdx.x] = (unsigned char)(live != 0);
        }}''',
        domain=tx * ty * TILE_W * TILE_H, block=TILE_W * TILE_H,
        grid=view["grid"],
    )


def _dilate_tiles_factory(be, view, config):
    """Write ``tile_active``: 1 for a tile within ``TILE_MARGIN`` cells of a
    live tile (wrapping on periodic edges). A tile going from active to
    inactive zeroes the links its cells own (west, north, the east/south
    domain-edge links, the diagonals and the provisional copies). No-op
    unless sparse.

    Author: B.G (11/2026)
    """
    if not config["sparse"]:
        return _NOOP("inertial_dilate_tiles")
    nx, ny = int(config["nx"]), int(config["ny"])
    tx, ty = _tiles(config)
    d8 = config["topology"] == "D8"
    filtered = config["regulator"] != "bates"
    periodic_x = int(config["boundary"] == "periodic_EW")
    periodic_y = int(config["boundary"] == "periodic_NS")
    links = ["qx", "qy"] + (["qxy", "qyx"] if d8 else [])
    if filtered:
        links += [f"{name}_reg" for name in links]
    args = "".join(f", float* {name}" for name in links)
    clear = []
    for name in links:
        if name.startswith("qx") and not name.startswith("qxy"):
            clear.append(f"{name}[fx] = 0.0f; if (x == {nx - 1}) {name}[fx + 1] = 0.0f;")
        elif name.startswith("qy") and not name.startswith("qyx"):
            clear.append(f"{name}[i] = 0.0f; if (y == {ny - 1}) {name}[i + {nx}] = 0.0f;")
        else:
            clear.append(f"{name}[i] = 0.0f;")
    clear = "\n                    ".join(clear)
    m = TILE_MARGIN
    return Kernel(
        f'''extern "C" __global__ void inertial_dilate_tiles(
                const unsigned char* tile_live, unsigned char* tile_active{args}) {{
            __shared__ int keep;
            int tile = blockIdx.x;
            int col = tile % {tx};
            int row = tile / {tx};
            if (threadIdx.x == 0) {{
                int cols[{2 * m + 1}], rows[{2 * m + 1}];
                int ncols = 0, nrows = 0;
                int x0 = col * {TILE_W}, x1 = min(x0 + {TILE_W - 1}, {nx - 1});
                for (int c = x0 - {m}; c <= x1 + {m}; ++c) {{
                    if (c > x0 && c <= x1) continue;
                    int cc = c;
                    if (cc < 0 || cc >= {nx}) {{
                        if (!{periodic_x}) continue;
                        cc = ((cc % {nx}) + {nx}) % {nx};
                    }}
                    int t = cc / {TILE_W};
                    if (ncols == 0 || cols[ncols - 1] != t) cols[ncols++] = t;
                }}
                int y0 = row * {TILE_H}, y1 = min(y0 + {TILE_H - 1}, {ny - 1});
                for (int r = y0 - {m}; r <= y1 + {m}; ++r) {{
                    if (r > y0 && r <= y1) continue;
                    int rr = r;
                    if (rr < 0 || rr >= {ny}) {{
                        if (!{periodic_y}) continue;
                        rr = ((rr % {ny}) + {ny}) % {ny};
                    }}
                    int t = rr / {TILE_H};
                    if (nrows == 0 || rows[nrows - 1] != t) rows[nrows++] = t;
                }}
                int any = 0;
                for (int a = 0; a < nrows && !any; ++a)
                    for (int b = 0; b < ncols && !any; ++b)
                        any = tile_live[rows[a] * {tx} + cols[b]] != 0;
                keep = any;
            }}
            __syncthreads();
            if (tile_active[tile] && !keep) {{
                int x = col * {TILE_W} + threadIdx.x % {TILE_W};
                int y = row * {TILE_H} + threadIdx.x / {TILE_W};
                if (x < {nx} && y < {ny}) {{
                    int i = y * {nx} + x;
                    int fx = y * ({nx} + 1) + x;
                    {clear}
                }}
            }}
            __syncthreads();
            if (threadIdx.x == 0) tile_active[tile] = (unsigned char)keep;
        }}''',
        domain=tx * ty * TILE_W * TILE_H, block=TILE_W * TILE_H,
    )


def _step_factory(be, view, config):
    """Flux, regulator, inlet stamp, depth (the regulator and the stamp are empty kernels when off)."""
    seq = Sequence()
    for name, factory in (("update_flux", _flux_factory), ("regulate_flux", _regulate_flux_factory),
                          ("apply_inlet", _apply_inlet_factory), ("update_depth", _depth_factory)):
        seq.add(name, factory(be, view, config))
    return seq


def _grid_structure(be, *, topology, boundary, outlet, nodata, **_):
    _cupy_only(be)
    return make_grid_group(be, topology=topology, boundary=boundary,
                                 outlet=outlet, nodata=nodata)


def _grid_parameters(be, pool, *, nx, ny, dx, topology, outlet, nodata, **_):
    if float(dx) <= 0.0:
        raise ArgumentError("InertialFloodProgram requires dx > 0")
    return make_grid_parameters(be, pool, nx, ny, dx, topology=topology,
                                outlet=outlet, nodata=nodata)


class InertialFloodProgram(Model):
    """Compact D4/D8 local-inertia flood program for CuPy.

    ``boundary``, ``outlet``, and ``nodata`` use the shared grid conventions.
    ``outlet_depth`` is an optional constant Dirichlet water depth applied to
    every grid outlet, whether outlets are edge-derived or mask-defined.
    ``regulator`` selects whether the complete provisional Bates flux is
    spatially filtered before the continuity step. ``"q_upwind"`` takes its
    neighbour from the upstream parallel link; ``"q_centered"`` averages both
    parallel links. ``regulator_theta`` is the provisional-flux weight, so
    one exactly recovers Bates at one and lower values add more diffusion.
    ``"s_upwind"``/``"s_centered"`` reuse those two constructions but replace
    ``regulator_theta`` with an adaptive per-interface weight derived from the
    local flow depth and discharge (Sridharan et al., 2020); ``regulator_theta``
    is then unused.
    ``boundary_flux`` is a uniform outward unit discharge on eligible normal
    grid-edge links. ``outlet_discharge`` is an optional per-outlet-cell
    external sink in m3/s, useful for interior cells selected by
    ``outlet='mask'``. ``top_inflow`` is a uniform m3/s source applied only
    to active cells in the top row. All three are zero by default.
    ``sparse`` skips tiles without water (see the module docstring); the
    result matches the dense run. ``inlet`` adds per-face fixed-flux inlet
    fields: band cells (``inlet_mask``) hold their depth (``inlet_depth``)
    and every face touching a band or ``flux_mask`` cell carries the
    prescribed ``qx_fix`` / ``qy_fix``.

    Author: B.G (11/2026)
    """

    @classmethod
    def declare(cls, d):
        d.dim("ny").dim("nx")
        d.config("ny").config("nx").config("dx", default=1.0)
        d.config("topology", choices=("D4", "D8"), default="D4")
        d.config("boundary", choices=("normal", "periodic_EW", "periodic_NS"), default="normal")
        d.config("outlet", choices=("edge", "mask"), default="edge")
        d.config("nodata", choices=(False, True), default=False)
        d.config("outlet_depth", default=None)
        d.config("regulator", choices=("bates", "q_upwind", "q_centered", "s_upwind", "s_centered"),
                 default="bates")
        d.config("inlet", choices=(False, True), default=False)
        d.config("sparse", choices=(False, True), default=False)

        shape = (Dim("ny"), Dim("nx"))
        d.param("dt", "scalar", "f32", value=1.0e-3)
        d.param("rainfall", "auto", "f32", value=0.0, shape=shape)
        for name, value in (("manning", 0.033), ("gravity", 9.81), ("froude_limit", 1.0),
                            ("transfer_fraction", 0.2), ("regulator_theta", 0.9),
                            ("min_flow_depth", 1.0e-4), ("min_depth", 0.0),
                            ("boundary_flux", 0.0), ("outlet_discharge", 0.0), ("top_inflow", 0.0)):
            d.param(name, "scalar", "f32", value=value)

        d.data("z", "f32", shape, role="input", shape_source=True)
        d.data("h", "f32", shape, role="state")
        d.data("qx", "f32", (Dim("ny"), Dim("nx") + 1), role="state")
        d.data("qy", "f32", (Dim("ny") + 1, Dim("nx")), role="state")
        d.data("qxy", "f32", _diagonal_shape, role="state")
        d.data("qyx", "f32", _diagonal_shape, role="state")
        d.data("qx_reg", "f32", _regulated_qx_shape, role="internal")
        d.data("qy_reg", "f32", _regulated_qy_shape, role="internal")
        d.data("qxy_reg", "f32", _regulated_diagonal_shape, role="internal")
        d.data("qyx_reg", "f32", _regulated_diagonal_shape, role="internal")
        # inlet fields (allocated only when inlet=True): band mask, held depth,
        # prescribed staggered face fluxes, and the lateral-source mask (faces
        # stamped like the band, depth free to relax from its Manning seed).
        d.data("inlet_mask", "f32", _inlet_cell_shape, role="input")
        d.data("inlet_depth", "f32", _inlet_cell_shape, role="input")
        d.data("qx_fix", "f32", _inlet_qx_shape, role="input")
        d.data("qy_fix", "f32", _inlet_qy_shape, role="input")
        d.data("flux_mask", "f32", _inlet_cell_shape, role="input")
        d.data("tile_live", "u8", _tile_shape, role="internal")
        d.data("tile_active", "u8", _tile_shape, role="internal")

        d.group("grid", _grid_structure, _grid_parameters)
        d.sequence("reset", _reset_factory)
        d.sequence("_flag_tiles", _flag_tiles_factory)
        d.sequence("_dilate_tiles", _dilate_tiles_factory)
        d.sequence("_step", _step_factory)

    outlet_mask = property(lambda self: GridMaskAccessor(self, "OUTLET_MASK", "outlet='mask'"))
    nodata_mask = property(lambda self: GridMaskAccessor(self, "NODATA_MASK", "nodata=True"))

    def refresh_tiles(self):
        """Recompute the active tiles from the current state (sparse only)."""
        if not getattr(self, "_tiles_ready", False):
            # every tile counts as active once, so the first refresh zeroes
            # the links of the tiles it leaves inactive
            self._handle("tile_active").array.fill(1)
            self._tiles_ready = True
        self._flag_tiles()
        self._dilate_tiles()

    def step(self, n=1):
        """Advance ``n`` steps. Sparse: refresh the tiles before the first
        step, then every ``TILE_MARGIN`` steps (half with a regulator)."""
        if not self.sparse:
            return self._step(n)
        every = TILE_MARGIN // (1 if self.regulator == "bates" else 2)
        for k in range(max(0, int(n))):
            if k % every == 0:
                self.refresh_tiles()
            self._step()

    def active_tiles(self):
        """Fraction of active tiles after the last refresh (sparse only)."""
        if not self.sparse:
            raise ArgumentError("active_tiles() requires sparse=True")
        return float(self._handle("tile_active").array.mean())


def build_inertial_flood_program() -> type:
    """The InertialFloodProgram class."""
    return InertialFloodProgram


__all__ = ["InertialFloodProgram", "build_inertial_flood_program"]
