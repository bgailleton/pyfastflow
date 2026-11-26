"""Local-inertia flood solver on a D4 quadtree (CuPy only).

The scheme of :mod:`pyfastflow.flood.inertial`: the semi-implicit Bates update
of the link discharges, limited by the Froude number and by the water the donor
leaf holds, an optional regulator of the provisional discharges, then
continuity.

State: depth per leaf, and ``Q`` per directed link in ``ADJ`` order, the volume
per time leaving the row's leaf through that whole face. A link's two entries
are opposite. A face has width ``min(dx_i, dx_j)`` and its head gradient runs
over ``(dx_i + dx_j) / 2``; both leaves of a link evaluate it at one call site,
west or north leaf first, so they get the same bits. The donor limit
``transfer_fraction h dx_donor / dt`` per unit width lets a side of the donor
give the same share of its water with one face or two. Refining moves ``Q`` with
``transfer.FaceDischarge``, which keeps the divergence of kept leaves.

Regulators weigh a link against the mean unit discharge on the outer sides of
its two leaves, or against itself where such a side has no link.

Domain edges are walls, unless the leaf is an outlet: ``outlet_depth`` holds its
depth, ``boundary_flux`` draws a unit discharge through its edge faces and
``outlet_discharge`` removes m3/s from it. With none of them set an outlet keeps
its water. ``time_step="cfl"`` takes dt = min(dt_max, cfl / max(sqrt(g h) / dx))
over each leaf and its neighbours, ``"fixed"`` takes ``dt``. Rain is uniform.

No-data leaves hold no water and take no rain; a link touching one carries
nothing, its side acting as a domain edge. A no-data leaf is one with no valid
cell, so a coarse leaf straddling the footprint is active as a whole until it is
refined.

A regulator can take more water from a leaf than it holds; the depth floor then
adds the difference, and :meth:`QuadtreeInertial.cut` returns that volume.
``q_upwind`` and ``q_centered`` do this on a refined tree.

Author: B.G (11/2026)
"""


from pyfastflow.core.model import Dim, Helper, Kernel, Sequence
from pyfastflow.flood.fusw._common import PRECISIONS, literal, warp_reduce
from pyfastflow.flood.mesh import MeshFlood, TreeGeometry
from pyfastflow.quadtree import transfer

SHAPE = (Dim("ny"), Dim("nx"))
REGULATORS = ("bates", "q_upwind", "q_centered", "s_upwind", "s_centered")
C_TIME, C_DT = range(2)
K_RATE, K_STEP = range(2)
B_OUT, B_CUT = range(2)


def _real(config):
    return PRECISIONS[config["precision"]]


def _extent(config):
    return int(config["nx"]) * int(config["ny"])


def _kernel(text, config, bundles):
    return Kernel(text, domain=_extent(config), grid=bundles["grid"])


def _closed(config, i, j):
    """Device condition: the link i-j touches a no-data leaf. False without a mask."""
    if not config["tree"]._has_nodata:
        return "false"
    return f"($ctx.grid.nodata({i})$ || $ctx.grid.nodata({j})$)"


def _rate_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    return _kernel(warp_reduce(real) + f'''
extern "C" __global__ void ti_rate(const {real}* h, unsigned int* control) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    {real} rate = {c(0)};
    if (i < $ctx.grid.n_leaves()$) {{
        {real} g = ({real})$ctx.gravity.get(0)$;
        {real} dxi = ({real})$ctx.grid.dx(i)$;
        {real} top = h[i];
        {real} d = dxi;
        unsigned int m = $ctx.grid.SLOTS.get(i)$;
        int p = $ctx.grid.PTR.get(i)$;
        for (int k = 0; k < 8; ++k) {{
            if (!((m >> k) & 1u)) continue;
            int j = $ctx.grid.ADJ.get(p)$;
            ++p;
            top = fmax(top, h[j]);
            d = fmin(d, ({real})$ctx.grid.dx(j)$);
        }}
        rate = sqrt(g * fmax(top, {c(0)})) / d;
    }}
    rate = fusw_warp_max(rate);
    if ((threadIdx.x & 31) == 0 && rate > {c(0)})
        atomicMax(&control[{K_RATE}], __float_as_uint((float)rate));
}}
''', config, bundles)


def _dt_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    if config["time_step"] == "fixed":
        body = f"clock[{C_DT}] = (double)$ctx.dt.get(0)$;"
    else:
        body = f'''{real} rate = ({real})__uint_as_float(control[{K_RATE}]);
    {real} cfl = ({real})$ctx.cfl.get(0)$;
    {real} top = ({real})$ctx.dt_max.get(0)$;
    if (top <= {c(0)}) top = cfl * ({real})$ctx.grid.DX0.get(0)$;
    clock[{C_DT}] = (double)(rate > {c(0)} ? fmin(top, cfl / rate) : top);'''
    return Kernel(f'''
extern "C" __global__ void ti_dt(double* clock, const unsigned int* control) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    {body}
}}
''', domain=1, grid=bundles["grid"])


def _flux_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    filtered = config["regulator"] != "bates"
    out = "Q_reg" if filtered else "Q"
    args = f"const {real}* Q, {real}* Q_reg" if filtered else f"{real}* Q"
    return _kernel(f'''
__device__ __forceinline__ {real} ti_update({real} q_old, {real} h_a, {real} h_b, {real} z_a, {real} z_b,
        {real} dt, {real} gravity, {real} manning, {real} froude_limit, {real} transfer_fraction,
        {real} min_hflow, {real} length, {real} dx_a, {real} dx_b) {{
    {real} hflow = {c(0.5)} * (h_a + h_b);
    if (!(hflow > min_hflow)) return {c(0)};
    {real} slope = ((z_b + h_b) - (z_a + h_a)) / length;
    {real} h10_3 = hflow * hflow * hflow * cbrt(hflow);
    {real} friction = {c(1)} + gravity * hflow * dt * manning * manning * fabs(q_old) / fmax(h10_3, {c(1e-12)});
    {real} q = (q_old - gravity * hflow * dt * slope) / friction;
    {real} q_froude = hflow * sqrt(gravity * hflow) * froude_limit;
    q = fmin(fmax(q, -q_froude), q_froude);
    {real} donor_h = q >= {c(0)} ? h_a : h_b;
    {real} donor_dx = q >= {c(0)} ? dx_a : dx_b;
    {real} q_transfer = transfer_fraction * donor_h * donor_dx / fmax(dt, {c(1e-12)});
    return fmin(fmax(q, -q_transfer), q_transfer);
}}

extern "C" __global__ void ti_flux(const {real}* z, const {real}* h, {args}, const double* clock) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()$) return;
    {real} dt = ({real})clock[{C_DT}];
    {real} gravity = ({real})$ctx.gravity.get(0)$;
    {real} manning = ({real})$ctx.manning.get(0)$;
    {real} froude_limit = ({real})$ctx.froude_limit.get(0)$;
    {real} transfer_fraction = ({real})$ctx.transfer_fraction.get(0)$;
    {real} min_hflow = ({real})$ctx.min_flow_depth.get(0)$;
    {real} dxi = ({real})$ctx.grid.dx(i)$;
    unsigned int m = $ctx.grid.SLOTS.get(i)$;
    int p = $ctx.grid.PTR.get(i)$;
    for (int k = 0; k < 8; ++k) {{
        if (!((m >> k) & 1u)) continue;
        int j = $ctx.grid.ADJ.get(p)$;
        if ({_closed(config, "i", "j")}) {{
            {out}[p] = {c(0)};
            ++p;
            continue;
        }}
        bool right = k >= 4;
        {real} s = right ? {c(1)} : {c(-1)};
        int a = right ? i : j, b = right ? j : i;
        {real} dxj = ({real})$ctx.grid.dx(j)$;
        {real} width = fmin(dxi, dxj);
        {real} length = {c(0.5)} * (dxi + dxj);
        {real} q = ti_update(s * Q[p] / width, h[a], h[b], z[a], z[b], dt, gravity, manning,
                             froude_limit, transfer_fraction, min_hflow, length,
                             right ? dxi : dxj, right ? dxj : dxi);
        {out}[p] = s * width * q;
        ++p;
    }}
}}
''', config, bundles)


def _regulate_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    upwind = config["regulator"] in ("q_upwind", "s_upwind")
    adaptive = config["regulator"] in ("s_upwind", "s_centered")
    if adaptive:
        theta = f'''{real} theta = {c(1)};
        {real} hflow = {c(0.5)} * (h[a] + h[b]);
        if (hflow > {c(0)}) {{
            theta = {c(1)} - (dt / length) * fmin(fabs(q) / hflow, sqrt(gravity * hflow));
            theta = fmin(fmax(theta, {c(0)}), {c(1)});
        }}'''
    else:
        theta = f"{real} theta = fmin(fmax(({real})$ctx.regulator_theta.get(0)$, {c(0)}), {c(1)});"
    neighbour = "q >= " + c(0) + " ? previous : next" if upwind else f"{c(0.5)} * (previous + next)"
    side = Helper(f'''
__device__ int ti_side(const {real}* Q_reg, int i, int sd, {real}* q) {{
    unsigned int m = $ctx.grid.SLOTS.get(i)$;
    int p = $ctx.grid.PTR.get(i)$ + __popc(m & ((1u << (2 * sd)) - 1u));
    {real} dxi = ({real})$ctx.grid.dx(i)$, total = {c(0)};
    int count = 0;
    for (int t = 0; t < 2; ++t) {{
        if (!((m >> (2 * sd + t)) & 1u)) continue;
        int j = $ctx.grid.ADJ.get(p)$;
        if ({_closed(config, "j", "j")}) {{
            ++p;
            continue;
        }}
        total += Q_reg[p] / fmin(dxi, ({real})$ctx.grid.dx(j)$);
        ++p;
        ++count;
    }}
    if (count > 0) *q = total / ({real})count;
    return count;
}}
''', grid=bundles["grid"])
    text = f'''
extern "C" __global__ void ti_regulate({real}* Q, const {real}* Q_reg, const {real}* h, const double* clock) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()$) return;
    {real} dt = ({real})clock[{C_DT}];
    {real} gravity = ({real})$ctx.gravity.get(0)$;
    {real} dxi = ({real})$ctx.grid.dx(i)$;
    unsigned int m = $ctx.grid.SLOTS.get(i)$;
    int p = $ctx.grid.PTR.get(i)$;
    for (int k = 0; k < 8; ++k) {{
        if (!((m >> k) & 1u)) continue;
        int j = $ctx.grid.ADJ.get(p)$;
        if ({_closed(config, "i", "j")}) {{
            Q[p] = {c(0)};
            ++p;
            continue;
        }}
        int sd = k >> 1;
        bool right = sd >= 2, xa = (sd == 1 || sd == 2);
        {real} s = right ? {c(1)} : {c(-1)};
        int a = right ? i : j, b = right ? j : i;
        {real} dxj = ({real})$ctx.grid.dx(j)$;
        {real} width = fmin(dxi, dxj), length = {c(0.5)} * (dxi + dxj);
        {real} q = s * Q_reg[p] / width;
        {real} outer;
        {real} previous = q, next = q;
        if ($ctx.side(Q_reg, a, xa ? 1 : 0, &outer)$ > 0) previous = -outer;
        if ($ctx.side(Q_reg, b, xa ? 2 : 3, &outer)$ > 0) next = outer;
        {theta}
        Q[p] = s * width * (theta * q + ({c(1)} - theta) * ({neighbour}));
        ++p;
    }}
}}
'''
    return Kernel(text, domain=_extent(config), grid=bundles["grid"], side=side)


def _depth_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    depth = config["outlet_depth"]
    hold = "" if depth is None else f'''
    if ($ctx.grid.can_out(i)$) {{
        out += (double)(h_new - {c(depth)}) * (double)area;
        h_new = {c(depth)};
    }}'''
    nodata = config["tree"]._has_nodata
    no_data = " || $ctx.grid.nodata(i)$" if nodata else ""
    closed_sides = "" if not nodata else f'''
                else for (int t = 0; t < 2; ++t) {{
                    int j = $ctx.grid.neighbour_raw(i, 2 * sd + t)$;
                    if (j >= 0 && $ctx.grid.nodata(j)$) drawn += unit * fmin(dx, ({real})$ctx.grid.dx(j)$);
                }}'''
    return _kernel(f'''
extern "C" __global__ void ti_depth({real}* h, const {real}* Q, const {real}* source, const double* clock, double* budget) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()${no_data}) return;
    {real} dt = ({real})clock[{C_DT}];
    {real} dx = ({real})$ctx.grid.dx(i)$;
    {real} area = dx * dx;
    {real} leaving = {c(0)};
    unsigned int m = $ctx.grid.SLOTS.get(i)$;
    int p = $ctx.grid.PTR.get(i)$;
    int count = __popc(m);
    for (int q = 0; q < count; ++q) leaving += Q[p + q];
    double out = 0.0;
    if ($ctx.grid.can_out(i)$) {{
        {real} drawn = ({real})$ctx.outlet_discharge.get(0)$;
        {real} unit = ({real})$ctx.boundary_flux.get(0)$;
        for (int sd = 0; sd < 4; ++sd)
            if (((m >> (2 * sd)) & 3u) == 0u) drawn += unit * dx;{closed_sides}
        leaving += drawn;
        out += (double)drawn * (double)dt;
    }}
    {real} h_new = h[i] + dt * ((source[i] - leaving) / area + ({real})$ctx.rainfall.get(0)$);
    {real} lowest = ({real})$ctx.min_depth.get(0)$;
    if (h_new < lowest) {{
        atomicAdd(&budget[{B_CUT}], (double)(h_new - lowest) * (double)area);
        h_new = lowest;
    }}{hold}
    if (out != 0.0) atomicAdd(&budget[{B_OUT}], out);
    h[i] = h_new;
}}
''', config, bundles)


def _finalize_kernel():
    return Kernel(f'''
extern "C" __global__ void ti_finalize(double* clock, unsigned int* control) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    clock[{C_TIME}] += clock[{C_DT}];
    control[{K_STEP}] += 1u;
    control[{K_RATE}] = 0u;
}}
''', domain=1)


def _velocity_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    return _kernel(f'''
extern "C" __global__ void ti_velocity(const {real}* h, const {real}* Q, {real}* u, {real}* v) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()$) return;
    {real} side[4] = {{{c(0)}, {c(0)}, {c(0)}, {c(0)}}};
    unsigned int m = $ctx.grid.SLOTS.get(i)$;
    int p = $ctx.grid.PTR.get(i)$;
    for (int k = 0; k < 8; ++k) {{
        if (!((m >> k) & 1u)) continue;
        side[k >> 1] += Q[p];
        ++p;
    }}
    {real} dx = ({real})$ctx.grid.dx(i)$;
    {real} wet = h[i] > {c(1e-6)} ? {c(0.5)} / (h[i] * dx) : {c(0)};
    u[i] = (side[2] - side[1]) * wet;
    v[i] = (side[3] - side[0]) * wet;
}}
''', config, bundles)


def _step_factory(be, bundles, config):
    seq = Sequence()
    if config["time_step"] == "cfl":
        seq.add("rate", _rate_kernel(bundles, config))
    seq.add("dt", _dt_kernel(bundles, config))
    seq.add("flux", _flux_kernel(bundles, config))
    if config["regulator"] != "bates":
        seq.add("regulate", _regulate_kernel(bundles, config))
    seq.add("depth", _depth_kernel(bundles, config))
    seq.add("finalize", _finalize_kernel())
    return seq


def _velocity_factory(be, bundles, config):
    return _velocity_kernel(bundles, config)


class QuadtreeInertial(MeshFlood):
    """Local-inertia solver on a tree refined from its own solution.

    A ``MeshFlood`` (``pyfastflow.flood.mesh``) on a ``TreeGeometry``: it
    builds its tree, ``tree``, from ``dem`` and the tree options and closes it
    with ``close()``; ``refine`` moves z, h, Q and the sources.
    ``h``, ``z`` and ``Q`` are device views; the parameters are attributes
    (``accessor(name)`` where a view hides one), the rain rate ``rain_rate``
    (m/s, ``set_rain``) and the program parameter ``rainfall``.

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
        Coarsest level of the tree; defaults to ``levels``.
    criterion : {"h", "q", "speed", "u", "v"} or sequence of them
        Quantity refined on, compared in absolute value, see
        :func:`pyfastflow.quadtree.condition_flags`. ``u`` and ``v`` are the
        leaf's mean face discharges over its depth; ``q`` is speed times depth.
    threshold : float or sequence
        A leaf is flagged for refinement at or above this value, on any quantity.
    coarsen_below : float or sequence, optional
        A leaf is flagged for coarsening below this value, on every quantity.
    refine_neighbours : bool, default=False
        Flag the face neighbours of a leaf at or above a threshold as well.
    capacity : int, optional
        Largest leaf count; defaults to half the finest raster.
    manning, cfl, dt, dt_max, time_step, regulator, regulator_theta, froude_limit,
    transfer_fraction, min_flow_depth, outlet_depth, boundary_flux, outlet_discharge, precision
        Solver settings, see the module docstring.
    outlet_mask : ndarray, optional
        Outlet cells for the tree; defaults to the domain edges.
        :func:`pyfastflow.quadtree.footprint_outlets` gives the footprint's edges.
    bed_percentile : float, optional
        A leaf's bed is this percentile of its finest cells. ``None``: their mean.
    nodata_mask : ndarray, optional
        Non-zero marks a no-data cell, as does a NaN in ``dem``.
    """

    geometry = TreeGeometry()
    zeroed = ("h", "u", "v", "Q", "Q_reg", "clock", "control", "budget")
    C_TIME, C_DT, K_STEP, B_OUT, B_CUT = C_TIME, C_DT, K_STEP, B_OUT, B_CUT

    @classmethod
    def declare(cls, d):
        super().declare(d)
        d.config("precision", choices=tuple(PRECISIONS), default="f32")
        d.config("regulator", choices=REGULATORS, default="bates")
        d.config("time_step", choices=("cfl", "fixed"), default="cfl")
        d.config("outlet_depth", default=None)
        for name, value in (("dt", 1.0e-3), ("rainfall", 0.0), ("manning", 0.033), ("gravity", 9.81),
                            ("froude_limit", 1.0), ("transfer_fraction", 0.2), ("regulator_theta", 0.9),
                            ("min_flow_depth", 1.0e-4), ("min_depth", 0.0), ("boundary_flux", 0.0),
                            ("outlet_discharge", 0.0), ("cfl", 0.5), ("dt_max", 0.0)):
            d.param(name, "scalar", "f32", value=value)
        dtype = lambda config: config["precision"]
        links = lambda config: (config["tree"].adj_capacity,)
        d.data("z", dtype, SHAPE, role="input", shape_source=True)
        d.data("source", dtype, SHAPE, role="input")
        for name in ("h", "u", "v"):
            d.data(name, dtype, SHAPE, role="state")
        d.data("Q", dtype, links, role="state")
        d.data("Q_reg", dtype, lambda c: links(c) if c["regulator"] != "bates" else (0,), role="internal")
        d.data("clock", "f64", (2,), role="internal")
        d.data("control", "u32", (2,), role="internal")
        d.data("budget", "f64", (2,), role="output")
        # What a tree update moves, in this order.
        d.transfer("tree", [("z", lambda f: f.bed), ("h", lambda f: transfer.Depth(f.z)),
                            ("Q", lambda f: transfer.FaceDischarge()), ("source", lambda f: f.source_map)])
        d.sequence("_step", _step_factory)
        d.sequence("_velocity", _velocity_factory)

    def __init__(self, be, dem, dx, rain, *, levels=5, max_level=None, criterion="h", threshold=0.05,
                 coarsen_below=None, refine_neighbours=False, capacity=None, manning=0.033, cfl=0.7, dt=1.0e-3, dt_max=0.0,
                 time_step="cfl", regulator="s_upwind", regulator_theta=0.9, froude_limit=1.0,
                 transfer_fraction=0.2, min_flow_depth=1.0e-4, outlet_depth=0.0, boundary_flux=0.0,
                 outlet_discharge=0.0, precision="f32", outlet_mask=None, nodata_mask=None, bed_percentile=None):
        super().__init__(
            be, dem, dx, rain, levels=levels, max_level=max_level, capacity=capacity, outlet_mask=outlet_mask,
            nodata_mask=nodata_mask, criterion=criterion, threshold=threshold, coarsen_below=coarsen_below,
            refine_neighbours=refine_neighbours, precision=precision, mesh={"bed_percentile": bed_percentile},
            config={"regulator": regulator, "time_step": time_step, "outlet_depth": outlet_depth},
            params={"manning": manning, "cfl": cfl, "dt": dt, "dt_max": dt_max, "regulator_theta": regulator_theta,
                    "froude_limit": froude_limit, "transfer_fraction": transfer_fraction,
                    "min_flow_depth": min_flow_depth, "boundary_flux": boundary_flux,
                    "outlet_discharge": outlet_discharge})

    @property
    def Q(self):
        """Volume per time out of the row's leaf per link, ``adj_capacity`` entries."""
        return self._field("Q")

    def velocity(self):
        """Return device arrays ``(u, v)`` per leaf, from the face discharges."""
        self._velocity()
        return self._field("u"), self._field("v")
