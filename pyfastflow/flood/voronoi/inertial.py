"""Local-inertia flood solver on a Voronoi grid (CuPy only).

The scheme of :mod:`pyfastflow.flood.inertial`: the semi-implicit Bates update
of the link discharges, limited by the Froude number and by the water the donor
cell holds, an optional regulator of the provisional discharges, then continuity.

State: depth per cell, and ``Q`` per directed link in ``ADJ`` order, the volume
per time leaving the row's cell through that face. A link's two entries are
opposite. A face has its own width and its head gradient runs over the distance
between the two sites; both cells of a link evaluate it at one call site, lower
index first, so they get the same bits.

The donor limit is ``transfer_fraction h scale_donor / dt`` per unit width, with
``scale = 4 area / perimeter``: whatever its faces, a cell gives at most
``4 transfer_fraction`` of its water per step.

A cell has no opposite side, so regulators weigh a link against its neighbours
through the unit discharge vector of each of its two cells,
``F = sum(Q (face midpoint - site)) / area``, the exact vector when the flow is
uniform: the discharge on the other side of a cell is ``2 F.n - q``, which is the
opposite face's on a square cell. A cell with a domain edge or a no-data
neighbour weighs the link against itself. The donor limit applies again to the
regulated discharge, since that value has no bound of its own.

Domain edges are walls, unless the cell is an outlet: ``outlet_depth`` holds its
depth, ``boundary_flux`` draws a unit discharge through its edge faces and
``outlet_discharge`` removes m3/s from it. With none of them set an outlet keeps
its water. ``time_step="cfl"`` takes dt = min(dt_max, cfl / rate), with per cell
rate = sqrt(g h_max) / reach, ``reach = 2 / sqrt(sum(width / dist) / area)`` and
h_max over the cell and its neighbours: a wave on these links is stable below a
cfl of sqrt(1/2), as on a raster, and a short link across a short face costs
little. ``"fixed"`` takes ``dt``. Rain is uniform.

No-data cells hold no water and take no rain; a link touching one carries
nothing, its face acting as a domain edge.

:meth:`VoronoiInertial.cut` returns the volume the depth floor and regrids add.

The grid changes by :meth:`VoronoiInertial.regrid`, or :meth:`~VoronoiInertial.refine`
from the solution: see :meth:`pyfastflow.voronoi.Voronoi.regrid_water` for the depth. The
discharges are rebuilt on the new faces from the cell vectors ``F``.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np

from pyfastflow.core import KernelBuilder, RoutineBuilder
from pyfastflow.core.context.program import Dim, ProgramBuilder
from pyfastflow.flood.fusw._common import PRECISIONS, literal, warp_reduce
from pyfastflow.flow._program_cupy import _grid_leaf_plan
from pyfastflow.quadtree import check_conditions, condition_flags, condition_names, footprint, transfer
from pyfastflow.voronoi import FilledRaster

from pyfastflow.flood.quadtree._shared import tree_options

from ._shared import VORONOI_OPTIONS, VoronoiBudget, build_voronoi

SHAPE = (Dim("ny"), Dim("nx"))
REGULATORS = ("bates", "q_upwind", "q_centered", "s_upwind", "s_centered")
C_TIME, C_DT = range(2)
K_RATE, K_STEP = range(2)
B_OUT, B_CUT = range(2)


def _real(config):
    return PRECISIONS[config["precision"]]


def _extent(config):
    return int(config["nx"]) * int(config["ny"])


def _plan(frozen, _be):
    names = ("z", "h", "Q", "Q_reg", "Fx", "Fy", "u", "v", "clock", "control", "budget", "source", "dt",
             "gravity", "manning", "froude_limit", "transfer_fraction", "regulator_theta",
             "min_flow_depth", "min_depth", "boundary_flux", "outlet_discharge", "rainfall",
             "cfl", "dt_max")
    return _grid_leaf_plan(frozen, {name: name for name in names})


def _kernel(text, config, bundles):
    return KernelBuilder(text, domain=_extent(config)).compose("grid", bundles["grid"]).freeze()


def _closed(config, i, j):
    """Device condition: the link i-j touches a no-data cell. False without a mask."""
    if not config["tree"]._has_nodata:
        return "false"
    return f"($ctx.grid.nodata({i})$ || $ctx.grid.nodata({j})$)"


def _rate_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    return _kernel(warp_reduce(real) + f'''
extern "C" __global__ void vi_rate(const {real}* h, unsigned int* control) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    {real} rate = {c(0)};
    if (i < $ctx.grid.n_leaves()$) {{
        {real} g = ({real})$ctx.gravity.get(0)$;
        {real} top = h[i];
        int end = $ctx.grid.nbr_end(i)$;
        for (int p = $ctx.grid.nbr_begin(i)$; p < end; ++p) top = fmax(top, h[$ctx.grid.nbr_at(p)$]);
        rate = sqrt(g * fmax(top, {c(0)})) / ({real})$ctx.grid.reach(i)$;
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
    return KernelBuilder(f'''
extern "C" __global__ void vi_dt(double* clock, const unsigned int* control) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    {body}
}}
''', domain=1).compose("grid", bundles["grid"]).freeze()


def _flux_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    filtered = config["regulator"] != "bates"
    out = "Q_reg" if filtered else "Q"
    args = f"const {real}* Q, {real}* Q_reg" if filtered else f"{real}* Q"
    return _kernel(f'''
__device__ __forceinline__ {real} vi_update({real} q_old, {real} h_a, {real} h_b, {real} z_a, {real} z_b,
        {real} dt, {real} gravity, {real} manning, {real} froude_limit, {real} transfer_fraction,
        {real} min_hflow, {real} length, {real} scale_a, {real} scale_b) {{
    {real} hflow = {c(0.5)} * (h_a + h_b);
    if (!(hflow > min_hflow)) return {c(0)};
    {real} slope = ((z_b + h_b) - (z_a + h_a)) / length;
    {real} h10_3 = hflow * hflow * hflow * cbrt(hflow);
    {real} friction = {c(1)} + gravity * hflow * dt * manning * manning * fabs(q_old) / fmax(h10_3, {c(1e-12)});
    {real} q = (q_old - gravity * hflow * dt * slope) / friction;
    {real} q_froude = hflow * sqrt(gravity * hflow) * froude_limit;
    q = fmin(fmax(q, -q_froude), q_froude);
    {real} donor_h = q >= {c(0)} ? h_a : h_b;
    {real} donor_scale = q >= {c(0)} ? scale_a : scale_b;
    {real} q_transfer = transfer_fraction * donor_h * donor_scale / fmax(dt, {c(1e-12)});
    return fmin(fmax(q, -q_transfer), q_transfer);
}}

extern "C" __global__ void vi_flux(const {real}* z, const {real}* h, {args}, const double* clock) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()$) return;
    {real} dt = ({real})clock[{C_DT}];
    {real} gravity = ({real})$ctx.gravity.get(0)$;
    {real} manning = ({real})$ctx.manning.get(0)$;
    {real} froude_limit = ({real})$ctx.froude_limit.get(0)$;
    {real} transfer_fraction = ({real})$ctx.transfer_fraction.get(0)$;
    {real} min_hflow = ({real})$ctx.min_flow_depth.get(0)$;
    {real} scale_i = ({real})$ctx.grid.scale(i)$;
    int end = $ctx.grid.nbr_end(i)$;
    for (int p = $ctx.grid.nbr_begin(i)$; p < end; ++p) {{
        int j = $ctx.grid.nbr_at(p)$;
        if ({_closed(config, "i", "j")}) {{
            {out}[p] = {c(0)};
            continue;
        }}
        bool first = i < j;
        {real} s = first ? {c(1)} : {c(-1)};
        int a = first ? i : j, b = first ? j : i;
        {real} scale_j = ({real})$ctx.grid.scale(j)$;
        {real} width = ({real})$ctx.grid.nbr_width(p)$;
        {real} length = ({real})$ctx.grid.nbr_dist(p)$;
        {real} q = vi_update(s * Q[p] / width, h[a], h[b], z[a], z[b], dt, gravity, manning,
                             froude_limit, transfer_fraction, min_hflow, length,
                             first ? scale_i : scale_j, first ? scale_j : scale_i);
        {out}[p] = s * width * q;
    }}
}}
''', config, bundles)


def _vector_body(config, source):
    """Device text: the unit discharge vector ``fx, fy`` of cell i from a link field."""
    real, c = _real(config), literal(_real(config))
    return f'''
    {real} fx = {c(0)}, fy = {c(0)};
    int end = $ctx.grid.nbr_end(i)$;
    for (int p = $ctx.grid.nbr_begin(i)$; p < end; ++p) {{
        fx += {source}[p] * ({real})$ctx.grid.nbr_mx(p)$;
        fy += {source}[p] * ({real})$ctx.grid.nbr_my(p)$;
    }}
    {real} area = ({real})$ctx.grid.area(i)$;
    fx /= area;
    fy /= area;'''


def _vector_kernel(bundles, config):
    real = _real(config)
    closed = "" if not config["tree"]._has_nodata else f'''
    for (int p = $ctx.grid.nbr_begin(i)$; p < end; ++p) {{
        int j = $ctx.grid.nbr_at(p)$;
        if ($ctx.grid.nodata(j)$) unknown = true;
    }}'''
    return _kernel(f'''
extern "C" __global__ void vi_vector(const {real}* Q_reg, {real}* Fx, {real}* Fy) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()$) return;
    {_vector_body(config, "Q_reg")}
    bool unknown = $ctx.grid.border(i)$ > 0.0f;{closed}
    Fx[i] = unknown ? ({real})nanf("") : fx;
    Fy[i] = fy;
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
            {real} span = {c(0.5)} * (({real})$ctx.grid.scale(a)$ + ({real})$ctx.grid.scale(b)$);
            theta = {c(1)} - (dt / span) * fmin(fabs(q) / hflow, sqrt(gravity * hflow));
            theta = fmin(fmax(theta, {c(0)}), {c(1)});
        }}'''
    else:
        theta = f"{real} theta = fmin(fmax(({real})$ctx.regulator_theta.get(0)$, {c(0)}), {c(1)});"
    neighbour = "q >= " + c(0) + " ? previous : next" if upwind else f"{c(0.5)} * (previous + next)"
    return _kernel(f'''
extern "C" __global__ void vi_regulate({real}* Q, const {real}* Q_reg, const {real}* Fx, const {real}* Fy,
                                       const {real}* h, const double* clock) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()$) return;
    {real} dt = ({real})clock[{C_DT}];
    {real} gravity = ({real})$ctx.gravity.get(0)$;
    {real} transfer_fraction = ({real})$ctx.transfer_fraction.get(0)$;
    int end = $ctx.grid.nbr_end(i)$;
    for (int p = $ctx.grid.nbr_begin(i)$; p < end; ++p) {{
        int j = $ctx.grid.nbr_at(p)$;
        if ({_closed(config, "i", "j")}) {{
            Q[p] = {c(0)};
            continue;
        }}
        bool first = i < j;
        {real} s = first ? {c(1)} : {c(-1)};
        int a = first ? i : j, b = first ? j : i;
        {real} width = ({real})$ctx.grid.nbr_width(p)$;
        {real} nx = s * ({real})$ctx.grid.nbr_nx(p)$, ny = s * ({real})$ctx.grid.nbr_ny(p)$;
        {real} q = s * Q_reg[p] / width;
        {real} previous = q, next = q;
        if (Fx[a] == Fx[a]) previous = {c(2)} * (Fx[a] * nx + Fy[a] * ny) - q;
        if (Fx[b] == Fx[b]) next = {c(2)} * (Fx[b] * nx + Fy[b] * ny) - q;
        {theta}
        {real} blended = theta * q + ({c(1)} - theta) * ({neighbour});
        int donor = blended >= {c(0)} ? a : b;
        {real} room = transfer_fraction * h[donor] * ({real})$ctx.grid.scale(donor)$ / fmax(dt, {c(1e-12)});
        Q[p] = s * width * fmin(fmax(blended, -room), room);
    }}
}}
''', config, bundles)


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
    closed_faces = "" if not nodata else f'''
        for (int p = begin; p < end; ++p) {{
            int j = $ctx.grid.nbr_at(p)$;
            if ($ctx.grid.nodata(j)$) drawn += unit * ({real})$ctx.grid.nbr_width(p)$;
        }}'''
    return _kernel(f'''
extern "C" __global__ void vi_depth({real}* h, const {real}* Q, const {real}* source, const double* clock, double* budget) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()${no_data}) return;
    {real} dt = ({real})clock[{C_DT}];
    {real} area = ({real})$ctx.grid.area(i)$;
    {real} leaving = {c(0)};
    int begin = $ctx.grid.nbr_begin(i)$, end = $ctx.grid.nbr_end(i)$;
    for (int p = begin; p < end; ++p) leaving += Q[p];
    double out = 0.0;
    if ($ctx.grid.can_out(i)$) {{
        {real} unit = ({real})$ctx.boundary_flux.get(0)$;
        {real} drawn = ({real})$ctx.outlet_discharge.get(0)$ + unit * ({real})$ctx.grid.border(i)$;{closed_faces}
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
    return KernelBuilder(f'''
extern "C" __global__ void vi_finalize(double* clock, unsigned int* control) {{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    clock[{C_TIME}] += clock[{C_DT}];
    control[{K_STEP}] += 1u;
    control[{K_RATE}] = 0u;
}}
''', domain=1).freeze()


def _velocity_kernel(bundles, config):
    real, c = _real(config), literal(_real(config))
    return _kernel(f'''
extern "C" __global__ void vi_velocity(const {real}* h, const {real}* Q, {real}* u, {real}* v) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n_leaves()$) return;
    {_vector_body(config, "Q")}
    {real} wet = h[i] > {c(1e-6)} ? {c(1)} / h[i] : {c(0)};
    u[i] = fx * wet;
    v[i] = fy * wet;
}}
''', config, bundles)


def _step_factory(be, bundles, config):
    rb = RoutineBuilder()
    if config["time_step"] == "cfl":
        rb.step("rate", _rate_kernel(bundles, config))
    rb.step("dt", _dt_kernel(bundles, config))
    rb.step("flux", _flux_kernel(bundles, config))
    if config["regulator"] != "bates":
        rb.step("vector", _vector_kernel(bundles, config))
        rb.step("regulate", _regulate_kernel(bundles, config))
    rb.step("depth", _depth_kernel(bundles, config))
    rb.step("finalize", _finalize_kernel())
    return rb.freeze()


def _velocity_factory(be, bundles, config):
    return RoutineBuilder().step("velocity", _velocity_kernel(bundles, config)).freeze()


def _build_program():
    b = ProgramBuilder("VoronoiInertial")
    b.dim("ny").dim("nx")
    b.config("ny").config("nx")
    b.structure("tree", build_voronoi, options=VORONOI_OPTIONS, dims=lambda tree: tree.dims)
    b.config("precision", choices=tuple(PRECISIONS), default="f32")
    b.config("regulator", choices=REGULATORS, default="bates")
    b.config("time_step", choices=("cfl", "fixed"), default="cfl")
    b.config("outlet_depth", default=None)
    for name, value in (("dt", 1.0e-3), ("rainfall", 0.0), ("manning", 0.033), ("gravity", 9.81),
                        ("froude_limit", 1.0), ("transfer_fraction", 0.2), ("regulator_theta", 0.9),
                        ("min_flow_depth", 1.0e-4), ("min_depth", 0.0), ("boundary_flux", 0.0),
                        ("outlet_discharge", 0.0), ("cfl", 0.5), ("dt_max", 0.0)):
        b.param(name, "scalar", "f32", value=value)
    dtype = lambda config: config["precision"]
    links = lambda config: (config["tree"].adj_capacity,)
    regulated = lambda c: c["regulator"] != "bates"
    b.data("z", dtype, SHAPE, role="input", shape_source=True)
    b.data("source", dtype, SHAPE, role="input")
    for name in ("h", "u", "v"):
        b.data(name, dtype, SHAPE, role="state")
    b.data("Q", dtype, links, role="state")
    b.data("Q_reg", dtype, lambda c: links(c) if regulated(c) else (0,), role="internal")
    for name in ("Fx", "Fy"):
        b.data(name, dtype, lambda c: (c["ny"], c["nx"]) if regulated(c) else (0, 0), role="internal")
    b.data("clock", "f64", (2,), role="internal")
    b.data("control", "u32", (2,), role="internal")
    b.data("budget", "f64", (2,), role="output")
    b.bundle("grid", lambda be, *, tree, **_: tree.group,
             lambda be, pool, *, tree, **_: tree.parameters, dims=("nx", "ny"), config=("tree",))
    b.add("_step", _step_factory, bind=_plan)
    b.add("_velocity", _velocity_factory, bind=_plan)
    # What a regrid moves besides the water (Voronoi.regrid_water).
    b.transfer("tree", [("source", lambda f: f.source_map)])
    return b.freeze(bases=(_VoronoiInertialHost,))


class _VoronoiInertialHost(VoronoiBudget):
    """Local-inertia solver on a Voronoi grid regridded from its own solution.

    A Program (``ProgramBuilder.structure``): it builds its grid, ``tree``,
    from ``dem`` and the grid options and closes it with ``close()``;
    ``regrid`` moves the water (``Voronoi.regrid_water``) and the sources
    (``ProgramBuilder.transfer``). ``h``, ``z`` and ``Q`` are device views; the
    parameters are attributes (``accessor(name)`` where a view hides one), the
    rain rate ``rain_rate`` (m/s, ``set_rain``) and the program parameter
    ``rainfall``.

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
        :func:`pyfastflow.quadtree.condition_flags`. ``u`` and ``v`` are the
        cell's discharge vector over its depth; ``q`` is speed times depth.
    threshold : float or sequence
        A cell is flagged for refinement at or above this value, on any quantity.
    coarsen_below : float or sequence, optional
        A cell is flagged for coarsening below this value, on every quantity.
    refine_neighbours : bool, default=False
        Flag the linked neighbours of a cell at or above a threshold as well.
    capacity : int, optional
        Largest cell count; defaults to half the finest raster.
    manning, cfl, dt, dt_max, time_step, regulator, regulator_theta, froude_limit,
    transfer_fraction, min_flow_depth, outlet_depth, boundary_flux, outlet_discharge, precision
        Solver settings, see the module docstring.
    outlet_mask : ndarray, optional
        Outlet cells for the grid; defaults to the cells on a domain edge.
    nodata_mask : ndarray, optional
        Non-zero marks a no-data cell, as does a NaN in ``dem``.
    """

    _CUT = B_CUT

    def __init__(self, be, dem, dx, rain, *, levels=5, max_level=None, jitter=0.5, seed=0, criterion="h",
                 threshold=0.05, coarsen_below=None, refine_neighbours=False, capacity=None, manning=0.033,
                 cfl=0.7, dt=1.0e-3, dt_max=0.0, time_step="cfl", regulator="s_upwind", regulator_theta=0.9,
                 froude_limit=1.0, transfer_fraction=0.2, min_flow_depth=1.0e-4, outlet_depth=0.0,
                 boundary_flux=0.0, outlet_discharge=0.0, precision="f32", outlet_mask=None, nodata_mask=None):
        check_conditions(criterion, threshold, coarsen_below)
        dem, nodata = footprint(np.asarray(dem, dtype=np.float64 if precision == "f64" else np.float32), nodata_mask)
        super().__init__(
            be, **tree_options(dem, levels, dx, max_level, capacity, outlet_mask, nodata), jitter=jitter, seed=seed,
            precision=precision, regulator=regulator, time_step=time_step, outlet_depth=outlet_depth)
        self.criterion, self.threshold = criterion, threshold
        self.refine_neighbours = bool(refine_neighbours)
        self.coarsen_below, self.rain_rate, self.dx = coarsen_below, float(rain), float(dx)
        self.real = cp.float64 if precision == "f64" else cp.float32
        for name, value in (("rainfall", self.rain_rate), ("manning", manning), ("cfl", cfl), ("dt", dt),
                            ("dt_max", dt_max), ("regulator_theta", regulator_theta),
                            ("froude_limit", froude_limit), ("transfer_fraction", transfer_fraction),
                            ("min_flow_depth", min_flow_depth), ("boundary_flux", boundary_flux),
                            ("outlet_discharge", outlet_discharge)):
            self.accessor(name).set(value)
        for name in ("h", "u", "v", "Q", "Q_reg", "Fx", "Fy", "clock", "control", "budget", "source"):
            self._handle(name).array.fill(0)
        self.bed = transfer.FromRaster(dem, "mean") if nodata is None else FilledRaster(dem)
        self.z[...] = self.tree.from_raster(dem, mode=self.bed.op, dtype=self.real)
        self.stop_reason = None
        self._rain_reset()

    def reset(self):
        """Back to dry at time zero on the current grid; the balance restarts."""
        for name in ("h", "u", "v", "Q", "Q_reg", "Fx", "Fy", "clock", "control", "budget"):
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
    def z(self):
        """Bed elevation per cell."""
        return self._field("z")

    @property
    def Q(self):
        """Volume per time out of the row's cell per link, ``adj_capacity`` entries."""
        return self._field("Q")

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

    def velocity(self):
        """Return device arrays ``(u, v)`` per cell, from the face discharges."""
        self._velocity()
        return self._field("u"), self._field("v")

    def area(self):
        """Cell areas, ``n`` entries."""
        return (self.dx * self.dx) * self.tree.area.astype(cp.float64)

    def volume(self):
        """Water volume on the domain, in m3."""
        return float((self.h[: self.tree.n].astype(cp.float64) * self.area()).sum())

    def outflow(self):
        """Volume gone through the outlets, in m3."""
        return float(self._field("budget")[B_OUT])

    def cut(self):
        """Volume removed by the depth floor and regrids, in m3 (negative: added)."""
        return float(self._field("budget")[B_CUT])

    def mass_error(self):
        """Return ``volume - rain + outflow + cut``, in m3; zero for a closed balance."""
        return self.volume() - self.rain_volume() - self.source_volume() + self.outflow() + self.cut()

    def quantity(self, name):
        """Return the absolute value of a refinement quantity per current cell."""
        n = self.tree.n
        if name == "h":
            return cp.abs(self.h[:n])
        u, v = self.velocity()
        if name == "u":
            return cp.abs(u[:n])
        if name == "v":
            return cp.abs(v[:n])
        speed = cp.sqrt(u[:n] ** 2 + v[:n] ** 2)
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
        tree = self.tree
        u, v = self.velocity()
        qx, qy = cp.zeros(tree.capacity, self.real), cp.zeros(tree.capacity, self.real)
        qx[: tree.n], qy[: tree.n] = u[: tree.n] * self.h[: tree.n], v[: tree.n] * self.h[: tree.n]
        try:
            fx, fy = self._regrid_state(level_map, (qx, qy))
        except ValueError as error:
            if "exceed" not in str(error):
                raise
            self.stop_reason = str(error)
            return tree.n
        n, m = tree.n, tree.n_links
        ptr = tree._array("PTR")[: n + 1].astype(cp.int64)
        rows = cp.repeat(cp.arange(n, dtype=cp.int64), ptr[1:] - ptr[:-1])
        cols = tree._array("ADJ")[:m].astype(cp.int64)
        normal = (0.5 * (fx[rows] + fx[cols]) * tree._array("NX")[:m] + 0.5 * (fy[rows] + fy[cols]) * tree._array("NY")[:m])
        Q = cp.zeros(tree.adj_capacity, self.real)
        Q[:m] = (self.dx * tree._array("WIDTH")[:m] * normal).astype(self.real)
        if tree._has_nodata:
            Q[:m] = cp.where(tree.active[rows] & tree.active[cols], Q[:m], 0)
        self.Q[...] = Q
        return n


VoronoiInertial = _build_program()
VoronoiInertial.__doc__ = _VoronoiInertialHost.__doc__
