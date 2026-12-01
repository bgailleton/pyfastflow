"""FuswProgram: finite-volume shallow-water solver after FullSWOF 2D
(Delestre et al. 2017), CuPy only.

State h, u, v (depth, x and y velocities; y grows with the row index) on a
flat row-major grid of D4 cells; the bed z is fixed. One step (see
``_kernels.py``): face fluxes from the reconstructed states (``order`` 1:
cell values, 2: MUSCL with ``limiter``) with the hydrostatic reconstruction
and the Riemann ``flux``, then the update of h (rain, sources,
``infiltration``) and of the discharges (bed slope, ``friction``). Order 2
is the Heun scheme of FullSWOF; when the intermediate state needs a smaller
time step, the first stage is recomputed from the step-start state with it
(at most ``max_restarts`` times per step, and only when the smaller dt
is below dt by more than the relative ``redo_tolerance``). ``time_step="cfl"`` takes
dt = min(dt_max, cfl dx / c_max) (order 2: c_max times the growth of the
wave speed over the first stage of the last step, at least 1), ``"fixed"``
takes ``dt`` and flags a CFL violation (``run`` raises).

Configs:
  - grid: ``ny``, ``nx``, ``dx``, ``boundary`` (normal | periodic_EW |
    periodic_NS | periodic_EW_NS), ``outlet`` (edge | mask), ``nodata``
    (closed cells);
  - ``edges`` (None or four letters) and ``segments``: the boundary as
    edge letters (``_edges.py``), exclusive with ``boundary``, ``outlet``,
    ``inflow_lines`` and ``inflow_line_faces``, which it sets;
    ``rp_drop_ns`` / ``rp_drop_ew`` (m, default 0): the bed drop across the
    wrap of an ``Rp`` axis (north / west side higher when positive);
  - ``mass_flux_mean`` (order 2): keep the stage-averaged face mass flux,
    the flux the depth is updated with, in ``fx1m`` / ``fy1m`` (always
    with ``edges``);
  - ``precision`` f32 | f64 (state, fluxes; parameters stay f32). In f32
    a cell whose net depth change over a step is below half the float
    spacing of its h (3e-8 m at h = 0.6 m) keeps its h: near a steady
    state, slowly filling cells stop filling and the inflow they would
    store is not accounted for (``budget()["error"]``; point_inflow, order
    1: 0.09 % of the inflow, the f32 state a fixed point of the rounding,
    f64 still filling). f64 closes the budget;
  - ``order`` 1 | 2 (2: MUSCL reconstruction), ``limiter`` minmod |
    vanalbada | vanleer, ``surface_limiter`` same | minmod | vanalbada |
    vanleer (order 2: the limiter of the surface difference h + z; same:
    ``limiter``, FullSWOF's; vanalbada and vanleer on h + z can close the
    faces of a wet cell on a steep bed towards its dry lower neighbours
    and hold it as a fixed jet, ``_reconstruction.py``; minmod does not),
    ``flux`` rusanov | hll | hll2 | hllc | hllc2,
    ``face_bed`` max | central (face bed of the hydrostatic reconstruction,
    ``_common.face_bed``: max is FullSWOF's; central keeps the response of
    the flow to bed undulations of a few cells of the right sign at Froude
    numbers near 1, for an evolving bed),
    ``bed_frame`` relative | absolute (order 2; default relative: the
    reconstructed and face beds as offsets from the cell bed, so f32 does
    not round them to the float spacing of z; absolute: as beds;
    ``_kernels`` docstring; no effect at order 1),
    ``friction`` none | manning | darcy_weisbach | laminar,
    ``bank_friction`` none | area | riser (friction of steep banks,
    ``_friction.py``), ``secondary_flow`` none | linear (spiral motion
    of bends, state ``spiral``, ``_secondary.py``),
    ``infiltration`` none | green_ampt, ``turbulence`` none | constant |
    elder | smagorinsky | mixing_length (eddy viscosity of the horizontal
    turbulent stresses, ``_turbulence.py``), ``wall_search`` (cells of the
    wall-distance search of ``mixing_length``, 0: none), ``time_step`` cfl
    | fixed, ``max_restarts``;
  - boundaries: ``outlet_type`` (code of the grid outlet cells at
    ``initialize``), ``inflow_unit`` discharge (m3/s per cell) | unit (m2/s
    per face), ``inflow_lines`` (number of inflow lines, 0: none),
    ``inflow_line_faces`` (capacity of their faces, all lines together; 0:
    2 (nx + ny));
  - forcing in time: ``rain_series``, ``inflow_series``, ``source_series``
    (rows of the (time, factor) tables; 0: factor 1), ``series_interp``
    step (a factor holds from its time on) | linear; outside a table its end
    values hold;
  - monitoring: ``n_probes``, ``record_capacity`` (rows; 0: no recording),
    ``surface_slope`` gradient | d8 (water-surface slope of the ``surface``
    shear stress, ``_shear.py``);
  - ``time_stepping`` global | local: local advances each cell with its
    own dt_i = min(cfl dx / c_i, ``local_dt_ratio`` dt), at least the global
    dt, c_i the largest max(|u|, |v|) + sqrt(g h) over the cell and its
    neighbours at the step start (stored in ``dt_local``; both Heun stages
    use it). Same steady state, not time-accurate: ``time`` and the budget
    volumes are pseudo-time quantities;
  - ``tiles`` (False | True) and ``tile_size`` (T, default 16, T^2 a
    multiple of 32 at most 1024): the flux and stage kernels run over tile
    lists (``_kernels.py``, Tiles), set by ``set_tiles``; not with
    ``turbulence``, ``secondary_flow`` or an ``Rp`` edge. ``TileSchedule``
    (``_tiles.py``) steps only the tiles still changing, for the steady
    state; ``tile_change`` rate | net is its activity test (``_tiles.py``;
    net adds ``tile_href``, ``tile_rref`` (n) and ``tile_in_s``).

Boundaries: every face of an active cell whose D4 neighbour is outside a
non-periodic edge or closed is a boundary face, acting by the u8 code of the
cell in ``boundary_type`` (``BOUNDARY_CODES``: wall, neumann, stage,
critical, normal_depth, rating, discharge, sink, inflow; ``_boundary.py``)
when bit k of its u8 ``boundary_faces`` is set for that face (k: 0 north, 1 west,
2 east, 3 south), as a wall otherwise. ``initialize()`` gives the grid
outlet cells ``outlet_type`` (sink when they have no boundary face), every
other cell wall, and selects all faces; both fields can then be edited per
cell (e.g. a corner cell of an inflow edge keeps only its edge face).

Inflow lines (code inflow): ``set_inflow_line(k, rows, cols, sides,
discharge, slope)`` makes line k of boundary faces (cell, side N | W | E |
S) carrying the total discharge ``discharge`` (m3/s, times the inflow time
factor). Each step whose line discharge changed, its faces share it as the
uniform flow (``fusw_uniform_q`` of the friction law, energy slope
``slope``) under one water level, found by bisection so that the line
carries exactly the discharge; each face then imposes its share as its mass
flux (``fusw_inflow_face``, ``_boundary.py``). Lines are set after
``initialize``, which clears them.

Edges (``edges``): ``initialize()`` adds the cells of the ``O`` faces to
``outlet_mask``, runs the grid codes, then gives every edge cell the code
and face bits of its units and makes one inflow line per ``I`` / ``R``
unit (``set_inflow_line`` is then unavailable). ``set_edge(unit,
**options)`` (unit: an edge letter or a segment number) sets the options of
a unit at any time: ``O``: ``law`` and the per-cell law parameters
(``stage``, ``outlet_slope``, ``outlet_manning``, ``rating_a``,
``rating_b``, ``rating_eta0``; written over the unit's cells, field
parameters only); ``I``: ``q``, ``slope`` (None: measured), ``slope_cells``,
``slope_min``; ``R``: those and ``mode``, ``factor``, ``source``;
``Rp``: ``mode``, ``factor``, ``q``. ``edge_flux()``: per unit, the water
out / in of the last step (m3/s), the cumulative out / in volume (m3) and,
for inflow units, the imposed discharge and the slope of its line, for
``Rp`` units the discharge that entered (wrap faces plus added water).

Parameters (f32; per-cell ones accept a scalar or an (ny, nx) array):
``rain`` (m/s), ``source`` (m3/s per cell), ``inflow`` (``inflow_unit``),
``stage`` (imposed water surface, m), ``outlet_slope``, ``outlet_manning``,
``rating_a`` / ``rating_b`` / ``rating_eta0``, ``friction_coefficient``,
Green-Ampt ``ks``, ``kc``, ``dtheta``, ``psi``, ``zcrust``, ``imax``,
eddy viscosity ``nu0`` (m2/s, added to every model), ``elder_lambda``;
scalars ``gravity``, ``cfl``, ``dt``, ``dt_max`` (<= 0: cfl dx; the
three set by ``set_time_step``, the attribute ``dt`` is the last step),
``redo_tolerance`` (order 2, ``time_step="cfl"``: relative excess of dt
over the CFL dt of the intermediate state accepted without a redo, default
0; 1e-5 skips the redos of f32 rounding-level excesses), ``he_ca``,
``ve_ca``, ``ie_ca``, ``epsilon``, ``newton_iterations``,
``record_interval``, ``rho`` (water density of the shear stress),
``slope_x`` / ``slope_y`` (driving slope: body force g h slope on the x / y
discharge, e.g. a periodic reach on a detrended bed), ``smagorinsky_cs``,
``karman``, ``mixing_cm``, ``mixing_cb``, ``beta_c`` (secondary-flow
correction coefficient, 0: no momentum effect), ``secondary_umin``,
``local_dt_ratio`` (cap of the local time step, ``time_stepping``). Rain,
inflow and sources are multiplied by their time factor. The parameters of
an optional term exist only with it on (``infiltration``: ``ks`` to
``imax`` and ``ie_ca``; ``turbulence``: ``nu0`` and those of the model;
``secondary_flow``: ``beta_c``, ``secondary_umin``); elsewhere the program
has no such attribute and a constructor value for one is ignored.

Use: set ``z``, then ``initialize()`` (zeros h, u, v, the infiltrated depth,
time and budget, sets the boundary codes and face masks), optionally set
h, u, v, ``boundary_type`` and ``boundary_faces``, then ``run(n)`` / ``run_until(t)``. Monitoring:
``field(name)``, ``face_flux(axis)``, ``budget()``, ``time``, ``dt``,
``steps``, ``set_probes``, ``records()``, ``secondary_angle()`` (deviation
of the bed shear stress by the secondary flow); bed shear stress on request,
per cell ``shear_stress(method)`` and per face ``face_shear_stress(method)``
(method friction | surface, ``_shear.py``), Froude number ``froude()`` /
``face_froude()`` and acceleration ratio ``acceleration_ratio(steps)`` /
``face_acceleration_ratio(steps)`` (direct; runs ``steps`` steps) or
``acceleration_ratio_balance()`` / ``face_acceleration_ratio_balance()``
(from the momentum balance) (``_diagnostics.py``), in temporary buffers.

Author: B.G (10/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
import numpy as np

from pyfastflow.core.model import Dim, Model
from pyfastflow.grid import make_grid_group, make_grid_parameters
from pyfastflow.grid._mask import GridMaskAccessor

from ._boundary import INFLOW_UNITS
from ._common import (
    B_FACE, BOUNDARY_CODES, C_DT, C_T_END, C_TIME, FACE_TERMS, K_CFL_ERROR,
    K_REC_BASE, K_REC_OVERFLOW, K_STEP, K_TOTAL_RESTARTS, N_BUDGET, N_CLOCK,
    FACE_BEDS, N_CONTROL, N_FACE_TERMS, OUTLET_TYPES, PRECISIONS, SERIES, cupy_only,
)
from . import _diagnostics as diag
from . import _edges as edges_mod
from ._edges import has_edges, has_rc, n_units
from ._common import mean_flux, periodic, stored_face_bed, tile_geometry
from ._control import record_width
from ._kernels import (
    PARAM_ALIAS, codes_factory, diagnostic_factory, prepare_factory, shear_factory, step_factory,
    tile_change_factory, tile_sync_factory,
)
from ._limiters import LIMITERS
from ._riemann import FLUXES
from ._shear import CELL_OUT, FACE_OUT, SHEAR_METHODS, SURFACE_SLOPES
from ._terms import declare_terms
from ._tiles import tile_check

SHAPE = (Dim("ny"), Dim("nx"))
_VOLUMES = ("rain", "source", "infiltration", "sink", "threshold")


def _real(config):
    return config["precision"]


def _if(flag, shape):
    return lambda config: shape(config) if flag(config) else (0, 0)


def _cells(config):
    return (config["ny"], config["nx"])


def _line_capacity(config):
    capacity = int(config["inflow_line_faces"])
    return capacity if capacity > 0 else 2 * (int(config["nx"]) + int(config["ny"]))


_SIDES = {"N": 0, "W": 1, "E": 2, "S": 3}


def _ratio(sx, sy, fx, fy):
    """|s - f| / |s| of two vector fields, NaN where |s| = 0."""
    norm = np.hypot(sx, sy)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(norm > 0.0, np.hypot(sx - fx, sy - fy) / norm, np.nan)


def declare_fusw(d):
    """The FuswProgram declarations on ``d`` (``Model.declare``)."""
    d.dim("ny").dim("nx")
    # Grid and edges.
    d.config("ny").config("nx").config("dx", default=1.0)
    d.config("boundary", choices=("normal", "periodic_EW", "periodic_NS", "periodic_EW_NS"),
             default="normal")
    d.config("outlet", choices=("edge", "mask"), default="edge")
    d.config("nodata", choices=(False, True), default=False)
    d.config("edges", default=None)
    d.config("segments", default=())
    d.config("rp_drop_ns", default=0.0)
    d.config("rp_drop_ew", default=0.0)
    # Scheme (the physics terms: declare_terms).
    d.config("mass_flux_mean", choices=(False, True), default=False)
    d.config("precision", choices=tuple(PRECISIONS), default="f32")
    d.config("order", choices=(1, 2), default=2)
    d.config("limiter", choices=LIMITERS, default="minmod")
    d.config("surface_limiter", choices=("same",) + LIMITERS, default="same")
    d.config("flux", choices=FLUXES, default="hll")
    d.config("face_bed", choices=FACE_BEDS, default="max")
    d.config("bed_frame", choices=("absolute", "relative"), default="relative")
    d.config("time_step", choices=("cfl", "fixed"), default="cfl")
    d.config("max_restarts", default=2)
    # Boundaries.
    d.config("outlet_type", choices=OUTLET_TYPES, default="neumann")
    d.config("inflow_unit", choices=INFLOW_UNITS, default="discharge")
    d.config("inflow_lines", default=0)
    d.config("inflow_line_faces", default=0)
    # Forcing in time.
    for name in SERIES:
        d.config(f"{name}_series", default=0)
    d.config("series_interp", choices=("step", "linear"), default="step")
    # Monitoring.
    d.config("n_probes", default=0)
    d.config("record_capacity", default=0)
    d.config("surface_slope", choices=SURFACE_SLOPES, default="gradient")
    # Steady-state acceleration.
    d.config("time_stepping", choices=("global", "local"), default="global")
    d.config("tiles", choices=(False, True), default=False)
    d.config("tile_size", default=16)
    d.config("tile_change", choices=("rate", "net"), default="rate")

    for name, value in (
            ("rain", 0.0), ("source", 0.0), ("inflow", 0.0), ("stage", 0.0),
            ("outlet_slope", 0.0), ("outlet_manning", 0.033),
            ("rating_a", 0.0), ("rating_b", 1.5), ("rating_eta0", 0.0)):
        d.param(name, "auto", "f32", value=value, shape=SHAPE)
    for name, value in (
            ("gravity", 9.81), ("cfl", 0.5), ("dt", 1.0e-3), ("dt_max", 0.0), ("redo_tolerance", 0.0),
            ("he_ca", 1.0e-12), ("ve_ca", 1.0e-12),
            ("epsilon", 1.0e-13), ("rho", 1000.0), ("local_dt_ratio", 10.0)):
        d.param(name, "auto", "f32", value=value)
    d.param("newton_iterations", "auto", "i32", value=100)
    d.param("record_interval", "auto", "i32", value=100)
    declare_terms(d, SHAPE)

    order2 = lambda config: int(config["order"]) == 2
    # reset: the value of the data at initialize() (reset_data).
    d.data("z", _real, SHAPE, role="input", shape_source=True)
    for name in ("h", "u", "v"):
        d.data(name, _real, SHAPE, role="state", reset=0)
    for name in ("hs", "us", "vs"):
        d.data(name, _real, _if(order2, _cells), role="internal", reset=0)
    for name in ("fx1", "fx2", "fx3"):
        d.data(name, _real, (Dim("ny"), Dim("nx") + 1), role="internal", reset=0)
    for name in ("fy1", "fy2", "fy3"):
        d.data(name, _real, (Dim("ny") + 1, Dim("nx")), role="internal", reset=0)
    d.data("zx", _real, _if(stored_face_bed, lambda c: (c["ny"], c["nx"] + 1)), role="internal", reset=0)
    d.data("zy", _real, _if(stored_face_bed, lambda c: (c["ny"] + 1, c["nx"])), role="internal", reset=0)
    d.data("boundary_type", "u8", SHAPE, role="input")
    d.data("boundary_faces", "u8", SHAPE, role="input", reset=15)
    d.data("clock", "f64", (N_CLOCK,), role="internal", reset=0)
    d.data("control", "u32", (N_CONTROL,), role="internal", reset=0)
    d.data("budget", "f64", (N_BUDGET,), role="internal", reset=0)
    d.data("budget_step", "f64", (N_BUDGET,), role="internal", reset=0)
    for name in SERIES:
        d.data(f"{name}_table", "f64",
               lambda config, name=name: (int(config[f"{name}_series"]), 2), role="internal")
    for name in CELL_OUT:
        d.data(name, _real, SHAPE, lifetime="temp")
    for name in FACE_OUT[:2]:
        d.data(name, _real, (Dim("ny"), Dim("nx") + 1), lifetime="temp")
    for name in FACE_OUT[2:]:
        d.data(name, _real, (Dim("ny") + 1, Dim("nx")), lifetime="temp")
    for name in diag.FROUDE_CELL + diag.ACC_CELL + diag.ACC_IN[:2]:
        d.data(name, _real, SHAPE, lifetime="temp")
    d.data("acc_dt", _real, (1,), lifetime="temp")
    for name in (diag.FROUDE_FACE[0], diag.ACC_FACE[0]):
        d.data(name, _real, (Dim("ny"), Dim("nx") + 1), lifetime="temp")
    for name in (diag.FROUDE_FACE[1], diag.ACC_FACE[1]):
        d.data(name, _real, (Dim("ny") + 1, Dim("nx")), lifetime="temp")
    lines = lambda config: int(config["inflow_lines"])
    d.data("line_cells", "i32", lambda config: (_line_capacity(config) if lines(config) else 0,),
           role="internal", reset=0)
    d.data("line_offsets", "i32", lambda config: (lines(config) + 1 if lines(config) else 0,),
           role="internal", reset=0)
    for name in ("line_q", "line_slope"):
        d.data(name, "f64", lambda config: (lines(config),), role="internal", reset=0)
    d.data("line_last", "f64", lambda config: (lines(config),), role="internal", reset=-1)
    d.data("line_series", "i32", lambda config: (lines(config),), role="internal", reset=1)
    for name in ("inflow_q", "inflow_depth"):
        d.data(name, _real, _if(lambda config: lines(config) > 0, _cells), role="internal", reset=0)
    d.data("fx1m", _real, (Dim("ny"), Dim("nx") + 1), role="internal", when=mean_flux, reset=0)
    d.data("fy1m", _real, (Dim("ny") + 1, Dim("nx")), role="internal", when=mean_flux, reset=0)
    d.data("edge_index", "i32", lambda config: (2 * (int(config["nx"]) + int(config["ny"])),),
           role="internal", when=has_edges)
    d.data("edge_meta", "i32", lambda config: (n_units(config) * edges_mod.N_META,),
           role="internal", when=has_edges)
    d.data("edge_param", "f64", lambda config: (n_units(config) * edges_mod.N_PARAM,),
           role="internal", when=has_edges)
    d.data("edge_state", "f64", lambda config: (n_units(config) * edges_mod.N_STATE,),
           role="internal", when=has_edges, reset=0)
    for name in ("edge_out_pos", "rc_pattern"):
        d.data(name, "f64", lambda config: (2 * (int(config["nx"]) + int(config["ny"])),),
               role="internal", when=has_rc, reset=0)
    tiled = lambda config: tile_geometry(config) is not None
    n_tiles = lambda config: (tile_geometry(config)[1] * tile_geometry(config)[2],)
    d.data("tile_list", "i32", n_tiles, role="internal", when=tiled)
    d.data("tile_sync", "i32", n_tiles, role="internal", when=tiled)
    d.data("tile_near", "i32", n_tiles, role="internal", when=tiled)
    d.data("tile_rate", "f32", n_tiles, role="internal", when=tiled)
    d.data("tile_count", "u32", (4,), role="internal", when=tiled)
    net = lambda config: tiled(config) and config["tile_change"] == "net"
    d.data("tile_href", _real, SHAPE, role="internal", when=net)
    d.data("tile_rref", "f32", SHAPE, role="internal", when=net, reset=0)
    d.data("tile_in_s", "u8", n_tiles, role="internal", when=net)
    d.data("dt_local", _real, SHAPE, role="internal",
           when=lambda config: config["time_stepping"] == "local")
    d.data("probe_index", "i32", lambda config: (int(config["n_probes"]),), role="internal")
    d.data("records", "f64",
           lambda config: (int(config["record_capacity"]), record_width(config)),
           role="internal", reset=0)

    def grid_structure(be, *, boundary, outlet, nodata, **_):
        cupy_only(be)
        return make_grid_group(be, topology="D4", boundary=boundary,
                                     outlet=outlet, nodata=nodata)

    def grid_parameters(be, pool, *, nx, ny, dx, outlet, nodata, **_):
        if float(dx) <= 0.0:
            raise ArgumentError("FuswProgram requires dx > 0")
        return make_grid_parameters(be, pool, nx, ny, dx, topology="D4",
                                    outlet=outlet, nodata=nodata)

    d.group("grid", grid_structure, grid_parameters)

    for name, factory, when in (
            ("_step", step_factory, None), ("_prepare", prepare_factory, None),
            ("_codes", codes_factory, None),
            ("_tile_sync", tile_sync_factory,
             lambda config: tile_geometry(config) is not None and int(config["order"]) == 2),
            ("_tile_change", tile_change_factory, lambda config: tile_geometry(config) is not None),
            ("_edge_prime", edges_mod.edge_prime_factory, has_edges)):
        d.sequence(name, factory, alias=PARAM_ALIAS, when=when)
    for location in ("cell", "face"):
        for method in SHEAR_METHODS:
            d.sequence(f"_tau_{location}_{method}", shear_factory(location, method),
                   alias=PARAM_ALIAS)
    for name, kernel in (("_froude_cell", diag.froude_cell_kernel),
                         ("_froude_face", diag.froude_face_kernel),
                         ("_acc_cell", diag.acceleration_cell_kernel),
                         ("_acc_face", diag.acceleration_face_kernel)):
        d.sequence(name, diagnostic_factory(kernel), alias=PARAM_ALIAS)


class FuswHost:
    """Host methods of FuswProgram (see the module docstring), on a
    ``Model`` declared with ``declare_fusw``."""

    def __init__(self, be, pool=None, **options):
        super().__init__(be, pool, **edges_mod.edge_options(options))
        if tile_geometry(self.config) is not None:
            tile_check(self.config)
        plan = None
        if self.edges is not None:
            plan = edges_mod.parse_edges(self.edges, self.segments, self.nx, self.ny)
        object.__setattr__(self, "_edge_plan", plan)
        object.__setattr__(self, "_edge_opts", None if plan is None
                           else edges_mod.default_options(plan, self.outlet_type))
        object.__setattr__(self, "_edge_ready", False)

    def initialize(self):
        """Zero h, u, v, the infiltrated depth, time, budget and recording;
        boundary codes from the grid (and the edges); time factors at t = 0;
        every tile in the lists (``tiles``)."""
        plan = self._edge_plan
        if plan is not None:
            mask = self.outlet_mask.to_numpy().copy().ravel()
            for u, lt in enumerate(plan.letters):
                if lt == "O":
                    mask[plan.cells[u]] = 1
            self.outlet_mask.from_numpy(mask.reshape(self.ny, self.nx))
        self.reset_data()
        self._codes()
        if plan is not None:
            cells, offsets = edges_mod.line_tables(plan, int(self.inflow_line_faces),
                                                   int(self.inflow_lines))
            self.handle("line_cells").from_numpy(cells)
            self.handle("line_offsets").from_numpy(offsets)
            self.handle("line_series").array.fill(0)
            self.handle("edge_index").from_numpy(plan.index)
            object.__setattr__(self, "_edge_ready", True)
            self._push_edges()
            self._edge_prime()
        self._prepare()
        if tile_geometry(self.config) is not None:
            self.set_tiles()

    def set_tiles(self, stage=None, flux=None):
        """Tile lists of the step (``tiles``): ``stage`` the ids of the tiles
        advanced (S) or a bool mask of ty x tx tiles, ``flux`` ids of other
        tiles whose faces are also
        evaluated; ids t = tile row * tx + tile column, ty x tx tiles of
        ``tile_size`` cells (``_common.tile_geometry``); None: every tile.
        The flux list F is S, its east and south neighbour tiles (they hold
        the east / south faces of S; across a periodic wrap, the first tile
        column / row) and ``flux``; the step is launched over F (run-time
        extent "tiles"). With order 2 the stage state of the tiles outside S
        is set to their state; call it again after writing h, u or v outside
        the step. Returns the number of tiles in S."""
        import cupy as cp

        geo = tile_geometry(self.config)
        if geo is None:
            raise ArgumentError("set_tiles needs tiles")
        n = geo[1] * geo[2]
        tiles = self.handle("tile_list").array
        count = self.handle("tile_count").array
        if stage is None:
            tiles[:] = cp.arange(n, dtype=cp.int32)
            count[:3] = cp.asarray((n, n, 0), dtype=cp.uint32)
            self.set_extent("tiles", n)
            return n
        stage = cp.asarray(stage)
        if stage.dtype == cp.bool_:
            if stage.size != n:
                raise ArgumentError(f"set_tiles: a stage mask needs {n} tiles, got {stage.size}")
            s = stage.reshape(-1).copy()
        else:
            s = cp.zeros(n, dtype=cp.bool_)
            s[stage.astype(cp.int64)] = True
        grid = s.reshape(geo[1], geo[2])
        f = s.copy()
        fg = f.reshape(geo[1], geo[2])
        fg[:, 1:] |= grid[:, :-1]
        fg[1:, :] |= grid[:-1, :]
        px, py = periodic(self.config)
        if px:
            fg[:, 0] |= grid[:, -1]
        if py:
            fg[0, :] |= grid[-1, :]
        if flux is not None:
            f[cp.asarray(flux, dtype=cp.int64)] = True
        ids_s = cp.flatnonzero(s).astype(cp.int32)
        ids_x = cp.flatnonzero(f & ~s).astype(cp.int32)
        tiles[: ids_s.size] = ids_s
        tiles[ids_s.size: ids_s.size + ids_x.size] = ids_x
        frozen = cp.flatnonzero(~s).astype(cp.int32) if int(self.order) == 2 else s[:0]
        sync = frozen.size > 0
        if sync:
            self.handle("tile_sync").array[: frozen.size] = frozen
        count[:3] = cp.asarray((ids_s.size + ids_x.size, ids_s.size, frozen.size if sync else 0),
                               dtype=cp.uint32)
        self.set_extent("tiles", max(1, ids_s.size + ids_x.size))
        if sync:
            self.set_extent("tile_sync", frozen.size)
            self._tile_sync()
        return int(ids_s.size)

    def _push_edges(self):
        """Edge options to the device: codes, face bits, unit tables."""
        plan = self._edge_plan
        codes = self.handle("boundary_type").to_numpy()
        faces = self.handle("boundary_faces").to_numpy()
        edges_mod.boundary_tables(plan, self._edge_opts, codes, faces)
        self.handle("boundary_type").from_numpy(codes)
        self.handle("boundary_faces").from_numpy(faces)
        meta, param = edges_mod.device_tables(plan, self._edge_opts)
        self.handle("edge_meta").from_numpy(meta)
        self.handle("edge_param").from_numpy(param)

    def set_edge(self, unit, **options):
        """Options of an edge unit (an edge letter or a segment number; see
        the module docstring); outlet law parameters are written over the
        unit's cells."""
        plan = self._edge_plan
        if plan is None:
            raise ArgumentError("set_edge needs edges")
        u = plan.unit(unit)
        fields = edges_mod.update_options(plan, self._edge_opts, u, dict(options))
        for name, value in fields.items():
            accessor = getattr(self, name)
            try:
                array = accessor.to_numpy().copy().ravel()
            except Exception as exc:
                raise ArgumentError(f"set_edge: {name!r} must be a field parameter (give an "
                                 "(ny, nx) array to the constructor)") from exc
            array[plan.cells[u]] = value
            accessor.from_numpy(array.reshape(self.ny, self.nx))
        if self._edge_ready:
            self._push_edges()

    def edge_flux(self):
        """Per unit (edge letter or segment number): ``out`` / ``in`` water
        of the last step (m3/s), ``volume_out`` / ``volume_in`` (m3,
        cumulative) and, for ``I`` / ``R`` units, ``q`` (discharge imposed
        on the line, m3/s) and ``slope``; for ``Rp`` units ``q``, the
        discharge that entered through the edge with the added water."""
        plan = self._edge_plan
        if plan is None:
            raise ArgumentError("edge_flux needs edges")
        st = self.handle("edge_state").to_numpy().reshape(plan.n_units, edges_mod.N_STATE)
        out = {}
        for u, lt in enumerate(plan.letters):
            row = {"letter": lt, "out": float(st[u, edges_mod.S_OUT]),
                   "in": float(st[u, edges_mod.S_IN]),
                   "volume_out": float(st[u, edges_mod.S_VOL_OUT]),
                   "volume_in": float(st[u, edges_mod.S_VOL_IN])}
            if lt in edges_mod.INFLOW:
                row["q"] = float(st[u, edges_mod.S_Q])
                row["slope"] = float(st[u, edges_mod.S_SLOPE])
            elif lt == "Rp":
                row["q"] = float(st[u, edges_mod.S_Q])
            out[plan.name(u)] = row
        return out

    def set_time_step(self, dt=None, cfl=None, dt_max=None):
        """Values of the time step parameters ``dt`` (fixed time step),
        ``cfl`` and ``dt_max``; the ``dt`` attribute is the last step."""
        for name, value in (("dt", dt), ("cfl", cfl), ("dt_max", dt_max)):
            if value is not None:
                self.accessor(name).set(float(value))

    def run(self, n=1):
        """Advance ``n`` steps; raise on a CFL violation (fixed time step)."""
        self._prepare()
        self._step(int(n))
        control = self.handle("control").to_numpy()
        if control[K_CFL_ERROR]:
            raise RuntimeError(
                f"FuswProgram: CFL condition violated (cfl > {self.cfl.read()}) "
                f"with the fixed time step dt = {self.accessor('dt').read()}")

    def run_until(self, t, chunk=100):
        """Advance to time ``t`` (s), ``chunk`` steps between time checks."""
        clock = self.handle("clock")
        array = clock.to_numpy()
        array[C_T_END] = float(t)
        clock.from_numpy(array)
        while self.time < float(t):
            before = self.time
            self.run(chunk)
            if self.time <= before:
                break
        array = clock.to_numpy()
        array[C_T_END] = 0.0
        clock.from_numpy(array)

    def field(self, name):
        """Cell field as numpy: h, u, v, eta (z + h), qx (h u), qy (h v),
        q (|h u|, m2/s), Q (q dx, m3/s), infiltrated, nu (eddy viscosity
        of the last flux evaluation, m2/s; ``turbulence``) or spiral (spiral
        motion intensity I, m/s; ``secondary_flow``)."""
        if name in ("h", "u", "v", "infiltrated", "z", "nu", "spiral"):
            return self.read_array(name)
        h, u, v = (self.read_array(k) for k in ("h", "u", "v"))
        if name == "eta":
            return self.read_array("z") + h
        if name == "qx":
            return h * u
        if name == "qy":
            return h * v
        q = h * np.sqrt(u * u + v * v)
        if name == "q":
            return q
        if name == "Q":
            return q * self.dx
        raise ArgumentError(f"unknown field {name!r}")

    def face_flux(self, axis="x", volumetric=False, mean=False):
        """Mass flux of the last step's last flux evaluation (m2/s, or m3/s
        with ``volumetric``): x faces (ny, nx + 1) or y faces (ny + 1, nx),
        positive towards +x / +row; ``mean``: the stage-averaged flux of the
        step (order 2 with ``mass_flux_mean`` or ``edges``)."""
        if mean and not mean_flux(self.config):
            raise ArgumentError("face_flux(mean=True) needs order 2 with mass_flux_mean or edges")
        if mean:
            out = self.read_array("fx1m" if axis == "x" else "fy1m")
        else:
            out = self.read_array("fx1" if axis == "x" else "fy1")
        return out * self.dx if volumetric else out

    def budget(self):
        """Cumulative budget (see ``_common.py``): volumes rain, source,
        infiltration, sink, threshold and, per boundary code, the volume,
        momentum terms out; plus the stored volume and the balance error
        rain + source - infiltration - sink - threshold - out - stored
        (in f32 also the depth changes below the float spacing of h that
        the update rounds away, see ``precision``)."""
        raw = self.handle("budget").to_numpy()
        out = {name: float(raw[k]) for k, name in enumerate(_VOLUMES)}
        faces = {}
        for code_name, code in BOUNDARY_CODES.items():
            base = B_FACE + N_FACE_TERMS * code
            faces[code_name] = {term: float(raw[base + t]) for t, term in enumerate(FACE_TERMS)}
        out["boundary"] = faces
        stored = float(self.handle("h").array.sum(dtype="float64")) * self.dx * self.dx
        if self.infiltration != "none":
            stored_inf = float(self.handle("infiltrated").array.sum(dtype="float64")) * self.dx * self.dx
        else:
            stored_inf = 0.0
        out["stored"] = stored
        out["infiltrated_stored"] = stored_inf
        out["outflow"] = sum(f["volume"] for f in faces.values())
        out["error"] = (out["rain"] + out["source"] - out["infiltration"] - out["sink"]
                        - out["threshold"] - out["outflow"] - stored)
        return out

    def set_probes(self, rows, cols):
        """Cells recorded by ``records()`` (``n_probes`` of them)."""
        rows = np.asarray(rows, dtype=np.int64).ravel()
        cols = np.asarray(cols, dtype=np.int64).ravel()
        if rows.size != int(self.n_probes) or cols.size != rows.size:
            raise ArgumentError(f"set_probes: expected {self.n_probes} rows and cols")
        self.handle("probe_index").from_numpy((rows * self.nx + cols).astype(np.int32))

    def set_series(self, name, times, factors):
        """(time, factor) table of ``rain``, ``inflow`` or ``source``; takes
        effect at the next ``run``."""
        if name not in SERIES:
            raise ArgumentError(f"set_series: name must be one of {SERIES}")
        times = np.asarray(times, dtype=np.float64).ravel()
        factors = np.asarray(factors, dtype=np.float64).ravel()
        if times.size != int(getattr(self, f"{name}_series")) or factors.size != times.size:
            raise ArgumentError(f"set_series: {name}_series={getattr(self, f'{name}_series')} rows expected")
        self.handle(f"{name}_table").from_numpy(np.stack([times, factors], axis=1).ravel())

    def records(self):
        """Rows recorded since the last call, then cleared: time, dt, probe
        h / u / v (rows x n_probes) and the cumulative budget vector
        (rows x N_BUDGET); ``overflow`` is True when rows were dropped past
        ``record_capacity``."""
        if int(self.record_capacity) == 0:
            raise ArgumentError("records() requires record_capacity > 0")
        control = self.handle("control").to_numpy()
        every = int(self.record_interval.read())
        done = int(control[K_STEP]) // every if every > 0 else 0
        rows = max(0, min(done - int(control[K_REC_BASE]), int(self.record_capacity)))
        data = self.handle("records").to_numpy().reshape(int(self.record_capacity), -1)[:rows]
        p = int(self.n_probes)
        out = {
            "time": data[:, 0].copy(), "dt": data[:, 1].copy(),
            "h": data[:, 2:2 + p].copy(), "u": data[:, 2 + p:2 + 2 * p].copy(),
            "v": data[:, 2 + 2 * p:2 + 3 * p].copy(),
            "budget": data[:, 2 + 3 * p:].copy(),
            "overflow": bool(control[K_REC_OVERFLOW]),
        }
        control[K_REC_BASE] = done
        control[K_REC_OVERFLOW] = 0
        self.handle("control").from_numpy(control)
        return out

    def set_inflow_line(self, k, rows, cols, sides, discharge, slope):
        """Make inflow line ``k`` of the boundary faces (rows, cols, sides;
        sides N | W | E | S, one or one per cell) with the total
        ``discharge`` (m3/s) and the energy ``slope`` of its uniform-flow
        distribution; the cells take code inflow and only these faces."""
        if self._edge_plan is not None:
            raise ArgumentError("set_inflow_line: the lines belong to the edges (set_edge)")
        n_lines = int(self.inflow_lines)
        if not 0 <= int(k) < n_lines:
            raise ArgumentError(f"set_inflow_line: line must be in [0, {n_lines})")
        rows = np.asarray(rows, dtype=np.int64).ravel()
        cols = np.asarray(cols, dtype=np.int64).ravel()
        sides = np.broadcast_to(np.asarray(sides), rows.shape)
        if cols.shape != rows.shape or rows.size == 0:
            raise ArgumentError("set_inflow_line: rows and cols must be non-empty and of one size")
        if not (np.all((0 <= rows) & (rows < self.ny)) and np.all((0 <= cols) & (cols < self.nx))):
            raise ArgumentError("set_inflow_line: cell outside the grid")
        bad = [side for side in np.unique(sides) if side not in _SIDES]
        if bad:
            raise ArgumentError(f"set_inflow_line: sides must be in {tuple(_SIDES)}, got {bad}")
        if self.friction != "none" and not float(slope) > 0.0:
            raise ArgumentError("set_inflow_line: slope must be > 0")
        if not self.nodata:
            edge = {"N": rows == 0, "S": rows == self.ny - 1, "W": cols == 0, "E": cols == self.nx - 1}
            periodic = {"periodic_EW": "WE", "periodic_NS": "NS",
                        "periodic_EW_NS": "WENS"}.get(self.boundary, "")
            for side, at_edge in edge.items():
                pick = sides == side
                if np.any(pick & (~at_edge | (side in periodic))):
                    raise ArgumentError(f"set_inflow_line: a {side} face is not a boundary face")
        index = rows * self.nx + cols
        bits = np.array([1 << _SIDES[side] for side in sides], dtype=np.uint8)

        codes = self.handle("boundary_type").to_numpy()
        faces = self.handle("boundary_faces").to_numpy()
        codes[index] = BOUNDARY_CODES["inflow"]
        mask = np.zeros(self.nx * self.ny, dtype=np.uint8)
        np.bitwise_or.at(mask, index, bits)
        faces[index] = mask[index]
        self.handle("boundary_type").from_numpy(codes)
        self.handle("boundary_faces").from_numpy(faces)

        offsets = self.handle("line_offsets").to_numpy()
        cells = self.handle("line_cells").to_numpy()
        groups = [cells[offsets[j]:offsets[j + 1]] for j in range(n_lines)]
        groups[int(k)] = index.astype(np.int32)
        packed = np.concatenate(groups)
        if packed.size > cells.size:
            raise ArgumentError(f"set_inflow_line: {packed.size} faces exceed inflow_line_faces={cells.size}")
        cells[:packed.size] = packed
        offsets = np.concatenate([[0], np.cumsum([g.size for g in groups])]).astype(np.int32)
        self.handle("line_cells").from_numpy(cells)
        self.handle("line_offsets").from_numpy(offsets)
        self.handle("inflow_q").array.fill(0)
        self.handle("inflow_depth").array.fill(0)
        self.handle("line_last").array.fill(-1)
        self.set_line_discharge(k, discharge, slope)

    def set_line_discharge(self, k, discharge, slope=None):
        """Total discharge (m3/s) of inflow line ``k``, and its energy slope
        when given."""
        q = self.handle("line_q").to_numpy()
        q[int(k)] = float(discharge)
        self.handle("line_q").from_numpy(q)
        if slope is not None:
            s = self.handle("line_slope").to_numpy()
            s[int(k)] = float(slope)
            self.handle("line_slope").from_numpy(s)
            last = self.handle("line_last").to_numpy()
            last[int(k)] = -1.0
            self.handle("line_last").from_numpy(last)

    def shear_stress(self, method="friction"):
        """Bed shear stress per cell (Pa) of the current state, (tau_x,
        tau_y) as (ny, nx) arrays; ``method`` friction (friction law of the
        solver) | surface (rho g h water-surface slope); see ``_shear.py``."""
        if method not in SHEAR_METHODS:
            raise ArgumentError(f"shear_stress: method must be one of {SHEAR_METHODS}")
        return self.read_sequence(f"_tau_cell_{method}", CELL_OUT)

    def face_shear_stress(self, method="friction"):
        """Bed shear stress per face (Pa) of the current state: ((tau_x,
        tau_y) on the x faces (ny, nx + 1), (tau_x, tau_y) on the y faces
        (ny + 1, nx)); ``method`` as ``shear_stress``."""
        if method not in SHEAR_METHODS:
            raise ArgumentError(f"face_shear_stress: method must be one of {SHEAR_METHODS}")
        fxx, fxy, fyx, fyy = self.read_sequence(f"_tau_face_{method}", FACE_OUT)
        return (fxx, fxy), (fyx, fyy)

    def froude(self):
        """Froude number |u| / sqrt(g h) per cell, (ny, nx), 0 when dry."""
        return self.read_sequence("_froude_cell", diag.FROUDE_CELL)[0]

    def face_froude(self):
        """Froude number per face: (x faces (ny, nx + 1), y faces (ny + 1,
        nx)), from the averaged states on both sides (``_diagnostics.py``)."""
        return self.read_sequence("_froude_face", diag.FROUDE_FACE)

    def _acceleration_inputs(self, steps):
        u0, v0, t0 = self.field("u"), self.field("v"), self.time
        self.run(int(steps))
        dt = self.time - t0
        if not dt > 0.0:
            raise RuntimeError("acceleration ratio: the run did not advance time")
        return {"acc_u0": u0, "acc_v0": v0, "acc_dt": np.array([dt], dtype=u0.dtype)}

    def acceleration_ratio(self, steps=1):
        """Acceleration ratio R = |du/dt + (u . grad) u| / (g |S_w|) per
        cell, (ny, nx), NaN when dry or S_w = 0. du/dt is the velocity change
        over ``steps`` time steps, which this call runs (the simulation
        advances); the rest is evaluated on the state after them."""
        inputs = self._acceleration_inputs(steps)
        return self.read_sequence("_acc_cell", diag.ACC_CELL, inputs)[0]

    def face_acceleration_ratio(self, steps=1):
        """Acceleration ratio per face (x faces, y faces), as
        ``acceleration_ratio`` (runs ``steps`` time steps)."""
        inputs = self._acceleration_inputs(steps)
        return self.read_sequence("_acc_face", diag.ACC_FACE, inputs)

    def acceleration_ratio_balance(self):
        """Acceleration ratio from the momentum balance du/dt + (u . grad) u
        = g S_w - g S_f: R = |tau_surface - tau_friction| / |tau_surface|
        per cell (``shear_stress``), NaN where tau_surface = 0. Relies on the
        friction law; does not advance the simulation."""
        sx, sy = self.shear_stress("surface")
        fx, fy = self.shear_stress("friction")
        return _ratio(sx, sy, fx, fy)

    def face_acceleration_ratio_balance(self):
        """``acceleration_ratio_balance`` per face (x faces, y faces), from
        ``face_shear_stress``."""
        (sxx, sxy), (syx, syy) = self.face_shear_stress("surface")
        (fxx, fxy), (fyx, fyy) = self.face_shear_stress("friction")
        return _ratio(sxx, sxy, fxx, fxy), _ratio(syx, syy, fyx, fyy)

    def secondary_angle(self):
        """Deviation delta (rad) of the bed shear stress from the
        depth-averaged velocity due to the secondary flow, per cell (ny,
        nx), positive towards +e_n = (-v, u) / |U|: tan(delta) =
        A I / |U|, A = (2 / kappa^2)(1 - alpha / 2), alpha = u* / (kappa |U|)
        clamped to [0, 1/2], u* from the ``friction`` bed shear stress; 0
        where |U| < ``secondary_umin`` or without ``secondary_flow``."""
        if self.secondary_flow == "none":
            return np.zeros((self.ny, self.nx))
        kappa = float(self.karman.read())
        rho = float(self.rho.read())
        u, v, s = self.field("u"), self.field("v"), self.field("spiral")
        speed = np.hypot(u, v)
        tx, ty = self.shear_stress("friction")
        moving = speed >= float(self.secondary_umin.read())
        safe = np.where(moving, speed, 1.0)
        alpha = np.clip(np.sqrt(np.hypot(tx, ty) / rho) / (kappa * safe), 0.0, 0.5)
        a = 2.0 / kappa ** 2 * (1.0 - alpha / 2.0)
        return np.where(moving, np.arctan(a * s / safe), 0.0)

    def _clock(self, index):
        return float(self.handle("clock").to_numpy()[index])

    time = property(lambda self: self._clock(C_TIME), doc="Simulated time (s).")
    dt = property(lambda self: self._clock(C_DT), doc="Time step of the last step (s).")
    steps = property(lambda self: int(self.handle("control").to_numpy()[K_STEP]),
                     doc="Steps run since initialize.")
    restarts = property(lambda self: int(self.handle("control").to_numpy()[K_TOTAL_RESTARTS]),
                        doc="First stages recomputed with a smaller dt since initialize.")
    outlet_mask = property(lambda self: GridMaskAccessor(self, "OUTLET_MASK", "outlet='mask'"))
    nodata_mask = property(lambda self: GridMaskAccessor(self, "NODATA_MASK", "nodata=True"))


class FuswProgram(FuswHost, Model):
    """FullSWOF 2D shallow-water model (module docstring)."""

    @classmethod
    def declare(cls, d):
        declare_fusw(d)



__all__ = ["FuswProgram", "FuswHost", "declare_fusw", "BOUNDARY_CODES"]
