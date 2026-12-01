"""Declarations shared by every GraphFlood model (CuPy only).

``declare_graphflood(d)`` fills a model's declarations with what all
GraphFlood models have in common:

- config: ``dx``, ``topology`` (D4|D8), ``boundary``, ``outlet``,
  ``nodata`` (the grid group), ``friction_law`` and ``mfd_local_minima``
  (how the MFD graph crosses local minima; default carve_cordonnier);
- params: ``precipitation`` (the only input: rain rate, m/s, const, scalar
  or field; point discharges enter as Q / dx^2 on their cell),
  ``friction_coefficient``, ``friction_exponent`` and ``carve_slope_min``;
- data: ``z`` (input), ``h`` (state), ``Qi``, ``Qo`` and ``rec`` (outputs) plus the
  routing buffers;
- sequences: initial surfaces (``reset_h``, ``initialize_h_from_fill``,
  ``fill_hydraulic_surface``), the local-minima dispatches, the MFD
  topology, ``prepare_frontier`` and ``accumulate`` (rain accumulated into
  Qi). ``TOPOLOGY`` is that chain in pipeline order.

``declare_graphflood(d, supports_tree=True)`` adds the ``tree`` config: a D4
quadtree replaces the grid group, every array has ``tree.capacity`` entries on
one row, and ``dx``, ``boundary``, ``outlet`` and ``nodata`` belong to the tree.
``declare_graphflood(d, structure=(build, options))`` makes the model
build and own that grid instead (``Declarations.structure`` ``tree``,
from the ``options`` keyword arguments, ``dx`` among them; it sets ``nx``,
``ny`` and ``topology``).

``declare_warmup(d)`` adds the analytical hillslope warm-up: ``warmup_relaxation``
and ``depth_cap`` params and the private pipeline ``_warmup_pass`` (TOPOLOGY
then a local analytical update with target and depth capped at depth_cap).

``GraphFloodHost`` gives the shared host method (``fill_topography``) and
the ``outlet_mask``/``nodata_mask`` accessors.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ProgramError
from pyfastflow.core.model import BorrowedParams, Dim
from pyfastflow.flow import direction_mask
from pyfastflow.flow._program_cupy import _cupy_only, _reconstruct_epsilon_factory, noop
from pyfastflow.grid import make_grid_group, make_grid_parameters
from pyfastflow.grid._mask import GridMaskAccessor as _GridMaskAccessor

from ._relax import WARMUP_NAMES, _capped_local_analytical_update_factory
from ._routing import (
    ACCUMULATION_NAMES, CARVE_TOPOLOGY_NAMES, FILLED_TOPOLOGY_NAMES, FRONTIER_NAMES,
    RECONSTRUCTED_TOPOLOGY_NAMES, TOPOLOGY_NAMES, _accumulation_factory, _carve_topology_factory,
    _filled_topology_factory, _frontier_factory, _reconstructed_topology_factory, _topology_factory, n_slots,
)
from ._surface import (
    CARVE_NAMES, RANK_NAMES, _carve_factory, _copy_fill_depth_factory, _cordonnier_carve_factory,
    _cordonnier_fill_factory, _make_surface_factory, _merge_fill_depth_factory, _rank_factory,
    _refresh_hydraulic_surface_factory, _reset_h_factory, _route_factory, _snapshot_factory,
    fill_surface_names,
)

FLAT = Dim("ny") * Dim("nx")
SHAPE = (Dim("ny"), Dim("nx"))

TOPOLOGY = (
    "make_surface", "route_local_minima", "snapshot_local_minima",
    "resolve_minima", "prepare_mfd_surface", "refresh_hydraulic_surface",
    "build_topology", "prepare_frontier", "accumulate",
)

_CORDONNIER = ("rank_cordonnier", "fill_cordonnier", "carve_cordonnier")


def _minima_cases(cordonnier, reconstruct):
    cases = dict.fromkeys(_CORDONNIER, cordonnier) if isinstance(
        cordonnier, str) else dict(zip(_CORDONNIER, cordonnier))
    cases["reconstruct_epsilon"] = reconstruct
    return cases


def _epsilon_fits(config):
    """Whether the grid admits the epsilon reconstruction (``_reconstruct_epsilon_factory``)."""
    nx, ny = int(config["nx"]), int(config["ny"])
    return nx * ny >= 4 * max(nx, ny) + 2


def _grid_structure(be, *, nx, ny, topology, boundary, outlet, nodata, tree=None, dx=1.0, **_):
    _cupy_only(be)
    if tree is not None:
        if (nx, ny) != (tree.capacity, 1):
            raise ProgramError(f"tree: dims must be tree.dims {tree.dims}, got nx={nx}, ny={ny}")
        if topology != tree.topology:
            raise ProgramError(f"tree: topology {topology!r} differs from the tree's {tree.topology!r}")
        if (dx, boundary, outlet, nodata) != (1.0, "normal", "edge", False):
            raise ProgramError("tree: dx, boundary, outlet and nodata belong to the tree")
        return tree.group
    return make_grid_group(be, topology=topology, boundary=boundary, outlet=outlet, nodata=nodata)


def _grid_parameters(be, pool, *, nx, ny, topology, outlet, nodata, tree=None, dx=1.0, **_):
    if tree is not None:
        return BorrowedParams(tree.parameters)
    return make_grid_parameters(be, pool, nx, ny, dx, topology=topology, outlet=outlet, nodata=nodata)


def declare_graphflood(d, *, supports_tree=False, structure=None):
    """The shared GraphFlood declarations (see module doc)."""
    if structure is not None:
        build, options = structure
        d.structure("tree", build, options=options,
                    dims=lambda tree: {**tree.dims, "topology": tree.topology})
    elif supports_tree:
        d.config("tree", default=None)
    d.dim("ny").dim("nx")
    d.config("ny").config("nx")
    if structure is None:
        d.config("dx", default=1.0)
    d.config("topology", choices=("D4", "D8"), default="D8")
    d.config("boundary", choices=("normal", "periodic_EW", "periodic_NS"), default="normal")
    d.config("outlet", choices=("edge", "mask"), default="edge")
    d.config("nodata", choices=(False, True), default=False)
    d.config("friction_law", choices=("manning",), default="manning")
    d.config("mfd_local_minima", choices=_CORDONNIER + ("reconstruct_epsilon",), default="carve_cordonnier")

    d.param("precipitation", "auto", "f32", value=0.0, shape=SHAPE)
    d.param("friction_coefficient", "auto", "f32", value=0.033, shape=SHAPE)
    d.param("friction_exponent", "auto", "f32", value=2.0 / 3.0, shape=SHAPE)
    d.param("carve_slope_min", "auto", "f32", value=1.0e-4, shape=SHAPE)
    for name in ("ndep", "pass_index", "active"):
        d.param(name, "scalar", "i32", value=0)

    d.data("z", "f32", SHAPE, role="input", shape_source=True)
    d.data("h", "f32", SHAPE, role="state")
    d.data("Qi", "f32", SHAPE, role="output")
    d.data("Qo", "f32", SHAPE, role="output")
    d.data("surface", "f32", SHAPE, role="internal")
    d.data("hydraulic_surface", "f64", SHAPE, role="internal")
    d.data("rec", "i32", SHAPE, role="output")
    for data in ("rec_initial", "rank_ancestor", "rank_ancestor_alt", "rank", "rank_alt", "bid",
                 "basin_saddlenode", "basin_route", "b_rcv", "mfd_frontier0", "mfd_frontier1", "indegree"):
        d.data(data, "i32", (FLAT,), role="internal")
    for data in ("z_prime", "steepest_slope", "flow_width"):
        d.data(data, "f32", (FLAT,), role="internal")
    d.data("weights", "f32", lambda values: (max(8, n_slots(values)) * values["ny"] * values["nx"],),
           role="internal")
    for data in ("is_border", "hydraulic_conditioned"):
        d.data(data, "u8", (FLAT,), role="internal")
    d.data("directions", lambda config: direction_mask(n_slots(config))[0], (FLAT,), role="internal")
    for data in ("basin_saddle", "basin_outlet"):
        d.data(data, "i64", (FLAT,), role="internal")
    d.data("mfd_count", "i32", (3,), role="internal")
    d.data("mfd_barrier", "u32", (1,), role="internal")
    # One-shot fill scratch, released to the pool after each call.
    for data in ("fill_parent", "fill_epsilon_ancestor", "fill_epsilon_ancestor_work",
                 "fill_counters", "fill_queued_gen"):
        d.data(data, "i32", (FLAT,), lifetime="temp")
    for data in ("fill_epsilon_distance", "fill_epsilon_distance_work"):
        d.data(data, "f32", (FLAT,), lifetime="temp")
    d.data("fill_frontier", "i32", (2 * FLAT,), lifetime="temp")
    d.group("grid", _grid_structure, _grid_parameters)

    # Initial surfaces.
    d.sequence("reset_h", _reset_h_factory)
    d.sequence("reconstruct_fill_surface", _reconstruct_epsilon_factory,
               alias=fill_surface_names("z", "surface"), when=_epsilon_fits)
    d.sequence("copy_fill_depth", _copy_fill_depth_factory, alias={"filled": "surface"})
    d.pipeline("initialize_h_from_fill", ("reconstruct_fill_surface", "copy_fill_depth"))
    d.sequence("make_surface", _make_surface_factory)
    d.sequence("refresh_hydraulic_surface", _refresh_hydraulic_surface_factory)
    d.sequence("reconstruct_hydraulic_surface", _reconstruct_epsilon_factory,
               alias=fill_surface_names("surface", "z_prime", distance="surface"), when=_epsilon_fits)
    d.sequence("copy_hydraulic_fill_depth", _merge_fill_depth_factory,
               alias={"filled": "z_prime", "conditioned": "is_border"})
    d.pipeline("fill_hydraulic_surface", ("make_surface", "reconstruct_hydraulic_surface",
                                          "copy_hydraulic_fill_depth", "refresh_hydraulic_surface"))

    # Local minima and MFD topology.
    d.sequence("route", _route_factory, alias={"surface": "hydraulic_surface"})
    d.sequence("snapshot_receivers", _snapshot_factory)
    d.sequence("skip_local_minima", lambda be, view, config: noop())
    d.sequence("resolve_cordonnier", _carve_factory, alias=CARVE_NAMES)
    d.sequence("compute_rank", _rank_factory, alias=RANK_NAMES)
    d.sequence("compute_cordonnier_fill", _cordonnier_fill_factory)
    d.sequence("compute_cordonnier_carve", _cordonnier_carve_factory)
    d.sequence("build_rank_topology", _topology_factory, alias=TOPOLOGY_NAMES)
    d.sequence("build_fill_topology", _filled_topology_factory, alias=FILLED_TOPOLOGY_NAMES)
    d.sequence("build_carve_topology", _carve_topology_factory, alias=CARVE_TOPOLOGY_NAMES)
    d.sequence("build_reconstructed_topology", _reconstructed_topology_factory,
               alias=RECONSTRUCTED_TOPOLOGY_NAMES)
    on = "mfd_local_minima"
    d.dispatch("route_local_minima", on, _minima_cases("route", "skip_local_minima"))
    d.dispatch("snapshot_local_minima", on, _minima_cases("snapshot_receivers", "skip_local_minima"))
    d.dispatch("resolve_minima", on, _minima_cases("resolve_cordonnier", "reconstruct_hydraulic_surface"))
    d.dispatch("prepare_mfd_surface", on, _minima_cases(
        ("compute_rank", "compute_cordonnier_fill", "compute_cordonnier_carve"), "copy_hydraulic_fill_depth"))
    d.dispatch("build_topology", on, _minima_cases(
        ("build_rank_topology", "build_fill_topology", "build_carve_topology"), "build_reconstructed_topology"))

    # Rain accumulation over the MFD graph.
    d.sequence("prepare_frontier", _frontier_factory, alias=FRONTIER_NAMES)
    d.sequence("accumulate", _accumulation_factory, alias=ACCUMULATION_NAMES)


def declare_warmup(d):
    """The capped analytical hillslope warm-up (see module doc)."""
    d.param("warmup_relaxation", "auto", "f32", value=0.6)
    d.param("depth_cap", "auto", "f32", value=0.5)
    d.sequence("update_depth_capped", _capped_local_analytical_update_factory, alias=WARMUP_NAMES)
    d.pipeline("_warmup_pass", TOPOLOGY + ("update_depth_capped",))


class GraphFloodHost:
    """Host methods and mask accessors of every GraphFlood model."""

    outlet_mask = property(lambda self: _GridMaskAccessor(self, "OUTLET_MASK", "outlet='mask'"))
    nodata_mask = property(lambda self: _GridMaskAccessor(self, "NODATA_MASK", "nodata=True"))

    def fill_topography(self):
        """Replace z by its reconstructed epsilon fill and set h to 0.

        Depressions become topography (flat lakes with epsilon gradients).
        ``initialize_h_from_fill`` instead keeps z and fills them with water.
        """
        self.reconstruct_fill_surface()
        z = self.handle("z").array
        z[...] = self.handle("surface").array.reshape(z.shape)
        self.reset_h()
