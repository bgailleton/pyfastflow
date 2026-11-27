"""CuPy MFD flow model with optional local-minima resolution.

The public pipeline is deliberately small::

    flow = MFDFlowProgram(backend, nx=nx, ny=ny,
                          local_minima="cordonnier_carve")
    flow.z.from_numpy(dem)
    flow.route()
    flow.snapshot_receivers()
    flow.resolve_minima()
    flow.prepare_mfd_surface()
    flow.build_topology()
    flow.accumulate()

``local_minima="none"`` makes the first call a true no-op. Its topology is
the raw downslope MFD graph, so flow may terminate in interior sinks.
Cordonnier carve uses receiver-rank gating. ``fill_cordonnier`` instead derives
a filled elevation from the carved paths, then runs ordinary MFD on that field
with receiver distance only as an epsilon flat ordering. Reconstruction uses
its own filled surface and path-distance tie breaker. ``quantized_weight=True``
(the default) stores eight max-normalized unsigned-byte scores per cell;
accumulation renormalizes their sum so the complete discharge is still
partitioned.

To route on a tree or Voronoi grid, pass it with its dimensions; every array
then has ``tree.capacity`` entries on one row, the tree stays open after
``close``, and flow partitions by slope times face width::

    flow = MFDFlowProgram(be, tree=tree, **tree.dims)

``reconstruct_epsilon`` needs the raster and is unavailable on a tree."""

from pyfastflow.core.context.errors import ProgramError
from pyfastflow.core.model import BorrowedParams, Dim, Model
from pyfastflow.flow._cupy_mfd_topology import direction_mask
from pyfastflow.flow._program_cupy import _cupy_only
from pyfastflow.grid import make_grid_group, make_grid_parameters

from . import _mfd_program_steps as st

MINIMA = ("none", "reconstruct_epsilon", "cordonnier_carve", "fill_cordonnier")


def _grid_structure(be, *, nx, ny, dx, tree=None, **_):
    _cupy_only(be)
    if tree is not None:
        if (nx, ny) != (tree.capacity, 1):
            raise ProgramError(f"tree: dims must be tree.dims {tree.dims}, got nx={nx}, ny={ny}")
        if dx != 1.0:
            raise ProgramError("tree: dx belongs to the tree")
        return tree.group
    return make_grid_group(be, topology="D8", boundary="normal", outlet="edge")


def _grid_parameters(be, pool, *, nx, ny, dx, tree=None, **_):
    if tree is not None:
        return BorrowedParams(tree.parameters)
    return make_grid_parameters(be, pool, nx, ny, dx, topology="D8", outlet="edge")


class MFDFlowProgram(Model):
    """Multiple-flow routing and accumulation (module docstring).

    Sequences: ``route``, ``snapshot_receivers``, ``resolve_minima``,
    ``prepare_mfd_surface``, ``build_topology``, ``accumulate`` (each
    following ``local_minima``) and ``compute_rank`` /
    ``compute_cordonnier_fill``.

    Author: B.G (11/2026)
    """

    @classmethod
    def declare(cls, d):
        d.dim("ny").dim("nx")
        d.config("ny").config("nx")
        d.config("local_minima", choices=MINIMA, default="cordonnier_carve")
        d.config("dx", default=1.0)
        d.config("tree", default=None)
        d.config("quantized_weight", choices=(False, True), default=True)
        shape = (Dim("ny"), Dim("nx"))
        flat = (Dim("ny") * Dim("nx"),)
        d.param("source", "auto", "f32", value=1.0, shape=shape)
        for name in ("ndep", "pass_index", "active"):
            d.param(name, "scalar", "i32", value=0)

        d.data("z", "f32", shape, role="input", shape_source=True)
        d.data("drainage", "f32", shape, role="output")
        d.data("filled", "f32", shape, role="output")
        d.data("rec", "i32", shape, role="output")
        for name in ("rec_initial", "rank_ancestor", "rank_ancestor_alt", "rank", "rank_alt",
                     "bid", "rec_jump", "basin_saddlenode", "basin_route", "b_rcv",
                     "parent", "epsilon_ancestor", "epsilon_ancestor_work", "mfd_frontier0",
                     "mfd_frontier1", "indegree", "counters", "queued_gen"):
            d.data(name, "i32", flat, role="internal")
        for name in ("z_prime", "epsilon_distance", "epsilon_distance_work"):
            d.data(name, "f32", flat, role="internal")
        for name in ("is_border", "rerouted"):
            d.data(name, "u8", flat, role="internal")
        d.data("directions",
               lambda config: direction_mask(8 if config["tree"] is None else config["tree"].n_neighbours)[0],
               flat, role="internal")
        for name in ("basin_saddle", "outlet"):
            d.data(name, "i64", flat, role="internal")
        d.data("weights", lambda config: "u8" if config["quantized_weight"] else "f32",
               lambda values: (max(8, 0 if values["tree"] is None else values["tree"].n_neighbours)
                               * values["ny"] * values["nx"],), role="internal")
        d.data("frontier", "i32", (2 * Dim("ny") * Dim("nx"),), role="internal")
        d.data("mfd_count", "i32", (3,), role="internal")
        d.data("mfd_barrier", "u32", (1,), role="internal")

        d.group("grid", _grid_structure, _grid_parameters)
        for name, factory in (("route", st.route_factory), ("snapshot_receivers", st.snapshot_factory),
                              ("compute_rank", st.rank_factory), ("compute_cordonnier_fill", st.fill_factory),
                              ("resolve_minima", st.resolve_factory), ("prepare_mfd_surface", st.prepare_factory),
                              ("build_topology", st.topology_factory), ("accumulate", st.accumulation_factory)):
            d.sequence(name, factory, alias=st.ALIAS)


def build_mfd_flow_program() -> type:
    """The MFD flow model class."""
    return MFDFlowProgram


__all__ = ["MFDFlowProgram", "build_mfd_flow_program"]
