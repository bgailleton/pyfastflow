"""CuPy SFD flow model: routing, local-minima resolution, and accumulation.

Typical use::

    flow = SFDFlowProgram(
        Backend.from_name("cupy"),
        nx=2048,
        ny=2048,
        accumulation="pointer_jump_push",
        local_minima="cordonnier_carve",
        dx=30.0,
    )
    flow.z.from_numpy(dem.astype("float32"))
    flow.route()
    flow.resolve_minima()
    flow.accumulate()
    area = flow.drainage.array
    flow.close()

``local_minima="reconstruct_epsilon"`` derives the receiver graph directly
from reconstruction's acyclic parent links. It also exposes ``filled`` and
``epsilon_distance``; SFD itself does not need to re-derive receivers from
those two fields.

To route on a quadtree, pass it with its dimensions; every array then has
``tree.capacity`` entries on one row, and the tree stays open after ``close``::

    flow = SFDFlowProgram(be, tree=tree, topology=tree.topology, **tree.dims)
    flow.source.from_numpy(cell_area)  # shape (1, capacity); area per leaf, zero on spare entries

``dx``, ``boundary``, ``outlet``, ``nodata`` and ``dynamic_grid`` then belong to
the tree and must keep their defaults. ``reconstruct_epsilon`` and
``compute_slope_correction`` need the raster and are unavailable on a tree.
"""

from pyfastflow.core.model import REQUIRED, BorrowedParams, Dim, Kernel, Model
from pyfastflow.core.context.errors import ProgramError
from pyfastflow.flow import (
    BOUNDARIES,
    LOCAL_MINIMA,
    RECEIVER_MODES,
    TOPOLOGIES,
    make_accumulation,
    make_depression_solver,
    make_depressions,
    make_receivers,
)
from pyfastflow.flow._program_cupy import _cupy_only, _reconstruct_epsilon_factory, noop
from pyfastflow.grid import make_grid_group, make_grid_parameters
from pyfastflow.grid._mask import GridMaskAccessor

_RASTER_ONLY = (1.0, "normal", "edge", False, False)


def _grid_structure(be, *, nx, ny, dx, topology, boundary, outlet, nodata, dynamic_grid, tree, **_):
    _cupy_only(be)
    if tree is not None:
        if (nx, ny) != (tree.capacity, 1):
            raise ProgramError(f"tree: dims must be tree.dims {tree.dims}, got nx={nx}, ny={ny}")
        if topology != tree.topology:
            raise ProgramError(f"tree: topology {topology!r} differs from the tree's {tree.topology!r}")
        if (dx, boundary, outlet, nodata, dynamic_grid) != _RASTER_ONLY:
            raise ProgramError("tree: dx, boundary, outlet, nodata and dynamic_grid belong to the tree")
        return tree.group
    return make_grid_group(be, topology=topology, boundary=boundary, outlet=outlet, nodata=nodata)


def _grid_parameters(be, pool, *, nx, ny, dx, topology, outlet, nodata, dynamic_grid, tree, **_):
    if tree is not None:
        return BorrowedParams(tree.parameters)
    mode = "scalar" if dynamic_grid else "const"
    return make_grid_parameters(be, pool, nx, ny, dx, topology=topology, outlet=outlet, nodata=nodata,
                                nx_mode=mode, ny_mode=mode, dx_mode=mode)


def _route_factory(be, view, config):
    _cupy_only(be)
    return make_receivers(be, view["grid"], topology=config["topology"],
                          mode=config["receiver_mode"])["receivers"]


def _slope_correction_factory(_be, view, config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void sfd_slope_correction(
    const float* z, const int* rec, float* correction,
    const float* min_slope, const float* max_correction) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n()$) return;
    correction[i] = 1.0f;
    int r = rec[i];
    if (r == i || !$ctx.grid.is_active(i)$) return;
    float length = $ctx.grid.dist_between_nodes(i, r)$;
    float drop = z[i] - z[r];
    if (!(length > 0.0f) || !(drop > 0.0f) || !isfinite(drop)) return;
    // Fit unsigned x/y gradient components to all downhill neighbour slopes.
    // D4 recovers the cardinal estimate; D8 also incorporates diagonals.
    float axx = 0.0f, axy = 0.0f, ayy = 0.0f;
    float bx = 0.0f, by = 0.0f, strongest = 0.0f;
    for (int k = 0; k < $ctx.grid.N_NEIGHBOURS.get(0)$; ++k) {{
        int j = $ctx.grid.neighbour(i, k)$;
        if (j < 0 || !$ctx.grid.is_active(j)$) continue;
        float dz = z[i] - z[j];
        if (!(dz > 0.0f) || !isfinite(dz)) continue;
        int dr, dc;
        $ctx.grid.delta(k, &dr, &dc)$;
        float norm = sqrtf((float)(dr * dr + dc * dc));
        float ux = abs(dc) / norm, uy = abs(dr) / norm;
        float s = dz / $ctx.grid.dist(i, k)$;
        axx += ux * ux; axy += ux * uy; ayy += uy * uy;
        bx += ux * s; by += uy * s;
        strongest = fmaxf(strongest, s);
    }}
    float determinant = axx * ayy - axy * axy;
    float gradient = strongest;
    if (determinant > 1.0e-6f) {{
        float gx = fmaxf((bx * ayy - by * axy) / determinant, 0.0f);
        float gy = fmaxf((by * axx - bx * axy) / determinant, 0.0f);
        gradient = hypotf(gx, gy);
    }}
    if (!(gradient > 0.0f) || !isfinite(gradient)) return;
    float link_slope = fmaxf(drop / length, min_slope[0]);
    correction[i] = fmaxf(fminf(gradient / link_slope, max_correction[0]),
                          1.0e-6f);
}}''', domain=n, grid=view["grid"])


def _clear_inactive_factory(_be, _view, config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void sfd_clear_inactive(
    int* rec, const int* active_n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < {n} && i >= active_n[0]) rec[i] = i;
}}''', domain=n)


def _restore_outlets_factory(_be, view, config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void sfd_restore_outlets(
    float* z, const float* boundary_z) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.grid.n()$) return;
    if ($ctx.grid.can_out(i)$) z[i] = boundary_z[i];
}}''', domain=n, grid=view["grid"])


def _resolve_factory(be, view, config):
    minima = config["local_minima"]
    if minima == "none":
        return noop()
    if minima == "reconstruct_epsilon":
        return _reconstruct_epsilon_factory(be, view, config)
    _cupy_only(be)
    reroute = "carve" if minima == "cordonnier_carve" else "jump"
    n = config["nx"] * config["ny"]
    deps = make_depressions(be, view["grid"], method="optimized", reroute=reroute, n_flat=n)
    return make_depression_solver(be, deps, method="optimized", reroute=reroute)


def _accumulate_factory(be, view, config):
    n = config["nx"] * config["ny"]
    if config["accumulation"] in ("pointer_jump_push", "pj"):
        return make_accumulation(be, view["grid"], method="pointer_jump_push", n_flat=n)["sequence"]
    tree = config["tree"]
    nk = tree.n_neighbours if tree is not None else (8 if config["topology"] == "D8" else 4)
    return make_accumulation(be, view["grid"], method="rake_compress", n_flat=n, n_neighbours=nk)["sequence"]


def _donor_shape(values):
    tree = values["tree"]
    slots = 8 if tree is None else tree.n_neighbours
    return (slots * values["ny"] * values["nx"],)


class SFDFlowProgram(Model):
    """Single-flow routing, local-minima resolution and accumulation (module docstring).

    Sequences: ``route`` (``receiver_mode``), ``resolve_minima``
    (``local_minima``), ``accumulate`` (``accumulation``),
    ``compute_slope_correction``, ``clear_inactive_receivers`` and
    ``restore_outlets``.

    Author: B.G (11/2026)
    """

    outlet_mask = property(lambda self: GridMaskAccessor(self, "OUTLET_MASK", "outlet='mask'"))
    nodata_mask = property(lambda self: GridMaskAccessor(self, "NODATA_MASK", "nodata=True"))

    @classmethod
    def declare(cls, d):
        d.dim("ny").dim("nx")
        d.config("ny").config("nx")
        d.config("local_minima", choices=LOCAL_MINIMA, default="cordonnier_carve")
        d.config("accumulation", choices=("rake_compress", "pointer_jump_push", "pj"), default="pointer_jump_push")
        d.config("dx", default=1.0)
        d.config("topology", choices=TOPOLOGIES, default="D8")
        d.config("boundary", choices=BOUNDARIES, default="normal")
        d.config("outlet", choices=("edge", "mask"), default="edge")
        d.config("nodata", choices=(False, True), default=False)
        d.config("dynamic_grid", choices=(False, True), default=False)
        d.config("tree", default=None)
        d.config("receiver_mode", choices=RECEIVER_MODES, default="steepest")
        shape = (Dim("ny"), Dim("nx"))
        flat = (Dim("ny") * Dim("nx"),)
        d.param("receiver_seed", "auto", "i32", value=0)
        d.param("source", "auto", "f32", value=1.0, shape=shape)
        for name in ("ndep", "pass_index", "active", "rake_iteration", "active_n"):
            d.param(name, "scalar", "i32", value=0)
        d.param("min_link_slope", "scalar", "f32", value=1.0e-6)
        d.param("max_slope_correction", "scalar", "f32", value=100.0)

        d.data("z", "f32", shape, role="input", shape_source=True)
        d.data("boundary_z", "f32", shape, role="input")
        d.data("rec", "i32", shape, role="output")
        for name in ("drainage", "slope_correction", "filled", "epsilon_distance"):
            d.data(name, "f32", shape, role="output")
        for name in ("bid", "rec_jump", "basin_saddlenode", "basin_route", "b_rcv", "parent",
                     "epsilon_ancestor", "epsilon_ancestor_work", "counters", "queued_gen"):
            d.data(name, "i32", flat, role="internal")
        for name in ("z_prime", "epsilon_distance_work"):
            d.data(name, "f32", flat, role="internal")
        for name in ("is_border", "rerouted"):
            d.data(name, "u8", flat, role="internal")
        for name in ("basin_saddle", "basin_outlet"):
            d.data(name, "i64", flat, role="internal")
        d.data("frontier", "i32", (2 * Dim("ny") * Dim("nx"),), role="internal")
        for name in ("pj_work", "pj_work2", "rake_src", "ndonors", "ndonors_alt"):
            d.data(name, "i32", flat, lifetime="temp")
        for name in ("pj_q_work", "rake_q_alt"):
            d.data(name, "f32", flat, lifetime="temp")
        for name in ("donors", "donors_alt"):
            d.data(name, "i32", _donor_shape, lifetime="temp")

        d.group("grid", _grid_structure, _grid_parameters)
        d.sequence("route", _route_factory, alias={"SEED": "receiver_seed"})
        d.sequence("compute_slope_correction", _slope_correction_factory, alias={
            "correction": "slope_correction", "min_slope": "min_link_slope.handle",
            "max_correction": "max_slope_correction.handle"})
        d.sequence("clear_inactive_receivers", _clear_inactive_factory, alias={"active_n": "active_n.handle"})
        d.sequence("restore_outlets", _restore_outlets_factory)
        d.sequence("resolve_minima", _resolve_factory, alias={"outlet": "basin_outlet"})
        d.sequence("accumulate", _accumulate_factory, alias={
            "q": "drainage", "SOURCE": "source", "ITER": "rake_iteration",
            "work": "pj_work", "work2": "pj_work2", "q_work": "pj_q_work",
            "q_alt": "rake_q_alt", "src": "rake_src"})


def build_sfd_flow_program() -> type:
    """The SFD flow model class."""
    return SFDFlowProgram


__all__ = ["SFDFlowProgram", "build_sfd_flow_program"]
