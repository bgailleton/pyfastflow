"""Assembly of the sediment-free, CuPy-only GOLEM model.

The steps shared with :mod:`.sed` (routing, local minima, accumulation,
uplift, outlet capture and restoration) and the pipelines are declared by
:func:`declare_steps` and :func:`declare_pipelines`.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ProgramError
from pyfastflow.core.model import BorrowedParams, Dim, Kernel, Model
from pyfastflow.flow import make_accumulation, make_receivers
from pyfastflow.flow._program_cupy import _cupy_only, noop
from pyfastflow.flow.sfd import _resolve_factory
from pyfastflow.grid import make_grid_group, make_grid_parameters
from pyfastflow.grid._mask import GridMaskAccessor

from ._fluvial import FLUVIAL_NAMES, fluvial_factory
from ._hillslope import HILLSLOPE_NAMES, hillslope_factory

#: Names the pointer-jump accumulation reads, by the Golem models' data and parameters.
ACCUMULATION_NAMES = {"q": "drainage_area", "SOURCE": "source", "work": "pj_work",
                      "work2": "pj_work2", "q_work": "pj_q_work"}
LOCAL_MINIMA = ("none", "reconstruct_epsilon", "cordonnier_carve", "cordonnier_jump")


def declare_common(d, *, tree):
    """Dims, grid configs, routing parameters and the routing/depression storage of both models."""
    d.dim("ny").dim("nx")
    d.config("ny").config("nx").config("dx", default=1.0)
    d.config("topology", choices=("D4", "D8"), default="D8")
    d.config("boundary", choices=("normal", "periodic_EW", "periodic_NS"), default="normal")
    d.config("outlet", choices=("edge", "mask"), default="edge")
    d.config("nodata", choices=(False, True), default=False)
    d.config("local_minima", choices=LOCAL_MINIMA, default="cordonnier_carve")
    d.config("diffusion_iterations", default=20)
    if tree:
        d.config("tree", default=None)
    shape = (Dim("ny"), Dim("nx"))
    flat = (Dim("ny") * Dim("nx"),)
    for name, value in (("dt", 1.0), ("m", 0.4), ("n", 1.0), ("slope_floor", 1.0e-6), ("source", 1.0),
                        ("uplift", 0.0), ("hillslope_diffusivity", 0.0)):
        # ``auto`` stores a uniform parameter as a constant and accepts a
        # full-grid field when spatially variable physics is needed.
        d.param(name, "auto", "f32", value=value, shape=shape)
    for name in ("ndep", "pass_index", "active"):
        d.param(name, "scalar", "i32", value=0)
    d.data("z", "f32", shape, role="state", shape_source=True)
    d.data("outlet_z", "f32", shape, role="state")
    d.data("rec", "i32", shape, role="output")
    for name in ("drainage_area", "filled", "epsilon_distance"):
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
    # Solver workspaces return to the model pool after their operation.
    for name in ("pj_work", "pj_work2"):
        d.data(name, "i32", flat, lifetime="temp")
    for name in ("pj_q_work", "diffusion_z0", "diffusion_a", "diffusion_b"):
        d.data(name, "f32", flat, lifetime="temp")
    d.group("grid", _grid_structure, _grid_parameters)


def _grid_structure(be, *, nx, ny, dx, topology, boundary, outlet, nodata, tree=None, **_):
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


def _grid_parameters(be, pool, *, nx, ny, dx, topology, outlet, nodata, tree=None, **_):
    if tree is not None:
        return BorrowedParams(tree.parameters)
    return make_grid_parameters(be, pool, nx, ny, dx, topology=topology, outlet=outlet, nodata=nodata)


def _kernel(tag, name, args, body, view, config):
    n = config["nx"] * config["ny"]
    body = body.format(n=n).lstrip("\n")
    return Kernel(f'''extern "C" __global__ void {tag}_{name}({args}) {{
                int i = blockIdx.x * blockDim.x + threadIdx.x;
{body}
            }}''', domain=n, grid=view["grid"])


def _route(be, view, config):
    _cupy_only(be)
    return make_receivers(be, view["grid"], topology=config["topology"], mode="steepest")["receivers"]


def _accumulate(be, view, config):
    _cupy_only(be)
    return make_accumulation(be, view["grid"], method="pointer_jump_push",
                             n_flat=config["nx"] * config["ny"])["sequence"]


def _scale_drainage_area(tag):
    def factory(be, view, config):
        if config.get("tree") is not None:
            return noop()
        return _kernel(tag, "scale_drainage_area", "float* area", '''
                if (i >= {n}) return;
                if (!$ctx.grid.is_active(i)$) {{ area[i] = 0.0f; return; }}
                float dx = $ctx.grid.dx(i)$;
                area[i] *= dx * dx;''', view, config)
    return factory


def declare_steps(d, tag):
    """The sequences both models share; their kernels are named ``tag_*``."""
    def kernel(name, args, body):
        return lambda be, view, config: _kernel(tag, name, args, body, view, config)

    d.sequence("route", _route)
    d.sequence("resolve_minima", _resolve_factory, alias={"outlet": "basin_outlet"})
    d.sequence("accumulate", _accumulate, alias=ACCUMULATION_NAMES)
    d.sequence("scale_drainage_area", _scale_drainage_area(tag), alias={"area": "drainage_area"})
    d.sequence("apply_uplift", kernel("apply_uplift", "float* z", '''
                if (i >= {n} || !$ctx.grid.is_active(i)$ || $ctx.grid.can_out(i)$)
                    return;
                z[i] += $ctx.UPLIFT.get(i)$ * fmaxf($ctx.DT.get(i)$, 0.0f);'''))
    d.sequence("capture_outlet_z", kernel("capture_outlets", "\n                    const float* z, float* outlet_z", '''
                if (i < {n} && $ctx.grid.can_out(i)$) outlet_z[i] = z[i];'''))
    d.sequence("restore_outlet_z", kernel("restore_outlets", "\n                    float* z, const float* outlet_z", '''
                if (i < {n} && $ctx.grid.can_out(i)$) z[i] = outlet_z[i];'''))


def declare_pipelines(d):
    """``initialize``, ``route_and_accumulate`` and ``run_n_step`` over the
    shared steps and the model's own ``fluvial`` and ``hillslope``."""
    route = ("route", "resolve_minima", "accumulate", "scale_drainage_area")
    d.pipeline("initialize", ("capture_outlet_z", "restore_outlet_z"))
    d.pipeline("route_and_accumulate", route)
    d.pipeline("run_n_step", ("apply_uplift", "restore_outlet_z", *route,
                              "fluvial", "restore_outlet_z", "hillslope", "restore_outlet_z"))


class GolemNoSedProgram(Model):
    """The sediment-free GOLEM model.

    ``z`` is the bare rock surface.  ``initialize`` captures its outlet
    elevations; subsequently every operator respects those fixed values.
    ``run_n_step`` performs uplift, SFD routing/accumulation, implicit
    stream-power incision, and implicit linear hillslope diffusion;
    ``route_and_accumulate`` the routing alone.

    To run on a quadtree or Voronoi grid, pass it with its dimensions; every
    array then has ``tree.capacity`` entries on one row, and the tree stays open
    after ``close``::

        golem = GolemNoSedProgram(be, tree=tree, topology=tree.topology, **tree.dims, ...)
        golem.source.from_numpy(cell_area)  # shape (1, capacity), m2 per cell, zero on spare entries

    ``dx``, ``boundary``, ``outlet`` and ``nodata`` then belong to the tree and
    must keep their defaults. Physics parameters must be uniform. After replacing
    the cells, set ``source`` again and call ``initialize``, as the outlets changed.

    Author: B.G (11/2026)
    """

    outlet_mask = property(lambda self: GridMaskAccessor(self, "OUTLET_MASK", "outlet='mask'"))
    nodata_mask = property(lambda self: GridMaskAccessor(self, "NODATA_MASK", "nodata=True"))

    @classmethod
    def declare(cls, d):
        declare_common(d, tree=True)
        d.config("newton_iterations", default=8)
        shape = (Dim("ny"), Dim("nx"))
        flat = (Dim("ny") * Dim("nx"),)
        d.param("erodibility", "auto", "f32", value=0.0, shape=shape)
        d.data("erosion_rate", "f32", shape, role="output")
        for name in ("fluvial_rec_a", "fluvial_rec_b"):
            d.data(name, "i32", flat, lifetime="temp")
        for name in ("fluvial_z0", "fluvial_guess", "fluvial_z_a", "fluvial_z_b",
                     "fluvial_alpha_a", "fluvial_alpha_b"):
            d.data(name, "f32", flat, lifetime="temp")
        declare_steps(d, "golem")
        d.sequence("fluvial", fluvial_factory, alias=FLUVIAL_NAMES)
        d.sequence("hillslope", hillslope_factory, alias=HILLSLOPE_NAMES)
        declare_pipelines(d)


def build_golem_nosed_program() -> type:
    """The sediment-free GOLEM model class."""
    return GolemNoSedProgram


__all__ = ["GolemNoSedProgram", "build_golem_nosed_program"]
