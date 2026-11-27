"""Grid topology and boundary helpers.

``make_grid_group`` returns reusable grid structure;
``make_grid_parameters`` returns the matching dimensions, spacing, and masks.
A kernel takes the group as its part ``grid``; the parameters are the
namespace group ``grid`` it is compiled against.
"""

from pyfastflow.core.context.errors import ArgumentError
import numpy as np

from ..core import Backend, require_backend
from ..core.model import Group

_TOPOLOGIES = {"D4": 4, "D8": 8}
_BOUNDARIES = frozenset({"normal", "periodic_EW", "periodic_NS", "periodic_EW_NS"})
_OUTLETS = frozenset({"edge", "mask"})


def _blocks_for(be: Backend):
    """Return the implementation module for one backend family."""
    if be.family == "closure":
        from . import _closure_blocks as blocks
    elif be.family == "cupy":
        from . import _cupy_blocks as blocks
    else:
        raise ArgumentError(f"make_grid_group: unsupported backend family {be.family!r}")
    return blocks


def _check_config(topology: str, boundary: str, outlet: str) -> None:
    if topology not in _TOPOLOGIES:
        raise ArgumentError(f"make_grid_group: topology must be one of {sorted(_TOPOLOGIES)}, got {topology!r}")
    if boundary not in _BOUNDARIES:
        raise ArgumentError(f"make_grid_group: boundary must be one of {sorted(_BOUNDARIES)}, got {boundary!r}")
    if outlet not in _OUTLETS:
        raise ArgumentError(f"make_grid_group: outlet must be one of {sorted(_OUTLETS)}, got {outlet!r}")


def make_grid_group(
    be: Backend,
    *,
    topology: str = "D8",
    boundary: str = "normal",
    nodata: bool = False,
    outlet: str = "edge",
) -> Group:
    """Return reusable grid topology and boundary helpers.

    A kernel takes it as its part ``grid`` and is compiled against the
    namespace group ``grid`` holding :func:`make_grid_parameters`.

    Parameters
    ----------
    be : Backend
        Target backend.
    topology : {"D4", "D8"}, default="D8"
        Four- or eight-neighbour grid connectivity.
    boundary : {"normal", "periodic_EW", "periodic_NS", "periodic_EW_NS"}, default="normal"
        Domain-edge behaviour; ``"periodic_EW_NS"`` joins both pairs of
        opposite edges.
    nodata : bool, default=False
        Include a per-cell no-data mask.
    outlet : {"edge", "mask"}, default="edge"
        Permit drainage through grid edges or a supplied outlet mask.

    Returns
    -------
    Group
        Helpers with ``NX``, ``NY``, ``DX``, and ``N_NEIGHBOURS`` parameter
        slots, plus mask slots requested by the options.

        Cell-indexed helpers, for kernels that make no raster assumption:
        ``n()`` cell count; ``neighbour(i, k)`` neighbour of cell i in slot k
        for ``k < N_NEIGHBOURS``, or -1; ``reverse(k)`` the slot of i seen
        from neighbour(i, k); ``dx(i)`` cell spacing; ``area(i)`` cell area;
        ``dist(i, k)`` centre distance along slot k; ``width(i, k)`` width of
        the link, for partitioning flow between slots; ``flow_width(i, k)``
        width of the flow leaving i along slot k, for a depth closure; both
        equal ``dist(i, k)`` here; ``dist_between_nodes(i, j)``; ``can_out(i)``, ``is_active(i)``, ``nodata(i)``.

        Raster helpers: ``NX``, ``NY``, ``DX``, ``delta(k)``, ``which_edge
        (i)``. CuPy D4 groups also
        carry ``face(i, k)``: the index of face k (0 N, 1 W, 2 E, 3 S) of
        cell i in a staggered x-face (ny, nx + 1) or y-face (ny + 1, nx)
        array, the last face of a periodic axis wrapping onto the first.
    """
    be = require_backend(be)
    _check_config(topology, boundary, outlet)
    blocks = _blocks_for(be)

    params = ["NX", "NY", "DX", "N_NEIGHBOURS"]
    if nodata:
        params.append("NODATA_MASK")
    if outlet == "mask":
        params.append("OUTLET_MASK")
    parts = {}
    blocks.build_group(parts, topology=topology, boundary=boundary, nodata=nodata, outlet=outlet)
    return Group(params=params, **parts)


def make_grid_parameters(
    be: Backend,
    pool,
    nx: int,
    ny: int,
    dx: float,
    *,
    topology: str = "D8",
    nodata: bool = False,
    outlet: str = "edge",
    nx_mode: str = "const",
    ny_mode: str = "const",
    dx_mode: str = "const",
) -> dict:
    """Return the parameters required by a grid helper group.

    Use the same ``topology``, ``nodata``, and ``outlet`` options as the grid
    group. ``NX``, ``NY``, and ``DX`` default to constants; scalar storage
    lets a model update dimensions or spacing at runtime, while ``DX`` may
    also be a spatial field.

    Parameters
    ----------
    be : Backend
        Target backend.
    pool : Pool
        Pool that owns the allocated parameters.
    nx, ny : int
        Raster dimensions.
    dx : float
        Cell spacing, or the initial value of a spatial spacing field read
        per cell by ``dx(i)``, ``area(i)``, ``dist(i, k)`` and ``width(i, k)``.
    topology : {"D4", "D8"}, default="D8"
        Connectivity; must match :func:`make_grid_group`.
    nodata : bool, default=False
        Create an all-valid ``NODATA_MASK`` field.
    outlet : {"edge", "mask"}, default="edge"
        Create an all-closed ``OUTLET_MASK`` field when set to ``"mask"``.
    nx_mode, ny_mode : {"const", "scalar"}, default="const"
        Storage mode for grid dimensions.
    dx_mode : {"const", "scalar", "field"}, default="const"
        Storage mode for cell spacing.

    Returns
    -------
    dict[str, Parameter]
        Parameters keyed by the slots exposed by the matching grid group.
    """
    be = require_backend(be)
    _check_config(topology, "normal", outlet)
    if nx_mode not in ("const", "scalar"):
        raise ArgumentError(f"make_grid_parameters: nx_mode must be 'const' or 'scalar', got {nx_mode!r}")
    if ny_mode not in ("const", "scalar"):
        raise ArgumentError(f"make_grid_parameters: ny_mode must be 'const' or 'scalar', got {ny_mode!r}")
    if dx_mode not in ("const", "scalar", "field"):
        raise ArgumentError(f"make_grid_parameters: dx_mode must be 'const', 'scalar' or 'field', got {dx_mode!r}")

    ParamCls = be.ParameterCls
    n_flat = int(nx) * int(ny)

    nx_p = ParamCls("GRID_NX", dtype="i32", mode=nx_mode, value=int(nx), pool=pool)
    ny_p = ParamCls("GRID_NY", dtype="i32", mode=ny_mode, value=int(ny), pool=pool)

    if dx_mode == "field":
        dx_p = ParamCls(
            "GRID_DX",
            dtype="f32",
            mode="field",
            value=np.full(n_flat, dx, dtype=np.float32),
            pool=pool,
            shape=(n_flat,),
        )
    else:
        dx_p = ParamCls("GRID_DX", dtype="f32", mode=dx_mode, value=float(dx), pool=pool)

    n_neighbours_p = ParamCls(
        "GRID_NNEIGHBOURS", dtype="i32", mode="const", value=_TOPOLOGIES[topology], pool=pool
    )

    params = {"NX": nx_p, "NY": ny_p, "DX": dx_p, "N_NEIGHBOURS": n_neighbours_p}

    if nodata:
        params["NODATA_MASK"] = ParamCls(
            "GRID_NODATA_MASK",
            dtype="u8",
            mode="field",
            value=np.zeros(n_flat, dtype=np.uint8),
            pool=pool,
            shape=(n_flat,),
        )

    if outlet == "mask":
        params["OUTLET_MASK"] = ParamCls(
            "GRID_OUTLET_MASK",
            dtype="u8",
            mode="field",
            value=np.zeros(n_flat, dtype=np.uint8),
            pool=pool,
            shape=(n_flat,),
        )

    return params


from .transfer import GridTransferProgram, build_grid_transfer_program
