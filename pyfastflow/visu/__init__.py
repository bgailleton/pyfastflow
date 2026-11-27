"""Hillshade helpers and a standalone hillshade kernel.

Use ``make_hillshade_group`` to compose ``at(z, i)`` into another kernel, or
``make_hillshade_kernel`` for a complete raster pass.
"""

from pyfastflow.core.context.errors import ArgumentError
from ..core import Backend, require_backend
from ..core.model import Group, Kernel

_TOPOLOGIES = {"D4": 4, "D8": 8}
_MODES = ("const", "scalar")


def _blocks_for(be: Backend):
    """Return the implementation module for one backend family."""
    if be.family == "closure":
        from . import _closure_blocks as blocks
    elif be.family == "cupy":
        from . import _cupy_blocks as blocks
    else:
        raise ArgumentError(f"make_hillshade_group: unsupported backend family {be.family!r}")
    return blocks


def _k_indices(topology: str):
    if topology == "D4":
        return {"k_top": 0, "k_left": 1, "k_right": 2, "k_bottom": 3}
    if topology == "D8":
        return {"k_top": 1, "k_left": 3, "k_right": 4, "k_bottom": 6}
    raise ArgumentError(f"make_hillshade_group: topology must be one of {sorted(_TOPOLOGIES)}, got {topology!r}")


def make_hillshade_group(be: Backend, grid: Group, *, topology: str = "D8") -> Group:
    """Return composable hillshade helpers for a grid.

``topology`` must match the supplied grid structure.
"""
    if topology not in _TOPOLOGIES:
        raise ArgumentError(f"make_hillshade_group: topology must be one of {sorted(_TOPOLOGIES)}, got {topology!r}")
    be = require_backend(be)
    blocks = _blocks_for(be)
    k = _k_indices(topology)

    parts = {}
    blocks.build_group(parts, grid=grid, **k)
    return Group(params=("AZIMUTH", "ALTITUDE", "ZFACTOR", *sorted(grid.params)), **parts)


def make_hillshade_parameters(
    be: Backend,
    pool,
    *,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    z_factor: float = 1.0,
    azimuth_mode: str = "const",
    altitude_mode: str = "const",
    z_factor_mode: str = "const",
) -> dict:
    """
    Build the concrete, caller-owned Parameter objects of a hillshade
    group's own value parameters: {"AZIMUTH": ..., "ALTITUDE": ...,
    "ZFACTOR": ...}. NX/NY/DX/N_NEIGHBOURS (and NODATA_MASK/OUTLET_MASK, if
    present) are not among these: the namespace group ``hillshade`` takes
    them from ``make_grid_parameters`` as well.

    `azimuth`/`altitude` are light-source angles in degrees (315/45 is the
    classic NW-lit default); `z_factor` scales the gradient before it enters
    the slope/aspect computation.

    Parameters
    ----------
    backend : str
        "taichi", "quadrants" or "cupy".
    pool : Pool
        Device-buffer pool backing scalar-mode Parameters.
    azimuth, altitude : float, optional
        Light-source angles in degrees.
    z_factor : float, optional
        Gradient scale factor.
    azimuth_mode, altitude_mode, z_factor_mode : str, optional
        "const" (default) or "scalar" - same convention as
        make_grid_parameters/make_noise_parameters.

    Returns
    -------
    dict
        {"AZIMUTH": ..., "ALTITUDE": ..., "ZFACTOR": ...}.

    Raises
    ------
    ValueError
        If any `*_mode` is not "const" or "scalar".

    """
    for label, mode in (
        ("azimuth_mode", azimuth_mode),
        ("altitude_mode", altitude_mode),
        ("z_factor_mode", z_factor_mode),
    ):
        if mode not in _MODES:
            raise ArgumentError(f"make_hillshade_parameters: {label} must be 'const' or 'scalar', got {mode!r}")

    ParamCls = require_backend(be).ParameterCls

    azimuth_p = ParamCls("HS_AZIMUTH", dtype="f32", mode=azimuth_mode, value=float(azimuth), pool=pool)
    altitude_p = ParamCls("HS_ALTITUDE", dtype="f32", mode=altitude_mode, value=float(altitude), pool=pool)
    z_factor_p = ParamCls("HS_ZFACTOR", dtype="f32", mode=z_factor_mode, value=float(z_factor), pool=pool)

    return {"AZIMUTH": azimuth_p, "ALTITUDE": altitude_p, "ZFACTOR": z_factor_p}


def make_hillshade_kernel(be: Backend, hillshade_group: Group) -> Kernel:
    """
    The standalone `hillshade` pass: a ``Kernel`` with the *whole*
    `hillshade_group` as its part `hillshade`, writing `out[i] =
    hillshade.at(z, i)` for every node (``NX * NY`` of the group). ``z``
    and ``out`` are data arguments.

    Compile it against a namespace holding `z`, `out` and the group
    ``hillshade`` with the parameters of `hillshade_group` (`NX`,
    `AZIMUTH`, ...).

    Parameters
    ----------
    backend : str
        "taichi", "quadrants" or "cupy".
    hillshade_group : Group
        The group built by make_hillshade_group(), the part `hillshade`.

    Returns
    -------
    Kernel

    """
    be = require_backend(be)
    blocks = _blocks_for(be)
    if be.family == "cupy":
        return blocks.build_kernel(hillshade_group)
    return blocks.build_kernel(hillshade_group, backend=be.name)


from .hillshade import HillshadeProgram, build_hillshade_program
from .mesh import CellMesh, cell_edges, cell_mesh, mesh_weights, raster_mesh
