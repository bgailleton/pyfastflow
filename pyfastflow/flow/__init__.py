"""GPU flow-routing and depression-handling building blocks.

The factories provide receivers, drainage accumulation, depression routing,
and fill-and-reconstruct solvers as ``Kernel`` / ``Sequence`` recipes over a
grid group. Their names resolve, at compile, to the model's elevation,
receiver and working arrays.
"""

from pyfastflow.core.context.errors import ArgumentError
import math
from importlib import import_module

from ..core import Backend, require_backend
from ..core.model import Sequence
from ..noise import make_hash_u32

#: Flow neighbourhoods.
TOPOLOGIES = ("D4", "D8")
#: Grid edge handling: all edges are outlets, or periodic east-west / north-south.
BOUNDARIES = ("normal", "periodic_EW", "periodic_NS")
#: Receiver selection rules of make_receivers.
RECEIVER_MODES = ("steepest", "stochastic", "slope_weighted_fixed")
#: Local-minima handling of the SFD flow program.
LOCAL_MINIMA = ("none", "reconstruct_epsilon", "cordonnier_carve", "cordonnier_jump")

_MODES = frozenset(RECEIVER_MODES)
_ACCUM_METHODS = frozenset({"atomic", "rake_compress", "pointer_jump_push"})
_MFD_TOPOLOGY_METHODS = frozenset(
    {"surface", "cordonnier_rank", "cordonnier_fill"}
)


def _blocks_for(be: Backend, section: str):
    """Return the backend module implementing one flow section."""
    if be.family == "closure":
        prefix = "_closure"
    elif be.family == "cupy":
        prefix = "_cupy"
    else:
        raise ArgumentError(f"unsupported backend family {be.family!r}")
    return import_module(f".{prefix}_{section}", __package__)


def make_receivers(
    be: Backend,
    grid,
    *,
    topology: str = "D8",
    mode: str = "steepest",
    diagonal_partition_correction: bool = False,
    h_aware: bool = False,
) -> dict:
    """Return a receiver-routing kernel and its helpers.

    ``mode`` selects steepest, randomized score, or fixed slope-weighted
    categorical routing. Set
    ``h_aware`` to route on ``z + h``; choose D4 or D8 topology.

    Parameters
    ----------
    be : Backend
        Target backend.
    grid : Group
        Grid topology helpers.
    topology : {"D4", "D8"}
        Neighbourhood used for routing.
    mode : {"steepest", "stochastic", "slope_weighted_fixed"}
        Receiver selection rule.
    diagonal_partition_correction : bool
        Apply diagonal-distance correction on D8 grids.
    h_aware : bool
        Include water depth in the routed surface.

    Returns
    -------
    dict
        ``receivers`` and the distance/slope helpers it is made of.
    """
    if mode not in _MODES:
        raise ArgumentError(f"make_receivers: mode must be one of {sorted(_MODES)}, got {mode!r}")
    if topology not in TOPOLOGIES:
        raise ArgumentError(f"make_receivers: topology must be one of {TOPOLOGIES}, got {topology!r}")

    be = require_backend(be)
    blocks = _blocks_for(be, "receivers")
    hash_u32 = make_hash_u32(be) if mode != "steepest" else None

    if be.family == "closure":
        backend_mod = be.module
        return blocks.build_receivers(
            backend=be.name,
            backend_mod=backend_mod,
            grid=grid,
            hash_u32=hash_u32,
            mode=mode,
            topology=topology,
            diagonal_partition_correction=diagonal_partition_correction,
            h_aware=h_aware,
        )
    return blocks.build_receivers(
        grid=grid,
        hash_u32=hash_u32,
        mode=mode,
        topology=topology,
        diagonal_partition_correction=diagonal_partition_correction,
        h_aware=h_aware,
    )


def make_mfd_topology(
    be: Backend,
    grid,
    *,
    method: str = "surface",
    n_flat: int,
    topology: str = "D8",
    diagonal_partition_correction: bool = False,
    quantized_weight: bool = False,
    n_neighbours: int = 8,
    width_weighted: bool = False,
) -> dict:
    """Return CuPy kernels that construct a persistent-MFD topology.

    ``n_neighbours`` is the grid's slot count: above 8, the direction bitmask is
    ``u32`` instead of ``u8``, see :func:`direction_mask`. ``width_weighted``
    partitions flow by slope times ``grid.width(i, k)`` instead of slope alone,
    for grids whose faces differ in length.

    ``surface`` routes on a depression-filled elevation plus a flat-distance
    field. ``cordonnier_rank`` instead consumes an SFD receiver graph after
    Cordonnier carving: carved nodes keep their single receiver, while all
    other raw-downslope MFD links are gated by decreasing receiver rank.
    ``cordonnier_fill`` converts the carved receiver paths to their maximum
    elevation and uses receiver distance only as an epsilon ordering on flats;
    MFD is otherwise independent of the carved receiver graph.

    For ``cordonnier_rank``, run ``snapshot_receivers`` before modifying the
    receiver array, then run ``receiver_rank`` and ``dirs_weights`` after the
    carve. In either mode, run ``indegree_reset`` and ``indegree_count``
    before :func:`make_accumulation` with ``method="persistent_mfd"``.
    Set ``quantized_weight=True`` to emit max-normalized ``uint8`` scores;
    the accumulation factory must receive the same option and the caller must
    supply an unsigned-byte weight buffer instead of a float buffer.
    """
    be = require_backend(be)
    if be.family != "cupy":
        raise ArgumentError(
            f"make_mfd_topology is cupy-only (got backend={be.name!r})"
        )
    if method not in _MFD_TOPOLOGY_METHODS:
        raise ArgumentError(
            f"make_mfd_topology: method must be one of "
            f"{sorted(_MFD_TOPOLOGY_METHODS)}, got {method!r}"
        )
    if topology not in ("D4", "D8"):
        raise ArgumentError(
            f"make_mfd_topology: topology must be 'D4' or 'D8', got {topology!r}"
        )
    if int(n_flat) < 1:
        raise ArgumentError("make_mfd_topology: n_flat must be positive")

    from . import _cupy_mfd_topology

    if method == "surface":
        build = _cupy_mfd_topology.build_surface_mfd_topology
    elif method == "cordonnier_rank":
        build = _cupy_mfd_topology.build_ranked_mfd_topology
    else:
        build = _cupy_mfd_topology.build_filled_rank_mfd_topology
    out = build(
        grid=grid,
        n_flat=int(n_flat),
        topology=topology,
        diagonal_partition_correction=diagonal_partition_correction,
        quantized_weight=bool(quantized_weight),
        n_neighbours=int(n_neighbours),
        width_weighted=bool(width_weighted),
    )
    if method == "cordonnier_fill":
        out["receiver_fill"] = _cupy_mfd_topology.build_receiver_fill(
            n_flat=int(n_flat)
        )
    return out


def direction_mask(n_slots: int) -> tuple:
    """Return the dtype tag and CUDA type of a receiver bitmask of ``n_slots`` slots."""
    from ._cupy_mfd_topology import direction_mask as mask

    return mask(int(n_slots))


def make_accumulation(
    be: Backend,
    grid,
    source=None,
    *,
    method: str = "rake_compress",
    n_flat: int | None = None,
    n_neighbours: int | None = None,
    iteration_p=None,
    fr_stage: int = 2048,
    blocks_per_sm: int = 2,
    threads: int = 256,
    quantized_weight: bool = False,
) -> dict:
    """Return structures for one drainage-accumulation method.

    ``atomic`` follows a single-flow receiver tree. ``rake_compress`` and
    ``pointer_jump_push`` return host-driven sequences. ``persistent_mfd``
    is CuPy-only and accumulates a supplied MFD topology. ``n_flat`` is
    required; ``rake_compress`` and ``persistent_mfd`` need ``n_neighbours``.

    Parameters
    ----------
    be : Backend
        Target backend.
    grid : Group
        Grid helpers, used by ``persistent_mfd``.
    method : {"atomic", "rake_compress", "pointer_jump_push", "persistent_mfd"}
        Accumulation algorithm.
    n_flat : int
        Number of raster cells.
    n_neighbours : int, optional
        Number of neighbours for rake-compress or MFD accumulation.
    fr_stage, blocks_per_sm, threads : int
        CuPy persistent-MFD launch settings.
    quantized_weight : bool
        For persistent MFD, consume max-normalized ``uint8`` scores and
        renormalize their sum per node. Must match the topology builder.

    Returns
    -------
    dict
        An accumulation kernel or a sequence and its constituent kernels.
    """
    be = require_backend(be)
    if method == "atomic":
        if n_flat is None:
            raise ArgumentError(
                "make_accumulation: method='atomic' requires n_flat explicitly - "
                "grid is a bare Group with no bound values to read it off"
            )
        blocks = _blocks_for(be, "accum")
        if be.family == "closure":
            return {"accum": blocks.build_atomic(backend=be.name, backend_mod=be.module, n_flat=int(n_flat))}
        return blocks.build_atomic(n_flat=int(n_flat))

    if method == "persistent_mfd":
        if be.family != "cupy":
            raise ArgumentError(
                f"make_accumulation: method='persistent_mfd' is cupy-only (got backend={be.name!r}) - "
                "no equivalent is available for closure backends"
            )
        if n_flat is None:
            raise ArgumentError(
                "make_accumulation: method='persistent_mfd' requires n_flat explicitly - "
                "grid is a bare Group with no bound values to read it off"
            )
        if n_neighbours is None:
            raise ArgumentError(
                "make_accumulation: method='persistent_mfd' requires n_neighbours explicitly - "
                "grid is a bare Group with no bound values to read it off"
            )
        from . import _cupy_mfd_accum

        return _cupy_mfd_accum.build_persistent_mfd(
            grid=grid, n_flat=int(n_flat), n_neighbours=int(n_neighbours), fr_stage=fr_stage,
            blocks_per_sm=blocks_per_sm, threads=threads,
            quantized_weight=bool(quantized_weight),
        )

    if method not in _ACCUM_METHODS:
        raise ArgumentError(f"make_accumulation: method must be one of {sorted(_ACCUM_METHODS)}, got {method!r}")

    # These methods return a sequence whose parameters the caller's namespace holds.
    blocks = _blocks_for(be, "accum")
    if n_flat is None:
        raise ArgumentError(
            f"make_accumulation: method={method!r} requires n_flat explicitly - "
            "grid is a bare Group with no bound values to read it off"
        )
    n_flat_resolved = int(n_flat)
    closure = be.family == "closure"

    logn = math.ceil(math.log2(n_flat_resolved)) + 1

    if method == "rake_compress":
        if n_neighbours is None:
            raise ArgumentError(
                "make_accumulation: method='rake_compress' requires n_neighbours explicitly - "
                "grid is a bare Group with no bound values to read it off"
            )
        if closure:
            sb, kernels = blocks.build_rake_compress(
                backend=be.name, backend_mod=be.module, n_neighbours=int(n_neighbours), logn=logn,
            )
        else:
            sb, kernels = blocks.build_rake_compress(n_neighbours=int(n_neighbours), logn=logn, n_flat=n_flat_resolved)
    else:  # pointer_jump_push
        rounds = logn + 1
        if rounds % 2 != 0:
            rounds += 1
        if closure:
            sb, kernels = blocks.build_pointer_jump_push(backend=be.name, backend_mod=be.module, rounds=rounds)
        else:
            sb, kernels = blocks.build_pointer_jump_push(rounds=rounds, n_flat=n_flat_resolved)

    out = dict(kernels)
    out["sequence"] = sb
    return out


def make_subset_mfd_accumulation(
    be: Backend, grid, *, n_flat: int, n_neighbours: int,
    blocks_per_sm: int = 1, threads: int = 256,
    quantized_weight: bool = False,
):
    """Return a CuPy persistent-MFD sequence for a compact active subset.

    The caller supplies a frozen full-domain discharge as the boundary
    condition. Dependencies and propagation are restricted to active nodes.
    """
    be = require_backend(be)
    if be.family != "cupy":
        raise ArgumentError("make_subset_mfd_accumulation is cupy-only")
    if int(n_flat) < 1 or int(n_neighbours) < 1:
        raise ArgumentError("subset MFD requires n_flat > 0 and n_neighbours > 0")
    from . import _cupy_mfd_accum

    return _cupy_mfd_accum.build_persistent_subset_mfd(
        grid=grid, n_flat=int(n_flat), n_neighbours=int(n_neighbours),
        blocks_per_sm=blocks_per_sm, threads=threads,
        quantized_weight=bool(quantized_weight),
    )


def make_mfd_distance(
    be: Backend, grid, *, n_flat: int, n_neighbours: int,
    blocks_per_sm: int = 1, threads: int = 256,
):
    """Return a CuPy persistent sequence computing an outlet-to-source coordinate."""
    be = require_backend(be)
    if be.family != "cupy":
        raise ArgumentError("make_mfd_distance is cupy-only")
    if int(n_flat) < 1 or int(n_neighbours) < 1:
        raise ArgumentError("MFD distance requires n_flat > 0 and n_neighbours > 0")
    from ._cupy_mfd_distance import build_mfd_distance

    return build_mfd_distance(
        grid=grid, n_flat=int(n_flat), n_neighbours=int(n_neighbours),
        blocks_per_sm=blocks_per_sm, threads=threads,
    )


# ---------------------------------------------------------------------------
# depressions
# ---------------------------------------------------------------------------

_DEP_METHODS = frozenset({"vanilla", "optimized"})
_DEP_REROUTES = frozenset({"carve", "jump"})


def make_depressions(
    be: Backend,
    grid,
    *,
    method: str = "vanilla",
    reroute: str = "carve",
    n_flat: int,
) -> dict:
    """Return unbound kernels for labelling and rerouting depressions.

    ``method`` selects vanilla or optimized basin labelling; ``reroute``
    selects carving or jumping. Use :func:`make_depression_solver` to build
    the complete label-sort-reroute loop.

    Parameters
    ----------
    be : Backend
        Target backend.
    grid : Group
        Grid topology helpers.
    depression_counter_p : Parameter
        Scalar integer parameter used to count unresolved depressions.
    method : {"vanilla", "optimized"}
        Basin-labelling method.
    reroute : {"carve", "jump"}
        Depression rerouting method.
    n_flat : int
        Number of raster cells.

    Returns
    -------
    dict
        Labelling, saddle-sorting, and rerouting kernels.
    """
    if method not in _DEP_METHODS:
        raise ArgumentError(f"make_depressions: method must be one of {sorted(_DEP_METHODS)}, got {method!r}")
    if reroute not in _DEP_REROUTES:
        raise ArgumentError(f"make_depressions: reroute must be one of {sorted(_DEP_REROUTES)}, got {reroute!r}")

    be = require_backend(be)
    backend_mod = be.module
    blocks = _blocks_for(be, "depressions")
    n_flat_resolved = int(n_flat)
    closure = be.family == "closure"
    logn = math.ceil(math.log2(n_flat_resolved)) + 1

    from ..ops import make_bitpack_group

    bitpack = make_bitpack_group(be)

    out: dict = {}

    if closure:
        copy_field = blocks.build_copy_field(backend=be.name, backend_mod=backend_mod)
        depression_counter = blocks.build_depression_counter(backend=be.name, backend_mod=backend_mod, grid=grid)
    else:
        copy_field = blocks.build_copy_field(n_flat=n_flat_resolved)
        depression_counter = blocks.build_depression_counter(grid=grid, n_flat=n_flat_resolved)
    out["copy_field"] = copy_field
    out["depression_counter"] = depression_counter

    # Keep basin identities on their original receiver routes across rounds.
    if closure:
        lb_seq, lb_kernels = blocks.build_basin_labelling_route(
            backend=be.name, backend_mod=backend_mod, grid=grid, logn=logn,
        )
        out["merge_basin_route"] = blocks.build_merge_basin_route(
            backend=be.name, backend_mod=backend_mod, bitpack=bitpack,
        )
    else:
        lb_seq, lb_kernels = blocks.build_basin_labelling_route(
            grid=grid, n_flat=n_flat_resolved, logn=logn,
        )
        out["merge_basin_route"] = blocks.build_merge_basin_route(
            bitpack=bitpack, n_flat=n_flat_resolved,
        )
    out["label_basins"] = lb_seq
    for name, kb in lb_kernels.items():
        out[f"label_basins_{name}"] = kb

    # saddlesort - shared, unchanged by `method`
    if closure:
        ss_seq, ss_kernels = blocks.build_saddlesort(backend=be.name, backend_mod=backend_mod, grid=grid, bitpack=bitpack)
    else:
        ss_seq, ss_kernels = blocks.build_saddlesort(grid=grid, bitpack=bitpack, n_flat=n_flat_resolved)
    out["saddlesort"] = ss_seq
    for name, kb in ss_kernels.items():
        out[f"saddlesort_{name}"] = kb

    # reroute
    if reroute == "carve":
        if method == "vanilla":
            if closure:
                rr_seq, rr_kernels = blocks.build_reroute_carve_vanilla(
                    backend=be.name, backend_mod=backend_mod, bitpack=bitpack, copy_field=copy_field, logn=logn,
                )
            else:
                rr_seq, rr_kernels = blocks.build_reroute_carve_vanilla(
                    bitpack=bitpack, copy_field=copy_field, n_flat=n_flat_resolved, logn=logn,
                )
            out["reroute"] = rr_seq
            for name, kb in rr_kernels.items():
                out[f"reroute_{name}"] = kb
        else:  # optimized
            if closure:
                out["reroute"] = blocks.build_reroute_carve_optimized(backend=be.name, backend_mod=backend_mod, bitpack=bitpack, n_flat=n_flat_resolved)
            else:
                out["reroute"] = blocks.build_reroute_carve_optimized(bitpack=bitpack, n_flat=n_flat_resolved)
    else:  # jump
        if closure:
            out["reroute"] = blocks.build_reroute_jump(backend=be.name, backend_mod=backend_mod, bitpack=bitpack)
        else:
            rr_seq, rr_kernels = blocks.build_reroute_jump(bitpack=bitpack, n_flat=n_flat_resolved)
            out["reroute"] = rr_seq
            for name, kb in rr_kernels.items():
                out[f"reroute_{name}"] = kb

    return out


# ---------------------------------------------------------------------------
# depressions: the outer host-driven loop
# ---------------------------------------------------------------------------


def make_depression_solver(be: Backend, deps: dict, *, method: str = "vanilla", reroute: str = "carve") -> Sequence:
    """The label, saddle-sort and reroute loop over the components ``deps``
    of :func:`make_depressions` (the same ``method`` and ``reroute``).

    It reads the grid group, the scalar parameter ``ndep`` (unresolved
    depressions; its storage as ``ndep.handle``) and the data ``rec``,
    ``z``, ``bid``, ``rec_jump``, ``basin_route``, ``z_prime``,
    ``is_border``, ``basin_saddle``, ``basin_saddlenode``, ``outlet`` and
    ``b_rcv``; reroute ``jump`` and vanilla ``carve`` also ``rerouted``,
    vanilla ``carve`` also ``tag``, ``tag_alt`` and ``rec_scratch``. The
    loop runs at most ``ceil(log2(ndep)) + 2`` times from the count on
    entry, until no depression is left.
    """
    if method not in _DEP_METHODS:
        raise ArgumentError(f"make_depression_solver: method must be one of {sorted(_DEP_METHODS)}, got {method!r}")
    if reroute not in _DEP_REROUTES:
        raise ArgumentError(f"make_depression_solver: reroute must be one of {sorted(_DEP_REROUTES)}, got {reroute!r}")
    be = require_backend(be)

    def zero(ns):
        ns.ndep.set(0)

    def passes(ns):
        ndep = int(ns.ndep.read())
        return 0 if ndep == 0 else math.ceil(math.log2(max(2, ndep))) + 2

    count = Sequence().add("depression_counter", deps["depression_counter"], ndep="ndep.handle")
    vanilla_carve = reroute == "carve" and method == "vanilla"
    rename = (dict(rec="rec_scratch", rec_work="rec", saddlenode="basin_saddlenode", rec_orig="rec_jump")
              if vanilla_carve else {})
    body = (Sequence()
            .add("label_basins", deps["label_basins"], rec_jump="basin_route")
            .add("saddlesort", deps["saddlesort"])
            .add("reroute", deps["reroute"], **rename)
            .add("merge", deps["merge_basin_route"])
            .host("zero_ndep", zero)
            .add("count", count))
    return (Sequence()
            .host("zero_ndep", zero)
            .add("count", count)
            .add("init_basin_route", deps["copy_field"], src="rec", dst="basin_route")
            .loop("resolve", body, passes, until=lambda ns: int(ns.ndep.read()) == 0))


# Fill by grayscale morphological reconstruction.


def make_fill_reconstruct(
    be: Backend,
    grid,
    *,
    nx: int,
    ny: int,
) -> dict:
    """Return kernels for filling depressions by morphological reconstruction.

    ``nx`` and ``ny`` are build-time grid dimensions;
    :func:`make_fill_reconstruct_solver` runs them.

    Parameters
    ----------
    be : Backend
        Target backend.
    grid : Group
        Grid topology helpers.
    nx, ny : int
        Raster dimensions.

    Returns
    -------
    dict
        Initialisation, sweep, frontier, and relaxation kernels.
    """
    be = require_backend(be)
    backend_mod = be.module
    blocks = _blocks_for(be, "reconstruct")
    n_flat_resolved = int(nx) * int(ny)
    closure = be.family == "closure"

    if closure:
        init_filled = blocks.build_fill_reconstruct_init(backend=be.name, backend_mod=backend_mod, grid=grid)
        sweeps = blocks.build_fill_reconstruct_sweeps(backend=be.name, backend_mod=backend_mod, nx=nx, ny=ny)
        frontier_init = blocks.build_fill_reconstruct_frontier_init(backend=be.name, backend_mod=backend_mod)
        relax = blocks.build_fill_reconstruct_relax(
            backend=be.name, backend_mod=backend_mod, grid=grid, n_flat=n_flat_resolved,
        )
    else:
        init_filled = blocks.build_fill_reconstruct_init(grid=grid, n_flat=n_flat_resolved)
        sweeps = blocks.build_fill_reconstruct_sweeps(nx=nx, ny=ny)
        frontier_init = blocks.build_fill_reconstruct_frontier_init(n_flat=n_flat_resolved)
        relax = blocks.build_fill_reconstruct_relax(grid=grid, n_flat=n_flat_resolved)

    out: dict = {"init_filled": init_filled, "frontier_init": frontier_init, "relax": relax}
    for name, kb in sweeps.items():
        out[f"sweep_{name}"] = kb
    return out


def make_fill_reconstruct_solver(be: Backend, deps: dict, *, nx: int, ny: int,
                                 max_passes: int | None = None) -> Sequence:
    """The fill-by-reconstruction Sequence over the kernels ``deps`` of
    :func:`make_fill_reconstruct`: initialisation, four sweeps, then
    frontier relaxation passes until no cell is active, at most
    ``max_passes`` (default ``4 * max(nx, ny)``).

    It reads the grid group, the scalar parameters ``pass_index`` and
    ``active`` (``active.handle`` its storage) and the data ``z``,
    ``filled``, ``parent``, ``frontier``, ``counters`` and ``queued_gen``.
    """
    be = require_backend(be)
    if max_passes is None:
        max_passes = 4 * max(int(nx), int(ny))
    seq = Sequence().add("init_filled", deps["init_filled"])
    for name in ("sweep_row_lr", "sweep_row_rl", "sweep_col_tb", "sweep_col_bt", "frontier_init"):
        seq.add(name, deps[name])
    return seq.host("zero_pass", lambda ns: ns.pass_index.set(0)).loop(
        "relax", relax_passes(deps["relax"]), int(max_passes),
        until=lambda ns: int(ns.active.read()) == 0)


def relax_passes(relax) -> Sequence:
    """One reconstruction relaxation pass: clear ``active``, relax, bump ``pass_index``."""
    return (Sequence().host("zero_active", lambda ns: ns.active.set(0))
            .add("relax", relax, P="pass_index", active="active.handle")
            .host("bump_pass", lambda ns: ns.pass_index.set(int(ns.pass_index.read()) + 1)))


from .sfd import SFDFlowProgram, build_sfd_flow_program
from .mfd import MFDFlowProgram, build_mfd_flow_program


def make_sfd_linear_decline(be, grid, *, n_flat: int, n_neighbours: int):
    """Build a CuPy direct implicit linear-decline solve on local SFD links.

    The sequence reads surface elevation, receivers, ``phi`` and
    ``psi`` fields for ``E = phi*S - psi*Q``, and temporary frontier and
    coefficient arrays. Receiver links must join grid neighbours.
    """
    be = require_backend(be)
    if be.family != "cupy":
        raise ArgumentError("make_sfd_linear_decline is currently CuPy-only")
    if n_neighbours not in (4, 8):
        raise ArgumentError("n_neighbours must be 4 or 8")
    from ._cupy_sfd_linear_decline import build_sfd_linear_decline

    return build_sfd_linear_decline(
        grid=grid, n_flat=n_flat, n_neighbours=n_neighbours,
    )
