"""Taichi and Quadrants templates for depression handling."""

from ._closure_shared import _tensor_annotation
from ..core.model import Kernel, Sequence


def build_copy_field(*, backend: str, backend_mod):
    """
    dst[i] = src[i] over a whole flat buffer - the generic copy used
    everywhere a depression pass needs one buffer snapshotted into another
    (rec -> rec_jump, rec_work -> rec, ...), reused across every sequence
    that needs it (added under a distinct step name with its own renames at
    each use site) rather than rebuilt per call site.

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.

    Returns
    -------
    Kernel

    """
    T = _tensor_annotation(backend_mod, backend)

    def copy_field_tmpl(ctx, src: T, dst: T):
        for i in src:
            dst[i] = src[i]

    return Kernel(copy_field_tmpl)


def build_basin_id_init(*, backend: str, backend_mod, grid):
    """
    bid[i] = 0 on a can_out node, i+1 otherwise - the seed for vanilla basin
    labelling's pointer-jump propagation. Data arg (bid,); part ``grid``
    (`ctx.grid.can_out(i)`).

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.
    grid : Group

    Returns
    -------
    Kernel

    """
    T = _tensor_annotation(backend_mod, backend)

    def basin_id_init_tmpl(ctx, bid: T):
        for i in bid:
            bid[i] = 0 if ctx.grid.can_out(i) else (i + 1)

    return Kernel(basin_id_init_tmpl, grid=grid)


def build_propagate_basin_iter(*, backend: str, backend_mod):
    """
    One pointer-jump step over `rec_jump`, halving path length to the root
    each call. Data arg (rec_jump,).

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.

    Returns
    -------
    Kernel

    """
    T = _tensor_annotation(backend_mod, backend)

    def propagate_basin_iter_tmpl(ctx, rec_jump: T):
        for i in rec_jump:
            if rec_jump[i] != rec_jump[rec_jump[i]]:
                rec_jump[i] = rec_jump[rec_jump[i]]

    return Kernel(propagate_basin_iter_tmpl)


def build_propagate_basin_final(*, backend: str, backend_mod):
    """
    bid[i] = bid[root(i)] - finalizes vanilla basin labelling once
    `rec_jump` has been pointer-jumped down to (near-)roots. Data args (bid,
    rec_jump).

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.

    Returns
    -------
    Kernel

    """
    T = _tensor_annotation(backend_mod, backend)

    def propagate_basin_final_tmpl(ctx, bid: T, rec_jump: T):
        for i in bid:
            bid[i] = bid[rec_jump[i]]

    return Kernel(propagate_basin_final_tmpl)


def build_basin_labelling_vanilla(*, backend: str, backend_mod, grid, copy_field, logn: int):
    """
    ``Sequence`` for vanilla basin labelling: basin_id_init(bid);
    copy_field(rec -> rec_jump); logn+1 unrolled propagate_basin_iter(rec_jump)
    rounds (steps ``propagate_iter_0`` through
    ``propagate_iter_{logn}``); propagate_basin_final
    (bid, rec_jump).

    Step names: "basin_id_init", "copy_rec_to_recjump" (src/dst renamed
    to rec/rec_jump), "propagate_iter_0" .. "propagate_iter_{logn}",
    "propagate_basin_final". The namespace holds the data ``bid``, ``rec``
    and ``rec_jump`` and the grid group.

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.
    grid : Group
    copy_field : Kernel
        The step "copy_rec_to_recjump".
    logn : int

    Returns
    -------
    tuple[Sequence, dict]
        kernels_dict holds "basin_id_init", "propagate_basin_iter" (the
        shared, unrolled kernel), "propagate_basin_final" (not
        "copy_field" - the caller's own to keep track of, shared across
        every sequence that needs a copy).

    """
    basin_id_init = build_basin_id_init(backend=backend, backend_mod=backend_mod, grid=grid)
    propagate_basin_iter = build_propagate_basin_iter(backend=backend, backend_mod=backend_mod)
    propagate_basin_final = build_propagate_basin_final(backend=backend, backend_mod=backend_mod)

    kernels = {
        "basin_id_init": basin_id_init,
        "propagate_basin_iter": propagate_basin_iter,
        "propagate_basin_final": propagate_basin_final,
    }

    seq = Sequence()
    seq.add("basin_id_init", basin_id_init)
    seq.add("copy_rec_to_recjump", copy_field, src="rec", dst="rec_jump")
    for k in range(logn + 1):
        seq.add(f"propagate_iter_{k}", propagate_basin_iter)
    seq.add("propagate_basin_final", propagate_basin_final)

    return seq, kernels


def build_basin_labelling_optimized(*, backend: str, backend_mod, grid, n_flat: int):
    """
    label_basins_walk ``Kernel`` - one launch: copy rec -> rec_jump,
    per-thread path-halving to the root under a `guard < n_flat` bound
    (races are benign - entries only ever move rootward), then
    bid[i] = 0 if can_out(root) else root + 1.

    Data args (rec, rec_jump, bid). Part ``grid``
    (`ctx.grid.can_out(root)`).

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.
    grid : Group
    n_flat : int

    Returns
    -------
    Kernel

    """
    T = _tensor_annotation(backend_mod, backend)
    NFLAT = n_flat

    def label_basins_walk_tmpl(ctx, rec: T, rec_jump: T, bid: T):
        for i in rec_jump:
            rec_jump[i] = rec[i]
        for i in rec_jump:
            guard = 0
            while rec_jump[i] != rec_jump[rec_jump[i]] and guard < NFLAT:
                rec_jump[i] = rec_jump[rec_jump[i]]
                guard += 1
        for i in bid:
            root = rec_jump[i]
            bid[i] = 0 if ctx.grid.can_out(root) else root + 1

    return Kernel(label_basins_walk_tmpl, grid=grid)


def build_label_from_route(*, backend: str, backend_mod, grid):
    """
    bid[i] = 0 if the node basin_route reaches can output, else root + 1.

    Labels each node by the basin it reaches through `basin_route` (contracted
    to a fixed point beforehand), which carries basin identity across rounds
    via accumulated merges - unlike re-deriving from the carved receivers.
    Data args (bid, basin_route); part ``grid`` for `can_out`.

    """
    T = _tensor_annotation(backend_mod, backend)

    def label_from_route_tmpl(ctx, bid: T, basin_route: T):
        for i in bid:
            root = basin_route[i]
            bid[i] = 0 if ctx.grid.can_out(root) else root + 1

    return Kernel(label_from_route_tmpl, grid=grid)


def build_basin_labelling_route(*, backend: str, backend_mod, grid, logn: int):
    """
    ``Sequence`` for basin labelling from the carried `basin_route`: logn+1
    unrolled pointer-jump contractions of `basin_route` (steps
    "contract_0".."contract_{logn}", as in vanilla labelling), then
    label_from_route(bid, basin_route). The contractions read `rec_jump`,
    which a caller renames to its basin_route buffer; the namespace also
    holds ``bid``, ``basin_route`` and the grid group.

    Returns (sequence, kernels_dict) with keys "propagate_basin_iter"
    (the shared unrolled kernel) and "label_from_route".

    """
    propagate_basin_iter = build_propagate_basin_iter(backend=backend, backend_mod=backend_mod)
    label_from_route = build_label_from_route(backend=backend, backend_mod=backend_mod, grid=grid)

    kernels = {"propagate_basin_iter": propagate_basin_iter, "label_from_route": label_from_route}

    seq = Sequence()
    for k in range(logn + 1):
        seq.add(f"contract_{k}", propagate_basin_iter)
    seq.add("label_from_route", label_from_route)

    return seq, kernels


def build_merge_basin_route(*, backend: str, backend_mod, bitpack):
    """
    Fold every kept basin into the outlet node it drains through:
    basin_route[pit] = outlet_node (the original FastFlow update_basin_route),
    so contraction next round folds the whole resolved basin into its receiver
    (or the boundary) and the basin graph strictly shrinks. Data args (outlet,
    basin_route); part ``bitpack`` for `unpack_index`. basin id = pit + 1, so
    basin i's pit is node i - 1.

    """
    T = _tensor_annotation(backend_mod, backend)

    def merge_basin_route_tmpl(ctx, outlet: T, basin_route: T):
        invalid_m = ctx.bitpack.pack(1e8, 42)
        for i in outlet:
            if i == 0 or outlet[i] == invalid_m:
                continue
            p_rcv = ctx.bitpack.unpack_index(outlet[i])
            basin_route[i - 1] = p_rcv

    return Kernel(merge_basin_route_tmpl, bitpack=bitpack)


def build_saddlesort(*, backend: str, backend_mod, grid, bitpack):
    """
    ``Sequence`` for the six saddlesort passes: border/z_prime
    detection, saddle/outlet/saddlenode init, bitpacked atomic-min saddle
    search, saddlenode identification, bitpacked atomic-min outlet search,
    basin-graph 2-cycle break. Shared unchanged by both `method`s.

    A border cell's candidate towards neighbour j is the spill height
    max(z[i], z[j]) paired with bid[j], and the saddlenode search matches the
    same height, so the target basin a basin records is the one
    atomic_min_outlet routes it to; of the cells matching it, the saddle
    node is the highest index (atomic max), whatever the thread order. With
    every basin taking its minimal
    (height, target bid) edge, the basin graph can only hold 2-cycles, which
    break_cycle removes, also when spill heights tie exactly.

    `bitpack` is the ``Group`` ops.make_bitpack_group returns
    (`ctx.bitpack.pack`/`.unpack_value`/`.unpack_index`) - the part
    ``bitpack`` of each ``Kernel`` below that calls one of those three.
    `grid` is likewise the part ``grid`` of every kernel that needs
    `can_out`/`neighbour`.

    Returns (sequence, kernels_dict) - kernels_dict keys
    "border_zprime", "init_saddle_outlet", "atomic_min_saddle",
    "find_saddlenode", "atomic_min_outlet", "break_cycle".

    Step names: same as the kernels_dict keys. The namespace holds the
    data ``bid``, ``z``, ``z_prime``, ``is_border``, ``basin_saddle``,
    ``basin_saddlenode``, ``outlet`` and ``b_rcv`` and the grid group, one entry each
    for every step.

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.
    grid : Group
    bitpack : Group
        ops.make_bitpack_group's result.

    Returns
    -------
    tuple[Sequence, dict]

    """
    T = _tensor_annotation(backend_mod, backend)

    def border_zprime_tmpl(ctx, bid: T, z: T, z_prime: T, is_border: T):
        for i in z:
            if ctx.grid.can_out(i):
                z_prime[i] = z[i]
                continue
            is_border[i] = 0
            z_prime[i] = 1e9
            zn = 1e9
            for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                j = ctx.grid.neighbour(i, k)
                if j != -1 and bid[j] != bid[i]:
                    is_border[i] = 1
                    zn = min(zn, z[j])
            if is_border[i]:
                z_prime[i] = max(z[i], zn)

    def init_saddle_outlet_tmpl(ctx, basin_saddle: T, outlet: T, basin_saddlenode: T, b_rcv: T):
        invalid_i = ctx.bitpack.pack(1e8, 42)
        for i in basin_saddle:
            basin_saddle[i] = invalid_i
            outlet[i] = invalid_i
            basin_saddlenode[i] = -1
            b_rcv[i] = 0

    def atomic_min_saddle_tmpl(ctx, bid: T, is_border: T, z: T, basin_saddle: T):
        invalid_a = ctx.bitpack.pack(1e8, 42)
        for i in bid:
            if not is_border[i]:
                continue
            tbid = bid[i]
            res = invalid_a
            for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                j = ctx.grid.neighbour(i, k)
                if j != -1 and bid[j] != tbid:
                    # Spill height towards j itself, so the recorded target
                    # basin is the one atomic_min_outlet routes to.
                    candidate = ctx.bitpack.pack(max(z[i], z[j]), bid[j])
                    res = min(res, candidate)
            if res != invalid_a:
                ctx.bk.atomic_min(basin_saddle[tbid], res)

    def find_saddlenode_tmpl(ctx, bid: T, is_border: T, z: T, basin_saddle: T, basin_saddlenode: T):
        for i in bid:
            if not is_border[i] or bid[i] == 0:
                continue
            target_z = ctx.bitpack.unpack_value(basin_saddle[bid[i]])
            target_b = ctx.bitpack.unpack_index(basin_saddle[bid[i]])
            is_here = False
            for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                j = ctx.grid.neighbour(i, k)
                if j != -1 and bid[j] == target_b and max(z[i], z[j]) == target_z:
                    is_here = True
            if is_here:
                ctx.bk.atomic_max(basin_saddlenode[bid[i]], i)

    def atomic_min_outlet_tmpl(ctx, bid: T, basin_saddle: T, basin_saddlenode: T, z: T, outlet: T, b_rcv: T):
        invalid_o = ctx.bitpack.pack(1e8, 42)
        for i in bid:
            if i == 0 or basin_saddle[i] == invalid_o:
                continue
            node = basin_saddlenode[i]
            best_z = 1e9
            best_b = 2147483647
            rec_out = -1
            for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
                j = ctx.grid.neighbour(node, k)
                if j != -1 and bid[j] != i:
                    cz = max(z[node], z[j])
                    bj = bid[j]
                    if cz < best_z or (cz == best_z and bj < best_b):
                        best_z = cz
                        best_b = bj
                        rec_out = j
            if rec_out > -1:
                outlet[i] = ctx.bitpack.pack(best_z, rec_out)
                b_rcv[i] = bid[rec_out]

    def set_keep_tmpl(ctx, bid: T, b_rcv: T, outlet: T, basin_saddle: T, basin_saddlenode: T):
        invalid_c = ctx.bitpack.pack(1e8, 42)
        for i in bid:
            if i == 0 or outlet[i] == invalid_c:
                continue
            brd = b_rcv[i]
            if brd != 0 and b_rcv[brd] == i and brd > i:
                outlet[i] = invalid_c
                basin_saddle[i] = invalid_c
                basin_saddlenode[i] = -1

    border_zprime = Kernel(border_zprime_tmpl, grid=grid)
    init_saddle_outlet = Kernel(init_saddle_outlet_tmpl, bitpack=bitpack)
    atomic_min_saddle = Kernel(atomic_min_saddle_tmpl, grid=grid, bitpack=bitpack)
    find_saddlenode = Kernel(find_saddlenode_tmpl, grid=grid, bitpack=bitpack)
    atomic_min_outlet = Kernel(atomic_min_outlet_tmpl, grid=grid, bitpack=bitpack)
    set_keep = Kernel(set_keep_tmpl, bitpack=bitpack)

    kernels = {
        "border_zprime": border_zprime,
        "init_saddle_outlet": init_saddle_outlet,
        "atomic_min_saddle": atomic_min_saddle,
        "find_saddlenode": find_saddlenode,
        "atomic_min_outlet": atomic_min_outlet,
        "break_cycle": set_keep,
    }

    seq = Sequence()
    seq.add("border_zprime", border_zprime)
    seq.add("init_saddle_outlet", init_saddle_outlet)
    seq.add("atomic_min_saddle", atomic_min_saddle)
    seq.add("find_saddlenode", find_saddlenode)
    seq.add("atomic_min_outlet", atomic_min_outlet)
    seq.add("break_cycle", set_keep)

    return seq, kernels


def build_reroute_carve_vanilla(*, backend: str, backend_mod, bitpack, copy_field, logn: int):
    """
    ``Sequence`` for carve+vanilla reroute: init_reroute_carve
    (tag, tag_alt, basin_saddlenode); copy_field(rec_work -> rec);
    copy_field(rec_work -> rec_jump); logn+1 unrolled iteration_reroute_carve
    (tag, tag_alt, rec, rec_work, bid) rounds; finalise_reroute_carve(rec,
    rec_jump, tag, basin_saddlenode, outlet, rerouted); copy_field(rec ->
    rec_work).

    finalise's second data arg is `rec_orig` - the snapshot taken
    of `rec_work` *before* the repeat block ran, i.e. the original,
    unjumped receiver chain - not the pointer-jumped `rec` the repeat block
    produced. The repeat block's pointer jumping is only used internally to
    propagate `tag` quickly; the actual edge reversal in finalise operates
    on the original chain, which is why finalise's own first statement
    resets `rec` from that original snapshot before reversing anything -
    This encoding stores the pit index plus one.

    Step names: "init_reroute_carve", "copy_recwork_to_rec",
    "copy_recwork_to_recjump", "iteration_carve_0".."iteration_carve_{logn}",
    "finalise_reroute_carve", "copy_rec_to_recwork". The namespace holds the
    data "rec", "rec_work", "rec_orig", "tag", "tag_alt", "bid",
    "saddlenode", "outlet" and "rerouted" (see each template's signature
    above); `finalise_reroute_carve` has the part ``bitpack``.

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.
    bitpack : Group
    copy_field : Kernel
    logn : int

    Returns
    -------
    tuple[Sequence, dict]

    """
    T = _tensor_annotation(backend_mod, backend)

    def init_reroute_carve_tmpl(ctx, tag: T, tag_alt: T, saddlenode: T):
        for i in tag:
            tag[i] = 0
        for i in tag:
            if saddlenode[i] != -1:
                tag[saddlenode[i]] = 1
        for i in tag:
            tag_alt[i] = tag[i]

    def iteration_reroute_carve_tmpl(ctx, tag: T, tag_alt: T, rec: T, rec_work: T, bid: T):
        for i in tag:
            if bid[i] == 0:
                continue
            if tag[i] and rec[i] != i:
                tag_alt[rec[i]] = 1
            rec_work[i] = rec[i]
        for i in tag:
            if bid[i] == 0:
                continue
            if rec_work[i] != i:
                rec[i] = rec_work[rec_work[i]]
            tag[i] = tag_alt[i]

    def finalise_reroute_carve_tmpl(ctx, rec: T, rec_orig: T, tag: T, saddlenode: T, outlet: T, rerouted: T):
        invalid = ctx.bitpack.pack(1e8, 42)
        for i in rec:
            rec[i] = rec_orig[i]
        for i in rec:
            if tag[rec_orig[i]] and tag[i] and i != rec_orig[i]:
                rec[rec_orig[i]] = i
                rerouted[rec_orig[i]] = 1
        for i in rec:
            if outlet[i] != invalid:
                node = ctx.bitpack.unpack_index(outlet[i])
                rec[saddlenode[i]] = node
                rerouted[saddlenode[i]] = 1

    init_reroute_carve = Kernel(init_reroute_carve_tmpl)
    iteration_reroute_carve = Kernel(iteration_reroute_carve_tmpl)
    finalise_reroute_carve = Kernel(finalise_reroute_carve_tmpl, bitpack=bitpack)

    kernels = {
        "init_reroute_carve": init_reroute_carve,
        "iteration_reroute_carve": iteration_reroute_carve,
        "finalise_reroute_carve": finalise_reroute_carve,
    }

    seq = Sequence()
    seq.add("init_reroute_carve", init_reroute_carve)
    seq.add("copy_recwork_to_rec", copy_field, src="rec_work", dst="rec")
    seq.add("copy_recwork_to_recjump", copy_field, src="rec_work", dst="rec_orig")
    for k in range(logn + 1):
        seq.add(f"iteration_carve_{k}", iteration_reroute_carve)
    seq.add("finalise_reroute_carve", finalise_reroute_carve)
    seq.add("copy_rec_to_recwork", copy_field, src="rec", dst="rec_work")

    return seq, kernels


def build_reroute_carve_optimized(*, backend: str, backend_mod, bitpack, n_flat: int):
    """
    carve_basins_serial ``Kernel`` - one launch, one serial thread per
    basin walking `rec` from the saddle node to the pit reversing links,
    then saddle -> outlet.

    The saddle->pit walk is bounded by a `guard < n_flat` counter: distinct
    basins' chains are expected node-disjoint (so the reversals never race),
    and the guard turns any case where they are not into an incomplete carve
    (a pit survives to the next round) rather than an unbounded in-kernel hang - the same bound
    label_basins_walk already applies to its own per-thread walk. (`vanilla`'s
    pointer-jump carve is inherently bounded and needs no such guard.)

    Data args (rec, basin_saddlenode, outlet). Part ``bitpack``.

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.
    bitpack : Group
    n_flat : int
        Walk guard bound.

    Returns
    -------
    Kernel

    """
    T = _tensor_annotation(backend_mod, backend)
    NFLAT = n_flat

    def carve_basins_serial_tmpl(ctx, rec: T, basin_saddlenode: T, outlet: T):
        invalid = ctx.bitpack.pack(1e8, 42)
        for b in basin_saddlenode:
            s = basin_saddlenode[b]
            if s == -1 or outlet[b] == invalid:
                continue
            out_node = ctx.bitpack.unpack_index(outlet[b])
            node = s
            nxt = rec[node]
            rec[node] = out_node
            guard = 0
            while nxt != node and guard < NFLAT:
                nnxt = rec[nxt]
                rec[nxt] = node
                node = nxt
                nxt = nnxt
                guard += 1

    return Kernel(carve_basins_serial_tmpl, bitpack=bitpack)


def build_reroute_jump(*, backend: str, backend_mod, bitpack):
    """
    reroute_jump ``Kernel`` - one launch, pit points straight at the
    outlet. Shared unchanged by both `method`s: called with the currently
    resolved receiver buffer bound to its `rec` argument, whichever buffer
    that is for a given method.

    The write is deliberately `rec[i - 1]`, not `rec[i]`: the loop is over
    basin ids (`i` ranges over `outlet`'s own index space) and basin id =
    pit index + 1, so `i - 1` is the pit node.
    it - see _cupy_depressions.py's build_reroute_jump and make_depressions'
    docstring for the same note.

    Data args (rec, outlet, rerouted). Part ``bitpack``.

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.
    bitpack : Group

    Returns
    -------
    Kernel

    """
    T = _tensor_annotation(backend_mod, backend)

    def reroute_jump_tmpl(ctx, rec: T, outlet: T, rerouted: T):
        invalid = ctx.bitpack.pack(1e8, 42)
        for i in rerouted:
            rerouted[i] = 0
        for i in rec:
            if outlet[i] != invalid:
                rrec = ctx.bitpack.unpack_index(outlet[i])
                rec[i - 1] = rrec
                rerouted[i - 1] = 1

    return Kernel(reroute_jump_tmpl, bitpack=bitpack)


def build_depression_counter(*, backend: str, backend_mod, grid):
    """
    depression_counter ``Kernel``, data args (rec, ndep): atomic-adds 1
    into `ndep[None]` for every self-receiving node that cannot drain. The
    caller must reset the backing scalar Parameter to 0 (`.set(0)`) before
    each launch - this kernel only accumulates, mirroring ops.Reduce.
    run_sum's own reset-then-launch pattern. `ndep` is data (the raw
    backing field, `ndep.handle`), not a parameter - a genuinely concurrent
    atomic accumulate needs the raw field, the same "concurrently mutated is
    data by definition" classification make_accumulation's own atomic `q`
    and ops.Reduce's own accumulators already use; parameter access stays
    strict get()/set_node(). Part ``grid`` (`ctx.grid.can_out(i)`).

    Parameters
    ----------
    backend : str
        "taichi" or "quadrants".
    backend_mod
        The bound `ti`/`qd` module.
    grid : Group

    Returns
    -------
    Kernel

    """
    T = _tensor_annotation(backend_mod, backend)

    def depression_counter_tmpl(ctx, rec: T, ndep: T):
        for i in rec:
            if rec[i] == i and not ctx.grid.can_out(i) and not ctx.grid.nodata(i):
                ctx.bk.atomic_add(ndep[None], 1)

    return Kernel(depression_counter_tmpl, grid=grid)
