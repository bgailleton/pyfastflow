"""CUDA templates for depression handling."""

from ..core.model import Helper, Kernel, Sequence


def build_atomic_min_ll():
    """
    atomicMin over a signed 64-bit cell via a CAS loop - CUDA has no native
    atomicMin for signed long long (only int and unsigned long long), and
    the bitpacked saddle/outlet values need signed comparison to match
    Taichi/Quadrants' `atomic_min` over an i64 field.

    Returns
    -------
    Helper

    """
    t = "pd_flow_atomic_min_ll"
    return Helper(f"""
__device__ long long {t}_atomic_min_ll(long long* addr, long long val) {{
    long long old = *addr, assumed;
    do {{
        assumed = old;
        if (assumed <= val) break;
        old = (long long)atomicCAS((unsigned long long*)addr, (unsigned long long)assumed, (unsigned long long)val);
    }} while (assumed != old);
    return old;
}}
""")


def build_copy_field(*, n_flat: int):
    """
    dst[i] = src[i] over a whole n_flat int32 buffer - see
    _closure_depressions.py's build_copy_field.

    Parameters
    ----------
    n_flat : int

    Returns
    -------
    Kernel

    """
    t = "pd_flow_copy_field"
    return (
        Kernel(f"""
__global__ void {t}_copy_field(const int* src, int* dst) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    dst[i] = src[i];
}}
""", domain=n_flat)
    )


def build_basin_id_init(*, grid, n_flat: int):
    """
    bid[i] = 0 on a can_out node, i+1 otherwise. Data arg (bid,). Part
    ``grid``.

    Parameters
    ----------
    grid : Group
    n_flat : int

    Returns
    -------
    Kernel

    """
    t = "pbi_flow_basin_id_init"
    return (
        Kernel(f"""
__global__ void {t}_basin_id_init(int* bid) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    bid[i] = ($ctx.grid.nodata(i)$ || $ctx.grid.can_out(i)$) ? 0 : (i + 1);
}}
""", domain=n_flat, grid=grid)
    )


def build_propagate_basin_iter(*, n_flat: int):
    """One pointer-jump step over `rec_jump`. Data arg (rec_jump,).

    Parameters
    ----------
    n_flat : int

    Returns
    -------
    ``Kernel``
    """
    t = "pbi_flow_propagate_basin_iter"
    return (
        Kernel(f"""
__global__ void {t}_propagate_basin_iter(int* rec_jump) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    if (rec_jump[i] != rec_jump[rec_jump[i]]) {{
        rec_jump[i] = rec_jump[rec_jump[i]];
    }}
}}
""", domain=n_flat)
    )


def build_propagate_basin_final(*, n_flat: int):
    """bid[i] = bid[root(i)]. Data args (bid, rec_jump).

    Parameters
    ----------
    n_flat : int

    Returns
    -------
    ``Kernel``
    """
    t = "pbf_flow_propagate_basin_final"
    return (
        Kernel(f"""
__global__ void {t}_propagate_basin_final(int* bid, const int* rec_jump) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    bid[i] = bid[rec_jump[i]];
}}
""", domain=n_flat)
    )


def build_basin_labelling_vanilla(*, grid, copy_field, n_flat: int, logn: int):
    """
    ``Sequence`` for vanilla basin labelling - see
    _closure_depressions.py's own (identical step sequence and unroll
    choice). Every step here is already one launch (no cross-loop splitting
    needed for this variant - it has no per-round cross-thread ordering
    dependency other kernels here need split for).

    Parameters
    ----------
    grid : Group
    copy_field : Kernel
    n_flat : int
    logn : int

    Returns
    -------
    tuple[Sequence, dict]

    """
    basin_id_init = build_basin_id_init(grid=grid, n_flat=n_flat)
    propagate_basin_iter = build_propagate_basin_iter(n_flat=n_flat)
    propagate_basin_final = build_propagate_basin_final(n_flat=n_flat)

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


def build_label_from_route(*, grid, n_flat: int):
    """
    bid[i] = 0 if the node basin_route reaches can output, else root + 1 - the
    carried-route basin labelling. Data args (bid, basin_route); part
    ``grid`` for can_out. See _closure_depressions.py's build_label_from_route.

    """
    t = "lfr_flow_label_from_route"
    return (
        Kernel(f"""
__global__ void {t}_label_from_route(int* bid, const int* basin_route) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    int root = basin_route[i];
    bid[i] = $ctx.grid.can_out(root)$ ? 0 : (root + 1);
}}
""", domain=n_flat, grid=grid)
    )


def build_basin_labelling_route(*, grid, n_flat: int, logn: int):
    """
    ``Sequence`` for basin labelling from the carried `basin_route`: logn+1
    unrolled contractions of basin_route, then label_from_route. See
    _closure_depressions.py's build_basin_labelling_route.

    Step names: "contract_0".."contract_{logn}", "label_from_route". The
    contractions read `rec_jump`, which a caller renames to its basin_route
    buffer.

    """
    propagate_basin_iter = build_propagate_basin_iter(n_flat=n_flat)
    label_from_route = build_label_from_route(grid=grid, n_flat=n_flat)

    kernels = {"propagate_basin_iter": propagate_basin_iter, "label_from_route": label_from_route}

    seq = Sequence()
    for k in range(logn + 1):
        seq.add(f"contract_{k}", propagate_basin_iter)
    seq.add("label_from_route", label_from_route)

    return seq, kernels


def build_merge_basin_route(*, bitpack, n_flat: int):
    """
    basin_route[pit] = outlet node, folding every kept basin into its receiver
    (basin id = pit + 1). Data args (outlet, basin_route); part ``bitpack``
    for unpack_index. See _closure_depressions.py's build_merge_basin_route.

    """
    t = "mbr_flow_merge_basin_route"
    return (
        Kernel(f"""
__global__ void {t}_merge_basin_route(const long long* outlet, int* basin_route) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    long long invalid = $ctx.bitpack.pack(1e8, 42)$;
    if (i == 0 || outlet[i] == invalid) return;
    int p_rcv = $ctx.bitpack.unpack_index(outlet[i])$;
    basin_route[i - 1] = p_rcv;
}}
""", domain=n_flat, bitpack=bitpack)
    )


def build_basin_labelling_optimized(*, grid, n_flat: int):
    """
    ``Sequence`` for optimized basin labelling - the closure
    backends' single label_basins_walk launch split into three real
    launches (copy, path-halving, bid finalize), since the path-halving
    phase needs every thread's copy to have landed first, and the finalize
    phase needs every thread's path-halving to have converged first.

    Parameters
    ----------
    grid : Group
    n_flat : int

    Returns
    -------
    tuple[Sequence, dict]

    """
    t = "pbo_flow_basin_labelling_optimized"

    walk_copy = (
        Kernel(f"""
__global__ void {t}_walk_copy(const int* rec, int* rec_jump) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    rec_jump[i] = rec[i];
}}
""", domain=n_flat)
    )
    walk_halving = (
        Kernel(f"""
__global__ void {t}_walk_halving(int* rec_jump) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    int guard = 0;
    while (rec_jump[i] != rec_jump[rec_jump[i]] && guard < {n_flat}) {{
        rec_jump[i] = rec_jump[rec_jump[i]];
        guard++;
    }}
}}
""", domain=n_flat)
    )
    walk_finalize = (
        Kernel(f"""
__global__ void {t}_walk_finalize(const int* rec_jump, int* bid) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    int root = rec_jump[i];
    bid[i] = $ctx.grid.can_out(root)$ ? 0 : root + 1;
}}
""", domain=n_flat, grid=grid)
    )

    kernels = {"walk_copy": walk_copy, "walk_halving": walk_halving, "walk_finalize": walk_finalize}

    seq = Sequence()
    seq.add("walk_copy", walk_copy)
    seq.add("walk_halving", walk_halving)
    seq.add("walk_finalize", walk_finalize)

    return seq, kernels


def build_saddlesort(*, grid, bitpack, n_flat: int):
    """
    ``Sequence`` for the six saddlesort passes - see
    _closure_depressions.py's build_saddlesort for the step sequence.
    `bitpack` is the ``Group`` ops.make_bitpack_group returns
    (`$ctx.bitpack.pack(...)$`/`.unpack_value`/`.unpack_index`), the part
    ``bitpack`` of each ``Kernel`` that calls one of the three.
    `atomic_min_ll` (build_atomic_min_ll) is a part of the two kernels that
    need it.

    Parameters
    ----------
    grid : Group
    bitpack : Group
    n_flat : int

    Returns
    -------
    tuple[Sequence, dict]

    """
    atomic_min_ll = build_atomic_min_ll()
    t = "pss_flow_saddlesort"

    border_zprime = (
        Kernel(f"""
__global__ void {t}_border_zprime(const int* bid, const float* z, float* z_prime, unsigned char* is_border) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    if ($ctx.grid.nodata(i)$) {{
        is_border[i] = 0;
        z_prime[i] = 1e9f;
        return;
    }}
    if ($ctx.grid.can_out(i)$) {{
        z_prime[i] = z[i];
        return;
    }}
    is_border[i] = 0;
    z_prime[i] = 1e9f;
    float zn = 1e9f;
    int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
    for (int k = 0; k < nk; k++) {{
        int j = $ctx.grid.neighbour(i, k)$;
        if (j != -1 && bid[j] != bid[i]) {{
            is_border[i] = 1;
            zn = fminf(zn, z[j]);
        }}
    }}
    if (is_border[i]) {{
        z_prime[i] = fmaxf(z[i], zn);
    }}
}}
""", domain=n_flat, grid=grid)
    )
    init_saddle_outlet = (
        Kernel(f"""
__global__ void {t}_init_saddle_outlet(long long* basin_saddle, long long* outlet, int* basin_saddlenode, int* b_rcv) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    long long invalid = $ctx.bitpack.pack(1e8, 42)$;
    basin_saddle[i] = invalid;
    outlet[i] = invalid;
    basin_saddlenode[i] = -1;
    b_rcv[i] = 0;
}}
""", domain=n_flat, bitpack=bitpack)
    )
    atomic_min_saddle = (
        Kernel(f"""
__global__ void {t}_atomic_min_saddle(const int* bid, const unsigned char* is_border, const float* z, long long* basin_saddle) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    if (!is_border[i]) return;
    long long invalid = $ctx.bitpack.pack(1e8, 42)$;
    int tbid = bid[i];
    long long res = invalid;
    int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
    for (int k = 0; k < nk; k++) {{
        int j = $ctx.grid.neighbour(i, k)$;
        if (j != -1 && bid[j] != tbid) {{
            // Spill height towards j itself, so the recorded target basin is
            // the one atomic_min_outlet routes to.
            long long candidate = $ctx.bitpack.pack(fmaxf(z[i], z[j]), bid[j])$;
            res = (candidate < res) ? candidate : res;
        }}
    }}
    if (res != invalid) {{
        $ctx.atomic_min_ll(&basin_saddle[tbid], res)$;
    }}
}}
""", domain=n_flat, grid=grid, bitpack=bitpack, atomic_min_ll=atomic_min_ll)
    )
    find_saddlenode = (
        Kernel(f"""
__global__ void {t}_find_saddlenode(const int* bid, const unsigned char* is_border, const float* z,
                                     const long long* basin_saddle, int* basin_saddlenode) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    if (!is_border[i] || bid[i] == 0) return;
    long long packed = basin_saddle[bid[i]];
    float target_z = $ctx.bitpack.unpack_value(packed)$;
    int target_b = $ctx.bitpack.unpack_index(packed)$;
    int is_here = 0;
    int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
    for (int k = 0; k < nk; k++) {{
        int j = $ctx.grid.neighbour(i, k)$;
        if (j != -1 && bid[j] == target_b && fmaxf(z[i], z[j]) == target_z) {{
            is_here = 1;
        }}
    }}
    if (is_here) {{
        atomicMax(&basin_saddlenode[bid[i]], i);
    }}
}}
""", domain=n_flat, grid=grid, bitpack=bitpack)
    )
    atomic_min_outlet = (
        Kernel(f"""
__global__ void {t}_atomic_min_outlet(const int* bid, const long long* basin_saddle, const int* basin_saddlenode,
                                       const float* z, long long* outlet, int* b_rcv) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    long long invalid = $ctx.bitpack.pack(1e8, 42)$;
    if (i == 0 || basin_saddle[i] == invalid) return;
    int node = basin_saddlenode[i];
    float best_z = 1e9f;
    int best_b = 2147483647;
    int rec_out = -1;
    int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
    for (int k = 0; k < nk; k++) {{
        int j = $ctx.grid.neighbour(node, k)$;
        if (j != -1 && bid[j] != i) {{
            float cz = fmaxf(z[node], z[j]);
            int bj = bid[j];
            if (cz < best_z || (cz == best_z && bj < best_b)) {{
                best_z = cz;
                best_b = bj;
                rec_out = j;
            }}
        }}
    }}
    if (rec_out > -1) {{
        outlet[i] = $ctx.bitpack.pack(best_z, rec_out)$;
        b_rcv[i] = bid[rec_out];
    }}
}}
""", domain=n_flat, grid=grid, bitpack=bitpack)
    )
    set_keep = (
        Kernel(f"""
__global__ void {t}_set_keep(const int* bid, const int* b_rcv, long long* outlet, long long* basin_saddle, int* basin_saddlenode) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    long long invalid = $ctx.bitpack.pack(1e8, 42)$;
    if (i == 0 || outlet[i] == invalid) return;
    int brd = b_rcv[i];
    if (brd != 0 && b_rcv[brd] == i && brd > i) {{
        outlet[i] = invalid;
        basin_saddle[i] = invalid;
        basin_saddlenode[i] = -1;
    }}
}}
""", domain=n_flat, bitpack=bitpack)
    )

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


def build_reroute_carve_vanilla(*, bitpack, copy_field, n_flat: int, logn: int):
    """
    ``Sequence`` for carve+vanilla reroute - see
    _closure_depressions.py's build_reroute_carve_vanilla for the buffer
    roles (`rec_jump` here is finalise's original, unjumped snapshot, not
    the pointer-jumped result - same note applies). init_reroute_carve,
    iteration_reroute_carve and finalise_reroute_carve are each further
    split into several real launches here (no grid-wide barrier inside one
    `__global__`); the closure backends keep each as one kernel.

    Parameters
    ----------
    bitpack : Group
    copy_field : Kernel
    n_flat : int
    logn : int

    Returns
    -------
    tuple[Sequence, dict]

    """
    t = "prc_flow_reroute_carve_vanilla"

    init_reset_tag = (
        Kernel(f"""
__global__ void {t}_init_reset_tag(unsigned char* tag) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    tag[i] = 0;
}}
""", domain=n_flat)
    )
    init_scatter_tag = (
        Kernel(f"""
__global__ void {t}_init_scatter_tag(unsigned char* tag, const int* saddlenode) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    if (saddlenode[i] != -1) {{
        tag[saddlenode[i]] = 1;
    }}
}}
""", domain=n_flat)
    )
    init_copy_tag_alt = (
        Kernel(f"""
__global__ void {t}_init_copy_tag_alt(const unsigned char* tag, unsigned char* tag_alt) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    tag_alt[i] = tag[i];
}}
""", domain=n_flat)
    )
    iter_build_work = (
        Kernel(f"""
__global__ void {t}_iter_build_work(const unsigned char* tag, unsigned char* tag_alt, const int* rec,
                                     int* rec_work, const int* bid) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    if (bid[i] == 0) return;
    if (tag[i] && rec[i] != i) {{
        tag_alt[rec[i]] = 1;
    }}
    rec_work[i] = rec[i];
}}
""", domain=n_flat)
    )
    iter_jump = (
        Kernel(f"""
__global__ void {t}_iter_jump(unsigned char* tag, const unsigned char* tag_alt, int* rec,
                               const int* rec_work, const int* bid) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    if (bid[i] == 0) return;
    if (rec_work[i] != i) {{
        rec[i] = rec_work[rec_work[i]];
    }}
    tag[i] = tag_alt[i];
}}
""", domain=n_flat)
    )
    finalise_reset_rec = (
        Kernel(f"""
__global__ void {t}_finalise_reset_rec(int* rec, const int* rec_orig) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    rec[i] = rec_orig[i];
}}
""", domain=n_flat)
    )
    finalise_reverse = (
        Kernel(f"""
__global__ void {t}_finalise_reverse(int* rec, const int* rec_orig, const unsigned char* tag, unsigned char* rerouted) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    int ro = rec_orig[i];
    if (tag[ro] && tag[i] && i != ro) {{
        rec[ro] = i;
        rerouted[ro] = 1;
    }}
}}
""", domain=n_flat)
    )
    finalise_outlet = (
        Kernel(f"""
__global__ void {t}_finalise_outlet(int* rec, const long long* outlet, const int* saddlenode, unsigned char* rerouted) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    long long invalid = $ctx.bitpack.pack(1e8, 42)$;
    if (outlet[i] != invalid) {{
        int node = $ctx.bitpack.unpack_index(outlet[i])$;
        rec[saddlenode[i]] = node;
        rerouted[saddlenode[i]] = 1;
    }}
}}
""", domain=n_flat, bitpack=bitpack)
    )

    kernels = {
        "init_reset_tag": init_reset_tag,
        "init_scatter_tag": init_scatter_tag,
        "init_copy_tag_alt": init_copy_tag_alt,
        "iter_build_work": iter_build_work,
        "iter_jump": iter_jump,
        "finalise_reset_rec": finalise_reset_rec,
        "finalise_reverse": finalise_reverse,
        "finalise_outlet": finalise_outlet,
    }

    seq = Sequence()
    seq.add("init_reset_tag", init_reset_tag)
    seq.add("init_scatter_tag", init_scatter_tag)
    seq.add("init_copy_tag_alt", init_copy_tag_alt)
    seq.add("copy_recwork_to_rec", copy_field, src="rec_work", dst="rec")
    seq.add("copy_recwork_to_recjump", copy_field, src="rec_work", dst="rec_orig")
    for k in range(logn + 1):
        seq.add(f"iter_build_work_{k}", iter_build_work)
        seq.add(f"iter_jump_{k}", iter_jump)
    seq.add("finalise_reset_rec", finalise_reset_rec)
    seq.add("finalise_reverse", finalise_reverse)
    seq.add("finalise_outlet", finalise_outlet)
    seq.add("copy_rec_to_recwork", copy_field, src="rec", dst="rec_work")

    return seq, kernels


def build_reroute_carve_optimized(*, bitpack, n_flat: int):
    """
    carve_basins_serial ``Kernel`` - one launch, one serial thread per
    basin; see _closure_depressions.py's build_reroute_carve_optimized.
    Node-disjoint chains across basins mean no cross-thread dependency at
    all, so this needs no splitting the way the vanilla carve sequence does.

    Parameters
    ----------
    bitpack : Group
    n_flat : int

    Returns
    -------
    Kernel

    """
    t = "pco_flow_reroute_carve_optimized"
    return (
        Kernel(f"""
__global__ void {t}_carve_basins_serial(int* rec, const int* basin_saddlenode, const long long* outlet) {{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= {n_flat}) return;
    long long invalid = $ctx.bitpack.pack(1e8, 42)$;
    int s = basin_saddlenode[b];
    if (s == -1 || outlet[b] == invalid) return;
    int out_node = $ctx.bitpack.unpack_index(outlet[b])$;
    int node = s;
    int nxt = rec[node];
    rec[node] = out_node;
    int guard = 0;
    while (nxt != node && guard < {n_flat}) {{
        int nnxt = rec[nxt];
        rec[nxt] = node;
        node = nxt;
        nxt = nnxt;
        guard++;
    }}
}}
""", domain=n_flat, bitpack=bitpack)
    )


def build_reroute_jump(*, bitpack, n_flat: int):
    """
    ``Sequence`` for reroute_jump - split into a reset launch
    and the jump launch itself, since the jump phase writes
    `rerouted[i - 1]` from thread `i`, a cell a *different* thread's reset
    zeroed. The closure backends keep this as one two-loop kernel.

    Basin IDs are one-based, so the write targets ``rec[i - 1]`` rather than
    ``rec[i]``.

    Parameters
    ----------
    bitpack : Group
    n_flat : int

    Returns
    -------
    tuple[Sequence, dict]

    """
    t = "prj_flow_reroute_jump"

    reset_rerouted = (
        Kernel(f"""
__global__ void {t}_reset_rerouted(unsigned char* rerouted) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    rerouted[i] = 0;
}}
""", domain=n_flat)
    )
    jump = (
        Kernel(f"""
__global__ void {t}_jump(int* rec, const long long* outlet, unsigned char* rerouted) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    long long invalid = $ctx.bitpack.pack(1e8, 42)$;
    if (outlet[i] != invalid) {{
        int rrec = $ctx.bitpack.unpack_index(outlet[i])$;
        rec[i - 1] = rrec;
        rerouted[i - 1] = 1;
    }}
}}
""", domain=n_flat, bitpack=bitpack)
    )

    kernels = {"reset_rerouted": reset_rerouted, "jump": jump}

    seq = Sequence()
    seq.add("reset_rerouted", reset_rerouted)
    seq.add("jump", jump)

    return seq, kernels


def build_depression_counter(*, grid, n_flat: int):
    """
    depression_counter ``Kernel``, data args (rec, ndep) - `ndep` is
    the storage ``ndep.handle`` of the parameter, passed as data same as `rec` (a Parameter
    reached only through `$...$` get() spans is registered read-only in the
    constant block, so atomicAdd into it needs the raw pointer as an
    ordinary data argument instead). The caller must reset `ndep` to 0
    (`.set(0)`) before each launch. Part ``grid``.

    Parameters
    ----------
    grid : Group
    n_flat : int

    Returns
    -------
    Kernel

    """
    t = "pdc_flow_depression_counter"
    return (
        Kernel(f"""
__global__ void {t}_depression_counter(const int* rec, int* ndep) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    if (rec[i] == i && !($ctx.grid.can_out(i)$) && !($ctx.grid.nodata(i)$)) {{
        atomicAdd(ndep, 1);
    }}
}}
""", domain=n_flat, grid=grid)
    )
