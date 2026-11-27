"""CUDA templates for flow accumulation."""

from ..core import new_uid
from ..core.model import Helper, Kernel, Sequence


def build_ping_pong_helpers():
    """
    get_src(src, tid)/update_src(src, tid, flip) ``Helper`` recipes - see
    _closure_accum.py's build_ping_pong_helpers for the sign/magnitude
    encoding and the one ``ITER`` entry (both apply identically here).

    """
    get_src = Helper("""
__device__ int pf_get_src(const int* src, int tid) {
    int entry = src[tid];
    int it = $ctx.ITER.get(0)$;
    int flip = entry < 0;
    if (abs(entry) == (it + 1)) flip = !flip;
    return flip;
}
""")
    update_src = Helper("""
__device__ void pf_update_src(int* src, int tid, int flip) {
    int it = $ctx.ITER.get(0)$;
    src[tid] = (flip ? 1 : -1) * (it + 1);
}
""")
    return get_src, update_src


def build_atomic(*, n_flat: int):
    """
    Two ``Kernel`` recipes, data args (q,) and (rec, q): "q_init"
    (q[i] = SOURCE.get(i)) must be run, and finish, before "accum" (the
    atomic descent). Two real launches rather than one, unlike the closure
    backends' single kernel (see _closure_accum.py's build_atomic) -
    a single CUDA __global__ has no portable grid-wide barrier the way two
    consecutive top-level Taichi/Quadrants for-loops do, so without a second
    launch a thread could atomicAdd into q[j] before node j's own thread has
    run its q[j] = SOURCE.get(j) initialization.

    `SOURCE` is a parameter (any mode) of the caller's namespace, read by
    both. ``q`` is data because CUDA updates it with ``atomicAdd``.

    Parameters
    ----------
    n_flat : int

    Returns
    -------
    dict
        {"q_init": Kernel, "accum": Kernel}.

    """
    t = f"pa{new_uid()}"
    q_init = (
        Kernel(f"""
extern "C" __global__ void {t}_q_init(float* q) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    q[i] = $ctx.SOURCE.get(i)$;
}}
""", domain=n_flat)
    )
    # wi is re-read from `SOURCE`, not from q[i]: q[i] is a live accumulation
    # target every other thread may already be atomic-adding into by the
    # time this thread runs (thread order across blocks is not guaranteed),
    # so reading q[i] here would race against those writes and silently
    # inflate wi with contributions that arrived early - exactly the bug an
    # earlier version of this kernel had (q[i] as a shortcut for wi, to avoid
    # re-binding `source`), caught by a max_abs deviation of ~1e23 at
    # n_flat=1e6 in _verify_accum.py.
    # accum_downstream_atomic_kernel and the closure-backend port, which
    # both re-read the weight function/Parameter directly for this reason.
    accum = (
        Kernel(f"""
extern "C" __global__ void {t}_accum_downstream_atomic(const int* rec, float* q) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    if (rec[i] == i) return;
    float wi = $ctx.SOURCE.get(i)$;
    int j = rec[i];
    int guard = 0;
    while (j != rec[j] && guard < {n_flat}) {{
        atomicAdd(&q[j], wi);
        j = rec[j];
        guard++;
    }}
    atomicAdd(&q[j], wi);
}}
""", domain=n_flat)
    )
    return {"q_init": q_init, "accum": accum}


def build_rake_compress(*, n_neighbours: int, logn: int, n_flat: int):
    """
    ``Sequence`` for the rake-and-compress accumulation, plus the
    ``Kernel`` recipes it is made of - see _closure_accum.py's build_rake_compress
    for the step sequence and the loop-vs-unroll design choice.

    Unlike the closure backends, the ITER bump is a separate step
    ("bump_iteration", not folded into rake_compress_accum's own body): a
    single CUDA `__global__` has no guarantee that a second top-level loop
    runs strictly after the first the way two consecutive Taichi/Quadrants
    `for` loops do, so the body of the loop "rake" is `["rake_step",
    "bump_iteration"]`, two real launches per round, mirroring build_atomic's
    own closure/cupy split for the same reason. Step names: "zero_init",
    "reset_iteration", "q_init", "receivers_to_donors", "rake_step" (the
    rake_compress_accum kernel), "bump_iteration", "decrement_iteration",
    "fuse_accum_buffers". The namespace holds the parameters ``SOURCE`` and
    ``ITER`` (one entry for every step and helper).

    Every kernel here launches over an n_flat-sized index space except the
    single-thread iteration bookkeeping steps ("reset_iteration",
    "bump_iteration", "decrement_iteration"). Each kernel owns its domain
    and optional block size, so sequence compilation needs no per-step launch
    overrides.

    Parameters
    ----------
    n_neighbours : int
    logn : int
    n_flat : int

    Returns
    -------
    tuple[Sequence, dict]

    """
    NN = n_neighbours
    t = f"pr{new_uid()}"

    get_src, update_src = build_ping_pong_helpers()

    zero_init = Kernel(f"""
extern "C" __global__ void {t}_zero_init(int* ndonors, int* ndonors_alt, int* src) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    ndonors[i] = 0;
    ndonors_alt[i] = 0;
    src[i] = 0;
}}
""", domain=n_flat)
    reset_iteration = Kernel(f"""
extern "C" __global__ void {t}_reset_iteration() {{
    $ctx.ITER.set_node(0, 0)$;
}}
""", domain=1, block=1)
    decrement_iteration = Kernel(f"""
extern "C" __global__ void {t}_decrement_iteration() {{
    int cur = $ctx.ITER.get(0)$;
    $ctx.ITER.set_node(0, cur - 1)$;
}}
""", domain=1, block=1)
    # Unlike the closure backends (rake_compress_accum's own second
    # top-level `for` loop bumps ITER, ordered after the rake pass as a
    # separate offloaded task for free), cupy has no such guarantee inside
    # one `__global__` - a genuinely separate, single-thread launch is
    # required after every rake pass, mirroring the closure/cupy split
    # build_atomic already has for its own barrier reason.
    bump_iteration = Kernel(f"""
extern "C" __global__ void {t}_bump_iteration() {{
    int cur = $ctx.ITER.get(0)$;
    $ctx.ITER.set_node(0, cur + 1)$;
}}
""", domain=1, block=1)
    q_init = Kernel(f"""
extern "C" __global__ void {t}_q_init(float* q) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    q[i] = $ctx.SOURCE.get(i)$;
}}
""", domain=n_flat)
    receivers_to_donors = Kernel(f"""
extern "C" __global__ void {t}_receivers_to_donors(const int* rec, int* donors, int* ndonors) {{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= {n_flat}) return;
    int rcv = rec[tid];
    if (rcv != tid) {{
        int old_val = atomicAdd(&ndonors[rcv], 1);
        donors[rcv * {NN} + old_val] = tid;
    }}
}}
""", domain=n_flat)
    rake_compress_accum = (
        Kernel(f"""
extern "C" __global__ void {t}_rake_compress_accum(int* donors, int* ndonors, float* q, int* src,
                                         int* donors_alt, int* ndonors_alt, float* q_alt) {{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= {n_flat}) return;
    int flip = $ctx.get_src(src, tid)$;

    int worked = 0;
    int todo = flip ? ndonors_alt[tid] : ndonors[tid];
    int base = tid * {NN};
    int donors_local[{NN}];
    for (int t2 = 0; t2 < {NN}; t2++) donors_local[t2] = -1;
    float q_added = 0.0f;

    int i = 0;
    while (i < todo && i < {NN}) {{
        if (donors_local[i] == -1) {{
            donors_local[i] = flip ? donors_alt[base + i] : donors[base + i];
        }}
        int did = donors_local[i];

        int flip_donor = $ctx.get_src(src, did)$;
        int ndnr_val = flip_donor ? ndonors_alt[did] : ndonors[did];

        if (ndnr_val <= 1) {{
            if (!worked) {{
                q_added = flip ? q_alt[tid] : q[tid];
            }}
            worked = 1;
            float q_val = flip_donor ? q_alt[did] : q[did];
            q_added += q_val;
            if (ndnr_val == 0) {{
                todo -= 1;
                if (todo > i) {{
                    donors_local[i] = flip ? donors_alt[base + todo] : donors[base + todo];
                }}
                i -= 1;
            }} else {{
                int donor_base = did * {NN};
                donors_local[i] = flip_donor ? donors_alt[donor_base] : donors[donor_base];
            }}
        }}
        i += 1;
    }}
    if (worked) {{
        if (flip) {{
            ndonors[tid] = todo;
            q[tid] = q_added;
            for (int j = 0; j < {NN}; j++) {{
                if (j < todo) donors[base + j] = donors_local[j];
            }}
        }} else {{
            ndonors_alt[tid] = todo;
            q_alt[tid] = q_added;
            for (int j = 0; j < {NN}; j++) {{
                if (j < todo) donors_alt[base + j] = donors_local[j];
            }}
        }}
        $ctx.update_src(src, tid, flip)$;
    }}
}}
""", domain=n_flat, get_src=get_src, update_src=update_src)
    )
    fuse_accum_buffers = (
        Kernel(f"""
extern "C" __global__ void {t}_fuse_accum_buffers(float* q, int* src, float* q_alt) {{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= {n_flat}) return;
    if ($ctx.get_src(src, tid)$) {{
        q[tid] = q_alt[tid];
    }}
}}
""", domain=n_flat, get_src=get_src)
    )

    kernels = {
        "zero_init": zero_init,
        "reset_iteration": reset_iteration,
        "bump_iteration": bump_iteration,
        "decrement_iteration": decrement_iteration,
        "q_init": q_init,
        "receivers_to_donors": receivers_to_donors,
        "rake_compress_accum": rake_compress_accum,
        "fuse_accum_buffers": fuse_accum_buffers,
    }

    body = Sequence().add("rake_step", rake_compress_accum).add("bump_iteration", bump_iteration)
    seq = (Sequence().add("zero_init", zero_init).add("reset_iteration", reset_iteration)
           .add("q_init", q_init).add("receivers_to_donors", receivers_to_donors)
           .loop("rake", body, logn + 1)
           .add("decrement_iteration", decrement_iteration).add("fuse_accum_buffers", fuse_accum_buffers))
    return seq, kernels


def build_pointer_jump_push(*, rounds: int, n_flat: int):
    """
    ``Sequence`` for the pointer-jump-push accumulation, plus the
    ``Kernel`` recipes it is made of - see _closure_accum.py's
    build_pointer_jump_push for the step sequence, retirement rule and the
    renamed ping-pong (identical namespace names here).

    Unlike the closure backend's single accum_pointer_jump_push_step (two
    consecutive top-level `for` loops give the copy-then-push barrier for
    free), cupy needs two separate `__global__` launches per occurrence
    (step_copy, step_core) - a `__syncthreads()` only orders threads within
    one block, and a push may target an index owned by a thread in a
    different block, so only a real launch boundary guarantees the q_next
    copy has landed everywhere before any atomicAdd into it (mirrors
    _cupy_receivers.py's build_atomic q_init/accum split for the same
    reason). Each occurrence is therefore two steps, not one: "step_a" is
    ("step_a_copy", "step_a_core") and "step_b" is ("step_b_copy",
    "step_b_core"), both pairs in the loop body so a round is always
    copy-then-core, for both directions.

    Parameters
    ----------
    rounds : int
        Already rounded to even by the caller.
    n_flat : int

    Returns
    -------
    tuple[Sequence, dict]

    """
    t = f"pj{new_uid()}"
    q_init = Kernel(f"""
extern "C" __global__ void {t}_q_init(float* q) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    q[i] = $ctx.SOURCE.get(i)$;
}}
""", domain=n_flat)
    copy_rec_to_work = Kernel(f"""
extern "C" __global__ void {t}_copy_rec_to_work(const int* rec, int* work) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    work[i] = rec[i];
}}
""", domain=n_flat)
    step_copy = Kernel(f"""
extern "C" __global__ void {t}_step_copy(const float* q_curr, float* q_next) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    q_next[i] = q_curr[i];
}}
""", domain=n_flat)
    step_core = (
        Kernel(f"""
extern "C" __global__ void {t}_step_core(const int* rec_curr, int* rec_next, const float* q_curr, float* q_next) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n_flat}) return;
    int parent = rec_curr[i];
    rec_next[i] = parent;
    if (parent != i) {{
        float wi = q_curr[i];
        if (wi != 0.0f) {{
            atomicAdd(&q_next[parent], wi);
        }}
        int grandparent = rec_curr[parent];
        rec_next[i] = (grandparent == parent) ? i : grandparent;
    }}
}}
""", domain=n_flat)
    )

    kernels = {
        "q_init": q_init,
        "copy_rec_to_work": copy_rec_to_work,
        "accum_pointer_jump_push_step_copy": step_copy,
        "accum_pointer_jump_push_step_core": step_core,
    }

    body = (Sequence()
            .add("step_a_copy", step_copy, q_curr="q", q_next="q_work")
            .add("step_a_core", step_core, rec_curr="work", rec_next="work2", q_curr="q", q_next="q_work")
            .add("step_b_copy", step_copy, q_curr="q_work", q_next="q")
            .add("step_b_core", step_core, rec_curr="work2", rec_next="work", q_curr="q_work", q_next="q"))
    seq = Sequence().add("q_init", q_init).add("copy_rec_to_work", copy_rec_to_work).loop("rounds", body, rounds // 2)
    return seq, kernels
