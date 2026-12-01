"""CUDA operation templates for CuPy."""

from ..core.model import Group, Helper, Kernel, Sequence

# ---------------------------------------------------------------------------
# bitpack: pack(f, i) -> i64, unpack_value(p) -> f32, unpack_index(p) -> i32
# ---------------------------------------------------------------------------


def build_bitpack_group() -> Group:
    """
    pack(f, i) -> i64, unpack_value(p) -> f32, unpack_index(p) -> i32, same
    IEEE-754 bit-flip trick as _closure_blocks.build_bitpack_group, using
    CUDA's __float_as_uint/__uint_as_float. No parameters.

    """
    t = "pf_ops_bitpack_group"
    flip = Helper(f"""
__device__ unsigned int {t}_flip(float f) {{
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? (u ^ 0x80000000u) : (~u);
}}
""")
    unflip = Helper(f"""
__device__ float {t}_unflip(unsigned int u) {{
    unsigned int restored = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    return __uint_as_float(restored);
}}
""")
    pack = Helper(f"""
__device__ long long {t}_pack(float f, int i) {{
    unsigned int f_enc = $ctx.flip(f)$;
    unsigned int i_enc = (unsigned int)i;
    long long packed = ((long long)f_enc << 32) | (long long)i_enc;
    long long flipped_upper = (~packed) & (0xFFFFFFFFLL << 32);
    long long unchanged_lower = packed & 0xFFFFFFFFLL;
    return flipped_upper | unchanged_lower;
}}
""", flip=flip)
    unpack_raw = Helper(f"""
__device__ long long {t}_unpack_raw(long long packed) {{
    long long flipped_upper = (~packed) & (0xFFFFFFFFLL << 32);
    long long unchanged_lower = packed & 0xFFFFFFFFLL;
    return flipped_upper | unchanged_lower;
}}
""")
    unpack_value = Helper(f"""
__device__ float {t}_unpack_value(long long packed) {{
    long long u = $ctx.unpack_raw(packed)$;
    unsigned int f_enc = (unsigned int)(u >> 32);
    return $ctx.unflip(f_enc)$;
}}
""", unpack_raw=unpack_raw, unflip=unflip)
    unpack_index = Helper(f"""
__device__ int {t}_unpack_index(long long packed) {{
    long long u = $ctx.unpack_raw(packed)$;
    unsigned int i_enc = (unsigned int)(u & 0xFFFFFFFFLL);
    return (int)i_enc;
}}
""", unpack_raw=unpack_raw)

    group = {}
    group["pack"] = pack
    group["unpack_value"] = unpack_value
    group["unpack_index"] = unpack_index
    return Group(**group)


# ---------------------------------------------------------------------------
# math
# ---------------------------------------------------------------------------


def build_math_group() -> Group:
    """
    atan(x) via atan2f(x, 1); nextafter(x, y), one ULP of f32 towards y via
    the same bit-twiddling as _closure_blocks.build_math_group, as the parts
    of a ``Group`` under those two names. No parameters.

    """
    t = "pf_ops_math_group"
    atan = Helper(f"__device__ float {t}_atan(float x) {{ return atan2f(x, 1.0f); }}")
    nextafter = Helper(f"""
__device__ float {t}_nextafter(float x, float y) {{
    float result = y;
    if (x != y) {{
        unsigned int sign_mask = 0x80000000u;
        unsigned int ix = __float_as_uint(x);
        if (x == 0.0f) {{
            ix = (__float_as_uint(y) & sign_mask) | 1u;
        }} else if ((x > 0.0f) == (y > x)) {{
            ix += 1u;
        }} else {{
            ix -= 1u;
        }}
        result = __uint_as_float(ix);
    }}
    return result;
}}
""")

    group = {}
    group["atan"] = atan
    group["nextafter"] = nextafter
    return Group(**group)


# ---------------------------------------------------------------------------
# Elementwise kernels close over ``n`` as a build-time Python integer.
# ---------------------------------------------------------------------------


def build_elementwise(n: int) -> dict:
    """
    swap/add_B_to_A/add_B_to_weighted_A/weighted_mean_B_in_A/arange/
    multiply_by_scalar over a flat f32 buffer of length `n`, as ``Kernel``
    recipes.

    """
    t = "pf_ops_elementwise"

    def _k(template, names):
        return Kernel(template, domain=n)

    return {
        "swap": _k(
            f"""
extern "C" __global__ void {t}_swap(float* array1, float* array2) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {int(n)}) return;
    float temp = array1[i];
    array1[i] = array2[i];
    array2[i] = temp;
}}
""",
            ["array1", "array2"],
        ),
        "add_B_to_A": _k(
            f"""
extern "C" __global__ void {t}_add_B_to_A(float* array1, const float* array2) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {int(n)}) return;
    array1[i] += array2[i];
}}
""",
            ["array1", "array2"],
        ),
        "add_B_to_weighted_A": _k(
            f"""
extern "C" __global__ void {t}_add_B_to_weighted_A(float* array1, const float* array2, float weight) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {int(n)}) return;
    array1[i] += array2[i] * weight;
}}
""",
            ["array1", "array2", "weight"],
        ),
        "weighted_mean_B_in_A": _k(
            f"""
extern "C" __global__ void {t}_weighted_mean_B_in_A(float* array1, const float* array2, float weight) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {int(n)}) return;
    array1[i] = array2[i] * weight + array1[i] * (1.0f - weight);
}}
""",
            ["array1", "array2", "weight"],
        ),
        "arange": _k(
            f"""
extern "C" __global__ void {t}_arange(float* array) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {int(n)}) return;
    array[i] = (float)i;
}}
""",
            ["array"],
        ),
        "multiply_by_scalar": _k(
            f"""
extern "C" __global__ void {t}_multiply_by_scalar(float* A, float scalar) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {int(n)}) return;
    A[i] *= scalar;
}}
""",
            ["A", "scalar"],
        ),
    }


# ---------------------------------------------------------------------------
# slope (grid-aware), as _closure_blocks.build_slope_group
# ---------------------------------------------------------------------------


def build_slope_group(grid) -> Group:
    """
    sumslope_downstream(z, i) / slope_dir(z, i, k), same arithmetic as
    _closure_blocks.build_slope_group, walking `grid`'s neighbour/dx/
    n_neighbours surface through `$ctx.grid...$` spans - `grid` the part
    ``grid`` of each helper, as in the closure version.

    """
    t = "pf_ops_slope_group"
    sumslope_downstream = Helper(f"""
__device__ float {t}_sumslope_downstream(const float* z, int i) {{
    float sumslope = 0.0f;
    int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
    for (int k = 0; k < nk; k++) {{
        int j = $ctx.grid.neighbour(i, k)$;
        if (j > -1) {{
            if (z[j] < z[i]) {{
                sumslope += (z[i] - z[j]) / $ctx.grid.DX.get(0)$;
            }}
        }}
    }}
    return sumslope;
}}
""", grid=grid)
    slope_dir = Helper(f"""
__device__ float {t}_slope_dir(const float* z, int i, int k) {{
    int j = $ctx.grid.neighbour(i, k)$;
    float slope = 0.0f;
    if (j > -1) {{
        slope = (z[i] - z[j]) / $ctx.grid.DX.get(0)$;
    }}
    return slope;
}}
""", grid=grid)

    group = {}
    group["sumslope_downstream"] = sumslope_downstream
    group["slope_dir"] = slope_dir

    return Group(**group)


# ---------------------------------------------------------------------------
# block_reduce (cub::BlockReduce wrapper) - cupy only
# ---------------------------------------------------------------------------


def build_block_reduce_group(block_size: int = 128) -> Group:
    """
    sum(val): one cub::BlockReduce<float, block_size>::Sum() per calling
    block, returning the block-wide total to thread 0 (undefined on other
    threads - cub's own contract), the part "sum" of a ``Group``. The
    first compile that reaches this triggers a one-time jitify header cache
    warm-up for <cub/block/block_reduce.cuh>, roughly two minutes; that is
    expected, not a hang.

    """
    t = "pf_ops_block_reduce_group"
    sum_helper = Helper(f"""
#include <cub/block/block_reduce.cuh>
__device__ float {t}_block_reduce_sum(float val) {{
    typedef cub::BlockReduce<float, {int(block_size)}> BlockReduceT;
    __shared__ typename BlockReduceT::TempStorage temp_storage;
    return BlockReduceT(temp_storage).Sum(val);
}}
""")
    group = {}
    group["sum"] = sum_helper
    return Group(**group)


# ---------------------------------------------------------------------------
# scan compaction: read_count + scatter, as a 2-step Sequence
# ---------------------------------------------------------------------------


def build_count_and_scatter_routine(n: int, *, block: int = 256) -> Sequence:
    """
    A 2-step ``Sequence``: "read_count" (one thread, writes scan_out[n-1]
    into the parameter "COUNT") then "scatter" (one
    thread per node, `ids[scan_out[i]-1] = i` wherever `flags[i] != 0`) - the
    compaction half of scan-based stream compaction. Each kernel declares its
    own domain: one thread for "read_count", and `n` threads for "scatter".

    """
    t = "pf_ops_count_and_scatter_routine"
    read_count = Kernel(f"""
extern "C" __global__ void {t}_read_count(const int* scan_out) {{
    $ctx.COUNT.set_node(0, scan_out[{int(n)} - 1])$;
}}
""", domain=1, block=1)
    scatter = Kernel(f"""
extern "C" __global__ void {t}_scatter(const int* flags, const int* scan_out, int* ids) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {int(n)}) return;
    if (flags[i] != 0) {{
        ids[scan_out[i] - 1] = i;
    }}
}}
""", domain=int(n), block=block)

    seq = Sequence()
    seq.add("read_count", read_count)
    seq.add("scatter", scatter)
    return seq
