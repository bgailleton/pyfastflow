"""Python operation templates for Taichi and Quadrants."""

from ..core.model import Group, Helper, Kernel, Sequence

# ---------------------------------------------------------------------------
# bitpack: pack(f, i) -> i64, unpack_value(p) -> f32, unpack_index(p) -> i32
# ---------------------------------------------------------------------------


def _flip_float_bits_tmpl(ctx, f):
    u = ctx.bk.bit_cast(f, ctx.bk.u32)
    return ctx.bk.select(u & ctx.bk.u32(0x80000000) != 0, u ^ ctx.bk.u32(0x80000000), ~u)


def _unflip_float_bits_tmpl(ctx, u):
    restored = ctx.bk.select(u & ctx.bk.u32(0x80000000) != 0, ~u, u ^ ctx.bk.u32(0x80000000))
    return ctx.bk.bit_cast(restored, ctx.bk.f32)


def _pack_tmpl(ctx, f, i):
    f_enc = ctx._FLIP(f)
    i_enc = ctx.bk.bit_cast(i, ctx.bk.u32)
    packed = (ctx.bk.cast(f_enc, ctx.bk.i64) << 32) | ctx.bk.cast(i_enc, ctx.bk.i64)
    flipped_upper = (~packed) & (ctx.bk.i64(0xFFFFFFFF) << 32)
    unchanged_lower = packed & ctx.bk.i64(0xFFFFFFFF)
    return flipped_upper | unchanged_lower


def _unpack_raw_tmpl(ctx, packed):
    flipped_upper = (~packed) & (ctx.bk.i64(0xFFFFFFFF) << 32)
    unchanged_lower = packed & ctx.bk.i64(0xFFFFFFFF)
    return flipped_upper | unchanged_lower


def _unpack_value_tmpl(ctx, packed):
    u = ctx._UNPACKRAW(packed)
    f_enc = ctx.bk.cast(u >> 32, ctx.bk.u32)
    return ctx._UNFLIP(f_enc)


def _unpack_index_tmpl(ctx, packed):
    u = ctx._UNPACKRAW(packed)
    i_enc = ctx.bk.cast(u & ctx.bk.i64(0xFFFFFFFF), ctx.bk.u32)
    return ctx.bk.bit_cast(i_enc, ctx.bk.i32)


def build_bitpack_group() -> Group:
    """
    pack(f, i) -> i64, unpack_value(p) -> f32, unpack_index(p) -> i32: the
    IEEE-754 bit-flip trick that makes an i64 atomic_min double as a
    lexicographic argmin over (float, int), as the parts of a ``Group``
    under those three names. No parameters.

    """
    flip = Helper(_flip_float_bits_tmpl)
    unflip = Helper(_unflip_float_bits_tmpl)
    pack = Helper(_pack_tmpl, _FLIP=flip)
    unpack_raw = Helper(_unpack_raw_tmpl)
    unpack_value = Helper(_unpack_value_tmpl, _UNPACKRAW=unpack_raw, _UNFLIP=unflip)
    unpack_index = Helper(_unpack_index_tmpl, _UNPACKRAW=unpack_raw)

    group = {}
    group["pack"] = pack
    group["unpack_value"] = unpack_value
    group["unpack_index"] = unpack_index
    return Group(**group)


# ---------------------------------------------------------------------------
# math
# ---------------------------------------------------------------------------


def _atan_tmpl(ctx, x):
    return ctx.bk.atan2(x, 1.0)


def _nextafter_tmpl(ctx, x, y):
    result = y
    if x != y:
        sign_mask = ctx.bk.bit_cast(ctx.bk.cast(-0.0, ctx.bk.f32), ctx.bk.u32)
        ix = ctx.bk.bit_cast(x, ctx.bk.u32)
        if x == 0.0:
            ix = (ctx.bk.bit_cast(y, ctx.bk.u32) & sign_mask) | ctx.bk.cast(1, ctx.bk.u32)
        elif (x > 0.0) == (y > x):
            ix += ctx.bk.cast(1, ctx.bk.u32)
        else:
            ix -= ctx.bk.cast(1, ctx.bk.u32)
        result = ctx.bk.bit_cast(ix, ctx.bk.f32)
    return result


def build_math_group() -> Group:
    """
    atan(x) via atan2(x, 1); nextafter(x, y), one ULP of f32 towards y via
    IEEE-754 bit-twiddling (no libm nextafter on GPU), as the parts of a
    ``Group`` under those two names. No parameters.

    """
    atan = Helper(_atan_tmpl)
    nextafter = Helper(_nextafter_tmpl)

    group = {}
    group["atan"] = atan
    group["nextafter"] = nextafter
    return Group(**group)


# ---------------------------------------------------------------------------
# elementwise (kernels)
# ---------------------------------------------------------------------------


def build_elementwise(backend: str, backend_mod) -> dict:
    """
    swap/add_B_to_A/add_B_to_weighted_A/weighted_mean_B_in_A/arange/
    multiply_by_scalar over a flat buffer, as ``Kernel`` recipes compiled
    against the caller's namespace. Buffers (array1/array2/A/scalar/weight/
    array) are data arguments, not Parameters. ``multiply_by_scalar`` uses a typed scalar template argument;
    ``add_B_to_weighted_A`` receives its weight as a runtime float.

    """
    T = _tensor_annotation(backend_mod, backend)
    F = backend_mod.f32

    def swap_tmpl(ctx, array1: T, array2: T):
        for idx in ctx.bk.grouped(array1):
            temp = array1[idx]
            array1[idx] = array2[idx]
            array2[idx] = temp

    def add_B_to_A_tmpl(ctx, array1: T, array2: T):
        for i in array1:
            array1[i] += array2[i]

    def add_B_to_weighted_A_tmpl(ctx, array1: T, array2: T, weight: F):
        for i in array1:
            array1[i] += array2[i] * weight

    def weighted_mean_B_in_A_tmpl(ctx, array1: T, array2: T, weight: F):
        for i in array1:
            array1[i] = array2[i] * weight + array1[i] * (1 - weight)

    def arange_tmpl(ctx, array: T):
        for i in array:
            array[i] = i

    def multiply_by_scalar_tmpl(ctx, A: T, scalar: T):
        for i in A:
            A[i] *= scalar

    def _mk(template, names):
        return Kernel(template)

    return {
        "swap": _mk(swap_tmpl, ["array1", "array2"]),
        "add_B_to_A": _mk(add_B_to_A_tmpl, ["array1", "array2"]),
        "add_B_to_weighted_A": _mk(add_B_to_weighted_A_tmpl, ["array1", "array2", "weight"]),
        "weighted_mean_B_in_A": _mk(weighted_mean_B_in_A_tmpl, ["array1", "array2", "weight"]),
        "arange": _mk(arange_tmpl, ["array"]),
        "multiply_by_scalar": _mk(multiply_by_scalar_tmpl, ["A", "scalar"]),
    }


# ---------------------------------------------------------------------------
# slope (grid-aware): helpers with a grid part, as visu's hillshade gradients
# ---------------------------------------------------------------------------


def _sumslope_downstream_tmpl(ctx, z, i):
    sumslope = 0.0
    for k in range(ctx.grid.N_NEIGHBOURS.get(0)):
        j = ctx.grid.neighbour(i, k)
        if j > -1:
            if z[j] < z[i]:
                sumslope += (z[i] - z[j]) / ctx.grid.DX.get(0)
    return sumslope


def _slope_dir_tmpl(ctx, z, i, k):
    j = ctx.grid.neighbour(i, k)
    slope = 0.0
    if j > -1:
        slope = (z[i] - z[j]) / ctx.grid.DX.get(0)
    return slope


def build_slope_group(grid) -> Group:
    """
    sumslope_downstream(z, i): sum of (z[i]-z[j])/dx over every downstream
    neighbour of i. slope_dir(z, i, k): the signed slope towards neighbour k,
    0 where there is none. Both walk `grid`'s own neighbour/dx/n_neighbours
    surface, so they follow whatever topology/boundary/nodata `grid` was
    built with - `grid` (a ``Group``, ../grid's make_grid_group result) is
    the part ``grid`` of each helper. Its parameters resolve in the namespace
    group ``grid``, once for both helpers.

    """
    sumslope_downstream = Helper(_sumslope_downstream_tmpl, grid=grid)
    slope_dir = Helper(_slope_dir_tmpl, grid=grid)

    group = {}
    group["sumslope_downstream"] = sumslope_downstream
    group["slope_dir"] = slope_dir

    return Group(**group)


# ---------------------------------------------------------------------------
# scan (Blelloch inclusive scan + flag compaction), i32 only
# ---------------------------------------------------------------------------


def next_pow2(n: int) -> int:
    """Smallest power of 2 >= n."""
    p = 1
    while p < n:
        p *= 2
    return p


def _tensor_annotation(backend_mod, backend: str):
    """
    The data-argument annotation a kernel template needs on this closure
    backend: `ti.template()` for Taichi, `qd.Tensor` for Quadrants.

    """
    return backend_mod.template() if backend == "taichi" else backend_mod.Tensor


def _make_copy_input_to_work_tmpl(T, n, work_size):
    def copy_input_to_work_tmpl(ctx, src: T, work: T):
        for i in range(work_size):
            if i < n:
                work[i] = src[i]
            else:
                work[i] = 0

    return copy_input_to_work_tmpl


def _make_upsweep_tmpl(T, work_size, stride):
    def upsweep_tmpl(ctx, work: T):
        for i in range(work_size):
            if (i + 1) % (stride * 2) == 0:
                work[i] += work[i - stride]

    return upsweep_tmpl


def _make_set_root_zero_tmpl(T, root_index):
    def set_root_zero_tmpl(ctx, work: T):
        work[root_index] = 0

    return set_root_zero_tmpl


def _make_downsweep_tmpl(T, work_size, stride):
    def downsweep_tmpl(ctx, work: T):
        for i in range(work_size):
            if (i + 1) % (stride * 2) == 0:
                temp = work[i - stride]
                work[i - stride] = work[i]
                work[i] += temp

    return downsweep_tmpl


def _make_inclusive_and_copy_tmpl(T, n):
    def inclusive_and_copy_tmpl(ctx, inp: T, work: T, out: T):
        for i in range(n):
            if i == 0:
                out[i] = inp[i]
            else:
                out[i] = work[i] + inp[i]

    return inclusive_and_copy_tmpl


def _make_scatter_tmpl(T, n):
    def scatter_tmpl(ctx, flags: T, scan_out: T, ids: T):
        for i in range(n):
            if flags[i] == 1:
                pos = scan_out[i] - 1
                ids[pos] = i

    return scatter_tmpl


def _make_read_count_tmpl(T, n):
    def read_count_tmpl(ctx, scan_out: T):
        ctx.COUNT.set_node(0, scan_out[n - 1])

    return read_count_tmpl


def build_scan_routine(backend: str, backend_mod, n: int, work_size: int):
    """
    The Blelloch up-sweep/down-sweep ``Sequence`` over a size-`work_size`
    work buffer: copy-in, log2(work_size) up-sweep steps,
    zero the root, log2(work_size) down-sweep steps, convert to inclusive and
    copy out. Every step is a separate ``Kernel`` under its own
    name (a genuinely different template per step - each up/down-sweep
    closes over its own `stride` - so there is no same-kernel-twice
    instancing to exploit here), and every step is therefore its own kernel
    launch: each step's reads depend on every write the previous one made
    across the whole buffer, so the steps need a real global barrier between
    them, which the launch-in-order of a compiled sequence already is.

    The caller (make_scan) compiles it once with "work" (the internal
    scratch, fixed for the life of the Scan) and swaps "src" / "inp" / "out"
    (the buffers that vary) per call.

    """
    T = _tensor_annotation(backend_mod, backend)

    seq = Sequence()
    seq.add("copy_in", Kernel(_make_copy_input_to_work_tmpl(T, n, work_size)))

    stride = 1
    i = 0
    while stride < work_size:
        seq.add(f"upsweep{i}", Kernel(_make_upsweep_tmpl(T, work_size, stride)))
        stride *= 2
        i += 1

    seq.add("zero_root", Kernel(_make_set_root_zero_tmpl(T, work_size - 1)))

    stride = work_size // 2
    j = 0
    while stride > 0:
        seq.add(f"downsweep{j}", Kernel(_make_downsweep_tmpl(T, work_size, stride)))
        stride //= 2
        j += 1

    seq.add("inclusive_copy", Kernel(_make_inclusive_and_copy_tmpl(T, n)))

    return seq


def build_count_and_scatter_kernels(backend: str, backend_mod, n: int):
    """
    read_count(scan_out): writes scan_out[n-1] into a parameter
    parameter "COUNT" (a real Parameter - set_node is a plain, non-atomic
    single write from one thread). scatter(flags, scan_out, ids): for
    flags[i]==1, ids[scan_out[i]-1] = i - the scatter half of scan-based
    compaction. Returns the two ``Kernel`` recipes.

    """
    T = _tensor_annotation(backend_mod, backend)
    read_count = Kernel(_make_read_count_tmpl(T, n))
    scatter = Kernel(_make_scatter_tmpl(T, n))
    return read_count, scatter


# ---------------------------------------------------------------------------
# reduce (sum/min/max/argmin), i32 count / f32 value
# ---------------------------------------------------------------------------


def _make_sum_tmpl(T, n):
    def sum_tmpl(ctx, x: T, acc: T):
        for i in range(n):
            acc[None] += x[i]

    return sum_tmpl


def _make_min_tmpl(T, n):
    def min_tmpl(ctx, x: T, acc: T):
        for i in range(n):
            ctx.bk.atomic_min(acc[None], x[i])

    return min_tmpl


def _make_max_tmpl(T, n):
    def max_tmpl(ctx, x: T, acc: T):
        for i in range(n):
            ctx.bk.atomic_max(acc[None], x[i])

    return max_tmpl


def _make_argmin_tmpl(T, n):
    def argmin_tmpl(ctx, x: T, acc: T):
        for i in range(n):
            packed = ctx.bitpack.pack(x[i], i)
            ctx.bk.atomic_min(acc[None], packed)

    return argmin_tmpl


def _make_argmin_unpack_tmpl(T):
    def argmin_unpack_tmpl(ctx, packed_acc: T, out: T):
        for _ in range(1):
            out[None] = ctx.bitpack.unpack_index(packed_acc[None])

    return argmin_unpack_tmpl


def build_reduce_kernels(backend: str, backend_mod, bitpack_group, n: int):
    """
    One ``Kernel`` per op (sum/min/max), each accumulating atomically into
    its own ``acc`` data argument. It is data because reduction needs
    atomic writes: Taichi/Quadrants use automatic atomic ``+=``
    reduction (sum) or `ctx.bk.atomic_min`/`atomic_max` (min/max). argmin
    takes the whole `bitpack_group` (a ``Group`` - see build_bitpack_group)
    as its part "bitpack" and accumulates the packed (value, index) pair; a
    second, single-thread ``Kernel`` unpacks that pair's index into a plain
    "out" data argument, so what make_reduce hands back
    as `argmin_param` holds a plain index on every backend.

    Returns the five ``Kernel`` recipes.

    """
    T = _tensor_annotation(backend_mod, backend)
    sum_frozen = Kernel(_make_sum_tmpl(T, n))
    min_frozen = Kernel(_make_min_tmpl(T, n))
    max_frozen = Kernel(_make_max_tmpl(T, n))
    argmin_frozen = Kernel(_make_argmin_tmpl(T, n), bitpack=bitpack_group)
    argmin_unpack_frozen = Kernel(_make_argmin_unpack_tmpl(T), bitpack=bitpack_group)
    return sum_frozen, min_frozen, max_frozen, argmin_frozen, argmin_unpack_frozen
