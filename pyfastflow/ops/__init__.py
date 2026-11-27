"""General-purpose GPU operations.

This module provides composable device helpers (bit packing, math, slopes),
plain elementwise kernels, and host-driven scan and reduction utilities.
"""

import numpy as np

from pyfastflow.core.context.errors import ArgumentError

from ..core import Backend, require_backend
from ..core.model import Group
from ..core.model.compile import Namespace
from ..core.model.sequence import compile_sequence


def _blocks_for(be: Backend):
    """Return the implementation module for one backend family."""
    if be.family == "closure":
        from . import _closure_blocks as blocks
    elif be.family == "cupy":
        from . import _cupy_blocks as blocks
    else:
        raise ArgumentError(f"ops: unsupported backend family {be.family!r}")
    return blocks


def make_bitpack_group(be: Backend) -> Group:
    """Return helpers for packing a float and index into one sortable integer."""
    return _blocks_for(require_backend(be)).build_bitpack_group()


def make_math_group(be: Backend) -> Group:
    """Return device helpers for ``atan`` and ``nextafter``."""
    return _blocks_for(require_backend(be)).build_math_group()


def make_elementwise(be: Backend, *, n: "int | None" = None) -> dict:
    """Return unbound kernels for common flat-array operations.

CuPy needs ``n`` to define the fixed launch domain.
"""
    be = require_backend(be)
    blocks = _blocks_for(be)
    if be.family == "cupy":
        if n is None:
            raise ArgumentError("make_elementwise: cupy requires n (the buffer length)")
        return blocks.build_elementwise(n)
    return blocks.build_elementwise(be.name, be.module)


def make_slope_group(be: Backend, grid: Group) -> Group:
    """Return slope helpers using a supplied grid structure."""
    return _blocks_for(require_backend(be)).build_slope_group(grid)


def make_block_reduce_group(be: Backend, *, block_size: int = 128) -> Group:
    """Return CuPy block-reduction helpers.

This helper is unavailable on Taichi and Quadrants.
"""
    be = require_backend(be)
    if be.family != "cupy":
        raise ArgumentError(f"make_block_reduce_group: only supported on cupy, got {be.name!r}")
    from . import _cupy_blocks as blocks

    return blocks.build_block_reduce_group(block_size=block_size)


# ---------------------------------------------------------------------------
# scan
# ---------------------------------------------------------------------------


class Scan:
    """
    Inclusive prefix-sum and flag-based stream compaction over a fixed-size
    i32 buffer, as a plain python object rather than a Routine/Sequence -
    built once by make_scan for one backend/size, reused for every call.

    `.inclusive(input_handle, output_handle)` fills `output_handle` with the
    inclusive prefix sum of `input_handle`. `.compact(flags_handle,
    ids_handle)` scatters the indices where `flags_handle` is nonzero into
    `ids_handle[0:count]` and returns `count` as a python int.

    `count_param` is a device-side 0-d scalar Parameter holding the count
    from the most recent `.compact()` call, readable by another kernel via
    `.get(0)` with no host sync; `.count()` is the syncing host equivalent.

    """

    def __init__(self, inclusive_fn, compact_fn, count_param, close_fn=None):
        self._inclusive_fn = inclusive_fn
        self._compact_fn = compact_fn
        self.count_param = count_param
        self._close_fn = close_fn

    def inclusive(self, input_handle, output_handle) -> None:
        """Fill `output_handle` with the inclusive prefix sum of `input_handle`."""
        self._inclusive_fn(input_handle, output_handle)

    def compact(self, flags_handle, ids_handle) -> int:
        """Scatter indices where `flags_handle` is nonzero into `ids_handle[0:count]`; returns count."""
        return self._compact_fn(flags_handle, ids_handle)

    def count(self) -> int:
        """Host-syncing read of the most recent `.compact()` count."""
        return int(self.count_param.read())

    def close(self) -> None:
        """Close the compiled kernels and release the scratch this scan owns."""
        if self._close_fn is not None:
            close, self._close_fn = self._close_fn, None
            close()


def make_scan(be: Backend, pool, n: int) -> Scan:
    """
    Build one Scan over i32 buffers of length `n`.

    Taichi/Quadrants: `.inclusive` runs an internal Blelloch ``Sequence``
    over a `next_pow2(n)` work buffer, allocated once here - see
    _closure_blocks.build_scan_routine. cupy: `.inclusive` is `cp.cumsum`;
    `.compact`'s count-read/scatter are a 2-step ``Sequence`` - see this
    module's own docstring and _cupy_blocks.build_count_and_scatter_routine.

    Parameters
    ----------
    backend : str
        "taichi", "quadrants" or "cupy".
    pool : Pool
        Device-buffer pool backing scratch storage.
    n : int
        Buffer length.

    Returns
    -------
    Scan

    """
    be = require_backend(be)
    ParamCls, dtypes = be.ParameterCls, be.dtypes
    blocks = _blocks_for(be)

    if be.family == "cupy":
        import cupy as cp

        scan_out_h = pool.get_data(np.int32, (n,))
        count_p = ParamCls("SCAN_COUNT", dtype="i32", mode="scalar", value=0, pool=pool)

        # flags and ids are placeholders, swapped every .compact() call.
        compiled_routine = compile_sequence(blocks.build_count_and_scatter_routine(n), be, Namespace(
            {"scan_out": scan_out_h, "COUNT": count_p, "flags": scan_out_h, "ids": scan_out_h}))

        def inclusive_fn(input_handle, output_handle):
            cp.cumsum(input_handle.array, out=output_handle.array)

        def compact_fn(flags_handle, ids_handle):
            cp.cumsum(flags_handle.array, out=scan_out_h.array)
            compiled_routine.swap("flags", flags_handle)
            compiled_routine.swap("ids", ids_handle)
            compiled_routine()
            return int(count_p.read())

        def close_fn():
            compiled_routine.close()
            count_p.destroy()
            pool.release_data(scan_out_h)

        return Scan(inclusive_fn, compact_fn, count_p, close_fn)

    # Taichi / Quadrants
    backend_mod = be.module
    work_size = blocks.next_pow2(n)
    work_h = pool.get_data(dtypes["i32"], (work_size,))
    scan_out_scratch = pool.get_data(dtypes["i32"], (n,))
    count_p = ParamCls("SCAN_COUNT", dtype="i32", mode="scalar", value=0, pool=pool)

    # src, inp, out, flags and ids are placeholders, swapped every call.
    compiled_routine = compile_sequence(blocks.build_scan_routine(be.name, backend_mod, n, work_size), be,
                                        Namespace({"work": work_h, "src": work_h, "inp": work_h, "out": work_h}))
    read_count, scatter = blocks.build_count_and_scatter_kernels(be.name, backend_mod, n)
    read_count_compiled = compile_sequence(read_count, be, Namespace({"scan_out": scan_out_scratch, "COUNT": count_p}))
    scatter_compiled = compile_sequence(scatter, be, Namespace(
        {"flags": scan_out_scratch, "scan_out": scan_out_scratch, "ids": scan_out_scratch}))

    def inclusive_fn(input_handle, output_handle):
        compiled_routine.swap("src", input_handle)
        compiled_routine.swap("inp", input_handle)
        compiled_routine.swap("out", output_handle)
        compiled_routine()

    def compact_fn(flags_handle, ids_handle):
        compiled_routine.swap("src", flags_handle)
        compiled_routine.swap("inp", flags_handle)
        compiled_routine.swap("out", scan_out_scratch)
        compiled_routine()
        read_count_compiled()
        count = int(count_p.read())
        if count <= 0:
            return 0
        scatter_compiled.swap("flags", flags_handle)
        scatter_compiled.swap("ids", ids_handle)
        scatter_compiled()
        return count

    def close_fn():
        for compiled in (compiled_routine, read_count_compiled, scatter_compiled):
            compiled.close()
        count_p.destroy()
        pool.release_data(work_h)
        pool.release_data(scan_out_scratch)

    return Scan(inclusive_fn, compact_fn, count_p, close_fn)


# ---------------------------------------------------------------------------
# reduce
# ---------------------------------------------------------------------------


class Reduce:
    """
    sum/min/max/argmin over a fixed-size f32 buffer, each backed by its own
    device-side 0-d scalar DataHandle plus a syncing host getter - built once
    by make_reduce for one backend/size, reused for every call.

    The four handles this hands back (`sum_data`, ...) are bare pooled
    storage, not Parameters: the accumulator is a data argument of the
    underlying kernel. A Parameter wrapping storage that no kernel reads as a
    parameter has nothing to add over the DataHandle itself - see
    `sum_value`/etc. for the host read, or pass a handle as another kernel's
    data to chain results device-side with no host sync.

    Every handle holds the same thing on every backend - `argmin_data` a bare
    i64 index, not the packed (value, index) pair the Taichi/Quadrants
    reduction accumulates into on its way there.

    """

    def __init__(self, sum_h, min_h, max_h, argmin_h, run, host):
        self.sum_data = sum_h
        self.min_data = min_h
        self.max_data = max_h
        self.argmin_data = argmin_h
        self._run = run
        self._host = host

    def sum(self, handle) -> None:
        """Accumulate `handle`'s sum into `self.sum_data` (device-side, no host sync)."""
        self._run["sum"](handle)

    def min(self, handle) -> None:
        """Accumulate `handle`'s min into `self.min_data` (device-side, no host sync)."""
        self._run["min"](handle)

    def max(self, handle) -> None:
        """Accumulate `handle`'s max into `self.max_data` (device-side, no host sync)."""
        self._run["max"](handle)

    def argmin(self, handle) -> None:
        """Accumulate `handle`'s argmin into `self.argmin_data` (device-side, no host sync)."""
        self._run["argmin"](handle)

    def sum_value(self) -> float:
        """Host-syncing read of `self.sum_data`."""
        return self._host["sum"]()

    def min_value(self) -> float:
        """Host-syncing read of `self.min_data`."""
        return self._host["min"]()

    def max_value(self) -> float:
        """Host-syncing read of `self.max_data`."""
        return self._host["max"]()

    def argmin_value(self) -> int:
        """Host-syncing read of `self.argmin_data`."""
        return self._host["argmin"]()


def make_reduce(be: Backend, pool, n: int) -> Reduce:
    """
    Build one Reduce over f32 buffers of length `n`.

    cupy: each op is `cp.sum`/`cp.min`/`cp.max`/`cp.argmin`, written into its
    device DataHandle via an async device-to-device copy. Taichi/Quadrants:
    one atomic-accumulate ``Kernel`` per op (sum via Taichi/Quadrants'
    automatic atomic `+=`, min/max via `ctx.bk.atomic_min`/`atomic_max`,
    argmin via atomic_min over ops.make_bitpack_group's packed (value, index)
    i64), each preceded by writing the identity element into that op's
    DataHandle from the host. See this module's own docstring for why the
    running total is a data argument, not a parameter - and so pooled
    storage handed back bare, not wrapped in a Parameter.

    Parameters
    ----------
    backend : str
        "taichi", "quadrants" or "cupy".
    pool : Pool
        Device-buffer pool backing the accumulator storage.
    n : int
        Buffer length.

    Returns
    -------
    Reduce

    """
    be = require_backend(be)
    dtypes = be.dtypes

    if be.family == "cupy":
        import cupy as cp

        sum_h = pool.get_data(dtypes["f32"], ())
        min_h = pool.get_data(dtypes["f32"], ())
        max_h = pool.get_data(dtypes["f32"], ())
        argmin_h = pool.get_data(np.int64, ())

        def run_sum(handle):
            sum_h.array[...] = cp.sum(handle.array)

        def run_min(handle):
            min_h.array[...] = cp.min(handle.array)

        def run_max(handle):
            max_h.array[...] = cp.max(handle.array)

        def run_argmin(handle):
            argmin_h.array[...] = cp.argmin(handle.array).astype(cp.int64)

        run = {"sum": run_sum, "min": run_min, "max": run_max, "argmin": run_argmin}
        host = {
            "sum": lambda: float(sum_h.array.get()),
            "min": lambda: float(min_h.array.get()),
            "max": lambda: float(max_h.array.get()),
            "argmin": lambda: int(argmin_h.array.get()),
        }
        return Reduce(sum_h, min_h, max_h, argmin_h, run, host)

    # Taichi / Quadrants
    backend_mod = be.module
    blocks = _blocks_for(be)

    sum_h = pool.get_data(dtypes["f32"], ())
    min_h = pool.get_data(dtypes["f32"], ())
    max_h = pool.get_data(dtypes["f32"], ())
    argmin_h = pool.get_data(backend_mod.i64, ())
    # internal: the atomic_min accumulator, holding a packed (value, index)
    # pair that argmin_unpack resolves into argmin_h's bare index.
    argmin_packed_h = pool.get_data(backend_mod.i64, ())

    bitpack_group = blocks.build_bitpack_group()
    sum_frozen, min_frozen, max_frozen, argmin_frozen, argmin_unpack_frozen = blocks.build_reduce_kernels(
        be.name, backend_mod, bitpack_group, n
    )

    # x is a placeholder, swapped every call.
    sum_compiled = compile_sequence(sum_frozen, be, Namespace({"acc": sum_h, "x": sum_h}))
    min_compiled = compile_sequence(min_frozen, be, Namespace({"acc": min_h, "x": min_h}))
    max_compiled = compile_sequence(max_frozen, be, Namespace({"acc": max_h, "x": max_h}))
    argmin_compiled = compile_sequence(argmin_frozen, be, Namespace({"acc": argmin_packed_h, "x": argmin_packed_h}))
    argmin_unpack_compiled = compile_sequence(argmin_unpack_frozen, be,
                                              Namespace({"packed_acc": argmin_packed_h, "out": argmin_h}))

    _argmin_identity = _closure_pack_identity()

    def run_sum(handle):
        sum_h.from_numpy(np.array(0.0, dtype=np.float32))
        sum_compiled.swap("x", handle)
        sum_compiled()

    def run_min(handle):
        min_h.from_numpy(np.array(float("inf"), dtype=np.float32))
        min_compiled.swap("x", handle)
        min_compiled()

    def run_max(handle):
        max_h.from_numpy(np.array(float("-inf"), dtype=np.float32))
        max_compiled.swap("x", handle)
        max_compiled()

    def run_argmin(handle):
        argmin_packed_h.from_numpy(np.array(_argmin_identity, dtype=np.int64))
        argmin_compiled.swap("x", handle)
        argmin_compiled()
        argmin_unpack_compiled()

    run = {"sum": run_sum, "min": run_min, "max": run_max, "argmin": run_argmin}
    host = {
        "sum": lambda: float(sum_h.to_numpy()),
        "min": lambda: float(min_h.to_numpy()),
        "max": lambda: float(max_h.to_numpy()),
        "argmin": lambda: int(argmin_h.to_numpy()),
    }
    return Reduce(sum_h, min_h, max_h, argmin_h, run, host)


def _closure_pack_identity() -> int:
    """
    pack(+inf, 0), computed host-side with the same bit arithmetic as
    _closure_blocks._pack_tmpl - the identity element atomic_min starts
    argmin's accumulator field at, so any real (value, index) pair wins.

    """
    f = np.float32(float("inf"))
    u = int(f.view(np.uint32))
    # +inf has a clear sign bit, so flip_float_bits' positive branch applies:
    # invert every bit.
    f_enc = np.uint32(~np.uint32(u))
    i_enc = np.uint32(0)
    packed = (np.int64(f_enc) << np.int64(32)) | np.int64(i_enc)
    flipped_upper = (~packed) & (np.int64(0xFFFFFFFF) << np.int64(32))
    unchanged_lower = packed & np.int64(0xFFFFFFFF)
    return int(flipped_upper | unchanged_lower)
