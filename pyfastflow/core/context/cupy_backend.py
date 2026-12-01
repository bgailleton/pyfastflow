"""CuPy Parameters and CUDA-source emission helpers.

Author: B.G (11/2026)
"""

import re
from typing import Any

import cupy as cp
import numpy as np

from .contract import ContractError
from .dtypes import CTYPES, np_dtype
from .parameter import Parameter

_KERNEL_NAME_RE = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\s*\([^()]*\)\s*)?(\w+)\s*\(")
# the return type is one-or-more tokens, matched non-greedily so the LAST one
# before the parameter list is the function name - `__device__ unsigned int f(`
# names f, not int.
_DEVICE_NAME_RE = re.compile(r"__device__\s+(?:[\w:\*&]+\s+)+?(\w+)\s*\(")

_CTYPE = CTYPES


def _ctype(dtype) -> str:
    """
    CUDA scalar type name for a (numpy) dtype.

    """
    return _CTYPE[np.dtype(dtype)]


_SPECIAL_BITS = {
    "float": ("__int_as_float", "", {"inf": 0x7F800000, "-inf": -0x800000, "nan": 0x7FC00000}),
    "double": ("__longlong_as_double", "LL", {"inf": 0x7FF0000000000000, "-inf": -0x10000000000000,
                                               "nan": 0x7FF8000000000000}),
}


def _cuda_literal(value, dtype=None) -> str:
    """
    Format a resolved const value as a CUDA literal of ``dtype`` (a numpy
    dtype; None formats a float as ``float``): ``f64`` without a suffix,
    ``f32`` with ``f``, ``i64`` with ``LL``, ``u32`` with ``u``; an infinite
    or NaN float as the bit pattern through ``__int_as_float`` /
    ``__longlong_as_double``.

    """
    ctype = _CTYPE.get(np.dtype(dtype)) if dtype is not None else None
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)) and ctype not in ("float", "double"):
        suffix = {"long long": "LL", "unsigned int": "u"}.get(ctype, "")
        return f"{int(value)}{suffix}"
    if isinstance(value, (int, float, np.integer, np.floating)):
        kind = "double" if ctype == "double" else "float"
        value = float(value)
        if not np.isfinite(value):
            fn, suffix, bits = _SPECIAL_BITS[kind]
            key = "nan" if np.isnan(value) else ("inf" if value > 0 else "-inf")
            return f"{fn}({bits[key]}{suffix})"
        return repr(value) if kind == "double" else f"{value!r}f"
    return str(value)


def _extract_name(pattern: re.Pattern, template: str, kind: str) -> str:
    """
    The `__global__`/`__device__` function's own name, read out of the source
    text - that is the entry point cp.RawModule.get_function is looked up by.

    """
    match = pattern.search(template)
    if not match:
        raise ContractError(f"could not find a {kind} function name in template source")
    return match.group(1)


def _closing(text: str, open_: int, pair: str = "()") -> int:
    """
    The index of the bracket closing ``text[open_]`` (``pair`` the opening
    and closing characters), -1 when it is not closed.

    """
    depth = 0
    for k in range(open_, len(text)):
        depth += text[k] == pair[0]
        depth -= text[k] == pair[1]
        if depth == 0:
            return k
    return -1


def _kernel_signature(text: str):
    """
    ``(name, open, close)`` of the first ``__global__`` function of ``text``
    (an optional ``__launch_bounds__(...)`` before its name): its name and
    the indices of the parentheses around its parameter list; None without
    one.

    """
    m = _KERNEL_NAME_RE.search(text)
    if m is None:
        return None
    close = _closing(text, m.end() - 1)
    if close == -1:
        raise ContractError(f"__global__ {m.group(1)}: unbalanced parameter list")
    return m.group(1), m.end() - 1, close


_HELPER_TOP_LEVEL = re.compile(r"(#\s*\w+|\b(?:struct|class|union|enum|typedef|using|namespace|template)\b)")


def _helper_text_problem(text: str):
    """
    Why a cupy helper template is not one ``__device__`` function plus
    ``__constant__`` declarations (the symbols the compile renames per part
    path), or None. A second function, a type, a macro or any other
    top-level declaration would be emitted again for each path the helper
    is reached under.

    """
    names = _DEVICE_NAME_RE.findall(text)
    if len(names) != 1:
        return f"defines {len(names)} __device__ functions {names}, expected one"
    m = _DEVICE_NAME_RE.search(text)
    close = _closing(text, text.index("(", m.end(1)))
    brace = text.find("{", close)
    end = _closing(text, brace, "{}") if brace != -1 else -1
    if end == -1:
        return f"{names[0]}: no balanced function body"
    rest = text[:m.start()] + text[end + 1:]
    rest = re.sub(r"__constant__[^;]*;", "", rest)
    rest = re.sub(r"//[^\n]*|/\*.*?\*/", "", rest, flags=re.S)
    extra = _HELPER_TOP_LEVEL.search(rest)
    if extra is not None:
        return f"{names[0]}: top-level {extra.group(1)!r} besides the function and __constant__ declarations"
    if rest.strip():
        return f"{names[0]}: top-level text besides the function and __constant__ declarations: {rest.strip()[:60]!r}"
    return None


def _split_args(argstr: str) -> list[str]:
    """
    Split a call-argument string on top-level commas (respecting nesting).

    """
    parts, depth, cur = [], 0, ""
    for ch in argstr:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def _insert_locals(body: str, local_ptrs: dict[int, dict], local_index: dict[int, int]) -> str:
    """
    Prepend one `__restrict__` local per pointer `body` itself references,
    read from the function's `pf_params` argument, right after the
    function's opening brace.

    Declared `const` unless this body writes that parameter anywhere - kept
    per function rather than read off the struct member (which is `const`
    only when *no* function in the whole unit writes it), so a function that
    only reads a parameter another function in the same unit writes still
    gets the non-aliasing benefit of a const-qualified local.

    Ordered by local index ascending (first-encounter order for this compile,
    see ``core.model.compile``'s ``_Unit.pointer``) rather than by uid, so this declaration
    block's text does not depend on the process-global uid values a run
    happened to assign upstream.

    """
    if not local_ptrs:
        return body
    # A CUDA source template may place reusable ``__device__`` helpers before
    # its entry kernel.  Parameters referenced by the entry kernel must be
    # declared in that kernel's scope, not in the first helper body.
    kernel = _kernel_signature(body)
    idx = body.find("{", kernel[2]) if kernel is not None else body.find("{")
    if idx == -1:
        raise ContractError("could not find a function body to insert parameter locals into")
    decls = "".join(
        f"    {'' if e['write'] else 'const '}{e['ctype']}* __restrict__ {_argname_for(local_index[uid])} = pf_params.{_argname_for(local_index[uid])};\n"
        for uid, e in sorted(local_ptrs.items(), key=lambda kv: local_index[kv[0]])
    )
    return f"{body[: idx + 1]}\n{decls}{body[idx + 1 :]}"


def _argname_for(local_idx: int) -> str:
    """
    The struct member / local name for a pointer already assigned local index
    `local_idx` in this compile.

    """
    return f"p_{local_idx}"


PARAMS_TYPE = "pf_params_t"
PARAMS_NAME = "pf_params"
PARAMS_ARG = f"const __grid_constant__ {PARAMS_TYPE} {PARAMS_NAME}"
"""The kernel parameter carrying the unit's parameter pointers."""
PARAMS_REF = f"const {PARAMS_TYPE}& {PARAMS_NAME}"
"""The first parameter of every ``pf_<path>`` device function."""


def _sorted_entries(registry: dict[int, dict], local_index: dict[int, int]) -> list:
    """``(member name, entry)`` of the registry by local index, ascending."""
    return [(_argname_for(local_index[uid]), e) for uid, e in sorted(registry.items(), key=lambda kv: local_index[kv[0]])]


def _param_block_source(registry: dict[int, dict], local_index: dict[int, int]) -> str:
    """
    The `pf_params_t` struct of one compilation unit: one pointer member
    `p_<k>` per scalar/field Parameter the unit reaches, or the single member
    `pf_unused` when it reaches none. The entry kernel takes it by value as
    its last parameter (`PARAMS_ARG`) and passes it by reference to every
    `pf_<path>` device function (`PARAMS_REF`), so a compiled module holds no
    pointer and one module serves every kernel compiled from the same text.

    Member order is by local index, ascending - first-encounter order during
    this compile's traversal (``core.model.compile``'s ``_Unit.pointer``),
    not by uid, so the struct's text (and the whole generated source) does
    not depend on the process-global uid values. `_param_record` packs the
    pointers in the same order.

    """
    entries = _sorted_entries(registry, local_index)
    members = "".join(
        f"    {'' if e['write'] else 'const '}{e['ctype']}* {name};\n" for name, e in entries
    ) or "    unsigned long long pf_unused;\n"
    return f"struct {PARAMS_TYPE} {{\n{members}}};\n"


def _param_record(registry: dict[int, dict], local_index: dict[int, int]) -> np.void:
    """
    The `pf_params_t` value of one compiled kernel: the device address of
    every registered Parameter's storage, in the member order of
    `_param_block_source`, as a numpy record passed as the kernel's last
    argument.

    """
    entries = _sorted_entries(registry, local_index)
    if not entries:
        return np.zeros((), dtype=[("pf_unused", np.uint64)])[()]
    dtype = [(name, np.uint64) for name, _ in entries]
    return np.array(tuple(e["array"].data.ptr for _, e in entries), dtype=dtype)[()]


class CupyParameter(Parameter):
    """
    Parameter backed by a const python value or a pooled CupyDataHandle.

    Its backend dtype is the numpy dtype of its tag. There is no
    device_view(): a parameter reaches device code when the span parser
    substitutes it into the source.

    """

    _BACKEND_NAME = "cupy"
    _SCALAR_INDEX = Ellipsis

    @classmethod
    def _backend_dtype(cls, tag: str):
        return np_dtype(tag)
