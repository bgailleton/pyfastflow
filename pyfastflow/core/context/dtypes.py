"""The dtype tags of the framework and their numpy and CUDA forms.

A dtype is named everywhere by its short tag: ``i32``, ``i64``, ``f32``,
``f64``, ``u8``, ``u32``. ``NP_TYPES`` maps a tag to its numpy scalar type,
``np_dtype(tag)`` to its ``numpy.dtype``, ``tag_of(dtype)`` a numpy-compatible
dtype back to its tag, ``CTYPES`` a numpy dtype to its CUDA type name. Each
backend's own dtype of a tag is ``Backend.dtypes[tag]``.

Author: B.G (12/2026)
"""

import numpy as np

from .errors import ArgumentError

TAGS = ("i32", "i64", "f32", "f64", "u8", "u32")
"""Every dtype tag."""

NP_TYPES = {
    "i32": np.int32, "i64": np.int64,
    "f32": np.float32, "f64": np.float64,
    "u8": np.uint8, "u32": np.uint32,
}
"""Tag -> numpy scalar type."""

CTYPES = {
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
    np.dtype(np.int32): "int",
    np.dtype(np.int64): "long long",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.uint32): "unsigned int",
}
"""numpy dtype -> CUDA scalar type name."""

_TAG_OF = {np.dtype(t): tag for tag, t in NP_TYPES.items()}


def np_dtype(tag: str) -> np.dtype:
    """The ``numpy.dtype`` of ``tag``."""
    try:
        return np.dtype(NP_TYPES[tag])
    except (KeyError, TypeError) as exc:
        raise ArgumentError(f"unknown dtype tag {tag!r}, expected one of {TAGS}") from exc


def tag_of(dtype) -> str:
    """The tag of a numpy-compatible dtype."""
    try:
        return _TAG_OF[np.dtype(dtype)]
    except (KeyError, TypeError) as exc:
        raise ArgumentError(f"unsupported dtype {dtype!r}, expected one of {TAGS}") from exc
