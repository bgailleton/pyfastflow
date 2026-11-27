"""Run-time launch extents.

``Kernel(template, domain=Extent(name, per=..., bucket=..., limit=...),
block=...)`` declares a launch whose size is set on the host after compile
instead of fixed in the recipe: ``count`` entries of ``per`` threads each,
grid = ceil(entries * per / block). Kernels of a sequence or model that
declare the same ``name`` share one value, set by ``set_extent(name,
count)`` on the ``CompiledKernel``, ``CompiledSequence`` or ``Model``. ``count`` 0 skips the launch; a kernel whose extent was never
set raises at launch.

``bucket`` rounds the count up before it is stored, to bound the number of
distinct launch sizes (and of captured graphs, ``CompiledSequence.run``):
None keeps the exact count; "quarter_octave" rounds it up to a multiple of a
quarter of its largest power of two (at most 25 % idle entries, four sizes
per octave). ``limit``, when given, is the largest count accepted and caps
the bucketed value.

The kernel receives no count: entries past what it has to do are its own to
skip (e.g. against a count kept in device memory). CuPy only; a closure
backend raises at compile.

Author: B.G (11/2026)
"""

from dataclasses import dataclass

from .errors import ArgumentError

BUCKETS = (None, "quarter_octave")


def bucket_count(count: int, bucket: "str | None", limit: "int | None" = None) -> int:
    """``count`` rounded up by ``bucket`` (module docstring), capped at ``limit``."""
    count = int(count)
    if count <= 0:
        return 0
    if bucket == "quarter_octave":
        step = max(1, (1 << (count.bit_length() - 1)) // 4)
        count = -(-count // step) * step
    elif bucket is not None:
        raise ArgumentError(f"bucket {bucket!r} is not one of {BUCKETS}")
    return count if limit is None else min(int(limit), count)


@dataclass(frozen=True)
class Extent:
    """A named launch extent (module docstring): ``per`` threads per entry,
    ``bucket`` None | "quarter_octave", ``limit`` the largest count or None."""

    name: str
    per: int = 1
    bucket: "str | None" = None
    limit: "int | None" = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ArgumentError(f"Extent name {self.name!r} is not an identifier")
        if int(self.per) < 1:
            raise ArgumentError(f"Extent {self.name!r}: per must be >= 1")
        if self.bucket not in BUCKETS:
            raise ArgumentError(f"Extent {self.name!r}: bucket {self.bucket!r} is not one of {BUCKETS}")
        if self.limit is not None and int(self.limit) < 0:
            raise ArgumentError(f"Extent {self.name!r}: limit must be >= 0")

    def entries(self, count: int) -> int:
        """Stored entry count for ``count``: checked against ``limit``, then bucketed."""
        count = int(count)
        if count < 0:
            raise ArgumentError(f"set_extent({self.name!r}, {count}): count must be >= 0")
        if self.limit is not None and count > int(self.limit):
            raise ArgumentError(f"set_extent({self.name!r}, {count}): above the limit {self.limit}")
        return bucket_count(count, self.bucket, self.limit)
