"""
PyFastFlow package root.

GPU geomorphology / hydraulics on a flat 1D-indexed grid, backend-agnostic
across Taichi, Quadrants and cupy.

Layout:
  core         the machinery only - `core.model` (recipes, sequences,
               compile and models), `core.context` (backends, Parameters)
               and `core.pool` (device-buffer pooling). Nothing
               domain-specific.
  grid, noise, flow, graphflood, ops, visu, ...
               the feature layer built on `core`: `make_*` factories
               returning recipes (pure structure) plus, separately,
               caller-owned Parameters, and the models built on them.
  experimental in-progress models.

Author: B.G (11/2026)
"""

__version__ = "0.2.0"
__author__ = "B.G."

# Lazy submodule loading to avoid heavy backend side effects at import time.
_LAZY_SUBMODULES = [
    "core",
    "experimental",
    "grid",
    "quadtree",
    "saleve",
    "voronoi",
    "noise",
    "flow",
    "flood",
    "graphflood",
    "ops",
    "visu",
]

__all__ = list(_LAZY_SUBMODULES)


def __getattr__(name):
    if name in _LAZY_SUBMODULES:
        import importlib

        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
