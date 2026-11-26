"""Flood solvers on a Voronoi grid regridded from their own solution (CuPy only).

Modules: ``fusw`` (:class:`VoronoiFusw`), ``inertial`` (:class:`VoronoiInertial`).

Author: B.G (11/2026)
"""

from .fusw import VoronoiFusw
from .inertial import VoronoiInertial

__all__ = ["VoronoiFusw", "VoronoiInertial"]
