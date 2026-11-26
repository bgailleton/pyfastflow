"""Flood solvers on a D4 quadtree refined from their own solution (CuPy only).

Modules: ``fusw`` (:class:`QuadtreeFusw`), ``inertial`` (:class:`QuadtreeInertial`),
``_shared`` (:class:`SteadyState`), ``_blocks`` (:class:`BlockSchedule`, active
leaf blocks of a QuadtreeFusw for the steady state).

Author: B.G (11/2026)
"""

from .fusw import QuadtreeFusw
from ._blocks import BlockSchedule
from ._shared import SteadyState
from .inertial import QuadtreeInertial

__all__ = ["BlockSchedule", "QuadtreeFusw", "QuadtreeInertial", "SteadyState"]
