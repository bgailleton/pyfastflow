"""GraphFloodRelax: GraphFlood by analytical depth relaxation (CuPy only).

Shared config, inputs and initial surfaces: see ``_base``.

``run(n)``: n passes of MFD topology on z+h (local minima handled by
``mfd_local_minima``), rain accumulation into Qi, then h relaxed by
``relaxation`` towards the depth that carries Qi:

- ``analytical_solver="local"``: the Manning depth of Qi at the frozen
  steepest slope;
- ``analytical_solver="bottom_up"``: receivers first along each cell's
  controlling (steepest) receiver, each depth solved against its receiver's
  solved head.

``warmup(n=5)``: n passes of the local solve relaxed by
``warmup_relaxation`` (0.6) with target and depth capped at ``depth_cap``
(0.5 m), to fill the hillslopes without walls of water in the rivers.

Convergence checks (``convergence()``, ``run_until_converged``): see
``_convergence``.

Typical use::

    gf = GraphFloodRelax(be, nx=nx, ny=ny, dx=dx, precipitation=rain)
    gf.z.from_numpy(z)
    gf.fill_topography()
    gf.warmup()
    gf.run(100)

On a D4 quadtree, ``GraphFloodRelax(be, tree=tree, topology="D4", **tree.dims)``
runs the same passes; ``reconstruct_epsilon`` and ``fill_topography`` need the
raster and are unavailable there. ``declare_relax`` / ``RelaxHost`` give
the declarations and the host methods to models that own their grid
(``pyfastflow.graphflood.quadtree``).

Author: B.G (11/2026)
"""

from pyfastflow.core.model import Model

from ._base import FLAT, SHAPE, TOPOLOGY, GraphFloodHost, declare_graphflood, declare_warmup
from ._convergence import attach_convergence, declare_convergence
from ._relax import (
    BOTTOM_UP_NAMES, LOCAL_NAMES, _bottom_up_analytical_update_factory, _local_analytical_update_factory,
)


def declare_relax(d, **options):
    """The GraphFloodRelax declarations; ``options`` go to ``declare_graphflood``."""
    declare_graphflood(d, **options)
    declare_warmup(d)
    declare_convergence(d)
    d.config("analytical_solver", choices=("local", "bottom_up"), default="bottom_up")
    d.param("relaxation", "auto", "f32", value=0.1, shape=SHAPE)
    d.data("hydraulic_cut", "u8", (FLAT,), role="internal")
    d.sequence("update_depth_local", _local_analytical_update_factory, alias=LOCAL_NAMES)
    d.sequence("update_depth_bottom_up", _bottom_up_analytical_update_factory, alias=BOTTOM_UP_NAMES)
    d.dispatch("update_depth", "analytical_solver", {
        "local": "update_depth_local", "bottom_up": "update_depth_bottom_up"})
    d.pipeline("run", TOPOLOGY + ("update_depth",))


class RelaxHost(GraphFloodHost):
    """Host methods of the GraphFloodRelax models."""

    def warmup(self, n=5):
        """Capped analytical hillslope warm-up (see module doc)."""
        self._warmup_pass(n)


attach_convergence(RelaxHost)


class GraphFloodRelax(RelaxHost, Model):
    """GraphFlood by analytical depth relaxation (module docstring).

    Author: B.G (11/2026)
    """

    @classmethod
    def declare(cls, d):
        declare_relax(d, supports_tree=True)


def build_graphflood_relax() -> type:
    """The GraphFloodRelax class."""
    return GraphFloodRelax


__all__ = ["GraphFloodRelax", "RelaxHost", "build_graphflood_relax", "declare_relax"]
