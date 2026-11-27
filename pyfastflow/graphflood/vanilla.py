"""GraphFloodVanilla: the iterative GraphFlood (CuPy only).

Shared config, inputs and initial surfaces: see ``_base``.

``run(n)``: n steps of MFD topology on z+h (local minima handled by
``mfd_local_minima``), rain accumulation into Qi, then
h += (Qi - Qo) dt / dx^2 with Qo the friction outflow at the frozen steepest
slope.

``run_transient(n)``: n local transient steps on the raw hydraulic surface
(no depression conditioning): MFD weights from the live drops, Manning Qo
limited to what the cell holds over dt plus its rain, Qi from the donors'
Qo, h += (Qi - Qo) dt / dx^2.

``dt`` (s, const or scalar) is the time step of both.

Convergence checks (``convergence()``, ``run_until_converged``): see
``_convergence``.

Typical use::

    gf = GraphFloodVanilla(be, nx=nx, ny=ny, dx=dx, precipitation=rain)
    gf.z.from_numpy(z)
    gf.fill_topography()
    gf.dt.set(1.0)
    gf.run(1000)

Author: B.G (11/2026)
"""

from pyfastflow.core.model import Model

from ._base import TOPOLOGY, GraphFloodHost, declare_graphflood
from ._convergence import attach_convergence, declare_convergence
from ._vanilla import UPDATE_NAMES, _transient_factory, _update_factory


class GraphFloodVanilla(GraphFloodHost, Model):
    """The iterative GraphFlood (module docstring).

    Author: B.G (11/2026)
    """

    @classmethod
    def declare(cls, d):
        declare_graphflood(d)
        declare_convergence(d)
        d.param("dt", "auto", "f32", value=1.0e-3)
        d.sequence("update_depth", _update_factory, alias=UPDATE_NAMES)
        d.sequence("transport_transient", _transient_factory, alias=UPDATE_NAMES)
        d.pipeline("run", TOPOLOGY + ("update_depth",))
        d.pipeline("run_transient", ("make_surface", "transport_transient"))


attach_convergence(GraphFloodVanilla)


def build_graphflood_vanilla() -> type:
    """The GraphFloodVanilla class."""
    return GraphFloodVanilla


__all__ = ["GraphFloodVanilla", "build_graphflood_vanilla"]
