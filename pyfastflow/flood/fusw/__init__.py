"""FullSWOF 2D shallow-water solver as a CuPy model.

Modules: ``program`` (FuswProgram, its declarations and host methods);
``_kernels`` (the step sequence and its description) over the kernels of
``_flux`` (face fluxes), ``_stage`` (stage update, local time step),
``_lines`` (inflow lines, ``Rc`` / ``Rp`` units), ``_control`` (redo test,
budget, time, recording, boundary codes) and ``_tiles`` (TileSchedule and
the tile kernels); building blocks ``_common`` (precision, boundary codes,
device layouts, shared text), ``_edges`` (edge letters), ``_boundary``
(ghost states, inflow faces), ``_reconstruction`` (face states),
``_limiters``, ``_riemann``, ``_terms`` (stage term slots), ``_friction``,
``_infiltration``, ``_turbulence``, ``_secondary``; diagnostics
``_shear`` and ``_diagnostics``.

Author: B.G (10/2026)
"""

from ._common import BOUNDARY_CODES
from ._tiles import TileSchedule
from .program import FuswProgram

__all__ = ["BOUNDARY_CODES", "FuswProgram", "TileSchedule"]
