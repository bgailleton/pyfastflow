"""Bed-stress morphodynamics on the FullSWOF shallow-water solver.

Modules: ``_laws`` (shared device text), ``_kernels`` (sediment kernels and
step routine), ``program`` (FuswMorphoProgram).

Author: B.G (11/2026)
"""

from .program import FuswMorphoProgram, build_fusw_morpho_program

__all__ = ["FuswMorphoProgram", "build_fusw_morpho_program"]
