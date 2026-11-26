"""Rapid mass movements over a fixed bed (MinVoellmy, Hergarten 2024).

Modules: ``_helpers`` (device helpers), ``_kernels`` (kernels and step
routines), ``program`` (MinVoellmyProgram).

Author: B.G (11/2026)
"""

from .program import MinVoellmyProgram, build_minvoellmy_program

__all__ = ["MinVoellmyProgram", "build_minvoellmy_program"]
