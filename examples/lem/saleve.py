"""Salève analytical stream-power terrain (SaleveProgram, cupy) from a
white-noise surface: the steady state, or the surface at a finite TIME,
solved on the receiver network and refined ITERATIONS times, either on the
fine grid alone or coarse to fine over LEVELS grids. Optional thermal
(talus) erosion, Hack-law hillslope erosion and cliff optimisation. One
figure: elevation over the hillshade.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np

from pyfastflow.core import Backend
from pyfastflow.saleve import SaleveProgram
from pyfastflow.visu import HillshadeProgram

# Grid
NX = 1024
NY = 1024
DX = 50.0                                   # m
TOPOLOGY = "D8"                             # D4 | D8
BOUNDARY = "normal"                         # normal | periodic_EW | periodic_NS: base level on the non-periodic edges
LOCAL_MINIMA = "cordonnier_carve"           # cordonnier_carve | cordonnier_jump | reconstruct_epsilon

# Initial surface: white noise
NOISE_AMPLITUDE = 0.01                      # m
NOISE_SEED = 0

# Stream power
UPLIFT = 1.0e-3                             # m/yr
ERODIBILITY = 1.0e-4
M = 0.4
RECEIVER_MODE = "steepest"                  # steepest | stochastic
SLOPE_CORRECTION = "none"                   # none | gradient

# Solution
TIME = None                                 # yr, None: steady state
MULTIGRID = True                            # coarse to fine over LEVELS grids, else the fine grid only
LEVELS = 4
ITERATIONS = 24                             # network rebuilds (per level with MULTIGRID)
RELAXATION = 0.25                           # multigrid blend of the new surface

# Optional processes (0 / False: off)
THERMAL_EROSION = 0.0                       # talus coefficient
CRITICAL_SLOPE = 0.57
HILLSLOPE_EROSION = 0.0                     # Hack-law ridge term
HACK_CONSTANT = 1.5
HACK_EXPONENT = 0.6
CLIFF_OPTIMIZATION = False

# Display
HILLSHADE_ALPHA = 0.45


backend = Backend.from_name("cupy")

z0 = NOISE_AMPLITUDE * np.random.default_rng(NOISE_SEED).random((NY, NX), dtype=np.float32)
if BOUNDARY != "periodic_NS":
    z0[[0, -1], :] = 0.0
if BOUNDARY != "periodic_EW":
    z0[:, [0, -1]] = 0.0

saleve = SaleveProgram(
    backend, nx=NX, ny=NY, dx=DX, m=M, uplift=UPLIFT, erodibility=ERODIBILITY,
    local_minima=LOCAL_MINIMA, topology=TOPOLOGY, boundary=BOUNDARY,
    receiver_mode=RECEIVER_MODE, slope_correction=SLOPE_CORRECTION,
    thermal_erosion=THERMAL_EROSION, critical_slope=CRITICAL_SLOPE,
    hillslope_erosion=HILLSLOPE_EROSION, hack_constant=HACK_CONSTANT,
    hack_exponent=HACK_EXPONENT, cliff_optimization=CLIFF_OPTIMIZATION,
)
saleve.z.from_numpy(z0)
saleve.initialize()
if MULTIGRID and TIME is None:
    saleve.run_multigrid_steady(levels=LEVELS, iterations=ITERATIONS, relaxation=RELAXATION)
elif MULTIGRID:
    saleve.run_multigrid_finite_time(TIME, levels=LEVELS, iterations=ITERATIONS,
                                     relaxation=RELAXATION)
elif TIME is None:
    saleve.run_steady_state(ITERATIONS)
else:
    saleve.run_finite_time(TIME, ITERATIONS)
z = saleve.z.to_numpy()
saleve.close()

shade = HillshadeProgram(backend, nx=NX, ny=NY, dx=DX, method="hillshade")
shade.z.from_numpy(z)
shade.render()
hillshade = shade.image.to_numpy()
shade.close()

fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(z, cmap="terrain")
ax.imshow(hillshade, cmap="gray", vmin=0.0, vmax=1.0, alpha=HILLSHADE_ALPHA)
fig.colorbar(im, ax=ax, shrink=0.7, label="elevation (m)")
ax.set_title("Salève " + ("steady state" if TIME is None else f"t = {TIME:g} yr")
             + (f", multigrid {LEVELS} levels" if MULTIGRID else ""))
ax.set_axis_off()
plt.show()
