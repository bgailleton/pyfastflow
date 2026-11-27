"""GraphFlood, iterative (GraphFloodVanilla, cupy), on the Green River DEM:
uniform rain on the filled DEM, water out through every edge. Each frame
runs STEPS_PER_FRAME steps of h += (Qi - Qo) dt / dx^2 and draws the depth
over the hillshade; the title gives the p99 of the depth change of the last
convergence check.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np
import topotoolbox as ttb

from pyfastflow.core import Backend
from pyfastflow.graphflood import GraphFloodVanilla
from pyfastflow.visu import HillshadeProgram

DEM = "/home/bgailleton/Desktop/data/green_river_1.tif"

# Hydrology
RAIN = 50.0e-3 / 3600.0                     # m/s
MANNING = 0.033                             # s m-1/3
FRICTION_EXPONENT = 2.0 / 3.0               # q = 1/n h^(1+exp) sqrt(S)

# Solver
DT = 5.0e-3                                 # s
TOPOLOGY = "D8"                             # D4 | D8
MFD_LOCAL_MINIMA = "carve_cordonnier"       # rank_cordonnier | fill_cordonnier | carve_cordonnier | reconstruct_epsilon
CARVE_SLOPE_MIN = 1.0e-4                    # slope floor on carved paths

# Display
STEPS_PER_FRAME = 50
DEPTH_MIN = 0.01                            # m, shallower is transparent
DEPTH_MAX = 2.0                             # m

dem = ttb.read_tif(DEM)
z = np.ascontiguousarray(dem.z, dtype=np.float32)
ny, nx = z.shape
dx = float(dem.cellsize)

backend = Backend.from_name("cupy")
gf = GraphFloodVanilla(
    backend, nx=nx, ny=ny, dx=dx, topology=TOPOLOGY,
    mfd_local_minima=MFD_LOCAL_MINIMA, precipitation=RAIN,
    friction_coefficient=MANNING, friction_exponent=FRICTION_EXPONENT,
    carve_slope_min=CARVE_SLOPE_MIN, dt=DT,
)
gf.z.from_numpy(z)
gf.fill_topography()

shade = HillshadeProgram(backend, nx=nx, ny=ny, dx=dx, method="multishade")
shade.z.from_numpy(z)
shade.render()

fig, ax = plt.subplots(figsize=(10, 9))
ax.imshow(shade.image.to_numpy(), cmap="gray", vmin=0.0, vmax=1.0)
imh = ax.imshow(np.full((ny, nx), np.nan, dtype=np.float32), cmap="Blues",
                vmin=DEPTH_MIN, vmax=DEPTH_MAX)
fig.colorbar(imh, ax=ax, shrink=0.7, label="flow depth (m)")
ax.set_axis_off()
fig.show()

step = 0
while True:
    gf.run(STEPS_PER_FRAME)
    step += STEPS_PER_FRAME
    metrics = gf.convergence()
    h = gf.h.to_numpy()
    imh.set_data(np.ma.masked_less(h, DEPTH_MIN))
    ax.set_title(f"GraphFlood vanilla | step {step} | t {step * DT:.2f} s | "
                 f"dh p99 {metrics['dh_p99']:.2e} m")
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(0.01)
