"""FullSWOF-type shallow water (FuswProgram, cupy) on the Green River DEM:
uniform rain on the raw DEM from dry, every edge open. Each frame runs
STEPS_PER_FRAME steps and draws the depth over the hillshade.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np
import topotoolbox as ttb

from pyfastflow.core import Backend
from pyfastflow.flood import FuswProgram
from pyfastflow.visu import HillshadeProgram

DEM = "/home/bgailleton/Desktop/data/green_river_1.tif"

# Forcing
RAIN = 50.0e-3 / 3600.0                     # m/s

# Hydraulics
MANNING = 0.033                             # s m-1/3
EDGES = "OOOO"                              # N E S W: W wall, O open, P periodic (see fusw._edges)
OUTLET_TYPE = "neumann"                     # law of the O edges: neumann | critical | normal_depth | sink
ORDER = 2                                   # 1: first order, 2: MUSCL + Heun
FLUX = "hll"                                # rusanov | hll | hll2 | hllc | hllc2
LIMITER = "minmod"                          # minmod | vanalbada | vanleer
PRECISION = "f32"                           # f32 | f64
CFL = 0.5

# Display
STEPS_PER_FRAME = 500
DEPTH_MIN = 0.01                            # m, shallower is transparent
DEPTH_MAX = 1.0                             # m

dem = ttb.read_tif(DEM)
z = np.ascontiguousarray(dem.z, dtype=np.float32)
ny, nx = z.shape
dx = float(dem.cellsize)

backend = Backend.from_name("cupy")
flood = FuswProgram(
    backend, nx=nx, ny=ny, dx=dx, edges=EDGES, outlet_type=OUTLET_TYPE,
    order=ORDER, flux=FLUX, limiter=LIMITER, precision=PRECISION,
    friction="manning", friction_coefficient=MANNING, rain=RAIN, cfl=CFL,
)
flood.z.from_numpy(z.astype(np.float64 if PRECISION == "f64" else np.float32))
flood.initialize()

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

while True:
    flood.run(STEPS_PER_FRAME)
    h = flood.h.to_numpy()
    imh.set_data(np.ma.masked_less(h, DEPTH_MIN))
    ax.set_title(f"FullSWOF rain | t {flood.time:.0f} s | dt {flood.last_dt:.3f} s")
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(0.01)
