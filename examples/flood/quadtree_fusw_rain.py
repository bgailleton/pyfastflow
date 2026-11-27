"""FullSWOF-type shallow water on an adaptive D4 quadtree (QuadtreeFusw,
cupy) on the Green River DEM: uniform rain on the raw DEM from dry, every
edge an outlet. The tree starts at level START_LEVEL (leaves of
2^START_LEVEL finest cells per side) and is refined from the depth every
STEPS_PER_FRAME steps. Each frame draws the depth over the hillshade and
the leaf level.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np
import topotoolbox as ttb

from pyfastflow.core import Backend
from pyfastflow.flood.quadtree import QuadtreeFusw
from pyfastflow.visu import HillshadeProgram

DEM = "/home/bgailleton/Desktop/data/green_river_1.tif"

# Forcing
RAIN = 50.0e-3 / 3600.0                     # m/s

# Tree
START_LEVEL = 4                             # initial uniform level (0: finest cells)
MAX_LEVEL = 4                               # coarsest level allowed
CRITERION = "h"                             # h | q | speed | u | v
THRESHOLD = 0.05                            # refine at or above (m for h)
COARSEN_BELOW = None                        # coarsen below (None: never)
REFINE_NEIGHBOURS = False

# Hydraulics
MANNING = 0.033                             # s m-1/3
OUTLET_TYPE = "normal_depth"                # law of the edge leaves: normal_depth | critical | neumann | sink
OUTLET_SLOPE = 0.01                         # normal_depth energy slope (<= 0: bed slope)
ORDER = 2                                   # 1: first order, 2: MUSCL + Heun
FLUX = "hll"                                # rusanov | hll | hll2 | hllc | hllc2
LIMITER = "minmod"                          # minmod | vanalbada | vanleer
PRECISION = "f32"                           # f32 | f64
CFL = 0.4

# Display
STEPS_PER_FRAME = 500
DEPTH_MIN = 0.01                            # m, shallower is transparent
DEPTH_MAX = 1.0                             # m

dem = ttb.read_tif(DEM)
z = np.ascontiguousarray(dem.z, dtype=np.float32)
ny, nx = z.shape
dx = float(dem.cellsize)

backend = Backend.from_name("cupy")
flood = QuadtreeFusw(
    backend, z, dx, RAIN, levels=START_LEVEL, max_level=MAX_LEVEL,
    criterion=CRITERION, threshold=THRESHOLD, coarsen_below=COARSEN_BELOW,
    refine_neighbours=REFINE_NEIGHBOURS, manning=MANNING, cfl=CFL,
    order=ORDER, flux=FLUX, limiter=LIMITER, precision=PRECISION,
    outlet_type=OUTLET_TYPE, outlet_slope=OUTLET_SLOPE,
)

shade = HillshadeProgram(backend, nx=nx, ny=ny, dx=dx, method="multishade")
shade.z.from_numpy(z)
shade.render()
hillshade = shade.image.to_numpy()

fig, (ax, ax_level) = plt.subplots(1, 2, figsize=(18, 8), sharex=True, sharey=True)
ax.imshow(hillshade, cmap="gray", vmin=0.0, vmax=1.0)
imh = ax.imshow(np.full((ny, nx), np.nan, dtype=np.float32), cmap="Blues",
                vmin=DEPTH_MIN, vmax=DEPTH_MAX)
fig.colorbar(imh, ax=ax, shrink=0.7, label="flow depth (m)")
iml = ax_level.imshow(flood.to_raster(flood.tree.level), cmap="viridis",
                      vmin=0, vmax=MAX_LEVEL)
fig.colorbar(iml, ax=ax_level, shrink=0.7, label="leaf level")
for a in (ax, ax_level):
    a.set_axis_off()
fig.show()

while True:
    flood.run(STEPS_PER_FRAME)
    leaves = flood.refine()
    h = flood.to_raster(flood.h)
    imh.set_data(np.ma.masked_less(h, DEPTH_MIN))
    iml.set_data(flood.to_raster(flood.tree.level))
    ax.set_title(f"Quadtree FullSWOF rain | t {flood.time:.0f} s | dt {flood.dt:.3f} s")
    ax_level.set_title(f"{leaves} leaves")
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(0.01)
