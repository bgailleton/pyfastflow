"""Transient flood on an adaptive mesh (cupy) on the Green River DEM, from
dry: FullSWOF shallow water or local inertia, on a quadtree (QuadtreeFusw,
QuadtreeInertial) or a Voronoi grid (VoronoiFusw, VoronoiInertial).
Uniform rain or a point inflow, every edge an outlet. The mesh starts at
level START_LEVEL and is refined from CRITERION every STEPS_PER_FRAME
steps. Each frame draws the depth over the hillshade and the cell level;
the title gives the mass balance error.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np
import topotoolbox as ttb

from pyfastflow.core import Backend
from pyfastflow.flood import QuadtreeFusw, QuadtreeInertial, VoronoiFusw, VoronoiInertial
from pyfastflow.visu import HillshadeProgram

DEM = "/home/bgailleton/Desktop/data/green_river_1.tif"
MESH = "voronoi"                            # quadtree | voronoi
SOLVER = "inertial"                         # fusw | inertial

# Forcing
FORCING = "rain"                            # rain | point
RAIN = 50.0e-3 / 3600.0                     # m/s
Q_SOURCE = 20.0                             # m3/s
SOURCE_ROW = 481                            # a channel cell (37 000 cells of SFD drainage area)
SOURCE_COL = 100

# Mesh
START_LEVEL = 4                             # initial uniform level (0: finest cells)
MAX_LEVEL = 4                               # coarsest level allowed
CRITERION = "h"                             # h | q | speed | u | v
THRESHOLD = 0.05                            # refine at or above (m for h)
COARSEN_BELOW = None                        # coarsen below (None: never)
REFINE_NEIGHBOURS = False
VORONOI_JITTER = 0.5                        # site spread in its leaf, [0, 1)
VORONOI_SEED = 0

# Hydraulics, both solvers
MANNING = 0.033                             # s m-1/3
PRECISION = "f32"                           # f32 | f64
CFL = 0.4

# FullSWOF
ORDER = 2                                   # 1: first order, 2: MUSCL + Heun
FLUX = "hll"                                # rusanov | hll | hll2 | hllc | hllc2
LIMITER = "minmod"                          # minmod | vanalbada | vanleer
OUTLET_TYPE = "normal_depth"                # normal_depth | critical | neumann | sink
OUTLET_SLOPE = 0.01                         # normal_depth energy slope (<= 0: bed slope)

# Local inertia
REGULATOR = "s_upwind"                      # bates | q_upwind | q_centered | s_upwind | s_centered
REGULATOR_THETA = 0.9                       # q_*: weight of the provisional flux (1: Bates)
OUTLET_DEPTH = 0.0                          # m, depth held on the outlets, None: they keep their water

# Display
STEPS_PER_FRAME = 500
DEPTH_MIN = 0.01                            # m, shallower is transparent
DEPTH_MAX = 1.0                             # m

dem = ttb.read_tif(DEM)
z = np.ascontiguousarray(dem.z, dtype=np.float32)
ny, nx = z.shape
dx = float(dem.cellsize)

backend = Backend.from_name("cupy")
options = dict(
    levels=START_LEVEL, max_level=MAX_LEVEL, criterion=CRITERION, threshold=THRESHOLD,
    coarsen_below=COARSEN_BELOW, refine_neighbours=REFINE_NEIGHBOURS, manning=MANNING,
    cfl=CFL, precision=PRECISION,
)
if SOLVER == "fusw":
    options.update(order=ORDER, flux=FLUX, limiter=LIMITER, outlet_type=OUTLET_TYPE,
                   outlet_slope=OUTLET_SLOPE)
else:
    options.update(regulator=REGULATOR, regulator_theta=REGULATOR_THETA, outlet_depth=OUTLET_DEPTH)
if MESH == "voronoi":
    options.update(jitter=VORONOI_JITTER, seed=VORONOI_SEED)
model = {("quadtree", "fusw"): QuadtreeFusw, ("quadtree", "inertial"): QuadtreeInertial,
         ("voronoi", "fusw"): VoronoiFusw, ("voronoi", "inertial"): VoronoiInertial}[MESH, SOLVER]
flood = model(backend, z, dx, RAIN if FORCING == "rain" else 0.0, **options)
if FORCING == "point":
    source = np.zeros((ny, nx), dtype=np.float32)  # m3/s per finest cell
    source[SOURCE_ROW, SOURCE_COL] = Q_SOURCE
    flood.set_source(source, hold=source > 0.0)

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
fig.colorbar(iml, ax=ax_level, shrink=0.7, label="cell level")
if FORCING == "point":
    ax.plot(SOURCE_COL, SOURCE_ROW, "r+", ms=10)
for a in (ax, ax_level):
    a.set_axis_off()
fig.show()

while True:
    flood.run(STEPS_PER_FRAME)
    cells = flood.refine()
    imh.set_data(np.ma.masked_less(flood.to_raster(flood.h), DEPTH_MIN))
    iml.set_data(flood.to_raster(flood.tree.level))
    ax.set_title(f"{model.__name__} {FORCING} | t {flood.time:.0f} s | dt {flood.dt:.3f} s | "
                 f"volume {flood.volume():.4g} m3, error {flood.mass_error():.2g} m3")
    ax_level.set_title(f"{cells} cells")
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(0.01)
