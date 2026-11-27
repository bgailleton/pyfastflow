"""Steady-state GraphFlood on an adaptive mesh (QuadtreeFlood or
VoronoiFlood, cupy) on the Green River DEM: uniform rain or a point inflow,
water out through every edge. The mesh starts at level LEVELS; the solver
relaxes the depth until the water left to move drops below TOL, then cells
at or above THRESHOLD on CRITERION are refined and the next steady state
starts from the last, until no cell can refine. The first FAST_CYCLES
refinements come every FAST_ITERATIONS iterations without waiting. Each
check draws the depth over the hillshade and the cell level.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np
import topotoolbox as ttb

from pyfastflow.core import Backend
from pyfastflow.graphflood import QuadtreeFlood, VoronoiFlood
from pyfastflow.visu import HillshadeProgram

DEM = "/home/bgailleton/Desktop/data/green_river_1.tif"
MESH = "quadtree"                           # quadtree | voronoi

# Forcing
FORCING = "rain"                            # rain | point
RAIN = 50.0e-3 / 3600.0                     # m/s
Q_SOURCE = 20.0                             # m3/s
SOURCE_ROW = 481                            # a channel cell (37 000 cells of SFD drainage area)
SOURCE_COL = 100

# Mesh
LEVELS = 5                                  # starting uniform level: cells of 2^LEVELS finest cells per side
CRITERION = "h"                             # h | q | speed | u | v
THRESHOLD = 0.05                            # refine at or above (m for h)
COARSEN_BELOW = None                        # coarsen below (None: never)
CAPACITY = 1_000_000                        # largest cell count
VORONOI_JITTER = 0.5
VORONOI_SEED = 0

# Solver
MANNING = 0.033                             # s m-1/3
SOLVER = "local"                            # local | bottom_up
LOCAL_MINIMA = "carve_cordonnier"           # carve_cordonnier | fill_cordonnier | rank_cordonnier
RELAXATION = 0.01
ITERATIONS_PER_CHECK = 5
TOL = 0.1                                   # steady below this share of the water left to move...
WINDOW = 10                                 # ...or without a new minimum over this many checks
EPS = 0.01                                  # relative improvement counting as a new minimum
FAST_CYCLES = 10
FAST_RELAXATION = 0.1
FAST_ITERATIONS = 5

# Display
DEPTH_MIN = 0.01                            # m, shallower is transparent
DEPTH_MAX = 1.0                             # m

dem = ttb.read_tif(DEM)
z = np.ascontiguousarray(dem.z, dtype=np.float32)
ny, nx = z.shape
dx = float(dem.cellsize)

backend = Backend.from_name("cupy")
options = dict(
    levels=LEVELS, criterion=CRITERION, threshold=THRESHOLD, coarsen_below=COARSEN_BELOW,
    capacity=CAPACITY, manning=MANNING, relaxation=RELAXATION, solver=SOLVER,
    local_minima=LOCAL_MINIMA, iterations_per_check=ITERATIONS_PER_CHECK, tol=TOL,
    window=WINDOW, eps=EPS, fast_cycles=FAST_CYCLES, fast_relaxation=FAST_RELAXATION,
    fast_iterations=FAST_ITERATIONS,
)
rain = RAIN if FORCING == "rain" else 0.0
if MESH == "quadtree":
    flood = QuadtreeFlood(backend, z, dx, rain, **options)
else:
    flood = VoronoiFlood(backend, z, dx, rain, jitter=VORONOI_JITTER, seed=VORONOI_SEED, **options)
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
iml = ax_level.imshow(flood.to_raster(flood.tree.level), cmap="viridis", vmin=0, vmax=LEVELS)
fig.colorbar(iml, ax=ax_level, shrink=0.7, label="cell level")
if FORCING == "point":
    ax.plot(SOURCE_COL, SOURCE_ROW, "r+", ms=10)
for a in (ax, ax_level):
    a.set_axis_off()
fig.show()

cycle = 0
refining = True
while True:
    left, reason = flood.advance()
    if reason and refining:
        if flood.refine() is None:
            refining = False
            print(f"cycle {cycle}: done refining, {flood.stop_reason}", flush=True)
        else:
            cycle += 1
    imh.set_data(np.ma.masked_less(flood.to_raster(flood.h), DEPTH_MIN))
    iml.set_data(flood.to_raster(flood.tree.level))
    ax.set_title(f"GraphFlood {MESH} {FORCING} | cycle {cycle} | iteration {flood.iterations} | "
                 f"water left {100.0 * left:.2f} %" + (f" | steady: {reason}" if reason else ""))
    ax_level.set_title(f"{flood.tree.n} cells ({100.0 * flood.tree.n / (nx * ny):.1f} % of the raster)")
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(0.01)
