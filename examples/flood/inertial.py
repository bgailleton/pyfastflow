"""Local-inertia flood (InertialFloodProgram, cupy) on the Green River DEM
from dry: uniform rain, or a point inflow of Q_SOURCE spread as rainfall
over a small patch of one channel. Every edge cell is an outlet held at
OUTLET_DEPTH. Fixed time step; ``SPARSE`` skips the dry tiles. Each frame
runs STEPS_PER_FRAME steps and draws the depth over the hillshade.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np
import topotoolbox as ttb

from pyfastflow.core import Backend
from pyfastflow.flood import InertialFloodProgram
from pyfastflow.visu import HillshadeProgram

DEM = "/home/bgailleton/Desktop/data/green_river_1.tif"

# Forcing
FORCING = "rain"                            # rain | point
RAIN = 50.0e-3 / 3600.0                     # m/s
Q_SOURCE = 20.0                             # m3/s
SOURCE_ROW = 481                            # a channel cell (37 000 cells of SFD drainage area)
SOURCE_COL = 100
SOURCE_HALF = 1                             # patch of (2 SOURCE_HALF + 1)^2 cells

# Hydraulics
MANNING = 0.033                             # s m-1/3
TOPOLOGY = "D8"                             # D4 | D8
REGULATOR = "s_upwind"                      # bates | q_upwind | q_centered | s_upwind | s_centered
REGULATOR_THETA = 0.8                       # q_*: weight of the provisional flux (1: Bates)
OUTLET_DEPTH = 0.0                          # m, None: outlets keep their water
DT = 0.05                                   # s
SPARSE = True

# Display
STEPS_PER_FRAME = 2000
DEPTH_MIN = 0.01                            # m, shallower is transparent
DEPTH_MAX = 1.0                             # m

dem = ttb.read_tif(DEM)
z = np.ascontiguousarray(dem.z, dtype=np.float32)
ny, nx = z.shape
dx = float(dem.cellsize)

if FORCING == "rain":
    rainfall = RAIN
else:
    rainfall = np.zeros((ny, nx), dtype=np.float32)
    patch = np.s_[SOURCE_ROW - SOURCE_HALF:SOURCE_ROW + SOURCE_HALF + 1,
                  SOURCE_COL - SOURCE_HALF:SOURCE_COL + SOURCE_HALF + 1]
    rainfall[patch] = Q_SOURCE / (dx * dx * rainfall[patch].size)   # m/s

backend = Backend.from_name("cupy")
flood = InertialFloodProgram(
    backend, nx=nx, ny=ny, dx=dx, topology=TOPOLOGY, outlet="edge",
    outlet_depth=OUTLET_DEPTH, regulator=REGULATOR, sparse=SPARSE, rainfall=rainfall,
)
flood.z.from_numpy(z)
flood.dt.set(DT)
flood.manning.set(MANNING)
flood.regulator_theta.set(REGULATOR_THETA)
flood.reset()

shade = HillshadeProgram(backend, nx=nx, ny=ny, dx=dx, method="multishade")
shade.z.from_numpy(z)
shade.render()

fig, ax = plt.subplots(figsize=(10, 9))
ax.imshow(shade.image.to_numpy(), cmap="gray", vmin=0.0, vmax=1.0)
imh = ax.imshow(np.full((ny, nx), np.nan, dtype=np.float32), cmap="Blues",
                vmin=DEPTH_MIN, vmax=DEPTH_MAX)
fig.colorbar(imh, ax=ax, shrink=0.7, label="flow depth (m)")
if FORCING == "point":
    ax.plot(SOURCE_COL, SOURCE_ROW, "r+", ms=10)
ax.set_axis_off()
fig.show()

steps = 0
while True:
    flood.step(STEPS_PER_FRAME)
    steps += STEPS_PER_FRAME
    h = flood.h.to_numpy()
    imh.set_data(np.ma.masked_less(h, DEPTH_MIN))
    tiles = f" | active tiles {flood.active_tiles():.2f}" if SPARSE else ""
    ax.set_title(f"Local inertia {FORCING} | t {steps * DT:.0f} s | "
                 f"volume {float(h.sum(dtype=np.float64)) * dx * dx:.4g} m3{tiles}")
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(0.01)
