"""Steady state of FullSWOF-type shallow water (FuswProgram, cupy) on the
Green River DEM under uniform rain, stepped by TileSchedule: local time
stepping over tiles of TILE_SIZE cells, and only the tiles whose depth
still changes by more than TAU per step (plus one tile of halo), the set
rebuilt every CHECK steps. ``TILE_CHANGE = "net"`` tests the net change
over WINDOW steps instead, which lets tiles oscillating without a trend
freeze. Each frame runs STEPS_PER_FRAME steps and draws the depth over the
hillshade, with the stepped tiles outlined.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np
import topotoolbox as ttb

from pyfastflow.core import Backend
from pyfastflow.flood import FuswProgram
from pyfastflow.flood.fusw import TileSchedule
from pyfastflow.visu import HillshadeProgram

DEM = "/home/bgailleton/Desktop/data/green_river_1.tif"

# Forcing
RAIN = 50.0e-3 / 3600.0                     # m/s

# Hydraulics
MANNING = 0.033                             # s m-1/3
EDGES = "OOOO"                              # N E S W: W wall, O open, P periodic (see fusw._edges)
OUTLET_TYPE = "normal_depth"                # law of the O edges: neumann | critical | normal_depth | sink
ORDER = 2                                   # 1: first order, 2: MUSCL + Heun
FLUX = "hll"                                # rusanov | hll | hll2 | hllc | hllc2
LIMITER = "minmod"                          # minmod | vanalbada | vanleer
PRECISION = "f32"                           # f32 | f64
BED_FRAME = "relative"                      # relative | absolute (order 2; f32 needs relative to settle)
CFL = 0.5
LOCAL_DT_RATIO = 10.0                       # local step at most this times the global one

# Tiles
TILE_SIZE = 16                              # cells per tile side
TAU = 1.0e-6                                # m per step, tiles changing less freeze
CHECK = 50                                  # steps between two rebuilds of the active set
TILE_CHANGE = "rate"                        # rate | net
WINDOW = 1000                               # net: steps of the net change

# Display
STEPS_PER_FRAME = 1000
DEPTH_MIN = 0.01                            # m, shallower is transparent
DEPTH_MAX = 1.0                             # m

dem = ttb.read_tif(DEM)
z = np.ascontiguousarray(dem.z, dtype=np.float32)
ny, nx = z.shape
dx = float(dem.cellsize)

backend = Backend.from_name("cupy")
flood = FuswProgram(
    backend, nx=nx, ny=ny, dx=dx, edges=EDGES, outlet_type=OUTLET_TYPE,
    order=ORDER, flux=FLUX, limiter=LIMITER, precision=PRECISION, bed_frame=BED_FRAME,
    friction="manning", friction_coefficient=MANNING, rain=RAIN, cfl=CFL,
    time_stepping="local", local_dt_ratio=LOCAL_DT_RATIO,
    tiles=True, tile_size=TILE_SIZE, tile_change=TILE_CHANGE,
)
flood.z.from_numpy(z.astype(np.float64 if PRECISION == "f64" else np.float32))
flood.initialize()
schedule = TileSchedule(flood, tau=TAU, check=CHECK, window=WINDOW)

shade = HillshadeProgram(backend, nx=nx, ny=ny, dx=dx, method="multishade")
shade.z.from_numpy(z)
shade.render()

fig, ax = plt.subplots(figsize=(10, 9))
ax.imshow(shade.image.to_numpy(), cmap="gray", vmin=0.0, vmax=1.0)
imh = ax.imshow(np.full((ny, nx), np.nan, dtype=np.float32), cmap="Blues",
                vmin=DEPTH_MIN, vmax=DEPTH_MAX)
fig.colorbar(imh, ax=ax, shrink=0.7, label="flow depth (m)")
contour = None
ax.set_axis_off()
fig.show()

while True:
    schedule.run(STEPS_PER_FRAME)
    h = flood.h.to_numpy()
    imh.set_data(np.ma.masked_less(h, DEPTH_MIN))
    stage = np.kron(schedule._stage.get(), np.ones((TILE_SIZE, TILE_SIZE), bool))[:ny, :nx]
    if contour is not None:
        contour.remove()
    contour = ax.contour(stage.astype(np.float32), levels=[0.5], colors="r", linewidths=0.6)
    step, fraction = schedule.log[-1]
    ax.set_title(f"FullSWOF tiles | step {step} | t {flood.time:.0f} s | "
                 f"stepped tiles {100.0 * fraction:.1f} %")
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(0.01)
