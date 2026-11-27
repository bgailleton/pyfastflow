"""MinVoellmy rapid mass movement (Hergarten 2024) on a synthetic half
valley (cupy): a steep wall to the north above a gently sloping floor,
Perlin roughness and a few gullies cut down the wall. Each entry of
RELEASES detaches a paraboloid slab of the wall at its trigger time
(``release``: the bed is lowered by the slab, the slab becomes the moving
layer) and lets it run out onto the floor. Thickness and speed over the
hillshaded bed, redrawn every STEPS_PER_UPDATE steps.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np

from pyfastflow.core import Backend
from pyfastflow.experimental.minvoellmy import MinVoellmyProgram
from pyfastflow.noise import PerlinNoiseProgram
from pyfastflow.visu import HillshadeProgram

# Grid
NX = 2048
NY = 2048                                   # row 0 is the north edge (top of the wall)
DX = 1.0                                    # m
EDGES = "WWWW"                              # N E S W, W wall | O open (mass leaves) | P periodic

# Half valley dropping south: wall of slope WALL_SLOPE over the northern
# WALL_LENGTH metres, then the floor at FLOOR_SLOPE, the break rounded over
# BEND_LENGTH:
#   z = FLOOR_SLOPE (L - y) + (WALL_SLOPE - FLOOR_SLOPE) BEND_LENGTH
#       ln(1 + exp((WALL_LENGTH - y) / BEND_LENGTH)),  L = NY DX
WALL_SLOPE = 0.8                            # ~39 degrees
WALL_LENGTH = 900.0                         # m
FLOOR_SLOPE = 0.05
BEND_LENGTH = 60.0                          # m
GULLIES = 5                                 # 0: none
GULLY_DEPTH = 30.0                          # m on the wall, fades out on the floor
GULLY_WIDTH = 80.0                          # m, half-width
NOISE_AMPLITUDE = 20.0                      # m on the wall, 30 % of it on the floor
NOISE_FREQUENCY = 6.0
NOISE_OCTAVES = 6
NOISE_PERSISTENCE = 0.5
NOISE_SEED = 7

# Releases: (trigger time s, centre row fraction, centre column fraction,
# half-length along the slope m, half-width m, maximum depth m)
RELEASES = [
    (0.0, 0.5 * WALL_LENGTH / (NY * DX), 0.5, 0.45 * WALL_LENGTH, 0.25 * NX * DX, 50.0),
]

# Rheology
RHEOLOGY = "min_voellmy"                    # min_voellmy | voellmy | coulomb
MU = 0.25                                   # Coulomb coefficient (tan of the friction angle)
XI = 500.0                                  # m/s2, turbulent coefficient (voellmy, min_voellmy)
VC = 4.0                                    # m^(2/3)/s, crossover velocity (min_voellmy)
HMIN = 0.0                                  # m, thinner layers stop
PRESSURE = "modified"                       # modified: g h cos2(beta) | original
DMIN = 0.1                                  # original only
CENTRIPETAL = True
PRECISION = "f32"                           # f32 | f64

# Time
CFL = 0.5
DT_MAX = 0.2                                # s, gravity and friction are not covered by the CFL

# Display
STEPS_PER_UPDATE = 200
DEPTH_THRESHOLD = 0.05                      # m, h and |v| drawn above this thickness
HILLSHADE_ALPHA = 0.5


backend = Backend.from_name("cupy")

noise = PerlinNoiseProgram(backend, nx=NX, ny=NY, dx=DX, amplitude=NOISE_AMPLITUDE,
                           frequency=NOISE_FREQUENCY, octaves=NOISE_OCTAVES,
                           persistence=NOISE_PERSISTENCE, seed=NOISE_SEED)
noise.generate()
rough = noise.noise.to_numpy().astype(np.float64)
rough -= rough.mean()
noise.close()

y = (np.arange(NY) * DX)[:, None]
x = (np.arange(NX) * DX)[None, :]
u = (WALL_LENGTH - y) / BEND_LENGTH
wall = 1.0 / (1.0 + np.exp(-u))             # 1 on the wall, 0 on the floor
bed = (FLOOR_SLOPE * (NY * DX - y)
       + (WALL_SLOPE - FLOOR_SLOPE) * BEND_LENGTH * np.logaddexp(0.0, u)
       + rough * (0.3 + 0.7 * wall))
for k in range(GULLIES):
    xc = (k + 0.5) * NX * DX / GULLIES
    bed = bed - GULLY_DEPTH * wall * np.exp(-0.5 * ((x - xc) / GULLY_WIDTH) ** 2)


def slab(row_frac, col_frac, half_length, half_width, depth):
    r = (((y - row_frac * NY * DX) / half_length) ** 2
         + ((x - col_frac * NX * DX) / half_width) ** 2)
    return np.maximum(depth * (1.0 - r), 0.0)


params = dict(mu=MU, hmin=HMIN, cfl=CFL, dt_max=DT_MAX)
if RHEOLOGY != "coulomb":
    params["xi"] = XI
if RHEOLOGY == "min_voellmy":
    params["vc"] = VC
if PRESSURE == "original":
    params["dmin"] = DMIN
slide = MinVoellmyProgram(backend, nx=NX, ny=NY, dx=DX, edges=EDGES,
                          precision=PRECISION, rheology=RHEOLOGY, pressure=PRESSURE,
                          centripetal=CENTRIPETAL, **params)
dtype = np.float32 if PRECISION == "f32" else np.float64
slide.b.from_numpy(bed.astype(dtype))
slide.h.from_numpy(np.zeros((NY, NX), dtype=dtype))
slide.initialize()

pending = sorted(RELEASES)


def trigger():
    """Release every slab whose trigger time is reached; True if any."""
    fired = False
    while pending and pending[0][0] <= slide.time:
        _, *shape = pending.pop(0)
        slide.release(slab(*shape))
        fired = True
    return fired


shade = HillshadeProgram(backend, nx=NX, ny=NY, dx=DX, method="hillshade")
trigger()
shade.z.from_numpy(slide.b.to_numpy().astype(np.float32))
shade.render()

fig, (axh, axv) = plt.subplots(1, 2, figsize=(15, 8), sharex=True, sharey=True)
background = []
for ax in (axh, axv):
    imz = ax.imshow(slide.b.to_numpy(), cmap="terrain")
    ims = ax.imshow(shade.image.to_numpy(), cmap="gray", vmin=0.0, vmax=1.0,
                    alpha=HILLSHADE_ALPHA)
    background.append((imz, ims))
imh = axh.imshow(np.full((NY, NX), np.nan), cmap="YlOrBr")
imv = axv.imshow(np.full((NY, NX), np.nan), cmap="magma")
fig.colorbar(imh, ax=axh, shrink=0.7, label="thickness h (m)")
fig.colorbar(imv, ax=axv, shrink=0.7, label="speed |v| (m/s)")
axv.set_title("|v| (m/s)")
fig.show()

while True:
    slide.run(STEPS_PER_UPDATE)
    if trigger():
        shade.z.from_numpy(slide.b.to_numpy().astype(np.float32))
        shade.render()
        b = slide.b.to_numpy()
        image = shade.image.to_numpy()
        for imz, ims in background:
            imz.set_data(b)
            ims.set_data(image)

    h = slide.h.to_numpy()
    speed = slide.speed
    on = h > DEPTH_THRESHOLD
    h[~on] = np.nan
    speed[~on] = np.nan
    imh.set_data(h)
    imv.set_data(speed)
    if on.any():
        imh.set_clim(DEPTH_THRESHOLD, max(float(np.nanmax(h)), 2 * DEPTH_THRESHOLD))
        imv.set_clim(0.0, max(float(np.nanmax(speed)), 1e-6))
    axh.set_title(f"MinVoellmy {RHEOLOGY} | t = {slide.time:.1f} s, dt = {slide.dt:.3g} s, "
                  f"volume = {slide.volume:.4g} m3")
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(0.01)
