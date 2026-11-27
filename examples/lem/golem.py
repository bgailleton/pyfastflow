"""GOLEM landscape evolution from a tilted Perlin-noise surface (cupy).

MODEL picks the sediment-free model (stream power, uplift, implicit linear
diffusion) or the sediment one (SPACE cover or shared stream power, then
optional implicit surface diffusion). The erodibility K, the hillslope
diffusivity KD and the uplift U are each either a scalar or a map: with
``*_MAP = True`` the value is multiplied by a Perlin field rescaled to
[1 - *_VARIATION, 1 + *_VARIATION]. The south row is the base level, the
east and west edges wrap. Redraws every STEPS_PER_UPDATE steps.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np

from pyfastflow.core import Backend
from pyfastflow.experimental.golem import GolemNoSedProgram, GolemSedProgram
from pyfastflow.noise import PerlinNoiseProgram
from pyfastflow.visu import HillshadeProgram

MODEL = "nosed"                             # nosed | sed

# Grid
NX = 1024
NY = 1024
DX = 30.0                                   # m

# Initial surface: Perlin noise on a southward slope
S0 = 2.0e-3
NOISE_AMPLITUDE = 300.0                     # m
NOISE_FREQUENCY = 5.0
NOISE_OCTAVES = 6
NOISE_PERSISTENCE = 0.5
NOISE_SEED = 42

# Routing
TOPOLOGY = "D8"                             # D4 | D8
LOCAL_MINIMA = "cordonnier_carve"           # none | reconstruct_epsilon | cordonnier_carve | cordonnier_jump

# Time
DT = 50_000.0                               # yr, implicit steps (nosed, shared stream power)
DT_SPACE = 1_000.0                          # yr, SPACE is an explicit step: diverges at DT

# K: erodibility (nosed: erodibility; sed: rock_erodibility with SPACE,
# detachment_erodibility with shared stream power)
K = 2.0e-5
K_MAP = False
K_VARIATION = 0.5
K_SEED = 7

# KD: hillslope diffusivity [m2/yr]
KD = 3.0e-2
KD_MAP = False
KD_VARIATION = 0.5
KD_SEED = 11

# U: uplift [m/yr]
U = 1.0e-3
U_MAP = False
U_VARIATION = 0.5
U_SEED = 17

# Map noise (shared by the K, KD and U maps)
MAP_FREQUENCY = 2.0
MAP_OCTAVES = 3
MAP_PERSISTENCE = 0.5

# Stream power
M = 0.4
N = 1.6                                     # nosed and sed SPACE; shared stream power is n = 1
SLOPE_FLOOR = 1.0e-6
NEWTON_ITERATIONS = 8                       # nosed only
DIFFUSION_ITERATIONS = 20

# Sediment model only
FLUVIAL_MODEL = "space"                     # space | shared_stream_power
HILLSLOPE_MODEL = "linear_implicit"         # none | linear_implicit
SEDIMENT_ERODIBILITY = 4.0e-5               # SPACE: entrainment of the cover
COVER_SCALE = 1.0                           # SPACE: cover thickness scale H* [m]
TRANSPORT_LENGTH = 1.0e4                    # SPACE: deposition length [m]
TRANSPORT_ERODIBILITY = 2.0e-5              # shared stream power: Kt
INITIAL_SEDIMENT = 0.0                      # m

# Display
STEPS_PER_UPDATE = 100
HILLSHADE_ALPHA = 0.45
SEDIMENT_MIN = 0.01                         # m, thinner cover is transparent


def perlin(be, seed, amplitude, frequency, octaves, persistence):
    noise = PerlinNoiseProgram(be, nx=NX, ny=NY, dx=DX, amplitude=amplitude,
                               frequency=frequency, octaves=octaves,
                               persistence=persistence, seed=seed,
                               boundary="periodic_EW")
    noise.generate()
    field = noise.noise.to_numpy()
    noise.close()
    return field


def scalar_or_map(be, value, use_map, variation, seed):
    if not use_map:
        return value
    field = perlin(be, seed, 1.0, MAP_FREQUENCY, MAP_OCTAVES, MAP_PERSISTENCE)
    field = (field - field.min()) / (field.max() - field.min())
    return (value * (1.0 + variation * (2.0 * field - 1.0))).astype(np.float32)


backend = Backend.from_name("cupy")

z0 = perlin(backend, NOISE_SEED, NOISE_AMPLITUDE, NOISE_FREQUENCY,
            NOISE_OCTAVES, NOISE_PERSISTENCE)
z0 -= S0 * DX * np.arange(NY, dtype=np.float32)[:, None]

k = scalar_or_map(backend, K, K_MAP, K_VARIATION, K_SEED)
kd = scalar_or_map(backend, KD, KD_MAP, KD_VARIATION, KD_SEED)
u = scalar_or_map(backend, U, U_MAP, U_VARIATION, U_SEED)

dt = DT_SPACE if MODEL == "sed" and FLUVIAL_MODEL == "space" else DT
common = dict(
    nx=NX, ny=NY, dx=DX, topology=TOPOLOGY, boundary="periodic_EW",
    outlet="mask", local_minima=LOCAL_MINIMA, dt=dt, m=M, n=N,
    slope_floor=SLOPE_FLOOR, uplift=u, hillslope_diffusivity=kd,
    diffusion_iterations=DIFFUSION_ITERATIONS,
)
if MODEL == "nosed":
    golem = GolemNoSedProgram(backend, erodibility=k,
                              newton_iterations=NEWTON_ITERATIONS, **common)
elif FLUVIAL_MODEL == "space":
    golem = GolemSedProgram(backend, fluvial_model="space",
                            hillslope_model=HILLSLOPE_MODEL,
                            rock_erodibility=k,
                            sediment_erodibility=SEDIMENT_ERODIBILITY,
                            cover_scale=COVER_SCALE,
                            transport_length=TRANSPORT_LENGTH, **common)
else:
    golem = GolemSedProgram(backend, fluvial_model="shared_stream_power",
                            hillslope_model=HILLSLOPE_MODEL,
                            detachment_erodibility=k,
                            transport_erodibility=TRANSPORT_ERODIBILITY,
                            **common)

golem.z.from_numpy(z0)
if MODEL == "sed":
    golem.sediment_thickness.array.fill(INITIAL_SEDIMENT)
outlets = np.zeros((NY, NX), dtype=np.uint8)
outlets[-1, :] = 1
golem.outlet_mask.from_numpy(outlets)
golem.initialize()

shade = HillshadeProgram(backend, nx=NX, ny=NY, dx=DX, method="hillshade")
shade.z.adopt(golem.z.array)
shade.render()

z = golem.z.to_numpy()
if MODEL == "sed":
    fig, (ax, ax_sed) = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
    sediment = golem.sediment_thickness.to_numpy()
    ims = ax_sed.imshow(np.ma.masked_less(sediment, SEDIMENT_MIN), cmap="YlOrBr",
                        vmin=0.0, vmax=max(SEDIMENT_MIN, float(sediment.max())))
    fig.colorbar(ims, ax=ax_sed, shrink=0.7, label="sediment thickness (m)")
    ax_sed.set_title("Sediment thickness")
else:
    fig, ax = plt.subplots(figsize=(9, 8))
imz = ax.imshow(z, cmap="terrain")
imh = ax.imshow(shade.image.to_numpy(), cmap="gray", alpha=HILLSHADE_ALPHA,
                vmin=0.0, vmax=1.0)
fig.colorbar(imz, ax=ax, shrink=0.7, label="elevation (m)")
fig.show()

step = 0
while True:
    golem.run_n_step(STEPS_PER_UPDATE)
    shade.render()
    step += STEPS_PER_UPDATE

    z = golem.z.to_numpy()
    imz.set_data(z)
    imz.set_clim(z.min(), z.max())
    imh.set_data(shade.image.to_numpy())
    if MODEL == "sed":
        sediment = golem.sediment_thickness.to_numpy()
        ims.set_data(np.ma.masked_less(sediment, SEDIMENT_MIN))
        ims.set_clim(0.0, max(SEDIMENT_MIN, float(sediment.max())))
    ax.set_title(f"GOLEM {MODEL} | {step * dt / 1.0e6:.2f} Myr")
    fig.canvas.draw_idle()
    fig.canvas.start_event_loop(0.01)
