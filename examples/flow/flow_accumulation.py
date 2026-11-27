"""SFD and MFD flow accumulation on a Perlin-noise DEM, depressions left in
place and resolved. One figure, four panels: log10 drainage area over the
hillshade. Each flow model has its own settings on top (cupy).

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np

from pyfastflow.core import Backend
from pyfastflow.flow import MFDFlowProgram, SFDFlowProgram
from pyfastflow.noise import PerlinNoiseProgram
from pyfastflow.visu import HillshadeProgram

# Grid
NX = 1024
NY = 1024
DX = 30.0                                   # m

# DEM: Perlin noise
AMPLITUDE = 300.0                           # m
FREQUENCY = 5.0
OCTAVES = 6
PERSISTENCE = 0.5
SEED = 42

# SFD
SFD_UNFILLED = dict(
    local_minima="none",                    # flow stops in every pit
    accumulation="pointer_jump_push",       # pointer_jump_push | rake_compress
    topology="D8",                          # D4 | D8
    boundary="normal",                      # normal | periodic_EW | periodic_NS
    receiver_mode="steepest",               # steepest | stochastic | slope_weighted_fixed
)
SFD_FILLED = dict(
    SFD_UNFILLED,
    local_minima="reconstruct_epsilon",     # reconstruct_epsilon | cordonnier_carve | cordonnier_jump
)

# MFD
MFD_UNFILLED = dict(
    local_minima="none",
    quantized_weight=True,                  # 8 bytes of weights per cell
)
MFD_FILLED = dict(
    MFD_UNFILLED,
    local_minima="reconstruct_epsilon",     # reconstruct_epsilon | cordonnier_carve | fill_cordonnier
)

# Display
HILLSHADE_ALPHA = 1.0
DRAINAGE_ALPHA = 0.7
FIGSIZE = (14, 13)


def sfd_area(be, z, settings):
    flow = SFDFlowProgram(be, nx=NX, ny=NY, dx=DX, source=DX * DX, **settings)
    flow.z.from_numpy(z)
    if settings["local_minima"] != "reconstruct_epsilon":
        flow.route()
    flow.resolve_minima()
    flow.accumulate()
    area = flow.drainage.to_numpy().reshape(NY, NX)
    flow.close()
    return area


def mfd_area(be, z, settings):
    flow = MFDFlowProgram(be, nx=NX, ny=NY, dx=DX, source=DX * DX, **settings)
    flow.z.from_numpy(z)
    if settings["local_minima"] in ("cordonnier_carve", "fill_cordonnier"):
        flow.route()
    if settings["local_minima"] == "cordonnier_carve":
        flow.snapshot_receivers()
    flow.resolve_minima()
    flow.prepare_mfd_surface()
    flow.build_topology()
    flow.accumulate()
    area = flow.drainage.to_numpy().reshape(NY, NX)
    flow.close()
    return area


backend = Backend.from_name("cupy")

noise = PerlinNoiseProgram(backend, nx=NX, ny=NY, dx=DX, amplitude=AMPLITUDE,
                           frequency=FREQUENCY, octaves=OCTAVES,
                           persistence=PERSISTENCE, seed=SEED)
noise.generate()
z = noise.noise.to_numpy()
noise.close()

shade = HillshadeProgram(backend, nx=NX, ny=NY, dx=DX, method="multishade")
shade.z.from_numpy(z)
shade.render()
hillshade = shade.image.to_numpy()
shade.close()

panels = (
    (f"SFD, local_minima={SFD_UNFILLED['local_minima']}", sfd_area(backend, z, SFD_UNFILLED)),
    (f"SFD, local_minima={SFD_FILLED['local_minima']}", sfd_area(backend, z, SFD_FILLED)),
    (f"MFD, local_minima={MFD_UNFILLED['local_minima']}", mfd_area(backend, z, MFD_UNFILLED)),
    (f"MFD, local_minima={MFD_FILLED['local_minima']}", mfd_area(backend, z, MFD_FILLED)),
)
vmax = max(np.log10(area.max()) for _, area in panels)

fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex=True, sharey=True)
for ax, (title, area) in zip(axes.ravel(), panels):
    ax.imshow(hillshade, cmap="gray", vmin=0.0, vmax=1.0, alpha=HILLSHADE_ALPHA)
    im = ax.imshow(np.log10(np.maximum(area, DX * DX)), cmap="Blues",
                   vmin=np.log10(DX * DX), vmax=vmax, alpha=DRAINAGE_ALPHA)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axes, shrink=0.6, label="log10 drainage area (m$^2$)")
plt.show()
