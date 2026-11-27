"""Perlin noise on a 9 x 9 grid of panels: frequency down the rows,
persistence across the columns, everything else fixed on top. Each panel
is one PerlinNoiseProgram (cupy), hillshaded under the terrain colours.

Author: B.G (11/2026)
"""

import matplotlib.pyplot as plt
import numpy as np

from pyfastflow.core import Backend
from pyfastflow.noise import PerlinNoiseProgram
from pyfastflow.visu import HillshadeProgram

# Grid of each panel
NX = 256
NY = 256
DX = 30.0

# Noise
FREQUENCIES = np.linspace(1.0, 9.0, 9)      # rows (whole numbers: periodic boundaries allowed)
PERSISTENCES = np.linspace(0.1, 0.9, 9)     # columns
AMPLITUDE = 300.0                           # m
OCTAVES = 6
SEED = 42
BOUNDARY = "normal"                         # normal | periodic_EW | periodic_NS | periodic_EW_NS

# Display
HILLSHADE_ALPHA = 0.45
FIGSIZE = (16, 16)

backend = Backend.from_name("cupy")
shade = HillshadeProgram(backend, nx=NX, ny=NY, dx=DX, method="multishade")

fig, axes = plt.subplots(len(FREQUENCIES), len(PERSISTENCES), figsize=FIGSIZE,
                         sharex=True, sharey=True)
for i, frequency in enumerate(FREQUENCIES):
    for j, persistence in enumerate(PERSISTENCES):
        noise = PerlinNoiseProgram(
            backend, nx=NX, ny=NY, dx=DX, amplitude=AMPLITUDE,
            frequency=float(frequency), octaves=OCTAVES,
            persistence=float(persistence), seed=SEED, boundary=BOUNDARY,
        )
        noise.generate()
        z = noise.noise.to_numpy()
        shade.z.from_numpy(z)
        shade.render()
        noise.close()

        ax = axes[i, j]
        ax.imshow(z, cmap="terrain")
        ax.imshow(shade.image.to_numpy(), cmap="gray", alpha=HILLSHADE_ALPHA,
                  vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.set_title(f"persistence {persistence:.2f}", fontsize=8)
        if j == 0:
            ax.set_ylabel(f"frequency {frequency:.1f}", fontsize=8)

fig.suptitle(f"Perlin noise, {OCTAVES} octaves, seed {SEED}")
fig.tight_layout()
plt.show()
