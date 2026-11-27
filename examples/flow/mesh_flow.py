"""SFD and MFD flow accumulation on an adaptive mesh (cupy): a quadtree or
a Voronoi grid over a Perlin-noise DEM, fine along the channels and
coarser away from them. The channels are the raster SFD cells draining at
least CHANNEL_AREA; the level map adds one level per doubling of the
distance to them beyond RADIUS cells (``distance_level_map``). Depressions
resolved by Cordonnier carving. One figure: the mesh outlines and log10
drainage area of SFD and MFD over the hillshade.

Author: B.G (11/2026)
"""

import cupy as cp
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from pyfastflow.core import Backend
from pyfastflow.flow import MFDFlowProgram, SFDFlowProgram
from pyfastflow.noise import PerlinNoiseProgram
from pyfastflow.quadtree import DynamicQuadtree, distance_level_map
from pyfastflow.visu import HillshadeProgram, cell_edges
from pyfastflow.voronoi import Voronoi

MESH = "voronoi"                            # quadtree | voronoi

# Grid (finest cells)
NX = 1024
NY = 1024
DX = 30.0                                   # m

# DEM: Perlin noise
AMPLITUDE = 300.0                           # m
FREQUENCY = 5.0
OCTAVES = 6
PERSISTENCE = 0.5
SEED = 42

# Mesh
LEVELS = 4                                  # coarsest level: cells of 2^LEVELS finest cells per side
CHANNEL_AREA = 2.0e6                        # m2, raster SFD drainage area of a channel cell
RADIUS = 4.0                                # finest cells kept at level 0 around a channel
QUADTREE_TOPOLOGY = "D8"                    # D4 | D8
VORONOI_JITTER = 0.5                        # site spread in its leaf, [0, 1)
VORONOI_SEED = 0

# Flow
SFD_LOCAL_MINIMA = "cordonnier_carve"       # none | cordonnier_carve | cordonnier_jump
SFD_ACCUMULATION = "pointer_jump_push"      # pointer_jump_push | rake_compress
MFD_LOCAL_MINIMA = "cordonnier_carve"       # none | cordonnier_carve | fill_cordonnier
MFD_QUANTIZED = True

# Display
HILLSHADE_ALPHA = 1.0
DRAINAGE_ALPHA = 0.7
EDGE_MIN_LEVEL = 1                          # outlines left out where every cell is finer
FIGSIZE = (18, 8)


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

raster = SFDFlowProgram(backend, nx=NX, ny=NY, dx=DX, source=DX * DX,
                        local_minima="cordonnier_carve")
raster.z.from_numpy(z)
raster.route()
raster.resolve_minima()
raster.accumulate()
channels = raster.drainage.array.reshape(NY, NX) >= CHANNEL_AREA
raster.close()
level_map = distance_level_map(channels, RADIUS, LEVELS)

pool = backend.PoolCls()
if MESH == "quadtree":
    mesh = DynamicQuadtree(backend, pool, level_map, DX, LEVELS, topology=QUADTREE_TOPOLOGY)
else:
    mesh = Voronoi(backend, pool, level_map, DX, LEVELS, jitter=VORONOI_JITTER, seed=VORONOI_SEED)
n = mesh.n
z_mesh = mesh.from_raster(z, mode="mean", dtype=cp.float32).reshape(1, -1)
area = cp.zeros(mesh.capacity, cp.float32)
area[:n] = mesh.area * DX * DX              # m2 per cell
area = area.reshape(1, -1)

sfd = SFDFlowProgram(backend, tree=mesh, topology=mesh.topology, local_minima=SFD_LOCAL_MINIMA,
                     accumulation=SFD_ACCUMULATION, source=cp.asnumpy(area), **mesh.dims)
sfd.z.array[...] = z_mesh
sfd.route()
sfd.resolve_minima()
sfd.accumulate()
sfd_area = mesh.to_raster(sfd.drainage.array.ravel())
sfd.close()

mfd = MFDFlowProgram(backend, tree=mesh, local_minima=MFD_LOCAL_MINIMA,
                     quantized_weight=MFD_QUANTIZED, source=cp.asnumpy(area), **mesh.dims)
mfd.z.array[...] = z_mesh
if MFD_LOCAL_MINIMA != "none":
    mfd.route()
if MFD_LOCAL_MINIMA == "cordonnier_carve":
    mfd.snapshot_receivers()
mfd.resolve_minima()
mfd.prepare_mfd_surface()
mfd.build_topology()
mfd.accumulate()
mfd_area = mesh.to_raster(mfd.drainage.array.ravel())
mfd.close()

edges = cell_edges(mesh, EDGE_MIN_LEVEL)
mesh.close()

vmin = np.log10(DX * DX)
vmax = max(np.log10(sfd_area.max()), np.log10(mfd_area.max()))
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharex=True, sharey=True)
for ax, title, drained in zip(axes, (f"SFD, {SFD_LOCAL_MINIMA}", f"MFD, {MFD_LOCAL_MINIMA}"),
                              (sfd_area, mfd_area)):
    ax.imshow(hillshade, cmap="gray", vmin=0.0, vmax=1.0, alpha=HILLSHADE_ALPHA)
    im = ax.imshow(np.log10(np.maximum(drained, DX * DX)), cmap="Blues",
                   vmin=vmin, vmax=vmax, alpha=DRAINAGE_ALPHA)
    ax.add_collection(LineCollection(edges - 0.5, colors="k", linewidths=0.2))
    ax.set_title(f"{MESH}, {n} cells | {title}")
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axes, shrink=0.7, label="log10 drainage area (m$^2$)")
plt.show()
