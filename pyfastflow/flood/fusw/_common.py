"""Shared constants and CUDA text utilities of FuswProgram.

Precision: every state, flux and reconstruction value is ``real``, the CUDA
type picked by the ``precision`` config (``f32`` -> float, ``f64`` ->
double). Parameters stay f32 and are cast on read; time, budget and
time-factor tables are always double.

Boundary codes (u8 field ``boundary_type``, read on every boundary face of
an active cell, i.e. a D4 face whose neighbour lies outside a non-periodic
edge or is a closed cell):

  0 wall, 1 neumann, 2 stage, 3 critical, 4 normal_depth, 5 rating,
  6 discharge, 7 sink (the cell absorbs its water; its faces act as walls),
  8 inflow (face of an inflow line: imposed mass flux, ``_boundary.py``).

Device clock (f64): time, dt of the current step, end time (<= 0: none),
the rain, inflow and source time factors at the current time, the rain
and source rates of the active cells at factor 1 (sum of RAIN dx^2 and of
SOURCE, m3/s, evaluated by ``_prepare`` at every ``run``) and the wave
speed growth predicted for the first stage (order 2 with a CFL time step:
the ratio of the intermediate to the step-start wave speed of the last
step; below 1 read as 1).

Device control (u32): the largest wave speed of the step-start and
intermediate fluxes (float bits), the redo flag, redos of the current step,
the CFL error flag (fixed time step), the step counter, the recording base,
the total number of redos and the recording overflow flag.

Budget (f64, volumes in m3, momentum in m4/s, all cumulative):

  rain, source, infiltration, sink, threshold (volume removed by the HE_CA
  cut; negative when a negative depth is cut to 0), then for each boundary
  code c at 5 + 4c: volume out, outward normal momentum out, tangential
  momentum out, bed-pressure momentum out (outward normal momentum lost
  through the face is the sum of the last-but-two and the last entries).

Author: B.G (10/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
from pyfastflow.core import Backend, Extent
from pyfastflow.core.model import Kernel

PRECISIONS = {"f32": "float", "f64": "double"}

BOUNDARY_CODES = {
    "wall": 0, "neumann": 1, "stage": 2, "critical": 3,
    "normal_depth": 4, "rating": 5, "discharge": 6, "sink": 7, "inflow": 8,
}
N_CODES = len(BOUNDARY_CODES)
OUTLET_TYPES = ("neumann", "stage", "critical", "normal_depth", "rating", "sink")

# clock (f64)
(C_TIME, C_DT, C_T_END, C_RAIN, C_INFLOW, C_SOURCE, C_RAIN_RATE, C_SOURCE_RATE,
 C_GROWTH) = range(9)
N_CLOCK = 9

# control (u32)
(K_CMAX0, K_CMAX1, K_REDO, K_RESTARTS, K_CFL_ERROR, K_STEP, K_REC_BASE,
 K_TOTAL_RESTARTS, K_REC_OVERFLOW) = range(9)
N_CONTROL = 9

# budget (f64)
B_RAIN, B_SOURCE, B_INFILTRATION, B_SINK, B_THRESHOLD = range(5)
B_FACE = 5
N_FACE_TERMS = 4
N_BUDGET = B_FACE + N_FACE_TERMS * N_CODES
FACE_TERMS = ("volume", "normal_momentum", "tangential_momentum", "pressure")

SERIES = ("rain", "inflow", "source")


STATE = ("h", "u", "v")
STAGE_STATE = ("hs", "us", "vs")
SPIRAL = {STATE: "spiral", STAGE_STATE: "spiral_s"}
"""Cell state, order-2 stage state and the spiral intensity of each."""

D_NORTH, D_WEST, D_EAST, D_SOUTH = 0, 1, 2, 3
"""D4 directions k of the faces of a cell (``_reconstruction.py``): bit k
of ``boundary_faces``, ``grid.neighbour(i, k)``; axis 0 (x) holds the west
/ east faces, axis 1 (y) the north / south ones."""


def n_lines(config):
    """Number of inflow lines (``inflow_lines``)."""
    return int(config["inflow_lines"])


def local(config):
    """Per-cell time steps (``time_stepping`` local)."""
    return config["time_stepping"] == "local"


_INDEX = "int i = blockIdx.x * blockDim.x + threadIdx.x;"


def cell_index(config, stage):
    """Kernel arguments, cell index text and launch keywords of the flux
    (``stage`` False) or stage kernel: one thread per cell, or with
    ``tiles`` one block per tile of the flux list ``tile_list[:tile_count[0]]``,
    launched over the run-time extent "tiles" (``core`` ``Extent``, bucketed)
    (cells past the grid get i = n; block 0 always runs, without cells when
    the list is empty, so that the stage kernel stores dt); in the stage
    kernel ``in_s`` marks the blocks of the stage list, its first
    ``tile_count[1]`` entries."""
    n = int(config["nx"]) * int(config["ny"])
    geo = tile_geometry(config)
    if geo is None:
        return "", _INDEX, {"domain": n}
    t, ty, tx = geo
    nx, ny = int(config["nx"]), int(config["ny"])
    index = f'''if (blockIdx.x > 0 && blockIdx.x >= tile_count[0]) return;
    int i = {n};
    if (blockIdx.x < tile_count[0]) {{
        int t_ = tile_list[blockIdx.x];
        int r_ = (t_ / {tx}) * {t} + (int)threadIdx.x / {t};
        int c_ = (t_ % {tx}) * {t} + (int)threadIdx.x % {t};
        i = (r_ < {ny} && c_ < {nx}) ? r_ * {nx} + c_ : {n};
    }}'''
    if stage:
        index += "\n    bool in_s = blockIdx.x < tile_count[1];"
    return ("const int* tile_list, const unsigned int* tile_count,\n        ", index,
            {"domain": Extent("tiles", per=t * t, bucket="quarter_octave", limit=ty * tx),
             "block": t * t})


def cupy_only(be: Backend) -> None:
    if be.name != "cupy":
        raise ArgumentError(f"FuswProgram is cupy-only, got {be.name!r}")


def real_type(config) -> str:
    """CUDA type of the ``precision`` config."""
    return PRECISIONS[config["precision"]]


def periodic(config):
    """(east-west, north-south) periodic axes of the ``boundary`` config."""
    b = config["boundary"]
    return b in ("periodic_EW", "periodic_EW_NS"), b in ("periodic_NS", "periodic_EW_NS")


def geometry(config):
    """(nx, ny, nx ny, periodic east-west, periodic north-south)."""
    nx, ny = int(config["nx"]), int(config["ny"])
    return (nx, ny, nx * ny) + periodic(config)


def mean_flux(config):
    """Order 2 with the stage-averaged face mass flux kept in ``fx1m`` /
    ``fy1m`` (``mass_flux_mean``, or ``edges``)."""
    return int(config["order"]) == 2 and (bool(config["mass_flux_mean"])
                                          or config["edges"] is not None)


def stored_face_bed(config):
    """The flux kernel stores the face bed z_f (``zx`` / ``zy``) for the
    stage kernel: order 2, and order 1 with ``face_bed`` central (whose z_f
    depends on the depths, which the in-place order-1 stage overwrites)."""
    return int(config["order"]) == 2 or config["face_bed"] == "central"


def relative(config):
    """Order 2 with ``bed_frame`` relative (``_kernels.py``)."""
    return int(config["order"]) == 2 and config["bed_frame"] == "relative"


def tile_geometry(config):
    """(T, ty, tx) of the tile lists with ``tiles``: T x T cells per tile,
    ty x tx tiles (the last row / column of tiles may hang over the grid);
    None without."""
    if not config["tiles"]:
        return None
    t = int(config["tile_size"])
    return t, -(-int(config["ny"]) // t), -(-int(config["nx"]) // t)


def compose(text, view, helpers, names, **launch):
    """The ``Kernel`` of ``text`` (``launch``: domain, block) with the grid
    group and the helpers ``names`` of ``helpers`` as parts."""
    return Kernel(text, **launch, grid=view["grid"], **{name: helpers[name] for name in names})


def east_south_faces(config):
    """Device expressions of the east x face and the south y face of the
    cell at column x, row y, from its west face ``fxw`` and north face
    ``fyn`` (across a periodic wrap, face 0 of the row / column)."""
    nx, ny, _, px, py = geometry(config)
    east = f"(x == {nx - 1} ? y * {nx + 1} : fxw + 1)" if px else "fxw + 1"
    south = f"(y == {ny - 1} ? x : fyn + {nx})" if py else f"fyn + {nx}"
    return east, south


def literal(real: str):
    """Return the function writing a number as a ``real`` literal."""
    if real == "float":
        return lambda x: f"{float(x)!r}f"
    return lambda x: f"{float(x)!r}"


def warp_reduce(real: str) -> str:
    """Warp sum of doubles and warp max of ``real``, full-warp only."""
    return f'''
__device__ __forceinline__ double fusw_warp_sum(double v) {{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}}
__device__ __forceinline__ {real} fusw_warp_max({real} v) {{
    for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}}
'''


def block_reduce_text() -> str:
    """Block reductions, on every thread of a block of a multiple of 32
    threads, ``shared`` holding one entry per warp (guarded, so several
    texts of one kernel may include it): ``fusw_block_sum`` and
    ``fusw_block_min`` of doubles, ``fusw_block_maxf`` of floats. The warp
    results are combined in warp order."""
    return '''
#ifndef FUSW_BLOCK_REDUCE
#define FUSW_BLOCK_REDUCE
__device__ double fusw_block_sum(double v, double* shared) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    double r = shared[0];
    for (int k = 1; k < (int)(blockDim.x >> 5); ++k) r += shared[k];
    __syncthreads();
    return r;
}
__device__ double fusw_block_min(double v, double* shared) {
    for (int o = 16; o > 0; o >>= 1) v = fmin(v, __shfl_down_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    double r = shared[0];
    for (int k = 1; k < (int)(blockDim.x >> 5); ++k) r = fmin(r, shared[k]);
    __syncthreads();
    return r;
}
__device__ float fusw_block_maxf(float v, float* shared) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = shared[0];
    for (int k = 1; k < (int)(blockDim.x >> 5); ++k) r = fmaxf(r, shared[k]);
    __syncthreads();
    return r;
}
#endif
'''


def zoff(config, real: str, i: str, j: str) -> str:
    """Device expression (``real``): what to add to the bed of cell ``j``,
    a D4 (or diagonal) neighbour of cell ``i``, to read it in the frame of
    i: across the north / south wrap of a periodic axis ``rp_drop_ns`` (the
    bed north of row 0 is that of row ny - 1 plus the drop, the bed south
    of row ny - 1 that of row 0 minus it), across the west / east wrap
    ``rp_drop_ew`` likewise (west higher); 0 elsewhere. ``i`` and ``j`` are
    device expressions of the two flat indices."""
    nx = int(config["nx"])
    c = literal(real)
    ns = float(config["rp_drop_ns"])
    ew = float(config["rp_drop_ew"])
    terms = []
    if ns != 0.0:
        terms.append(f"(({j}) / {nx} - ({i}) / {nx} > 1 ? {c(ns)} : "
                     f"({i}) / {nx} - ({j}) / {nx} > 1 ? {c(-ns)} : {c(0)})")
    if ew != 0.0:
        terms.append(f"(({j}) % {nx} - ({i}) % {nx} > 1 ? {c(ew)} : "
                     f"({i}) % {nx} - ({j}) % {nx} > 1 ? {c(-ew)} : {c(0)})")
    if not terms:
        return c(0)
    return "(" + " + ".join(terms) + ")"


FACE_BEDS = ("max", "central")


def face_bed(kind: str, real: str) -> str:
    """Device function ``fusw_face_bed(zL, zR, hL, hR)``: the bed z_f of
    the face between a left and a right state, to which the hydrostatic
    reconstruction cuts both depths, h* = max(h - (z_f - z), 0):

      - ``max``: max(zL, zR) (Audusse et al. 2004);
      - ``central``: max((zL + zR) / 2, max(zL, zR) - h_H / 2), h_H the
        depth of the side of higher bed: the mean bed where the step is
        below that depth (the bed term of a cell is then centred,
        g h (z_E - z_W) / 2), tending to ``max`` on steps deeper than the
        flow (h* at most 1.5 h).
    """
    c = literal(real)
    if kind not in FACE_BEDS:
        raise ArgumentError(f"face_bed must be one of {FACE_BEDS}, got {kind!r}")
    if kind == "max":
        body = "(void)hL; (void)hR; return fmax(zL, zR);"
    else:
        body = (f"{real} hh = zR > zL ? hR : hL;\n"
                f"    return fmax({c(0.5)} * (zL + zR), fmax(zL, zR) - {c(0.5)} * fmax(hh, {c(0)}));")
    return f'''
__device__ __forceinline__ {real} fusw_face_bed({real} zL, {real} zR, {real} hL, {real} hR) {{
    {body}
}}
'''
