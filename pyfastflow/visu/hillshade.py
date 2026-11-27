"""Reusable CuPy hillshading model: ``render`` shades ``z`` into ``image`` with
one light (``method="hillshade"``, azimuth ``azimuth``) or four lights 90
degrees apart (``"multishade"``), at ``altitude`` degrees, with gradients
of ``z_factor * z`` by central differences over ``dx``.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
from pyfastflow.core import Backend
from pyfastflow.core.model import Dim, Kernel, Model


def _cupy_only(be: Backend) -> None:
    if be.name != "cupy":
        raise ArgumentError(f"HillshadeProgram is cupy-only, got {be.name!r}")


def _render(be, _view, config):
    _cupy_only(be)
    nx, ny = int(config["nx"]), int(config["ny"])
    n = nx * ny
    dx = float(config["dx"])
    altitude = float(config["altitude"])
    azimuth = float(config["azimuth"])
    z_factor = float(config["z_factor"])
    nlights = 4 if config["method"] == "multishade" else 1
    source = f'''
__device__ float shade_one(float gx, float gy, float altitude, float azimuth) {{
    const float deg = 0.017453292519943295f;
    float slope = atan2f(sqrtf(gx * gx + gy * gy), 1.0f);
    float aspect = 0.0f;
    if (gx != 0.0f || gy != 0.0f) {{
        aspect = 1.5707963267948966f - atan2f(gy, gx);
        if (aspect < 0.0f) aspect += 6.283185307179586f;
    }}
    float zenith = 1.5707963267948966f - altitude * deg;
    float value = cosf(zenith) * cosf(slope)
        + sinf(zenith) * sinf(slope) * cosf(azimuth * deg - aspect);
    return fmaxf(0.0f, fminf(1.0f, value));
}}

extern "C" __global__ void terrain_shade(const float* z, float* image) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    int row = i / {nx};
    int col = i - row * {nx};
    int left = col > 0 ? i - 1 : i;
    int right = col + 1 < {nx} ? i + 1 : i;
    int top = row > 0 ? i - {nx} : i;
    int bottom = row + 1 < {ny} ? i + {nx} : i;
    float gx = (z[right] - z[left]) * (float)({z_factor:.9g}) / (2.0f * (float)({dx:.9g}));
    float gy = (z[bottom] - z[top]) * (float)({z_factor:.9g}) / (2.0f * (float)({dx:.9g}));
    float value = 0.0f;
    #pragma unroll
    for (int light = 0; light < {nlights}; light++)
        value += shade_one(gx, gy, (float)({altitude:.9g}), (float)({azimuth:.9g}) + 90.0f * light);
    image[i] = value / {float(nlights):.1f}f;
}}
'''
    return Kernel(source, domain=n)


def build_hillshade_program() -> type:
    """The shading model class (module docstring)."""

    class HillshadeProgram(Model):
        @classmethod
        def declare(cls, d):
            super().declare(d)
            d.dim("ny").dim("nx")
            d.config("ny").config("nx")
            d.config("method", choices=("hillshade", "multishade"), default="multishade")
            d.config("dx", default=1.0)
            d.config("azimuth", default=315.0)
            d.config("altitude", default=45.0)
            d.config("z_factor", default=1.0)
            d.data("z", "f32", (Dim("ny"), Dim("nx")), role="input", shape_source=True)
            d.data("image", "f32", (Dim("ny"), Dim("nx")), role="output")
            d.sequence("render", _render)

    return HillshadeProgram


HillshadeProgram = build_hillshade_program()

__all__ = ["HillshadeProgram", "build_hillshade_program"]
