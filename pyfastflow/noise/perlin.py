"""A reusable CuPy Perlin-noise model.

Example
-------
>>> noise = PerlinNoiseProgram(Backend.from_name("cupy"), nx=2048, ny=2048)
>>> noise.generate()
>>> terrain = noise.noise.array       # a cupy.ndarray, no host copy
>>> noise.close()

The device result can be adopted by ``SFDFlowProgram.z`` before closing this
model, allowing the two to compose without a host round trip.

``add_southward_slope`` modifies the generated raster in place by subtracting
``slope * row * dx``; it adds no storage. ``boundary`` makes the noise wrap
around the raster on its periodic axes; ``frequency`` must then be a whole
number.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
from pyfastflow.core import Backend
from pyfastflow.core.model import Dim, Kernel, Model
from pyfastflow.noise import make_noise_group, make_noise_parameters

BOUNDARIES = ("normal", "periodic_EW", "periodic_NS", "periodic_EW_NS")


def _cupy_only(be: Backend) -> None:
    if be.name != "cupy":
        raise ArgumentError(f"PerlinNoiseProgram is cupy-only, got {be.name!r}")


def _noise_group(be, *, boundary, frequency, **_):
    _cupy_only(be)
    if boundary != "normal" and float(frequency) != round(float(frequency)):
        raise ArgumentError(f"PerlinNoiseProgram: periodic noise needs a whole frequency, got {frequency}")
    return make_noise_group(be, kind="perlin", periodic_x=boundary in ("periodic_EW", "periodic_EW_NS"),
                                  periodic_y=boundary in ("periodic_NS", "periodic_EW_NS"))


def _noise_parameters(be, pool, *, nx, ny, amplitude, frequency, octaves, persistence, seed, **_):
    _cupy_only(be)
    return make_noise_parameters(
        be, pool, kind="perlin", amplitude=amplitude, frequency=frequency,
        octaves=octaves, persistence=persistence, seed=seed,
    ) | {
        "NX": be.ParameterCls("NOISE_NX", dtype="i32", mode="const", value=nx, pool=pool),
        "NY": be.ParameterCls("NOISE_NY", dtype="i32", mode="const", value=ny, pool=pool),
    }


def _generate(be, view, config):
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    source = f'''extern "C" __global__ void generate_perlin(float* noise) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n}) noise[i] = $ctx.perlin.at(i)$;
        }}'''
    return Kernel(source, domain=n, perlin=view["perlin"])


def _slope(be, view, config):
    _cupy_only(be)
    nx, ny = int(config["nx"]), int(config["ny"])
    n = nx * ny
    return Kernel(f'''extern "C" __global__ void perlin_add_southward_slope(
                float* noise) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n}) {{
                int row = i / {nx};
                noise[i] -= $ctx.slope.get(0)$ * (float)row * {float(config["dx"]):.9e}f;
            }}
        }}''', domain=n)


def build_perlin_noise_program() -> type:
    """The Perlin-noise model class (module docstring)."""

    class PerlinNoiseProgram(Model):
        @classmethod
        def declare(cls, d):
            super().declare(d)
            d.dim("ny").dim("nx")
            d.config("ny").config("nx")
            d.config("dx", default=1.0)
            d.config("amplitude", default=300.0)
            d.config("frequency", default=5.0)
            d.config("octaves", default=6)
            d.config("persistence", default=0.5)
            d.config("seed", default=42)
            d.config("boundary", choices=BOUNDARIES, default="normal")
            d.param("slope", "scalar", "f32", value=0.0)
            d.data("noise", "f32", (Dim("ny"), Dim("nx")), role="output")
            d.group("perlin", _noise_group, _noise_parameters)
            d.sequence("generate", _generate)
            d.sequence("add_southward_slope", _slope)

    return PerlinNoiseProgram


PerlinNoiseProgram = build_perlin_noise_program()

__all__ = ["PerlinNoiseProgram", "build_perlin_noise_program"]
