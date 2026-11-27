"""Steady stream-power solution on a frozen single-receiver forest.

``SaleveSteadyProgram`` is a ``Model``: one sequence per kernel
(``initialize``, ``jump_a_to_b`` / ``jump_b_to_a``, ``finish_a`` /
``finish_b``), driven by ``SaleveProgram``.

Author: B.G (11/2026)
"""

from pyfastflow.core.model import Dim, Kernel, Model

from ._speed import declare_step, speed_source


def _initialize(config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void saleve_steady_init(
    const int* rec, const float* drainage, const float* slope_correction,
    int* parent, float* sum) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.ACTIVE_N.get(0)$) return;
    int r = rec[i];
    parent[i] = r;
    if (r == i) {{ sum[i] = 0.0f; return; }}
    int nx = $ctx.ACTIVE_NX.get(0)$;
    int dr = i / nx - r / nx;
    int dc = i % nx - r % nx;
    float distance = (dr && dc) ? 1.41421356237f : 1.0f;
    float dx = $ctx.ACTIVE_DX.get(0)$;
    float area = fmaxf(drainage[i] * dx * dx, 1.0e-20f);
    float uplift = $ctx.UPLIFT.get(i)$;
    {speed_source(config)}
    float kt = $ctx.THERMAL.get(i)$;
    float critical = $ctx.CRITICAL.get(0)$;
    if (kt > 0.0f && uplift / speed > critical) {{
        uplift += kt * critical;
        speed += kt;
    }}
    sum[i] = dx * distance * uplift / (speed * slope_correction[i]);
}}''', domain=n)


def _jump(config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void saleve_steady_jump(
    const int* parent_in, const float* sum_in,
    int* parent_out, float* sum_out) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.ACTIVE_N.get(0)$) return;
    int r = parent_in[i];
    parent_out[i] = parent_in[r];
    sum_out[i] = sum_in[i] + sum_in[r];
}}''', domain=n)


def _finish(config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void saleve_steady_finish(
    const int* parent, const float* sum,
    const float* outlet_z, float* z) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < $ctx.ACTIVE_N.get(0)$) z[i] = outlet_z[parent[i]] + sum[i];
}}''', domain=n)


class SaleveSteadyProgram(Model):
    """Steady-state elevation by pointer jumping over receiver links."""

    @classmethod
    def declare(cls, d):
        shape = (Dim("ny"), Dim("nx"))
        d.dim("ny").dim("nx")
        d.config("ny").config("nx").config("dx", default=1.0)
        d.config("m", default=0.4)
        d.param("active_nx", "scalar", "i32", value=lambda dims: dims["nx"])
        d.param("active_n", "scalar", "i32", value=lambda dims: dims["nx"] * dims["ny"])
        d.param("active_dx", "scalar", "f32", value=1.0)
        d.param("uplift", "auto", "f32", value=1.0, shape=shape)
        d.param("erodibility", "auto", "f32", value=1.0, shape=shape)
        d.param("thermal_erosion", "auto", "f32", value=0.0, shape=shape)
        d.param("hillslope_erosion", "auto", "f32", value=0.0, shape=shape)
        d.config("hack_constant", default=1.5).config("hack_exponent", default=0.6)
        d.param("critical_slope", "auto", "f32", value=0.57)
        d.data("rec", "i32", shape, role="input")
        d.data("drainage", "f32", shape, role="input")
        d.data("slope_correction", "f32", shape, role="input")
        d.data("outlet_z", "f32", shape, role="input")
        d.data("z", "f32", shape, role="output")
        for name in ("parent_a", "parent_b"):
            d.data(name, "i32", shape, role="internal")
        for name in ("sum_a", "sum_b"):
            d.data(name, "f32", shape, role="internal")

        declare_step(d, "initialize", _initialize, {
            "parent": "parent_a", "sum": "sum_a", "CRITICAL": "critical_slope",
            "THERMAL": "thermal_erosion", "HILLSLOPE": "hillslope_erosion"})
        for src, dst in (("a", "b"), ("b", "a")):
            declare_step(d, f"jump_{src}_to_{dst}", _jump, {
                "parent_in": f"parent_{src}", "sum_in": f"sum_{src}",
                "parent_out": f"parent_{dst}", "sum_out": f"sum_{dst}"})
        for src in ("a", "b"):
            declare_step(d, f"finish_{src}", _finish, {
                "parent": f"parent_{src}", "sum": f"sum_{src}"})
