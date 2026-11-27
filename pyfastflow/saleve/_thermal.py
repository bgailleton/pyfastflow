"""Receiver-first finite-time thermal correction on a fixed Salève network.

``SaleveThermalProgram`` is a ``Model`` with one persistent-kernel
sequence, ``solve``, run by ``SaleveProgram`` over depth-ordered nodes.

Author: B.G (11/2026)
"""

from pyfastflow.core.model import Dim, Kernel, Model
from pyfastflow.flow._cupy_mfd_accum import persistent_grid_block

from ._speed import declare_step, speed_source


def _solve(config):
    cap = config["nx"] * config["ny"]
    levels = config["levels"]
    grid, block = persistent_grid_block(blocks_per_sm=1, threads=256)
    helper = f'''
__device__ float saleve_thermal_elevation(
    int i, float t, const int* rec, const int* ancestors,
    const float* tau, const float* phi, const float* z0) {{
    float target = tau[i] - t;
    if (target <= 0.0f) {{
        int root = ancestors[({levels - 1}) * {cap} + i];
        return z0[root] + phi[i];
    }}
    int high = i;
    for (int k = {levels - 1}; k >= 0; --k) {{
        int candidate = ancestors[k * {cap} + high];
        if (tau[candidate] >= target) high = candidate;
    }}
    int low = rec[high];
    float alpha = (target - tau[low]) / fmaxf(tau[high] - tau[low], 1.0e-20f);
    alpha = fminf(fmaxf(alpha, 0.0f), 1.0f);
    float initial = z0[low] + alpha * (z0[high] - z0[low]);
    float source_phi = phi[low] + alpha * (phi[high] - phi[low]);
    return initial + phi[i] - source_phi;
}}'''
    source = f'''
__device__ float saleve_thermal_elevation(
    int i, float t, const int* rec, const int* ancestors,
    const float* tau, const float* phi, const float* z0);

extern "C" __global__ void saleve_thermal_solve(
    const int* rec, const int* ancestors, const int* order,
    const int* starts, const int* ends, unsigned int* barrier,
    const float* z0, const float* drainage, const float* correction,
    float* tau, float* phi, float* z) {{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int nx = $ctx.ACTIVE_NX.get(0)$;
    float dx = $ctx.ACTIVE_DX.get(0)$;
    float time = $ctx.TIME.get(0)$;
    float critical = $ctx.CRITICAL.get(0)$;
    for (int depth = 0; depth <= $ctx.MAX_DEPTH.get(0)$; ++depth) {{
        for (int p = starts[depth] + tid; p < ends[depth]; p += stride) {{
            int i = order[p];
            int r = rec[i];
            if (r == i) {{
                tau[i] = 0.0f;
                phi[i] = 0.0f;
                z[i] = z0[i];
                continue;
            }}
            int dr = i / nx - r / nx;
            int dc = i % nx - r % nx;
            float distance = (dr && dc) ? 1.41421356237f : 1.0f;
            float width = dx * distance;
            float area = fmaxf(drainage[i] * dx * dx, 1.0e-20f);
            float uplift = $ctx.UPLIFT.get(i)$;
            {speed_source(config)}
            float link_length = width / correction[i];
            float travel = link_length / speed;
            tau[i] = tau[r] + travel;
            phi[i] = phi[r] + travel * uplift;
            float value = fmaxf(saleve_thermal_elevation(
                i, time, rec, ancestors, tau, phi, z0), z[r]);
            float kt = $ctx.THERMAL.get(i)$;
            if (kt > 0.0f && (value - z[r]) / link_length > critical) {{
                speed += kt;
                uplift += kt * critical;
                travel = link_length / speed;
                tau[i] = tau[r] + travel;
                phi[i] = phi[r] + travel * uplift;
                value = fmaxf(saleve_thermal_elevation(
                    i, time, rec, ancestors, tau, phi, z0), z[r]);
            }}
            z[i] = value;
        }}
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {{
            unsigned int target = (depth + 1) * (unsigned int)gridDim.x;
            atomicAdd(barrier, 1u);
            unsigned int wait_ns = 32;
            while (*((volatile unsigned int*)barrier) < target) {{
#if __CUDA_ARCH__ >= 700
                __nanosleep(wait_ns);
                if (wait_ns < 1024) wait_ns <<= 1;
#endif
            }}
        }}
        __syncthreads();
    }}
}}''' + helper
    return Kernel(source, domain=grid[0] * block[0], block=256)


class SaleveThermalProgram(Model):
    """Depth-ordered thermal correction of the finite-time solution."""

    @classmethod
    def declare(cls, d):
        shape = (Dim("ny"), Dim("nx"))
        d.dim("ny").dim("nx").dim("levels")
        d.config("ny").config("nx").config("levels")
        d.config("m", default=0.4)
        d.config("hack_constant", default=1.5).config("hack_exponent", default=0.6)
        d.param("active_nx", "scalar", "i32", value=lambda dims: dims["nx"])
        d.param("active_n", "scalar", "i32", value=lambda dims: dims["nx"] * dims["ny"])
        d.param("active_dx", "scalar", "f32", value=1.0)
        d.param("max_depth", "scalar", "i32", value=0)
        d.param("time", "scalar", "f32", value=0.0)
        d.param("critical_slope", "auto", "f32", value=0.57)
        d.param("uplift", "auto", "f32", value=1.0, shape=shape)
        d.param("erodibility", "auto", "f32", value=1.0, shape=shape)
        d.param("thermal_erosion", "auto", "f32", value=0.0, shape=shape)
        d.param("hillslope_erosion", "auto", "f32", value=0.0, shape=shape)
        for name in ("z0", "drainage", "slope_correction"):
            d.data(name, "f32", shape, role="input")
        d.data("rec", "i32", shape, role="input")
        d.data("ancestors", "i32", (Dim("levels"), *shape), role="input")
        for name in ("tau", "phi", "z"):
            d.data(name, "f32", shape, role="output")
        for name in ("order", "starts", "ends"):
            d.data(name, "i32", shape, role="internal")
        d.data("barrier", "u32", (1,), role="internal")

        declare_step(d, "solve", _solve, {
            "correction": "slope_correction", "CRITICAL": "critical_slope",
            "THERMAL": "thermal_erosion", "HILLSLOPE": "hillslope_erosion"})
