"""Fixed-network cliff correction in receiver-link elevation differences.

``SaleveCliffProgram`` is a ``Model`` on a capacity-sized grid: one sequence
per kernel (``initialize``, ``local_gradient``, ``update``, ``path_init``,
``jump_a_to_b`` / ``jump_b_to_a``, ``finish_a`` / ``finish_b``, ``export``),
driven by ``SaleveProgram``.

Author: B.G (11/2026)
"""

from pyfastflow.core.model import Dim, Kernel, Model
from pyfastflow.grid import make_grid_group, make_grid_parameters

from ._speed import declare_step


def _grid_structure(be, *, topology, boundary, **_):
    return make_grid_group(be, topology=topology, boundary=boundary,
                                 outlet="edge", nodata=True)


def _grid_parameters(be, pool, *, nx, ny, topology, **_):
    return make_grid_parameters(be, pool, nx, ny, 1.0, topology=topology,
                                outlet="edge", nodata=True,
                                nx_mode="scalar", ny_mode="scalar")


def _initialize(config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void saleve_cliff_init(
    const float* physical, const int* rec,
    float* target, float* z, float* target_diff, float* diff) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.ACTIVE.get(0)$) return;
    float minimum = $ctx.MINIMUM.get(0)$;
    float scale = $ctx.SCALE.get(0)$;
    int r = rec[i];
    target[i] = z[i] = (physical[i] - minimum) / scale;
    target_diff[i] = diff[i] = r == i ? 0.0f
        : (physical[i] - physical[r]) / scale;
}}''', domain=n)


def _local_gradient(config, grid):
    n = config["nx"] * config["ny"]
    directions = (0, 1, 2, 3) if config["topology"] == "D4" else (1, 3, 4, 6)
    return Kernel(f'''
extern "C" __global__ void saleve_cliff_local_gradient(
    const float* z, const float* target_diff,
    const int* rec, float* source) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.ACTIVE.get(0)$) return;
    if (!$ctx.grid.is_active(i)$) {{ source[i] = 0.0f; return; }}
    int r = rec[i];
    float gradient = 0.0f;
    const int directions[4] = {{{', '.join(map(str, directions))}}};
    #pragma unroll
    for (int t = 0; t < 4; ++t) {{
        int j = $ctx.grid.neighbour(i, directions[t])$;
        if (j < 0 || rec[j] == i || r == j) continue;
        float delta = z[i] - z[j];
        if (delta > 0.0f) {{
            gradient += r == i ? delta : fmaxf(delta - target_diff[i], 0.0f);
        }} else {{
            gradient += rec[j] == j ? delta
                : fminf(delta + target_diff[j], 0.0f);
        }}
    }}
    source[i] = gradient;
}}''', domain=n, grid=grid)


def _update(config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void saleve_cliff_update(
    const int* rec, const float* z, const float* target_diff,
    const float* grad_sum, const float* area, float* diff) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.ACTIVE.get(0)$) return;
    int r = rec[i];
    if (r == i) {{ diff[i] = 0.0f; return; }}
    float old_diff = z[i] - z[r];
    float w = $ctx.RIVER_WEIGHT.get(0)$;
    float gradient = w * (old_diff - target_diff[i])
        + (1.0f - w) * grad_sum[i] / fmaxf(area[i], 1.0f);
    float lower = fminf(target_diff[i], 0.0f);
    diff[i] = fmaxf(old_diff - $ctx.LEARNING_RATE.get(0)$ * gradient, lower);
}}''', domain=n)


def _path_init(config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void saleve_cliff_path_init(
    const int* rec, const float* diff, int* parent, float* sum) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.ACTIVE.get(0)$) return;
    parent[i] = rec[i];
    sum[i] = diff[i];
}}''', domain=n)


def _jump(config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void saleve_cliff_jump(
    const int* parent_in, const float* sum_in,
    int* parent_out, float* sum_out) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.ACTIVE.get(0)$) return;
    int r = parent_in[i];
    parent_out[i] = parent_in[r];
    sum_out[i] = sum_in[i] + sum_in[r];
}}''', domain=n)


def _finish(config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void saleve_cliff_finish(
    const int* parent, const float* sum,
    const float* target, float* z) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < $ctx.ACTIVE.get(0)$) z[i] = target[parent[i]] + sum[i];
}}''', domain=n)


def _export(config):
    n = config["nx"] * config["ny"]
    return Kernel(f'''
extern "C" __global__ void saleve_cliff_export(
    const float* z, float* physical) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < $ctx.ACTIVE.get(0)$)
        physical[i] = $ctx.MINIMUM.get(0)$ + $ctx.SCALE.get(0)$ * z[i];
}}''', domain=n)


class SaleveCliffProgram(Model):
    """Finite-time stream-power cliff correction on a frozen receiver forest."""

    @classmethod
    def declare(cls, d):
        d.dim("ny").dim("nx")
        d.config("ny").config("nx")
        d.config("topology", choices=("D4", "D8"), default="D8")
        d.config("boundary", choices=("normal", "periodic_EW", "periodic_NS"),
                 default="normal")
        d.param("active_n", "scalar", "i32", value=lambda dims: dims["nx"] * dims["ny"])
        d.param("minimum", "scalar", "f32", value=0.0)
        d.param("scale", "scalar", "f32", value=1.0)
        d.param("learning_rate", "scalar", "f32", value=0.01)
        d.param("river_weight", "scalar", "f32", value=1.0 / 3.0)
        shape = (Dim("ny"), Dim("nx"))
        d.data("rec", "i32", shape, role="input")
        for name in ("physical_z", "grad_sum"):
            d.data(name, "f32", shape, role="output")
        for name in ("target", "z", "target_diff", "diff", "source", "area",
                     "sum_a", "sum_b"):
            d.data(name, "f32", shape, role="internal")
        for name in ("parent_a", "parent_b"):
            d.data(name, "i32", shape, role="internal")
        d.group("grid", _grid_structure, _grid_parameters)

        active = {"ACTIVE": "active_n"}
        declare_step(d, "initialize", _initialize, {**active, "physical": "physical_z"})
        d.sequence("local_gradient",
                   lambda be, view, config: _local_gradient(config, view["grid"]),
                   alias=active)
        declare_step(d, "update", _update, active)
        declare_step(d, "path_init", _path_init,
                     {**active, "parent": "parent_a", "sum": "sum_a"})
        for src, dst in (("a", "b"), ("b", "a")):
            declare_step(d, f"jump_{src}_to_{dst}", _jump, {
                **active, "parent_in": f"parent_{src}", "sum_in": f"sum_{src}",
                "parent_out": f"parent_{dst}", "sum_out": f"sum_{dst}"})
        for src in ("a", "b"):
            declare_step(d, f"finish_{src}", _finish, {
                **active, "parent": f"parent_{src}", "sum": f"sum_{src}"})
        declare_step(d, "export", _export, {**active, "physical": "physical_z"})
