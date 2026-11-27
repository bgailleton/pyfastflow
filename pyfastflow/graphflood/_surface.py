"""Surface operations for GraphFlood.

The ``*_NAMES`` dicts give the model names a factory's recipe reads.

Author: B.G (11/2026)
"""

import math
from pyfastflow.core.model import Kernel, Sequence
from pyfastflow.flow import make_depression_solver, make_depressions, make_mfd_topology
from pyfastflow.flow._program_cupy import _cupy_only

def _make_surface_factory(be, _view, config):
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    return Kernel(f'''extern "C" __global__ void make_hydraulic_surface(
                const float* z, const float* h, float* surface,
                double* hydraulic_surface) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n}) {{
                double eta = (double)z[i] + (double)h[i];
                surface[i] = (float)eta;
                hydraulic_surface[i] = eta;
            }}
        }}''', domain=n)

def _refresh_hydraulic_surface_factory(be, _view, config):
    """Refresh double precision eta after a minima method changes h."""
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    return Kernel(f'''extern "C" __global__ void refresh_hydraulic_surface(
                const float* z, const float* h,
                double* hydraulic_surface) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n})
                hydraulic_surface[i] = (double)z[i] + (double)h[i];
        }}''', domain=n)

def _route_factory(be, view, config):
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    return Kernel(f'''extern "C" __global__ void graphflood_receivers_f64(
                const double* surface, int* rec) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            if ($ctx.grid.can_out(i)$) {{ rec[i] = i; return; }}

            int receiver = i;
            double best_slope = 0.0;
            int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
            for (int k = 0; k < nk; ++k) {{
                int j = $ctx.grid.neighbour(i, k)$;
                if (j == -1) continue;
                double slope = (surface[i] - surface[j])
                             / (double)$ctx.grid.dist(i, k)$;
                if (slope > best_slope) {{
                    best_slope = slope;
                    receiver = j;
                }}
            }}
            rec[i] = receiver;
        }}''', domain=n, grid=view["grid"])

def _snapshot_factory(be, view, config):
    _cupy_only(be)
    return make_mfd_topology(
        be, view["grid"], method="cordonnier_rank",
        n_flat=config["nx"] * config["ny"], topology=config["topology"],
        quantized_weight=config.get("quantized_weight", False),
    )["snapshot_receivers"]

def _carve_factory(be, view, config):
    _cupy_only(be)
    deps = make_depressions(be, view["grid"], method="optimized", reroute="carve",
                            n_flat=config["nx"] * config["ny"])
    return make_depression_solver(be, deps, method="optimized", reroute="carve")


CARVE_NAMES = {"z": "surface", "outlet": "basin_outlet"}


def _rank_factory(be, view, config):
    _cupy_only(be)
    return make_mfd_topology(
        be, view["grid"], method="cordonnier_rank",
        n_flat=config["nx"] * config["ny"], topology=config["topology"],
        quantized_weight=config.get("quantized_weight", False),
    )["receiver_rank"]

RANK_NAMES = {"ancestor": "rank_ancestor", "ancestor_alt": "rank_ancestor_alt"}


def _cordonnier_surface_factory(be, _view, config, *, fill_depth):
    """Build Cordonnier's path-maximum routing potential."""
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    init = Kernel(f'''extern "C" __global__ void graphflood_fill_init(
                const float* surface, const int* rec,
                int* ancestor, int* rank, float* spill) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            ancestor[i] = rec[i];
            rank[i] = rec[i] == i ? 0 : 1;
            spill[i] = surface[i];
        }}''', domain=n)
    jump = Kernel(f'''extern "C" __global__ void graphflood_fill_jump(
                const int* ancestor_in, const int* rank_in,
                const float* spill_in, int* ancestor_out, int* rank_out,
                float* spill_out) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            int a = ancestor_in[i];
            if (a == i) {{
                ancestor_out[i] = i;
                rank_out[i] = rank_in[i];
                spill_out[i] = spill_in[i];
            }} else {{
                ancestor_out[i] = ancestor_in[a];
                rank_out[i] = rank_in[i] + rank_in[a];
                spill_out[i] = fmaxf(spill_in[i], spill_in[a]);
            }}
        }}''', domain=n)
    h_argument = "float* h, " if fill_depth else ""
    h_update = (
        "if (added_depth > 0.0f) h[i] += added_depth;"
        if fill_depth else ""
    )
    apply_name = "graphflood_apply_fill" if fill_depth else "graphflood_apply_carve"
    apply = Kernel(f'''extern "C" __global__ void {apply_name}(
                {h_argument}float* surface, const float* spill,
                const int* rec_initial, const int* rec,
                unsigned char* conditioned) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            float filled = spill[i];
            float added_depth = filled - surface[i];
            conditioned[i] = (added_depth > 0.0f
                              || rec_initial[i] != rec[i]) ? 1u : 0u;
            {h_update}
            surface[i] = filled;
        }}''', domain=n)
    rounds = math.ceil(math.log2(max(2, n))) + 1
    if rounds % 2:
        rounds += 1
    pair = dict(ancestor_in="rank_ancestor", rank_in="rank", spill_in="z_prime",
                ancestor_out="rank_ancestor_alt", rank_out="rank_alt", spill_out="steepest_slope")
    back = {key: pair[key.replace("_out", "_in") if key.endswith("_out") else key.replace("_in", "_out")]
            for key in pair}
    jumps = Sequence().add("forward", jump, **pair).add("backward", jump, **back)
    conditioned = "is_border" if fill_depth else "hydraulic_conditioned"
    return (Sequence().add("init", init, ancestor="rank_ancestor", spill="z_prime")
            .loop("jumps", jumps, rounds // 2)
            .add("apply", apply, spill="z_prime", conditioned=conditioned))

def _cordonnier_fill_factory(be, view, config):
    """Physically fill z+h to Cordonnier's path maximum."""
    return _cordonnier_surface_factory(
        be, view, config, fill_depth=True,
    )

def _cordonnier_carve_factory(be, view, config):
    """Build the same routing potential without changing water depth."""
    return _cordonnier_surface_factory(
        be, view, config, fill_depth=False,
    )

def _reset_h_factory(be, _view, config):
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    return Kernel(f'''extern "C" __global__ void graphflood_reset_h(float* h) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n}) h[i] = 0.0f;
        }}''', domain=n)

def _copy_fill_depth_factory(be, _view, config):
    """Turn the reconstructed surface into initial physical water depth."""
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    return Kernel(f'''extern "C" __global__ void graphflood_copy_fill_depth(
                const float* z, const float* filled, float* h) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            float depth = filled[i] - z[i];
            h[i] = depth > 0.0f ? depth : 0.0f;
        }}''', domain=n)

def _merge_fill_depth_factory(be, _view, config):
    """Add reconstructed storage without losing sub-ULP existing depth."""
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    return Kernel(f'''extern "C" __global__ void graphflood_merge_fill_depth(
                const float* z, const float* filled, float* h,
                unsigned char* conditioned) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            float depth = filled[i] - z[i];
            conditioned[i] = depth > h[i] ? 1u : 0u;
            if (depth > h[i]) h[i] = depth;
        }}''', domain=n)

def fill_surface_names(source, destination, distance="fill_epsilon_distance"):
    """Names of the reconstruction (``_reconstruct_epsilon_factory``) from
    ``source`` into ``destination``, the epsilon distance into ``distance``."""
    return {
        "z": source, "filled": destination, "parent": "fill_parent",
        "frontier": "fill_frontier", "counters": "fill_counters",
        "queued_gen": "fill_queued_gen", "epsilon_distance": distance,
        "epsilon_distance_work": "fill_epsilon_distance_work",
        "epsilon_ancestor": "fill_epsilon_ancestor",
        "epsilon_ancestor_work": "fill_epsilon_ancestor_work",
    }
