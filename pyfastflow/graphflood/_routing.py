"""Routing operations for GraphFlood.

The u8 quantized-weight branches are kept but no program exposes them:
``config.get("quantized_weight", False)`` always selects f32 weights.
The ``*_NAMES`` dicts give the model names a factory's recipe reads.

Author: B.G (11/2026)
"""

from pyfastflow.core.model import Kernel, Sequence
from pyfastflow.flow import direction_mask, make_accumulation, make_mfd_topology
from pyfastflow.flow._program_cupy import _cupy_only

def n_slots(config):
    """Neighbour slots per cell of a config's grid or tree."""
    tree = config.get("tree")
    if tree is not None:
        return tree.n_neighbours
    return 8 if config["topology"] == "D8" else 4


def _build_hydraulic_topology(be, grid, n, topology, quantized_weight, slots=8):
    """Rank-gated MFD weights plus unmodified hydraulic slope diagnostics."""
    weight_type = "unsigned char" if quantized_weight else "float"
    mask_type = direction_mask(slots)[1]
    score_slots = max(8, slots)
    max_decl = "double max_score = 0.0;" if quantized_weight else ""
    max_forced = "max_score = 1.0;" if quantized_weight else ""
    max_update = "if (score > max_score) max_score = score;" if quantized_weight else ""
    weight_write = (
        "weights[i * nk + k] = scores[k] > 0.0 "
        "? (unsigned char)max(1, __double2int_rn(255.0 * scores[k] / max_score)) : 0;"
        if quantized_weight else
        "weights[i * nk + k] = sum_score > 0.0 "
        "? (float)(scores[k] / sum_score) : 0.0f;"
    )
    dirs_weights = Kernel(f'''extern "C" __global__ void graphflood_ranked_mfd(
                const double* surface, const int* rec_initial, const int* rec,
                const int* rank, {mask_type}* dirs, {weight_type}* weights,
                float* steepest_slope, float* flow_width) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
            {mask_type} mask = 0;
            double scores[{score_slots}];
            double sum_score = 0.0;
            {max_decl}
            double best_slope = 0.0;
            float best_width = $ctx.grid.dx(i)$;
            for (int k = 0; k < {score_slots}; ++k) scores[k] = 0.0;

            if (!$ctx.grid.can_out(i)$ && !$ctx.grid.nodata(i)$) {{
                // Manning uses the true hydraulic slope. MFD partitioning
                // separately uses slope times the link's effective width.
                for (int k = 0; k < nk; ++k) {{
                    int j = $ctx.grid.neighbour(i, k)$;
                    if (j == -1) continue;
                    double slope = (surface[i] - surface[j])
                                 / (double)$ctx.grid.dist(i, k)$;
                    if (slope > best_slope) {{
                        best_slope = slope;
                        best_width = $ctx.grid.flow_width(i, k)$;
                    }}
                }}

                if (rec_initial[i] != rec[i]) {{
                    for (int k = 0; k < nk; ++k) {{
                        if ($ctx.grid.neighbour(i, k)$ == rec[i]) {{
                            mask = ({mask_type})(1u << k);
                            scores[k] = 1.0;
                            sum_score = 1.0;
                            {max_forced}
                            break;
                        }}
                    }}
                }} else {{
                    for (int k = 0; k < nk; ++k) {{
                        int j = $ctx.grid.neighbour(i, k)$;
                        if (j == -1 || rank[j] >= rank[i]) continue;
                        double width = (double)$ctx.grid.width(i, k)$;
                        double slope = (surface[i] - surface[j])
                                     / (double)$ctx.grid.dist(i, k)$;
                        double score = slope > 0.0 ? slope * width : 0.0;
                        scores[k] = score;
                        if (score > 0.0) {{
                            mask |= ({mask_type})(1u << k);
                            sum_score += score;
                            {max_update}
                        }}
                    }}
                }}
            }}

            for (int k = 0; k < nk; ++k) {{ {weight_write} }}
            dirs[i] = mask;
            steepest_slope[i] = (float)best_slope;
            flow_width[i] = best_width;
        }}''', domain=n, grid=grid)

    generic = make_mfd_topology(
        be, grid,
        method="cordonnier_rank", n_flat=n, topology=topology,
        quantized_weight=quantized_weight, n_neighbours=slots,
    )
    return dirs_weights, generic["indegree_reset"], generic["indegree_count"]

def _build_filled_hydraulic_topology(
        be, grid, n, topology, quantized_weight, slots=8):
    """MFD on the exact conditioned surface, with precise physical slopes."""
    weight_type = "unsigned char" if quantized_weight else "float"
    mask_type = direction_mask(slots)[1]
    score_slots = max(8, slots)
    max_decl = "float max_score = 0.0f;" if quantized_weight else ""
    max_update = "if (score > max_score) max_score = score;" if quantized_weight else ""
    weight_write = (
        "weights[i * nk + k] = scores[k] > 0.0f "
        "? (unsigned char)max(1, __float2int_rn(255.0f * scores[k] / max_score)) : 0;"
        if quantized_weight else
        "weights[i * nk + k] = sum_score > 0.0f "
        "? scores[k] / sum_score : 0.0f;"
    )
    dirs_weights = Kernel(f'''extern "C" __global__ void graphflood_filled_mfd(
                const float* surface, const int* rank,
                {mask_type}* dirs, {weight_type}* weights,
                float* steepest_slope, float* flow_width) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
            {mask_type} mask = 0;
            float scores[{score_slots}];
            float sum_score = 0.0f;
            {max_decl}
            float best_slope = 0.0f;
            float best_width = $ctx.grid.dx(i)$;
            for (int k = 0; k < {score_slots}; ++k) scores[k] = 0.0f;

            if (!$ctx.grid.can_out(i)$ && !$ctx.grid.nodata(i)$) {{
                float zi = surface[i];
                float ulp = nextafterf(zi, 1.0e30f) - zi;
                for (int k = 0; k < nk; ++k) {{
                    int j = $ctx.grid.neighbour(i, k)$;
                    if (j == -1) continue;
                    float drop = 0.0f;
                    if (zi > surface[j]) {{
                        drop = zi - surface[j];
                    }} else if (zi == surface[j] && rank[i] > rank[j]) {{
                        drop = ulp * (float)(rank[i] - rank[j]);
                    }}
                    if (drop <= 0.0f) continue;
                    float slope = drop / $ctx.grid.dist(i, k)$;
                    float score = slope * $ctx.grid.width(i, k)$;
                    scores[k] = score;
                    mask |= ({mask_type})(1u << k);
                    sum_score += score;
                    {max_update}
                    if (slope > best_slope) {{
                        best_slope = slope;
                        best_width = $ctx.grid.flow_width(i, k)$;
                    }}
                }}
            }}

            // Rank drops on a flat at 0 are denormal and flush to zero:
            // such a cell splits evenly between its receivers.
            if (mask != 0 && !(sum_score > 0.0f)) {{
                for (int k = 0; k < nk; ++k)
                    if (mask & (1u << k)) scores[k] = 1.0f;
                sum_score = (float)__popc((unsigned int)mask);
                {"max_score = 1.0f;" if quantized_weight else ""}
            }}
            for (int k = 0; k < nk; ++k) {{ {weight_write} }}
            dirs[i] = mask;
            steepest_slope[i] = best_slope;
            flow_width[i] = best_width;
        }}''', domain=n, grid=grid)

    # Do not perturb the conditioned DAG. Only replace its hydraulic
    # diagnostic where neither endpoint was raised/rerouted and the true
    # double-precision surface has a valid downslope link.
    diagnostics = Kernel(f'''extern "C" __global__ void graphflood_filled_diagnostics_f64(
                const double* physical_surface,
                const unsigned char* conditioned,
                const {mask_type}* dirs,
                float* steepest_slope, float* flow_width) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n} || conditioned[i]) return;
            double best_slope = 0.0;
            float best_width = flow_width[i];
            {mask_type} mask = dirs[i];
            int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
            for (int k = 0; k < nk; ++k) {{
                if (!(mask & (1u << k))) continue;
                int j = $ctx.grid.neighbour(i, k)$;
                if (j == -1 || conditioned[j]) continue;
                double slope = (physical_surface[i] - physical_surface[j])
                             / (double)$ctx.grid.dist(i, k)$;
                if (slope > best_slope) {{
                    best_slope = slope;
                    best_width = $ctx.grid.flow_width(i, k)$;
                }}
            }}
            if (best_slope > 0.0) {{
                steepest_slope[i] = (float)best_slope;
                flow_width[i] = best_width;
            }}
        }}''', domain=n, grid=grid)
    generic = make_mfd_topology(
        be, grid, method="cordonnier_rank", n_flat=n, topology=topology,
        quantized_weight=quantized_weight, n_neighbours=slots,
    )
    return (
        dirs_weights, diagnostics,
        generic["indegree_reset"], generic["indegree_count"],
    )

def _topology_factory(be, view, config):
    _cupy_only(be)
    dirs, reset, count = _build_hydraulic_topology(
        be, view["grid"], config["nx"] * config["ny"],
        config["topology"],
        config.get("quantized_weight", False), n_slots(config),
    )
    return (Sequence().add("dirs_weights", dirs)
            .add("indegree_reset", reset).add("indegree_count", count))

def _filled_topology_factory(be, view, config):
    _cupy_only(be)
    dirs, diagnostics, reset, count = _build_filled_hydraulic_topology(
        be, view["grid"], config["nx"] * config["ny"],
        config["topology"],
        config.get("quantized_weight", False), n_slots(config),
    )
    return (Sequence().add("dirs_weights", dirs)
            .add("diagnostics", diagnostics)
            .add("indegree_reset", reset).add("indegree_count", count))

def _carve_topology_factory(be, view, config):
    """MFD on the virtual fill, with physical-or-subgrid hydraulic slope."""
    _cupy_only(be)
    mask_type = direction_mask(n_slots(config))[1]
    n = config["nx"] * config["ny"]
    dirs, diagnostics, reset, count = _build_filled_hydraulic_topology(
        be, view["grid"], n, config["topology"],
        config.get("quantized_weight", False), n_slots(config),
    )
    effective_slope = Kernel(f'''extern "C" __global__ void graphflood_carve_effective_slope(
                const double* physical_surface,
                const {mask_type}* dirs,
                float* steepest_slope, float* flow_width) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n} || $ctx.grid.nodata(i)$
                    || $ctx.grid.can_out(i)$) return;
            {mask_type} mask = dirs[i];
            double best = 0.0;
            float width_best = flow_width[i];
            int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
            for (int k = 0; k < nk; ++k) {{
                if (!(mask & (1u << k))) continue;
                int r = $ctx.grid.neighbour_raw(i, k)$;
                double slope = (physical_surface[i] - physical_surface[r])
                             / (double)$ctx.grid.dist(i, k)$;
                if (slope > best) {{
                    best = slope;
                    width_best = $ctx.grid.flow_width(i, k)$;
                }}
            }}
            steepest_slope[i] = best > 0.0
                ? (float)best
                : fmaxf($ctx.CARVE_SLOPE.get(i)$, 1.0e-12f);
            flow_width[i] = width_best;
        }}''', domain=n, grid=view["grid"])
    return (Sequence().add("dirs_weights", dirs)
            .add("diagnostics", diagnostics)
            .add("effective_slope", effective_slope)
            .add("indegree_reset", reset).add("indegree_count", count))

def _reconstructed_topology_factory(be, view, config):
    """MFD and Manning diagnostics on reconstruct+epsilon potential."""
    _cupy_only(be)
    mask_type = direction_mask(n_slots(config))[1]
    n = config["nx"] * config["ny"]
    topology = make_mfd_topology(
        be, view["grid"], method="surface", n_flat=n,
        topology=config["topology"], n_neighbours=n_slots(config),
        diagonal_partition_correction=config.get("tree") is None,
        quantized_weight=config.get("quantized_weight", False),
    )
    diagnostics = Kernel(f'''extern "C" __global__ void graphflood_reconstruct_diagnostics(
                const float* filled, const float* dist,
                const double* physical_surface,
                const unsigned char* conditioned,
                const {mask_type}* dirs,
                float* steepest_slope, float* flow_width) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            double best_slope = 0.0;
            float best_width = $ctx.grid.dx(i)$;
            {mask_type} mask = dirs[i];
            int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
            for (int k = 0; k < nk; ++k) {{
                if (!(mask & (1u << k))) continue;
                int j = $ctx.grid.neighbour(i, k)$;
                double width = (double)$ctx.grid.width(i, k)$;
                double conditioned_drop = ((double)filled[i]
                                           - (double)filled[j])
                                          + ((double)dist[i]
                                           - (double)dist[j]);
                double drop = conditioned_drop;
                if (!conditioned[i] && !conditioned[j]) {{
                    double physical_drop = physical_surface[i]
                                         - physical_surface[j];
                    if (physical_drop > 0.0) drop = physical_drop;
                }}
                double slope = drop / width;
                if (slope > best_slope) {{
                    best_slope = slope;
                    best_width = (float)width;
                }}
            }}
            steepest_slope[i] = (float)best_slope;
            flow_width[i] = best_width;
        }}''', domain=n, grid=view["grid"])
    return (Sequence()
            .add("dirs_weights", topology["dirs_weights"])
            .add("diagnostics", diagnostics)
            .add("indegree_reset", topology["indegree_reset"])
            .add("indegree_count", topology["indegree_count"]))

TOPOLOGY_NAMES = {"surface": "hydraulic_surface", "dirs": "directions"}
FILLED_TOPOLOGY_NAMES = {"physical_surface": "hydraulic_surface", "conditioned": "is_border",
                         "dirs": "directions"}
CARVE_TOPOLOGY_NAMES = {**FILLED_TOPOLOGY_NAMES, "conditioned": "hydraulic_conditioned",
                        "CARVE_SLOPE": "carve_slope_min"}
RECONSTRUCTED_TOPOLOGY_NAMES = {"filled": "z_prime", "dist": "surface", "mfd_w": "weights",
                                **FILLED_TOPOLOGY_NAMES}

def _frontier_factory(be, _view, config):
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    clear = Kernel('''extern "C" __global__ void graphflood_clear_frontier(
                int* count, unsigned int* barrier) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < 2) count[i] = 0;
            if (i == 0) barrier[0] = 0u;
        }''', domain=2)
    compact = Kernel(f'''extern "C" __global__ void graphflood_compact_frontier(
                const int* indegree, int* frontier, int* count) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n} && indegree[i] == 0) {{
                int p = atomicAdd(&count[0], 1);
                frontier[p] = i;
            }}
        }}''', domain=n)
    return Sequence().add("clear", clear).add("compact", compact)


FRONTIER_NAMES = {"count": "mfd_count", "barrier": "mfd_barrier", "frontier": "mfd_frontier0"}

def _accumulation_factory(be, view, config):
    _cupy_only(be)
    n = config["nx"] * config["ny"]
    q_init = Kernel(f'''extern "C" __global__ void graphflood_q_init(float* Qi) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            float dx = $ctx.grid.dx(i)$;
            Qi[i] = $ctx.grid.nodata(i)$ ? 0.0f
                : $ctx.PRECIPITATION.get(i)$ * dx * dx;
        }}''', domain=n, grid=view["grid"])
    accum = make_accumulation(
        be, view["grid"], method="persistent_mfd", n_flat=n,
        n_neighbours=n_slots(config),
        quantized_weight=config.get("quantized_weight", False),
    )["accum"]
    return Sequence().add("q_init", q_init).add("accum", accum)


ACCUMULATION_NAMES = {"frontier0": "mfd_frontier0", "frontier1": "mfd_frontier1", "count": "mfd_count",
                      "barrier": "mfd_barrier", "dirs": "directions", "mfd_w": "weights", "accum": "Qi"}
