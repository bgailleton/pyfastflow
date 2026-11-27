"""CUDA templates for flow receivers."""

from ..core import new_uid
from ..core.model import Helper, Kernel


def build_distance_slope_helpers(grid, *, topology: str, diagonal_partition_correction: bool):
    """
    dist_from_k_corrected/dist_between_nodes_corrected/slope_from_values_k/
    slope_between_nodes for the cupy backend - see
    _closure_receivers.py's own (identical structure, CUDA text instead of
    python defs).

    Returns {name: Helper}.

    """
    d8 = topology == "D8"
    correct = diagonal_partition_correction and d8
    t = f"fr{new_uid()}"

    if correct:
        dist_from_k_corrected = Helper(f"""
__device__ float {t}_dist_from_k_corrected(int i, int k) {{
    float d = $ctx.grid.dist(i, k)$;
    if (k == 0 || k == 2 || k == 5 || k == 7) {{
        d = d / 1.4142135623730951f;
    }}
    return d;
}}
""", grid=grid)
        dist_between_nodes_corrected = Helper(f"""
__device__ float {t}_dist_between_nodes_corrected(int i, int j) {{
    float d = $ctx.grid.dist_between_nodes(i, j)$;
    if (d > $ctx.grid.DX.get(0)$ * 1.1f) {{
        d = d / 1.4142135623730951f;
    }}
    return d;
}}
""", grid=grid)
    else:
        dist_from_k_corrected = Helper(f"__device__ float {t}_dist_from_k_corrected(int i, int k) {{ return $ctx.grid.dist(i, k)$; }}", grid=grid)
        dist_between_nodes_corrected = Helper(f"__device__ float {t}_dist_between_nodes_corrected(int i, int j) {{ return $ctx.grid.dist_between_nodes(i, j)$; }}", grid=grid)

    slope_from_values_k = Helper(f"""
__device__ float {t}_slope_from_values_k(int i, float zi, float hi, float zj, float hj, int k) {{
    return ((zi - zj) + (hi - hj)) / $ctx.dist_from_k_corrected(i, k)$;
}}
""", dist_from_k_corrected=dist_from_k_corrected)
    slope_between_nodes = Helper(f"""
__device__ float {t}_slope_between_nodes(float vi, float vj, int i, int j) {{
    return (vi - vj) / $ctx.dist_between_nodes_corrected(i, j)$;
}}
""", dist_between_nodes_corrected=dist_between_nodes_corrected)

    return {
        "dist_from_k_corrected": dist_from_k_corrected,
        "dist_between_nodes_corrected": dist_between_nodes_corrected,
        "slope_from_values_k": slope_from_values_k,
        "slope_between_nodes": slope_between_nodes,
    }


def build_rand_unit(hash_u32):
    """
    rand_unit(i, k) ``Helper``, reading its own parameter `SEED` and with
    the caller-supplied `hash_u32` (../noise's public hash helper) as a part
    rather than a private copy - see _closure_receivers.py's own docstring.

    """
    t = f"fr{new_uid()}"
    return (
        Helper(f"""
__device__ float {t}_rand_unit(int i, int k) {{
    unsigned int key = (unsigned int)$ctx.SEED.get(0)$;
    key ^= (unsigned int)i * 374761393u;
    key ^= (unsigned int)k * 668265263u;
    unsigned int hashed = $ctx.hash_u32(key)$;
    return (float)hashed / 4294967296.0f;
}}
""", hash_u32=hash_u32)
    )


def build_receivers(
    *,
    grid,
    hash_u32,
    mode: str,
    topology: str,
    diagonal_partition_correction: bool,
    h_aware: bool,
):
    """
    Build one cupy `receivers` ``Kernel`` plus the distance/slope (and,
    for mode="stochastic", rand_unit) ``Helper`` recipes it is made of - see
    _closure_receivers.py's build_receivers (identical structure and
    sharing).

    Parameters
    ----------
    grid : Group
    hash_u32 : Helper
        Required for randomized modes.
    mode : str
        "steepest", "stochastic", or "slope_weighted_fixed".
    topology : str
        "D4" or "D8".
    diagonal_partition_correction : bool
    h_aware : bool

    Returns
    -------
    dict
        {name: Helper/Kernel}.

    """
    out = build_distance_slope_helpers(grid, topology=topology, diagonal_partition_correction=diagonal_partition_correction)
    slope = out["slope_from_values_k"]

    if mode in ("stochastic", "slope_weighted_fixed"):
        rand_unit = build_rand_unit(hash_u32)
        out["rand_unit"] = rand_unit
    if mode == "stochastic":
        stochastic_insert = """
                        if (tsr > 0.0f) {
                            tsr = $ctx.rand_unit(i, k)$ * sqrtf(tsr);
                        }"""
    else:
        stochastic_insert = ""

    t = f"fr{new_uid()}"
    if h_aware:
        args = "const float* z, const float* h, int* rec"
        slope_call = "$ctx.slope(i, z[i], h[i], z[j], h[j], k)$"
    else:
        args = "const float* z, int* rec"
        slope_call = "$ctx.slope(i, z[i], 0.0f, z[j], 0.0f, k)$"

    if mode == "slope_weighted_fixed":
        selection = f"""
    float total = 0.0f;
    int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
    for (int k = 0; k < nk; ++k) {{
        int j = $ctx.grid.neighbour(i, k)$;
        if (j != -1) total += fmaxf({slope_call}, 0.0f);
    }}
    if (total <= 0.0f) {{ rec[i] = i; return; }}
    float draw = $ctx.rand_unit(i, 0)$ * total;
    int selected = i;
    for (int k = 0; k < nk; ++k) {{
        int j = $ctx.grid.neighbour(i, k)$;
        if (j == -1) continue;
        float weight = fmaxf({slope_call}, 0.0f);
        if (weight <= 0.0f) continue;
        selected = j;
        if (draw < weight) break;
        draw -= weight;
    }}
    rec[i] = selected;
"""
    else:
        selection = f"""
    int r = i;
    float sr = 0.0f;
    int nk = $ctx.grid.N_NEIGHBOURS.get(0)$;
    for (int k = 0; k < nk; k++) {{
        int j = $ctx.grid.neighbour(i, k)$;
        int valid = j != -1;
        float tsr = -1.0f;
        if (valid) {{
            tsr = {slope_call};{stochastic_insert}
        }}
        int better = valid && (tsr > sr);
        sr = better ? tsr : sr;
        r = better ? j : r;
    }}
    rec[i] = r;
"""

    body = f"""
extern "C" __global__ void {t}_receivers({args}) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = $ctx.grid.n()$;
    if (i >= n) return;

    if ($ctx.grid.can_out(i)$) {{
        rec[i] = i;
        return;
    }}

{selection}
}}
"""

    parts = {"rand_unit": out["rand_unit"]} if mode in ("stochastic", "slope_weighted_fixed") else {}
    out["receivers"] = Kernel(body, domain="z", grid=grid, slope=slope, **parts)
    return out
