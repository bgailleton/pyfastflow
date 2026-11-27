"""CUDA Voronoi-grid helper templates for CuPy.

Slots are edge colours: a link holds the same slot seen from both of its cells,
and a cell holds at most one link per slot. ``SLOTS`` is the per-cell bitmask of
used slots, and a cell's links are stored by increasing slot.

Author: B.G (11/2026)
"""

from ..core import new_uid
from ..core.model import Helper

NODATA_BIT = 2


def build_group(group, *, nodata):
    """Add the CuPy Voronoi helpers to the parts mapping ``group``."""
    t = f"pf{new_uid()}"

    n_cells = Helper(f"__device__ int {t}_n() {{ return $ctx.CAPACITY.get(0)$; }}")
    n_leaves = Helper(f"__device__ int {t}_n_leaves() {{ return $ctx.N.get(0)$; }}")
    level = Helper(f"__device__ int {t}_level(int i) {{ return $ctx.LEVEL.get(i)$; }}")
    reverse = Helper(f"__device__ int {t}_reverse(int k) {{ return k; }}")

    link = Helper(f"""
__device__ int {t}_link(int i, int k) {{
    unsigned int m = $ctx.SLOTS.get(i)$;
    unsigned int bit = 1u << k;
    if (!(m & bit)) return -1;
    return $ctx.PTR.get(i)$ + __popc(m & (bit - 1u));
}}
""")
    neighbour_raw = Helper(f"""
__device__ int {t}_neighbour_raw(int i, int k) {{
    int p = $ctx.link(i, k)$;
    return p < 0 ? -1 : $ctx.ADJ.get(p)$;
}}
""", link=link)
    if nodata:
        neighbour = Helper(f"""
__device__ int {t}_neighbour(int i, int k) {{
    int j = $ctx.neighbour_raw(i, k)$;
    if (j < 0) return -1;
    int fi = $ctx.FLAGS.get(i)$;
    int fj = $ctx.FLAGS.get(j)$;
    return ((fi | fj) & {NODATA_BIT}) ? -1 : j;
}}
""", neighbour_raw=neighbour_raw)
    else:
        neighbour = Helper(f"__device__ int {t}_neighbour(int i, int k) {{ return $ctx.neighbour_raw(i, k)$; }}", neighbour_raw=neighbour_raw)

    nbr_begin = Helper(f"__device__ int {t}_nbr_begin(int i) {{ return $ctx.PTR.get(i)$; }}")
    nbr_end = Helper(f"__device__ int {t}_nbr_end(int i) {{ return $ctx.PTR.get(i + 1)$; }}")
    nbr_at = Helper(f"__device__ int {t}_nbr_at(int p) {{ return $ctx.ADJ.get(p)$; }}")
    nbr_dist = Helper(f"__device__ float {t}_nbr_dist(int p) {{ return $ctx.DX0.get(0)$ * $ctx.DIST.get(p)$; }}")
    nbr_width = Helper(f"__device__ float {t}_nbr_width(int p) {{ return $ctx.DX0.get(0)$ * $ctx.WIDTH.get(p)$; }}")

    nbr_nx = Helper(f"__device__ float {t}_nbr_nx(int p) {{ return $ctx.NX.get(p)$; }}")
    nbr_ny = Helper(f"__device__ float {t}_nbr_ny(int p) {{ return $ctx.NY.get(p)$; }}")
    nbr_mx = Helper(f"__device__ float {t}_nbr_mx(int p) {{ return $ctx.DX0.get(0)$ * $ctx.MX.get(p)$; }}")
    nbr_my = Helper(f"__device__ float {t}_nbr_my(int p) {{ return $ctx.DX0.get(0)$ * $ctx.MY.get(p)$; }}")
    border = Helper(f"__device__ float {t}_border(int i) {{ return $ctx.DX0.get(0)$ * $ctx.BORDER.get(i)$; }}")
    scale = Helper(f"__device__ float {t}_scale(int i) {{ return $ctx.DX0.get(0)$ * $ctx.SCALE.get(i)$; }}")
    reach = Helper(f"__device__ float {t}_reach(int i) {{ return $ctx.DX0.get(0)$ * $ctx.REACH.get(i)$; }}")

    is_active = Helper(f"__device__ int {t}_is_active(int i) {{ return ($ctx.FLAGS.get(i)$ & {NODATA_BIT}) ? 0 : 1; }}")
    nodata_fn = Helper(f"__device__ int {t}_nodata(int i) {{ return ($ctx.FLAGS.get(i)$ & {NODATA_BIT}) ? 1 : 0; }}")
    can_out = Helper(f"__device__ int {t}_can_out(int i) {{ return ($ctx.FLAGS.get(i)$ & 1) ? 1 : 0; }}")

    area = Helper(f"""
__device__ float {t}_area(int i) {{
    float d = $ctx.DX0.get(0)$;
    return d * d * $ctx.AREA.get(i)$;
}}
""")
    dx = Helper(f"__device__ float {t}_dx(int i) {{ return $ctx.DX0.get(0)$ * sqrtf($ctx.AREA.get(i)$); }}")
    cx = Helper(f"__device__ float {t}_cx(int i) {{ return $ctx.DX0.get(0)$ * ((float)$ctx.X.get(i)$ + $ctx.OX.get(i)$); }}")
    cy = Helper(f"__device__ float {t}_cy(int i) {{ return $ctx.DX0.get(0)$ * ((float)$ctx.Y.get(i)$ + $ctx.OY.get(i)$); }}")

    dist = Helper(f"""
__device__ float {t}_dist(int i, int k) {{
    int p = $ctx.link(i, k)$;
    return p < 0 ? $ctx.dx(i)$ : $ctx.nbr_dist(p)$;
}}
""", link=link, dx=dx, nbr_dist=nbr_dist)
    width = Helper(f"""
__device__ float {t}_width(int i, int k) {{
    int p = $ctx.link(i, k)$;
    return p < 0 ? $ctx.dx(i)$ : $ctx.nbr_width(p)$;
}}
""", link=link, dx=dx, nbr_width=nbr_width)
    dist_between = Helper(f"""
__device__ float {t}_dist_between(int i, int j) {{
    if (j < 0) return -1.0f;
    int end = $ctx.PTR.get(i + 1)$;
    for (int p = $ctx.PTR.get(i)$; p < end; ++p) {{
        if ($ctx.ADJ.get(p)$ == j) return $ctx.nbr_dist(p)$;
    }}
    return -1.0f;
}}
""", nbr_dist=nbr_dist)
    neighbour_and_distance = Helper(f"""
__device__ void {t}_neighbour_and_distance(int i, int k, int* j_out, float* d_out) {{
    int j = $ctx.neighbour(i, k)$;
    float d = -1.0f;
    if (j != -1) {{
        int p = $ctx.link(i, k)$;
        d = $ctx.nbr_dist(p)$;
    }}
    *j_out = j;
    *d_out = d;
}}
""", neighbour=neighbour, link=link, nbr_dist=nbr_dist)

    group["n"] = n_cells
    group["n_leaves"] = n_leaves
    group["level"] = level
    group["reverse"] = reverse
    group["neighbour_raw"] = neighbour_raw
    group["neighbour"] = neighbour
    group["nbr_begin"] = nbr_begin
    group["nbr_end"] = nbr_end
    group["nbr_at"] = nbr_at
    group["nbr_dist"] = nbr_dist
    group["nbr_width"] = nbr_width
    group["nbr_nx"] = nbr_nx
    group["nbr_ny"] = nbr_ny
    group["nbr_mx"] = nbr_mx
    group["nbr_my"] = nbr_my
    group["border"] = border
    group["scale"] = scale
    group["reach"] = reach
    group["is_active"] = is_active
    group["nodata"] = nodata_fn
    group["can_out"] = can_out
    group["dx"] = dx
    group["area"] = area
    group["cx"] = cx
    group["cy"] = cy
    group["dist"] = dist
    group["width"] = width
    group["flow_width"] = width
    group["dist_between_nodes"] = dist_between
    group["neighbour_and_distance"] = neighbour_and_distance
