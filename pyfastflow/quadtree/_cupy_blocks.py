"""CUDA quadtree-helper templates for CuPy.

Author: B.G (11/2026)
"""

import math

from ..core import new_uid
from ..core.model import Helper

_SQRT2 = math.sqrt(2.0)
_FINE_FACE = math.sqrt(2.5)
_FINE_CORNER = 1.5 * _SQRT2
NODATA_BIT = 2


def build_group(group, *, topology, nodata):
    """Add the CuPy quadtree helpers to the parts mapping ``group``."""
    t = f"pf{new_uid()}"
    d8 = topology == "D8"
    corner = "(k == 0 || k == 3 || k == 8 || k == 11)" if d8 else "0"

    n_cells = Helper(f"__device__ int {t}_n() {{ return $ctx.CAPACITY.get(0)$; }}")
    n_leaves = Helper(f"__device__ int {t}_n_leaves() {{ return $ctx.N.get(0)$; }}")
    level = Helper(f"__device__ int {t}_level(int i) {{ return $ctx.LEVEL.get(i)$; }}")
    reverse = Helper(f"__device__ int {t}_reverse(int k) {{ return $ctx.N_NEIGHBOURS.get(0)$ - 1 - k; }}")

    neighbour_raw = Helper(f"""
__device__ int {t}_neighbour_raw(int i, int k) {{
    unsigned int m = $ctx.SLOTS.get(i)$;
    unsigned int bit = 1u << k;
    if (!(m & bit)) return -1;
    int p = $ctx.PTR.get(i)$ + __popc(m & (bit - 1u));
    return $ctx.ADJ.get(p)$;
}}
""")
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

    is_active = Helper(f"__device__ int {t}_is_active(int i) {{ return ($ctx.FLAGS.get(i)$ & {NODATA_BIT}) ? 0 : 1; }}")
    nodata_fn = Helper(f"__device__ int {t}_nodata(int i) {{ return ($ctx.FLAGS.get(i)$ & {NODATA_BIT}) ? 1 : 0; }}")
    can_out = Helper(f"__device__ int {t}_can_out(int i) {{ return ($ctx.FLAGS.get(i)$ & 1) ? 1 : 0; }}")

    dx = Helper(f"""
__device__ float {t}_dx(int i) {{
    int l = $ctx.LEVEL.get(i)$;
    return $ctx.DX0.get(0)$ * (float)(1 << l);
}}
""")
    area = Helper(f"""
__device__ float {t}_area(int i) {{
    float d = $ctx.dx(i)$;
    return d * d;
}}
""", dx=dx)
    cx = Helper(f"""
__device__ float {t}_cx(int i) {{
    int l = $ctx.LEVEL.get(i)$;
    return $ctx.DX0.get(0)$ * ((float)$ctx.X.get(i)$ + 0.5f * (float)(1 << l));
}}
""")
    cy = Helper(f"""
__device__ float {t}_cy(int i) {{
    int l = $ctx.LEVEL.get(i)$;
    return $ctx.DX0.get(0)$ * ((float)$ctx.Y.get(i)$ + 0.5f * (float)(1 << l));
}}
""")

    link_dist = Helper(f"""
__device__ float {t}_link_dist(int i, int j, int k) {{
    int li = $ctx.LEVEL.get(i)$;
    int lj = $ctx.LEVEL.get(j)$;
    float d = $ctx.DX0.get(0)$ * (float)(1 << (li < lj ? li : lj));
    int corner = {corner};
    if (li == lj) return corner ? d * {_SQRT2}f : d;
    return d * (corner ? {_FINE_CORNER}f : {_FINE_FACE}f);
}}
""")
    dist = Helper(f"""
__device__ float {t}_dist(int i, int k) {{
    int j = $ctx.neighbour_raw(i, k)$;
    if (j < 0) return $ctx.dx(i)$;
    return $ctx.link_dist(i, j, k)$;
}}
""", neighbour_raw=neighbour_raw, dx=dx, link_dist=link_dist)
    width = Helper(f"""
__device__ float {t}_width(int i, int k) {{
    int j = $ctx.neighbour_raw(i, k)$;
    int li = $ctx.LEVEL.get(i)$;
    int lj = li;
    if (j >= 0) lj = $ctx.LEVEL.get(j)$;
    float d = $ctx.DX0.get(0)$ * (float)(1 << (li < lj ? li : lj));
    return {corner} ? d * {_SQRT2}f : d;
}}
""", neighbour_raw=neighbour_raw)
    flow_width = Helper(f"""
__device__ float {t}_flow_width(int i, int k) {{
    float d = $ctx.dx(i)$;
    return {corner} ? d * {_SQRT2}f : d;
}}
""", dx=dx)
    dist_between = Helper(f"""
__device__ float {t}_dist_between(int i, int j) {{
    if (j < 0) return -1.0f;
    unsigned int m = $ctx.SLOTS.get(i)$;
    int p = $ctx.PTR.get(i)$;
    while (m) {{
        if ($ctx.ADJ.get(p)$ == j) return $ctx.link_dist(i, j, __ffs((int)m) - 1)$;
        m &= m - 1u;
        ++p;
    }}
    return -1.0f;
}}
""", link_dist=link_dist)
    neighbour_and_distance = Helper(f"""
__device__ void {t}_neighbour_and_distance(int i, int k, int* j_out, float* d_out) {{
    int j = $ctx.neighbour(i, k)$;
    float d = -1.0f;
    if (j != -1) d = $ctx.link_dist(i, j, k)$;
    *j_out = j;
    *d_out = d;
}}
""", neighbour=neighbour, link_dist=link_dist)

    group["n"] = n_cells
    group["n_leaves"] = n_leaves
    group["level"] = level
    group["reverse"] = reverse
    group["neighbour_raw"] = neighbour_raw
    group["neighbour"] = neighbour
    group["nbr_begin"] = nbr_begin
    group["nbr_end"] = nbr_end
    group["nbr_at"] = nbr_at
    group["is_active"] = is_active
    group["nodata"] = nodata_fn
    group["can_out"] = can_out
    group["dx"] = dx
    group["area"] = area
    group["cx"] = cx
    group["cy"] = cy
    group["dist"] = dist
    group["width"] = width
    group["flow_width"] = flow_width
    group["dist_between_nodes"] = dist_between
    group["neighbour_and_distance"] = neighbour_and_distance
