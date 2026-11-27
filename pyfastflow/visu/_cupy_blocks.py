"""CUDA hillshade templates for CuPy."""

from ..core import new_uid
from ..core.model import Helper, Kernel


def build_group(group, *, grid, k_top, k_left, k_right, k_bottom):
    """Add the CuPy hillshade helpers to the parts mapping ``group``."""
    t = f"pf{new_uid()}"

    grad_x = Helper(f"""
__device__ float {t}_gradient_x(const float* z, int i) {{
    int zl = $ctx.GRID.neighbour(i, {k_left})$;
    int zr = $ctx.GRID.neighbour(i, {k_right})$;
    float left_val = (zl != -1) ? z[zl] : z[i];
    float right_val = (zr != -1) ? z[zr] : z[i];
    return (right_val - left_val) / (2.0f * $ctx.GRID.DX.get(0)$);
}}
""", GRID=grid)
    grad_y = Helper(f"""
__device__ float {t}_gradient_y(const float* z, int i) {{
    int zt = $ctx.GRID.neighbour(i, {k_top})$;
    int zb = $ctx.GRID.neighbour(i, {k_bottom})$;
    float top_val = (zt != -1) ? z[zt] : z[i];
    float bottom_val = (zb != -1) ? z[zb] : z[i];
    return (bottom_val - top_val) / (2.0f * $ctx.GRID.DX.get(0)$);
}}
""", GRID=grid)
    at = Helper(f"""
__device__ float {t}_at(const float* z, int i) {{
    float dzdx = $ctx.grad_x(z, i)$ * $ctx.ZFACTOR.get(0)$;
    float dzdy = $ctx.grad_y(z, i)$ * $ctx.ZFACTOR.get(0)$;

    float slope_rad = atan2f(sqrtf(dzdx * dzdx + dzdy * dzdy), 1.0f);
    float azimuth_rad = $ctx.AZIMUTH.get(0)$ * 0.017453292519943295f;
    float zenith_rad = 1.5707963267948966f - $ctx.ALTITUDE.get(0)$ * 0.017453292519943295f;

    float aspect_rad = 0.0f;
    if (dzdx != 0.0f || dzdy != 0.0f) {{
        aspect_rad = 1.5707963267948966f - atan2f(dzdy, dzdx);
        if (aspect_rad < 0.0f) aspect_rad += 6.283185307179586f;
    }}

    float hillshade_value = cosf(zenith_rad) * cosf(slope_rad)
        + sinf(zenith_rad) * sinf(slope_rad) * cosf(azimuth_rad - aspect_rad);
    return fmaxf(0.0f, fminf(1.0f, hillshade_value));
}}
""", grad_x=grad_x, grad_y=grad_y)
    group["at"] = at


def build_kernel(hillshade_group):
    """
    The standalone `hillshade` ``Kernel`` for the cupy backend - see
    __init__.py's own `make_hillshade_kernel`. It launches over `z` and
    reads the node count as ``NX * NY`` of the group ``hillshade``.

    """
    t = f"pf{new_uid()}"
    template = f"""
extern "C" __global__ void {t}_hillshade(const float* z, float* out) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= $ctx.hillshade.NX.get(0)$ * $ctx.hillshade.NY.get(0)$) return;
    out[i] = $ctx.hillshade.at(z, i)$;
}}
"""
    return Kernel(template, domain="z", hillshade=hillshade_group)
