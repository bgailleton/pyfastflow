"""Implicit, conservative bare-surface hillslope diffusion for GOLEM."""

from pyfastflow.core.context.errors import ArgumentError
from pyfastflow.core.model import Kernel, Sequence
from pyfastflow.flow._program_cupy import _cupy_only, noop, once


def hillslope_factory(be, view, config):
    """Build Jacobi iterations for ``z_t - dt div(D grad z_t) = z_0``.

    Face diffusivity is the arithmetic mean of the adjacent fields, making
    the discrete internal flux antisymmetric.  Therefore the operator
    conserves volume on a closed active domain; fixed outlet cells are the
    only permitted external source/sink. On a raster the weight of a link is
    ``1 / length**2``, over all its neighbours. On a tree it is
    ``width / (length * area)``, over the slots sharing a face.
    """
    _cupy_only(be)
    n = int(config["nx"]) * int(config["ny"])
    iterations = int(config["diffusion_iterations"])
    if iterations < 0:
        raise ArgumentError("diffusion_iterations must be non-negative")
    if iterations == 0:
        return noop()

    initialize = Kernel(f'''extern "C" __global__ void golem_diffusion_initialize(
                const float* z, float* z0, float* guess) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= {n}) return;
            z0[i] = z[i];
            guess[i] = z[i];
        }}''', domain=n)

    tree = config["tree"]
    if tree is None:
        nk, weight = "$ctx.grid.N_NEIGHBOURS.get(0)$", "1.0f / (length * length)"
    else:
        nk, weight = str(tree.n_face_slots), "$ctx.grid.width(i, k)$ / (length * $ctx.grid.area(i)$)"

    def relax(name, src, dst):
        return Kernel(f'''extern "C" __global__ void golem_diffusion_{name}(
                    const float* z0, const float* src, float* dst) {{
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i >= {n}) return;
                if (!$ctx.grid.is_active(i)$ || $ctx.grid.can_out(i)$) {{
                    dst[i] = z0[i];
                    return;
                }}
                float di = fmaxf($ctx.DIFFUSIVITY.get(i)$, 0.0f);
                float dt = fmaxf($ctx.DT.get(i)$, 0.0f);
                float numerator = z0[i];
                float denominator = 1.0f;
                int nk = {nk};
                for (int k = 0; k < nk; ++k) {{
                    int j = $ctx.grid.neighbour(i, k)$;
                    if (j == -1) continue;
                    float dj = fmaxf($ctx.DIFFUSIVITY.get(j)$, 0.0f);
                    float length = $ctx.grid.dist(i, k)$;
                    float a = dt * 0.5f * (di + dj) * {weight};
                    numerator += a * src[j];
                    denominator += a;
                }}
                dst[i] = numerator / denominator;
            }}''', domain=n, grid=view["grid"])

    forward = relax("forward", "a", "b")
    backward = relax("backward", "b", "a")
    finish_from_a = Kernel(f'''extern "C" __global__ void golem_diffusion_finish_a(
                const float* a, float* z) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n}) z[i] = a[i];
        }}''', domain=n)
    finish_from_b = Kernel(f'''extern "C" __global__ void golem_diffusion_finish_b(
                const float* b, float* z) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n}) z[i] = b[i];
        }}''', domain=n)

    forward, backward = once("forward", forward, src="a", dst="b"), once("backward", backward, src="b", dst="a")
    sequence = Sequence().add("initialize", initialize)
    for k in range(iterations // 2):
        sequence.add(f"forward_{k}", forward).add(f"backward_{k}", backward)
    if iterations % 2:
        sequence.add("forward", forward).add("finish_b", finish_from_b)
    else:
        sequence.add("finish_a", finish_from_a)
    return sequence


#: Names :func:`hillslope_factory` reads, by the Golem models' data and parameters.
HILLSLOPE_NAMES = {"z0": "diffusion_z0", "guess": "diffusion_a", "a": "diffusion_a", "b": "diffusion_b",
                   "DIFFUSIVITY": "hillslope_diffusivity", "DT": "dt"}