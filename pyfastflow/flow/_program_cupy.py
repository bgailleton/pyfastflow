"""Shared CuPy model steps: a no-op and reconstruction with epsilon distance.

Author: B.G (11/2026)
"""

from pyfastflow.core.context.errors import ArgumentError
import math

from pyfastflow.core import Backend
from pyfastflow.flow import make_fill_reconstruct, relax_passes
from pyfastflow.flow._cupy_reconstruct_epsilon import build_hops_init, build_hops_jump
from pyfastflow.core.model import Kernel, Sequence

BLOCK = 256


def _cupy_only(be: Backend) -> None:
    if be.name != "cupy":
        raise ArgumentError(f"this program is cupy-only, got {be.name!r}")

def once(name, recipe, **rename):
    """A one-step Sequence: added at several places with the same names, it compiles once."""
    return Sequence().add(name, recipe, **rename)


def noop():
    """A Sequence doing nothing (a ``none`` choice of a model step)."""
    return Sequence().host("noop", lambda ns: None)


def _reconstruct_epsilon_factory(be, view, config):
    """Reconstruction, epsilon distance and parent-to-rec as one Sequence.

    It reads the grid group, ``pass_index``, ``active``, ``z``, ``filled``,
    ``parent``, ``frontier``, ``counters``, ``queued_gen``, ``rec`` and the
    ping-pong pairs ``epsilon_distance`` / ``epsilon_distance_work`` and
    ``epsilon_ancestor`` / ``epsilon_ancestor_work``.
    """
    _cupy_only(be)
    nx, ny = config["nx"], config["ny"]
    n = nx * ny
    max_passes = 4 * max(nx, ny)
    if n < max_passes + 2:
        raise ArgumentError("reconstruct_epsilon requires nx*ny >= 4*max(nx, ny)+2")

    deps = make_fill_reconstruct(be, view["grid"], nx=nx, ny=ny)
    reset = Kernel(f'''extern "C" __global__ void reset_reconstruct(
            int* counters, int* queued_gen) {{
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= {n}) return;
        counters[i] = 0;
        queued_gen[i] = -1;
    }}''', domain=n)
    copy_parent = Kernel(f'''extern "C" __global__ void copy_parent(
            const int* parent, int* rec) {{
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < {n}) rec[i] = parent[i];
    }}''', domain=n)
    hops_init = build_hops_init(n_flat=n)
    hops_jump = build_hops_jump(n_flat=n)
    hops_rounds = math.ceil(math.log2(max(2, n))) + 1
    if hops_rounds % 2: hops_rounds += 1

    dist, anc = ("epsilon_distance", "epsilon_distance_work"), ("epsilon_ancestor", "epsilon_ancestor_work")
    hops = (Sequence()
            .add("hops_forward", hops_jump, dist_in=dist[0], dist_out=dist[1], anc_in=anc[0], anc_out=anc[1])
            .add("hops_backward", hops_jump, dist_in=dist[1], dist_out=dist[0], anc_in=anc[1], anc_out=anc[0]))
    seq = Sequence().add("reset", reset)
    for name in ("init_filled", "sweep_row_lr", "sweep_row_rl", "sweep_col_tb", "sweep_col_bt", "frontier_init"):
        seq.add(name, deps[name])
    return (seq.host("zero_pass", lambda ns: ns.pass_index.set(0))
            .loop("relax", relax_passes(deps["relax"]), max_passes, until=lambda ns: int(ns.active.read()) == 0)
            .add("hops_init", hops_init, dist=dist[0], anc=anc[0])
            .loop("hops", hops, hops_rounds // 2)
            .add("copy_parent", copy_parent))
