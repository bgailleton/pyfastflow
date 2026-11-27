"""Conditioning, topology and accumulation steps of MFDFlowProgram.

Author: B.G (11/2026)
"""

from pyfastflow.core.model import Kernel, Sequence
from pyfastflow.flow import (
    make_accumulation, make_depression_solver, make_depressions,
    make_mfd_topology, make_receivers,
)
from pyfastflow.flow._program_cupy import _cupy_only, _reconstruct_epsilon_factory, noop

#: Names of the MFD steps in MFDFlowProgram.
ALIAS = {
    "ancestor": "rank_ancestor", "ancestor_alt": "rank_ancestor_alt", "filled_alt": "z_prime",
    "dist": "epsilon_distance", "dirs": "directions", "mfd_w": "weights",
    "SOURCE": "source", "accum": "drainage", "frontier0": "mfd_frontier0",
    "frontier1": "mfd_frontier1", "count": "mfd_count", "barrier": "mfd_barrier",
}


def _topology(config):
    tree = config.get("tree")
    return "D8" if tree is None else tree.topology


def _slots(config):
    tree = config.get("tree")
    return 8 if tree is None else tree.n_neighbours


def _mfd(be, view, config, method):
    """make_mfd_topology for the model: a raster corrects its diagonals, a tree weighs by face length."""
    _cupy_only(be)
    raster = config.get("tree") is None
    return make_mfd_topology(
        be, view["grid"], method=method, n_flat=config["nx"] * config["ny"],
        topology=_topology(config), diagonal_partition_correction=raster,
        n_neighbours=_slots(config), width_weighted=not raster,
        quantized_weight=config["quantized_weight"])


def route_factory(be, view, config):
    _cupy_only(be)
    return make_receivers(be, view["grid"], topology=_topology(config), mode="steepest")["receivers"]


def snapshot_factory(be, view, config):
    return _mfd(be, view, config, "cordonnier_rank")["snapshot_receivers"]


def rank_factory(be, view, config):
    return _mfd(be, view, config, "cordonnier_rank")["receiver_rank"]


def fill_factory(be, view, config):
    return _mfd(be, view, config, "cordonnier_fill")["receiver_fill"]


def resolve_factory(be, view, config):
    minima = config["local_minima"]
    if minima == "none":
        return noop()
    if minima == "reconstruct_epsilon":
        return _reconstruct_epsilon_factory(be, view, config)
    _cupy_only(be)
    deps = make_depressions(be, view["grid"], method="optimized", reroute="carve",
                            n_flat=config["nx"] * config["ny"])
    return make_depression_solver(be, deps, method="optimized", reroute="carve")


def prepare_factory(be, view, config):
    minima = config["local_minima"]
    if minima == "cordonnier_carve":
        return rank_factory(be, view, config)
    if minima == "fill_cordonnier":
        return fill_factory(be, view, config)
    return noop()


def topology_factory(be, view, config):
    """The topology of ``local_minima``: on ``z`` (none), ``filled`` (reconstruction, fill) or ranked."""
    minima = config["local_minima"]
    method = {"none": "surface", "reconstruct_epsilon": "surface",
              "cordonnier_carve": "cordonnier_rank", "fill_cordonnier": "cordonnier_fill"}[minima]
    topology = _mfd(be, view, config, method)
    seq = Sequence()
    if minima == "none":
        n = config["nx"] * config["ny"]
        seq.add("clear_distance", Kernel(f'''extern "C" __global__ void clear_flat_distance(float* dist) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < {n}) dist[i] = 0.0f;
        }}''', domain=n))
        seq.add("dirs_weights", topology["dirs_weights"], filled="z")
    else:
        seq.add("dirs_weights", topology["dirs_weights"])
    return seq.add("indegree_reset", topology["indegree_reset"]).add("indegree_count", topology["indegree_count"])


def accumulation_factory(be, view, config):
    _cupy_only(be)
    parts = make_accumulation(be, view["grid"], method="persistent_mfd", n_flat=config["nx"] * config["ny"],
                              n_neighbours=_slots(config), quantized_weight=config["quantized_weight"])

    def prepare_frontier(ns):
        from pyfastflow.flow._cupy_mfd_accum import init_frontier_mfd

        ns.count.array[0] = init_frontier_mfd(ns.indegree.array, ns.frontier0.array)
        ns.count.array[1] = 0
        ns.barrier.array[0] = 0

    return (Sequence().add("q_init", parts["q_init"]).host("prepare_frontier", prepare_frontier)
            .add("accum", parts["accum"]))
