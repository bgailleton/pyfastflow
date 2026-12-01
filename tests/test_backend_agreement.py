"""
Tier 3: the two template sets agree. Every feature written both as a python
def (Taichi / Quadrants) and as CUDA text (cupy) is run on each backend
present on one small input, and the outputs are compared to those of the
first backend, exactly:

  grid      every helper a kernel reads per node (neighbour, dist, can_out,
            is_active, is_on_edge, nodata, which_edge, area) over D4 / D8 and
            the four boundaries, with a nodata blob and an outlet mask;
  noise     white and Perlin ``at(i)``;
  ops       bitpack pack / unpack, ``atan`` / ``nextafter``, the slope
            helpers, ``make_scan`` inclusive sum and compaction;
  visu      the hillshade kernel;
  flow      steepest and stochastic receivers, depression resolution
            (vanilla / optimized x carve / jump), fill-reconstruct (filled
            exactly; the parent graph, which depends on the order of the
            atomic frontier updates on Taichi / Quadrants, checked valid on
            each backend), accumulation (rake_compress, pointer_jump_push,
            atomic) with ``SOURCE = 1`` (integer sums are exact in f32).

Author: B.G (11/2026)
"""

import importlib
import sys

import numpy as np
import pytest

from pyfastflow.core import Backend, new_uid
from pyfastflow.core.model import Kernel, Namespace, compile_sequence

_BACKENDS = ("taichi", "quadrants", "cupy")
NY, NX = 24, 32


def _available(name):
    try:
        mod = importlib.import_module(name)
    except Exception:
        return False
    if name == "cupy":
        try:
            return mod.cuda.runtime.getDeviceCount() > 0
        except Exception:
            return False
    return True


_PRESENT = [b for b in _BACKENDS if _available(b)]


def _start(name):
    """Initialise ``name`` and return (Backend, pool, tensor annotation)."""
    if name == "taichi":
        import taichi as ti

        ti.init(arch=ti.gpu)
        from pyfastflow.core.pool.taichi_pool import TaichiPool as P

        return Backend.from_name(name), P(), ti.template()
    if name == "quadrants":
        import quadrants as qd

        cp = sys.modules.get("cupy")
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
        qd.init(arch=qd.gpu)
        from pyfastflow.core.pool.quadrants_pool import QuadrantsPool as P

        return Backend.from_name(name), P(), qd.Tensor
    from pyfastflow.core.pool.cupy_pool import CupyPool as P

    return Backend.from_name(name), P(), None


def _run(be, recipe, values, groups=None):
    seq = compile_sequence(recipe, be, Namespace(values, groups=groups or {}))
    seq()
    seq.close()


def _data(pool, be, tag, shape, value=None):
    h = pool.get_data(be.dtypes[tag], shape)
    if value is not None:
        h.from_numpy(np.ascontiguousarray(value, dtype=be.np_dtypes[tag]).reshape(-1))
    return h


def _terrain(seed=7):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:NY, :NX]
    return (0.05 * xx + 0.02 * yy + rng.random((NY, NX))).astype(np.float32).ravel()


def _masks(nodata, outlet):
    nd = np.zeros((NY, NX), np.uint8)
    if nodata:
        nd[NY // 3: NY // 2, NX // 3: NX // 2] = 1
    om = np.zeros((NY, NX), np.uint8)
    if outlet == "mask":
        om[0, :] = 1
        om[NY // 2, 0] = 1
    return nd.ravel(), om.ravel()


def _grid(be, pool, topology, boundary, nodata, outlet):
    from pyfastflow.grid import make_grid_group, make_grid_parameters

    group = make_grid_group(be, topology=topology, boundary=boundary, nodata=nodata, outlet=outlet)
    params = make_grid_parameters(be, pool, NX, NY, 2.0, topology=topology, nodata=nodata, outlet=outlet)
    nd, om = _masks(nodata, outlet)
    if nodata:
        params["NODATA_MASK"].set(nd)
    if outlet == "mask":
        params["OUTLET_MASK"].set(om)
    return group, params, nd


def _compare(results, atol=None):
    names = list(results)
    first = results[names[0]]
    for other in names[1:]:
        for key, ref in first.items():
            got = results[other][key]
            assert got.shape == ref.shape, f"{key}: {names[0]} {ref.shape} vs {other} {got.shape}"
            if atol is not None and key in atol:
                np.testing.assert_allclose(got, ref, rtol=0, atol=atol[key], err_msg=f"{key}: {names[0]} vs {other}")
            else:
                bad = np.flatnonzero(~((got == ref) | (np.isnan(got) & np.isnan(ref))))
                assert bad.size == 0, (f"{key}: {names[0]} vs {other} differ at {bad.size} entries, first "
                                       f"{bad[:5].tolist()}: {ref.ravel()[bad[:5]].tolist()} vs "
                                       f"{got.ravel()[bad[:5]].tolist()}")


def _each_backend(fn, *args):
    if len(_PRESENT) < 2:
        pytest.skip("fewer than two backends present")
    return {name: fn(name, *args) for name in _PRESENT}


# --------------------------------------------------------------------- grid


def _grid_outputs(name, topology, boundary, nodata, outlet):
    be, pool, T = _start(name)
    group, gp, _ = _grid(be, pool, topology, boundary, nodata, outlet)
    n, K = NX * NY, 4 if topology == "D4" else 8
    if T is not None:
        def grid_k(ctx, nb: T, flags: T, dist: T, area: T):
            for i in flags:
                flags[i] = (ctx.grid.can_out(i) * 1 + ctx.grid.is_active(i) * 2 + ctx.grid.is_on_edge(i) * 4
                            + ctx.grid.nodata(i) * 8 + (ctx.grid.which_edge(i) + 1) * 16)
                area[i] = ctx.grid.area(i)
                for k in range(K):
                    nb[i * K + k] = ctx.grid.neighbour(i, k)
                    dist[i * K + k] = ctx.grid.dist(i, k)
        template = grid_k
    else:
        t = f"pf{new_uid()}"
        template = f"""
extern "C" __global__ void {t}_grid(int* nb, int* flags, float* dist, float* area) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    flags[i] = $ctx.grid.can_out(i)$ * 1 + $ctx.grid.is_active(i)$ * 2 + $ctx.grid.is_on_edge(i)$ * 4
             + $ctx.grid.nodata(i)$ * 8 + ($ctx.grid.which_edge(i)$ + 1) * 16;
    area[i] = $ctx.grid.area(i)$;
    for (int k = 0; k < {K}; ++k) {{
        nb[i * {K} + k] = $ctx.grid.neighbour(i, k)$;
        dist[i * {K} + k] = $ctx.grid.dist(i, k)$;
    }}
}}
"""
    out = {"nb": _data(pool, be, "i32", (n * K,)), "flags": _data(pool, be, "i32", (n,)),
           "dist": _data(pool, be, "f32", (n * K,)), "area": _data(pool, be, "f32", (n,))}
    _run(be, Kernel(template, domain="flags", grid=group), out, {"grid": gp})
    res = {k: h.to_numpy() for k, h in out.items()}
    pool.clear_all(force=True)
    return res


_GRID_CASES = ([(t, b, False, "edge") for t in ("D4", "D8")
                for b in ("normal", "periodic_EW", "periodic_NS", "periodic_EW_NS")]
               + [("D8", "normal", True, "mask"), ("D4", "periodic_EW", True, "edge")])


@pytest.mark.parametrize("topology,boundary,nodata,outlet", _GRID_CASES,
                         ids=[f"{t}-{b}-{'nd' if nd else 'x'}-{o}" for t, b, nd, o in _GRID_CASES])
def test_grid_helpers_agree(topology, boundary, nodata, outlet):
    _compare(_each_backend(_grid_outputs, topology, boundary, nodata, outlet))


# -------------------------------------------------------------- noise, visu


def _noise_outputs(name, kind):
    from pyfastflow.noise import make_noise_group, make_noise_parameters

    be, pool, T = _start(name)
    n = NX * NY
    group = make_noise_group(be, kind=kind)
    params = make_noise_parameters(be, pool, kind=kind, seed=11, frequency=3.0, octaves=3)
    params["NX"] = be.ParameterCls("NNX", dtype="i32", mode="const", value=NX, pool=pool)
    params["NY"] = be.ParameterCls("NNY", dtype="i32", mode="const", value=NY, pool=pool)
    if T is not None:
        def noise_k(ctx, out: T):
            for i in out:
                out[i] = ctx.noise.at(i)
        template = noise_k
    else:
        t = f"pf{new_uid()}"
        template = (f'extern "C" __global__ void {t}_noise(float* out) {{ int i = blockIdx.x * blockDim.x + '
                    f'threadIdx.x; if (i < {n}) out[i] = $ctx.noise.at(i)$; }}')
    out = _data(pool, be, "f32", (n,))
    _run(be, Kernel(template, domain="out", noise=group), {"out": out}, {"noise": params})
    res = {"noise": out.to_numpy()}
    pool.clear_all(force=True)
    return res


@pytest.mark.parametrize("kind", ["white", "perlin"])
def test_noise_agrees(kind):
    _compare(_each_backend(_noise_outputs, kind), atol={"noise": 1e-6} if kind == "perlin" else None)


def _hillshade_outputs(name):
    from pyfastflow.visu import (
        make_hillshade_group,
        make_hillshade_kernel,
        make_hillshade_parameters,
    )

    be, pool, T = _start(name)
    n = NX * NY
    group, gp, _ = _grid(be, pool, "D8", "normal", False, "edge")
    hs = make_hillshade_group(be, group)
    params = {**make_hillshade_parameters(be, pool), **gp}
    values = {"z": _data(pool, be, "f32", (n,), _terrain()), "out": _data(pool, be, "f32", (n,))}
    _run(be, make_hillshade_kernel(be, hs), values, {"hillshade": params, "GRID": gp, "grid": gp})
    res = {"hillshade": values["out"].to_numpy()}
    pool.clear_all(force=True)
    return res


def test_hillshade_agrees():
    _compare(_each_backend(_hillshade_outputs), atol={"hillshade": 1e-5})


# ---------------------------------------------------------------------- ops


def _ops_outputs(name):
    from pyfastflow.ops import (
        make_bitpack_group,
        make_math_group,
        make_scan,
        make_slope_group,
    )

    be, pool, T = _start(name)
    n = NX * NY
    group, gp, _ = _grid(be, pool, "D8", "normal", False, "edge")
    z = _terrain()
    if T is not None:
        def ops_k(ctx, z: T, packed: T, value: T, index: T, at: T, nxt: T, slope: T, sdir: T):
            for i in z:
                p = ctx.bp.pack(z[i], i)
                packed[i] = p
                value[i] = ctx.bp.unpack_value(p)
                index[i] = ctx.bp.unpack_index(p)
                at[i] = ctx.math.atan(z[i])
                nxt[i] = ctx.math.nextafter(z[i], 10.0)
                slope[i] = ctx.slope.sumslope_downstream(z, i)
                sdir[i] = ctx.slope.slope_dir(z, i, 1)
        template = ops_k
    else:
        t = f"pf{new_uid()}"
        template = f"""
extern "C" __global__ void {t}_ops(const float* z, long long* packed, float* value, int* index, float* at,
                                   float* nxt, float* slope, float* sdir) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= {n}) return;
    long long p = $ctx.bp.pack(z[i], i)$;
    packed[i] = p;
    value[i] = $ctx.bp.unpack_value(p)$;
    index[i] = $ctx.bp.unpack_index(p)$;
    at[i] = $ctx.math.atan(z[i])$;
    nxt[i] = $ctx.math.nextafter(z[i], 10.0f)$;
    slope[i] = $ctx.slope.sumslope_downstream(z, i)$;
    sdir[i] = $ctx.slope.slope_dir(z, i, 1)$;
}}
"""
    values = {"z": _data(pool, be, "f32", (n,), z), "packed": _data(pool, be, "i64", (n,)),
              "value": _data(pool, be, "f32", (n,)), "index": _data(pool, be, "i32", (n,)),
              "at": _data(pool, be, "f32", (n,)), "nxt": _data(pool, be, "f32", (n,)),
              "slope": _data(pool, be, "f32", (n,)), "sdir": _data(pool, be, "f32", (n,))}
    kernel = Kernel(template, domain="z", bp=make_bitpack_group(be), math=make_math_group(be),
                    slope=make_slope_group(be, group))
    _run(be, kernel, values, {"grid": gp})
    res = {k: h.to_numpy() for k, h in values.items() if k != "z"}

    scan = make_scan(be, pool, n)
    src = _data(pool, be, "i32", (n,), (np.arange(n) * 7) % 5)
    inc = _data(pool, be, "i32", (n,))
    scan.inclusive(src, inc)
    flags = _data(pool, be, "i32", (n,), (np.arange(n) % 3 == 0).astype(np.int32))
    ids = _data(pool, be, "i32", (n,), np.full(n, -1))
    count = scan.compact(flags, ids)
    res["scan"] = inc.to_numpy()
    res["compact"] = np.sort(ids.to_numpy()[:count])
    res["count"] = np.array([count])
    scan.close()
    pool.clear_all(force=True)
    return res


def test_ops_agree():
    _compare(_each_backend(_ops_outputs), atol={"at": 1e-6, "slope": 1e-6, "sdir": 1e-6})


# --------------------------------------------------------------------- flow


def _flow_outputs(name, topology, boundary, nodata, outlet):
    from pyfastflow.flow import (
        make_accumulation,
        make_depression_solver,
        make_depressions,
        make_fill_reconstruct,
        make_fill_reconstruct_solver,
        make_receivers,
    )

    be, pool, T = _start(name)
    P = be.ParameterCls
    n, K = NX * NY, 4 if topology == "D4" else 8
    group, gp, nd = _grid(be, pool, topology, boundary, nodata, outlet)
    z_np = _terrain()
    z_np[nd == 1] = 9999.0
    z = _data(pool, be, "f32", (n,), z_np)
    rec = _data(pool, be, "i32", (n,))
    res = {}

    _run(be, make_receivers(be, group, topology=topology, mode="steepest")["receivers"],
         {"z": z, "rec": rec}, {"grid": gp})
    rec0 = rec.to_numpy()
    res["rec_steepest"] = rec0
    seed = P("SEED", dtype="u32", mode="scalar", value=5, pool=pool)
    _run(be, make_receivers(be, group, topology=topology, mode="stochastic")["receivers"],
         {"z": z, "rec": rec, "SEED": seed}, {"grid": gp})
    res["rec_stochastic"] = rec.to_numpy()

    def buffers():
        return dict(bid=_data(pool, be, "i32", (n,)), rec_jump=_data(pool, be, "i32", (n,)),
                    z_prime=_data(pool, be, "f32", (n,)), is_border=_data(pool, be, "u8", (n,)),
                    basin_saddle=_data(pool, be, "i64", (n,)), basin_saddlenode=_data(pool, be, "i32", (n,)),
                    outlet=_data(pool, be, "i64", (n,)), rerouted=_data(pool, be, "u8", (n,)),
                    tag=_data(pool, be, "u8", (n,)), tag_alt=_data(pool, be, "u8", (n,)),
                    rec_scratch=_data(pool, be, "i32", (n,)), basin_route=_data(pool, be, "i32", (n,)),
                    b_rcv=_data(pool, be, "i32", (n,)))

    ndep = P("NDEP", dtype="i32", mode="scalar", value=0, pool=pool)
    bufs = buffers()
    for method in ("vanilla", "optimized"):
        for reroute in ("carve", "jump"):
            rec.from_numpy(rec0)
            deps = make_depressions(be, group, method=method, reroute=reroute, n_flat=n)
            _run(be, make_depression_solver(be, deps, method=method, reroute=reroute),
                 {"rec": rec, "z": z, "ndep": ndep, **bufs}, {"grid": gp})
            res[f"rec_{method}_{reroute}"] = rec.to_numpy()
            res[f"ndep_{method}_{reroute}"] = np.array([ndep.read()])

    max_passes = 4 * max(NX, NY)
    fr = make_fill_reconstruct(be, group, nx=NX, ny=NY)
    filled, parent = _data(pool, be, "f32", (n,)), _data(pool, be, "i32", (n,))
    _run(be, make_fill_reconstruct_solver(be, fr, nx=NX, ny=NY, max_passes=max_passes),
         {"z": z, "filled": filled, "parent": parent, "frontier": _data(pool, be, "i32", (2 * n,)),
          "counters": _data(pool, be, "i32", (max_passes + 2,), np.zeros(max_passes + 2)),
          "queued_gen": _data(pool, be, "i32", (n,), np.full(n, -1)),
          "pass_index": P("PASS", dtype="i32", mode="scalar", value=0, pool=pool),
          "active": P("ACTIVE", dtype="i32", mode="scalar", value=0, pool=pool)}, {"grid": gp})
    res["filled"] = filled.to_numpy()
    _check_parent(parent.to_numpy(), res["filled"], z_np, nd, f"{name} fill parent")

    rec.from_numpy(res["rec_optimized_carve"])
    source = P("SOURCE", dtype="f32", mode="const", value=1.0, pool=pool)
    q = _data(pool, be, "f32", (n,))
    rake = make_accumulation(be, group, method="rake_compress", n_flat=n, n_neighbours=K)
    _run(be, rake["sequence"], {"rec": rec, "q": q, "donors": _data(pool, be, "i32", (n * K,)),
                                "ndonors": _data(pool, be, "i32", (n,)),
                                "donors_alt": _data(pool, be, "i32", (n * K,)),
                                "ndonors_alt": _data(pool, be, "i32", (n,)), "q_alt": _data(pool, be, "f32", (n,)),
                                "src": _data(pool, be, "i32", (n,)), "SOURCE": source,
                                "ITER": P("ITER", dtype="i32", mode="scalar", value=0, pool=pool)}, {"grid": gp})
    res["q_rake"] = q.to_numpy()
    pj = make_accumulation(be, group, method="pointer_jump_push", n_flat=n)
    _run(be, pj["sequence"], {"rec": rec, "q": q, "SOURCE": source, "work": _data(pool, be, "i32", (n,)),
                              "work2": _data(pool, be, "i32", (n,)), "q_work": _data(pool, be, "f32", (n,))})
    res["q_pointer_jump"] = q.to_numpy()
    atomic = make_accumulation(be, group, method="atomic", n_flat=n)
    for key in ("q_init", "accum"):
        if key in atomic:
            _run(be, atomic[key], {"rec": rec, "q": q, "SOURCE": source})
    res["q_atomic"] = q.to_numpy()
    pool.clear_all(force=True)
    return res


def _check_parent(parent, filled, z, nodata, label):
    """A valid fill parent graph: self-parented roots at their own height,
    every other live node pointing at a node filled no higher, acyclic."""
    from pyfastflow.flow._verify_depressions import peel_all_reached

    live = np.flatnonzero(nodata == 0)
    roots = live[parent[live] == live]
    assert np.array_equal(filled[roots], z[roots]), f"{label}: a root is filled above its bed"
    rest = live[parent[live] != live]
    assert bool((parent[rest] >= 0).all()), f"{label}: a live node has no parent"
    assert bool((filled[parent[rest]] <= filled[rest]).all()), f"{label}: a parent is filled higher"
    g = np.where(nodata == 0, parent, np.arange(parent.size)).astype(np.int64)
    assert peel_all_reached(g)[0], f"{label}: the parent graph has a cycle"


_FLOW_CASES = [("D8", "normal", False, "edge"), ("D4", "periodic_EW", True, "mask")]


@pytest.mark.parametrize("topology,boundary,nodata,outlet", _FLOW_CASES,
                         ids=[f"{t}-{b}-{'nd' if nd else 'x'}-{o}" for t, b, nd, o in _FLOW_CASES])
def test_flow_agrees(topology, boundary, nodata, outlet):
    _compare(_each_backend(_flow_outputs, topology, boundary, nodata, outlet))
