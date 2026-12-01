"""Reference states of every model, against ``tests/reference.npz``.

Each case builds one model with one config on a small deterministic input,
runs a few steps and returns its state arrays. The check compares:

  - the state arrays, bit for bit when ``RUNS`` runs of the case at write
    time agreed bit for bit, otherwise within ``10 x`` the largest
    difference seen between those runs (atomics, the GraphFlood Qi accumulation;
    an array of ``ATOMIC`` within at least ``ATOMIC_REL`` times its largest
    magnitude, an array of ``ATOMIC_FED`` within at least the tolerance of
    the array it is computed from); not at
    all when the runs gave different shapes (a refinement following a
    nondeterministic state);
  - on cupy, the multiset of compiled CUDA sources, each normalized before
    hashing: the ``// instance`` suffix dropped, every name declared
    ``__global__``, ``__device__`` or ``__constant__`` and every ``p_<n>``
    parameter-block field renamed by order of first appearance. Const values are literals in the source, so a parameter
    changing between const and scalar changes the hash. Not compared when
    the runs at write time compiled different sources.

Write the reference (overwrites it):

    python tests/test_reference.py --write [case ...]

``PFF_REFERENCE_DUMP=<dir>`` writes the normalized sources of the checked
cases to ``<dir>/<case>/<hash>.cu``.

Author: B.G (11/2026)
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REFERENCE = Path(__file__).with_name("reference.npz")
NY, NX = 48, 64
RUNS = 5  # runs of a case at write time


def _cupy_available():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _be(name):
    from pyfastflow.core import Backend
    return Backend.from_name(name)


def _np(value):
    if hasattr(value, "to_numpy"):
        return value.to_numpy()
    try:
        import cupy as cp
        if isinstance(value, cp.ndarray):
            return cp.asnumpy(value)
    except ImportError:
        pass
    return np.asarray(value)


def _terrain(ny=NY, nx=NX):
    yy, xx = np.mgrid[:ny, :nx].astype(np.float64)
    z = 0.02 * xx + 0.5 * np.abs(yy - ny / 2) / ny + 0.05 * np.sin(0.4 * xx) * np.cos(0.3 * yy)
    return z.astype(np.float32)


def _bumpy(ny=NY, nx=NX):
    rng = np.random.default_rng(7)
    return (_terrain(ny, nx) + 0.02 * rng.random((ny, nx))).astype(np.float32)


# ---------------------------------------------------------------- raster FUSW
def _fusw(be, steps=30, **options):
    from pyfastflow.flood.fusw import FuswProgram
    p = FuswProgram(be, nx=NX, ny=NY, dx=1.0, **options)
    try:
        p.z.from_numpy(_terrain().astype(p.z.dtype))
        p.initialize()
        p.rain.set(1.0e-3)
        if options.get("tiles"):
            p.set_tiles()
        if "edges" in options:
            p.set_edge("W", q=0.05)
        p.run(steps)
        return {k: getattr(p, k).to_numpy() for k in ("h", "u", "v")}
    finally:
        p.close()


def _fuswmorpho(be):
    from pyfastflow.experimental.fuswmorpho import FuswMorphoProgram
    p = FuswMorphoProgram(be, nx=NX, ny=NY, dx=1.0, edges="WOWI", order=2)
    try:
        p.z.from_numpy(_terrain())
        p.initialize()
        p.set_edge("W", q=0.05)
        p.set_sediment("W", qs=1.0e-4)
        p.run_flow(20)
        p.run(20)
        return {k: getattr(p, k).to_numpy() for k in ("h", "u", "v", "z")}
    finally:
        p.close()


# ------------------------------------------------------------ raster inertial
def _inertial(be, **options):
    from pyfastflow.flood.inertial import InertialFloodProgram
    p = InertialFloodProgram(be, nx=NX, ny=NY, dx=2.0, **options)
    try:
        p.z.from_numpy(_terrain())
        p.dt.set(0.05)
        p.rainfall.set(1.0e-3)
        p.reset()
        p.step(40)
        return {k: getattr(p, k).to_numpy() for k in ("h", "qx", "qy")}
    finally:
        p.close()


# ------------------------------------------------------- tree / Voronoi floods
def _levels():
    yy, _ = np.mgrid[:NY, :NX]
    return np.where(np.abs(yy - NY / 2) < 6, 0, 2).astype(np.int32)


def _tree_state(f):
    n = f.tree.n
    return {"h": _np(f.h[:n]), "z": _np(f.z[:n]), "n": np.array([n])}


def _tree(cls_path, be, steps=60, refine=True, **options):
    module, name = cls_path.rsplit(".", 1)
    cls = getattr(__import__(module, fromlist=[name]), name)
    f = cls(be, _bumpy(), 1.0, 1.0e-4, levels=_levels(), max_level=2, **options)
    try:
        f.run(steps)
        if refine:
            f.refine()
            f.run(steps)
        return _tree_state(f)
    finally:
        f.close()


def _tree_graphflood(cls_path, be, refine=True, **options):
    module, name = cls_path.rsplit(".", 1)
    cls = getattr(__import__(module, fromlist=[name]), name)
    f = cls(be, _bumpy(), 1.0, 1.0e-4, levels=_levels(), max_level=2, **options)
    try:
        f.advance()
        if refine:
            f.refine()
            f.advance()
        return _tree_state(f)
    finally:
        f.close()


# ------------------------------------------------------------------ GraphFlood
def _slope(side=16):
    yy, xx = np.mgrid[:side, :side].astype(np.float32)
    return (100.0 - xx - 0.25 * yy).astype(np.float32)


def _gf_vanilla(be, **options):
    from pyfastflow.graphflood import GraphFloodVanilla
    p = GraphFloodVanilla(be, nx=16, ny=16, dx=2.0, **options)
    try:
        p.z.from_numpy(_slope())
        p.precipitation.set(1.0e-5)
        p.dt.set(0.1)
        p.reset_h()
        p.run(2)
        return {k: getattr(p, k).to_numpy() for k in ("h", "Qi", "Qo")}
    finally:
        p.close()


def _gf_relax(be, **options):
    from pyfastflow.graphflood import GraphFloodRelax
    p = GraphFloodRelax(be, nx=16, ny=16, dx=2.0, mfd_local_minima="reconstruct_epsilon", **options)
    try:
        p.z.from_numpy(_slope())
        p.precipitation.set(1.0e-5)
        p.relaxation.set(0.25)
        p.reset_h()
        p.warmup(2)
        p.run(2)
        return {k: getattr(p, k).to_numpy() for k in ("h", "Qi", "Qo")}
    finally:
        p.close()


def _gf_particles(be):
    from pyfastflow.graphflood import GraphFloodParticles
    p = GraphFloodParticles(be, nx=32, ny=32, dx=2.0, precipitation=1.0e-5, n_particles=4096, threads=1024)
    try:
        p.z.from_numpy(_slope(32))
        p.fill_topography()
        p.warmup()
        p.run(2)
        p.finish()
        return {k: getattr(p, k).to_numpy() for k in ("h", "Qi", "Qo")}
    finally:
        p.close()


# ------------------------------------------------------------------ flow / LEM
def _sfd(be, **options):
    from pyfastflow.flow import SFDFlowProgram
    p = SFDFlowProgram(be, nx=32, ny=32, **options)
    try:
        p.z.from_numpy(_bumpy(32, 32))
        p.route()
        p.resolve_minima()
        p.accumulate()
        return {"drainage": p.drainage.to_numpy()}
    finally:
        p.close()


def _mfd(be, local_minima):
    from pyfastflow.flow import MFDFlowProgram
    p = MFDFlowProgram(be, nx=32, ny=32, local_minima=local_minima)
    try:
        p.z.from_numpy(_bumpy(32, 32))
        if local_minima in ("cordonnier_carve", "fill_cordonnier"):
            p.route()
        if local_minima == "cordonnier_carve":
            p.snapshot_receivers()
        p.resolve_minima()
        p.prepare_mfd_surface()
        p.build_topology()
        p.accumulate()
        return {"drainage": p.drainage.to_numpy()}
    finally:
        p.close()


def _golem_nosed(be):
    from pyfastflow.experimental.golem import GolemNoSedProgram
    side = 32
    z = _bumpy(side, side) * 50.0
    p = GolemNoSedProgram(be, nx=side, ny=side, topology="D8", local_minima="cordonnier_carve",
                          erodibility=np.full_like(z, 1.0e-3), hillslope_diffusivity=np.full_like(z, 1.0e-2),
                          dt=np.float32(10.0), diffusion_iterations=12)
    try:
        p.z.from_numpy(z)
        p.initialize()
        p.run_n_step()
        p.run_n_step()
        return {"z": p.z.to_numpy()}
    finally:
        p.close()


def _golem_sed(be):
    from pyfastflow.experimental.golem import GolemSedProgram
    side = 32
    z = _bumpy(side, side) * 50.0
    p = GolemSedProgram(be, nx=side, ny=side, dx=3.0, local_minima="none", dt=np.float32(2.0),
                        rock_erodibility=np.full_like(z, 2.0e-3), sediment_erodibility=np.full_like(z, 3.0e-3),
                        transport_length=np.full_like(z, 12.0))
    try:
        p.z.from_numpy(z)
        p.sediment_thickness.from_numpy(np.full_like(z, 0.25))
        p.initialize()
        p.run_n_step()
        return {"z": p.z.to_numpy(), "sediment_thickness": p.sediment_thickness.to_numpy()}
    finally:
        p.close()


def _saleve(be, **options):
    from pyfastflow.saleve import SaleveProgram
    side = 32
    z = np.random.default_rng(0).random((side, side), dtype=np.float32) * 0.01
    z[[0, -1], :] = 0
    z[:, [0, -1]] = 0
    with SaleveProgram(be, nx=side, ny=side, dx=50, topology="D8", uplift=1e-3, erodibility=1e-4,
                       **options) as p:
        p.z.from_numpy(z)
        p.initialize()
        p.run_steady_state(n=3)
        return {"z": p.z.to_numpy()}


def _minvoellmy(be):
    from pyfastflow.experimental.minvoellmy import MinVoellmyProgram
    yy, xx = np.mgrid[:NY, :NX].astype(np.float64)
    bed = 0.5 * (NY - yy) + 0.02 * xx
    slab = np.maximum(0.0, 4.0 - ((yy - 12) ** 2 + (xx - NX / 2) ** 2) / 15.0)
    p = MinVoellmyProgram(be, nx=NX, ny=NY)
    try:
        p.b.from_numpy(bed.astype(np.float32))
        p.h.from_numpy(np.zeros((NY, NX), np.float32))
        p.initialize()
        p.release(slab)
        p.run(100)
        return {"h": p.h.to_numpy()}
    finally:
        p.close()


def _perlin(be):
    from pyfastflow.noise import PerlinNoiseProgram
    p = PerlinNoiseProgram(be, nx=64, ny=32, frequency=4, octaves=2, amplitude=1.0, seed=3, boundary="periodic_EW")
    try:
        p.generate()
        return {"noise": p.noise.to_numpy()}
    finally:
        p.close()


def _hillshade(be, method):
    from pyfastflow.visu import HillshadeProgram
    p = HillshadeProgram(be, nx=NX, ny=NY, method=method, altitude=45.0)
    try:
        p.z.from_numpy(_terrain() * 20.0)
        p.render()
        return {"image": p.image.to_numpy()}
    finally:
        p.close()


Q, V = "pyfastflow.flood.quadtree", "pyfastflow.flood.voronoi"
GQ, GV = "pyfastflow.graphflood.quadtree", "pyfastflow.graphflood.voronoi"

CUPY_CASES = {
    "fusw_o2": lambda be: _fusw(be),
    "fusw_o1_rusanov": lambda be: _fusw(be, order=1, flux="rusanov"),
    "fusw_o2_vanleer_hllc_f64": lambda be: _fusw(be, limiter="vanleer", flux="hllc", precision="f64"),
    "fusw_o2_central_absolute": lambda be: _fusw(be, face_bed="central", bed_frame="absolute"),
    "fusw_edges_meanflux": lambda be: _fusw(be, edges="WOWI", mass_flux_mean=True),
    "fusw_local_tiles": lambda be: _fusw(be, time_stepping="local", tiles=True, tile_size=16, mass_flux_mean=True),
    "fusw_physics": lambda be: _fusw(be, turbulence="smagorinsky", secondary_flow="linear", bank_friction="area"),
    "fuswmorpho": _fuswmorpho,
    "inertial_d4_bates": lambda be: _inertial(be),
    "inertial_d8_q_upwind": lambda be: _inertial(be, topology="D8", regulator="q_upwind"),
    "quadtree_fusw_o1": lambda be: _tree(f"{Q}.QuadtreeFusw", be, order=1),
    "quadtree_fusw_o2": lambda be: _tree(f"{Q}.QuadtreeFusw", be, order=2),
    "quadtree_fusw_local_blocks": lambda be: _tree(f"{Q}.QuadtreeFusw", be, refine=False, order=1,
                                                   time_stepping="local", blocks=True, block_leaves=64),
    "quadtree_inertial": lambda be: _tree(f"{Q}.QuadtreeInertial", be),
    "voronoi_fusw": lambda be: _tree(f"{V}.VoronoiFusw", be),
    "voronoi_inertial": lambda be: _tree(f"{V}.VoronoiInertial", be),
    "quadtree_graphflood": lambda be: _tree_graphflood(f"{GQ}.QuadtreeFlood", be),
    "voronoi_graphflood": lambda be: _tree_graphflood(f"{GV}.VoronoiFlood", be),
    "voronoi_graphflood_unrefined": lambda be: _tree_graphflood(f"{GV}.VoronoiFlood", be, refine=False),
    "gf_vanilla_carve": lambda be: _gf_vanilla(be),
    "gf_vanilla_rank": lambda be: _gf_vanilla(be, mfd_local_minima="rank_cordonnier"),
    "gf_relax": lambda be: _gf_relax(be),
    "gf_relax_local": lambda be: _gf_relax(be, analytical_solver="local"),
    "gf_particles": _gf_particles,
    "sfd_carve_pj": lambda be: _sfd(be),
    "sfd_jump_rake": lambda be: _sfd(be, local_minima="cordonnier_jump", accumulation="rake_compress"),
    "sfd_epsilon_d4": lambda be: _sfd(be, local_minima="reconstruct_epsilon", topology="D4"),
    "mfd_carve": lambda be: _mfd(be, "cordonnier_carve"),
    "mfd_fill": lambda be: _mfd(be, "fill_cordonnier"),
    "golem_nosed": _golem_nosed,
    "golem_sed": _golem_sed,
    "saleve": _saleve,
    "saleve_jump": lambda be: _saleve(be, local_minima="cordonnier_jump"),
    "minvoellmy": _minvoellmy,
    "perlin": _perlin,
    "hillshade": lambda be: _hillshade(be, "hillshade"),
    "multishade": lambda be: _hillshade(be, "multishade"),
}
# Every Program is cupy-only; the closure backends are checked by the
# factory-level verify scripts (pyfastflow/flow/_verify_*.py).
CASES = {f"cupy/{k}": ("cupy", f) for k, f in CUPY_CASES.items()}
# Arrays computed from another array of the case that is summed with float
# atomics: written with at least that array's tolerance, since the runs at
# write time can agree on them by chance.
ATOMIC_FED = {"cupy/golem_sed": {"z": "sediment_thickness"}}
# Arrays summed with float atomics (the persistent MFD accumulation), whose
# runs at write time can agree by chance: written with a tolerance of at
# least ATOMIC_REL times their largest magnitude.
ATOMIC = {"cupy/mfd_carve": ("drainage",), "cupy/mfd_fill": ("drainage",)}
ATOMIC_REL = 1.0e-5


# ------------------------------------------------------------------ machinery
def _normalize(code):
    code = re.sub(r"\n// instance \S*\n?\Z", "", code)
    declared = (re.findall(r"(?:__global__|__device__)[^(;=]*?\b(\w+)\s*\(", code)
                + re.findall(r"__constant__[^;=\[]*?\b(\w+)\s*[\[=;]", code))
    names = {}
    for name in declared:
        names.setdefault(name, f"id@{len(names)}")
    code = re.sub(r"\b\w+\b", lambda m: names.get(m.group(0), m.group(0)), code)
    fields = {}
    return re.sub(r"\bp_\d+\b", lambda m: fields.setdefault(m.group(0), f"p@{len(fields)}"), code)


def _run(key):
    """State arrays and normalized sources {hash: text} of case ``key``."""
    backend, case = CASES[key]
    sources = []
    if backend == "cupy":
        import cupy as cp
        raw = cp.RawModule

        def hook(*args, code=None, **kwargs):
            sources.append(code)
            return raw(*args, code=code, **kwargs)

        cp.RawModule = hook
    try:
        state = case(_be(backend))
    finally:
        if backend == "cupy":
            cp.RawModule = raw
    texts = {}
    for code in sources:
        text = _normalize(code)
        texts.setdefault(hashlib.sha256(text.encode()).hexdigest()[:16], []).append(text)
    return {k: np.asarray(v) for k, v in state.items()}, texts


def _load():
    with np.load(REFERENCE, allow_pickle=False) as data:
        meta = json.loads(str(data["__meta__"]))
        arrays = {k: data[k] for k in data.files if k != "__meta__"}
    return meta, arrays


def write(keys=None):
    meta, arrays = _load() if REFERENCE.exists() else ({}, {})
    for key in keys or CASES:
        if not _available(CASES[key][0]):
            print(f"{key}: backend not available, skipped")
            continue
        try:
            runs = [_run(key) for _ in range(RUNS)]
        except Exception as error:
            print(f"{key}: FAILED {type(error).__name__}: {str(error)[:300]}")
            continue
        state, texts = runs[0]
        for stale in [k for k in arrays if k.startswith(f"{key}/")]:
            del arrays[stale]
        tol = {}
        reproducible = all(a.shape == other[n].shape for other, _ in runs[1:] for n, a in state.items())
        for name, a in state.items():
            if not reproducible:
                tol[name] = None
            else:
                diff = max(float(np.nanmax(np.abs(a.astype(np.float64) - other[name]), initial=0.0))
                           for other, _ in runs[1:])
                tol[name] = 0.0 if diff == 0.0 else 10.0 * diff
            arrays[f"{key}/{name}"] = a
        for name in ATOMIC.get(key, ()):
            if tol.get(name) is not None:
                tol[name] = max(tol[name], ATOMIC_REL * float(np.nanmax(np.abs(state[name]), initial=0.0)))
        for name, source in ATOMIC_FED.get(key, {}).items():
            if tol.get(name) is not None and tol.get(source):
                tol[name] = max(tol[name], tol[source])

        def multiset(t):
            return sorted(h for h, v in t.items() for _ in v)

        hashes = multiset(texts)
        same = all(multiset(t) == hashes for _, t in runs[1:])
        meta[key] = {"sources": hashes if same else None, "tol": tol}
        print(f"{key}: {len(hashes)} sources{'' if same else ' not compared'}, "
              + ", ".join(f"{n}{'' if t == 0 else ' not compared' if t is None else f' tol {t:.1e}'}"
                         for n, t in tol.items()))
    np.savez_compressed(REFERENCE, __meta__=np.array(json.dumps(meta, indent=0, sort_keys=True)), **arrays)


def _available(backend):
    if backend == "cupy":
        return _cupy_available()
    try:
        __import__(backend)
        return True
    except ImportError:
        return False


@pytest.mark.parametrize("key", sorted(CASES))
def test_reference(key):
    backend = CASES[key][0]
    if not _available(backend):
        pytest.skip(f"{backend} not available")
    if not REFERENCE.exists():
        pytest.skip("no reference written")
    meta, arrays = _load()
    if key not in meta:
        pytest.skip("case not in the reference")
    state, texts = _run(key)
    dump = os.environ.get("PFF_REFERENCE_DUMP")
    if dump:
        folder = Path(dump) / key.replace("/", "_")
        folder.mkdir(parents=True, exist_ok=True)
        for h, t in texts.items():
            (folder / f"{h}.cu").write_text(t[0])
    ref = meta[key]
    if ref["sources"] is not None:
        assert sorted(h for h, t in texts.items() for _ in t) == ref["sources"], "compiled sources differ"
    assert sorted(state) == sorted(ref["tol"]), "state arrays differ"
    for name, tol in ref["tol"].items():
        if tol is None:
            continue
        a, b = state[name], arrays[f"{key}/{name}"]
        assert a.shape == b.shape, f"{name}: shape {a.shape} != {b.shape}"
        if tol == 0.0:
            assert np.array_equal(a, b, equal_nan=True), \
                f"{name}: max |diff| {np.nanmax(np.abs(a.astype(np.float64) - b)):.3e}"
        else:
            assert np.nanmax(np.abs(a.astype(np.float64) - b)) <= tol, f"{name}: beyond tol {tol:.1e}"


if __name__ == "__main__":
    if "--write" not in sys.argv:
        sys.exit("usage: python tests/test_reference.py --write [case ...]")
    write([a for a in sys.argv[1:] if a != "--write"] or None)
