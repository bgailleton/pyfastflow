"""Checks of the Voronoi flood solvers against themselves and the quadtree.

Run ``python -m pyfastflow.flood.voronoi._verify_flood`` on a free GPU.

Author: B.G (11/2026)
"""

import time

import cupy as cp
import numpy as np

from pyfastflow.core import Backend
from pyfastflow.flood.quadtree import QuadtreeFusw, QuadtreeInertial
from pyfastflow.flood.voronoi import VoronoiFusw, VoronoiInertial
from pyfastflow.graphflood import QuadtreeFlood, VoronoiFlood

be = Backend.from_name("cupy")
N = 256
rng = np.random.default_rng(3)
y, x = np.mgrid[:N, :N] + 0.5
BUMPY = (np.sin(x / 17) * np.cos(y / 23) * 3 + rng.normal(size=(N, N)) * 0.2).astype(np.float32)
SLOPE = (0.01 * x + np.sin(y / 9) + rng.normal(size=(N, N)) * 0.02).astype(np.float32)
GRADED = np.full((N, N), 2, np.int32)
GRADED[60:160, 60:160] = 0
GRADED[100:120, 180:220] = 1
OTHER = np.full((N, N), 2, np.int32)
OTHER[60:160, 60:160] = 1
OTHER[150:200, 30:90] = 0
WALLS = np.zeros((N, N), np.uint8)
ETA = 10.0


def lake(make, tag, tolerance):
    """Rest over a rough bed, through time and across a regrid."""
    flood = make()
    n = flood.tree.n
    flood.h[:n] = ETA - flood.z[:n]
    start = flood.volume()
    flood.run(1000)
    drift = float(cp.abs(flood.h[:n] + flood.z[:n] - ETA).max())
    flood.regrid(OTHER)
    n = flood.tree.n
    surface = flood.h[:n] + flood.z[:n]
    jump = float(surface.max() - surface.min())
    moved = (flood.volume() - start) / start
    flood.run(1000)
    surface = flood.h[:n] + flood.z[:n]
    after = float(surface.max() - surface.min())
    flood.close()
    print(f"  {tag}: drift {drift:.2e} m, surface range after the regrid {jump:.2e} m, "
          f"1000 steps later {after:.2e} m, volume {moved:+.1e}", flush=True)
    assert max(drift, jump, after) < tolerance, tag
    assert abs(moved) < 1e-6, tag


print("lake at rest")
for regulator in ("bates", "q_upwind", "q_centered", "s_upwind", "s_centered"):
    lake(lambda: VoronoiInertial(be, BUMPY, 1.0, 0.0, levels=GRADED, max_level=3, regulator=regulator,
                                 outlet_depth=None, outlet_mask=WALLS), f"inertial {regulator}", 2e-4)
for order, limiter, flux, precision in ((1, "minmod", "hll", "f32"), (2, "minmod", "hll", "f32"),
                                        (2, "vanleer", "hll", "f32"), (2, "vanalbada", "hllc", "f32"),
                                        (2, "minmod", "hll", "f64")):
    lake(lambda: VoronoiFusw(be, BUMPY, 1.0, 0.0, levels=GRADED, max_level=3, order=order, limiter=limiter,
                             flux=flux, precision=precision, outlet_mask=WALLS),
         f"fusw order {order} {limiter} {flux} {precision}", 2e-4)

print("rain on a slope, against the quadtree")
for name, voronoi, quadtree, steps in (("inertial", VoronoiInertial, QuadtreeInertial, 20000),
                                       ("fusw", VoronoiFusw, QuadtreeFusw, 8000)):
    results = {}
    for tag, cls in (("voronoi", voronoi), ("quadtree", quadtree)):
        flood = cls(be, SLOPE, 1.0, 1.0e-5, levels=GRADED, max_level=3)
        began = time.perf_counter()
        flood.run(steps)
        rained = flood.rain_volume()
        wall = time.perf_counter() - began
        results[tag] = flood.volume()
        print(f"  {name} {tag}: {flood.tree.n} cells, t {flood.time:.0f} s, volume {flood.volume():.2f}, rain "
              f"{rained:.2f}, out {flood.outflow():.2f}, cut {flood.cut():.2e}, balance {flood.mass_error():.2e}, "
              f"h max {float(flood.h[: flood.tree.n].max()):.3f}, {wall:.2f} s", flush=True)
        assert abs(flood.mass_error()) < 1e-4 * rained, tag
        flood.close()

print("radial dam break on a flat bed: front radius per direction")
FLAT = np.zeros((N, N), np.float32)
r = np.hypot(x - N / 2, y - N / 2)
angle = np.arctan2(y - N / 2, x - N / 2)


def front(flood, seconds):
    n = flood.tree.n
    start = cp.asarray(np.where(r < 20, 2.0, 0.0).astype(np.float32))
    flood.h[:n] = flood.tree.from_raster(start, mode="mean", dtype=flood.h.dtype)[:n]
    while flood.time < seconds:
        flood.run(20)
    depth = flood.to_raster(flood.h)
    radii = []
    for sector in range(24):
        low, high = -np.pi + sector * np.pi / 12, -np.pi + (sector + 1) * np.pi / 12
        chosen = (angle >= low) & (angle < high) & (depth > 0.02)
        radii.append(r[chosen].max())
    flood.close()
    return np.array(radii)


for name, make in (("fusw raster-like, jitter 0", lambda: VoronoiFusw(be, FLAT, 1.0, 0.0, levels=0, max_level=0, jitter=0.0, manning=0.0, outlet_mask=WALLS, capacity=N * N)),
                   ("fusw jitter 0.5", lambda: VoronoiFusw(be, FLAT, 1.0, 0.0, levels=0, max_level=0, jitter=0.5, manning=0.0, outlet_mask=WALLS, capacity=N * N)),
                   ("fusw quadtree", lambda: QuadtreeFusw(be, FLAT, 1.0, 0.0, levels=0, max_level=0, manning=0.0, outlet_mask=WALLS, capacity=N * N)),
                   ("inertial raster-like, jitter 0", lambda: VoronoiInertial(be, FLAT, 1.0, 0.0, levels=0, max_level=0, jitter=0.0, manning=0.0, outlet_depth=None, outlet_mask=WALLS, capacity=N * N)),
                   ("inertial jitter 0.5", lambda: VoronoiInertial(be, FLAT, 1.0, 0.0, levels=0, max_level=0, jitter=0.5, manning=0.0, outlet_depth=None, outlet_mask=WALLS, capacity=N * N)),
                   ("inertial quadtree", lambda: QuadtreeInertial(be, FLAT, 1.0, 0.0, levels=0, max_level=0, manning=0.0, outlet_depth=None, outlet_mask=WALLS, capacity=N * N))):
    radii = front(make(), 15.0)
    print(f"  {name}: mean {radii.mean():.2f}, spread {radii.max() - radii.min():.2f} cells", flush=True)

print("a grid change in a running flood: largest |dh/dt| before, then per 200 steps")


def tree_change(flood):
    """Apply OTHER to a quadtree: one level at most away from GRADED."""
    tree = flood.tree
    wanted = cp.asarray(OTHER)[tree.y + (1 << tree.level.astype(cp.int32)) // 2,
                               tree.x + (1 << tree.level.astype(cp.int32)) // 2]
    return flood.refine(cp.where(wanted < tree.level, 1, cp.where(wanted > tree.level, -1, 0)).astype(cp.int32))


for name, make, change, steps in (
        ("inertial voronoi", lambda: VoronoiInertial(be, SLOPE, 1.0, 1.0e-5, levels=GRADED, max_level=3), lambda f: f.regrid(OTHER), 20000),
        ("inertial quadtree", lambda: QuadtreeInertial(be, SLOPE, 1.0, 1.0e-5, levels=GRADED, max_level=3), tree_change, 20000),
        ("fusw voronoi", lambda: VoronoiFusw(be, SLOPE, 1.0, 1.0e-5, levels=GRADED, max_level=3), lambda f: f.regrid(OTHER), 8000),
        ("fusw quadtree", lambda: QuadtreeFusw(be, SLOPE, 1.0, 1.0e-5, levels=GRADED, max_level=3), tree_change, 8000)):
    flood = make()
    flood.run(steps)

    def rate():
        n = flood.tree.n
        previous, began = flood.h[:n].copy(), flood.time
        flood.run(200)
        return float(cp.abs(flood.h[:n] - previous).max()) / (flood.time - began)

    calm = rate()
    before = flood.volume()
    change(flood)
    jump = (flood.volume() - before) / before
    rates = [rate() for _ in range(8)]
    print(f"  {name}: {calm:.1e}, then " + " ".join(f"{value:.1e}" for value in rates)
          + f"; volume {jump:+.1e}, cells {flood.tree.n}, balance {flood.mass_error():.2e}", flush=True)
    flood.close()

print("masks")
mask = np.zeros((N, N), np.uint8)
mask[np.hypot(x - N / 2, y - N / 2) > 120] = 1
for name, voronoi in (("inertial", VoronoiInertial), ("fusw", VoronoiFusw)):
    flood = voronoi(be, SLOPE, 1.0, 1.0e-5, levels=GRADED, max_level=3, nodata_mask=mask)
    flood.run(4000)
    rained = flood.rain_volume()
    print(f"  {name}: {flood.tree.n} cells, {int(flood.tree.active.sum())} active, volume {flood.volume():.2f}, rain "
          f"{rained:.2f}, out {flood.outflow():.2f}, balance {flood.mass_error():.2e}", flush=True)
    assert float(cp.abs(flood.h[: flood.tree.n][~flood.tree.active]).max()) == 0.0, name
    assert abs(flood.mass_error()) < 1e-3 * rained, name
    flood.close()

print("refinement from the solution")
source = np.zeros((N, N), np.float32)
source[128, 10] = 0.5
for name, voronoi in (("inertial", VoronoiInertial), ("fusw", VoronoiFusw)):
    flood = voronoi(be, SLOPE, 1.0, 1.0e-5, levels=3, max_level=3, threshold=0.02, coarsen_below=0.005)
    flood.set_source(source, hold=source)
    counts = []
    for _ in range(5):
        flood.run(1000)
        counts.append(flood.refine())
    rained = flood.rain_volume() + flood.source_volume()
    print(f"  {name}: cells {counts}, volume {flood.volume():.2f}, in {rained:.2f}, out {flood.outflow():.2f}, "
          f"cut {flood.cut():.2e}, balance {flood.mass_error():.2e}", flush=True)
    assert abs(flood.mass_error()) < 1e-3 * rained, name
    assert abs(flood.cut()) < 1e-3 * rained, f"{name}: the depth floor made {-flood.cut()} m3"
    flood.close()

print("GraphFlood")
for name, cls, kw in (("voronoi", VoronoiFlood, {}), ("quadtree", QuadtreeFlood, {})):
    flood = cls(be, SLOPE, 1.0, 1.0e-5, levels=3, max_level=3, threshold=0.02, **kw)
    history = []
    for _ in range(4):
        reason = None
        checks = 0
        while reason is None and checks < 100:
            left, reason = flood.advance()
            checks += 1
        added = flood.refine()
        history.append((flood.tree.n, checks))
        if added is None:
            break
    n = flood.tree.n
    h = flood.h[:n]
    u, v = flood.velocity()
    print(f"  {name}: (cells, checks) {history}, h max {float(h.max()):.3f}, q99 {float(cp.quantile(h, 0.99)):.4f}, "
          f"speed max {float(cp.sqrt(u[:n] ** 2 + v[:n] ** 2).max()):.3f}, stop: {flood.stop_reason}", flush=True)
    flood.close()

flood = VoronoiFlood(be, SLOPE, 1.0, 1.0e-5, levels=3, max_level=3, threshold=0.02, bed_percentile=25.0)
expected = np.zeros(flood.tree.n)
owner = cp.asnumpy(flood.tree._pixel_owner()).reshape(N, N)
for cell in range(0, flood.tree.n, 97):
    expected[cell] = np.percentile(SLOPE[owner == cell], 25.0)
got = cp.asnumpy(flood.z[: flood.tree.n])[::97]
assert np.abs(got - expected[::97]).max() < 1e-5, "bed percentile against numpy"
print(f"  bed percentile against numpy on {got.size} cells: max error {np.abs(got - expected[::97]).max():.1e}", flush=True)
flood.close()

print("all checks passed")
