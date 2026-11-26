"""
FuswProgram tile lists (``tiles``), TileSchedule and the order-2
``bed_frame``; QuadtreeFusw leaf blocks (``blocks``) and BlockSchedule.
cupy only.

- every tile listed: the tiled step is the untiled step bit for bit (h, u,
  v, face mass fluxes, clock), orders 1 and 2;
- a partial list on a lake at rest (flat bed) with a bump inside the
  stage tiles: bit for bit the full run while the wave stays inside them;
  order 2 depends on the stage state of the frozen tiles (``_tile_sync``);
- TileSchedule reaches the steady state of the untiled local-step run,
  with the rate and the net (``tile_change``) tests;
- order 2, bed 1000 m up, f32: ``bed_frame`` relative is the f64 run to
  the f32 spacing of h, absolute is off by the spacing of z;
- QuadtreeFusw: every block listed is the step without blocks bit for bit
  (orders 1 and 2); order 2, a partial S on a lake at rest is the full run
  bit for bit while the wave stays inside S, and depends on the stage state
  outside S; ``bed_frame`` relative on a bed 1000 m up is f64 on the same
  leaf beds; BlockSchedule reaches the steady state of the run without
  blocks (rate and net tests, orders 1 and 2).

Author: B.G (11/2026)
"""

import importlib

import numpy as np
import pytest


def _cupy_available() -> bool:
    try:
        cp = importlib.import_module("cupy")
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cupy_available(), reason="cupy/CUDA device not available")


def _program(**options):
    from pyfastflow.core import Backend
    from pyfastflow.flood.fusw import FuswProgram

    return FuswProgram(Backend.from_name("cupy"), **options)


def _state(p):
    return [p._handle(k).to_numpy() for k in ("h", "u", "v", "fx1", "fy1", "clock")]


@pytest.mark.parametrize("options", [
    dict(order=1),
    dict(order=2),
    dict(order=2, edges="WOWO", tile_size=8),
    dict(order=1, boundary="periodic_EW_NS", tile_size=32),
    dict(order=2, time_stepping="local"),
])
def test_every_tile_is_the_untiled_step(options):
    ny, nx = 70, 90
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:ny, :nx]
    z = (0.01 * xx + 0.3 * rng.random((ny, nx))).astype(np.float32)
    h = np.where((yy - 35) ** 2 + (xx - 45) ** 2 < 150, 1.0, 0.05).astype(np.float32)
    options = dict(options)
    size = options.pop("tile_size", 16)
    runs = []
    for tiled in (False, True):
        p = _program(ny=ny, nx=nx, tiles=tiled, tile_size=size, **options)
        p.z.from_numpy(z)
        p.initialize()
        p.h.from_numpy(h)
        p.run(40)
        runs.append(_state(p))
        p.close()
    for a, b in zip(*runs):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("order", [1, 2])
def test_partial_tiles_match_the_full_run(order):
    ny, nx, t = 120, 150, 8
    yy, xx = np.mgrid[:ny, :nx]
    z = np.zeros((ny, nx), np.float32)
    lake = np.where((yy - 60) ** 2 + (xx - 75) ** 2 < 60, 1.5, 1.0).astype(np.float32)
    ty, tx = -(-ny // t), -(-nx // t)
    stage = np.arange(ty * tx).reshape(ty, tx)[2:ty - 2, 3:tx - 3].ravel()
    runs = []
    for mode in ("full", "tiles", "unsynced"):
        if mode == "unsynced" and order == 1:
            continue
        p = _program(ny=ny, nx=nx, order=order, tiles=mode != "full", tile_size=t, edges="WWWW")
        p.z.from_numpy(z)
        p.initialize()
        p.h.from_numpy(lake)
        if mode != "full":
            assert p.set_tiles(stage) == stage.size
        if mode == "unsynced":
            hs = p._handle("hs").array.reshape(ny, nx)
            hs[:2 * t] = 0  # break hs = h on frozen tiles
        p.run(40)
        runs.append((p._handle("h").to_numpy(), p._handle("clock").to_numpy()))
        p.close()
    full, tiled = runs[0], runs[1]
    assert np.array_equal(full[0].reshape(ny, nx)[~_cells(stage, ty, tx, t, ny, nx)],
                          lake[~_cells(stage, ty, tx, t, ny, nx)])  # the wave stayed inside
    assert np.array_equal(full[0], tiled[0]) and np.array_equal(full[1], tiled[1])
    if order == 2:
        assert not np.array_equal(full[0], runs[2][0])


def _cells(ids, ty, tx, t, ny, nx):
    mask = np.zeros(ty * tx, bool)
    mask[ids] = True
    return np.kron(mask.reshape(ty, tx), np.ones((t, t), bool))[:ny, :nx]


@pytest.mark.parametrize("change", ["rate", "net"])
def test_tile_schedule_reaches_the_untiled_steady_state(change):
    from pyfastflow.flood.fusw import TileSchedule

    ny, nx = 96, 160
    yy, xx = np.mgrid[:ny, :nx]
    z = (0.02 * xx + 0.5 * np.abs(yy - ny / 2) / ny).astype(np.float32)
    options = dict(ny=ny, nx=nx, order=1, time_stepping="local", rain=1.0e-4,
                   edges="WOWW", friction_coefficient=0.033)
    plain = _program(**options)
    plain.z.from_numpy(z)
    plain.initialize()
    plain.run(6000)
    tiled = _program(tiles=True, tile_change=change, **options)
    tiled.z.from_numpy(z)
    tiled.initialize()
    if change == "net":
        with pytest.raises(ValueError, match="window"):
            TileSchedule(tiled, check=25, window=10)
    schedule = TileSchedule(tiled, tau=1.0e-7, check=25, window=500)
    schedule.run(6000)
    with pytest.raises(ValueError):
        TileSchedule(_program(ny=ny, nx=nx, order=2, tiles=True))  # order 2 without mass_flux_mean
    a, b = plain.field("h"), tiled.field("h")
    assert len(schedule.log) == 6000 // 25
    assert min(frac for _, frac in schedule.log) < 1.0
    assert float(np.abs(a - b).max()) < 1.0e-3
    plain.close()
    tiled.close()


@pytest.mark.parametrize("options", [dict(edges="WOWO"), dict(boundary="periodic_EW_NS"),
                                     dict(edges="OOOO", face_bed="central")])
def test_relative_bed_frame_keeps_f32_on_a_high_bed(options):
    ny, nx = 70, 90
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:ny, :nx]
    z = (1000.0 + 0.01 * xx + 0.3 * rng.random((ny, nx))).astype(np.float32)
    h = np.where((yy - 35) ** 2 + (xx - 45) ** 2 < 150, 1.0, 0.05).astype(np.float32)
    runs = {}
    for name, extra in (("f64", dict(precision="f64")), ("absolute", dict(bed_frame="absolute")),
                        ("relative", dict(bed_frame="relative"))):
        dtype = np.float64 if name == "f64" else np.float32
        p = _program(ny=ny, nx=nx, order=2, **options, **extra)
        p.z.from_numpy(z.astype(dtype))
        p.initialize()
        p.h.from_numpy(h.astype(dtype))
        p.run(200)
        runs[name] = p._handle("h").to_numpy().astype(np.float64)
        p.close()
    assert float(np.abs(runs["relative"] - runs["f64"]).max()) < 1.0e-6
    assert float(np.abs(runs["absolute"] - runs["f64"]).max()) > 1.0e-5


def _tree_flood(**options):
    from pyfastflow.core import Backend
    from pyfastflow.flood.quadtree import QuadtreeFusw

    ny, nx = 64, 128
    yy, xx = np.mgrid[:ny, :nx]
    z = (0.02 * xx + 0.5 * np.abs(yy - ny / 2) / ny).astype(np.float32)
    levels = np.where(np.abs(yy - ny / 2) < 8, 0, 2).astype(np.int32)
    return QuadtreeFusw(Backend.from_name("cupy"), z, 1.0, 1.0e-4, levels=levels, max_level=2,
                        outlet_type="neumann", block_leaves=64, **{"order": 1, **options})


@pytest.mark.parametrize("options", [dict(order=1), dict(order=2, bed_frame="absolute"), dict(order=2, bed_frame="relative")])
def test_every_block_is_the_step_without_blocks(options):
    runs = []
    for blocks in (False, True):
        f = _tree_flood(blocks=blocks, time_stepping="local", **options)
        f.run(300)
        runs.append((f.h.copy(), f.u.copy(), f.time))
        f.close()
    assert bool((runs[0][0] == runs[1][0]).all()) and bool((runs[0][1] == runs[1][1]).all())
    assert runs[0][2] == runs[1][2]


@pytest.mark.parametrize("options", [dict(order=1), dict(order=1, block_change="net"),
                                     dict(order=2, bed_frame="relative", block_change="net")])
def test_block_schedule_reaches_the_steady_state(options):
    from pyfastflow.flood.quadtree import BlockSchedule

    plain = _tree_flood(time_stepping="local", order=options["order"])
    plain.run(5000)
    tiled = _tree_flood(time_stepping="local", blocks=True, **options)
    if options.get("block_change") == "net":
        with pytest.raises(ValueError, match="window"):
            BlockSchedule(tiled, check=25, window=10)
    schedule = BlockSchedule(tiled, tau=1.0e-7, check=25, window=500)
    schedule.run(5000)
    assert min(frac for _, frac in schedule.log) < 1.0
    assert float(abs(plain.h - tiled.h).max()) < 1.0e-3
    plain.close()
    tiled.close()


@pytest.mark.parametrize("stepping", ["global", "local"])
def test_partial_blocks_match_the_full_run_at_order_2(stepping):
    import cupy as cp
    from pyfastflow.core import Backend
    from pyfastflow.flood.quadtree import QuadtreeFusw

    ny = nx = 128
    yy, xx = np.mgrid[:ny, :nx]
    levels = np.where((yy - 64) ** 2 + (xx - 64) ** 2 < 40 ** 2, 0, 2).astype(np.int32)
    runs = {}
    for mode in ("full", "blocks", "unsynced"):
        f = QuadtreeFusw(Backend.from_name("cupy"), np.zeros((ny, nx), np.float32), 1.0, 0.0,
                         levels=levels, max_level=2, outlet_type="neumann", order=2,
                         blocks=mode != "full", block_leaves=64, time_stepping=stepping)
        n = f.tree.n
        r2 = (f.tree.x[:n].astype(cp.float64) - 64) ** 2 + (f.tree.y[:n].astype(cp.float64) - 64) ** 2
        lake = cp.where(r2 < 25, 1.5, 1.0).astype(f.real)
        f.h[:n] = lake
        if mode != "full":
            inside = cp.zeros(f.n_blocks * 64, bool)
            inside[:n] = r2 < 30 ** 2
            f.set_blocks(inside.reshape(f.n_blocks, 64).any(axis=1))
        if mode == "unsynced":
            f._handle("hs").array.reshape(-1)[:n] = 0
        f.run(15)
        runs[mode] = (f.h[:n].copy(), f.time)
        f.close()
    moved = cp.abs(runs["full"][0] - lake) > 0
    assert float(r2[moved].max()) < 22 ** 2  # the wave stayed inside S
    assert bool((runs["full"][0] == runs["blocks"][0]).all()) and runs["full"][1] == runs["blocks"][1]
    assert not bool((runs["full"][0] == runs["unsynced"][0]).all())


def test_tree_relative_bed_frame_keeps_f32_on_a_high_bed():
    import cupy as cp
    from pyfastflow.core import Backend
    from pyfastflow.flood.quadtree import QuadtreeFusw

    ny, nx = 64, 128
    yy, xx = np.mgrid[:ny, :nx]
    z = (1000.0 + 0.02 * xx + 0.5 * np.abs(yy - ny / 2) / ny + 0.05 * np.sin(xx / 3.0)).astype(np.float32)
    levels = np.where(np.abs(yy - ny / 2) < 8, 0, 2).astype(np.int32)

    def flood(dem, **options):
        return QuadtreeFusw(Backend.from_name("cupy"), dem, 1.0, 1.0e-4, levels=levels, max_level=2,
                            outlet_type="neumann", order=2, block_leaves=64, **options)

    f = flood(z)
    leaf_bed = f.z.copy()
    f.close()
    f = flood(z.astype(np.float64), precision="f64")
    f._handle("z").array[...] = leaf_bed.astype(cp.float64).reshape(f._handle("z").array.shape)  # same leaf beds
    f.run(300)
    ref = f.h[: f.tree.n].copy()
    f.close()
    errors = {}
    for frame in ("absolute", "relative"):
        f = flood(z, bed_frame=frame, blocks=True)
        f.run(300)
        errors[frame] = float(cp.abs(f.h[: f.tree.n].astype(cp.float64) - ref).max())
        f.close()
    assert errors["relative"] < 1.0e-6 < 1.0e-5 < errors["absolute"]
