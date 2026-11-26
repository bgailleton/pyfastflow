"""GPU checks of the experimental MinVoellmyProgram: mass conservation, the
per-unit outflow of the open edges, a layer at rest below the friction
angle, and the edge-letter validation."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no cupy device", allow_module_level=True)
except Exception:
    pytest.skip("no cupy device", allow_module_level=True)

from pyfastflow.core import Backend
from pyfastflow.experimental.minvoellmy import MinVoellmyProgram

NY, NX = 96, 64


def _bed(east=0.0):
    yy, xx = np.mgrid[:NY, :NX].astype(np.float64)
    return 0.6 * (NY - yy) + 0.03 * (xx - NX / 2) ** 2 + east * xx


def _slab():
    yy, xx = np.mgrid[:NY, :NX].astype(np.float64)
    return np.maximum(0.0, 10.0 - ((yy - 25) ** 2 + (xx - NX / 2) ** 2) / 15.0)


def _model(precision="f32", bed=None, steps=800, **kw):
    dtype = np.float32 if precision == "f32" else np.float64
    m = MinVoellmyProgram(Backend.from_name("cupy"), nx=NX, ny=NY, precision=precision, **kw)
    m.b.from_numpy((_bed() if bed is None else bed).astype(dtype))
    m.h.from_numpy(np.zeros((NY, NX), dtype))
    m.initialize()
    m.release(_slab())
    m.run(steps)
    return m


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("edges", ["WWWW", "PPPP", "PWPW"])
def test_closed_or_periodic_edges_conserve_volume(precision, edges):
    m = _model(precision, edges=edges)
    released = _slab().sum()
    assert m.outflow == 0.0
    assert all(v == 0.0 for v in m.edge_outflow().values())
    assert np.isfinite(m.h.to_numpy()).all()
    assert abs(m.volume - released) < (1e-3 if precision == "f32" else 1e-8) * released


def test_open_edges_account_outflow_per_unit():
    m = _model(bed=_bed(east=-1.4), steps=1500, edges="WOOW",
               segments=(("S", 0, 10, "W"),))
    out = m.edge_outflow()
    released = _slab().sum()
    assert out["N"] == 0.0 and out["W"] == 0.0 and out[0] == 0.0
    assert out["E"] > 0.0 and out["S"] > 0.0
    assert sum(out.values()) == pytest.approx(m.outflow, rel=1e-12)
    assert m.volume + m.outflow == pytest.approx(released, rel=1e-4)


def test_layer_below_friction_angle_stays_at_rest():
    yy = np.mgrid[:NY, :NX][0].astype(np.float64)
    m = MinVoellmyProgram(Backend.from_name("cupy"), nx=NX, ny=NY, rheology="coulomb",
                          mu=0.5, edges="WWWW")
    m.b.from_numpy((0.2 * (NY - yy)).astype(np.float32))
    h0 = np.ones((NY, NX), np.float32)
    m.h.from_numpy(h0)
    m.initialize()
    m.run(200)
    assert np.array_equal(m.h.to_numpy(), h0)
    assert m.speed.max() == 0.0
    assert (m.stat.to_numpy() == 0).all()


@pytest.mark.parametrize("options, message", [
    (dict(edges="IWOW"), "W, O, P only"),
    (dict(edges="PWWW"), "opposite"),
    (dict(boundary="normal"), "set by edges"),
    (dict(edges="WWOW", segments=(("S", 5, 99, "O"),)), "start < stop"),
])
def test_invalid_edges_raise(options, message):
    with pytest.raises(ValueError, match=message):
        MinVoellmyProgram(Backend.from_name("cupy"), nx=NX, ny=NY, **options)
