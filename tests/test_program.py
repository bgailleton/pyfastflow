"""Unit 9 Model orchestration contract."""

import numpy as np
import pytest
import taichi as ti

from pyfastflow.core import Backend
import inspect

from pyfastflow.core.context.errors import DeclarationError, ProgramError
from pyfastflow.core.pool.base import PoolError
from pyfastflow.core.model import REQUIRED, Dim, Kernel, Model, Sequence
from pyfastflow.flow import make_receivers
from pyfastflow.grid import make_grid_group, make_grid_parameters


def _increment(ns):
    ns.counter.set(ns.counter.read() + 1)


def _copy(ctx, src: ti.template(), dst: ti.template()):
    for i in src:
        dst[i] = src[i]


class CounterModel(Model):
    @classmethod
    def declare(cls, d):
        d.param("counter", "scalar", "i32", value=0)
        d.sequence("tick", lambda be, view, config: Sequence().host("tick", _increment))
        d.pipeline("run_n_step", ("tick", "tick"))


def test_model_accepts_a_backend_name():
    ti.init(arch=ti.cpu)
    model = CounterModel("taichi")
    assert model._be is Backend.from_name("taichi")
    model.close()
    with pytest.raises(TypeError, match="Backend"):
        CounterModel(3)


def test_model_host_orchestration_state_and_close():
    ti.init(arch=ti.cpu)
    model = CounterModel(Backend.from_name("taichi"))
    model.tick(3)
    assert model.counter.read() == 3
    snapshot = model.state()
    assert snapshot["schema"] == "CounterModel" and snapshot["version"] == 2
    model.counter.set(0)
    model.load_state(snapshot)
    assert model.counter.read() == 3
    model.close()
    model.close()
    with pytest.raises(ProgramError, match="closed"):
        model.counter.read()


def test_model_pipeline_repeats_the_complete_chain():
    ti.init(arch=ti.cpu)
    model = CounterModel(Backend.from_name("taichi"))
    try:
        model.run_n_step(3)
        assert model.counter.read() == 6
    finally:
        model.close()


class ConfiguredDtypeModel(Model):
    @classmethod
    def declare(cls, d):
        d.config("compact", choices=(False, True), default=True)
        d.data("values", lambda config: "u8" if config["compact"] else "f32", (4,), role="output")


@pytest.mark.parametrize("compact, expected", [(True, np.uint8), (False, np.float32)])
def test_model_data_dtype_can_follow_configuration(compact, expected):
    ti.init(arch=ti.cpu)
    model = ConfiguredDtypeModel(Backend.from_name("taichi"), compact=compact)
    try:
        assert model.values.dtype == np.dtype(expected)
    finally:
        model.close()


class AutoParameterModel(Model):
    @classmethod
    def declare(cls, d):
        d.dim("ny").dim("nx").config("ny").config("nx")
        d.param("rate", "auto", "f32", value=0.5, shape=(Dim("ny"), Dim("nx")))


def test_model_auto_parameter_specialises_from_constructor():
    ti.init(arch=ti.cpu)
    be = Backend.from_name("taichi")
    scalar = AutoParameterModel(be, nx=3, ny=2)
    constant = AutoParameterModel(be, nx=3, ny=2, rate=0.25)
    field_values = np.arange(6, dtype=np.float32).reshape(2, 3)
    field = AutoParameterModel(be, nx=3, ny=2, rate=field_values)
    try:
        scalar.rate.set(0.75)
        assert scalar.rate.read() == pytest.approx(0.75)
        assert constant.rate.read() == pytest.approx(0.25)
        with pytest.raises(ProgramError, match="is a const"):
            constant.rate.set(0.5)
        np.testing.assert_array_equal(field.rate.to_numpy(), field_values)
        snapshot = field.state()
        field.rate.from_numpy(np.zeros_like(field_values))
        field.load_state(snapshot)
        np.testing.assert_array_equal(field.rate.to_numpy(), field_values)
    finally:
        scalar.close(); constant.close(); field.close()


class ReceiverModel(Model):
    @classmethod
    def declare(cls, d):
        d.dim("ny").dim("nx").config("ny", default=3).config("nx", default=4)
        d.data("z", "f32", (Dim("ny"), Dim("nx")), role="input")
        d.data("rec", "i32", (Dim("ny"), Dim("nx")), role="output")
        d.group("grid", lambda be, **_: make_grid_group(be, topology="D8", boundary="normal", outlet="edge"),
                lambda be, pool, *, nx, ny, **_: make_grid_parameters(be, pool, nx, ny, 1.0, topology="D8",
                                                                      outlet="edge"))
        d.sequence("receivers", lambda be, view, config: make_receivers(
            be, view["grid"], topology="D8", mode="steepest")["receivers"])


def test_model_group_resolves_every_grid_leaf():
    """Every leaf under the part ``grid`` reads the model group's parameters."""
    ti.init(arch=ti.cpu)
    model = ReceiverModel(Backend.from_name("taichi"))
    z = np.arange(12, dtype=np.float32).reshape(3, 4)
    model.z.from_numpy(z)
    model.receivers()
    rec = model.rec.to_numpy()
    assert rec.shape == (3, 4)
    # z = row * 4 + col: cell 5 drains up (slope 4) rather than diagonally
    # (5 / sqrt(2)); the edge cells are outlets
    flat = rec.ravel()
    assert flat[0] == 0 and flat[5] == 1
    model.close()


class AdoptModel(Model):
    @classmethod
    def declare(cls, d):
        d.dim("n").config("n", default=4)
        d.data("z", "f32", (Dim("n"),), flat=False)


def test_model_adopt_keeps_foreign_storage_alive():
    ti.init(arch=ti.cpu)
    foreign = ti.field(dtype=ti.f32, shape=(4,))
    foreign.from_numpy(np.arange(4, dtype=np.float32))
    model = AdoptModel(Backend.from_name("taichi"))
    model.z.adopt(foreign)
    assert model.z.array is foreign
    model.close()
    np.testing.assert_array_equal(foreign.to_numpy(), np.arange(4, dtype=np.float32))


class TempModel(Model):
    @classmethod
    def declare(cls, d):
        d.dim("n").config("n", default=4)
        d.data("src", "f32", (Dim("n"),), flat=False)
        d.data("work", "f32", (Dim("n"),), lifetime="temp", flat=False)
        d.sequence("copy", lambda be, view, config: Kernel(_copy), alias={"dst": "work"})


def test_model_restores_temp_placeholder_after_run():
    ti.init(arch=ti.cpu)
    model = TempModel(Backend.from_name("taichi"))
    model.src.from_numpy(np.arange(4, dtype=np.float32))
    model.copy()
    state = model._compiled["copy"]
    assert state.seq.kernels[0].handle("work") is state.placeholders["work"]
    assert model._pool.stats()["in_use"] == 2  # persistent source + reserved placeholder
    model.close()
    assert model._pool.stats() == {"total": 0, "in_use": 0, "available": 0}


class _Mesh:
    """Stand-in structure: records its options and whether it was closed."""

    def __init__(self, be, pool, *, size, tag):
        self.size, self.tag, self.closed = size, tag, False

    @property
    def dims(self):
        return {"n": self.size}

    def close(self):
        self.closed = True


class _MeshHost:
    @property
    def a(self):
        return "host"


class MeshModel(_MeshHost, Model):
    @classmethod
    def declare(cls, d):
        d.dim("n").config("n")
        d.structure("mesh", _Mesh, options={"size": REQUIRED, "tag": "x"}, dims=lambda m: m.dims)
        d.param("scale", "auto", "f32", value=2.0)
        d.data("a", "f32", (Dim("n"),), role="state")
        d.data("b", "f32", (Dim("n"),), role="state", when=lambda c: c["mesh"].tag == "x")
        d.transfer("mesh", [("b", "mean"), ("a", lambda p: ("depth", p.mesh.size))])


def test_model_owns_a_structure_and_lists_its_transfers():
    ti.init(arch=ti.cpu)
    with pytest.raises(ProgramError, match="required"):
        MeshModel(Backend.from_name("taichi"))
    model = MeshModel(Backend.from_name("taichi"), size=5)
    mesh = model.mesh
    assert isinstance(mesh, _Mesh) and model.n == 5 and mesh.tag == "x"
    assert model.a == "host" and model.accessor("a").shape == (5,)
    assert [rule for _, rule in model.transfer_fields("mesh")] == ["mean", ("depth", 5)]
    model.close()
    assert mesh.closed
    model = MeshModel(Backend.from_name("taichi"), size=3, tag="y")
    assert [rule for _, rule in model.transfer_fields("mesh")] == [("depth", 3)]
    model.close()


def test_model_generated_methods_take_n_and_run_returns_none():
    ti.init(arch=ti.cpu)
    model = CounterModel("taichi")
    try:
        assert model.tick(n=3) is None
        assert model.counter.read() == 3
        assert Model.run(model, "tick", 2) is None
        assert model.counter.read() == 5
    finally:
        model.close()


def _read_work(ns):
    ns["seen"].from_numpy(ns["work"].to_numpy())


class TempHostModel(Model):
    @classmethod
    def declare(cls, d):
        d.dim("n").config("n", default=4)
        d.data("src", "f32", (Dim("n"),), flat=False)
        d.data("seen", "f32", (Dim("n"),), flat=False)
        d.data("work", "f32", (Dim("n"),), lifetime="temp", flat=False)
        d.sequence("copy", lambda be, view, config: Sequence().add("copy", Kernel(_copy), dst="work")
                   .host("read", _read_work))


def test_model_host_step_reads_the_temp_buffer_of_the_run():
    ti.init(arch=ti.cpu)
    model = TempHostModel("taichi")
    try:
        model.src.from_numpy(np.arange(4, dtype=np.float32) + 7)
        model.copy()
        np.testing.assert_array_equal(model.seen.to_numpy(), np.arange(4, dtype=np.float32) + 7)
        # between runs the kernels hold a one-element placeholder
        assert tuple(model._temps["work"].shape) == (1,)
    finally:
        model.close()


def test_model_runnable_hiding_an_attribute_raises():
    with pytest.raises(DeclarationError, match="would hide"):
        class Shadow(Model):
            @classmethod
            def declare(cls, d):
                d.sequence("close", lambda be, view, config: Sequence().host("x", _increment))


class DimArgModel(Model):
    @classmethod
    def declare(cls, d):
        d.dim("n")
        d.data("a", "f32", (Dim("n"),))


def test_model_dim_is_a_constructor_argument():
    ti.init(arch=ti.cpu)
    model = DimArgModel("taichi", n=3)
    try:
        assert model.n == 3 and model.a.shape == (3,)
    finally:
        model.close()


def test_model_describe_and_signature():
    text = AutoParameterModel.describe()
    assert "param rate: auto f32" in text and "dims: ny, nx" in text
    sig = inspect.signature(AutoParameterModel)
    assert list(sig.parameters) == ["be", "pool", "graph_unroll", "ny", "nx", "rate"]
    assert sig.parameters["nx"].default is inspect.Parameter.empty
    assert sig.parameters["rate"].default == 0.5


def _bump_k(ctx, a: ti.template()):
    for i in a:
        a[i] = a[i] + ctx.STEP.get(0)


class LoopModel(Model):
    @classmethod
    def declare(cls, d):
        d.dim("n").config("n", default=4)
        d.param("step", "scalar", "f32", value=1.0)
        d.data("a", "f32", (Dim("n"),), flat=False)
        d.sequence("bump", lambda be, view, config: Sequence().loop(
            "outer", Sequence().loop("inner", Sequence().add("k", Kernel(_bump_k)), 3), 2))
        d.sequence("once", lambda be, view, config: Kernel(_bump_k))
        d.pipeline("both", ("once", "bump"))


def test_model_trip_counts_by_loop_path_and_resolutions():
    ti.init(arch=ti.cpu)
    model = LoopModel("taichi")
    try:
        model.bump()
        assert model.last_trip_counts("bump") == {"outer.inner": (3, 3), "outer": (2,)}
        np.testing.assert_array_equal(model.a.to_numpy(), np.full(4, 6, np.float32))
        model.both()
        assert model.last_trip_counts("both") == {"bump.outer.inner": (3, 3), "bump.outer": (2,)}
        res = model.resolved("bump")["outer.inner.k"]
        assert res["STEP"].key == "step" and res["STEP"].rules == ("lower-case STEP -> step",)
        assert res["STEP"].kind == "scalar f32" and res["a"].kind == "data f32"
    finally:
        model.close()


def test_model_close_raises_what_failed_after_closing_everything():
    ti.init(arch=ti.cpu)
    model = DimArgModel("taichi", n=3)
    model._pool.release_data(model._data["a"])
    with pytest.raises(PoolError, match="already available"):
        model.close()
    assert model._closed and not model._data


class _StatefulMesh(_Mesh):
    def __init__(self, be, pool, *, size, tag):
        super().__init__(be, pool, size=size, tag=tag)
        self.leaves = [1, 2]

    def state(self):
        return {"leaves": list(self.leaves)}

    def load_state(self, payload):
        self.leaves = list(payload["leaves"])


class StatefulMeshModel(Model):
    loaded = 0

    @classmethod
    def declare(cls, d):
        d.dim("n").config("n")
        d.structure("mesh", _StatefulMesh, options={"size": REQUIRED, "tag": "x"}, dims=lambda m: m.dims)
        d.data("a", "f32", (Dim("n"),))

    def _structures_loaded(self):
        self.loaded += 1


def test_model_state_saves_and_restores_structures():
    ti.init(arch=ti.cpu)
    model = StatefulMeshModel("taichi", size=3)
    try:
        model.a.from_numpy(np.arange(3, dtype=np.float32))
        snapshot = model.state()
        assert snapshot["structures"] == {"mesh": {"leaves": [1, 2]}}
        model.mesh.leaves = [9]
        model.a.from_numpy(np.zeros(3, dtype=np.float32))
        model.load_state(snapshot)
        assert model.mesh.leaves == [1, 2] and model.loaded == 1
        np.testing.assert_array_equal(model.a.to_numpy(), np.arange(3, dtype=np.float32))
    finally:
        model.close()
    plain = MeshModel("taichi", size=2)
    try:
        with pytest.raises(ProgramError, match="has no state"):
            plain.state()
    finally:
        plain.close()


class ConditionalModel(Model):
    @classmethod
    def declare(cls, d):
        d.config("extra", choices=(False, True), default=False)
        d.param("counter", "scalar", "i32", value=0)
        d.param("gain", "scalar", "f32", value=1.0, when=lambda config: config["extra"])
        d.sequence("tick", lambda be, view, config: Sequence().host("tick", _increment))
        d.sequence("bonus", lambda be, view, config: Sequence().host("bonus", _increment),
                   when=lambda config: config["extra"])
        d.pipeline("both", ("tick", "bonus"))


@pytest.mark.parametrize("extra", [False, True])
def test_model_sequence_when(extra):
    ti.init(arch=ti.cpu)
    model = ConditionalModel("taichi", extra=extra)
    try:
        assert model.runnable_active("tick")
        assert model.parameter_names() == (("counter", "gain") if extra else ("counter",))
        assert model.runnable_active("bonus") is extra and model.runnable_active("both") is extra
        model.compile()
        assert ("bonus" in model._compiled) is extra and ("both" in model._compiled) is extra
        if extra:
            model.both()
            assert model.counter.read() == 2
        else:
            with pytest.raises(ProgramError, match="inactive"):
                model.bonus()
            with pytest.raises(ProgramError, match="inactive"):
                model.both()
        assert "sequence bonus() conditional" in ConditionalModel.describe()
    finally:
        model.close()


_CUPY_OK = 'extern "C" __global__ void pf_test_ok(float* a) { a[threadIdx.x] += 1.0f; }'
_CUPY_BAD = 'extern "C" __global__ void pf_test_bad(float* a) { a[0] = ; }'


class BuildFailureModel(Model):
    @classmethod
    def declare(cls, d):
        d.data("a", "f32", (4,), role="output")
        d.sequence("good", lambda be, view, config: Kernel(_CUPY_OK, domain=4, block=4))
        d.sequence("broken", lambda be, view, config: Kernel(_CUPY_BAD, domain=1, block=1))
        d.pipeline("both", ("good", "broken"))


def test_model_compile_drops_what_failed_to_build():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("no CUDA device")
    from pyfastflow.core.model import CompileError
    model = BuildFailureModel("cupy")
    try:
        with pytest.raises(CompileError, match="pf_test_bad"):
            model.compile()
        assert set(model._compiled) == {"good"}
        model.a.from_numpy(np.zeros(4, dtype=np.float32))
        model.good()
        assert np.array_equal(model.a.to_numpy(), np.ones(4, dtype=np.float32))
        with pytest.raises(CompileError, match="pf_test_bad"):
            model.broken()
    finally:
        model.close()
