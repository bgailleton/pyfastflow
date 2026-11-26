"""Unit 9 Program orchestration contract."""

import numpy as np
import pytest
import taichi as ti

from pyfastflow.core import Backend, HostBlockBuilder, KernelBuilder
from pyfastflow.core.context.program import Dim, ProgramBuilder
from pyfastflow.core.context.slot import ProgramError
from pyfastflow.flow import make_receivers
from pyfastflow.grid import make_grid_group, make_grid_parameters


def _increment(ctx):
    ctx.counter.set(ctx.counter.read() + 1)


def _copy(ctx, src: ti.template(), dst: ti.template()):
    for i in src:
        dst[i] = src[i]


def _counter_program():
    return (
        ProgramBuilder("CounterProgram")
        .param("counter", "scalar", "i32", value=0)
        .add("tick", lambda be, bundles, config: HostBlockBuilder(_increment).freeze(), bind={"counter": "counter"})
        .freeze()
    )


def test_program_rejects_backend_strings_before_allocating():
    with pytest.raises(TypeError, match="Backend"):
        _counter_program()("taichi")


def test_program_host_orchestration_state_and_close():
    import taichi as ti

    ti.init(arch=ti.cpu)
    prog = _counter_program()(Backend.from_name("taichi"))
    prog.tick(3)
    assert prog.counter.read() == 3
    snapshot = prog.state()
    assert snapshot["schema"] == "CounterProgram" and snapshot["version"] == 1
    prog.load_state(snapshot)
    prog.close()
    prog.close()
    with pytest.raises(ProgramError, match="closed"):
        prog.counter.read()


def test_program_pipeline_repeats_the_complete_chain():
    ti.init(arch=ti.cpu)
    P = (
        ProgramBuilder("PipelineProgram")
        .param("counter", "scalar", "i32", value=0)
        .add("tick", lambda be, bundles, config: HostBlockBuilder(_increment).freeze(),
             bind={"counter": "counter"})
        .pipeline("run_n_step", ("tick", "tick"))
        .freeze()
    )
    prog = P(Backend.from_name("taichi"))
    try:
        prog.run_n_step(3)
        assert prog.counter.read() == 6
    finally:
        prog.close()


@pytest.mark.parametrize("compact, expected", [(True, np.uint8), (False, np.float32)])
def test_program_data_dtype_can_follow_configuration(compact, expected):
    ti.init(arch=ti.cpu)
    P = (
        ProgramBuilder("ConfiguredDtypeProgram")
        .config("compact", choices=(False, True), default=True)
        .data("values", lambda config: "u8" if config["compact"] else "f32",
              (4,), role="output")
        .freeze()
    )
    prog = P(Backend.from_name("taichi"), compact=compact)
    try:
        assert prog.values.dtype == np.dtype(expected)
    finally:
        prog.close()


def test_program_auto_parameter_specialises_from_constructor():
    ti.init(arch=ti.cpu)
    P = (
        ProgramBuilder("AutoParameterProgram")
        .dim("ny").dim("nx")
        .config("ny").config("nx")
        .param("rate", "auto", "f32", value=0.5,
               shape=(Dim("ny"), Dim("nx")))
        .freeze()
    )

    scalar = P(Backend.from_name("taichi"), nx=3, ny=2)
    constant = P(Backend.from_name("taichi"), nx=3, ny=2, rate=0.25)
    field_values = np.arange(6, dtype=np.float32).reshape(2, 3)
    field = P(Backend.from_name("taichi"), nx=3, ny=2, rate=field_values)
    try:
        scalar.rate.set(0.75)
        assert scalar.rate.read() == pytest.approx(0.75)
        assert constant.rate.read() == pytest.approx(0.25)
        with pytest.raises(ProgramError, match="constant parameter"):
            constant.rate.set(0.5)
        np.testing.assert_array_equal(field.rate.to_numpy(), field_values)
        snapshot = field.state()
        field.rate.from_numpy(np.zeros_like(field_values))
        field.load_state(snapshot)
        np.testing.assert_array_equal(field.rate.to_numpy(), field_values)
    finally:
        scalar.close(); constant.close(); field.close()


def _grid_structure(be, *, nx, ny):
    return make_grid_group(be, topology="D8", boundary="normal", outlet="edge")


def _grid_params(be, pool, *, nx, ny):
    return make_grid_parameters(be, pool, nx, ny, 1.0, topology="D8", outlet="edge")


def test_program_bundle_expands_shared_grid_root():
    """A shared grid root must bind its redirected canonical leaves too."""
    import taichi as ti

    ti.init(arch=ti.cpu)
    P = (
        ProgramBuilder("ReceiverProgram")
        .dim("ny").dim("nx")
        .config("ny", default=3).config("nx", default=4)
        .data("z", "f32", (Dim("ny"), Dim("nx")), role="input")
        .data("rec", "i32", (Dim("ny"), Dim("nx")), role="output")
        .bundle("grid", _grid_structure, _grid_params, dims=("nx", "ny"))
        .add(
            "receivers",
            lambda be, bundles, config: make_receivers(be, bundles["grid"], topology="D8", mode="steepest")["receivers"],
            bind={"grid": "grid", "z": "z", "rec": "rec"},
        )
        .freeze()
    )
    prog = P(Backend.from_name("taichi"))
    prog.z.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4))
    prog.receivers()
    assert prog.rec.to_numpy().shape == (3, 4)
    prog.close()


def test_program_adopt_keeps_foreign_storage_alive():
    import taichi as ti

    ti.init(arch=ti.cpu)
    P = (
        ProgramBuilder("AdoptProgram")
        .dim("n").config("n", default=4)
        .data("z", "f32", (Dim("n"),), flat=False)
        .freeze()
    )
    foreign = ti.field(dtype=ti.f32, shape=(4,))
    foreign.from_numpy(np.arange(4, dtype=np.float32))
    prog = P(Backend.from_name("taichi"))
    prog.z.adopt(foreign)
    assert prog.z.array is foreign
    prog.close()
    np.testing.assert_array_equal(foreign.to_numpy(), np.arange(4, dtype=np.float32))


def test_program_restores_temp_placeholder_after_run():
    import taichi as ti

    ti.init(arch=ti.cpu)
    P = (
        ProgramBuilder("TempProgram")
        .dim("n").config("n", default=4)
        .data("src", "f32", (Dim("n"),), flat=False)
        .data("work", "f32", (Dim("n"),), lifetime="temp", flat=False)
        .add(
            "copy",
            lambda be, bundles, config: KernelBuilder(_copy, domain="src").freeze(),
            bind={"src": "src", "dst": "work"},
        )
        .freeze()
    )
    prog = P(Backend.from_name("taichi"))
    prog.src.from_numpy(np.arange(4, dtype=np.float32))
    prog.copy()
    state = prog._states["copy"]
    assert state.compiled.data_at("dst") is state.placeholders[0]
    assert prog._pool.stats()["in_use"] == 2  # persistent source + reserved placeholder
    prog.close()
    assert prog._pool.stats() == {"total": 0, "in_use": 0, "available": 0}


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


def _mesh_program():
    from pyfastflow.core import REQUIRED

    b = ProgramBuilder("MeshProgram").dim("n").config("n")
    b.structure("mesh", _Mesh, options={"size": REQUIRED, "tag": "x"}, dims=lambda m: m.dims)
    b.param("scale", "auto", "f32", value=2.0)
    b.data("a", "f32", (Dim("n"),), role="state")
    b.data("b", "f32", (Dim("n"),), role="state", when=lambda c: c["mesh"].tag == "x")
    b.transfer("mesh", [("b", "mean"), ("a", lambda p: ("depth", p.mesh.size))])
    return b.freeze(bases=(_MeshHost,))


def test_program_owns_a_structure_and_lists_its_transfers():
    ti.init(arch=ti.cpu)
    P = _mesh_program()
    with pytest.raises(ProgramError, match="required"):
        P(Backend.from_name("taichi"))
    prog = P(Backend.from_name("taichi"), size=5)
    mesh = prog.mesh
    assert isinstance(mesh, _Mesh) and prog.n == 5 and mesh.tag == "x"
    assert prog.a == "host" and prog.accessor("a").shape == (5,)
    assert [rule for _, rule in prog.transfer_fields("mesh")] == ["mean", ("depth", 5)]
    prog.close()
    assert mesh.closed
    prog = P(Backend.from_name("taichi"), size=3, tag="y")
    assert [rule for _, rule in prog.transfer_fields("mesh")] == [("depth", 3)]
    prog.close()
