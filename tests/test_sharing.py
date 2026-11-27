"""
Unit 2: name resolution - one name, one value. A parameter read under a part
named like a namespace group resolves in that group (the innermost such part
wins), otherwise ``alias`` then the name and its lower case in the values;
a sequence step's renames apply first, nested ones innermost first;
``X.handle`` is the storage of the parameter ``X`` resolves to.

The resolution checks are pure python (``Namespace.key``); the compile checks
run on Taichi's CPU backend.

Author: B.G (11/2026)
"""

import numpy as np
import pytest
import taichi as ti

from pyfastflow.core import Backend
from pyfastflow.core.model import (CompileError, Group, Helper, Kernel, Namespace, Sequence, SequenceError,
                                   compile_sequence)

A, B, C = object(), object(), object()


def test_group_parameter_resolves_in_its_group():
    ns = Namespace({"NX": A}, groups={"grid": {"NX": B}})
    assert ns.key("NX", ("grid",)) == (("grid", "NX"), B)
    assert ns.key("NX", ("other",)) == ("NX", A)
    assert ns.key("NX") == ("NX", A)


def test_innermost_group_wins():
    ns = Namespace({}, groups={"outer": {"NX": A}, "inner": {"NX": B}})
    assert ns.key("NX", ("outer", "x", "inner"))[1] is B
    assert ns.key("NX", ("outer", "x"))[1] is A


def test_group_without_the_name_falls_back_to_values():
    ns = Namespace({"DX": A}, groups={"grid": {"NX": B}})
    assert ns.key("DX", ("grid",)) == ("DX", A)


def test_alias_then_lower_case():
    ns = Namespace({"drainage": A, "source": B}, alias={"q": "drainage"})
    assert ns.key("q") == ("drainage", A)
    assert ns.key("SOURCE") == ("source", B)
    with pytest.raises(CompileError, match="resolves to no value"):
        ns.key("missing")


def test_renames_apply_first_innermost_first():
    ns = Namespace({"z": A, "y": B})
    assert ns.view({"x": "y"}).key("x") == ("y", B)
    # a nested step's view stacks on its parent's: x -> y, then y -> z
    assert ns.view({"y": "z"}).view({"x": "y"}).key("x") == ("z", A)
    assert ns.view({}) is ns


@pytest.fixture
def taichi_cpu():
    ti.init(arch=ti.cpu)
    from pyfastflow.core.pool.taichi_pool import TaichiPool

    bk = Backend.from_name("taichi")
    pool = TaichiPool()
    yield bk, pool
    pool.clear_all(force=True)


def test_handle_follows_renames(taichi_cpu):
    bk, pool = taichi_cpu
    count = bk.ParameterCls("count", dtype="i32", mode="scalar", value=0, pool=pool)
    ns = Namespace({"count": count})
    key, handle = ns.view({"ndep": "count"}).key("ndep.handle")
    assert key == "count.handle" and handle is count.handle()
    # an alias X -> X.handle names the storage of X itself
    assert Namespace({"ndep": count}, alias={"ndep": "ndep.handle"}).key("ndep")[1] is count.handle()


def _read_nx(ctx, i):
    return ctx.NX.get(0)


def _read_both(ctx, out: ti.template()):
    for i in out:
        out[i] = ctx.a.grid.read(i) + ctx.b.grid.read(i) + ctx.NX.get(0)


def _add1(ctx, buf: ti.template()):
    for i in buf:
        buf[i] += 1


def test_one_group_entry_for_every_part(taichi_cpu):
    bk, pool = taichi_cpu
    grid = Group(params=("NX",), read=Helper(_read_nx))
    kernel = Kernel(_read_both, a=Group(grid=grid), b=Group(grid=grid))
    nx_grid = bk.ParameterCls("NX", dtype="f32", mode="scalar", value=10.0, pool=pool)
    nx_top = bk.ParameterCls("NX", dtype="f32", mode="scalar", value=1.0, pool=pool)
    out = pool.get_data("f32", (4,))
    run = compile_sequence(kernel, bk, Namespace({"NX": nx_top, "out": out}, groups={"grid": {"NX": nx_grid}}))
    run()
    np.testing.assert_allclose(out.to_numpy(), 21.0)
    nx_grid.set(100.0)
    run()
    np.testing.assert_allclose(out.to_numpy(), 201.0)
    run.close()


def test_renamed_steps_and_shared_subsequence(taichi_cpu):
    bk, pool = taichi_cpu
    inc = Kernel(_add1)
    twice = Sequence().add("first", inc, buf="a").add("second", inc, buf="b")
    seq = Sequence().add("one", twice).add("two", twice)
    a, b = pool.get_data("i32", (4,)), pool.get_data("i32", (4,))
    a.from_numpy(np.zeros(4, np.int32))
    b.from_numpy(np.full(4, 10, np.int32))
    run = compile_sequence(seq, bk, Namespace({"a": a, "b": b}))
    # the same sub-sequence under the same names compiles once
    assert len(run.kernels) == 2 and run.keys == {"a", "b"}
    run()
    np.testing.assert_array_equal(a.to_numpy(), 2)
    np.testing.assert_array_equal(b.to_numpy(), 12)
    run.close()


def test_sequence_step_errors():
    with pytest.raises(SequenceError, match="already"):
        Sequence().host("x", lambda ns: None).host("x", lambda ns: None)
    with pytest.raises(SequenceError, match="empty"):
        Sequence().add("x", Sequence())
    with pytest.raises(SequenceError, match="expected a Kernel or Sequence"):
        Sequence().add("x", Helper(_read_nx))
    with pytest.raises(SequenceError, match="non-empty"):
        compile_sequence(Sequence(), Backend.from_name("taichi"), Namespace({}))
