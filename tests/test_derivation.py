"""
Unit 3: a recipe's parameters and data derived from its template's own ctx
chains and signature, checked at construction. Structural (no device
compile), so no backend init is needed.

Author: B.G (11/2026)
"""

import pytest

from pyfastflow.core.context.errors import BuildError
from pyfastflow.core.model import Group, Helper, Kernel, RecipeError


# module-level templates so inspect.getsource can recover them


def _kernel(ctx, z, s):
    for i in z:
        s[i] = ctx.K.get(0) + ctx.DT.get(i) * z[i]


def _helper(ctx, z, i):
    return ctx.NX.get(0) + z[i]


def _inner(ctx, i):
    return ctx.NX.get(i)


def _kernel_bad_call(ctx, z):
    for i in z:
        z[i] = ctx.foo(i)


def _kernel_deadend(ctx, z):
    for i in z:
        z[i] = ctx.g.bogus.get(0)


def _kernel_into_part(ctx, z):
    for i in z:
        z[i] = ctx.g.NX.get(0) + ctx.g.r(i)


def _kernel_no_ctx(z):
    pass


def test_kernel_derives_params_and_data_exactly():
    k = Kernel(_kernel)
    assert k.params == {"K", "DT"}
    assert k.data == ("z", "s")


def test_helper_does_not_turn_call_args_into_data():
    h = Helper(_helper)
    assert h.params == {"NX"}
    assert not hasattr(h, "data")  # z, i are device-call arguments


def test_bare_call_root_that_is_no_part_raises():
    with pytest.raises(RecipeError, match="foo"):
        Kernel(_kernel_bad_call)


def test_chain_into_a_part_must_resolve():
    with pytest.raises(RecipeError, match="bogus"):
        Kernel(_kernel_deadend, g=Helper(_inner))


def test_chain_into_a_group_reaches_its_params_and_parts():
    g = Group(params=("NX",), r=Helper(_inner))
    k = Kernel(_kernel_into_part, g=g)
    assert k.params == frozenset() and set(k.parts) == {"g"}


def test_dtypes_on_non_data_name_raises():
    with pytest.raises(RecipeError, match="not data arguments"):
        Kernel(_kernel, dtypes={"nope": "f32"})


def test_dtypes_attach_to_data_arguments():
    k = Kernel(_kernel, dtypes={"z": "f32"})
    assert k.dtypes == {"z": "f32"}


def test_first_argument_must_be_ctx():
    with pytest.raises(BuildError, match="ctx"):
        Kernel(_kernel_no_ctx)


def test_part_kinds():
    with pytest.raises(RecipeError, match="expected a Helper or Group"):
        Kernel(_kernel, g=Kernel(_kernel))
    with pytest.raises(RecipeError, match="reserved"):
        Kernel(_kernel, bk=Helper(_inner))


def test_group_params_are_all_explicit():
    g = Group(params=("NX",), r=Helper(_inner))
    assert g.params == {"NX"}
    assert set(g.parts) == {"r"}


def test_recipe_errors_are_build_errors():
    assert issubclass(RecipeError, BuildError)
