"""Conversion between ``core.context`` (old core) nodes and ``core.model``
recipes, for models of one core composing pieces of the other.

``adopt(node)``
    A ``FrozenHelper`` / ``FrozenGroup`` / ``FrozenKernel`` as a ``Helper``
    / ``Group`` / ``Kernel``: same templates, children as parts, a group's
    own PARAM slots as its ``params`` (its leaf shares are the group scope
    of ``Namespace``). A helper or kernel with shares of its own is refused.
``export(recipe)``
    A ``Helper`` / ``Group`` / ``Kernel`` as a frozen old-core node; an
    adopted node gives back the node it was adopted from. A group shares
    every leaf named like one of its params with it (``share_leaf``).
``export_routine(sequence)``
    A ``Sequence`` of kernel steps without renames as an unfrozen
    ``RoutineBuilder``.
``adopt_groups(bundles)``
    The old-core factory mapping ``bundles`` with every group adopted
    (``param``, ``data``, ``group_params`` read through).
``program_builder(model_cls, name)``
    A ``ProgramBuilder`` holding the declarations of ``model_cls``: dims,
    configs, parameters, data and groups as they are; every sequence
    ``factory(be, view, config)`` added as an old-core factory exporting
    what it returns (``alias`` kept).

Author: B.G (11/2026)
"""

from ..context.builder import GroupBuilder, HelperBuilder, KernelBuilder, share_leaf
from ..context.frozen import FrozenGroup, FrozenHelper, FrozenKernel
from ..context.program import REQUIRED as _OLD_REQUIRED
from ..context.program import Dim as _OldDim
from ..context.program import ProgramBuilder
from ..context.routine import RoutineBuilder
from ..context.slot import BuildError, SlotKind
from .model import REQUIRED, Dim, _Prod, _Sum
from .recipe import Group, Helper, Kernel
from .sequence import Sequence

_ORIGIN = {}  # id(recipe) -> (recipe, old node it was adopted from)


class BridgeError(BuildError):
    """A node or sequence with no counterpart in the other core."""


def adopt(node):
    """The ``core.model`` recipe of an old-core frozen node (module docstring)."""
    parts = {k: adopt(c) for k, c in node.children.items()}
    unfilled = node.slots.names(SlotKind.HELPER) - set(node.children)
    if unfilled:
        raise BridgeError(f"{node!r}: unfilled helper slots {sorted(unfilled)}")
    if isinstance(node, FrozenGroup):
        recipe = Group(params=node.slots.names(SlotKind.PARAM), **parts)
    elif node.shared:
        raise BridgeError(f"{node!r}: shares {dict(node.shared)} have no core.model counterpart")
    elif isinstance(node, FrozenKernel):
        dtypes = {s.name: s.dtype for s in node.slots
                  if s.kind is SlotKind.DATA and getattr(s, "dtype", None) is not None}
        recipe = Kernel(node.template, domain=node.domain, block=node.block, dtypes=dtypes, **parts)
    elif isinstance(node, FrozenHelper):
        recipe = Helper(node.template, **parts)
    else:
        raise BridgeError(f"cannot adopt {type(node).__name__}")
    _ORIGIN[id(recipe)] = (recipe, node)
    return recipe


def export(recipe):
    """The old-core frozen node of a recipe (module docstring)."""
    origin = _ORIGIN.get(id(recipe))
    if origin is not None and origin[0] is recipe:
        return origin[1]
    if isinstance(recipe, Kernel):
        b = KernelBuilder(recipe.template, domain=recipe.domain, block=recipe.block)
        for name, dtype in recipe.dtypes.items():
            b.data(name, dtype=dtype)
    elif isinstance(recipe, Group):
        b = GroupBuilder()
        for name in sorted(recipe.params):
            b.param(name)
    elif isinstance(recipe, Helper):
        b = HelperBuilder(recipe.template)
    else:
        raise BridgeError(f"cannot export {type(recipe).__name__}")
    for name, part in recipe.parts.items():
        b.compose(name, export(part))
    if isinstance(recipe, Group):
        for name in sorted(recipe.params):
            share_leaf(b, name)
    return b.freeze()


def export_routine(sequence):
    """An unfrozen ``RoutineBuilder`` of a sequence of kernels (module docstring)."""
    rb = RoutineBuilder()
    for step in sequence.steps:
        if step[0] != "kernel" or step[3]:
            raise BridgeError(f"step {step[1]!r}: only kernel steps without renames have a routine counterpart")
        rb.step(step[1], export(step[2]))
    return rb


class _Adopted(dict):
    __slots__ = ("_bundles",)

    def __init__(self, bundles):
        super().__init__({k: adopt(v) for k, v in bundles.items()})
        self._bundles = bundles

    def param(self, name): return self._bundles.param(name)
    def data(self, name): return self._bundles.data(name)
    def group_params(self, name): return self._bundles.bundle_params(name)


def adopt_groups(bundles):
    """The factory mapping ``bundles`` with its groups adopted (module docstring)."""
    return _Adopted(bundles)


def _old_axis(axis):
    if isinstance(axis, Dim): return _OldDim(axis.name)
    if isinstance(axis, _Prod):
        out = _old_axis(axis.factors[0])
        for f in axis.factors[1:]: out = out * _old_axis(f)
        return out
    if isinstance(axis, _Sum):
        out = _old_axis(axis.terms[0])
        for t in axis.terms[1:]: out = out + _old_axis(t)
        return out
    return axis


def _old_shape(shape):
    if callable(shape):
        return lambda config: tuple(_old_axis(a) for a in shape(config))
    return tuple(_old_axis(a) for a in shape)


def _old_factory(factory):
    def old(be, bundles, config):
        recipe = factory(be, adopt_groups(bundles), config)
        return export_routine(recipe).freeze() if isinstance(recipe, Sequence) else export(recipe)
    return old


def _old_group(build):
    return lambda be, **config: export(build(be, **config))


def program_builder(model_cls, name):
    """A ``ProgramBuilder`` of the declarations of ``model_cls`` (module docstring)."""
    d = model_cls._decl
    b = ProgramBuilder(name)
    for dim in d._dims:
        b.dim(dim)
    for c in d._config.values():
        b.config(c.name, choices=c.choices, default=_OLD_REQUIRED if c.default is REQUIRED else c.default)
    for p in d._params.values():
        b.param(p.name, p.mode, p.dtype, value=p.value, shape=_old_shape(p.shape),
                shape_source=p.shape_source, when=p.when)
    for x in d._data.values():
        b.data(x.name, x.dtype, _old_shape(x.shape), lifetime=x.lifetime, role=x.role, flat=x.flat,
               shape_source=x.shape_source, when=x.when, reset=x.reset)
    every = tuple(c for c in d._config if c not in d._dims)
    for group, (build, params) in d._groups.items():
        b.bundle(group, _old_group(build), params, dims=tuple(d._dims), config=every)
    if d._structures or d._transfers:
        raise BridgeError(f"{model_cls.__name__}: structures have no ProgramBuilder export")
    for seq, (factory, alias) in d._sequences.items():
        b.add(seq, _old_factory(factory), alias=alias)
    return b


__all__ = ["BridgeError", "adopt", "adopt_groups", "export", "export_routine", "program_builder"]
