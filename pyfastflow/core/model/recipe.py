"""Kernel, helper and group recipes.

A recipe is immutable pure structure: a template plus the parts composed
into it. Nothing is bound to it; the values its template reads are resolved
by name when it is compiled (``compile.py``, ``Namespace``).

``Helper(template, **parts)``
    A device function. Its template is a python ``def`` (Taichi /
    Quadrants) or CUDA text (cupy): one ``__device__`` function, optionally
    with ``__constant__`` declarations, and nothing else at top level (the
    compile renames these per part path; another function, a type or a
    macro would be defined again for each path).
``Kernel(template, *, domain=None, block=None, dtypes=None, **parts)``
    A device entry point. Its data are the template's arguments after
    ``ctx`` (python) or the ``__global__`` parameters (cupy); ``dtypes``
    maps some of them to a required dtype. ``domain`` and ``block`` are the
    cupy launch: ``domain`` an int (threads), the name of a data argument
    (its length at launch) or an ``Extent`` (``core.context.extent``).
``Group(params=(), **parts)``
    A navigable namespace of parts, no template, not callable. ``params``
    are the names its subtree reads from the group itself: a leaf of one of
    those names anywhere under a part named like a namespace group resolves
    in that group (``Namespace``).

A template reads a parameter ``X`` as ``ctx.X.get(i)`` / ``ctx.X.set_node(i,
v)`` (``$ctx.X.get(i)$`` in CUDA text) and a part ``p`` as ``ctx.p(...)``
(a helper call) or ``ctx.p.<member>``; ``ctx.bk.*`` are the closure
backend intrinsics (``core.context.bk``). Every ``ctx`` chain is checked at
construction: a root that is not a part must be a two-segment parameter
access, a chain into a part must end at one of its parts or its own
parameters. ``params`` of a recipe are the parameter names its own
template reads.

Author: B.G (11/2026)
"""

import ast
import inspect
import textwrap
from functools import lru_cache

from ..context.bk import RESERVED_BK_NAME
from ..context.contract import extract_cupy_contract, extract_python_contract
from ..context.ctx import CTX_PARAM_NAME
from ..context.errors import BuildError

ACCESSORS = ("get", "set_node")


class RecipeError(BuildError):
    """A template whose ``ctx`` chains, signature or parts are inconsistent."""


@lru_cache(maxsize=256)
def template_tree(template):
    """The parsed AST of a python template (None without source)."""
    try:
        source = inspect.getsource(template)
    except (OSError, TypeError):
        return None
    try:
        return ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return None


def data_args(template) -> list:
    """The data argument names of a kernel template, in order."""
    if isinstance(template, str):
        from ..context.cupy_backend import _kernel_signature, _split_args

        sig = _kernel_signature(template)
        if sig is None:
            raise RecipeError("template has no recoverable __global__ signature")
        argstr = template[sig[1] + 1:sig[2]].strip()
        return [p.strip().rsplit(None, 1)[-1].lstrip("*") for p in (_split_args(argstr) if argstr else [])]
    names = list(inspect.signature(template).parameters)
    if not names or names[0] != CTX_PARAM_NAME:
        raise RecipeError(f"template {getattr(template, '__name__', '?')!r}: first parameter must be {CTX_PARAM_NAME!r}")
    return names[1:]


def _label(template):
    return getattr(template, "__name__", "<cuda>" if isinstance(template, str) else repr(template))


def _check_into(chain, part, label):
    """Raise unless ``chain`` (rooted at ``part``) ends at a part or a parameter of it."""
    node, segs = part, chain[1:]
    for k, seg in enumerate(segs):
        if seg in node.parts:
            node = node.parts[seg]
            continue
        if seg in node.params and (segs[k + 1:] == () or (len(segs) == k + 2 and segs[k + 1] in ACCESSORS)):
            return
        raise RecipeError(f"{label}: 'ctx.{'.'.join(chain)}' does not resolve: {seg!r} is neither a part "
                          f"nor a parameter of {'.'.join(chain[:k + 1])!r}")


class _Recipe:
    __slots__ = ("template", "parts", "params", "chains")
    KIND = None

    def __init__(self, template, parts):
        for name, part in parts.items():
            if name == RESERVED_BK_NAME:
                raise RecipeError(f"part name {RESERVED_BK_NAME!r} is reserved for backend intrinsics")
            if not isinstance(part, (Helper, Group)) or isinstance(part, Kernel):
                raise RecipeError(f"part {name!r}: expected a Helper or Group, got {type(part).__name__}")
        self.template = template
        self.parts = dict(parts)
        if template is None:
            self.chains, self.params = frozenset(), frozenset()
            return
        contract = (extract_cupy_contract(template) if isinstance(template, str)
                    else extract_python_contract(template))
        self.chains = contract.chains
        params, label = set(), _label(template)
        for chain in self.chains:
            root = chain[0]
            if root == RESERVED_BK_NAME:
                continue
            if root in self.parts:
                _check_into(chain, self.parts[root], label)
            elif len(chain) == 2 and chain[1] in ACCESSORS:
                params.add(root)
            else:
                raise RecipeError(f"{label}: 'ctx.{'.'.join(chain)}' names no part {root!r} "
                                  f"(a parameter is read as ctx.{root}.get(...))")
        self.params = frozenset(params)

    def __repr__(self):
        return f"{type(self).__name__}({_label(self.template)}, parts={sorted(self.parts)})"


class Helper(_Recipe):
    """A device function recipe (module docstring)."""

    __slots__ = ()
    KIND = "helper"

    def __init__(self, template, /, **parts):
        if isinstance(template, str):
            from ..context.cupy_backend import _helper_text_problem

            problem = _helper_text_problem(template)
            if problem is not None:
                raise RecipeError(f"Helper: {problem}")
        super().__init__(template, parts)


class Group(_Recipe):
    """A namespace of parts reading ``params`` from its group (module docstring)."""

    __slots__ = ()
    KIND = "group"

    def __init__(self, params=(), **parts):
        super().__init__(None, parts)
        self.params = frozenset(params)


class Kernel(_Recipe):
    """A device entry point recipe (module docstring)."""

    __slots__ = ("data", "dtypes", "domain", "block")
    KIND = "kernel"

    def __init__(self, template, /, *, domain=None, block=None, dtypes=None, **parts):
        super().__init__(template, parts)
        self.data = tuple(data_args(template))
        self.dtypes = dict(dtypes or {})
        unknown = set(self.dtypes) - set(self.data)
        if unknown:
            raise RecipeError(f"{_label(template)}: dtypes {sorted(unknown)} are not data arguments {list(self.data)}")
        self.domain = domain
        self.block = block


__all__ = ["Group", "Helper", "Kernel", "RecipeError"]
