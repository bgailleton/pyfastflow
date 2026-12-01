"""Compile kernel recipes against a namespace of values.

``Namespace(values, groups=None, alias=None)`` is what a recipe's names
resolve in. A parameter ``X`` read by a node whose enclosing parts (from the
kernel down) include one named like a group ``g`` with ``X`` among its
values resolves to ``groups[g][X]`` (the innermost such part wins);
otherwise ``alias.get(X, X)`` then its lower case are looked up in
``values`` (a ``CompileError`` when both are values); ``X.handle`` is the storage of the parameter ``X`` resolves to
(renames of ``X`` apply). Data arguments resolve the same way, without groups. A
parameter must resolve to a ``Parameter``, a data argument to a
``DataHandle``. ``ns.view(rename)`` is the same namespace with some names
renamed first (a sequence step's ``rename``); ``ns[name]`` reads a value,
as does ``ns.<name>`` for a name that is not a member of ``Namespace``
(``values``, ``groups``, ``alias``, ``view``, ``key``, ``param``, ``data``).
A name a ``Group`` declares in ``params`` must be in the namespace group of
its part name when that group exists (``CompileError`` otherwise, rather
than resolving in ``values``).

``ns.trace(name, scope)`` is the resolution of ``name`` with the rules it
went through; ``CompiledKernel.resolved()`` lists them for every name the
kernel reads.

``compile_kernel(kernel, be, ns, wait=True)`` returns a ``CompiledKernel``;
every parameter and data argument it resolves must belong to ``be``. On cupy,
the kernel's ``__global__`` text and the ``__device__`` text of every part
it reaches (named ``pf_<path>``, emitted callee first) become one module,
the scalar and field parameters a ``pf_params_t`` struct of pointers
(``p_<k>`` in order of first use) that the kernel takes by value as its last
argument and passes to every ``pf_<path>`` function (and to every other
``__device__`` function of the text that reads it or calls one that does),
consts literals; the
module holds no pointer, so kernels of the same text share one module. The
module is built (NVRTC, then the driver's PTX compilation) on a thread pool
shared by the process; ``CompiledKernel.wait()`` waits for it and raises a
``CompileError`` naming the kernel when it failed. ``wait=False`` returns
before that, so that several kernels build at once; the first launch waits.
On
Taichi / Quadrants,
``ctx`` becomes a tree of device views and compiled helper functions
injected into the template's globals.

A ``CompiledKernel`` holds its data handles by key (the name each argument
resolved to): ``swap(key, handle)`` re-points every argument of that key
without recompiling. ``set_extent(name, count)`` sets a run-time extent.
Calling it launches once (a closed one raises). ``close()`` releases what
it holds, as does the collection of a kernel never closed; a Parameter or
handle held by an open compiled kernel cannot be destroyed or released.

Author: B.G (11/2026)
"""

import ast
import copy
import linecache
import os
import re
import weakref
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

from ...core.pool.base import DataHandle
from ..context.bk import make_closure_bk
from ..context.ctx import CTX_PARAM_NAME
from ..context.errors import PyFastFlowError
from ..context.extent import Extent
from ..context.parameter import Parameter
from .recipe import ACCESSORS, Group, template_tree

DEFAULT_BLOCK = 256
"""cupy threads per block of a kernel without ``block``."""


class CompileError(PyFastFlowError):
    """A name that does not resolve, a wrong value kind or dtype, or an illegal access."""


def _short(dtype):
    import numpy as np

    try:
        return np.dtype(dtype).name
    except TypeError:
        return str(dtype)


class Namespace:
    """The values recipe names resolve in (module docstring)."""

    def __init__(self, values=None, groups=None, alias=None, *, _rename=None, _base=None):
        self.values = {} if values is None else values
        self.groups = {k: dict(v) for k, v in (groups or {}).items()}
        self.alias = dict(alias or {})
        self._rename = dict(_rename or {})
        self._base = _base

    def view(self, rename):
        """This namespace with the names of ``rename`` renamed first."""
        return Namespace(_rename=rename, _base=self) if rename else self

    def key(self, name, scope=()):
        """``(key, value)`` a name read under the parts ``scope`` resolves to."""
        return self.trace(name, scope)[:2]

    def trace(self, name, scope=()):
        """``(key, value, rules)``: ``key`` and ``rules``, the resolution rules
        applied in order (``"rename A -> B"``, ``"group g"``, ``"alias A -> B"``,
        ``"lower-case A -> a"``, ``"handle"``; empty for a direct hit)."""
        if self._base is not None:
            if name not in self._rename and name.endswith(".handle"):
                stem = name[:-7]
                new = self._rename.get(stem, stem) + ".handle"
            else:
                new = self._rename.get(name, name)
            key, value, rules = self._base.trace(new, scope)
            return key, value, ((f"rename {name} -> {new}",) if new != name else ()) + rules
        if name.endswith(".handle"):
            stem = name[:-7]
            # An alias ``X -> X.handle`` names the storage of ``X`` itself.
            if self.alias.get(stem) == name:
                key, value, rules = self._value(stem)
                rules = (f"alias {stem} -> {name}",) + rules
            else:
                key, value, rules = self.trace(stem)
            if isinstance(value, Parameter):
                return f"{key}.handle", value.handle(), rules + ("handle",)
        for part in reversed(scope):
            group = self.groups.get(part)
            if group is not None and name in group:
                return (part, name), group[name], (f"group {part}",)
        target = self.alias.get(name, name)
        rules = (f"alias {name} -> {target}",) if target != name else ()
        if target != name and target.endswith(".handle"):
            key, value, more = self.trace(target)
            return key, value, rules + more
        key, value, more = self._value(target, scope)
        return key, value, rules + more

    def _value(self, name, scope=()):
        if name != name.lower() and name in self.values and name.lower() in self.values:
            raise CompileError(f"{name!r} is ambiguous: both {name!r} and {name.lower()!r} are values"
                               + (f" (read under {'.'.join(scope)})" if scope else ""))
        for cand in (name, name.lower()):
            if cand in self.values:
                return cand, self.values[cand], ((f"lower-case {name} -> {cand}",) if cand != name else ())
        raise CompileError(f"{name!r} resolves to no value"
                           + (f" (read under {'.'.join(scope)})" if scope else ""))

    def param(self, name, scope=()):
        key, value = self.key(name, scope)
        if not isinstance(value, Parameter):
            raise CompileError(f"parameter {name!r} resolves to {key!r}, a {type(value).__name__}, not a Parameter")
        return value

    def data(self, name, dtype=None):
        key, value = self.key(name)
        if not isinstance(value, DataHandle):
            raise CompileError(f"data {name!r} resolves to {key!r}, a {type(value).__name__}, not a DataHandle")
        if dtype is not None and _short(value.dtype) != _short(dtype):
            raise CompileError(f"data {name!r}: expected dtype {dtype}, got {value.dtype}")
        return key, value

    def __getitem__(self, name):
        return self.key(name)[1]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return self.key(name)[1]

    def has_group(self, name):
        """Whether the root namespace has the group ``name``."""
        ns = self
        while ns._base is not None:
            ns = ns._base
        return name in ns.groups


Resolution = namedtuple("Resolution", "key rules kind")
"""How one name a kernel reads resolved (``CompiledKernel.resolved``)."""


_SWAPS = [0]
"""Count of data-argument changes by ``CompiledKernel.swap`` in this process:
a sequence's buffer key stays valid while it is unchanged."""


def swap_count():
    """The number of data-argument changes made by ``CompiledKernel.swap``."""
    return _SWAPS[0]


def _hold(obj, delta):
    if obj is not None and hasattr(obj, "_bound_by"):
        obj._bound_by += delta


def _unhold(held, args):
    """Release the holds of a kernel: its Parameters ``held`` and the
    handles of its data arguments ``args`` as they stand."""
    for obj in held + [a[1] for a in args]:
        _hold(obj, -1)


class CompiledKernel:
    """A launchable kernel (module docstring)."""

    def __init__(self, name, launch, args, held, *, block=None, size=None, extent=None, ready=None):
        self.name = name
        self._launch = launch
        self._ready = ready                    # waits for a module built in the background
        self._args = [list(a) for a in args]   # [key, handle, dtype]
        self._held = list(held)                # Parameters
        self._block = block
        self._size = size                      # int, or the index of a data argument
        self._extent = extent
        self._entries = None
        self._closed = False
        self._resolved = {}
        for obj in self._held + [a[1] for a in self._args]:
            _hold(obj, +1)
        # Releases the holds once: at close(), or when the kernel is collected unclosed.
        self._finalizer = weakref.finalize(self, _unhold, self._held, self._args)

    @property
    def keys(self):
        """The keys of its data arguments, in order."""
        return tuple(a[0] for a in self._args)

    def wait(self):
        """Wait until the kernel's module is built; ``CompileError`` when it failed."""
        if self._ready is not None:
            self._ready()

    def swap(self, key, handle):
        """Re-point every data argument of ``key``; False when there is none."""
        hit = False
        for arg in self._args:
            if arg[0] == key:
                if arg[2] is not None and _short(handle.dtype) != _short(arg[2]):
                    raise CompileError(f"swap({key!r}): expected dtype {arg[2]}, got {handle.dtype}")
                if arg[1] is not handle and not self._closed:
                    _hold(arg[1], -1)
                    _hold(handle, +1)
                    _SWAPS[0] += 1
                arg[1] = handle
                hit = True
        return hit

    def handle(self, key):
        """The handle of the data argument ``key``."""
        for arg in self._args:
            if arg[0] == key:
                return arg[1]
        raise CompileError(f"{self.name}: no data argument {key!r}")

    def resolved(self):
        """``{name: Resolution(key, rules, kind)}`` for every parameter and data
        argument the kernel reads: ``name`` as read (a parameter under parts
        prefixed by their path, ``"grid.DX"``), ``key`` what it resolved to,
        ``rules`` the rules applied (``Namespace.trace``), ``kind`` "const",
        "scalar", "field" or "data" and the dtype (``"field f32"``)."""
        return dict(self._resolved)

    @property
    def extent_names(self):
        return () if self._extent is None else (self._extent.name,)

    @property
    def extent_entries(self):
        return self._entries

    def set_extent(self, name, count):
        """Set run-time extent ``name``; False when it does not launch over it."""
        if self._extent is None or self._extent.name != name:
            return False
        self._entries = self._extent.entries(count)
        return True

    def launch_args(self):
        """The native buffers of the next launch, in argument order."""
        return [a[1].array for a in self._args]

    def __call__(self):
        if self._closed:
            raise CompileError(f"{self.name}: launched after close()")
        args = self.launch_args()
        if self._block is None:
            return self._launch(*args)
        if self._extent is not None:
            if self._entries is None:
                raise CompileError(f"{self.name}: extent {self._extent.name!r} was never set (set_extent)")
            if self._entries == 0:
                return None
            n = self._entries * int(self._extent.per)
        elif isinstance(self._size, tuple):
            n = int(self._args[self._size[0]][1].array.shape[0])
        else:
            n = self._size
        b = self._block
        return self._launch(*args, grid=((n + b - 1) // b,), block=(b,))

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._finalizer()

    def __repr__(self):
        return f"CompiledKernel({self.name}, data={list(self.keys)})"


def _check_writes(node, ns, path, label):
    for chain in node.chains:
        if chain[0] in node.params and chain[1] == "set_node" and ns.param(chain[0], path).mode == "const":
            raise CompileError(f"{label}: 'ctx.{'.'.join(chain)}' writes a const parameter")
    for name, part in node.parts.items():
        _check_writes(part, ns, path + (name,), label)


def _check_groups(node, ns, path, label):
    """Raise when a name a Group declares does not resolve in the group of its part name."""
    if isinstance(node, Group) and path and ns.has_group(path[-1]):
        for name in sorted(node.params):
            key, _ = ns.key(name, path)
            if not isinstance(key, tuple):
                raise CompileError(f"{label}: {name!r}, declared by the group part {'.'.join(path)!r}, is not in "
                                   f"the namespace group {path[-1]!r} (it would resolve to {key!r})")
    for name, part in node.parts.items():
        _check_groups(part, ns, path + (name,), label)


def _params(node, path=()):
    """``(name, scope)`` of every parameter read in ``node`` and its parts."""
    for chain in node.chains:
        if chain[0] in node.params:
            yield chain[0], path
        elif chain[0] in node.parts:
            part, scope = node.parts[chain[0]], path + (chain[0],)
            for seg in chain[1:]:
                if seg in part.parts:
                    part, scope = part.parts[seg], scope + (seg,)
                elif seg in part.params:
                    yield seg, scope
                    break
    for name, part in node.parts.items():
        yield from _params(part, path + (name,))


def _check_backend(kernel, ns, be, label):
    values = [(name, ns.param(name, scope)) for name, scope in _params(kernel)]
    values += [(name, ns.data(name)[1]) for name in kernel.data]
    for name, value in values:
        if value.backend != be:
            raise CompileError(f"{label}: {name!r} resolves to a {value.backend.name!r}-backend "
                               f"{type(value).__name__}, compiling on {be.name!r}")


def _resolutions(kernel, ns):
    out = {}
    for name, scope in _params(kernel):
        key, value, rules = ns.trace(name, scope)
        out[".".join(scope + (name,))] = Resolution(".".join(key) if isinstance(key, tuple) else key,
                                                     rules, f"{value.mode} {value.dtype}")
    for name in kernel.data:
        key, value, rules = ns.trace(name)
        out[name] = Resolution(key, rules, f"data {value.dtype}")
    return out


def _data(kernel, ns):
    args = []
    for name in kernel.data:
        dtype = kernel.dtypes.get(name)
        key, handle = ns.data(name, dtype)
        args.append((key, handle, dtype))
    return args


def compile_kernel(kernel, be, ns, wait=True):
    """Compile ``kernel`` on ``be`` against the namespace ``ns``; with
    ``wait`` false, a cupy module may still be building (module docstring)."""
    label = getattr(kernel.template, "__name__", None) or "kernel"
    _check_groups(kernel, ns, (), label)
    _check_backend(kernel, ns, be, label)
    _check_writes(kernel, ns, (), label)
    resolved = _resolutions(kernel, ns)
    if be.family == "closure":
        compiled = _compile_closure(kernel, be.module, ns, label)
    else:
        compiled = _compile_cupy(kernel, ns)
    compiled._resolved = resolved
    if wait:
        compiled.wait()
    return compiled


# ---------------------------------------------------------------- cupy


_SPAN_RE = re.compile(r"\$(\s*ctx\.[^$]*?)\$")
"""A ``$ctx....$`` span; anchored on ``ctx.`` so that a ``$`` elsewhere (a
comment) does not open one."""
_CALL_RE = re.compile(r"([\w.]+)\s*(?:\((.*)\))?\s*$", re.S)
_CONSTANT_DECL_RE = re.compile(r"__constant__\s+[\w:\*&]+\s+(\w+)\s*(?:\[[^\]]*\])?\s*=")

def _with_params(text, decl):
    """``text``, which starts at a ``__device__`` function's name end, with
    ``decl`` the first entry of that function's parameter list."""
    open_ = text.find("(")
    k = _closing(text, open_)
    inner = text[open_ + 1:k]
    inner = decl if inner.strip() in ("", "void") else f"{decl}, {inner}"
    return f"{text[:open_]}({inner}){text[k + 1:]}"


def _closing(text, open_, pair="()"):
    """The index of the bracket closing ``text[open_]`` (``pair`` its two characters)."""
    from ..context.cupy_backend import _closing as closing

    k = closing(text, open_, pair)
    if k == -1:
        raise CompileError(f"unbalanced {pair!r} in generated source")
    return k


def _thread_params(source, ref, name, emitted):
    """``source`` with ``ref`` the first parameter of every ``__device__``
    function outside ``emitted`` (the ``pf_<path>`` functions, which have
    it) that reads ``name`` or calls such a function, and ``name`` the first
    argument of every call to one."""
    from ..context.cupy_backend import _DEVICE_NAME_RE

    uses = re.compile(rf"\b{name}\b")
    funcs = {}  # function name -> [(name start, '(' index, ')' index, body or None)]
    for m in _DEVICE_NAME_RE.finditer(source):
        fn = m.group(1)
        if fn in emitted:
            continue
        open_ = source.index("(", m.end(1))
        close = _closing(source, open_, "()")
        rest = source[close + 1:].lstrip()
        body = None
        if rest.startswith("{"):
            brace = source.index("{", close)
            body = source[brace:_closing(source, brace, "{}") + 1]
        funcs.setdefault(fn, []).append((m.start(1), open_, close, body))
    need, grown = set(), True
    while grown:
        grown = False
        for fn, defs in funcs.items():
            if fn in need:
                continue
            for *_, body in defs:
                if body is not None and (uses.search(body) or any(
                        re.search(rf"\b{other}\s*\(", body) for other in need)):
                    need.add(fn)
                    grown = True
                    break
    if not need:
        return source
    edits = []  # (start, end, text)
    heads = {start for fn in need for start, *_ in funcs[fn]}
    for fn in need:
        for _, open_, close, _ in funcs[fn]:
            inner = source[open_ + 1:close]
            if inner.strip() in ("", "void"):
                edits.append((open_ + 1, close, ref))
            else:
                edits.append((open_ + 1, open_ + 1, f"{ref}, "))
        for m in re.finditer(rf"\b{fn}\s*\(", source):
            if m.start() in heads:
                continue
            after = source[m.end():].lstrip()
            edits.append((m.end(), m.end(), name if after.startswith(")") else f"{name}, "))
    for start, end, text in sorted(edits, reverse=True):
        source = source[:start] + text + source[end:]
    return source


class _Unit:
    def __init__(self, ns):
        self.ns = ns
        self.registry = {}      # uid -> {"ctype", "write", "array"}
        self.index = {}         # uid -> p_<k>
        self.held = {}
        self.device = {}        # c name -> text (None while emitting)
        self.order = []         # c names, callee first

    def pointer(self, param, write, local):
        from ..context.cupy_backend import _ctype

        uid = param.uid
        entry = self.registry.setdefault(uid, {"ctype": _ctype(param.backend_dtype), "write": False,
                                               "array": param.handle().array})
        entry["write"] |= write
        self.index.setdefault(uid, len(self.index))
        self.held[uid] = param
        mine = local.setdefault(uid, {"ctype": entry["ctype"], "write": False})
        mine["write"] |= write
        return f"p_{self.index[uid]}"

    def expand(self, param, method, args, local):
        from ..context.cupy_backend import _cuda_literal

        if method == "get":
            if param.mode == "const":
                return _cuda_literal(param.value, param.backend_dtype)
            p = self.pointer(param, False, local)
            return f"{p}[0]" if param.mode == "scalar" else f"{p}[{args[0] if args else '0'}]"
        if len(args) != 2:
            raise CompileError(f"{param.name}: set_node(node, value) takes two arguments")
        p = self.pointer(param, True, local)
        return f"{p}[0] = {args[1]}" if param.mode == "scalar" else f"{p}[{args[0]}] = {args[1]}"

    def resolve(self, segs, args, argstr, path, node, local):
        root = segs[0]
        if root in node.params:
            if len(segs) != 2 or segs[1] not in ACCESSORS:
                raise CompileError(f"'ctx.{'.'.join(segs)}': illegal parameter access")
            return self.expand(self.ns.param(root, path), segs[1], args, local)
        if root in node.parts:
            part = node.parts[root]
            if len(segs) == 1:
                if isinstance(part, Group):
                    raise CompileError(f"{'.'.join(path + (root,))!r}: a Group is not callable")
                from ..context.cupy_backend import PARAMS_NAME

                args = f", {argstr}" if argstr and argstr.strip() else ""
                return f"{self.emit(path + (root,), part)}({PARAMS_NAME}{args})"
            return self.resolve(segs[1:], args, argstr, path + (root,), part, local)
        raise CompileError(f"'ctx.{'.'.join(segs)}': no parameter or part {root!r}")

    def substitute(self, text, path, node, local):
        from ..context.cupy_backend import _split_args

        def repl(match):
            cm = _CALL_RE.match(match.group(1).strip())
            if cm is None:
                raise CompileError(f"malformed span: ${match.group(1)}$")
            segs = cm.group(1).split(".")
            if segs[0] != CTX_PARAM_NAME:
                raise CompileError(f"span '${match.group(1)}$' is not ctx-rooted")
            argstr = cm.group(2)
            args = _split_args(argstr) if argstr is not None else []
            return self.resolve(segs[1:], args, argstr, path, node, local)

        return _SPAN_RE.sub(repl, text)

    def emit(self, path, helper):
        from ..context.cupy_backend import _DEVICE_NAME_RE, PARAMS_REF, _insert_locals

        name = "pf_" + "_".join(path)
        if name in self.device:
            return name
        self.device[name] = None
        m = _DEVICE_NAME_RE.search(helper.template)
        if m is None:
            raise CompileError(f"{'.'.join(path)!r}: template has no __device__ function name")
        text = helper.template[:m.start(1)] + name + _with_params(helper.template[m.end(1):], PARAMS_REF)
        for orig in dict.fromkeys(_CONSTANT_DECL_RE.findall(text)):
            text = re.sub(rf"\b{re.escape(orig)}\b", f"{name}_{orig}", text)
        local = {}
        text = _insert_locals(self.substitute(text, path, helper, local), local, self.index)
        self.device[name] = text
        self.order.append(name)
        return name


_BUILDER = []


def _builder():
    """The thread pool building cupy modules, one per process."""
    if not _BUILDER:
        _BUILDER.append(ThreadPoolExecutor(max_workers=os.cpu_count() or 1, thread_name_prefix="pf-build"))
    return _BUILDER[0]


def _compile_cupy(kernel, ns):
    import cupy as cp

    from ..context.cupy_backend import (
        _KERNEL_NAME_RE,
        _kernel_signature,
        PARAMS_ARG,
        PARAMS_NAME,
        PARAMS_REF,
        _extract_name,
        _insert_locals,
        _param_block_source,
        _param_record,
    )

    unit = _Unit(ns)
    entry = _extract_name(_KERNEL_NAME_RE, kernel.template, "__global__")
    local = {}
    body = _insert_locals(unit.substitute(kernel.template, (), kernel, local), local, unit.index)
    sig = _kernel_signature(body)
    if sig is None:
        raise CompileError(f"{entry}: no __global__ signature to append {PARAMS_ARG!r} to")
    _, open_, close = sig
    args = body[open_ + 1:close]
    body = body[:open_ + 1] + (f"{args}, {PARAMS_ARG}" if args.strip() else PARAMS_ARG) + body[close:]
    if 'extern "C"' not in body:
        body = body.replace("__global__", 'extern "C" __global__', 1)
    source = "\n".join([_param_block_source(unit.registry, unit.index)]
                       + [unit.device[n] for n in unit.order] + [body])
    source = _thread_params(source, PARAMS_REF, PARAMS_NAME, set(unit.order))
    record = _param_record(unit.registry, unit.index)
    device = cp.cuda.Device().id

    def build():
        with cp.cuda.Device(device):
            return cp.RawModule(code=source).get_function(entry)

    future, built = _builder().submit(build), []

    def ready():
        if not built:
            try:
                built.append(future.result())
            except Exception as exc:  # noqa: BLE001 - any NVRTC / driver failure
                raise CompileError(f"{entry}: {type(exc).__name__}: {exc}") from exc
        return built[0]

    domain = kernel.domain
    size = extent = None
    if isinstance(domain, Extent):
        extent = domain
    elif isinstance(domain, str):
        if domain not in kernel.data:
            raise CompileError(f"{entry}: domain={domain!r} is not a data argument {list(kernel.data)}")
        size = (kernel.data.index(domain),)
    elif isinstance(domain, int):
        size = domain
    else:
        raise CompileError(f"{entry}: a cupy kernel needs domain= a data argument, an int or an Extent")

    def launch(*args, grid, block):
        return (built[0] if built else ready())(grid, block, (*args, record))

    return CompiledKernel(entry, launch, _data(kernel, ns), unit.held.values(),
                          block=kernel.block or DEFAULT_BLOCK, size=size, extent=extent, ready=ready)


# ---------------------------------------------------------------- closure


def _rebuild(template, ctx_obj, label):
    """``template`` recompiled without its ``ctx`` argument, ``ctx`` a global."""
    tree = template_tree(template)
    defs = [n for n in (tree.body if tree is not None else ()) if isinstance(n, ast.FunctionDef)]
    if not defs:
        raise CompileError(f"template {label!r}: no recoverable function source")
    fdef = copy.deepcopy(defs[0])
    args = fdef.args
    if args.posonlyargs and args.posonlyargs[0].arg == CTX_PARAM_NAME:
        args.posonlyargs = args.posonlyargs[1:]
    elif args.args and args.args[0].arg == CTX_PARAM_NAME:
        args.args = args.args[1:]
    else:
        raise CompileError(f"template {label!r}: first parameter must be {CTX_PARAM_NAME!r}")
    # Each argument annotation is bound to the value it evaluated to where the
    # template was defined, whatever the expression (`z: T`, `z: ti.template()`).
    notes = getattr(template, "__annotations__", {})
    bound = {}
    for arg in args.posonlyargs + args.args + args.kwonlyargs:
        if arg.annotation is not None and arg.arg in notes:
            name = f"_pf_annotation_{arg.arg}"
            arg.annotation = ast.Name(id=name, ctx=ast.Load())
            bound[name] = notes[arg.arg]
    source = ast.unparse(ast.fix_missing_locations(ast.Module(body=[fdef], type_ignores=[])))
    filename = f"<pf:{getattr(template, '__qualname__', label)}:{label}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    env = dict(getattr(template, "__globals__", {}))
    code, closure = getattr(template, "__code__", None), getattr(template, "__closure__", None)
    if code is not None and closure:
        env.update(zip(code.co_freevars, (c.cell_contents for c in closure)))
    env.update(bound)
    env[CTX_PARAM_NAME] = ctx_obj
    exec(compile(source, filename, "exec"), env)
    return env[fdef.name]


class _Ctx:
    """The ``ctx`` of a closure template: device views and parts."""


def _ctx_tree(path, node, ns, module, bk, held):
    ctx = _Ctx()
    ctx.bk = bk
    for name in node.params:
        param = ns.param(name, path)
        held[param.uid] = param
        setattr(ctx, name, param.device_view())
    for name, part in node.parts.items():
        sub = _ctx_tree(path + (name,), part, ns, module, bk, held)
        if isinstance(part, Group):
            setattr(ctx, name, sub)
            continue
        fn = module.func(_rebuild(part.template, sub, ".".join(path + (name,))))
        for attr, value in vars(sub).items():
            setattr(fn, attr, value)
        setattr(ctx, name, fn)
    return ctx


def _compile_closure(kernel, module, ns, label):
    if isinstance(kernel.domain, Extent):
        raise CompileError(f"{label}: run-time extents are cupy only")
    held = {}
    ctx = _ctx_tree((), kernel, ns, module, make_closure_bk(module), held)
    raw = module.kernel(_rebuild(kernel.template, ctx, "root"))
    return CompiledKernel(label, raw, _data(kernel, ns), held.values())


__all__ = ["CompileError", "CompiledKernel", "Namespace", "Resolution", "compile_kernel"]
