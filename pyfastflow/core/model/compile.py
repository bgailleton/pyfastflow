"""Compile kernel recipes against a namespace of values.

``Namespace(values, groups=None, alias=None)`` is what a recipe's names
resolve in. A parameter ``X`` read by a node whose enclosing parts (from the
kernel down) include one named like a group ``g`` with ``X`` among its
values resolves to ``groups[g][X]`` (the innermost such part wins);
otherwise ``alias.get(X, X)`` then its lower case are looked up in
``values``. Data arguments resolve the same way, without groups. A
parameter must resolve to a ``Parameter``, a data argument to a
``DataHandle``. ``ns.view(rename)`` is the same namespace with some names
renamed first (a sequence step's ``rename``); ``ns.<name>`` reads a value.

``compile_kernel(kernel, be, ns)`` returns a ``CompiledKernel``. On cupy,
the kernel's ``__global__`` text and the ``__device__`` text of every part
it reaches (named ``pf_<path>``, emitted callee first) become one module,
the scalar and field parameters a ``pf_params`` constant block of pointers
(``p_<k>`` in order of first use), consts literals. On Taichi / Quadrants,
``ctx`` becomes a tree of device views and compiled helper functions
injected into the template's globals.

A ``CompiledKernel`` holds its data handles by key (the name each argument
resolved to): ``swap(key, handle)`` re-points every argument of that key
without recompiling. ``set_extent(name, count)`` sets a run-time extent.
Calling it launches once. ``close()`` releases what it holds; a Parameter
or handle held by an open compiled kernel cannot be destroyed or released.

Author: B.G (11/2026)
"""

import ast
import copy
import linecache
import re
import weakref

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
        if self._base is not None:
            return self._base.key(self._rename.get(name, name), scope)
        for part in reversed(scope):
            group = self.groups.get(part)
            if group is not None and name in group:
                return (part, name), group[name]
        name = self.alias.get(name, name)
        for cand in (name, name.lower()):
            if cand in self.values:
                return cand, self.values[cand]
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

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return self.key(name)[1]


def _hold(obj, delta):
    if obj is not None and hasattr(obj, "_bound_by"):
        obj._bound_by += delta


class CompiledKernel:
    """A launchable kernel (module docstring)."""

    def __init__(self, name, launch, args, held, *, block=None, size=None, extent=None):
        self.name = name
        self._launch = launch
        self._args = [list(a) for a in args]   # [key, handle, dtype]
        self._held = list(held)                # Parameters
        self._block = block
        self._size = size                      # int, or the index of a data argument
        self._extent = extent
        self._entries = None
        self._closed = False
        for obj in self._held + [a[1] for a in self._args]:
            _hold(obj, +1)

    @property
    def keys(self):
        """The keys of its data arguments, in order."""
        return tuple(a[0] for a in self._args)

    def swap(self, key, handle):
        """Re-point every data argument of ``key``; False when there is none."""
        hit = False
        for arg in self._args:
            if arg[0] == key:
                if arg[2] is not None and _short(handle.dtype) != _short(arg[2]):
                    raise CompileError(f"swap({key!r}): expected dtype {arg[2]}, got {handle.dtype}")
                if arg[1] is not handle:
                    _hold(arg[1], -1)
                    _hold(handle, +1)
                arg[1] = handle
                hit = True
        return hit

    def handle(self, key):
        """The handle of the data argument ``key``."""
        for arg in self._args:
            if arg[0] == key:
                return arg[1]
        raise KeyError(key)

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
        for obj in self._held + [a[1] for a in self._args]:
            _hold(obj, -1)

    def __repr__(self):
        return f"CompiledKernel({self.name}, data={list(self.keys)})"


def _check_writes(node, ns, path, label):
    for chain in node.chains:
        if chain[0] in node.params and chain[1] == "set_node" and ns.param(chain[0], path).mode == "const":
            raise CompileError(f"{label}: 'ctx.{'.'.join(chain)}' writes a const parameter")
    for name, part in node.parts.items():
        _check_writes(part, ns, path + (name,), label)


def _data(kernel, ns):
    args = []
    for name in kernel.data:
        dtype = kernel.dtypes.get(name)
        key, handle = ns.data(name, dtype)
        args.append((key, handle, dtype))
    return args


def compile_kernel(kernel, be, ns):
    """Compile ``kernel`` on ``be`` against the namespace ``ns`` (module docstring)."""
    label = getattr(kernel.template, "__name__", None) or "kernel"
    _check_writes(kernel, ns, (), label)
    if be.family == "closure":
        return _compile_closure(kernel, be.module, ns, label)
    return _compile_cupy(kernel, ns)


# ---------------------------------------------------------------- cupy


_SPAN_RE = re.compile(r"\$(.*?)\$", re.S)
_CALL_RE = re.compile(r"([\w.]+)\s*(?:\((.*)\))?\s*$", re.S)
_CONSTANT_DECL_RE = re.compile(r"__constant__\s+[\w:\*&]+\s+(\w+)\s*(?:\[[^\]]*\])?\s*=")

# cp.RawModule returns one loaded module per source text and pf_params lives in
# it, so two live kernels of one text would read the pointers last uploaded.
# Each live kernel takes a slot of its text; a slot above 0 appends a comment,
# giving it a module of its own. Slots free up with their kernel.
_SOURCE_SLOTS = {}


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
                return _cuda_literal(param.value)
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
                return f"{self.emit(path + (root,), part)}({argstr or ''})"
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
        from ..context.cupy_backend import _DEVICE_NAME_RE, _insert_locals

        name = "pf_" + "_".join(path)
        if name in self.device:
            return name
        self.device[name] = None
        m = _DEVICE_NAME_RE.search(helper.template)
        if m is None:
            raise CompileError(f"{'.'.join(path)!r}: template has no __device__ function name")
        text = helper.template[:m.start(1)] + name + helper.template[m.end(1):]
        for orig in dict.fromkeys(_CONSTANT_DECL_RE.findall(text)):
            text = re.sub(rf"\b{re.escape(orig)}\b", f"{name}_{orig}", text)
        local = {}
        text = _insert_locals(self.substitute(text, path, helper, local), local, self.index)
        self.device[name] = text
        self.order.append(name)
        return name


def _compile_cupy(kernel, ns):
    import cupy as cp

    from ..context.cupy_backend import (_KERNEL_NAME_RE, _extract_name, _insert_locals,
                                        _param_block_source, _upload_param_block)

    unit = _Unit(ns)
    entry = _extract_name(_KERNEL_NAME_RE, kernel.template, "__global__")
    local = {}
    body = _insert_locals(unit.substitute(kernel.template, (), kernel, local), local, unit.index)
    if 'extern "C"' not in body:
        body = body.replace("__global__", 'extern "C" __global__', 1)
    source = "\n".join([_param_block_source(unit.registry, unit.index)]
                       + [unit.device[n] for n in unit.order] + [body])
    slots = _SOURCE_SLOTS.setdefault(source, [])
    slot = next((k for k, ref in enumerate(slots) if ref() is None), len(slots))
    if slot == len(slots):
        slots.append(lambda: None)
    module = cp.RawModule(code=f"{source}\n// instance {slot}\n" if slot else source)
    _upload_param_block(module, unit.registry, unit.index)
    raw = module.get_function(entry)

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
        return raw(grid, block, tuple(args))

    compiled = CompiledKernel(entry, launch, _data(kernel, ns), unit.held.values(),
                              block=kernel.block or DEFAULT_BLOCK, size=size, extent=extent)
    slots[slot] = weakref.ref(compiled)
    return compiled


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
    source = ast.unparse(ast.fix_missing_locations(ast.Module(body=[fdef], type_ignores=[])))
    filename = f"<pf:{getattr(template, '__qualname__', label)}:{label}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    env = dict(getattr(template, "__globals__", {}))
    code, closure = getattr(template, "__code__", None), getattr(template, "__closure__", None)
    if code is not None and closure:
        env.update(zip(code.co_freevars, (c.cell_contents for c in closure)))
    notes = getattr(template, "__annotations__", {})
    for arg in args.posonlyargs + args.args + args.kwonlyargs:
        if isinstance(arg.annotation, ast.Name) and arg.arg in notes:
            env[arg.annotation.id] = notes[arg.arg]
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


__all__ = ["CompileError", "CompiledKernel", "Namespace", "compile_kernel"]
