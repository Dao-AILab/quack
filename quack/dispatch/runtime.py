# Copyright (c) 2026, QuACK team.
"""Runtime for ops declared with :class:`quack.dispatch.spec.Dispatch`.

``DispatchOp`` registers the op (no ``torch.library.custom_op`` layers)
and serves it from a cache of launch recipes keyed by the op's declared key:

* with the native runtime (:mod:`quack.dispatch.native`), the key, the lookup and the
  launch are native; Python runs once per new key.
* without it, the same key and recipes are evaluated in Python (``_py_call``), and the
  op's implementation is a Python function. The traced graph is identical either way.

Importing an op's module only defines the op (schema, fake, a Python implementation). The
native runtime is built, loaded and given the op on the op's first use (``_bind``).

``QUACK_DISPATCH`` picks the runtime: ``auto`` (the default) uses the native runtime,
falling back to the Python runtime with a warning if the extension cannot be built;
``native`` requires it and fails instead of falling back (CI); ``python`` uses the Python
runtime. On Windows the extension is not built yet and ``auto`` quietly means ``python``.
"""

from __future__ import annotations

import inspect
import os
import sys
import threading
import warnings
from collections import OrderedDict
from contextlib import nullcontext
from typing import Any, Callable, NamedTuple, Optional

import torch

from quack.dispatch import native as wire
from quack.dispatch.key import (
    CODE_DTYPE,
    DTYPE_CODE,
    KeyLayout,
    MAX_RANK,
    KeyView,
    bits_f64,
    f64_bits,
    parse_policies,
)
from quack.dispatch.spec import BODY, NOOP, Dispatch, Launch, arg, out, scalar

OPS: dict[str, "DispatchOp"] = {}
_LOCK = threading.Lock()  # loading the extension
_BIND_LOCK = threading.Lock()  # giving it an op
_NATIVE: Optional[wire.Native] = None
_NATIVE_TRIED = False
_NATIVE_ERROR = "disabled"  # why _NATIVE is None
_BY_ID: dict[int, "DispatchOp"] = {}
# Compiled functions behind native entries, as handle -> [owner, live entries]. An entry
# holds the TVM-FFI function, not the Python object that owns its JIT engine, so that
# object is kept alive here until the native runtime reports its last entry gone
# (_release).
_KEEPALIVE: dict[int, list] = {}
_KEEP_LOCK = threading.Lock()
_HOOKED = False


class _ThreadState(threading.local):
    """Per-thread call state: a native runtime is entered from whichever thread runs the
    op, and what crosses that boundary belongs to that call."""

    def __init__(self):
        # > 0 while an eager (non-compiled) caller is on this thread's stack: a cold
        # kernel may then raise CompilePending to it instead of blocking on the pool.
        self.eager_depth = 0
        # The last Python exception that had to cross the native runtime boundary, where
        # it can only travel as a RuntimeError, and how many have.
        self.stash = None
        self.stash_seq = 0
        self.handing = set()  # the ops this thread is handing to the native runtime


_TLS = _ThreadState()
_UNSEEN = object()  # a fingerprint the key memo has not met (None is a valid key)
_bump_versions = getattr(torch._C, "_increment_version", torch.autograd.graph.increment_version)


def mode() -> str:
    """The runtime ``QUACK_DISPATCH`` asks for: ``"auto"`` (the default: native if it can
    be had, else Python), ``"native"`` (an op the native runtime cannot serve is an error)
    or ``"python"``."""
    v = os.environ.get("QUACK_DISPATCH", "").strip().lower() or "auto"
    if v not in ("auto", "native", "python"):
        raise ValueError(f"QUACK_DISPATCH must be auto (the default), native or python, got {v!r}")
    return v


def _native() -> Optional[wire.Native]:
    """Build/load the native runtime once; None when disabled or unavailable."""
    global _NATIVE, _NATIVE_TRIED, _NATIVE_ERROR
    if _NATIVE is not None or _NATIVE_TRIED:
        return _NATIVE
    with _LOCK:
        if not _NATIVE_TRIED:
            if mode() == "python":
                pass
            elif sys.platform == "win32":
                # No build recipe for MSVC yet: Windows is served by the Python runtime.
                _NATIVE_ERROR = "the native dispatch extension is not built on Windows"
            else:
                try:
                    _NATIVE = wire.Native(_on_miss, _release)
                except Exception as exc:
                    _NATIVE_ERROR = f"native dispatch extension unavailable: {exc}"
                    if mode() != "native":
                        warnings.warn(
                            f"quack: {_NATIVE_ERROR}; using the Python runtime",
                            RuntimeWarning,
                            stacklevel=2,
                        )
            _NATIVE_TRIED = True
        return _NATIVE


def _stash(exc: BaseException) -> None:
    """Give the native runtime ``exc``'s message, and remember ``exc`` itself if an eager
    entry point on this thread will re-raise it in place of the RuntimeError the native
    runtime turns it into. (Inside a compiled graph nobody would: it is not kept alive.)"""
    st = _TLS
    if st.eager_depth > 0:
        st.stash = exc
        st.stash_seq += 1
    _NATIVE.set_error(f"quack: {type(exc).__name__}: {exc}")


def _on_miss(op_id: int, key: tuple) -> int:
    """The native runtime met a new key. Called from C: must not raise."""
    try:
        op = _BY_ID.get(op_id)
        if op is None:  # another thread is still binding this op
            with _BIND_LOCK:
                op = _BY_ID[op_id]
        res = op._resolve(key)
        if res is BODY or type(res) is Repair:
            return wire.A_BODY  # a repair is the Python runtime's too: see _body_impl
        if res is NOOP:
            return wire.A_NOOP
        import tvm_ffi

        raw = getattr(res.fn, "_tvm_ffi_function", res.fn)
        if not isinstance(raw, tvm_ffi.Function):
            raise TypeError(f"Launch.fn must be a TVM-FFI function, got {type(res.fn).__name__}")
        handle = int(raw.__chandle__())
        _NATIVE.set_recipe(handle, res.nodes, res.children, res.outs)
        with _KEEP_LOCK:  # undone by _release, possibly on another thread right now
            _KEEPALIVE.setdefault(handle, [res.fn, 0])[1] += 1
        return wire.A_LAUNCH
    except BaseException as exc:  # noqa: BLE001 - carried across the C boundary
        _stash(exc)
        return wire.A_ERROR


def _release(handle: int) -> None:
    """The native runtime dropped an entry made from ``handle``. Called from C: must not
    raise."""
    with _KEEP_LOCK:
        owner = _KEEPALIVE.get(handle)
        if owner is not None:
            owner[1] -= 1
            if owner[1] <= 0:
                del _KEEPALIVE[handle]
    del owner  # the compiled function itself goes outside the lock


_NUMERIC = ("float", "int", "bool", "List[float]", "List[int]", "Optional[float]", "Optional[int]")


def _as_int(v) -> int:
    """A forwarded scalar as an int64, refusing what the native runtime refuses."""
    if isinstance(v, float) and not -(2.0**63) <= v < 2.0**63:  # also NaN
        raise ValueError(f"quack: scalar {v!r} is not an integer")
    return int(v)


def _on_cuda(args: tuple, kwargs: dict) -> bool:
    """Does any argument put this call on the dense CUDA backend, the native runtime's?"""
    for v in (*args, *kwargs.values()):
        for t in v if isinstance(v, (list, tuple)) else (v,):
            if isinstance(t, torch.Tensor) and t.is_cuda and t.layout is torch.strided:
                return True
    return False


def clear_all() -> None:
    """Forget every recorded launch (called when a kernel jit cache is cleared)."""
    for op in OPS.values():
        op.clear()


def _hook_jit_cache() -> None:
    global _HOOKED
    if not _HOOKED:
        from quack.cache import jit

        jit.CLEAR_HOOKS.append(clear_all)
        _HOOKED = True


def _cold_kernel_scope():
    """Around code that may compile a kernel. An eager caller can defer and retry on
    CompilePending; inside a compiled graph nothing above can, so wait for the pool."""
    if _TLS.eager_depth > 0:
        return nullcontext()
    from quack.cache.async_compile import wait_pool

    return wait_pool()


class Recipe(NamedTuple):
    """A :class:`Launch` compiled against one key: what the native runtime stores, and
    what the Python runtime interprets. See :mod:`quack.dispatch.native` for the format."""

    fn: Any
    nodes: list  # (kind, idx, aux, bits) per kernel argument
    children: list  # the same, for tuple elements
    outs: list  # per output: (dtype code, [(D_CONST, size, 0) | (D_LIKE, slot, dim)])
    getters: list  # the nodes as ``(args, outs) -> kernel argument`` (Python runtime)


class Repair(NamedTuple):
    """What resolve() chose would launch, if these inputs met their kernel parameter's
    layout: ``(argument position, list element or None)`` each. The call is served with
    contiguous copies of them, as a call of its own."""

    inputs: tuple

    def apply(self, args: tuple) -> tuple:
        copy = lambda t: t.clone(memory_format=torch.contiguous_format)
        args = list(args)
        for pos, idx in self.inputs:
            if idx is None:
                args[pos] = copy(args[pos])
            else:
                args[pos] = [copy(t) if j == idx else t for j, t in enumerate(args[pos])]
        return tuple(args)


class DispatchOp:
    """One quack op served by the dispatch runtime. Call it like the op."""

    def __init__(
        self,
        qualname: str,
        schema: str,
        dispatch: Dispatch,
        body: Callable,
        fake: Optional[Callable] = None,
    ):
        self.qualname = qualname
        self.dispatch = dispatch
        params = list(inspect.signature(body).parameters.values())
        if any(p.kind == inspect.Parameter.KEYWORD_ONLY for p in params):
            raise ValueError(f"{qualname}: dispatch does not support keyword-only arguments")
        ns, name = qualname.split("::")
        lib = torch.library.Library(ns, "FRAGMENT")
        lib.define(name + schema)
        fake_impl = fake or (lambda *a, **k: None)
        torch.library.register_fake(qualname)(fake_impl)
        self._op = getattr(getattr(torch.ops, ns), name).default
        sch = self._op._schema
        # Either mutate outputs and return nothing, or be functional: return fresh tensors.
        self._n_ret = len(sch.returns)
        if any(str(r.type) != "Tensor" for r in sch.returns) or (self._n_ret and fake is None):
            raise ValueError(f"{qualname}: a functional op returns Tensors and needs a fake")
        names = tuple(a.name for a in sch.arguments)
        types = [str(a.type) for a in sch.arguments]
        self._schema_defaults = tuple(
            a.default_value if a.has_default_value() else None for a in sch.arguments
        )
        if any(a.kwarg_only for a in sch.arguments):
            raise ValueError(f"{qualname}: dispatch does not support keyword-only arguments")
        if [p.name for p in params] != list(names):
            raise ValueError(f"{qualname}: Python signature does not match schema {names}")
        self._required = tuple(p.default is inspect.Parameter.empty for p in params)
        # The Python signature's defaults may be richer than a hand-written schema's.
        self._defaults = tuple(
            None if p.default is inspect.Parameter.empty else p.default for p in params
        )
        self.layout = KeyLayout(
            names=names,
            float_arg=tuple("float" in t for t in types),
            tensor_arg=tuple(t in ("Tensor", "Optional[Tensor]") for t in types),
            pass_arg=tuple(n in dispatch.pass_scalars for n in names),
            policy=self._static_policy(names, types),
            policy_arg=names.index(dispatch.policy_arg) if dispatch.policy_arg else -1,
        )
        parse_policies(self.layout.policy)  # raises on what the native side would refuse
        self._body = body
        mutated = [a.alias_info is not None and a.alias_info.is_write for a in sch.arguments]
        self._mutated = tuple(i for i, m in enumerate(mutated) if m)
        if self._mutated:
            # The stable ABI cannot bump versions. Keep that responsibility at both
            # eager entry points, not on the compiled graph's Python-free hot path.
            lib.impl(name, self._direct, "CompositeExplicitAutograd")
            name += "__dispatch"
            lib.define(name + schema)
            torch.library.register_fake(f"{ns}::{name}")(fake_impl)
            self._op = getattr(getattr(torch.ops, ns), name).default
        self._kernel_name = name
        # The common case: exactly one mutated argument, a plain tensor.
        only = self._mutated[0] if len(self._mutated) == 1 else -1
        self._one_mutated = only if only >= 0 and types[only] == "Tensor" else -1
        self._max_entries = 4096
        self._cache: OrderedDict[tuple, Any] = OrderedDict()  # Python runtime, LRU order
        self._keys: dict = {}  # Python runtime: fingerprint -> key (a pure function)
        self._generation = 0  # bumped by clear(): a resolve that straddles one is not cached
        self._cache_lock = threading.Lock()  # filing a resolved key vs clear()
        self.py_stats = {"hits": 0, "misses": 0, "body": 0}

        # Importing an op module must stay cheap: the op is served by a Python
        # implementation (for every backend) until its first use binds the native one for
        # CUDA.
        lib.impl(name, self._py_impl, "CompositeExplicitAutograd")
        self._lib, self._schema, self._types = lib, schema, types
        self._id: Optional[int] = None  # set when the native runtime serves this op
        self._bind_error: Optional[str] = None  # why it does not, when it must
        self._bound = mode() == "python"  # nothing to bind for the Python runtime
        self._eager = self._py_call if self._bound else self._first_eager
        OPS[qualname] = self
        _hook_jit_cache()

    def _bind(self) -> None:
        """First use: build / load the native runtime and let it take the op over. When it
        cannot, the Python runtime keeps the op (an error with ``QUACK_DISPATCH=native``)."""
        with _BIND_LOCK:
            if self._bound:
                return
            if self._bind_error is not None:
                raise RuntimeError(self._bind_error)
            ns, name = self._lib.ns, self._kernel_name
            ext = _native()
            reason = None
            if ext is None:
                reason = _NATIVE_ERROR
            elif not all(t in wire.ARG_KINDS for t in self._types):
                reason = "argument types " + ", ".join(
                    sorted(set(self._types) - set(wire.ARG_KINDS))
                )
            else:
                # The native runtime reaches the body through the dispatcher.
                self._lib.define(name + "__body" + self._schema)
                self._lib.impl(name + "__body", self._body_impl, "CUDA")
                try:
                    self._id = ext.register(
                        ns,
                        name,
                        [wire.ARG_KINDS[t] for t in self._types],
                        self._n_ret,
                        self.layout.policy,
                        self.layout.pass_arg,
                        self.layout.policy_arg,
                    )
                except RuntimeError as exc:  # e.g. the native op table is full
                    reason = str(exc)
            if self._id is not None:
                _BY_ID[self._id] = self
                ext.set_max_entries(self._id, self._max_entries)
                self._eager = self._eager_native
            else:
                msg = f"quack: {self.qualname} is not served natively ({reason})"
                if mode() == "native":
                    self._bind_error = msg + ", which QUACK_DISPATCH=native requires"
                    raise RuntimeError(self._bind_error)
                if ext is not None:  # an unavailable extension has warned already
                    warnings.warn(msg + "; using the Python runtime", RuntimeWarning, stacklevel=3)
                self._eager = self._py_call
            self._bound = True

    @property
    def native(self) -> bool:
        """Does the native runtime serve this op? (Binds it if nothing has yet.)"""
        self._bind()
        return self._id is not None

    def _static_policy(self, names, types) -> tuple:
        """``Dispatch.dims`` as flat policy records. With a fixed schema each Tensor /
        Tensor? argument owns exactly one tensor slot, in order."""
        dims = self.dispatch.dims
        if not dims:
            return ()
        if any("List[Tensor]" in t for t in types):
            raise ValueError(f"{self.qualname}: ops with tensor lists use policy_arg, not dims")
        slot_of = {}
        for n, t in zip(names, types):
            if t in ("Tensor", "Optional[Tensor]"):
                slot_of[n] = len(slot_of)
        masks: dict[tuple, int] = {}  # one record per (dim, bins), covering its slots
        for n, per_dim in dims.items():
            for d, b in per_dim.items():
                masks[(int(d), tuple(b))] = masks.get((int(d), tuple(b)), 0) | (1 << slot_of[n])
        return tuple(v for (d, b), mask in masks.items() for v in (mask, d, len(b), *b))

    @property
    def names(self) -> tuple:
        return self.layout.names

    # ------------------------------------------------------------------ calling
    def _complete(self, args: tuple, kwargs: dict, defaults: tuple) -> tuple:
        n = len(args)
        return (*args, *(kwargs.get(nm, d) for nm, d in zip(self.names[n:], defaults[n:])))

    def _bind_args(self, args, kwargs):
        n, rest = len(args), self.names[len(args) :]
        bad = [k for k in kwargs if k not in rest]
        missing = [k for k, r in zip(rest, self._required[n:]) if r and k not in kwargs]
        if bad or missing or n > len(self.names):
            raise TypeError(
                f"{self.qualname}{self.names}: got {n} positional arguments, "
                f"unexpected {bad}, missing {missing}"
            )
        return self._complete(args, kwargs, self._defaults)

    def __call__(self, *args, **kwargs):
        if kwargs or len(args) != len(self._defaults):
            args = self._bind_args(args, kwargs)
        if torch.compiler.is_compiling():
            return self._op(*args)
        st = _TLS.__dict__  # this thread's state, fetched once per call
        st["eager_depth"] += 1
        try:
            res = self._eager(args, st)
        finally:
            st["eager_depth"] -= 1
        self._bump(args)
        return res

    def _bump(self, args: tuple) -> None:
        """Bump the version counters of mutated tensors (the native runtime cannot)."""
        if self._one_mutated >= 0:
            _bump_versions((args[self._one_mutated],))
            return
        for i in self._mutated:
            v = args[i]
            if v is not None:
                _bump_versions(v if isinstance(v, (list, tuple)) else (v,))

    def _direct(self, *args, **kwargs):
        """Direct torch.ops calls bypass __call__, including its version bump."""
        result = self._op(*args, **kwargs)
        self._bump(self._complete(args, kwargs, self._schema_defaults))
        return result

    def launch(self, *args, **kwargs):
        """For the op's body: launch the kernel ``resolve`` picks for these arguments,
        typically the call's own after the body has repaired them (a contiguous copy of a
        strided input). They must make a key that resolves to a launch; the body is never
        entered again."""
        if kwargs or len(args) != len(self._defaults):
            args = self._bind_args(args, kwargs)
        return self._py_call(args, from_body=True)

    def _first_eager(self, args: tuple, st: dict):
        self._bind()
        return self._eager(args, st)

    def _eager_native(self, args: tuple, st: dict):
        """Eager call into the native runtime. That boundary carries no Python exceptions:
        they arrive as RuntimeError and the stashed original is raised instead."""
        seq = st["stash_seq"]
        try:
            return self._op(*args)
        except RuntimeError:
            # A nested eager call can advance the sequence and consume its own error.
            if st["stash_seq"] != seq and st["stash"] is not None:
                exc, st["stash"] = st["stash"], None
                raise exc from None
            raise

    def _body_impl(self, *args, **kwargs):
        """Implementation of ``<name>__body``: what the native runtime calls for a key it
        does not launch. That is the Python runtime's call to make: it copies inputs that
        do not fit their kernel (a :class:`Repair`), or runs the op's body."""
        if kwargs or len(args) != len(self._schema_defaults):
            args = self._complete(args, kwargs, self._schema_defaults)
        try:
            return self._py_call(args)
        except BaseException as exc:
            _stash(exc)
            raise

    def _run_body(self, args: tuple):
        """A BODY call: the op's body, with the real tensors."""
        with _cold_kernel_scope():
            return self._body(*args)

    # ------------------------------------------------------------- miss handling
    def _resolve(self, key: tuple) -> Any:
        """One new key -> BODY, NOOP, the :class:`Recipe` to launch, or the
        :class:`Repair` after which there is one."""
        view = self.layout.decode(key)
        devices = {t.device for t in KeyView.tensors(view)}
        if len(devices) > 1:
            return BODY  # no kernel spans devices: the body says so, as eager does
        dev = next(iter(devices), None)
        # resolve() or _compile() builds the kernel: on the call's device, and waiting for a
        # pending compile when nothing above can retry.
        with torch.cuda.device(dev) if dev is not None else nullcontext(), _cold_kernel_scope():
            res = self.dispatch.resolve(view)
            if res is NOOP and self._n_ret:
                return BODY  # the outputs must still be allocated
            return res if res is BODY or res is NOOP else self._compile(res, view)

    def _misfits(self, launch: Launch, params: tuple, view: KeyView) -> tuple:
        """The call's tensors that do not meet the layout of the kernel parameter they are
        bound to. An input can be copied; a tensor the op writes cannot, so it is an error."""
        inputs = []
        for b, param in zip(launch.args, params):
            if not isinstance(b, arg) or getattr(param, "layout", None) is None:
                continue  # not a tensor of the call, or not a tensor parameter
            key = view[b.name] if b.index is None else view[b.name][b.index]
            if key is None or param.layout.admits(key):
                continue
            if self.names.index(b.name) in self._mutated:
                raise ValueError(
                    f"{self.qualname}: {b.name} must be {param.layout.requirement()}, got {key}"
                )
            inputs.append((self.names.index(b.name), b.index))
        return tuple(inputs)

    def _compile(self, launch: Launch, view: KeyView):
        if len(launch.outs) != self._n_ret:
            raise ValueError(f"{self.qualname}: recipe declares {len(launch.outs)} outputs")
        fn = launch.fn
        params = getattr(fn, "params", None)  # a KernelHandle states its layouts
        if params is not None:
            misfits = self._misfits(launch, params, view)
            if misfits:
                return Repair(misfits)  # before the kernel is built: it may never be used
            fn = fn.fn
        slots = KeyView.slots(view, self.layout.tensor_arg)

        def leaf(b):
            if b is None:
                return (wire.N_NONE, 0, 0, 0)
            if isinstance(b, arg):
                p = self.names.index(b.name)
                if (p, b.index) not in slots:
                    raise ValueError(f"{self.qualname}: {b} is not a tensor argument of this call")
                if b.index is None and view[b.name] is None:
                    return (wire.N_NONE, 0, 0, 0)  # an absent optional tensor
                code = 0
                if b.view_dtype is not None:
                    key = view[b.name] if b.index is None else view[b.name][b.index]
                    if key.dtype != torch.uint8 or b.view_dtype not in (
                        torch.float8_e8m0fnu,
                        torch.float4_e2m1fn_x2,
                    ):
                        raise ValueError(
                            f"unsupported dispatch view: {key.dtype} -> {b.view_dtype}"
                        )
                    code = DTYPE_CODE[b.view_dtype]
                return (wire.N_TENSOR, slots[(p, b.index)], 0, code)
            if isinstance(b, scalar):
                v = view[b.name]  # a list is a tuple here; an absent optional is None
                listed = isinstance(v, tuple)
                if (
                    self._types[self.names.index(b.name)] not in _NUMERIC
                    or v is None
                    or listed != (b.index is not None)
                    or (listed and not 0 <= b.index < len(v))
                ):
                    raise ValueError(f"{self.qualname}: {b} is not a scalar of this call")
                cast = {None: wire.S_AS_IS, float: wire.S_FLOAT, int: wire.S_INT}[b.cast]
                return (
                    wire.N_SCALAR,
                    self.names.index(b.name),
                    -1 if b.index is None else b.index,
                    cast,
                )
            if isinstance(b, out):
                if not 0 <= b.index < len(launch.outs):
                    raise ValueError(f"{self.qualname}: {b} is not an output of the recipe")
                return (wire.N_OUT, b.index, 0, 0)
            if isinstance(b, bool):
                return (wire.N_BOOL, 0, 0, int(b))
            if isinstance(b, int):
                if not -(1 << 63) <= b < 1 << 63:
                    raise ValueError(f"{self.qualname}: launch argument {b} does not fit int64")
                return (wire.N_INT, 0, 0, b)
            if isinstance(b, float):
                return (wire.N_FLOAT, 0, 0, f64_bits(b))
            inner = getattr(b, "value", None)  # CuTe numerics (Float32(0.5), Int32(74))
            if isinstance(inner, (bool, int, float)):
                return leaf(inner)
            raise TypeError(f"{self.qualname}: unsupported launch argument {b!r}")

        nodes, children = [], []
        widths = [len(launch.args), *(len(b) for b in launch.args if isinstance(b, tuple))]
        if max(widths) > wire.MAX_KERNEL_ARGS:
            raise ValueError(f"{self.qualname}: more than {wire.MAX_KERNEL_ARGS} kernel arguments")
        for b in launch.args:
            if isinstance(b, tuple) and not isinstance(b, (arg, scalar, out)):
                nodes.append((wire.N_TUPLE, len(children), len(b), 0))
                children.extend(leaf(c) for c in b)
            else:
                nodes.append(leaf(b))
        outs = []
        for o in launch.outs:
            if o.like is not None:
                src = view[o.like]
                slot = slots[(self.names.index(o.like), None)]
                dims = [
                    (wire.D_LIKE, slot, d) if src.is_dynamic(d) else (wire.D_CONST, src.size(d), 0)
                    for d in range(src.ndim)
                ]
                outs.append((DTYPE_CODE[o.dtype or src.dtype], dims))
            else:
                if len(o.shape) > MAX_RANK or any(not 0 <= int(n) < 1 << 63 for n in o.shape):
                    raise ValueError(f"{self.qualname}: bad output shape {tuple(o.shape)}")
                outs.append((DTYPE_CODE[o.dtype], [(wire.D_CONST, int(n), 0) for n in o.shape]))
        # The same nodes as closures over the call's arguments, for the Python runtime.
        where = {slot: pos for pos, slot in slots.items()}  # flat slot -> (argument, element)

        def getter(node):
            kind, idx, aux, bits = node
            if kind == wire.N_TENSOR:
                p, j = where[idx]
                if bits:
                    dtype = CODE_DTYPE[bits]
                    return lambda a, o: (a[p] if j is None else a[p][j]).view(dtype)
                return (lambda a, o: a[p]) if j is None else (lambda a, o: a[p][j])
            if kind == wire.N_OUT:
                return lambda a, o: o[idx]
            if kind == wire.N_SCALAR:
                # As the native runtime binds it: typed by the schema, then converted.
                ty = self._types[idx]
                typed = float if "float" in ty else int if "int" in ty else bool
                conv = {wire.S_FLOAT: float, wire.S_INT: _as_int}.get(bits, lambda v: v)
                if aux < 0:
                    return lambda a, o: conv(typed(a[idx]))
                return lambda a, o: conv(typed(a[idx][aux]))
            if kind == wire.N_TUPLE:
                elems = [getter(c) for c in children[idx : idx + aux]]
                return lambda a, o: tuple(g(a, o) for g in elems)
            value = {wire.N_FLOAT: bits_f64, wire.N_INT: int, wire.N_BOOL: bool}.get(kind)
            const = None if value is None else value(bits)
            return lambda a, o: const

        return Recipe(fn, nodes, children, outs, [getter(n) for n in nodes])

    # ------------------------------------------------------------ Python runtime
    def _py_impl(self, *args, **kwargs):
        """The op's implementation while the native runtime does not serve the call: before
        the op's first use, without the extension, and for tensors off CUDA (which the
        body reports). PyTorch passes a Python implementation the call as written, so
        schema defaults are filled in here."""
        if not self._bound:
            self._bind()  # first use from a compiled graph (tracing only records the op)
        handing = _TLS.handing
        if self._id is not None and self not in handing and _on_cuda(args, kwargs):
            # The native runtime serves CUDA but was not bound yet when this call was
            # dispatched (by this very call, or by another thread meanwhile): hand it
            # over. Once only: a call the dispatcher sends here again is not the native
            # runtime's after all, and is served from Python below.
            handing.add(self)
            try:
                return self._op(*args, **kwargs)
            finally:
                handing.discard(self)
        if kwargs or len(args) != len(self._schema_defaults):
            args = self._complete(args, kwargs, self._schema_defaults)
        return self._py_call(args)

    def _py_call(
        self,
        args: tuple,
        st: Optional[dict] = None,
        from_body: bool = False,
        repaired: bool = False,
    ) -> Any:
        # The key, through a memo of the raw metadata it is a function of.
        fp = self.layout.fingerprint(args)
        if fp is None and st is not None:
            # Only the eager shortcut passes st. Give subclasses (notably FakeTensor
            # under make_fx) to the dispatcher before encode() can read data_ptr().
            return self._op(*args)
        key = self._keys.get(fp, _UNSEEN) if fp is not None else _UNSEEN
        if key is _UNSEEN:
            key = self.layout.encode(args)
            if fp is not None:
                if len(self._keys) >= 4 * max(self._max_entries, 256):
                    self._keys.clear()
                self._keys[fp] = key
        hit = BODY if key is None else self._cache.get(key)
        missed = hit is None
        if missed:
            self.py_stats["misses"] += 1
            generation = self._generation
            hit = self._resolve(key)
            with self._cache_lock:
                if self._max_entries > 0 and generation == self._generation:
                    if len(self._cache) >= self._max_entries:
                        for old in list(self._cache)[: max(1, len(self._cache) // 4)]:
                            del self._cache[old]  # least recently used first
                    self._cache[key] = hit
        elif key is not None:
            try:
                self._cache.move_to_end(key)
            except KeyError:  # cleared by another thread since the lookup
                pass
        if hit is NOOP:
            return None
        if type(hit) is Repair:
            if repaired:  # a copy is contiguous and aligned: the layout asks for more
                raise ValueError(f"{self.qualname}: no kernel for {self._describe(args)}")
            self.py_stats["body"] += not from_body
            return self._py_call(hit.apply(args), from_body=True, repaired=True)
        if hit is BODY:
            if from_body:
                raise ValueError(f"{self.qualname}: no kernel for {self._describe(args)}")
            self.py_stats["body"] += 1
            return self._run_body(args)
        self.py_stats["hits"] += not missed and not from_body
        return self._py_launch(hit, args)

    def _describe(self, args: tuple) -> str:
        """The call's tensors, for an error message."""

        def one(t):
            if not isinstance(t, torch.Tensor):
                return repr(t)
            dt = str(t.dtype).removeprefix("torch.")
            layout = "" if t.layout is torch.strided else f", {t.layout}"
            return f"{dt}{list(t.shape)} on {t.device}{layout}, strides {list(t.stride())}"

        parts = []
        for name, v in zip(self.names, args):
            if isinstance(v, torch.Tensor):
                parts.append(f"{name}: {one(v)}")
            elif isinstance(v, (list, tuple)) and v and isinstance(v[0], torch.Tensor):
                parts.append(f"{name}: [{'; '.join(one(t) for t in v)}]")
        return ", ".join(parts) or "these arguments"

    def _py_launch(self, r: Recipe, args: tuple) -> Any:
        """Launch a recipe from Python: what ``NativeOp::launch`` does in ``_dispatch.cpp``."""
        if not r.outs:
            r.fn(*[g(args, None) for g in r.getters])
            return None
        slots: list = []
        for p, a in enumerate(args):
            if isinstance(a, torch.Tensor) or (a is None and self.layout.tensor_arg[p]):
                slots.append(a)
            elif isinstance(a, (list, tuple)) and a and isinstance(a[0], torch.Tensor):
                slots.extend(a)
        device = next(t.device for t in slots if t is not None)
        outs = [
            torch.empty(
                [a if kind == wire.D_CONST else slots[a].shape[b] for kind, a, b in dims],
                dtype=CODE_DTYPE[code],
                device=device,
            )
            for code, dims in r.outs
        ]
        r.fn(*[g(args, outs) for g in r.getters])
        return outs[0] if len(outs) == 1 else tuple(outs)

    # ------------------------------------------------------------------- insight
    def stats(self) -> dict:
        """Counters of whichever runtime serves the op: launches from a cached recipe,
        new keys, body calls, and how many keys / launch recipes are cached."""
        if self._id is None:
            launches = sum(isinstance(v, Recipe) for v in self._cache.values())
            return dict(self.py_stats, entries=len(self._cache), launch_entries=launches)
        names = ("hits", "misses", "body", "entries", "launch_entries")
        return dict(zip(names, _NATIVE.stats(self._id)))

    def clear(self) -> None:
        self._drop_py_entries()
        if self._id is not None:
            _NATIVE.clear(self._id)

    def _drop_py_entries(self) -> None:
        with self._cache_lock:
            self._generation += 1
            self._cache.clear()

    def set_max_entries(self, n: int) -> None:
        """Bound on cached keys (least recently used are evicted). Default 4096."""
        if n < 0:
            raise ValueError("max_entries must be nonnegative")
        self._max_entries = int(n)
        if self._id is not None:
            _NATIVE.set_max_entries(self._id, int(n))
        # Even a native op caches recipes in Python for its body's launch() calls.
        if len(self._cache) > n:
            self._drop_py_entries()

    def native_key(self, *args) -> Optional[tuple]:
        """The key the native runtime computes for ``args`` (runs the op). Test helper."""
        if not self.native:
            return None
        return _NATIVE.last_key(self._id, lambda: self._op(*args)) or None

    def py_key(self, *args) -> Optional[tuple]:
        return self.layout.encode(args)
