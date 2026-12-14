# Copyright (c) 2026, Han Guo, Tri Dao.
"""Identity layer for epilogue and transform mods — a LEAF module (imports
nothing from quack at module level; anyone may import it):

* fail-closed semantic fingerprinting (:func:`function_semantic_key` /
  :func:`semantic_value_key`) — the compile-cache identity of fn-authored
  mods;
* :class:`GemmMod` — what an epilogue and an A-operand transform have in
  common outside their own process: an identity and a way to travel;
* ``MODS_BY_DIGEST`` + :func:`module_locator` — digest -> mod and its
  import anchor, for the torch custom op: a compiled graph carries the mod
  identifier as a string rather than a Python object.

Design rationale — WHY fingerprinting works this way
----------------------------------------------------

1. **Why scan functions and closures when ``jit_cache`` already hashes
   ``quack/*.py``?**
   The disk cache's package fingerprint (``quack.cache.jit._compute_source_fingerprint``)
   hashes ``*.py`` files under ``quack/`` and ``EXTRA_SOURCE_DIRS`` once per
   process, plus Python major/minor, ``cutlass.__version__``, and
   ``tvm_ffi.__version__``. That invalidates ``.o`` files on source edits under
   those hashed roots, but it cannot distinguish two dynamically constructed
   mods in the *same* codebase or code defined outside the hashed roots:

   * **Closure factories** (e.g. ``make_act_mod(relu)`` vs
     ``make_act_mod(relu_sq)``, ``_make_rstd_gated_mod("swiglu")`` vs
     ``"geglu"``) share identical ``(module, qualname)`` and source text and
     differ only in captured closure cells or defaults. Without walking
     closures, they collide in the ``.o`` disk cache, in-memory ``GemmMod``
     equality/hashing, and ``MODS_BY_DIGEST`` (where ``quack::gemm_epi`` names
     mods by string digest because custom-op schemas cannot carry Python
     objects).
   * **Downstream / notebook / test code** outside the hashed roots (including
     packages installed in ``site-packages`` not listed in
     ``EXTRA_SOURCE_DIRS``) is invisible to the package hash; walking the
     authored fn's source and directly referenced captures catches edits to
     the fn and its plain helpers.

   **Author contract:** Modules and classes fingerprint by name only (so
   reading ``cfg.SCALE`` through a module object keys the module name, not
   ``SCALE``), and ``GemmMod._identify`` snapshots once at construction. Pass
   varying values through the plain authored fn (or closures/defaults it reads
   directly), never mutate semantic inputs after decoration, and register
   downstream ``.py`` dependencies in ``quack.cache.EXTRA_SOURCE_DIRS`` before
   first cache use (file hashing covers source edits, not runtime state).

2. **Why only plain functions and bare toolchain wrappers — and why NOT
   ``inspect.unwrap()``?**
   Real epilogues, A-transforms, and ``DecodeFormat`` hooks are plain Python
   functions (or closure factories) calling bare ``@cute.jit`` /
   ``@dsl_user_op`` helpers. Supporting arbitrary Python decorator stacks,
   ``@lru_cache``, wrapped bound methods, or recursive epilogue call graphs
   adds large fragile surface area for patterns device-traced epilogues do not
   use. Instead, fingerprinting enforces a simple fail-closed boundary:

   * **Plain functions** have their source (or deterministic bytecode fallback
     for lambdas), defaults, and directly referenced non-dunder globals and
     nonlocals scanned via ``inspect.getclosurevars``.
   * **Bare CuTe DSL-wrapped helpers** (``@cute.jit``, ``@dsl_user_op``, or a
     callable wrapper class from the DSL) are recognized by their wrapper's
     running module (``__globals__["__name__"]`` / ``co_filename``, or
     ``type(layer).__module__`` + module ``__file__``) matching
     ``_DSL_WRAPPER_PACKAGES`` (``cutlass``, ``nvidia_cutlass_dsl``, ``iket``)
     **or** residing under canonical (``realpath``)
     ``nvidia_cutlass_dsl/dsl_packages/``. This is deliberately narrower than
     ``_EXTERN_PACKAGES``: wrappers from ``torch`` (e.g. ``torch.no_grad`` vs
     ``torch.enable_grad``) are *not* transparent and fail closed. Every
     wrapper layer in the ``__wrapped__`` chain must be a DSL wrapper with no
     bound non-module ``__self__`` receiver (including bind-after-decoration
     methods), and the unwrapped leaf must be a real function or C builtin
     (never an arbitrary callable instance like ``torch.nn.LeakyReLU``). Only
     the unwrapped non-extern leaf's source is hashed — never the DSL
     wrapper's globals/closure/defaults (which hold unkeyable or trace-mutable
     runtime machinery such as ``threading.RLock`` and executors) and never
     the leaf's own dependencies. Plain callers bypassing the wrapper via
     ``helper.__wrapped__(x)`` or dynamic reflection are outside the supported
     contract.
   * **Why NOT ``inspect.unwrap()`` and scan the leaf?** CuTe DSL rewrites a
     ``@cute.jit`` function *in place* when tracing it (changing line numbers
     and referenced globals), so scanning the unwrapped body would make digests
     depend on whether this process has traced the helper yet. For the same
     reason, ``_definition_source`` reads the decorated ``def`` span from the
     file instead of trusting ``inspect.getsource``; edits to registered source
     files are caught by ``_compute_source_fingerprint`` (not runtime bindings
     inside ``@cute.jit`` helpers).
   * **Everything else fails closed:** custom ``@functools.wraps`` decorators,
     ``ContextDecorator``, ``@lru_cache``, wrapped bound methods, malformed
     ``__wrapped__`` cycles, and unrecognized captured objects raise
     ``TypeError`` at decoration time rather than risking silent stale-cubin
     reuse. Callers needing custom wrapper objects can opt in explicitly via
     ``__quack_semantic_key__`` on objects captured by ``semantic_value_key``.
   * **Assumed-stable vs. stamped toolchain packages:** ``_EXTERN_PACKAGES``
     excludes open PEP 420 namespaces (like ``nvidia``) so downstream packages
     cannot collide. ``cutlass`` and ``tvm_ffi`` versions are stamped into the
     disk cache fingerprint; ``torch``, ``numpy``, and ``cuda`` are trusted by
     name as assumed-stable environment packages.

3. **Cycles, bounded DAG representation & determinism:**
   Legitimate polymorphic trace-time helpers can be self-recursive (e.g.
   ``quack.epilogue.math.pexp2`` recursing over tuple lanes). Active-stack
   back-references carry relative stack distance (``len(seen) - seen[marker]``)
   so same-qualname recursive graphs (``A -> B -> A`` vs ``A -> B -> B``)
   cannot alias. Function, dataclass, and ``__quack_semantic_key__`` nodes
   digest to fixed-size SHA-256 tokens and memoize in a per-traversal
   strong-ref ``_memo`` dict (preventing CPython ``id()`` reuse on temporary
   objects and preventing exponential blowup on shared DAGs), memoizing only
   nodes with no outstanding backrefs (``not sub_refs``) so cached digests
   stay invariant to traversal order. ``dict`` items are sorted by key
   ``repr`` before recursing (assuming insertion order is irrelevant); shared
   plain containers are not compacted and self-referential containers raise
   ``RecursionError``. Source-less code (lambdas) hashes call convention,
   bytecode, exception table, and canonicalized constants (independent of
   ``PYTHONHASHSEED``).
"""

from __future__ import annotations

import ast
import dataclasses
import enum
import functools
import hashlib
import inspect
import linecache
import os
import sys
import sysconfig
import types
from typing import Optional


def _as_seen_map(seen) -> dict:
    """Normalize ``seen`` to an active-stack ``{marker: depth}`` map while
    preserving the public ``seen=set()`` / ``seen=None`` contract."""
    if seen is None:
        return {}
    if isinstance(seen, dict):
        return seen
    return {marker: i for i, marker in enumerate(seen)}


def _memoized_digest_node(kind, obj, ident, seen, _memo, _backrefs, build_payload):
    """Cycle-safe fixed-size SHA-256 digest + strong-ref memo for graph nodes
    (``function``, ``dataclass``, ``qsk``). Only memoizes nodes with no
    outstanding backrefs so cyclic subtrees stay traversal-order invariant."""
    marker = ("id", id(obj))
    if marker in seen:
        if _backrefs is not None:
            _backrefs.add(id(obj))
        return (f"{kind}_ref", len(seen) - seen[marker], *ident)
    memo_key = (kind, id(obj))
    cached = _memo.get(memo_key)
    if cached is not None and cached[0] is obj:
        return cached[1]
    sub_refs: set[int] = set()
    payload = build_payload({**seen, marker: len(seen)}, sub_refs)
    body_digest = hashlib.sha256(repr(payload).encode()).hexdigest()
    result = (kind, *ident, body_digest)
    if not sub_refs:
        _memo[memo_key] = (obj, result)
    elif _backrefs is not None:
        _backrefs.update(sub_refs - {id(obj)})
    return result


def semantic_value_key(value, seen, _memo=None, _backrefs=None):
    """Fail-closed semantic fingerprint of a value an epilogue/transform fn
    depends on.

    Supported: primitives, containers, enums, modules/classes (by qualname),
    plain functions, bare toolchain-wrapped helpers, bound methods with
    keyable receivers, builtins, partials, dataclasses, ``torch.dtype``, and
    objects implementing ``__quack_semantic_key__(self) -> object``.
    Everything else (including custom callable wrappers) raises ``TypeError``
    at decoration time.
    """
    seen = _as_seen_map(seen)
    if _memo is None:
        _memo = {}
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return value
    qsk = getattr(type(value), "__quack_semantic_key__", None)
    if qsk is not None:
        return _memoized_digest_node(
            "qsk",
            value,
            (type(value).__module__, type(value).__qualname__),
            seen,
            _memo,
            _backrefs,
            lambda next_seen, sub_refs: semantic_value_key(qsk(value), next_seen, _memo, sub_refs),
        )
    if isinstance(value, enum.Enum):
        return ("enum", type(value).__module__, type(value).__qualname__, value.value)
    if isinstance(value, tuple):
        return ("tuple", tuple(semantic_value_key(v, seen, _memo, _backrefs) for v in value))
    if isinstance(value, list):
        return ("list", tuple(semantic_value_key(v, seen, _memo, _backrefs) for v in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                (rk, semantic_value_key(v, seen, _memo, _backrefs))
                for rk, v in sorted(((repr(k), v) for k, v in value.items()), key=lambda kv: kv[0])
            ),
        )
    if isinstance(value, (set, frozenset)):
        return (
            "set",
            tuple(sorted(repr(semantic_value_key(v, seen, _memo, _backrefs)) for v in value)),
        )
    if isinstance(value, types.ModuleType):
        return ("module", value.__name__)
    if inspect.isfunction(value):
        return function_semantic_key(value, seen, _memo, _backrefs)
    if inspect.ismethod(value):
        if getattr(value.__func__, "__wrapped__", None) is not None:
            raise TypeError(
                f"wrapped bound method {value!r} has no fail-closed semantic key; "
                "pass an unbound function/helper or implement __quack_semantic_key__"
            )
        return (
            "method",
            function_semantic_key(value.__func__, seen, _memo, _backrefs),
            semantic_value_key(value.__self__, seen, _memo, _backrefs),
        )
    if isinstance(value, (types.BuiltinFunctionType, types.MethodWrapperType)):
        receiver = getattr(value, "__self__", None)
        if receiver is not None and not isinstance(receiver, types.ModuleType):
            return (
                "builtin_method",
                getattr(value, "__module__", None),
                value.__qualname__,
                semantic_value_key(receiver, seen, _memo, _backrefs),
            )
        return ("builtin", getattr(value, "__module__", None), value.__qualname__)
    if callable(value) and getattr(value, "__wrapped__", None) is not None:
        if _is_dsl_wrapper(value):
            return function_semantic_key(value, seen, _memo, _backrefs)
        raise TypeError(
            f"epilogue callable wrapper {value!r} (type {type(value).__module__}."
            f"{type(value).__qualname__}) has no fail-closed semantic key. "
            "Pass a plain function, a bare CuTe DSL-decorated helper "
            "(@cute.jit/@dsl_user_op), or implement __quack_semantic_key__(self)."
        )
    if isinstance(value, functools.partial):
        return (
            "partial",
            semantic_value_key(value.func, seen, _memo, _backrefs),
            semantic_value_key(value.args, seen, _memo, _backrefs),
            semantic_value_key(value.keywords, seen, _memo, _backrefs),
        )
    if inspect.isclass(value):
        return ("class", value.__module__, value.__qualname__)
    if dataclasses.is_dataclass(value):
        return _memoized_digest_node(
            "dataclass",
            value,
            (type(value).__module__, type(value).__qualname__),
            seen,
            _memo,
            _backrefs,
            lambda next_seen, sub_refs: tuple(
                (f.name, semantic_value_key(getattr(value, f.name), next_seen, _memo, sub_refs))
                for f in dataclasses.fields(value)
            ),
        )
    if type(value).__module__ == "torch" and type(value).__name__ == "dtype":
        return ("torch.dtype", str(value))
    raise TypeError(
        f"epilogue fn depends on {value!r} (type {type(value).__module__}."
        f"{type(value).__qualname__}), which has no fail-closed semantic key. "
        "Supported: primitives, containers, enums, functions, dataclasses, "
        "modules/classes. For anything else, implement "
        "__quack_semantic_key__(self) -> object returning a supported value "
        "that changes whenever the traced math would."
    )


@functools.lru_cache(maxsize=1)
def _stdlib_root() -> str:
    return os.path.realpath(sysconfig.get_paths()["stdlib"]) + os.sep


# Packages whose decorator wrappers are transparent CuTe DSL wrappers
# (``@cute.jit``, ``@dsl_user_op``). Kept separate from :data:`_EXTERN_PACKAGES`
# so behavior-changing wrappers in other libraries (e.g. ``torch.no_grad`` vs
# ``torch.enable_grad``) are never treated as transparent.
_DSL_WRAPPER_PACKAGES = frozenset({"cutlass", "nvidia_cutlass_dsl", "iket"})

# Packages whose leaf functions fingerprint by name: the toolchain the traced
# code is written against. Keep this narrow — never include open PEP 420
# namespaces (like ``nvidia``) or independently upgradeable optional packages.
_EXTERN_PACKAGES = _DSL_WRAPPER_PACKAGES | frozenset({"tvm_ffi", "torch", "numpy", "cuda"})


def _cutlass_dsl_packages_root() -> Optional[str]:
    """If ``cutlass`` is loaded from a ``nvidia_cutlass_dsl/dsl_packages/``
    tree, return that canonical ``dsl_packages/`` directory (with trailing
    sep). Catches any sibling package CuTe DSL ships alongside ``cutlass``
    without ever matching general ``site-packages`` user code."""
    mod = sys.modules.get("cutlass")
    path = getattr(mod, "__file__", None)
    if not path:
        return None
    pkg_dir = os.path.dirname(os.path.realpath(path))
    parent = os.path.dirname(pkg_dir)
    if (
        os.path.basename(parent) == "dsl_packages"
        and os.path.basename(os.path.dirname(parent)) == "nvidia_cutlass_dsl"
    ):
        return parent + os.sep
    return None


def _is_in_dsl_packages_dir(filename: str) -> bool:
    if not filename:
        return False
    dsl_root = _cutlass_dsl_packages_root()
    return dsl_root is not None and os.path.realpath(filename).startswith(dsl_root)


def _is_extern_pkg(module_name: str, filename: str = "") -> bool:
    return module_name.partition(".")[0] in _EXTERN_PACKAGES or _is_in_dsl_packages_dir(filename)


def _unwrap_layers(fn) -> list:
    """Walk ``fn``'s ``__wrapped__`` chain, failing closed on any cycle."""
    layers, layer = [], fn
    while layer is not None:
        if any(layer is other for other in layers):
            raise TypeError(f"cyclic __wrapped__ chain on {fn!r}")
        layers.append(layer)
        layer = getattr(layer, "__wrapped__", None)
    return layers


def _is_extern_function(fn) -> bool:
    """True for functions of the standard library, C builtins, and the
    toolchain (:data:`_EXTERN_PACKAGES` or ``nvidia_cutlass_dsl/dsl_packages/``).
    Only real functions and C builtins qualify — stateful callable instances
    (e.g. ``torch.nn.LeakyReLU``) return False so they fail closed."""
    if isinstance(fn, (types.BuiltinFunctionType, types.MethodWrapperType)):
        return True
    if not inspect.isfunction(fn):
        return False
    module = getattr(fn, "__module__", None) or ""
    filename = getattr(getattr(fn, "__code__", None), "co_filename", "")
    if _is_extern_pkg(module, filename):
        return True
    if not filename:
        return False
    real = os.path.realpath(filename)
    installed = f"{os.sep}site-packages{os.sep}" in real or (
        f"{os.sep}dist-packages{os.sep}" in real
    )
    return real.startswith(_stdlib_root()) and not installed


def _is_dsl_wrapper(layer) -> bool:
    """True for a transparent CuTe DSL decorator wrapper
    (:data:`_DSL_WRAPPER_PACKAGES` or CuTe DSL's ``dsl_packages`` tree:
    ``cute.jit``'s, ``dsl_user_op``'s). ``functools.wraps`` copied the wrapped
    function's ``__module__`` onto it, so for functions go by ``__globals__``
    and ``co_filename``, and for callable instances go by
    ``type(layer).__module__`` and its module's ``__file__``."""
    if inspect.isfunction(layer):
        module = (getattr(layer, "__globals__", None) or {}).get("__name__") or ""
        filename = getattr(getattr(layer, "__code__", None), "co_filename", "")
    else:
        module = getattr(type(layer), "__module__", None) or ""
        filename = getattr(sys.modules.get(module), "__file__", None) or ""
    return module.partition(".")[0] in _DSL_WRAPPER_PACKAGES or _is_in_dsl_packages_dir(filename)


@functools.lru_cache(maxsize=256)
def _definition_spans(source: str) -> dict:
    """(name, line) -> (first line, last line) of every ``def`` in a file's
    source, entered under both its ``def`` line and its first decorator line."""
    spans = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            first = min([d.lineno for d in node.decorator_list] + [node.lineno])
            spans[node.name, node.lineno] = spans[node.name, first] = (first, node.end_lineno)
    return spans


def _definition_source(fn) -> Optional[str]:
    """``fn``'s own ``def`` as written in its file (without following
    ``__wrapped__``), decorators included; None when the file or ``def``
    cannot be found.

    ``inspect.getsource`` is not a stable answer for ``@cute.jit`` functions:
    once the DSL has traced one it swaps in a rewritten function whose first
    line is the ``def``, and the decorator lines drop out of the result. So
    locate the ``def`` in the file by either line and always return the
    decorated form."""
    code = getattr(fn, "__code__", None)
    if code is None:
        return None
    linecache.checkcache(code.co_filename)  # a file edited and reloaded in this process
    lines = linecache.getlines(code.co_filename, getattr(fn, "__globals__", None))
    try:
        span = _definition_spans("".join(lines)).get((code.co_name, code.co_firstlineno))
    except SyntaxError:
        return None
    return None if span is None else "".join(lines[span[0] - 1 : span[1]])


def _const_fingerprint(val) -> bytes:
    """Deterministic digest of a single ``co_consts`` entry (canonicalizing
    ``frozenset`` order and recursing into nested ``CodeType`` objects)."""
    if isinstance(val, types.CodeType):
        return b"code:" + _code_fingerprint(val)
    h = hashlib.sha256()
    if isinstance(val, (tuple, frozenset)):
        h.update(b"tuple:" if isinstance(val, tuple) else b"frozenset:")
        items = [_const_fingerprint(item) for item in val]
        if isinstance(val, frozenset):
            items.sort()
        for item_fp in items:
            h.update(len(item_fp).to_bytes(4, "little"))
            h.update(item_fp)
        return h.digest()
    h.update(b"val:")
    h.update(repr((type(val).__qualname__, val)).encode())
    return h.digest()


def _code_fingerprint(code: types.CodeType) -> bytes:
    """Deterministic digest of a code object's call convention, bytecode,
    exception table, and constants."""
    h = hashlib.sha256()
    h.update(code.co_code)
    h.update(getattr(code, "co_exceptiontable", b""))
    h.update(
        repr(
            (
                code.co_argcount,
                code.co_posonlyargcount,
                code.co_kwonlyargcount,
                code.co_flags,
                code.co_names,
                code.co_varnames,
                code.co_freevars,
                code.co_cellvars,
            )
        ).encode()
    )
    for const in code.co_consts:
        const_fp = _const_fingerprint(const)
        h.update(len(const_fp).to_bytes(4, "little"))
        h.update(const_fp)
    return h.digest()


def _own_source_hash(fn) -> str:
    """SHA-256 of ``fn``'s own definition (without following ``__wrapped__``),
    falling back to a deterministic bytecode digest when no file exists."""
    src = _definition_source(fn)
    if src is not None:
        return hashlib.sha256(src.encode()).hexdigest()
    code = getattr(fn, "__code__", None)
    if code is None:
        raise TypeError(f"cannot fingerprint epilogue callable {fn!r}")
    return _code_fingerprint(code).hex()


def _has_bound_receiver(obj) -> bool:
    receiver = getattr(obj, "__self__", None)
    return receiver is not None and not isinstance(receiver, types.ModuleType)


def function_semantic_key(fn, seen=None, _memo=None, _backrefs=None):
    """Fingerprint a plain function (source, defaults, and directly referenced
    globals/closures) or a bare CuTe DSL-decorated helper (``@cute.jit``,
    ``@dsl_user_op`` — source of the unwrapped leaf only).

    Custom decorator wrappers (``@functools.wraps``, ``ContextDecorator``,
    ``@lru_cache``, ``torch.no_grad``), wrapped bound methods (including
    bind-after-decoration), unsupported callable instances, and malformed
    ``__wrapped__`` cycles fail closed with ``TypeError``."""
    seen = _as_seen_map(seen)
    if _memo is None:
        _memo = {}

    if inspect.ismethod(fn):
        if getattr(fn.__func__, "__wrapped__", None) is not None:
            raise TypeError(
                f"wrapped bound method {fn!r} has no fail-closed semantic key; "
                "pass an unbound function/helper or implement __quack_semantic_key__"
            )
        return (
            "method",
            function_semantic_key(fn.__func__, seen, _memo, _backrefs),
            semantic_value_key(fn.__self__, seen, _memo, _backrefs),
        )

    layers = _unwrap_layers(fn)
    inner = layers[-1]
    leaf_ident = (
        getattr(inner, "__module__", None),
        getattr(inner, "__qualname__", None),
    )

    if len(layers) > 1:
        for layer in layers[:-1]:
            if not _is_dsl_wrapper(layer):
                raise TypeError(
                    f"epilogue callable wrapper {layer!r} has no fail-closed semantic key; "
                    "custom decorators on epilogue callables are not supported (pass a plain "
                    "function, a bare @cute.jit/@dsl_user_op helper, or implement "
                    "__quack_semantic_key__)"
                )
        if any(_has_bound_receiver(layer) for layer in layers):
            raise TypeError(
                f"wrapped bound callable {fn!r} has no fail-closed semantic key; "
                "pass an unbound function/helper or implement __quack_semantic_key__"
            )
        if _is_extern_function(inner):
            return ("extern_function", *leaf_ident)
        if not inspect.isfunction(inner):
            raise TypeError(f"cannot fingerprint epilogue callable {fn!r}")
        return ("function", *leaf_ident, _own_source_hash(inner))

    if isinstance(fn, (types.BuiltinFunctionType, types.MethodWrapperType)):
        if _has_bound_receiver(fn):
            return semantic_value_key(fn, seen, _memo, _backrefs)
        return ("extern_function", *leaf_ident)
    if not inspect.isfunction(fn):
        raise TypeError(f"cannot fingerprint epilogue callable {fn!r}")
    if _has_bound_receiver(fn):
        raise TypeError(
            f"plain function {fn!r} carries a non-module __self__ attribute, "
            "which has no fail-closed semantic key"
        )
    if _is_extern_function(fn):
        return ("extern_function", *leaf_ident)

    def _build_plain(next_seen, sub_refs):
        closure_vars = inspect.getclosurevars(fn)
        referenced = {**closure_vars.globals, **closure_vars.nonlocals}
        deps = tuple(
            (name, semantic_value_key(value, next_seen, _memo, sub_refs))
            for name, value in sorted(referenced.items())
            if not name.startswith("__")
        )
        return (
            _own_source_hash(fn),
            semantic_value_key(fn.__defaults__, next_seen, _memo, sub_refs),
            semantic_value_key(fn.__kwdefaults__, next_seen, _memo, sub_refs),
            deps,
        )

    return _memoized_digest_node("function", fn, leaf_ident, seen, _memo, _backrefs, _build_plain)


def module_locator(obj, fn) -> Optional[tuple]:
    """(module, global_name) if ``obj`` is reachable by import in a fresh
    process — a torch.compile graph in another process re-resolves
    digest-keyed objects that way. ``fn`` anchors the search (the authored
    function whose ``__module__``/``__name__`` name the natural home);
    returns None for ``__main__`` / notebook objects and objects never bound
    to a module global.

    A binding found here may not exist in a fresh process: a module global
    bound at CALL time (e.g. a test helper's ``global`` trick) satisfies this
    scan but is never replayed by a fresh import. That can't be detected on
    the fn object (a ``global``-declared def even strips the ``<locals>``
    qualname marker), so the torch op checks the digest of what it imports."""
    module_name = getattr(fn, "__module__", None)
    if module_name is None or module_name == "__main__":
        return None
    module = sys.modules.get(module_name)
    if module is None:
        return None
    preferred = getattr(fn, "__name__", None)
    if preferred and getattr(module, preferred, None) is obj:
        return module_name, preferred
    names = sorted(name for name, value in vars(module).items() if value is obj)
    if not names:
        return None
    return module_name, names[0]


# digest -> mod, for the one boundary that can only carry a string: the
# quack::gemm_epi torch custom op (quack.gemm_runtime.torch_op) names its
# epilogue and transform by digest. Filled at CONSTRUCTION (GemmMod._identify),
# never inside compile_call: Dynamo buffers global dict mutations as deferred
# side effects, so a trace-time write would be invisible to the fake-tensor
# pass that resolves the digest. Same-digest reconstruction overwrites in place.
MODS_BY_DIGEST: dict[str, object] = {}


class GemmMod:
    """Something that specializes a GEMM kernel at trace time: an epilogue
    (EpiMod) or an A-operand transform. It is traceable code plus static
    config. Outside its own process two things about it matter, and they are
    separate:

    * WHAT it is: ``semantic_digest``, a hash of its content and of nothing
      else (not which object it is, how it was reached, or what this process
      has traced so far). Same digest, same kernel: the jit cache keys on it,
      and two mods with one digest are equal.
    * GETTING it somewhere else: it pickles. A mod is passed to the compile
      function as itself, and an async-compile worker receives it by value
      (cloudpickle), wherever it was defined. Nothing is rebuilt from a
      description. The copy carries module-level functions and classes BY
      NAME and the worker imports them, so it trusts that they are the same
      there: module state that some other module changes at import time is
      not replayed, and the worker does not recompute the digest.

    A subclass calls :meth:`_identify` once, at the end of ``__init__``, with
    a key covering everything the traced kernel depends on (build it with
    :func:`function_semantic_key` / :func:`semantic_value_key`), and lists
    its per-process caches in ``_PROCESS_LOCAL_CACHES``."""

    semantic_key: object
    semantic_digest: str
    # Attributes holding state that only means something in this process
    # (minted classes, launch plans, compiled kernels): dicts, emptied when
    # the mod is pickled. Compiled kernels do not pickle, so a cache left out
    # of this tuple makes the mod unshippable to async-compile workers.
    _PROCESS_LOCAL_CACHES: tuple = ()

    def _identify(self, semantic_key) -> None:
        self.semantic_key = semantic_key
        self.semantic_digest = hashlib.sha256(repr(semantic_key).encode()).hexdigest()
        MODS_BY_DIGEST[self.semantic_digest] = self

    def __quack_semantic_key__(self):
        """A mod captured by another mod's fn counts as its digest."""
        return self.semantic_digest

    def __quack_cache_key__(self):
        """What stands for this mod in a jit-cache disk key (quack.cache.jit)."""
        return ("quack.GemmMod", self.semantic_digest)

    def __eq__(self, other):
        return isinstance(other, GemmMod) and self.semantic_digest == other.semantic_digest

    def __hash__(self):
        return hash(self.semantic_digest)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update((name, {}) for name in self._PROCESS_LOCAL_CACHES)
        return state

    def _module_locator(self):
        """(module, global_name) if this mod is reachable by import in a fresh
        process (a torch.compile graph in another process re-resolves it that
        way), else None: no authored fn, defined in ``__main__`` (scripts,
        notebooks), or never bound to a module global."""
        fn = getattr(self, "fn", None)
        return None if fn is None else module_locator(self, fn)

    def _module_locator_const(self):
        """:meth:`_module_locator` for code TorchDynamo traces: a constant of the trace.

        The search reads the globals of the mod's module. Traced, Dynamo would wrap and
        guard every one of them; and when that module is also the module of the function
        being compiled, they include Dynamo's own trace constants (a config resolved
        earlier in the trace), which it cannot read back
        (``NameError: name 'default_config' is not defined``)."""
        return self._module_locator()

    # What ``torch._dynamo.assume_constant_result`` sets, spelled out to keep this leaf
    # free of torch.
    _module_locator_const._dynamo_marked_constant = True
