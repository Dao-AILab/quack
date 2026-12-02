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

2. **Why fail closed on unrecognized captures, wrappers, and receivers?**
   Silently skipping or coarsely keying an unknown object (a custom config, an
   arbitrary user callable wrapper with hidden attributes, or an unkeyable
   bound-method receiver) causes silent wrong-answer cache collisions. Raising
   ``TypeError`` at decoration time forces explicit opt-in rather than risking
   stale-cubin reuse. Note the boundary of that opt-in:
   ``__quack_semantic_key__`` opts in any captured object (including a
   callable wrapper instance) when reached via ``semantic_value_key``, whereas
   a non-function wrapper encountered *inside* ``function_semantic_key``'s
   ``__wrapped__`` chain (or passed directly to ``function_semantic_key``)
   fails closed unless it is a toolchain wrapper or
   ``functools._lru_cache_wrapper``. Plain containers have narrow limits:
   ``dict`` keys are keyed by ``repr`` and sorted (assuming insertion order is
   irrelevant), shared plain-container DAGs are not compacted, and
   self-referential containers hit ``RecursionError``.

3. **Why stop at the first toolchain wrapper — and why NOT ``inspect.unwrap()``?**
   CuTe DSL decorators (``@cute.jit``, ``@dsl_user_op``) wrap user helpers
   with ``@functools.wraps``, copying the user function's ``__module__`` onto
   a wrapper whose *own* code and globals live in ``cutlass``:

   * **Why not scan the toolchain wrapper itself?** Its globals, closure, and
     defaults hold runtime machinery (executors, ``threading.RLock``, lazy
     registries, diagnostic flags) that has no semantic key or mutates at
     trace time.
   * **Why not ``inspect.unwrap()`` to the inner function?** Two reasons:
     (a) CuTe DSL rewrites a ``@cute.jit`` function *in place* when tracing it
     (changing line numbers and referenced globals), so walking the unwrapped
     body's dependencies produces different digests before vs. after tracing —
     breaking warm caches and cross-process digest checks. For the same
     reason, ``_definition_source`` reads the decorated ``def`` span from the
     file instead of trusting ``inspect.getsource``, and below a toolchain
     boundary only the non-extern leaf's source/bytecode (plus any bound
     ``__self__`` receivers) is hashed — its defaults, closures, and helper
     references are not walked. The disk fingerprint catches edits to
     registered source files (``quack/`` and ``EXTRA_SOURCE_DIRS``), not
     different runtime bindings.
     (b) Unwrapping all the way down discards user/stdlib decorators stacked
     *above* ``@cute.jit`` (e.g. ``@scale(2.0)`` or ``ContextDecorator``),
     whose wrapper code, closures, and defaults change the math.
   * **Why follow the leaf when there is NO toolchain wrapper?** A plain user
     ``@functools.wraps`` decorator (or ``@functools.lru_cache``) never
     triggers CuTe DSL in-place rewriting, so stopping before a non-extern
     leaf would drop the leaf's own captures.
   * **Why identify toolchain wrappers by allowlist OR canonical
     ``nvidia_cutlass_dsl/dsl_packages/`` path?** ``functools.wraps``
     overwrites ``__module__`` with the user's module, so ownership must come
     from where the wrapper runs (``__globals__`` / ``co_filename``, or
     ``type(layer).__module__`` + module ``__file__`` for callable instances).
     A module is treated as toolchain if its top-level name is in
     ``_EXTERN_PACKAGES`` **or** its canonical (``realpath``) file sits inside
     ``nvidia_cutlass_dsl/dsl_packages/`` (catching any future bundled sibling
     package alongside ``cutlass`` and the allowlisted ``iket`` across
     symlinks without matching general ``site-packages``).
     ``_EXTERN_PACKAGES`` intentionally excludes open PEP 420 namespaces (like
     ``nvidia``) so downstream packages cannot collide. Note that while
     ``cutlass`` and ``tvm_ffi`` versions are stamped into the disk cache
     fingerprint, ``torch``, ``numpy``, and ``cuda`` are trusted by name as
     assumed-stable environment packages (not stamped).

4. **Why the graph, cycle, receiver, and bytecode invariants are shaped this way:**
   * **Immediate-only forwarding refs (``raw_layers[idx + 1]``) instead of
     marking wrapped layers in ``seen``:** Putting wrapped layers in ``seen``
     bleeds suppression into unrelated helpers called by a wrapper (making
     digests depend on set/dict traversal order and ``PYTHONHASHSEED``) and
     turns every ``@wraps`` chain into a pseudo-cycle that defeats memoization.
     Matching only the immediate wrapped target keeps helpers order-independent
     and still fingerprints a deeper unwrapped leaf if captured separately.
   * **Relative active-stack depth + rejecting ``__wrapped__`` cycles:**
     Name-only back-references alias distinct active ancestors that share a
     qualname (e.g. ``A -> B -> A`` vs ``A -> B -> B`` from one factory);
     relative stack distance (``len(seen) - seen[marker]``) disambiguates them
     while remaining position-independent. Malformed ``__wrapped__`` loops
     fail closed rather than silently truncating at an unscanned leaf, kept
     distinct from legitimate call-graph recursion (such as recursive
     ``@lru_cache`` functions).
   * **Fixed-size SHA-256 node digests + strong-ref ``_memo``:**
     Shared dependency DAGs of functions, ``@wraps`` layers, dataclasses, and
     ``__quack_semantic_key__`` objects otherwise blow up exponentially in
     traversal work and ``repr(key)`` size. Compaction applies to those graph
     nodes (not plain containers). Memoizing only nodes with no outstanding
     backrefs (``not sub_refs`` — a child strips refs to itself before
     propagating, so an outer parent can memoize a closed cycle) guarantees a
     cached digest never depends on which ancestor is active in ``seen``
     (keeping dict/set order invariant), and keeping strong references in
     ``_memo`` prevents CPython ``id()`` reuse on temporary objects returned
     by ``__quack_semantic_key__``.
   * **Bound receivers and explicit ``.__wrapped__`` guard:** Non-module
     ``__self__`` receivers (Python bound methods and C builtins like
     ``dict.get`` or ``int.__mul__``, direct or wrapped) are semantic inputs,
     not trace-rewritten globals, so they are keyed fail-closed throughout the
     chain. Reaching past a toolchain boundary via inline ``.__wrapped__``
     attribute access inside a followed user wrapper above that boundary is
     rejected as a best-effort guard (``co_names`` only, so unrelated string
     literals do not false-positive); plain callers doing
     ``helper.__wrapped__(x)``, helper-mediated unwrapping, and dynamic
     reflection (``getattr``, ``inspect.unwrap``) across a toolchain boundary
     are outside the supported contract.
   * **Deterministic bytecode fallback (``_code_fingerprint``):** For
     source-less code (``exec``, lambdas), hashing only ``co_code`` and
     ``repr(co_consts)`` misses calling conventions (``*x`` vs ``x``), leaks
     nested ``CodeType`` memory addresses, and varies with ``PYTHONHASHSEED``
     on ``frozenset`` constants.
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
    """Normalize ``seen`` to an active-stack ``{marker: depth}`` mapping so
    back-references carry an unambiguous relative stack distance while keeping
    the public ``seen=set()`` / ``seen=None`` call contract."""
    if seen is None:
        return {}
    if isinstance(seen, dict):
        return seen
    return {marker: i for i, marker in enumerate(seen)}


def _memoized_digest_node(kind, obj, ident, seen, _memo, _backrefs, build_payload):
    """Cycle-safe, fixed-size digest for a graph node (``qsk`` or ``dataclass``).
    Memoizes strictly acyclic subtrees under a strong reference so shared DAGs
    stay O(V + E) in time and O(1) in repr size without ``id()`` reuse."""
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

    Supported: primitives, containers, enums, modules/classes (by qualname —
    their source is covered by the package fingerprint), functions/methods/
    builtins/partials, dataclasses, and anything implementing
    ``__quack_semantic_key__(self) -> object`` (recursed through this same
    keyer). Everything else raises: a value we cannot fingerprint must never
    reach the compile cache, because a too-coarse key silently reuses the
    wrong kernel.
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
        # Sort by key repr BEFORE recursing so traversal order is invariant to
        # dict insertion order.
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
    wrapped = getattr(value, "__wrapped__", None)
    if callable(value) and wrapped is not None:
        if _is_toolchain_wrapper(value):
            return function_semantic_key(value, seen, _memo, _backrefs)
        if _is_lru_cache_wrapper(value):
            # Validate __wrapped__ acyclicity separately from dependency
            # back-references (e.g. a recursive @lru_cache function or a
            # @functools.wraps decorator above @lru_cache).
            _unwrap_layers(value)
            marker = ("id", id(value))
            if marker in seen:
                if _backrefs is not None:
                    _backrefs.add(id(value))
                return (
                    "wrapped_ref",
                    len(seen) - seen[marker],
                    type(value).__module__,
                    type(value).__qualname__,
                )
            next_seen = {**seen, marker: len(seen)}
            return ("wrapped", semantic_value_key(wrapped, next_seen, _memo, _backrefs))
        raise TypeError(
            f"epilogue callable wrapper {value!r} (type {type(value).__module__}."
            f"{type(value).__qualname__}) has no fail-closed semantic key. "
            "Implement __quack_semantic_key__(self) -> object returning a "
            "supported value that changes whenever the traced math would."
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


# Packages whose functions fingerprint by name: the toolchain the traced code
# is written against, pinned by the environment (the disk cache stamps the
# cutlass and tvm_ffi versions). Keep this narrow — never include open PEP 420
# namespaces (like ``nvidia``) or independently upgradeable optional packages.
_EXTERN_PACKAGES = frozenset(
    {
        "cutlass",
        "nvidia_cutlass_dsl",
        "iket",
        "tvm_ffi",
        "torch",
        "numpy",
        "cuda",
    }
)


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


def _is_extern_pkg(module_name: str, filename: str = "") -> bool:
    if module_name.partition(".")[0] in _EXTERN_PACKAGES:
        return True
    if filename:
        dsl_root = _cutlass_dsl_packages_root()
        if dsl_root is not None and os.path.realpath(filename).startswith(dsl_root):
            return True
    return False


def _is_lru_cache_wrapper(obj) -> bool:
    """True for stdlib ``functools.lru_cache`` wrappers (pure memoizers with
    no code or math state of their own)."""
    t = type(obj)
    return t.__module__ == "functools" and t.__name__ == "_lru_cache_wrapper"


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
    toolchain (:data:`_EXTERN_PACKAGES`). Like classes and modules, they
    fingerprint by qualname only: their source is pinned by the environment,
    and recursing into them would pull runtime-MUTABLE library globals into
    the digest — e.g. any fn touching cutlass's dsl_user_op machinery reaches
    cutlass._mlir_helpers.op, which lazily materializes _DSL_PACKAGE_ROOT(S)
    on the first traced op, so the digest would depend on whether this process
    compiled anything yet.

    Everything else is fingerprinted by content, installed or not: a
    downstream package in site-packages is user code, and two closures of one
    of its factories are two different epilogues."""
    # Where the function was WRITTEN: a user function under @cute.jit or
    # @dsl_user_op is a wrapper whose own code lives in cutlass, and judging
    # by that would fingerprint every such function by name alone.
    inner = _unwrap_layers(fn)[-1]
    inner = getattr(inner, "__func__", inner)
    if isinstance(inner, (types.BuiltinFunctionType, types.MethodWrapperType)):
        return True
    module = getattr(inner, "__module__", None) or ""
    filename = getattr(getattr(inner, "__code__", None), "co_filename", "")
    if _is_extern_pkg(module, filename):
        return True
    if not filename:
        return False
    real = os.path.realpath(filename)
    installed = f"{os.sep}site-packages{os.sep}" in real or (
        f"{os.sep}dist-packages{os.sep}" in real
    )
    return real.startswith(_stdlib_root()) and not installed


def _is_toolchain_wrapper(layer) -> bool:
    """True for a decorator's wrapper written in the toolchain
    (:data:`_EXTERN_PACKAGES` or CuTe DSL's ``dsl_packages`` tree:
    ``cute.jit``'s, ``dsl_user_op``'s). ``functools.wraps`` copied the wrapped
    function's ``__module__`` onto it, so for functions go by the globals and
    code file the wrapper runs in, and for callable instances go by
    ``type(layer).__module__``. Not the standard library: a
    ``contextlib.ContextDecorator``'s wrapper holds the user's decorator
    object."""
    if inspect.isfunction(layer):
        module = (getattr(layer, "__globals__", None) or {}).get("__name__") or ""
        filename = getattr(getattr(layer, "__code__", None), "co_filename", "")
    else:
        module = getattr(type(layer), "__module__", None) or ""
        filename = getattr(sys.modules.get(module), "__file__", None) or ""
    return _is_extern_pkg(module, filename)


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
    line is the ``def``, and the decorator lines drop out of the result. A mod
    built after such a trace then got a different digest from one built
    before it, for the same source: one kernel under two cache keys, and a
    mismatch whenever another process rebuilt the mod. So locate the ``def``
    in the file by either line and always return the decorated form."""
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
    """Deterministic digest of a single ``co_consts`` entry, canonicalizing
    unordered containers (``frozenset``) and recursing into nested code
    objects instead of ``repr``'ing memory addresses or hash-randomized sets."""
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


def _code_mentions_wrapped_attr(code: types.CodeType) -> bool:
    """Best-effort check: True if ``code`` (or any nested code object)
    directly accesses a ``.__wrapped__`` attribute (``co_names`` only, so
    unrelated string literals like ``{"__wrapped__": ...}`` do not match).
    Does not cover dynamic reflection (``getattr``) or helper-mediated
    unwrapping across a toolchain boundary, which are unsupported."""
    if "__wrapped__" in code.co_names:
        return True
    return any(
        isinstance(c, types.CodeType) and _code_mentions_wrapped_attr(c) for c in code.co_consts
    )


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


def function_semantic_key(fn, seen=None, _memo=None, _backrefs=None):
    """Fingerprint source plus the globals/closures that can change its math.

    A plain function is followed all the way: its source, its defaults, and
    every global and closure cell it names, recursively.

    A function under a toolchain decorator (``@cute.jit``, ``@dsl_user_op``)
    is fingerprinted by its own source only. What
    it reads from its module — a constant, another helper it calls — is NOT
    followed: the DSL rewrites a traced function in place, so the names it
    references are not the same before and after a trace, and a key built
    from them would depend on what the process has compiled so far. Such
    code is covered by the disk cache's source fingerprint instead, which
    hashes every file of the quack package and of each directory in
    ``quack.cache.EXTRA_SOURCE_DIRS``. So inside quack nothing is missed; a
    downstream project either lists its source directory there, or keeps its
    ``@cute.jit`` helpers self-contained and passes what varies through the
    epilogue fn (a plain function, followed in full).

    The decorators' wrappers on top of it are followed, every layer (code,
    defaults, and closures), down to the first wrapper written in the
    toolchain: what a decorator does and captured (``scale(2.0)(fn)``, a
    ``ContextDecorator``'s fields) changes the math. That wrapper is not
    followed, nor anything under it: what ``cute.jit``'s or ``dsl_user_op``'s
    wrapper names is runtime machinery (the DSL class, executors, locks,
    config flags), pinned by the toolchain version and in part without a
    semantic key; and the DSL requires ``cute.jit`` innermost and rewrites
    the function under it in place. Non-function callable wrappers outside
    the toolchain and ``functools.lru_cache`` fail closed."""
    seen = _as_seen_map(seen)
    if _memo is None:
        _memo = {}
    # Guard against cycles by OBJECT: two closures of one factory share a
    # qualname and differ in what they captured.
    raw_layers = _unwrap_layers(fn)
    inner = raw_layers[-1]
    inner_fn = getattr(inner, "__func__", inner)
    leaf_ident = (
        getattr(inner_fn, "__module__", None),
        getattr(inner_fn, "__qualname__", None),
    )
    marker = ("id", id(fn))
    if marker in seen:
        if _backrefs is not None:
            _backrefs.add(id(fn))
        return ("function_ref", len(seen) - seen[marker], *leaf_ident)
    memo_key = ("fn", id(fn))
    cached = _memo.get(memo_key)
    if cached is not None and cached[0] is fn:
        return cached[1]
    # Only put ``fn`` itself on the active recursion stack — NOT the wrapped
    # layers below it. Direct wrapper->wrapped forwarding edges are recognized
    # via ``chain_index`` inside ``_layer_deps`` so unrelated helper functions
    # called by a wrapper still fingerprint the wrapped leaf identically
    # regardless of traversal order, and acyclic @wraps chains stay memoizable.
    local_seen = {**seen, marker: len(seen)}
    sub_refs: set[int] = set()

    # A bound method (Python or C-builtin, e.g. Op(2).f, JitCallable(Op(2).f),
    # or JitCallable((2).__mul__)) carries a semantic receiver on __self__;
    # key every non-module receiver in the chain fail-closed (both at layer 0
    # for direct function_semantic_key callers and inside __wrapped__).
    bound_receivers = tuple(
        semantic_value_key(receiver, local_seen, _memo, sub_refs)
        for layer in raw_layers
        if (receiver := getattr(layer, "__self__", None)) is not None
        and not isinstance(receiver, types.ModuleType)
    )

    # Strip pure memoizer layers (functools.lru_cache) before deciding plain
    # vs decorated, so lru_cache(plain_closure) still scans the closure while
    # lru_cache(cute.jit(fn)) still stops at cute.jit.
    indexed_layers = [
        (idx, layer) for idx, layer in enumerate(raw_layers) if not _is_lru_cache_wrapper(layer)
    ] or [(len(raw_layers) - 1, inner)]
    is_extern_leaf = _is_extern_function(inner_fn)

    # Follow every user decorator layer down to the leaf, stopping at the first
    # toolchain wrapper (whose body and wrapped leaf are runtime/trace-rewritten
    # machinery) and never entering an extern leaf.
    followed: list[tuple[int, object]] = []
    hit_toolchain = False
    for idx, layer in indexed_layers[:-1]:
        layer_fn = getattr(layer, "__func__", layer)  # a bound method: its function
        if _is_toolchain_wrapper(layer_fn):
            hit_toolchain = True
            break
        if not inspect.isfunction(layer_fn):
            raise TypeError(
                f"epilogue callable wrapper {layer_fn!r} (type "
                f"{type(layer_fn).__module__}.{type(layer_fn).__qualname__}) "
                "has no fail-closed semantic key"
            )
        followed.append((idx, layer_fn))

    if hit_toolchain:
        for _, layer_fn in followed:
            code = getattr(layer_fn, "__code__", None)
            if code is not None and _code_mentions_wrapped_attr(code):
                raise TypeError(
                    f"epilogue wrapper {layer_fn!r} accesses .__wrapped__ across a "
                    "toolchain decorator boundary, which has no fail-closed semantic key"
                )
    elif not is_extern_leaf:
        if not inspect.isfunction(inner_fn):
            raise TypeError(f"cannot fingerprint epilogue callable {fn!r}")
        followed.append((indexed_layers[-1][0], inner_fn))

    if is_extern_leaf and not followed and not bound_receivers:
        result = ("extern_function", *leaf_ident)
        _memo[memo_key] = (fn, result)
        return result

    leaf_key = ("extern_function", *leaf_ident) if is_extern_leaf else _own_source_hash(inner_fn)
    deps = tuple(
        _layer_deps(
            layer_fn,
            local_seen,
            _memo,
            sub_refs,
            include_code=(layer_fn is not inner_fn),
            chain_index={id(raw_layers[idx + 1]): idx + 1}
            if layer_fn is not inner_fn and idx + 1 < len(raw_layers)
            else {},
        )
        for idx, layer_fn in followed
    )
    # Digest the subtree into a fixed-size token so shared dependency DAGs
    # stay O(1) in repr size and O(V + E) in traversal time. Only memoize
    # strictly acyclic subtrees (sub_refs empty): a cyclic node's key depends
    # on which cycle member is active in ``seen``.
    body_digest = hashlib.sha256(repr((leaf_key, deps, bound_receivers)).encode()).hexdigest()
    result = ("function", *leaf_ident, body_digest)
    if not sub_refs:
        _memo[memo_key] = (fn, result)
    elif _backrefs is not None:
        _backrefs.update(sub_refs - {id(fn)})
    return result


def _key_layer_value(value, seen, _memo, _backrefs, chain_index):
    idx = chain_index.get(id(value))
    if idx is not None:
        return ("chain_ref", idx)
    return semantic_value_key(value, seen, _memo, _backrefs)


def _layer_deps(
    fn, seen, _memo, _backrefs, *, include_code: bool = False, chain_index: dict
) -> tuple:
    """Semantic keys of a function layer's code (when a wrapper), defaults,
    and referenced globals/closures."""
    try:
        closure_vars = inspect.getclosurevars(fn)
    except TypeError:
        referenced = {}
    else:
        referenced = {**closure_vars.globals, **closure_vars.nonlocals}
    closure = tuple(
        (name, _key_layer_value(value, seen, _memo, _backrefs, chain_index))
        for name, value in sorted(referenced.items())
        if not name.startswith("__")
    )
    raw_defaults = getattr(fn, "__defaults__", None)
    defaults_key = (
        None
        if raw_defaults is None
        else (
            "tuple",
            tuple(_key_layer_value(v, seen, _memo, _backrefs, chain_index) for v in raw_defaults),
        )
    )
    raw_kwdefaults = getattr(fn, "__kwdefaults__", None)
    kwdefaults_key = (
        None
        if raw_kwdefaults is None
        else (
            "dict",
            tuple(
                (rk, _key_layer_value(v, seen, _memo, _backrefs, chain_index))
                for rk, v in sorted(
                    ((repr(k), v) for k, v in raw_kwdefaults.items()), key=lambda kv: kv[0]
                )
            ),
        )
    )
    layer_state = (defaults_key, kwdefaults_key, closure)
    if include_code:
        return (_own_source_hash(fn), *layer_state)
    return layer_state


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
