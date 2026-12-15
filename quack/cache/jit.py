# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.
"""Persistent ``.o`` cache for CuTe DSL compiled kernels.

Compiled kernels are exported as object files (``.o``) via ``export_to_c``. On
subsequent runs the ``.o`` is loaded via tvm_ffi (~1 ms) instead of
re-generating IR + re-JIT'ing (~500 ms per kernel).

Runtime config (``CACHE_ENABLED``, ``CACHE_DIR``, ``EXTRA_SOURCE_DIRS``)
lives in :mod:`quack.cache` (the package init).

Only replayable callers (pytest and the autotuner) defer a miss. Other
callers using a pool wait for the worker without unwinding the call.
"""

from __future__ import annotations

import functools
import hashlib
import os
import pickle
import sys
import sysconfig
import threading
import time
import warnings
from collections import namedtuple
from contextlib import ExitStack, nullcontext
from pathlib import Path

import cutlass
import cutlass.cute as cute
import tvm_ffi

from quack.cache.disk import FileLock, atomic_output, get_cache_path, key_digest

# `quack.cache` (the package itself) holds the mutable runtime flags as a
# single source of truth; reads happen via attribute access on `_state` so we
# always see the live value, not a snapshot taken at module import.
import quack.cache as _state  # noqa: E402  (intentional partial-import; see __init__.py)


EXPORT_FUNC_NAME = "func"
LOCK_TIMEOUT = 60
CacheInfo = namedtuple("CacheInfo", ["hits", "misses", "maxsize", "currsize"])


def _hash_source_dir(h, root: Path) -> None:
    """Hash reachable Python sources, following directory links without revisiting cycles."""
    if not root.is_dir():
        raise FileNotFoundError(f"Missing compile source directory: {root}")

    def onerror(exc):
        raise exc  # An incomplete scan is not a usable persistent cache key.

    h.update(b"\0root\0")
    seen = {}
    for path, dirs, files in os.walk(root, followlinks=True, onerror=onerror):
        directory = Path(path)
        stat = directory.stat()
        ident = (stat.st_dev, stat.st_ino)
        relative = os.fsencode(directory.relative_to(root).as_posix())
        if ident in seen:
            # Retargeting an alias between two already visited packages matters.
            # Use logical paths, not machine-specific inode numbers, in the digest.
            h.update(b"alias\0" + relative + b"\0" + seen[ident] + b"\0")
            dirs.clear()
            continue
        seen[ident] = relative
        dirs.sort()  # deterministic first visit, including when a link sorts first
        for name in sorted(files):
            src = directory / name
            if name.endswith(".py") and src.is_file():
                h.update(b"file\0" + os.fsencode(src.relative_to(root).as_posix()) + b"\0")
                content = src.read_bytes()
                h.update(len(content).to_bytes(8, "little"))
                h.update(content)


@functools.cache
def _root_snapshot():
    registered = tuple(_state.EXTRA_SOURCE_DIRS)
    return registered, tuple(Path(root).resolve() for root in registered)


def _source_roots() -> tuple[Path, ...]:
    # pytest starts the pool before collection imports downstream kernels.
    # Freeze this list on the first disk lookup, not at executor construction.
    registered, roots = _root_snapshot()
    if registered != tuple(_state.EXTRA_SOURCE_DIRS):
        raise RuntimeError("Register EXTRA_SOURCE_DIRS before the first JIT disk lookup")
    return roots


@functools.cache
def _compile_target() -> str:
    """The target used by both offline packing and the DSL, without binding a GPU."""
    import torch
    from cutlass.cutlass_dsl import CuTeDSL

    dsl = CuTeDSL._get_dsl()
    dispatch = os.getenv("QUACK_ARCH")
    # A GPU-less DSL otherwise defaults to sm_100a, even for QUACK_ARCH=90.
    # Never infer the target from a dispatch override on a GPU proxy runner.
    if dispatch and not os.getenv("CUTE_DSL_ARCH") and not torch.cuda.is_available():
        cc = dispatch.strip().lower().removeprefix("sm").removeprefix("_")
        if cc.isdigit() and int(cc) >= 90:
            cc += "a"
        dsl.envar.arch = f"sm_{cc}"
    return dsl.get_arch_enum().name


@functools.cache
def _arch_env() -> tuple[str, str]:
    """Dispatch is a property of the device (or proxy), not the ptxas target."""
    import torch

    _check_device()
    target = _compile_target()
    dispatch = os.getenv("QUACK_ARCH")
    if not dispatch:
        if not torch.cuda._is_in_bad_fork() and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            dispatch = f"{major}{minor}"
        else:
            dispatch = target.removeprefix("sm_").rstrip("af")
    return dispatch, target


def _compute_source_fingerprint() -> str:
    return _fingerprint(_source_roots())


@functools.cache
def _fingerprint(roots: tuple[Path, ...]) -> str:
    """One immutable compilation environment, independent of the cache root."""
    import quack
    import torch

    # Invalid roots mustn't trigger a full package scan on every miss.
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Missing compile source directory: {root}")
    abi = (
        sys.implementation.cache_tag,
        sysconfig.get_platform(),
        cutlass.__version__,
        tvm_ffi.__version__,
        torch.version.cuda,
        *_arch_env(),
        os.getenv("CUTE_DSL_PTXAS_PATH"),
        os.getenv("CUTE_DSL_PTXAS_OPTIONS"),
    )
    h = hashlib.sha256(repr(abi).encode())
    _hash_source_dir(h, Path(quack.__file__).resolve().parent)
    for root in roots:
        _hash_source_dir(h, root)
    return h.hexdigest()


# Only heterogeneous machines need a current-device lookup on the hot path.
_device_guard = None
_device_lock = threading.Lock()


def _check_device(device=None):
    """Check both the compiler's current device and any explicit operand device."""
    global _device_guard
    if _device_guard is not None:
        if _device_guard:
            _device_guard(device)
        return
    import torch

    # Cross-compilation and forked children may not initialize CUDA. Leave
    # the guard unbound if a real device has not been used yet.
    if not torch.cuda.is_initialized() and (
        os.getenv("CUDA_VISIBLE_DEVICES") == ""
        or (os.getenv("QUACK_ARCH") and os.getenv("CUTE_DSL_ARCH"))
        or torch.cuda._is_in_bad_fork()
    ):
        return

    with _device_lock:
        if _device_guard is None:
            count = torch.cuda.device_count()
            capacities = (
                [torch.cuda.get_device_capability(i) for i in range(count)] if count > 1 else []
            )
            if len(set(capacities)) <= 1:
                _device_guard = False
            else:
                capacity = capacities[torch.cuda.current_device()]

                def check(operand):
                    idx = operand.index if operand is not None else None
                    if capacities[torch.cuda.current_device()] != capacity or (
                        idx is not None and capacities[idx] != capacity
                    ):
                        raise RuntimeError("QuACK requires one GPU architecture per process")

                check(device)  # A rejected first call must not bind the process.
                _device_guard = check
                return
    if _device_guard:
        _device_guard(device)


@functools.lru_cache(maxsize=None)
def _mark_in_use(fingerprint_dir: Path) -> None:
    """Bump the fingerprint directory's mtime, once per process.

    A directory's mtime changes only when entries are added or removed, so a
    fully warm cache that is only read would keep the mtime of its last
    compile. CI prunes fingerprint directories by mtime and shares them
    between runners: without this, a directory still in use by one run could
    look a week old and be deleted under it by another run's prune.
    """
    try:
        os.utime(fingerprint_dir)
    except OSError:
        pass  # e.g. a read-only cache: pruning is not our concern there


def _disk_key(obj):
    """An argument as it enters the disk key. An object that defines
    ``__quack_cache_key__()`` (an epilogue or transform mod, passed to the
    compile function as itself) is that key: what it is, not which object it
    is. Plain tuples are walked, so such an object is found as an argument or
    inside tuples of arguments; anything else is pickled as it is."""
    key = getattr(type(obj), "__quack_cache_key__", None)
    if key is not None:
        return key(obj)
    if type(obj) is tuple:
        return tuple(_disk_key(item) for item in obj)
    return obj


def _key_to_hash(key: tuple) -> str:
    identity = _disk_key(key)  # user key errors must propagate
    try:
        return key_digest(pickle.dumps(identity))
    except (TypeError, AttributeError) as exc:
        raise pickle.PicklingError(str(exc)) from exc


# ---------------------------------------------------------------------------
# JIT cache decorator
# ---------------------------------------------------------------------------


# Called after any jit cache is cleared, so caches of launch decisions built on top of
# compiled kernels (quack.dispatch) do not keep replaying a kernel that was dropped.
CLEAR_HOOKS: list = []


class _KernelCache(dict):
    def clear(self):
        # Both fn.cache.clear() (e.g. through_pool) and fn.cache_clear() must
        # invalidate dispatch recipes holding references to these kernels.
        super().clear()
        for hook in CLEAR_HOOKS:
            hook()


def _load(path):
    return cute.runtime.load_module(str(path), enable_tvm_ffi=True)[EXPORT_FUNC_NAME]


def _read(path):
    # POSIX rename leaves a reader's inode intact. On Windows an open file can
    # prevent replacement, so coordinate with the writer.
    lock = (
        FileLock(path.with_suffix(".lock"), exclusive=False, timeout=LOCK_TIMEOUT)
        if sys.platform == "win32"
        else nullcontext()
    )
    with lock:
        return _load(path)


def _build(path, compile_fn, *, worker=False):
    """Return (callable, built). Workers need the file, never a loaded callable."""
    with ExitStack() as stack:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            stack.enter_context(
                FileLock(path.with_suffix(".lock"), exclusive=True, timeout=LOCK_TIMEOUT)
            )
        except (OSError, RuntimeError) as exc:
            if worker:
                raise
            warnings.warn(
                f"quack cache: cannot lock {path}: {exc}; compiling locally", RuntimeWarning
            )
            return compile_fn(), True

        if os.path.isfile(path):
            if worker:
                return None, False
            try:
                return _load(path), False
            except Exception as exc:
                # A reader's CUDA context may be at fault. Never unlink the old
                # file: even a failed repair should leave other readers alone.
                warnings.warn(f"quack cache: cannot load {path}: {exc}; rebuilding", RuntimeWarning)

        kernel = compile_fn()
        try:
            with atomic_output(path) as tmp:
                kernel.export_to_c(object_file_path=str(tmp), function_name=EXPORT_FUNC_NAME)
        except Exception as exc:
            if worker:
                raise
            warnings.warn(f"quack cache: export failed for {path}: {exc}", RuntimeWarning)
        return kernel, True


def _origin(module):
    """Distinguish downstream modules with the same name in different source roots."""
    filename = getattr(module, "__file__", None)
    if not filename:
        return None
    path = Path(filename).resolve()
    package = Path(__file__).resolve().parents[1]
    return path.relative_to(package) if path.is_relative_to(package) else path


def _compiler_binding(module, qualname):
    """Resolve exactly the function supplied to jit_cache, including other decorators."""
    obj = module
    for part in qualname.split("."):
        obj = getattr(obj, part)
    # With cached = jit_cache(decorated), the module still binds decorated.
    return getattr(obj, "__quack_compile__", obj)


def _importable(fn):
    module = sys.modules.get(fn.__module__)
    if fn.__module__ in ("__main__", "__mp_main__") or not getattr(module, "__file__", None):
        return False
    try:
        return _compiler_binding(module, fn.__qualname__) is fn
    except AttributeError:
        return False  # e.g. a factory-local closure


def _memory_only(fn, args, kwargs, reason):
    from quack.cache import async_compile as ac

    start = time.monotonic()
    kernel = fn(*args, **kwargs)
    if ac._current_pool() is not None:
        ac.record_fallback(None, fn.__qualname__, "unshippable", reason, time.monotonic() - start)
    return kernel, True


def _resolve(fn, args, kwargs):
    """Memory miss: return (kernel, compiled_locally) or defer the caller."""
    if not _state.CACHE_ENABLED:
        return fn(*args, **kwargs), True

    from quack.cache import async_compile as ac

    # A name that cannot identify the compiler in a worker is no safer for
    # a disk lookup, even when there is no pool. Keep per-wrapper memory hits.
    if not _importable(fn):
        reason = f"{fn.__module__}.{fn.__qualname__} is not importable"
        return _memory_only(fn, args, kwargs, reason)
    try:
        origin = _origin(sys.modules[fn.__module__])
        identity = (fn.__module__, origin, fn.__qualname__, args, tuple(sorted(kwargs.items())))
        sha = _key_to_hash(identity)
        directory = get_cache_path().resolve() / _compute_source_fingerprint()
    except (pickle.PicklingError, OSError) as exc:
        warnings.warn(f"quack cache: cannot prepare object cache: {exc}", RuntimeWarning)
        return _memory_only(fn, args, kwargs, str(exc))
    _mark_in_use(directory)
    path = directory / f"{sha}.o"

    fallback = None
    present = os.path.isfile(path)
    if not present:
        fallback = ac.offload(path, fn, args, kwargs)
    if present or (fallback is None and os.path.isfile(path)):
        try:
            kernel = _read(path)
        except Exception as exc:
            if ac._current_pool() is not None:
                fallback = ("missing_object", f"could not load {path}: {exc}")
        else:
            return kernel, False

    start = time.monotonic()
    try:
        kernel, built = _build(path, lambda: fn(*args, **kwargs))
    except Exception as exc:
        if fallback and fallback[0] == "worker_failed":
            exc.add_note(f"quack cache: the async compile worker failed too: {fallback[1]}")
        raise
    if built and fallback:
        ac.record_fallback(sha, fn.__qualname__, *fallback, time.monotonic() - start)
        if fallback[0] == "worker_failed":
            warnings.warn(
                f"quack cache: async compile failed for {fn.__qualname__} "
                f"[{sha[:12]}]: {fallback[1]}; compiled in-process instead",
                RuntimeWarning,
                stacklevel=3,
            )
    return kernel, built


_KW = object()


def jit_cache(fn):
    """Cache a tensor-free compiler by its explicit specialization arguments.

    Disk and worker reuse require a stable module-level binding (including a
    static method). Local factories, __main__ and unresolvable names use only
    the wrapper's memory cache. We don't fingerprint captured values, mutable
    globals, dynamic rebinding or arbitrary decorator state. Pass everything
    that can change the code as an argument and keep it immutable. Register
    downstream Python source trees in EXTRA_SOURCE_DIRS before the first disk
    lookup. Directory links are followed, including targets outside the root.
    """
    cache = _KernelCache()
    hits = misses = 0

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        nonlocal hits, misses
        if _device_guard is not False:
            _check_device()
        key = args + (_KW, *sorted(kwargs.items())) if kwargs else args
        if key in cache:
            hits += 1
            return cache[key]

        kernel, built = _resolve(fn, args, kwargs)
        cache[key] = kernel
        if built:
            misses += 1
        else:
            hits += 1
        return kernel

    def cache_clear():
        nonlocal hits, misses
        cache.clear()
        hits = 0
        misses = 0

    def cache_info():
        return CacheInfo(hits=hits, misses=misses, maxsize=None, currsize=len(cache))

    wrapper.cache = cache
    wrapper.__quack_compile__ = fn
    wrapper.cache_clear = cache_clear
    wrapper.cache_info = cache_info
    return wrapper
