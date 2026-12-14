# Copyright (c) 2026, Tri Dao.
"""Async kernel compilation: defer-and-retry via a pool of CPU subprocesses.

When a pool is active, ``jit_cache`` handles a ``.o``-cache miss by
submitting the pickled ``(module, qualname, args, kwargs)`` of the
``_compile_*`` function to the pool and raising :class:`CompilePending`
instead of compiling in-process. The caller defers the work item, runs
something else, and retries once the ``.o`` lands (a ~1 ms load). Two
callers implement this loop:

* the pytest plugin's ``--async-compile`` defer loop (tests are the work
  items; see :mod:`quack.testing.pytest_plugin`);
* the autotuner's bench loop under :func:`pool_scope` (candidate configs
  are the work items; see :class:`quack.autotuner.Autotuner`).

Design notes:

* **The ``.o`` file is the only rendezvous** between workers and consumers —
  compiled kernels aren't picklable, so the persistent cache doubles as the
  IPC channel, and the per-key ``flock`` in ``jit_cache`` doubles as
  cross-process dedupe (multiple pools / xdist workers coexist safely;
  :func:`_flock_held_exclusively` lets a consumer defer on a key some other
  process is already compiling).
* **Workers never launch kernels by construction**: they call the
  tensor-free ``_compile_*`` functions directly, GPU-blind (arch pinned via
  ``QUACK_ARCH``/``CUTE_DSL_ARCH``, ``CUDA_VISIBLE_DEVICES=""``).
* **Worker startup is an Inductor-style sidecar**: a ``forkserver`` preloads
  torch/cutlass once (:mod:`quack.cache._pool_preload`, ~13 s) and workers
  fork from it copy-on-write (~0.1 s each). :func:`_neutral_main` keeps
  multiprocessing child prep from re-executing the user's script.
* **Failure semantics**: a failed pool compile is never trusted — the
  consumer falls through to an in-process compile so the real exception
  surfaces with a local traceback.

Env knobs: ``QUACK_ASYNC_COMPILE_START=spawn`` (disable the fork sidecar),
``QUACK_COMPILE_WORKERS`` (shared-executor size, default 8).
"""

from __future__ import annotations

import base64
import contextlib
import importlib
import os
import pickle
import sys
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import get_context
from typing import NamedTuple, Optional

import cloudpickle

from quack.cache.disk import flock_held_exclusively as _flock_held_exclusively


class Fallback(NamedTuple):
    """One kernel that an active pool should have compiled and did not.

    Compiled in-process instead (the slow, serial path), ``reason``:
    ``unshippable`` (the key could not be sent to a worker), ``worker_failed``
    (the worker raised or died), ``missing_object`` (the worker reported
    success but its ``.o`` is absent or unloadable), ``suppressed`` (the
    caller gave up on the pool: max attempts / wedge).

    Or compiled by nobody, ``reason`` ``never_built``: the worker failed and
    the caller's retry got by without asking for this kernel again (see
    :meth:`CompilePool.orphaned`). The request and the retry disagree about
    which kernel is needed, e.g. one kernel under two disk keys.
    """

    sha: str
    qualname: str
    reason: str
    detail: str
    seconds: float  # wall time of the in-process compile


# Process-wide log of fallbacks, drained by whoever attributes them (the
# pytest plugin: per test). Bounded by the number of distinct keys.
_fallbacks: list[Fallback] = []


def record_fallback(sha: str, qualname: str, reason: str, detail: str, seconds: float) -> None:
    _fallbacks.append(Fallback(sha, qualname, reason, detail, seconds))


def drain_fallbacks() -> list[Fallback]:
    out = _fallbacks[:]
    _fallbacks.clear()
    return out


def pool_bypass_reason() -> Optional[str]:
    """Why a pool that exists is not being used for this call, else None."""
    if _pool_suppressed() and _current_pool() is not None:
        return "suppressed"
    return None


class CompilePending(BaseException):
    """A jit_cache miss was submitted to the async compile pool.

    The caller (test) cannot proceed until the ``.o`` exists; the test runner
    should defer the test and retry it later. Carries the cache ``sha`` so
    the runner can poll for completion without re-running the test.

    Derives from :class:`BaseException` (like ``KeyboardInterrupt``) so that
    test-body ``except Exception`` / ``pytest.raises(Exception)`` blocks
    cannot swallow it and turn a not-yet-run test into a false pass. Only
    the plugin's phase hooks are supposed to catch it.
    """

    def __init__(self, sha: str, qualname: str):
        super().__init__(f"kernel compile pending in pool: {qualname} [{sha[:12]}]")
        self.sha = sha
        self.qualname = qualname


def _detect_arch_env() -> tuple[Optional[str], Optional[str]]:
    """Return (QUACK_ARCH, CUTE_DSL_ARCH) for GPU-blind pool workers.

    The two overrides answer different questions. ``QUACK_ARCH`` is the
    Python-side *dispatch* arch (which kernel class / configs get traced) and
    is forwarded verbatim so worker-side dispatch matches the submitter.
    ``CUTE_DSL_ARCH`` is the ptxas *target*, and it must be whatever the main
    process compiles and loads: the explicit env override if set, else the
    physical GPU. It must NOT be derived from ``QUACK_ARCH`` — on the CI
    proxy legs (``QUACK_ARCH=120`` on an H100) the main process still
    compiles the SM120-dispatched code for sm_90a, the only arch the runner
    can load; a worker .o targeting sm_120a would fail cuModuleLoad and
    demote every pool compile to an in-process recompile. Only on a GPU-less
    box (the CPU-only cross-compile workflow) does ``QUACK_ARCH`` double as
    the target. The workers themselves never touch the CUDA driver (no
    context per worker, fork-safe) — this detection runs in the parent.
    """
    quack_arch = os.environ.get("QUACK_ARCH")
    cute_arch = os.environ.get("CUTE_DSL_ARCH")
    if cute_arch is None:
        try:
            import torch

            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability()
                cc = f"{major}{minor}"
                cute_arch = f"sm_{cc}a" if major >= 9 else f"sm_{cc}"
        except Exception:
            pass
    if cute_arch is None and quack_arch is not None:
        # CPU-only box: the dispatch arch is the only target we have.
        from quack.cute_dsl_utils import _parse_arch_str

        major, minor = _parse_arch_str(quack_arch)
        cc = f"{major}{minor}"
        cute_arch = f"sm_{cc}a" if major >= 9 else f"sm_{cc}"
    if quack_arch is None and cute_arch is not None:
        # No dispatch override: pin workers to the physical arch so their
        # GPU-blind get_device_capacity agrees with the parent's detection.
        quack_arch = cute_arch.removeprefix("sm_").removesuffix("a")
    return quack_arch, cute_arch


def _pin_dsl_arch(cute_dsl_arch: Optional[str]) -> None:
    """Force the ptxas target onto the already-built DSL singleton.

    cutlass-dsl >= 4.6.2 snapshots ``CUTE_DSL_ARCH`` when its env manager is
    constructed (4.6.0 read the env lazily) — and construction happens while
    ``quack``'s import chain pulls in ``cutlass``, before the pool's env
    pinning has run. ``envar.arch`` is the DSL's supported override point;
    without the re-latch, a GPU-blind worker's first ``.arch`` read falls
    back to ``detect_gpu_arch()``'s sm_100a default and every pool ``.o``
    silently targets the wrong arch — cudaErrorNoKernelImageForDevice at
    load time on any other GPU.
    """
    if cute_dsl_arch is None:
        return
    try:
        from cutlass.cutlass_dsl import CuTeDSL

        CuTeDSL._get_dsl().envar.arch = cute_dsl_arch
    except Exception:
        # Singleton not built yet: its constructor reads CUTE_DSL_ARCH from
        # the env (already pinned by the caller), so nothing to re-latch.
        pass


def _pool_initializer(quack_arch: Optional[str], cute_dsl_arch: Optional[str]):
    # GPU-blind compilation: hide devices and pin the target arch via the
    # same overrides the CPU-only compile workflow uses. Forked workers must
    # never initialize CUDA (fork-safety), and spawned workers save the
    # ~1-2 s + ~300 MB of a per-worker CUDA context.
    if quack_arch is not None:
        os.environ["QUACK_ARCH"] = quack_arch
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if cute_dsl_arch is not None:
        os.environ["CUTE_DSL_ARCH"] = cute_dsl_arch
    # Pay the heavy torch/cutlass import at worker start (no-op under
    # forkserver: the preload already imported it before the fork).
    import quack.cache  # noqa: F401

    # The import above may have constructed the DSL singleton before the env
    # pinning (spawn: no; forkserver: yes, in the sidecar) — re-latch either
    # way, it is idempotent.
    _pin_dsl_arch(cute_dsl_arch)


def _pool_worker(mod_name: str, qualname: str, key_b64: str, o_path: str) -> Optional[str]:
    """Compile one key. Returns None on success, error string on failure."""
    try:
        # Honor the submitter's cache root: the jit_cache wrapper recomputes
        # its export path from the live CACHE_DIR, and this worker (forked
        # from a sidecar that snapshotted the env at start) may disagree with
        # a submitter whose CACHE_DIR changed at runtime — the .o would land
        # in the wrong tree and every pool compile would look failed.
        # o_path is <cache_dir>/<source_fingerprint>/<sha>.o.
        import quack.cache as _state

        _state.CACHE_DIR = os.path.dirname(os.path.dirname(o_path))
        obj = importlib.import_module(mod_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        args, kwargs = pickle.loads(base64.b64decode(key_b64))
        # A worker is asked for each disk key once, so the wrapper's in-memory
        # cache can only ever answer for a DIFFERENT disk key: arguments that
        # compare equal but pickle differently (an IntEnum and its int) share
        # an in-memory entry and not a sha. Such a hit returns without
        # exporting, and the request fails with no .o. Emptying it also drops
        # the compiled kernels a long-lived worker would otherwise hold.
        getattr(obj, "cache", {}).clear()
        obj(*args, **kwargs)  # jit_cache wrapper: compiles + exports .o
        if not os.path.exists(o_path):
            return "compile succeeded but .o was not exported"
        return None
    except Exception as e:
        # The consumer will recompile in-process for a first-class traceback,
        # but a worker-only failure (env/serialization skew) never reproduces
        # there — keep the last frames so those are diagnosable from the
        # stats line alone.
        import traceback

        frames = traceback.format_exception(type(e), e, e.__traceback__)
        tail = "".join(frames[-4:]).strip().replace("\n", " | ")
        return f"{type(e).__name__}: {e} [worker: {tail[-600:]}]"


def _start_method() -> str:
    default_start = "spawn" if sys.platform == "win32" else "forkserver"
    return os.environ.get("QUACK_ASYNC_COMPILE_START", default_start)


def _make_executor(jobs: int, start_method: Optional[str] = None) -> ProcessPoolExecutor:
    """Build a compile-worker executor (Inductor-style forkserver sidecar).

    Forkserver + preload: one sidecar process pays the ~13 s torch/cutlass
    import once, workers fork from it in ~0.1 s each (copy-on-write). The
    forkserver singleton is shared per-process, so multiple executors (the
    test pool, the autotuner's) fork from the same warm sidecar. Opt out
    with QUACK_ASYNC_COMPILE_START=spawn.
    """
    start_method = start_method or _start_method()
    ctx = get_context(start_method)
    if start_method == "forkserver":
        ctx.set_forkserver_preload(["quack.cache._pool_preload"])
    return ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=ctx,
        initializer=_pool_initializer,
        initargs=_detect_arch_env(),
    )


_shared_executor: Optional[ProcessPoolExecutor] = None


def get_shared_executor() -> ProcessPoolExecutor:
    """Executor for ad-hoc compile tasks (e.g. autotuner precompile sweeps).

    Reuses the active :class:`CompilePool`'s executor when one exists (the
    pytest ``--async-compile`` session pool); otherwise lazily creates a
    process-wide executor sized by ``QUACK_COMPILE_WORKERS`` (default 8).
    Deliberately ignores :class:`suppress_pool` — suppression turns off the
    *defer-on-miss* behavior of jit_cache, not access to compile workers.
    """
    global _shared_executor
    pool = _current_pool()
    if pool is not None:
        return pool._executor
    if _shared_executor is None:
        import atexit

        _shared_executor = _make_executor(int(os.environ.get("QUACK_COMPILE_WORKERS", "8")))
        # Explicit teardown: without this, the executor is GC'd during
        # interpreter shutdown after its weakref machinery is already gone,
        # printing a spurious "Exception ignored in weakref_cb".
        atexit.register(_shared_executor.shutdown, wait=False, cancel_futures=True)
    return _shared_executor


@contextlib.contextmanager
def _neutral_main():
    """Stop multiprocessing child prep from re-executing the user's script.

    ``Process.start()`` captures preparation data from ``sys.modules['__main__']``:
    for a path-based script the *child* re-runs the whole file via
    ``runpy.run_path`` (so pickles referencing ``__main__`` resolve). Our
    tasks never reference ``__main__`` — the compile function is resolved by
    module name, and arguments defined in ``__main__`` travel by value
    (cloudpickle) — and a user script that, say, builds CUDA tensors at import time
    would kill every worker at spawn with "Cannot re-initialize CUDA in
    forked subprocess". Executor workers are spawned synchronously inside
    ``executor.submit`` (``_adjust_process_count``), so masking ``__main__``
    with an empty stub for the duration of the submit is sufficient and
    scoped. Single-threaded callers only (pytest defer loop, autotune bench
    loop).
    """
    import sys
    import types

    real_main = sys.modules.get("__main__")
    sys.modules["__main__"] = types.ModuleType("__main__")  # no __file__/__spec__
    try:
        yield
    finally:
        if real_main is not None:
            sys.modules["__main__"] = real_main


class CompilePool:
    """Process pool + in-flight bookkeeping, keyed by jit_cache sha.

    Owns its executor by default; pass ``executor=`` to share one (e.g.
    :func:`pool_scope` wraps the session-long shared executor so scoped
    pools don't respawn workers per autotune sweep). A shared executor is
    not shut down by :meth:`shutdown` — only this pool's futures are
    cancelled.
    """

    def __init__(self, jobs: Optional[int] = None, executor: Optional[ProcessPoolExecutor] = None):
        self._own_executor = executor is None
        # How our own executor starts workers (None: a shared executor, built
        # elsewhere); prewarm() branches on it, not on the live env.
        self._start_method = _start_method() if executor is None else None
        if executor is None:
            executor = _make_executor(jobs, self._start_method)
        self._executor = executor
        self._futures: dict[str, Future] = {}
        # Keys being compiled by *another process* (e.g. a different xdist
        # worker's pool), detected via the per-key flock. We defer on them
        # without spending one of our own pool slots on a duplicate compile.
        # sha -> (o_path, lock_path)
        self._external: dict[str, tuple[str, str]] = {}
        self.n_submitted = 0
        self._requests: dict[str, tuple[str, str]] = {}  # sha -> (qualname, o_path)
        # shas whose failure a consumer has seen: jit_cache then compiles
        # in-process, which surfaces the real error or records a Fallback
        self.noticed: set[str] = set()
        # sha -> why submit() refused the key (it then compiles in-process)
        self.refused: dict[str, str] = {}

    def mark_external(self, sha: str, o_path: str, lock_path: str) -> None:
        """Record that some other process is compiling ``sha`` right now."""
        if sha not in self._futures:
            self._external[sha] = (str(o_path), str(lock_path))

    def prewarm(self) -> None:
        """Start the sidecar now, off the critical path.

        Same idea as Inductor's ``warm_pool()``: the forkserver's torch/cutlass
        preload import otherwise starts at the first ``Process`` spawn, which
        is lazy (first submit). Starting the server returns at once and its
        import overlaps pytest collection and the leading warm tests instead
        of the first cold compile. Forking a worker here instead (a no-op
        submit) would block this call until the preload finishes (3-4 s, in
        every process that activates a pool). Under ``spawn``, or for a
        shared executor built elsewhere, a no-op submit starts the first
        worker instead.
        """
        with _neutral_main():
            if self._start_method == "forkserver":
                from multiprocessing import forkserver

                forkserver.ensure_running()
            else:
                self._executor.submit(os.getpid)

    def submit_raw(self, sha: str, mod: str, qualname: str, key_b64: str, o_path: str) -> None:
        if sha in self._futures:
            return
        with _neutral_main():
            self._futures[sha] = self._executor.submit(_pool_worker, mod, qualname, key_b64, o_path)
        self._requests[sha] = (qualname, o_path)
        self.n_submitted += 1

    def submit(self, sha: str, fn, args: tuple, kwargs: dict, o_path) -> bool:
        """Submit a live jit_cache miss. Returns False if the request can't
        be shipped to a subprocess (``<locals>`` qualname, fn defined in
        ``__main__``, arguments that do not pickle) — the caller should
        compile in-process instead.

        The arguments go by value (cloudpickle), so an epilogue or transform
        mod among them reaches the worker as itself, wherever it is defined."""
        if sha in self._futures:
            return True
        if "<locals>" in fn.__qualname__ or fn.__module__ == "__main__":
            # Not resolvable by module+qualname in a worker; compile in-process.
            self.refused[sha] = f"{fn.__module__}.{fn.__qualname__} is not importable by a worker"
            return False
        try:
            key_b64 = base64.b64encode(cloudpickle.dumps((args, kwargs))).decode("ascii")
        except Exception as e:
            self.refused[sha] = f"cannot serialize the arguments: {type(e).__name__}: {e}"[:800]
            return False
        self.submit_raw(sha, fn.__module__, fn.__qualname__, key_b64, str(o_path))
        return True

    def poll(self, sha: str) -> tuple[str, Optional[str]]:
        """Return (state, error): state in {"new", "pending", "done", "failed"}."""
        fut = self._futures.get(sha)
        if fut is None:
            ext = self._external.get(sha)
            if ext is not None:
                o_path, lock_path = ext
                if os.path.exists(o_path):
                    del self._external[sha]
                    return "done", None
                if _flock_held_exclusively(lock_path):
                    return "pending", None
                # External compiler released the lock without producing a .o
                # (crashed / failed): forget it so the next attempt submits
                # to our own pool.
                del self._external[sha]
            return "new", None
        if not fut.done():
            return "pending", None
        try:
            err = fut.result()
        except Exception as e:  # BrokenProcessPool etc.
            err = f"pool worker died: {type(e).__name__}: {e}"
        return ("done", None) if err is None else ("failed", err)

    def orphaned(self, sha: str) -> Optional[tuple[str, str]]:
        """``(compile fn, worker error)`` if this request failed and nothing
        built the kernel afterwards: no ``.o`` exists, and no consumer came
        back to compile it in-process. Else None.

        A failed request is normally followed by its consumer's retry, which
        lands in jit_cache again and compiles in-process: the real error
        surfaces there (a test that expects the rejection passes), or a
        Fallback is recorded. A consumer that waited for the kernel and then
        finished without it was served some other way, which means the
        request was for a kernel nobody needed under that key."""
        request = self._requests.get(sha)
        if request is None or sha in self.noticed:
            return None
        state, err = self.poll(sha)
        qualname, o_path = request
        return (qualname, err) if state == "failed" and not os.path.exists(o_path) else None

    def stats(self) -> dict:
        done = sum(1 for f in self._futures.values() if f.done())
        errors = []
        for sha, f in self._futures.items():
            if not f.done() or f.cancelled():
                continue
            exc = f.exception()
            err = f"{type(exc).__name__}: {exc}" if exc is not None else f.result()
            if err:
                errors.append((sha, err))
        return {
            "submitted": self.n_submitted,
            "done": done,
            "failed": len(errors),
            "errors": errors,
        }

    def wait(
        self, sha: str, timeout: float = 180.0, queue_timeout: float = 600.0
    ) -> tuple[str, Optional[str]]:
        """Bound queueing separately from time spent compiling under the key's lock.

        A ProcessPoolExecutor future can be 'running' while still queued.
        A foreign compiler can also release the lock while we are queued.
        """
        if sha in self._external:
            lock_path = self._external[sha][1]
        elif sha in self._requests:
            lock_path = os.path.splitext(self._requests[sha][1])[0] + ".lock"
        else:
            lock_path = None
        queued_at = time.monotonic()
        compiling_at = None
        while True:
            state, err = self.poll(sha)
            if state != "pending":
                return state, err
            now = time.monotonic()
            if lock_path is None or _flock_held_exclusively(lock_path):
                if compiling_at is None:
                    compiling_at = now
                if now - compiling_at >= timeout:
                    return "failed", f"pool timed out: {sha[:12]} still compiling after {timeout}s"
            else:
                if compiling_at is not None:
                    # A foreign holder released the lock while our job was
                    # queued. Its compile time isn't our queue time.
                    compiling_at = None
                    queued_at = now
                if now - queued_at >= queue_timeout:
                    return (
                        "failed",
                        f"pool timed out: {sha[:12]} not started after {queue_timeout}s",
                    )
            time.sleep(0.05)

    def shutdown(self) -> None:
        if self._own_executor:
            self._executor.shutdown(wait=False, cancel_futures=True)
        else:
            for fut in self._futures.values():
                fut.cancel()


# --- module-level active pool -----------------------------------------------

_active_pool: Optional[CompilePool] = None
_session_suppressed = False
_wait_tls = threading.local()


def _current_pool() -> Optional[CompilePool]:
    return _active_pool if _active_pool is not None else getattr(_wait_tls, "pool", None)


def should_wait_pool() -> bool:
    """True inside :class:`wait_pool` (e.g. opaque Python ``custom_op`` bodies)."""
    return getattr(_wait_tls, "depth", 0) > 0


class wait_pool:
    """Context manager: submit cold misses to the active pool and wait for their
    ``.o`` right inside ``jit_cache`` instead of raising :class:`CompilePending`.

    Used at opaque Python ``torch.library.custom_op`` boundaries so C++ dispatch
    shims such as Inductor's ``cpp_wrapper`` (``aoti_torch_call_dispatcher``)
    never see ``CompilePending(BaseException)`` and convert it into ``RuntimeError``.
    Preserves ``--async-compile-strict`` (still compiles in the pool), normal
    ``.o`` loading, and worker-failure / stall fallbacks.
    """

    def __enter__(self):
        _wait_tls.depth = getattr(_wait_tls, "depth", 0) + 1
        return self

    def __exit__(self, *exc):
        _wait_tls.depth = max(0, getattr(_wait_tls, "depth", 0) - 1)


def _pool_suppressed():
    return _session_suppressed or getattr(_wait_tls, "suppressed", False)


@contextlib.contextmanager
def suppress_pool(*, session=False):
    """Retry one sweep locally, or a whole pytest attempt including its threads.

    Only the pytest session owner should request session-wide suppression.
    """
    global _session_suppressed
    if session:
        previous = _session_suppressed
        _session_suppressed = True
        try:
            yield
        finally:
            _session_suppressed = previous
    else:
        previous = getattr(_wait_tls, "suppressed", False)
        _wait_tls.suppressed = True
        try:
            yield
        finally:
            _wait_tls.suppressed = previous


def activate(jobs: int) -> CompilePool:
    """Activate the session-wide pool (idempotent). Used by the pytest plugin;
    scoped callers should prefer :func:`pool_scope`."""
    global _active_pool
    if _active_pool is None:
        _active_pool = CompilePool(jobs)
    return _active_pool


def deactivate() -> None:
    global _active_pool
    if _active_pool is not None:
        _active_pool.shutdown()
        _active_pool = None


def get_active_pool() -> Optional[CompilePool]:
    return None if _pool_suppressed() else _current_pool()


@contextlib.contextmanager
def pool_scope():
    """Activate a compile pool for the duration of the block.

    Reuses the globally active pool when one exists (e.g. the pytest
    ``--async-compile`` session pool); otherwise activates a thread-local
    pool backed by the shared executor and deactivates it on exit — so
    ``CompilePending`` can only escape into code inside the block, never
    into unrelated user code paths.

    This is how the autotuner overlaps candidate-config compilation with
    benchmarking: the bench loop runs inside ``pool_scope()``, catches
    ``CompilePending`` per config, and retries a config once its ``.o``
    lands (see ``quack.autotuner._run_candidates``).
    """
    prev_wait = getattr(_wait_tls, "depth", 0)
    _wait_tls.depth = 0
    try:
        pool = _current_pool()
        if pool is not None:
            yield pool
            return
        pool = CompilePool(executor=get_shared_executor())
        _wait_tls.pool = pool
        try:
            yield pool
        finally:
            del _wait_tls.pool
            pool.shutdown()
    finally:
        _wait_tls.depth = prev_wait
