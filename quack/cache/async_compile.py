# Copyright (c) 2026, Tri Dao.
"""Async kernel compilation: defer-and-retry via a pool of CPU subprocesses.

A job delivers one compiled object to a path chosen by jit_cache. All callers
share the same pool protocol. Most callers wait; pytest and the autotuner
can abandon a replayable attempt and run something else until the job finishes.
Process startup and the worker entry point live in :mod:`quack.cache._worker`.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Optional
from weakref import WeakValueDictionary

import cloudpickle

from quack.cache import _worker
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
    :meth:`Replay.orphaned`). The request and the retry disagree about
    which kernel is needed, e.g. one kernel under two disk keys.
    """

    sha: str | None  # None when the specialization itself cannot be serialized
    qualname: str
    reason: str
    detail: str
    seconds: float  # wall time of the in-process compile


# An attempt includes helper threads. Drain atomically between pytest items.
_fallbacks: list[Fallback] = []
_fallback_lock = threading.Lock()


def record_fallback(
    sha: str | None, qualname: str, reason: str, detail: str, seconds: float
) -> None:
    with _fallback_lock:
        _fallbacks.append(Fallback(sha, qualname, reason, detail, seconds))


def drain_fallbacks() -> list[Fallback]:
    with _fallback_lock:
        out = _fallbacks[:]
        _fallbacks.clear()
        return out


class CompilePending(BaseException):
    """A jit_cache miss was submitted to the async compile pool.

    The caller (test) cannot proceed until the ``.o`` exists; the test runner
    should defer the test and retry it later. Keep the job, not the exception:
    retaining a traceback can keep all the caller's GPU tensors alive.

    Derives from :class:`BaseException` (like ``KeyboardInterrupt``) so that
    test-body ``except Exception`` / ``pytest.raises(Exception)`` blocks
    cannot swallow it and turn a not-yet-run test into a false pass.
    """

    def __init__(self, sha: str, qualname: str, *, job: Job | None = None):
        super().__init__(f"kernel compile pending in pool: {qualname} [{sha[:12]}]")
        self.sha = sha
        self.qualname = qualname
        self.job = job if job is not None else Job(Path(f"{sha}.o"), qualname)


_JOB_TIMEOUT = 600.0 + 180.0  # one bound for queueing, foreign compilers and execution
_STALL_TIMEOUT = _JOB_TIMEOUT  # independent: no local future has completed in this interval
_MAX_REPEAT_DEFERRALS = 20
_MAX_SPECIALIZATIONS = 256


@dataclass(eq=False)
class Job:
    path: Path
    qualname: str
    deadline: float = field(default_factory=lambda: time.monotonic() + _JOB_TIMEOUT)
    future: Future | None = None  # None while following an external compiler
    outcome: tuple[str, str | None] | None = None

    @property
    def sha(self):
        return self.path.stem

    def join(self, deadline):
        # A rejoining waiter can have less time left than a newer submission.
        # Its shorter timeout must not retire the shared job.
        if deadline is not None and deadline < self.deadline:
            return Job(self.path, self.qualname, deadline, self.future)
        return self


class CompilePool:
    """One executor and its in-flight deliveries. Scopes borrow, never cancel."""

    def __init__(self, jobs=None, executor=None):
        self._lock = threading.RLock()
        # Futures keep their job alive through the callback. Foreign writers
        # have no callback; forget them when their last waiter goes away.
        self._jobs: WeakValueDictionary[Path, Job] = WeakValueDictionary()
        self._method = None
        self._own_executor = executor is None
        self._started = False
        self._unavailable = None
        self.n_submitted = self._done = self._failed = 0
        self._outstanding = 0
        self._last_progress = None
        self._errors = []
        self._executor = executor
        if executor is None:
            try:
                self._executor, self._method = _worker.make_executor(jobs)
            except (OSError, RuntimeError, EOFError) as exc:
                self._unavailable = f"{type(exc).__name__}: {exc}"

    def prewarm(self):
        # Start the sidecar without waiting for the preload; spawn has no sidecar.
        with self._lock:
            if self._started or self._unavailable:
                return
            try:
                _worker.prewarm(self._executor, self._method)
                self._started = True
            except (OSError, RuntimeError, EOFError) as exc:
                self._unavailable = f"{type(exc).__name__}: {exc}"

    def _check_progress(self, now):
        """The executor clock belongs to real futures, not artifact waiters."""
        if self._unavailable or not self._outstanding:
            return
        if now - self._last_progress >= _STALL_TIMEOUT:
            self._unavailable = "compile pool stopped making progress"
            if self._own_executor:
                # shutdown(wait=False) alone still joins running workers at exit.
                _worker.stop_stalled(self._executor)

    def _completed(self, job):
        with self._lock:
            self._outstanding -= 1
            self._last_progress = time.monotonic()
            # Retire the delivery even if its caller abandoned the sweep. If
            # the waiter already gave up, this still counts as real progress.
            self.poll(job)

    def get_or_submit(self, path: Path, fn, args, kwargs, deadline=None) -> Job:
        with self._lock:
            if job := self._jobs.get(path):
                return job.join(deadline)
            requested = time.monotonic()
            self._check_progress(requested)
            job = Job(path, fn.__qualname__)
            if deadline is not None:
                job.deadline = deadline
                if requested >= deadline:
                    job.outcome = ("failed", f"pool timed out waiting for {job.sha[:12]}")
                    return job
            if self._unavailable:
                job.outcome = ("failed", self._unavailable)
                return job
            if _flock_held_exclusively(str(path.with_suffix(".lock"))):
                self._jobs[path] = job
                return job
            try:
                payload = cloudpickle.dumps((args, kwargs))
            except Exception as exc:
                job.outcome = ("unshippable", f"cannot serialize arguments: {exc}"[:800])
                return job
            self.prewarm()
        if self._method == "forkserver" and not self._unavailable:
            try:
                _worker.wait_for_preload(job.deadline)
            except OSError as exc:
                with self._lock:
                    self._unavailable = str(exc)
        with self._lock:
            # A concurrent caller may have submitted while we waited.
            if existing := self._jobs.get(path):
                return existing.join(deadline)
            if self._unavailable:
                job.outcome = ("failed", self._unavailable)
                return job
            try:
                job.future = _worker.submit(self._executor, path, fn, payload)
            except (RuntimeError, OSError, EOFError) as exc:
                # A dead executor also refuses the *next* key. Don't reserve a
                # nonexistent job or borrow the broken executor in another sweep.
                self._unavailable = f"{type(exc).__name__}: {exc}"
                job.outcome = ("failed", self._unavailable)
                return job
            if not self._outstanding:
                self._last_progress = requested  # include startup and submit latency
            self._outstanding += 1
            self.n_submitted += 1
            self._jobs[path] = job
            job.future.add_done_callback(lambda _: self._completed(job))
            return job

    def _finished_without_file(self, future, path):
        # Don't re-raise a worker's SystemExit on the executor manager thread.
        if future.cancelled():
            return "failed", "compile cancelled"
        exc = future.exception()
        if exc is not None:
            error = f"pool worker died: {type(exc).__name__}: {exc}"
            if isinstance(exc, BrokenProcessPool):
                self._unavailable = error
            return "failed", error
        failure = future.result()
        if failure is None:
            return "missing_object", f"missing {path}"
        if failure.incompatible:
            self._unavailable = f"{failure.message} (submitter: {__file__})"
            return "failed", self._unavailable
        return "failed", failure.message

    def poll(self, job: Job) -> tuple[str, str | None]:
        """Readiness first: a slow neighbor may have delayed this poll."""
        with self._lock:
            if job.outcome is not None:
                return job.outcome
            path, future = job.path, job.future
            if os.path.isfile(path):
                outcome = ("retry", None)
            elif future is not None and future.done():
                outcome = self._finished_without_file(future, path)
            else:
                now = time.monotonic()
                if future is not None:
                    self._check_progress(now)
                if future is not None and self._unavailable:
                    outcome = ("failed", self._unavailable)
                elif now >= job.deadline:
                    outcome = ("failed", f"pool timed out waiting for {job.sha[:12]}")
                elif future is None and not _flock_held_exclusively(str(path.with_suffix(".lock"))):
                    outcome = ("retry", None)  # foreign release; keep the original deadline
                else:
                    return "pending", None

            job.outcome = outcome
            job.future = None
            tracked = self._jobs.get(path) is job
            if tracked:
                del self._jobs[path]
            if tracked and future is not None:
                self._done += 1
                if outcome[1]:
                    self._failed += 1
                    if len(self._errors) < 5:  # pytest prints the first five examples
                        self._errors.append((job.sha, outcome[1]))
            return outcome

    def stats(self):
        with self._lock:
            return dict(
                submitted=self.n_submitted,
                done=self._done,
                failed=self._failed,
                errors=self._errors.copy(),
            )

    def shutdown(self):
        with self._lock:
            self._check_progress(time.monotonic())
            self._unavailable = "executor shut down"
            if self._own_executor and self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)


_shared_pool = None
_shared_lock = threading.Lock()


def _get_shared_pool():
    global _shared_pool
    with _shared_lock:
        if _shared_pool is None:
            import atexit

            _shared_pool = CompilePool(int(os.environ.get("QUACK_COMPILE_WORKERS", "8")))
            atexit.register(_shared_pool.shutdown)
        return _shared_pool


class Replay:
    """One replayable work item. Retain handles, not exceptions or payloads."""

    def __init__(self):
        self.pending = None
        self.results = {}
        self.claimed = set()
        self.seen = set()
        self.stalls = 0

    def defer(self, job):
        self.pending = job
        # A fresh pytest tmp_path on each attempt changes the delivery path,
        # but discovering the same specialization again isn't progress.
        self.stalls = self.stalls + 1 if job.sha in self.seen else 0
        self.seen.add(job.sha)

    @property
    def exhausted(self):
        return self.stalls >= _MAX_REPEAT_DEFERRALS or len(self.seen) >= _MAX_SPECIALIZATIONS

    def ready(self, pool):
        job = self.pending
        if job is None:
            return True
        state, detail = pool.poll(job)
        if state == "pending":
            return False
        self.pending = None
        self.results[job.path] = (job, state, detail)
        return True

    def take(self, path):
        previous = self.results.get(path)
        if previous is not None:
            if previous[1] == "retry":
                del self.results[path]
            else:
                # A later deferral restarts the item from the top. Do not send
                # a previously rejected specialization back to the same worker.
                self.claimed.add(path)
        return previous

    def orphaned(self):
        for job, state, detail in self.results.values():
            if state == "retry" or job.path in self.claimed:
                continue
            if not job.path.is_file():
                yield Fallback(job.sha, job.qualname, "never_built", detail, 0.0)

    @contextlib.contextmanager
    def attempt(self, *, session=False):
        previous = _wait_tls.replay
        _wait_tls.replay = self
        try:
            with suppress_pool(session=session) if self.exhausted else contextlib.nullcontext():
                yield
        finally:
            _wait_tls.replay = previous


def offload(path, fn, args, kwargs):
    """Return a local fallback reason, or None to load the object. Only replayable
    scopes can unwind. A blocking caller drives exactly the same jobs."""
    pool = _current_pool()
    if pool is None:
        return None
    if _pool_suppressed():
        return "suppressed", ""

    replay = _wait_tls.replay
    previous = replay.take(path) if replay is not None else None
    deadline = None
    while True:
        if previous is not None:
            job, state, error = previous
            previous = None
        else:
            job = pool.get_or_submit(path, fn, args, kwargs, deadline)
            if job.outcome is None and not should_wait_pool():
                raise CompilePending(job.sha, job.qualname, job=job)
            state, error = pool.poll(job)
            while state == "pending":
                time.sleep(0.05)
                state, error = pool.poll(job)
        if state != "retry":
            return ("worker_failed" if state == "failed" else state, error)
        if os.path.isfile(path):
            return None
        # A foreign compiler let go without publishing. Rejoin or submit
        # without granting a fresh timeout.
        deadline = job.deadline


# --- module-level active pool -----------------------------------------------


class _Scope(threading.local):
    pool: CompilePool | None = None
    replay: Replay | None = None
    depth = 0
    suppressed = False


_active_pool: Optional[CompilePool] = None
_session_suppressed = False
_wait_tls = _Scope()


def _current_pool() -> Optional[CompilePool]:
    return _active_pool if _active_pool is not None else _wait_tls.pool


def should_wait_pool() -> bool:
    """Only a replayable scope outside an opaque op may unwind."""
    return _wait_tls.depth > 0 or _wait_tls.replay is None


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
        _wait_tls.depth += 1
        return self

    def __exit__(self, *exc):
        _wait_tls.depth -= 1


def _pool_suppressed():
    return _session_suppressed or _wait_tls.suppressed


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
        previous = _wait_tls.suppressed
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
    previous, prev_wait = _wait_tls.pool, _wait_tls.depth
    pool = _current_pool() or _get_shared_pool()
    _wait_tls.pool = pool
    _wait_tls.depth = 0
    try:
        # Preserve failures already observed by the enclosing retry loop.
        # A caller that owns a new work item enters its own Replay.attempt().
        with (_wait_tls.replay or Replay()).attempt():
            yield pool
    finally:
        _wait_tls.pool = previous
        _wait_tls.depth = prev_wait
