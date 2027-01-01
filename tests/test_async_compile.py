# Copyright (c) 2026, Tri Dao.
"""Regression tests for the async compile pool (``--async-compile``).

Each test encodes a specific failure mode discovered while building the
feature — see quack/cache/async_compile.py and the defer-and-retry loop in
quack/testing/pytest_plugin.py.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from collections import Counter
from pathlib import Path

import pytest

from quack.cache import jit_cache
from quack.cache.async_compile import CompilePending, CompilePool, _flock_held_exclusively

# Most tests here run nested pytest sessions, seconds each.
pytestmark = pytest.mark.long_running


def _run(cmd, **kwargs):
    """``subprocess.run(cmd, capture_output=True, text=True, **kwargs)``, with
    the output going through files. Through pipes, ``run`` waits until every
    process holding them exits, and a nested session's compile-pool sidecar
    inherits them: it outlives the session by ~2.5 s, finishing its torch and
    cutlass import before it sees its parent gone (~50 s of this file's ~205 s
    on a warm CI leg). Left alone, it exits on its own.

    The files are read with ``pread``: seeking them would also move the offset
    the sidecar, still alive, writes at."""

    def snapshot(f):
        if sys.platform == "win32":
            # Preserve delete sharing while the child still holds the temporary file open.
            fd = os.open(f.name, os.O_RDONLY | os.O_BINARY | os.O_TEMPORARY)
            with os.fdopen(fd, "rb") as reader:
                return reader.read(os.fstat(f.fileno()).st_size).decode(errors="replace")
        return os.pread(f.fileno(), os.fstat(f.fileno()).st_size, 0).decode(errors="replace")

    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            result = subprocess.run(cmd, stdout=out, stderr=err, **kwargs)
        except subprocess.TimeoutExpired as e:
            e.output, e.stderr = snapshot(out), snapshot(err)
            raise
        result.stdout, result.stderr = snapshot(out), snapshot(err)
    return result


def _inner_pytest(cwd, *args, timeout=300):
    """Run a pytest session with the async-compile pool in ``cwd``.
    Returns (exit status, output)."""
    env = dict(os.environ)
    env.pop("PYTEST_XDIST_WORKER", None)  # the inner session is not an xdist worker
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--async-compile=2"]
    result = _run(cmd + list(args), cwd=cwd, env=env, timeout=timeout)
    return result.returncode, result.stdout + result.stderr


def test_run_returns_when_its_process_does(tmp_path):
    """_run must not wait for processes that inherited the output of the one
    it ran, as a nested session's compile-pool sidecar does. Here that process
    holds it for 60 s, past _run's timeout: through pipes, TimeoutExpired."""
    import signal

    pid_file = tmp_path / "holder.pid"
    code = textwrap.dedent(
        f"""
        import subprocess, sys
        holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        open({str(pid_file)!r}, "w").write(str(holder.pid))
        print("exiting")
        """
    )
    try:
        result = _run([sys.executable, "-c", code], timeout=20)
        assert result.returncode == 0 and "exiting" in result.stdout, result.stderr
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            # SYNCHRONIZE permits checking liveness without requesting write access.
            handle = kernel32.OpenProcess(0x00100000, False, int(pid_file.read_text()))
            assert handle
            try:
                assert kernel32.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT: alive
            finally:
                kernel32.CloseHandle(handle)
        else:
            os.kill(int(pid_file.read_text()), 0)  # still running, still holding the output
    finally:
        if pid_file.exists():
            try:
                os.kill(
                    int(pid_file.read_text()),
                    signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL,
                )
            except OSError:
                pass


# ---------------------------------------------------------------------------
# CompilePending semantics
# ---------------------------------------------------------------------------


def test_compile_pending_is_base_exception():
    """CompilePending must NOT be catchable by ``except Exception``.

    Regression: test bodies with broad ``try/except Exception`` (or
    ``pytest.raises(Exception)``) around a kernel call would otherwise
    swallow the deferral signal and turn a never-executed test into a false
    pass.
    """
    assert issubclass(CompilePending, BaseException)
    assert not issubclass(CompilePending, Exception)

    with pytest.raises(BaseException):
        try:
            raise CompilePending("0" * 64, "some._compile_fn")
        except Exception:  # must NOT catch it
            pytest.fail("except Exception swallowed CompilePending")

    exc = CompilePending("ab" * 32, "quack.foo._compile_bar")
    assert exc.sha == "ab" * 32
    assert "quack.foo._compile_bar" in str(exc)


# ---------------------------------------------------------------------------
# Pool bookkeeping: poll states, external-compile detection
# ---------------------------------------------------------------------------


def test_flock_probe_detects_exclusive_holder(tmp_path):
    """The external-compile probe: exclusive flock held => True, free => False.

    This is what lets one xdist worker defer on a key that another worker's
    pool is already compiling, instead of burning a pool slot on a duplicate
    compile that would just block on the same flock.
    """
    from quack.cache.disk import FileLock

    lock_path = tmp_path / "key.lock"
    assert not _flock_held_exclusively(str(lock_path))  # nonexistent -> free

    with FileLock(lock_path, exclusive=True):
        assert _flock_held_exclusively(str(lock_path))
    with FileLock(lock_path, exclusive=False):
        assert not _flock_held_exclusively(str(lock_path))
    assert not _flock_held_exclusively(str(lock_path))


def test_pool_poll_external_lifecycle(tmp_path):
    """poll() on an externally-compiled key: pending while locked, done once
    the .o appears, back to new if the external compiler died lockless.

    Regression: without the died-without-.o transition, a crashed foreign
    compiler would leave every waiter deferring forever (until the wedge
    deadline force-synced them one by one).
    """
    from quack.cache.disk import FileLock

    pool = CompilePool(executor=object())
    path = tmp_path / "key.o"
    lock = path.with_suffix(".lock")
    with FileLock(lock, exclusive=True):
        job = pool.get_or_submit(path, _alias_probe_compile, (), {})
        assert pool.poll(job) == ("pending", None)
        path.write_bytes(b"fake object file")
        assert pool.poll(job) == ("retry", None)
        assert path not in pool._jobs

    path.unlink()
    with FileLock(lock, exclusive=True):
        job = pool.get_or_submit(path, _alias_probe_compile, (), {})
        assert pool.poll(job) == ("pending", None)
    assert pool.poll(job) == ("retry", None)
    assert path not in pool._jobs and not path.exists()


# ---------------------------------------------------------------------------
# End-to-end: defer-and-retry through a real pytest session
# ---------------------------------------------------------------------------


def test_deferral_releases_test_locals_without_gc(tmp_path):
    """Discarding CompilePending must not leave test tensors in traceback cycles."""
    (tmp_path / "conftest.py").write_text('pytest_plugins = ["quack.testing.pytest_plugin"]\n')
    (tmp_path / "test_deferred_locals.py").write_text(
        textwrap.dedent(
            """
            import gc
            import weakref

            import torch
            from quack.cache.async_compile import CompilePending

            deferred_tensor = None

            def test_deferred_locals():
                global deferred_tensor
                if deferred_tensor is None:
                    gc.disable()  # Do not let cyclic GC hide retained traceback frames.
                    tensor = torch.empty(1)
                    deferred_tensor = weakref.ref(tensor)
                    raise CompilePending("a" * 64, "fake.compile")
                try:
                    assert deferred_tensor() is None, "deferred attempt still owns its tensor"
                finally:
                    gc.enable()
            """
        )
    )

    env = dict(os.environ)
    env.pop("PYTEST_XDIST_WORKER", None)
    result = _run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--async-compile=2"],
        cwd=tmp_path,
        env=env,
        timeout=300,
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "1 passed" in out, out
    assert "1 test deferrals" in out, out


class _FakeKernel:
    def export_to_c(self, object_file_path, function_name):
        Path(object_file_path).write_bytes(b"fake object file")


@jit_cache
def _alias_probe_compile(mode):
    return _FakeKernel()


def test_pool_worker_exports_keys_equal_in_memory_but_not_on_disk(tmp_path, monkeypatch):
    """Two requests whose arguments compare equal but pickle differently (an
    IntEnum and its int) are one in-memory jit-cache entry and two disk keys.
    A worker that had compiled the first answered the second from memory and
    exported nothing: the pool reported "compile succeeded but .o was not
    exported" (seen on a B300 CI-style run, for a kernel requested with
    ``RoundingMode.RN`` eagerly and ``0`` under torch.compile)."""
    import pickle

    import quack.cache as cache_state
    from quack.cache import _worker, async_compile
    from quack.cache.jit import _compute_source_fingerprint, _key_to_hash
    from quack.rounding import RoundingMode

    monkeypatch.setattr(cache_state, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache_state, "CACHE_ENABLED", True)
    monkeypatch.setattr(async_compile, "_active_pool", None)  # run the worker body right here
    fn = _alias_probe_compile
    assert (RoundingMode.RN,) == (0,) and hash((RoundingMode.RN,)) == hash((0,))
    for mode in (RoundingMode.RN, 0):
        sha = _key_to_hash((fn.__module__, fn.__qualname__, (mode,), ()))
        o_path = tmp_path / _compute_source_fingerprint() / f"{sha}.o"
        err = _worker.compile_artifact(
            o_path,
            fn.__module__,
            fn.__qualname__,
            pickle.dumps(((mode,), {})),
            (),
            Path(__file__).resolve(),
        )
        assert err is None, f"mode {mode!r}: {err}"
        assert o_path.exists()
    assert len(list((tmp_path / _compute_source_fingerprint()).glob("*.o"))) == 2


@jit_cache
def _held_probe_compile(release_path):
    """Occupy the only worker under the JIT lock until the test releases it."""
    deadline = time.monotonic() + 60
    while not os.path.exists(release_path) and time.monotonic() < deadline:
        time.sleep(0.01)
    return _FakeKernel()


def test_pool_wait_for_queued_job(tmp_path, monkeypatch):
    """A job queued behind a real worker owns its own end-to-end deadline.
    Future.running() does not mean the worker has started compiling it."""
    import quack.cache as cache
    from quack.cache.jit import _compute_source_fingerprint, _key_to_hash

    monkeypatch.setattr(cache, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    root = tmp_path / _compute_source_fingerprint()
    root.mkdir()
    pool = CompilePool(1)

    def submit(fn, arg):
        sha = _key_to_hash((fn.__module__, fn.__qualname__, (arg,), ()))
        return pool.get_or_submit(root / f"{sha}.o", fn, (arg,), {})

    release = tmp_path / "release"
    try:
        blocker = submit(_held_probe_compile, str(release))
        queued = submit(_alias_probe_compile, "queued")
        deadline = time.monotonic() + 120  # includes worker startup
        while not _flock_held_exclusively(str(blocker.path.with_suffix(".lock"))):
            assert pool.poll(blocker) == ("pending", None)
            assert time.monotonic() < deadline, "worker never took the lock"
            time.sleep(0.01)

        assert pool.poll(queued) == ("pending", None)
        assert not _flock_held_exclusively(str(queued.path.with_suffix(".lock")))
        future = queued.future
        release.touch()
        assert future.result(timeout=30) is None
        assert pool.poll(queued) == ("retry", None)
        assert queued.path.read_bytes() == b"fake object file"
    finally:
        release.touch()
        pool.shutdown()


@jit_cache
def _worker_failed_probe_compile(ok):
    if not ok:
        raise ValueError("config rejected")
    return _FakeKernel()


class _FailedPool:
    def get_or_submit(self, path, fn, args, kwargs, deadline):
        from quack.cache.async_compile import Job

        return Job(
            path,
            fn.__qualname__,
            outcome=("failed", "ValueError: rejected by the worker [worker: ...]"),
        )

    def poll(self, job):
        return job.outcome


@pytest.mark.parametrize("ok", [True, False], ids=["pool_missed", "rejected"])
def test_worker_failure_warns_only_if_in_process_compile_succeeds(tmp_path, monkeypatch, ok):
    """A key whose pool worker failed is recompiled in-process.

    pool_missed: the in-process compile succeeds, so the pool missed a kernel:
    warn and record a fallback. rejected: it fails too (a config the caller
    expects to be rejected, or an autotune candidate that doesn't fit), so the
    exception is the report, with the worker's error as a note. A warning there
    was noise: every H100 QUACK_ARCH=120 CI run warned twice for
    test_gemm_sm120_fp8.py::test_fp8_cluster_rejected, which passed."""
    import warnings

    import quack.cache as cache_state
    from quack.cache import async_compile

    monkeypatch.setattr(cache_state, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache_state, "CACHE_ENABLED", True)
    monkeypatch.setattr(async_compile, "_active_pool", _FailedPool())
    monkeypatch.setattr(async_compile, "_fallbacks", [])
    _worker_failed_probe_compile.cache_clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if ok:
            _worker_failed_probe_compile(True)
        else:
            with pytest.raises(ValueError) as excinfo:
                _worker_failed_probe_compile(False)
    failed = [w for w in caught if "async compile failed" in str(w.message)]
    if ok:
        assert len(failed) == 1 and failed[0].filename == __file__, failed
        assert [f.reason for f in async_compile._fallbacks] == ["worker_failed"]
    else:
        assert not failed, [str(w.message) for w in failed]
        assert not async_compile._fallbacks
        # The local exception, not the note (pytest.raises(match=) searches both).
        assert str(excinfo.value) == "config rejected"
        assert any("rejected by the worker" in note for note in excinfo.value.__notes__)


_RETRY_WARNS_CONFTEST_SRC = textwrap.dedent(
    """
    pytest_plugins = ["quack.testing.pytest_plugin"]


    def pytest_configure(config):
        # test_deferred_warns's kernel is still pending at the first poll and
        # ready at the next: it is retried in the session loop's call for
        # test_b2, after test_b1 ran.
        from quack.cache import async_compile as ac

        poll, polls = ac.CompilePool.poll, []

        def fake_poll(self, job):
            if job.sha != "a" * 64:
                return poll(self, job)
            polls.append(job)
            return ("pending" if len(polls) == 1 else "retry"), None

        ac.CompilePool.poll = fake_poll
    """
)

_RETRY_WARNS_TEST_A_SRC = textwrap.dedent(
    """
    import warnings

    from quack.cache.async_compile import CompilePending

    attempts = []

    def test_deferred_warns():
        attempts.append(1)
        if len(attempts) == 1:
            raise CompilePending("a" * 64, "fake.compile")
        warnings.warn("emitted by the retry", UserWarning)
    """
)

_RETRY_WARNS_TEST_B_SRC = textwrap.dedent(
    """
    import warnings

    import pytest

    @pytest.fixture(scope="module")
    def modfix():
        yield
        warnings.warn("module teardown", UserWarning)

    {B1_MARK}
    def test_b1(modfix):
        pass

    # Its filters must not reach a retry run in xdist's call for it.
    @pytest.mark.filterwarnings("error:emitted by the retry")
    def test_b2():
        pass
    """
)


def _warnings_by_test(out: str) -> dict:
    """nodeid -> its warning lines, from pytest's warnings summary (which
    lists several nodeids above one warning when they share it)."""
    by_test, heads, in_block = {}, [], False
    for line in out.partition("warnings summary")[2].splitlines()[1:]:
        if line.startswith(("-- Docs", "=")):
            break
        if line.strip() and not line[0].isspace():
            if in_block:
                heads, in_block = [], False
            heads.append(line.strip())
        elif line.strip():
            in_block = True
            for head in heads:
                by_test[head] = by_test.get(head, "") + line + "\n"
    return by_test


@pytest.mark.parametrize("teardown_error", [False, True], ids=["warns", "raises"])
@pytest.mark.parametrize("xdist", [False, True], ids=["single", "xdist"])
def test_deferred_retry_warnings_name_their_own_test(tmp_path, xdist, teardown_error):
    """Every attempt reports its warnings under its own nodeid, filtered by
    its own marks.

    pytest captures warnings around the pytest_runtest_protocol hook call.
    xdist: a worker retried deferred tests inside the hook call for the next
    test, so their warnings were filed under that unrelated test (CI blamed
    test_epi_autotune.py::test_tuned_mod_gemm_cache_hit for compile warnings
    from test_gemm_sm120_fp8.py), and its filterwarnings marks applied to
    them (here: error, failing the retry). So did the forced teardown, before
    the retry, of the fixture test_b1 left: plain pytest runs finalizers in a
    teardown of the last test run, so its warning belongs to test_b1, and
    an error there (raises: test_b1 makes the warning one) is a teardown
    error of test_b1, not an INTERNALERROR. single: the loop bypassed the
    hook, so nothing captured a passing test's warnings."""
    b1_mark = '@pytest.mark.filterwarnings("error:module teardown")' if teardown_error else ""
    (tmp_path / "conftest.py").write_text(_RETRY_WARNS_CONFTEST_SRC)
    (tmp_path / "test_a.py").write_text(_RETRY_WARNS_TEST_A_SRC)
    (tmp_path / "test_b.py").write_text(_RETRY_WARNS_TEST_B_SRC.format(B1_MARK=b1_mark))
    returncode, out = _inner_pytest(tmp_path, *(["-n", "1"] if xdist else []))
    assert "INTERNALERROR" not in out, out
    by_test = _warnings_by_test(out)
    assert "emitted by the retry" in by_test.pop("test_a.py::test_deferred_warns"), out
    if teardown_error:
        assert returncode == 1 and "3 passed" in out and "1 error" in out, out
        assert "ERROR test_b.py::test_b1 - UserWarning: module teardown" in out, out
        assert not by_test, out
    else:
        assert returncode == 0 and "3 passed" in out, out
        assert set(by_test) == {"test_b.py::test_b1"}, out
        assert "module teardown" in by_test["test_b.py::test_b1"], out


_RECORDING_WRAPPER_CONFTEST_SRC = textwrap.dedent(
    """
    from pathlib import Path

    import pytest

    pytest_plugins = ["quack.testing.pytest_plugin"]


    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(item):
        # A valid wrapper: the hook's result is unused, so it needn't pass it on.
        with open(Path(__file__).parent / "calls.txt", "a") as f:
            f.write(item.name + "\\n")
        yield
    """
)

_RECORDING_WRAPPER_TEST_SRC = textwrap.dedent(
    """
    from quack.cache.async_compile import CompilePending

    attempts = []

    def test_deferred_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise CompilePending("a" * 64, "fake.compile")

    def test_warm():
        pass
    """
)


@pytest.mark.parametrize("xdist", [False, True], ids=["single", "xdist"])
def test_protocol_wrappers_see_each_attempt_once(tmp_path, xdist):
    """Other plugins' pytest_runtest_protocol wrappers see one hook call per
    attempt, and may drop the hook's result. The runner returned an attempt's
    reports through the hook (this wrapper made that an INTERNALERROR), and
    ran a test in a hook call nested in the loop's own call for it (wrappers
    saw a second, empty call)."""
    (tmp_path / "conftest.py").write_text(_RECORDING_WRAPPER_CONFTEST_SRC)
    (tmp_path / "test_calls.py").write_text(_RECORDING_WRAPPER_TEST_SRC)
    returncode, out = _inner_pytest(tmp_path, *(["-n", "1"] if xdist else []))
    assert returncode == 0 and "2 passed" in out, out
    calls = Counter((tmp_path / "calls.txt").read_text().split())
    assert calls == {"test_deferred_once": 2, "test_warm": 1}, calls


_DUPLICATE_TEST_SRC = textwrap.dedent(
    """
    from quack.cache.async_compile import CompilePending, get_active_pool

    SHA = "a" * 64
    calls = []

    def test_twice():
        # The first instance waits for a kernel and then passes without it;
        # the second, same nodeid, passes while that kernel is still pending.
        calls.append(1)
        if len(calls) == 1:
            raise CompilePending(SHA, "fake._compile_kernel")
    """
)

_DUPLICATE_CONFTEST_SRC = textwrap.dedent(
    """
    pytest_plugins = ["quack.testing.pytest_plugin"]
    failed = []


    def pytest_configure(config):
        from quack.cache import async_compile as ac

        poll = ac.CompilePool.poll

        def fake_poll(self, job):
            if job.sha != "a" * 64:
                return poll(self, job)
            return ("failed", "worker died") if failed else ("pending", None)

        ac.CompilePool.poll = fake_poll


    def pytest_runtest_logfinish(nodeid, location):
        failed.append(nodeid)  # the kernel's worker fails once the second instance passed
    """
)


def test_duplicate_nodeids_keep_their_own_awaited_kernels(tmp_path):
    """Per-test state is the item's, not its nodeid's: with --keep-duplicates
    two items share one. Keyed by nodeid, the second instance's pass dropped
    the kernel the first was waiting for, and a never_built miss went
    unreported under --async-compile-strict."""
    (tmp_path / "conftest.py").write_text(_DUPLICATE_CONFTEST_SRC)
    (tmp_path / "test_dup.py").write_text(_DUPLICATE_TEST_SRC)
    returncode, out = _inner_pytest(
        tmp_path, "--keep-duplicates", "--async-compile-strict", "test_dup.py", "test_dup.py"
    )
    assert "2 passed" in out, out
    assert returncode == 1 and "never_built: worker died" in out, out


_NEVER_BUILT_TEST_SRC = textwrap.dedent(
    """
    from quack.cache.async_compile import CompilePending, get_active_pool

    SHA = "{SHA}"
    attempts = []

    def test_served_another_way():
        # First attempt: needs a kernel, the pool takes the request. The
        # retry passes without asking jit_cache for that kernel again.
        attempts.append(1)
        if len(attempts) == 1:
            raise CompilePending(SHA, "fake._compile_kernel")
        if "{RETRY}" == "noticed":  # what jit_cache does when a retry lands on a failed request
            from quack.cache import async_compile as ac
            from pathlib import Path
            ac.offload(Path(SHA + ".o"), test_served_another_way, (), {{}})
        if "{RETRY}" == "skips":
            import pytest

            pytest.skip("not here")
    """
)

_NEVER_BUILT_CONFTEST_SRC = textwrap.dedent(
    """
    pytest_plugins = ["quack.testing.pytest_plugin"]


    def pytest_configure(config):
        # Each module's request (sha "aaa...", "bbb...", "ccc...") fails in its
        # worker and leaves no .o.
        from quack.cache import async_compile as ac

        poll = ac.CompilePool.poll
        failed = ("missing_object", "compile succeeded but .o was not exported")
        shas = {{c * 64 for c in "abc"}}
        ac.CompilePool.poll = lambda self, s: failed if s.sha in shas else poll(self, s)
    """
)


# module name -> (how the retry behaves, the sha its failed request is for)
_NEVER_BUILT_VARIANTS = {
    "silent": ("passes", "a"),
    "seen": ("noticed", "b"),
    "skipped": ("skips", "c"),
}


@pytest.mark.parametrize(
    "variants,xdist",
    [
        (("silent", "seen", "skipped"), False),
        (("silent", "seen", "skipped"), True),
        (("seen", "skipped"), False),
    ],
    ids=["single", "xdist", "clean"],
)
def test_failed_request_nobody_retried_is_reported(tmp_path, variants, xdist):
    """A pool request that fails, for a kernel the waiting test then passes
    without, must not go unseen: the request and the retry disagree about
    which kernel is needed. This is how one kernel under two disk keys looked
    (``rounding_mode`` as an enum eagerly and an int under torch.compile): a
    worker answered the second key from memory and exported nothing, and the
    test's retry was served from the in-memory cache under the first key. Only
    a per-worker "failed" counter showed it.

    Each module has its own failed request. silent: reported as
    ``never_built`` and fails ``--async-compile-strict``. seen: a retry that
    does come back to jit_cache handles the failure itself (compiles
    in-process, or surfaces the expected error), so nothing is reported for
    it. skipped: a retry that does not pass says nothing about the kernel
    either. One session (single process, or one xdist worker) runs all three;
    since silent fails strict there, a clean session of seen and skipped
    alone must exit 0, or a strict failure they caused without reporting it
    would hide behind silent's. (Three sessions instead of one per variant
    and mode: each nested session costs ~5 s of interpreter startup.)"""
    (tmp_path / "conftest.py").write_text(_NEVER_BUILT_CONFTEST_SRC.format())
    for name in variants:
        retry, sha = _NEVER_BUILT_VARIANTS[name]
        src = _NEVER_BUILT_TEST_SRC.format(RETRY=retry, SHA=sha * 64)
        (tmp_path / f"test_never_built_{name}.py").write_text(src)
    env = dict(os.environ)
    env.pop("PYTEST_XDIST_WORKER", None)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--async-compile=2"]
    result = _run(
        cmd + ["--async-compile-strict"] + (["-n", "1"] if xdist else []),
        cwd=tmp_path,
        env=env,
        timeout=300,
    )
    out = result.stdout + result.stderr
    if "silent" in variants:
        assert "2 passed, 1 skipped" in out, out
        assert result.returncode == 1, out
        # Exactly one kernel, in exactly one test: silent's.
        assert "1 kernels not compiled by the pool" in out and "in 1 tests" in out, out
        assert "never_built: compile succeeded but .o was not exported" in out, out
        assert "test_never_built_silent.py::test_served_another_way" in out, out
    else:
        assert "1 passed, 1 skipped" in out, out
        assert result.returncode == 0 and "not compiled by the pool" not in out, out
    assert "test_never_built_seen.py::" not in out, out
    assert "test_never_built_skipped.py::" not in out, out


_PREWARM_PRELOAD_SRC = textwrap.dedent(
    """
    import os, time
    from pathlib import Path

    d = Path(os.environ["PREWARM_PROBE_DIR"])
    (d / "started").touch()
    deadline = time.monotonic() + 30
    while not (d / "release").exists():
        if time.monotonic() > deadline:  # nobody released it: prewarm() waited for us
            (d / "gave_up").touch()
            break
        time.sleep(0.01)
    (d / "done").touch()
    """
)

_PREWARM_PROBE_SRC = textwrap.dedent(
    """
    import os, time
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import forkserver, get_context
    from pathlib import Path

    from quack.cache import async_compile as ac

    d = Path(os.environ["PREWARM_PROBE_DIR"])
    pool = ac.CompilePool(2)
    forkserver.set_forkserver_preload(["slow_preload"])
    pool.prewarm()
    # Back before anyone released the preload: prewarm() did not wait for it.
    assert not (d / "gave_up").exists(), "prewarm() blocked until the preload gave up"
    deadline = time.monotonic() + 60
    while not (d / "started").exists():  # and, with nothing submitted, it started it
        assert time.monotonic() < deadline, "prewarm() did not start the sidecar"
        time.sleep(0.01)
    # A submit before the preload completes must respect its budget. The
    # synthetic preload cannot finish until this caller releases it below.
    job = pool.get_or_submit(d / "cold.o", os.getpid, (), {}, time.monotonic() + 0.2)
    state, detail = pool.poll(job)
    assert state == "failed" and "preload" in detail, (state, detail)
    assert not pool.n_submitted and not (d / "gave_up").exists()
    (d / "release").touch()
    with ProcessPoolExecutor(1, mp_context=get_context("forkserver")) as ex:
        assert ex.submit(os.getpid).result(timeout=60) != os.getpid()
    assert (d / "done").exists() and not (d / "gave_up").exists()
    print("ok")
    """
)


def test_prewarm_starts_the_sidecar_without_waiting_for_its_preload(tmp_path):
    """prewarm() must start the forkserver sidecar and return, so its
    torch/cutlass import overlaps collection. It used to submit a no-op,
    which forks a worker, and a fork waits for the preload: prewarm blocked
    3-4 s in every process that activates a pool (each xdist worker, each
    nested session in this file). The fake preload signals that it started,
    then waits to be released: prewarm() must return before the release, the
    preload must start without any submit, and a worker forked afterwards
    must come from it. Ordering only, no timing thresholds; the preload gives
    up after 30 s, so a prewarm() that waits for it fails instead of hanging."""
    from multiprocessing import get_all_start_methods

    if "forkserver" not in get_all_start_methods():
        pytest.skip("This regression specifically exercises the forkserver preload")
    (tmp_path / "slow_preload.py").write_text(_PREWARM_PRELOAD_SRC)
    env = dict(os.environ, PREWARM_PROBE_DIR=str(tmp_path))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    env.pop("QUACK_ASYNC_COMPILE_START", None)
    result = _run(
        [sys.executable, "-c", _PREWARM_PROBE_SRC],
        env=env,
        timeout=120,
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0 and "ok" in result.stdout, out


def test_strict_refuses_a_disabled_cache(tmp_path):
    """The pool hands kernels over as .o files in the disk cache. With the
    cache off every kernel compiles in-process and none of it is recorded,
    so a strict run would pass having checked nothing."""
    (tmp_path / "conftest.py").write_text('pytest_plugins = ["quack.testing.pytest_plugin"]\n')
    (tmp_path / "test_nothing.py").write_text("def test_nothing():\n    pass\n")
    env = dict(os.environ, QUACK_CACHE_ENABLED="0")
    env.pop("PYTEST_XDIST_WORKER", None)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--async-compile=2"]
    strict = _run(
        cmd + ["--async-compile-strict"],
        cwd=tmp_path,
        env=env,
        timeout=300,
    )
    assert strict.returncode == 4 and "needs the kernel cache" in strict.stderr, (
        strict.stdout + strict.stderr
    )
    plain = _run(cmd, cwd=tmp_path, env=env, timeout=300)
    assert plain.returncode == 0, plain.stdout + plain.stderr


@pytest.mark.parametrize("progressing", [True, False], ids=["busy", "stalled"])
def test_through_pool_waits_while_the_pool_progresses(through_pool, monkeypatch, progressing):
    """through_pool's kernels queue behind every compile submitted before
    them. On a cold full-suite run that wait outlasted its fixed 180 s budget
    (test_epi_mod_async_compile: "compile never completed"). busy: a pool that
    keeps finishing compiles is waited for however long it takes. stalled: one
    that finishes nothing for ``timeout`` seconds still fails the call."""
    import contextlib
    import time

    from quack.cache import async_compile

    class _Pool:
        n_submitted = done = 0

        def poll(self, job):
            if progressing:
                assert job.deadline > time.monotonic()
            return ("retry" if progressing and time.monotonic() - t0 >= 1.0 else "pending"), None

        def stats(self):  # busy: a compile finishes between any two polls
            self.done += progressing
            return {"done": self.done}

    monkeypatch.setattr(async_compile, "pool_scope", lambda: contextlib.nullcontext(_Pool()))
    monkeypatch.setattr(async_compile, "_JOB_TIMEOUT", 0.1)
    t0 = time.monotonic()

    def call():  # busy: its kernel lands after 1 s, past the 0.4 s timeout
        if not progressing or time.monotonic() - t0 < 1.0:
            raise CompilePending("a" * 64, "fake.compile")
        return "ok"

    if progressing:
        assert through_pool(call, timeout=0.4) == ("ok", 0)
    else:
        with pytest.raises(AssertionError, match="finished no compile"):
            through_pool(call, timeout=0.4)


@pytest.mark.parametrize("threaded", [False, True])
def test_through_pool_times_out_blocking_wait(through_pool, monkeypatch, tmp_path, threaded):
    from concurrent.futures import ThreadPoolExecutor
    from quack.cache import async_compile as ac

    pool = CompilePool(executor=_Executor())
    monkeypatch.setattr(ac, "_active_pool", pool)
    monkeypatch.setattr(ac, "_JOB_TIMEOUT", 2)

    def blocked():
        with ac.wait_pool():
            return ac.offload(tmp_path / "blocked.o", _alias_probe_compile, (), {})

    with ThreadPoolExecutor(1) as other, pytest.raises(AssertionError, match="finished no compile"):
        through_pool(lambda: other.submit(blocked).result() if threaded else blocked(), timeout=0.1)


_STOP_TEST_SRC = textwrap.dedent(
    """
    from pathlib import Path

    from quack.cache.async_compile import CompilePending

    attempts = []

    def test_fails_on_retry():
        attempts.append(1)
        if len(attempts) == 1:
            raise CompilePending("a" * 64, "fake.compile")
        assert False

    def test_after_the_stop():
        Path(__file__).with_name("ran").touch()
    """
)


def test_maxfail_stop_on_a_retry(tmp_path):
    """-x stops the session at a failing retry, which runs just before the
    next test: that test must not run. Then the session ends with exit status
    1 (pytest's Session.Failed), as a finished run with failures does, and
    the integrity check must not take the tests the stop skipped for reports
    lost to a worker crash."""
    (tmp_path / "conftest.py").write_text('pytest_plugins = ["quack.testing.pytest_plugin"]\n')
    (tmp_path / "test_stop.py").write_text(_STOP_TEST_SRC)
    returncode, out = _inner_pytest(tmp_path, "-x")
    assert returncode == 1 and "1 failed" in out, out
    assert "INTEGRITY ERROR" not in out, out
    assert not (tmp_path / "ran").exists(), out


_WEDGE_QUEUE_TEST_SRC = textwrap.dedent(
    """
    from quack.cache.async_compile import CompilePending, get_active_pool
    from quack.testing import pytest_plugin as tp

    attempts = []

    def test_deferred():
        attempts.append(get_active_pool() is not None)
        if len(attempts) == 1:
            raise CompilePending("a" * 64, "fake.compile")
        from quack.cache import async_compile as ac
        from pathlib import Path
        assert attempts[-1], attempts  # unrelated keys can still use the pool
        key = "a" if len(attempts) == 2 else "b"
        fallback = ac.offload(Path(key * 64 + ".o"), test_deferred, (), {{}})
        assert (fallback is None) == {READY}, fallback
        if len(attempts) == 2:
            # Defer again, late in a long final drain: this kernel's budget
            # starts now, not when the drain did.
            tp.time.sleep(10)
            raise CompilePending("b" * 64, "fake.compile")

    def test_slow_neighbour():
        tp.time.sleep(10)  # past the first kernel's deadline
    """
)

_WEDGE_QUEUE_CONFTEST_SRC = textwrap.dedent(
    """
    import types
    from collections import Counter

    pytest_plugins = ["quack.testing.pytest_plugin"]
    polls = Counter()


    def pytest_configure(config):
        from quack.cache import async_compile as ac
        from quack.testing import pytest_plugin as tp

        # The runner's clock, advanced only by sleeping (the runner's, and the
        # tests'): no real time window matters.
        now = [0.0]
        tp.time = types.SimpleNamespace(
            monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)
        )
        ac.time = tp.time
        ac._JOB_TIMEOUT = 1
        real_poll = ac.CompilePool.poll

        def poll(self, job):
            from concurrent.futures import Future
            polls[job] += 1
            if not {WEDGED} and polls[job] > 1:
                job.path.write_bytes(b"ready")
            job.future = Future()
            return real_poll(self, job)

        ac.CompilePool.poll = poll
    """
)


@pytest.mark.parametrize("xdist", [False, True], ids=["single", "xdist"])
@pytest.mark.parametrize("wedged", [False, True], ids=["healthy", "wedged"])
def test_wedge_timeout_ignores_queue_time(tmp_path, wedged, xdist):
    """The wedge timeout is about a kernel that stays pending, not about how
    long its deferred test waited for a retry; and each deferral has a budget
    of its own.

    A test is retried only between other tests, so in a long session its
    retry may come well after the timeout although its kernel was ready long
    before. Taking that for a wedged pool re-ran the test with the pool
    suppressed, and every further cold kernel it needed compiled in-process
    (seen as ``suppressed`` fallbacks in a 16 min single-process run). The
    xdist final drain had one deadline for the whole drain: a test deferring
    again late in a long drain was taken for wedged at once.

    healthy: the first kernel is pending until test_slow_neighbour has taken
    it past its deadline, then ready: the retry runs with the pool active, as
    does the one after the second kernel, deferred on late in the drain.
    wedged: kernels poll pending forever, so each retry escapes to an
    in-process compile once its kernel's deadline passes.
    """
    (tmp_path / "conftest.py").write_text(_WEDGE_QUEUE_CONFTEST_SRC.format(WEDGED=wedged))
    (tmp_path / "test_queue.py").write_text(_WEDGE_QUEUE_TEST_SRC.format(READY=not wedged))
    returncode, out = _inner_pytest(tmp_path, *(["-n", "1"] if xdist else []))
    assert returncode == 0 and "2 passed" in out, out
    if not xdist:  # (an xdist worker's pool summary doesn't reach the output)
        assert "2 test deferrals" in out, out


_INNER_TEST_SRC = textwrap.dedent(
    """
    import torch
    from quack.rmsnorm import rmsnorm_fwd

    def _run(N):
        x = torch.randn(32, N, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, device="cuda", dtype=torch.float32)
        out, *_ = rmsnorm_fwd(x, w)
        ref = torch.nn.functional.rms_norm(x.float(), (N,), weight=w).to(x.dtype)
        torch.testing.assert_close(out, ref, atol=3e-2, rtol=1e-2)

    def test_a():
        _run({N_A})

    def test_b():
        _run({N_B})
    """
)


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="end-to-end defer needs a GPU"
)
def test_defer_and_retry_cold_session(tmp_path):
    """Cold keys + --async-compile: tests defer, retry, and verify numerics.

    Two test *modules* are used so the deferred retry crosses a module
    boundary — the regression that produced pytest's "previous item was not
    torn down properly" SetupState assert before the misprediction guard in
    ``_DeferAndRetry._attempt`` (fixture teardown is scoped to a *predicted* next item
    and deferral breaks the prediction chain).
    """
    suite = tmp_path / "suite"
    suite.mkdir()
    # Unusual N values so the keys are cold in the throwaway cache dir.
    (suite / "test_defer_mod_a.py").write_text(_INNER_TEST_SRC.format(N_A=704, N_B=1216))
    (suite / "test_defer_mod_b.py").write_text(_INNER_TEST_SRC.format(N_A=1728, N_B=2240))
    (suite / "conftest.py").write_text('pytest_plugins = ["quack.testing.pytest_plugin"]\n')

    env = dict(os.environ)
    env["QUACK_CACHE_DIR"] = str(tmp_path / "cache")
    env.pop("PYTEST_XDIST_WORKER", None)  # inner session is single-proc
    result = _run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(suite),
            "-q",
            "-p",
            "no:cacheprovider",
            "--async-compile=4",
        ],
        env=env,
        timeout=600,
        cwd=str(suite),
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, f"inner pytest failed:\n{out}"
    assert "4 passed" in out, out
    # The session must actually have exercised the pool + deferral path.
    assert "keys submitted" in out, out
    n_submitted = int(out.split("async-compile: ")[1].split(" keys")[0])
    assert n_submitted >= 4, out  # one fwd key per distinct N


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="end-to-end defer needs a GPU"
)
def test_warm_session_with_flag_submits_nothing(tmp_path):
    """Warm cache + --async-compile must be a no-op (no submits, no defers).

    Guards the lazy-pool property: enabling the flag unconditionally (e.g.
    in an alias or CI default) must cost nothing when the cache is warm.
    """
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_warm.py").write_text(_INNER_TEST_SRC.format(N_A=704, N_B=1216))
    (suite / "conftest.py").write_text('pytest_plugins = ["quack.testing.pytest_plugin"]\n')

    env = dict(os.environ)
    env["QUACK_CACHE_DIR"] = str(tmp_path / "cache")
    env.pop("PYTEST_XDIST_WORKER", None)
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(suite),
        "-q",
        "-p",
        "no:cacheprovider",
        "--async-compile=4",
    ]
    kw = dict(env=env, timeout=600, cwd=str(suite))
    first = _run(cmd, **kw)
    assert first.returncode == 0, first.stdout + first.stderr
    second = _run(cmd, **kw)
    out = second.stdout + second.stderr
    assert second.returncode == 0, out
    assert "0 keys submitted" in out, out
    assert "0 test deferrals" in out, out


_WEDGED_POOL_CONFTEST_SRC = textwrap.dedent(
    """
    pytest_plugins = ["quack.testing.pytest_plugin"]


    def pytest_configure(config):
        # Simulate a wedged pool: submissions succeed but poll never resolves
        # — exactly what a hung pool worker (still holding the per-key flock)
        # looks like to every waiter. Shrink the wedge deadline so the escape
        # path runs quickly.
        from quack.cache import async_compile as ac
        from concurrent.futures import Future

        ac._JOB_TIMEOUT = 2
        ac._worker.submit = lambda *a, **k: Future()
    """
)


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="end-to-end defer needs a GPU"
)
def test_xdist_drain_escapes_wedged_pool(tmp_path):
    """A sha that polls "pending" forever must not deadlock the final drain.

    Regression (Aug 2026, run 31081200282): pool compiles froze mid-job and
    every xdist worker's end-of-session drain skipped its still-pending items
    forever — the drain never retried a pending sha, so the wedge escape's
    attempts bump never took effect and the CI leg died at
    ``timeout-minutes: 30``. With the fix, the wedge deadline forces the
    remaining items through in-process; without it, this inner session hangs
    (the outer ``timeout=`` converts that into a failure).
    """
    suite = tmp_path / "suite"
    suite.mkdir()
    # Unusual N values so the keys are cold in the throwaway cache dir.
    (suite / "test_wedged.py").write_text(_INNER_TEST_SRC.format(N_A=2752, N_B=3264))
    (suite / "conftest.py").write_text(_WEDGED_POOL_CONFTEST_SRC)

    env = dict(os.environ)
    env["QUACK_CACHE_DIR"] = str(tmp_path / "cache")
    env.pop("PYTEST_XDIST_WORKER", None)  # the inner master must not be a worker
    result = _run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(suite),
            "-q",
            "-p",
            "no:cacheprovider",
            "--async-compile=4",
            "-n",
            "1",
        ],
        env=env,
        timeout=600,
        cwd=str(suite),
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, f"inner pytest failed:\n{out}"
    assert "2 passed" in out, out


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="end-to-end defer needs a GPU"
)
def test_oom_retry_compile_pending_defers_not_warns(tmp_path):
    """OOM-retry hookwrapper + CompilePending on the retry must defer cleanly.

    Regression: tests/conftest.py's OOM-retry hook re-invokes
    ``item.runtest()`` inside an old-style hookwrapper teardown. When the
    retry hit a cold jit_cache miss (--async-compile), the resulting
    ``CompilePending`` escaped the teardown: pluggy emitted
    ``PluggyTeardownRaisedWarning``, the plugin's defer machinery (which had
    already run for this phase) never saw it, and the test reported as a
    CompilePending *failure* instead of deferring (or, worse, passing from a
    half-run attempt). Full analysis: the ``pytest_runtest_call`` docstring
    in tests/conftest.py.

    Uses the real repo conftest so the actual hook code is exercised. The
    inner test scripts the exact sequence: attempt 1 raises a synthetic OOM,
    the in-teardown retry raises CompilePending, and the defer-loop retry
    verifies the deferred attempt released its tensor without cyclic GC. The
    sha has no active writer, so it polls "retry" and re-runs immediately.
    """
    suite = tmp_path / "suite"
    suite.mkdir()
    shutil.copy(Path(__file__).parent / "conftest.py", suite / "conftest.py")
    (suite / "test_oom_retry.py").write_text(
        textwrap.dedent(
            """
            import gc
            import weakref

            import torch
            from quack.cache.async_compile import CompilePending

            CALLS = {"n": 0}
            deferred_tensor = None

            def test_oom_then_cold_compile():
                global deferred_tensor
                CALLS["n"] += 1
                if CALLS["n"] == 1:
                    raise torch.OutOfMemoryError("synthetic CUDA out of memory")
                if CALLS["n"] == 2:
                    # This is the conftest OOM-retry's item.runtest() call:
                    # simulate the retry hitting a cold kernel compile.
                    gc.disable()
                    tensor = torch.empty(1)
                    deferred_tensor = weakref.ref(tensor)
                    raise CompilePending("a" * 64, "fake._compile_rmsnorm_bwd")
                try:
                    assert CALLS["n"] == 3
                    assert deferred_tensor() is None, "OOM retry still owns its deferred tensor"
                finally:
                    gc.enable()
            """
        )
    )

    env = dict(os.environ)
    env["QUACK_CACHE_DIR"] = str(tmp_path / "cache")
    env.pop("PYTEST_XDIST_WORKER", None)
    result = _run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(suite),
            "-q",
            "-p",
            "no:cacheprovider",
            "--async-compile=2",
        ],
        env=env,
        timeout=600,
        cwd=str(suite),
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, f"inner pytest failed:\n{out}"
    assert "1 passed" in out, out
    assert "PluggyTeardownRaisedWarning" not in out, out
    assert "1 test deferrals" in out, out


def test_pool_arch_pin_survives_early_dsl_construction():
    """The worker's ptxas target must land on a DSL singleton that was built
    BEFORE the pool's env pinning ran.

    Regression (cutlass-dsl 4.6.2 CI image): importing
    ``quack.cache`` pulls in cutlass — constructing the DSL env manager
    before ``CUTE_DSL_ARCH`` is set. 4.6.2 snapshots the env var at
    construction (4.6.0 read it lazily), so env pinning alone left the
    singleton unlatched; a GPU-blind worker's first ``.arch`` read then fell
    back to ``detect_gpu_arch()``'s sm_100a default, and every pool ``.o``
    on the B300 runner (sm_103a) failed to load with
    cudaErrorNoKernelImageForDevice — which the 4.6.2 runtime escalated into
    a permanent spinlock hang on the process's next launch. The explicit
    target assignment in the worker initializer
    is what this test protects.
    """
    code = textwrap.dedent(
        """
        import os

        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.pop("CUTE_DSL_ARCH", None)
        # Simulate the parent-package import chain: cutlass (and the DSL
        # env-manager singleton) come up with no CUTE_DSL_ARCH in sight.
        import quack.cache  # noqa: F401

        from quack.cache._worker import _initialize

        _initialize("90", "sm_90a")

        from cutlass.cutlass_dsl import CuTeDSL

        arch = CuTeDSL._get_dsl().envar.arch
        assert arch == "sm_90a", f"worker would compile for {arch}, not sm_90a"
        print("arch-pin-ok")
        """
    )
    result = _run([sys.executable, "-c", code], timeout=300)
    assert result.returncode == 0 and "arch-pin-ok" in result.stdout, result.stderr


def test_oom_retry_recognizes_cutlass_cuda_oom():
    """The OOM-retry hook must cover kernel-side OOMs, not only torch's.

    Regression: cutlass-dsl 4.8 raises ``CUDADialectError`` for a failed CUDA
    allocation at kernel load/launch. It derives from ``Exception`` rather than
    ``RuntimeError``, so the hook stopped retrying and a small test that ran
    after a memory-heavy one on the same xdist worker (torch still caching most
    of the GPU) failed instead of freeing the cache and retrying.
    """
    from conftest import _is_oom

    class CUDADialectError(Exception):  # same base as cutlass's class
        pass

    msg = "\nerror: cudaErrorMemoryAllocation (error code: 2) \nCUDA out of memory error.\n"
    assert _is_oom(CUDADialectError, CUDADialectError(msg))
    assert _is_oom(RuntimeError, RuntimeError("CUDA out of memory. Tried to allocate 1024.00 MiB"))
    assert not _is_oom(CUDADialectError, CUDADialectError("cudaErrorInvalidValue (error code: 1)"))
    assert not _is_oom(KeyboardInterrupt, KeyboardInterrupt("out of memory"))
    # Text alone is not enough: a failure merely quoting an OOM must still fail.
    assert not _is_oom(AssertionError, AssertionError("inner run printed: CUDA out of memory"))


def _worksteal_first_shares(items, n_workers):
    """What xdist's worksteal scheduler first sends each of ``n_workers``
    workers, as lists of items, given the collection ``items``."""
    from types import SimpleNamespace

    WorkStealingScheduling = pytest.importorskip("xdist.scheduler").WorkStealingScheduling

    class Worker:  # what the scheduler calls on a worker
        gateway = SimpleNamespace(id="gw")
        shutting_down = False

        def __init__(self):
            self.sent = []

        def send_runtest_some(self, indices):
            self.sent += indices

        def shutdown(self):
            pass

    config = SimpleNamespace(getvalue=lambda name: [f"{n_workers}*popen"])  # --tx, as -n sets it
    scheduler = WorkStealingScheduling(config)
    workers = [Worker() for _ in range(n_workers)]
    for worker in workers:
        scheduler.add_node(worker)
        scheduler.add_node_collection(worker, [x.nodeid for x in items])
    scheduler.schedule()
    return [[items[i] for i in worker.sent] for worker in workers]


class _Item:
    def __init__(self, nodeid, long_running):
        self.nodeid, self.long_running = nodeid, long_running

    def get_closest_marker(self, name):
        return name == "long_running" and self.long_running


@pytest.mark.parametrize(
    "n_short, n_long, at, n_workers",
    [
        (997, 10, 40, 4),  # the shape of the CI suite
        (12, 8, 4, 8),  # uneven shares: worksteal's first split is 2,2,2,2,3,3,3,3
        (96, 4, 0, 4),  # -k selected the 4 long tests plus a tail of short ones
        (3, 6, 1, 2),  # more long tests than fit in a quarter of a share
    ],
)
def test_worksteal_starts_every_worker_on_long_running_tests(n_short, n_long, at, n_workers):
    """tests/conftest.py gives each worksteal worker an even slice of the
    long_running tests (this file's nested sessions), inside the first half of
    the share worksteal hands it first: out of reach of steals, which take the
    far half of the longest queue. Collected in place, they all sat in one
    share and the few stolen from it at the end ran last; on warm CI legs the
    slowest worker finished ~8 s after the mean. Checked against xdist's own
    scheduler, so a change to its initial split fails here instead of silently
    bringing the tail back."""
    from types import SimpleNamespace

    from conftest import pytest_collection_modifyitems

    collected = [_Item(f"test_a.py::test_{i}", False) for i in range(n_short)]
    collected[at:at] = [_Item(f"test_nested.py::test_{i}", True) for i in range(n_long)]
    items = list(collected)
    for workerinput in [None, {"workercount": n_workers, "dist": "load"}]:
        config = (
            SimpleNamespace() if workerinput is None else SimpleNamespace(workerinput=workerinput)
        )
        pytest_collection_modifyitems(config, items)
        assert items == collected  # serial, or a mode without worksteal's shares
    config = SimpleNamespace(workerinput={"workercount": n_workers, "dist": "worksteal"})
    pytest_collection_modifyitems(config, items)
    assert sorted(items, key=id) == sorted(collected, key=id)
    assert [x for x in items if not x.long_running] == [x for x in collected if not x.long_running]

    for share in _worksteal_first_shares(items, n_workers):
        long_at = [k for k, x in enumerate(share) if x.long_running]
        assert len(long_at) in (n_long // n_workers, -(-n_long // n_workers)), long_at
        # A quarter of the way in (in the first half, out of reach of steals),
        # or as far in as the share has room for.
        start = min(len(share) // 4, len(share) - len(long_at))
        assert long_at == list(range(start, start + len(long_at))), (long_at, len(share))


def test_long_running_spread_sees_the_deselected_collection(request):
    """The spread computes worksteal's shares from the collection, so it must
    run after -k/-m/--deselect drop tests: before, its shares were of the
    whole suite and could put every long test in one worker's share."""
    from conftest import pytest_collection_modifyitems

    hook = request.config.pluginmanager.hook.pytest_collection_modifyitems
    # get_hookimpls() lists implementations in reverse call order.
    order = [getattr(impl.plugin, "__name__", impl.plugin_name) for impl in hook.get_hookimpls()]
    ours = order.index(pytest_collection_modifyitems.__module__)
    for deselecting in ["_pytest.mark", "_pytest.main"]:
        assert ours < order.index(deselecting), order


def test_workers_learn_the_dist_mode():
    """xdist resets a worker's own --dist to "no"; the controller passes it on."""
    from types import SimpleNamespace

    from conftest import pytest_configure_node

    node = SimpleNamespace(
        workerinput={}, config=SimpleNamespace(getvalue={"dist": "worksteal"}.get)
    )
    pytest_configure_node(node)
    assert node.workerinput == {"dist": "worksteal"}


_DYNAMO_DEFER_CONFTEST_SRC = textwrap.dedent(
    """
    pytest_plugins = ["quack.testing.pytest_plugin"]


    def pytest_configure(config):
        from quack.cache import async_compile as ac

        poll = ac.CompilePool.poll

        def fake_poll(self, job):
            if job.sha.startswith("fake_dynamo_"):
                return "retry", None
            return poll(self, job)

        ac.CompilePool.poll = fake_poll


    def pytest_collection_modifyitems(items):
        for item in items:
            if item.name == "test_report_sections_trim_only_aborted_attempt":
                item._report_sections.append(("collection", "persistent", "keep-me"))
    """
)

_DYNAMO_DEFER_TEST_SRC = textwrap.dedent(
    """
    import pytest
    import torch
    import torch._dynamo.testing

    from quack.cache.async_compile import CompilePending

    _trace_cache = {}
    _first_attempts = 0
    _cb_hits = []
    torch._dynamo.callback.callback_handler.register_start_callback(
        lambda _: _cb_hits.append(1)
    )


    @torch._dynamo.assume_constant_result
    def _trace_time_lookup(tag: int) -> int:
        _trace_cache[tag] = tag * 2
        return _trace_cache[tag]


    def test_compiled_fn_retraces_after_deferral():
        global _first_attempts
        _first_attempts += 1
        _trace_cache.clear()

        def f(x):
            return x + _trace_time_lookup(1)

        compiled = torch.compile(f, backend="eager", fullgraph=True)
        out = compiled(torch.ones(4))
        assert torch.equal(out, torch.full((4,), 3.0))
        if _first_attempts == 1:
            # Deferred AFTER Dynamo cached f.__code__ in co_extra.
            raise CompilePending("fake_dynamo_1", "fake.compile")
        # The retry cleared _trace_cache and must trace f again rather than
        # hitting the aborted attempt's Dynamo frame cache.
        assert _trace_cache == {1: 2}
        assert _first_attempts == 2


    _recomp_attempts = {}


    def _primed_fn(x):
        return x + _trace_time_lookup(int(x.shape[0]))


    @pytest.mark.parametrize("n", [1, 2])
    def test_guard_miss_recompile_retraces_after_deferral(n):
        \"\"\"Already-seen code object recompiles on a guard miss (n=2 after n=1
        primed it), then defers: FRAME_COMPILE_COUNTER catches it even though
        FRAME_COUNTER and input_codes do not change.\"\"\"
        _recomp_attempts[n] = _recomp_attempts.get(n, 0) + 1
        _trace_cache.clear()
        compiled = torch.compile(_primed_fn, backend="eager", fullgraph=True, dynamic=False)
        out = compiled(torch.ones(n))
        assert torch.equal(out, torch.full((n,), float(1 + 2 * n)))
        if n == 2 and _recomp_attempts[n] == 1:
            raise CompilePending("fake_dynamo_recomp", "fake.compile")
        assert _trace_cache == {n: 2 * n}
        assert _recomp_attempts[n] == (2 if n == 2 else 1)


    def test_dynamo_callbacks_survive_code_cache_reset():
        assert len(_cb_hits) >= 3


    _unrelated_cnt = torch._dynamo.testing.CompileCounter()


    @torch.compile(backend=_unrelated_cnt, fullgraph=True)
    def _unrelated_compiled(x):
        return x * 3


    def test_prime_unrelated_dynamo_cache():
        assert torch.equal(_unrelated_compiled(torch.ones(4)), torch.full((4,), 3.0))
        assert _unrelated_cnt.frame_count == 1


    _non_dynamo_attempts = 0


    def test_non_dynamo_deferral_does_not_reset_unrelated_cache():
        global _non_dynamo_attempts
        _non_dynamo_attempts += 1
        if _non_dynamo_attempts == 1:
            raise CompilePending("fake_dynamo_2", "fake.compile")
        assert _non_dynamo_attempts == 2


    def test_unrelated_cache_still_warm():
        assert torch.equal(_unrelated_compiled(torch.ones(4)), torch.full((4,), 3.0))
        assert _unrelated_cnt.frame_count == 1


    _section_attempts = 0


    def test_report_sections_trim_only_aborted_attempt(request):
        global _section_attempts
        _section_attempts += 1
        print(f"attempt-{_section_attempts}")
        if _section_attempts == 1:
            raise CompilePending("fake_dynamo_3", "fake.compile")
        sections = request.node._report_sections
        assert ("collection", "persistent", "keep-me") in sections
        assert not any("attempt-1" in content for _, _, content in sections)
    """
)


def test_deferred_retry_resets_dynamo_frame_cache(tmp_path):
    """A deferred attempt that entered TorchDynamo must clear Dynamo code caches
    before the retry runs, so the retry does not hit stale ``co_extra`` frames
    on either first compile or a guard-miss recompile of already-primed code.
    Unrelated callbacks survive ``reset_code_caches()``, non-Dynamo deferrals
    leave unrelated Dynamo caches warm, and section trimming drops only the
    aborted attempt's suffix."""
    (tmp_path / "conftest.py").write_text(_DYNAMO_DEFER_CONFTEST_SRC)
    (tmp_path / "test_dynamo_defer.py").write_text(_DYNAMO_DEFER_TEST_SRC)
    rc, out = _inner_pytest(tmp_path, "test_dynamo_defer.py")
    assert rc == 0, out
    assert "8 passed" in out, out
    assert "4 test deferrals" in out, out


def test_scoped_pool_and_suppression_are_thread_local(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import quack.cache as cache
    from quack.cache import async_compile as ac

    monkeypatch.setattr(cache, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(ac, "_active_pool", None)
    with ThreadPoolExecutor(1) as other, ac.pool_scope() as pool:
        with ac.pool_scope() as nested:
            assert nested is pool
        assert other.submit(ac.get_active_pool).result() is None
        try:
            kernel = other.submit(_alias_probe_compile, "other thread").result()
        except CompilePending:
            pytest.fail("a temporary pool deferred unrelated work on another thread")
        assert isinstance(kernel, _FakeKernel)

        # The executor and job table are shared, but replay permission is local.
        # Closing a concurrent scope must not shut down this thread's pool.
        def concurrent_scope():
            with ac.pool_scope() as mine:
                assert ac.get_active_pool() is mine
                return mine

        assert other.submit(concurrent_scope).result() is pool
        assert pool._unavailable is None
        assert other.submit(ac.get_active_pool).result() is None
        assert ac.get_active_pool() is pool
    assert ac.get_active_pool() is None

    monkeypatch.setattr(ac, "_active_pool", pool)
    with ThreadPoolExecutor(1) as other, ac.suppress_pool():
        assert ac.get_active_pool() is None
        assert other.submit(ac.get_active_pool).result() is pool
        with ac.suppress_pool(session=True):
            assert other.submit(ac.get_active_pool).result() is None
        assert other.submit(ac.get_active_pool).result() is pool
    assert ac.get_active_pool() is pool


def test_job_deadline_and_retirement(monkeypatch, tmp_path):
    """Foreign writer churn cannot extend a wait; a late poll checks readiness first."""
    from types import SimpleNamespace
    from quack.cache import async_compile as ac

    now = [0]
    monkeypatch.setattr(ac, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(ac, "_JOB_TIMEOUT", 6)
    held = [True]
    monkeypatch.setattr(ac, "_flock_held_exclusively", lambda _: held[0])
    pool = CompilePool(executor=_Executor())
    path = tmp_path / "key.o"
    job = pool.get_or_submit(path, _alias_probe_compile, (), {})
    now[0] = 4
    assert pool.poll(job) == ("pending", None)
    held[0] = False
    assert pool.poll(job) == ("retry", None)
    queued = pool.get_or_submit(path, _alias_probe_compile, (), {}, job.deadline)
    assert queued.deadline == 6 and pool.poll(queued) == ("pending", None)
    now[0] = 7
    assert pool.poll(queued)[0] == "failed"
    assert path not in pool._jobs
    expired = pool.get_or_submit(path, _alias_probe_compile, (), {}, job.deadline)
    assert pool.poll(expired)[0] == "failed" and pool.n_submitted == 1
    fresh = pool.get_or_submit(path, _alias_probe_compile, (), {})
    now[0] = 20
    path.write_bytes(b"published")
    assert pool.poll(fresh) == ("retry", None)
    assert pool.poll(queued)[0] == "failed"  # independent handles
    assert pool.stats()["done"] == 2


class _Executor:
    def __init__(self, *, publish=False):
        self.submitted = []
        self.publish = publish

    def submit(self, worker, path, *args):
        from concurrent.futures import Future

        self.submitted.append(path)
        future = Future()
        if self.publish:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"worker result")
            # Publication may precede the worker returning from its task.
        return future


def test_join_by_artifact_not_specialization(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    executor = _Executor()
    pool = CompilePool(executor=executor)

    def submit(root):
        return pool.get_or_submit(tmp_path / root / "same.o", _alias_probe_compile, (1,), {})

    with ThreadPoolExecutor(4) as threads:
        jobs = list(threads.map(submit, ["a", "a", "a", "b"]))
    assert len(executor.submitted) == 2
    assert jobs[0] is jobs[1] is jobs[2] and jobs[3] is not jobs[0]


def test_rejoin_preserves_waiter_deadline(tmp_path):
    pool = CompilePool(executor=_Executor())
    path = tmp_path / "shared.o"
    new = pool.get_or_submit(path, _alias_probe_compile, (), {})
    old = pool.get_or_submit(path, _alias_probe_compile, (), {}, deadline=0)
    assert pool.poll(old)[0] == "failed"
    assert pool.poll(new)[0] == "pending" and pool.n_submitted == 1
    path.write_bytes(b"complete")
    assert pool.poll(new)[0] == "retry" and pool.stats()["done"] == 1


@pytest.mark.parametrize("submit_seconds", [0, 3])
def test_stalled_local_executor_does_not_wait_again(monkeypatch, tmp_path, submit_seconds):
    from types import SimpleNamespace
    from quack.cache import async_compile as ac

    now = 0
    monkeypatch.setattr(ac, "time", SimpleNamespace(monotonic=lambda: now))

    class SlowSubmit(_Executor):
        def submit(self, *args):
            nonlocal now
            now += submit_seconds
            return super().submit(*args)

    pool = CompilePool(executor=SlowSubmit())
    first = pool.get_or_submit(tmp_path / "first.o", _alias_probe_compile, (), {})
    now += 1
    second = pool.get_or_submit(tmp_path / "second.o", _alias_probe_compile, (), {})
    now = first.deadline
    assert pool.poll(first)[0] == "failed"
    assert pool.poll(second)[0] == "failed"
    last = pool.get_or_submit(tmp_path / "last.o", _alias_probe_compile, (), {})
    assert pool.poll(last)[0] == "failed" and pool.n_submitted == 2
    assert not pool._jobs


def test_executor_progress_is_independent_of_artifact_deadlines(monkeypatch, tmp_path):
    """Late completions count, but giving up and observing a file do not."""
    from types import SimpleNamespace
    from quack.cache import async_compile as ac

    now = 0
    monkeypatch.setattr(ac, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(ac, "_STALL_TIMEOUT", 10)
    pool = CompilePool(executor=_Executor())
    first = pool.get_or_submit(tmp_path / "slow.o", _alias_probe_compile, (), {}, deadline=4)
    future = first.future
    now = 5
    assert pool.poll(first)[0] == "failed" and not pool._unavailable
    second = pool.get_or_submit(tmp_path / "second.o", _alias_probe_compile, (), {})
    now = 8
    future.set_result(None)  # real completion even though first's waiter already left
    now = 11
    assert pool.poll(second)[0] == "pending"
    second.path.write_bytes(b"foreign writer")
    assert pool.poll(second)[0] == "retry"
    now = 18
    last = pool.get_or_submit(tmp_path / "last.o", _alias_probe_compile, (), {})
    assert pool.poll(last)[0] == "failed" and pool.n_submitted == 2


@pytest.mark.long_running
def test_stalled_owned_pool_releases_worker_and_lock(monkeypatch, tmp_path):
    """A blocked compiler must not keep the lock or hang interpreter exit."""
    from concurrent.futures.process import BrokenProcessPool
    from quack.cache import async_compile as ac, jit

    pool = CompilePool(1)
    release = tmp_path / "release"
    path = tmp_path / jit._compute_source_fingerprint() / "blocked.o"
    lock = str(path.with_suffix(".lock"))
    try:
        job = pool.get_or_submit(path, _held_probe_compile, (str(release),), {})
        future = job.future
        deadline = time.monotonic() + 120
        while not _flock_held_exclusively(lock):
            assert pool.poll(job)[0] == "pending"
            assert time.monotonic() < deadline, "worker never took the lock"
            time.sleep(0.01)

        monkeypatch.setattr(ac, "_STALL_TIMEOUT", 0)
        assert pool.poll(job)[0] == "failed"
        with pytest.raises(BrokenProcessPool):
            future.result(timeout=15)
        assert not _flock_held_exclusively(lock) and not path.exists()
        jit._build(path, _FakeKernel, worker=True)
        assert path.read_bytes() == b"fake object file"
    finally:
        release.touch()
        pool.shutdown()


def test_borrowed_executor_survives_pool_shutdown():
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as executor:
        CompilePool(executor=executor).shutdown()
        assert executor.submit(pow, 2, 5).result() == 32


def test_wait_pool_waits_without_raising_and_pool_scope_clears(monkeypatch, tmp_path):
    """Helper threads wait. Replayable callers defer, including a sweep inside wait_pool."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    import quack.cache as cache
    from quack.cache import async_compile as ac
    from quack.dsl import functional_op

    executor = _Executor(publish=True)
    pool = CompilePool(executor=executor)
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cache, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(ac, "_active_pool", pool)
    monkeypatch.setattr(cache.jit, "_load", lambda p: p.read_bytes())
    _alias_probe_compile.cache_clear()

    with ac.pool_scope():
        with pytest.raises(CompilePending) as exc:
            _alias_probe_compile("defer")
        assert pool.poll(exc.value.job) == ("retry", None)
        with ac.wait_pool():
            assert ac.should_wait_pool()
            with ac.pool_scope():
                assert not ac.should_wait_pool()
            assert ac.should_wait_pool()
            assert _alias_probe_compile("wait") == b"worker result"
        assert not ac.should_wait_pool()
        with ThreadPoolExecutor(1) as other:
            assert other.submit(_alias_probe_compile, "thread").result() == b"worker result"

        @functional_op("quack_test::wait_for_compile", fake=torch.empty_like, device_types="cpu")
        def add_one(x: torch.Tensor) -> torch.Tensor:
            assert _alias_probe_compile("op") == b"worker result"
            return x + 1

        x = torch.arange(5)
        torch.testing.assert_close(add_one(x), x + 1)
    assert len(executor.submitted) == 4


def test_wait_pool_foreign_flock_release_resubmits_locally(monkeypatch, tmp_path):
    import quack.cache as cache
    from quack.cache import async_compile as ac

    executor = _Executor(publish=True)
    pool = CompilePool(executor=executor)
    checks = iter([True, True, False, False])
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(cache, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(ac, "_active_pool", pool)
    monkeypatch.setattr(ac, "_flock_held_exclusively", lambda _: next(checks))
    monkeypatch.setattr(cache.jit, "_load", lambda p: p.read_bytes())

    with ac.wait_pool():
        assert _alias_probe_compile("foreign") == b"worker result"
    assert len(executor.submitted) == 1


def test_cute_op_postponed_annotations_external_alias(tmp_path, monkeypatch):
    """@cute_op must infer schema against fn.__globals__ (not _op_fn.__globals__)
    so modules using `from __future__ import annotations` and `from torch import Tensor`
    register cleanly."""
    import importlib

    mod_file = tmp_path / "_test_postponed_cute_op.py"
    mod_file.write_text(
        "from __future__ import annotations\n"
        "from torch import Tensor\n"
        "from quack.dsl import cute_op\n\n"
        "@cute_op('quack::_test_postponed_ann', mutates_args={'x'})\n"
        "def _op(x: Tensor) -> None:\n"
        "    x.add_(1)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("_test_postponed_cute_op")
    import torch

    t = torch.zeros(4)
    mod._op(t)
    assert torch.equal(t, torch.ones(4))


def test_getfuncargnames_cache_distinguishes_wrapped_tests(tmp_path):
    """Wrapped tests sharing a wrapper code object and qualname across modules
    must not collide in pytest_plugin's getfuncargnames cache."""
    (tmp_path / "conftest.py").write_text('pytest_plugins = ["quack.testing.pytest_plugin"]\n')
    (tmp_path / "helpers.py").write_text(
        "import functools\n"
        "def passthrough(fn):\n"
        "    @functools.wraps(fn)\n"
        "    def wrapper(*args, **kwargs):\n"
        "        return fn(*args, **kwargs)\n"
        "    return wrapper\n"
    )
    template = (
        "from unittest.mock import patch\n"
        "from helpers import passthrough\n"
        '@patch("os.getpid", return_value={pid})\n'
        "def test_patched(mock_pid, {fix}):\n"
        "    assert mock_pid() == {pid} and {fix} is not None\n"
        "@passthrough\n"
        "def test_wrapped({fix}):\n"
        "    assert {fix} is not None\n"
    )
    (tmp_path / "test_a.py").write_text(template.format(pid=101, fix="tmp_path"))
    (tmp_path / "test_b.py").write_text(template.format(pid=202, fix="monkeypatch"))
    returncode, out = _inner_pytest(tmp_path)
    assert returncode == 0 and "4 passed" in out, out


def test_getfuncargnames_cache_edge_cases_and_closure_reuse(monkeypatch):
    """Distinguish __signature__, bound/unbound methods, stacked @patch, dynamic
    code objects, and default shapes while reusing cache entries across rebuilt
    closures (e.g. pytest's RequestFixtureDef lambda)."""
    import inspect
    from unittest.mock import patch

    import _pytest.compat as _compat
    import _pytest.fixtures as _fixtures

    from quack.testing import pytest_plugin as tp

    orig_c, orig_f = _compat.getfuncargnames, _fixtures.getfuncargnames
    saved_c, saved_f = tp._orig_compat_getfuncargnames, tp._orig_fixtures_getfuncargnames
    real = saved_c or orig_c
    calls = 0

    def counted(function, *, name="", cls=None):
        nonlocal calls
        calls += 1
        return real(function, name=name, cls=cls)

    try:
        tp._orig_compat_getfuncargnames = tp._orig_fixtures_getfuncargnames = None
        _compat.getfuncargnames = _fixtures.getfuncargnames = counted
        monkeypatch.delenv("QUACK_PYTEST_NO_GETFUNCARGNAMES_CACHE", raising=False)
        tp._install_getfuncargnames_cache()

        def make_sig(param):
            def w(*args, **kwargs):
                return None

            w.__signature__ = inspect.Signature(
                [inspect.Parameter(param, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            )
            return w

        assert _compat.getfuncargnames(make_sig("alpha")) == ("alpha",)
        assert _compat.getfuncargnames(make_sig("beta")) == ("beta",)

        class Holder:
            def run(self, x):
                return x

        assert _compat.getfuncargnames(Holder.run) == ("self", "x")
        assert _compat.getfuncargnames(Holder().run) == ("x",)

        def base(a, b, c):
            return (a, b, c)

        assert _compat.getfuncargnames(patch("os.getpid")(base)) == ("b", "c")
        assert _compat.getfuncargnames(patch("os.getpid")(patch("os.getppid")(base))) == ("c",)

        ns1, ns2 = {}, {}
        exec("def f(a): pass", ns1)
        exec("def f(b): pass", ns2)
        assert _compat.getfuncargnames(ns1["f"]) == ("a",)
        assert _compat.getfuncargnames(ns2["f"]) == ("b",)

        def make_plain(with_default, with_kwdefault):
            def fn(a, b, *, c):
                return (a, b, c)

            if with_default:
                fn.__defaults__ = (1,)
            if with_kwdefault:
                fn.__kwdefaults__ = {"c": 2}
            return fn

        assert _compat.getfuncargnames(make_plain(False, False)) == ("a", "b", "c")
        assert _compat.getfuncargnames(make_plain(True, False)) == ("a", "c")
        assert _compat.getfuncargnames(make_plain(False, True)) == ("a", "b")

        calls_before = calls
        for i in range(10):
            assert _compat.getfuncargnames((lambda v: lambda: v)(i)) == ()
        assert calls - calls_before == 1
    finally:
        _compat.getfuncargnames, _fixtures.getfuncargnames = orig_c, orig_f
        tp._orig_compat_getfuncargnames, tp._orig_fixtures_getfuncargnames = saved_c, saved_f
