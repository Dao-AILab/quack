# Copyright (c) 2026, Tri Dao.
"""Unit tests for ``quack.cache``.

These are deliberately *small and synchronous*: they exercise the package's
mutable-state plumbing without launching real CuTe kernels, so they catch
import-order, mutation-visibility, and exception-propagation regressions
fast.
"""

from __future__ import annotations

import hashlib
import os

import pytest


# Note: ``quack.cache`` is intentionally re-imported inside each test below;
# the inside-function import makes the dependency explicit at the test
# boundary.


# ---------------------------------------------------------------------------
# Package layout / public-API surface
# ---------------------------------------------------------------------------


def test_public_api_symbols_resolve():
    """Every name advertised in ``quack.cache.__all__`` must actually exist
    on the package and be importable as ``from quack.cache import X``.

    This is the regression test for the brittle import order in
    ``__init__.py``: if a maintainer reorders flag defs vs. submodule
    imports, the package will fail to initialize and this test fires.
    """
    import quack.cache

    for name in quack.cache.__all__:
        assert hasattr(quack.cache, name), (
            f"quack.cache advertises {name!r} in __all__ but it's missing"
        )


def test_static_config_flags_live_on_package_init():
    """Static-config flags must be direct attributes of the ``quack.cache``
    package object so that callers can set them once (before importing
    submodules that read them).

    """
    import quack.cache

    for name in ("CACHE_ENABLED", "CACHE_DIR", "EXTRA_SOURCE_DIRS"):
        assert name in vars(quack.cache), (
            f"static-config flag {name!r} should be a direct attribute of quack.cache, not a re-export"
        )


def test_jit_module_sees_live_flags():
    """``quack.cache.jit`` reads flags via ``_state`` (the partially-imported
    package). A regression that breaks this would surface as the disk cache
    silently ignoring ``CACHE_ENABLED=0``.
    """
    import quack.cache
    import quack.cache.jit as jit_module

    # `_state` should be the package object itself.
    assert jit_module._state is quack.cache


def test_source_fingerprint_follows_directory_links(tmp_path):
    from quack.cache.jit import _hash_source_dir

    root = tmp_path / "src"
    external = tmp_path / "external"
    root.mkdir()
    external.mkdir()
    link = root / "linked"
    try:
        link.symlink_to(external, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows runner lacks symlink privileges")
        raise

    def fingerprint():
        h = hashlib.sha256()
        _hash_source_dir(h, root)
        return h.digest()

    helper = external / "helper.py"
    helper.write_text("SCALE = 2\n")
    before = fingerprint()
    helper.write_text("SCALE = 3\n")
    assert fingerprint() != before

    # Follow the back edge once, without walking an infinite tree.
    (external / "back").symlink_to(root, target_is_directory=True)
    cyclic = fingerprint()
    assert fingerprint() == cyclic
    helper.write_text("SCALE = 4\n")
    assert fingerprint() != cyclic

    # Both targets are already reachable. Only the alias changes, not the
    # set of source files or their contents.
    for name in ("a", "b"):
        (root / name).mkdir()
        (root / name / "helper.py").write_text(f"NAME = {name!r}\n")
    link.unlink()
    link.symlink_to("a", target_is_directory=True)
    first = fingerprint()
    link.unlink()
    link.symlink_to("b", target_is_directory=True)
    assert fingerprint() != first


def test_disk_cache_roots(tmp_path, monkeypatch):
    import quack.cache as cache
    from quack.autotuner import autotune_cache_dir, default_cache_dir
    from quack.cache import disk, jit

    assert cache.FileLock is jit.FileLock is disk.FileLock
    assert cache.get_cache_path is jit.get_cache_path is disk.get_cache_path
    # A worker can override the JIT root after import without redirecting
    # autotuning, which reads its environment when the sweep starts.
    monkeypatch.setattr(cache, "CACHE_DIR", str(tmp_path / "worker"))
    monkeypatch.setenv("QUACK_HOME", str(tmp_path))
    monkeypatch.delenv("QUACK_CACHE_DIR", raising=False)
    monkeypatch.delenv("QUACK_AUTOTUNE_CACHE_DIR", raising=False)
    assert default_cache_dir() == autotune_cache_dir() == str(tmp_path / ".quack" / "cache")
    assert cache.get_cache_path() == tmp_path / "worker"
    assert cache.get_cache_path().is_dir()


def test_get_cache_path_falls_back_to_uid_when_getuser_fails(tmp_path, monkeypatch):
    """``getuser()`` raises when the process has no passwd entry and no
    ``LOGNAME``/``USER`` (``docker run --user <uid>``). The default cache root
    must still resolve, using the numeric uid."""
    import quack.cache as cache
    from quack.cache import disk

    monkeypatch.setattr(cache, "CACHE_DIR", None)
    monkeypatch.setattr(disk.tempfile, "gettempdir", lambda: str(tmp_path))

    def raise_keyerror():
        raise KeyError("getpwuid(): uid not found")

    monkeypatch.setattr(disk, "getuser", raise_keyerror)
    path = cache.get_cache_path()
    assert path == tmp_path / str(os.getuid()) / "quack_cache"
    assert path.is_dir()


def test_get_cache_path_uses_username_and_explicit_cache_dir(tmp_path, monkeypatch):
    import quack.cache as cache
    from quack.cache import disk

    monkeypatch.setattr(disk.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(disk, "getuser", lambda: "alice")
    monkeypatch.setattr(cache, "CACHE_DIR", None)
    path = cache.get_cache_path()
    assert path == tmp_path / "alice" / "quack_cache"
    assert path.is_dir()

    def fail_if_called():
        raise AssertionError("explicit CACHE_DIR must not call getuser()")

    explicit = tmp_path / "explicit"
    monkeypatch.setattr(cache, "CACHE_DIR", str(explicit))
    monkeypatch.setattr(disk, "getuser", fail_if_called)
    assert cache.get_cache_path() == explicit
    assert explicit.is_dir()


def test_file_lock_distinguishes_unsupported_locks_from_contention(tmp_path, monkeypatch):
    import errno
    from quack.cache import disk

    path = tmp_path / "key.lock"
    with disk.FileLock(path, exclusive=True, timeout=0):
        assert disk.flock_held_exclusively(str(path))

    def unsupported(fd, mode):
        raise OSError(errno.EINVAL, "no locks available")

    monkeypatch.setattr(disk.fcntl, "flock", unsupported)
    assert not disk.flock_held_exclusively(str(path))
    with pytest.raises(OSError, match="no locks available"):
        with disk.FileLock(path, exclusive=True, timeout=0):
            pytest.fail("unsupported lock acquired")


def test_atomic_output_keeps_complete_files(tmp_path):
    from quack.cache.disk import atomic_output

    path = tmp_path / "nested" / "record"
    with atomic_output(path) as first:
        first.write_bytes(b"first")
        assert not path.exists()
    with atomic_output(path) as second:
        second.write_bytes(b"second")
        with pytest.raises(OSError, match="export failed"):
            with atomic_output(path) as interrupted:
                interrupted.write_bytes(b"partial")
                raise OSError("export failed")
        assert not interrupted.exists()
        assert path.read_bytes() == b"first"
    assert path.read_bytes() == b"second"
    assert list(path.parent.iterdir()) == [path]


# ---------------------------------------------------------------------------
# Regression: lock-before-compile prevents the cold-cache convoy
# ---------------------------------------------------------------------------


@pytest.mark.long_running  # ~8 s: starts several interpreters
def test_jit_cache_lock_serializes_redundant_compiles(tmp_path):
    """N concurrent processes hitting the same cold key compile exactly once.

    The pre-fix behavior of ``jit_cache.wrapper`` was: check disk under a
    shared lock; on miss, release the shared lock, run ``fn(*args, **kwargs)``
    *unlocked*, then take an exclusive lock to export. Under N-way racing
    that meant **N processes compiled the same key in parallel** — wall
    time was bounded by one compile, but compile-CPU pressure scaled with
    N, starving other compiles when many keys were cold at once.

    Post-fix: the compile body runs under the exclusive lock, with a
    re-check inside the lock. N-1 of the racing processes wait on the
    lock, then see the ``.o`` and load it.

    We verify by spawning N subprocesses that all call the same
    ``@jit_cache``-decorated stub. Each invocation of the compile body
    writes a marker file; we count markers. Without the fix: ~N markers.
    With the fix: 1.
    """
    import subprocess
    import sys
    import textwrap

    cache_dir = tmp_path / "cache"
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()

    # Inline child script. We monkey-patch ``cute.runtime.load_module`` before
    # importing ``quack.cache`` so the load path returns a harmless stub
    # (the ``.o`` written by export is a placeholder, not a real CuTe object).
    # The actual thing under test is purely the lock + recheck logic in
    # ``jit_cache.wrapper``; no GPU or real CuTe involvement is needed.
    # Barrier file: subprocess imports are slow (~1-3 s for cute.compile),
    # so we can't rely on launching them to make them race. Each child does
    # all its imports / monkeypatching first, then spins on a barrier file
    # until the parent writes it. That guarantees all N children enter
    # ``_compile_stub(...)`` within a tight window.
    barrier = tmp_path / "GO"
    child_script = tmp_path / "child.py"
    child_script.write_text(
        textwrap.dedent(
            f"""
            import os, sys, time
            from pathlib import Path

            # Stub cute.runtime.load_module BEFORE importing quack.cache so
            # downstream readers (post-compile load path) don't choke on the
            # placeholder .o we'll write.
            import cutlass.cute as _cute
            class _StubMod:
                def __getitem__(self, name):
                    return lambda *a, **k: None
            _cute.runtime.load_module = lambda path, enable_tvm_ffi=True: _StubMod()

            import quack.cache

            MARKER_DIR = Path({str(marker_dir)!r})
            BARRIER = Path({str(barrier)!r})

            @quack.cache.jit_cache
            def _compile_stub(key):
                # Atomically record that THIS process ran the compile body.
                # Filename includes pid + ns clock so concurrent writes never
                # collide on the same marker name.
                marker = MARKER_DIR / f"compile_{{os.getpid()}}_{{time.time_ns()}}.marker"
                marker.touch()
                # Hold long enough that the *next* worker, if it slipped
                # through the unlocked-compile bug, would also be inside
                # this body simultaneously. We test with 1.5 s headroom;
                # post-fix the exclusive lock serializes us, so subsequent
                # workers wait, see the .o, and load without re-entering.
                time.sleep(1.5)

                class _Compiled:
                    def export_to_c(self, object_file_path, function_name):
                        Path(object_file_path).write_bytes(b"placeholder-o")

                    def __call__(self, *a, **k):
                        pass

                return _Compiled()

            # Spin on the barrier so all N children enter the wrapper
            # within a few ms of each other. Bound the wait so a stuck
            # parent doesn't hang the test.
            deadline = time.time() + 60
            while not BARRIER.exists():
                if time.time() > deadline:
                    sys.exit("barrier timeout")
                time.sleep(0.01)

            _compile_stub("shared-cold-key")
            """
        )
    )

    env = {
        **os.environ,
        "QUACK_CACHE_DIR": str(cache_dir),
        "QUACK_CACHE_ENABLED": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [str(tmp_path), os.getenv("PYTHONPATH")])),
    }

    N = 8
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", "import child"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for _ in range(N)
    ]
    # Give all N children time to finish their imports and reach the barrier
    # spin-loop. A few seconds is plenty even for the slow cute imports;
    # children that haven't reached the barrier by the time we flip it will
    # just enter slightly later, which still tests the race we care about.
    import time as _time

    _time.sleep(5.0)
    barrier.touch()

    # Wait for all; collect output for diagnostics if anything failed.
    outputs = [(p.wait(timeout=120), p.stdout.read(), p.stderr.read()) for p in procs]
    for rc, out, err in outputs:
        assert rc == 0, (
            f"child subprocess exited non-zero ({rc})\n"
            f"stdout:\n{out.decode(errors='replace')}\n"
            f"stderr:\n{err.decode(errors='replace')}"
        )

    markers = list(marker_dir.glob("compile_*.marker"))
    assert len(markers) == 1, (
        f"expected exactly 1 compile invocation across {N} racing processes "
        f"(lock-before-compile should serialize), saw {len(markers)}: {markers!r}"
    )


def _compile_stub(key):
    from pathlib import Path

    class _Compiled:
        def export_to_c(self, object_file_path, function_name):
            Path(object_file_path).write_bytes(b"placeholder-o")

    return _Compiled()


def test_warm_load_marks_fingerprint_dir_in_use(tmp_path, monkeypatch):
    """A process that only reads a warm cache still bumps the fingerprint
    directory's mtime. A load adds no directory entries, so without the bump
    the directory keeps the mtime of its last compile, and CI's mtime-based
    prune (shared across runners) can delete a directory another run is
    reading."""
    import cutlass.cute as cute

    import quack.cache as cache_state
    from quack.cache import async_compile, jit

    monkeypatch.setattr(cache_state, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache_state, "CACHE_ENABLED", True)
    monkeypatch.setattr(async_compile, "_active_pool", None)  # compile right here
    # The .o written below is a placeholder; loading it returns a stub.
    monkeypatch.setattr(cute.runtime, "load_module", lambda path, enable_tvm_ffi=True: {"func": 1})

    cached = jit.jit_cache(_compile_stub)
    cached("k")  # cold: compile + export
    fingerprint_dir = tmp_path / jit._compute_source_fingerprint()
    assert any(fingerprint_dir.glob("*.o"))

    # A later process: nothing in memory, directory last modified a week ago.
    cached.cache_clear()
    jit._mark_in_use.cache_clear()
    week_ago = fingerprint_dir.stat().st_mtime - 8 * 86400
    os.utime(fingerprint_dir, (week_ago, week_ago))

    assert cached("k") == 1  # warm load, no new directory entries
    assert fingerprint_dir.stat().st_mtime > week_ago + 7 * 86400


# ---------------------------------------------------------------------------
# R4: register_fake schema-split is auto-derived from the eager signature
# ---------------------------------------------------------------------------


def test_merge_tensor_helper():
    """Shared ``Union[scalar, Tensor]`` schema-split merge."""
    from quack.gemm_interface import _merge_tensor

    assert _merge_tensor(1.0, None) == 1.0
    assert _merge_tensor(1.0, "T") == "T"  # non-None tensor_value wins
    assert _merge_tensor(None, "T") == "T"
    assert _merge_tensor(None, None) is None  # both None → stay None


# ---------------------------------------------------------------------------
# Smoke: module imports / re-imports stay consistent
# ---------------------------------------------------------------------------


def test_gemm_compile_key_has_one_spelling(monkeypatch):
    """One kernel, one disk key. ``rounding_mode`` reaches the plan builder as
    the RoundingMode enum from eager callers and as a plain int from the
    torch custom op. The two are equal, so they share an in-memory entry, but
    they pickle differently: the same kernel was compiled and stored twice."""
    from quack.cache.jit import _key_to_hash

    import pytest
    import torch

    from quack.epilogue.library import linear
    from quack.gemm_config import GemmConfig
    import quack.gemm_runtime.host as host
    from quack.rounding import RoundingMode

    if not torch.cuda.is_available():
        pytest.skip("the plan builder reads the device capability")

    class _Seen(Exception):
        pass

    A = torch.randn(1, 256, 256, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(1, 256, 256, device="cuda", dtype=torch.bfloat16)
    D = torch.empty(1, 256, 256, device="cuda", dtype=torch.bfloat16)
    for pair in ((RoundingMode.RN, 0), (RoundingMode.RS, int(RoundingMode.RS))):
        keys = []

        def spy(*args, **kwargs):
            keys.append(_key_to_hash((args, tuple(sorted(kwargs.items())))))
            raise _Seen  # the key is all we need: no compile, no launch

        monkeypatch.setattr(host, "_compile_gemm_epi", spy)
        for mode in pair:
            monkeypatch.setattr(linear, "_plan_cache", {})
            monkeypatch.setattr(linear, "_call_cache", {})
            with pytest.raises(_Seen):
                linear(
                    A,
                    B.mT,
                    out={"D": D},
                    config=GemmConfig(
                        tile_m=128,
                        tile_n=128,
                        cluster_m=1,
                        pingpong=False,
                        is_dynamic_persistent=False,
                    ),
                    rounding_mode=mode,
                )
        assert keys[0] == keys[1]
