# Copyright (c) 2026, Tri Dao.
"""Unit tests for ``quack.cache``.

These are deliberately *small and synchronous*: they exercise the package's
mutable-state plumbing without launching real CuTe kernels, so they catch
import-order, mutation-visibility, and exception-propagation regressions
fast.
"""

from __future__ import annotations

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


def test_fingerprint_canonicalizes_arch_env(monkeypatch):
    """Async workers pin the arch env the parent left unset; the effective
    compile target and dispatch arch are the same, so the fingerprint is."""
    import cutlass

    from quack.cache.jit import _compute_source_fingerprint

    target = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()

    def fingerprint(**env):
        for name in ("CUTE_DSL_ARCH", "QUACK_ARCH"):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        _compute_source_fingerprint.cache_clear()
        return _compute_source_fingerprint()

    try:
        physical = fingerprint()
        pinned = fingerprint(CUTE_DSL_ARCH=str(target), QUACK_ARCH=f"{target.major}{target.minor}")
        assert pinned == physical
        proxy = "100" if target.major == 12 else "120"
        assert fingerprint(QUACK_ARCH=proxy) == fingerprint(QUACK_ARCH=f"sm_{proxy}")
        assert fingerprint(QUACK_ARCH=proxy) != physical
        # CUTE_DSL_ARCH without QUACK_ARCH still hashes the physical GPU as
        # dispatch arch, so B200 and B300 sharing CUTE_DSL_ARCH=sm_100f do not
        # collide and agree with _detect_arch_env().
        import torch

        from quack.cache.async_compile import _detect_arch_env

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (10, 0))
        fp_b200 = fingerprint(CUTE_DSL_ARCH=str(target))
        assert _detect_arch_env() == ("100", str(target))
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (10, 3))
        fp_b300 = fingerprint(CUTE_DSL_ARCH=str(target))
        assert _detect_arch_env() == ("103", str(target))
        assert fp_b200 != fp_b300
        assert fp_b300 == fingerprint(CUTE_DSL_ARCH=str(target), QUACK_ARCH="103")
    finally:
        _compute_source_fingerprint.cache_clear()


def test_fingerprint_cpu_only_quack_arch_matches_async_worker():
    """On a GPU-less host with QUACK_ARCH set and CUTE_DSL_ARCH unset,
    the DSL singleton latches to QUACK_ARCH immediately (before any executor is
    built), so synchronous compiles, parent fingerprints, and async workers agree."""
    import subprocess
    import sys

    code = (
        "import os, cutlass\n"
        "from quack.cache.async_compile import _detect_arch_env, _make_executor, _pool_initializer\n"
        "from quack.cache.jit import _compute_source_fingerprint\n"
        "fp_before = _compute_source_fingerprint()\n"
        "target_before = str(cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum())\n"
        "assert target_before == 'sm_107a', target_before\n"
        "ex = _make_executor(1, start_method='spawn')\n"
        "try:\n"
        "    parent_target = str(cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum())\n"
        "    fp_parent = _compute_source_fingerprint()\n"
        "    assert parent_target == 'sm_107a', parent_target\n"
        "    assert fp_parent == fp_before\n"
        "    # Worker computes fingerprint after _pool_initializer(*_detect_arch_env())\n"
        "    _pool_initializer(*_detect_arch_env())\n"
        "    assert _compute_source_fingerprint() == fp_parent\n"
        "finally:\n"
        "    ex.shutdown(wait=False, cancel_futures=True)\n"
        "print('cpu-only-fp-ok')\n"
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["QUACK_ARCH"] = "107"
    env.pop("CUTE_DSL_ARCH", None)
    res = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
    )
    assert res.returncode == 0 and "cpu-only-fp-ok" in res.stdout, res.stderr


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
    }

    N = 8
    procs = [
        subprocess.Popen(
            [sys.executable, str(child_script)],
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


def test_warm_load_marks_fingerprint_dir_in_use(tmp_path, monkeypatch):
    """A process that only reads a warm cache still bumps the fingerprint
    directory's mtime. A load adds no directory entries, so without the bump
    the directory keeps the mtime of its last compile, and CI's mtime-based
    prune (shared across runners) can delete a directory another run is
    reading."""
    from pathlib import Path

    import cutlass.cute as cute

    import quack.cache as cache_state
    from quack.cache import async_compile, jit

    monkeypatch.setattr(cache_state, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache_state, "CACHE_ENABLED", True)
    monkeypatch.setattr(async_compile, "_active_pool", None)  # compile right here
    # The .o written below is a placeholder; loading it returns a stub.
    monkeypatch.setattr(cute.runtime, "load_module", lambda path, enable_tvm_ffi=True: {"func": 1})

    class _Compiled:
        def export_to_c(self, object_file_path, function_name):
            Path(object_file_path).write_bytes(b"placeholder-o")

    @jit.jit_cache
    def _compile_stub(key):
        return _Compiled()

    _compile_stub("k")  # cold: compile + export
    fingerprint_dir = tmp_path / jit._compute_source_fingerprint()
    assert any(fingerprint_dir.glob("*.o"))

    # A later process: nothing in memory, directory last modified a week ago.
    _compile_stub.cache_clear()
    jit._mark_in_use.cache_clear()
    week_ago = fingerprint_dir.stat().st_mtime - 8 * 86400
    os.utime(fingerprint_dir, (week_ago, week_ago))

    assert _compile_stub("k") == 1  # warm load, no new directory entries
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
    import pickle

    import pytest
    import torch

    import quack.gemm as G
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
            keys.append(pickle.dumps((args, kwargs)))
            raise _Seen  # the key is all we need: no compile, no launch

        monkeypatch.setattr(host, "_compile_gemm_epi", spy)
        for mode in pair:
            monkeypatch.setattr(G, "_gemm_plan_cache", {})
            with pytest.raises(_Seen):
                G.gemm(
                    A,
                    B,
                    D,
                    None,
                    None,
                    tile_M=128,
                    tile_N=128,
                    cluster_M=1,
                    cluster_N=1,
                    rounding_mode=mode,
                )
        assert keys[0] == keys[1]
