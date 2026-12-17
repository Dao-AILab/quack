"""CPU probes for the object protocol. The toy compiler exports one multiplier."""

import os
import shutil
import subprocess
import sys
import textwrap
from functools import wraps
from pathlib import Path

import pytest

import quack.cache as cache
from quack.cache import _worker, async_compile as ac, jit


class Scale:
    def __init__(self, value):
        self.value = value

    def __call__(self, x):
        return self.value * x

    def export_to_c(self, object_file_path, function_name):
        Path(object_file_path).write_text(str(self.value))


@pytest.fixture
def objects(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "CACHE_ENABLED", True)
    monkeypatch.setattr(ac, "_active_pool", None)
    monkeypatch.setattr(ac, "_fallbacks", [])
    monkeypatch.setattr(jit, "_load", lambda path: Scale(int(path.read_text())))
    return tmp_path


def test_factory_closures_are_memory_only(objects, monkeypatch):
    def make(scale):
        @jit.jit_cache
        def compile_scale():
            return Scale(scale)

        return compile_scale

    double, triple = make(2), make(3)
    assert double()(7) == 14
    assert triple()(7) == 21
    assert double()(8) == 16 and double.cache_info().hits == 1
    assert not list(objects.rglob("*.o"))

    # A pool must not try to import a factory-local function either.
    pool = ac.CompilePool(executor=object())
    monkeypatch.setattr(ac, "_active_pool", pool)
    with ac.pool_scope():
        assert make(5)()(7) == 35
    assert pool.n_submitted == 0 and not pool._jobs
    assert [f.reason for f in ac.drain_fallbacks()] == ["unshippable"]
    assert not list(objects.rglob("*.o"))


def test_module_and_keyword_identity(objects, monkeypatch):
    from types import ModuleType

    def make(name, bias, origin=__file__):
        module = ModuleType(name)
        module.__file__ = origin
        monkeypatch.setitem(sys.modules, name, module)

        def compile_scale(*args, **kwargs):
            return Scale(bias + (kwargs["axis"] if kwargs else -args[0][1]))

        compile_scale.__module__ = name
        compile_scale.__qualname__ = "compile_scale"
        module.compile_scale = jit.jit_cache(compile_scale)
        return module.compile_scale

    left, right = make("a", 10), make("b", 20)
    for _ in range(2):
        assert left(axis=2)(3) == 36
        assert left(("axis", 2))(3) == 24
        assert right(axis=2)(3) == 66
        left.cache_clear()
        right.cache_clear()
    # Same module and specialization as left, imported from a different tree.
    other = make("a", 30, str(objects / "other" / "a.py"))
    assert other(axis=2)(3) == 96
    assert len(list(objects.rglob("*.o"))) == 4


@jit.jit_cache
def _from_callable(get_value):
    return Scale(get_value())


def test_unpicklable_key_keeps_memory_cache(objects):
    _from_callable.cache_clear()

    def factor():
        return 7

    with pytest.warns(RuntimeWarning, match="cannot prepare object cache"):
        assert _from_callable(factor)(4) == 28
    assert _from_callable(factor)(5) == 35
    assert _from_callable.cache_info().hits == 1 and not list(objects.rglob("*.o"))


def test_strict_summary_does_not_merge_unkeyed_calls(monkeypatch):
    from types import SimpleNamespace
    from quack.testing import pytest_plugin as plugin

    calls = [ac.Fallback(None, "scale", "unshippable", "local class", s) for s in (2, 3)]
    monkeypatch.setattr(plugin, "_fallbacks_by_test", {"test_scale": calls})
    summary = []
    reporter = SimpleNamespace(
        write_sep=lambda sep, line, **kw: summary.append(line), write_line=lambda *a, **kw: None
    )
    config = SimpleNamespace(getoption=lambda *a, **kw: 4, option=SimpleNamespace(verbose=0))
    plugin.pytest_terminal_summary(reporter, 0, config)
    assert "2 kernels not compiled by the pool (5s in-process)" in summary[0]


def test_failed_repair_preserves_the_object(objects, monkeypatch):
    calls = []

    def fail(value):
        calls.append(value)
        raise RuntimeError("compiler failed")

    _scale.cache_clear()
    assert _scale(7)(4) == 28
    assert _scale(7)(5) == 35
    assert _scale.cache_info().hits == 1
    _scale.cache_clear()
    with monkeypatch.context() as m:

        def oom(path):
            raise RuntimeError("reader out of memory")

        m.setattr(jit, "_load", oom)
        m.setattr(sys.modules[__name__], "Scale", fail)
        with (
            pytest.warns(RuntimeWarning, match="reader out of memory"),
            pytest.raises(RuntimeError, match="compiler failed"),
        ):
            _scale(7)
    assert _scale(7)(4) == 28
    assert calls == [7] and _scale.cache_info().hits == 1


def test_mismatched_environment_cannot_publish(objects):
    import pickle

    path = objects / ("f" * 64) / "key.o"
    path.parent.mkdir()
    error = _worker.compile_artifact(
        path, __name__, "_scale", pickle.dumps(((3,), {})), (), Path(__file__).resolve()
    )
    assert "incompatible compile environment" in str(error)
    assert not path.exists()
    assert _scale(3)(4) == 12


@jit.jit_cache
def _scale(value):
    return Scale(value)


def _double_arg(fn):
    @wraps(fn)
    def wrapped(value):
        return fn(2 * value)

    return wrapped


@_double_arg
def _adjusted_scale(value):
    return Scale(value)


@pytest.mark.parametrize("foreign", [False, True])
def test_worker_resolves_exact_compiler(objects, monkeypatch, foreign):
    """The module name can refer to a decorated function or a competing checkout."""
    from concurrent.futures import Future
    from types import SimpleNamespace

    class InlineExecutor:
        def submit(self, worker, *args):
            future = Future()
            with monkeypatch.context() as m:
                if foreign:
                    other = SimpleNamespace(
                        __file__=str(objects / "foreign.py"), _adjusted_scale=_scale
                    )
                    m.setitem(sys.modules, __name__, other)
                future.set_result(worker(*args))
            return future

    pool = ac.CompilePool(executor=InlineExecutor())
    monkeypatch.setattr(ac, "_active_pool", pool)
    compile_alias = jit.jit_cache(_adjusted_scale)
    with ac.wait_pool():
        if foreign:
            with pytest.warns(RuntimeWarning, match="compiler origin"):
                assert compile_alias(4)(3) == 24
        else:
            assert compile_alias(4)(3) == 24
    assert pool.n_submitted == 1 and pool.stats()["failed"] == int(foreign)
    compile_alias.cache_clear()
    assert compile_alias(4)(3) == 24


def test_target_capacity_uses_latched_dsl_arch(monkeypatch):
    from cutlass.cutlass_dsl import CuTeDSL
    from quack.cute_dsl_utils import get_compile_target_capacity, _parse_arch_str

    actual = CuTeDSL._get_dsl().get_arch_enum().name
    monkeypatch.setattr(jit, "_device_guard", None)
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_90a" if actual != "sm_90a" else "sm_100a")
    get_compile_target_capacity.cache_clear()
    try:
        assert get_compile_target_capacity() == _parse_arch_str(actual)
        assert jit._device_guard is None
    finally:
        get_compile_target_capacity.cache_clear()


def test_offline_int4_packing_targets_hopper():
    code = textwrap.dedent("""
        import torch
        from quack.operand_transform.formats import repack as u
        from quack.cache import jit
        from quack.cute_dsl_utils import get_compile_target_capacity
        from quack.operand_transform.formats import W4_FORMATS

        assert get_compile_target_capacity() == (9, 0)
        assert jit._arch_env() == ("90", "sm_90a")
        q = torch.randint(0, 256, (128, 128), dtype=torch.uint8)
        sf = torch.ones(128, 2, dtype=torch.bfloat16)
        blob, _ = W4_FORMATS["int4"].prepare(q, sf)
        torch.testing.assert_close(blob, u.repack_int4_weight(q, s2f6=False))
    """)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", QUACK_ARCH="90")
    env.pop("CUTE_DSL_ARCH", None)
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)


def test_rejected_device_does_not_bind_guard(monkeypatch):
    import torch

    device = 0
    monkeypatch.setattr(jit, "_device_guard", None)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: [(9, 0), (10, 0)][i])
    with pytest.raises(RuntimeError, match="one GPU architecture"):
        jit._check_device(torch.device("cuda:1"))
    assert jit._device_guard is None
    device = 1
    jit._check_device(torch.device("cuda:1"))
    with pytest.raises(RuntimeError, match="one GPU architecture"):
        jit._check_device(torch.device("cuda:0"))


def test_explicit_cpu_target_never_initializes_cuda(objects, monkeypatch):
    import torch

    monkeypatch.setattr(jit, "_device_guard", None)
    monkeypatch.setattr(cache, "CACHE_ENABLED", False)
    monkeypatch.setenv("QUACK_ARCH", "90")
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_90a")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: pytest.fail("CUDA init"))
    assert jit.jit_cache(Scale)(5)(3) == 15


def test_missing_source_root_fails_before_scanning_package(tmp_path, monkeypatch):
    def unexpected_scan(*args):
        pytest.fail("missing source root triggered a full package scan")

    monkeypatch.setattr(jit, "_hash_source_dir", unexpected_scan)
    with pytest.raises(FileNotFoundError, match="Missing compile source directory"):
        jit._fingerprint((tmp_path / "missing",))


@pytest.mark.skipif(os.name != "posix", reason="POSIX surrogate-escaped filenames")
def test_non_utf8_source_paths(tmp_path):
    import hashlib

    def digest():
        h = hashlib.sha256()
        jit._hash_source_dir(h, tmp_path)
        return h.digest()

    sub = tmp_path / os.fsdecode(b"pkg-\xff")
    sub.mkdir()
    before = digest()
    (sub / os.fsdecode(b"file-\xfe.py")).write_text("X = 1")
    assert digest() != before


@pytest.mark.parametrize("other_arch", [(9, 0), (10, 0)])
def test_device_guard_on_memory_hit(monkeypatch, other_arch):
    import torch

    device = 0
    monkeypatch.setattr(jit, "_device_guard", None)
    monkeypatch.setattr(cache, "CACHE_ENABLED", False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: [(9, 0), other_arch][i])
    compile_scale = jit.jit_cache(Scale)
    assert compile_scale(3)(4) == 12
    if other_arch != (9, 0):
        with pytest.raises(RuntimeError, match="one GPU architecture"):
            jit._check_device(torch.device("cuda:1"))
    device = 1
    if other_arch == (9, 0):
        assert not jit._device_guard
        assert compile_scale(3)(5) == 15
    else:
        with pytest.raises(RuntimeError, match="one GPU architecture"):
            compile_scale(3)
        with pytest.raises(RuntimeError, match="one GPU architecture"):
            jit._arch_env.__wrapped__()


def test_progress_is_per_item(objects):
    replay = ac.Replay()
    pool = ac.CompilePool(executor=object())
    for n in range(25):
        path = objects / f"{n}.o"
        replay.defer(ac.Job(path, "scale"))
        path.write_text(str(n))
        assert replay.ready(pool) and not replay.exhausted
        assert jit._load(path)(3) == 3 * n
    for attempt in range(ac._MAX_REPEAT_DEFERRALS):
        replay.defer(ac.Job(objects / f"retry-{attempt}" / path.name, "scale"))
        assert replay.ready(pool)
    assert replay.exhausted


def test_failed_job_only_falls_back_for_its_own_path(objects, monkeypatch):
    from concurrent.futures import Future

    class Executor:
        def submit(self, worker, path, *args):
            self.path = path
            self.future = Future()
            return self.future

    executor = Executor()
    pool = ac.CompilePool(executor=executor)
    monkeypatch.setattr(ac, "_active_pool", pool)
    _scale.cache_clear()
    replay = ac.Replay()
    with replay.attempt(), pytest.raises(ac.CompilePending) as first:
        _scale(5)
    replay.defer(first.value.job)
    executor.future.set_result(_worker.WorkerError("worker failed"))
    assert not pool._jobs and replay.ready(pool)
    with replay.attempt(), pytest.raises(ac.CompilePending) as second:
        with pytest.warns(RuntimeWarning, match="worker failed"):
            assert _scale(5)(3) == 15
        _scale(6)
    replay.defer(second.value.job)
    executor.path.write_text("6")
    executor.future.set_result(None)
    assert replay.ready(pool)
    with replay.attempt():
        assert _scale(6)(3) == 18
    assert [f.reason for f in ac.drain_fallbacks()] == ["worker_failed"]
    assert pool.stats()["submitted"] == 2


@pytest.mark.parametrize("failure", ["bad_object", "worker", "exit"])
def test_replay_preserves_worker_failure_in_nested_scope(objects, monkeypatch, failure):
    from concurrent.futures import Future

    class Executor:
        def submit(self, worker, path, *args):
            self.path = path
            self.future = Future()
            return self.future

    executor = Executor()
    pool = ac.CompilePool(executor=executor)
    monkeypatch.setattr(ac, "_active_pool", pool)
    _scale.cache_clear()
    replay = ac.Replay()
    with replay.attempt(), ac.pool_scope(), pytest.raises(ac.CompilePending) as first:
        _scale(11)
    replay.defer(first.value.job)
    if failure == "bad_object":
        executor.path.parent.mkdir(parents=True, exist_ok=True)
        executor.path.write_text("unloadable")
        executor.future.set_result(None)
    elif failure == "exit":
        executor.future.set_exception(SystemExit(1))
    else:
        executor.future.set_result(_worker.WorkerError("worker failed"))
    assert replay.ready(pool)
    with replay.attempt(), ac.pool_scope(), pytest.warns(RuntimeWarning):
        try:
            assert _scale(11)(4) == 44
        except ac.CompilePending:
            pytest.fail("failed job was resubmitted")
    assert not list(replay.orphaned()) and pool.n_submitted == 1
    reason = "missing_object" if failure == "bad_object" else "worker_failed"
    assert [f.reason for f in ac.drain_fallbacks()] == [reason]


def test_suppressed_unpicklable_compile_is_reported(objects, monkeypatch):
    monkeypatch.setattr(ac, "_active_pool", ac.CompilePool(executor=object()))
    _from_callable.cache_clear()

    with ac.suppress_pool(), pytest.warns(RuntimeWarning, match="cannot prepare object cache"):
        assert _from_callable(lambda: 3)(4) == 12
    assert [f.reason for f in ac.drain_fallbacks()] == ["unshippable"]


@jit.jit_cache
def _logged_scale(value):
    with Path("builds").open("a") as log:
        print(os.getpid(), value, file=log)
    return Scale(value)


def _check_incompatible_forkserver():
    jit._load = lambda p: Scale(int(p.read_text()))
    pool = ac.activate(1)
    try:
        assert _logged_scale(3)(7) == 21
        assert _logged_scale(5)(7) == 35
        pid = os.getpid()
        builds = Path("builds").read_text().splitlines()
        assert builds == [f"{pid} 3", f"{pid} 5"], builds
        assert pool.n_submitted == 1  # Don't retry an incompatible pool on the next key.
        fallbacks = ac.drain_fallbacks()
        assert len(fallbacks) == 2
        assert all("incompatible compile environment" in f.detail for f in fallbacks), fallbacks
    finally:
        ac.deactivate()


@pytest.mark.long_running
def test_prestarted_incompatible_forkserver(tmp_path):
    """A server that already imported another checkout must decline before compiling (#225)."""
    from multiprocessing import get_all_start_methods

    if "forkserver" not in get_all_start_methods():
        pytest.skip("requires forkserver")

    package = Path(cache.__file__).resolve().parents[1]
    shutil.copytree(package, tmp_path / "quack", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "quack" / "foreign.py").touch()  # Different source fingerprint, same worker API.
    code = textwrap.dedent("""
        import sys
        from multiprocessing import forkserver

        # Start with the foreign checkout first on both sys.path and PYTHONPATH,
        # regardless of whether this CPython forwards sys.path to the server.
        forkserver.set_forkserver_preload(["quack.cache"])
        forkserver.ensure_running()
        sys.path.insert(0, sys.argv[1])
        from test_compile_artifacts import _check_incompatible_forkserver
        _check_incompatible_forkserver()
    """)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            filter(None, [str(tmp_path), str(Path(__file__).parent), os.getenv("PYTHONPATH")])
        ),
        CUDA_VISIBLE_DEVICES="",
        QUACK_ASYNC_COMPILE_START="forkserver",
        QUACK_CACHE_ENABLED="1",
        QUACK_CACHE_DIR=str(tmp_path / "objects"),
    )
    subprocess.run(
        [sys.executable, "-c", code, str(package.parent)],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=180,
    )


@pytest.mark.long_running
def test_extra_sources_and_dead_executor(tmp_path):
    """Use a fresh interpreter so no cached fingerprint or sidecar masks a mismatch."""
    source = tmp_path / "extra"
    source.mkdir()
    (source / "probe.py").write_text(
        textwrap.dedent("""
        from pathlib import Path
        from quack.cache import jit_cache

        class Scale:
            def __init__(self, value): self.value = value
            def __call__(self, x): return self.value * x
            def export_to_c(self, object_file_path, function_name):
                Path(object_file_path).write_text(str(self.value))

        @jit_cache
        def compile_scale(n): return Scale(n)
    """)
    )
    # A forkserver that implicitly prepends cwd would try this package, not
    # the package already imported by the submitter (#225).
    decoy = tmp_path / "decoy" / "quack"
    decoy.mkdir(parents=True)
    (decoy / "__init__.py").write_text('raise RuntimeError("wrong checkout")')
    code = textwrap.dedent("""
        import os, sys
        from pathlib import Path
        from concurrent.futures.process import BrokenProcessPool
        import quack.cache as cache
        from quack.cache import async_compile as ac, jit
        import probe

        os.chdir("decoy")
        jit._load = lambda p: probe.Scale(int(p.read_text()))
        pool = ac.activate(1)
        try:
            pool.prewarm()  # pytest_configure runs before collection registers roots
            cache.EXTRA_SOURCE_DIRS.append(Path(probe.__file__).parent)
            assert probe.compile_scale(3)(7) == 21
            assert jit._compute_source_fingerprint() != jit._fingerprint(())
            assert pool.stats()["done"] == 1 and not ac.drain_fallbacks()
            assert len(list((Path(cache.CACHE_DIR) / jit._compute_source_fingerprint()).glob("*.o"))) == 1
            # The forkserver also parents non-QuACK processes. Only our worker
            # should inherit the GPU-blind compiler settings.
            assert pool._executor.submit(os.getenv, "CUDA_VISIBLE_DEVICES").result() == ""
            if pool._method == "forkserver":
                from concurrent.futures import ProcessPoolExecutor
                from multiprocessing import get_context
                with ProcessPoolExecutor(1, mp_context=get_context("forkserver")) as other:
                    for var in ("CUDA_VISIBLE_DEVICES", "QUACK_ARCH", "CUTE_DSL_ARCH", "PYTHONPATH", "PYTHONSAFEPATH"):
                        assert other.submit(os.getenv, var).result() == os.getenv(var), var
            try:
                pool._executor.submit(os._exit, 1).result(timeout=60)
            except BrokenProcessPool:
                pass
            else:
                raise AssertionError("executor was not broken")
            assert probe.compile_scale(4)(7) == 28
            assert probe.compile_scale(5)(7) == 35
            assert [f.reason for f in ac.drain_fallbacks()] == ["worker_failed"] * 2
            assert not pool._jobs
            cache.EXTRA_SOURCE_DIRS.clear()
            try:
                probe.compile_scale(6)
            except RuntimeError as exc:
                assert "EXTRA_SOURCE_DIRS" in str(exc)
            else:
                raise AssertionError("a changed source list silently reused a stale fingerprint")
        finally:
            ac.deactivate()
    """)
    env = dict(os.environ, QUACK_CACHE_ENABLED="1", QUACK_CACHE_DIR=str(tmp_path / "objects"))
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(source), str(Path(cache.__file__).parents[2]), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
