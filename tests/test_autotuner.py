"""Autotuner policy tests run on CPU; the final section exercises real CUDA behavior."""

from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import partial
from threading import Event, Thread
from types import SimpleNamespace

import pytest
import torch

import quack.autotuner as at
from quack.autotuner import AutotuneConfig
from quack.bench.bench_utils import bench_cuda_graph_l2_rotate, do_bench
from quack.cache import async_compile as ac
from quack.cache.disk import FileLock


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    # A previous run's winner must never bypass the sweep under test.
    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("QUACK_CACHE_AUTOTUNING", raising=False)
    monkeypatch.delenv("QUACK_FORCE_CACHE_UPDATE", raising=False)


@pytest.fixture
def two_configs():
    return [AutotuneConfig(block=b) for b in (1, 2)]


def _once(fn, **kwargs):
    fn()
    return [1.0] * 3


@contextmanager
def _no_compile_pending():
    # The pytest plugin would swallow a synthetic deferral as a real compile request.
    try:
        yield
    except ac.CompilePending:
        pytest.fail("CompilePending escaped the autotuner")


# Keys and disk records


def test_autotune_config_supports_multi_kwarg_hash_and_equality():
    config_a = AutotuneConfig(block_m=128, num_warps=4)
    config_b = AutotuneConfig(block_m=128, num_warps=4)
    config_c = AutotuneConfig(block_m=64, num_warps=4)

    assert config_a == config_b
    assert hash(config_a) == hash(config_b)
    assert config_a != config_c

    timings = {config_a: 1.25, config_c: 2.5}
    assert timings[config_b] == 1.25
    assert len({config_a, config_b, config_c}) == 2


def test_tensor_kwargs_participate_in_key(two_configs):
    # Mod epilogues accept arbitrary operand names. Neither a synthetic
    # signature nor a change in the main input is needed to trigger a miss.
    def kernel(x, block, **operands):
        return x + operands["bias"]

    tuner = at.Autotuner(kernel, [], two_configs, do_bench=_once)
    x = torch.arange(8).view(2, 4)
    for bias in (torch.arange(4), torch.arange(2).view(2, 1)):
        torch.testing.assert_close(tuner(x, bias=bias), x + bias)
    assert len(tuner.cache) == 2


def test_tuning_results_go_to_their_own_cache_dir(two_configs, monkeypatch, tmp_path):
    """CI shares the kernel cache but must be able to keep tuning records per run."""

    def tune():
        tuner = at.Autotuner(torch_add, [], two_configs, do_bench=_once, cache_results=True)
        x = torch.arange(5)
        torch.testing.assert_close(tuner(x), x + 1)

    def torch_add(x, block):
        return x + 1

    kernels, tuning = tmp_path / "kernels", tmp_path / "tuning"
    monkeypatch.setenv("QUACK_CACHE_DIR", str(kernels))
    monkeypatch.delenv("QUACK_AUTOTUNE_CACHE_DIR", raising=False)
    tune()
    (first,) = kernels.glob("*/torch_add.autotune.json")
    digest = first.parent.name
    assert len(digest) == 64 and bytes.fromhex(digest).hex() == digest

    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tuning))
    tune()
    (second,) = tuning.glob("*/torch_add.autotune.json")
    assert first.read_text() == second.read_text()


def test_optional_scalar_keys_and_module_identity(two_configs, tmp_path):
    trials = []

    def timer(call, **kwargs):
        trials.append(1)
        return _once(call)

    def make(module, reverse):
        def kernel(x, mode=False, extra=False, *, block):
            if (block == 2) != (mode ^ reverse):
                raise at.ConfigRejected("wrong block for this mode")
            return x * block + int(extra)

        kernel.__module__ = module
        return at.Autotuner(
            kernel, ["mode", "extra"], two_configs, do_bench=timer, cache_results=True
        )

    x = torch.arange(5)
    for expected in (6, 0):
        trials.clear()
        f = make("a", False)
        torch.testing.assert_close(f(x, extra=True), x + 1)
        torch.testing.assert_close(f(x, mode=True), x * 2)
        torch.testing.assert_close(f(x, True), x * 2)
        assert len(f.cache) == 2
        torch.testing.assert_close(make("b", True)(x, mode=True), x)
        assert len(trials) == expected
    assert len(list(tmp_path.glob("*/kernel.autotune.json"))) == 3


@pytest.mark.parametrize("failure", ["read", "save", "invalid_root", "kernel"])
def test_tuning_filesystem_errors(two_configs, tmp_path, monkeypatch, failure):
    calls = []

    def kernel(x, block):
        calls.append(block)
        if failure == "kernel":
            raise OSError("kernel error")
        return x + 3

    def denied(*args, **kwargs):
        raise PermissionError("cache access denied")

    warning = f"cannot {failure}"
    if failure == "invalid_root":
        # POSIX reports ENOTDIR on read. Windows treats the record as missing
        # and reports the invalid directory when creating the lock instead.
        warning = "(?i)cannot (read|lock).*not-a-directory"
        root = tmp_path / "not-a-directory"
        root.touch()
        monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(root))
    elif failure == "read":
        monkeypatch.setattr(at.Path, "read_text", denied)
    elif failure == "save":
        monkeypatch.setattr(at, "atomic_output", denied)

    tuner = at.Autotuner(kernel, [], two_configs, do_bench=_once, cache_results=True)
    x = torch.arange(5)
    if failure == "kernel":
        with pytest.raises(OSError, match="kernel error"):
            tuner(x)
        assert not tuner.cache and calls == [1]
    else:
        with pytest.warns(RuntimeWarning, match=warning) as caught:
            torch.testing.assert_close(tuner(x), x + 3)
            torch.testing.assert_close(tuner(x), x + 3)
        assert len(caught) == 1 and calls == [1, 2, 1, 1]
    assert not list(tmp_path.rglob("*.json"))


def test_portable_tuning_record_names(two_configs, tmp_path):
    # Invalid Windows names must not become filenames or alias each other
    # when mapped to the same human-readable label.
    x = torch.arange(5)
    for name in ("<lambda>", "CON", "path/part", "kernel"):
        fn = lambda x, block: x + 1
        fn.__name__ = name
        for expected in (2, 0):
            trials = []

            def timer(call, **kwargs):
                trials.append(1)
                return _once(call)

            tuner = at.Autotuner(fn, [], two_configs, do_bench=timer, cache_results=True)
            torch.testing.assert_close(tuner(x), x + 1)
            assert len(trials) == expected
    assert len(list(tmp_path.glob("*/kernel.autotune.json"))) == 4


def _tune_in_process(rank, barrier, shared_trials):
    """Two independent tuners sharing only the disk cache, as in data parallel training."""
    from unittest.mock import patch

    configs = [AutotuneConfig(block=b) for b in (1, 2)]
    blocks = []

    def kernel(x, block):
        blocks.append(block)
        return x + block

    def bench(fn, **kwargs):
        fn()
        if x.numel() == 4:
            shared_trials[rank] += 1
        else:
            barrier.wait(timeout=30)  # different keys must be able to sweep concurrently
        return [float(3 - blocks[-1])] * 3  # block 2 wins

    # Both processes must see a cold key before either takes its lock. Merely
    # starting them together could pass even without locks on a busy runner.
    def synchronized_lock(*args, **kwargs):
        barrier.wait(timeout=60)
        return FileLock(*args, **kwargs)

    tuner = at.Autotuner(kernel, [], configs, do_bench=bench, cache_results=True)
    x = torch.arange(4)
    with patch.object(at, "FileLock", side_effect=synchronized_lock) as lock:
        torch.testing.assert_close(tuner(x), x + 2)
        lock.assert_called_once()

    blocks.clear()
    x = torch.arange(8 + rank)
    torch.testing.assert_close(tuner(x), x + 2)
    assert blocks == [1, 2, 2]


@pytest.mark.long_running
def test_processes_share_only_identical_cold_sweeps(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    trials = ctx.Array("i", 2)
    torch.multiprocessing.spawn(_tune_in_process, args=(ctx.Barrier(2), trials), nprocs=2)
    assert sorted(trials) == [0, 2]  # only one rank measured the shared key
    assert len(list(tmp_path.rglob("*.autotune.json"))) == 3


def test_disk_lock_timeout_and_forced_refresh(two_configs, tmp_path, monkeypatch):
    calls = []

    def kernel(x, block):
        calls.append(block)
        return x + 1

    def run():
        calls.clear()
        tuner = at.Autotuner(kernel, [], two_configs, do_bench=_once, cache_results=True)
        x = torch.arange(5)
        torch.testing.assert_close(tuner(x), x + 1)
        return list(calls)

    assert run() == [1, 2, 1]
    (record,) = tmp_path.rglob("*.autotune.json")
    monkeypatch.setattr(at, "_AUTOTUNE_LOCK_TIMEOUT_S", 0)
    with FileLock(record.with_suffix(".json.lock"), exclusive=True):
        assert run() == [1]  # warm readers don't need the writer's lock
        record.unlink()
        with pytest.warns(RuntimeWarning, match="Cannot lock"):
            assert run() == [1, 2, 1]
        assert not record.exists()  # a timed-out peer must not overwrite the owner's pick
        monkeypatch.setenv("QUACK_FORCE_CACHE_UPDATE", "1")
        assert run() == [1, 2, 1] and record.exists()


# Trial failures and memory pressure


@pytest.fixture(params=["callable", "graph"])
def make_tuner(request, monkeypatch, two_configs):
    """Run the same cache-policy checks through both timer paths, without a GPU.

    Each call builds a fresh in-memory cache sharing the same disk record.
    Block 1 is faster unless its trial fails or returns a nonfinite time.
    """

    def make(first=1.0):
        calls = []

        def kernel(x, block):
            calls.append(block)
            if block == 1 and isinstance(first, Exception):
                raise first
            return x * 2

        def timer(fn, **kwargs):
            fn()
            return [first if calls[-1] == 1 else 2.0] * 3

        def rotate(fn, args, kwargs, extra_kwargs, **kw):
            return timer(lambda: fn(*args[0], **kwargs[0], **extra_kwargs))

        bench = timer
        if request.param == "graph":
            monkeypatch.setattr(at, "bench_cuda_graph_l2_rotate", rotate)
            monkeypatch.setattr(at, "pick_l2_rotate_count", lambda *a, **kw: 2)
            bench = None
        tuner = at.Autotuner(kernel, [], two_configs, do_bench=bench, cache_results=True)
        return tuner, calls

    return make


class CUDADialectError(Exception):
    """CuTe DSL reports some allocation failures outside the torch allocator."""


@pytest.mark.parametrize(
    "first",
    [
        torch.OutOfMemoryError("trial"),
        RuntimeError("CUDA error: out of memory"),
        CUDADialectError("cudaErrorMemoryAllocation (error code: 2)\nCUDA out of memory error."),
        float("nan"),
    ],
    ids=["torch_oom", "runtime_oom", "dialect_oom", "nonfinite"],
)
def test_partial_sweep_is_process_local(make_tuner, tmp_path, first):
    x = torch.arange(4.0)
    tuner, calls = make_tuner(first)
    torch.testing.assert_close(tuner(x), x * 2)
    assert calls == [1, 2, 2] and tuner.best_config.kwargs["block"] == 2
    calls.clear()
    torch.testing.assert_close(tuner(x), x * 2)
    assert calls == [2]  # memory hit
    assert not list(tmp_path.rglob("*.json"))

    # Once the failure clears a fresh process should find and save the faster tile.
    tuner, calls = make_tuner()
    torch.testing.assert_close(tuner(x), x * 2)
    assert calls == [1, 2, 1]
    tuner, calls = make_tuner()
    torch.testing.assert_close(tuner(x), x * 2)
    assert calls == [1]  # disk hit


def test_rejected_config_does_not_prevent_disk_reuse(make_tuner):
    x = torch.arange(4.0)
    tuner, calls = make_tuner(at.ConfigRejected("unsupported tile"))
    torch.testing.assert_close(tuner(x), x * 2)
    assert calls == [1, 2, 2]
    tuner, calls = make_tuner()
    torch.testing.assert_close(tuner(x), x * 2)
    assert calls == [2]


def test_only_retimed_finalists_can_win(monkeypatch, tmp_path):
    """A short time must never beat the long-pass winner, even on disk reload."""
    configs = [AutotuneConfig(block=b) for b in range(8)]
    cutoffs = []
    retimed = []

    def kernel(x, block):
        return x * 2

    def rotate(fn, args, kwargs, extra_kwargs, warmup, rep, quantiles, early_exit_ms):
        block = extra_kwargs["block"]
        if warmup == 200.0:
            assert rep == 100.0 and early_exit_ms is None
            retimed.append(block)
            # Block 6 moves from fifth to first. Block 7's short timing is
            # lower than every long timing, but it's not a finalist.
            return [10.0 - block] * 3
        assert (warmup, rep) == (25.0, 50.0)
        cutoffs.append(early_exit_ms)
        if block == 0:
            raise at.ConfigRejected("unsupported tile")
        if block == 2:
            return None  # two slow probes
        return [{1: 2.0, 3: 1.0, 4: 1.5, 5: 2.1, 6: 2.2, 7: 2.3}[block]] * 3

    monkeypatch.setattr(at, "bench_cuda_graph_l2_rotate", rotate)
    monkeypatch.setattr(at, "pick_l2_rotate_count", lambda *a, **kw: 1)
    x = torch.arange(5)
    for _ in range(2):  # cold sweep, then disk hit in a fresh tuner
        tuner = at.Autotuner(kernel, [], configs, cache_results=True)
        torch.testing.assert_close(tuner(x), x * 2)
        assert tuner.best_config == configs[6]
        assert tuner.early_exits == [configs[2]]
        assert tuner.finalists == [configs[b] for b in (3, 4, 1, 5, 6)]
        assert set(tuner.configs_timings) == {*tuner.finalists, configs[7]}
        assert tuner.configs_timings[configs[6]] == [4.0] * 3
    assert cutoffs == [None, None, 4.5, 4.5, 2.5, 2.5, 2.5, 2.5]
    assert retimed == [3, 4, 1, 5, 6]
    assert len(list(tmp_path.rglob("*.autotune.json"))) == 1


@pytest.mark.parametrize("all_fail", [False, True])
def test_finalist_oom_cannot_promote_a_short_timing(monkeypatch, tmp_path, all_fail):
    configs = [AutotuneConfig(block=b) for b in range(1, 7)]
    x = torch.arange(5.0)

    def rotate(fn, args, kwargs, extra_kwargs, **kw):
        block = extra_kwargs["block"]
        torch.testing.assert_close(args[0][0], torch.arange(5.0))
        fn(*args[0], **extra_kwargs)
        if kw["warmup"] == 200.0 and (all_fail or block == 1):
            raise torch.OutOfMemoryError("finalist")
        return [float(block)] * 3

    monkeypatch.setattr(at, "bench_cuda_graph_l2_rotate", rotate)
    monkeypatch.setattr(at, "pick_l2_rotate_count", lambda *a, **kw: 1)
    tuner = at.Autotuner(lambda x, block: x.add_(1), [], configs, cache_results=True)
    if all_fail:
        with pytest.raises(at.TuningUnavailable):
            tuner(x)
        torch.testing.assert_close(x, torch.arange(5.0))
        assert not tuner.cache
    else:
        torch.testing.assert_close(tuner(x), torch.arange(5.0) + 1)
        assert tuner.best_config == configs[1]
        assert configs[0] not in tuner.configs_timings
    assert not list(tmp_path.rglob("*.autotune.json"))


def test_small_graph_space_goes_straight_to_long_timings(monkeypatch, two_configs):
    trials = []

    def rotate(fn, args, kwargs, extra_kwargs, **kw):
        trials.append((kw["warmup"], kw["rep"], kw["early_exit_ms"]))
        return [1.0] * 3

    monkeypatch.setattr(at, "bench_cuda_graph_l2_rotate", rotate)
    monkeypatch.setattr(at, "pick_l2_rotate_count", lambda *a, **kw: 1)
    tuner = at.Autotuner(lambda x, block: x + 1, [], two_configs)
    x = torch.arange(4.0)
    torch.testing.assert_close(tuner(x), x + 1)
    assert trials == [(200.0, 100.0, None)] * 2


def test_unexpected_error_aborts_sweep(make_tuner, tmp_path):
    tuner, calls = make_tuner(RuntimeError("unexpected"))
    with pytest.raises(RuntimeError, match="unexpected"):
        tuner(torch.arange(4.0))
    assert calls == [1] and not tuner.cache and not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize(
    "record",
    [
        "{",
        '{"configs_timings": [["unknown", [1, 1, 1]]], "finalists": null}',
        '{"configs_timings": [["block: 1", [Infinity, Infinity, Infinity]]], "finalists": null}',
        '{"configs_timings": [["block: 1", [1, 1, 1]]], "finalists": []}',
        '{"configs_timings": [["block: 1", [1, 1, 1]]], "finalists": ["block: 2"]}',
    ],
    ids=["truncated", "unknown_config", "nonfinite", "empty_finalists", "unmeasured_finalist"],
)
def test_invalid_disk_record_triggers_new_sweep(make_tuner, tmp_path, record):
    x = torch.arange(4.0)
    tuner, _ = make_tuner()
    torch.testing.assert_close(tuner(x), x * 2)
    (path,) = tmp_path.rglob("*.json")
    path.write_text(record)
    tuner, calls = make_tuner()
    torch.testing.assert_close(tuner(x), x * 2)
    assert calls == [1, 2, 1]


def test_total_oom_never_launches_unmeasured_winner(two_configs, tmp_path):
    x = torch.arange(5.0)

    def kernel(x, block):
        x.add_(1)
        if block:
            raise torch.OutOfMemoryError("trial")
        return x

    tuner = at.Autotuner(kernel, [], two_configs, do_bench=_once, cache_results=True)
    with pytest.raises(at.TuningUnavailable):
        tuner(x)
    torch.testing.assert_close(x, torch.arange(5.0))
    assert not tuner.cache
    tuner.fallback = AutotuneConfig(block=0)
    torch.testing.assert_close(tuner(x), torch.arange(5.0) + 1)
    assert list(tuner.cache.values()) == [tuner.fallback]
    assert not list(tmp_path.rglob("*.json"))


def test_clone_oom_fallback_is_process_local(two_configs, monkeypatch, tmp_path):
    events = []
    clone = at.clone_l2_rotate_inputs

    def limited(*args, **kwargs):
        events.append("clone")
        if len(events) == 1:
            raise torch.OutOfMemoryError("inputs")
        return clone(*args, **kwargs)

    monkeypatch.setattr(at, "clone_l2_rotate_inputs", limited)
    monkeypatch.setattr(at, "_gpu_warmup", lambda: events.append("warmup"))

    def fresh():
        return at.Autotuner(
            lambda x, block: x.add_(1),
            [],
            two_configs,
            do_bench=_once,
            cache_results=True,
            fallback=AutotuneConfig(block=0),
        )

    tuner = fresh()
    x = torch.zeros(4, device="cuda" if torch.cuda.is_available() else "cpu")
    for i in (1, 2):
        torch.testing.assert_close(tuner(x), torch.full_like(x, i))
    assert events == ["clone"] and not list(tmp_path.rglob("*.json"))
    assert tuner.resolve((x,), {}) is tuner.fallback
    # A fresh tuner sharing the same disk cache must measure, not inherit the fallback.
    other = fresh()
    torch.testing.assert_close(other(x), torch.full_like(x, 3))
    assert events == ["clone", "clone"] + (["warmup"] if x.is_cuda else [])
    assert other.best_config in two_configs and list(tmp_path.rglob("*.json"))
    assert tuner.resolve((x,), {}) is tuner.fallback


def test_reduced_rotation_clones_once_without_persisting(two_configs, monkeypatch, tmp_path):
    sizes = []
    clone = at.clone_l2_rotate_inputs

    def limited(args, kwargs, n, **kw):
        sizes.append(n)
        if n > 1:
            raise torch.OutOfMemoryError("rotation")
        return clone(args, kwargs, n, **kw)

    def rotate(fn, args, kwargs, extra_kwargs, **kw):
        assert len(args) == 1
        torch.testing.assert_close(args[0][0], torch.arange(5.0))
        return _once(lambda: fn(*args[0], **kwargs[0], **extra_kwargs))

    monkeypatch.setattr(at, "clone_l2_rotate_inputs", limited)
    monkeypatch.setattr(at, "pick_l2_rotate_count", lambda *a, **kw: 4)
    monkeypatch.setattr(at, "bench_cuda_graph_l2_rotate", rotate)
    tuner = at.Autotuner(lambda acc, block: acc.add_(1), [], two_configs, cache_results=True)
    torch.testing.assert_close(tuner(torch.arange(5.0)), torch.arange(5.0) + 1)
    assert sizes == [4, 1] and not list(tmp_path.rglob("*.json"))


# Trial isolation and concurrent callers


@pytest.mark.parametrize("restore", [False, True])
def test_private_trials_preserve_aliases_and_reset_after_deferral(
    two_configs, monkeypatch, restore
):
    monkeypatch.setattr(ac, "_active_pool", SimpleNamespace(poll=lambda job: ("retry", None)))
    original = torch.arange(24.0).reshape(4, 6)
    view = original[:, 1::2]
    initial = original.clone()
    calls = []

    def kernel(x, *, acc, block):
        assert x.untyped_storage().data_ptr() == acc.untyped_storage().data_ptr()
        assert acc.stride() == view.stride() and acc.storage_offset() == view.storage_offset()
        calls.append((block, acc is view))
        torch.testing.assert_close(x, initial)
        acc.add_(1)
        if len(calls) == 1:
            raise ac.CompilePending("a" * 64, "after_write")

    def bench(fn, **kwargs):
        fn()
        if restore:
            fn()  # restore_value resets every invocation, not just every config
        return [float(calls[-1][0])] * 3

    tuner = at.Autotuner(
        kernel, [], two_configs, do_bench=bench, restore_value=["acc"] if restore else None
    )
    with _no_compile_pending():
        assert tuner.resolve((original,), {"acc": view}) == two_configs[0]
    assert calls[0] == (1, False) and calls[1] == (2, False) and calls[-1] == (1, False)
    torch.testing.assert_close(original, initial)
    tuner(original, acc=view)
    assert sum(real for _, real in calls) == 1
    initial[:, 1::2].add_(1)
    torch.testing.assert_close(original, initial)


def test_nested_tuning_keeps_each_sweeps_inputs(two_configs):
    visited = []

    def kernel(x, block):
        visited.append((x.numel(), block))
        if x.numel() == 3 and block == 1:
            for n in (1, 2):  # warm and cold reentry on the same tuner
                inner = torch.arange(n)
                torch.testing.assert_close(tuner(inner), inner + 1)
        return x + 1

    tuner = at.Autotuner(kernel, [], two_configs, do_bench=_once)
    tuner(torch.zeros(1, dtype=torch.long))
    x = torch.arange(3)
    torch.testing.assert_close(tuner(x), x + 1)
    assert [b for n, b in visited if n == 3] == [1, 2, 1]
    assert len(tuner.cache) == 3


@pytest.mark.parametrize("same_key", [True, False], ids=["same_key", "different_keys"])
def test_concurrent_sweeps_do_not_interleave(two_configs, same_key):
    """The second caller must reuse the first decision or run a separate, complete sweep."""

    in_first, release, started = Event(), Event(), Event()
    measured = []
    a = torch.zeros(5)
    b = torch.ones(5 if same_key else 6)

    def kernel(x, block):
        if x is not a and x is not b:  # private trial, not the real launch
            measured.append((x[0].item(), block))
            if not in_first.is_set():
                in_first.set()
                assert release.wait(10)
        return x.add_(1)

    tuner = at.Autotuner(kernel, [], two_configs, do_bench=_once)

    def run_second():
        started.set()
        return tuner(b)

    with ThreadPoolExecutor(2) as threads:
        first = threads.submit(tuner, a)
        assert in_first.wait(10)
        try:
            second = threads.submit(run_second)
            assert started.wait(10)
            # An unprotected second sweep could finish before the first resumes.
            assert not wait([second], timeout=0.2).done
        finally:
            release.set()
        torch.testing.assert_close(first.result(), torch.ones_like(a))
        torch.testing.assert_close(second.result(), torch.full_like(b, 2))
    assert measured == [(0, 1), (0, 2)] + ([] if same_key else [(1, 1), (1, 2)])


# Deferred compilation


def test_autotune_bench_loop_defers_and_retries(two_configs, monkeypatch):
    """Run ready work while a cold candidate is pending, then retry it once."""
    polls = []
    order = []

    def poll(job):
        polls.append(job.sha)
        return ("pending" if len(polls) == 1 else "retry"), None

    monkeypatch.setattr(ac, "_active_pool", SimpleNamespace(poll=poll))

    def kernel(x, block):
        order.append(block)
        if len(order) == 1:
            raise ac.CompilePending("f" * 64, "fake._compile_kernel")
        return x + 1

    def bench(fn, **kwargs):
        fn()
        return [float(order[-1])] * 3

    tuner = at.Autotuner(kernel, [], two_configs, do_bench=bench)
    x = torch.arange(4)
    with _no_compile_pending():
        torch.testing.assert_close(tuner(x), x + 1)
    assert order == [1, 2, 1, 1]  # defer, ready, retry, real launch with winner
    assert polls == ["f" * 64] * 2
    assert tuner.configs_timings == {cfg: [float(i)] * 3 for i, cfg in enumerate(two_configs, 1)}
    assert tuner.best_config == two_configs[0]


@pytest.mark.parametrize("ready_late", [False, True], ids=["wedged", "ready_late"])
def test_autotune_wedged_pool_falls_back_in_process(two_configs, monkeypatch, tmp_path, ready_late):
    """A slow neighbor crosses the deadline. Only a still-pending job goes
    local, and only for that artifact, not for the whole candidate."""
    now = 0.0
    pool = ac.CompilePool(executor=object())
    monkeypatch.setattr(ac, "_active_pool", pool)
    monkeypatch.setattr(ac, "time", SimpleNamespace(monotonic=lambda: now))
    path = tmp_path / "late.o"
    attempts = []

    def kernel(x, block):
        nonlocal now
        assert ac.get_active_pool() is pool
        attempts.append(block)
        if len(attempts) == 1:
            job = ac.Job(path, "fake._compile_kernel", future=Future())
            raise ac.CompilePending(job.sha, job.qualname, job=job)
        if block == 2:
            now += ac._JOB_TIMEOUT + 1
            if ready_late:
                path.write_bytes(b"ready")
        elif len(attempts) == 3:
            fallback = ac.offload(path, kernel, (), {})
            assert (fallback is None) == ready_late
        return x + 1

    def bench(fn, **kwargs):
        fn()
        # The deferred candidate wins, independent of completion order.
        return [float(attempts[-1])] * 3

    tuner = at.Autotuner(kernel, [], two_configs, do_bench=bench)
    x = torch.arange(4)
    with _no_compile_pending():
        torch.testing.assert_close(tuner(x), x + 1)
    assert attempts == [1, 2, 1, 1]
    assert set(tuner.configs_timings) == set(two_configs)


# CUDA integration: RNG, checkpointing, graph capture, and device selection


@requires_cuda
@pytest.mark.parametrize("device_index", [0, 1])
def test_gpu_warmup_preserves_rng(device_index):
    if device_index >= torch.cuda.device_count():
        pytest.skip("The nondefault-device case requires two visible GPUs")
    device = torch.device("cuda", device_index)
    devices = list(range(torch.cuda.device_count()))
    with torch.cuda.device(device), torch.random.fork_rng(devices=devices):
        torch.cuda.manual_seed_all(123)
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all()
        reference_generator = torch.Generator(device=device)
        reference_generator.set_state(cuda_rng[device_index])
        expected = torch.randn(64, device=device, generator=reference_generator)

        at._gpu_warmup(duration_ms=2)

        assert torch.equal(torch.get_rng_state(), cpu_rng)
        for before, after in zip(cuda_rng, torch.cuda.get_rng_state_all()):
            assert torch.equal(before, after)
        torch.testing.assert_close(torch.randn(64, device=device), expected, rtol=0, atol=0)


@requires_cuda
def test_autotuning_does_not_pollute_selective_checkpoint_cache(two_configs):
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint,
        create_selective_checkpoint_contexts,
    )

    def matmul(a, b, block=0):
        return a @ b

    tuner = at.Autotuner(matmul, [], two_configs)
    saved_matmuls = []

    def policy(context, op, *args, **kwargs):
        if op == torch.ops.aten.mm.default:
            if not context.is_recompute:
                saved_matmuls.append(tuple(args[0].shape))
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    a = torch.randn(32, 32, device="cuda", requires_grad=True)
    b = torch.randn(32, 32, device="cuda", requires_grad=True)
    expected = a @ b
    expected_grads = torch.autograd.grad(expected.sum(), (a, b))
    actual = checkpoint(
        tuner,
        a,
        b,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(policy),
    )
    assert saved_matmuls == [(32, 32)]
    actual_grads = torch.autograd.grad(actual.sum(), (a, b))
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


@requires_cuda
def test_bench_capture_tolerates_cuda_calls_from_another_thread():
    """Autotuning can start inside a training loop whose DataLoader pin-memory thread keeps
    making CUDA calls. The timing graph capture must not make those calls fail."""

    x = torch.randn(1024, 1024, device="cuda")
    arg_sets = [(x, torch.full_like(x, float("nan"))) for _ in range(4)]
    # Handshake with the side thread once graph capture is actually open so its CUDA
    # calls are guaranteed to overlap capture. A free-running background loop misses the
    # ~1-2 ms capture window (vs ~150 ms of replay) and false-passes even in global mode.
    in_capture, worker_done = Event(), Event()
    captured = False
    errors = []

    def pin_and_copy():
        side = torch.cuda.Stream()
        in_capture.wait()
        if not captured:
            return
        try:
            host = torch.empty(1 << 20, dtype=torch.uint8).pin_memory()
            with torch.cuda.stream(side):
                host.to("cuda", non_blocking=True)
            side.synchronize()
        except Exception as e:  # reported by the main thread below
            errors.append(e)
        finally:
            worker_done.set()

    def fn(a, out):
        nonlocal captured
        if torch.cuda.is_current_stream_capturing() and not captured:
            captured = True
            in_capture.set()
            assert worker_done.wait(timeout=10.0), "side thread timed out during capture"
        return torch.mul(a, 2.0, out=out)

    worker = Thread(target=pin_and_copy)
    worker.start()
    try:
        ms = bench_cuda_graph_l2_rotate(fn, arg_sets, [{} for _ in arg_sets], warmup=1.0, rep=1.0)
    finally:
        in_capture.set()
        worker.join(timeout=10.0)
    assert captured, "bench_cuda_graph_l2_rotate never entered CUDA graph capture"
    assert not errors, f"the side thread failed during graph capture: {errors[0]}"
    for _, out in arg_sets:
        torch.testing.assert_close(out, x * 2)
    assert ms > 0


@requires_cuda
def test_autotune_sweep_enters_the_inputs_device(monkeypatch):
    """Pruning and benchmarking enter torch.cuda.device(inputs.device); disk-cache
    hits (without pruning) and CPU-only inputs do not switch CUDA devices."""

    monkeypatch.setattr(at, "_gpu_warmup", lambda: None)
    real_device, entered, inside = torch.cuda.device, [], []

    class _Spy(real_device):
        def __init__(self, device):
            entered.append(device)
            super().__init__(device)

        def __enter__(self):
            inside.append(True)
            return super().__enter__()

        def __exit__(self, *exc):
            inside.append(False)
            return super().__exit__(*exc)

    monkeypatch.setattr(torch.cuda, "device", _Spy)

    def kernel(x, block: int = 0):
        return x + block

    def bench(fn, quantiles=None, **kw):
        fn()
        benched.append(bool(inside) and inside[-1])
        return [1.0, 1.0, 1.0]

    pruned, benched = [], []

    def prune(configs, named_args, **kw):
        pruned.append(bool(inside) and inside[-1])
        return configs

    x = torch.ones(4, device="cuda")
    configs = [AutotuneConfig(block=b) for b in (0, 1)]
    tuner = at.Autotuner(
        kernel,
        key=[],
        configs=configs,
        prune_configs_by={"early_config_prune": prune},
        do_bench=bench,
        cache_results=True,
    )
    torch.testing.assert_close(tuner(x), x)
    assert entered == [x.device, x.device]
    assert pruned == [True] and benched == [True, True]

    # Disk-cache hit (no pruner): does not touch torch.cuda.device.
    entered.clear()
    cached_tuner = at.Autotuner(kernel, key=[], configs=configs, do_bench=bench, cache_results=True)
    torch.testing.assert_close(cached_tuner(x), x)
    assert entered == []

    # CPU-only inputs: does not touch torch.cuda.device.
    cpu_x = torch.ones(4)
    cpu_tuner = at.Autotuner(kernel, key=[], configs=configs, do_bench=bench)
    torch.testing.assert_close(cpu_tuner(cpu_x), cpu_x)
    assert entered == []


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two visible GPUs")
def test_autotune_and_bench_run_on_the_inputs_device(monkeypatch):
    """With inputs on cuda:1 and cuda:0 current, the default L2-cold CUDA-graph
    sweep (and bench_utils.do_bench directly) timed an empty graph on cuda:0 and
    picked an arbitrary config."""

    seen_prune, seen_warmup = [], []
    monkeypatch.setattr(
        at, "_gpu_warmup", lambda *a, **k: seen_warmup.append(torch.cuda.current_device())
    )

    def matmul_reps(a, b, reps: int = 1):
        out = a @ b
        for _ in range(reps - 1):
            out = a @ b
        return out

    def prune(configs, named_args, **kw):
        seen_prune.append(torch.cuda.current_device())
        return configs

    # Populate torch.cuda.graph.default_capture_stream on cuda:0 first (as any
    # earlier default CUDA-graph capture in the process would): without an
    # explicit per-device stream, a later capture on cuda:1 switches back to
    # cuda:0 and fails or times an empty graph.
    a0 = torch.randn(64, 64, device="cuda:0", dtype=torch.bfloat16)
    _ = a0 @ a0
    with torch.cuda.device(0):
        g0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g0):
            _ = a0 @ a0

    a = torch.randn(512, 512, device="cuda:1", dtype=torch.bfloat16)
    b = torch.randn(512, 512, device="cuda:1", dtype=torch.bfloat16)
    ref = a @ b
    slow_cfg, fast_cfg = AutotuneConfig(reps=20), AutotuneConfig(reps=1)
    tuner = at.Autotuner(
        matmul_reps,
        key=[],
        configs=[slow_cfg, fast_cfg],
        prune_configs_by={"early_config_prune": prune},
    )
    with torch.cuda.device(0):
        out = tuner(a, b)
        assert torch.cuda.current_device() == 0  # restored after the sweep
        ms_from_dev0 = do_bench(partial(matmul_reps, a, b, reps=20), warmup=5.0, rep=20.0)
        assert torch.cuda.current_device() == 0
    with torch.cuda.device(1):
        ms_from_dev1 = do_bench(partial(matmul_reps, a, b, reps=20), warmup=5.0, rep=20.0)

    torch.testing.assert_close(out, ref)
    assert seen_prune == [1] and seen_warmup == [1]
    assert tuner.best_config == fast_cfg
    slow_ms, fast_ms = tuner.configs_timings[slow_cfg][0], tuner.configs_timings[fast_cfg][0]
    assert fast_ms > 1e-3 and slow_ms > 3.0 * fast_ms
    assert ms_from_dev0 > 0.5 * ms_from_dev1


def test_pick_l2_rotate_count_scales_down_for_large_inputs(monkeypatch):
    """One private set is enough once it covers the L2 target."""
    from quack.bench.bench_utils import pick_l2_rotate_count

    # Use small CPU tensors and a fixed memory budget, independent of GPU load.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("quack.bench.bench_utils._rotation_budget", lambda _: (1024, 6144))
    big = torch.empty(3 * 1024, dtype=torch.uint8)
    assert pick_l2_rotate_count((big,), {}) == 1
    assert pick_l2_rotate_count((big,), {}, min_buffers=2) == 2
    assert pick_l2_rotate_count((big,), {}, min_buffers=4) == 2  # limited by memory
    assert pick_l2_rotate_count((torch.empty(512, dtype=torch.float32),), {}) == 2
    assert pick_l2_rotate_count((torch.empty(1),), {}, max_buffers=16) == 16


@requires_cuda
@pytest.mark.parametrize("second_ms", [3.0, 4.0], ids=["transient", "confirmed"])
def test_graph_early_exit_requires_two_slow_probes(monkeypatch, second_ms):
    # Control just the eager probes: graph capture, replay, and output are real.
    probes = iter([4.0, second_ms])
    elapsed = torch.cuda.Event.elapsed_time
    captured = False

    def timed(start, end):
        return elapsed(start, end) if captured else next(probes)

    def op(x, out):
        nonlocal captured
        captured |= torch.cuda.is_current_stream_capturing()
        return torch.add(x, 1, out=out)

    monkeypatch.setattr(torch.cuda.Event, "elapsed_time", timed)
    x = torch.arange(16, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    ms = bench_cuda_graph_l2_rotate(op, [(x, out)], [{}], warmup=1, rep=1, early_exit_ms=3.0)
    assert not list(probes)
    assert captured == (second_ms <= 3.0)
    assert (ms is None) == (not captured)
    torch.testing.assert_close(out, x + 1)


@requires_cuda
def test_bench_cuda_graph_l2_rotate_respects_rep_budget(monkeypatch):
    """One warmup and one timed replay suffice when a call exceeds the budget."""
    x = torch.arange(64, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    replay = torch.cuda.CUDAGraph.replay
    replays = []

    def spy(graph):
        replays.append(True)
        return replay(graph)

    def elapsed_ms(start, end):
        # Distinguish probe and replay times without depending on GPU speed.
        return 3.0 if replays else 4.0

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", spy)
    monkeypatch.setattr(torch.cuda.Event, "elapsed_time", elapsed_ms)
    ms = bench_cuda_graph_l2_rotate(
        lambda x, out: torch.add(x, 1, out=out), [(x, out)], [{}], warmup=1.0, rep=1.0
    )
    torch.testing.assert_close(out, x + 1)
    assert len(replays) == 2
    assert ms == 3.0  # report the timed graph, not the eager probe
