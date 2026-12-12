import pytest
import torch

import quack.autotuner as at
from quack.autotuner import AutotuneConfig, _gpu_warmup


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


def test_tuning_results_go_to_their_own_cache_dir(monkeypatch, tmp_path):
    """Tuning results land under QUACK_AUTOTUNE_CACHE_DIR when it is set,
    else under QUACK_CACHE_DIR. CI shares the kernel cache (QUACK_CACHE_DIR)
    between machines but keeps tuning results per run: they are written
    without the kernel cache's per-key locks, by renaming over existing files,
    which concurrent readers on shared storage can see as missing."""

    def tune():
        configs = [AutotuneConfig(block=b) for b in (1, 2)]
        tuner = at.Autotuner(torch_add, [], configs, do_bench=_once, cache_results=True)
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


@pytest.fixture
def two_configs(monkeypatch, tmp_path):
    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("QUACK_FORCE_CACHE_UPDATE", raising=False)
    monkeypatch.setattr(at, "_gpu_warmup", lambda: None)
    return [AutotuneConfig(block=b) for b in (1, 2)]


def _once(fn, **kwargs):
    fn()
    return [1.0] * 3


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


@pytest.mark.parametrize("restore", [False, True])
def test_private_trials_preserve_aliases_and_reset_after_deferral(
    two_configs, monkeypatch, restore
):
    from quack.cache import async_compile as ac

    class Pool:
        def poll(self, sha):
            return "done", None

    monkeypatch.setattr(ac, "_active_pool", Pool())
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
    from concurrent.futures import ThreadPoolExecutor, wait
    from threading import Event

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


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize(
    "failure", ["oom", "runtime_oom", "dialect_oom", "nonfinite", "reject", "bug"]
)
def test_trial_outcome_controls_disk_reuse(two_configs, tmp_path, monkeypatch, graph, failure):
    # CuTe DSL reports some allocation failures outside the torch allocator.
    class CUDADialectError(Exception):
        pass

    calls = []
    x = torch.arange(4.0)

    def kernel(x, block):
        calls.append(block)
        if block == 1:
            if failure == "oom":
                raise torch.OutOfMemoryError("trial")
            if failure == "runtime_oom":
                raise RuntimeError("CUDA error: out of memory")
            if failure == "dialect_oom":
                raise CUDADialectError(
                    "cudaErrorMemoryAllocation (error code: 2)\nCUDA out of memory error."
                )
            if failure == "reject":
                raise at.ConfigRejected("unsupported tile")
            if failure == "bug":
                raise RuntimeError("unexpected")
        return x * 2

    def timer(fn, **kwargs):
        fn()
        if failure == "nonfinite" and calls[-1] == 1:
            return [float("nan")] * 3
        return [float(calls[-1])] * 3  # block 1 wins when memory is available

    def rotate(fn, args, kwargs, extra_kwargs, **kw):
        return timer(lambda: fn(*args[0], **kwargs[0], **extra_kwargs))

    monkeypatch.setattr(at, "bench_cuda_graph_l2_rotate", rotate)
    monkeypatch.setattr(at, "pick_l2_rotate_count", lambda *a, **kw: 2)

    def fresh():
        return at.Autotuner(
            kernel, [], two_configs, do_bench=None if graph else timer, cache_results=True
        )

    tuner = fresh()
    if failure == "bug":
        with pytest.raises(RuntimeError, match="unexpected"):
            tuner(x)
        assert not tuner.cache and not list(tmp_path.rglob("*.json"))
        return
    torch.testing.assert_close(tuner(x), x * 2)
    assert calls == [1, 2, 2] and tuner.best_config == two_configs[1]
    calls.clear()
    if failure != "reject":
        # A partial sweep is usable locally, but must not pin the slower
        # config in another process once the transient failure clears.
        assert not list(tmp_path.rglob("*.json"))
        failure = None
        torch.testing.assert_close(tuner(x), x * 2)
        assert calls == [2]
        calls.clear()
        torch.testing.assert_close(fresh()(x), x * 2)
        assert calls == [1, 2, 1]
        calls.clear()
        torch.testing.assert_close(fresh()(x), x * 2)
        assert calls == [1]
        return

    # An explicit rejection is permanent. A corrupt record is not a hit.
    torch.testing.assert_close(fresh()(x), x * 2)
    assert calls == [2]
    record = next(tmp_path.rglob("*.json"))
    record.write_text('{"configs_timings": [["block: 1", [Infinity, Infinity, Infinity]]]}')
    calls.clear()
    torch.testing.assert_close(fresh()(x), x * 2)
    assert calls == [1, 2, 2]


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
    tuner.fallback = AutotuneConfig(block=0)
    torch.testing.assert_close(tuner(x), torch.arange(5.0) + 1)
    assert not tuner.cache and not list(tmp_path.rglob("*.json"))


def test_clone_oom_backs_off_before_warmup(two_configs, monkeypatch, tmp_path):
    from types import SimpleNamespace

    now = 100.0
    monkeypatch.setattr(at, "time", SimpleNamespace(monotonic=lambda: now))
    events = []
    clone = at.clone_l2_rotate_inputs

    def limited(*args, **kwargs):
        events.append("clone")
        if len(events) == 1:
            raise torch.OutOfMemoryError("inputs")
        return clone(*args, **kwargs)

    monkeypatch.setattr(at, "clone_l2_rotate_inputs", limited)
    monkeypatch.setattr(at, "_gpu_warmup", lambda: events.append("warmup"))
    tuner = at.Autotuner(
        lambda x, block: x.add_(1),
        [],
        two_configs,
        do_bench=_once,
        cache_results=True,
        fallback=AutotuneConfig(block=0),
    )
    # The OOM is injected, so CPU-only builds can exercise the same retry path.
    x = torch.zeros(4, device="cuda" if torch.cuda.is_available() else "cpu")
    for i in (1, 2):
        torch.testing.assert_close(tuner(x), torch.full_like(x, i))
    assert events == ["clone"] and not tuner.cache and not list(tmp_path.rglob("*.json"))
    now += at._OOM_RETRY_S + 1
    torch.testing.assert_close(tuner(x), torch.full_like(x, 3))
    assert events == ["clone", "clone"] + (["warmup"] if x.is_cuda else [])
    assert tuner.cache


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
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

        _gpu_warmup(duration_ms=2)

        assert torch.equal(torch.get_rng_state(), cpu_rng)
        for before, after in zip(cuda_rng, torch.cuda.get_rng_state_all()):
            assert torch.equal(before, after)
        torch.testing.assert_close(torch.randn(64, device=device), expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Bench loop: defer-and-retry over configs via the async compile pool
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="_gpu_warmup needs a GPU")
def test_autotune_bench_loop_defers_and_retries(monkeypatch):
    """A config whose kernel raises CompilePending is rotated to the back and
    retried once its sha polls done; all configs end up benchmarked exactly
    as if they had been warm.

    This encodes the compile-only rip-out contract: the autotuner no longer
    precompiles via fake tensors — the bench loop discovers cold keys with
    the real tensors in-process and overlaps compilation via the pool.
    """
    from quack.autotuner import Autotuner, AutotuneConfig
    from quack.cache import async_compile
    from quack.cache.async_compile import CompilePending

    class _StubPool:
        """poll() reports 'pending' once per sha, then 'done'."""

        def __init__(self):
            self.polls = {}

        def poll(self, sha):
            n = self.polls.get(sha, 0) + 1
            self.polls[sha] = n
            return ("pending" if n == 1 else "done"), None

    stub = _StubPool()
    monkeypatch.setattr(async_compile, "_active_pool", stub)

    bench_order = []
    raised_once = set()

    def kernel(x, block: int = 0):
        # config block=1 is "cold": its first invocation defers.
        if block == 1 and 1 not in raised_once:
            raised_once.add(1)
            raise CompilePending("f" * 64, "fake._compile_kernel")
        bench_order.append(block)

    def do_bench(fn, quantiles=None, **kw):
        fn()
        return [1.0 + bench_order[-1], 1.0, 1.0]  # block=0 fastest

    tuner = Autotuner(
        kernel,
        key=[],
        configs=[AutotuneConfig(block=b) for b in (0, 1, 2)],
        do_bench=do_bench,
    )
    import torch

    x = torch.empty(4, device="cuda")
    tuner(x)

    # Bench order: block=1 deferred, so it benched AFTER block 2 (exactly
    # once). The trailing 0 is __call__'s real invocation with the winner.
    assert bench_order == [0, 2, 1, 0], bench_order
    assert stub.polls == {"f" * 64: 2}  # one rotation, one release
    assert len(tuner.configs_timings) == 3
    best = tuner.cache[next(iter(tuner.cache))]
    assert best.kwargs["block"] == 0  # timings intact despite the deferral


@pytest.mark.parametrize("ready_late", [False, True], ids=["wedged", "ready_late"])
def test_autotune_wedged_pool_falls_back_in_process(two_configs, monkeypatch, ready_late):
    """A slow neighbor takes us past the deadline. Only a job still pending
    when revisited should force the retry (and any further compiles) in-process."""
    from types import SimpleNamespace

    from quack.cache import async_compile as ac

    now = 0.0
    pool = SimpleNamespace(ready=False)
    pool.poll = lambda sha: ("done" if pool.ready else "pending", None)
    monkeypatch.setattr(ac, "_active_pool", pool)
    monkeypatch.setattr(at, "time", SimpleNamespace(monotonic=lambda: now))

    attempts = []

    def kernel(x, block):
        nonlocal now
        attempts.append((block, ac.get_active_pool() is pool))
        if block == 1 and len(attempts) == 1:
            raise ac.CompilePending("e" * 64, "fake._compile_kernel")
        if block == 2:
            now += at._POOL_WEDGE_TIMEOUT_S + 1
            pool.ready = ready_late
        return x + 1

    tuner = at.Autotuner(kernel, [], two_configs, do_bench=_once)
    x = torch.arange(4)
    torch.testing.assert_close(tuner(x), x + 1)
    assert attempts[:-1] == [(1, True), (2, True), (1, ready_late)]
    assert attempts[-1][1]  # the real call sees the enclosing pool again
    assert set(tuner.configs_timings) == set(two_configs)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="requires CUDA")
def test_autotuning_does_not_pollute_selective_checkpoint_cache():
    import torch
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint,
        create_selective_checkpoint_contexts,
    )

    from quack.autotuner import Autotuner

    def matmul(a, b, block=0):
        return a @ b

    tuner = Autotuner(
        matmul,
        key=[],
        configs=[AutotuneConfig(block=0), AutotuneConfig(block=1)],
    )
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


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a GPU")
def test_bench_capture_tolerates_cuda_calls_from_another_thread():
    """Autotuning can start inside a training loop whose DataLoader pin-memory thread keeps
    making CUDA calls. The timing graph capture must not make those calls fail."""
    import threading

    import torch

    from quack.bench.bench_utils import bench_cuda_graph_l2_rotate

    x = torch.randn(1024, 1024, device="cuda")
    arg_sets, kwarg_sets = [(x.clone(),) for _ in range(4)], [{} for _ in range(4)]
    # Handshake with the side thread once graph capture is actually open so its CUDA
    # calls are guaranteed to overlap capture. A free-running background loop misses the
    # ~1-2 ms capture window (vs ~150 ms of replay) and false-passes even in global mode.
    in_capture, worker_done = threading.Event(), threading.Event()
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

    def fn(a):
        nonlocal captured
        if torch.cuda.is_current_stream_capturing() and not captured:
            captured = True
            in_capture.set()
            assert worker_done.wait(timeout=10.0), "side thread timed out during capture"
        return a.mul_(1.0)

    worker = threading.Thread(target=pin_and_copy)
    worker.start()
    try:
        ms = bench_cuda_graph_l2_rotate(fn, arg_sets, kwarg_sets, warmup=1.0, rep=1.0)
    finally:
        in_capture.set()
        worker.join(timeout=10.0)
    assert captured, "bench_cuda_graph_l2_rotate never entered CUDA graph capture"
    assert not errors, f"the side thread failed during graph capture: {errors[0]}"
    assert ms > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_autotune_sweep_enters_the_inputs_device(monkeypatch, tmp_path):
    """Pruning and benchmarking enter torch.cuda.device(inputs.device); disk-cache
    hits (without pruning) and CPU-only inputs do not switch CUDA devices."""
    import quack.autotuner as at
    from quack.autotuner import Autotuner, AutotuneConfig

    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(at, "_gpu_warmup", lambda *a, **k: None)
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
    tuner = Autotuner(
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
    cached_tuner = Autotuner(kernel, key=[], configs=configs, do_bench=bench, cache_results=True)
    torch.testing.assert_close(cached_tuner(x), x)
    assert entered == []

    # CPU-only inputs: does not touch torch.cuda.device.
    cpu_x = torch.ones(4)
    cpu_tuner = Autotuner(kernel, key=[], configs=configs, do_bench=bench)
    torch.testing.assert_close(cpu_tuner(cpu_x), cpu_x)
    assert entered == []


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two visible GPUs")
def test_autotune_and_bench_run_on_the_inputs_device(monkeypatch):
    """With inputs on cuda:1 and cuda:0 current, the default L2-cold CUDA-graph
    sweep (and bench_utils.do_bench directly) timed an empty graph on cuda:0 and
    picked an arbitrary config."""
    from functools import partial

    import quack.autotuner as at
    from quack.autotuner import Autotuner, AutotuneConfig
    from quack.bench.bench_utils import do_bench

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
    tuner = Autotuner(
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
