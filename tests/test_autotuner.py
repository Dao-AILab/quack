import pytest
import torch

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
    from pathlib import Path

    from quack.autotuner import FileCacheManager

    kernels, tuning = tmp_path / "kernels", tmp_path / "tuning"
    monkeypatch.setenv("QUACK_CACHE_DIR", str(kernels))
    monkeypatch.delenv("QUACK_AUTOTUNE_CACHE_DIR", raising=False)
    assert Path(FileCacheManager("K1").put("{}", "t.autotune.json")).parent == kernels / "K1"

    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tuning))
    path = Path(FileCacheManager("K2").put("{}", "t.autotune.json"))
    assert path.parent == tuning / "K2" and path.read_text() == "{}"
    assert not (kernels / "K2").exists()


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


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="_gpu_warmup needs a GPU")
def test_autotune_wedged_pool_falls_back_in_process(monkeypatch):
    """A sha that never resolves must not hang the sweep: past the attempt
    cap the config is benched with the pool suppressed (in-process compile),
    so autotuning always terminates.
    """
    import quack.autotuner as at
    from quack.autotuner import Autotuner, AutotuneConfig
    from quack.cache import async_compile
    from quack.cache.async_compile import CompilePending, get_active_pool

    class _WedgedPool:
        def poll(self, sha):
            return "pending", None  # never completes

    monkeypatch.setattr(async_compile, "_active_pool", _WedgedPool())
    monkeypatch.setattr(at, "_POOL_WEDGE_TIMEOUT_S", 0.2)

    benched = []

    def kernel(x, block: int = 0):
        # Defer as long as a pool is visible; succeed once suppressed.
        if block == 1 and get_active_pool() is not None:
            raise CompilePending("e" * 64, "fake._compile_kernel")
        benched.append(block)

    tuner = Autotuner(
        kernel,
        key=[],
        configs=[AutotuneConfig(block=b) for b in (0, 1)],
        do_bench=lambda fn, quantiles=None, **kw: (fn(), [1.0, 1.0, 1.0])[1],
    )
    import torch

    tuner(torch.empty(4, device="cuda"))
    assert benched.count(1) == 1  # eventually ran, via suppress_pool
    assert len(tuner.configs_timings) == 2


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
