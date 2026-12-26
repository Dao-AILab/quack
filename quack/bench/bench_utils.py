"""Shared helpers for QuACK benchmarks and heuristic tuning scripts.

Provides both:
- ``run_and_print`` for ``triton.testing.perf_report`` tables.
- L2-cold / L2-hot CUDA-graph benchmarking with a single-callable API:
  pass ``functools.partial(op, *args, **kwargs)`` to :func:`do_bench`
  (default ``l2_cold=True``; pass ``l2_cold=False`` for L2-hot ``n_buffers=1``)
  or :func:`bench_candidates_interleaved` (multi-config sweep), and all tensor
  args/kwargs are automatically cloned into enough rotating buffers to exceed
  ``target_l2_ratio * L2_cache_size``.
"""

from __future__ import annotations

from contextlib import nullcontext
import functools
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor

if TYPE_CHECKING:
    import pandas as pd
    from triton.testing import Benchmark


def run_and_print(mark, save_path=None):
    """Run a triton ``Mark`` (from ``perf_report``) and print/save results.

    Each runner is expected to return a ``dict[str, Any]`` mapping stat name to
    value, e.g. ``{"ms": 0.123, "GB/s": 1234}``. All providers in a benchmark
    must return the same set of keys. Values are written through unchanged --
    rounding/formatting is the caller's responsibility.

    Output columns are ``x_names + [f"{line_name} ({stat})" for ...]``.
    """
    benchmarks = mark.benchmarks if isinstance(mark.benchmarks, list) else [mark.benchmarks]
    for bench in benchmarks:
        df = _run_one(mark.fn, bench)
        print(bench.plot_name + ":")
        print(df.to_string())
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            df.to_csv(os.path.join(save_path, f"{bench.plot_name}.csv"), index=False)


def _run_one(fn, bench: Benchmark) -> pd.DataFrame:
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError(
            "pandas is required to format benchmark results. "
            "Install it with `pip install pandas` or `pip install -e '.[bench]'`."
        ) from e

    x_names = list(bench.x_names)
    rows = []
    stat_keys = None  # locked in from the first runner result
    for x in bench.x_vals:
        if not isinstance(x, (list, tuple)):
            x = [x] * len(x_names)
        x_args = dict(zip(x_names, x))
        row = list(x)
        for line_val in bench.line_vals:
            stats = fn(**x_args, **{bench.line_arg: line_val}, **bench.args)
            if not isinstance(stats, dict):
                raise TypeError(f"runner must return dict[str, Any], got {type(stats).__name__}")
            if stat_keys is None:
                stat_keys = list(stats.keys())
            elif list(stats.keys()) != stat_keys:
                raise ValueError(f"runner returned keys {list(stats.keys())}, expected {stat_keys}")
            row.extend(stats[k] for k in stat_keys)
        rows.append(row)
    cols = list(x_names) + [
        f"{name} ({stat})" for name in bench.line_names for stat in (stat_keys or [])
    ]
    return pd.DataFrame(rows, columns=cols)


def gpu_thermal_warmup(duration_s: float = 0.5) -> None:
    """Run sustained matmuls for ``duration_s`` seconds to settle GPU clocks."""
    if duration_s <= 0 or not torch.cuda.is_available():
        return
    # Keep operand fixed & scaled so repeated GEMMs stay finite (avoids inf/NaN
    # power collapse from `a = a @ a`).
    device = torch.device("cuda", torch.cuda.current_device())
    # A private generator keeps the application's random sequence intact.
    generator = torch.Generator(device=device).manual_seed(0)
    a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16, generator=generator) / 64.0
    b = torch.empty_like(a)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < duration_s:
        for _ in range(50):
            torch.matmul(a, a, out=b)
        torch.cuda.synchronize()
    del a, b
    torch.cuda.empty_cache()


def collect_gpu_env() -> dict:
    """Collect reproducible GPU, driver, and git metadata for benchmark logs."""
    from cutlass.memory import SmemAllocator

    from quack.cute_dsl_utils import get_device_capacity

    major, minor = get_device_capacity()
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    try:
        smem_optin = SmemAllocator.capacity_in_bytes(f"sm_{major}{minor}")
    except ValueError:
        smem_optin = int(getattr(props, "shared_memory_per_block_optin", 0))
    try:
        driver = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .splitlines()[0]
            .strip()
        )
    except Exception:
        driver = "unknown"
    repo_dir = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=repo_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=repo_dir,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except Exception:
        commit = "unknown"
        dirty = False
    return {
        "gpu_name": props.name,
        "arch": f"sm_{major}{minor}",
        "arch_major": major,
        "arch_minor": minor,
        "sm_count": props.multi_processor_count,
        "l2_bytes": props.L2_cache_size,
        "smem_optin_bytes": smem_optin,
        "driver": driver,
        "git_commit": f"{commit}-dirty" if dirty and commit != "unknown" else commit,
        "git_dirty": dirty,
        "torch_version": torch.__version__,
    }


def _tensor_nbytes(obj: Any, _seen_storages: Optional[set] = None) -> int:
    if _seen_storages is None:
        _seen_storages = set()
    if isinstance(obj, Tensor):
        st = obj.untyped_storage()
        key = (st.data_ptr(), st.nbytes(), obj.device)
        if key in _seen_storages:
            return 0
        _seen_storages.add(key)
        return st.nbytes()
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_nbytes(x, _seen_storages) for x in obj)
    if isinstance(obj, dict):
        return sum(_tensor_nbytes(v, _seen_storages) for v in obj.values())
    return 0


def _clone_tensors(obj: Any, _storage_map: Optional[Dict[tuple, Any]] = None) -> Any:
    if _storage_map is None:
        _storage_map = {}
    if isinstance(obj, Tensor):
        st = obj.untyped_storage()
        key = (st.data_ptr(), st.nbytes(), obj.device)
        if key not in _storage_map:
            _storage_map[key] = (st, st.clone())
        _, new_st = _storage_map[key]
        out = torch.empty(0, dtype=obj.dtype, device=obj.device)
        out.set_(new_st, obj.storage_offset(), obj.size(), obj.stride())
        return out.requires_grad_(obj.requires_grad)
    if isinstance(obj, tuple):
        return tuple(_clone_tensors(x, _storage_map) for x in obj)
    if isinstance(obj, list):
        return [_clone_tensors(x, _storage_map) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_tensors(v, _storage_map) for k, v in obj.items()}
    return obj


def _first_cuda_device(obj: Any) -> Optional[torch.device]:
    if isinstance(obj, Tensor):
        return obj.device if obj.is_cuda else None
    if isinstance(obj, (tuple, list)):
        for x in obj:
            dev = _first_cuda_device(x)
            if dev is not None:
                return dev
    elif isinstance(obj, dict):
        for v in obj.values():
            dev = _first_cuda_device(v)
            if dev is not None:
                return dev
    return None


def _cuda_device_ctx(device: Optional[torch.device]):
    """Enter ``device`` as the current CUDA device, or a no-op when ``None``.

    Uses ``nullcontext()`` rather than ``torch.cuda.device(None)`` because
    PyTorch's ``_get_device_index(None, optional=True)`` resolves ``None`` to
    device 0 and initializes CUDA instead of being a no-op.
    """
    return torch.cuda.device(device) if device is not None else nullcontext()


def _summarize_times(times: list[float], quantiles=None):
    t = torch.tensor(times, dtype=torch.float64)
    if quantiles is not None:
        return torch.quantile(t, torch.tensor(quantiles, dtype=torch.float64)).tolist()
    return float(torch.quantile(t, 0.5).item())


def bench_cuda_graph_l2_rotate(
    fn,
    arg_sets,
    kwarg_sets,
    extra_kwargs=None,
    warmup: float = 25.0,
    rep: float = 100.0,
    quantiles=None,
    early_exit_ms: Optional[float] = None,
):
    """L2-cold multi-replay CUDA-graph benchmark with time-based warmup and rep.

    Both ``warmup`` and ``rep`` are in **milliseconds** (matching
    ``triton.testing.do_bench``), keeping wall-clock GPU load and clock/thermal
    state consistent across both short (5 us) and long (5 ms) kernels.

    Captures a compact CUDA graph whose body records whole round-robin rotations
    over ``(arg_sets[i], kwarg_sets[i])`` (targeting ~2-10 ms per replay so
    graph-launch overhead is negligible and capture stays fast). Enqueues
    ``warmup`` ms of warmup replays followed immediately by ``rep`` ms of
    event-bracketed timed replays without intervening host syncs, keeping the
    GPU continuously loaded, and returns the median ms/call (or requested
    ``quantiles`` across replays).

    With ``early_exit_ms`` set, return None instead of capturing a graph if
    two consecutive eager probes exceed the cutoff. Probes are not timings
    for ranking candidates. Standalone benchmarks always measure by default.

    Round-robin over fresh tensor sets defeats the L2-resident caching
    that inflates short-kernel timing under ``triton.testing.do_bench``
    (which calls the kernel on the same single tensor each iteration).
    For cache-cold production workloads the round-robin number predicts
    real-world latency; the L2-hot number favours wider layouts / deeper
    smem stages that don't actually win once data has to come from HBM.

    ``fn`` is called as ``fn(*arg_sets[i], **kwarg_sets[i], **extra_kwargs)``
    once per recorded launch. ``extra_kwargs`` holds the per-config kwargs
    (e.g. ``{"config": <RmsNormBwdConfig>}``) which don't need cloning;
    keys in ``extra_kwargs`` must not overlap with ``kwarg_sets[i]``.
    """
    extra_kwargs = extra_kwargs or {}
    n_sets = len(arg_sets)
    # Events, synchronize(), and graph capture all target the current device;
    # switch to the inputs' GPU so callers with mismatched current_device don't
    # silently capture/time an empty graph on another GPU.
    dev = _first_cuda_device((arg_sets[0], kwarg_sets[0])) if arg_sets else None

    with _cuda_device_ctx(dev):
        # Prime compilation and the allocator before probing or capturing.
        fn(*arg_sets[0], **kwarg_sets[0], **extra_kwargs)
        torch.cuda.synchronize()

        # Probe one eager launch to size the captured graph body.
        probe_start = torch.cuda.Event(enable_timing=True)
        probe_end = torch.cuda.Event(enable_timing=True)

        def probe():
            probe_start.record()
            fn(*arg_sets[0], **kwarg_sets[0], **extra_kwargs)
            probe_end.record()
            probe_end.synchronize()
            return max(probe_start.elapsed_time(probe_end), 1e-3)

        est_ms = probe()
        if early_exit_ms is not None and est_ms > early_exit_ms:
            # One slow launch can be a transient host or device stall.
            est_ms = probe()
            if est_ms > early_exit_ms:
                return None

        # Size graph body to whole rotations of ``n_sets`` targeting ~2-10 ms per
        # replay, capped so graph capture stays fast even on sub-10 us kernels.
        target_replay_ms = min(10.0, max(2.0, rep / 10.0)) if rep > 0 else 2.0
        max_calls_per_graph = max(n_sets, 200)
        target_calls = max(n_sets, min(max_calls_per_graph, int(target_replay_ms / est_ms)))
        rounds_per_graph = max(1, (target_calls + n_sets // 2) // n_sets)
        calls_per_graph = rounds_per_graph * n_sets

        # Capture graph. Retain returned outputs across one full rotation of
        # ``n_sets`` launches so allocating ops (e.g. ``out = torch.empty_like(x)``)
        # receive distinct addresses per slot instead of reusing one L2-hot buffer.
        # "thread_local" restricts only this thread while capturing. The default "global" mode
        # makes CUDA calls from every other thread fail meanwhile, e.g. a DataLoader pin-memory
        # thread when autotuning runs inside a training loop. Capture runs on a fresh side
        # stream on the current device, which unrelated threads do not use.
        # Pass an explicit stream on the current device: when stream=None,
        # torch.cuda.graph() lazily caches a single process-wide
        # default_capture_stream on whichever GPU first captured a graph, and
        # graph.__enter__() enters torch.cuda.stream(default_capture_stream) —
        # switching the current device back to that GPU even inside
        # `with torch.cuda.device(dev):`. On any other GPU, that either fails
        # capture with cudaErrorStreamCaptureInvalidated (PyTorch ops) or
        # silently captures an empty graph on the first GPU (TVM-FFI kernels).
        timed_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            timed_graph, stream=torch.cuda.Stream(), capture_error_mode="thread_local"
        ):
            for _ in range(rounds_per_graph):
                _slot_outputs = [
                    fn(*arg_sets[i], **kwarg_sets[i], **extra_kwargs) for i in range(n_sets)
                ]
                del _slot_outputs
        torch.cuda.synchronize()

        if est_ms >= 2.0:
            # For long kernels the eager estimate suffices to size the replay
            # counts. The first warmup replay uploads the graph. Only timed
            # graph replays contribute to the reported quantiles.
            replay_ms = calls_per_graph * est_ms
        else:
            # Run one untimed replay so first-replay graph upload doesn't inflate the
            # probe duration, then probe one replay to size warmup and timed counts.
            timed_graph.replay()
            torch.cuda.synchronize()
            probe_start.record()
            timed_graph.replay()
            probe_end.record()
            torch.cuda.synchronize()
            replay_ms = max(probe_start.elapsed_time(probe_end), 1e-3)

        # Always enqueue at least 1 untimed replay after the sync above so the GPU
        # stream has an active backlog before start_events[0] fires.
        n_warmup_replays = max(1, math.ceil(warmup / replay_ms)) if warmup > 0 else 1
        if rep <= 0:
            n_timed_replays = 1
        else:
            n_timed_replays = max(1, round(rep / replay_ms))
            # Ensure enough replay samples for a meaningful median/quantiles when
            # a single rotation is long (e.g. 64 buffers x 1 ms = 64 ms), without
            # blowing up past the caller's rep budget on multi-ms kernels.
            if n_timed_replays < 5 and 5 * replay_ms <= min(500.0, 3.0 * rep):
                n_timed_replays = 5

        # Enqueue warmup + timed replays back-to-back without intervening syncs so
        # the GPU stays continuously loaded (steady clocks) across the window.
        for _ in range(n_warmup_replays):
            timed_graph.replay()
        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(n_timed_replays)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(n_timed_replays)]
        for s, e in zip(start_events, end_events):
            s.record()
            timed_graph.replay()
            e.record()
        torch.cuda.synchronize()

        times = [s.elapsed_time(e) / calls_per_graph for s, e in zip(start_events, end_events)]
        return _summarize_times(times, quantiles)


def clone_l2_rotate_inputs(args, kwargs, n_buffers: int, *, refills=None):
    """Clone tensor args AND tensor kwargs ``n_buffers`` times.

    Preserves tensor strides, storage offsets, expanded dims, and aliasing
    across args/kwargs within each cloned buffer set. Non-tensor values (ints,
    strings, None, dataclasses, etc.) are shared across all sets. If requested,
    collect (source, clone) storage pairs to reset the sets between candidates
    without allocating again or copying aliases twice.
    """
    arg_sets, kwarg_sets = [], []
    for _ in range(n_buffers):
        smap: Dict[tuple, Any] = {}
        arg_sets.append(_clone_tensors(tuple(args), smap))
        kwarg_sets.append(_clone_tensors(dict(kwargs), smap))
        if refills is not None:
            refills.extend(smap.values())
    return arg_sets, kwarg_sets


def _rotation_budget(device):
    """L2 size and bytes available for input clones on the inputs' GPU."""
    with _cuda_device_ctx(device):
        l2_size = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
        free_bytes, _ = torch.cuda.mem_get_info()
        # PyTorch can reuse its cached blocks. Leave room for graph outputs and scratch.
        cached_free = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        return l2_size, int((free_bytes + cached_free) * 0.35)


def pick_l2_rotate_count(
    args, kwargs, target_ratio: int = 3, min_buffers: int = 1, max_buffers: int = 64
) -> int:
    """Target ``target_ratio * L2_size`` bytes per rotation, capped by HBM headroom.

    A large GEMM can reach that target with one private set. Extra copies
    cost both memory and a full refill per autotune candidate.
    """
    if not torch.cuda.is_available():
        return min_buffers
    tensor_bytes = _tensor_nbytes((args, kwargs))
    if not tensor_bytes:
        return min_buffers
    l2_size, budget = _rotation_budget(_first_cuda_device((args, kwargs)))
    target = math.ceil(target_ratio * l2_size / tensor_bytes)
    requested = max(min_buffers, min(max_buffers, target))
    return max(1, min(budget // tensor_bytes, requested))


def do_bench(
    fn: Callable[[], Any],
    *,
    warmup: float = 25.0,
    rep: float = 100.0,
    l2_cold: bool = True,
    quantiles=None,
    target_l2_ratio: int = 3,
    min_buffers: int = 1,
    max_buffers: int = 64,
    grad_to_none=None,
    return_l2_cold: bool = False,
    strict: bool = False,
):
    """Single-callable CUDA-graph benchmark (L2-cold by default).

    Matches ``triton.testing.do_bench``'s time-based ``warmup`` and ``rep``
    arguments (both in **milliseconds**), keeping wall-clock GPU load and
    boost/thermal clock state consistent across short and long kernels.

    Pass ``functools.partial(op, *args, **kwargs)`` so this helper can see the
    tensor inputs and time back-to-back CUDA-graph replays spanning ``rep`` ms.
    Using a CUDA graph eliminates Python/FFI enqueue overhead and per-launch
    CUDA event gaps (~3-8 us per call in ``triton.testing.do_bench``), so launch
    overhead is minimized and short (<50 us) kernels measure true GPU execution
    time::

        ms = do_bench(partial(rmsnorm_fwd, x, w, eps=1e-6))                 # L2-cold (HBM)
        ms = do_bench(partial(rmsnorm_fwd, x, w, eps=1e-6), l2_cold=False)  # L2-hot (n_bufs=1)

    - ``l2_cold=True`` (default): clones bound tensor args/kwargs into enough
      rotating buffer sets to exceed ``target_l2_ratio * L2_cache_size`` and
      retains returned outputs across each rotation so allocating ops write to
      distinct cold addresses.
    - ``l2_cold=False``: runs the same CUDA-graph benchmark on a single buffer
      set (``n_bufs=1``), measuring cache-resident L2/SMEM latency.
    - Plain zero-arg closures (e.g. eager autograd or cuDNN graphs) or
      non-graph-capturable ops fall back to ``triton.testing.do_bench`` with
      the same ``warmup`` / ``rep`` / ``quantiles`` (or raise ``RuntimeError``
      when ``strict=True``). Note that ``triton.testing.do_bench`` always
      flushes L2, so a warning is emitted if ``l2_cold=False`` or CUDA-graph
      capture falls back.
    """
    from triton.testing import do_bench as triton_do_bench

    fallback_reason = None
    # Keep L2 sizing, graph capture, and the triton.testing.do_bench fallback
    # on the bound inputs' GPU when current_device() differs.
    dev = _first_cuda_device((fn.args, fn.keywords)) if isinstance(fn, functools.partial) else None
    with _cuda_device_ctx(dev):
        if isinstance(fn, functools.partial):
            func = fn.func
            args = fn.args
            kwargs = dict(fn.keywords or {})
            tensor_bytes = _tensor_nbytes((args, kwargs))
            if tensor_bytes > 0 and grad_to_none is None:
                arg_sets = kwarg_sets = None
                try:
                    if l2_cold:
                        n_bufs = pick_l2_rotate_count(
                            args,
                            kwargs,
                            target_ratio=target_l2_ratio,
                            min_buffers=min_buffers,
                            max_buffers=max_buffers,
                        )
                        l2_bytes = torch.cuda.get_device_properties(
                            torch.cuda.current_device()
                        ).L2_cache_size
                        achieved_cold = (n_bufs * tensor_bytes) >= 2 * l2_bytes
                        arg_sets, kwarg_sets = clone_l2_rotate_inputs(args, kwargs, n_bufs)
                    else:
                        achieved_cold = False
                        arg_sets, kwarg_sets = [args], [kwargs]
                    ms = bench_cuda_graph_l2_rotate(
                        func,
                        arg_sets,
                        kwarg_sets,
                        extra_kwargs={},
                        warmup=warmup,
                        rep=rep,
                        quantiles=quantiles,
                    )
                    return (ms, achieved_cold) if return_l2_cold else ms
                except RuntimeError as exc:
                    # Release cloned buffers before falling back (e.g. on OOM or
                    # non-graph-capturable ops).
                    del arg_sets, kwarg_sets
                    torch.cuda.empty_cache()
                    fallback_reason = f"CUDA graph path failed ({type(exc).__name__}: {exc})"
                    if strict:
                        raise
                    warnings.warn(
                        f"do_bench: {fallback_reason}; falling back to triton.testing.do_bench",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            else:
                fallback_reason = "grad_to_none or no bound tensor args"
        else:
            fallback_reason = "callable is not functools.partial"

        if strict:
            raise RuntimeError(f"do_bench(strict=True): cannot use CUDA graph ({fallback_reason})")
        if not l2_cold:
            warnings.warn(
                f"do_bench: l2_cold=False ignored ({fallback_reason}); "
                "triton.testing.do_bench flushes L2 every iteration",
                RuntimeWarning,
                stacklevel=2,
            )
        ms = triton_do_bench(
            fn, warmup=warmup, rep=rep, quantiles=quantiles, grad_to_none=grad_to_none
        )
        # triton.testing.do_bench flushes L2 before every launch (always L2-cold).
        return (ms, True) if return_l2_cold else ms


def bench_candidates_interleaved(
    fn: functools.partial,
    candidates: Sequence[Any],
    *,
    config_kwarg: str = "config",
    rounds: int = 3,
    warmup: float = 25.0,
    rep: float = 50.0,
    target_l2_ratio: int = 3,
    min_buffers: int = 1,
    max_buffers: int = 64,
    verify_outputs: Optional[Callable[[tuple, dict], Sequence[Tensor]]] = None,
    ref_outputs: Optional[Sequence[Tensor]] = None,
    reset_outputs: Optional[Callable[[tuple, dict], None]] = None,
    samples_out: Optional[Dict[Any, list[float]]] = None,
) -> Tuple[Dict[Any, float], Dict[Any, str], bool]:
    """Benchmark multiple kernel configs L2-cold with interleaved rotated rounds.

    ``fn`` must be a ``functools.partial(op, *args, **kwargs)`` (all bound
    tensor args/kwargs are cloned once across L2-rotating buffer sets). Each
    candidate is passed as ``{config_kwarg: cfg}``, compiled and optionally
    verified against ``ref_outputs`` (or the first valid candidate when
    ``ref_outputs`` is omitted), then timed over ``rounds`` interleaved rounds
    (each ``warmup`` ms warmup + ``rep`` ms timed) with rotated order to cancel
    clock drift and shared-node jitter.

    Pass ``reset_outputs(args, kwargs)`` (e.g. filling output buffers with NaN)
    so stale values from an earlier candidate cannot mask skipped writes.

    Returns ``(medians_ms, errors, l2_cold)``. If supplied, ``samples_out`` also receives
    each successful candidate's per-round times in ms for paired comparisons.
    """
    if not isinstance(fn, functools.partial):
        raise TypeError(
            "bench_candidates_interleaved expects functools.partial(op, *args, **kwargs)"
        )
    func = fn.func
    args = fn.args
    kwargs = dict(fn.keywords or {})
    if config_kwarg in kwargs:
        raise ValueError(f"{config_kwarg!r} is already bound in functools.partial kwargs")

    # Keep L2 sizing, priming syncs, and graph timing on the inputs' GPU.
    with _cuda_device_ctx(_first_cuda_device((args, kwargs))):
        tensor_bytes = _tensor_nbytes((args, kwargs))
        n_bufs = pick_l2_rotate_count(
            args,
            kwargs,
            target_ratio=target_l2_ratio,
            min_buffers=min_buffers,
            max_buffers=max_buffers,
        )
        l2_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
        l2_cold = (n_bufs * tensor_bytes) >= 2 * l2_bytes
        arg_sets, kwarg_sets = clone_l2_rotate_inputs(args, kwargs, n_bufs)

        valid = []
        errors: Dict[Any, str] = {}
        ref_out = [t.detach().clone() for t in ref_outputs] if ref_outputs is not None else None
        for cfg in candidates:
            try:
                if reset_outputs is not None:
                    reset_outputs(arg_sets[0], kwarg_sets[0])
                func(*arg_sets[0], **kwarg_sets[0], **{config_kwarg: cfg})
                torch.cuda.synchronize()
                if verify_outputs is not None:
                    cur_out = list(verify_outputs(arg_sets[0], kwarg_sets[0]))
                    if ref_out is None:
                        ref_out = [t.detach().clone() for t in cur_out]
                    else:
                        for actual, expected in zip(cur_out, ref_out, strict=True):
                            if actual.dtype == torch.bfloat16:
                                atol, rtol = 1e-1, 2e-2
                            elif actual.dtype == torch.float16:
                                atol, rtol = 1e-2, 1e-2
                            else:
                                atol, rtol = 5e-3, 1e-2
                            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
                valid.append(cfg)
            except Exception as exc:
                errors[cfg] = f"{type(exc).__name__}: {exc}"
        if not valid:
            return {}, errors, l2_cold

        samples: Dict[Any, list[float]] = {c: [] for c in valid}
        active = list(valid)
        for r in range(rounds):
            if not active:
                break
            order = active[r % len(active) :] + active[: r % len(active)]
            for cfg in order:
                try:
                    ms = bench_cuda_graph_l2_rotate(
                        func,
                        arg_sets,
                        kwarg_sets,
                        extra_kwargs={config_kwarg: cfg},
                        warmup=warmup,
                        rep=rep,
                    )
                    samples[cfg].append(ms)
                except Exception as exc:
                    errors[cfg] = f"{type(exc).__name__}: {exc}"
                    samples.pop(cfg, None)
                    active.remove(cfg)
        if samples_out is not None:
            samples_out.update(samples)
        return {cfg: statistics.median(v) for cfg, v in samples.items() if v}, errors, l2_cold
