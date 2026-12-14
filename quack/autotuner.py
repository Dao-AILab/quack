# Adapted from https://github.com/triton-lang/triton/blob/main/python/triton/runtime/autotuner.py
# Copyright (C) 2025, Tri Dao.
from __future__ import annotations

import inspect
import json
import math
import os
import re
import sys
import threading
import time
import warnings
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import torch
from torch import Tensor
from torch.utils._python_dispatch import _disable_current_modes

from quack import __version__
from quack.bench.bench_utils import (
    _cuda_device_ctx,
    bench_cuda_graph_l2_rotate,
    clone_l2_rotate_inputs,
    gpu_thermal_warmup,
    pick_l2_rotate_count,
)
from quack.cache.disk import FileLock, atomic_output, autotune_cache_dir, key_digest
from quack.cache.disk import default_cache_dir as default_cache_dir
from quack.cute_dsl_utils import get_device_capacity


#: How long a deferred config may wait on its pool compile before the bench
#: loop stops trusting the pool and benches it with the pool suppressed
#: (in-process compile). Guards against a wedged worker / a foreign flock
#: holder that never produces the .o; without it a permanently-"pending"
#: sha would rotate forever. Tests override this.
_POOL_WEDGE_TIMEOUT_S = 300.0
_OOM_RETRY_S = 60.0
_AUTOTUNE_LOCK_TIMEOUT_S = 600.0
_NUM_FINALISTS = 5


def _gpu_warmup(duration_ms=200):
    """Saturate the GPU to reach thermal steady-state before benchmarking.

    Without this, the first autotuning config gets artificially good numbers
    because the GPU hasn't been power-throttled yet.
    """
    gpu_thermal_warmup(duration_ms / 1000.0)


# Only misses serialize. Different tuners can benchmark the same GPU, and
# multiprocessing startup temporarily swaps sys.modules["__main__"].
_sweep_lock = threading.RLock()


class ConfigRejected(Exception):
    """The op knows this particular configuration is not supported."""


class TuningUnavailable(RuntimeError):
    """Insufficient memory to obtain a measurement. The op may have a fallback."""


def _is_oom(exc):
    if isinstance(exc, (MemoryError, torch.OutOfMemoryError)):
        return True
    # Some allocations happen outside the torch allocator (e.g. CuTe DSL).
    if isinstance(exc, RuntimeError) or any(
        c.__name__ in ("CUDADialectError", "DSLCudaRuntimeError") for c in type(exc).__mro__
    ):
        return "out of memory" in str(exc).lower()
    return False


@dataclass
class _SweepResult:
    """Last measurement per config. Only the final round can select a winner."""

    timings: dict[AutotuneConfig, list[float]]
    early_exits: list[AutotuneConfig] = field(default_factory=list)
    finalists: list[AutotuneConfig] | None = None
    elapsed: float = 0.0
    persistable: bool = True

    @property
    def eligible(self):
        return self.timings.keys() if self.finalists is None else self.finalists

    @property
    def winner(self):
        return min(self.eligible, key=self.timings.get)


class _DiskCache:
    """One tuning record, identified by the call key and the full pruned space."""

    def __init__(self, fn, key, configs):
        self.by_name = {str(c): c for c in configs}
        if len(self.by_name) != len(configs):
            raise ValueError("Config strings must be unique")
        self.key = str(key)
        name = fn.__name__
        identity = json.dumps(["sweep-v4", __version__, name, self.key, list(self.by_name)])
        digest = key_digest(identity.encode())
        # The filename is just a label. Windows forbids e.g. <lambda> and
        # device names like CON even with an extension. Never embed a path.
        if not (name.isascii() and name.isidentifier()) or re.fullmatch(
            r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", name, re.IGNORECASE
        ):
            name = "kernel"
        self.path = Path(autotune_cache_dir()) / digest / f"{name[:150]}.autotune.json"

    def load(self):
        try:
            record = json.loads(self.path.read_text())
            timings = {}
            for name, times in record["configs_timings"]:
                config = self.by_name[name]
                if config in timings or not isinstance(times, list) or not _valid_times(times):
                    return None
                timings[config] = times
            early_exits = [self.by_name[name] for name in record.get("early_exits", [])]
            if not timings or timings.keys() & early_exits:
                return None
            finalists = record["finalists"]
            if finalists is not None:
                finalists = [self.by_name[name] for name in finalists]
                if not finalists or any(c not in timings for c in finalists):
                    return None
            return _SweepResult(timings, early_exits, finalists)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return None  # incomplete, malformed or stale record

    def save(self, result):
        records = [(str(c), times) for c, times in result.timings.items()]
        finalists = None if result.finalists is None else list(map(str, result.finalists))
        data = json.dumps(
            {
                "key": self.key,
                "configs_timings": records,
                "early_exits": [str(c) for c in result.early_exits],
                "finalists": finalists,
            }
        )
        try:
            with atomic_output(self.path) as tmp:
                tmp.write_text(data)
        except OSError as exc:
            warnings.warn(f"Cannot save {self.path}: {exc}", RuntimeWarning, stacklevel=2)

    def get_or_sweep(self, sweep):
        """Share a cold sweep across processes with the same cache and tuning key."""
        force = os.getenv("QUACK_FORCE_CACHE_UPDATE")
        if not force and (result := self.load()) is not None:
            return result  # atomic publication makes warm reads lock-free

        with ExitStack() as stack:
            if not force:
                # Catch only acquisition errors, never errors from the sweep.
                lock_path = self.path.with_suffix(".json.lock")
                try:
                    lock_path.parent.mkdir(parents=True, exist_ok=True)
                    stack.enter_context(
                        FileLock(lock_path, exclusive=True, timeout=_AUTOTUNE_LOCK_TIMEOUT_S)
                    )
                except (OSError, RuntimeError) as exc:
                    warnings.warn(
                        f"Cannot lock {lock_path}: {exc}; tuning locally without writing",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    return sweep()
                # Another rank may have published while we waited.
                if (result := self.load()) is not None:
                    return result

            result = sweep()
            if result.persistable:
                self.save(result)
            return result


def _valid_times(times):
    return len(times) == 3 and all(math.isfinite(t) for t in times)


def _private_inputs(args, kwargs, count):
    """Retry a failed allocation once with one set, never with live tensors."""
    for n in (count, 1) if count > 1 else (1,):
        refills = []
        try:
            sets = clone_l2_rotate_inputs(args, kwargs, n, refills=refills)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            # Leave the handler (and its traceback) before allocating again.
            continue
        return *sets, refills, n == count
    raise TuningUnavailable("Not enough memory for a private benchmark input set")


def _run_candidates(configs, benchmark):
    """Overlap discovery on real tensors with compilation in CPU workers.

    Only priming launches can defer; a captured graph is already hot. Re-enter
    jit_cache for every non-pending state: it owns loading and worker fallback.
    """
    from quack.cache.async_compile import CompilePending, pool_scope, suppress_pool

    with pool_scope() as pool:
        queue = deque((c, None, 0.0, 0) for c in configs)
        spins = 0
        while queue:
            config, sha, deadline, attempts = queue.popleft()
            sync = attempts >= 20
            if sha is not None and not sync and pool.poll(sha)[0] == "pending":
                if time.monotonic() < deadline:
                    queue.append((config, sha, deadline, attempts))
                    spins += 1
                    if spins >= len(queue):
                        time.sleep(0.05)
                        spins = 0
                    continue
                sync = True
            spins = 0
            if sync:
                with suppress_pool():
                    benchmark(config)
                continue
            try:
                benchmark(config)
            except CompilePending as exc:
                if sha != exc.sha:
                    deadline = time.monotonic() + _POOL_WEDGE_TIMEOUT_S
                queue.append((config, exc.sha, deadline, attempts + 1))


def _triton_bench(fn, quantiles):
    import triton

    return triton.testing.do_bench(fn, warmup=5, rep=25, quantiles=quantiles)


class Autotuner:
    def __init__(
        self,
        fn,
        key,
        configs,
        restore_value=None,
        prune_configs_by=None,
        do_bench=None,
        cache_results=False,
        extra_key_fn=None,
        fallback=None,
    ):
        self.fn = fn
        self.configs = configs or [AutotuneConfig()]
        self.keys = key
        self.extra_key_fn = extra_key_fn
        self.fallback = fallback
        self.cache: dict[tuple, AutotuneConfig] = {}
        # A failed sweep isn't a decision. Throttle retries without retaining
        # the exception (and its tensors) or affecting successful cache hits.
        self._retry_after = {}
        self.cache_results = cache_results or os.getenv("QUACK_CACHE_AUTOTUNING") == "1"

        self.arg_names = list(inspect.signature(fn).parameters)
        positions = {name: i for i, name in enumerate(self.arg_names)}
        self._key_positions = [(k, positions.get(k, -1)) for k in key]

        pruning = prune_configs_by or {}
        self.perf_model = pruning.get("perf_model")
        self.configs_top_k = pruning.get("top_k", 1.0)
        self.early_config_prune = pruning.get("early_config_prune")

        self.restore_value = tuple(restore_value or ())
        # None selects rotating graphs. Per-launch resets need a callable timer.
        self.do_bench = do_bench
        if do_bench is None and self.restore_value:
            self.do_bench = _triton_bench

    def _bench(self, config, arg_sets, kwarg_sets, resets, *, screening, early_exit_ms):
        extra = config.all_kwargs()
        conflicts = kwarg_sets[0].keys() & extra.keys()
        if conflicts:
            raise ValueError(f"Conflicting meta-parameters: {', '.join(conflicts)}")
        quantiles = (0.5, 0.2, 0.8)
        if self.do_bench is None:
            return bench_cuda_graph_l2_rotate(
                self.fn,
                arg_sets,
                kwarg_sets,
                extra_kwargs=extra,
                warmup=25.0 if screening else 200.0,
                rep=50.0 if screening else 100.0,
                quantiles=quantiles,
                early_exit_ms=early_exit_ms,
            )

        # A custom timer may invoke its callable repeatedly. restore_value
        # resets before *each* invocation, not merely before each candidate.
        args = arg_sets[0]
        kwargs = {**kwarg_sets[0], **extra}

        def kernel_call():
            for src, dst in resets:
                dst.copy_(src)
            self.fn(*args, **kwargs)

        return list(self.do_bench(kernel_call, quantiles=quantiles))

    @torch.no_grad()
    @_disable_current_modes()  # Don't populate a selective checkpoint cache.
    def _sweep(self, args, kwargs, configs, key, device):
        start = time.monotonic()
        verbose = os.getenv("QUACK_PRINT_AUTOTUNING") == "1"
        count = pick_l2_rotate_count(args, kwargs, max_buffers=16) if self.do_bench is None else 1
        arg_sets, kwarg_sets, refills, full_rotation = _private_inputs(args, kwargs, count)
        if device is not None:
            try:
                _gpu_warmup()
            except Exception as exc:
                if not _is_oom(exc):
                    raise
                raise TuningUnavailable("Not enough memory for GPU warmup") from exc
        resets = []
        if self.restore_value:
            original = dict(zip(self.arg_names, args)) | kwargs
            private = dict(zip(self.arg_names, arg_sets[0])) | kwarg_sets[0]
            resets = [
                (original[k], private[k]) for k in self.restore_value if original[k] is not None
            ]

        result = _SweepResult({}, persistable=full_rotation)
        failures = []
        had_oom = False
        first = True
        best_ms = None

        def benchmark(config, *, screening=False):
            nonlocal first, had_oom, best_ms
            # Refill outside timing even after a partially executed attempt
            # deferred. Each (possibly aliased) storage is copied just once.
            if not first:
                for src, dst in refills:
                    dst.copy_(src, non_blocking=True)
            first = False
            try:
                # Only a completed measurement can set the cutoff. The additive
                # margin keeps host launch gaps from screening out fast kernels.
                cutoff = 2 * best_ms + 0.5 if screening and best_ms is not None else None
                times = self._bench(
                    config, arg_sets, kwarg_sets, resets, screening=screening, early_exit_ms=cutoff
                )
            except ConfigRejected as exc:
                # A known incompatibility is safe to omit from a disk record.
                reason = str(exc)
            except Exception as exc:
                if not _is_oom(exc):
                    exc.add_note(f"While tuning {self.fn.__name__} with {config}")
                    raise
                had_oom = True
                result.persistable = False
                reason = str(exc)
            else:
                if times is None:
                    result.early_exits.append(config)
                    if verbose:
                        print(f"[{config}] -> early exit (both probes > {cutoff:.3f}ms)")
                    return
                if len(times) != 3:
                    raise ValueError(f"Expected three timing quantiles, got {times}")
                if _valid_times(times):
                    result.timings[config] = times
                    if screening and (best_ms is None or times[0] < best_ms):
                        best_ms = times[0]
                    if verbose:
                        phase = "screen" if screening else "measure"
                        print(f"[{config}] {phase} -> {times[0]:.3f}ms")
                    return
                result.persistable = False
                reason = f"invalid timing {times}"
            result.timings.pop(config, None)  # discard a failed finalist's short timing
            failures.append(f"{config}: {reason}")
            if verbose:
                print(f"Autotuning failed: {failures[-1]}")

        # Small spaces go straight to long measurements. Custom timers set
        # their own timing policy and always run a single pass.
        screen = self.do_bench is None and len(configs) > _NUM_FINALISTS
        _run_candidates(configs, partial(benchmark, screening=screen))
        if screen and len(result.timings) > 1:
            # Boost clocks can favor a different tile during a short trial.
            # Compare only the long measurements, even if a non-finalist's
            # short timing was faster than every settled timing.
            shortlist = sorted(result.timings, key=result.timings.get)[:_NUM_FINALISTS]
            _run_candidates(shortlist, benchmark)
            result.finalists = [c for c in shortlist if c in result.timings]
        if not result.eligible:
            error = TuningUnavailable if had_oom else RuntimeError
            raise error(f"No valid timings for {self.fn.__name__}{key}: " + "; ".join(failures))
        if failures:
            print(
                f"quack autotune: {len(failures)}/{len(configs)} configs failed for "
                f"{self.fn.__name__}{key}; set QUACK_PRINT_AUTOTUNING=1 for details",
                file=sys.stderr,
            )
        result.elapsed = time.monotonic() - start
        return result

    @torch.compiler.disable
    def _resolve_miss(self, key, device, args, kwargs):
        with _sweep_lock:
            if key in self.cache:
                return self.cache[key]
            if time.monotonic() < self._retry_after.get(key, 0):
                raise TuningUnavailable(f"Recent OOM tuning {self.fn.__name__}{key}")
            self._retry_after.pop(key, None)
            configs = self.configs
            if self.early_config_prune is not None or self.perf_model is not None:
                named = dict(zip(self.arg_names, args))
                with _cuda_device_ctx(device):
                    configs = self.prune_configs(named, kwargs)
            if not configs:
                raise ValueError(f"No configs after pruning for {self.fn.__name__}{key}")

            def sweep():
                try:
                    with _cuda_device_ctx(device):
                        return self._sweep(args, kwargs, configs, key, device)
                except TuningUnavailable:
                    self._retry_after[key] = time.monotonic() + _OOM_RETRY_S
                    raise

            if self.cache_results and key:
                result = _DiskCache(self.fn, key, configs).get_or_sweep(sweep)
            else:
                result = sweep()
            config = result.winner
            self.cache[key] = config
            self.configs_timings = result.timings
            self.early_exits = result.early_exits
            self.finalists = result.finalists
            self.bench_time = result.elapsed
            if os.getenv("QUACK_PRINT_AUTOTUNING") == "1":
                print(
                    f"quack autotuning for function {self.fn.__name__} finished after "
                    f"{result.elapsed:.2f}s; best config selected: {config};"
                )
            return config

    def __call__(self, *args, **kwargs):
        try:
            config = self.resolve(args, kwargs)
        except TuningUnavailable:
            if self.fallback is None:
                raise
            config = self.fallback
        # Outside the lock, sweep guards and exception handler: in particular
        # no traceback retains the private inputs when the real launch starts.
        self.best_config = config
        return self.fn(*args, **kwargs, **config.all_kwargs())

    def resolve(self, args, kwargs):
        """Select an AutotuneConfig without launching it on the caller's inputs."""
        if len(self.configs) == 1:
            return self.configs[0]
        # Cache-hit fast path: build the key straight from args/kwargs —
        # this runs on EVERY tuned call, so no dict merges and no str()
        # formatting (together measured ~26us/call for a medium GEMM's arg
        # list). Plain-value tuples; stringified only when persisted to
        # the disk cache. Only extra_key_fn needs a merged dict on hits.
        key = []
        for k, pos in self._key_positions:
            if k in kwargs:
                key.append(kwargs[k])
            elif 0 <= pos < len(args):
                key.append(args[pos])
        arg_names = self.arg_names
        # Stamp compute capability once on the first CUDA tensor across
        # args/kwargs (callers may pass all tensors as kwargs): self.cache
        # is probed before prune_configs and disk caches can be shared across
        # GPUs, while guarding with device keeps this hot loop cheap. The
        # sweep also runs on that device.
        device = None
        for idx, arg in enumerate(args):
            if isinstance(arg, Tensor):
                if device is None and arg.is_cuda:
                    device = arg.device
                    key.append(get_device_capacity(device))
                key.append(arg_names[idx] if idx < len(arg_names) else idx)
                # tuple(arg.shape), not arg.shape: torch.Size would change the
                # str() of the key and invalidate on-disk autotune caches.
                key.append(tuple(arg.shape))
                # If stride != 0, 1, we just cache it as 2 (strides are never negative)
                key.append(tuple([s if s < 2 else 2 for s in arg.stride()]))
                key.append(arg.dtype)
        # Include tensors accepted via **kwargs too (e.g. epilogue operands).
        for name, arg in kwargs.items():
            if isinstance(arg, Tensor):
                if device is None and arg.is_cuda:
                    device = arg.device
                    key.append(get_device_capacity(device))
                key.append(name)
                key.append(tuple(arg.shape))
                key.append(tuple([s if s < 2 else 2 for s in arg.stride()]))
                key.append(arg.dtype)
        if self.extra_key_fn is not None:
            key.append(self.extra_key_fn(dict(zip(arg_names, args)) | kwargs))
        key = tuple(key)
        config = self.cache.get(key)
        if config is not None:
            return config
        return self._resolve_miss(key, device, args, kwargs)

    def prune_configs(self, named, kwargs):
        configs = self.configs
        if self.early_config_prune:
            configs = self.early_config_prune(configs, named, **kwargs)
        if not self.perf_model:
            return configs

        top_k = self.configs_top_k
        if isinstance(top_k, float) and top_k <= 1.0:
            top_k = int(len(self.configs) * top_k)
        elif not isinstance(top_k, int):
            raise TypeError("top_k must be a fraction <= 1.0 or an integer")
        if len(configs) <= top_k:
            return configs

        def estimate(config):
            return self.perf_model(**named, **kwargs, **config.all_kwargs())

        return sorted(configs, key=estimate)[:top_k]


class AutotuneConfig:
    """
    An object that represents a possible kernel configuration for the auto-tuner to try.

    :ivar kwargs: a dictionary of meta-parameters to pass to the kernel as keyword arguments.
    :type kwargs: dict[Str, Any]
    """

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __setstate__(self, state):
        self.kwargs = state.get("kwargs", {})

    def all_kwargs(self):
        return self.kwargs

    def __str__(self):
        return ", ".join(f"{k}: {v}" for k, v in self.kwargs.items())

    def __hash__(self):
        return hash(tuple(self.all_kwargs().items()))

    def __eq__(self, other):
        self_tuple = tuple(self.all_kwargs().items())
        other_tuple = tuple(other.all_kwargs().items())
        return self_tuple == other_tuple


def autotune(
    configs,
    key=None,
    prune_configs_by=None,
    restore_value=None,
    do_bench=None,
    cache_results=True,
    extra_key_fn=None,
    fallback=None,
):
    """Tune on private copies of explicit tensor arguments.

    Key on tensor metadata, the scalar names in ``key``, and optionally
    ``extra_key_fn(named_args)``. The pruner can supply ``early_config_prune``,
    a ``perf_model``, and ``top_k`` (count or fraction of the full space).

    By default, time rotating CUDA graphs. Trials must be safe to replay:
    don't capture mutable inputs in closures or opaque objects. A custom
    ``do_bench(fn, quantiles=...)`` or ``restore_value`` uses one private set
    instead, resetting the named tensors before each timed invocation.

    Set ``cache_results=False`` to opt out of disk caching, or
    ``QUACK_PRINT_AUTOTUNING=1`` to log measurements. ``fallback`` is an optional
    AutotuneConfig to execute if tuning runs out of memory.
    """

    if key is None:
        key = []

    def decorator(fn):
        return Autotuner(
            fn,
            key,
            configs,
            restore_value=restore_value,
            prune_configs_by=prune_configs_by,
            do_bench=do_bench,
            cache_results=cache_results,
            extra_key_fn=extra_key_fn,
            fallback=fallback,
        )

    return decorator
