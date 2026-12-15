# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.
"""pytest configuration for quack kernel tests.

Kernel-compile workflow (implemented by the reusable
`quack.testing.pytest_plugin` plugin loaded below — downstream projects opt
in with the same `pytest_plugins =` line):

  --async-compile[=N]  Single-pass workflow: on a kernel-compile cache miss,
                       the compile is shipped to a pool of N CPU workers
                       (forkserver sidecar: ~0.1 s/worker, GPU-blind), the
                       test is deferred, other tests run meanwhile, and the
                       deferred test retries once its .o is exported.
                       Zero overhead when the cache is warm. Works with and
                       without xdist.

Single-pass workflow (cold or warm cache, after changing kernel source):
  pytest tests/test_softmax.py --async-compile=16      # compiles overlap tests
  pytest tests/ -n 8 --async-compile=32

Multi-GPU with xdist:
  pytest tests/ -n 4                                   # workers round-robin across GPUs
"""

import gc
import itertools
import json
import logging
import os
import subprocess
import tempfile
from collections import defaultdict
from getpass import getuser
from pathlib import Path

import pytest

# PyTorch Inductor (seen on 2.15) can lose a Triton compile job when it restarts its
# compile-worker pool after quiescing it, which it does after a minute without jobs: the
# first run of a cpp_wrapper graph then waits forever in run_triton_kernel_with_autotune.
# Keep the pool up. (CI compiles in-process, TORCHINDUCTOR_COMPILE_THREADS=1, for a hang of
# the same family; see gpu-test/action.yml.) Set before anything imports
# torch._inductor.config.
os.environ.setdefault("TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL", "0")


def _get_gpu_ids():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        gpu_ids = [g.strip() for g in visible.split(",") if g.strip()]
        if gpu_ids:
            return gpu_ids
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            gpu_ids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if gpu_ids:
                return gpu_ids
    except (FileNotFoundError,):
        pass
    logging.warning("Failed to get gpu ids, use default '0'")
    return ["0"]


def _setup_worker_logging(worker_id, tmp):
    """Configure per-worker file logging for easier debugging of parallel runs."""
    log_file = tmp / f"tests_{worker_id}.log"
    handler = logging.FileHandler(log_file, mode="w")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    logging.info("Worker %s logging to %s", worker_id, log_file)


def _assign_xdist_worker_gpu():
    """Narrow each xdist worker to one GPU before any CUDA-touching imports.

    Importing the reusable plugin as ``quack.testing.pytest_plugin`` first
    imports ``quack.__init__`` and CuTe/CUTLASS modules; those imports can call
    ``torch.cuda.is_available()``. If ``CUDA_VISIBLE_DEVICES`` still contains
    the full free-GPU list at that point, later narrowing inside
    ``pytest_configure`` is too late: CUDA has already cached the larger device
    set and workers can all default to logical GPU 0.
    """
    worker_id = os.environ.get("PYTEST_XDIST_WORKER")
    if not worker_id:
        return None
    worker_num = int(worker_id.replace("gw", ""))
    gpu_ids = _get_gpu_ids()
    assigned_gpu = gpu_ids[worker_num % len(gpu_ids)]
    os.environ.setdefault(
        "QUACK_XDIST_ORIGINAL_CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "")
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = assigned_gpu
    return worker_id, assigned_gpu, gpu_ids


_PRECONFIGURED_WORKER_GPU = _assign_xdist_worker_gpu()

# The `--async-compile` pool and defer-and-retry loop
# live in the reusable plugin. We defer to it only after xdist workers
# have been narrowed to a single GPU, because importing the `quack` package can
# touch CUDA via CUTLASS/PyTorch.
pytest_plugins = ["quack.testing.pytest_plugin"]


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "long_running: takes seconds (nested pytest sessions, autotuning); under"
        " --dist worksteal these tests start early, spread over the workers"
        " (pytest_collection_modifyitems)",
    )
    # Compile-only context lifecycle is owned by quack.testing.pytest_plugin.
    # This hook handles only project-specific concerns: xdist GPU assignment
    # logging. The actual assignment happens at conftest import time above so
    # it beats CUDA-touching imports from the reusable plugin.
    worker_id = os.environ.get("PYTEST_XDIST_WORKER")
    if worker_id:
        tmp = Path(tempfile.gettempdir()) / getuser() / "quack_tests"
        tmp.mkdir(parents=True, exist_ok=True)
        assignment = _PRECONFIGURED_WORKER_GPU or _assign_xdist_worker_gpu()
        _setup_worker_logging(worker_id, tmp)
        if assignment is not None:
            assigned_worker, assigned_gpu, gpu_ids = assignment
            logging.info(
                "Worker %s assigned CUDA_VISIBLE_DEVICES=%s from visible GPUs %s",
                assigned_worker,
                assigned_gpu,
                gpu_ids,
            )
    import torch

    torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.accumulated_cache_size_limit = 1024


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    """Tell xdist workers the controller's ``--dist`` mode: a worker's own
    ``config.option.dist`` reads "no"."""
    node.workerinput["dist"] = node.config.getvalue("dist")


@pytest.hookimpl(trylast=True)  # after -k/-m/--deselect: the shares are of what runs
def pytest_collection_modifyitems(config, items):
    """Under ``--dist worksteal``, start the ``long_running`` tests early, spread
    over the workers.

    worksteal (CI) first hands each worker one contiguous share of the
    collection; an idle worker then steals the far half of the longest queue.
    Collected in place, test_async_compile.py's nested sessions (a third of a
    warm run's test time) all sat in one share, and the ones stolen from it at
    the end ran last: the slowest worker finished ~8 s after the mean. Each
    share now gets a round-robin slice of them a quarter of the way in, out of
    reach of steals, so they run side by side and short tests fill in the end.
    Not at the very start: on a cold run, the tests before them queue compiles
    for the pool to work through while the nested sessions run.

    Other modes are left alone: ``load`` hands out tests in small batches, so
    the shares above do not exist, and ``loadscope``/``loadfile`` keep a
    module's tests on one worker regardless of order.
    """
    workerinput = getattr(config, "workerinput", {})
    if workerinput.get("dist") == "worksteal":
        _spread_long_running(items, workerinput["workercount"])


def _spread_long_running(items, n_workers):
    long_running = [item for item in items if item.get_closest_marker("long_running")]
    if n_workers < 2 or not long_running:
        return
    rest = iter([item for item in items if not item.get_closest_marker("long_running")])
    spread, start = [], 0
    for i in range(n_workers):
        # worksteal's first split: each worker in turn gets an even share of what is left.
        share = (len(items) - start) // (n_workers - i)
        mine = long_running[i::n_workers]
        offset = max(0, min(share // 4, share - len(mine)))
        spread += itertools.islice(rest, max(0, start + offset - len(spread)))
        spread += mine
        start += share
        spread += itertools.islice(rest, max(0, start - len(spread)))
    items[:] = spread + list(rest)


def pytest_collection_finish(session):
    """Print a summary of collected tests grouped by file and function."""
    if not session.items:
        return
    counts = defaultdict(lambda: defaultdict(int))
    for item in session.items:
        file_name = item.location[0]
        func_name = item.originalname if hasattr(item, "originalname") else item.name
        counts[file_name][func_name] += 1
    summary = {f: dict(funcs) for f, funcs in sorted(counts.items())}
    total = len(session.items)
    session.config.pluginmanager.get_plugin("terminalreporter").write_line(
        f"Collected {total} tests: {json.dumps(summary, indent=2)}"
    )


# Compile-only error-swallow hooks live in quack.testing.pytest_plugin. The
# only normal-mode hook we keep here is the OOM-retry, which is QuACK-specific.


@pytest.fixture
def through_pool(tmp_path, monkeypatch):
    """``through_pool(call, cold=())`` runs ``call()`` so that the kernels it
    needs must compile in the async pool: a fresh cache directory makes them
    cold on disk, and the call is retried until their ``.o`` files land.
    ``cold`` lists jit-cached compile functions whose in-memory entries are
    set aside meanwhile (another test may have compiled the same kernel in
    this process). Returns ``(call's result, kernels the pool submitted)``;
    fails if any kernel compiled in-process instead (a refused submit, a
    failed worker, an unloadable ``.o``), or if the pool finishes no compile
    for ``timeout`` seconds."""
    import time
    import warnings

    import quack.cache as cache_state
    from quack.cache import async_compile

    monkeypatch.setattr(cache_state, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache_state, "CACHE_ENABLED", True)

    def run(call, cold=(), timeout=180):
        from unittest.mock import patch

        saved = [(fn, dict(fn.cache)) for fn in cold]
        for fn, _ in saved:
            fn.cache.clear()
        try:
            with async_compile.pool_scope() as pool:
                before, n_fallbacks = pool.n_submitted, len(async_compile._fallbacks)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    # Time out only while the pool makes no progress: these
                    # kernels queue behind every compile submitted before
                    # them, which on a cold, loaded run outlasts any fixed
                    # budget.
                    done, stalled_since = pool.stats()["done"], time.monotonic()
                    poll = pool.poll

                    def check_progress(job):
                        nonlocal done, stalled_since
                        if (now_done := pool.stats()["done"]) != done:
                            done, stalled_since = now_done, time.monotonic()
                        job.deadline = max(job.deadline, stalled_since + timeout)
                        state, detail = poll(job)
                        if state == "pending":
                            assert time.monotonic() - stalled_since < timeout, (
                                f"the pool finished no compile in {timeout} s"
                            )
                        return state, detail

                    # The blocking and deferring paths (including helper threads)
                    # share poll(), not the exception handler below.
                    with patch.object(pool, "poll", check_progress):
                        replay = async_compile.Replay()
                        while True:
                            try:
                                with replay.attempt():
                                    result = call()
                                break
                            except async_compile.CompilePending as exc:
                                replay.defer(exc.job)
                            while not replay.ready(pool):
                                time.sleep(0.2)
                failed = [
                    str(w.message) for w in caught if "async compile failed" in str(w.message)
                ]
                assert not failed, f"pool worker failed, compiled in-process instead: {failed}"
                # left in the log: the session's own report still attributes them
                in_process = async_compile._fallbacks[n_fallbacks:]
                assert not in_process, f"compiled in-process instead: {in_process}"
                return result, pool.n_submitted - before
        finally:
            for fn, entries in saved:
                fn.cache.update(entries)

    return run


def _is_oom(exc_type, exc_val):
    """Check if an exception is a CUDA out-of-memory error."""
    import torch

    if issubclass(exc_type, torch.OutOfMemoryError):
        return True
    if issubclass(exc_type, RuntimeError) and "out of memory" in str(exc_val).lower():
        return True
    # Kernel-side allocations fail outside torch's allocator. cutlass-dsl >= 4.8
    # reports them as CUDADialectError ("cudaErrorMemoryAllocation ... CUDA out of
    # memory error"), which derives from Exception, not RuntimeError. Match that
    # class by name (no cutlass import here) rather than any exception whose text
    # mentions memory, so e.g. an AssertionError quoting captured output is not retried.
    if any(c.__name__ in ("CUDADialectError", "DSLCudaRuntimeError") for c in exc_type.__mro__):
        return "out of memory" in str(exc_val).lower()
    return False


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """Retry once on CUDA OOM after freeing GPU memory.

    The retry runs inside this hookwrapper's *teardown* (the code after
    ``yield``), and pluggy's contract for old-style hookwrappers is that
    teardown code must not raise: an escaping exception triggers
    ``PluggyTeardownRaisedWarning`` and skips the remaining (outer) wrapper
    teardowns (see pluggy ``_callers.py::_multicall``). So everything the
    retried ``item.runtest()`` raises must be routed through the pluggy
    ``Result`` (``outcome``), never re-raised.

    The case that found this (CI, shared GPU + cold kernel cache): a test
    OOMs while allocating its *inputs* (before any kernel call), memory is
    freed, and the retry then reaches ``jit_cache`` where a cold ``.o`` miss
    under ``--async-compile`` raises ``CompilePending`` — a ``BaseException``
    by design, so nothing below can swallow it. Letting it escape here meant:

    * pluggy warned (``PluggyTeardownRaisedWarning: CompilePending: kernel
      compile pending in pool: _compile_rmsnorm_bwd [...]``), and
    * the defer machinery in ``quack.testing.pytest_plugin`` (whose own
      ``pytest_runtest_call`` wrapper had already run, or was skipped by the
      teardown abort) never saw it, so ``item._quack_pending_job`` stayed
      unset and the test was reported from this half-run attempt instead of
      being deferred and retried once its ``.o`` landed.

    Hence the shape below: ``CompilePending`` is handed to the defer
    machinery exactly the way the plugin's ``pytest_runtest_call`` does
    (``_quack_pending_job`` + force-pass; the defer loop discards this
    attempt's reports and re-runs the test later), and any other retry
    exception — including a second OOM — becomes the recorded outcome via
    ``force_exception`` so it is reported as an ordinary failure.

    Regression test:
    ``tests/test_async_compile.py::test_oom_retry_compile_pending_defers_not_warns``.
    """
    outcome = yield
    if outcome.excinfo is not None and _is_oom(*outcome.excinfo[:2]):
        import torch

        logging.warning("OOM in %s, freeing GPU memory and retrying once", item.nodeid)
        gc.collect()
        torch.cuda.empty_cache()
        try:
            item.runtest()
        except BaseException as e:
            from quack.cache.async_compile import CompilePending

            if isinstance(e, CompilePending):
                from quack.testing.pytest_plugin import _defer_compile_pending_call

                _defer_compile_pending_call(item, e)
                outcome.force_result(None)
            else:
                # Real retry failure: report it through the outcome instead
                # of raising out of the teardown (see docstring).
                outcome.force_exception(e)
        else:
            outcome.force_result(None)
