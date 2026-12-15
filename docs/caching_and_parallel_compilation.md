# Caching and Parallel Compilation

QuACK compiles CUDA kernels at runtime via CuTe DSL. Compiling a reduction can take
0.5–1 s; a large GEMM can take 10 s or more. A test run or tuning sweep may need
hundreds of specializations. QuACK caches the compiled code and overlaps cold
compiles with useful work: a test or tuning candidate waiting on a kernel yields
to one that's ready to run.

This guide covers the current implementation. See [Compiling a kernel
once](compilation_design.md) for the reasoning behind the worker and cache contracts.

## Two independent caches

A tuning decision answers **which configuration should run for this workload?**
A JIT lookup answers **do we already have code for this specialization?** A sweep can need
many objects; a single object can serve many shapes. A tuning hit can still require
compilation, and a warm object cache doesn't eliminate the need to time a new shape.

| Cache | In memory | On disk (relative to its root) |
|---|---|---|
| [JIT](../quack/cache/jit.py) | Compiled callable per compile function and arguments | `<environment>/<specialization>.o` |
| [Autotuning](../quack/autotuner.py) | Selected configuration per tuner and call key | `<tuning digest>/<label>.autotune.json` |

Both use [`quack/cache/disk.py`](../quack/cache/disk.py) for directory resolution,
SHA-256 hex digests and atomic publication. `atomic_output` gives each writer a
unique temporary path beside the destination, then replaces the destination only
after success. This keeps incomplete writes invisible even across machines sharing
a cache. To avoid duplicate work, both caches lock cold misses per key and
recheck for a published result after acquiring the lock.

## The JIT cache

Compile functions such as [`_compile_gemm_epi`](../quack/gemm_runtime/host.py) and
[`Softmax.compile`](../quack/softmax.py) describe specializations independently of
the tensors used to launch them. For example, softmax specializes on the row width
and vectorization, but the same kernel can handle different row counts:

```python
@staticmethod
@jit_cache
def compile(dtype, out_dtype, N, vecsize=None):
    vecsize = vecsize or default_vecsize(N, dtype, out_dtype)
    params = Softmax.signature(dtype, out_dtype, N, vecsize)
    return compile_kernel(Softmax(dtype, N, vecsize=vecsize), params)
```

Two properties let workers compile independently of the caller:

- **They are tensor-free.** A worker can reconstruct a specialization from serializable
  metadata (dtypes, flags, config dataclasses, epilogue and transform mods). It never
  needs the application's tensor storage.
- **They never launch kernels.** Compilation and launch are separated at this boundary,
  and the compile path must work without a live device.

### In-Memory Cache

Each compile function has a `dict` keyed on its positional and keyword arguments. Within a single
process, calling the same kernel config twice skips compilation and disk I/O entirely.

### Disk Cache

Only importable compiler bindings participate in disk caching and worker
submission. Factory-local functions and `__main__` stay in memory. Put varying
values in explicit arguments rather than captured state. For an eligible
in-memory miss, the JIT hashes a pickled tuple containing the compile
function's module, origin and qualified name, positional arguments and sorted
keyword items. `_disk_key` substitutes
`__quack_cache_key__()` where available, including inside tuples, so two equivalent
mods can identify the same object without relying on Python object identity.

The parent directory fingerprints QuACK and registered source trees, Python
and host ABI, CUTLASS and TVM-FFI versions, PyTorch's CUDA version, ptxas path
and options, dispatch architecture and actual DSL target. Register downstream
source roots in `quack.cache.EXTRA_SOURCE_DIRS` before the first JIT disk lookup.
Directory symlinks are followed, so choose roots whose linked trees should also
participate in invalidation. Cycles and aliases do not cause repeated scans.
Pool startup can precede registration. Keep sources and options fixed after that. Use a
fresh process after edits and separate roots for external toolchains not
distinguished by the fingerprint. The tuning cache has its own identity
(see [Autotuning](#autotuning)).

With cutlass-dsl >= 4.4.2, `tvm_ffi` loads `.o` files directly (~1 ms) — no
`.o` → `.so` link step, no distutils.

### Cache Miss Flow

```text
@jit_cache wrapper
  ├─ Memory hit → return callable
  ├─ Disk disabled → compile locally; remember in memory
  ├─ Object exists → try to load it
  ├─ Pool active and key can be shipped?
  │    ├─ Another process holds the lock → track its work as external
  │    ├─ New local key → submit to a CPU worker
  │    ├─ Pending → defer the caller, or block inside wait_pool()
  │    ├─ Ready → retry the lookup
  │    └─ Failed → retry locally for a useful traceback
  └─ Local compile → acquire exclusive lock, recheck, compile and publish
```

If the exclusive lock times out, compile locally without publishing. If export
fails, the compiled callable still works in this process. An object that
cannot be loaded is never deleted: a successful local rebuild replaces it
atomically. This protects other readers when only this process is out of memory.

### Concurrency Safety

Parallel test workers and sweeps can request the same key. `FileLock` uses
`fcntl.flock` on Unix and [`LockFileEx`](../quack/cache/_filelock.py) on Windows:

- On POSIX, readers rely on atomic replacement. On Windows, a **shared lock**
  protects the reader against a concurrent attempt to replace an open file.
- An **exclusive lock** covers the compile itself, not just the export. A waiter
  rechecks the object after acquiring the lock, so it can reuse the first writer's work.
- A nonblocking shared-lock probe detects an exclusive holder. A consumer can defer
  instead of spending a worker slot waiting for another process. If that process
  releases the lock without publishing, the caller can resubmit within the same deadline.

### Environment Controls

| Variable | Default | Description |
|---|---|---|
| `QUACK_CACHE_ENABLED` | `1` | `0` disables the JIT disk cache and its worker handoff, not in-memory caching or tuning records. |
| `QUACK_CACHE_DIR` | `<system temp>/<user>/quack_cache` | Override the JIT root. If explicitly set, also serves as the tuning root unless overridden separately. |

## The async compile pool

### The Constraints

1. **`cute.compile()` is not thread-safe** — MLIR uses thread-local state, so threads
   are out; parallelism must be process-based.
2. **`fork()` after CUDA init is unsafe** — the consuming process has a CUDA context
   and threads; forking it is undefined behavior.
3. **Compiled kernels aren't picklable** — a worker can't send the result back through
   a pipe.

### Deferring and retrying with `CompilePending`

The submitter chooses the absolute output path. A worker validates its own
environment against the fingerprint in the path, resolves the function by
module and qualified name and calls the undecorated compiler with the supplied
arguments. The worker and local compiler share the writer lock, recheck and
atomic export. Only status travels back through the pool.

A pool tracks jobs by full object path, not specialization alone. A session
pool belongs to pytest; otherwise sweeps borrow a process-wide pool. Its
visibility to a caller and that caller's permission to replay are separate:

- **Defer** inside a replayable attempt. `CompilePending` carries a job handle.
  It derives from `BaseException` so an ordinary exception handler cannot
  mistake an unfinished trial for a rejection or an unfinished test for a pass.
  The scheduler keeps the handle, not the exception or its traceback.
- **Wait** inside an opaque C++ dispatch boundary or a thread without a replay
  scope. Waiters poll the same job. They don't unwind through C++ and don't
  give up worker coverage under `--async-compile-strict`.
- **Compile locally** when there is no pool, when it is suppressed, or when
  offload fails. A failed worker is not proof of an invalid kernel. If local
  compilation fails too, its exception carries the worker's error as a note.

The pool checks for completion before checking a job's 780 s deadline,
including queueing and other processes' work. A timed-out job falls back locally
for that path. Separately, a broken executor or one with outstanding work and
no completed future for 780 s is bypassed on future misses. On a detected stall,
only QuACK-owned workers are stopped. A work item gets a synchronous attempt
after 20 consecutive repeats or 256 distinct specializations. A new specialization
resets the repeat counter; changing the cache directory does not. See the
[replay policy](compilation_design.md#only-the-caller-knows-whether-replay-is-safe).

### Worker Startup: Forkserver Sidecar

With `forkserver`, one sidecar process pays the import cost once and workers fork
from it copy-on-write. With `spawn` (the Windows default), each worker starts a
fresh interpreter instead.

- [`make_executor()`](../quack/cache/_worker.py) sets the forkserver to preload
  `quack.cache` using the submitter's import path, even if the working directory
  contains a different checkout. The [preload hook](../quack/cache/_forkserver.py)
  restores the original environment for subprocesses. This imports torch, cutlass and tvm_ffi (~13 s)
  once; each worker forks in ~0.1 s.
  Measured effect: pool CPU cost for a 130-key cold run dropped from ~11 CPU-min
  (spawn, 32 workers × import) to ~1 CPU-min.
- **Only QuACK's workers are GPU-blind.** The forkserver also starts unrelated
  processes. It must not hide their devices or guess their target from GPU 0.
  Each QuACK worker hides devices and applies two settings from the parent:
  `QUACK_ARCH` selects the dispatch path; `CUTE_DSL_ARCH` selects the ptxas target
  and defaults to the physical GPU when available. For example, a CI proxy run
  with `QUACK_ARCH=120` on H100 must still produce objects loadable on SM90.
  For CPU-only cross-compilation `QUACK_ARCH` also supplies the target in the
  absence of an explicit `CUTE_DSL_ARCH`. The worker
  pins the parent's actual target on the DSL singleton even after early imports.
- **Device-dependent launch attributes need care.**
  When `min_blocks_per_mp > 1` and `preferred_smem_carveout is None`, CuTe DSL's
  `_generate_kernel_attrs` can query the live CUDA driver for
  `MAX_SHARED_MEMORY_PER_MULTIPROCESSOR` to auto-compute the carveout percentage.
  In GPU-blind workers, 4.8.1 fails with `CUDA_ERROR_NOT_INITIALIZED` (falling back
  to in-process compilation) and 4.9.0 silently drops the carveout attribute with a
  warning (making pool `.o` files diverge from in-process `.o` files). Passing an
  explicit `preferred_smem_carveout` (e.g. `100` for occupancy-2 kernels that fill
  `smem_capacity // occupancy` per CTA, as in `GemmSm90`) bypasses the driver query
  for those GEMMs. The [W4 regression test](../tests/test_gemm_w4.py) compares
  the resulting object bytes; this is not a blanket rule to set every occupancy
  hint to the same carveout.
- **`_neutral_main()`**: multiprocessing child prep can re-execute the user's `__main__`
  script (`runpy.run_path`) so pickles referencing `__main__` resolve. Our tasks never
  reference `__main__`, and a user script with CUDA work at top level would kill every
  worker at spawn. Since executor workers spawn synchronously inside `submit`, masking
  `sys.modules["__main__"]` with an empty stub during submission avoids that replay. The change to
  `sys.modules` is process-wide even for a thread-local pool.
  (Inductor solves the same problem with a dedicated worker entrypoint.)
- **`prewarm()`**: at `pytest_configure` the plugin starts the forkserver with
  `multiprocessing.forkserver.ensure_running()`. This returns without waiting for
  the preload, so imports overlap collection. Submitting a no-op would wait for the
  first fork. The first submission waits for our preload hook outside the pool
  lock. Under `spawn`, `prewarm()` submits a no-op to start the first worker.

### Pool scopes

| API | Effect |
|---|---|
| `activate(jobs)` / `deactivate()` | Start or stop the session-wide pool owned by pytest. |
| `pool_scope()` | Borrow the session or enclosing pool, otherwise expose the shared pool on this thread. Temporarily clear wait mode so candidates can defer. |
| `wait_pool()` | Wait for cold keys on this thread without raising `CompilePending` through a dispatcher. |
| `suppress_pool()` | Compile in-process on this thread. Only the pytest session owner uses `session=True` to cover helper threads too. |
| `get_active_pool()` | Return the pool visible to this caller, or `None` if inactive or suppressed. |

The distinction matters when an application thread runs a sweep while a second
thread hits a cold kernel. The second thread must not inherit a temporary pool:
it has no retry loop to catch the deferral. Exiting a borrowed scope also must
not cancel another caller's work.

**Migrating a custom retry loop.** `CompilePending.sha` is diagnostic only:
two cache roots can request the same specialization. Poll `pool.poll(exc.job)`
instead of `pool.poll(exc.sha)`, or use a `Replay` per work item as in the
[autotuner](../quack/autotuner.py). Catch `CompilePending` outside
`with replay.attempt():`, call `replay.defer(exc.job)` and resume the item when
`replay.ready(pool)` returns true. This retains failed outcomes for local fallback.
The old `submit`, `submit_raw`, `mark_external`, `wait` and `orphaned(sha)`
bookkeeping is internal to the pool and replay now. Use `wait_pool()` around
non-replayable calls. The shared executor is no longer exposed through
`get_shared_executor()`; clients scheduling unrelated work should own their executor.

| Variable | Default | Description |
|---|---|---|
| `QUACK_ASYNC_COMPILE_START` | `forkserver` (`spawn` on Windows) | Set to `spawn` to disable the fork sidecar. |
| `QUACK_COMPILE_WORKERS` | `8` | Shared executor size for sweeps outside a session pool. |

## Autotuning

[`Autotuner.resolve(args, kwargs)`](../quack/autotuner.py) selects a configuration
without executing the winner on the supplied tensors. Eager callers then launch it
once. Trace-time GEMM can stop at the decision when it only needs the tile geometry.
See [Autotuning in QuACK](autotune_design.md) for key design, measurement
methodology and the contract for adding an operation.

### Compile/benchmark overlap

A memory hit skips locking, pruning and I/O. A process-wide reentrant lock serializes
misses because different tuners can compete for the same GPU. Each miss rechecks the
key under the lock, prunes candidates and checks the disk record before allocating
benchmark buffers. Sweep state belongs to this invocation, not the shared tuner.

There is no separate precompile pass. A priming launch on private copies of the
inputs discovers the actual JIT key before CUDA graph capture. If it defers,
`_run_candidates` rotates that candidate behind ready work. Other candidates can
run on the GPU while CPU workers compile. The sweep refills its copies before each
subsequent attempt, including retries: a candidate may have written some results
before reaching a second cold kernel. Aliases such as `C is out` share one private
storage, so repeated trials cannot accumulate into the caller's output.

The [autotuner's reuse rules](autotune_design.md#which-results-are-safe-to-reuse)
determine whether measurements stay process-local or reach disk. An OOM
fallback is a process-local decision, never a saved timing. A portable
filename is just a label; the module, qualified name and assigned function name
contribute to the digest. A filesystem error reading or publishing a record
leaves the tuner usable with its in-memory cache.

| Variable | Default | Description |
|---|---|---|
| `QUACK_CACHE_AUTOTUNING` | unset | `1` forces disk caching on. The `@autotune` decorator defaults to `cache_results=True`; direct `Autotuner` construction defaults to `False`. |
| `QUACK_AUTOTUNE_CACHE_DIR` | unset | Overrides `QUACK_CACHE_DIR` for JSON records. If neither is set, use `$QUACK_HOME/.quack/cache` (`QUACK_HOME` defaults to the home directory). |
| `QUACK_FORCE_CACHE_UPDATE` | unset | A nonempty value bypasses tuning disk reads, not in-memory hits. Use a fresh process to remeasure. |
| `QUACK_PRINT_AUTOTUNING` | unset | `1` logs candidate timings, failures and the selected configuration. |

## Single-Pass Test Workflow (`quack/testing/pytest_plugin.py`)

```bash
# One command, cold or warm cache:
pytest tests/test_softmax.py --async-compile=16
pytest tests/ -n 8 --dist worksteal --async-compile=32     # multi-GPU xdist
```

Cold runs cost ≈ warm + compile-critical-path (measured: warm 26 s, cold 29–39 s
in-session for a 398-test / 130-key set); warm runs submit nothing and pay nothing
beyond one idle sidecar import in the background.

### The runner (`_DeferAndRetry`), single process and xdist alike

The session's test loop — pytest's own, or xdist's `WorkerInteractor` — calls
`pytest_runtest_protocol` for each test. The plugin wraps that call (a wrapper that
encloses pytest's builtin ones): it first retries the deferred tests whose kernel is
ready, then runs the test.

- A deferred attempt's reports are discarded (no logging) and the test is retried once
  its compile key resolves — *without* re-running it until then (a poll, not a re-run). Under
  xdist the worker still sends `runtest_protocol_complete`, the master marks the item
  complete (order-independent `.remove()`) and **keeps streaming new items — skip-ahead
  comes for free**. Late reports temporarily repoint `WorkerInteractor.item_index`
  (the worker asserts report↔index consistency).
- Each attempt has a `pytest_runtest_protocol` hook call of its own, never nested in
  another test's: the loop's call for a first attempt, one the runner makes for a
  retry. pytest's per-test wrappers (warnings capture and filters, assertion hooks,
  faulthandler timeout) apply to that test alone, and other plugins' wrappers see each
  attempt once. The hook's result carries nothing (a wrapper may drop it): an attempt
  logs or defers itself.
- Tests still deferred when the loop ends are retried in a `pytest_runtestloop` wrapper
  (an xdist worker's channel is still open, so late reports flow normally). After a
  stop (`-x`/`--maxfail`, possibly by a failing retry), nothing more runs.
- A retry restores the previous attempt's result for the awaited path. Other
  cold keys can still defer. A forced synchronous attempt after repeated
  deferrals suppresses the pool for the whole test, including helper threads.
- Fixture-teardown scoping: `runtestprotocol` scopes teardown to a *predicted* next
  item, a retry breaks the prediction chain, and pytest asserts on the mismatch
  ("previous item was not torn down properly"), so the runner forces a full teardown
  whenever the item run differs from the prediction, as a teardown of the last test
  run (plain pytest runs those finalizers there): their warnings and errors are
  reported under that test.
- Deferral makes the call phase a pass (avoiding ~100 ms of failure-`longrepr`
  formatting per deferral) but leaves a setup-phase `CompilePending` a failure so
  pytest skips the body on half-built fixtures. Teardown errors on deferred attempts
  are still forwarded.

### Session-end integrity check

The report-early trick opens one hole: a worker that crashes with deferred items
stashed loses them *silently* (the master already counted them complete). At
`pytest_sessionfinish` the plugin diffs collected − reported − deselected nodeids; any
gap prints the missing tests and flips the exit status to failure.

### CI (`.github/actions/gpu-test/action.yml`)

CI uses `--dist worksteal`, eight compile processes per xdist worker, and
`--async-compile-strict` to surface unexpected in-process fallbacks. The persistent
`QUACK_CACHE_DIR` carries objects across runs. Tuning results
(`QUACK_AUTOTUNE_CACHE_DIR`) and Inductor/Triton caches are per run so one job's
measurement conditions don't determine another job's decisions.

## Tracing and execution

A mutation-only [`cute_op`](../quack/dsl/torch_library_op.py) needs no fake output;
a functional op supplies a shape-only fake. Neither fake needs to execute the real
kernel. [Dispatch](dispatch_design.md) can resolve a launch from the call
key, or invoke the op body when more work is needed. Separately, GEMM can resolve a
configuration outside fake-tensor mode on valid synthetic inputs when tracing needs
a concrete tile size. This is a tuning decision, not a side effect of a fake kernel.

## Key Files

| File | Role |
|------|------|
| [`quack/cache/disk.py`](../quack/cache/disk.py) | Cache roots, key digests, atomic writes, file locks and lock probes |
| [`quack/cache/jit.py`](../quack/cache/jit.py) | Environment and specialization identity, object loading and publication |
| [`quack/cache/async_compile.py`](../quack/cache/async_compile.py) | Job state, replay, pool scopes and wait policy |
| [`quack/cache/_worker.py`](../quack/cache/_worker.py) | Executor startup, worker initialization, environment validation and uncached compilation |
| [`quack/testing/pytest_plugin.py`](../quack/testing/pytest_plugin.py) | Deferred test scheduling, reports and session integrity |
| [`quack/autotuner.py`](../quack/autotuner.py) | Configuration resolution, candidate scheduling and timing records |
| [`quack/bench/bench_utils.py`](../quack/bench/bench_utils.py) | Private input sets and CUDA graph timing |
| [`tests/test_cache.py`](../tests/test_cache.py), [`tests/test_compile_artifacts.py`](../tests/test_compile_artifacts.py), [`tests/test_async_compile.py`](../tests/test_async_compile.py), [`tests/test_autotuner.py`](../tests/test_autotuner.py) | Regression tests for persistence, concurrency, retries and isolation |
