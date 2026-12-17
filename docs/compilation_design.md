# Compiling a kernel once

For environment variables, examples and the pytest workflow, see [Caching and parallel compilation](caching_and_parallel_compilation.md).

A cold GEMM compilation can take seconds. A tuning sweep might need a hundred of
them. CPU workers can build the next kernels while the GPU times one that's ready.
The hard part is making that optimization invisible to the caller:

> Given the same specialization and compilation environment, local and worker
> builds must produce interchangeable code. Losing the pool must not prevent a
> valid kernel from running or hide an invalid kernel's compiler error.

The caller needs a **callable**. A worker owes the caller a **file**. This
distinction determines where caching belongs. A worker may have a perfectly
good callable in memory and still have done nothing for the caller. For instance,
an enum and its integer value can compare equal in a Python dictionary but produce
different serialized keys. Clearing the worker's dictionary before every request
addresses that example but not a worker using the wrong source tree or cache root.

## The consumer names the object; the worker builds it

Keep `@jit_cache` and the per-function memory lookup. On a miss, the consumer
chooses the object path **once**. A worker calls the underlying compile function,
not the decorator. It doesn't clear caches, set `CACHE_DIR`, or reserialize the
arguments to decide where its output should go.

```text
memory hit  → return the callable
disk off or no stable compiler binding → compile locally and remember the callable
disk hit    → load and remember the callable
disk miss   → if a pool is available, join or submit work for this path
                defer: yield the work item; retry the lookup when ready
                wait:  wait for the same job; retry the load
              otherwise, or if offloading fails, recheck and build locally
```

Only three pieces of data cross these boundaries. They are internal to the cache:

| Data | Representation | Lifetime |
| --- | --- | --- |
| Artifact | Absolute `.o` path; derive the sibling `.lock` from it | Shared across processes |
| Request | Path, registered source roots, compiler module and origin, qualified name and serialized `(args, kwargs)` | Until worker delivery |
| Job | Path, deadline and either a future or an indication that another process holds the lock | One outstanding build; retries can retain its result |

The file is the only way compiled code moves between processes. A job completion
is a reason to try reading, not a second cache of compiled kernels. Only the JIT
loads a callable and counts a hit. It preserves `cache_clear()` and the
[dispatch invalidation hook](../quack/dispatch/runtime.py) so a cached launch
cannot outlive the kernel it references.

## When can two requests share code?

```text
environment    = digest(sources, runtime ABI, dispatch arch, compiler target)
specialization = digest(module, module origin, qualname, positional args, sorted keyword items)
path           = <absolute cache root>/<environment>/<specialization>.o
```

**Environment.** Bind one immutable compile environment per process. Snapshot
QuACK and registered `EXTRA_SOURCE_DIRS` before the first persistent lookup.
Fingerprint source contents and relative paths, Python and host ABI, CUTLASS and
TVM-FFI versions, and the effective code generation target. Include toolchain
versions and code generation options that can vary within a shared cache, or
isolate such builds under separate roots. Register source roots and set compiler
options before first use; changing source or target requires a fresh process.
Switching the cache *directory* does not change the environment.

Dispatch and compilation targets answer different questions. A proxy test with
`QUACK_ARCH=120` on H100 traces SM120 code but needs a binary loadable on SM90.
Keep the full compiler target, including suffixes such as `a`. Compare the target
latched by the DSL, not just `CUTE_DSL_ARCH` or the current device ordinal. Two
GPUs with the same target can share objects. With no GPU or explicit DSL target,
`QUACK_ARCH` also supplies the compiler target for offline weight packing.
Reject an incompatible target at
device selection rather than reusing a memory hit or retargeting a live executor.

**Compiler identity.** Before looking on disk or submitting work, resolve the
module and qualified name back to the compiler. If that lookup fails or names a
different callable, use only the wrapper's memory cache. In particular, two
closures returned by `make(2)` and `make(3)` can have the same qualified name.
For persistent reuse, define one importable compiler and pass `2` or `3` as a
specialization argument. The JIT doesn't infer dependencies on mutable globals
or captured state. Source scans follow directory symlinks, including external
targets. Repeated directories contribute a reference to their first logical
path, so cycles terminate and retargeting a package alias changes the key.

**Specialization.** Include the module because two libraries can both define
`Softmax.compile`. Keep positional and keyword arguments separate in both cache
keys: a final positional tuple `("axis", 1)` isn't the keyword `axis=1`. Keep the
cheap positional-only memory key; tag keyword entries with a private separator.
An operation must normalize equivalent values before lookup and encode any
type distinction that matters to code generation. Equal memory keys must imply
interchangeable code, not necessarily identical serialized bytes.

Use the [mod digest](../quack/gemm_runtime/identity.py) for identity and
`cloudpickle` for transport. The cache doesn't know which strides affect a
kernel or whether two row widths use the same code. That belongs to the
operation. Reusing an [autotuning decision](autotune_design.md) across nearby
shapes doesn't require them to share a binary.

## A worker must earn the right to publish

Giving workers an explicit destination eliminates path disagreement, but it
also removes an accidental safeguard: a worker importing the wrong checkout
could now put incompatible code in the **right** directory.

1. Start the forkserver with the submitter's import search order. Setting
   `sys.path` in a worker initializer is too late to fix an already imported
   package. Preload `quack.cache` without touching CUDA. The
   [worker initializer](../quack/cache/_worker.py) hides GPUs only in QuACK's
   own workers, not in other processes using the same forkserver. When QuACK
   starts the server, its preload hook signals readiness. The first caller waits
   outside the pool lock, with the job's deadline, before entering CPython's
   synchronous worker startup. An externally started server has no such hook.
2. Give the initializer independent dispatch and compiler targets. **Send source
   roots with the request**, not at pool startup. Pytest prewarms the pool before
   collection imports downstream packages that register their sources. Freeze the
   roots on the first disk lookup and reject changes on subsequent lookups.
   The worker fingerprints its **own** imported package and actual settings once
   per set of roots. Missing roots or an unverifiable target are not a match.
3. Before building, require `worker_environment == path.parent.name`. The
   expected digest is already in the path. On mismatch report both environments
   and import origins, bypass incompatible work, and compile locally. Don't
   compare absolute installation paths as a substitute for content identity.
4. Verify the compiler module's actual origin: relative to the fingerprinted
   QuACK tree for built-ins, absolute for downstream modules. A worker can
   hash the submitted source directories yet import a different checkout.
   Only remove QuACK's own wrapper. If the caller assigned `jit_cache(fn)`
   to an alias, the module may still bind `fn` with all its decorators intact.

Compilation takes metadata, not application tensors, and never launches a
kernel. Anything inferred from a live device must be made explicit if it changes
the generated code. For example, [occupancy-two GEMMs](../quack/gemm_kernel/reg_acc.py)
specify a shared-memory carveout that a GPU-blind compiler cannot infer. Matching
output values alone wouldn't catch a missing launch attribute.

## Atomic replacement protects readers; locks avoid duplicate work

Use one build-and-publish helper for both paths. Its inputs are a path and an
uncached compile operation. The consumer can use the returned callable; a worker
reports only whether the object is available.

1. **Read without modifying the cache.** On filesystems with POSIX atomic
   replacement, opening the path gets a complete object or a miss. Keep the
   shared read lock on Windows where an open file can block replacement.
   A failed load is not proof of corruption: the reader may be out of GPU memory.
   Never unlink an object because one reader failed to load it.
2. **Take the per-key exclusive lock and recheck.** A racing producer may have
   finished. A worker can skip a present file without initializing CUDA. A
   consumer tries to load it. An unreadable object goes directly to local
   recovery, not another worker that would just see the same file.
3. **Compile under the lock.** Export beside the destination using
   [`atomic_output`](../quack/cache/disk.py). Replace only after a successful
   export. A crash or failed repair leaves the prior object intact. Never
   unlink a live lock file: another writer could lock a different inode.

Unwritable storage, lock timeout or export failure must not discard a successful
local compile. If the lock can't be acquired, compile locally **without**
publishing, rather than racing the owner. A worker unable to publish returns a
failure. Catch lock timeouts only at acquisition; never retry a compiler
`RuntimeError` as if it were a timeout.

## One job table per executor

Share in-flight work wherever the executor is shared. In ordinary use that
means one process-wide table; pytest can own its session executor. A sweep
borrows the executor and changes policy on its thread, not ownership. Leaving
a sweep cannot cancel another consumer's job. Key the table by the **full
path**: a test requesting the same kernel in a fresh root needs a new file.

Serialize lookup-and-submit, executor shutdown and startup bookkeeping, not
compilation, disk loads or waiting. In particular, overlapping submissions must
not nest swaps of `sys.modules["__main__"]`. Serializing QuACK's submits doesn't
make this process-global startup workaround invisible to unrelated threads.

The [pool](../quack/cache/async_compile.py) has two coordination operations: `get_or_submit(path, …)` joins or creates
a job, and `poll(job)` returns a state and optional diagnostic. `pending` means wait;
`failed`, `unshippable` and `missing_object` mean compile locally.
`retry` means re-enter the JIT, not that a file is guaranteed to exist.
Only a new submission needs to serialize the arguments. Both blocking and
replaying callers use the same readiness check:

| Observation | Action |
| --- | --- |
| File exists | Wake consumers to try loading it, even if a redundant future is still queued. |
| Another process holds the lock | Track the path without occupying a worker. If released without an object, wake the caller to re-enter `get_or_submit` with its arguments and the original deadline. |
| Submitted future unfinished | Pending. `Future.running()` can still mean queued. |
| Worker error, cancellation, success without a file, or expired wait | Return a reason for local fallback, not a cached kernel failure. |
| Broken or shut-down executor | Reject new submissions without reserving keys. Later scopes bypass the dead executor too. |

**Poll before checking time.** Use one absolute end-to-end deadline per job,
including queueing and foreign writers. Budget for both queue and build time
(initially 600 + 180 seconds), not just an isolated compile. This deliberately
trades slower detection of a hung compiler for a bound that requires no guess
about who owns a lock or when a future actually started. A foreign lock that
comes and goes neither spends a separate compile allowance nor restarts the
clock. This bounds waiting, not the subsequent local build.

**Executor health is independent of a job's deadline.** Start the stall clock
before the first outstanding local submission, including the cost of starting
workers. Only a finished future advances it, even if its original waiter has
already given up. More submissions, a foreign publication and timed-out waits
aren't progress. If outstanding local work makes no progress for a whole stall
interval, bypass the executor and stop its workers if QuACK owns them. Never
stop a borrowed executor. The watchdog is checked on submit, poll and shutdown;
it is not a background timer.

Retire terminal entries from the in-flight table. A deferred caller keeps the
job handle, not the exception or its traceback. On failure it compiles that
path locally, remembering the failure across further attempts of this work
item. A later independent miss can try again. A single job timeout in a healthy
pool doesn't kill a worker; a late publication still follows the same lock and recheck.

Keep per-attempt diagnostics separate from the table. On local
failure, attach the worker error to the original exception. On local success,
report the missed offload to strict CI. An abandoned failed request with no
object must remain visible to the test that requested it.

## Only the caller knows whether replay is safe

| Policy | On a cold miss | Why |
| --- | --- | --- |
| Local | Compile here | No pool, explicit suppression, or recovery. |
| Wait | Submit or join, then block on readiness | A C++ dispatcher cannot propagate `CompilePending`. Strict CI still needs to exercise the worker path. |
| Defer | Yield a lightweight job handle via `CompilePending` | A replayable caller can work on something else. |

`wait` is a loop over the same readiness check, not another scheduler. Pool
availability alone never authorizes replay. Only a test attempt or a private
benchmark trial opts in. A helper thread with access to a session pool waits
unless it has its own replay scope. A tuning sweep inside a waiting custom op
can defer its own trials and restore wait mode on exit. Explicit suppression
wins over both, including pytest's session-wide synchronous retry.

The [autotuner](../quack/autotuner.py) refills private buffers. The
[pytest plugin](../quack/testing/pytest_plugin.py) releases traceback-held
tensors, restores fixtures and accounts for graphs traced by an abandoned
attempt. Neither may replay an arbitrary application launch. Keep separate
queues. Each counts progress for **its own item**: 20 distinct completed kernels
are not 20 retries on one unresolved key. `Replay` forces a synchronous attempt
after `_MAX_REPEAT_DEFERRALS` consecutive repeats or `_MAX_SPECIALIZATIONS`
distinct specializations. A fresh pytest `tmp_path` changes the delivery path,
not the specialization, so it doesn't count as progress. Outcomes stay keyed by
full path. The caller still owns the queue and cleanup.

## What stays out, and how to verify it

Keep the process pool, `.o` handoff, semantic digests and filesystem
helpers. No compile service, public future API, common test/benchmark scheduler,
or general cache framework is needed. The useful abstraction is the boundary
between naming an object, producing it and waiting for it.

- [Cache tests](../tests/test_cache.py) and [artifact probes](../tests/test_compile_artifacts.py): race readers and writers, interrupt
  export, fail a load on a valid object and fail repair. Verify the prior file
  survives and a local compiler error is raised once. Measure warm hits separately.
- [Pool tests](../tests/test_async_compile.py): vary checkout, extra source
  roots, target, cache directory and arguments equal only in memory. Require the
  exact requested file or a reported fallback. Kill a worker and request a
  **second** cold key. Exercise concurrent joins, nested scopes and helper threads.
- With a fake clock cover a queued job behind a slow neighbor, a foreign lock
  acquired and released mid-queue, completion observed after the deadline, a
  permanent stall, and a test discovering many distinct kernels. Run strict
  pytest both with and without xdist.
- Compare fresh local, worker and warm-process launches against the same numeric
  reference. Check device-dependent attributes as in the
  [W4](../tests/test_gemm_w4.py) and [softmax](../tests/test_softmax.py) object
  comparisons. Byte equality is useful for deterministic
  builds, not a requirement on every compiler.
