# Autotuning in QuACK

A GEMM tile that keeps the GPU busy for a large matrix can leave most of it idle for
a small one. The best choice also depends on the layout, epilogue, and GPU. QuACK
lets each operation define the legal choices and uses measurements to pick among them.

The central constraint is that **tuning may run a kernel hundreds of times, but the
application must see one execution**. Consider `gemm_add` with `C` and `out` pointing
to the same buffer. The caller expects `out += A @ B` once, regardless of how many
tiles the tuner tries, whether compilation defers a trial, or whether the choice
comes from a cache.

## Choosing a configuration and running it are separate operations

[`Autotuner.resolve(args, kwargs)`](../quack/autotuner.py) returns an `AutotuneConfig`.
It can run trials on private inputs, but never launches the winner on the supplied
tensors. Two callers need different things from that decision:

* **Eager execution** calls the kernel once with the selected configuration and the
  original arguments. This is the only invocation whose writes and return value count.
  It runs outside the benchmark's device, autograd, and dispatch-mode guards.
* **Trace-time GEMM** may need a tile size to determine a reduction buffer's shape
  before the graph can run. [The compiler adapter](../quack/gemm_runtime/torch_op.py)
  can resolve a configuration on synthetic tensors and stop there. Launching the
  winner on those tensors would produce an output nobody consumes.

A tuning decision is smaller than a launch plan. It specifies parameters such as
tile size and split-K factor. [GEMM's plan cache](gemm_interface_design.md) can
reuse the prepared launch directly, bypassing even the tuner lookup. The
[JIT cache](caching_and_parallel_compilation.md) serves a different purpose: it avoids compiling
the same kernel twice. A compiled kernel need not be the fastest choice for a call.

## Which calls can share a decision?

A hit must be cheap relative to launching a kernel. With one candidate there's
nothing to measure. Otherwise the tuner builds a tuple and checks an in-memory
dictionary before taking a lock, pruning candidates, switching devices, or doing I/O.

The key includes the compute capability of the first CUDA tensor and, for each
top-level tensor, its argument name or position, shape, dtype, and stride classes
(zero, one, or larger). These distinguish broadcast, contiguous, and strided axes
without tuning separately for every leading dimension. Scalar arguments named in
`key=` contribute `(name, value)` pairs when supplied. This makes positional and
keyword spellings agree without conflating `f(x, mode=True)` with `f(x, extra=True)`.

**A cached winner must be legal for every call sharing its key.** Pruning cannot
enforce that on a hit because it only runs on a miss. For example:

* [RMSNorm](../quack/rmsnorm_config.py) adds alignment information through
  `extra_key_fn`: views with identical shapes and stride classes can support different
  vector widths.
* [GEMM](../quack/gemm_runtime/autotune.py) flattens epilogue and transform operands
  into named keyword arguments so their tensor metadata participates in the key.
  Semantic digests distinguish different computations on otherwise identical tensors.

On a miss the op's pruner filters the candidate space. It knows constraints the
generic timer cannot infer, such as whether a tile fits shared memory or whether
a caller-provided sink can hold all the partial reductions. An optional performance
model can shortlist candidates to bound tuning time at the cost of potentially
excluding the fastest legal choice.

GEMM backward calls can force dynamic scheduling regardless of the candidate's
own scheduler flag. In that case the plain and epilogue pruners drop a static
candidate only if its exact dynamic twin is also legal. Unpaired tiles still
run, and an unforced sweep compares both schedulers.

## What makes a fair trial?

### Preserve the workload without touching caller storage

[`clone_l2_rotate_inputs`](../quack/bench/bench_utils.py) copies each underlying
storage once per input set and reconstructs views with their sizes, strides, and
offsets. The storage map spans positional and keyword arguments. In the
`gemm_add` example, cloning `C` and `out` independently would turn an in-place
accumulation into an out-of-place operation. Sharing one **private** storage
preserves the alias without exposing the caller to trial writes.

The sweep runs outside Dynamo tracing, with gradients and active dispatch modes
disabled. Otherwise training could retain trial intermediates for backward, or
selective activation checkpointing could save trial results for the real call.
Cloning protects tensor arguments, not arbitrary Python side effects. An op must
pass mutable tensors and seeds explicitly rather than capture them in a closure.

The sweep allocates its sets once and refills them outside the timed interval
before each subsequent candidate or retry. A candidate can write an intermediate
result before discovering that another kernel needs compilation. Its retry must
see the original values, not the partially updated ones.

Isolation between candidates does **not** imply a reset between launches within
a trial. CUDA graph replays reuse their buffers. If every invocation needs fresh
values, `restore_value` selects a callable timer that resets the named private
tensors before each invocation. The copy counts toward its timing. A custom
`do_bench` also uses one private set.

### Preserve values, not just shapes

Input values can change sustained GPU clocks enough to reverse the ranking.
For a BF16 8192³ GEMM on B200 with a 2×1 cluster, the two fastest of seven
configurations measured as follows:

| Both operands | 256×256 tile | 256×512 tile |
| --- | ---: | ---: |
| Zeros | **508 µs** (1965 MHz) | 517 µs (1965 MHz) |
| Standard normal | 812 µs (1260 MHz) | **786 µs** (1342 MHz) |

Each configuration used the same captured graph and buffer addresses for both
distributions. The measurements are medians of three rounds with alternating
order, at least 650 ms of warmup per distribution, and unlocked clocks.

Eager tuning therefore copies the actual values. The cache key omits tensor
contents: reading and hashing device data on every call would defeat a cheap
lookup. **Use representative inputs on the first call**; a choice made on zeros
can be reused for nonzero data.

When only metadata is available, synthetic inputs are appropriate only if the
operation can construct a valid workload. Dense floating-point operands can use
random values. Random gather indices or sequence offsets could direct the kernel
outside its inputs. For such calls the trace-time adapter uses a validated
heuristic rather than guessing the data.

### Measure GPU work

The default [timer](../quack/bench/bench_utils.py) rotates input sets to reduce
artificial L2 reuse. It sizes the rotation against L2 capacity and available GPU
memory, so a cold cache is a goal rather than a guarantee. A CUDA graph batches
whole rotations; queuing warmup and timed replays back-to-back keeps short kernels
from measuring gaps between CPU submissions. Selection compares the median time
per call, breaking ties with the 20th and then the 80th percentile.

Short trials keep a large search affordable, but boost clocks can change which
tile wins. The default graph timer therefore separates screening from selection:

1. **Screen** with 25 ms of warmup and 50 ms of measurement per candidate. After
   the first valid measurement, skip graph capture only if two consecutive eager
   probes each exceed `2 × best median + 0.5 ms`. The margin accommodates launch
   overhead; the second probe guards against a single transient stall.
2. **Select** among the fastest five measured candidates with 200 ms of warmup
   and 100 ms of measurement each, without a cutoff. Only successful long trials
   compete. Comparing a short timing with a long one would bias the choice toward
   candidates that weren't retimed.

Spaces of five or fewer candidates go directly to the long pass. If screening
leaves only one measured candidate, no comparison is needed. Custom callable
timers run a single pass. Standalone graph benchmarks have no cutoff unless
given `early_exit_ms`. The shortlist is a heuristic: a fast tile can still miss
the top five under contention.

Events and graph capture must run on the inputs' GPU. Timing a different device
can produce a plausible-looking measurement of an empty stream. An explicit
capture stream on that device and thread-local capture mode let unrelated threads
continue making CUDA calls. Thermal warmup uses a private generator so a cache
miss doesn't advance the application's random sequence.

## Why compilation overlaps measurement

The exact compilation key may depend on how the operation prepares its operands.
A priming launch on private tensors follows the real dispatch path, so the tuner
doesn't need a second implementation of key discovery. On a cold JIT key,
[`CompilePending`](../quack/cache/async_compile.py) signals that a worker is
building the kernel. The sweep moves that candidate to the back of the queue
and times ready candidates while CPU workers compile.

A job may finish while another candidate is being timed. The queue therefore
polls before applying a timeout. A timed-out job gets a local attempt for that
path only. A candidate may legitimately need many different kernels, so the
[replay policy](compilation_design.md#only-the-caller-knows-whether-replay-is-safe)
counts consecutive repeat deferrals separately from new discoveries.

## Which results are safe to reuse?

A configuration can be intrinsically incompatible with a workload, or it can
fail because another process happens to be using GPU memory. Only the first
reason is useful to future runs.

| Outcome | Selection and reuse |
| --- | --- |
| Three finite timing quantiles | Eligible in the measured round. The disk record retains the latest timings and the successful finalist list so a reload makes the same choice. |
| Two slow probes | Record the config in `early_exits`, separate from `configs_timings` in memory and on disk. Neither probe can win or tighten the cutoff. |
| `ConfigRejected` | Skip a known incompatibility, such as a tile that cannot represent a packed operand's strip geometry. Other timings remain eligible for disk caching. |
| Recoverable out-of-memory error or nonfinite timing | Skip that trial. A measured winner can be reused in this process only. |
| Unexpected exception | Propagate it. A programming error is not evidence that a tile is slow. |

If rotating buffers don't fit, the tuner retries with one private set. That
changes cache reuse during timing, so the result stays in memory. If even one
set won't fit, tuning stops before warmup. **Memory pressure never turns caller
tensors into scratch space.**

When an OOM prevents any measurement, the operation can supply a fallback
configuration or a function that computes one from the call arguments. Plain
GEMM and RMSNorm use their default selectors; GEMM mods validate the choice
against the actual operands and sinks. Without a fallback, `TuningUnavailable`
reaches the caller. A sweep with only rejected or invalid timings is an error.
A failure of the real launch is never retried: that could apply an update twice.

**Reuse the heuristic in this process, but never write it to the tuning cache.**
Eager launch plans, bucketed GEMM configs and dispatch recipes can all reuse
the choice normally. This avoids repeating a costly failed sweep and keeps
expiration checks out of the launch path. The trade-off is that freeing memory
doesn't trigger a retune. A fresh process can measure the workload independently.

### Why two disk caches?

One sweep can compile many kernels, and one compiled kernel can serve many
problem sizes. A tuning hit can therefore skip every trial but still require a
compile for the selected tile. Conversely, every kernel can be available on
disk while the tuner still needs to measure which one wins for a new shape.

| | [Tuning cache](../quack/autotuner.py) | [JIT cache](../quack/cache/jit.py) |
| --- | --- | --- |
| Stored result | JSON timings for a call and candidate set | A compiled object file (`.o`) for one specialization |
| Identity | Module, qualified and assigned function names, schema and package versions, call key, full pruned candidate list | Module, function and arguments under a source, ABI and architecture fingerprint |
| Concurrent misses | One process measures a shared tuning key; waiters load its timings if published | One process compiles a specialization; waiters load the resulting object |

Both caches use [the same disk helpers](../quack/cache/disk.py) for directory
selection, SHA-256 hex digests, and atomic replacement. A reader never sees a
partial write, even if the writer dies. Both caches lock cold work per key.
If the tuning record cannot be read or published, the tuner warns and keeps
the measured choice in memory. An I/O error from the kernel itself still propagates.
Their invalidation rules differ: adding a candidate should trigger a new
comparison even if no kernel needs recompiling. A source change can require a
new binary without changing the set of tiles. In that case the tuning cache can
still hit, so use `QUACK_FORCE_CACHE_UPDATE=1` in a fresh process to remeasure
after a performance change. `QUACK_AUTOTUNE_CACHE_DIR` lets jobs keep independent
measurements while sharing compiled objects through `QUACK_CACHE_DIR`.

For ranks sharing a tuning directory, the first process to acquire the key's
file lock rechecks the record, measures if needed, and publishes before releasing
the lock. Peers can skip that entire sweep, reducing skew before the next
collective. Disk hits need no lock. A timeout (600 s) or unsupported lock permits
a local sweep without writing. Forced refresh bypasses both reads and locking.
Only share tuning records across comparable GPUs and workloads: the process
that gets the lock supplies the benchmark inputs and measurement conditions.

This is not a rank barrier. Different keys or cache roots don't coordinate, and
if a sweep can't publish (for example after a trial OOM), a waiter may still need
to tune. Workloads requiring lockstep progress need explicit synchronization at
a point all ranks reach, independent of their cache histories.

## Concurrency and ownership

The decorated function owns the search policy and cached decisions. Each sweep
owns its arguments, clones, timings, and pending work. A nested call can therefore
use the same tuner without changing the enclosing sweep's inputs.

A process-wide reentrant lock serializes misses across tuners. Concurrent sweeps
on one GPU would distort each other's timings, and worker startup temporarily
changes process-wide Python state. The trade-off is that misses on different GPUs
in one process also serialize. A second lookup inside the lock avoids duplicate
work. Cache hits and the final application launch don't acquire the sweep lock.

The temporary compile pool is visible only to the thread that can handle
`CompilePending`. A lock on tuning alone cannot protect an unrelated JIT call on
another thread. Likewise, a local cache miss is not a distributed synchronization
point: ranks with different cache histories may never reach matching collectives.
