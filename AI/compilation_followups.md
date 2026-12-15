# Compilation and autotuning follow-ups

Scope and rationale: [compilation](../docs/compilation_design.md),
[autotuning](../docs/autotune_design.md). Track ideas separately from what ships.

## Implementation checklist

- [x] Environment and specialization keys; atomic read/repair; shared publication.
- [x] Validated uncached worker builds, registration after prewarm and import order (#225).
- [x] Executor-owned jobs, dead executor fallback (#214), bounded waits (#298).
- [x] Explicit replay policy, per-item progress and strict CI diagnostics (#300).
- [x] Regression and numerical validation; update the [operating guide](../docs/caching_and_parallel_compilation.md).
- [x] Keep optional scalar keys distinct; namespace tuning records by module and function.
- [x] Reuse OOM heuristics in local tuning, launch and dispatch caches only.
- [x] Warn and keep in-memory decisions on tuning record read or publication failures.
- [x] Keep non-importable compilers memory-only; separate job deadlines from
  executor progress and stop owned workers on a detected pool-wide stall.

## Remaining validation and limits

- Tested on Linux (B200, H100, RTX 5090), including Linux `spawn`. Check real
  Windows shared reads, native ARM64 and Python 3.11 forkserver startup in CI.
- Audit device-derived launch attributes across kernels and DSL versions. The
  occupancy-two W4 and forward softmax tests compare worker and local object
  bytes for specific configurations, not every occupancy hint.
- The environment fingerprints versions and compiler settings, not the contents
  of an external compiler binary. Use isolated roots for custom toolchains.
- Check the 780 s stall interval under contention. Detection relies on polling,
  submission or explicit shutdown, not a background monitor. On Python <3.14,
  stopping owned workers depends on CPython's executor process table.
- Strict CI attributes fallbacks to one pytest item at a time (including helper
  threads); concurrent independent sessions in one process would need scoped logs.

## Ideas outside this implementation

- Generalize tuning keys and representative input preparation for bucketed M/N.
  Keep legality in the op. Compiling fewer RMSNorm widths (#166) separately
  requires kernels that actually support a range of N.
- Investigate interleaved timing of close finalists (#290); benchmark with
  representative values, not zero-filled synthetic operands. Consider source
  invalidation for tuning results separately from object invalidation.
- Evaluate coordinated distributed warmup (#238) beyond the per-key lock for
  shared tuning records. Don't introduce barriers on rank-local cache misses.
- Consider a disable-autotuning control and L2-cold timing with `restore_value`
  (#212), separately from protecting caller storage.
- Revisit a dedicated worker entrypoint if process-global bootstrap changes
  (`__main__`, forkserver import path) interfere with other threads. Consider
  executor restart rather than local fallback if persistent failures are common.
- Heterogeneous targets within one process and hot source reloading require
  invalidating dependent dispatch recipes as well as compiled objects.

## Alternatives intentionally not adopted

- No timer-based retuning after OOM. Reconsider only if sustained workloads
  show a material penalty from keeping the heuristic after memory recovers.
- Keep `wait` for strict worker coverage behind C++ dispatch. It need not be
  a separate scheduler. Preserve distinct pytest and autotuner replay loops.
- Keep the `.o` handoff, GPU-blind workers and mod digests. No public futures,
  compilation service, generic cache framework or replacement semantic hasher.
- Keep Windows shared reads and don't publish without owning the write lock.
