# PDL Wait Design for QuACK GEMM Kernels

## 1. Memory-Ordering Model

Under CUDA Programmatic Dependent Launch (PDL, `use_pdl=True`), a dependent kernel's CTAs begin executing concurrently with the predecessor kernel on the same stream. Global memory is unsafe for any conflicting access (RAW, WAR, or WAW) until ordered after `griddepcontrol.wait`.

### The Invariant
> **Every potentially conflicting global-memory access (`LDG`, `STG`, `ATOM`, `cp.async`, `TMA`) by any warp on any dynamic execution path must be dominated by a happens-before edge from `griddepcontrol.wait`.**

PTX `griddepcontrol.wait` stalls the executing thread until the predecessor grid retires and makes its writes visible to the current grid. Dominance is established in one of two ways:
1. **Direct wait:** the warp executes `cute.arch.griddepcontrol_wait()` itself.
2. **Transitive wait:** the warp acquires a valid pipeline barrier whose producer is already dominated (`ab_pipeline`, `acc_pipeline` when MMA is dominated — including cross-CTA on SM100 2-CTA MMA via leader commit, `sched_pipeline`, `a_prefetch_pipeline`). Pingpong start signals, `tmem` allocation, and cluster-init barriers are **not** PDL-ordering edges.

### Failure Modes of Transitive Ordering
Transitive ordering is sound only when neither of these two conditions occurs:
1. **Pre-barrier gmem access:** a downstream warp reads gmem *before* acquiring its transitive barrier (`initial_work_tile_info()`, `get_current_work()` next-tile prefetch or pingpong WG1 bootstrap, `varlen_manager.len_k()`, `epi_resolve_params()` loading device-pointer epilogue scalars, or an `aux_raw` transform reading gmem inside `make_copy_block()`).
2. **Bypassed barrier:** a dynamic path skips `ab_pipeline.consumer_wait()` (`k_tile_cnt == 0` for dense `K == 0` or an empty `split_k` partition), allowing SM90/SM120 math warps to run the epilogue or SM100 MMA to commit `acc_pipeline` without being dominated.

---

## 2. Warp-Role Architecture and Contracts

All GEMM kernels unify on `cute.arch.griddepcontrol_wait()` and `cute.arch.griddepcontrol_launch_dependents()`.

### Producer Warps (Direct Wait)
Warps that issue global-memory loads or scheduler atomics without an upstream pipeline wait unconditionally at role entry:
- **SM100 (`quack/gemm_kernel/sm100.py`):** `ab_load`, `scheduler` (when `is_persistent or gather_A`), `a_prefetch` (when `gather_A`), and `epi_load` (when `has_epi_load`; idle otherwise).
- **SM90 (`quack/gemm_kernel/sm90.py`) & SM120 (`quack/gemm_kernel/sm120.py`):** `ab_load` (which also performs scheduler updates).

Pre-branch `cpasync.prefetch_descriptor` touches only constant-memory TMA descriptors and runs before `griddepcontrol_wait()` so descriptor prefetch overlaps with the predecessor kernel.

### Downstream Warps (Stateless Constexpr Contracts)
Downstream warps (`mma` and `epilog` on SM100; `math`/epilogue warpgroups on SM90 and SM120) avoid waiting unconditionally on the dense `K > 0` fast path (see Section 3). Instead, each warp role computes plain immutable constexpr booleans (`sched_reads_gmem`, `mma_needs_pdl_wait`, `math_needs_pdl_wait`) from self-declaring contracts rather than mutable state objects (CuTe DSL rejects local Python objects mutated inside dynamic `if`/`while` blocks):

1. **Scheduler contract (`quack/tile_scheduler.py`):**
   - `@classmethod work_decode_reads_gmem(cls, params) -> bool` must be explicitly defined in `cls.__dict__` on every `TileScheduler` subclass (enforced by `TileScheduler.__init_subclass__` and verified in `tests/test_gemm_pdl.py`):
     - `TileScheduler`: `const_expr(params.batch_idx_permute is not None)`
     - `TriangularTileScheduler`: `False`
     - `VarlenMTileScheduler`: `True`
   - Covers every pre-barrier decode path (`initial_work_tile_info`, `get_current_work` next-tile prefetch, and pingpong WG1 bootstrap).
2. **`VarlenManager` contract (`quack/varlen_utils.py`):**
   - `@property len_k_reads_gmem(self) -> bool` returns `const_expr(self.varlen_k)`.
3. **Per-role gating:**
   - **SM100 `mma`:** waits before the tile loop if `sched_reads_gmem or varlen_manager.len_k_reads_gmem`; otherwise relies on `ab_pipeline.consumer_wait()` on the leader CTA, with empty-K bypass guards below.
   - **SM100 `epilog`:** waits before the tile loop only if `sched_reads_gmem`. Both `varlen_manager.len_k()` and all post-accumulator epilogue gmem accesses execute after `acc_pipeline.consumer_wait()`, which is dominated by the leader CTA's `mma` warp on every `k_tile_cnt` path.
   - **SM90 / SM120 `math`:** waits before the tile loop if `sched_reads_gmem or varlen_manager.len_k_reads_gmem`; otherwise relies on `ab_pipeline.consumer_wait()`, with empty-K bypass guards below.

### Empty-K Bypass Guards (`k_tile_cnt == 0`)
When a downstream warp did not already wait before the tile loop:
- **Dense `split_k == 1` (`not varlen_k`):** a once-per-CTA check `if varlen_manager.len_k(Int32(0)) == 0: cute.arch.griddepcontrol_wait()` runs before the work loop. `len_k(0)` comes from kernel-arg metadata (no gmem read), covers direct `K == 0` callers regardless of host planning, and adds zero measurable overhead on `K > 0`.
- **Empty `split_k > 1`:** an in-loop check `if k_tile_cnt == 0: cute.arch.griddepcontrol_wait()` runs before committing `acc_pipeline` (SM100) or entering the epilogue (SM90/SM120).
- **Accumulator zeroing (`_k_zero`):** `post_init_attrs` in `quack/gemm_runtime/host.py` specializes `_k_zero` solely for zeroing the accumulator on SM90/SM100/SM110 (SM120 always zeroes `acc`), decoupled from PDL ordering.
- **SM120 empty-tile preload:** `GemmSm120.mma()` guards the slot-0 `ab_pipeline.consumer_wait()` and preload (`copy_block` / `load_sB`) behind `if 0 < k_tile_cnt:` so empty tiles never issue unacquired SMEM or transform loads.

### Local Pre-Barrier Waits (Epilogue Scalars and Raw-Aux Transforms)
Hooks that eagerly load small gmem metadata before the pipeline barrier gate their own reads locally, keeping `GemmSm90`, `GemmSm100`, and `GemmSm120` agnostic to epilogue and transform internals:
- **Device-pointer epilogue scalars (`quack/epilogue/mixin.py`):** `ComposableEpiMixin.epi_resolve_params()` inspects `params` for active `Scalar` ops backed by a `cute.Pointer` (e.g., device-resident `alpha`, `beta`, or `sfd_norm_const`). When none are pointers (absent or immediate scalars), it returns `params` with zero waits; when at least one is a pointer and `self.use_pdl`, it executes `cute.arch.griddepcontrol_wait()` right before dereferencing them.
- **Raw-aux A-transforms (`quack/operand_transform/transform.py`):** transforms with `aux_raw = True` receive `mAux` directly in `make_copy_block()`, which runs in the math warps before `ab_pipeline.consumer_wait()`. Any eager gmem read there is gated locally with `if const_expr(gemm.use_pdl): cute.arch.griddepcontrol_wait()` (e.g., `TransformADropout.make_copy_block()` before reading `[seed, offset]` when `b_planes > 0`).

### Dependent Launch Hint
Each CTA signals `cute.arch.griddepcontrol_launch_dependents()` once all MMAs have been issued (`mma` warp on SM100) or once the persistent math/epilogue loop finishes (`math` warps on SM90/SM120).

---

## 3. Performance Rationale: Gated vs. Unconditional Downstream Waits

Waiting unconditionally after prologue setup in MMA/epilogue/math warps is simpler, but stalls downstream setup behind the predecessor grid on small dense chains. Measuring 16 chained dependent small dense `bf16` GEMMs (`D_i` feeds `A_{i+1}`, CUDA graph, 9 interleaved rounds) compares `use_pdl=False`, gated downstream waits (the design above), and unconditional post-setup waits in MMA/epilogue/math warps:

| GPU (Arch) | Scheduler | Shape | `no_pdl` (µs) | Gated (µs) | Unconditional (µs) | Uncond vs Gated | Gated vs `no_pdl` |
|---|---|---|---:|---:|---:|---:|---:|
| H100 (SM90) | static | 128³ | 3.07 | 2.60 | 2.60 | +0.12% | -15.38% |
| H100 (SM90) | static | 256³ | 3.63 | 3.16 | 3.16 | -0.04% | -12.84% |
| H100 (SM90) | static | 512³ | 4.82 | 4.36 | 4.36 | +0.05% | -9.52% |
| H100 (SM90) | static | 1024×1024×256 | 5.72 | 5.20 | 5.27 | **+1.43%** | -9.14% |
| B200 (SM100) | static | 256³ | 3.72 | 2.96 | 3.08 | **+4.15%** | -20.63% |
| B200 (SM100) | CLC | 256³ | 3.72 | 2.96 | 3.08 | **+4.28%** | -20.57% |
| B200 (SM100) | CLC | 512³ | 4.62 | 3.92 | 3.98 | **+1.64%** | -15.25% |
| RTX 5090 (SM120) | static | 128³–1024×1024×256 | 5.14–16.02 | 4.89–15.77 | 4.89–15.77 | ~0.00% | -1.6% to -4.9% |
| RTX 5090 (SM120) | CLC | 128³ | 5.14 | 4.97 | 5.01 | **+0.75%** | -3.22% |

Unconditional downstream waits regress latency by up to +4.3% on B200 (+1.4% on H100, +0.75% on RTX 5090), whereas gated waits with the once-per-CTA `len_k(0) == 0` guard retain the full PDL speedup (0.00% measured overhead on dense `K > 0` across all three GPUs).
