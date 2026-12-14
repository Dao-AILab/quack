# QuACK GEMM Interface Design

This document explains the architecture of QuACK's host-to-kernel GEMM interface from first principles: what constraints shape the system, *why* each boundary, protocol, lowering, and caching rule is designed the way it is, and where the current asymmetries and escape hatches live across SM80–SM120.

### Terminology

- **Caller vs. kernel orientation**: Public PyTorch APIs take `A: ([L,] M, K)`, `B: ([L,] K, N)`, `C/D: ([L,] M, N)`. The CuTe-DSL GEMM kernel contracts along `K` with `mA: (M, K, L)` and `mB: (N, K, L)`. Relabeling `B` from `(K, N)` to `(N, K)` at trace time is controlled by `b_kn=True`.
- **Compute capability (`cap`)**: Major SM number—`8` (Ampere SM80/86), `9` (Hopper SM90), `10` (Blackwell datacenter SM100/103), `11` (Thor SM110, sharing the SM100 kernel/config family), `12` (Blackwell GeForce SM120).
- **`GemmMod`**: Any traceable GEMM specialization with a content digest—either an epilogue (`EpiMod`, `_DefaultGemmMod`, `_SymmetricGemmMod`) or an A-operand transform (`ATransformMod`, `DecodeFormat`, `DropoutAMod`).
- **Port / Sink / `_mint` / Plan**: An `EpiOp` joins an `@gemm_epilogue` function through a `fn_port` (input `"row"`, `"col"`, `"tile"`, `"scalar"`, `"value"`, `"apply"`, or reduction output `"sink"`). `_mint` synthesizes a `ComposableEpiMixin` subclass specialized to the active ports; `build_gemm_epi_plan` compiles/resolves it into a reusable `GemmEpiPlan`.

---

## 1. The Core Problem & Design Forces

A PyTorch-facing GEMM interface over CuTe-DSL sits at the intersection of four competing pressures:

1. **Compile-time specialization vs. combinatorial feature explosion.** Peak Tensor Core utilization requires compile-time specialization over dtypes, memory majorness, tile/cluster geometry, epilogue math, and operand transforms so inner loops carry zero runtime branches and stay register-tight. Meanwhile, the feature matrix spans dense 2D/3D, `varlen_m`/`varlen_k`, `gather_A`, blockscaled `MXFP8`/`MXFP6`/`MXFP4`/`NVFP4` inputs and quantized outputs (`SFD`/`SFDCol`), weight-only W4/W4A8 formats, A-operand value transforms, fused activations/reductions/prepasses, symmetric triangular schedules, three split-K modes, `concat_layout`, stochastic rounding, and AllGather+GEMM. Duplicating host dispatch, autotuning, or `torch.library.custom_op` definitions per feature turns maintenance into $O(\text{variants})$ drift.
2. **Microsecond host-launch budget.** Small/decode GEMMs execute in 10–30 µs on H100/B300, and the raw Python→TVM-FFI call floor on a pinned x86 CPU is ~3.5–4.7 µs. Every unnecessary PyTorch view (`.mT`, `.unsqueeze(0)`, `.permute()`), dict merge, or uncached metadata parse costs 1–150 µs of host overhead and dominates short launches.
3. **Incompatible execution worlds: Eager vs. `torch.compile` + GPU-less async compile.** Eager calls want fast metadata caches and immediate launches. `torch.compile` demands custom ops with exact mutation annotations, hardware-free fake output allocation, symbolic-shape stability, and TorchInductor-visible post-GEMM ops. At the same time, `--async-compile` and autotune sweeps trace kernels inside separate CPU-only forkserver workers with no GPU context, requiring deterministic, cross-process kernel identity and transport.
4. **Extensibility without abstraction cliffs.** Adding a new epilogue or quantized format should touch one file, yet the framework must not force hand-tuned kernels—especially those whose tile scheduler is part of correctness—into an ill-fitting per-element abstraction.

---

## 2. Layered Architecture & Convergence Point

All GEMM families converge on one generic host runtime spine—`build_gemm_epi_plan → _compile_gemm_epi → GemmEpiPlan → run_gemm_epi_plan` in [`quack/gemm_runtime/host.py`](../quack/gemm_runtime/host.py)—while keeping distinct entry points above it for ergonomic PyTorch calls, `torch.compile`, and explicit-tile / prepared replay:

```mermaid
flowchart TD
    PUB["High-Level PyTorch API<br/>gemm_interface.py (gemm, gemm_add, gemm_act, gemm_dact, gemm_rms, gemm_norm_act, gemm_symmetric)<br/>EpiMod.__call__"]

    MOD["GemmMod Layer<br/>EpiMod &nbsp;|&nbsp; _DefaultGemmMod &nbsp;|&nbsp; _SymmetricGemmMod"]

    BRANCH{"torch.compiler.is_compiling()?"}

    TC["torch.compile Bridge (gemm_runtime/torch_op.py)<br/>compile_call -> [if sinks or (m_bins & tuned): resolve_bucketed_config]<br/>-> quack::gemm_epi_n (plain calls: quack.dispatch) | quack::gemm_epi / quack::gemm_epi_f -> traced host_finalize / rsqrt"]

    EAGER["Eager Resolution & Outer Cache<br/>BoundedPlanCache (_call_cache) -> warm replay<br/>Cold miss -> config_valid / heuristic / Autotuner (gemm_runtime/autotune.py, gemm_tuned)"]

    LOW["Explicit-Tile & Prepared Surfaces (below compiler bridge)<br/>quack.gemm.gemm &nbsp;|&nbsp; quack.gemm_symmetric.gemm_symmetric<br/>quack.gemm_w4 (gemm_w4a16, gemm_w4a8) &nbsp;|&nbsp; EpiMod.gemm &nbsp;|&nbsp; EpiPlan.run &nbsp;|&nbsp; StaticEpi"]

    HOST["Single Generic Host Spine (gemm_runtime/host.py)<br/>build_gemm_epi_plan -> @jit_cache _compile_gemm_epi -> GemmEpiPlan -> run_gemm_epi_plan"]

    KERN["CuTe-DSL Kernel Layer<br/>GemmBase / GemmSm80 / GemmSm90 / GemmSm100 / GemmSm120<br/>ComposableEpiMixin + EpiOp + TransformA + TileScheduler"]

    PUB --> MOD
    MOD --> BRANCH
    BRANCH -- "Yes" --> TC
    BRANCH -- "No" --> EAGER
    TC -- "Runtime custom_op impl" --> EAGER
    EAGER --> LOW
    LOW --> HOST
    HOST --> KERN
```

### Why One Runtime Spine + Graded Escape Hatches

Two rules decide where logic lives:

1. **A feature is one object.** Device hooks, host schema, mutation flags, tile constraints, and cache identity live on the class implementing the feature (`EpiOp`, `ARG_KINDS`, `TransformModBase` / `DecodeFormat`). The generic runtime composes objects by calling protocol methods rather than switching on variant names.
2. **Graded escape hatches instead of one mandatory frontend.** Most epilogues use `@gemm_epilogue` (`EpiMod`), which mints `ComposableEpiMixin` subclasses automatically. Hand-written mixins remain first-class because **scheduling and register budgets are sometimes correctness or peak-perf requirements**:
   - **`GemmSymmetricMixin`** ([`quack/gemm_symmetric.py`](../quack/gemm_symmetric.py)): exploits mathematical output symmetry via `TriangularTileScheduler`, mirroring off-diagonal tiles to $D^T$ while `_symmetric_offdiag_pred` suppresses the second write on diagonal tiles—a scheduler-coupled contract outside per-element epilogue math.
   - **`GemmDefaultEpiMixin`** ([`quack/gemm_default_epi.py`](../quack/gemm_default_epi.py)): owns the broadest feature set (plain/linear, `varlen_k`, `batch_idx_permute`, quantized `SFD`/`SFDCol`, `SplitKMode.SEPARATE`, `AllGatherArguments`) with zero minting overhead and serves as the hand-tuned register/SASS baseline.
   - **`AllGatherArguments`** ([`quack/gemm.py`](../quack/gemm.py)): gates each tile's first TMA load on per-shard/chunk arrival flags (`validate_ag_geometry` enforces that clusters never straddle two arrival chunks—a scheduling invariant required for correctness).

These hand-written kernels still reuse the exact same host spine (`gemm_runtime/host.py`), and `_DefaultGemmMod` / `_SymmetricGemmMod` wrap them in the `GemmMod` host protocol so they share `quack::gemm_epi[_f]`, `compile_call`, and `BoundedPlanCache`. `epilogue_from_class(GemmCls)` returns a `StaticEpi`—not a `GemmMod` (no digest, `__call__`, plan cache, or `torch.compile` bridge)—providing a minimal zero-decision `plan()`/`run()` wrapper for custom hand-written kernel classes.

**Why two linear-GEMM paths coexist today:** Plain `gemm()` routes through `_DefaultGemmMod` (`GemmDefaultEpiMixin` + `gemm_tuned`), whereas `gemm(A, PackedWeight)` / `gemm(TransformedOperand, B)` routes through `linear_d_mod` (`EpiMod` + `tuned_mod_gemm`). Both reach the same host spine, but `GemmDefaultEpiMixin` supports features `EpiMod` does not yet carry (`varlen_k`, `batch_idx_permute`, `SplitKMode.SEPARATE`, `SFD`/`SFDCol` on `D`, and `AllGatherArguments`), while `EpiMod` supports `transform_a` and arbitrary fused epilogues.

### Module Map & Why Import Direction Is Strictly One-Way

| Layer | Modules | Responsibility |
|---|---|---|
| **Public API** | [`quack/gemm_interface.py`](../quack/gemm_interface.py), [`quack/gemm_w4.py`](../quack/gemm_w4.py) | PyTorch entry points, container unpacking, empty-dim / `K=0` fast paths, `_DefaultGemmMod` / `_SymmetricGemmMod`, functional FX façades (`quack::gemm`, `quack::gemm_add`), PyTorch references. |
| **Low-level dispatch** | [`quack/gemm.py`](../quack/gemm.py), [`quack/gemm_symmetric.py`](../quack/gemm_symmetric.py) | Explicit-tile launchers (`gemm`, `gemm_symmetric`), `AllGatherArguments`, backed directly by `gemm_runtime/host.py` (`build_gemm_epi_plan` / `run_gemm_epi_plan`). |
| **Epilogue stack** | [`quack/epilogue/ops.py`](../quack/epilogue/ops.py), [`mixin.py`](../quack/epilogue/mixin.py), [`visit.py`](../quack/epilogue/visit.py), [`frontend.py`](../quack/epilogue/frontend.py), [`math.py`](../quack/epilogue/math.py), [`library.py`](../quack/epilogue/library.py), domain modules (`rotary.py`, `scaled_exp.py`, `head_rmsnorm.py`, `quantize_out.py`) | `EpiOp` vocabulary, `ComposableEpiMixin`, `@gemm_epilogue` / `EpiMod` / `EpiPlan` / `StaticEpi`, traced visit loop, library mods. |
| **A-operand transforms** | [`quack/operand_transform/mod.py`](../quack/operand_transform/mod.py), [`transform.py`](../quack/operand_transform/transform.py), [`kinds.py`](../quack/operand_transform/kinds.py), [`frontend.py`](../quack/operand_transform/frontend.py), [`host.py`](../quack/operand_transform/host.py), [`formats/`](../quack/operand_transform/formats/) | `TransformModBase` protocol, `@a_transform`, `DecodeFormat` / `W4_FORMATS`, `PackedWeight`, `TransformedOperand`, kernel-side `TransformA` / `TransformAW4`, W4 config heuristics. |
| **Generic host runtime** | [`quack/gemm_runtime/identity.py`](../quack/gemm_runtime/identity.py), [`host.py`](../quack/gemm_runtime/host.py), [`autotune.py`](../quack/gemm_runtime/autotune.py), [`torch_op.py`](../quack/gemm_runtime/torch_op.py) | `GemmMod` base & fail-closed fingerprinting, `_compile_gemm_epi` / `GemmEpiPlan` / `run_gemm_epi_plan`, `config_valid` / `select_valid_config` / `tuned_mod_gemm`, `quack::gemm_epi[_f]` & `compile_call`. |
| **Config & FFI utilities** | [`quack/gemm_config.py`](../quack/gemm_config.py), [`quack/gemm_tvm_ffi_utils.py`](../quack/gemm_tvm_ffi_utils.py), [`quack/autotuner.py`](../quack/autotuner.py), [`quack/split_k_reduce.py`](../quack/split_k_reduce.py) | `GemmConfig`, `SplitKMode`, `cta_tile_shape_m`, `blockscaled_config_ok`, `config_supports`, `bucket_dim`, fake-tensor / scheduler / varlen builders, L2-cold `Autotuner`, staged split-K reducer. |

**Why these import invariants are enforced:**
- [`quack/gemm_config.py`](../quack/gemm_config.py) and [`quack/gemm_runtime/identity.py`](../quack/gemm_runtime/identity.py) are **leaf modules** (no top-level `quack` imports) because kernel classes need `SplitKMode` at import time and cache/worker processes need `GemmMod` without loading `torch._dynamo` or touching CUDA.
- [`quack/operand_transform/transform.py`](../quack/operand_transform/transform.py) does not import `formats/`: `GemmSm90` imports `transform.py` directly, so keeping `formats/` above it prevents kernel imports from pulling in `qtip.py` and the format registry.
- [`quack/__init__.py`](../quack/__init__.py) uses PEP-562 lazy `__getattr__` so importing `quack` alone (e.g., from `quack.cache` or xdist controllers) avoids paying ~1 s for `torch._dynamo` and the autotuner; `quack/epilogue/__init__.py` and `quack/operand_transform/__init__.py` use lazy `__getattr__` to break import cycles between kernel classes and frontends.
- Nothing in `epilogue/`, `operand_transform/`, or `gemm_runtime/` imports `gemm_interface.py` or `gemm_w4.py`.

---

## 3. Public API, Operand Containers, and Call Surfaces

### 3.1 Surface × Feature Support Matrix

Rather than claiming every surface supports every feature identically, the table below records the exact calling conventions and capabilities across the stack:

| Surface | `B` orientation | `torch.compile` | `varlen_m` / `varlen_k` | `split_k` modes | Quantized `SFD` / `SFDCol` | `swap_ab` lowering | Operand containers |
|---|---|---|---|---|---|---|---|
| `gemm_interface.gemm` / `gemm_add` | `(K, N)` | `quack::gemm_epi[_f]` (+ FX `quack::gemm[_add]`) | Both (`gather_A`, `batch_idx_permute`) | `SERIAL`, `PARALLEL`, `SEPARATE` | `gemm` only (row/col + `out_transposed`) | Trace-time (dense SM90+ `split_k=1`); host `.mT` fallback otherwise | `BlockScaledOperand`; `PackedWeight`/`TransformedOperand` in `gemm` only |
| Fused wrappers (`gemm_act`, `gemm_dact`, `gemm_rms`, `gemm_norm_act`) | `(K, N)` | `quack::gemm_epi[_f]` | `varlen_m` (`gemm_act`, `gemm_dact`) / No | `1` only | No | Trace-time (`EpiMod`, element sink-less) | `BlockScaledOperand` |
| `gemm_interface.gemm_symmetric` | `(K, M)` | `quack::gemm_epi[_f]` | No | `1` only | No | Rejected | `BlockScaledOperand` (matching A/B formats) |
| `quack.gemm_w4.{gemm_w4a16, gemm_w4a8}` | Repacked blob or `PackedWeight` | Eager explicit-tile | No | `SERIAL` / `PARALLEL` | No | N/A (slot-flipped W4) | `PackedWeight` |
| `EpiMod.__call__` | `(K, N)` | `quack::gemm_epi[_f]` | `varlen_m` (`gather_A`) / No | `SERIAL`, `PARALLEL` (`None` = auto `config.split_k`) | Via `TileStore(..., quant=...)` | Trace-time (element sink-less) | `BlockScaledOperand`, `PackedWeight`, `TransformedOperand` |
| `EpiMod.plan` / `EpiPlan.run` | `(K, N)` | Eager prepared replay | `varlen_m` (`gather_A`) / No | `SERIAL`, `PARALLEL` (`None` = auto `config.split_k`) | Via `TileStore(..., quant=...)` | Trace-time (element sink-less) | `BlockScaledOperand`, `PackedWeight`, `TransformedOperand` |
| `EpiMod.gemm` | `(N, K)` default; `(K, N)` with `b_kn=True` | Eager explicit-tile | `varlen_m` (`gather_A`) / No | `SERIAL`, `PARALLEL` | Via `TileStore(..., quant=...)` | Trace-time (requires `b_kn=True`) | Raw tensors (+ `transform_a=`, `SFA=`/`SFB=`) |
| `quack.gemm.gemm` / `quack.gemm_symmetric.gemm_symmetric` | `(N, K)` default; `(K, N)` with `b_kn=True` | Eager explicit-tile | Both (`gemm`) / No (`symmetric`) | All 3 (`gemm`) / `1` (`symmetric`) | `gemm` only (`SFD`, `SFDCol`) | Caller-swapped | Raw tensors (+ `AllGatherArguments` on `gemm`) |
| `StaticEpi` (`epilogue_from_class`) | `(N, K)` default; `(K, N)` with `b_kn=True` | No (prepared replay only) | `varlen_m` (`gather_A`) / No | `1` | Op-defined | Caller-swapped | Raw tensors |

Key behaviors on the public wrappers:
- **Caller orientation at the PyTorch boundary**: Public wrappers and `EpiMod.__call__`/`.plan()` take PyTorch-oriented `B: ([L,] K, N)` because callers think in `A @ B`; low-level explicit-tile surfaces (`quack.gemm.gemm`, `EpiMod.gemm`, `StaticEpi.plan`) keep `b_kn=False` (`(N, K)`) as their historical default and opt into trace-time `B` relabeling via `b_kn=True`.
- **In-place TMA reduce-add (`add_to_output`)**: When `gemm_add` sees `C is out` with a Python `float` `beta == 1.0`, non-`varlen_m`, and matching `"C"`/`"out"` membership in `concat_layout`, it automatically engages TMA reduce-add (`cp.reduce.async.bulk`) on SM90+—eliminating the explicit epilogue `C` load (SM80 falls back to `use_d_as_c`, reading `D` through the `C` path).
- **Empty dimensions and `K == 0`**: Zero-element outputs short-circuit without a kernel launch. For `K == 0` with non-empty output, `gemm`, `gemm_add`, `gemm_symmetric`, and the fused wrappers (`gemm_act`, `gemm_dact`, `gemm_rms`, `gemm_norm_act`) evaluate the epilogue directly over `C` / `bias` / `PreAct` in fp32 without launching a kernel, while quantized-output `gemm` asserts `K != 0`.

### 3.2 Why Self-Contained Operand Containers (`A` / `B`) Instead of Parallel Kwargs

Non-plain operands carry metadata that **cannot be inferred from a raw tensor's dtype and shape**:
- All four MXFP6 descriptors (`MXFP6_E2M3` / `MXFP6_E3M2` storing one 6-bit code per `uint8` for host compatibility, and `MXFP6_E2M3_PACKED` / `MXFP6_E3M2_PACKED` storing a 4-codes-per-3-bytes little-endian bitstream of width `3*K/4` for SM100 TMA `16U6` unpack) use `torch.uint8` storage with different logical `K` extents and MMA types.
- Blockscaled operands also carry a quantization axis (`quant_dim`) and (for NVFP4) a device `per_tensor_scale` tensor.
- W4 repacked weights pair a `(N/64, K/tile_k, ...)` blob with an optional scale-factor strip, a `DecodeFormat`, and an unpadded logical `n_out`.

Threading parallel kwargs (`SFA=`, `SFB=`, `bs_format_a=`, `transform_a=`, `transform_sf=`, `transform_operands=`) through every public signature duplicates validation and makes illegal combinations (wrong transpose axis, mismatched format, stray `transform_sf`) easy to pass. Bundling metadata into `A`/`B` catches invalid pairings at one unwrap boundary:

| Container | Position | Contents | Key invariants |
|---|---|---|---|
| `BlockScaledOperand` | `A`, `B`, `out` | `(qdata, scale, format, per_tensor_scale, quant_dim, orig_dtype)` | Canonical 128×4 blocked SFs `(..., rm, rk, 32, 4, 4)` with inner strides `(16, 4, 1)`. Enforces `A.quant_dim == -1` and `B.quant_dim == -2`. NVFP4 `per_tensor_scale` folds into `alpha` out-of-place without host sync. Passing `out_dtype=BlockScaledFormat \| str` to `gemm()` returns a `BlockScaledOperand` (`out_quant_dim=-1` rowwise `SFD`, `-2` colwise `SFDCol`; `out_transposed=True` with `out_quant_dim=-2` rewrites to `gemm(B.mT, A.mT, out_quant_dim=-1)` to reuse the fp4-capable rowwise SFD path). |
| `PackedWeight` | `B` | `(blob, sf, format, n_out)` | Built via `PackedWeight.from_quantized(...)`. Carries the `DecodeFormat` and unpadded `n_out`; when `n_out < n_full`, `EpiMod.__call__` pads row/tile operands and slices unprovided outputs back to `n_out`. |
| `TransformedOperand` | `A` | `(data, mod, **operands)` | Bundles a dense `(M, K)` activation with its value-transform `TransformModBase` and runtime operand tensors. |

### 3.3 Why `EpiMod` Exposes Three Call Surfaces

No single surface can be both ergonomic for dynamic PyTorch workloads and hit the ~4.75 µs floor required for decode loops and CUDA graphs:

1. **`mod(A, B, C=None, ...)` (`__call__`)**: Ergonomic default. Unpacks containers, resolves active optional outputs/sinks, allocates missing buffers, routes to `compile_call` under `torch.compile`, or hits `_call_cache` on warm eager calls before launching and finalizing sinks.
2. **`mod.plan(A, B, C=None, *, out, ...) -> EpiPlan` + `plan.run(...)`**: Prepared replay for decode loops and CUDA-graph capture. `plan()` resolves/compiles without launching and pre-allocates default reduce scratch. `plan.run()` skips plan-cache lookup, output allocation, and general shape validation (relying on the caller's contract that tensor metadata matches `plan()`). Per-launch work that *cannot* be hoisted still runs: packed-transform `resolve_operands`/`bundle`, TMA-unpack 32B pointer alignment checks, `varlen_m` `compute_cu_tiles_m`, NVFP4 dual `per_tensor_scale` multiplication if both scales are present, and `B.mT` on SM80. Pass `scratch=` to `run()` for concurrent streams.
3. **`mod.gemm(A, B, D, C=None, *, epi_args, tile_M=..., ...)`**: Explicit-tile launcher for autotune sweeps (`mod.gemm_tuned`), benchmarks, and kernel tests.

---

## 4. Epilogue & Operand-Transform Composition

### 4.1 Why Plain Python Functions + `EpiOp` Ports (Instead of an Epilogue IR / EVT Tree)

Graph/expression IRs (like CUTLASS EVT) force users to learn a second DSL and encode operation ordering (`rope(acc) * alpha` vs. `rope(acc * alpha)`) via node topology, while duplicating compiler passes (CSE, DCE, constant folding) that MLIR and `ptxas` already perform after CuTe-DSL tracing—often obscuring packed `F2` (`f32x2`) intrinsics and register layouts.

QuACK splits epilogues cleanly at two boundaries:

- **The Python function is the composition site** ([`quack/epilogue/frontend.py`](../quack/epilogue/frontend.py), [`visit.py`](../quack/epilogue/visit.py)): `fn(acc, **operands) -> {"D": ..., <outputs/sinks>...}` executes per accumulator element (or pair) at trace time. Ordering is explicit Python; values are `Float32` on SM80/90/120 and `F2` packed pairs on SM100.
- **`EpiOp` is the extension site** ([`quack/epilogue/ops.py`](../quack/epilogue/ops.py)): device resource lifecycle (smem structs, TMA prefetch pipelines, fragment retiling, coupled online-LSE accumulators, quantized SF stores) *cannot* be written per-element. Each `EpiOp` owns its device hooks (`smem_bytes`, `begin`, `begin_loop`, `end_loop_stage`, `end_loop_finish`, `end`), host schema (`host_arg_key`, `is_absent_key`, `host_fake_arg`, `host_call_arg`, `host_validate`, `tile_n_valid`), mutation flag (`is_mutated`), cache identity (`config_key`/`cache_key`), and optional `fn_port`. The base `EpiOp` has `fn_port = None` (hand-written mixins only); subclasses opt into `@gemm_epilogue` by setting `fn_port` to `"row"`, `"col"`, `"tile"`, `"scalar"`, `"value"` (e.g., `RotaryCosSinLoadHost`), `"apply"`, or `"sink"` (e.g., `VecReduce`, `OnlineLSEReduce`).

**Why pairing is a loop mode, why sinks flush per fragment with one shared barrier, and why prepasses duplicate math:**
- **Three loop modes (`mode=`)**:
  - `"element"`: 1:1 elementwise accumulator values.
  - `"acc_pair"` (or `paired=("acc",)`): gated activations and RoPE couple adjacent-N lanes (`unpack(acc)` / `pack(a, b)`), and the SM100 vectorizer forbids non-unit strided `2*i` indexing inside the loop. Making pairing a loop mode lets `visit.py` form `flat_divide` pair views once outside the loop and validate half-width aux outputs (`TileStore(..., gated=True)`) against GEMM-N.
  - `"packed_cd_b16x2"`: backward gated activations (`dgated`) read/write 16-bit `C`/`D` at twice GEMM-N (n-major) or twice GEMM-M (m-major), packed two lanes per `f32` (`unpack(c)` / `pack(dx, dy)`).
- **Separate `prepass=` hook**: `prepass=fn2, prepass_outs=(...)` runs a first pass over the raw accumulator (requiring a re-readable accumulator—SM90 registers or SM100 TMEM with `no_release`) to compute tile-wide statistics (such as `HeadRstd`) before stores begin. Any pre-statistic transform is explicitly duplicated in `fn2` rather than cached in extra registers across the entire tile, keeping register pressure bounded.
- **Fragment-level sink flushes + one shared barrier**: on SM100's packed path, accumulating into a zero-stride broadcast register slice element-by-element double-counts aliased lanes; sinks therefore collect a dense fragment and flush once per subtile via `fn_sink_flush`. At the end of each subtile, `epi_end_loop` calls every sink's `end_loop_stage` (intra-warp reduce + disjoint smem staging), issues **one** shared epilogue barrier covering all staged sinks, and then calls `end_loop_finish` (merge + gmem write)—so multi-sink epilogues pay one barrier per flush, not one per sink.
- **Ragged tail semantics**: out-of-bounds accumulator lanes on ragged tiles are zero-filled—the identity for `add` and `max_abs`, but *not* for `max` or `LSE`. `max`/`LSE` sinks therefore mask OOB lanes to `-inf` per element by default; `check_oob=False` compiles the mask out and requires the host to enforce tile divisibility on the reduced dimension.

### 4.2 Why Default-Value Port Markers + `_mint` Compile-Out

An epilogue with optional inputs (`alpha`, `c`, `mRowVecBroadcast`, `mColVecBroadcast`) and optional outputs/sinks fails under three naive designs:
- **Shape inference alone** is ambiguous when `M == N` (cannot distinguish a `(L, M)` colvec from a `(L, N)` rowvec).
- **Type-annotation markers** break under `from __future__ import annotations` (PEP 563 stringifies annotations, failing inside closures/factories).
- **`exec()`-generated function factories behind `@lru_cache`** explode to $2^k$ generated functions, lack stable module-global locators across processes, and cause TorchDynamo graph breaks when unwrapping `@lru_cache`.

Instead, optional ports are declared with **`EpiOp` instances in parameter defaults** (`RowVec()`, `ColVec()`, `Tile()`, `Scalar(neutral=1.0)`) and `optional=True` on `TileStore`/`VecReduce`. Illustrative example (in [`quack/epilogue/library.py`](../quack/epilogue/library.py), `linear_act_mod` builds closures inside `_make_linear_act_mod` where `mAuxOut` is required, while `optional=True` is used on optional aux/sink mods):

```python
@gemm_epilogue(outputs=(TileStore("mAuxOut", optional=True),))
def example_linear_act(
    acc,
    alpha=Scalar(neutral=1.0),
    c=Tile(),
    bias=RowVec(),
    col=ColVec(),
):
    x = acc * alpha if alpha is not None else acc
    if c is not None:
        x = x + c
    if bias is not None:
        x = x + bias
    if col is not None:
        x = x + col
    return {"D": x, "mAuxOut": silu(x)}
```

Why this works cleanly:
- **PEP-563 safe & unambiguous**: defaults live as real objects on `fn.__defaults__` (automatically fingerprinted by `function_semantic_key`) and pin port kinds even when `M == N`.
- **Opt-in neutral folding**: `Scalar(neutral=1.0)` compiles out *only* for Python scalars equal to `neutral`—never for device pointers or symbolic scalars, and never assumed on arbitrary parameters (`1.0` is not neutral for `acc + alpha`).
- **Zero-cost compile-out in `_mint`**: omitted inputs, neutral scalars, and inactive optional outputs/sinks drop out of `_epi_ops` and `EpilogueArguments`, while `_epi_mod_inactive_defaults` binds inactive params to `None` so `if c is not None:` folds completely at trace time. Unknown operand kwargs raise `TypeError` fail-fast.
- **Collision-free class naming**: `_mint` keys on `(kind_sig, sm, paired_acc, packed_c, prepass_sig, rounding, arg_forms, add_to_output[, active_outputs, active_sinks])` and embeds `sha256(repr(key))[:10]` into the class name, verifying semantic-key equality on lookup.
- **Pre-registered library mods**: [`quack/epilogue/library.py`](../quack/epilogue/library.py) pre-instantiates the cross-product of built-in mods (`linear_d_mod`, `linear_act_mod`, `norm_act_mod`, `dact_mod`, `dgated_mod`, `sq_reduce_mod`, `gated_quant_mod`, etc.) into module globals at import time and exposes plain dict-lookup functions. This trades a small one-time import cost for stable `_module_locator()` bindings across processes and zero `@lru_cache`/`exec()` execution inside `torch.compile`. (Custom helper factories like `make_act_mod` and `make_dgated_moe_mod` remain factories for user-supplied callables.)

### 4.3 Why `GemmMod` Separates Identity from Cross-Process Transport

Both epilogues and A-operand transforms subclass `GemmMod` ([`quack/gemm_runtime/identity.py`](../quack/gemm_runtime/identity.py)), separating **what a mod is** from **how another process gets it**:

| Boundary | Requirement | Mechanism |
|---|---|---|
| **JIT cache (RAM & `.o` disk)** | Content identity | RAM compares mods via `__eq__`/`__hash__` (`semantic_digest`); disk keys call `mod.__quack_cache_key__()` → `("quack.GemmMod", self.semantic_digest)`. |
| **Async-compile pool worker** | Executable mod in a CPU-only process | `cloudpickle` ships the mod **by value**, emptying `_PROCESS_LOCAL_CACHES` so compiled FFI handles and CUDA plans never cross IPC. Dynamically minted classes never cross: `(epi_mod, mint_key)` crosses and re-mints on the worker. |
| **`torch.compile` FX graph** | String identifier (possibly loaded in a later process) | `mod.semantic_digest` + `mod._module_locator()` (`(module, attr)`), resolved via `MODS_BY_DIGEST` or `importlib` import (checking digest equality on import). |

**Why per-mod `semantic_digest` is needed alongside the package source fingerprint:** The disk cache hashes `*.py` files under `quack/` and `quack.cache.EXTRA_SOURCE_DIRS` once per process (plus Python major/minor, `cutlass.__version__`, and `tvm_ffi.__version__`), invalidating `.o` files on package source edits. The per-mod digest solves what a package hash cannot: distinguishing factory closures that share a qualname (`make_act_mod(relu)` vs `make_act_mod(relu_sq)`), catching edits to user-authored functions outside `quack/`, keying in-process caches, and naming mods across `torch.compile` graphs.

**Key fingerprinting mechanics & author contract** (full rationale in [`quack/gemm_runtime/identity.py`](../quack/gemm_runtime/identity.py)):
- **Fail-closed on unkeyable captures**: `semantic_value_key` accepts primitives, containers (`dict` keys by sorted `repr`), enums, modules/classes (by name), plain functions, bare CuTe DSL-wrapped helpers, plain bound methods with keyable receivers, builtins, partials, dataclasses, `torch.dtype`, and `__quack_semantic_key__()` implementers. Unrecognized captures, custom/non-DSL decorator wrappers (`@functools.wraps`, `ContextDecorator`, `@lru_cache`, `torch.no_grad`), wrapped bound methods (including bind-after-decoration), unsupported callable instances (e.g. `torch.nn.Module` instances), and malformed `__wrapped__` cycles raise `TypeError` at decoration time (`__quack_semantic_key__` opts in custom objects via `semantic_value_key`).
- **Toolchain boundary & stable source extraction**: CuTe-DSL rewrites `@cute.jit` functions in place after tracing (dropping decorator lines from `inspect.getsource` and changing referenced globals), and `@cute.jit` / `@dsl_user_op` wrappers live in `cutlass` and hold unkeyable runtime state (e.g. locks, executors). `_definition_source` reads the decorated `def` span directly from the file. Bare CuTe DSL-wrapped helpers (every wrapper layer matching `_DSL_WRAPPER_PACKAGES` or canonical `nvidia_cutlass_dsl/dsl_packages/`, with no bound receiver and a real function/builtin leaf) hash only the unwrapped non-extern leaf's source/bytecode (extern leaves key by name); plain non-extern functions hash their source/bytecode, defaults, and directly referenced non-dunder globals/nonlocals via `inspect.getclosurevars`.
- **Author contract**: `_identify` snapshots once at mod construction, and modules/classes key by name only (not their attributes). Pass varying values through the plain authored fn, do not mutate semantic inputs afterward, and register downstream `.py` dependencies in `quack.cache.EXTRA_SOURCE_DIRS` before first cache use. Note that while `cutlass` and `tvm_ffi` versions are stamped into the disk cache fingerprint, `torch`, `numpy`, and `cuda` are trusted by name as assumed-stable environment packages.
- **Portable async-worker guidance for `@cute.jit` helpers**: `cloudpickle` ships importable module-level functions/classes by name (workers import them with `.py` files intact for `inspect.getsourcelines`), whereas nested functions and `__main__`/notebook definitions travel as source-less bytecode. For async-compile portability, define `@cute.jit`/`@dsl_user_op` helpers at module level in an importable module; plain Python `@gemm_epilogue` functions are exempt.
- **Limits**: `_DefaultGemmMod` and `_SymmetricGemmMod` use fixed builtin keys (`("builtin", "GemmDefaultEpiMixin")` / `("builtin", "GemmSymmetricMixin")`), so their source changes are caught by the package source fingerprint rather than their digest; async-compile workers trust the received mod copy without recomputing its digest; plain callers bypassing a DSL wrapper via `helper.__wrapped__(x)` or dynamic reflection (`getattr`, `inspect.unwrap`) are unsupported.

### 4.4 Why A Is the Transformed Operand—and Why One `k16` Block at a Time

A-operand transforms ([`quack/operand_transform/`](../quack/operand_transform/)) exist specifically for **register-sourced GEMM mainloops**: SM90 RS WGMMA (`GemmSm90.mma_rs_interleaved`) and SM120 warp MMA (`GemmSm120.mma`, which always consumes A from registers).

- **The hardware seam (`copy_block(stage_idx, b, k_tile)`)**: both mainloops produce the A fragment `((2, 2, 2), MMA_M, MMA_K)` one `k16` block at a time in registers before issuing MMA. A transform replaces only that fragment producer (dequantizing packed weights or applying an in-register value function), while the mainloop retains MMA issue, SM90 commit-group discipline, and pipeline waits.
- **Why W4 reverses slots and transposes `D`**: because only the A operand is register-sourced in SM90 RS WGMMA / SM120 warp MMA, weight-only quantized GEMMs (`out[M, N] = act[M, K] @ W[N, K]^T`) must place the **packed weights in kernel slot A** (offline-repacked into WGMMA fragment order so register decode needs no cross-lane shuffles) and **activations in kernel slot B**, writing `D` transposed `(N, M)` (`cd_transposed=True`, which equals caller row-major `(M, N)`).
- **Why K-dependent scales live in the mainloop while K-invariant scales live in the epilogue**: group/k-tile weight scales vary across `K` and must apply before MMA accumulation (`TransformAOperand` aux TMA strips / `ARG_KINDS`), whereas a per-token activation scale or per-channel fold scale is K-invariant and commutes out of the dot product into the epilogue (`_w4a8_token_scale`, `_w4a8_folded_scale`) at zero mainloop cost.
- **Compile-count trade-off**: value transforms compile with symbolic `(M, N, K)`, whereas layout-owning W4 formats bake static weight `(n_full, k)` and raw `(blob, sf)` shapes/strides into `compile_dims` so the TMA box layout folds completely at trace time—trading one `.o` per weight matrix shape (small and finite for a model's linear layers) for zero per-call view overhead and optimal TMA descriptors.
- **Protocol uniformity (`TransformModBase`)**: rather than branching on format names across host, autotune, and `torch.compile`, [`TransformModBase`](../quack/operand_transform/mod.py) hides value-vs-packed differences behind `owned_fmt`, `needs_operands`, `resolve_operands`, `bundle`/`fake_bundle`, `compile_dims`/`fake_operands`, `default_config`, `config_ok`, `padded_n`, and `plan_key`.

---

## 5. Generic Host Runtime: Two-Tier Caching, Zero-View Lowering, and Host Invariants

[`quack/gemm_runtime/host.py`](../quack/gemm_runtime/host.py) implements the single compile/plan/launch spine shared by every GEMM family.

### 5.1 Why Two Plan-Cache Tiers Survive Unification

A single high-level call signature (e.g., `gemm(A, B)` or `mod(A, B)`) can exercise dozens of explicit-tile configs during an autotune sweep. Keeping **two** cache layers separates configuration discovery from warm replay:

1. **Inner compile + plan layer (`@jit_cache _compile_gemm_epi` + `build_gemm_epi_plan -> GemmEpiPlan`)**:
   - `_compile_gemm_epi` keys on the full compile signature: kernel class or `(epi_mod, mint_key)`, `device_capacity`, dtypes, majors, `tile_shape_mn`, `cluster_shape_mnk`, `pingpong`, `persistent`, `is_dynamic_persistent`, `varlen_m`/`varlen_k`/`gather_A`/`batched`/`b_kn`/`swap_ab`/`use_tma_gather`/`has_batch_idx_permute`/`dist_op`, `epi_keys`, `concat_layout`, blockscaled params (`sf_dtype`, `sf_vec_size`, independent `sfa_batched`/`sfb_batched`, `a_mma_dtype`, `b_mma_dtype`), `post_init_attrs`, `packed_cd`, `split_k`/`split_k_mode`, `transform_a`/`transform_dims`, and `num_warps`. Compile args are normalized to one spelling (`RoundingMode(rounding_mode)`, `SplitKMode.SERIAL` when `split_k == 1`) because RAM compares with `==` while disk keys pickle (`IntEnum` vs `int` would otherwise duplicate `.o` files).
   - `build_gemm_epi_plan` wraps the compiled TVM-FFI handle with launch constants (`max_active_clusters`, `scheduler_static`, `call_ops`, `arg_template`, `epi_static`, `cu_tiles_tile_m`, `staged_split_k`, `use_d_as_c`, `clone_aliased_c`), cached per explicit-tile key in `_gemm_plan_cache` / `_gemm_symmetric_plan_cache` / `EpiMod._plan_cache`.
2. **Outer interface cache (`EpiMod._call_cache`, `_DefaultGemmMod._call_cache`, `_SymmetricGemmMod._call_cache`, `_w4a16_call_cache`)**:
   - Captures the **winning** inner `GemmEpiPlan` plus allocation recipes, sink shapes, and launch flags directly under raw caller metadata (`tensor_key(t) = (t.dtype, t.shape, t.stride())`). Warm eager calls bypass autotuner lookup, validation, and inner plan lookup in **one** dict probe and jump straight to `run_gemm_epi_plan`.
   - Because an outer hit bypasses validation, its key must subsume every metadata-derived decision (device, shapes, strides, dtypes, `C is D` aliasing, `packed_cd` offset parity, active ports, scalar modes, `config`, `tuned`, `rounding_mode`, transform digest). Conversely, invariants that **shape and stride cannot prove**—such as 16B/32B `data_ptr()` alignment (W4 blobs, mixed sub-byte TMA unpack) and live `cu_seqlens_m` tile counts—remain per-launch checks.
   - `_call_cache` is intentionally bypassed for rare/dynamic paths whose per-call views vary (runtime-operand transforms, and on `_DefaultGemmMod`: `varlen_m`/`varlen_k`/`gather_A`/`batch_idx_permute`/`m_bins`).

**Why `BoundedPlanCache` subclasses `dict` with lock-free reads and locked FIFO inserts:** Dynamic/varlen shapes can generate thousands of distinct `(shape, stride)` keys; an unbounded dict leaks RAM, while taking a Python `Lock` or maintaining LRU pointers on every warm hit adds microseconds to the hot path. Lock-free C-level `dict.get` on hits + lock-protected FIFO eviction on cold inserts bounds memory (32,768 entries) at zero warm-hit cost.

### 5.2 Trace-Time Layout Lowering (and Exact Scope Conditions)

Every PyTorch view (`.mT`, `.unsqueeze(0)`, `.permute()`) crosses the C++ dispatcher and allocates a `TensorImpl` (~1–2 µs each). Where layout algebra can express the relabel at `@cute.jit` trace time, the transformation becomes free at runtime:

| Lowering | Trace-time / stride mechanism | Holds when | Fallback / remaining host cost |
|---|---|---|---|
| **Caller `B` `(K, N)` / `(L, K, N)` / `varlen_k` `(total_K, N)`** | `GemmBase.rotate_batch_last` (`select(mB, [1, 0])` or `[1, 0, 2]`) | `cap >= 9`, and (on plain `gemm`) either non-swapped or trace-time `swap_ab` | Host `B.mT` on SM80 or host-swapped plain `gemm` (`split_k > 1` / varlen). |
| **Unbatched 2D dense operands** | `GemmBase.rotate_batch_last(..., append_batch_if_2d=True)` | `cap >= 9`, 2D dense, `not varlen`, `split_k == 1`, `batch_idx_permute is None` | Up to 4× `.unsqueeze(0)` (plus 5D→6D SFs) when `dense_2d` is false. |
| **Shared rank-1 `(N,)` bias** | `VecLoad._get_gmem_vec` & `concat_to_interleave(..., dim=0)` on `cute.rank == 1` (sub-32-bit concat vectors load elementwise into flat interleaved smem via `CopyUniversalOp`) | Always (batched, 2D, and `varlen_m`; fp32 and 16-bit) | None (avoids `.unsqueeze(0)`, `L > 1` shape bugs, and host bias permutes). |
| **Performance `swap_ab`** | `GemmBase` (`a_transposed`, `cd_transposed`) + row/col vec / SF flip | Dense SM90+ (and SM100/110 blockscaled, incl. mixed formats) `split_k=1` (both `EpiMod` element sink-less and plain `gemm`/`gemm_add`, incl. `concat_layout`) | Host `.mT` fallback on plain `gemm` when `split_k > 1` or SM80. |
| **Symmetric mirror `mAuxOut = D^T`** | `GemmSymmetricMixin.rotate_batch_last` (`select(mD, [1, 0, 2])`) | `cap >= 9` | Host `D.mT` on SM80. On SM90+, also avoids a `torch.compile` read/write alias lie. |
| **W4 `PackedWeight` `(blob, sf)` to 6D/5D TMA boxes** | `TransformAW4.make_a_tma` & `AuxKTileStrip.make_tma` (`recast_ptr` + `make_layout`); host uses metadata-only `_cell_contiguous_and_elems` | Always on W4 (eliminates 6 host views/permutes per call) | Per-call 16B `data_ptr()` check. |
| **Split-K semaphore & workspace** | `alloc_split_k_kernel_buffers` allocates via `torch.empty_strided` in kernel stride order | Always for `SERIAL` / `PARALLEL` split-K (eliminates 2× `.permute()`) | Per-launch `zero_()` memsets (semaphore always; workspace in `PARALLEL`). |

**Explicit host materializations that remain by necessity:**
- `C.clone()` in `run_gemm_epi_plan` when `C.data_ptr() == D.data_ptr()` and `concat_layout` marks only one of `"C"` or `"out"` (preventing read-after-write corruption during layout conversion).
- `SplitKMode.SEPARATE` 16B-padded f32 workspace allocation. When `C` and `D` have opposite majorness, the reduction uses scalar loads instead of copying `C`.
- `F.pad` on row/tile operands and `out[..., :n_out]` slicing when `PackedWeight` has `n_out < n_full`.

### 5.3 Deliberate Host Invariants

- **Never cache tensor views**: a PyTorch view freezes its source `data_ptr()`, silently aliasing stale memory on replay.
- **Per-call `EpilogueArguments` construction unless `epi_static`**: carries live pointers/scalars; only an all-absent epilogue with no in-kernel split-K buffers reuses a static tuple.
- **Stream-safe scratch allocation**: split-K buffers and `cap <= 9` dynamic-scheduler semaphores are allocated per launch (riding PyTorch's stream-aware caching allocator) so concurrent CUDA streams never race on a shared turnstile semaphore or partials workspace. This trades per-launch `zero_()` memsets for stream-safety by construction.
- **Why all three `SplitKMode`s exist**: `SERIAL` gives bitwise determinism with single-kernel epilogue fusion (at the cost of per-tile turnstile waits); `PARALLEL` minimizes latency via arrival-order accumulation (nondeterministic); `SEPARATE` gives determinism *without* turnstile stalls by writing `split_k ×` raw fp32 partials and reducing in [`quack/split_k_reduce.py`](../quack/split_k_reduce.py)—at the cost of `split_k ×` workspace memory, a second kernel launch, and a linear-only epilogue (3D non-swapped dense non-blockscaled GEMMs only; rejected by `EpiMod.gemm`).

---

## 6. Configuration Legality, Heuristics, and Autotuning

### 6.1 `cta_tile_shape_m` and `config_valid`

On SM100 and SM110 (`cap in (10, 11)`), an even `cluster_m` enables 2-CTA MMA instructions that split `tile_m` across the CTA pair—for `tile_m in (128, 256)` in dense mode, but **only** `tile_m == 256` in blockscaled mode. [`is_2cta_sm100`](../quack/gemm_config.py) is the single source of truth shared directly by both `GemmSm100.use_2cta_instrs` and [`cta_tile_shape_m(tile_m, cluster_m, device_capacity, blockscaled)`](../quack/gemm_config.py). Every host tile-count computation—split-K workspace sizing, `varlen_m` `cu_tiles_m` prefix values (whose length is always `num_seqs + 1`, so a wrong `cta_tile_m` silently corrupts the prefix *values* and partial row offsets), symmetric cluster footprints, and M-fold reduce-sink slicing—uses `cta_tile_shape_m`.

[`config_valid`](../quack/gemm_runtime/autotune.py) is the shared legality gate used across autotune pruning (`prune_invalid_gemm_configs`, `_prune_for_mod`), fallback selection (`select_valid_config`), `torch.compile` resolution, `gemm_tuned`, and explicit `config=` validation on `EpiMod.__call__` / `EpiMod.plan` (including SM90/SM120 arch checks for `transform_a`).

Hardware constraints encoded in `config_valid`:
- **Structural & arch (`config_supports` / `config_valid`)**: power-of-two `cluster_m`/`cluster_n`, `cluster_k == 1`, arch max cluster size (`16` on SM90/SM10x, `8` on SM110 Thor, `1` on SM8x/SM120—no TMA multicast on SM120), SM100/110 `tile_m == 256` requiring even `cluster_m` (2-CTA MMA), `varlen_m` forbidding `swap_ab` (ragged M cannot flip into N), packed-FP4 outputs (`float4_e2m1fn_x2`, packed along caller N) forbidding `swap_ab`, and `gather_A` requiring `cluster_n == 1`, no `swap_ab`, and on SM90 `tile_n != 208` and `not is_dynamic_persistent`. (`config_capacity` maps SM110 onto SM100.)
- **TMA gather (`config_valid`)**: `use_tma_gather` requires `allow_tma_gather=True`, `gather_A=True`, and `cap in (10, 11)`.
- **Blockscaled (`blockscaled_config_ok`)**: rejects `gather_A` and `swap_ab` on SM120 (on SM100/110 allows `swap_ab` without `varlen_m`/`varlen_k` or `SFD`, including mixed A/B formats and prepass-less element-mode sink-less `EpiMod`); requires `tile_k is None` (derived from the MMA instruction). `concat_layout` on blockscaled inputs `"A"`/`"B"` is rejected in `_resolve_concat_layout` (while `"out"`/`"C"`/`"bias"` remain allowed). SM100/110 requires `tile_m in (128, 256)` (`256` needs even `cluster_m`), `64 <= tile_n <= 256` with `tile_n % 64 == 0` (hardware SF TMEM is 64-N granular at UTCCP write and QMMA read), and `cluster_m, cluster_n <= 4` (SF multicast limit). SM120 requires `tile_m, tile_n in (128, 256)` and `1×1` cluster.
- **Quantized output (`sfd_config_valid`)**: no `swap_ab`; SM100/110 requires `tile_n % 64 == 0` (whole 16/32-element SF vectors) and `cta_tile_shape_m(..., blockscaled) == 128` (matching the `(4, 1)` epilogue warp shape); SM120 requires `tile_m % 64 == 0` (and `tile_n % 32 == 0`, `tile_m % 192 != 0` for rowwise `SFD`, since 192 breaks 128-row SF striping).
- **Symmetric (`symmetric_config_valid`)**: no `swap_ab`, `split_k == 1`, `cluster_k == 1`, and square cluster footprint `cta_tile_m * cluster_m == tile_n * cluster_n` so off-diagonal mirror tiles match 1:1.
- **Transforms & epilogues**: `transform_a.config_ok(c)` (e.g., W4 requires `pingpong=False`, `cluster_m == 1` for its RS decode pipeline) + `n_full % c.tile_m == 0`; `EpiMod` `swap_ab` restricted to prepass-less element-mode sink-less with `b_kn=True` (dense SM90+ or SM100/110 non-varlen blockscaled); `acc_pair` requires `tile_n % 2 == 0` (and SM90 `tile_n % 32 == 0` with aux outputs for halved gated epilogue tile/STSM alignment); per-op `op.tile_n_valid(c.tile_n, val)` (e.g., `MaxLog2` requiring `tile_n == group_cols`); and `check_oob=False` sink divisibility + caller-sink buffer shape checks.

### 6.2 Why `tuned=True` Is Default, Heuristic Fallbacks, and Autotuner Mechanics

High-level GEMM APIs default to `tuned=True` because tile/cluster/swap choices swing throughput by 20–50% across shapes and architectures, and steady-state workloads amortize the first-call sweep (and persist winners to `$QUACK_AUTOTUNE_CACHE_DIR`). The trade-off is cold first-call latency per exact `(shape, stride, dtype)` key—which is why eager `m_bins` (on `_DefaultGemmMod`) and `tuned=False` heuristics exist for variable-`M` or latency-sensitive startup paths:
- **Untuned / fallback heuristics**: pure dense plain GEMM first queries `nvmmh_config` (nvMatmulHeuristics) if installed; otherwise `select_valid_config` is the single shared selector. On SM100/110 at decode-size `0 < M <= 128` (static shapes or bucketed via `m_bins`), `select_valid_config` first proposes `small_m_swap_config` (fp8/bf16/fp16 dense and all SM100 blockscaled formats including mixed A/B, across plain GEMM, compiled C++/Python paths, and legal prepass-less element-mode sink-less `EpiMod`s) and validates it against `config_valid` with full call context (excluding varlen, gather, concat, SFD/packed-FP4 output, reduce sinks, prepass, `b_kn=False`, and `transform_a`; dynamic `SymInt` shapes without `m_bins` skip the preference rather than adding specialization guards). When inapplicable or rejected, `select_valid_config` falls back to `blockscaled_default_config(m, n, cap)`, W4's `pick_w4_cfg` / `pick_w4a8_cfg` (CTA-coverage rules on H100 and a wave-efficiency score with lazy GPU-blind SM-count fallback for SM120 prefill, preserving `split_k` in `TransformModBase.default_config`), or `default_config`, then scans `_config_space` unswapped (appending edge candidates such as SM90 `tile_n=64` for `check_oob=False` sinks and 64-row `pingpong=False` W4 tiles so narrow shapes do not prune empty).
- **Split-K tuning (`expand_split_k_configs`)**: when `split_k=None` on occupancy-starved plain GEMMs, `prune_invalid_gemm_configs` expands surviving candidates with `split_k ∈ {2, 4, 8, 16}`.

Four mechanics in [`quack/autotuner.py`](../quack/autotuner.py) and [`quack/gemm_runtime/autotune.py`](../quack/gemm_runtime/autotune.py) exist for concrete correctness and measurement reasons:

1. **L2-cold rotated CUDA-graph sweeps (`clone_l2_rotate_inputs`)**: benchmarking one buffer in a loop measures L2-hit latency rather than DRAM-cold throughput and biases toward small tiles. Pre-allocating rotated clones once per shape and rotating inside a CUDA graph removes both host enqueue overhead and artificial L2 residency, while overlapping cold compiles with the async-compile pool (`CompilePending` rotation).
2. **Synthetic `inspect.Signature` in `tuned_mod_gemm`**: `Autotuner` keys and L2-clones only top-level named tensor parameters; a dict kwarg would share one buffer across replays. Flattening `epi_args` and `transform_operands` into explicit keyword-only parameters gives every tensor first-class keying and L2 rotation.
3. **Worst-case sink allocation + per-config slicing (`sink_arg_shapes` / `_sink_slice`)**: reduce sinks are sized by `ceil(N / tile_n)` or `ceil(M / cta_tile_m)`. Allocating once at the sweep's minimum tile sizes and slicing per candidate config lets one buffer serve all configs.
4. **Device capability in `key` (`dev_added`) and `UntypedStorage` CPU backup on OOM**:
   - `self.cache` is probed *before* `prune_configs`, and disk caches may be shared across machines/GPUs. Stamping `get_device_capacity(arg.device)` once on the first CUDA tensor across `args`/`kwargs` (`dev_added`) prevents cross-arch collisions while keeping the hot key loop cheap.
   - If L2 cloning OOMs at extreme sizes, `_bench` falls back to `do_bench` directly on caller tensors—which would corrupt live `out`/`D` on in-place accumulation (`add_to_output`, `C is out`). Because GPU HBM is already full, `Autotuner` snapshots writable output storage (`out`/`D`, deduplicated by `data_ptr()` via `seen_ptrs`) to **CPU host RAM** via `UntypedStorage` and restores it in `finally:`—using zero extra GPU memory, preserving arbitrary views, and avoiding autograd version-counter bumps.

---

## 7. `torch.compile` and TorchInductor Integration

[`quack/gemm_runtime/torch_op.py`](../quack/gemm_runtime/torch_op.py) bridges every `GemmMod` (`EpiMod`, `_DefaultGemmMod`, `_SymmetricGemmMod`) into PyTorch's compiler stack.

A **plain** call (element mode; no operand transform, blockscaled input, `varlen_k`, gather,
split-K, in-place `C is D` or mutated operand) is recorded as `quack::gemm_epi_n`: the
`quack::gemm_epi` schema plus a string of per-call dim policies. It is served by
`quack.dispatch`, which picks the kernel from the call's key when the graph runs and launches
it natively; see [`dispatch_design.md`](dispatch_design.md). The op pair below serves every
other call.

### 7.1 Why One Digest-Addressed Custom-Op Pair (and How Autograd Composes)

```python
quack::gemm_epi(
    str digest,
    Tensor[] ins,
    Tensor(a!)[] outs,
    float[] float_scalars,
    int[] int_scalars,
    str meta,
) -> ()

quack::gemm_epi_f(
    str digest,
    Tensor[] ins,
    float[] float_scalars,
    int[] int_scalars,
    str meta,
) -> Tensor[]
```

- **Why digest + `meta` instead of per-mod custom ops or typed schemas?** User-defined `@gemm_epilogue` closures are open-ended and cannot register unbounded `torch.library.custom_op` schemas, and a fixed typed schema cannot represent arbitrary combinations of optional inputs, aux outputs, reduce sinks, and mutated extra ops. One digest-addressed op pair handles every built-in and user mod uniformly; [`gemm_interface.py`](../quack/gemm_interface.py) additionally keeps thin `quack::gemm` / `quack::gemm_add` functional FX façades for compiler passes that insert plain dense GEMM nodes directly.
- **Why functional (`gemm_epi_f`) + mutating (`gemm_epi`)?** When no caller-owned writable tensors exist, `gemm_epi_f` gives AOTAutograd/Inductor clean SSA outputs with zero mutation bookkeeping (its fake kernel `_alloc_outs_from_meta` reads `cap` from `meta` so fake output allocation never touches CUDA hardware). When the caller supplies any pre-allocated output (`out=`), caller sink buffer, mutated extra op (`op.is_mutated`, e.g., `mSFD`, `mSFDCol`, `postact_sf`), or `C is D` alias, `compile_call` routes **every writable tensor** through `outs` on `gemm_epi` (`mutates_args={"outs"}`) and omits aliased `C` from `ins` (`c_aliases_d=True`) so functionalization and Inductor dependency analysis stay sound.
- **Hot-path overhead fixes**: `_parse_meta(meta)` is `@functools.lru_cache(maxsize=512)` (eliminating repeated `ast.literal_eval` parsing); `gemm_epi_f` calls `_gemm_epi_impl` directly rather than re-dispatching through the boxed `gemm_epi` op; runtime float/int scalars ride `float_scalars`/`int_scalars` so varying scalar values do not churn `_parse_meta`'s LRU cache and 64-bit ints preserve full precision (note: ATen custom ops still unbox Python `SymFloat` to `double` at the C++ boundary, so callers needing zero Dynamo guard recompiles across varying Python floats pass a 1-element CUDA tensor).
- **`float8_e8m0fnu` encoding**: viewed zero-copy as `uint8` on both `ins` and `outs` (`_encode_tensors`/`_decode_tensors`) for portable custom-op schema/fake handling.
- **Autograd composition**: `quack::gemm_epi[_f]` and `quack::gemm[_add]` intentionally carry no autograd formulas—they are compiler-facing building blocks. Training composes through higher-level `torch.autograd.Function` wrappers (e.g., linear/MLP modules) or post-grad AOTAutograd graphs that are already differentiated.

### 7.2 Conditional Trace-Time Config Resolution & `m_bins` Bucketing

`compile_call` resolves a `GemmConfig` at trace time **only** when `config is None` **and** either (a) reduce sinks are active (their partial-buffer shapes depend on `tile_m`/`tile_n` and must be known to build the FX graph) or (b) the caller explicitly passes `m_bins` with `tuned=True`. Ordinary sink-free calls without `m_bins` leave `meta["config"] = None` and resolve/autotune at runtime inside `_gemm_epi_impl` (so under `dynamic=True`, a sink-less GEMM without `m_bins` autotunes per exact runtime shape without graph recompiles).

When trace-time resolution *does* run (`resolve_bucketed_config`):
1. **Regime bucketing (`bucket_dim`)**: dynamic dimensions (`M` via configurable `m_bins`, defaulting to `DEFAULT_M_BINS = (32, 128, 512, 4096)` and overridable via `QUACK_M_BINS`, `set_default_m_bins`, or per-call `m_bins=`; plus `_NK_BINS` / `_L_BINS` under `torch.compile`; values above `bins[-1]` map to `2 * bins[-1]`) pass through guarded `if dim <= b: return b` checks. For `SymInt`s, TorchDynamo's `ShapeEnv` installs range guards (`b_{i-1} < M <= b_i`) and yields a concrete Python `int`, bounding shape-driven recompiles to one per bin.
2. **Flat primitives into `@torch._dynamo.assume_constant_result`**: Dynamo rejects dataclasses, NamedTuples, and in-graph `TupleVariable`s on `@assume_constant_result`, so `resolve_bucketed_config` unpacks all key fields as positional `str`/`int`/`bool` arguments into `_resolve_config_flat(...)` (backed by `_COMPILE_TUNE_CACHE`).
3. **Pure-value-only synthetic tuning on cold misses**: when a cold bucket has only plain floating-point value tensors, `@torch.compiler.disable _cold_resolve_config(...)` exits FakeTensor/Dynamo modes (`_disable_current_modes()`), isolates RNG state (`torch.random.fork_rng`), synthesizes aligned CUDA fixtures at the bucketed shape, runs `_autotune_synthetic` on CUDA, and caches `(GemmConfig, split_k)`. Calls with `cu_seqlens_*`, `A_idx`, `batch_idx_permute`, blockscaled SFs, `transform_a`, mutated extra ops, caller sinks, `check_oob=False` sinks, non-float tensor operands, `"value"`/`"apply"` ports—or stochastic rounding / `add_to_output` on fn mods—skip synthetic tuning and call `select_valid_config` (preventing OOB gathers on random indices or invalid synthetic layouts). For `check_oob=False` sinks, `compile_call` emits `torch._check(dim % tile == 0)`.

### 7.3 Why Reduction Finalizers Run as Traced PyTorch Ops

CTAs write per-tile float32 partials into scratch buffers; only **internally allocated** (scratch) sink partials are finalized (caller-supplied sink buffers are written in place). Under `torch.compile`:
- `compile_call` runs `op.host_finalize(buf)` (or `op.host_finalize_varlen(buf, cu_seqlens_m, cta_tile_m)` for `varlen_m` M-fold sinks) in plain PyTorch immediately after `quack::gemm_epi[_f]`.
- `gemm_rms` runs `torch.rsqrt(partials.sum(dim=-1) * (1.0 / N) + eps)` under `torch.compiler.is_compiling()`, while eagerly calling the dedicated `rms_final_reduce` kernel.

Exposing finalization as standard ATen ops lets TorchInductor fuse the reduction with downstream elementwise/norm consumers (note that eager `rms_final_reduce` and compiled PyTorch `sum`+`rsqrt` use different reduction trees and therefore match within standard fp32 tolerance rather than bit-for-bit).

### 7.4 Worked Trace: `gemm_rms` End-to-End

Following `out, rstd = gemm_rms(A, B, norm_weight=w)` with `A: (M, K)`, `B: (K, N)` illustrates how the layers interact:

1. **Public wrapper (`gemm_interface.py`)**: unpacks containers (`_unpack_operand`), allocates `out: (M, N)`, selects the pre-registered `sq_reduce_mod(has_aux=False)` (where `ColVecReduce("mColVecReduce", scaled=True)` has `host_finalize = None` so the wrapper owns finalization), and invokes `mod(A, B, None, out={"D": out}, mRowVecBroadcast=w)`.
2. **Eager warm hit**: `EpiMod.__call__` hashes raw tensor metadata into `_call_cache` → retrieves `(GemmEpiPlan, recipes, sink_shapes, ...)`, allocates `partials: (M, ceil(N / tile_n))`, calls `run_gemm_epi_plan` (zero host views on SM90+, packing `EpilogueArguments` once), and returns `partials` to `gemm_rms`, which runs `rms_final_reduce(partials, scale=1.0 / N, eps=eps)`.
3. **`torch.compile(dynamic=True)`**: `EpiMod.__call__` enters `compile_call`. Because `mColVecReduce` is an active sink, `resolve_bucketed_config` buckets symbolic `M` through `m_bins` (`ShapeEnv` range guard → concrete `m_b`) and resolves `cfg` via `_resolve_config_flat` (cold bucket synthesizes `(m_b, N, K)` CUDA fixtures once and autotunes). `compile_call` allocates `partials` of shape `(M, ceil(N / cfg.tile_n))`, emits `quack::gemm_epi` with `outs=[out, partials]` (both mutated), and returns `partials` to `gemm_rms`, which traces `torch.rsqrt(partials.sum(dim=-1) * (1.0 / N) + eps)` directly into the FX graph for TorchInductor fusion.

---

## 8. Measured Host-Enqueue & Codegen Snapshot

Host-side enqueue latencies (pinned CPU, GPU-side backlog burner to measure CPU launch overhead rather than device compute time; measured on commit `c095714`, 2026-12-01, across H100 `SM90`, B300 `SM103`, and RTX 5090 `SM120`):

| Path / Metric | H100 (`SM90`) | B300 (`SM103`) | RTX 5090 (`SM120`) |
|---|---|---|---|
| `EpiPlan.run()` (prepared replay) | **4.75 µs** | **6.19 µs** | **7.17 µs** |
| `quack.gemm_symmetric.gemm_symmetric` (explicit-tile dispatch) | **7.26 µs** | **8.25 µs** | **10.91 µs** |
| `quack.gemm.gemm` (explicit-tile dispatch) | **8.67 µs** | **9.61 µs** | **12.87 µs** |
| `EpiMod.__call__(out=...)` (warm `_call_cache`) | **9.56 µs** | **10.65 µs** | **15.26 µs** |
| `quack.gemm_w4.gemm_w4a16(PackedWeight, out=...)` (warm) | **9.81 µs** | *(SM90/SM120 only)* | **15.58 µs** |
| `quack.gemm_interface.gemm(out=...)` (warm) | **10.75 µs** | **11.13 µs** | **14.14 µs** |
| `_parse_meta` (`@lru_cache` under `torch.compile`) | **0.034 µs** | **0.038 µs** | — |

On a warm `quack.gemm_interface.gemm(A, B, out=D)` call (dense 2D SM90+, non-swapped, `split_k=1`), host work breaks down to: container type check (`type(X) is Tensor`), `_DefaultGemmMod._call_cache.get(ck)` (1 C-level dict lookup over `tensor_key` tuples), `run_gemm_epi_plan` (reusing `scheduler_static` and `epi_static`, 0 host view dispatches, 0 scratch allocations; on commit `c095714` this went through the since-retired `run_gemm_plan` shim), and `launch_gemm` (TVM-FFI call, ~3.8–4.7 µs floor).

In SASS/register inspection on the same commit, `@gemm_epilogue` matched hand-written `GemmDefaultEpiMixin` in SASS instruction count, register pressure, and bitwise output on H100 (`SM90`) across pure, `+C`, and full linear epilogues, and matched Blackwell `FHADD` emission (`256` instructions) on B300 (`SM103`) for `acc + c`.

---

## 9. Future Work: Closing Remaining Asymmetries

The architecture already converges on one host runtime spine (`gemm_runtime/host.py`) and one `torch.compile` custom-op pair (`quack::gemm_epi[_f]`), but several upper-layer asymmetries remain where full unification was deferred. Closing them in order would simplify the stack further:

1. **Converge the two linear-GEMM paths (`_DefaultGemmMod` / `GemmDefaultEpiMixin` vs. `linear_d_mod` / `EpiMod`).**
   Today plain `gemm()`/`gemm_add()` runs `_DefaultGemmMod` + `gemm_tuned` + `GemmDefaultEpiMixin`, while `gemm(A, PackedWeight)` / `gemm(TransformedOperand, B)` branches to `linear_d_mod` (`EpiMod` + `tuned_mod_gemm`). Unifying them requires:
   - Adding `varlen_k`, `batch_idx_permute`, `expand_split_k_configs` in `tuned_mod_gemm`, and `AllGatherArguments` to `EpiMod.__call__` / `EpiMod.gemm`.
   - Routing quantized-output `SFD`/`SFDCol` on `D` cleanly through `EpiMod` (mirroring `TileStore(..., quant=BlockScaleFactorStore(...))` on aux outputs).
   - Verifying register/SASS parity on SM100 for full linear epilogues (`acc * alpha + c * beta + bias`, where `@gemm_epilogue` currently uses ~178 regs vs. `GemmDefaultEpiMixin`'s 154 regs) before retiring `_DefaultGemmMod` or keeping `GemmDefaultEpiMixin` solely as a kernel-level escape hatch.
2. **Move NVFP4 `per_tensor_scale` into `GemmBase` (`scale_a`, `scale_b`).**
   Currently, NVFP4 per-tensor scales are multiplied on the host (`scale_a * scale_b`, launching a small extra PyTorch GPU kernel per call even inside `EpiPlan.run()`) and folded into `alpha`, which forces every NVFP4-compatible epilogue to declare an `alpha` parameter and blocks `gemm_dact` from supporting NVFP4. Passing `(scale_a, scale_b)` as optional scalar pointers into `GemmBase`'s accumulator load (multiplied once per tile in-kernel before `prepass` and `epi_visit_subtile`, and forwarded to `split_k_reduce` in `SEPARATE` mode) eliminates the extra kernel launch and makes NVFP4 work uniformly across all epilogues.
3. **Finish generalizing `quack.gemm_w4` into the unified `transform_a` path.**
   `gemm_w4a16` and `gemm_w4a8` are special cases of `transform_a` (layout-owning `DecodeFormat` transforms paired with simple scaling epilogues) that still carry their own entry points and `_w4a16_call_cache`. With `split_k` and string format names (`transform_a="int4"`) already wired into `EpiMod.__call__` and `torch.compile`, the remaining steps to generalize *all* `transform_a` kinds (packed formats, value `@a_transform`s with runtime operand strips, and dropout) are:
   - Letting `EpiMod._call_cache` cache runtime-operand value transforms (`needs_operands=True`) too, rather than giving only W4 a warm cache fast path.
   - Accepting `PackedWeight` and `TransformedOperand` across all public `gemm_interface` wrappers (`gemm_add`, `gemm_act`, `gemm_rms`, etc., not just plain `gemm()` and `EpiMod`) and supporting `C` / residual inputs with layout-owning transforms.
   Once these land, `gemm_w4.py` shrinks to thin backwards-compatible sugar (or retires in favor of `PackedWeight` + `gemm` / `EpiMod`).
4. **Generalize `rounding_mode` / `sr_seed` + output quantization into a per-output `StoreCodec`.**
   Today `rounding_mode` is threaded as a kernel-global knob across 7+ host/device layers, `gemm_base.py` hardcodes `epi_loop_tensors.get("sr_seed")` right after `quant.quantize(...)`, and `epilogue/library.py` doubles `_LINEAR_D_MODS`, `_LINEAR_ACT_MODS`, and `_NORM_ACT_MODS` (`sr in (False, True)`) solely to attach `Scalar("sr_seed")`. Conceptually, stochastic rounding (`RS`), plain `RN`, and `BlockScaleFactorStore` all occupy the exact same output-encoding boundary—the output-side dual of `TransformA` / `DecodeFormat` on the input side (converting `f32` epilogue register fragments into stored bits, optionally consuming runtime params like `sr_seed`/`sfd_norm_const` and emitting side outputs like `SFD`/`SFDCol`/`amax`). Modeling them as composable per-output `StoreCodec` objects attached to `DStore` / `TileStore` would eliminate global `rounding_mode` plumbing, halve the `sr` cross-product in `library.py`, allow heterogeneous per-output rounding/quantization (and composed blockscaled + stochastic rounding), and give future output formats (delayed-scaling FP8 with fused `amax`, packed MXFP6 stores, Hadamard-rotated stores) a single extension seam.
5. **Shape-symbolic outer `_call_cache` & eager `m_bins` on `EpiMod`.**
   `_call_cache` currently keys on exact `tensor_key(A)` (including exact `M`), and `_DefaultGemmMod._call_cache` skips caching entirely on `varlen_m`/`varlen_k`/`gather_A`/`m_bins`; meanwhile `EpiMod.__call__` uses `m_bins` only under `torch.compile`. When `config` is explicit or selected via `m_bins`, keying the outer cache on `(dtype, ndim, majorness, alignment_class)` and computing output/sink shapes from live `(L, M, N)` would give O(1) warm cache hits across variable sequence lengths without autotune thrashing.
6. **SM80 trace-time relabeling & unified RAM/disk JIT cache key.**
   When `GemmSm80` is brought to parity, adopting `GemmBase.rotate_batch_last` (`b_kn`, `append_batch_if_2d`) removes the remaining `cap >= 9` host view fallbacks and `use_d_as_c`. Separately, deriving the in-memory and disk `jit_cache` keys from one canonical keyer would eliminate equal-in-RAM-but-pickles-differently (`IntEnum` vs. `int`) hazards structurally (pending a warm-path overhead measurement).
7. **Unify `B` orientation on `EpiMod` (`__call__`/`plan` `(K, N)` vs. `.gemm` `(N, K)`).**
   Today the public PyTorch layer (`gemm_interface.*`, `EpiMod.__call__`, `EpiMod.plan`) takes `B` as `(K, N)` / `(L, K, N)`, whereas the low-level explicit-tile layer (`quack.gemm.gemm`, `quack.gemm_symmetric.gemm_symmetric`, `EpiMod.gemm`, `tuned_mod_gemm`) defaults to CUTLASS/kernel `(N, K)` (`b_kn=False`). Putting both `__call__` (`(K, N)`) and `.gemm` (`(N, K)`) on the same `EpiMod` object is an easy footgun; once callers move explicit-tile launches onto `mod(A, B, out=..., config=...)` / `mod.plan(...)`, demoting `EpiMod.gemm` to an internal `_gemm` (or flipping it to `b_kn=True` once SM80 supports trace-time `b_kn`) removes the split convention on a single class.

---

## 10. History

The current architecture is the outcome of three consolidations over earlier generations of QuACK:

- **2026-07 Layer Reorganization** (see [`AI/epilogue_transform_reorg.md`](../AI/epilogue_transform_reorg.md)): Split a monolithic `gemm_epilogue.py` and scattered host helpers into `quack/epilogue/`, `quack/operand_transform/`, and `quack/gemm_runtime/` with one-way imports, moving feature rules onto `EpiOp` (`fn_port`, `sink_alloc_shape`) and `TransformModBase`.
- **2026-11 Identity & Transport Overhaul**: Replaced picklable reference wrappers (`GemmClassRef`, `TransformARef`), local registries, and side-channel cloudpickle payloads with `GemmMod`—digest-keyed caching, by-value `cloudpickle` transport to async-compile workers, and `DecodeFormat` instances acting directly as transform mods.
- **2026-12 Unified GEMM Interface & Runtime**: Earlier code maintained two parallel host stacks—a legacy plain-GEMM stack (`_compile_gemm`, `_GemmPlan`, `_compile_gemm_symmetric`, `quack/gemm_iface.py` with `_GemmIfacePlan`, 12 bespoke `*_out` `torch.library.custom_op`s, and a separate `prune_invalid_gemm_configs`) alongside the generic `EpiMod` / `gemm_runtime` stack—plus 12 `_gen_epi_fn` `exec()` code-gen factories in `epilogue/library.py` and per-call host tensor views for `B`, W4 blobs, Symmetric `D.mT`, and split-K scratch. The unification retired `_compile_gemm`, `_compile_gemm_symmetric`, `gemm_iface.py`, all 12 bespoke `*_out` custom ops, and all `_gen_epi_fn` `exec()` sites; introduced default-value port markers with `_mint` compile-out, `PackedWeight` / `TransformedOperand` containers, trace-time layout lowerings, the shared `config_valid` filter, and `_DefaultGemmMod` / `_SymmetricGemmMod` adapters routing every GEMM family onto `quack/gemm_runtime/`.
