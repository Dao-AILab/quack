# QuACK PyTorch ↔ TVM-FFI C++ Bridge Design

This document explains the architecture of QuACK's C++ `TORCH_LIBRARY` → Apache TVM-FFI dispatch bridge (`quack/torch_ffi` and `@cute_op(..., cpp=...)`): its objectives, system constraints, *why* each boundary and invariant is designed the way it is, and how to opt a kernel in safely.

---

## 1. Objectives & Constraints

### Objectives

1. **Zero Python/GIL re-entry under `torch.compile`:** Eliminate the ~16–25 µs/op round-trip that Python `@torch.library.custom_op` pays when TorchInductor dispatches back into Python, for both default `torch.compile` (Python wrapper) and `torch.compile(..., options={"cpp_wrapper": True})` (~3–6 µs/op marginal dispatch).
2. **Zero eager overhead:** Eager callers must remain on `@cute_op`'s direct Python → TVM-FFI fast path without evaluating compile-time planning logic.
3. **Zero per-kernel C++ code:** Adding C++ dispatch to a new kernel family must require no new C++ schemas, no per-kernel C++ glue, and no changes to public wrapper functions (`rmsnorm_fwd`, `softmax_fwd`, `topk_fwd`, etc.).
4. **Pure-Python wheel distribution:** Keep `quack-kernels` installable as a pure-Python wheel across PyTorch versions (`torch>=2.10`) without maintaining a matrix of prebuilt `libtorch` ABI wheels.
5. **Soundness by construction:** Preserve exact numerical, autograd, multi-device, multi-stream, `torch.export`, and `--async-compile` semantics; any shape, layout, or mode whose contract cannot be proven statically must fall back cleanly to the existing Python `@cute_op`.

### Constraints

- **PyTorch dispatcher & `cpp_wrapper` ABI (`torch>=2.10`):**
  - Only ops registered via C++ `TORCH_LIBRARY_IMPL` stay Python/GIL-free under `torch.compile`.
  - PyTorch's zero-allocation `StableIValue` C++ fast path in `cpp_wrapper` supports flat optional tensor/scalar schemas on all `torch>=2.10` releases, whereas variadic `ListType` (`Tensor[]`/`float[]`/`int[]`) avoids Python fallback only via C++ `callBoxed` on `torch>=2.14` (at a small `c10::List` boxing cost).
- **CuTe-DSL & Apache TVM-FFI C ABI:**
  - CuTe-DSL kernels are JIT-compiled in Python (MLIR → PTX → relocatable `.o` via `@jit_cache`) and invoked through `TVMFFIFunctionCall(handle, TVMFFIAny*, nargs, &result)` with `TVMFFIEnvSetStream`. C++ cannot compile a missing kernel on its own.
  - Flat top-level tensor arguments cross zero-copy as borrowed stack `DLTensor*` (`kTVMFFIDLTensorPtr`). Inside owning `tvm::ffi::Array` containers (used by CuTe-DSL's nested `@mlir_namedtuple` arguments such as `EpilogueArguments`, `TileSchedulerOptions`, and `VarlenArguments`), `apache-tvm-ffi` disallows raw `kTVMFFIDLTensorPtr`, so tensors inside dynamic tuples cross zero-copy as owning `tvm::ffi::Tensor` objects backed by `FromNDAllocStrided` retaining an `at::Tensor` refcount.
- **Dynamo / `FakeTensorMode` limitations:**
  - At trace time, tensors are `FakeTensor`s with no `data_ptr()`; `t.storage_offset()` is disallowed inside `torch.autograd.Function` Higher-Order Operators (`fullgraph=True`); symbolic dimensions (`SymNodeVariable`) cannot cross `@torch._dynamo.assume_constant_result` or `math.gcd`.
- **Process-local handles & Inductor disk caching:**
  - A compiled TVM-FFI handle lives in-process (backed by CuTe-DSL's LLVM JITLink `ExternalBinaryModule`). Any integer `plan_id` baked into an Inductor FX graph is invalid in a fresh process—including ordinary Inductor disk-cache hits and `torch.export` `.pt2` artifacts.

---

## 2. Architecture Overview

```mermaid
flowchart TD
    CALL["Public Wrapper (rmsnorm_fwd, softmax_fwd, topk_fwd, ...)<br/>allocates outputs, calls @cute_op"]
    GATE{"torch.compiler.is_compiling()?"}
    EAGER["Eager Fast Path<br/>self._init_fn(*args, **kwargs)<br/>(0 bridge overhead)"]
    EXP{"cpp plan attached AND<br/>not is_exporting() AND<br/>is_available()?"}
    PLAN["Metadata-Only plan_fn(*args, **kwargs)<br/>returns Kernel(compile_fn, key, args, div) or None"]
    TRY["try_launch(compile_fn, key, args, outs=..., div=...)<br/>checks static keys, CUDA device, stride % div == 0,<br/>deduplicates exact in/out aliases, resolves (plan_id, nonce)"]
    FLAT{"<=4 ins/outs and<br/><=2 floats/ints?"}
    CFLAT["quack_c::run_tvm_ffi_flat<br/>(StableIValue stack fast path)"]
    CVAR["quack_c::run_tvm_ffi<br/>(variadic overflow)"]
    CPP["C++ dispatch_plan_raw (_torch_ffi.cpp)<br/>validate nonce -> all-outs-empty check -> CUDAGuard & StreamGuard<br/>-> stack DLTensor* + aligned read clone -> TVMFFIFunctionCall -> bump_version()"]
    PYOP["Fallback: self._custom_op(*args, **kwargs)<br/>(existing Python @cute_op + no-op fake)"]

    CALL --> GATE
    GATE -- "No" --> EAGER
    GATE -- "Yes" --> EXP
    EXP -- "No" --> PYOP
    EXP -- "Yes" --> PLAN
    PLAN -- "None" --> PYOP
    PLAN -- "Kernel" --> TRY
    TRY -- "False" --> PYOP
    TRY -- "True" --> FLAT
    FLAT -- "Yes" --> CFLAT --> CPP
    FLAT -- "No" --> CVAR --> CPP
```

The bridge consists of two generic files with **zero kernel-specific imports**:
- [`quack/torch_ffi/_torch_ffi.cpp`](../quack/torch_ffi/_torch_ffi.cpp): Lock-free C++ plan table, `StackDLTensor` marshaling, RAII device/stream/result guards, alignment repair, version bumping, and `TORCH_LIBRARY(quack_c)`.
- [`quack/torch_ffi/__init__.py`](../quack/torch_ffi/__init__.py): Lazy `torch.utils.cpp_extension.load` compilation, `Kernel`/`arg`/`is_static`/`try_launch`, plan caching, and `quack_c` fake registrations (`Kernel`, `arg`, and `is_static` are re-exported from `quack.dsl` alongside `cute_op`).

Ops opt in declaratively at [`quack/dsl/torch_library_op.py`](../quack/dsl/torch_library_op.py) via `@cute_op(..., cpp=plan_fn)`, or directly via `try_launch(...)` for multi-dispatch subsystems such as GEMM [`compile_call`](../quack/gemm_runtime/torch_op.py).

---

## 3. Core Design Decisions (The "Why")

### 3.1 Dual Generic C++ Schemas (`run_tvm_ffi_flat` + `run_tvm_ffi`)

- **Why not per-kernel C++ `TORCH_LIBRARY` schemas?** QuACK compiles combinatorial `(dtype, epilogue, transform, optional-tensor)` variants dynamically via CuTe-DSL. Registering a C++ schema per kernel family duplicates every signature in C++ and breaks whenever an op changes arguments.
- **Why not only a single variadic `Tensor[]`/`float[]`/`int[]` schema?** Variadic list arguments take PyTorch's `callBoxed` path, which allocates `c10::List` containers per launch (~1.5–3 µs/op extra on B200) and falls back to Python on PyTorch 2.10–2.12.
- **Why both sharing one C++ launcher?** `run_tvm_ffi_flat(plan_id, nonce, i0..i3, o0..o3, f0, f1, s0, s1)` covers almost every QuACK kernel with zero list allocations and full `StableIValue` support on `torch>=2.10`, while `run_tvm_ffi(plan_id, nonce, ins, outs, f_scalars, i_scalars)` handles arbitrary overflow arities. Both delegate to the same `dispatch_plan_raw` core.

### 3.2 Declarative `@cute_op(..., cpp=plan_fn)` Instead of Call-Site Launchers or Auto-Discovery

- **Why attach to `@cute_op` instead of replacing calls inside public wrappers?**
  - **Zero eager cost:** `_EagerBypassOp.__call__` checks `not torch.compiler.is_compiling()` first, so `plan_fn` never executes in eager mode.
  - **Single source of truth for mutations:** `@cute_op` already declares `mutates_args`. Resolving mutated parameter positions once at decoration time—and asserting `[(p.name, p.kind, p.default)]` of `cpp` matches `fn`—eliminates error-prone positional `mutates=(4, 5, 6, 7)` index lists and default-value drift.
  - **Untouched public wrappers:** `rmsnorm_fwd`, `layernorm_fwd`, `softmax_fwd`, `softmax_bwd`, `topk_fwd`, and `topk_bwd` keep their exact original bodies.
- **Why not automatic dry-run discovery on synthetic dummy tensors?**
  - Finite dummy-shape probes cannot prove invariance across internal heuristic thresholds (e.g. `rmsnorm_config.py` branches on `0 < T_hint <= 1024`, so `M = 2` and `M = 1024` match while `M = 1025` selects a different config).
  - Several eager `@cute_op` fast paths speculatively call `cache.get()` and catch `ValueError` to copy, narrow `vecsize`, or disable TMA; a no-launch intercept proxy always succeeds and silently erases that control flow.
  - Ops with large reduction dimensions (`V = 128K` cross-entropy) would allocate gigabytes for large-`M` dummy probes, and ops passing runtime `.data_ptr()` integers (e.g. `split_k_reduce` tensor `alpha`/`beta`) would bake stale dummy addresses.

### 3.3 Single Divisibility Contract (`div`) Split Across Trace Time and Runtime

Every CuTe-DSL kernel declares its alignment contract via `make_fake_tensor(dtype, shape, div)` (last stride 1, outer strides divisible by `div` elements, base pointer aligned to `div * elem_size` bytes). Because trace time has `FakeTensor` strides but no `data_ptr()`, the bridge splits enforcement cleanly from that **one** `div` parameter (with `arg(t, div=1)` for per-tensor overrides like 1D `rstd`/`mean`):

1. **Trace time (`_tensor_div_ok`):** Enforces CUDA placement, concrete `stride(-1) == 1`, and concrete positive outer strides `% div == 0`. Non-conforming layouts—including non-contiguous transposes, odd row pitches, and stride-0 broadcast views (`x.expand(...)`)—fall back cleanly to the Python `@cute_op` (which narrows `vecsize` or handles broadcast natively).
2. **C++ runtime (`req_align = div * t.element_size()`):**
   - **Fast path (normal PyTorch CUDA allocations are 256B-aligned):** `(data_ptr() % req_align) == 0` succeeds in ~1 ns with zero copies.
   - **Misaligned read slice** (e.g. `buf[1:].view(M, N)` or `full[:, 1:N+1]` where strides are valid `% div == 0` but `data_ptr()` is shifted): C++ copies the input into a fresh 256B-aligned buffer preserving its exact strides (`clone(Contiguous)` for contiguous tensors; `empty_strided().copy_()` for non-overlapping column-major or padded row-major views) and runs the compiled full-width kernel. Unrecognized misaligned layouts fail loudly via `TORCH_CHECK`.
   - **Misaligned writable output:** C++ rejects via `TORCH_CHECK` (public wrappers allocate fresh outputs via `torch.empty`).
   - Computing `div * t.element_size()` per tensor automatically gives mixed-width operands their exact byte alignment (e.g. `topk` with fp16 `x` and `div = 8` gives 16 B on `x`/`values` and 32 B on int32 `indices`).

### 3.4 Exact Input/Output Alias Deduplication & Autograd Safety

- **Functionalization soundness:** PyTorch's functionalization pass treats `ins` as read-only and `outs` as mutated. Passing the same tensor in both lists causes functionalization to clone the output without updating its read alias, silently miscompiling in-place reads. `try_launch` deduplicates exact aliases (matched via Dynamo-safe `is`) into a single mutable `outs` slot referenced at every corresponding recipe position, and raises `ValueError` if any declared non-`None` output is missing from `Kernel.args`. Non-identical overlapping views between `ins` and `outs` are not supported.
- **Version counter bumps:** Unlike Python `@torch.library.custom_op` (which auto-registers an `ADInplaceOrView` wrapper), a raw C++ `TORCH_LIBRARY` void kernel does not bump tensor version counters automatically. `dispatch_plan_raw` calls `unsafeGetTensorImpl()->bump_version()` on every mutated output after launch so autograd catches any in-place overwrite of a tensor saved for backward.

### 3.5 Empty-Output Skipping Without a Per-Op Flag

Rather than exposing a per-op `skip_if_empty_out` boolean (or checking only `outs[0]`, which would silently skip kernels with a non-empty secondary output such as `rms_final_reduce` at `N = 0` or `topk_bwd` at `k = 0`), C++ skips launching **iff at least one defined output exists and every defined output has `numel() == 0`**. This check runs *after* `lookup_plan(plan_id, nonce)` so stale nonces are always caught.

### 3.6 Static & Dynamic Tuple Marshaling and Type/Signbit-Exact Caching

- **Zero-alloc static tuples (`kStaticTuple`):** Constant `tuple`/`NamedTuple` kernel arguments (containing `None`, `bool`, `int`, `float`, or CuTe numeric scalars, e.g. `TileSchedulerOptions` and plain `EpilogueArguments`) are encoded into canonical `(tag, bits)` pairs at registration and materialized once as persistent `tvm::ffi::Array<tvm::ffi::Any>` objects inside `LaunchPlan::static_arrays`. Runtime launches pass an `AnyView` with zero heap allocation.
- **Zero-copy dynamic tuples (`kDynamicTuple`):** Tuples containing runtime tensors or dynamic scalars (e.g. GEMM `EpilogueArguments` with `bias`/`postact`/reduce sinks/`alpha`/`beta`, or `VarlenArguments` with `cu_seqlens_m`) store a flat child-node slice in `LaunchPlan::tuple_children` and assemble a stack-backed `tvm::ffi::Array<tvm::ffi::Any>` per call. Child tensors reuse the exact same alignment/device preparation path and wrap zero-copy via `tvm::ffi::Tensor::FromNDAllocStrided` with `AtTensorNDAlloc{at::Tensor keep}` (retaining an `at::Tensor` refcount without copying device memory).
- **No Python equality collisions:** Both `ArgSpec.tuple_const` (recipe) and `_typed_cache_key` (`_PLAN_CACHE` compile key) preserve exact type tags and IEEE-754 float bit patterns so `(True,)`, `(1,)`, `(1.0,)`, `(+0.0,)`, and `(-0.0,)` never alias the wrong kernel.
- **Static-key guard:** `try_launch` verifies `is_static` (via `symbolic_shapes.has_static_value`, covering `bool`, `int`, `float`, and nested tuples) on every element of `key`, `div`, and any static tuple arg before crossing `@torch._dynamo.assume_constant_result`.
- **GEMM `compile_call` integration (`_try_gemm_epi_cpp`):** On SM90+ when the `GemmConfig` is already trace-time resolved (explicit `config=`, `tuned=False`, active sinks, or `m_bins` + `tuned=True`—never injecting extra shape guards on unbucketed `tuned=True`), `compile_call` builds the `GemmEpiPlan` once on minimal aligned synthetic tensors outside `FakeTensorMode`, derives a declarative slot recipe from `plan.gemm_cls.EpilogueArguments` (`Scalar`, `TileLoad`/`TileStore`, `VecLoad`, `VecReduce`/`ScalarReduce`), and dispatches directly through `try_launch` (zero host `.mT` views via `b_kn`/`swap_at_trace`). Specialized modes (blockscaled `SFA`/`SFB`, `transform_a`, `split_k > 1`, stochastic rounding, pointer scalars, `SFD`/`GroupStats`/`Rotary`) decline cleanly to `quack::gemm_epi` / `quack::gemm_epi_f`.

### 3.7 Lifecycle, Cross-Process Safety, Multi-Device, and Ecosystem Gates

- **Pure-Python wheel (`load` + `package-data`):** `_torch_ffi.cpp` is packaged inside `quack/torch_ffi/` via `pyproject.toml` `[tool.setuptools.package-data]` and compiled lazily once into `~/.cache/torch_extensions` (content-hashed by source SHA-256). `QUACK_TORCH_FFI=auto` (default) warns and falls back if no C++ compiler is present; `=1` raises persistently on every call; `=0` disables the bridge cleanly.
- **Cross-process nonce guard:** Each process generates a random non-zero 64-bit `g_process_nonce` baked into the FX graph alongside `plan_id`. This partitions Inductor's FX disk cache across processes and causes any stale cross-process replay to fail loudly instead of invoking the wrong kernel.
- **Race-free & GIL-safe shutdown:** Plans live in an immortal heap vector published into a fixed-capacity lock-free atomic table (`kMaxPlans = 16384`, strictly monotonic IDs, never reused). An `atexit` handler zeroes `g_process_nonce` (`seq_cst`), releases the Python GIL while spinning until `g_active_calls == 0` (preventing deadlock if an in-flight call invokes a Python-backed TVM-FFI object), then reacquires the GIL before destroying plans (preventing `TVMFFIPyObjectDeleter` segfaults after `Py_FinalizeEx`).
- **Multi-device & stream isolation:** `invoke_tvm_ffi_checked` activates `c10::cuda::CUDAGuard(dev_id)`, binds `c10::cuda::getCurrentCUDAStream(dev_id)` via RAII `TVMFFIEnvSetStream` (always restoring the previous stream on error), and wraps `TVMFFIFunctionCall`'s return value in RAII `OwnedAnyGuard` (decref'ing any owned object). `_resolve_generic_plan` guards against mixed-architecture GPUs in one process (`_FIRST_DEVICE_CAP`) because `@jit_cache` keys only by function arguments.
- **`torch.export` & `--async-compile` compatibility:**
  - `can_launch()` opts out under `torch.compiler.is_exporting()` so exported `.pt2` graphs remain portable across processes (in-process AOTI users can invoke `quack_c::run_tvm_ffi*` directly).
  - Under `pytest --async-compile`:
    - **Trace-time C++ planning** (`_resolve_generic_plan` / `_build_gemm_cpp_plan_cached`) runs in Python under Dynamo, so cold `.o` misses raise `CompilePending(BaseException)` and defer normally through QuACK's pytest plugin (which resets Dynamo's frame cache and retries once the `.o` lands).
    - **Runtime fallback Python custom ops** (`@cute_op`'s `_op_fn` and `quack::gemm_epi`'s `_gemm_epi_impl`) run inside `quack.cache.async_compile.wait_pool()`, which still ships cold misses to the async pool (preserving `--async-compile-strict` and worker-failure handling) and waits at the `jit_cache` key level so C++ dispatch shims like `cpp_wrapper`'s `aoti_torch_call_dispatcher` never convert `CompilePending` into `RuntimeError`. (`pool_scope()` temporarily clears `wait_pool` so `Autotuner` keeps parallel candidate compile overlap.)

---

## 4. Opting a Kernel In

To enable C++ dispatch for an existing `@cute_op`:

1. Write a metadata-only `plan_fn` with the **exact same signature** `(name, kind, default)` as the `@cute_op` function:
   - Validate all kernel preconditions (ranks, exact supported dtypes—never `torch2cute_dtype_map.get(...) is not None`—and shape/size bounds).
   - Call `is_static(...)` on every dimension/scalar used in `math.gcd`, conditionals, or `key` before computing them.
   - Return `None` to decline (clean fallback to the Python `@cute_op`), or `Kernel(compile_fn, key, args, div=div)` using `arg(t, div=1)` for tensors with smaller divisibility (e.g. 1D stats).
2. Pass `cpp=plan_fn` to `@cute_op(...)`.

```python
from quack.dsl import Kernel, cute_op, is_static

def _softmax_fwd_cpp(x: torch.Tensor, out: torch.Tensor):
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if x.dim() != 2 or out.dim() != 2 or x.shape != out.shape:
        return None
    if x.dtype not in supported or out.dtype not in supported:
        return None
    N = x.size(1)
    if not is_static(N) or N <= 0:
        return None
    dt, odt = torch2cute_dtype_map[x.dtype], torch2cute_dtype_map[out.dtype]
    div = math.gcd(128 // max(dt.width, odt.width), N)
    return Kernel(Softmax.compile, (dt, odt, N), (x, out), div=div)

@cute_op("quack::_softmax_fwd", mutates_args={"out"}, cpp=_softmax_fwd_cpp)
def _softmax_fwd(x: torch.Tensor, out: torch.Tensor) -> None: ...
```

### Explicit Non-Goals / Scope Boundaries

- **Distributed / symmetric-memory sidecars (`symm_mem` NVLS):** `Tensor(a!)` is not a distributed effect or fence; PyTorch functionalization can clone local storage and break multicast address identity. Distributed sidecar ops require an explicit `EffectType.ORDERED` boundary outside this bridge.
- **Cross-process AOTInductor serialization:** Current `plan_id`/`nonce` plans are process-local. Cross-process `.pt2` deployment requires linking CuTe-DSL objects into content-addressed DSOs (`cutlass.cute.export`) with persistent recipe manifests.
- **Direct callers passing misaligned user-owned writable outputs:** Private `_`-prefixed `@cute_op`s are intended to be called through allocating wrappers (`rmsnorm_fwd`, `softmax_fwd`, `topk_fwd`); callers supplying misaligned writable output buffers directly under `torch.compile` will hit C++'s alignment check rather than narrowing `vecsize`.
