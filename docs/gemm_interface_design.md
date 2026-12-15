# QuACK GEMM interface design

Consider `y = (a @ b + bias).square()`. With separate kernels, the GPU writes the
matrix product to global memory, then reads it back to apply the remaining operations.
A **fused epilogue** works directly on the accumulator. It avoids that round trip and
can keep the intermediate in fp32 until the final store. This also means the result
can differ from squaring a product already rounded to bf16.

Fusion creates a design problem: every combination of math, operand layout and GPU
schedule needs efficient code, but maintaining a kernel for every combination is
impractical. QuACK makes three decisions at different times:

- **At authoring time**, an epilogue defines the math and the values it consumes.
  The same function can run on different tile shapes and GPU architectures.
- **At planning time**, the runtime chooses a schedule and specializes the kernel for
  the active inputs and outputs. A kernel that doesn't need a bias shouldn't reserve
  resources to load one or branch on its presence.
- **At launch time**, the caller supplies live tensors and scalar values. Reusing the
  plan avoids repeating the search and compilation when only the data changes.

Plain GEMM is the simplest instance of this design. [`gemm`](../quack/gemm_interface.py)
calls [`linear`](../quack/epilogue/library.py) and returns its `"D"` result. With no
optional inputs the epilogue just returns the accumulator. This lets plain and fused
calls share layout rules, tuning and replay without paying for unused epilogue work.

[Calling GEMM](#calling-gemm) · [Preparing a plan](#prepared-replay) ·
[Writing an epilogue](#writing-an-epilogue) · [Choosing a configuration](#choosing-a-configuration) ·
[Extending the runtime](#where-to-extend-the-implementation)

## Calling GEMM

For dense inputs, `a` is `(M, K)`, `b` is `(K, N)`, and the result is `(M, N)`.
Batched calls add a leading batch dimension `L` to both inputs, even for `L=1`.
For ragged M, B must likewise have one matrix per sequence. To share a matrix, pass
`b.unsqueeze(0).expand(L, -1, -1)` explicitly. Only A and B are positional on `gemm`,
decorated epilogues, `plan` and `run`. A residual and a destination often have identical
metadata. Requiring `c=` and `out=` prevents a positional mistake from silently reading
an uninitialized output as a residual.

```python
import torch

from quack.epilogue.library import linear
from quack.gemm_interface import gemm

a = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
b = torch.randn(384, 512, device="cuda", dtype=a.dtype).mT
c = torch.randn(256, 384, device=a.device, dtype=a.dtype)
bias = a.new_ones((384,))
d = torch.empty_like(c)

y = gemm(a, b)
gemm(a, b, c=c, out=d, alpha=0.5, beta=2.0, bias=bias)
# Same math and destination, with a named result:
results = linear(a, b, c=c, out={"D": d}, alpha=0.5, beta=2.0, bias=bias)
```

`gemm` computes `alpha * (a @ b) + beta * c + bias`. Both scales default to one.
The residual `c` is an input; `out` is a destination. A non-neutral `beta` requires `c`.
The bias runs along logical N, regardless of kernel orientation. For an additional bias
along M, use `linear(..., col_bias=...)`.

- **In place:** `gemm(a, b, c=d, out=d)` adds to the existing contents of `d`.
  With unit beta, round-to-nearest, compatible layouts and an fp16, bf16 or fp32 destination,
  `gemm` can use a reduce-add store instead of loading C. This rounds the product to
  the destination dtype before adding. If cancellation matters, use a separate
  destination to keep the residual addition in fp32. A custom epilogue might use C
  non-additively, so the runtime cannot infer this optimization from aliasing alone.
  Other overlapping views are unsupported.
- **Empty dimensions:** `gemm` checks the supplied output shape even when the result is empty.
  If K is zero but the result is nonempty, it computes the residual and bias terms.
  This host path does not support stochastic rounding and rejects it rather than silently
  rounding to nearest.
  Fused wrappers define their own zero-K semantics: an arbitrary epilogue need not map zero to zero.
- **Return type:** `gemm` returns a tensor or a `BlockScaledOperand` for quantized output.
  Decorated calls name their results so requesting an optional output doesn't change
  the meaning of any other result. Pass `store_d=False` to avoid writing D when only
  auxiliary results are needed.

`gemm_add` and `gemm_add_inplace` are convenience wrappers. Use `gemm_act`, `gemm_dact`,
`gemm_rms` or `gemm_norm_act` for their specific activation, gradient or normalization
contracts. These wrappers allocate their outputs but pass the original operands to the
decorated epilogue. That keeps value transforms and block scaling in one place. A wrapper
can still do work outside the kernel, such as finalizing a reduction.

### Prepared replay

**Prepared replay reduces CPU time per launch.** In a decode loop the GPU may finish
a small GEMM before Python has submitted the next one. A faster kernel won't close
that gap. Even with a warm cache and a preallocated output, an eager call must inspect
shapes, strides, dtypes, aliases and optional operands to find the right plan. Pinning
`config` removes the search for a tile, not this per-call lookup.

If the caller already knows those properties are fixed, it can keep the plan itself.
Prepare outside the loop, then call `run` with the current buffers inside it:

```python
from quack.gemm_config import GemmConfig

cfg = GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1,
                 pingpong=False, is_dynamic_persistent=False)
plan = linear.plan(a, b, c=c, bias=bias, out={"D": d}, config=cfg)

# Inside the loop, a and d can point to different storage on each iteration.
plan.run(a, b, c=c, bias=bias, out={"D": d})
```

Prepare plans outside `torch.compile`. Inside a compiled function, call the mod directly:
that call records a GEMM in the graph, whereas planning must never write the output.
`plan` resolves and compiles without benchmarking or launching the GEMM. Omit `config`
to use a heuristic. Supply every active tile output; omitting D here disables its store.
`run` writes the supplied buffers. It does not allocate missing tile outputs, tune, or
return the eager result dictionary.

The plan holds the compiled function, the launch geometry and instructions for binding
the active arguments. `run` and a warm eager hit use the same launch code. The saving
comes from skipping the work **before** that launch, not from making the GPU do less
work. Keep static layout changes in the CuTe trace and metadata decisions in the
planner; adding even a zero-copy PyTorch view to replay costs CPU time on every call.

Use the ordinary eager call if layouts change frequently or the GPU already stays busy.
In those cases the lookup buys automatic validation and plan selection, and reducing
enqueue time may not improve end-to-end throughput.

**Replay is a caller contract, not a second validation pass.** Rebind the same shapes,
strides, dtypes, devices, alignments, active ports and alias relationships. Keep each
scalar in the same mode: compiled out, host immediate or device pointer. Changing a
non-neutral host scale from 2 to 3 is fine; changing it to a device tensor needs a new plan.

A prepared plan owns default reduction scratch and any required dynamic scheduler counter
for **one ordered stream**. Two streams sharing this state could overwrite each other's
partials or claim each other's tiles. For concurrent launches provide disjoint `scratch` and
`tile_count_semaphore` buffers as applicable. The latter is a zero-initialized int32
counter, distinct from [split-K scratch](#split-k).

Plan-owned atomic reductions start from their identity on every replay. If you supply
a sink buffer to `plan`, pass it again to `run`: the plan doesn't retain your tensor.
Caller-owned atomic buffers accumulate into their existing contents, so initialize
them yourself when starting a new reduction.

### Compatibility

For two releases, `from quack.gemm import gemm` also accepts the explicit-tile signature
and emits `FutureWarning` for that form. For a kernel-order weight `b_nk`, replace
`gemm(a, b_nk, d, c, None, 128, 128, 1, 1)` with
`gemm(a, b_nk.mT, c=c, out=d, config=cfg)` using the static config above.
If `b_kn=True`, keep B unchanged. For `swap_ab=True` pass logical A and B, not swapped
kernel slots. The warning adapter covers the call, not raw replay of internal
`GemmEpiPlan` objects. Use `linear.plan` when the caller needs a reusable plan.

## From a call to a kernel

The order matters. A caller can allocate D before choosing a tile, but a reduction
needs one partial per tile. Conversely, whether the call requests that reduction can
rule out a tile. The planner therefore separates **which outputs exist** from **how
much temporary storage they need**.

1. **Determine the logical result.** [Geometry](../quack/gemm_runtime/geometry.py)
   derives the shape from the inputs, offsets and gather indices. It also computes
   each store's physical extent. Eager allocation, validation, fake tensors and tuning
   must agree on those extents.
2. **Bind the epilogue.** The [frontend](../quack/epilogue/frontend.py) identifies active
   inputs, outputs and reductions. These constrain which configurations are legal.
3. **Choose a configuration.** The [selector and tuner](../quack/gemm_runtime/autotune.py)
   use the same legality checks. Only now are the shapes of per-tile reduction buffers known.
4. **Build and launch.** The frontend specializes a kernel class for the active ports.
   [`build_gemm_epi_plan`](../quack/gemm_runtime/host.py) resolves the compiled kernel and
   records how to bind it. `run_gemm_epi_plan` supplies live pointers, scalars and scheduler
   state to the [TVM-FFI launcher](../quack/gemm_tvm_ffi_utils.py).

A warm eager call reuses the winning plan and allocation recipes. Prepared replay goes
directly to argument binding. [Compiled graphs](#torchcompile) also use the planner, but
must expose output allocation and mutation to PyTorch.

### Logical versus physical dimensions

| Call | Logical D | What determines its shape |
|---|---|---|
| Dense | `(..., M, N)` | A's leading dimensions and B's last dimension |
| Ragged M, `cu_seqlens_m` | `(total_m, N)` | `A_idx.shape[0]` if gathering, otherwise `A.shape[0]` |
| Ragged K, `cu_seqlens_k` | `(L, M, N)` | `L = len(cu_seqlens_k) - 1`; gathering K does not change M |

For example, gathering 192 rows from a 256-row source produces 192 rows, even if the
caller supplies a 256-row destination. The destination must be rejected, not used to infer M.
Using only metadata also lets PyTorch infer the result with fake tensors. Reading an
offset from the GPU to determine a shape would require a host synchronization and
wouldn't work during fake execution.

The kernel uses batch-last coordinates and contracts `mA(M, K, L)` with `mB(N, K, L)`.
Every architecture uses [`GemmBase.rotate_batch_last`](../quack/gemm_base.py) at
trace time. It moves the batch dimension to the end, appends a size-one batch for
unbatched dense inputs and relabels B from `(K, N)` to `(N, K)`. Ragged rank-two
operands stay flat. Symmetric GEMM derives the mirrored store from D in the same step.
This avoids per-launch PyTorch views: even a zero-copy view costs a dispatcher call
and a new tensor object. SM80 follows this layout contract but its compute kernel
is not implemented.

The planner may also choose `swap_ab`, using `(AB)ᵀ = BᵀAᵀ` to fit a different tile
shape. A bias indexed by the caller's N now varies along kernel M. Swapping only the
matrix pointers would add the bias along the wrong axis, a mistake shape checks can't
catch on square matrices. The planner swaps row and column loads, scale factors and
layout annotations together. Output validation stays in caller coordinates; scratch
follows kernel tiles.

Storage can differ from either matrix shape. A gated activation produces one value per
pair of N columns. FP4 packs two values per byte. A gated FP4 auxiliary output therefore
stores `N / 4` bytes per row, but its scale factors must cover `N / 2` logical values.
[`BlockScaleFactorStore`](../quack/epilogue/quantize_out.py) checks coverage against the
store it serves, not the original accumulator width.

### Operand containers

A tensor's dtype and strides cannot tell the runtime how to interpret a packed weight,
which axis a scale covers, or which transform to apply. For example, two FP6 formats
can both use `uint8` storage but assign different meanings to the same bits. Bundling
the format and scales with the data also keeps them together when a weight is transposed.

- [`BlockScaledOperand`](../quack/blockscaled/operand.py) holds quantized values, blocked
  scales, a format, a quantization axis and an optional per-tensor scale. Both inputs must
  be blockscaled together, with scales along K: `-1` for A and `-2` for B. For an `(N, K)`
  quantized weight, pass `weight.mT`. The format pair selects the MMA kind. With no
  `out` or `out_dtype`, `gemm` and `linear` return C's dtype if supplied, else bf16. NVFP4
  per-tensor scales fold into `alpha`, not the residual or bias. In activation backward,
  that product is the upstream gradient. Dequantize it before computing the derivative
  or the scale gradient; the saved activation itself must not acquire those scales.
- [`TransformedOperand`](../quack/operand_transform/host.py) binds A to a value transform
  and its runtime operands, for example a dropout seed. The transform consumes register
  fragments before MMA. Its operand views can depend on the chosen tile.
- [`PackedWeight`](../quack/operand_transform/host.py) supplies B as a repacked blob, an
  optional scale strip, a decode format and an optional logical `n_out`. The weight occupies
  **kernel A** because that is the register-sourced slot where decoding runs. The caller
  still passes `(activations, weight)`. The format owns this mapping; don't also set `swap_ab`.
  The residual stays in caller coordinates: `gemm(a, weight, c=c, beta=0.5)` reads
  C in the same orientation as D. The trace transposes both, not the caller.

Use `weight.k`, `weight.logical_n` and `weight.padded_n` rather than inferring matrix
dimensions from the blob. Without `n_out`, logical N defaults to padded N. When they
differ, eager and compiled calls can pad logical inputs (including C and bias) and slice
newly allocated outputs back to `logical_n`. Caller-owned outputs, including `c=out`
for in-place addition, must span `padded_n`. For prepared replay, supply
padded C, row and tile inputs at plan time and on every run:
replay binds pointers, it does not recreate a padded temporary. The activation, blob,
scale strip, C and D must remain 16-byte aligned, even when rebinding a sliced tensor.

Group scales that vary along K must be applied inside the mainloop. Per-token and
per-channel scales are constant over the sum and can instead multiply the accumulator.
This is why [W4A8](../quack/gemm_w4.py) uses the `scaled_mm` epilogue while W4A16 uses `linear`.

For quantized output, pass a format or its name as `out_dtype` to `gemm`. Quantization
runs **after** the residual and bias additions, so the scale factors cover the final
values. Scale vectors run along N by default, or along M with `out_quant_dim=-2`.
The latter stores fp8 values in the original orientation; `out_transposed=True` instead
computes a row-quantized transpose, which also allows FP4. To preserve the math, the
planner transposes C and treats the N bias as a column vector of the transposed result.
Scale buffers use contiguous `(32, 4, 4)` atoms. Ragged M needs padding between sequences;
column scales need complete 128-row stripes.

## Writing an epilogue

The function specifies **the order of operations**. The ports specify **how values move**.
For example, adding a bias before squaring and adding it afterward require the same
loads and stores. An author can change that order with an ordinary Python expression
without specifying a load schedule or building a separate expression tree.

To store both the biased result and its square:

```python
from quack.epilogue import RowVec, gemm_epilogue

@gemm_epilogue(outputs=("square",))
def biased_square(acc, bias=RowVec()):
    x = acc + bias if bias is not None else acc
    return {"D": x, "square": x * x}

r = biased_square(a, b, bias=bias)
```

The decorator produces an `EpiMod`. The [visitor](../quack/epilogue/visit.py) calls
the function **at trace time**, not from Python once per GPU element. Both outputs use the
accumulator value before conversion to their storage dtypes. In particular, `r["square"]`
is not computed by reloading the rounded `r["D"]`.

### Ports and specialization

An [`EpiOp`](../quack/epilogue/ops.py) describes how a value enters or leaves the function.
For example, `RowVec()` supplies a value indexed by N, `ColVec()` by M, and `Tile()` by
both. Use explicit markers when a shape is ambiguous, especially when M equals N.
The name `c` is reserved for the GEMM residual.

A marker in a parameter default declares an optional input. Unlike a type annotation,
the default is an object the decorator can inspect even with deferred annotations.
One function can describe calls with and without bias; the author doesn't need a
separate function for every subset of optional inputs.

The cost is specialization: different active ports can require different compiled
kernels. `EpiMod._mint` builds a class for the requested combination from the architecture
implementation and [`ComposableEpiMixin`](../quack/epilogue/mixin.py). An absent bias
becomes `None` at trace time, so neither the load nor the add appears in the kernel.
Optional stores and reductions are activated by buffers or by `want_outputs` and
`want_sinks`.

For `alpha=Scalar(neutral=1.0)`, passing the Python value `1.0` eliminates the
multiply. A GPU tensor containing `1.0` still needs a load and multiply: reading it
to decide which kernel to launch would synchronize the host, and the same pointer
could hold a different value on the next replay.

Choose the loop mode to match the **mathematics**, not the instruction width:

- `element` computes independent values. The SM100 visitor can process two independent
  fp32 lanes as [`F2`](../quack/epilogue/math.py), so one packed instruction can do two
  operations without reducing precision. Packing isn't always best: for a 16-bit
  residual, `F16Lanes` preserves the original lanes so `acc + c` can lower to `FHADD`,
  folding the conversion into the add. Scaling C by an fp32 beta needs promoted arithmetic.
- `acc_pair` couples adjacent N columns, as in SwiGLU or RoPE. Use `unpack` and `pack`.
  Auxiliary stores default to one value per pair; `TileStore(..., paired=True)` keeps both.
- `packed_cd_b16x2` packs two 16-bit C/D values into each 32-bit slot, as in gated
  activation backward. The contiguous axis of C and D carries the doubled extent.

### Reductions and prepasses

A thread block (CTA) usually sees only part of a row. It cannot compute the row's
final sum by itself, but writing every element just to read it back for a reduction
would give up much of the benefit of fusion. A **sink** lets the function return a
contribution and the op combine it into a per-CTA partial.

The op folds the fragment once to avoid counting aliased broadcast lanes twice.
Padding needs care: a zero contribution leaves a sum unchanged but would win a maximum
over an all-negative row. Signed maxima and log-sum-exp need bounds checks or a
proven tile-divisibility constraint.

The op can finalize internally allocated partials with `host_finalize` or, for ragged
M, `host_finalize_varlen`. Supplying a sink buffer instead requests raw partials in
that buffer, so a downstream operation can combine finalization with its own math.
If the epilogue itself needs a local statistic *before* producing its outputs, use
`prepass`. This trades a second read of the accumulator (SM90 registers or SM100 tensor
memory) for avoiding a global intermediate. It doesn't synchronize independent CTAs.

**Example: `gemm_rms(a, b, norm_weight=w)`.** The epilogue stores `x * w` where
`x = a @ b`, and accumulates squares of **x**, not the weighted output. Each row has
`ceil(N / tile_n)` partial sums. The wrapper returns the weighted output and
`rsqrt(sum(partials) / N + eps)`. Eager execution uses
[`rms_final_reduce`](../quack/rms_final_reduce.py); compiled execution exposes the sum
and reciprocal square root to Inductor for fusion with consumers.

## Choosing a configuration

[`GemmConfig`](../quack/gemm_config.py) is an immutable description of tile sizes,
cluster dimensions, scheduling, operand orientation and split factor. A larger tile
can reuse more input data, but it also needs more accumulator storage and leaves
fewer independent tiles to schedule. Which effect dominates depends on the shape
and the GPU. Repeated shapes can amortize a search; one-off calls often cannot.

| Request | Selection |
|---|---|
| `config=cfg` | Validate the requested config; do not benchmark. |
| `tuned=False` or `plan` without a config | Choose a legal heuristic candidate. |
| `tuned=True` (default) without a config | Reuse a cached decision or benchmark legal candidates. |

[`config_valid`](../quack/gemm_runtime/autotune.py) combines hardware constraints with
those of the active ports, transforms and layouts. Explicit, heuristic and tuned calls
share this check so that a winning configuration can also be pinned and replayed.
For example, nonpersistent grids require `pingpong=False` and are unavailable on
SM100/110. A two-CTA MMA on SM100/110 splits the M tile across two blocks. With
`M=512` and `tile_m=256`, a reduction over M needs four partials per column, not
two: each block covers 128 rows. Use `cta_tile_shape_m` for partials, bounds checks
and scratch offsets.

The heuristic can consult nvMatmulHeuristics for plain dense GEMM. For small M on
SM100/110, exchanging A and B can cover more of the machine. A candidate still has to
pass the same checks: a gather on A, a reduction sink or a quantized output can rule
out the swap. Packed formats supply their own tile preferences through
[`TransformModBase.default_config`](../quack/operand_transform/mod.py).

The [autotuner](autotune_design.md) measures on private inputs that preserve views and
aliasing. Otherwise tuning `c=d, out=d` would accumulate once per trial. It rotates
buffer sets to limit L2 reuse, falls back to one private set under memory pressure,
and uses a heuristic if even that set cannot be allocated. For reductions, it can
allocate enough scratch for the candidate set and slice it to each trial's tile shape.

### Split-K

When there are too few output tiles to occupy the GPU, several CTAs can work on
different parts of K. An explicit integer overrides the config's factor; `split_k=1`
forbids splitting. `split_k=None` honors a pinned config, including on ragged inputs.
Only when neither is specified may the selector choose a split. The set of splits
worth benchmarking can be smaller than the set a caller can request.
The epilogue runs **once on the completed fp32 sum**, so a residual or bias is not
added once per split.

| `SplitKMode` | Who completes the sum | Trade-off |
|---|---|---|
| `SERIAL` | Final split, in split order | Deterministic; splits may wait for one another. |
| `PARALLEL` | Last arrival, in arrival order | Avoids ordered waits; results can vary between runs. |
| `SEPARATE` | A [reduction kernel](../quack/split_k_reduce.py) | Deterministic; needs a workspace slice per split and another launch. |

In-kernel splits require D and exclude gather, AllGather and stochastic rounding.
`gemm_act`, `gemm_norm_act`, `gemm_dact` and `gemm_rms` accept `SERIAL` and `PARALLEL`
with an explicit split factor. For the forward activation wrappers, D is the saved
preactivation: request `store_preact=True` or supply `preact_out` when splitting.
`SEPARATE` is specific to the linear epilogue and excludes transforms, blockscaled
inputs and ragged M. Its reducer must implement the epilogue itself, so it shares
[`linear_value`](../quack/gemm_default_epi.py) with the generated linear visitor. It
cannot run an arbitrary decorated function. Quantized D does not support splitting.

```python
split_plan = linear.plan(a, b, out={"D": d}, config=cfg, split_k=2)
buffers = split_plan.alloc_split_k_buffers(d)
split_plan.run(a, b, out={"D": d}, split_k_buffers=buffers)
```

For `SERIAL` and `PARALLEL`, omit `split_k_buffers` to allocate per launch.
When reusing buffers, `SERIAL` resets the semaphore; `PARALLEL` also requires
`buffers[1].zero_()` before reuse. Pass `cu_seqlens_m` to allocation as well as replay
for ragged M. Use the plan's allocator: the kernel interprets extra workspace rows as
a request for separate partial slices, not just unused capacity.

## Plan reuse and compilation

A single tuning search may compile many kernels, but a repeated call needs only the
winner. A cache keyed by tile would still require the caller to choose a tile on
every invocation. A cache keyed only by the public call couldn't distinguish the
candidates being benchmarked. The runtime keeps these decisions separate:

| Lookup | Reused result |
|---|---|
| `EpiMod._call_cache` | Winning plan, allocation recipes and sink shapes for an eager call. |
| `EpiMod._plan_cache` | `GemmEpiPlan` for one specific configuration and operand layout. |
| [`_compile_gemm_epi`](../quack/gemm_runtime/host.py) | Compiled kernel for a specialization, often shared across problem sizes. |

A cache hit skips checks, so include every decision that depends on metadata in the key.
Examples include active ports, scalar modes, C/D aliasing, strides, gather length and
config **values**. Cache allocation recipes rather than sample tensors or views:
a view would still point at the previous call's storage. Check pointer-dependent
conditions such as packed-weight alignment when rebinding. Prepared calls and unpinned
tuned calls with explicit `m_bins` bypass the eager result cache.

### Program identity

An epilogue or transform is a [`GemmMod`](../quack/gemm_runtime/identity.py). Its
`semantic_digest` identifies the program, not a launch. Two closures with identical
source but different captured constants can generate different kernels. The digest
accounts for function definitions, defaults, captures and op configuration. Treat these
as immutable after construction; pass changing values as runtime operands.

The [JIT cache](compilation_design.md) needs a stable identity. An async compiler worker
also needs executable code, so it receives the mod by value without process-local caches
and builds its own kernel class. A compiled PyTorch graph instead carries a digest and,
when available, a module locator. Define reusable mods at module scope so a fresh process
can import them. Keep host wrappers above the runtime and kernel modules in the import
graph so that workers can load a specialization without importing its callers.

### `torch.compile`

A user can define an arbitrary number of epilogues. Registering a PyTorch operator
for each one would tie a saved graph to the set of Python functions registered in
the tracing process. Instead the [compiler bridge](../quack/gemm_runtime/torch_op.py)
uses a small set of operators with a common representation: a program digest, tensor
slots, runtime scalars and static metadata.

**Mutation must be visible to PyTorch.** When all results are new,
`quack::gemm_epi_f` returns fresh tensors so Inductor can manage their lifetimes.
When the caller supplies writable buffers, `quack::gemm_epi` declares those writes,
including raw partials and scale-factor stores. Otherwise the compiler could move a
read ahead of the GEMM that produces its value. Eligible elementwise calls use
`quack::gemm_epi_n` for [native dispatch](dispatch_design.md), avoiding Python on
the warm launch path.

**The graph needs output shapes, not necessarily a tile choice.** For a dense product,
D is `(M, N)` regardless of the tile, so dispatch can wait for runtime layouts. For
`gemm_rms`, the graph must allocate `ceil(N / tile_n)` partials per row. The bridge
therefore resolves an unpinned config during tracing when sinks are active.

For dynamic M, `m_bins` lets similar sizes reuse a tuning decision instead of searching
for every sequence length. On the non-native path explicit bins can pin a tuned decision
during tracing. Buckets share a **choice of tile**, not output extents. The tuner can
change a synthetic tensor's logical size, but must preserve its contiguous axis and
align the physical pitch. It must also preserve the meaning of each operand. A rotary
table spans a head, not a row of D; a square bucket can turn a row vector into an
ambiguous input. When synthetic inputs cannot represent the call faithfully, the
planner chooses a legal tile using the real operand metadata. Caller-provided reduction
storage is sliced to that tile's actual partial count, just as in an ordinary trial.

The GEMM custom ops do not define backward formulas. Training layers such as
[`quack.linear`](../quack/linear.py) compose forward and backward GEMMs explicitly.

## Where to extend the implementation

| Requirement | Start here |
|---|---|
| New math over existing inputs or outputs | Define a decorated function; see [library examples](../quack/epilogue/library.py). |
| New load, store or reduction | Implement an [`EpiOp`](../quack/epilogue/ops.py) with device resource hooks, host argument handling and a cache key. |
| Change A before MMA | Use [`@a_transform`](../quack/operand_transform/frontend.py) for values or a [decode format](../quack/operand_transform/formats/) for packed storage. |
| New layout or tile constraint | Define logical and physical shapes in [geometry](../quack/gemm_runtime/geometry.py) or the owning store. Put joint config constraints in [autotune](../quack/gemm_runtime/autotune.py). |
| Different tile traversal or synchronization | Use a kernel mixin or scheduler. [Symmetric GEMM](../quack/gemm_symmetric.py) visits a triangle and mirrors off-diagonal tiles. |

[AllGather GEMM](../quack/distributed/all_gather_gemm.py) illustrates the boundary:
arrival flags gate a tile's first load, not its arithmetic. Supply live `ag_args` and
an explicit config in eager execution or prepared replay. Each arrival chunk must
contain whole scheduler clusters: a cluster that straddled two chunks could start
after only one arrived. Tuning must not replay a live collective because the other
ranks aren't participating in the tuner's trial sequence.

For a new feature, test numerical results against an fp32 reference on the cold path,
a warm call with different data, and prepared replay. Exercise compiled execution when
supported. If a new choice changes generated code, compare instruction mix, registers
and device time separately from Python enqueue cost.

## Performance evidence

These measurements illustrate specific trade-offs, not universal speedups.

### Host time per launch

Both rows below use preallocated outputs. The CPU was pinned and the GPU stream had
a backlog so the measurement captured host enqueue time rather than waiting for GPU
completion. These are measurements at `c095714`, not current performance guarantees.

| Call | H100 | B300 | RTX 5090 |
|---|---:|---:|---:|
| Warm `EpiMod.__call__(out=...)` | 9.56 µs | 10.65 µs | 15.26 µs |
| Prepared `EpiPlan.run(...)` | 4.75 µs | 6.19 µs | 7.17 µs |

The difference is roughly 4–8 µs per submission, **even though the eager lookup hits**.
That is the reason to expose a plan rather than relying exclusively on an internal cache.

### Kernel and wrapper comparisons

- **Packed arithmetic.** With bf16 inputs on B200, a static 128×256 tile and a 1×1
  cluster, `acc + c` emitted 256 `FHADD` instructions in both the generated and
  handwritten implementations. For `1.25 * acc + 0.5 * c + bias` the generated
  visitor used 150 registers per thread versus 138, with 2,336 versus 2,344 SASS
  instructions. The outputs matched bitwise. Across four tile shapes at
  `(M, N) = (2048, 3072)` and `K = 512, 4096`, interleaved median device-time ratios
  were 0.998–1.010. Register count alone did not predict a slowdown.
- **Prepared replay.** For H100 W4A16 with prepacked `qtip2s` weights, preallocated
  output, `M = 1` and `N = K = 1024`, a pinned CPU measured about 9 µs per prepared
  launch versus 17.8 µs through the warm wrapper. A specialized wrapper measured
  14.1 µs. When Python enqueue time dominates and metadata is stable, prefer replay.

The codegen comparison used `5b17e32c`, `(M, N, K) = (384, 640, 512)` and fp32 bias.
The W4 comparison uses the specialized wrapper from that commit as its baseline.
The host timings measure submission, not GPU execution.
