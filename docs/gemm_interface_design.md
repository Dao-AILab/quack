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
uses the same decorated epilogue, [`linear`](../quack/epilogue/library.py), that you
can call directly. Without optional inputs it just returns the accumulator. Plain and
fused calls share layout rules, tuning and replay without paying for unused epilogue work.

[Calling GEMM](#calling-gemm) · [From a call to a kernel](#from-a-call-to-a-kernel) ·
[Writing an epilogue](#writing-an-epilogue) ·
[Choosing a configuration](#choosing-a-configuration) ·
[Plan reuse and compilation](#plan-reuse-and-compilation) ·
[Extending the runtime](#where-to-extend-the-implementation) ·
[Performance evidence](#performance-evidence) · [Future work](#future-work)

## Calling GEMM

For dense inputs, A is `(M, K)`, B is `(K, N)`, and the output D is `(M, N)`.
An optional residual C has the same shape as D. Only A and B are positional on
`gemm`, decorated epilogues and their `plan` and `run` methods. Requiring `c=` and
`out=` prevents a positional mistake from silently reading an uninitialized output
as a residual.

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
  A nonempty result with K=0 is an ordinary call: the kernel skips the MMA and runs the epilogue
  on a zero product. It has the same options and restrictions as K>0, and not every epilogue maps
  zero to zero. The exception is `PackedWeight`, whose layout has a compile-time K: it needs K>0.
  K=0 (or `total_k=0`) compiles separately (`_k_zero`): that build clears the accumulator and
  accepts any strides for A and B, because PyTorch gives an (M, 0) tensor strides of (1, 1). Their
  TMA descriptors are never used.
- **Return type:** `gemm` returns a tensor or a `BlockScaledOperand` for quantized output.
  Decorated calls name their results so requesting an optional output doesn't change
  the meaning of any other result. Pass `store_d=False` to avoid writing D when only
  auxiliary results are needed.

### Which entry point?

A decorated epilogue such as `linear` is a callable `EpiMod`, called `mod` below.
Pass `config=cfg` to pin a tile; you don't need a lower-level launcher.

| Goal | Entry point | Contract |
|---|---|---|
| Linear result | `gemm(a, b, ...)` | Handles empty shapes, quantized output and in-place addition. `gemm_add` and `gemm_add_inplace` are convenience wrappers. |
| Fused activation, gradient or normalization | `gemm_act`, `gemm_dact`, `gemm_rms`, `gemm_norm_act` | The wrapper selects a built-in epilogue and handles any final reduction. |
| Custom math, multiple stores or reductions | `mod(a, b, ...)` | The [epilogue function](#writing-an-epilogue) declares the inputs and named results. |
| Repeated launches with fixed metadata | `mod.plan(...)` then `plan.run(...)` | [Prepare once](#prepared-replay) and supply the output buffers on each launch. Use `linear.plan` for plain GEMM. |
| Symmetric product | `gemm_symmetric(a, b, ...)` | You guarantee symmetry. The scheduler computes one triangle and mirrors off-diagonal tiles. It supports ragged K but not ragged M, `swap_ab` or split-K. Tuning tries a short list, [`symmetric_configs`](../quack/gemm_config.py). |
| A hand-written kernel class | `epilogue_from_class(GemmCls)` | [Static plans](#static-plans) reuse the launcher without operand inference, tuning or graph registration. |

### Prepared replay

In a decode loop the GPU may finish a small GEMM before Python has submitted the next
one. A faster kernel won't close that gap. Prepared replay reduces the
[CPU time per launch](#host-time-per-launch). Even with a warm cache and preallocated
output, an eager call must inspect shapes, strides, dtypes, aliases and optional
operands to find the right plan. Pinning `config` removes the search for a tile,
not this per-call lookup.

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
the active arguments. `run` and a warm eager hit use the same launch code. If layouts
change frequently or the GPU already stays busy, prefer the ordinary eager call:
it validates the inputs and selects a plan without requiring you to track metadata.

**Replay is a caller contract, not a second validation pass.** Rebind the same shapes,
strides, dtypes, devices, alignments, active ports and alias relationships. Keep each
scalar in the same mode: compiled out, host immediate or device pointer. Changing a
non-neutral host scale from 2 to 3 is fine; changing it to a device tensor needs a new plan.
So does changing a compile-time operand, such as an int group width (`qk=128`): `run` ignores
the new value.

A prepared plan owns default reduction scratch and any required dynamic scheduler counter
for **one ordered stream**. Two streams sharing this state could overwrite each other's
partials or claim each other's tiles. For concurrent launches provide disjoint `scratch` and
`tile_count_semaphore` buffers as applicable. The latter is a zero-initialized int32
counter, distinct from [split-K scratch](#split-k).

Plan-owned atomic reductions start from their identity on every replay. If you supply
a [reduction sink](#reductions-and-prepasses) buffer to `plan`, pass it again to `run`:
the plan doesn't retain your tensor. Caller-owned atomic buffers accumulate into
their existing contents, so initialize them yourself when starting a new reduction.

### Compatibility

For two releases, `from quack.gemm import gemm` also accepts the explicit-tile signature
and emits `FutureWarning` for that form. For a kernel-order weight `b_nk`, replace
`gemm(a, b_nk, d, c, None, 128, 128, 1, 1)` with
`gemm(a, b_nk.mT, c=c, out=d, config=cfg)` using the static config above.
If `b_kn=True`, keep B unchanged. For `swap_ab=True` pass logical A and B, not swapped
kernel slots. The warning adapter covers the call, not raw replay of internal
`GemmEpiPlan` objects. Use `linear.plan` when the caller needs a reusable plan.

## From a call to a kernel

The planner can allocate D before choosing a tile. A reduction may need one partial
per tile, yet requesting that reduction can itself rule out certain tiles. The
planner therefore separates **which outputs exist** from **how much temporary
storage they need**.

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

Batched calls add a leading dimension L to both inputs, even for `L=1`. For ragged
M, B must likewise have one matrix per sequence. To share a matrix, pass
`b.unsqueeze(0).expand(L, -1, -1)` explicitly. Ragged K instead partitions the
contraction into L products, each with its own output matrix.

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

For ragged M, A must be K-major and C, D and supplemental epilogue matrices
must be N-major. Pass `c.contiguous()` for a transposed residual. Epilogue
matrices use ragged TMA descriptors so loads past the sequence end read zeros
and stores drop those rows; for `@gemm_epilogue` kernels, A uses a ragged TMA
descriptor on SM100+ and on SM90 when an active reduction folds across M (and
for hand-written epilogue classes unless `_epi_ops_complete = True`), and a
plain 2D descriptor on SM90 otherwise. Gathered A is indexed separately. For
ragged K, the bounds apply to A and B instead; C and D are batched normally.

### Layout changes and aliasing

The kernel's matrix multiply-accumulate (MMA) instructions consume tiles of A and B.
The kernel uses batch-last coordinates, `mA(M, K, L)` and `mB(N, K, L)`.
Every architecture uses [`GemmBase.rotate_batch_last`](../quack/gemm_kernel/base.py) at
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

`concat_layout` describes a different permutation. For example, a gated layer may
store all gate channels followed by all up channels, while the epilogue consumes
adjacent `(gate, up)` pairs. Mark each concatenated operand separately. If C and D
share storage but only one is concatenated, one thread block can overwrite a value
another hasn't read. The [launcher](../quack/gemm_runtime/host.py) checks for shared storage
on each launch and clones the input when needed. A trace-time relabeling alone
cannot fix that race.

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

### Packed weights and transforms

Pass a `PackedWeight` to `gemm` or a decorated epilogue, not to the fused wrappers.
Use `weight.k`, `weight.logical_n` and `weight.padded_n` rather than inferring matrix
dimensions from the blob. Without `n_out`, logical N defaults to padded N. When they
differ, eager and compiled calls can pad logical inputs (including C and bias) and slice
newly allocated outputs back to `logical_n`. Caller-owned outputs, including `c=out`
for in-place addition, must span `padded_n`. For prepared replay, supply
padded C, row and tile inputs at plan time and on every run. Replay binds pointers;
it does not recreate a padded temporary. The activation, blob, scale strip, C and D
must remain 16-byte aligned, even when rebinding a sliced tensor.

On SM90 register-sourced WGMMA and SM120 warp MMA, the mainloop requests a fragment
of A covering 16 positions along K. A [transform](../quack/operand_transform/transform.py)
replaces `copy_block`, the code that produces that fragment. The mainloop still
owns pipeline waits, MMA issue and commit order. Repacking W4 weights into the
register layout ahead of time lets each lane decode its own values without shuffles.

Group scales that vary along K must be applied inside the mainloop. Per-token and
per-channel scales are constant over the sum and can instead multiply the accumulator.
This is why [W4A8](../quack/gemm_w4.py) uses the `scaled_mm` epilogue while W4A16 uses `linear`.

Value transforms and packed weights both require dense calls with `swap_ab=False`
on SM90 or SM120. A value transform can keep M, N and K symbolic. A packed format
specializes on padded N, K and the layouts of the blob and scales so the trace can
build the TMA descriptors without reshaping tensors on each launch. See
[`TransformModBase.compile_dims`](../quack/operand_transform/mod.py). Packed weights
also require an elementwise epilogue without [reductions or a prepass](#reductions-and-prepasses).

### Quantized outputs

Pass a format or its name as `out_dtype` for row quantization, or use `QuantizedOut`
to specify the scale axis and an optional NVFP4 per-tensor scale. Each quantized
store returns a `BlockScaledOperand`. Quantization runs **after** residual and bias
additions, so the scale factors cover the final values.

```python
from quack.gemm_interface import QuantizedOut, gemm, gemm_act

rows = gemm(a, b, out_dtype="mxfp8")  # same as QuantizedOut("mxfp8")
cols = gemm(a, b, out_dtype=QuantizedOut("mxfp8", dim=-2))
pre, post = gemm_act(
    a, b, activation="silu",
    out_dtype=QuantizedOut("nvfp4", per_tensor_scale=0.5),
    postact_dtype=QuantizedOut("mxfp8", dim=-2),
)
```

`dim` names the axis **before** transposition: `-1` along N or `-2` along M.
`dim=-2` stores FP8 values in the original orientation. For `gemm` and `gemm_add`,
`QuantizedOut("nvfp4", dim=-2, transposed=True)` instead returns a row-quantized
`(N, M)` result, packing pairs along M. This also works for MXFP4 and MXFP8.
The wrapper computes `B.T @ A.T`, transposes C and treats the N bias as a column
vector of the transposed result. The returned operand has `quant_dim=-1`.
Scale buffers use contiguous `(32, 4, 4)` atoms. Ragged M needs padding between sequences;
column scales need complete 128-row stripes.

When reusing a `BlockScaledOperand` as an output buffer, match its format and scale
axis. The buffer owns its NVFP4 per-tensor scale: pass `out=buf, out_dtype="nvfp4"`
to reuse it. A separate scale in `QuantizedOut` is rejected rather than leaving
`buf` with stale metadata. The same rule applies to `preact_out` and `postact_out`.

`gemm_act` and `gemm_norm_act` accept independent `out_dtype` (saved preactivation)
and `postact_dtype` specifications. `gemm_rms` uses `out_dtype` for the main result;
its statistics are computed before quantization. These wrappers do not transpose.

For auxiliary outputs, distinguish the accumulator width, the number of logical
values and the number of stored bytes. A gated activation produces one value per
pair of N columns. FP4 packs two values per byte. A gated FP4 auxiliary output therefore
stores `N / 4` bytes per row, but its scale factors must cover `N / 2` logical values.
[`BlockScaleFactorStore`](../quack/epilogue/quantize_out.py) checks coverage against the
store it serves, not the original accumulator width.

## Writing an epilogue

Return to the opening example, `(a @ b + bias).square()`. The function specifies
**the order of operations**. Its ports specify **how values move**. Adding the bias
before squaring or afterward requires the same loads and stores, so changing the
order only takes a different Python expression. To store both the biased result
and its square:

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

`fn_port` tells the visitor how to connect an op to the function. Besides the usual
row, column, tile and scalar inputs, a `value` port supplies a prepared fragment,
an `apply` port supplies a callable, and a `sink` consumes a named result. Use
`apply` when the author should decide *where* to run an operation: `rope(acc) + bias`
and `rope(acc + bias)` use the same resources but compute different results.

### Loop modes and `elems_per_acc`

Choose the loop mode to match the **mathematics**, not the instruction width:

- `element` computes independent accumulator elements. The SM100 visitor can process two
  independent fp32 lanes as [`F2`](../quack/epilogue/math.py), so one packed instruction can do
  two operations without reducing precision. Packing isn't always best: for a 16-bit
  residual, `F16Lanes` preserves the original lanes so `acc + c` can lower to `FHADD`,
  folding the conversion into the add. Scaling C by an fp32 beta needs promoted arithmetic.
- `acc_pair` couples adjacent N columns, as in SwiGLU or RoPE. Use `unpack` and `pack`.

Per-op logical width relative to the GEMM accumulator is controlled independently via
`elems_per_acc` (`0.5`, `1`, or `2`, default `1`) on `TileLoad`, `DStore`, `TileStore`, and
`ScalarReduce`:

- `elems_per_acc=0.5` (in `mode="acc_pair"`): half-width `(M, N // 2)` aux `TileStore` or
  `ScalarReduce` taking one scalar per pair (e.g. SwiGLU `postact`).
- `elems_per_acc=1` (default): full GEMM width `(M, N)` in both `element` and `acc_pair`.
- `elems_per_acc=2` (in `mode="element"`): two adjacent values per accumulator element,
  recast to a double-width TMA slot (doubled contiguous axis on `TileLoad`, `DStore`, or
  `TileStore`, or a 2-lane `Pair` on `ScalarReduce`; currently `bf16`/`fp16`), as in gated
  activation backward.

### Reductions and prepasses

A thread block (CTA) usually sees only part of a row. It cannot compute the row's
final sum by itself, but writing every element just to read it back for a reduction
would give up much of the benefit of fusion. Instead, the function returns a
contribution for each element. A **sink** combines these into a per-CTA partial.

The op folds the fragment once to avoid counting aliased broadcast lanes twice.
Padding needs care: a zero contribution leaves a sum unchanged but would win a maximum
over an all-negative row. Signed maxima and log-sum-exp mask out-of-bounds lanes
with `-inf`. With `check_oob=False`, the planner must instead verify that the
reduced dimension has no partial tile.

When several sinks need cross-warp reductions, each stages its own partials in
shared memory in `end_loop_stage`. The [mixin](../quack/epilogue/mixin.py) issues
one barrier for all of them before calling `end_loop_finish` to merge the partials.
Keep the two phases separate when adding a sink: a barrier inside each sink would
make the synchronization cost grow with the number of statistics.

The op can finalize internally allocated partials with `host_finalize` or, for ragged
M, `host_finalize_varlen`. Supplying a sink buffer instead requests raw partials in
that buffer, so a downstream operation can combine finalization with its own math.

**Example: `gemm_rms(a, b, norm_weight=w)`.** The epilogue stores `x * w` where
`x = a @ b`, and accumulates squares of **x**, not the weighted output. Each row has
`ceil(N / tile_n)` partial sums. Here the sink leaves finalization to the wrapper,
which returns the weighted output and `rsqrt(sum(partials) / N + eps)`. Eager execution
uses [`rms_final_reduce`](../quack/rms_final_reduce.py). The [compiled version](#dynamic-shapes)
exposes the sum and reciprocal square root to Inductor for fusion with consumers.

**When to use a prepass.** Unlike `gemm_rms`, some epilogues need a local statistic
*before* producing their outputs. A `prepass` reads the accumulator twice (from SM90
registers or SM100 tensor memory) to avoid a global intermediate. If the statistic
depends on a transformed value, repeat that transform in both passes rather than
keeping a whole tile of transformed values live in registers. A prepass doesn't
synchronize independent CTAs.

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

### Diagnosing a rejected tile

[`config_valid`](../quack/gemm_runtime/autotune.py) combines the hardware rules in
[`gemm_config.py`](../quack/gemm_config.py) with constraints from active ports,
transforms and layouts. Explicit, heuristic and tuned calls share this check so
that a winning configuration can also be pinned and replayed.

- **Two-CTA MMA.** On SM100/110, an even `cluster_m` splits the M tile across two
  CTAs for dense `tile_m` of 128 or 256, but only for 256 with blockscaled inputs.
  For `M=512, tile_m=128, cluster_m=2`, each dense CTA covers 64 rows, so a reduction
  over M needs eight partials per column. With blockscaled inputs it needs four.
  Use `cta_tile_shape_m` for partials, bounds checks and scratch offsets. Getting
  this wrong changes the *values* of a ragged M tile prefix sum even though its
  length remains `num_sequences + 1`.
- **Scale factors.** SM100/110 blockscaled MMA accesses scale factors in units of
  64 columns, so `tile_n=96` is illegal even if every input is aligned. Generating
  output scales also requires 128 rows per CTA on these GPUs. In the example above,
  only the blockscaled case satisfies the row requirement.
- **Clusters.** SM120 requires a 1×1 cluster. Gathering A requires `cluster_n=1`
  and forbids swapping. A symmetric launch takes any square *cluster footprint*
  (`cta_tile_m * cluster_m == tile_n * cluster_n`). Others need SM90 or later,
  `tile_n` a multiple of 16, and a reduced footprint ratio M:N with N at most 16. With 64
  rows per CTA (SM100/110), `tile_n * cluster_n` must also be a multiple of 64, or `tile_n`
  a divisor of `cta_tile_m * cluster_m`.
- **Ports.** A paired visitor needs an even N tile. A port can impose a stronger
  requirement through `tile_n_valid`, for example one tile per reduction group.
  `swap_ab` requires `element` mode with no active sinks or prepass.
- **Scheduling.** Nonpersistent grids require `pingpong=False` and are unavailable
  on SM100/110.

### Choosing and measuring candidates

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
Neither a reduced-rotation measurement nor an out-of-memory fallback is written to
the persistent tuning cache.

The tuner looks up the winner **before** pruning candidates. The key must include
the device capability or a shared cache could return a tile illegal on this GPU.
The runtime passes epilogue and transform tensors as separate trial arguments: the
tuner keys on each top-level tensor's shape, dtype and stride classes (zero, one
or larger), not on tensors hidden in a dictionary.

### Split-K

When there are too few output tiles to occupy the GPU, several CTAs can work on
different parts of K. An explicit integer overrides the config's factor; `split_k=1`
forbids splitting. `split_k=None` (the default for `gemm` and decorated calls)
honors a pinned config, including on ragged inputs. Without a pinned config it
lets the selector choose a split.

For eligible linear calls, `expand_split_k_configs` tries factors of 2, 4, 8 and 16
when there are fewer output tiles than SMs. It keeps at least two K tiles per split
and caps the expanded grid at four CTAs per SM on average. These limits bound the
search, not an explicit request.

All three modes run the epilogue **once on the completed fp32 sum**, so a residual
or bias is not added once per split.

| `SplitKMode` | Who completes the sum | Trade-off |
|---|---|---|
| `SERIAL` | Final split, in split order | Deterministic; splits may wait for one another. |
| `PARALLEL` | Last arrival, in arrival order | Avoids ordered waits; results can vary between runs. |
| `SEPARATE` | A [reduction kernel](../quack/split_k_reduce.py) | Deterministic; needs a workspace slice per split and another launch. |

Splitting requires D and excludes gather, AllGather and stochastic rounding.
`gemm_act`, `gemm_norm_act`, `gemm_dact` and `gemm_rms` accept `SERIAL` and `PARALLEL`
but default to `split_k=1`. For the forward activation wrappers, D is the saved
preactivation: request `store_preact=True` or supply `preact_out` when splitting.
`SEPARATE` is specific to the linear epilogue and excludes transforms, blockscaled
inputs and ragged M. Its reducer must implement the epilogue itself, so it shares
[`linear_value`](../quack/gemm_default_epi.py) with the generated linear visitor. It
cannot run an arbitrary decorated function. Quantized outputs support `SERIAL` and
`PARALLEL`, which apply the quantizer only after the last partial is accumulated.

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

Variable sequence lengths can generate thousands of distinct keys. To limit memory,
[`BoundedPlanCache`](../quack/gemm_runtime/host.py) evicts the oldest entry on insertion
when full. FIFO rather than LRU keeps a warm hit to a `dict.get` without a lock or a
recency update.

### Program identity

A decorated epilogue or operand transform is a [`GemmMod`](../quack/gemm_runtime/identity.py). Its
`semantic_digest` identifies the program, not a launch. Two closures with identical
source but different captured constants can generate different kernels. The digest
accounts for function definitions, defaults, captures and op configuration. Treat these
as immutable after construction; pass changing values as runtime operands.

The same mod crosses three boundaries. Each needs different information:

| Consumer | What it receives |
|---|---|
| [JIT cache](compilation_design.md) | Mods compare by digest in memory. `__quack_cache_key__` supplies the digest for the disk key. The package source fingerprint separately covers changes to shared code. |
| Async compiler | `cloudpickle` sends the mod by value without process-local caches. The worker gets the specialization key and mints its own class, not a compiled handle from the parent. |
| Compiled PyTorch graph | The digest and, when available, a `(module, name)` locator. A fresh process imports the named mod and checks its digest if it isn't already registered. |

For code that must work in another process:

- Bind reusable mods to module globals. Put `@cute.jit` helpers in importable source
  files: shipping a nested function's bytecode alone doesn't give CuTe the source
  it needs to trace it. The plain Python epilogue body doesn't have that restriction.
- Use plain functions and immutable captures. An unknown capture raises `TypeError`
  rather than silently reusing the wrong kernel. A custom object can implement
  `__quack_semantic_key__()` to describe the state that changes generated code.
- Modules and classes are identified by name, not by walking all their attributes.
  Register downstream source directories in `quack.cache.EXTRA_SOURCE_DIRS` before
  the first disk lookup if edits there should invalidate cached kernels.

### `torch.compile`

A user can define an arbitrary number of epilogues. Registering a PyTorch operator
for each one would tie a saved graph to the set of Python functions registered in
the tracing process. Instead the [compiler bridge](../quack/gemm_runtime/torch_op.py)
uses a small set of operators with a common representation: a program digest, tensor
slots, runtime scalars and static metadata.

**Mutation must be visible to PyTorch.** Otherwise the compiler could move a read
ahead of the GEMM that produces its value. To interpret an FX graph, look at the op:

- `quack::gemm_epi_n` uses [native dispatch](dispatch_design.md) for eligible
  elementwise calls. It writes graph-provided outputs. The graph records dimension
  policies; the launcher checks the actual layouts at runtime.
- `quack::gemm_epi_f` returns fresh tensors when the caller provides no writable
  buffers and the native path doesn't apply. Its real and fake implementations use
  the same allocator, deriving shapes from input metadata without reading GPU data.
- `quack::gemm_epi` declares writes to `outs`, including raw partials and scale-factor
  stores. If C is also D, the bridge passes that tensor once in `outs` and records
  the alias in metadata rather than also passing it as a read-only input.

The generic ops pass immediate floats and integers in separate lists. A change
between two non-neutral scale values leaves the static metadata alone, and a 64-bit
integer never passes through a float. Dynamo can still guard on Python floats; use
a one-element CUDA tensor for a frequently changing scale.

FX passes inserting plain dense products directly can use `quack::gemm` and
`quack::gemm_add` without constructing the generic metadata. The GEMM custom ops
do not define backward formulas. Training layers such as
[`quack.linear`](../quack/linear.py) compose forward and backward GEMMs explicitly.

### Dynamic shapes

**The graph needs output shapes, not necessarily a tile choice.** For a dense product,
D is `(M, N)` regardless of the tile, so dispatch can wait for runtime layouts. For
`gemm_rms`, the graph must allocate `ceil(N / tile_n)` partials per row. The bridge
therefore resolves an unpinned config during tracing when sinks are active.

For dynamic M, `m_bins` lets similar sizes share a **choice of tile**, not output
extents. Without sinks, native dispatch can use a bucket at runtime. On the other
paths, explicit bins with `tuned=True` let the graph pin a choice during tracing.

Consider the [sum-of-squares sink](#reductions-and-prepasses) in a tuned, dense
`gemm_rms` call with `M=96` and `N=384`:

1. With the default M bins `(32, 128, 512, 4096)`, `bucket_dim` maps 96 to 128.
   For a symbolic M the comparisons introduce a range guard `32 < M <= 128`.
2. Suppose the selected configuration has `tile_n=128`. The graph allocates
   `(96, 3)` partials, **not** `(128, 3)`. At `M=112` the same choice gives `(112, 3)`.
3. Inductor sees the final sum and `rsqrt`. Its reduction order can differ from the
   eager kernel, so compare with fp32 tolerances rather than bitwise equality.

Override M bins per call with `m_bins=`, or set defaults with `QUACK_M_BINS` or
`set_default_m_bins` in [`gemm_config.py`](../quack/gemm_config.py). Above the last
boundary, the representative size is twice that boundary. In eager mode explicit bins
bucket M for tuning, not N or K.

**When is a synthetic input safe?** The tuner can change a tensor's logical size,
but must preserve its contiguous axis, align its pitch and respect its meaning.
A rotary table spans a head, not a row of D. Random gather indices or sequence
offsets can point outside the input. In these cases the planner uses the real
operand metadata to select a legal tile instead. When tuning with caller-provided
reduction storage, the runtime slices it to the selected tile's partial count.
With a pinned configuration, supply the exact extent.

## Where to extend the implementation

For the kernel side, see [How QuACK organizes GEMM kernels](gemm_kernel_design.md).
It explains which architectures share a schedule, how warps hand off tiles and
where to implement a new instruction or memory layout.

| Requirement | Start here |
|---|---|
| New math over existing inputs or outputs | Define a decorated function; see [library examples](../quack/epilogue/library.py). |
| New load, store or reduction | Implement an [`EpiOp`](../quack/epilogue/ops.py) with device resource hooks, host argument handling and a cache key. |
| Change A before MMA | Use [`@a_transform`](../quack/operand_transform/frontend.py) for values or a [decode format](../quack/operand_transform/formats/) for packed storage. |
| New layout or tile constraint | Define logical and physical shapes in [geometry](../quack/gemm_runtime/geometry.py) or the owning store. Put joint config constraints in [autotune](../quack/gemm_runtime/autotune.py). |
| Different tile traversal or synchronization | Pass `kernel_mixin=` to `@gemm_epilogue`. It overrides kernel hooks such as the scheduler, and can supply its own tuning candidates and config checks. [Symmetric GEMM](../quack/gemm_symmetric.py) visits a triangle and mirrors off-diagonal tiles. Under `torch.compile`, these calls use the Python launcher. |

### Adding an op

Keep the host and device contracts on the same `EpiOp`. For an op with a runtime
argument, `host_arg_key` describes the specialization, `host_fake_arg` constructs
the corresponding argument for tracing, and `host_call_arg` binds the live value.
These must agree on layout and type. Declare writes with `is_mutated` so the graph
sees them. Use the op's device hooks for shared memory, loads and synchronization;
keep arithmetic order in the authored function.

### Static plans

If the class itself implements the dataflow, wrap a module-level class with
[`epilogue_from_class`](../quack/epilogue/frontend.py). Use
`epi.plan(a, b, d, epi_args=..., config=cfg)` with logical B and explicit arguments,
including any auxiliary stores. `StaticEpi` doesn't infer new ports: an identity
class can't acquire a residual by passing C. Use `linear.plan` for that. Static plans
require `swap_ab=False` and `split_k=1`.

### When scheduling affects correctness

In [AllGather GEMM](../quack/distributed/all_gather_gemm.py), arrival flags gate a
tile's first load, not its arithmetic. Supply live `ag_args` and an explicit config
in eager execution or prepared replay. Each arrival chunk must
contain whole scheduler clusters: a cluster that straddled two chunks could start
after only one arrived. Tuning must not replay a live collective because the other
ranks aren't participating in the tuner's trial sequence.

### Keeping extensions portable

Keep imports pointing from wrappers to the runtime, not back to the wrappers.
Kernel classes need `SplitKMode` and workers need `GemmMod` before the frontends
load, so `gemm_config.py` and `gemm_runtime/identity.py` have no top-level QuACK
imports. Likewise, importing the SM90 mainloop must not initialize the packed-format
registry. Keep format lookup out of the module-level imports in `transform.py`.

For a new feature, test numerical results against an fp32 reference on the cold path,
a warm call with different data, and prepared replay. Exercise compiled execution when
supported. If a new choice changes generated code, compare instruction mix, registers
and device time separately from Python enqueue cost.

## Performance evidence

These measurements illustrate specific trade-offs, not universal speedups.

### Host time per launch

Both rows use preallocated outputs at `c095714`. The CPU was pinned and the GPU stream
had a backlog so the measurement captured host enqueue time rather than waiting for
GPU completion.

| Call | H100 | B300 | RTX 5090 |
|---|---:|---:|---:|
| Warm `EpiMod.__call__(out=...)` | 9.56 µs | 10.65 µs | 15.26 µs |
| Prepared `EpiPlan.run(...)` | 4.75 µs | 6.19 µs | 7.17 µs |

The difference is roughly 4–8 µs per submission, **even though the eager lookup hits**.
That is the reason to expose a plan rather than relying exclusively on an internal cache.

### Kernel and wrapper comparisons

- **Packed arithmetic.** On B200, the generated and handwritten implementations of
  `acc + c` both emitted 256 `FHADD` instructions. The comparison used `5b17e32c`,
  bf16 inputs, fp32 bias, `(M, N, K) = (384, 640, 512)`, a static 128×256 tile and
  a 1×1 cluster. For `1.25 * acc + 0.5 * c + bias` the generated
  visitor used 150 registers per thread versus 138, with 2,336 versus 2,344 SASS
  instructions. The outputs matched bitwise. Across four tile shapes at
  `(M, N) = (2048, 3072)` and `K = 512, 4096`, interleaved median device-time ratios
  were 0.998–1.010. Register count alone did not predict a slowdown.
- **Prepared replay.** For H100 W4A16 with prepacked `qtip2s` weights, preallocated
  output, `M = 1` and `N = K = 1024`, a pinned CPU measured about 9 µs per prepared
  launch versus 17.8 µs through the warm wrapper. The specialized wrapper from
  `5b17e32c` measured 14.1 µs. These are submission times, not GPU execution times.

## Future work

### Apply NVFP4 input scales in the kernel

[`fold_per_tensor_scales`](../quack/gemm_runtime/geometry.py) multiplies the two
device scales in PyTorch and folds the result into `alpha`. That can launch a
separate kernel even during prepared replay, and requires the epilogue to accept
`alpha`. Pass the scales to the accumulator reader instead. Apply the product
before both the prepass and the visitor, exactly once per value, without scaling
C or bias. Check that the extra launch disappears and that backward and reduction
epilogues still see the correctly scaled accumulator.

### Choose the encoding per output

`rounding_mode` applies to the kernel, but D and an auxiliary store may need different
rounding or quantization. Let each store specify how it converts fp32 fragments to
bits, which parameters it reads (such as `sr_seed`) and which side outputs it writes
(such as scale factors or `amax`). A first test for a `StoreCodec` interface would be
one epilogue that rounds D stochastically and its auxiliary output to nearest without
requiring two versions of the math function.

### Reuse eager plans across sequence lengths

The [dynamic M example](#dynamic-shapes) shares a tuning decision, but the eager
result cache still keys on exact shapes or skips the lookup. Start with pinned or
bucket-selected dense calls. Reuse a plan only when the layout, alignment and tile
constraints still hold, and derive output and sink extents from the live shape.
Test lengths on both sides of tile boundaries and a pitch change that invalidates
alignment. Measure whether the saved planning time pays for rebuilding the extents.

### Use one definition of JIT key equality

The [JIT cache](../quack/cache/jit.py) compares argument tuples in memory but hashes
serialized keys on disk. An `IntEnum` and its integer value can compare equal yet
serialize differently. Normalize compile arguments once for both lookups rather than
relying on every caller to choose the same spelling. Verify equal keys share one
object file without adding serialization to a warm memory hit.
