# Changelog

## 0.7.0 (unreleased)

### Breaking changes: blockscaled operands

MXFP4 and MXFP6 now support only the packed layouts used by GEMM. Removed the
one-code-per-byte formats, their eager and compiled quantizers, and
`BlockScaledOperand.to_packed()`.

| Removed format | Use instead | Packed layout along K |
| --- | --- | --- |
| `MXFP4_BYTE` | `MXFP4` | 2 values per byte, low nibble first |
| `MXFP6_E2M3` / `MXFP6_E2M3_BYTE` | `MXFP6_E2M3_PACKED` | 4 values per 3 bytes |
| `MXFP6_E3M2` / `MXFP6_E3M2_BYTE` | `MXFP6_E3M2_PACKED` | 4 values per 3 bytes |

Already packed checkpoints need no changes. If you saved byte-per-element operands,
use `operand.to_packed()` in 0.6.5 and re-save before upgrading. Renaming the format
does not repack the data.

For raw quantized values and scales, replace the per-format `to_mx`, `to_mxfp4`,
`to_mxfp6_*_packed` and `to_nvfp4` helpers with `quack.blockscaled.quantize_tensor(x, fmt)`.
Use `compiled=True` instead of the `_compiled` suffix and `dim=-2` instead of `to_mx_dim0`.
For GEMM inputs, prefer `BlockScaledOperand.quantize(x, fmt)` to include scale swizzling.

MXFP4 and MXFP6 now default to `scaling_mode="rceil"`, like MXFP8. Pass
`scaling_mode="floor"` to reproduce the previous scales. NVFP4 is unchanged.

### GEMM interface

- Replace `gemm`'s `out_quant_dim`, `out_per_tensor_scale` and `out_transposed`
  keywords with `QuantizedOut` from `quack.gemm_interface`. For example, use
  `out_dtype=QuantizedOut("nvfp4", per_tensor_scale=scale)` or
  `out_dtype=QuantizedOut("mxfp8", dim=-2, transposed=True)`. The shorthand
  `out_dtype="mxfp8"` still works. Activation wrappers also accept a separate
  `postact_dtype=QuantizedOut(...)`.
- `quack.gemm_interface.gemm` now takes only `A` and `B` positionally. Replace
  `gemm(A, B, D)` with `gemm(A, B, out=D)`. Use `c=C` for a residual input:
  `gemm(A, B, c=C, out=D, beta=beta)` writes `A @ B + beta * C` to `D`.
- Pass optional bias and scales by keyword in `gemm_add` and `gemm_add_inplace`.
  Batched GEMM and ragged-M GEMM require an explicit batch axis on B, even for
  one batch or sequence. Use `B.unsqueeze(0)` for a single matrix.
- With `cu_seqlens_m`, residual C must now be N-major like D. Pass `c.contiguous()`
  if C is transposed. Ragged TMA loads stop at each sequence boundary.
- Plain GEMM and fused epilogues share configuration, tuning, and prepared launches.
  Pass `config=GemmConfig(...)` to pin a schedule, or prepare a reusable plan with
  `linear.plan(...)` and call `plan.run(...)` with new buffers of the same layout.
- The old explicit-tile signature in `quack.gemm.gemm` emits a `FutureWarning`
  and will be removed after two releases. For weights stored as `(N, K)`, pass
  `B.mT` to the new interface, which expects `(K, N)`.
- `gemm` accepts residuals with packed weights and quantized outputs. Fused activation,
  backward and RMS wrappers support in-kernel split-K when the main output is stored.
- K=0 is now an ordinary GEMM call that runs the epilogue in the kernel, on a zero product,
  instead of recomputing it in PyTorch. Results match a K>0 product of zeros bit for bit, with
  the same options and restrictions (A and B rows needn't be aligned): stochastic rounding
  works, while SM80, FP4 or blockscaled outputs on SM90, a C to broadcast, and rows that aren't
  16-byte aligned now raise. `gemm_dact` returns NaN rather than 0 where the activation's
  derivative isn't finite, `gemm_symmetric` mirrors one triangle of C, and `gemm(..., c=out,
  out=out, bias=bias)` rounds the bias to the output dtype before adding it. `PackedWeight`
  requires K>0. K=0 compiles its own kernels and is autotuned by default, like K>0; pass
  `tuned=False` to skip that. Prepared plans accept plain empty operands such as `torch.empty(M,
  0)`.
- `gemm_symmetric` autotunes by default, like the other GEMMs, so the first call for each
  shape is slower. Pass `tuned=False` for a fixed config, or `config=` to choose one. Explicit
  configs no longer need a square cluster footprint. The explicit-tile function
  `quack.gemm_symmetric.gemm_symmetric` is gone: call `quack.gemm_interface.gemm_symmetric`
  with `config=GemmConfig(...)`.
- Kernel classes moved from `quack.gemm_sm*` to `quack.gemm_kernel.sm*`. For example,
  import `GemmSm100` from `quack.gemm_kernel.sm100`. The `GemmDefaultSm*` classes
  are still available from `quack.gemm`.

### Breaking changes: epilogue ops and `@gemm_epilogue`

- Unified GEMM residual `C` into `TileLoad` and removed the separate `C` parameter
  from internal host runtime APIs (`build_gemm_epi_plan`, `run_gemm_epi_plan`,
  `EpiMod._gemm`, `tuned_mod_gemm`, `resolve_mod_config`) as well as the special
  `c=` keyword on `EpiMod.__call__` and `EpiPlan.run` (`c` is now passed like any
  other epilogue operand, only for epilogues whose function declares `c`).
- Added `convert_dtype: bool = True` to `TileLoad`, `TileStore`, and `DStore`
  (re-exported from `quack.epilogue`) to opt out of automatic `acc_dtype` dtype
  conversion per operand.
- Replaced `mode="packed_cd_b16x2"`, `paired=` (on `@gemm_epilogue` and `TileStore`),
  `gated=` (on `TileStore` and `ScalarReduce`), and `packed=` (on `ScalarReduce`)
  with a single `elems_per_acc` parameter (`0.5`, `1`, or `2`, default `1`) on
  `TileLoad`, `DStore`, `TileStore`, and `ScalarReduce`:
  - `elems_per_acc=0.5` (in `mode="acc_pair"`): half-width `(M, N // 2)` aux
    `TileStore` or `ScalarReduce` (replaces implicit/explicit `gated=True`).
  - `elems_per_acc=1` (default): full-width `(M, N)` in both `mode="element"` and
    `mode="acc_pair"` (replaces `TileStore(..., paired=True)`).
  - `elems_per_acc=2` (in `mode="element"`): independent 2-element-per-acc
    `TileLoad`, `DStore`, or `TileStore` (currently `bf16`/`fp16`), or 2-lane
    `ScalarReduce` (replaces `mode="packed_cd_b16x2"`).
- Renamed the pre-activation operand from `c` to `preact` in activation-backward
  epilogue mods (`dgelu_mod`, `dgelu_dbias_mod`, `dswiglu_mod`, `dswiglu_moe_mod`,
  `dswiglu_oai_moe_mod`, `dswiglu_dpreact_mod`, `dswiglu_norm_mod`,
  `dswiglu_stats_epi`, `dact_mod`, `dgated_mod`, `dgated_rstd_preact_mod`,
  `dact_ln_stats_mod`, and `dact_dbias_mod`). Pass `preact=...` instead of `c=...`
  when calling these mods directly (`gemm_dact` / `gemm_dgated` are unchanged).

See the [GEMM interface guide](docs/gemm_interface_design.md) for examples.

### Writing kernels with `quack.cute_dsl_utils`

- Added `MlirFieldsMixin`, which replaces hand-written `__extract_mlir_values__` /
  `__new_from_mlir_values__` pairs. Name the attributes that hold runtime values in
  `_mlir_fields`; everything else is a compile-time constant.
- `ParamsBase` now builds on it and needs no changes in subclasses. One difference: a
  rebuilt object is a shallow copy, so `__post_init__` doesn't run again and attributes that
  aren't fields are kept.
- **Breaking:** `VarlenManager` is a dataclass. Replace `VarlenManager.create(...)` with
  `VarlenManager(...)`, and `len_m_static`, `len_k_static` and `len_n_static` with
  `dense_len_m`, `dense_len_k` and `len_n`. `len_n` is now a field: drop the call parentheses.
- **Breaking:** QuACK no longer patches CuTe-DSL's TVM-FFI argument converter. The patch
  let a NamedTuple field annotated `cutlass.Constexpr` be compiled in and passed as `None`;
  `@mlir_namedtuple` now raises a `TypeError` for one. If the struct is only built inside
  `@cute.jit` code, make it a `ParamsBase` dataclass, where `Constexpr` fields work. If it is
  a launch argument, put the value on the kernel object.
- **Breaking:** removed `TileSchedulerOptions.raster_order`, which nothing in QuACK set.
  It is now an attribute of the GEMM kernel class: override it in a subclass or pass it in
  `post_init_attrs`. Don't assign to an existing class, which the kernel cache can't see.
- **Breaking:** in epilogue ops, `host_static_arg(value)` replaces `host_arg_form(value)`:
  return the compile-time constant itself, or `None`. Removed `arg_spec_type()`.

### Fixes

- SM120 blockscaled GEMM no longer propagates NaNs from unused scale slots in
  fully padded MMA blocks at the end of K, including with split-K.
