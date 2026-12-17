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
- Kernel classes moved from `quack.gemm_sm*` to `quack.gemm_kernel.sm*`. For example,
  import `GemmSm100` from `quack.gemm_kernel.sm100`. The `GemmDefaultSm*` classes
  are still available from `quack.gemm`.

See the [GEMM interface guide](docs/gemm_interface_design.md) for examples.

### Fixes

- SM120 blockscaled GEMM no longer propagates NaNs from unused scale slots in
  fully padded MMA blocks at the end of K, including with split-K.
