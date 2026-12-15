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

### GEMM interface (work in progress)

- `quack.gemm_interface.gemm` now takes only `A` and `B` positionally. Replace
  `gemm(A, B, D)` with `gemm(A, B, out=D)`. Use `c=C` for a residual input:
  `gemm(A, B, c=C, out=D, beta=beta)` writes `A @ B + beta * C` to `D`.
- Plain GEMM and fused epilogues share configuration, tuning, and prepared launches.
  Pass `config=GemmConfig(...)` to pin a schedule, or prepare a reusable plan with
  `linear.plan(...)` and call `plan.run(...)` with new buffers of the same layout.
- The old explicit-tile signature in `quack.gemm.gemm` emits a `FutureWarning`
  and will be removed after two releases. For weights stored as `(N, K)`, pass
  `B.mT` to the new interface, which expects `(K, N)`.

See the [GEMM interface guide](docs/gemm_interface_design.md) for examples.
