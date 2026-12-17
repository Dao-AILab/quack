# Copyright (c) 2026, Tri Dao.
"""Blockscaled (MXFP8 / MXFP4 / MXFP6 / NVFP4) GEMM support.

- :mod:`quack.blockscaled.quantize` — pure-PyTorch quantizers (ported from
  torchao) with torch.compile'd fast paths.
- :mod:`quack.blockscaled.utils` — scale-factor packing/unpacking, operand
  builders for tests/benchmarks, and the kernel-level compile path.
- :mod:`quack.blockscaled.quantize_utils` — the device-side (CuTe-DSL)
  quantize core shared by the SFD epilogue and fused-kernel quantized
  outputs (bit-exact cuBLAS/CUTLASS SF semantics).
- :mod:`quack.blockscaled.convert` — device-side register conversions (FP6/FP4
  -> FP8, narrow-float/int -> BF16/FP8, U4 nibble packing, packed BF16x2 ops).
- :mod:`quack.blockscaled.nvfp4_utils` — host-side W4/W8 weight/SF repacking
  and reference quantizers/dequantizers for :mod:`quack.operand_transform`.

The GEMM entry points live in :mod:`quack.gemm_interface`; pass
:class:`BlockScaledOperand` operands (``(data, scale_factor)`` tuples are
rejected with a TypeError). Design doc: ``AI/blockscaled_api.md``.
"""

from quack.blockscaled.operand import (  # noqa: F401
    BLOCKSCALED_FORMAT_REGISTRY,
    MXFP4,
    MXFP6_E2M3_PACKED,
    MXFP6_E3M2_PACKED,
    MXFP8_E4M3,
    MXFP8_E5M2,
    NVFP4,
    BlockScaledFormat,
    BlockScaledOperand,
    QuantizedOut,
    mma_kind_for_pair,
)
from quack.blockscaled.quantize import (  # noqa: F401
    SUPPORTED_QUANTIZE_FORMATS,
    get_compiled_quantizer,
    nvfp4_per_tensor_scale,
    quantize_mx,
    quantize_tensor,
    to_blocked,
)
from quack.blockscaled.utils import (  # noqa: F401
    BLOCKSCALED_FORMATS,
    blockscaled_gemm_reference,
    blockscaled_quantize,
    blockscaled_quantize_dim0,
    dequant_operand,
    pack_scale_2d_to_blocked_contig,
    scale_blocked_for_cublas,
    unpack_scale_blocked_to_2d,
)
