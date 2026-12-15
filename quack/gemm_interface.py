# Copyright (c) 2025, Tri Dao
"""Public PyTorch GEMM interface for QuACK.

Architecture and runtime design (layered runtime, operand containers, config
legality, trace-time layout lowering, and ``torch.compile`` integration) are
documented in ``docs/gemm_interface_design.md``.
"""

from functools import partial
from typing import NamedTuple, Optional, Tuple, Literal

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from cutlass import Int32

from quack.blockscaled.operand import (
    BlockScaledFormat,
    BlockScaledOperand,
    mma_kind_for_pair,
)

# SplitKMode is re-exported here as its canonical public import path; it is *defined*
# in the gemm_config leaf because the kernel layer needs it at import time and this
# module sits above quack.gemm in the import graph (importing it from here would cycle).
from quack.gemm_config import (
    GemmConfig,
    SplitKMode as SplitKMode,
    default_config as default_config,
    get_all_configs,
)

from quack.autotuner import autotune, AutotuneConfig, TuningUnavailable
from quack.compile_utils import tensor_align_elems
from quack.cute_dsl_utils import get_device_capacity
from quack.epilogue.ops import RowVecLoad, Scalar
from quack.epilogue.quantize_out import BlockScaleFactorStore
from quack.gemm import gemm as gemm_dispatch
from quack.gemm_runtime.autotune import (
    config_valid,
    dedup_scheduler_configs,
    expand_split_k_configs,
    has_packed_fp4_out,
    select_valid_config,
    symmetric_config_valid,
)
from quack.gemm_runtime.host import BoundedPlanCache, run_gemm_epi_plan
from quack.gemm_runtime.identity import GemmMod
from quack.gemm_runtime.torch_op import (
    compile_call,
    resolve_bucketed_config,
)
from quack.gemm_tvm_ffi_utils import tensor_key, scalar_mode
from quack.gemm_symmetric import gemm_symmetric as gemm_symmetric_dispatch
from quack.operand_transform.host import PackedWeight, TransformedOperand
from quack.rms_final_reduce import rms_final_reduce
from quack.rounding import RoundingMode


def _broadcast_bias(bias: Tensor, out_ndim: int) -> Tensor:
    return bias if (bias.ndim == 1 or out_ndim == 2) else bias.unsqueeze(-2)


def _fp4_storage_shape(shape: tuple, dtype: torch.dtype) -> tuple:
    return (*shape[:-1], shape[-1] // 2) if dtype == torch.float4_e2m1fn_x2 else shape


def _store_logical_into(out: Tensor, val: Tensor) -> None:
    """Copy a logical-shape float tensor into ``out``, packing nibbles for ``float4_e2m1fn_x2``."""
    if out.dtype == torch.float4_e2m1fn_x2:
        from quack.blockscaled.quantize import _f32_to_floatx_unpacked, _pack_uint4

        packed = _pack_uint4(_f32_to_floatx_unpacked(val.float().contiguous(), 2, 1))
        out.view(torch.uint8).copy_(packed)
        return
    out.copy_(val.to(out.dtype))


def _same_c_out_concat(concat_layout) -> bool:
    return bool(concat_layout and "C" in concat_layout) == bool(
        concat_layout and "out" in concat_layout
    )


def _deinterleave_concat(t: Tensor, ref_strides_like: Tensor) -> Tensor:
    if ref_strides_like.stride(-1) == 1:
        return torch.cat([t[..., ::2, :], t[..., 1::2, :]], dim=-2)
    return torch.cat([t[..., ::2], t[..., 1::2]], dim=-1)


def _empty_k_matmul_into(
    out: Tensor,
    *,
    bias: Optional[Tensor] = None,
    C: Optional[Tensor] = None,
    beta: float | Tensor = 1.0,
    cu_seqlens_m: Optional[Tensor] = None,
    concat_layout: tuple | None = None,
) -> None:
    """K=0 fast path: write `beta * C + bias` (or zero if neither) into `out`.

    Used by every gemm-flavored wrapper to skip a kernel launch when the
    contraction dim is empty. The matmul A @ B contributes zero, so the only
    remaining terms are the C term and the (broadcast) bias.
    """
    if concat_layout:
        if "bias" in concat_layout and bias is not None:
            bias = _concat_interleave_bias(bias)
        if "C" in concat_layout and C is not None:
            C = _concat_interleave(C)
    if C is None and bias is None:
        out.zero_()
        return
    deinterleave_out = bool(concat_layout and "out" in concat_layout)
    logical_shape = (
        (*out.shape[:-1], out.shape[-1] * 2) if out.dtype == torch.float4_e2m1fn_x2 else out.shape
    )
    acc = (
        (
            C.float().expand(logical_shape)
            if isinstance(beta, float) and beta == 1.0
            else C.float().expand(logical_shape) * beta
        )
        if C is not None
        else torch.zeros(logical_shape, dtype=torch.float32, device=out.device)
    )
    if bias is not None:
        if cu_seqlens_m is not None and bias.ndim == 2:
            seq_idx = torch.searchsorted(
                cu_seqlens_m[1:-1],
                torch.arange(acc.shape[0], device=acc.device, dtype=cu_seqlens_m.dtype),
                right=True,
            )
            acc = acc + bias[seq_idx].float()
        else:
            acc = acc + _broadcast_bias(bias.float(), out.ndim)
    if deinterleave_out:
        acc = _deinterleave_concat(acc, out)
    _store_logical_into(out, acc)


def _silu_tanh(x: Tensor) -> Tensor:
    x_half = 0.5 * x
    return x_half * torch.tanh(x_half) + x_half


def _swiglu_oai_tanh(gate: Tensor, up: Tensor, alpha: float = 1.702) -> Tensor:
    gate_half = 0.5 * gate
    return (gate_half * torch.tanh(alpha * gate_half) + gate_half) * (up + 1)


# Dictionary mapping activation names to PyTorch functions
act_to_pytorch_fn_map = {
    None: lambda x: x,
    "silu": F.silu,
    "silu-tanh": _silu_tanh,
    "relu": F.relu,
    "relu_sq": lambda x: F.relu(x).square(),
    "gelu_tanh_approx": partial(F.gelu, approximate="tanh"),
    "tanh": torch.tanh,
}


# Dictionary mapping gated activation names to their forward functions
# Each function takes (gate, up) and returns postact
gated_to_pytorch_fn_map = {
    "swiglu": lambda gate, up: F.silu(gate) * up,
    "swiglu-tanh": lambda gate, up: _silu_tanh(gate) * up,
    "swiglu_oai": lambda gate, up: gate * torch.sigmoid(1.702 * gate) * (up + 1),
    "swiglu_oai-tanh": _swiglu_oai_tanh,
    "reglu": lambda gate, up: F.relu(gate) * up,
    "geglu": lambda gate, up: F.gelu(gate, approximate="tanh") * up,
    "glu": lambda gate, up: torch.sigmoid(gate) * up,
}


ActActivation = Literal[None, "silu", "silu-tanh", "relu", "relu_sq", "gelu_tanh_approx", "tanh"]
GatedActivation = Literal[
    "swiglu",
    "swiglu-tanh",
    "swiglu_oai",
    "swiglu_oai-tanh",
    "reglu",
    "geglu",
    "glu",
]
Activation = ActActivation | GatedActivation


def _check_split_k_unsupported(name: str, split_k: int) -> None:
    """For use in interface wrappers that do not support splitK yet."""
    if split_k not in (None, 1):
        raise NotImplementedError(
            f"{name} does not support split_k > 1; split_k is currently supported by "
            "gemm, gemm_add, and gemm_add_inplace."
        )


def _concat_interleave(t):
    """Interleave halves along non-contiguous dim: [first; second] → [f0, s0, f1, ...]"""
    dim = -2 if t.stride(-1) == 1 else -1
    return t.unflatten(dim, (2, t.shape[dim] // 2)).transpose(dim - 1, dim).flatten(dim - 1, dim)


def _concat_interleave_bias(t):
    """Interleave [gate; up] along last dim for bias vectors."""
    half = t.shape[-1] // 2
    return t.unflatten(-1, (2, half)).transpose(-2, -1).flatten(-2, -1)


# -- Blockscaled (MXFP8 / MXFP4 / NVFP4) operand handling --------------------
#
# Blockscaled A / B operands are :class:`quack.blockscaled.operand.BlockScaledOperand`
# instances carrying (qdata, scale, format, per_tensor_scale) - see
# AI/blockscaled_api.md. The container is the ONLY blockscaled operand form;
# (data, scale_factor) tuples are rejected with a TypeError at the unwrap site.
# Scale factors use the canonical cuBLAS/CUTLASS 128x4
# blocked layout: shape ``(rm, rk, 32, 4, 4)`` (optionally with a leading batch L),
# where the ``(32, 4, 4)`` inner block is ``(m % 32, (m // 32) % 4, k_block % 4)``
# with strides ``(16, 4, 1)`` — one contiguous 512-byte atom per 128 rows x 4
# K-blocks, matching torchao's ``to_blocked`` and ``torch._scaled_mm``.
# All format properties (scale vec size, element packing, scale dtype) come from
# the BlockScaledFormat descriptor; nothing below this layer may re-derive them
# from tensor dtypes. Packed operands carry the storage K extent in their shapes
# (fp4: ``torch.float4_e2m1fn_x2``, two elements per byte -> K/2; fp6: packed
# 6-bit uint8 bit stream -> 3*K/4 bytes); K here always refers to logical K.


class _Operand(NamedTuple):
    data: Tensor
    sf: Optional[Tensor] = None
    fmt: Optional[BlockScaledFormat] = None
    per_tensor_scale: Optional[Tensor] = None  # NVFP4
    quant_dim: Optional[int] = None  # container operands: which dim the scales run along


def _unpack_operand(X) -> _Operand:
    """Split an ``A`` / ``B`` argument into (data, scale, format, per_tensor_scale)."""
    if type(X) is Tensor:
        return _Operand(X)
    if isinstance(X, BlockScaledOperand):
        return _Operand(X.qdata, X.scale, X.format, X.per_tensor_scale, quant_dim=X.quant_dim)
    if isinstance(X, (PackedWeight, TransformedOperand)):
        raise NotImplementedError(
            f"{type(X).__name__} is supported in gemm() and EpiMod, not this wrapper"
        )
    if isinstance(X, (tuple, list)):
        raise TypeError(
            "blockscaled operands must be BlockScaledOperand containers; "
            "(data, scale_factor) tuples are no longer accepted - wrap the parts with "
            "quack.BlockScaledOperand.from_parts(data, scale_factor, format)"
        )
    return _Operand(X)


def _prep_blockscaled(
    opA: _Operand, opB: _Operand
) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[str], Optional[str]]:
    """Validate an (A, B) operand pair; return (SFA, SFB) and format names.

    A and B carry independent formats. Pair legality (which combinations the
    hardware can express at all) is decided here via ``mma_kind_for_pair``;
    whether a legal pair is implemented is enforced per-architecture by the
    ``gemm_smXXX`` kernel classes (each SM version supports different mx dtype
    combinations)."""
    assert (opA.sf is None) == (opB.sf is None), (
        "A and B must both (or neither) carry scale factors"
    )
    if opA.sf is None:
        return None, None, None, None
    mma_kind_for_pair(opA.fmt, opB.fmt)  # ValueError on unrepresentable pairs
    # The quantized axis must be each operand's contraction axis: A is (M, K) -
    # last dim; B is (K, N) - dim -2. Containers carry quant_dim, so wrong-axis
    # operands fail here even when shapes happen to line up (square K == N),
    # which storage checks alone cannot catch.
    if opA.quant_dim != -1:
        raise ValueError(
            "A must be quantized along its last dim (the contraction dim K of (M, K)); "
            "got scales along dim -2 - remove a stray transpose or quantize with dim=-1"
        )
    if opB.quant_dim != -2:
        raise ValueError(
            "B must be quantized along dim -2 (the contraction dim K of (K, N)); pass "
            "W.mT of an (N, K) weight, or quantize the (K, N) data with dim=-2"
        )
    # Container scales were validated at construction. Rank is preserved
    # (5-D unbatched or 6-D batched); callers batch-canonicalize as needed.
    return opA.sf, opB.sf, opA.fmt.name, opB.fmt.name


def _fold_per_tensor_scales(alpha, opA: _Operand, opB: _Operand):
    """Fold NVFP4 per-tensor scales into alpha, out-of-place and without a host
    sync: a present scale turns alpha into a device scalar (the tensor-alpha path)."""
    scale = opA.per_tensor_scale
    if opB.per_tensor_scale is not None:
        scale = opB.per_tensor_scale if scale is None else scale * opB.per_tensor_scale
    if scale is None:
        return alpha
    scale = scale.reshape(1)
    return scale if (isinstance(alpha, float) and alpha == 1.0) else alpha * scale


def _reserve_blockscaled_out(out_dtype) -> None:
    """``out_dtype`` may name a BlockScaledFormat to request a blockscaled output
    (the call then returns a BlockScaledOperand). ``gemm`` implements it via the
    SF-generation epilogue (quack.epilogue.quantize_out); the other entry points
    still reject it here."""
    if _resolve_blockscaled_out(out_dtype) is not None:
        raise NotImplementedError(
            f"blockscaled output (out_dtype={out_dtype}) is only supported by quack.gemm "
            f"for now - see AI/blockscaled_api.md section 7"
        )


def _resolve_blockscaled_out(out_dtype) -> Optional[BlockScaledFormat]:
    """``out_dtype`` naming a BlockScaledFormat requests a quantized (blockscaled)
    output; returns the descriptor, or None for plain-dtype outputs."""
    if isinstance(out_dtype, BlockScaledFormat):
        return out_dtype
    if isinstance(out_dtype, str):
        return BlockScaledFormat.from_name(out_dtype)
    return None


def _alloc_blockscaled_out(out_shape, fmt: BlockScaledFormat, device, num_varlen_batches=None):
    """Allocate (out, out_sf) for a quantized-output GEMM (SF vectors along N).

    ``out_shape`` is the logical ``(..., M, N)`` shape; fp4 values are stored
    packed as ``float4_e2m1fn_x2`` with ``N/2`` bytes per row. ``out_sf`` is
    the blocked ``(..., rm, rk, 32, 4, 4)`` scale tensor consumed by the kernel
    (and by the next GEMM's ``BlockScaledOperand`` input).

    For ``varlen_m`` pass ``num_varlen_batches``: ``M`` is ``total_m`` and
    ``out_sf`` becomes one M-padded ``(1, ceil(total_m/128) + L - 1, rk, 32, 4, 4)``
    buffer with tile-aligned per-batch padding — the same layout ``varlen_m``
    input ``SFA`` uses, so it feeds the next ``varlen_m`` blockscaled GEMM
    directly."""
    vec = fmt.sf_vec_size
    *batch, m, n = out_shape
    if fmt.qdata_dtype == torch.float4_e2m1fn_x2:
        assert n % 32 == 0, f"fp4 output requires N % 32 == 0 (16 B rows), got N={n}"
        out = torch.empty(*batch, m, n // 2, dtype=fmt.qdata_dtype, device=device)
    else:
        assert n % 16 == 0, f"fp8 output requires N % 16 == 0 (16 B rows), got N={n}"
        out = torch.empty(*batch, m, n, dtype=fmt.qdata_dtype, device=device)
    rm, rk = -(-m // 128), -(-n // (4 * vec))
    if num_varlen_batches is not None:
        assert not batch
        rm = max(rm + num_varlen_batches - 1, 0)
        out_sf = torch.empty(1, rm, rk, 32, 4, 4, dtype=fmt.scale_dtype, device=device)
    else:
        out_sf = torch.empty(*batch, rm, rk, 32, 4, 4, dtype=fmt.scale_dtype, device=device)
    return out, out_sf


def _alloc_blockscaled_out_col(out_shape, fmt: BlockScaledFormat, device, num_varlen_batches=None):
    """Column-direction variant of :func:`_alloc_blockscaled_out`: SF vectors
    along M, out_sf blocked over (N, M) as (..., rn, rm_k, 32, 4, 4) with rm_k
    padded to whole 128-row stripes (128 // (4 * vec) atom groups).

    For ``varlen_m`` pass ``num_varlen_batches``: ``M`` is ``total_m`` and
    ``out_sf`` becomes one M-padded ``(1, rn, (ceil(total_m/128) + L - 1) * stripe,
    32, 4, 4)`` buffer with tile-aligned per-batch padding."""
    vec = fmt.sf_vec_size
    *batch, m, n = out_shape
    assert fmt.qdata_dtype != torch.float4_e2m1fn_x2, (
        "column-direction quantized output supports fp8 values only (fp4 packs along N, "
        "which no consumer contracting over M can use)"
    )
    assert n % 16 == 0, f"fp8 output requires N % 16 == 0 (16 B rows), got N={n}"
    out = torch.empty(*batch, m, n, dtype=fmt.qdata_dtype, device=device)
    stripe = 128 // (4 * vec)
    rn = -(-n // 128)
    if num_varlen_batches is not None:
        assert not batch
        rm_k = max(-(-m // 128) + num_varlen_batches - 1, 0) * stripe
        out_sf = torch.empty(1, rn, rm_k, 32, 4, 4, dtype=fmt.scale_dtype, device=device)
    else:
        rm_k = -(-(-(-m // (4 * vec))) // stripe) * stripe
        out_sf = torch.empty(*batch, rn, rm_k, 32, 4, 4, dtype=fmt.scale_dtype, device=device)
    return out, out_sf


def _sf_batch_canonicalize(SFA: Tensor, SFB: Tensor, batched: bool) -> Tuple[Tensor, Tensor]:
    """Unbatched 5-D SFs only pair with 2D dense operands; batched/varlen calls
    get the leading batch dim added here."""
    if batched:
        SFA = SFA.unsqueeze(0) if SFA.ndim == 5 else SFA
        SFB = SFB.unsqueeze(0) if SFB.ndim == 5 else SFB
    return SFA, SFB


@torch._dynamo.assume_constant_result
def _nvmmh_query_const(m: int, n: int, k: int, dt_s: str, device_capacity: int):
    try:
        from quack.nvmmh_heuristic import _nvmmh_query_config

        return _nvmmh_query_config(m, n, k, getattr(torch, dt_s), device_capacity)
    except Exception:
        return None


def nvmmh_config(A, B, device_capacity):
    """Use nvMatmulHeuristics to pick a config for pure GEMM (no varlen/gather/epilogue).

    Returns None if unavailable; caller should fall back to default_config."""
    try:
        from quack.nvmmh_heuristic import nvmmh_default_config

        return nvmmh_default_config(A, B, device_capacity)
    except Exception:
        return None


def prune_invalid_gemm_configs(configs, named_args: dict, **kwargs):
    kwargs = named_args | kwargs
    cap = get_device_capacity(kwargs["A"].device)[0]
    gather_A = kwargs.get("A_idx") is not None
    varlen_m = kwargs.get("cu_seqlens_m") is not None
    varlen_k = kwargs.get("cu_seqlens_k") is not None
    blockscaled = kwargs.get("SFA") is not None
    packed_out = has_packed_fp4_out((kwargs.get("out"),))
    sfd = kwargs.get("SFD") is not None
    sfd_col = kwargs.get("SFDCol") is not None
    rounding = int(kwargs.get("rounding_mode", RoundingMode.RN))
    configs = [
        conf
        for conf in configs
        if config_valid(
            conf.kwargs["config"],
            device_capacity=cap,
            match_device_capacity=True,
            gather_A=gather_A,
            varlen_m=varlen_m,
            varlen_k=varlen_k,
            blockscaled=blockscaled,
            packed_out=packed_out,
            sfd=sfd,
            sfd_col=sfd_col,
            allow_tma_gather=True,
        )
    ]
    configs = dedup_scheduler_configs(configs, kwargs.get("dynamic_scheduler", False))
    if (
        "split_k" in kwargs
        and kwargs["split_k"] is None
        and rounding == int(RoundingMode.RN)
        and not (varlen_m or varlen_k or gather_A)
        and cap in (9, 10, 11, 12)
    ):
        configs = expand_split_k_configs(
            configs, kwargs["A"], kwargs["B"], cap, blockscaled=blockscaled
        )
    return configs


@autotune(
    configs=[AutotuneConfig(config=c) for c in get_all_configs()],
    fallback=AutotuneConfig(config=None),
    key=[
        "dynamic_scheduler",
        "split_k",
        "split_k_mode",
        "bs_format_a",
        "bs_format_b",
        "rounding_mode",
        "add_to_output",
        "concat_layout",
    ],
    prune_configs_by={"early_config_prune": prune_invalid_gemm_configs},
)
def gemm_tuned(
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k or (whatever, K) if gather_A with varlen_m or (M, whatever) if gather_A with varlen_k
    A: Tensor,
    B: Tensor,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    out: Tensor,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    C: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    alpha: float | Tensor = 1.0,  # (1,)
    beta: float | Tensor = 1.0,  # (1,)
    cu_seqlens_m: Optional[Tensor] = None,  # (L+1), int32
    cu_seqlens_k: Optional[Tensor] = None,  # (L+1), int32
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) indices for gather_A when varlen
    batch_idx_permute: Optional[Tensor] = None,  # (L,) permutation of batch indices for scheduler
    add_to_output: bool = False,
    dynamic_scheduler: bool = False,
    config: Optional[GemmConfig] = None,
    rounding_mode: int = RoundingMode.RN,
    sr_seed: int | Tensor = 0,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
    SFA: Optional[Tensor] = None,  # (L, rm, rk, 32, 4, 4) blocked scale factors
    SFB: Optional[Tensor] = None,  # (L, rn, rk, 32, 4, 4)
    # BlockScaledFormat names for A / B (independent; required when SFA/SFB are passed)
    bs_format_a: Optional[str] = None,
    bs_format_b: Optional[str] = None,
    split_k: Optional[int] = 1,  # None: let the autotuner choose the factor (config.split_k)
    split_k_mode: int = SplitKMode.SERIAL,
    # Quantized output (SM100/SM120 SFD epilogue): blocked output scale factors,
    # written by the kernel. SFD = row direction (SF vectors along N), SFDCol =
    # column direction (vectors along M); mutually exclusive. sfd_norm_const is
    # the optional fp32 norm constant folded into the stored scales (the
    # reciprocal of the nvfp4 per-tensor scale).
    SFD: Optional[Tensor] = None,
    sfd_norm_const: Optional[float | Tensor] = None,
    SFDCol: Optional[Tensor] = None,
) -> Tuple[GemmConfig, int, bool, object]:  # (config, split_k, dynamic_scheduler, dispatch plan)
    cap = get_device_capacity(A.device)[0]
    blockscaled = SFA is not None
    quant_out = SFD is not None or SFDCol is not None
    packed_out = has_packed_fp4_out((out,))
    varlen_m = cu_seqlens_m is not None
    varlen_k = cu_seqlens_k is not None
    gather_A = A_idx is not None
    if config is None:
        if not blockscaled:
            # Use nvMMH heuristic for pure GEMM (no varlen, no gather, no epilogue).
            # Quantized / packed-FP4 output bypasses it: nvMMH may pick swap_ab /
            # tile_n / 2-CTA shapes the SFD or packed-output path cannot run.
            is_pure_gemm = (
                not varlen_m
                and not varlen_k
                and not gather_A
                and C is None
                and bias is None
                and not add_to_output
                and not quant_out
                and not packed_out
            )
            if is_pure_gemm:
                config = nvmmh_config(A, B, cap)
        if config is None:
            config = select_valid_config(
                None,
                A.device,
                A.shape[-2],
                B.shape[-1],
                A=A,
                B=B,
                blockscaled=blockscaled,
                gather_A=gather_A,
                varlen_m=varlen_m,
                varlen_k=varlen_k,
                packed_out=packed_out,
                sfd=SFD is not None,
                sfd_col=SFDCol is not None,
                split_k=split_k or 1,
                allow_small_m_swap=not concat_layout,
                device_capacity=cap,
            )
    if split_k is None:
        split_k = config.split_k
    if gather_A:
        assert varlen_m or varlen_k, "gather_A requires either varlen_m or varlen_k"
    assert config_valid(
        config,
        device_capacity=cap,
        gather_A=gather_A,
        varlen_m=varlen_m,
        varlen_k=varlen_k,
        blockscaled=blockscaled,
        packed_out=packed_out,
        sfd=SFD is not None,
        sfd_col=SFDCol is not None,
        allow_tma_gather=True,
    ), f"Invalid GemmConfig for plain GEMM call: {config}"
    dynamic_scheduler = dynamic_scheduler or config.is_dynamic_persistent
    dispatch_plan = _gemm_execute(
        A,
        B,
        out,
        C,
        bias=bias,
        alpha=alpha,
        beta=beta,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        add_to_output=add_to_output,
        dynamic_scheduler=dynamic_scheduler,
        config=config,
        rounding_mode=rounding_mode,
        sr_seed=sr_seed,
        concat_layout=concat_layout,
        SFA=SFA,
        SFB=SFB,
        split_k=split_k,
        split_k_mode=split_k_mode,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        SFD=SFD,
        sfd_norm_const=sfd_norm_const,
        SFDCol=SFDCol,
    )
    return config, split_k, dynamic_scheduler, dispatch_plan


def _default_gemm_routing_flags(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    C: Optional[Tensor],
    *,
    swap_ab: bool,
    capacity: int,
    varlen: bool,
    split_k: int,
    batch_idx_permute: Optional[Tensor],
) -> Tuple[bool, bool, bool]:
    """Trace-time relabel flags shared by ``_gemm_execute`` and ``_DefaultGemmMod._call_cache``.

    ``b_kn`` passes B in its native caller orientation ((K, N), (L, K, N), or
    varlen_k (total_K, N)); ``swap_at_trace`` relabels swapped (B, A, out, C)
    at trace time (``a_transposed`` + ``cd_transposed`` — legality of ``swap_ab``
    against varlen/gather/SFD/arch was already enforced by ``config_valid``);
    ``dense_2d`` keeps unbatched operands rank-2 so the kernel appends the
    trivial batch mode.
    """
    sm90_plus = capacity >= 9
    swap_at_trace = swap_ab and sm90_plus and split_k == 1
    b_kn = sm90_plus and not swap_ab
    dense_2d = (
        A.ndim == 2
        and B.ndim == 2
        and out.ndim == 2
        and (C is None or C.ndim == 2)
        and not varlen
        and split_k == 1
        and batch_idx_permute is None
        and sm90_plus
    )
    return b_kn, dense_2d, swap_at_trace


def _gemm_execute(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    C: Optional[Tensor],
    *,
    bias: Optional[Tensor],
    alpha: float | Tensor,
    beta: float | Tensor,
    cu_seqlens_m: Optional[Tensor],
    cu_seqlens_k: Optional[Tensor],
    A_idx: Optional[Tensor],
    batch_idx_permute: Optional[Tensor],
    add_to_output: bool,
    dynamic_scheduler: bool,
    config: GemmConfig,
    rounding_mode: int,
    sr_seed: int | Tensor,
    concat_layout: tuple | None,
    SFA: Optional[Tensor],
    SFB: Optional[Tensor],
    split_k: int,
    split_k_mode: int,
    bs_format_a: Optional[str] = None,
    bs_format_b: Optional[str] = None,
    SFD: Optional[Tensor] = None,
    sfd_norm_const: Optional[float | Tensor] = None,
    SFDCol: Optional[Tensor] = None,
):
    """Transform operands (batch dims, swap_ab, concat) and launch the GEMM.

    All metadata-derived decisions are already resolved here: ``config``,
    ``split_k`` and ``dynamic_scheduler`` are final values and SFs are decoded.
    Returns the dispatch ``GemmEpiPlan`` so ``_DefaultGemmMod._call_cache`` can
    capture it for warm eager replay via ``run_gemm_epi_plan``.
    """
    varlen_m = cu_seqlens_m is not None
    varlen_k = cu_seqlens_k is not None
    varlen = varlen_m or varlen_k
    capacity = get_device_capacity(A.device)[0]
    b_kn, dense_2d, swap_at_trace = _default_gemm_routing_flags(
        A,
        B,
        out,
        C,
        swap_ab=config.swap_ab,
        capacity=capacity,
        varlen=varlen,
        split_k=split_k,
        batch_idx_permute=batch_idx_permute,
    )
    if not b_kn and not swap_at_trace:
        B = B.mT  # (N, K) or (L, N, K) or (N, total_K)
    if not dense_2d:
        if A.ndim == 2 and not varlen:
            A = A.unsqueeze(0)  # (1, M, K)
        if B.ndim == 2 and not varlen_k:
            B = B.unsqueeze(0)  # (1, N, K), or (1, K, N) if b_kn / swap_at_trace
        if C is not None and C.ndim == 2 and not varlen_m:
            C = C.unsqueeze(0)  # (1, M, N)
        if out.ndim == 2 and not varlen_m:
            out = out.unsqueeze(0)
        # Unbatched 5-D SFs must follow their rank-2 operands into batched form.
        if SFA is not None and SFA.ndim == 5 and not varlen:
            SFA = SFA.unsqueeze(0)
        if SFB is not None and SFB.ndim == 5 and not varlen:
            SFB = SFB.unsqueeze(0)
    n_ext = B.shape[-1] if (b_kn or swap_at_trace) else B.shape[-2]
    if varlen_m:
        # If gather_A (A_idx provided), use its length; otherwise use A.shape[0]
        total_m = A_idx.shape[0] if A_idx is not None else A.shape[0]
        out_shape = (total_m, n_ext)
    else:
        if dense_2d:
            out_shape = (A.shape[0], n_ext)
        else:
            batch_size = B.shape[0] if not varlen_k else cu_seqlens_k.shape[0] - 1
            out_shape = (batch_size, A.shape[-2], n_ext)
    # fp4 output is stored packed: the last dim holds N/2 float4_e2m1fn_x2 bytes.
    if out.dtype == torch.float4_e2m1fn_x2:
        out_shape = (*out_shape[:-1], out_shape[-1] // 2)
    assert out.shape == out_shape, f"out shape mismatch: {out.shape} vs {out_shape}"
    tile_count_semaphore = (
        torch.zeros(1, dtype=torch.int32, device=A.device)
        if dynamic_scheduler and capacity <= 9
        else None
    )
    # Map public "bias" concat key to the kernel's broadcast port (strip when bias is None).
    concat_layout = _resolve_bias_concat_key(bias, concat_layout)
    # When swap_ab, A↔B (out/C stay, but .mT flips their strides so the kernel
    # auto-detects the correct non-contiguous dim). Blocked scale factors are
    # per-operand (SFA over M rows, SFB over N rows), so they and the formats
    # swap with their operands.
    swap = config.swap_ab
    host_swap = swap and not swap_at_trace
    A_d = A if not swap else B
    B_d = B if not swap else A
    if swap:
        SFA, SFB = SFB, SFA
        bs_format_a, bs_format_b = bs_format_b, bs_format_a
    out_d = out if not host_swap else out.mT
    C_d = (C if not host_swap else C.mT) if C is not None else None
    rowvec_d = bias if not swap else None
    colvec_d = bias if swap else None
    _swap_map = {"A": "B", "B": "A", "out": "out", "C": "C", "mRowVecBroadcast": "mColVecBroadcast"}
    swapped_concat = (
        tuple(_swap_map.get(k, k) for k in concat_layout)
        if swap and concat_layout
        else concat_layout
    )
    return gemm_dispatch(
        A_d,
        B_d,
        out_d,
        C_d,
        tile_count_semaphore,
        config.tile_m,
        config.tile_n,
        config.cluster_m,
        config.cluster_n,
        config.cluster_k,
        pingpong=config.pingpong,
        persistent=True,
        is_dynamic_persistent=dynamic_scheduler,
        max_swizzle_size=config.max_swizzle_size,
        rowvec_bias=rowvec_d,
        colvec_bias=colvec_d,
        alpha=alpha,
        beta=beta,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        add_to_output=add_to_output,
        rounding_mode=rounding_mode,
        sr_seed=sr_seed,
        use_tma_gather=config.use_tma_gather,
        concat_layout=swapped_concat,
        num_warps=config.num_warps,
        tile_K=config.tile_k,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        split_k=split_k,
        split_k_mode=split_k_mode,
        b_kn=b_kn,
        swap_ab=swap_at_trace,
        SFD=SFD,
        sfd_norm_const=sfd_norm_const,
        SFDCol=SFDCol,
    )


## ── gemm_act / gemm_gated ───────────────────────────────────────────────────
# quack.epilogue.library.linear_act_mod owns canonicalization, plan caching, and
# tuning (incl. varlen/gather, blockscaled, concat_layout, and swap-at-trace
# for the element-mode forms; the gated config space never had swap_ab).
# SR (rounding_mode/sr_seed) is not exposed here; call
# linear_act_mod(..., sr=True).gemm(rounding_mode=...) directly.


def _gemm_act_call(
    A: Tensor,
    B: Tensor,
    preact_out: Optional[Tensor],
    postact_out: Tensor,
    C: Optional[Tensor],
    bias: Optional[Tensor],
    *,
    activation,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,
    SFA: Optional[Tensor] = None,  # decoded (real-dtype) scale factors
    SFB: Optional[Tensor] = None,
    bs_format_a: Optional[str] = None,  # BlockScaledFormat names (see quack.gemm.gemm)
    bs_format_b: Optional[str] = None,
    concat_layout: tuple | None = None,
    dynamic_scheduler: bool,
    alpha: float | Tensor = 1.0,
    tuned: bool,
    config: Optional[GemmConfig] = None,
    m_bins: Optional[tuple[int, ...]] = None,
) -> None:
    from quack.epilogue.library import linear_act_mod

    if concat_layout:
        concat_layout = _resolve_bias_concat_key(bias, concat_layout)
        concat_layout = tuple(sorted(concat_layout)) if concat_layout else None
    has_alpha = scalar_mode(alpha) != 0
    mod = linear_act_mod(activation, gated=activation in gated_to_pytorch_fn_map)
    outs = {"mAuxOut": postact_out}
    store_d = preact_out is not None
    if store_d:
        outs["D"] = preact_out
    operands = {}
    if bias is not None:
        operands["mRowVecBroadcast"] = bias
    if has_alpha:
        operands["alpha"] = alpha
    mod(
        A,
        B,
        C,
        out=outs,
        store_d=store_d,
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        concat_layout=concat_layout,
        m_bins=m_bins,
        split_k=1,
        **operands,
    )


def _resolve_bias_concat_key(bias, concat_layout):
    """Map public ``"bias"`` in ``concat_layout`` to ``"mRowVecBroadcast"`` (or strip if no bias)."""
    if concat_layout and "bias" in concat_layout:
        return tuple(
            "mRowVecBroadcast" if k == "bias" else k
            for k in concat_layout
            if k != "bias" or bias is not None
        )
    return concat_layout


## ── gemm_dact / gemm_dgated ─────────────────────────────────────────────────
# quack.epilogue.library.dact_mod / dgated_mod own canonicalization, plan caching,
# and tuning (incl. varlen/gather and dynamic_scheduler=True, dact's default).
# The colvec reduce comes back finalized via VecReduce.host_finalize.


def _gemm_dact_call(
    A: Tensor,
    B: Tensor,
    PreAct: Tensor,
    dx_out: Tensor,
    postact_out: Tensor,
    *,
    activation,
    colvec_scale: Optional[Tensor] = None,
    colvec_reduce: bool = False,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,
    SFA: Optional[Tensor] = None,  # decoded (real-dtype) scale factors
    SFB: Optional[Tensor] = None,
    bs_format_a: Optional[str] = None,  # BlockScaledFormat names (see quack.gemm.gemm)
    bs_format_b: Optional[str] = None,
    dynamic_scheduler: bool,
    tuned: bool,
    config: Optional[GemmConfig] = None,
    m_bins: Optional[tuple[int, ...]] = None,
) -> Optional[Tensor]:
    """Launch dact/dgated on the epilogue object. Returns the finalized colvec
    reduce (colvec_reduce=True) or None."""
    from quack.epilogue.library import dact_mod, dgated_mod

    mod_fn = dgated_mod if activation in gated_to_pytorch_fn_map else dact_mod
    mod = mod_fn(activation, has_reduce=colvec_reduce)
    operands = {}
    if colvec_scale is not None:
        operands["mColVecBroadcast"] = colvec_scale
    res = mod(
        A,
        B,
        PreAct,
        out={"D": dx_out, "mAuxOut": postact_out},
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        m_bins=m_bins,
        split_k=1,
        **operands,
    )
    return res.get("mColVecReduce")


def _gemm_out_shape(
    A: Tensor,
    B: Tensor,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,
) -> tuple:
    if cu_seqlens_m is not None:
        return ((A_idx.shape[0] if A_idx is not None else A.shape[0]), B.shape[-1])
    if cu_seqlens_k is not None:
        return (cu_seqlens_k.shape[0] - 1, A.shape[0], B.shape[-1])
    if A.ndim == 2:
        return (A.shape[0], B.shape[-1])
    return (A.shape[0], A.shape[-2], B.shape[-1])


class _DefaultGemmMod(GemmMod):
    """``GemmMod`` adapter for ``GemmDefaultEpiMixin`` (``gemm``, ``gemm_add``,
    ``gemm_add_inplace``, and quantized-output ``gemm``), unifying eager plan
    caching, bucketed ``m_bins`` resolution, and ``torch.compile`` custom-op
    dispatch onto ``quack.gemm_runtime``."""

    mode = "element"
    swap_at_trace = False
    supports_split_k = True
    outputs = ()
    optional_outputs = frozenset()
    sinks = {}
    optional_sinks = frozenset()
    ops = {
        "bias": RowVecLoad("bias"),
        "alpha": Scalar("alpha", neutral=1.0),
        "beta": Scalar("beta", neutral=1.0),
    }
    extra_ops = (
        Scalar("sr_seed", dtype=Int32),
        BlockScaleFactorStore("mSFD"),
        Scalar("sfd_norm_const", neutral=1.0),
        BlockScaleFactorStore("mSFDCol", direction="col"),
    )
    _PROCESS_LOCAL_CACHES = ("_call_cache",)

    def __init__(self):
        self._identify(("builtin", "GemmDefaultEpiMixin"))
        self._ident = f"default_gemm_{self.semantic_digest[:16]}"
        self._call_cache = BoundedPlanCache()

    def _module_locator(self):
        return ("quack.gemm_interface", "_DEFAULT_GEMM_MOD")

    def _lead_shape(self, A, cu_seqlens_m, A_idx, cu_seqlens_k=None):
        if cu_seqlens_m is not None:
            return ((A_idx.shape[0] if A_idx is not None else A.shape[0]),)
        if cu_seqlens_k is not None:
            return (cu_seqlens_k.shape[0] - 1, A.shape[0])
        return tuple(A.shape[:-1])

    def _alloc_outputs(
        self,
        out,
        A,
        B,
        C,
        store_d,
        out_dtype,
        cu_seqlens_m,
        A_idx,
        n_override=None,
        active_outputs=None,
        cu_seqlens_k=None,
    ):
        out = dict(out) if out else {}
        if store_d and out.get("D") is None:
            lead = self._lead_shape(A, cu_seqlens_m, A_idx, cu_seqlens_k=cu_seqlens_k)
            n = B.shape[-1] if n_override is None else n_override
            dt = out_dtype if out_dtype is not None else A.dtype
            d_n = n // 2 if dt == torch.float4_e2m1fn_x2 else n
            out["D"] = torch.empty((*lead, d_n), dtype=dt, device=A.device)
        return out

    def _autotune_synthetic(
        self,
        A_syn,
        B_syn,
        D_syn,
        C_syn,
        *,
        epi_args,
        dynamic_scheduler=False,
        concat_layout=None,
        add_to_output=False,
        rounding_mode=RoundingMode.RN,
        split_k=1,
        split_k_mode=SplitKMode.SERIAL,
        **_unused,
    ):
        kwargs = dict(
            C=C_syn,
            bias=epi_args.get("bias"),
            alpha=epi_args.get("alpha", 1.0),
            beta=epi_args.get("beta", 1.0),
            add_to_output=add_to_output,
            dynamic_scheduler=dynamic_scheduler,
            rounding_mode=rounding_mode,
            sr_seed=epi_args.get("sr_seed", 0),
            concat_layout=concat_layout,
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
        cfg = gemm_tuned.resolve((A_syn, B_syn, D_syn), kwargs).kwargs["config"]
        if cfg is None:
            # Eager execution accepts config=None, but a bucket needs a concrete
            # tile. Let the synthetic caller select and cache its default.
            raise TuningUnavailable("using plain GEMM heuristic")
        return cfg, cfg.split_k if split_k is None else split_k

    def _default_launch_config(self, A, B, C, operands, varlen_m: bool, cap: int):
        """The config of a call that gives none (``tuned=False``), from concrete shapes."""
        cfg = None
        if not varlen_m and C is None and operands.get("bias") is None:
            cfg = _nvmmh_query_const(
                int(A.shape[-2]),
                int(B.shape[-1]),
                int(A.shape[-1]),
                str(A.dtype).split(".")[-1],
                int(cap),
            )
        if cfg is None:
            cfg = select_valid_config(
                self,
                A.device,
                A.shape[-2],
                B.shape[-1],
                A=A,
                B=B,
                varlen_m=varlen_m,
                operands=operands,
                device_capacity=cap,
            )
        return cfg

    def _build_launch_plan(
        self,
        A_syn,
        B_syn,
        D_syn,
        C_syn,
        *,
        cfg,
        epi_args,
        cu_seqlens_m=None,
        dynamic_scheduler: bool = False,
    ):
        from quack.gemm import _build_gemm_plan

        cap = get_device_capacity(A_syn.device)[0]
        varlen_m = cu_seqlens_m is not None
        bias = epi_args.get("bias")
        if bias is not None:
            n, batch = B_syn.shape[-1], B_syn.shape[0] if B_syn.ndim == 3 else 1
            if tuple(bias.shape) not in ((n,), (batch, n)):
                raise ValueError(
                    f"bias must have shape ({n},) or ({batch}, {n}), got {tuple(bias.shape)}"
                )
        if not config_valid(
            cfg,
            device_capacity=cap,
            varlen_m=varlen_m,
            packed_out=has_packed_fp4_out((D_syn,)),
        ):
            raise ValueError(f"Invalid GemmConfig for plain GEMM call: {cfg}")
        swap = bool(cfg.swap_ab)
        dyn = bool(dynamic_scheduler or cfg.is_dynamic_persistent)
        plan = _build_gemm_plan(
            B_syn if swap else A_syn,
            A_syn if swap else B_syn,
            D_syn,
            C_syn,
            tile_count_semaphore=None,
            tile_M=cfg.tile_m,
            tile_N=cfg.tile_n,
            cluster_M=cfg.cluster_m,
            cluster_N=cfg.cluster_n,
            cluster_K=cfg.cluster_k,
            tile_K=cfg.tile_k,
            pingpong=cfg.pingpong,
            persistent=True,
            is_dynamic_persistent=dyn,
            max_swizzle_size=cfg.max_swizzle_size,
            rowvec_bias=None if swap else epi_args.get("bias"),
            colvec_bias=epi_args.get("bias") if swap else None,
            alpha=epi_args.get("alpha", 1.0),
            beta=epi_args.get("beta", 1.0),
            sr_seed=None,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=None,
            A_idx=None,
            batch_idx_permute=None,
            add_to_output=False,
            rounding_mode=RoundingMode.RN,
            use_tma_gather=cfg.use_tma_gather,
            concat_layout=(),
            num_warps=cfg.num_warps,
            SFA=None,
            SFB=None,
            split_k=1,
            split_k_mode=SplitKMode.SERIAL,
            b_kn=not swap,
            swap_ab=swap,
        )
        return plan, {"mRowVecBroadcast": "bias", "mColVecBroadcast": "bias"}

    @torch.compiler.disable
    def _run_eager(
        self,
        A,
        B,
        C,
        *,
        out,
        out_dtype,
        config,
        tuned,
        dynamic_scheduler,
        concat_layout,
        cu_seqlens_m,
        cu_seqlens_k,
        A_idx,
        batch_idx_permute,
        SFA,
        SFB,
        bs_format_a,
        bs_format_b,
        rounding_mode,
        add_to_output,
        m_bins,
        split_k,
        split_k_mode,
        operands,
    ):
        D_in = out.get("D") if out else None
        bias = operands.get("bias")
        alpha = operands.get("alpha", 1.0)
        beta = operands.get("beta", 1.0)
        sr_seed = operands.get("sr_seed", 0)
        SFD = operands.get("mSFD")
        SFDCol = operands.get("mSFDCol")
        sfd_norm_const = operands.get("sfd_norm_const")
        if isinstance(sfd_norm_const, float) and sfd_norm_const == 1.0:
            sfd_norm_const = None
        if SFD is not None and SFD.ndim == 5:
            SFD = SFD.unsqueeze(0)
        if SFDCol is not None and SFDCol.ndim == 5:
            SFDCol = SFDCol.unsqueeze(0)

        varlen_m = cu_seqlens_m is not None
        varlen_k = cu_seqlens_k is not None
        varlen = varlen_m or varlen_k
        ck = None
        if m_bins is None:
            ck = (
                A.device,
                tensor_key(A),
                tensor_key(B),
                tensor_key(C),
                tensor_key(D_in),
                bool(C is not None and D_in is not None and C is D_in),
                add_to_output,
                tensor_key(bias),
                tensor_key(cu_seqlens_m),
                tensor_key(cu_seqlens_k),
                tensor_key(A_idx),
                tensor_key(batch_idx_permute),
                tensor_key(SFA),
                tensor_key(SFB),
                bs_format_a,
                bs_format_b,
                tensor_key(SFD),
                tensor_key(SFDCol),
                0 if sfd_norm_const is None else scalar_mode(sfd_norm_const),
                out_dtype,
                tuned,
                config,
                dynamic_scheduler,
                int(rounding_mode),
                split_k,
                split_k_mode,
                scalar_mode(alpha),
                scalar_mode(beta),
                isinstance(sr_seed, Tensor),
                tuple(sorted(concat_layout)) if concat_layout else (),
            )
            entry = self._call_cache.get(ck)
            if entry is not None:
                (
                    dplan,
                    out_shape_c,
                    out_dtype_c,
                    b_kn_c,
                    dense_2d_c,
                    swap_c,
                    swap_at_trace_c,
                    sem_dyn,
                ) = entry
                D = (
                    D_in
                    if D_in is not None
                    else torch.empty(out_shape_c, dtype=out_dtype_c, device=A.device)
                )
                A_w = A
                B_w = B if (b_kn_c or swap_at_trace_c) else B.mT
                D_w = D
                C_w = C
                SFA_w, SFB_w = SFA, SFB
                if not dense_2d_c:
                    if A_w.ndim == 2 and not varlen:
                        A_w = A_w.unsqueeze(0)
                    if B_w.ndim == 2 and not varlen_k:
                        B_w = B_w.unsqueeze(0)
                    if D_w.ndim == 2 and not varlen_m:
                        D_w = D_w.unsqueeze(0)
                    if C_w is not None and C_w.ndim == 2 and not varlen_m:
                        C_w = C_w.unsqueeze(0)
                    if SFA_w is not None and SFA_w.ndim == 5 and not varlen:
                        SFA_w = SFA_w.unsqueeze(0)
                    if SFB_w is not None and SFB_w.ndim == 5 and not varlen:
                        SFB_w = SFB_w.unsqueeze(0)
                sem = torch.zeros(1, dtype=torch.int32, device=A.device) if sem_dyn else None
                host_swap_c = swap_c and not swap_at_trace_c
                epi_values = (
                    None
                    if dplan.epi_static is not None and not dplan.staged_split_k
                    else {
                        "alpha": alpha,
                        "beta": beta,
                        "mRowVecBroadcast": None if swap_c else bias,
                        "mColVecBroadcast": bias if swap_c else None,
                        "sr_seed": sr_seed,
                        "mSFD": SFD,
                        "sfd_norm_const": sfd_norm_const,
                        "mSFDCol": SFDCol,
                    }
                )
                run_gemm_epi_plan(
                    dplan,
                    B_w if swap_c else A_w,
                    A_w if swap_c else B_w,
                    D_w.mT if host_swap_c else D_w,
                    (C_w.mT if host_swap_c else C_w) if C_w is not None else None,
                    epi_values,
                    tile_count_semaphore=sem,
                    cu_seqlens_m=cu_seqlens_m,
                    cu_seqlens_k=cu_seqlens_k,
                    A_idx=A_idx,
                    batch_idx_permute=batch_idx_permute,
                    SFA=SFB_w if swap_c else SFA_w,
                    SFB=SFA_w if swap_c else SFB_w,
                )
                return {"D": D}

        D = (
            D_in
            if D_in is not None
            else self._alloc_outputs(
                None, A, B, C, True, out_dtype, cu_seqlens_m, A_idx, cu_seqlens_k=cu_seqlens_k
            )["D"]
        )
        if config is None and tuned and m_bins is not None:
            mut_names = tuple(k for k in ("mSFD", "mSFDCol") if operands.get(k) is not None)
            config, split_k = resolve_bucketed_config(
                self,
                A,
                B,
                C,
                out={"D": D},
                out_dtype=D.dtype,
                store_d=True,
                tuned=True,
                dynamic_scheduler=dynamic_scheduler,
                concat_layout=concat_layout,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                batch_idx_permute=batch_idx_permute,
                SFA=SFA,
                rounding_mode=rounding_mode,
                operands=operands,
                add_to_output=add_to_output,
                m_bins=m_bins,
                mut_op_names=mut_names,
                split_k=split_k,
                split_k_mode=split_k_mode,
                bucket_nk=False,
            )
            tuned = False

        run_fn = gemm_tuned if (tuned and config is None) else gemm_tuned.fn
        extra = {} if (tuned and config is None) else {"config": config}
        cfg_res, sk_res, dyn_res, dplan = run_fn(
            A,
            B,
            D,
            C=C,
            bias=bias,
            alpha=alpha,
            beta=beta,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
            add_to_output=add_to_output,
            dynamic_scheduler=dynamic_scheduler,
            rounding_mode=rounding_mode,
            sr_seed=sr_seed,
            concat_layout=concat_layout,
            SFA=SFA,
            SFB=SFB,
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
            split_k=split_k,
            split_k_mode=split_k_mode,
            SFD=SFD,
            sfd_norm_const=sfd_norm_const,
            SFDCol=SFDCol,
            **extra,
        )
        if ck is not None:
            cap = get_device_capacity(A.device)[0]
            b_kn_c, dense_2d_c, swap_at_trace_c = _default_gemm_routing_flags(
                A,
                B,
                D,
                C,
                swap_ab=cfg_res.swap_ab,
                capacity=cap,
                varlen=varlen,
                split_k=sk_res,
                batch_idx_permute=batch_idx_permute,
            )
            self._call_cache[ck] = (
                dplan,
                tuple(D.shape),
                D.dtype,
                b_kn_c,
                dense_2d_c,
                cfg_res.swap_ab,
                swap_at_trace_c,
                dyn_res and cap <= 9,
            )
        return {"D": D}

    def __call__(
        self,
        A,
        B,
        C=None,
        *,
        out=None,
        out_dtype=None,
        store_d=True,
        config=None,
        tuned=True,
        dynamic_scheduler=False,
        concat_layout=None,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        batch_idx_permute=None,
        SFA=None,
        SFB=None,
        bs_format_a=None,
        bs_format_b=None,
        rounding_mode=RoundingMode.RN,
        transform_a=None,
        transform_sf=None,
        transform_operands=None,
        add_to_output=False,
        m_bins=None,
        split_k=1,
        split_k_mode=SplitKMode.SERIAL,
        **operands,
    ):
        if torch.compiler.is_compiling():
            D_in = out.get("D") if out else None
            if D_in is not None:
                exp = _gemm_out_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx)
                if D_in.dtype == torch.float4_e2m1fn_x2:
                    exp = (*exp[:-1], exp[-1] // 2)
                assert D_in.ndim == len(exp), f"out shape mismatch: {D_in.shape} vs {exp}"
                for a_d, e_d in zip(D_in.shape, exp):
                    torch._check(a_d == e_d)
            return compile_call(
                self,
                A,
                B,
                C,
                out=out,
                out_dtype=out_dtype,
                store_d=store_d,
                config=config,
                tuned=tuned,
                dynamic_scheduler=dynamic_scheduler,
                concat_layout=concat_layout,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                batch_idx_permute=batch_idx_permute,
                SFA=SFA,
                SFB=SFB,
                bs_format_a=bs_format_a,
                bs_format_b=bs_format_b,
                rounding_mode=rounding_mode,
                operands=operands,
                add_to_output=add_to_output,
                m_bins=m_bins,
                split_k=split_k,
                split_k_mode=split_k_mode,
            )
        return self._run_eager(
            A,
            B,
            C,
            out=out,
            out_dtype=out_dtype,
            config=config,
            tuned=tuned,
            dynamic_scheduler=dynamic_scheduler,
            concat_layout=concat_layout,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
            SFA=SFA,
            SFB=SFB,
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
            rounding_mode=rounding_mode,
            add_to_output=add_to_output,
            m_bins=m_bins,
            split_k=split_k,
            split_k_mode=split_k_mode,
            operands=operands,
        )


_DEFAULT_GEMM_MOD = _DefaultGemmMod()


def gemm(
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k or (whatever, K) if gather_A with varlen_m or (M, whatever) if gather_A with varlen_k
    # For blockscaled (MXFP8/MXFP4/NVFP4/MXFP6): a BlockScaledOperand container
    # carrying the blocked (rm, rk, 32, 4, 4) / (L, rm, rk, 32, 4, 4) scale factors.
    A: Tensor | BlockScaledOperand | TransformedOperand,
    B: Tensor
    | BlockScaledOperand
    | PackedWeight,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    # (M, N) or (L, M, N) or (total_M, N) if varlen_m; a BlockScaledOperand
    # container for a quantized output (matching the out_dtype format).
    out: Optional[Tensor | BlockScaledOperand] = None,
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    alpha: float | Tensor = 1.0,
    # A BlockScaledFormat (or its name) requests a quantized (blockscaled) output:
    # the kernel writes fp8/fp4 values plus blocked scale factors (SF-generation
    # epilogue) and the call returns a BlockScaledOperand.
    out_dtype: Optional[torch.dtype | BlockScaledFormat | str] = None,
    # Quantized output only. out_quant_dim: which logical dim the SF vectors run
    # along — -1 (default: along N, the next GEMM's contraction dim) or -2 (along
    # M, for backward consumers contracting over this output's M; fp8 only,
    # values stay (M, N) n-major). out_transposed (with out_quant_dim=-2):
    # return D^T instead — a (N, M) / (L, N, M) row-quantized BlockScaledOperand
    # (quant_dim -1 in its own frame) whose values are contiguous along the
    # consumer's K = this GEMM's M, i.e. a directly loadable k-major operand
    # for the backward GEMM. Implemented as the swapped GEMM D^T = B^T A^T
    # riding the ordinary row-direction path, so it is fp4-capable (nvfp4/mxfp4
    # pack along M) and pays no cross-warp exchange on SM120.
    out_quant_dim: int = -1,
    out_transposed: bool = False,
    # out_per_tensor_scale: NVFP4 second-level scale — dequant = q * sf * scale;
    # its reciprocal is folded into the stored scale factors.
    out_per_tensor_scale: Optional[float | Tensor] = None,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) indices for gather_A when varlen
    batch_idx_permute: Optional[Tensor] = None,  # (L,) permutation of batch indices for scheduler
    dynamic_scheduler: bool = False,
    tuned: bool = True,
    rounding_mode: int = RoundingMode.RN,
    sr_seed: int | Tensor = 0,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
    split_k: Optional[int] = 1,  # K-dim CTAs per tile; None = let the autotuner choose
    split_k_mode: int = SplitKMode.SERIAL,  # SERIAL/SEPARATE deterministic; PARALLEL fastest (arrival-order)
    config: Optional[GemmConfig] = None,
    m_bins: Optional[tuple[int, ...]] = None,
) -> Tensor | BlockScaledOperand:
    """GEMM with optional output tensor and tuning control."""
    if isinstance(A, TransformedOperand) or isinstance(B, PackedWeight):
        if (
            cu_seqlens_m is not None
            or cu_seqlens_k is not None
            or A_idx is not None
            or batch_idx_permute is not None
            or concat_layout is not None
            or out_transposed
            or out_per_tensor_scale is not None
            or _resolve_blockscaled_out(out_dtype) is not None
            or isinstance(out, BlockScaledOperand)
            or (split_k not in (1, None) and split_k_mode == SplitKMode.SEPARATE)
        ):
            raise NotImplementedError(
                "TransformedOperand / PackedWeight in gemm() supports plain dense GEMM "
                "(with SERIAL/PARALLEL split_k) only"
            )
        from quack.epilogue.library import linear_d_mod

        a_t = A.data if isinstance(A, TransformedOperand) else A
        n_logical = (
            (B.n_out if B.n_out is not None else B.mod.padded_n(B.blob))
            if isinstance(B, PackedWeight)
            else B.shape[-1]
        )
        dt_out = (
            out.dtype if out is not None else (out_dtype if out_dtype is not None else a_t.dtype)
        )
        alloc_shape = _fp4_storage_shape((*a_t.shape[:-1], n_logical), dt_out)
        if a_t.shape[-2] == 0 or n_logical == 0:
            return (
                out
                if out is not None
                else torch.empty(alloc_shape, dtype=dt_out, device=a_t.device)
            )
        if a_t.shape[-1] == 0:
            if out is None:
                out = torch.empty(alloc_shape, dtype=dt_out, device=a_t.device)
            _empty_k_matmul_into(out, bias=bias)
            return out

        has_alpha = scalar_mode(alpha) != 0
        mod = linear_d_mod(sr=rounding_mode == RoundingMode.RS)
        operands = {}
        if bias is not None:
            operands["mRowVecBroadcast"] = bias
        if has_alpha:
            operands["alpha"] = alpha
        if rounding_mode == RoundingMode.RS:
            operands["sr_seed"] = sr_seed
        res = mod(
            A,
            B,
            None,
            out=None if out is None else {"D": out},
            out_dtype=out_dtype,
            store_d=True,
            config=config,
            tuned=tuned,
            dynamic_scheduler=dynamic_scheduler,
            rounding_mode=rounding_mode,
            m_bins=m_bins,
            split_k=split_k,
            split_k_mode=split_k_mode,
            **operands,
        )
        return res["D"]

    fmt_d = _resolve_blockscaled_out(out_dtype)
    if fmt_d is not None and out_transposed:
        # D^T quantized along its rows = col-direction quantization of D with
        # values contiguous along M: run the swapped GEMM (operand .mT views,
        # no data movement) through the ordinary row-direction path. The kernel
        # sees its native n-major D — the only orientation in which "SFD under
        # swap_ab" is coherent, with no kernel-side swap plumbing needed.
        assert out_quant_dim == -2, "out_transposed requires out_quant_dim=-2"
        assert bias is None, "out_transposed quantized output does not support bias yet"
        assert cu_seqlens_m is None and A_idx is None, (
            "out_transposed quantized output does not support varlen_m/gather"
        )
        assert batch_idx_permute is None
        swapped_concat = None
        if concat_layout:
            if "out" in concat_layout:
                raise ValueError("quantized output does not support concat_layout on 'out'")
            _swap = {"A": "B", "B": "A"}
            swapped_concat = tuple(_swap.get(k, k) for k in concat_layout)
        return gemm(
            B.mT,
            A.mT,
            out=out,
            alpha=alpha,
            out_dtype=out_dtype,
            out_quant_dim=-1,
            out_per_tensor_scale=out_per_tensor_scale,
            cu_seqlens_k=cu_seqlens_k,
            dynamic_scheduler=dynamic_scheduler,
            tuned=tuned,
            config=config,
            m_bins=m_bins,
            rounding_mode=rounding_mode,
            sr_seed=sr_seed,
            concat_layout=swapped_concat,
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
    assert not out_transposed, "out_transposed requires a blockscaled out_dtype"
    opA, opB = _unpack_operand(A), _unpack_operand(B)
    A, B = opA.data, opB.data
    SFA, SFB, bs_format_a, bs_format_b = _prep_blockscaled(opA, opB)
    alpha = _fold_per_tensor_scales(alpha, opA, opB)
    if SFA is not None:
        SFA, SFB = _sf_batch_canonicalize(
            SFA, SFB, A.ndim == 3 or cu_seqlens_m is not None or cu_seqlens_k is not None
        )

    out_shape = _gemm_out_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx)
    if fmt_d is not None:
        assert out_quant_dim in (-1, -2), f"out_quant_dim must be -1 or -2, got {out_quant_dim}"
        assert split_k in (1, None), "quantized output does not support split_k yet"
        split_k = 1
        out_sf = None
        if isinstance(out, BlockScaledOperand):
            assert out.format == fmt_d, (
                f"out container format {out.format.name} != out_dtype {fmt_d.name}"
            )
            # A wrong-direction container has a differently-shaped SF buffer; the
            # kernel derives its store bounds from that shape, so this would
            # silently truncate/corrupt instead of erroring later.
            assert out.quant_dim == out_quant_dim, (
                f"out container quant_dim {out.quant_dim} != out_quant_dim {out_quant_dim}"
            )
            out_sf, out = out.scale, out.qdata
        elif out is None:
            num_varlen_batches = cu_seqlens_m.shape[0] - 1 if cu_seqlens_m is not None else None
            if out_quant_dim == -1:
                out, out_sf = _alloc_blockscaled_out(
                    out_shape, fmt_d, A.device, num_varlen_batches=num_varlen_batches
                )
            else:
                out, out_sf = _alloc_blockscaled_out_col(
                    out_shape, fmt_d, A.device, num_varlen_batches=num_varlen_batches
                )
        assert out_sf is not None, (
            "quantized output requires out as a BlockScaledOperand (or out=None to allocate)"
        )
        pts = None
        sfd_norm_const = None
        if out_per_tensor_scale is not None:
            assert fmt_d.has_per_tensor_scale, f"{fmt_d.name} does not take out_per_tensor_scale"
            if isinstance(out_per_tensor_scale, Tensor):
                pts = out_per_tensor_scale.float().reshape(1)
                sfd_norm_const = pts.reciprocal()
            else:
                pts = torch.full(
                    (1,), float(out_per_tensor_scale), dtype=torch.float32, device=out.device
                )
                sfd_norm_const = 1.0 / out_per_tensor_scale
        out_op = BlockScaledOperand(
            qdata=out, scale=out_sf, format=fmt_d, per_tensor_scale=pts, quant_dim=out_quant_dim
        )
        if out.numel() == 0:
            return out_op
        assert A.numel() != 0 and B.numel() != 0, "quantized output does not support K == 0"
        operands = {
            "alpha": alpha,
            "mSFD" if out_quant_dim == -1 else "mSFDCol": out_sf,
        }
        if bias is not None:
            operands["bias"] = bias
        if sfd_norm_const is not None:
            operands["sfd_norm_const"] = sfd_norm_const
        if rounding_mode == RoundingMode.RS or isinstance(sr_seed, Tensor):
            operands["sr_seed"] = sr_seed
        _DEFAULT_GEMM_MOD(
            A,
            B,
            None,
            out={"D": out},
            out_dtype=out.dtype,
            config=config,
            tuned=tuned,
            dynamic_scheduler=dynamic_scheduler,
            concat_layout=concat_layout,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
            SFA=SFA,
            SFB=SFB,
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
            rounding_mode=rounding_mode,
            m_bins=m_bins,
            **operands,
        )
        return out_op

    assert out_per_tensor_scale is None, "out_per_tensor_scale requires a blockscaled out_dtype"
    assert not isinstance(out, BlockScaledOperand), (
        "a BlockScaledOperand out requires a blockscaled out_dtype"
    )
    eff_out_dtype = (
        out.dtype
        if out is not None
        else (
            out_dtype if out_dtype is not None else (torch.bfloat16 if SFA is not None else A.dtype)
        )
    )
    alloc_shape = _fp4_storage_shape(out_shape, eff_out_dtype)
    if (out.numel() == 0) if out is not None else any(d == 0 for d in out_shape):
        return (
            out
            if out is not None
            else torch.empty(alloc_shape, dtype=eff_out_dtype, device=A.device)
        )
    if A.numel() == 0 or B.numel() == 0:
        if out is None:
            out = torch.empty(alloc_shape, dtype=eff_out_dtype, device=A.device)
        _empty_k_matmul_into(out, bias=bias, cu_seqlens_m=cu_seqlens_m, concat_layout=concat_layout)
        return out

    operands = {}
    if scalar_mode(alpha) != 0:
        operands["alpha"] = alpha
    if bias is not None:
        operands["bias"] = bias
    if rounding_mode == RoundingMode.RS or isinstance(sr_seed, Tensor):
        operands["sr_seed"] = sr_seed
    res = _DEFAULT_GEMM_MOD(
        A,
        B,
        None,
        out=None if out is None else {"D": out},
        out_dtype=eff_out_dtype,
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        concat_layout=concat_layout,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        rounding_mode=rounding_mode,
        m_bins=m_bins,
        split_k=split_k,
        split_k_mode=split_k_mode,
        **operands,
    )
    return res["D"]


def gemm_ref(
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k or (whatever, K) if gather_A with varlen_m or (M, whatever) if gather_A with varlen_k
    A: Tensor,
    B: Tensor,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    out: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    alpha: float | Tensor = 1.0,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) indices for gather_A when varlen
    out_dtype: Optional[torch.dtype] = None,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
) -> Tensor:
    """Reference implementation for GEMM with pre-allocated output."""
    # The out_dtype argument requires torch >= 2.8
    out_dtype = A.dtype if out_dtype is None else out_dtype
    if concat_layout:
        if "A" in concat_layout:
            A = _concat_interleave(A)
        if "B" in concat_layout:
            B = _concat_interleave(B)
        if "bias" in concat_layout and bias is not None:
            bias = _concat_interleave_bias(bias)
    if cu_seqlens_m is None and cu_seqlens_k is None:
        fn = torch.bmm if A.ndim == 3 else torch.mm
        out = fn(A, B, out_dtype=out_dtype, out=out)
        if not isinstance(alpha, float) or alpha != 1.0:
            out *= alpha
        if bias is not None:
            out += _broadcast_bias(bias, out.ndim)
    elif cu_seqlens_m is not None:
        # Handle varlen_m case
        if out is None:
            # When gather_A (A_idx provided), output size is determined by A_idx length
            total_m = A_idx.shape[0] if A_idx is not None else A.shape[0]
            out = torch.empty((total_m, B.shape[-1]), dtype=out_dtype, device=A.device)
        for i in range(cu_seqlens_m.shape[0] - 1):
            A_slice = (
                A[A_idx[cu_seqlens_m[i] : cu_seqlens_m[i + 1]]]
                if A_idx is not None
                else A[cu_seqlens_m[i] : cu_seqlens_m[i + 1]]
            )
            torch.mm(A_slice, B[i], out=out[cu_seqlens_m[i] : cu_seqlens_m[i + 1]])
            if not isinstance(alpha, float) or alpha != 1.0:
                out[cu_seqlens_m[i] : cu_seqlens_m[i + 1]] *= alpha
            if bias is not None:
                out[cu_seqlens_m[i] : cu_seqlens_m[i + 1]] += bias if bias.ndim == 1 else bias[i]
    else:  # cu_seqlens_k is not None
        L = cu_seqlens_k.shape[0] - 1
        if out is None:
            out = torch.empty((L, A.shape[0], B.shape[1]), dtype=out_dtype, device=A.device)
        for i in range(L):
            A_slice = (
                A[:, A_idx[cu_seqlens_k[i] : cu_seqlens_k[i + 1]]]
                if A_idx is not None
                else A[:, cu_seqlens_k[i] : cu_seqlens_k[i + 1]]
            )
            torch.mm(A_slice, B[cu_seqlens_k[i] : cu_seqlens_k[i + 1], :], out=out[i])
        if not isinstance(alpha, float) or alpha != 1.0:
            out *= alpha
        if bias is not None:
            out += _broadcast_bias(bias, out.ndim)
    if concat_layout and "out" in concat_layout:
        # out is n-major (ref allocates contiguous). Split rows (non-contiguous dim).
        out = torch.cat([out[..., ::2, :], out[..., 1::2, :]], dim=-2)
    return out


def gemm_blockscaled_ref(
    A: BlockScaledOperand,  # (M, K) or (L, M, K) logical view
    B: BlockScaledOperand,  # (K, N) or (L, K, N) logical view, K-contig qdata
    alpha: float | Tensor = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize-and-matmul reference for blockscaled GEMM."""
    from quack.blockscaled.utils import dequant_operand, unpack_scale_blocked_to_2d

    opA, opB = _unpack_operand(A), _unpack_operand(B)
    A, B = opA.data, opB.data
    assert opA.fmt is not None and opB.fmt is not None, (
        "gemm_blockscaled_ref requires blockscaled A and B"
    )
    mma_kind_for_pair(opA.fmt, opB.fmt)  # legality; mixed MX pairs are fine
    assert opA.fmt.sf_vec_size == opB.fmt.sf_vec_size
    # unpack_scale_blocked_to_2d wants the batched 6-D form
    SFA = opA.sf.unsqueeze(0) if opA.sf.ndim == 5 else opA.sf
    SFB = opB.sf.unsqueeze(0) if opB.sf.ndim == 5 else opB.sf
    sf_vec = opA.fmt.sf_vec_size
    batched = A.ndim == 3
    a3 = A if batched else A.unsqueeze(0)  # (l, m, k_storage)
    b3 = (B if batched else B.unsqueeze(0)).mT  # (l, n, k_storage)
    a_val = dequant_operand(a3, opA.fmt)  # (l, m, k) fp32
    b_val = dequant_operand(b3, opB.fmt)
    l, m, k = a_val.shape
    n = b_val.shape[1]
    sfa = unpack_scale_blocked_to_2d(SFA, m, k // sf_vec).float()
    sfb = unpack_scale_blocked_to_2d(SFB, n, k // sf_vec).float()
    a_dq = a_val * sfa.repeat_interleave(sf_vec, dim=-1)
    b_dq = b_val * sfb.repeat_interleave(sf_vec, dim=-1)
    out = torch.einsum("lmk,lnk->lmn", a_dq, b_dq)
    for scale in (opA.per_tensor_scale, opB.per_tensor_scale):  # NVFP4 per-tensor scales
        if scale is not None:
            out = out * scale
    if not (isinstance(alpha, float) and alpha == 1.0):
        out = out * alpha
    out = out.to(out_dtype)
    return out if batched else out.squeeze(0)


def gemm_add(
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k or (whatever, K) if gather_A with varlen_m or (M, whatever) if gather_A with varlen_k
    # For blockscaled: a BlockScaledOperand container - see gemm().
    A: Tensor | BlockScaledOperand,
    B: Tensor | BlockScaledOperand,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    C: Tensor,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m or (L, M, N) if varlen_k
    out: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    bias: Optional[Tensor] = None,  # (N,) or (L, N); rides the epilogue alongside C
    alpha: float | Tensor = 1.0,
    beta: float | Tensor = 1.0,
    out_dtype: Optional[torch.dtype | BlockScaledFormat | str] = None,  # format: see gemm()
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) indices for gather_A when varlen
    batch_idx_permute: Optional[Tensor] = None,  # (L,) permutation of batch indices for scheduler
    dynamic_scheduler: bool = False,
    tuned: bool = True,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
    split_k: Optional[int] = 1,  # K-dim CTAs per tile; None = let the autotuner choose
    split_k_mode: int = SplitKMode.SERIAL,  # SERIAL/SEPARATE deterministic; PARALLEL fastest (arrival-order)
    config: Optional[GemmConfig] = None,
    m_bins: Optional[tuple[int, ...]] = None,
) -> Tensor:
    """GEMM with addition and optional output tensor:
    D = alpha * A @ B + beta * C [+ bias].

    C and bias are independent epilogue terms (the kernel entry takes both), so
    a residual add and a bias can fuse into one launch.

    With ``SplitKMode.SEPARATE``, ``bias`` must not overlap ``out``. In-place
    addition (``C is out``) is supported, but other overlapping views such as
    ``C=out.mT`` can race with output writes. Clone such views before calling.
    """
    _reserve_blockscaled_out(out_dtype)
    opA, opB = _unpack_operand(A), _unpack_operand(B)
    A, B = opA.data, opB.data
    SFA, SFB, bs_format_a, bs_format_b = _prep_blockscaled(opA, opB)
    alpha = _fold_per_tensor_scales(alpha, opA, opB)
    if SFA is not None:
        SFA, SFB = _sf_batch_canonicalize(
            SFA, SFB, A.ndim == 3 or cu_seqlens_m is not None or cu_seqlens_k is not None
        )
    out_shape = _gemm_out_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx)
    eff_out_dtype = (
        out.dtype
        if out is not None
        else (
            out_dtype if out_dtype is not None else (torch.bfloat16 if SFA is not None else A.dtype)
        )
    )
    add_to_output = (
        out is not None
        and C is out
        and isinstance(beta, float)
        and beta == 1.0
        and eff_out_dtype in (torch.float32, torch.bfloat16, torch.float16)
        and _same_c_out_concat(concat_layout)
    )
    alloc_shape = _fp4_storage_shape(out_shape, eff_out_dtype)
    if (out.numel() == 0) if out is not None else any(d == 0 for d in out_shape):
        return (
            out
            if out is not None
            else torch.empty(alloc_shape, dtype=eff_out_dtype, device=A.device)
        )
    if A.numel() == 0 or B.numel() == 0:
        if out is None:
            out = torch.empty(alloc_shape, dtype=eff_out_dtype, device=A.device)
        _empty_k_matmul_into(
            out,
            C=C,
            beta=beta,
            bias=bias,
            cu_seqlens_m=cu_seqlens_m,
            concat_layout=concat_layout,
        )
        return out

    operands = {}
    if scalar_mode(alpha) != 0:
        operands["alpha"] = alpha
    if bias is not None:
        operands["bias"] = bias
    if not add_to_output and scalar_mode(beta) != 0:
        operands["beta"] = beta
    res = _DEFAULT_GEMM_MOD(
        A,
        B,
        None if add_to_output else C,
        out=None if out is None else {"D": out},
        out_dtype=eff_out_dtype,
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        concat_layout=concat_layout,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        add_to_output=add_to_output,
        m_bins=m_bins,
        split_k=split_k,
        split_k_mode=split_k_mode,
        **operands,
    )
    return res["D"]


def gemm_add_ref(
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k or (whatever, K) if gather_A with varlen_m or (M, whatever) if gather_A with varlen_k
    A: Tensor,
    B: Tensor,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    C: Tensor,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    out: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    alpha: float | Tensor = 1.0,
    beta: float | Tensor = 1.0,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) indices for gather_A when varlen
    out_dtype: Optional[torch.dtype] = None,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
) -> Tensor:
    """Reference implementation for GEMM with addition and pre-allocated output."""
    if concat_layout:
        if "A" in concat_layout:
            A = _concat_interleave(A)
        if "B" in concat_layout:
            B = _concat_interleave(B)
        if "bias" in concat_layout and bias is not None:
            bias = _concat_interleave_bias(bias)
        if "C" in concat_layout:
            C = _concat_interleave(C)
    if cu_seqlens_m is None and cu_seqlens_k is None:
        if isinstance(alpha, float) and isinstance(beta, float) and A.ndim == 2:
            # addmm rejects out_dtype=None (omit the kwarg) and is 2D-only;
            # batched inputs take the generic branch below
            dt_kw = {"out_dtype": out_dtype} if out_dtype is not None else {}
            out = torch.addmm(C, A, B, alpha=alpha, beta=beta, out=out, **dt_kw)
        else:
            out_dtype = (
                out.dtype if out is not None else (out_dtype if out_dtype is not None else A.dtype)
            )
            result = (alpha * (A @ B) + beta * C).to(out_dtype)
            if out is not None:
                out.copy_(result)
            else:
                out = result
        if bias is not None:
            out += _broadcast_bias(bias, out.ndim)
    elif cu_seqlens_m is not None:
        # Handle varlen_m case
        if out is None:
            # When gather_A (A_idx provided), output size is determined by A_idx length
            total_m = A_idx.shape[0] if A_idx is not None else A.shape[0]
            out_dtype = out_dtype if out_dtype is not None else A.dtype
            out = torch.empty((total_m, B.shape[-1]), dtype=out_dtype, device=A.device)
        for i in range(cu_seqlens_m.shape[0] - 1):
            A_slice = (
                A[A_idx[cu_seqlens_m[i] : cu_seqlens_m[i + 1]]]
                if A_idx is not None
                else A[cu_seqlens_m[i] : cu_seqlens_m[i + 1]]
            )
            C_slice = C[cu_seqlens_m[i] : cu_seqlens_m[i + 1]]
            out_slice = out[cu_seqlens_m[i] : cu_seqlens_m[i + 1]]
            result = alpha * torch.mm(A_slice, B[i]) + beta * C_slice
            if bias is not None:
                result += bias if bias.ndim == 1 else bias[i]
            out_slice.copy_(result)
    else:  # cu_seqlens_k is not None
        # Handle varlen_k case
        L = cu_seqlens_k.shape[0] - 1
        out_dtype = out_dtype if out_dtype is not None else A.dtype
        if out is None:
            out = torch.empty((L, A.shape[0], B.shape[1]), dtype=out_dtype, device=A.device)
        for i in range(L):
            A_slice = (
                A[:, A_idx[cu_seqlens_k[i] : cu_seqlens_k[i + 1]]]
                if A_idx is not None
                else A[:, cu_seqlens_k[i] : cu_seqlens_k[i + 1]]
            )
            B_slice = B[cu_seqlens_k[i] : cu_seqlens_k[i + 1], :]
            result = alpha * torch.mm(A_slice, B_slice) + beta * C[i]
            out[i].copy_(result)
        if bias is not None:
            out += _broadcast_bias(bias, out.ndim)
    if concat_layout and "out" in concat_layout:
        out = torch.cat([out[..., ::2, :], out[..., 1::2, :]], dim=-2)
    return out


# ── functional façades (graph-insertable ops) ────────────────────────────────
# Compact functional custom ops for plain dense GEMM: unlike the generic
# quack::gemm_epi[_f] op pair (which carries a digest and meta string), these
# allocate inside with plain tensor signatures and real fakes so FX compiler
# passes can insert a single clean node directly. Plain dense tensors only:
# varlen / blockscale / out= callers use the python wrappers. No autograd
# formula — these are compiler-facing building blocks; training goes through
# the autograd Functions (or post-grad graphs, which are already differentiated).


def _dense_gemm_operand(t: Tensor) -> Tensor:
    # Keep column-major views when their base and pitches meet the TMA contract.
    if t.stride(-1) == 1:
        return t
    if (
        t.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and t.stride(-2) == 1
        and all(t.stride())
        and tensor_align_elems(t, leading_dim=-2) * t.element_size() == 16
    ):
        return t
    return t.contiguous()


@torch.library.custom_op("quack::gemm_add", mutates_args=(), device_types="cuda")
def _gemm_add_functional(
    A: Tensor,  # (M, K) or (L, M, K)
    B: Tensor,  # (K, N) or (L, K, N)
    C: Tensor,  # (M, N) or (L, M, N)
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    alpha: float = 1.0,
    beta: float = 1.0,
    alpha_tensor: Optional[Tensor] = None,
    beta_tensor: Optional[Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    dynamic_scheduler: bool = False,
    tuned: bool = True,
) -> Tensor:
    """Functional D = alpha * A @ B + beta * C [+ bias]."""
    from quack.cache.async_compile import wait_pool

    with wait_pool():
        return gemm_add(
            _dense_gemm_operand(A),
            B,
            _dense_gemm_operand(C),
            bias=bias,
            alpha=_merge_tensor(alpha, alpha_tensor),
            beta=_merge_tensor(beta, beta_tensor),
            out_dtype=out_dtype,
            dynamic_scheduler=dynamic_scheduler,
            tuned=tuned,
        )


@_gemm_add_functional.register_fake
def _(
    A,
    B,
    C,
    bias=None,
    alpha=1.0,
    beta=1.0,
    alpha_tensor=None,
    beta_tensor=None,
    out_dtype=None,
    dynamic_scheduler=False,
    tuned=True,
):
    dt = out_dtype if out_dtype is not None else A.dtype
    return A.new_empty(_fp4_storage_shape((*A.shape[:-1], B.shape[-1]), dt), dtype=dt)


@torch.library.custom_op("quack::gemm", mutates_args=(), device_types="cuda")
def _gemm_functional(
    A: Tensor,  # (M, K) or (L, M, K)
    B: Tensor,  # (K, N) or (L, K, N)
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    alpha: float = 1.0,
    alpha_tensor: Optional[Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    dynamic_scheduler: bool = False,
    tuned: bool = True,
) -> Tensor:
    """Functional D = alpha * A @ B [+ bias]."""
    from quack.cache.async_compile import wait_pool

    with wait_pool():
        return gemm(
            _dense_gemm_operand(A),
            B,
            bias=bias,
            alpha=_merge_tensor(alpha, alpha_tensor),
            out_dtype=out_dtype,
            dynamic_scheduler=dynamic_scheduler,
            tuned=tuned,
        )


@_gemm_functional.register_fake
def _(
    A,
    B,
    bias=None,
    alpha=1.0,
    alpha_tensor=None,
    out_dtype=None,
    dynamic_scheduler=False,
    tuned=True,
):
    dt = out_dtype if out_dtype is not None else A.dtype
    return A.new_empty(_fp4_storage_shape((*A.shape[:-1], B.shape[-1]), dt), dtype=dt)


def gemm_add_inplace(
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k or (whatever, K) if gather_A with varlen_m or (M, whatever) if gather_A with varlen_k
    # For blockscaled: a BlockScaledOperand container - see gemm().
    A: Tensor | BlockScaledOperand,
    B: Tensor | BlockScaledOperand,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    out: Tensor,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m or (L, M, N) if varlen_k
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    alpha: float | Tensor = 1.0,
    beta: float | Tensor = 1.0,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) indices for gather_A when varlen
    batch_idx_permute: Optional[Tensor] = None,  # (L,) permutation of batch indices for scheduler
    dynamic_scheduler: bool = False,
    tuned: bool = True,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
    split_k: Optional[int] = 1,  # K-dim CTAs per tile; None = let the autotuner choose
    split_k_mode: int = SplitKMode.SERIAL,  # SERIAL/SEPARATE deterministic; PARALLEL fastest (arrival-order)
    config: Optional[GemmConfig] = None,
    m_bins: Optional[tuple[int, ...]] = None,
) -> None:
    """In-place GEMM with addition: out = alpha * A @ B + beta * out [+ bias].

    Args:
        A: (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k
        B: (K, N) or (L, K, N) or (total_K, N) if varlen_k
        out: (M, N) or (L, M, N) or (total_M, N) if varlen_m — modified in-place
        alpha: Scalar multiplier for A @ B
        beta: Scalar multiplier for out
        cu_seqlens_m: Optional cumulative sequence lengths for variable M
        cu_seqlens_k: Optional cumulative sequence lengths for variable K
        dynamic_scheduler: Whether to use dynamic scheduler
        tuned: Whether to use autotuned configuration
    """
    gemm_add(
        A,
        B,
        out,
        out=out,
        bias=bias,
        alpha=alpha,
        beta=beta,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        dynamic_scheduler=dynamic_scheduler,
        tuned=tuned,
        config=config,
        m_bins=m_bins,
        concat_layout=concat_layout,
        split_k=split_k,
        split_k_mode=split_k_mode,
    )


def gemm_act(
    # For blockscaled: a BlockScaledOperand container - see gemm().
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (whatever, K) if gather_A with varlen_m
    A: Tensor | BlockScaledOperand,
    B: Tensor | BlockScaledOperand,  # (K, N) or (L, K, N)
    C: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    activation: Activation = None,
    alpha: float | Tensor = 1.0,  # pre-activation accumulator scale
    preact_out: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    postact_out: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    out_dtype: Optional[torch.dtype] = None,
    postact_dtype: Optional[torch.dtype] = None,
    cu_seqlens_m: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) if gather_A with varlen
    store_preact: bool = True,
    dynamic_scheduler: bool = False,
    tuned: bool = True,
    config: Optional[GemmConfig] = None,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
    split_k: Optional[int] = 1,
    split_k_mode: int = SplitKMode.SERIAL,
    m_bins: Optional[tuple[int, ...]] = None,
    *,
    cu_seqlens_k: Optional[Tensor] = None,
    postact_per_tensor_scale: Optional[float | Tensor] = None,  # nvfp4 postact only
    postact_sfd_norm_const: Optional[float | Tensor] = None,  # its reciprocal, as is
) -> Tuple[Optional[Tensor], Tensor | BlockScaledOperand]:
    """GEMM with activation (or gated activation) and optional output tensors.

    ``alpha`` scales the accumulator before the activation
    (``postact = act(alpha * A @ B + C + bias)``). It is applied in fp32 and
    may be a float or a 1-element CUDA tensor; 1.0 keeps the alpha-free
    epilogue.

    ``postact_dtype`` may name a BlockScaledFormat (e.g. ``"nvfp4"``,
    ``"mxfp8_e4m3"``) for a gated activation: the epilogue then quantizes the
    postact and writes its scale factors in the same kernel (SM100), and the
    call returns ``(None, BlockScaledOperand)``, ready to be the A operand of
    the next GEMM. ``postact_per_tensor_scale`` is the nvfp4 second-level scale
    of that output (dequant = q * sf * scale). ``postact_out`` may be a
    preallocated BlockScaledOperand to write into (its per_tensor_scale is used
    when postact_per_tensor_scale is None). ``postact_sfd_norm_const`` may be
    given instead: the reciprocal of that scale (the quantization-side
    constant, as for :func:`gemm`'s ``sfd_norm_const``), passed to the kernel as
    is, so a caller that holds it pays no reciprocal launch. A Python float
    must be finite and > 0; the returned operand's per_tensor_scale is then
    ``postact_out``'s if set, else 1/c. A tensor is not validated (no sync),
    and the returned per_tensor_scale is ``postact_out``'s or None.
    Not supported with preact output, C, bias, varlen, gather or split_k.

    ``concat_layout=("B",)`` with a blockscaled B: B's values are in the concat
    layout ``[gate; up]`` along N, and B's scale must be in the interleaved row
    order - build it once with :func:`quack.blockscaled.interleave_gated_scale`.
    """
    _reserve_blockscaled_out(out_dtype)
    fmt_post = _resolve_blockscaled_out(postact_dtype)
    if fmt_post is not None:
        if cu_seqlens_k is not None:
            raise NotImplementedError("quantized postact does not support C, bias, varlen or gather")
        return None, _gemm_act_quant_postact(
            A, B, activation, alpha, fmt_post, postact_per_tensor_scale,
            sfd_norm_const=postact_sfd_norm_const, C=C, bias=bias,
            preact_out=preact_out, postact_out=postact_out, cu_seqlens_m=cu_seqlens_m,
            A_idx=A_idx, tuned=tuned, config=config, concat_layout=concat_layout,
            split_k=split_k,
        )  # fmt: skip
    assert postact_per_tensor_scale is None and postact_sfd_norm_const is None, (
        "postact_per_tensor_scale / postact_sfd_norm_const require a blockscaled postact_dtype"
    )
    _check_split_k_unsupported("gemm_act", split_k)
    opA, opB = _unpack_operand(A), _unpack_operand(B)
    A, B = opA.data, opB.data
    SFA, SFB, bs_format_a, bs_format_b = _prep_blockscaled(opA, opB)
    alpha = _fold_per_tensor_scales(alpha, opA, opB)
    if SFA is not None:
        SFA, SFB = _sf_batch_canonicalize(
            SFA, SFB, A.ndim == 3 or cu_seqlens_m is not None or cu_seqlens_k is not None
        )
    is_gated = activation in gated_to_pytorch_fn_map
    default_dtype = torch.bfloat16 if SFA is not None else A.dtype
    out_dtype = default_dtype if out_dtype is None else out_dtype
    postact_dtype = default_dtype if postact_dtype is None else postact_dtype
    out_shape = _gemm_out_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx)
    postact_shape = (*out_shape[:-1], out_shape[-1] // 2) if is_gated else out_shape
    if preact_out is None and store_preact:
        preact_out = torch.empty(
            _fp4_storage_shape(out_shape, out_dtype), dtype=out_dtype, device=A.device
        )
    if postact_out is None:
        postact_out = torch.empty(
            _fp4_storage_shape(postact_shape, postact_dtype), dtype=postact_dtype, device=A.device
        )
    if postact_out.numel() == 0:
        return preact_out, postact_out
    if A.numel() == 0 or B.numel() == 0:
        preact = torch.empty(out_shape, dtype=torch.float32, device=A.device)
        base_concat = (
            tuple(k for k in concat_layout if k not in ("out", "mAuxOut"))
            if concat_layout
            else None
        )
        _empty_k_matmul_into(
            preact,
            C=C,
            bias=bias,
            cu_seqlens_m=cu_seqlens_m,
            concat_layout=base_concat,
        )
        if preact_out is not None:
            preact_save = (
                _deinterleave_concat(preact, preact_out)
                if (concat_layout and "out" in concat_layout)
                else preact
            )
            _store_logical_into(preact_out, preact_save)
        if is_gated:
            postact = gated_to_pytorch_fn_map[activation](preact[..., ::2], preact[..., 1::2])
        else:
            postact = act_to_pytorch_fn_map[activation](preact)
        if concat_layout and "mAuxOut" in concat_layout:
            postact = _deinterleave_concat(postact, postact_out)
        _store_logical_into(postact_out, postact)
        return preact_out, postact_out
    _gemm_act_call(
        A,
        B,
        preact_out,
        postact_out,
        C,
        bias,
        activation=activation,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        concat_layout=concat_layout,
        dynamic_scheduler=dynamic_scheduler,
        alpha=alpha,
        tuned=tuned,
        config=config,
        m_bins=m_bins,
    )
    return preact_out, postact_out


def _gemm_act_quant_postact(
    A, B, activation, alpha, fmt, per_tensor_scale, *, C, bias, preact_out, postact_out,
    cu_seqlens_m, A_idx, tuned, config, concat_layout, split_k, sfd_norm_const=None,
) -> BlockScaledOperand:  # fmt: skip
    """gemm_act with a quantized (blockscaled) gated postact: one kernel through
    :func:`quack.epilogue.library.gated_quant_mod` (or its alpha variant)."""
    from quack.epilogue.library import gated_alpha_quant_mod, gated_quant_mod

    if activation not in gated_to_pytorch_fn_map:
        raise NotImplementedError(
            f"quantized postact requires a gated activation, got {activation!r}"
        )
    if C is not None or bias is not None or cu_seqlens_m is not None or A_idx is not None:
        raise NotImplementedError("quantized postact does not support C, bias, varlen or gather")
    if preact_out is not None:
        raise NotImplementedError("quantized postact has no preact output")
    if postact_out is not None and not isinstance(postact_out, BlockScaledOperand):
        raise TypeError("quantized postact_out must be a BlockScaledOperand (or None)")
    if split_k not in (1, None):
        raise NotImplementedError("quantized postact does not support split_k")
    if torch.compiler.is_compiling():
        raise NotImplementedError("gemm_act: quantized postact under torch.compile")
    opA, opB = _unpack_operand(A), _unpack_operand(B)
    SFA, SFB, bs_format_a, bs_format_b = _prep_blockscaled(opA, opB)
    alpha = _fold_per_tensor_scales(alpha, opA, opB)
    A, B = opA.data, opB.data
    if A.ndim != 2:
        raise NotImplementedError("quantized postact supports 2D (M, K) A only")
    M, N = A.shape[0], B.shape[-1]
    if postact_out is None:
        q, sf = _alloc_blockscaled_out((M, N // 2), fmt, A.device)
    else:
        # Preallocated output, e.g. a caller's existing (qdata, blocked scale) buffers.
        assert postact_out.format == fmt, f"postact_out format {postact_out.format.name}"
        assert tuple(postact_out.shape) == (M, N // 2), (
            f"postact_out shape {tuple(postact_out.shape)} != {(M, N // 2)}"
        )
        if postact_out.quant_dim != -1:
            raise ValueError(
                "quantized postact writes scales along N (quant_dim=-1); "
                f"postact_out has quant_dim={postact_out.quant_dim}"
            )
        q, sf = postact_out.qdata, postact_out.scale
        sf = sf if sf.ndim == 5 else sf.squeeze(0)
        sf_shape = (-(-M // 128), -(-(N // 2) // (4 * fmt.sf_vec_size)), 32, 4, 4)
        if tuple(sf.shape) != sf_shape:
            raise ValueError(f"postact_out scale shape {tuple(sf.shape)} != {sf_shape}")
        if per_tensor_scale is None and sfd_norm_const is None:
            per_tensor_scale = postact_out.per_tensor_scale
    if A.shape[1] == 0 and M * N > 0:
        # Same contract as gemm's quantized output (no kernel for an empty contraction).
        raise NotImplementedError("quantized postact does not support K == 0")
    pts, kw = None, {}
    if sfd_norm_const is not None:
        assert per_tensor_scale is None, "pass postact_per_tensor_scale or its reciprocal, not both"
        assert fmt.has_per_tensor_scale, f"{fmt.name} does not take postact_sfd_norm_const"
        if isinstance(sfd_norm_const, Tensor):
            # fp32 and one element: a view, no kernel launch. Not validated
            # (that would sync); the result carries postact_out's scale or None.
            kw["sfd_norm_const"] = sfd_norm_const.float().reshape(1)
            if postact_out is not None:
                pts = postact_out.per_tensor_scale
        else:
            norm = float(sfd_norm_const)
            if not (math.isfinite(norm) and norm > 0):
                raise ValueError(f"postact_sfd_norm_const must be finite and > 0, got {norm}")
            kw["sfd_norm_const"] = norm
            if postact_out is not None and postact_out.per_tensor_scale is not None:
                pts = postact_out.per_tensor_scale
            else:
                pts = torch.full((1,), 1.0 / norm, dtype=torch.float32, device=A.device)
    elif per_tensor_scale is not None:
        assert fmt.has_per_tensor_scale, f"{fmt.name} does not take postact_per_tensor_scale"
        if isinstance(per_tensor_scale, Tensor):
            pts = per_tensor_scale.float().reshape(1)
        else:
            pts = torch.full((1,), float(per_tensor_scale), dtype=torch.float32, device=A.device)
        kw["sfd_norm_const"] = pts.reciprocal()
    elif fmt.has_per_tensor_scale:
        kw["sfd_norm_const"] = 1.0
    if SFA is not None:
        SFA, SFB = _sf_batch_canonicalize(SFA, SFB, True)
        kw.update(SFA=SFA, SFB=SFB, bs_format_a=bs_format_a, bs_format_b=bs_format_b)
    if concat_layout:
        kw["concat_layout"] = tuple(concat_layout)
    if isinstance(alpha, float) and alpha == 1.0:
        mod = gated_quant_mod(activation)
    else:
        mod, kw["alpha"] = gated_alpha_quant_mod(activation), alpha
    if M * N > 0:  # empty output: nothing to launch
        mod(
            A.unsqueeze(0), B.unsqueeze(0), out={"postact": q.unsqueeze(0)}, store_d=False,
            tuned=tuned if config is None else False, config=config,
            postact_sf=sf.unsqueeze(0), **kw,
        )  # fmt: skip
    return BlockScaledOperand(qdata=q, scale=sf, format=fmt, per_tensor_scale=pts, quant_dim=-1)


gemm_gated = gemm_act


def gemm_act_ref(
    A: Tensor,  # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k or (whatever, K) if gather_A
    B: Tensor,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    C: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    activation: Activation = None,
    alpha: float | Tensor = 1.0,  # pre-activation accumulator scale
    cu_seqlens_m: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) if gather_A with varlen
    out_dtype: Optional[torch.dtype] = None,
    postact_dtype: Optional[torch.dtype] = None,
    store_preact: bool = True,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
    *,
    cu_seqlens_k: Optional[Tensor] = None,
) -> Tuple[Optional[Tensor], Tensor]:
    is_gated = activation in gated_to_pytorch_fn_map
    out_dtype = A.dtype if out_dtype is None else out_dtype
    postact_dtype = A.dtype if postact_dtype is None else postact_dtype
    base_concat = (
        tuple(k for k in concat_layout if k not in ("out", "mAuxOut")) if concat_layout else None
    )
    if C is None:
        preact = gemm_ref(
            A,
            B,
            bias=bias,
            alpha=alpha,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            concat_layout=base_concat,
        )
    else:
        preact = gemm_add_ref(
            A,
            B,
            C,
            bias=bias,
            alpha=alpha,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            concat_layout=base_concat,
        )
    if is_gated:
        # With concat=("B",), gemm_ref already interleaves the output columns,
        # so we always use the interleaved gate/up split.
        gate = preact[..., ::2]
        up = preact[..., 1::2]
        postact = gated_to_pytorch_fn_map[activation](gate, up).to(postact_dtype)
    else:
        postact = act_to_pytorch_fn_map[activation](preact).to(postact_dtype)
    if concat_layout and "out" in concat_layout:
        preact = torch.cat([preact[..., ::2, :], preact[..., 1::2, :]], dim=-2)
    if concat_layout and "mAuxOut" in concat_layout:
        postact = torch.cat([postact[..., ::2, :], postact[..., 1::2, :]], dim=-2)
    return preact.to(out_dtype) if store_preact else None, postact


gemm_gated_ref = gemm_act_ref


def gemm_dact(
    # For blockscaled: a BlockScaledOperand container - see gemm().
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k
    A: Tensor | BlockScaledOperand,
    B: Tensor | BlockScaledOperand,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    PreAct: Tensor,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m; or (M, 2*N) for dgated
    activation: Activation = None,
    dx_out: Optional[
        Tensor
    ] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m; double for gated
    postact_out: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    out_dtype: Optional[torch.dtype] = None,
    postact_dtype: Optional[torch.dtype] = None,
    colvec_scale: Optional[Tensor] = None,  # (M,) or (L, M) or (total_M,) if varlen_m
    colvec_reduce: bool = False,
    cu_seqlens_m: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) if gather_A with varlen
    dynamic_scheduler: bool = True,
    tuned: bool = True,
    config: Optional[GemmConfig] = None,
    split_k: Optional[int] = 1,
    split_k_mode: int = SplitKMode.SERIAL,
    m_bins: Optional[tuple[int, ...]] = None,
    *,
    cu_seqlens_k: Optional[Tensor] = None,
):
    """GEMM with activation (or gated activation) gradient and optional output tensors."""
    _reserve_blockscaled_out(out_dtype)
    _reserve_blockscaled_out(postact_dtype)
    _check_split_k_unsupported("gemm_dact", split_k)
    opA, opB = _unpack_operand(A), _unpack_operand(B)
    A, B = opA.data, opB.data
    SFA, SFB, bs_format_a, bs_format_b = _prep_blockscaled(opA, opB)
    if opA.per_tensor_scale is not None or opB.per_tensor_scale is not None:
        raise NotImplementedError(
            "gemm_dact does not support NVFP4 per-tensor scales yet (the dact/dgated "
            "epilogues have no alpha to fold them into)"
        )
    if SFA is not None:
        SFA, SFB = _sf_batch_canonicalize(
            SFA, SFB, A.ndim == 3 or cu_seqlens_m is not None or cu_seqlens_k is not None
        )
    is_dgated = activation in gated_to_pytorch_fn_map
    default_dtype = torch.bfloat16 if SFA is not None else A.dtype
    out_dtype = default_dtype if out_dtype is None else out_dtype
    postact_dtype = PreAct.dtype if postact_dtype is None else postact_dtype
    varlen_m = cu_seqlens_m is not None
    m_packed = is_dgated and not varlen_m and PreAct.stride(-1) != 1 and PreAct.stride(-2) == 1
    postact_shape = _gemm_out_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx)
    if m_packed:
        out_shape = (*postact_shape[:-2], postact_shape[-2] * 2, postact_shape[-1])
    elif is_dgated:
        out_shape = (*postact_shape[:-1], postact_shape[-1] * 2)
    else:
        out_shape = postact_shape
    if dx_out is None:
        if m_packed:
            dx_out = torch.empty_like(PreAct, dtype=out_dtype)
        else:
            dx_out = torch.empty(
                _fp4_storage_shape(out_shape, out_dtype), dtype=out_dtype, device=A.device
            )
    if postact_out is None:
        postact_out = torch.empty(
            _fp4_storage_shape(postact_shape, postact_dtype), dtype=postact_dtype, device=A.device
        )
    if dx_out.numel() == 0 or A.numel() == 0 or B.numel() == 0:
        # Compute and store postact BEFORE zeroing dx_out: callers may alias
        # dx_out=PreAct (in-place backward) and .float() does not copy fp32.
        if postact_out.numel() > 0:
            preact_f = PreAct.float()
            if is_dgated:
                if m_packed:
                    postact = gated_to_pytorch_fn_map[activation](
                        preact_f[..., ::2, :], preact_f[..., 1::2, :]
                    )
                else:
                    postact = gated_to_pytorch_fn_map[activation](
                        preact_f[..., ::2], preact_f[..., 1::2]
                    )
            else:
                postact = act_to_pytorch_fn_map[activation](preact_f)
            if colvec_scale is not None:
                postact = postact * colvec_scale.float().unsqueeze(-1)
            _store_logical_into(postact_out, postact)
        dx_out.zero_()
        results = [dx_out, postact_out]
        if colvec_reduce:
            colvec_shape = (*postact_shape[:-1],)
            results.append(torch.zeros(colvec_shape, dtype=torch.float32, device=A.device))
        return tuple(results)
    colvec_reduce_final = _gemm_dact_call(
        A,
        B,
        PreAct,
        dx_out,
        postact_out,
        activation=activation,
        colvec_scale=colvec_scale,
        colvec_reduce=colvec_reduce,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        dynamic_scheduler=dynamic_scheduler,
        tuned=tuned,
        config=config,
        m_bins=m_bins,
    )
    results = [dx_out, postact_out]
    if colvec_reduce:
        results.append(colvec_reduce_final)
    return tuple(results)


gemm_dgated = gemm_dact


def gemm_dact_ref(
    A: Tensor,  # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k
    B: Tensor,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    PreAct: Tensor,  # (M, N) or (L, M, N) or (total_M, N); or (M, 2*N) for dgated
    activation: Activation = None,
    cu_seqlens_m: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) if gather_A with varlen
    out_dtype: Optional[torch.dtype] = None,
    postact_dtype: Optional[torch.dtype] = None,
    *,
    cu_seqlens_k: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Reference implementation for GEMM with activation (or gated activation) gradient."""
    is_dgated = activation in gated_to_pytorch_fn_map
    out_dtype = A.dtype if out_dtype is None else out_dtype
    postact_dtype = PreAct.dtype if postact_dtype is None else postact_dtype
    dout = gemm_ref(A, B, cu_seqlens_m=cu_seqlens_m, cu_seqlens_k=cu_seqlens_k, A_idx=A_idx).to(
        out_dtype
    )
    if is_dgated:
        m_packed = cu_seqlens_m is None and PreAct.stride(-1) != 1 and PreAct.stride(-2) == 1
        if m_packed:
            gate = PreAct[..., ::2, :]
            up = PreAct[..., 1::2, :]
        else:
            gate = PreAct[..., ::2]
            up = PreAct[..., 1::2]
        gate_requires_grad, up_requires_grad = gate.requires_grad, up.requires_grad
        gate.requires_grad_(True)
        up.requires_grad_(True)
        postact = gated_to_pytorch_fn_map[activation](gate, up)
        dgate, dup = torch.autograd.grad(postact, [gate, up], dout, create_graph=False)
        gate.requires_grad_(gate_requires_grad)
        up.requires_grad_(up_requires_grad)
        if m_packed:
            dx = torch.stack([dgate, dup], dim=-2).reshape(PreAct.shape)
        else:
            dx = torch.stack([dgate, dup], dim=-1).reshape(PreAct.shape)
        return dx.to(out_dtype), postact.to(postact_dtype)
    else:
        postact = act_to_pytorch_fn_map[activation](PreAct)
        if activation is None:
            dx = dout
        else:
            PreAct_requires_grad = PreAct.requires_grad
            PreAct.requires_grad_(True)
            postact_for_grad = act_to_pytorch_fn_map[activation](PreAct)
            dx = torch.autograd.grad(postact_for_grad, PreAct, dout, create_graph=False)[0]
            PreAct.requires_grad_(PreAct_requires_grad)
        return dx.to(out_dtype), postact.to(postact_dtype)


gemm_dgated_ref = gemm_dact_ref


def _symmetric_gemm_config(sm: int) -> tuple[int, int, int, bool]:
    configs = {
        8: (128, 128, 1, False),
        9: (128, 256, 2, False),
        10: (256, 256, 2, False),
        11: (256, 256, 2, False),
        12: (128, 128, 1, True),
    }
    if sm not in configs:
        raise NotImplementedError(
            "gemm_symmetric is only supported on SM8x, SM90, SM100, SM110, and SM120"
        )
    return configs[sm]


def _validate_symmetric_config(config: GemmConfig, capacity: int, blockscaled: bool) -> None:
    desc = (config.tile_m, config.tile_n, config.cluster_m, config.cluster_n)
    if config.swap_ab or config.split_k not in (None, 1) or config.cluster_k != 1:
        raise ValueError(
            f"gemm_symmetric does not support swap_ab, split_k > 1, or cluster_k > 1: {desc}"
        )
    if not symmetric_config_valid(config, device_capacity=capacity, blockscaled=blockscaled):
        raise ValueError(
            f"gemm_symmetric requires a valid SM{capacity}0 config with a square cluster footprint "
            f"(cta_tile_m * cluster_m == tile_n * cluster_n): {desc}"
        )


def _gemm_symmetric_execute(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    C: Optional[Tensor],
    *,
    dynamic_scheduler: bool,
    config: Optional[GemmConfig] = None,
    alpha: float | Tensor,
    beta: float | Tensor,
    cu_seqlens_k: Optional[Tensor] = None,
    SFA: Optional[Tensor] = None,
    SFB: Optional[Tensor] = None,
    bs_format_a: Optional[str] = None,
    bs_format_b: Optional[str] = None,
):
    varlen_k = cu_seqlens_k is not None
    capacity = get_device_capacity(A.device)[0]
    sm90_plus = capacity >= 9
    b_kn = sm90_plus
    if not b_kn:
        B = B.mT
    dense_2d = (
        sm90_plus
        and not varlen_k
        and A.ndim == 2
        and B.ndim == 2
        and out.ndim == 2
        and (C is None or C.ndim == 2)
    )
    if not dense_2d:
        if A.ndim == 2 and not varlen_k:
            A = A.unsqueeze(0)
        if B.ndim == 2 and not varlen_k:
            B = B.unsqueeze(0)
        if out.ndim == 2:
            out = out.unsqueeze(0)
        if C is not None and C.ndim == 2:
            C = C.unsqueeze(0)
        if SFA is not None and SFA.ndim == 5 and not varlen_k:
            SFA = SFA.unsqueeze(0)
        if SFB is not None and SFB.ndim == 5 and not varlen_k:
            SFB = SFB.unsqueeze(0)
    if config is not None:
        _validate_symmetric_config(config, capacity, SFA is not None)
        tile_m, tile_n = config.tile_m, config.tile_n
        cluster_m, cluster_n = config.cluster_m, config.cluster_n
        pingpong = config.pingpong
        max_swizzle = config.max_swizzle_size
        tile_k = config.tile_k
        dyn_p = dynamic_scheduler or config.is_dynamic_persistent
    else:
        tile_m, tile_n, cluster_m, pingpong = _symmetric_gemm_config(capacity)
        cluster_n, max_swizzle, tile_k = 1, 8, None
        dyn_p = dynamic_scheduler or (capacity >= 10)
    semaphore = (
        torch.zeros(1, dtype=torch.int32, device=A.device) if (dyn_p and capacity <= 9) else None
    )
    plan = gemm_symmetric_dispatch(
        A,
        B,
        out,
        C,
        semaphore,
        tile_M=tile_m,
        tile_N=tile_n,
        cluster_M=cluster_m,
        cluster_N=cluster_n,
        tile_K=tile_k,
        pingpong=pingpong,
        persistent=True,
        is_dynamic_persistent=dyn_p,
        max_swizzle_size=max_swizzle,
        alpha=alpha,
        beta=beta,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        b_kn=b_kn,
        cu_seqlens_k=cu_seqlens_k,
    )
    return plan, b_kn, dense_2d, dyn_p and capacity <= 9


class _SymmetricGemmMod(GemmMod):
    """``GemmMod`` adapter for ``GemmSymmetricMixin``."""

    mode = "element"
    swap_at_trace = False
    supports_split_k = False
    outputs = ()
    optional_outputs = frozenset()
    sinks = {}
    optional_sinks = frozenset()
    ops = {
        "alpha": Scalar("alpha", neutral=1.0),
        "beta": Scalar("beta", neutral=1.0),
    }
    extra_ops = ()
    _PROCESS_LOCAL_CACHES = ("_call_cache",)

    def __init__(self):
        self._identify(("builtin", "GemmSymmetricMixin"))
        self._ident = f"symmetric_gemm_{self.semantic_digest[:16]}"
        self._call_cache = BoundedPlanCache()

    def _module_locator(self):
        return ("quack.gemm_interface", "_SYMMETRIC_GEMM_MOD")

    def _lead_shape(self, A, cu_seqlens_m=None, A_idx=None, cu_seqlens_k=None):
        if cu_seqlens_k is not None:
            return (cu_seqlens_k.shape[0] - 1, A.shape[0])
        return tuple(A.shape[:-1])

    def _alloc_outputs(
        self,
        out,
        A,
        B,
        C,
        store_d,
        out_dtype,
        cu_seqlens_m=None,
        A_idx=None,
        n_override=None,
        active_outputs=None,
        cu_seqlens_k=None,
    ):
        out = dict(out) if out else {}
        if store_d and out.get("D") is None:
            lead = self._lead_shape(A, cu_seqlens_m, A_idx, cu_seqlens_k=cu_seqlens_k)
            dt = out_dtype if out_dtype is not None else A.dtype
            out["D"] = torch.empty((*lead, B.shape[-1]), dtype=dt, device=A.device)
        return out

    @torch.compiler.disable
    def _run_eager(
        self,
        A,
        B,
        C,
        *,
        out,
        out_dtype,
        config,
        dynamic_scheduler,
        cu_seqlens_k,
        SFA,
        SFB,
        bs_format_a,
        bs_format_b,
        operands,
    ):
        varlen_k = cu_seqlens_k is not None
        D_in = out.get("D") if out else None
        alpha = operands.get("alpha", 1.0)
        beta = operands.get("beta", 1.0)
        ck = (
            tensor_key(A),
            tensor_key(B),
            tensor_key(C),
            tensor_key(D_in),
            tensor_key(cu_seqlens_k),
            A.device,
            out_dtype,
            dynamic_scheduler,
            config,
            scalar_mode(alpha),
            scalar_mode(beta),
            tensor_key(SFA),
            tensor_key(SFB),
            bs_format_a,
            bs_format_b,
        )
        entry = self._call_cache.get(ck)
        if entry is not None:
            dplan, out_shape_c, out_dtype_c, b_kn_c, dense_2d_c, sem_dyn = entry
            D = (
                D_in
                if D_in is not None
                else torch.empty(out_shape_c, dtype=out_dtype_c, device=A.device)
            )
            A_w = A
            B_w = B if b_kn_c else B.mT
            D_w, C_w = D, C
            SFA_w, SFB_w = SFA, SFB
            if not dense_2d_c:
                if A_w.ndim == 2 and not varlen_k:
                    A_w = A_w.unsqueeze(0)
                if B_w.ndim == 2 and not varlen_k:
                    B_w = B_w.unsqueeze(0)
                if D_w.ndim == 2:
                    D_w = D_w.unsqueeze(0)
                if C_w is not None and C_w.ndim == 2:
                    C_w = C_w.unsqueeze(0)
                if SFA_w is not None and SFA_w.ndim == 5 and not varlen_k:
                    SFA_w = SFA_w.unsqueeze(0)
                if SFB_w is not None and SFB_w.ndim == 5 and not varlen_k:
                    SFB_w = SFB_w.unsqueeze(0)
            sem = torch.zeros(1, dtype=torch.int32, device=A.device) if sem_dyn else None
            epi_values = (
                None
                if dplan.epi_static is not None
                else {
                    "mAuxOut": None if dplan.device_capacity_major >= 9 else D_w.mT,
                    "alpha": alpha,
                    "beta": beta,
                }
            )
            run_gemm_epi_plan(
                dplan,
                A_w,
                B_w,
                D_w,
                C_w,
                epi_values,
                tile_count_semaphore=sem,
                cu_seqlens_k=cu_seqlens_k,
                SFA=SFA_w,
                SFB=SFB_w,
            )
            return {"D": D}

        D = (
            D_in
            if D_in is not None
            else self._alloc_outputs(None, A, B, C, True, out_dtype, cu_seqlens_k=cu_seqlens_k)["D"]
        )
        dplan, b_kn_c, dense_2d_c, sem_dyn = _gemm_symmetric_execute(
            A,
            B,
            D,
            C,
            dynamic_scheduler=dynamic_scheduler,
            config=config,
            alpha=alpha,
            beta=beta,
            cu_seqlens_k=cu_seqlens_k,
            SFA=SFA,
            SFB=SFB,
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
        )
        self._call_cache[ck] = (dplan, tuple(D.shape), D.dtype, b_kn_c, dense_2d_c, sem_dyn)
        return {"D": D}

    def __call__(
        self,
        A,
        B,
        C=None,
        *,
        out=None,
        out_dtype=None,
        store_d=True,
        config=None,
        tuned=False,
        dynamic_scheduler=False,
        concat_layout=None,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        SFA=None,
        SFB=None,
        bs_format_a=None,
        bs_format_b=None,
        rounding_mode=RoundingMode.RN,
        transform_a=None,
        transform_sf=None,
        transform_operands=None,
        add_to_output=False,
        **operands,
    ):
        if torch.compiler.is_compiling():
            if config is not None:
                from quack.gemm_runtime.torch_op import get_device_capacity as _cap_const

                _validate_symmetric_config(config, _cap_const(A.device)[0], SFA is not None)
            return compile_call(
                self,
                A,
                B,
                C,
                out=out,
                out_dtype=out_dtype,
                store_d=store_d,
                config=config,
                tuned=False,
                dynamic_scheduler=dynamic_scheduler,
                cu_seqlens_k=cu_seqlens_k,
                SFA=SFA,
                SFB=SFB,
                bs_format_a=bs_format_a,
                bs_format_b=bs_format_b,
                rounding_mode=rounding_mode,
                operands=operands,
            )
        return self._run_eager(
            A,
            B,
            C,
            out=out,
            out_dtype=out_dtype,
            config=config,
            dynamic_scheduler=dynamic_scheduler,
            cu_seqlens_k=cu_seqlens_k,
            SFA=SFA,
            SFB=SFB,
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
            operands=operands,
        )


_SYMMETRIC_GEMM_MOD = _SymmetricGemmMod()


def gemm_symmetric(
    A: Tensor | BlockScaledOperand,  # (M, K) or (L, M, K) or (M, total_K) if varlen_k
    B: Tensor | BlockScaledOperand,  # (K, M) or (L, K, M) or (total_K, M) if varlen_k
    C: Optional[Tensor] = None,  # (M, M) or (L, M, M)
    out: Optional[Tensor] = None,  # (M, M) or (L, M, M)
    out_dtype: Optional[torch.dtype] = None,
    dynamic_scheduler: bool = False,
    alpha: float | Tensor = 1.0,
    beta: float | Tensor = 1.0,
    split_k: Optional[int] = 1,
    split_k_mode: int = SplitKMode.SERIAL,
    config: Optional[GemmConfig] = None,
    *,
    cu_seqlens_k: Optional[Tensor] = None,
) -> Tensor:
    """GEMM with symmetric output."""
    _reserve_blockscaled_out(out_dtype)
    _check_split_k_unsupported("gemm_symmetric", split_k)
    opA, opB = _unpack_operand(A), _unpack_operand(B)
    A, B = opA.data, opB.data
    SFA, SFB, bs_format_a, bs_format_b = _prep_blockscaled(opA, opB)
    if SFA is not None and bs_format_a != bs_format_b:
        raise ValueError(
            "gemm_symmetric requires matching A/B formats (B is A.mT of the same "
            f"quantized tensor); got {bs_format_a} / {bs_format_b}"
        )
    alpha = _fold_per_tensor_scales(alpha, opA, opB)
    if SFA is not None:
        SFA, SFB = _sf_batch_canonicalize(SFA, SFB, A.ndim == 3 or cu_seqlens_k is not None)
    eff_out_dtype = (
        out.dtype
        if out is not None
        else (
            out_dtype if out_dtype is not None else (torch.bfloat16 if SFA is not None else A.dtype)
        )
    )
    out_shape = _gemm_out_shape(A, B, cu_seqlens_k=cu_seqlens_k)
    if (out.numel() == 0) if out is not None else any(d == 0 for d in out_shape):
        return (
            out if out is not None else torch.empty(out_shape, dtype=eff_out_dtype, device=A.device)
        )
    if A.numel() == 0 or B.numel() == 0:
        if out is None:
            out = torch.empty(out_shape, dtype=eff_out_dtype, device=A.device)
        _empty_k_matmul_into(out, C=C, beta=beta)
        return out

    operands = {}
    if scalar_mode(alpha) != 0:
        operands["alpha"] = alpha
    if C is not None and scalar_mode(beta) != 0:
        operands["beta"] = beta
    res = _SYMMETRIC_GEMM_MOD(
        A,
        B,
        C,
        out=None if out is None else {"D": out},
        out_dtype=eff_out_dtype,
        config=config,
        dynamic_scheduler=dynamic_scheduler,
        cu_seqlens_k=cu_seqlens_k,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        **operands,
    )
    return res["D"]


def _merge_tensor(value, tensor_value):
    return tensor_value if tensor_value is not None else value


## ── gemm_rms ────────────────────────────────────────────────────────────────


def _gemm_rms_call(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    C: Optional[Tensor],
    norm_weight: Optional[Tensor],
    premult_out: Optional[Tensor],
    *,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,
    dynamic_scheduler: bool,
    tuned: bool,
    config: Optional[GemmConfig] = None,
    m_bins: Optional[tuple[int, ...]] = None,
    SFA: Optional[Tensor] = None,
    SFB: Optional[Tensor] = None,
    bs_format_a: Optional[str] = None,
    bs_format_b: Optional[str] = None,
    alpha: float | Tensor = 1.0,
) -> Tensor:
    """Launch the sq_reduce GEMM on the epilogue object; returns the raw
    (..., n_tiles) per-tile squared-sum partials."""
    from quack.epilogue.library import sq_reduce_mod

    has_alpha = scalar_mode(alpha) != 0
    mod = sq_reduce_mod(has_aux=premult_out is not None)
    outs = {"D": out}
    operands = {}
    if premult_out is not None:
        outs["mAuxOut"] = premult_out
    if norm_weight is not None:
        operands["mRowVecBroadcast"] = norm_weight
    if has_alpha:
        operands["alpha"] = alpha
    res = mod(
        A,
        B,
        C,
        out=outs,
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        m_bins=m_bins,
        split_k=1,
        **operands,
    )
    return res["mColVecReduce"]


def _rms_finalize(partials: Tensor, N: int, eps: float, rstd_shape) -> Tensor:
    n_tiles = partials.shape[-1]
    rstd_flat = rms_final_reduce(partials.reshape(-1, n_tiles), scale=1.0 / N, eps=eps)
    return rstd_flat.reshape(rstd_shape)


def gemm_rms_ref(
    A: Tensor,
    B: Tensor,
    C: Optional[Tensor] = None,
    norm_weight: Optional[Tensor] = None,
    eps: float = 1e-6,
) -> Tuple[Tensor, Tensor]:
    """Reference: D_raw = A @ B (+ C), rstd = rsqrt(mean(D_raw^2) + eps), D = D_raw * norm_weight."""
    fn = torch.bmm if A.ndim == 3 else torch.mm
    D = fn(A, B)
    if C is not None:
        D = D + C
    rstd = torch.rsqrt(D.float().square().mean(dim=-1) + eps)
    if norm_weight is not None:
        D = D * norm_weight
    return D, rstd


def gemm_rms(
    A: Tensor | BlockScaledOperand,  # (M, K) or (L, M, K) or varlen
    B: Tensor | BlockScaledOperand,  # (K, N) or (L, K, N) or varlen_k
    C: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    norm_weight: Optional[Tensor] = None,  # (N,) or (L, N)
    out: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    out_dtype: Optional[torch.dtype] = None,
    premult_out: Optional[Tensor] = None,  # (M, N) or (L, M, N) — pre-norm_weight snapshot
    eps: float = 1e-6,
    dynamic_scheduler: bool = False,
    tuned: bool = True,
    config: Optional[GemmConfig] = None,
    split_k: Optional[int] = 1,
    split_k_mode: int = SplitKMode.SERIAL,
    m_bins: Optional[tuple[int, ...]] = None,
    *,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """GEMM + RMS statistics + optional rowvec scaling.

    ``D_raw = A @ B (+ C)``, ``rstd = rsqrt(mean(D_raw^2) + eps)``,
    ``D_out = D_raw * norm_weight``. If ``premult_out`` is provided, ``D_raw``
    (the pre-``norm_weight`` value) is also written to it. Returns ``(D_out, rstd)``."""
    _reserve_blockscaled_out(out_dtype)
    _check_split_k_unsupported("gemm_rms", split_k)
    opA, opB = _unpack_operand(A), _unpack_operand(B)
    A, B = opA.data, opB.data
    SFA, SFB, bs_format_a, bs_format_b = _prep_blockscaled(opA, opB)
    alpha = _fold_per_tensor_scales(1.0, opA, opB)
    if SFA is not None:
        SFA, SFB = _sf_batch_canonicalize(
            SFA, SFB, A.ndim == 3 or cu_seqlens_m is not None or cu_seqlens_k is not None
        )
    default_dtype = torch.bfloat16 if SFA is not None else A.dtype
    out_dtype = default_dtype if out_dtype is None else out_dtype
    logical_shape = _gemm_out_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx)
    rstd_shape = logical_shape[:-1]
    N = logical_shape[-1]
    if out is None:
        out_shape = _fp4_storage_shape(logical_shape, out_dtype)
        out = torch.empty(out_shape, dtype=out_dtype, device=A.device)
    if out.numel() == 0:
        # When M > 0 and N == 0, mean over 0 features is NaN (matching gemm_rms_ref);
        # when M == 0 / L == 0, torch.full returns a 0-element tensor.
        return out, torch.full(rstd_shape, float("nan"), dtype=torch.float32, device=A.device)
    if A.numel() == 0 or B.numel() == 0:
        d_raw = (
            C.float().expand(logical_shape)
            if C is not None
            else torch.zeros(logical_shape, dtype=torch.float32, device=A.device)
        )
        rstd = torch.rsqrt(d_raw.square().mean(dim=-1) + eps)
        if premult_out is not None:
            _store_logical_into(premult_out, d_raw)
        if norm_weight is not None:
            if cu_seqlens_m is not None and norm_weight.ndim == 2:
                seq_idx = torch.searchsorted(
                    cu_seqlens_m[1:-1],
                    torch.arange(d_raw.shape[0], device=d_raw.device, dtype=cu_seqlens_m.dtype),
                    right=True,
                )
                d_out = d_raw * norm_weight[seq_idx].float()
            else:
                d_out = d_raw * _broadcast_bias(norm_weight.float(), out.ndim)
        else:
            d_out = d_raw
        _store_logical_into(out, d_out)
        return out, rstd
    partials = _gemm_rms_call(
        A,
        B,
        out,
        C,
        norm_weight,
        premult_out,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=tuned,
        config=config,
        m_bins=m_bins,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        alpha=alpha,
    )
    if torch.compiler.is_compiling():
        # Expose the partial sum + rsqrt directly to TorchInductor so it can fuse
        # rstd into the next kernel with zero extra kernel launch.
        rstd = torch.rsqrt(partials.sum(dim=-1) * (1.0 / N) + eps)
        return out, rstd
    return out, _rms_finalize(partials, N, eps, rstd_shape)


## ── gemm_norm_act ─────────────────────────────────────────────────────────────


def _gemm_norm_act_call(
    A: Tensor,
    B: Tensor,
    preact_out: Optional[Tensor],
    postact_out: Tensor,
    C: Optional[Tensor],
    rstd: Optional[Tensor],
    *,
    activation,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,
    dynamic_scheduler: bool,
    tuned: bool,
    config: Optional[GemmConfig] = None,
    m_bins: Optional[tuple[int, ...]] = None,
    SFA: Optional[Tensor] = None,
    SFB: Optional[Tensor] = None,
    bs_format_a: Optional[str] = None,
    bs_format_b: Optional[str] = None,
    alpha: float | Tensor = 1.0,
) -> None:
    from quack.epilogue.library import norm_act_mod

    has_alpha = scalar_mode(alpha) != 0
    mod = norm_act_mod(activation, gated=activation in gated_to_pytorch_fn_map)
    outs = {"mAuxOut": postact_out}
    store_d = preact_out is not None
    if store_d:
        outs["D"] = preact_out
    operands = {}
    if rstd is not None:
        operands["mColVecBroadcast"] = rstd
    if has_alpha:
        operands["alpha"] = alpha
    mod(
        A,
        B,
        C,
        out=outs,
        store_d=store_d,
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        m_bins=m_bins,
        split_k=1,
        **operands,
    )


def gemm_norm_act(
    A: Tensor | BlockScaledOperand,  # (M, K) or (L, M, K) or varlen
    B: Tensor | BlockScaledOperand,  # (K, N) or (L, K, N) or varlen_k
    rstd: Optional[Tensor] = None,  # (M,) or (L, M) or (total_M,) if varlen_m
    C: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) — residual
    activation: Activation = None,
    preact_out: Optional[Tensor] = None,
    postact_out: Optional[Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    postact_dtype: Optional[torch.dtype] = None,
    store_preact: bool = False,
    dynamic_scheduler: bool = False,
    tuned: bool = True,
    config: Optional[GemmConfig] = None,
    split_k: Optional[int] = 1,
    split_k_mode: int = SplitKMode.SERIAL,
    m_bins: Optional[tuple[int, ...]] = None,
    *,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,
) -> Tuple[Optional[Tensor], Tensor]:
    """GEMM + normalize + activation: PostAct = act((A @ B + C) * rstd).

    ``rstd`` is a column vector ``(M,)`` or ``(L, M)``. Returns
    ``(preact, postact)`` where ``preact`` is the normalized value before
    activation (or ``None`` if ``store_preact=False`` and ``preact_out=None``)."""
    _reserve_blockscaled_out(out_dtype)
    _reserve_blockscaled_out(postact_dtype)
    _check_split_k_unsupported("gemm_norm_act", split_k)
    opA, opB = _unpack_operand(A), _unpack_operand(B)
    A, B = opA.data, opB.data
    SFA, SFB, bs_format_a, bs_format_b = _prep_blockscaled(opA, opB)
    alpha = _fold_per_tensor_scales(1.0, opA, opB)
    if SFA is not None:
        SFA, SFB = _sf_batch_canonicalize(
            SFA, SFB, A.ndim == 3 or cu_seqlens_m is not None or cu_seqlens_k is not None
        )
    is_gated = activation in gated_to_pytorch_fn_map
    default_dtype = torch.bfloat16 if SFA is not None else A.dtype
    out_dtype = default_dtype if out_dtype is None else out_dtype
    postact_dtype = default_dtype if postact_dtype is None else postact_dtype
    out_shape = _gemm_out_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx)
    postact_shape = (*out_shape[:-1], out_shape[-1] // 2) if is_gated else out_shape
    if preact_out is None and store_preact:
        preact_out = torch.empty(
            _fp4_storage_shape(out_shape, out_dtype), dtype=out_dtype, device=A.device
        )
    if postact_out is None:
        postact_out = torch.empty(
            _fp4_storage_shape(postact_shape, postact_dtype), dtype=postact_dtype, device=A.device
        )
    if postact_out.numel() == 0:
        return preact_out, postact_out
    if A.numel() == 0 or B.numel() == 0:
        d_f = (
            C.float().expand(out_shape)
            if C is not None
            else torch.zeros(out_shape, dtype=torch.float32, device=A.device)
        )
        if rstd is not None:
            d_f = d_f * rstd.float().unsqueeze(-1)
        if preact_out is not None:
            _store_logical_into(preact_out, d_f)
        if is_gated:
            postact = gated_to_pytorch_fn_map[activation](d_f[..., ::2], d_f[..., 1::2])
        else:
            postact = act_to_pytorch_fn_map[activation](d_f)
        _store_logical_into(postact_out, postact)
        return preact_out, postact_out
    _gemm_norm_act_call(
        A,
        B,
        preact_out,
        postact_out,
        C,
        rstd,
        activation=activation,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=tuned,
        config=config,
        m_bins=m_bins,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        alpha=alpha,
    )
    return preact_out, postact_out


gemm_norm_gated = gemm_norm_act


def gemm_norm_act_ref(
    A: Tensor,
    B: Tensor,
    rstd: Optional[Tensor] = None,  # (M,) or (L, M)
    C: Optional[Tensor] = None,
    activation: Activation = None,
    store_preact: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    postact_dtype: Optional[torch.dtype] = None,
) -> Tuple[Optional[Tensor], Tensor]:
    """Reference: preact = (A @ B + C) * rstd, postact = act(preact)."""
    is_gated = activation in gated_to_pytorch_fn_map
    out_dtype = A.dtype if out_dtype is None else out_dtype
    postact_dtype = A.dtype if postact_dtype is None else postact_dtype
    fn = torch.bmm if A.ndim == 3 else torch.mm
    D = fn(A, B)
    if C is not None:
        D = D + C
    if rstd is not None:
        D = D * rstd.unsqueeze(-1)
    preact = D.to(out_dtype) if store_preact else None
    if is_gated:
        gate = D[..., ::2]
        up = D[..., 1::2]
        postact = gated_to_pytorch_fn_map[activation](gate, up).to(postact_dtype)
    else:
        postact = act_to_pytorch_fn_map[activation](D).to(postact_dtype)
    return preact, postact


gemm_norm_gated_ref = gemm_norm_act_ref
