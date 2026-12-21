# Copyright (c) 2025, Tri Dao
"""Public PyTorch GEMM interface for QuACK.

Architecture and runtime design (layered runtime, operand containers, config
legality, trace-time layout lowering, and ``torch.compile`` integration) are
documented in ``docs/gemm_interface_design.md``.
"""

from functools import partial
from typing import Optional, Tuple, Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from quack.blockscaled.operand import (
    BlockScaledFormat,
    BlockScaledOperand,
    QuantizedOut,
)

# SplitKMode lives in the config leaf because the kernel layer needs it at import time.
from quack.gemm_config import (
    GemmConfig,
    SplitKMode as SplitKMode,
    split_k_request,
    default_config as default_config,
)

from quack.compile_utils import tensor_align_elems
from quack.cute_dsl_utils import get_device_capacity
from quack.epilogue.library import linear
from quack.epilogue.ops import Scalar
from quack.gemm_runtime.autotune import symmetric_config_valid
from quack.gemm_runtime.geometry import (
    alloc_outputs,
    batch_scales,
    blockscaled_output_dtype,
    fold_per_tensor_scales,
    output_buffer,
    output_shape as _gemm_out_shape,
    pad_packed_inputs,
    require_shape,
    scale_shape,
    storage_shape as _fp4_storage_shape,
    validate_blockscaled_pair,
    validate_scale_buffer,
)
from quack.gemm_runtime.host import (
    BoundedPlanCache,
    interleave_concat,
    run_gemm_epi_plan,
    validate_empty_k_concat,
)
from quack.gemm_runtime.identity import GemmMod
from quack.gemm_runtime.torch_op import compile_call
from quack.gemm_tvm_ffi_utils import tensor_key, scalar_mode
from quack.gemm_symmetric import gemm_symmetric as gemm_symmetric_dispatch
from quack.operand_transform.host import PackedWeight, TransformedOperand
from quack.rms_final_reduce import rms_final_reduce
from quack.rounding import RoundingMode


def _broadcast_bias(bias: Tensor, out_ndim: int) -> Tensor:
    return bias if (bias.ndim == 1 or out_ndim == 2) else bias.unsqueeze(-2)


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
    bias_name: str = "bias",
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
        if bias_name in concat_layout and bias is not None:
            bias = interleave_concat(bias, is_vec=True)
        if "C" in concat_layout and C is not None:
            C = interleave_concat(C)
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
        if bias_name == "col_bias":
            acc = acc + bias.float().unsqueeze(-1)
        elif cu_seqlens_m is not None and bias.ndim == 2:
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


def _swiglu_dsv4(gate: Tensor, up: Tensor, limit: float = 10.0) -> Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def _swiglu_dsv4_tanh(gate: Tensor, up: Tensor, limit: float = 10.0) -> Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return _silu_tanh(gate) * up


def _situglu(gate: Tensor, up: Tensor, beta1: float = 4.0, beta2: float = 25.0) -> Tensor:
    return (beta1 * torch.tanh(gate / beta1) * torch.sigmoid(gate)) * (
        beta2 * torch.tanh(up / beta2)
    )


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
    "swiglu_dsv4": _swiglu_dsv4,
    "swiglu_dsv4-tanh": _swiglu_dsv4_tanh,
    "swiglu_oai": lambda gate, up: gate * torch.sigmoid(1.702 * gate) * (up + 1),
    "swiglu_oai-tanh": _swiglu_oai_tanh,
    "situglu": _situglu,
    "situglu-tanh": _situglu,
    "reglu": lambda gate, up: F.relu(gate) * up,
    "geglu": lambda gate, up: F.gelu(gate, approximate="tanh") * up,
    "glu": lambda gate, up: torch.sigmoid(gate) * up,
}


ActActivation = Literal[None, "silu", "silu-tanh", "relu", "relu_sq", "gelu_tanh_approx", "tanh"]
GatedActivation = Literal[
    "swiglu",
    "swiglu-tanh",
    "swiglu_dsv4",
    "swiglu_dsv4-tanh",
    "swiglu_oai",
    "swiglu_oai-tanh",
    "situglu",
    "situglu-tanh",
    "reglu",
    "geglu",
    "glu",
]
Activation = ActActivation | GatedActivation


_OutputDtype = torch.dtype | BlockScaledFormat | str | QuantizedOut
_Output = Tensor | BlockScaledOperand


def _reserve_blockscaled_out(out_dtype) -> None:
    if _resolve_blockscaled_out(out_dtype) is not None:
        raise NotImplementedError(
            f"blockscaled output {out_dtype} is not supported by this wrapper"
        )


def _resolve_blockscaled_out(dtype) -> QuantizedOut | None:
    if isinstance(dtype, QuantizedOut):
        return dtype
    if isinstance(dtype, (str, BlockScaledFormat)):
        return QuantizedOut(dtype)
    return None


def _alloc_blockscaled_out(
    out_shape, fmt: BlockScaledFormat, device, num_varlen_batches=None, *, col=False
):
    """Allocate values and blocked scale factors using the store's logical dimensions."""
    fp4 = fmt.qdata_dtype == torch.float4_e2m1fn_x2
    if fp4 and col:
        raise ValueError("column-direction quantized output supports fp8 values only")
    align = 32 if fp4 else 16
    if out_shape[-1] % align:
        raise ValueError(f"quantized output requires N % {align} == 0 (16 B rows)")
    shape = scale_shape(out_shape, fmt.sf_vec_size, col, num_varlen_batches)
    return (
        torch.empty(
            _fp4_storage_shape(out_shape, fmt.qdata_dtype), dtype=fmt.qdata_dtype, device=device
        ),
        torch.empty(shape, dtype=fmt.scale_dtype, device=device),
    )


def _values(out):
    return out.qdata if isinstance(out, BlockScaledOperand) else out


def _output(name, out, shape, dtype, device, cu_m, operands):
    """Bind the value buffer and optional scale stores for D or the activation."""
    spec = _resolve_blockscaled_out(dtype)
    if spec is None:
        if isinstance(out, BlockScaledOperand):
            raise ValueError(f"{name} requires a blockscaled dtype for a quantized output")
        return output_buffer(name, out, shape, dtype, device)
    if spec.transposed:
        raise ValueError("transposed=True is only supported by gemm and gemm_add")
    fmt, dim, pts = spec.format, spec.dim, spec.per_tensor_scale
    if out is None:
        batches = cu_m.shape[0] - 1 if cu_m is not None else None
        values, sf = _alloc_blockscaled_out(shape, fmt, device, batches, col=dim == -2)
    else:
        if not isinstance(out, BlockScaledOperand) or out.format != fmt or out.quant_dim != dim:
            raise ValueError(
                f"{name} requires a {fmt.name} BlockScaledOperand with quant_dim={dim}"
            )
        values, sf = out.qdata, out.scale
        require_shape(name, values, _fp4_storage_shape(shape, fmt.qdata_dtype))
        # A caller-owned container must still decode its buffers after the write.
        # Never compare device scale values or replace the caller's scale tensor.
        if pts is not None and pts is not out.per_tensor_scale:
            raise ValueError(f"set per_tensor_scale on preallocated {name}, not on QuantizedOut")
        pts = out.per_tensor_scale
    aux = name == "postact_out"
    key = "mAuxSFD" if aux else "mSFD"
    operands[key + ("Col" if dim == -2 else "")] = sf.unsqueeze(0) if sf.ndim == 5 else sf
    if pts is not None:
        if isinstance(pts, Tensor):
            pts = pts.float().reshape(1)
            norm_const = pts.reciprocal()
        else:
            norm_const = 1.0 / pts
            pts = torch.full((1,), float(pts), dtype=torch.float32, device=device)
        operands["aux_sfd_norm_const" if aux else "sfd_norm_const"] = norm_const
    if out is not None:
        return out
    return BlockScaledOperand(values, sf, fmt, per_tensor_scale=pts, quant_dim=dim)


def _store_empty_k(out, val, cu_m):
    """Store the fp32 epilogue result when there was no MMA or device epilogue."""
    if not isinstance(out, BlockScaledOperand):
        _store_logical_into(out, val)
        return
    from quack.blockscaled.quantize import (
        _quantize_nvfp4,
        pack_scale_2d_to_blocked_contig,
        quantize_mx,
    )

    fmt, dim = out.format, out.quant_dim
    vec = fmt.sf_vec_size
    sf = out.scale.unsqueeze(0) if out.scale.ndim == 5 else out.scale
    validate_scale_buffer("out", sf, out.qdata, cu_m, dim == -2)
    if cu_m is not None:
        # Give each sequence its own 128-row stripes before reducing. Keep
        # offsets on device even for a graph with a zero contraction extent.
        rows = torch.arange(val.shape[0], device=val.device)
        seq = torch.searchsorted(cu_m[1:-1], rows, right=True)
        start = cu_m[seq]
        padded_rows = rows - start + (start // 128 + seq) * 128
        rm = scale_shape(val.shape, vec, False, cu_m.shape[0] - 1)[1]
        val = val.new_zeros((rm * 128, val.shape[1])).index_copy_(0, padded_rows, val)
    pad = -val.shape[dim] % vec
    if pad:
        val = F.pad(val, (0, pad) if dim == -1 else (0, 0, 0, pad))
    val = val.contiguous()
    if fmt.has_per_tensor_scale:
        q, sc, _ = _quantize_nvfp4(val, vec, out.per_tensor_scale, min_scale=0.0)
    else:
        q, sc = quantize_mx(val, fmt.name, dim=dim, scaling_mode="rceil")
    dst = out.qdata.view(torch.uint8)
    q = q.view(torch.uint8)
    if cu_m is not None:
        q = q.index_select(0, padded_rows)
    dst.copy_(q[..., : dst.shape[-2], : dst.shape[-1]])
    packed = pack_scale_2d_to_blocked_contig(sc if dim == -1 else sc.mT.contiguous())
    sf[:, : packed.shape[1], : packed.shape[2]].copy_(packed)


def _gemm_inputs(A, B, c=None):
    """Storage tensors for allocation and empty cases. The mod gets the original
    containers so it owns scale folding and transform binding."""
    if type(A) is Tensor and type(B) is Tensor:
        return A, B, A.dtype
    if isinstance(A, BlockScaledOperand) and isinstance(B, BlockScaledOperand):
        # The mod validates nonempty pairs. Empty operands can return before it.
        if A.qdata.numel() == 0 or B.qdata.numel() == 0:
            validate_blockscaled_pair(A, B)
        return A.qdata, B.qdata, blockscaled_output_dtype(c)
    a = A.data if isinstance(A, TransformedOperand) else A
    if isinstance(a, Tensor) and isinstance(B, Tensor):
        return a, B, a.dtype
    if isinstance(B, PackedWeight):  # layout-owning, not an ordinary dense B
        raise NotImplementedError("PackedWeight requires gemm() or a decorated epilogue")
    raise TypeError(
        "expected dense tensors or BlockScaledOperand for both A and B; "
        "tuples are no longer accepted"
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


def gemm(
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (M, total_K) if varlen_k or (whatever, K) if gather_A with varlen_m or (M, whatever) if gather_A with varlen_k
    # For blockscaled (MXFP8/MXFP4/NVFP4/MXFP6): a BlockScaledOperand container
    # carrying the blocked (rm, rk, 32, 4, 4) / (L, rm, rk, 32, 4, 4) scale factors.
    A: Tensor | BlockScaledOperand | TransformedOperand,
    B: Tensor
    | BlockScaledOperand
    | PackedWeight,  # (K, N) or (L, K, N) or (total_K, N) if varlen_k
    *,
    c: Optional[Tensor] = None,
    beta: float | Tensor = 1.0,
    ag_args=None,
    # (M, N) or (L, M, N) or (total_M, N) if varlen_m; a BlockScaledOperand
    # container for a quantized output (matching the out_dtype format).
    out: Optional[_Output] = None,
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    alpha: float | Tensor = 1.0,
    out_dtype: Optional[_OutputDtype] = None,
    cu_seqlens_m: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    A_idx: Optional[Tensor] = None,  # (total_M,) or (total_K,) indices for gather_A when varlen
    batch_idx_permute: Optional[Tensor] = None,  # (L,) permutation of batch indices for scheduler
    dynamic_scheduler: bool = False,
    tuned: bool = True,
    rounding_mode: int = RoundingMode.RN,
    sr_seed: int | Tensor = 0,
    concat_layout: tuple | None = None,  # tensors whose non-contiguous dim is concat [gate; up]
    split_k: Optional[int] = None,  # defer to config/tuner; 1 explicitly forbids splitting
    split_k_mode: int = SplitKMode.SERIAL,  # SERIAL/SEPARATE deterministic; PARALLEL fastest (arrival-order)
    config: Optional[GemmConfig] = None,
    m_bins: Optional[tuple[int, ...]] = None,
) -> _Output:
    """Return alpha * (A @ B) + beta * c + bias. Only A and B are positional.

    Use out=c for in-place addition. Other overlapping views are unsupported.
    With cu_seqlens_m, c and out must be N-major (unit stride along N).
    With staged split-K bias must not overlap the destination.
    Pass a format name, BlockScaledFormat or QuantizedOut as out_dtype to return
    a BlockScaledOperand. For example, QuantizedOut("mxfp8", dim=-2) scales along M.
    """
    has_beta = scalar_mode(beta) != 0
    if c is None and has_beta:
        raise ValueError("beta requires c")
    spec = _resolve_blockscaled_out(out_dtype)
    out_transposed = spec is not None and spec.transposed
    transformed = isinstance(A, TransformedOperand) or isinstance(B, PackedWeight)
    if transformed and (
        cu_seqlens_m is not None
        or cu_seqlens_k is not None
        or A_idx is not None
        or batch_idx_permute is not None
        or concat_layout
        or spec is not None
        or ag_args is not None
        or (split_k not in (1, None) and split_k_mode == SplitKMode.SEPARATE)
    ):
        raise NotImplementedError("Transformed operands require dense GEMM without staged split_k")
    if out_transposed:
        # Compute D.T directly so its rows are contiguous along the consumer's K.
        # All epilogue inputs follow the same coordinate change as the product.
        if (
            cu_seqlens_m is not None
            or A_idx is not None
            or batch_idx_permute is not None
            or ag_args is not None
        ):
            raise ValueError(
                "transposed output does not support ragged M, gather, batch permutation or AllGather"
            )
        A, B = B.mT, A.mT
        c = c.mT if c is not None else None
        spec = QuantizedOut(spec.format, per_tensor_scale=spec.per_tensor_scale)
        if concat_layout:
            swap = {"A": "B", "B": "A", "bias": "col_bias"}
            concat_layout = tuple(swap.get(key, key) for key in concat_layout)
    if isinstance(B, PackedWeight):
        if not isinstance(A, Tensor):
            raise TypeError("PackedWeight requires a dense activation tensor")
        a, b, n_out = A, B.blob, B.n_out
        default_dtype = a.dtype
    else:
        a, b, default_dtype = _gemm_inputs(A, B, c)
        n_out = None
    operands = {}
    out_op = None
    bias_name = "col_bias" if out_transposed else "bias"
    if spec is not None:
        out_shape = _gemm_out_shape(a, b, cu_seqlens_m, cu_seqlens_k, A_idx)
        split_k = split_k_request(split_k, split_k_mode, True, config)
        out_op = _output("out", out, out_shape, spec, a.device, cu_seqlens_m, operands)
        out = out_op.qdata
        if not out.numel():
            return out_op
        if not a.numel() or not b.numel():
            if rounding_mode == RoundingMode.RS:
                raise NotImplementedError("K=0 GEMM does not support stochastic rounding")
            if concat_layout:
                validate_empty_k_concat(
                    linear,
                    concat_layout,
                    a,
                    b,
                    out,
                    {**operands, "c": c, bias_name: bias},
                    cu_seqlens_m,
                    cu_seqlens_k,
                    isinstance(A, BlockScaledOperand),
                )
            val = torch.empty(out_shape, dtype=torch.float32, device=a.device)
            _empty_k_matmul_into(
                val,
                C=c,
                beta=beta,
                bias=bias,
                bias_name=bias_name,
                cu_seqlens_m=cu_seqlens_m,
                concat_layout=concat_layout,
            )
            _store_empty_k(out_op, val, cu_seqlens_m)
            return out_op
        out_dtype = out.dtype
    else:
        assert not isinstance(out, BlockScaledOperand), (
            "a BlockScaledOperand out requires a blockscaled out_dtype"
        )
        if out is not None:
            out_dtype = out.dtype
        elif out_dtype is None:
            out_dtype = default_dtype
        if (
            a.numel() == 0
            or b.numel() == 0
            or (out is not None and out.numel() == 0)
            or (A_idx is not None and A_idx.numel() == 0 and cu_seqlens_m is not None)
            or (out is None and n_out == 0)
            or (cu_seqlens_k is not None and cu_seqlens_k.shape[0] == 1)
        ):
            split_k_request(split_k, split_k_mode, True, config)
            n_full = None
            if isinstance(B, PackedWeight):
                if a.ndim != 2:
                    raise ValueError("PackedWeight requires a 2D activation matrix")
                n_full, n_out = B.padded_n, B.logical_n
                if a.shape[-1] != B.k:
                    raise ValueError(f"K mismatch: activations K={a.shape[-1]}, blob K={B.k}")
                for name, value in (("c", c), ("bias", bias)):
                    if value is not None and value.shape[-1] not in (n_out, n_full):
                        raise ValueError(
                            f"{name} must span logical or padded N ({n_out} or {n_full})"
                        )
            # Only caller-owned storage needs the kernel's padded width. With no
            # launch, compute directly in logical coordinates, even for packed FP4.
            n = n_out if out is None else n_full
            shape = _gemm_out_shape(a, b, cu_seqlens_m, cu_seqlens_k, A_idx, n_override=n)
            out = output_buffer("out", out, shape, out_dtype, a.device)
            if not out.numel() or n_out == 0:
                return out
            if rounding_mode == RoundingMode.RS:
                raise NotImplementedError("K=0 GEMM does not support stochastic rounding")
            if n_out is not None and n_out != n_full:
                if n == n_full:
                    operands["c"] = c
                    operands["bias"] = bias
                    pad_packed_inputs(linear, a.shape[-2], n_out, n_full, operands)
                    c, bias = operands["c"], operands["bias"]
                else:
                    c = c[..., :n] if c is not None else None
                    bias = bias[..., :n] if bias is not None else None
            _empty_k_matmul_into(
                out,
                C=c,
                beta=beta,
                bias=bias,
                cu_seqlens_m=cu_seqlens_m,
                concat_layout=concat_layout,
            )
            return out

    if scalar_mode(alpha) != 0:
        operands["alpha"] = alpha
    if has_beta:
        operands["beta"] = beta
    if bias is not None:
        operands[bias_name] = bias
    elif concat_layout and bias_name in concat_layout:
        concat_layout = tuple(k for k in concat_layout if k != bias_name)
    if rounding_mode == RoundingMode.RS or isinstance(sr_seed, Tensor):
        operands["sr_seed"] = sr_seed
    add_to_output = (
        c is not None
        and c is out
        and "beta" not in operands
        and out_dtype in (torch.float32, torch.bfloat16, torch.float16)
        and rounding_mode == RoundingMode.RN
        and _same_c_out_concat(concat_layout)
    )
    result = linear(
        A,
        B,
        c=None if add_to_output else c,
        out=None if out is None else {"D": out},
        out_dtype=out_dtype,
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        concat_layout=concat_layout,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        ag_args=ag_args,
        add_to_output=add_to_output,
        rounding_mode=rounding_mode,
        m_bins=m_bins,
        split_k=split_k,
        split_k_mode=split_k_mode,
        **operands,
    )
    return out_op if out_op is not None else result["D"]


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
    *,
    c: Optional[Tensor] = None,
    beta: float | Tensor = 1.0,
) -> Tensor:
    """Reference implementation for GEMM with pre-allocated output."""
    if c is not None:
        return gemm_add_ref(
            A,
            B,
            c,
            bias=bias,
            out=out,
            alpha=alpha,
            beta=beta,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            out_dtype=out_dtype,
            concat_layout=concat_layout,
        )
    if scalar_mode(beta) != 0:
        raise ValueError("beta requires c")

    out_dtype = A.dtype if out_dtype is None else out_dtype
    if concat_layout:
        if "A" in concat_layout:
            A = interleave_concat(A)
        if "B" in concat_layout:
            B = interleave_concat(B)
        if "bias" in concat_layout and bias is not None:
            bias = interleave_concat(bias, is_vec=True)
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

    validate_blockscaled_pair(A, B)
    assert A.format.sf_vec_size == B.format.sf_vec_size
    # Keep per-tensor scales outside the contraction, as in the actual kernel.
    SFA, SFB = batch_scales(A.scale, B.scale, True)
    sf_vec = A.format.sf_vec_size
    batched = A.ndim == 3
    a3 = A.qdata if batched else A.qdata.unsqueeze(0)
    b3 = (B.qdata if batched else B.qdata.unsqueeze(0)).mT
    a_val = dequant_operand(a3, A.format)
    b_val = dequant_operand(b3, B.format)
    l, m, k = a_val.shape
    n = b_val.shape[1]
    sfa = unpack_scale_blocked_to_2d(SFA, m, k // sf_vec).float()
    sfb = unpack_scale_blocked_to_2d(SFB, n, k // sf_vec).float()
    a_dq = a_val * sfa.repeat_interleave(sf_vec, dim=-1)
    b_dq = b_val * sfb.repeat_interleave(sf_vec, dim=-1)
    out = torch.einsum("lmk,lnk->lmn", a_dq, b_dq)
    for scale in (A.per_tensor_scale, B.per_tensor_scale):  # NVFP4 per-tensor scales
        if scale is not None:
            out = out * scale
    if not (isinstance(alpha, float) and alpha == 1.0):
        out = out * alpha
    out = out.to(out_dtype)
    return out if batched else out.squeeze(0)


def gemm_add(A, B, C, out=None, **kwargs):
    """Residual spelling of gemm. Pass options after out by keyword."""
    return gemm(A, B, c=C, out=out, **kwargs)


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
    # A zero residual must not introduce an intermediate low-precision rounding.
    out_dtype = out.dtype if out is not None else (out_dtype or A.dtype)
    if out_dtype == torch.float32:
        A, B, C = A.float(), B.float(), C.float()
    if concat_layout:
        if "A" in concat_layout:
            A = interleave_concat(A)
        if "B" in concat_layout:
            B = interleave_concat(B)
        if "bias" in concat_layout and bias is not None:
            bias = interleave_concat(bias, is_vec=True)
        if "C" in concat_layout:
            C = interleave_concat(C)
    if cu_seqlens_m is None and cu_seqlens_k is None:
        if isinstance(alpha, float) and isinstance(beta, float) and A.ndim == 2:
            dt_kw = {} if out_dtype == A.dtype else {"out_dtype": out_dtype}
            out = torch.addmm(C, A, B, alpha=alpha, beta=beta, out=out, **dt_kw)
        else:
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
    return A.new_empty(_fp4_storage_shape(_gemm_out_shape(A, B), dt), dtype=dt)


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
    return A.new_empty(_fp4_storage_shape(_gemm_out_shape(A, B), dt), dtype=dt)


def gemm_add_inplace(A, B, out, **kwargs) -> None:
    """In-place spelling used as a callback by linear and MLP backward."""
    gemm(A, B, c=out, out=out, **kwargs)


def _activation_outputs(shape, device, cu_m, gated, store_d, pre, post):
    """Bind the two independent stores shared by activation and norm-activation."""
    operands = {}
    aux_shape = (*shape[:-1], shape[-1] // 2) if gated else shape
    pre_buf, pre_dtype = pre
    post_buf, post_dtype = post
    pre_out = None
    if store_d:
        pre_out = _output("preact_out", pre_buf, shape, pre_dtype, device, cu_m, operands)
    elif _resolve_blockscaled_out(pre_dtype) is not None:
        raise ValueError("quantized out_dtype requires a stored preactivation")
    post_out = _output("postact_out", post_buf, aux_shape, post_dtype, device, cu_m, operands)
    return pre_out, post_out, operands


def gemm_act(
    # For blockscaled: a BlockScaledOperand container - see gemm().
    # (M, K) or (L, M, K) or (total_M, K) if varlen_m or (whatever, K) if gather_A with varlen_m
    A: Tensor | BlockScaledOperand | TransformedOperand,
    B: Tensor | BlockScaledOperand,  # (K, N) or (L, K, N)
    C: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    bias: Optional[Tensor] = None,  # (N,) or (L, N)
    activation: Activation = None,
    alpha: float | Tensor = 1.0,  # pre-activation accumulator scale
    preact_out: Optional[_Output] = None,
    postact_out: Optional[_Output] = None,  # gated activations halve logical N
    out_dtype: Optional[_OutputDtype] = None,
    postact_dtype: Optional[_OutputDtype] = None,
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
) -> Tuple[Optional[_Output], _Output]:
    """GEMM with activation (or gated activation) and optional output tensors.

    ``alpha`` scales the accumulator before the activation
    (``postact = act(alpha * A @ B + C + bias)``). It is applied in fp32 and
    may be a float or a 1-element CUDA tensor; 1.0 keeps the alpha-free
    epilogue. Pass ``QuantizedOut`` as ``out_dtype`` or ``postact_dtype`` to
    quantize the saved preactivation or activation independently."""
    from quack.epilogue.library import linear_act_mod

    a, b, default_dtype = _gemm_inputs(A, B)
    is_gated = activation in gated_to_pytorch_fn_map
    out_dtype = default_dtype if out_dtype is None else out_dtype
    postact_dtype = default_dtype if postact_dtype is None else postact_dtype
    out_shape = _gemm_out_shape(a, b, cu_seqlens_m, cu_seqlens_k, A_idx)
    store_d = store_preact or preact_out is not None
    split_k = split_k_request(split_k, split_k_mode, store_d, config)
    preact_out, postact_out, operands = _activation_outputs(
        out_shape,
        a.device,
        cu_seqlens_m,
        is_gated,
        store_d,
        (preact_out, out_dtype),
        (postact_out, postact_dtype),
    )
    if _values(postact_out).numel() == 0:
        return preact_out, postact_out
    mod = linear_act_mod(activation, gated=is_gated)
    if bias is not None:
        operands["mRowVecBroadcast"] = bias
    concat_layout = _resolve_bias_concat_key(bias, concat_layout)
    if a.numel() == 0 or b.numel() == 0:
        if concat_layout:
            validate_empty_k_concat(
                mod,
                concat_layout,
                a,
                b,
                _values(preact_out),
                {**operands, "c": C, "mAuxOut": _values(postact_out)},
                cu_seqlens_m,
                cu_seqlens_k,
                isinstance(A, BlockScaledOperand),
            )
        preact = torch.empty(out_shape, dtype=torch.float32, device=a.device)
        base_concat = (
            tuple(k for k in concat_layout if k not in ("out", "mAuxOut"))
            if concat_layout
            else None
        )
        _empty_k_matmul_into(
            preact,
            C=C,
            bias=bias,
            bias_name="mRowVecBroadcast",
            cu_seqlens_m=cu_seqlens_m,
            concat_layout=base_concat,
        )
        if preact_out is not None:
            preact_save = (
                _deinterleave_concat(preact, _values(preact_out))
                if (concat_layout and "out" in concat_layout)
                else preact
            )
            _store_empty_k(preact_out, preact_save, cu_seqlens_m)
        if is_gated:
            postact = gated_to_pytorch_fn_map[activation](preact[..., ::2], preact[..., 1::2])
        else:
            postact = act_to_pytorch_fn_map[activation](preact)
        if concat_layout and "mAuxOut" in concat_layout:
            postact = _deinterleave_concat(postact, _values(postact_out))
        _store_empty_k(postact_out, postact, cu_seqlens_m)
        return preact_out, postact_out
    if scalar_mode(alpha) != 0:
        operands["alpha"] = alpha
    mod(
        A,
        B,
        c=C,
        out={"D": _values(preact_out), "mAuxOut": _values(postact_out)},
        store_d=preact_out is not None,
        concat_layout=concat_layout,
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        m_bins=m_bins,
        split_k=split_k,
        split_k_mode=split_k_mode,
        **operands,
    )
    return preact_out, postact_out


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
    A: Tensor | BlockScaledOperand | TransformedOperand,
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
    from quack.epilogue.library import dact_mod, dgated_mod

    _reserve_blockscaled_out(out_dtype)
    _reserve_blockscaled_out(postact_dtype)
    a, b, default_dtype = _gemm_inputs(A, B)
    is_dgated = activation in gated_to_pytorch_fn_map
    # The packed gradient and preactivation share a two-lane storage format.
    if out_dtype is None:
        out_dtype = PreAct.dtype if is_dgated else default_dtype
    postact_dtype = PreAct.dtype if postact_dtype is None else postact_dtype
    varlen_m = cu_seqlens_m is not None
    m_packed = is_dgated and not varlen_m and PreAct.stride(-1) != 1 and PreAct.stride(-2) == 1
    postact_shape = _gemm_out_shape(a, b, cu_seqlens_m, cu_seqlens_k, A_idx)
    if m_packed:
        out_shape = (*postact_shape[:-2], postact_shape[-2] * 2, postact_shape[-1])
    elif is_dgated:
        out_shape = (*postact_shape[:-1], postact_shape[-1] * 2)
    else:
        out_shape = postact_shape
    split_k = split_k_request(split_k, split_k_mode, True, config)
    if m_packed and dx_out is None:
        dx_out = torch.empty_like(PreAct, dtype=out_dtype)
    dx_out = output_buffer("dx_out", dx_out, out_shape, out_dtype, a.device)
    postact_out = output_buffer("postact_out", postact_out, postact_shape, postact_dtype, a.device)
    if dx_out.numel() == 0 or a.numel() == 0 or b.numel() == 0:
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
            results.append(torch.zeros(colvec_shape, dtype=torch.float32, device=a.device))
        return tuple(results)
    mod = (dgated_mod if is_dgated else dact_mod)(activation, has_reduce=colvec_reduce)
    operands = {"preact": PreAct}
    if colvec_scale is not None:
        operands["mColVecBroadcast"] = colvec_scale
    res = mod(
        A,
        B,
        out={"D": dx_out, "mAuxOut": postact_out},
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        m_bins=m_bins,
        split_k=split_k,
        split_k_mode=split_k_mode,
        **operands,
    )
    results = [dx_out, postact_out]
    if colvec_reduce:
        results.append(res["mColVecReduce"])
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
    capacity = get_device_capacity(A.device)[0]
    if config is not None:
        _validate_symmetric_config(config, capacity, SFA is not None)
        tile_m, tile_n = config.tile_m, config.tile_n
        cluster_m, cluster_n = config.cluster_m, config.cluster_n
        pingpong = config.pingpong
        max_swizzle = config.max_swizzle_size
        tile_k = config.tile_k
        dyn_p = config.dynamic(dynamic_scheduler)
    else:
        tile_m, tile_n, cluster_m, pingpong = _symmetric_gemm_config(capacity)
        cluster_n, max_swizzle, tile_k = 1, 8, None
        dyn_p = dynamic_scheduler or (capacity >= 10)
    semaphore = (
        torch.zeros(1, dtype=torch.int32, device=A.device) if (dyn_p and capacity <= 9) else None
    )
    return gemm_symmetric_dispatch(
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
        persistent=config.persistent if config is not None else True,
        use_pdl=config.use_pdl if config is not None else True,
        is_dynamic_persistent=dyn_p,
        max_swizzle_size=max_swizzle,
        alpha=alpha,
        beta=beta,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        b_kn=True,
        cu_seqlens_k=cu_seqlens_k,
    )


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
            plan, shape, dtype = entry
            D = D_in if D_in is not None else torch.empty(shape, dtype=dtype, device=A.device)
            run_gemm_epi_plan(
                plan,
                A,
                B,
                D,
                None if plan.epi_static is not None else {"c": C, "alpha": alpha, "beta": beta},
                tile_count_semaphore=torch.zeros(1, dtype=torch.int32, device=A.device)
                if plan.scheduler_uses_semaphore
                else None,
                cu_seqlens_k=cu_seqlens_k,
                SFA=SFA,
                SFB=SFB,
            )
            return {"D": D}

        shape = _gemm_out_shape(A, B, cu_seqlens_k=cu_seqlens_k)
        D = alloc_outputs(self, shape, A, out, True, out_dtype, ())["D"]
        plan = _gemm_symmetric_execute(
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
        self._call_cache[ck] = (plan, shape, D.dtype)
        return {"D": D}

    def __call__(
        self,
        A,
        B,
        *,
        c=None,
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
        C = c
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
    if split_k not in (None, 1):
        raise NotImplementedError("gemm_symmetric does not support split_k > 1")
    SFA = SFB = bs_format_a = bs_format_b = None
    if isinstance(A, BlockScaledOperand) and isinstance(B, BlockScaledOperand):
        validate_blockscaled_pair(A, B)
        bs_format_a, bs_format_b = A.format.name, B.format.name
        if bs_format_a != bs_format_b:
            raise ValueError("gemm_symmetric requires matching A/B formats")
        alpha = fold_per_tensor_scales(alpha, A, B)
        SFA, SFB = batch_scales(A.scale, B.scale, A.ndim == 3 or cu_seqlens_k is not None)
        A, B = A.qdata, B.qdata
    elif not isinstance(A, Tensor) or not isinstance(B, Tensor):
        raise TypeError("gemm_symmetric requires dense tensors or two BlockScaledOperand inputs")
    eff_out_dtype = (
        out.dtype
        if out is not None
        else (
            out_dtype if out_dtype is not None else (torch.bfloat16 if SFA is not None else A.dtype)
        )
    )
    out_shape = _gemm_out_shape(A, B, cu_seqlens_k=cu_seqlens_k)
    if (out.numel() == 0) if out is not None else any(d == 0 for d in out_shape):
        require_shape("out", out, out_shape)
        return (
            out if out is not None else torch.empty(out_shape, dtype=eff_out_dtype, device=A.device)
        )
    if A.numel() == 0 or B.numel() == 0:
        require_shape("out", out, out_shape)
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
        c=C,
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
    A: Tensor | BlockScaledOperand | TransformedOperand,  # (M, K) or (L, M, K) or varlen
    B: Tensor | BlockScaledOperand,  # (K, N) or (L, K, N) or varlen_k
    C: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) if varlen_m
    norm_weight: Optional[Tensor] = None,  # (N,) or (L, N)
    out: Optional[_Output] = None,
    out_dtype: Optional[_OutputDtype] = None,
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
) -> Tuple[_Output, Tensor]:
    """GEMM + RMS statistics + optional rowvec scaling.

    ``D_raw = A @ B (+ C)``, ``rstd = rsqrt(mean(D_raw^2) + eps)``,
    ``D_out = D_raw * norm_weight``. If ``premult_out`` is provided, ``D_raw``
    (the pre-``norm_weight`` value) is also written to it. ``QuantizedOut`` applies
    to ``D_out`` only. Returns ``(D_out, rstd)``."""
    from quack.epilogue.library import sq_reduce_mod

    a, b, default_dtype = _gemm_inputs(A, B)
    out_dtype = default_dtype if out_dtype is None else out_dtype
    logical_shape = _gemm_out_shape(a, b, cu_seqlens_m, cu_seqlens_k, A_idx)
    rstd_shape = logical_shape[:-1]
    N = logical_shape[-1]
    split_k = split_k_request(split_k, split_k_mode, True, config)
    operands = {} if norm_weight is None else {"mRowVecBroadcast": norm_weight}
    out = _output("out", out, logical_shape, out_dtype, a.device, cu_seqlens_m, operands)
    if premult_out is not None:
        require_shape(
            "premult_out", premult_out, _fp4_storage_shape(logical_shape, premult_out.dtype)
        )
    if _values(out).numel() == 0:
        # When M > 0 and N == 0, mean over 0 features is NaN (matching gemm_rms_ref);
        # when M == 0 / L == 0, torch.full returns a 0-element tensor.
        return out, torch.full(rstd_shape, float("nan"), dtype=torch.float32, device=a.device)
    if a.numel() == 0 or b.numel() == 0:
        d_raw = (
            C.float().expand(logical_shape)
            if C is not None
            else torch.zeros(logical_shape, dtype=torch.float32, device=a.device)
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
        _store_empty_k(out, d_out, cu_seqlens_m)
        return out, rstd
    mod = sq_reduce_mod(has_aux=premult_out is not None)
    outputs = {"D": _values(out)}
    if premult_out is not None:
        outputs["mAuxOut"] = premult_out
    partials = mod(
        A,
        B,
        c=C,
        out=outputs,
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        m_bins=m_bins,
        split_k=split_k,
        split_k_mode=split_k_mode,
        **operands,
    )["mColVecReduce"]
    if torch.compiler.is_compiling():
        # Expose the partial sum + rsqrt directly to TorchInductor so it can fuse
        # rstd into the next kernel with zero extra kernel launch.
        rstd = torch.rsqrt(partials.sum(dim=-1) * (1.0 / N) + eps)
        return out, rstd
    return out, _rms_finalize(partials, N, eps, rstd_shape)


## ── gemm_norm_act ─────────────────────────────────────────────────────────────


def gemm_norm_act(
    A: Tensor | BlockScaledOperand | TransformedOperand,  # (M, K) or (L, M, K) or varlen
    B: Tensor | BlockScaledOperand,  # (K, N) or (L, K, N) or varlen_k
    rstd: Optional[Tensor] = None,  # (M,) or (L, M) or (total_M,) if varlen_m
    C: Optional[Tensor] = None,  # (M, N) or (L, M, N) or (total_M, N) — residual
    activation: Activation = None,
    preact_out: Optional[_Output] = None,
    postact_out: Optional[_Output] = None,
    out_dtype: Optional[_OutputDtype] = None,
    postact_dtype: Optional[_OutputDtype] = None,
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
) -> Tuple[Optional[_Output], _Output]:
    """GEMM + normalize + activation: PostAct = act((A @ B + C) * rstd).

    ``rstd`` is a column vector ``(M,)`` or ``(L, M)``. Returns
    ``(preact, postact)`` where ``preact`` is the normalized value before
    activation (or ``None`` if ``store_preact=False`` and ``preact_out=None``).
    As in ``gemm_act``, either stored output can use ``QuantizedOut``."""
    from quack.epilogue.library import norm_act_mod

    a, b, default_dtype = _gemm_inputs(A, B)
    is_gated = activation in gated_to_pytorch_fn_map
    out_dtype = default_dtype if out_dtype is None else out_dtype
    postact_dtype = default_dtype if postact_dtype is None else postact_dtype
    out_shape = _gemm_out_shape(a, b, cu_seqlens_m, cu_seqlens_k, A_idx)
    store_d = store_preact or preact_out is not None
    split_k = split_k_request(split_k, split_k_mode, store_d, config)
    preact_out, postact_out, operands = _activation_outputs(
        out_shape,
        a.device,
        cu_seqlens_m,
        is_gated,
        store_d,
        (preact_out, out_dtype),
        (postact_out, postact_dtype),
    )
    if _values(postact_out).numel() == 0:
        return preact_out, postact_out
    if a.numel() == 0 or b.numel() == 0:
        d_f = (
            C.float().expand(out_shape)
            if C is not None
            else torch.zeros(out_shape, dtype=torch.float32, device=a.device)
        )
        if rstd is not None:
            d_f = d_f * rstd.float().unsqueeze(-1)
        if preact_out is not None:
            _store_empty_k(preact_out, d_f, cu_seqlens_m)
        if is_gated:
            postact = gated_to_pytorch_fn_map[activation](d_f[..., ::2], d_f[..., 1::2])
        else:
            postact = act_to_pytorch_fn_map[activation](d_f)
        _store_empty_k(postact_out, postact, cu_seqlens_m)
        return preact_out, postact_out
    mod = norm_act_mod(activation, gated=is_gated)
    if rstd is not None:
        operands["mColVecBroadcast"] = rstd
    mod(
        A,
        B,
        c=C,
        out={"D": _values(preact_out), "mAuxOut": _values(postact_out)},
        store_d=preact_out is not None,
        config=config,
        tuned=tuned,
        dynamic_scheduler=dynamic_scheduler,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        m_bins=m_bins,
        split_k=split_k,
        split_k_mode=split_k_mode,
        **operands,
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
