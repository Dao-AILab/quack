"""GEMM output geometry in caller coordinates, before any kernel-slot swap.

Shared by eager calls, prepared plans, tuning and graph/fake allocation. Keep
extents symbolic: neither output buffers nor device values determine the shape.
"""

import torch

from quack.blockscaled.operand import BlockScaledOperand, mma_kind_for_pair


def validate_blockscaled_pair(a, b):
    if not isinstance(a, BlockScaledOperand) or not isinstance(b, BlockScaledOperand):
        raise TypeError("BlockScaledOperand must be passed for both A and B")
    # Both scale vectors must run along K, even when K == N.
    mma_kind_for_pair(a.format, b.format)
    if a.quant_dim != -1:
        raise ValueError("A must be quantized along its last dim (quant_dim=-1)")
    if b.quant_dim != -2:
        raise ValueError(
            "B must be quantized along dim -2 (quant_dim=-2); pass W.mT for (N, K) weights"
        )


def blockscaled_output_dtype(c):
    return c.dtype if c is not None else torch.bfloat16


def fold_per_tensor_scales(alpha, a, b):
    """Fold NVFP4 scalar(s) into alpha without reading a device value."""
    scale = a.per_tensor_scale
    if b.per_tensor_scale is not None:
        scale = b.per_tensor_scale if scale is None else scale * b.per_tensor_scale
    if scale is None:
        return alpha
    scale = scale.reshape(1)
    return scale if alpha is None or (isinstance(alpha, float) and alpha == 1.0) else alpha * scale


def batch_scales(sfa, sfb, batched):
    """Only unbatched, non-ragged calls may keep rank-5 scale buffers."""
    if batched:
        sfa = sfa.unsqueeze(0) if sfa.ndim == 5 else sfa
        sfb = sfb.unsqueeze(0) if sfb.ndim == 5 else sfb
    return sfa, sfb


def output_shape(A, B, cu_seqlens_m=None, cu_seqlens_k=None, A_idx=None, *, n_override=None):
    # A packed weight's blob dimensions describe a cell, not its padded N.
    n = n_override if n_override is not None else B.shape[-1]
    if cu_seqlens_m is not None:
        if cu_seqlens_k is not None:
            raise ValueError("Only one of cu_seqlens_m and cu_seqlens_k may be specified")
        return (A_idx.shape[0] if A_idx is not None else A.shape[0], n)
    if cu_seqlens_k is not None:
        # A_idx gathers K, not M. Offsets create a batch even for rank-2 inputs.
        return (cu_seqlens_k.shape[0] - 1, A.shape[-2], n)
    if n_override is None:
        # Physical K can differ for mixed packed inputs; on empty contractions
        # only the zero/nonzero distinction is independent of the format.
        if (A.shape[-1] == 0) != (B.shape[-2] == 0):
            raise ValueError("K mismatch: only one GEMM operand has an empty contraction")
        if A.ndim == 3 or B.ndim == 3:
            require_shape("B batch", B, (*A.shape[:-2], *B.shape[-2:]))
    return (*A.shape[:-1], n)


def pad_packed_inputs(mod, m, n_out, n_full, c, operands, *, prepare=False):
    """Pad C and the call's N-dependent operands, also for the host K=0 epilogue."""

    def pad(name, value):
        # Replay rebinds pointers; never plan against a temporary padded tensor.
        if prepare:
            raise ValueError(f"plan() requires {name!r} padded to n_full={n_full}")
        return torch.nn.functional.pad(value, (0, n_full - n_out))

    if c is not None and c.shape[-1] == n_out:
        c = pad("c", c)
    for name, value in operands.items():
        if not isinstance(value, torch.Tensor) or name in mod.sinks:
            continue
        if not value.ndim or value.shape[-1] != n_out:
            continue
        op = mod.ops.get(name)
        if op is not None:
            needs_pad = op.fn_port in ("row", "tile")
        else:
            # An unpinned dense vector is a row only when it can't be a column.
            needs_pad = (value.ndim == 2 and m != n_out) or (
                value.ndim in (2, 3) and value.shape[-2] == m
            )
        if needs_pad:
            operands[name] = pad(name, value)
    return c


def storage_width(n, dtype):
    return n // 2 if dtype == torch.float4_e2m1fn_x2 else n


def storage_shape(shape, dtype):
    return (*shape[:-1], storage_width(shape[-1], dtype))


def require_shape(name, tensor, expected):
    if tensor is None:
        return
    if torch.compiler.is_compiling() and tensor.ndim == len(expected):
        for actual, extent in zip(tensor.shape, expected):
            torch._check(actual == extent)
    elif tuple(tensor.shape) != tuple(expected):
        raise ValueError(f"{name} must have shape {tuple(expected)}, got {tuple(tensor.shape)}")


def output_buffer(name, buf, shape, dtype, device):
    """Allocate or check a tile in caller coordinates, including on empty calls."""
    if buf is None:
        return torch.empty(storage_shape(shape, dtype), dtype=dtype, device=device)
    require_shape(name, buf, storage_shape(shape, buf.dtype))
    return buf


def alloc_outputs(mod, shape, A, C, out, store_d, out_dtype, active_outputs):
    """Bind supplied tile buffers or allocate missing ones. Sinks need a config."""
    if mod.mode == "acc_pair" and shape[-1] % 2:
        raise ValueError("acc_pair mode requires even GEMM N")
    out = dict(out) if out else {}
    dt = out_dtype if out_dtype is not None else A.dtype
    if store_d:
        if mod.mode == "packed_cd_b16x2":
            if C is None:
                raise ValueError("packed_cd_b16x2 requires C; D matches its shape/dtype")
            if out.get("D") is None:
                out["D"] = torch.empty_like(C)
            else:
                require_shape("D", out["D"], C.shape)
        else:
            out["D"] = output_buffer("D", out.get("D"), shape, dt, A.device)
    for name in active_outputs:
        buf = out.get(name)
        width = mod.output_ops[name].storage_n(shape[-1], dt if buf is None else buf.dtype)
        aux_shape = (*shape[:-1], width)
        if buf is None:
            out[name] = torch.empty(aux_shape, dtype=dt, device=A.device)
        else:
            require_shape(name, buf, aux_shape)
    return out


def scale_shape(shape, vec, col, num_varlen_batches=None):
    """Minimum blocked SF extent for a logical (..., M, N) store.

    The atom is 128 rows by 4 vectors. Ragged M pads each sequence
    independently. Column stores use complete 128-row stripes along M.
    """
    *batch, m, n = shape
    rm = -(-m // 128)
    if num_varlen_batches is not None:
        batch = [1]
        rm = max(rm + num_varlen_batches - 1, 0)
    if col:
        return (*batch, -(-n // 128), rm * (128 // (4 * vec)), 32, 4, 4)
    return (*batch, rm, -(-n // (4 * vec)), 32, 4, 4)


def validate_scale_buffer(name, sf, values, cu_seqlens_m, col):
    """Check blocked output storage, including stores that bypass the planner at K=0."""
    if sf.ndim != 6 or sf.shape[-3:] != (32, 4, 4) or sf.stride()[-3:] != (16, 4, 1):
        raise ValueError(f"{name} requires a 6D buffer with contiguous (32, 4, 4) atoms")
    # Every outer index must own a disjoint 512-byte atom. Allow pitched
    # and permuted axes, but not expanded batches or overlapping as_strided views.
    span = 512
    for stride, size in sorted(zip(sf.stride()[:3], sf.shape[:3])):
        if stride % 512 or (size > 1 and stride < span):
            raise ValueError(f"{name} requires non-overlapping, atom-aligned strides")
        if size > 1:
            span += (size - 1) * stride
    if sf.dtype not in (torch.float8_e8m0fnu, torch.float8_e4m3fn):
        raise ValueError(f"{name} requires e8m0 or e4m3 scale factors")
    vec = 32 if sf.dtype == torch.float8_e8m0fnu else 16
    n = values.shape[-1] * (2 if values.dtype == torch.float4_e2m1fn_x2 else 1)
    batch = values.shape[0] if values.ndim == 3 else 1
    num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
    need = scale_shape((batch, values.shape[-2], n), vec, col, num_seqs)
    if sf.shape[0] != need[0] or sf.shape[1] < need[1] or sf.shape[2] < need[2]:
        raise ValueError(f"{name} shape {tuple(sf.shape)} does not cover {need}")
    if col and sf.shape[2] % (128 // (4 * vec)):
        raise ValueError(f"{name} must pad M to whole 128-row stripes")


def alloc_sink(op, lead, n, tile_m, tile_n, num_seqs, device):
    """Allocate one owned partial buffer; only M folds use a sequence prefix."""
    shape = op.sink_alloc_shape(
        lead, n, tile_m, tile_n, num_seqs=num_seqs if getattr(op, "folds_m", False) else None
    )
    return op.sink_alloc_buffer(shape, device)


def finalize_sink(op, buf, cu_seqlens_m, tile_m):
    if cu_seqlens_m is not None:
        finalize_varlen = getattr(op, "host_finalize_varlen", None)
        if finalize_varlen is not None:
            return finalize_varlen(buf, cu_seqlens_m, tile_m)
    finalize = getattr(op, "host_finalize", None)
    return finalize(buf) if finalize is not None else buf
