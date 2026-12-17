# Copyright (c) 2026, Tri Dao.
"""Weight-only-quantized GEMM for SM90: out[M, N] = act[M, K] @ dequant(W)[N, K]^T.

The packed weights are the WGMMA A operand (RS, decoded to bf16 in registers
by a :class:`~quack.operand_transform.TransformAW4`), the bf16 activations
are B, and the output is written transposed (D is (N, M) m-major = out
row-major). See quack/operand_transform/formats/ for the formats and
quack/operand_transform/formats/repack.py for the repack layout.

Scale-factor-strip formats (nvfp4, int4*, int4awq, mxfp4, mxfp8) pass their
repacked SF blob as ``sf``; it rides the aux A-side operand. Strip-free
formats (qtip*, int8/fp8 with the per-channel scale left to the caller,
fn-authored formats) take ``sf=None``. Per-tensor weight scales ride the
epilogue alpha.

Both entry points use the public gemm/scaled_mm paths, including their warm
plan cache. Only weight preparation and the tile selection policy live here.
"""

from dataclasses import replace
from typing import Optional

import torch
from torch import Tensor

from quack.epilogue.library import scaled_mm
from quack.gemm_interface import gemm
from quack.operand_transform.formats import decode_format
from quack.operand_transform.host import PackedWeight

__all__ = ["gemm_w4a16", "gemm_w4a8", "prepare_w4_weight", "quantize_act_per_token_fp8"]


def prepare_w4_weight(q, sf=None, wformat="qtip2s"):
    """One-time weight prep: quantized weights (+ scales, format-dependent)
    -> repacked blob pair. N is padded to a multiple of 128 (tile
    granularity); bytes are shuffled into WGMMA A-fragment order for the
    in-register decode."""
    return decode_format(wformat).prepare(q, sf)


def _weight(blob, sf, wformat, n_out, out):
    if isinstance(blob, PackedWeight):
        if sf is not None or n_out is not None:
            blob = blob._replace(
                sf=blob.sf if sf is None else sf, n_out=blob.n_out if n_out is None else n_out
            )
        weight = blob
    else:
        weight = PackedWeight(blob, sf, wformat, n_out)
    if out is not None:
        assert out.dtype == torch.bfloat16
    return weight


def _config(act, weight, tile_m, tile_n, cluster_n, max_swizzle_size, use_pdl=True):
    # No overrides: leave the measured choice to the shared cold path. A
    # warm call neither queries the GPU nor reconstructs the frozen config.
    if tile_m is None and tile_n is None and cluster_n == 1 and max_swizzle_size == 8 and use_pdl:
        return None
    if not act.numel() or not weight.blob.numel():
        return None
    cfg = weight.mod.default_config(act, weight.blob)
    tm = cfg.tile_m if tile_m is None else tile_m
    tn = cfg.tile_n if tile_n is None else tile_n
    sk = cfg.split_k
    if act.dtype == torch.float8_e4m3fn:
        if (tm, tn) != (cfg.tile_m, cfg.tile_n):
            sk = 1
    elif tile_m is not None or tile_n is not None:
        # Explicit W4A16 tiles retain the grid-starvation rule.
        n_ctas = (weight.padded_n // tm) * (-(-act.shape[0] // tn))
        sk = 2 if n_ctas < 128 and weight.blob.shape[1] >= 32 else 1
    return replace(
        cfg,
        tile_m=tm,
        tile_n=tn,
        cluster_n=cluster_n,
        split_k=sk,
        max_swizzle_size=max_swizzle_size,
        use_pdl=use_pdl,
    )


def gemm_w4a16(
    act: Tensor,  # (M, K) bf16, K-major
    blob: Tensor | PackedWeight,  # (N/64, K/tile_k, 128, 4|8 B * tile_k/64) or PackedWeight
    sf: Optional[Tensor] = None,  # repacked SF blob from fmt.prepare (strip formats)
    tensor_scale: float = 1.0,  # per-tensor weight scale, applied as epilogue alpha
    out: Optional[Tensor] = None,  # (M, padded_n) bf16
    n_out: Optional[int] = None,  # unpadded N (defaults to blob's padded N)
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    cluster_n: int = 1,
    max_swizzle_size: int = 8,
    use_pdl: bool = True,
    wformat="qtip2s",  # W4_FORMATS name or DecodeFormat instance
    split_k: Optional[int] = None,  # None = auto: 2 when the grid starves the machine
) -> Tensor:
    weight = _weight(blob, sf, wformat, n_out, out)
    assert act.dtype == torch.bfloat16 and act.is_contiguous()
    cfg = _config(act, weight, tile_m, tile_n, cluster_n, max_swizzle_size, use_pdl)
    return gemm(act, weight, out=out, config=cfg, tuned=False, alpha=tensor_scale, split_k=split_k)


def quantize_act_per_token_fp8(act: Tensor):
    """(M, K) float -> e4m3 (M, K) + fp32 per-token scales (M,): amax/448."""
    a = act.float()
    scale = (a.abs().amax(dim=1) / 448.0).clamp(min=1e-12)
    q = (a / scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, scale


def gemm_w4a8(
    act: Tensor,  # (M, K): e4m3 K-major (pass act_scale), or float (quantized here)
    blob: Tensor | PackedWeight,  # from decode_format(wformat).prepare or PackedWeight
    sf: Optional[Tensor] = None,  # repacked SF strip from prepare / repack_w4a8_sf
    act_scale: Optional[Tensor] = None,  # (M,) fp32 per-token scales
    chan_scale: Optional[Tensor] = None,  # (N,) fp32 (int4smf: from fold_int4sm_scales)
    out: Optional[Tensor] = None,  # (M, padded_n) bf16
    n_out: Optional[int] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    cluster_n: int = 1,
    max_swizzle_size: int = 8,
    split_k: Optional[int] = None,
    wformat: str = "int4sm",
) -> Tensor:
    """W4A8: sign-magnitude int4-g128 weights x e4m3 per-token activations.

    wformat "int4sm" (exact): fp32 promotion per k-tile — no weight
    requantization; the only losses are the activation e4m3 cast and the fp8
    WGMMA accumulator. wformat "int4smf" (folded, no-drain): the group scale
    folds into the decode's e4m3 LUT (one e4m3 rounding per weight, ~2^-4
    rel worst case) and the mainloop runs fully pipelined fast-accum fp8 —
    faster at prefill; pass the fold's ``chan_scale``."""
    weight = _weight(blob, sf, wformat, n_out, out)
    fmt = weight.mod
    assert fmt.mma_dtype.width == 8, f"{wformat!r} is not a W4A8 format"
    folded = not fmt.promote
    assert (chan_scale is not None) == folded, "chan_scale iff the folded format"
    if folded:
        # A legacy bare blob may have lost the original N. When known, never
        # substitute ones for scales of real output channels.
        n_full = weight.padded_n
        if chan_scale.ndim != 1 or chan_scale.shape[0] > n_full:
            raise ValueError(f"chan_scale must be a vector of at most {n_full} channels")
        if weight.n_out is not None and chan_scale.shape[0] < weight.logical_n:
            raise ValueError(f"chan_scale must cover all {weight.logical_n} output channels")
        if chan_scale.shape[0] < n_full:
            chan_scale = torch.cat([chan_scale, chan_scale.new_ones(n_full - chan_scale.shape[0])])
    if not act.numel() or not weight.blob.numel() or weight.n_out == 0:
        # No product to rescale. Reuse the linear empty-output contract before
        # computing amax over K or scoring a grid with no tiles.
        return gemm(act, weight, out=out, out_dtype=torch.bfloat16, tuned=False, split_k=split_k)
    if act.dtype != torch.float8_e4m3fn:
        assert act_scale is None, "act_scale is derived when act is not already e4m3"
        act, act_scale = quantize_act_per_token_fp8(act)
    assert act.ndim == 2 and act.stride(-1) == 1
    assert act_scale is not None and act_scale.dtype == torch.float32
    cfg = _config(act, weight, tile_m, tile_n, cluster_n, max_swizzle_size)
    return scaled_mm(
        act,
        weight,
        out=None if out is None else {"D": out},
        out_dtype=torch.bfloat16,
        config=cfg,
        split_k=split_k,
        tuned=False,
        sa=act_scale,
        sb=chan_scale.float() if folded else None,
    )["D"]
