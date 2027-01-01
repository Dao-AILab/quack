# Copyright (c) 2025-2026, QuACK team.
# GEMM host plan/launch layer backed by quack.gemm_runtime.host.

import warnings
from functools import wraps
from typing import NamedTuple, Optional

from torch import Tensor

from quack.gemm_config import GemmConfig, SplitKMode
from quack.gemm_interface import gemm as _public_gemm
from quack.epilogue.library import linear
from quack.gemm_runtime.host import GemmEpiPlan
from quack.rounding import RoundingMode

__all__ = [
    "AllGatherArguments",
    "GemmDefaultSm80",
    "GemmDefaultSm90",
    "GemmDefaultSm100",
    "GemmDefaultSm120",
    "gemm",
]


# Importable identity specializations for direct kernel experiments and StaticEpi.
# Subclassing gives the generated class a stable module locator for worker processes.
def _identity(sm):
    return linear._mint((), sm, False, (), RoundingMode.RN, (), False)


class GemmDefaultSm80(_identity(8)):
    pass


class GemmDefaultSm90(_identity(9)):
    pass


class GemmDefaultSm100(_identity(10)):
    pass


class GemmDefaultSm120(_identity(12)):
    pass


class AllGatherArguments(NamedTuple):
    """AllGather+GEMM scheduler arguments (see quack/distributed/): the typed
    host-side mirror of the ag_* fields in TileSchedulerArguments — the
    kernel-facing structure cute.jit consumes. flags[shard * num_chunks + c]
    >= *epoch gates a tile's first TMA; num_shards/first_shard drive the
    shard-major rotated decode; num_chunks is the sub-shard arrival
    granularity."""

    flags: Tensor  # (num_shards * num_chunks,) int32, symmetric
    epoch: Tensor  # (1,) int32, 4B-aligned, device-resident epoch slot
    num_shards: int  # world_size: shards along M
    # Index of the shard whose tiles are scheduled FIRST; consumption walks
    # the ring from there. Each rank passes its own rank — the local shard
    # is resident immediately, remote shards arrive in ring order.
    first_shard: int
    num_chunks: int = 1  # sub-shard arrival granularity (flags per shard)


# Remove this wrapper and _gemm after two releases with the warning. Keep the
# compatibility convention out of gemm_interface, the tuner and the planner.
@wraps(_public_gemm, assigned=("__doc__", "__annotations__"))
def gemm(*args, **kwargs):
    # Every old call has a required tile_M (sixth positional argument). Do not
    # infer orientation from shapes or reinterpret an accidental third tensor.
    if len(args) >= 6 or "tile_M" in kwargs:
        warnings.warn(
            "The explicit-tile quack.gemm.gemm signature will be removed after two releases. "
            "Use gemm(A, B.mT, c=C, out=D, config=GemmConfig(...)) for kernel-order B, "
            "or pass B unchanged if b_kn=True. Use linear.plan(...) for prepared replay.",
            FutureWarning,
            stacklevel=2,
        )
        return _gemm(*args, **kwargs)
    return _public_gemm(*args, **kwargs)


def _gemm(
    # (l, m, k), or (m, k) unbatched dense (B/D/C must be 2D too), or (total_m, k)
    # if varlen_m or (m, total_k) if varlen_k or (whatever, k) if gather_A_varlen_m or
    # (m, whatever) if gather_A_varlen_k
    A: Tensor,
    B: Tensor,  # (l, n, k) or (n, k) or (n, total_k) if varlen_k
    D: Tensor,  # (l, m, n) or (m, n) or (total_m, n) if varlen_m
    C: Optional[Tensor],  # (l, m, n) or (m, n) or (total_m, n) if varlen_m
    tile_count_semaphore: Optional[Tensor],  # (1,)
    tile_M: int,
    tile_N: int,
    cluster_M: int,
    cluster_N: int,
    cluster_K: int = 1,
    tile_K: int | None = None,
    pingpong: bool = False,
    persistent: bool = True,
    is_dynamic_persistent: bool = False,
    max_swizzle_size: int = 8,
    rowvec_bias: Optional[Tensor] = None,  # (l, n)
    colvec_bias: Optional[Tensor] = None,  # (l, m), or (total_m,) if varlen_m
    alpha: float | Tensor = 1.0,
    beta: float | Tensor = 1.0,
    cu_seqlens_m: Optional[Tensor] = None,  # (l+1,) cumulative sum of m values for variable length
    cu_seqlens_k: Optional[Tensor] = None,  # (l+1,) cumulative sum of k values for variable length
    A_idx: Optional[Tensor] = None,  # (total_m,) or (total_k,) indices for gather_A when varlen
    batch_idx_permute: Optional[Tensor] = None,  # (l,) permutation of batch indices for scheduler
    add_to_output: bool = False,
    rounding_mode: int = RoundingMode.RN,
    sr_seed: int | Tensor = 0,
    use_tma_gather: bool = False,
    concat_layout: dict | None = None,
    num_warps: Optional[int] = None,
    # SFA/SFB: (l, rm/rn, rk, 32, 4, 4) blocked scale factors. For varlen_m, SFA is
    # M-padded (1, total_padded_rm, rk, 32, 4, 4) while SFB stays per-batch. For
    # varlen_k, BOTH are K-padded (1, rm/rn, total_padded_rk, 32, 4, 4); pad bytes
    # may be arbitrary for mxfp8 (any group K) and fp4 (every group K % 64 == 0),
    # as the kernel skips all-pad narrow instructions (fp4 groups with K % 64 != 0
    # end mid-instruction and need finite pad scales).
    # For dense ragged K: non-breuse mxfp8 (any K) and mxfp4/nvfp4 (K % 64 == 0)
    # skip all-pad instructions (falling back to narrow-K on Rubin when ragged),
    # so arbitrary pad bytes are safe; callers whose K ends mid-instruction
    # (fp4 K % 64 != 0, or explicit Rubin breuse with K % wide_inst_k != 0) must
    # provide finite pad scales (BlockScaledOperand.quantize zero-pads them).
    # See AI/varlen_blockscaled_sf_layout.md.
    SFA: Optional[Tensor] = None,
    SFB: Optional[Tensor] = None,
    # BlockScaledFormat names for A and B (independent; e.g. "mxfp8_e4m3"); both
    # required when SFA/SFB are passed. The descriptors are the single source of
    # scale vec size / packing — formats are never re-derived from tensor dtypes.
    bs_format_a: Optional[str] = None,
    bs_format_b: Optional[str] = None,
    split_k: int = 1,
    split_k_mode: int = SplitKMode.SERIAL,
    # B is passed (k, n) / (l, k, n) / (total_k, n) and relabeled to kernel order
    # (n, k) at trace time — saves the caller a per-call .mT view.
    b_kn: bool = False,
    # SFD: (l, rm, rk, 32, 4, 4) blocked output scale factors for quantized D
    # (mxfp8/mxfp4/nvfp4). e8m0 SFD => sf_vec 32 (mx), e4m3 SFD => sf_vec 16
    # (nvfp4). sfd_norm_const is an optional fp32 norm constant (the reciprocal
    # of the nvfp4 per-tensor scale) folded into the stored scale factors.
    SFD: Optional[Tensor] = None,
    sfd_norm_const: Optional[float | Tensor] = None,
    # Column-direction output scale factors: (l, rn, rm_k, 32, 4, 4) blocked
    # over (N, M), for backward consumers contracting over this output's M.
    # Mutually exclusive with SFD.
    SFDCol: Optional[Tensor] = None,
    # AllGather+GEMM (SM90+, see quack/distributed/all_gather_gemm.py): A is the full
    # gathered (M, K) buffer being filled by a copy stream; (flags, epoch,
    # num_shards, first_shard) drive the shard-major rotated schedule and the
    # load-warp arrival gate.
    ag_args: Optional[AllGatherArguments] = None,
    *,
    # Swap-at-trace (SM90+ split_k=1; non-varlen_k SM100/110 when blockscaled):
    # A-slot receives caller B (k, n) and transposes via a_transposed; D/C cross
    # caller-oriented (m, n) and transpose via cd_transposed (zero host views).
    swap_ab: bool = False,
    breuse: bool = False,  # Rubin B-collector keep/reuse (sm_107-only)
) -> GemmEpiPlan:
    """Temporary compatibility entry point for external kernel-native callers.

    New code should use gemm(A, B.mT, out=D, config=...) or linear.plan(...).
    """
    if swap_ab:
        # Legacy explicit launches already supplied swapped slots. Undo that
        # convention before the common planner applies its one coordinate map.
        if b_kn:
            raise ValueError("swap_ab expects kernel slots, not b_kn")
        A, B, b_kn = B, A, True
        SFA, SFB = SFB, SFA
        bs_format_a, bs_format_b = bs_format_b, bs_format_a
        rowvec_bias, colvec_bias = colvec_bias, rowvec_bias
    elif not b_kn:
        B = B.mT
    if concat_layout:
        names = {"mRowVecBroadcast": "bias", "mColVecBroadcast": "col_bias"}
        if swap_ab:
            names.update(A="B", B="A", mRowVecBroadcast="col_bias", mColVecBroadcast="bias")
        inactive = {k for k, v in (("bias", rowvec_bias), ("col_bias", colvec_bias)) if v is None}
        concat_layout = tuple(
            k for k in (names.get(key, key) for key in concat_layout) if k not in inactive
        )
    return linear._gemm(
        A,
        B,
        D,
        epi_args={
            "c": C,
            "alpha": alpha,
            "beta": beta,
            "bias": rowvec_bias,
            "col_bias": colvec_bias,
            "sr_seed": sr_seed
            if rounding_mode == RoundingMode.RS or isinstance(sr_seed, Tensor)
            else None,
            "mSFD": SFD,
            "mSFDCol": SFDCol,
            "sfd_norm_const": sfd_norm_const if SFD is not None or SFDCol is not None else None,
        },
        config=GemmConfig(
            tile_m=tile_M,
            tile_n=tile_N,
            tile_k=tile_K,
            num_warps=num_warps,
            cluster_m=cluster_M,
            cluster_n=cluster_N,
            cluster_k=cluster_K,
            pingpong=pingpong,
            persistent=persistent,
            is_dynamic_persistent=is_dynamic_persistent,
            max_swizzle_size=max_swizzle_size,
            use_tma_gather=use_tma_gather,
            swap_ab=swap_ab,
            split_k=split_k,
            breuse=breuse,
        ),
        tile_count_semaphore=tile_count_semaphore if is_dynamic_persistent else None,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        concat_layout=concat_layout,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        add_to_output=add_to_output,
        split_k_mode=split_k_mode,
        rounding_mode=rounding_mode,
        ag_args=ag_args,
    )
