# Copyright (c) 2025-2026, QuACK team.
# GEMM host plan/launch layer backed by quack.gemm_runtime.host.

from typing import NamedTuple, Optional

import torch
from torch import Tensor

from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_config import SplitKMode
from quack.gemm_default_epi import (
    GemmDefaultEpiMixin,
    GemmDefaultSm80,
    GemmDefaultSm90,
    GemmDefaultSm100,
    GemmDefaultSm120,
)
from quack.gemm_runtime.host import (
    BoundedPlanCache,
    GemmEpiPlan,
    build_gemm_epi_plan,
    run_gemm_epi_plan,
)
from quack.gemm_tvm_ffi_utils import (
    resolve_blockscaled_formats,
    scalar_mode,
    tensor_key,
    validate_ag_geometry,
    validate_blockscaled_sf,
)
from quack.rounding import RoundingMode

__all__ = [
    "AllGatherArguments",
    "GemmDefaultEpiMixin",
    "GemmDefaultSm80",
    "GemmDefaultSm90",
    "GemmDefaultSm100",
    "GemmDefaultSm120",
    "gemm",
]

_SM_TO_DEFAULT_CLS = {
    8: GemmDefaultSm80,
    9: GemmDefaultSm90,
    10: GemmDefaultSm100,
    11: GemmDefaultSm100,
    12: GemmDefaultSm120,
}

# (metadata key) -> GemmEpiPlan. Grows with distinct (shape, stride, dtype, flag)
# combinations, like the autotuner cache; the expensive compile is deduped one
# level down by @jit_cache on _compile_gemm_epi.
_gemm_plan_cache = BoundedPlanCache()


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


def gemm(
    # (l, m, k), or (m, k) unbatched dense (SM90+; B/D/C must be 2D too), or (total_m, k)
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
    # may be arbitrary (the kernel skips the MMA instructions covering them).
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
    # (n, k) at trace time — saves the caller a per-call .mT view (SM90+ only).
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
    # varlen_n (the AB-swapped grouped GEMM): A is per-batch (l, m, k), B the flattened
    # (total_n, k) and D (m, total_n) m-major; (l+1,) cumulative n.
    cu_seqlens_n: Optional[Tensor] = None,
    *,
    # Swap-at-trace (SM90+ split_k=1; non-varlen_k SM100/110 when blockscaled):
    # A-slot receives caller B (k, n) and transposes via a_transposed; D/C cross
    # caller-oriented (m, n) and transpose via cd_transposed (zero host views).
    swap_ab: bool = False,
) -> GemmEpiPlan:
    alpha_mode = scalar_mode(alpha)
    beta_mode = scalar_mode(beta)
    sr_seed_mode = (
        2 if isinstance(sr_seed, Tensor) else (1 if rounding_mode == RoundingMode.RS else 0)
    )
    sfd_norm_mode = (
        scalar_mode(sfd_norm_const)
        if (sfd_norm_const is not None and (SFD is not None or SFDCol is not None))
        else 0
    )
    concat_key = tuple(sorted(concat_layout)) if concat_layout else ()
    # Shard/chunk geometry (see validate_ag_geometry): enforced at launch for
    # every frontend via plan_scheduler_args; checked here too so a bad-geometry
    # cold call fails before the (expensive) compile.
    if ag_args is not None:
        validate_ag_geometry(A, ag_args, tile_M, cluster_M)
    # The key captures every input the plan build below reads (shapes and
    # strides subsume the majors, the validation asserts, and the fp4/SF shape
    # checks), so a cache hit is exactly a replay of a previously validated
    # call with different data pointers.
    key = (
        tensor_key(A),
        tensor_key(B),
        tensor_key(D),
        tensor_key(C),
        tensor_key(SFA),
        tensor_key(SFB),
        tensor_key(rowvec_bias),
        tensor_key(colvec_bias),
        tensor_key(cu_seqlens_m),
        tensor_key(cu_seqlens_k),
        tensor_key(cu_seqlens_n),
        A_idx is not None,
        tensor_key(batch_idx_permute),
        tile_count_semaphore is not None,
        A.device,
        tile_M,
        tile_N,
        tile_K,
        cluster_M,
        cluster_N,
        cluster_K,
        pingpong,
        persistent,
        is_dynamic_persistent,
        max_swizzle_size,
        add_to_output,
        rounding_mode,
        use_tma_gather,
        num_warps,
        concat_key,
        alpha_mode,
        beta_mode,
        sr_seed_mode,
        split_k,
        split_k_mode,
        b_kn,
        swap_ab,
        bs_format_a,
        bs_format_b,
        ag_args is not None,
        tensor_key(SFD),
        tensor_key(SFDCol),
        sfd_norm_mode,
    )
    plan = _gemm_plan_cache.get(key)
    if plan is None:
        plan = _build_gemm_plan(
            A,
            B,
            D,
            C,
            tile_count_semaphore=tile_count_semaphore,
            tile_M=tile_M,
            tile_N=tile_N,
            cluster_M=cluster_M,
            cluster_N=cluster_N,
            cluster_K=cluster_K,
            tile_K=tile_K,
            pingpong=pingpong,
            persistent=persistent,
            is_dynamic_persistent=is_dynamic_persistent,
            max_swizzle_size=max_swizzle_size,
            rowvec_bias=rowvec_bias,
            colvec_bias=colvec_bias,
            alpha=alpha,
            beta=beta,
            sr_seed=sr_seed if sr_seed_mode != 0 else None,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
            add_to_output=add_to_output,
            rounding_mode=rounding_mode,
            use_tma_gather=use_tma_gather,
            concat_layout=concat_key,
            num_warps=num_warps,
            SFA=SFA,
            SFB=SFB,
            split_k=split_k,
            split_k_mode=split_k_mode,
            b_kn=b_kn,
            swap_ab=swap_ab,
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
            has_ag=ag_args is not None,
            cu_seqlens_n=cu_seqlens_n,
            SFD=SFD,
            sfd_norm_const=sfd_norm_const,
            SFDCol=SFDCol,
        )
        _gemm_plan_cache[key] = plan
    epi_values = (
        None
        if plan.epi_static is not None and not plan.staged_split_k
        else {
            "alpha": alpha,
            "beta": beta,
            "mRowVecBroadcast": rowvec_bias,
            "mColVecBroadcast": colvec_bias,
            "sr_seed": sr_seed,
            "mSFD": SFD,
            "sfd_norm_const": sfd_norm_const,
            "mSFDCol": SFDCol,
        }
    )
    run_gemm_epi_plan(
        plan,
        A,
        B,
        D,
        C,
        epi_values,
        ag_args=ag_args,
        tile_count_semaphore=tile_count_semaphore,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        SFA=SFA,
        SFB=SFB,
        cu_seqlens_n=cu_seqlens_n,
    )
    return plan


def _build_gemm_plan(
    A,
    B,
    D,
    C,
    *,
    tile_count_semaphore,
    tile_M,
    tile_N,
    cluster_M,
    cluster_N,
    cluster_K,
    tile_K,
    pingpong,
    persistent,
    is_dynamic_persistent,
    max_swizzle_size,
    rowvec_bias,
    colvec_bias,
    alpha,
    beta,
    sr_seed,
    cu_seqlens_m,
    cu_seqlens_k,
    A_idx,
    batch_idx_permute,
    add_to_output,
    rounding_mode,
    use_tma_gather,
    concat_layout,  # already normalized to a sorted tuple
    num_warps,
    SFA,
    SFB,
    split_k,
    split_k_mode,
    b_kn=False,
    swap_ab=False,
    bs_format_a=None,
    bs_format_b=None,
    has_ag=False,
    cu_seqlens_n=None,
    SFD=None,
    sfd_norm_const=None,
    SFDCol=None,
) -> GemmEpiPlan:
    # Normalize enum vs int so eager callers and torch custom ops share one disk key.
    rounding_mode = RoundingMode(rounding_mode)
    varlen_m = cu_seqlens_m is not None
    varlen_k = cu_seqlens_k is not None
    varlen_n = cu_seqlens_n is not None
    varlen = varlen_m or varlen_k or varlen_n
    gather_A = A_idx is not None
    blockscaled = SFA is not None
    assert varlen_m + varlen_k + varlen_n <= 1, "Only one of cu_seqlens_m / _k / _n"
    if varlen_n:
        assert A.ndim == 3 and A.stride(-1) == 1, "varlen_n requires A (l, m, k) k-major"
        assert B.ndim == 2 and B.stride(-1) == 1, "varlen_n requires B (total_n, k) k-major"
        assert D.ndim == 2 and D.stride(0) == 1, "varlen_n requires D (m, total_n) m-major"
        assert C is None, "varlen_n does not support C yet"
        assert not (gather_A or add_to_output or concat_layout or b_kn or swap_ab), (
            "varlen_n supports the plain GEMM only"
        )
        assert rowvec_bias is None and colvec_bias is None, "varlen_n: no bias yet"
        assert SFD is None and SFDCol is None and split_k == 1
    if gather_A:
        assert varlen, "gather_A requires varlen"
        assert cluster_N == 1, "gather_A requires cluster_N=1"
    if has_ag:
        assert not varlen and not gather_A, "AllGather+GEMM requires a dense GEMM"
        assert persistent, "AllGather+GEMM requires the persistent scheduler"
        assert split_k == 1, "AllGather+GEMM does not support split_k yet"
    if batch_idx_permute is not None and (varlen_m or varlen_n):
        num_seqs = (cu_seqlens_m if varlen_m else cu_seqlens_n).shape[0] - 1
        assert batch_idx_permute.ndim == 1 and batch_idx_permute.shape[0] == num_seqs, (
            f"batch_idx_permute must have shape ({num_seqs},), got {tuple(batch_idx_permute.shape)}"
        )
    assert split_k >= 1, "split_k must be >= 1"
    if split_k > 1:
        if split_k_mode not in tuple(SplitKMode):
            raise ValueError(
                f"split_k_mode must be a SplitKMode (SERIAL, PARALLEL, or SEPARATE), "
                f"got {split_k_mode!r}"
            )
        split_k_mode = SplitKMode(split_k_mode)
        if gather_A:
            raise ValueError("split_k does not support gather_A")
        if varlen_m and split_k_mode == SplitKMode.SEPARATE:
            raise ValueError(
                "varlen_m split_k does not support SplitKMode.SEPARATE; use SERIAL or PARALLEL"
            )
        if rounding_mode != RoundingMode.RN:
            raise ValueError("split_k does not support stochastic rounding")
        if blockscaled and split_k_mode == SplitKMode.SEPARATE:
            raise NotImplementedError(
                "block-scaled split_k does not support SEPARATE yet; use SERIAL or PARALLEL"
            )
    if varlen_m:
        assert A.stride(-1) == 1, "varlen_m requires A to be k-major"
        assert D.stride(-1) == 1, "varlen_m requires D to be n-major"
    if varlen_k:
        assert (A.stride(-1) == 1) if swap_ab else (A.stride(-2) == 1), (
            "varlen_k requires A to be m-major"
        )
        assert (B.stride(-1) == 1) if b_kn else (B.stride(-2) == 1), (
            "varlen_k requires B to be n-major"
        )

    device_capacity = get_device_capacity(A.device)
    assert device_capacity[0] in [8, 9, 10, 11, 12], (
        "Only SM8x, SM90, SM100, SM110, and SM120 are supported"
    )
    if has_ag:
        # SM8x is the one arch without the load-warp gate (no specialized load
        # warp in the cp.async kernel); every TMA arch supports AG.
        assert device_capacity[0] >= 9, "AllGather+GEMM requires SM90+"
    if varlen_n:  # swap-AB grouping exists for the runtime-N MMA; wgmma has none
        assert device_capacity[0] in (10, 11), (
            "cu_seqlens_n is SM100/SM110; use cu_seqlens_m elsewhere"
        )
    sf_dtype, sf_vec_size = None, None
    a_mma_dtype, b_mma_dtype = None, None
    if blockscaled:
        # MMA element types come from the descriptors; identical to the storage
        # dtypes except packed fp6, which crosses the FFI boundary as raw bytes
        # (torch has no fp6 dtype) and is reinterpreted in-kernel.
        fmt_a, fmt_b = resolve_blockscaled_formats(bs_format_a, bs_format_b)
        a_mma_dtype = fmt_a.to_cutlass_dtype()
        b_mma_dtype = fmt_b.to_cutlass_dtype()
        assert not gather_A, "Blockscaled GEMM does not support gather_A yet"
        assert tile_K is None, "Blockscaled GEMM derives tile_K from the MMA instruction"
        if varlen_m:
            num_batches = cu_seqlens_m.shape[0] - 1
        elif varlen_k:
            num_batches = cu_seqlens_k.shape[0] - 1
        else:
            num_batches = None
        sf_dtype, sf_vec_size = validate_blockscaled_sf(
            A,
            B,
            SFA,
            SFB,
            device_capacity,
            num_batches=num_batches,
            varlen_k=varlen_k,
            b_kn=b_kn,
            a_kn=swap_ab,
            fmt_a=fmt_a,
            fmt_b=fmt_b,
            varlen_n_tile_n=tile_N if varlen_n else None,
            total_n=B.shape[0] if varlen_n else None,
        )
    if split_k > 1 and device_capacity[0] not in [9, 10, 11, 12]:
        raise ValueError("split_k > 1 requires SM90, SM100, SM110, or SM120")

    # Quantized output: SFD (row direction, SF vectors along N) / SFDCol
    # (column direction, SF vectors along M). Blocked-atom layout checks here;
    # the epilogue op asserts the kernel-side constraints at trace time.
    assert SFD is None or SFDCol is None, "SFD and SFDCol are mutually exclusive"
    if SFD is None and SFDCol is None:
        sfd_norm_const = None
    if SFD is not None or SFDCol is not None:
        # Logical output extents for the SF-coverage checks (fp4 D packs N/2
        # bytes per row). An undersized SF buffer would NOT fault: the kernel
        # clamps its SF stores to the buffer's padded extents, silently
        # dropping scale bytes.
        d_m = D.shape[-2]
        d_n = D.shape[-1] * (2 if D.dtype == torch.float4_e2m1fn_x2 else 1)
    if SFDCol is not None:
        assert device_capacity[0] in [10, 11, 12], (
            "Column-direction quantized output (SFDCol) requires SM100/SM110/SM120"
        )
        vec_col = 32 if SFDCol.dtype == torch.float8_e8m0fnu else 16
        stripe = 128 // (4 * vec_col)
        assert SFDCol.dim() == 6 and SFDCol.shape[-3:] == (32, 4, 4), (
            f"SFDCol must be (l, rn, rm_k, 32, 4, 4), got {tuple(SFDCol.shape)}"
        )
        assert SFDCol.stride()[-3:] == (16, 4, 1), (
            f"SFDCol inner (32, 4, 4) atom must be contiguous, got {SFDCol.stride()[-3:]}"
        )
        assert SFDCol.shape[2] % stripe == 0, (
            "SFDCol rm_k must pad the M extent to whole 128-row stripes"
        )
        assert SFDCol.shape[1] >= -(-d_n // 128), (
            f"SFDCol rn={SFDCol.shape[1]} does not cover N={d_n}"
        )
        if not varlen_m:
            assert SFDCol.shape[2] >= -(-d_m // (4 * vec_col)), (
                f"SFDCol (rn={SFDCol.shape[1]}, rm_k={SFDCol.shape[2]}) does not cover the "
                f"({d_m}, {d_n}) output"
            )
        else:
            num_batches = cu_seqlens_m.shape[0] - 1
            total_m = A_idx.shape[0] if A_idx is not None else A.shape[0]
            min_rm_k = (-(-total_m // 128) + (num_batches - 1)) * stripe
            assert SFDCol.shape[0] == 1 and SFDCol.shape[2] >= min_rm_k, (
                f"varlen_m SFDCol must be (1, rn, total_padded_rm_k >= {min_rm_k}, 32, 4, 4), "
                f"got {tuple(SFDCol.shape)}"
            )
    if SFD is not None:
        assert device_capacity[0] in [10, 11, 12], (
            "Quantized output (SFD) requires SM100/SM110/SM120"
        )
        assert SFD.dim() == 6 and SFD.shape[-3:] == (32, 4, 4), (
            f"SFD must be (l, rm, rk, 32, 4, 4), got {tuple(SFD.shape)}"
        )
        assert SFD.stride()[-3:] == (16, 4, 1), (
            f"SFD inner (32, 4, 4) atom must be contiguous, got strides {SFD.stride()[-3:]}"
        )
        vec = 32 if SFD.dtype == torch.float8_e8m0fnu else 16
        assert SFD.shape[2] >= -(-d_n // (4 * vec)), (
            f"SFD rk={SFD.shape[2]} does not cover N={d_n} (vec {vec})"
        )
        if not varlen_m:
            assert SFD.shape[1] >= -(-d_m // 128), f"SFD rm={SFD.shape[1]} does not cover M={d_m}"
        else:
            # One M-padded buffer with tile-aligned per-batch padding (same
            # convention as varlen_m input SFA); rows for batch b start at
            # padded tile offset cu_seqlens_m[b] // 128 + b.
            num_batches = cu_seqlens_m.shape[0] - 1
            total_m = A_idx.shape[0] if A_idx is not None else A.shape[0]
            min_rm = -(-total_m // 128) + (num_batches - 1)
            assert SFD.shape[0] == 1 and SFD.shape[1] >= min_rm, (
                f"varlen_m SFD must be (1, total_padded_rm >= {min_rm}, rk, 32, 4, 4), "
                f"got {tuple(SFD.shape)}"
            )
    if SFD is not None or SFDCol is not None:
        assert not add_to_output, "Quantized output (SFD) is incompatible with add_to_output"
        assert split_k == 1, "Quantized output (SFD/SFDCol) does not support split_k yet"
    if use_tma_gather:
        assert device_capacity[0] in [10, 11], "TMA gather currently requires SM100/SM110"
    if is_dynamic_persistent and device_capacity[0] <= 9:
        assert tile_count_semaphore is not None, (
            "Dynamic persistent tile scheduler for SM8x and SM90 requires a semaphore in GMEM"
        )
    use_d_as_c = False
    if device_capacity[0] == 8 and add_to_output:
        C = D
        add_to_output = False
        use_d_as_c = True

    batched = A.ndim == 3 or varlen
    if not batched:
        # Dense 2D (unbatched) operands: the kernel appends a trivial batch mode
        # at trace time (GemmBase.rotate_batch_last), so hosts skip .unsqueeze()
        # views. Only the rotating SM90+ paths support this.
        assert B.ndim == 2 and D.ndim == 2 and (C is None or C.ndim == 2), (
            "2D (unbatched) A requires 2D B, D, and C"
        )
        assert device_capacity[0] in [9, 10, 11, 12], "2D (unbatched) operands require SM90+"
        assert split_k == 1, "2D (unbatched) operands do not support split_k"
        assert batch_idx_permute is None, "2D (unbatched) operands do not support batch_idx_permute"
    if b_kn:
        assert device_capacity[0] in [9, 10, 11, 12], "b_kn requires SM90+"
    if swap_ab:
        assert device_capacity[0] in [9, 10, 11, 12], "swap_ab at trace requires SM90+"
        assert not (
            b_kn
            or varlen_m
            or gather_A
            or (blockscaled and (varlen_k or device_capacity[0] not in [10, 11]))
            or D.dtype == torch.float4_e2m1fn_x2
            or SFD is not None
            or SFDCol is not None
            or split_k > 1
            or has_ag
        ), (
            "swap_ab at trace requires non-varlen_m, non-gather, non-SFD, non-packed-fp4-out, "
            "split_k=1 GEMM (SM100/110 non-varlen_k if blockscaled)"
        )

    post_init_attrs = []
    if rounding_mode != RoundingMode.RN:
        post_init_attrs.append(("rounding_mode", rounding_mode))
    if add_to_output:
        post_init_attrs.append(("add_to_output", True))

    epi_values = {
        "alpha": alpha,
        "beta": beta,
        "mRowVecBroadcast": rowvec_bias,
        "mColVecBroadcast": colvec_bias,
        "sr_seed": sr_seed,
        "mSFD": SFD,
        "sfd_norm_const": sfd_norm_const,
        "mSFDCol": SFDCol,
    }
    return build_gemm_epi_plan(
        _SM_TO_DEFAULT_CLS[device_capacity[0]],
        device_capacity,
        A,
        B,
        D,
        C,
        epi_values=epi_values,
        tile_M=tile_M,
        tile_N=tile_N,
        cluster_M=cluster_M,
        cluster_N=cluster_N,
        cluster_K=cluster_K,
        tile_K=tile_K,
        num_warps=num_warps,
        pingpong=pingpong,
        persistent=persistent,
        is_dynamic_persistent=is_dynamic_persistent,
        max_swizzle_size=max_swizzle_size,
        varlen_m=varlen_m,
        varlen_k=varlen_k,
        gather_A=gather_A,
        has_batch_idx_permute=batch_idx_permute is not None,
        b_kn=b_kn,
        swap_ab=swap_ab,
        use_tma_gather=use_tma_gather,
        concat_layout=concat_layout,
        sf_dtype=sf_dtype,
        sf_vec_size=sf_vec_size,
        sf_batched=SFA.ndim == 6 if blockscaled else True,
        sfa_batched=SFA.ndim == 6 if blockscaled else None,
        sfb_batched=SFB.ndim == 6 if blockscaled else None,
        a_mma_dtype=a_mma_dtype,
        b_mma_dtype=b_mma_dtype,
        post_init_attrs=tuple(post_init_attrs),
        has_ag=has_ag,
        split_k=split_k,
        split_k_mode=split_k_mode,
        use_d_as_c=use_d_as_c,
        varlen_n=varlen_n,
    )
