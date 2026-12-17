# Copyright (c) 2025-2026, QuACK team.
# Based on the cute-dsl example:
# https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/blackwell_geforce/dense_gemm.py
# SM120-style GEMM using warp-level MMA (MmaF16BF16Op) + ldmatrix.
# Unlike SM90 WGMMA (which reads A/B from SMEM directly), warp-level MMA
# requires explicit SMEM→RMEM copies via ldmatrix before each MMA instruction.

# Measured facts (RTX 5090, 2026-07-29 — see AI/sm120_transform_fp8_tuning.md
# for the full session data; verify before assuming they changed):
# - Warp-mma dense rates (boosted clocks): bf16/f32acc 255 TF, fp8/f32acc
#   507 TF via BOTH the Ada-era sm_89 mma.sync (MmaFP8Op) AND the plain
#   kind::f8f6f4 instruction — measured head-to-head via inline PTX in one
#   harness (507.9 vs 506.4): the 2x datapath is EXCLUSIVE to the
#   .block_scale variant (kind::mxf8f6f4 unit-scale 918 in that harness,
#   1005 in the real kernel; fp8/f16acc 1017). That is why fp8 rides
#   MmaMXF8Op with constant unit ue8m0 scales below, and why a plain
#   kind::f8f6f4 atom (absent from the DSL anyway) would buy nothing.
# - fp8 mma.sync f32 accumulate keeps ~21-22 mantissa bits, TRUNCATING (RZ):
#   +1 onto 2^n survives to n=20 (bf16 datapath: n=21); identical boundary
#   for the mxf8f6f4 instruction. No Hopper-style slow accum needed; drift
#   is ~(K/32)*2^-21 relative.
# - W4 decode shapes (m <= 64) want tile_m=128 with split-k pushed until
#   k-tiles/split < 32 (relax to 16 under ~96 CTAs); the 170-SM part rewards
#   grids well past the H100 112-CTA target. Short-K prefill wants tile_n
#   128 (pick_w4_cfg's sm120 branch has the measured numbers).
# - PTX 9.2 direct fp4/fp8->bf16x2 cvts decode 2.0x/1.6x faster than the
#   sm90 prmt-LUT/f16-route sequences (2.45x with the fused ue8m0 scale) —
#   see quack/blockscaled/convert.py `arch_has_bf16_narrow_cvt`.

import math
from dataclasses import dataclass
from typing import Tuple, Type, Callable, Optional
from functools import partial

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warp
from cutlass.cute.nvgpu.warp import mma as _warp_mma
from cutlass import Arch, Int32, Float32, const_expr

import cutlass.utils.blackwell_helpers as blackwell_helpers
from cutlass.utils import blockscaled_layout

from quack.gemm_kernel.reg_acc import GemmRegAccTmaBase
from quack.gemm_config import SplitKMode
from quack import sm80_utils
import quack.sm90_utils as quack_sm90_utils


_MXF8F6F4_DTYPES = (
    cutlass.Float8E4M3FN,
    cutlass.Float8E5M2,
    cutlass.Float6E2M3FN,
    cutlass.Float6E3M2FN,
    cutlass.Float4E2M1FN,
)


@dataclass(frozen=True)
class MmaFP8MixedOp(warp.MmaFP8Op):
    """``MmaFP8Op`` with an independent B dtype.

    The sm_89 fp8 instruction takes ``.e4m3``/``.e5m2`` qualifiers
    independently (PTX emits e.g. ``mma.sync.aligned.m16n8k32.row.col.f32
    .e4m3.e5m2.f32``), and the ``MmaAtomSM89Type`` IR type already accepts
    separate (aType, bType) — only the upstream Python op class narrows to
    same-dtype. This is the mixed-fp8 FALLBACK for targets without
    kind::mxf8f6f4 (H100 CI proxy legs); fp6/fp4 pairs have no fallback (the
    SM89 atom's verifier admits e4m3/e5m2 only)."""

    b_dtype: Type[cutlass.Numeric] = cutlass.Float8E5M2

    def __post_init__(self) -> None:
        fp8_dtypes = (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
        assert self.ab_dtype in fp8_dtypes and self.b_dtype in fp8_dtypes, (
            f"MmaFP8MixedOp operands must be fp8, got {self.ab_dtype} x {self.b_dtype}"
        )
        assert self.acc_dtype in (Float32, cutlass.Float16)
        assert self.shape_mnk in [(16, 8, 32), (16, 8, 16)]

    def _make_trait(self, *, loc=None, ip=None, **kwargs):
        shape_mnk = _warp_mma._pack_shape(self.shape_mnk, loc=loc, ip=ip)
        ty = _warp_mma._cute_nvgpu_ir.MmaAtomSM89Type.get(
            shape_mnk.type.attribute,
            self.ab_dtype.mlir_type,
            self.b_dtype.mlir_type,
            self.acc_dtype.mlir_type,
        )
        return _warp_mma.MmaFP8Trait(_warp_mma.make_atom(ty, loc=loc, ip=ip))


@dataclass(frozen=True)
class MmaMXF8F6F4OpFull(warp.MmaMXF8F6F4Op):
    """``MmaMXF8F6F4Op`` minus the upstream pair allow-list.

    PTX ``mma.sync.kind::mxf8f6f4`` admits ANY (a, b) pair from
    {e4m3, e5m2, e3m2, e2m3, e2m1} — the CUTLASS C++ ``SM120_16x8x32_TN``
    matrix instantiates all 25 combinations — but the DSL op class only
    whitelists fp4 x fp8. The trait construction (`_make_trait`) is fully
    dtype-generic, so this subclass keeps the arch / f32-acc / ue8m0-SF checks
    and drops the pair restriction. Same-dtype fp8 and fp4 still route to the
    dedicated ``MmaMXF8Op`` / ``MmaMXF4Op`` at dispatch (this op is only
    minted for genuinely mixed pairs and same-dtype fp6)."""

    def __post_init__(self) -> None:
        arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
        assert arch in self.admissible_archs, (
            f"MmaMXF8F6F4OpFull expects arch in {self.admissible_archs}, got {arch}"
        )
        assert self.acc_dtype == Float32, "kind::mxf8f6f4 requires f32 accumulation"
        assert self.sf_type == cutlass.Float8E8M0FNU, "kind::mxf8f6f4 requires ue8m0 scales"
        assert self.a_dtype in _MXF8F6F4_DTYPES and self.b_dtype in _MXF8F6F4_DTYPES, (
            f"kind::mxf8f6f4 operand dtypes must be one of {_MXF8F6F4_DTYPES}, "
            f"got {self.a_dtype} x {self.b_dtype}"
        )


# Bits to shift an FP4 register byte left by before mma.sync.kind::mxf8f6f4:
# ldsm.b4x16_p64 places the FP4 nibble in the LOW half of its 8-bit container,
# while the MMA reads it from the MIDDLE of the byte (cute::fp4_shift_A/B in
# cutlass/include/cute/atom/mma_traits_sm120.hpp). FP6 and FP8 need no shift.
FP4_SHIFT_BITS = 2


def _subbyte_ldmatrix_atom(dtype):
    """s2r atom for a sub-byte (fp4/fp6) operand of a kind::mxf8f6f4 pair:
    TMA left padded ALIGN8B/ALIGN16B groups in smem, and ldsm.b4x16_p64 /
    b6x16_p32 expands them into one byte lane per element."""
    return cute.make_copy_atom(
        warp.LdMatrix8x16x8bOp(transpose=False, num_matrices=4, unpack_bits=dtype.width),
        cutlass.Int8,
    )


def _fp4_shift_block(frag, k_block):
    """Shift one k-block of an FP4 mixed-mode A/B fragment into MMA position
    (see FP4_SHIFT_BITS). Runs after each ldmatrix produce; every block is
    reloaded before its next use, so the shift applies exactly once."""
    v = cute.recast_tensor(frag[None, None, k_block], cutlass.Int8)
    for i in range(cute.size(v)):
        v[i] = cutlass.Int8(v[i] << FP4_SHIFT_BITS)


def _make_sf_copy_block(tiled_mma, sf_dtype, sSFA, sSFB, tCrSFA, tCrSFB, tidx):
    """s2r copies for REAL blockscaled SFA/SFB fragments (universal copy; the
    SF TV layouts are fixed by the block-scaled MMA atom, see
    mma_traits_sm120.hpp). Returns ``copy_sf_block(stage_idx, k_block)`` which
    copies both operands' scale fragments for one k-block of one pipeline
    stage — same produce seam shape as ``canonical_a_load_s2r``."""
    atom_copy_SF = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), sf_dtype)
    perm_mnk = tiled_mma.permutation_mnk
    smem_tiled_copy_SFA = cute.make_tiled_copy(
        atom_copy_SF,
        blackwell_helpers.get_layoutSFA_TV(tiled_mma),
        (cute.size(perm_mnk[0]), cute.size(perm_mnk[2])),
    )
    smem_tiled_copy_SFB = cute.make_tiled_copy(
        atom_copy_SF,
        blackwell_helpers.get_layoutSFB_TV(tiled_mma),
        (cute.size(perm_mnk[1]), cute.size(perm_mnk[2])),
    )
    thr_copy_SFA = smem_tiled_copy_SFA.get_slice(tidx)
    thr_copy_SFB = smem_tiled_copy_SFB.get_slice(tidx)
    # (CPY, CPY_MN, CPY_K, STAGE)
    tCsSFA_copy_view = thr_copy_SFA.partition_S(sSFA)
    tCsSFB_copy_view = thr_copy_SFB.partition_S(sSFB)
    tCrSFA_copy_view = thr_copy_SFA.retile(tCrSFA)
    tCrSFB_copy_view = thr_copy_SFB.retile(tCrSFB)

    def copy_sf_block(stage_idx, k_block):
        # The SF views carry stride-0 broadcast modes (one scale per
        # sf_vec_size elements); filter AFTER slicing the k-block/stage so
        # mode coalescing cannot disturb the indexing — each scale is then
        # copied once.
        cute.copy(
            smem_tiled_copy_SFA,
            cute.filter_zeros(tCsSFA_copy_view[None, None, k_block, stage_idx]),
            cute.filter_zeros(tCrSFA_copy_view[None, None, k_block]),
        )
        cute.copy(
            smem_tiled_copy_SFB,
            cute.filter_zeros(tCsSFB_copy_view[None, None, k_block, stage_idx]),
            cute.filter_zeros(tCrSFB_copy_view[None, None, k_block]),
        )

    return copy_sf_block


def _sf_group_vmk(t, k_atoms):
    """Group a raw SM120 SF fragment (V, rest-MN modes..., K modes...) to
    rank-3 (V, MN, K), walking the K modes off the right until their sizes
    multiply to ``k_atoms`` (= tile_K / 32). Plain-python trace-time helper:
    shapes are static, and it must NOT run under the DSL preprocessor (an
    in-kernel ``while`` is rewritten to dynamic control flow, turning the
    mode index into an Int32 that cute.size rejects)."""
    r = cute.rank(t)
    i, prod = r, 1
    while prod < k_atoms and i > 1:
        i -= 1
        prod *= cute.size(t, mode=[i])
    t = cute.group_modes(t, i, r)
    return cute.group_modes(t, 1, i)


def _mask_sf_block(tCrSF, k_block, valid, scale_vec):
    """Zero an all-padding k-block's scale fragment in registers.

    0x00 is finite in both scale dtypes (2^-127 in UE8M0, +0.0 in E4M3FN), so
    multiplying against TMA-zero-filled A/B adds +0.0 without NaNs while
    keeping the peeled last K tile branchless. ``scale_vec`` (= inst_K //
    sf_vec_size in {1, 2, 4}) matches the contiguous per-atom scale width so
    ptxas emits one SEL per MN atom.
    """
    dt = cutlass.Uint32 if scale_vec == 4 else (cutlass.Uint16 if scale_vec == 2 else cutlass.Uint8)
    v = cute.recast_tensor(cute.filter_zeros(tCrSF[None, None, k_block]), dt)
    for i in cutlass.range_constexpr(cute.size(v)):
        v[i] = cutlass.select_(valid, v[i], dt(0))


def _nmajor_fp8_ldmatrix_atom(dtype: Type[cutlass.Numeric]):
    """Byte-granularity transposing ldmatrix (m16n16.x2.trans.b8, sm_100a/120a+)
    used by MN-major fp8 A and B loads."""
    mma_arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    assert mma_arch >= Arch.sm_100, (
        "SM120 MN-major fp8 operands require an sm_100+/sm_120+ compile target "
        "(ldmatrix.m16n16.trans.b8 has no Hopper equivalent)"
    )
    return cute.make_copy_atom(warp.LdMatrix16x16x8bOp(transpose=True, num_matrices=2), dtype)


class GemmSm120(GemmRegAccTmaBase):
    """SM120-style GEMM using warp-level MMA instead of WGMMA.

    Key differences from SM90:
    - Uses warp-level MMA (MmaF16BF16Op m16n8k16, or MmaMXF8Op / MmaFP8Op
      m16n8k32 for 8-bit operands) instead of WGMMA (warp-group, 128 threads)
    - Requires explicit SMEM→RMEM copy via ldmatrix before MMA
    - One producer warpgroup and one or two groups of MMA warps
    - Pingpong: 2 warp groups of (2,2,1), each processing alternating tiles
    - fp8 (e4m3/e5m2): supports both K-major (via 16-bit ldmatrix) and MN-major
      (via transposing m16n16.trans.b8 ldmatrix on sm_100+/sm_120+). No
      slow-accum path: unlike Hopper's ~fp13 QGMMA accumulator, SM120's fp8
      mma.sync f32 accumulate keeps ~21-22 mantissa bits (measured on RTX 5090:
      +1 onto 2^n survives through n=20, one bit short of the bf16 datapath;
      truncating add), so the per-k-tile promotion buys nothing.

    A-operand transforms (quack/operand_transform/) are supported through the
    same ``copy_block(stage_idx, b, k_tile)`` produce seam as GemmSm90's RS
    mainloop — A is always register-sourced here, so value fns / dropout wrap
    the canonical ldmatrix load, and layout-owning W4 decodes replace it.
    W4A8 fast-accum (int4smf) rides the fp8 warp MMA — the block-scaled 2x
    instruction when the tile qualifies; W4A8 promote (int4sm) stays
    SM90-only until this mainloop grows the per-k-tile promote seam.

    SM120 has no TMA multicast. The cluster and A/B multicast peer sets
    are singletons; scheduler and AB barriers are CTA-local.
    """

    arch = 120
    drain_all_load_warps = True
    # CUTLASS sm120_builder StagesC policy (sm120_get_tma_dispatch_policy):
    # StagesC = StagesD = min(EpiTiles, 2) — "smaller stage counts in order to
    # fit within the limited shared memory capacity". At 101376 B the SM90
    # base of 4 upfront C stages costs a whole AB stage wherever the C/D
    # footprint is large relative to the smem left over an AB-stage boundary:
    # on the autotune grid that's f32 C or D at 128x128, bf16 C at
    # 128x192/128x64/64x128, and fp4 with f32 C (the ubiquitous
    # bf16-C-into-bf16-D 128x128 case lands on identical picks either way —
    # the (64, 32) epi tile is small enough that the leftover refinement
    # converges to the same fixed point). Measured on RTX 5090 at 8192x8192
    # (settled interleaved medians, 2026-08-01): bf16 128x192coop+C
    # (1,9,5)->(2,2,2) 196->234 TF, bf16 128x128pp+f32 C (1,6,5)->(2,2,3)
    # 201->239 TF, fp8 128x128pp+f32 C 525->637 TF; no-flip controls flat.
    # The leftover refinement still deepens C when smem is actually free.
    # (CUTLASS's ReuseSmemC branch — StagesC = StagesD+1 sharing D's smem —
    # is not implemented here.)
    epi_c_stage_base = 2

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        a_dtype: Type[cutlass.Numeric],
        tile_shape_mnk: Tuple[int, int] | Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        pingpong: bool = False,
        is_persistent: bool = True,
        gather_A: bool = False,
        concat_layout: tuple | None = None,
        use_pdl: bool = True,
        split_k: int = 1,
        split_k_mode: int = SplitKMode.SERIAL,
        transform_a: Optional[Callable] = None,
        sf_vec_size: Optional[int] = None,
        # Blackwell cluster-launch-control dynamic persistence (CLC is
        # supported on sm_120a/121a, same as sm_100 — CUTLASS_ARCH_CLC_ENABLED
        # covers the GeForce parts). The scheduler warp doubles as the load
        # warp here, so no throttle barrier is needed (it self-paces).
        use_clc_persistence: bool = False,
        # blockscaled MMA element types when they differ from the storage
        # dtypes (packed fp6 crosses the FFI boundary as raw bytes)
        a_mma_dtype: Optional[Type[cutlass.Numeric]] = None,
        b_mma_dtype: Optional[Type[cutlass.Numeric]] = None,
    ):
        super().__init__(
            acc_dtype,
            a_mma_dtype if a_mma_dtype is not None else a_dtype,
            tile_shape_mnk,
            cluster_shape_mnk,
            pingpong=pingpong,
            is_persistent=is_persistent,
            gather_A=gather_A,
            use_clc_persistence=use_clc_persistence,
            concat_layout=concat_layout,
            use_pdl=use_pdl,
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
        if use_clc_persistence:
            # pingpong is fine: it consumes CLC responses one-at-a-time (both
            # WGs read every sched slot — see pingpong_sched_skip in kernel())
            assert is_persistent, "CLC persistence requires the persistent scheduler"
        # Blockscaled (real SFA/SFB operands loaded from gmem): see
        # _setup_tiled_mma for the supported dtype-pair / kind matrix.
        self.sf_vec_size = sf_vec_size
        self.blockscaled = sf_vec_size is not None
        # Mixed-dtype pairs (kind::mxf8f6f4 with independent a/b dtype
        # qualifiers) and same-dtype fp4 (kind::mxf4/mxf4nvf4): resolved in
        # _setup_tiled_mma once b_dtype is known.
        self.use_mxf8f6f4_op = False
        self.use_mxf4_op = False
        self.a_fp4_in_mixed = False
        self.b_fp4_in_mixed = False
        if self.blockscaled:
            assert sf_vec_size in (16, 32), (
                "SM120 blockscaled requires sf_vec_size 32 (MX formats) or 16 (NVFP4)"
            )
            assert not gather_A, "Blockscaled SM120 GEMM does not support gather_A"
            assert transform_a is None, "Blockscaled SM120 GEMM does not support transform_a"
        if a_mma_dtype is not None or b_mma_dtype is not None:
            assert sf_vec_size is not None, "a/b_mma_dtype are blockscaled-only (packed fp6)"
        self.b_mma_dtype_cfg = b_mma_dtype
        # SM120 has no TMA multicast. A cluster's multicast A/B loads would compile to
        # driver syscalls (__cuda_syscall_cp_async_bulk_tensor_*_tile_multicast) that
        # save no bandwidth and fail on 4-bit tensormaps (emulate_tma assertion).
        if any(c != 1 for c in cluster_shape_mnk):
            raise ValueError(
                "SM120 GEMM requires cluster shape (1, 1, 1) (SM120 has no TMA multicast), "
                f"got {tuple(cluster_shape_mnk)}"
            )
        tile_M, tile_N = self.cta_tile_shape_mnk[:2]
        if self.blockscaled:
            # The SF smem layouts cover whole 128-row/col SF atoms, and the
            # upstream partition_fragment_SFA/SFB helpers only handle whole
            # 128-wide tiles (the CUTLASS SM120 example has the same
            # restriction).
            assert tile_M in (128, 256) and tile_N in (128, 256), (
                f"Blockscaled SM120 GEMM requires tile_M/tile_N in (128, 256), "
                f"got ({tile_M}, {tile_N})"
            )

        # Pingpong: 2 warp groups each with (2,2,1) atom layout
        # Non-pingpong: 1 group of 8 warps with (4,2,1) atom layout.
        # Layout-owning transforms (W4 decodes) get atom_n = 1 instead: with
        # atom_n = 2 the A fragment — and therefore the whole in-register
        # dequant — is duplicated across the N warp pair, and the 32-wide N
        # span forces tile_N >= 32 (2x padded-B traffic at decode shapes).
        # atom_m = 8 when tile_M has whole 128-row steps (8 warps, prefill),
        # else 4 (one 4-warp MMA group, 256-thread CTA, decode tiles).
        self.mma_inst_mnk = (16, 8, 16) if self.mma_a_dtype.width == 16 else (16, 8, 32)
        w4_owned = transform_a is not None and getattr(transform_a, "owned_fmt", None) is not None
        if self.pingpong:
            self.atom_layout_mnk = (2, 2, 1)
        elif w4_owned:
            self.atom_layout_mnk = (8, 1, 1) if tile_M % 128 == 0 else (4, 1, 1)
        else:
            self.atom_layout_mnk = (4, 2, 1)
        if tile_N % (16 * self.atom_layout_mnk[1]) != 0:
            # the N permutation gives each warp 16 consecutive columns: the
            # tiled MMA spans 16 * atom_n N
            raise ValueError(
                f"SM120 CTA tile N must be divisible by {16 * self.atom_layout_mnk[1]}"
            )
        # Consecutive N columns each warp owns in the tiled-MMA permutation.
        # 16 is the default (STSM / gated-epilogue layout). _setup_attributes
        # widens it to 32 when a vec-32 row SFD is active so a whole SF vector
        # sits inside one warp and the cross-warp amax exchange compiles away.
        self.mma_n_warp_run = 16
        warps_per_tile = math.prod(self.atom_layout_mnk)
        assert warps_per_tile % 4 == 0
        self.mma_warp_groups = 2 if self.pingpong else warps_per_tile // 4
        self.num_regs_load, self.num_regs_mma = (56, 224) if self.gather_A else (40, 232)

        self._finish_reg_acc_init(transform_a)

    def epi_smem_warp_shape_mnk(self):
        return self.atom_layout_mnk

    def _sf_smem_bytes_per_stage(self) -> int:
        if not self.blockscaled:
            return 0
        tile_m, tile_n, tile_k = self.cta_tile_shape_mnk
        # One 8-bit scale per sf_vec_size K elements, for both SFA and SFB.
        return (tile_m + tile_n) * tile_k // self.sf_vec_size

    def _setup_attributes(self, epilogue_args):
        from quack.epilogue.quantize_out import active_row_sfd_reqs

        # Row-direction SFD wider than the 16-column warp run (vec-32
        # mxfp8/mxfp4 quantized D, or a gated postact whose SF vector covers
        # up to 64 acc columns): widen the per-warp N run to 32 so as much of
        # the vector as possible is warp-local (the quantize amax stays a
        # lane butterfly; wider vectors fold their warp_N neighbors through
        # the sExch exchange). EXCEPT when the quantized target is a gated
        # aux output: the halved postact store rides the dummy-MMA STSM
        # retile contract (TileStore._make_tiled_copy_r2s), which encodes the
        # 16-column run — under a widened run its warp N offsets misplace
        # whole 8-column groups (verified empirically: a [0,2,1,3] block
        # permutation of the stored postact). The run stays 16 there and the
        # exchange covers the quantize instead. Decided BEFORE super() so
        # _setup_tiled_mma sees it; _compute_tile_shape_or_override widens
        # the epi tile N to cover both the 32 * atom_n permutation span and
        # whole SF vectors. Every B path follows the permutation:
        # make_tiled_copy_B / the SF fragment TV helpers derive from the
        # tiled MMA (blockscaled verified bitwise vs the 16-run kernel), the
        # hand-built n-major fp8 B ldmatrix is parametrized by the run (see
        # _nmajor_b_tiled_copy), and the plain fp8 path's unit ue8m0
        # fragments are permutation-insensitive constants. tile_n that the
        # 32 * atom_n permutation period does not divide falls back to the
        # sExch exchange, correct for any layout.
        ops = getattr(type(self), "_epi_ops", ())
        sfd_vec_acc, sfd_epi_n_min = active_row_sfd_reqs(ops, epilogue_args)
        # Any active gated TileStore (whether quantized or dense) rides the
        # dummy-MMA STSM contract encoding mma_n_warp_run == 16; keep run=16
        # whenever a gated store is active, even if D itself has row SFD.
        has_gated_store = any(
            op.is_tile_store() and op.gated and getattr(epilogue_args, op.name, None) is not None
            for op in ops
        )
        if (
            sfd_vec_acc > 16
            and not has_gated_store
            and self.atom_layout_mnk[1] > 1
            and self.cta_tile_shape_mnk[1] % (32 * self.atom_layout_mnk[1]) == 0
        ):
            self.mma_n_warp_run = 32
        # Epi tile N must cover whole SF vectors (asserted in to_params);
        # consumed by _compute_tile_shape_or_override, only when it divides
        # the CTA tile (otherwise leave the default and let the trace assert
        # report the unsupported tile).
        self._sfd_epi_n_min = (
            sfd_epi_n_min
            if sfd_epi_n_min and self.cta_tile_shape_mnk[1] % sfd_epi_n_min == 0
            else 0
        )
        super()._setup_attributes(epilogue_args)
        if self.blockscaled:
            self.sf_atom = blockscaled_layout.BlockScaledBasicChunk(self.sf_vec_size).layout
            self.sfa_smem_layout_staged = blockscaled_layout.sm120_make_smem_layout_sfa(
                self.tiled_mma, self.cta_tile_shape_mnk, self.sf_vec_size, self.ab_stage
            )
            self.sfb_smem_layout_staged = blockscaled_layout.sm120_make_smem_layout_sfb(
                self.tiled_mma, self.cta_tile_shape_mnk, self.sf_vec_size, self.ab_stage
            )

    def _setup_tiled_mma(self):
        """Set up warp-level MMA (MmaF16BF16Op / MmaMXF8Op / MmaMXF8F6F4OpFull
        / MmaFP8Op) and tile K.

        Every fp8/fp6/fp4 pair rides the BLOCK-SCALED kind::mxf8f6f4 mma
        whenever it can — with real SF operands when blockscaled, and with
        constant unit (2^0) scale fragments otherwise: the DSL exposes no
        plain kind::f8f6f4 atom (MmaFP8Op is the Ada-era sm_89 opcode, which
        runs at HALF the block-scaled instruction's rate — measured RTX 5090:
        507 vs 1005 TFLOPS dense e4m3, with the identical ~21-22-bit
        truncating f32 accumulator — probed bit-for-bit, same +1-onto-2^n
        keep/lost boundary at n=20/21 and the same RZ signature). The unit-SF
        operand costs one constant byte fragment per (m-atom, k-atom) and no
        loads. A/B dtypes are INDEPENDENT (the CUTLASS C++ SM120_16x8x32_TN
        matrix instantiates all 25 combinations of e4m3/e5m2/e2m3/e3m2/e2m1;
        the upstream DSL op only whitelists fp4 x fp8, relaxed by
        MmaMXF8F6F4OpFull); same-dtype fp8 keeps the dedicated MmaMXF8Op and
        same-dtype fp4 the packed kind::mxf4 / mxf4nvf4 atoms (blockscaled
        only, inst K 64). Constraints for the unit-scale path: f32 accumulator,
        tile_M % 128 == 0 (the SF fragment partition helpers assume whole
        128-row SF blocks), tile_K % 128, and a sm_120/121 COMPILE TARGET —
        kind::mxf8f6f4 has no Hopper equivalent (MmaMXF8Op admits only
        sm_120a/f, sm_121a/f), so the H100 CI proxy legs (QUACK_ARCH=120
        compiled for sm_90a) take the MmaFP8Op fallback, which is sm_89+,
        same-dtype-fp8-only, and numerically stricter there (full fp32 RNE
        accumulate vs SM120's ~21-22-bit RZ). Mixed pairs have NO fallback —
        off-target they raise."""
        # mma_a_dtype, not a_dtype: a layout-owning transform's mA is a
        # storage blob (e.g. uint8) decoded to the MMA compute dtype
        tile_k_resolved = (
            self.cta_tile_shape_mnk[2]
            if self.cta_tile_shape_mnk[2] > 0
            else self.mma_inst_mnk[2] * 4
        )
        mma_arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
        if const_expr(self.blockscaled):
            # Real block-scaled operands: unlike the unit-scale fast path
            # below, there is no MmaFP8Op fallback — the SF operands are real
            # data, so every condition is a hard requirement. Same-dtype fp8
            # rides the dedicated MmaMXF8Op; same-dtype fp4 rides the packed
            # kind::mxf4 (e8m0 vec32) / kind::mxf4nvf4 (e4m3 vec16) atoms with
            # inst K 64; every other legal pair (any mix of
            # e4m3/e5m2/e2m3/e3m2/e2m1, plus same-dtype fp6) rides
            # kind::mxf8f6f4 with independent a/b dtypes (MmaMXF8F6F4OpFull).
            assert self.mma_a_dtype in _MXF8F6F4_DTYPES and self.b_dtype in _MXF8F6F4_DTYPES, (
                f"SM120 blockscaled GEMM operand dtypes must be one of "
                f"{_MXF8F6F4_DTYPES}, got {self.mma_a_dtype} x {self.b_dtype}"
            )
            self.use_mxf4_op = self.mma_a_dtype.width == 4 and self.b_dtype.width == 4
            if const_expr(self.use_mxf4_op):
                # Packed nibbles all the way (regular fp4 smem/TMA, no
                # ALIGN8B unpack, no register shift); one instruction covers
                # K 64.
                self.mma_inst_mnk = (16, 8, 64)
                if const_expr(self.sf_vec_size == 16):
                    assert self.sf_dtype == cutlass.Float8E4M3FN, (
                        f"NVFP4 (sf_vec_size=16) requires e4m3 scales, got {self.sf_dtype}"
                    )
                else:
                    assert self.sf_dtype == cutlass.Float8E8M0FNU, (
                        f"MXFP4 (sf_vec_size=32) requires e8m0 scales, got {self.sf_dtype}"
                    )
            else:
                assert self.sf_vec_size == 32 and self.sf_dtype == cutlass.Float8E8M0FNU, (
                    f"SM120 blockscaled (kind::mxf8f6f4) requires e8m0 scales at "
                    f"sf_vec_size 32, got {self.sf_dtype} / {self.sf_vec_size}"
                )
            assert self.acc_dtype == Float32, "SM120 blockscaled GEMM requires f32 accumulation"
            # MN-major operands are supported for fp8 only: both sides ride
            # the byte-granularity transposing ldmatrix (m16n16.trans.b8) —
            # A via make_tiled_copy_A, B via a hand-built TV layout (see
            # _nmajor_b_tiled_copy). Sub-byte operands pack two/more
            # MN-adjacent elements per byte when MN-major, which no ldmatrix
            # variant can transpose.
            assert not self.a_layout.is_m_major_a() or self.mma_a_dtype.width == 8, (
                "SM120 blockscaled GEMM supports M-major A for fp8 only"
            )
            assert not self.b_layout.is_n_major_b() or self.b_dtype.width == 8, (
                "SM120 blockscaled GEMM supports N-major B for fp8 only"
            )
            # one SF atom column covers 4 * sf_vec_size K elements
            assert tile_k_resolved % (4 * self.sf_vec_size) == 0, (
                f"Blockscaled CTA tile K ({tile_k_resolved}) must be divisible by one SF atom "
                f"column (4 * sf_vec_size = {4 * self.sf_vec_size})"
            )
            assert mma_arch in warp.MmaMXF8Op.admissible_archs, (
                "SM120 blockscaled GEMM needs an sm_120a/f or sm_121a/f compile target "
                "(the block_scale mma kinds have no Hopper equivalent)"
            )
            self.use_mxf8_mma = True
        else:
            # Plain (unit-scale) path: the same kind::mxf8f6f4 instruction
            # with constant 2^0 scales — including mixed pairs, which the
            # Ada-era MmaFP8Op cannot express at all. The conditions are the
            # unit-scale SF fragment machinery's requirements.
            pair_in_matrix = (
                self.mma_a_dtype in _MXF8F6F4_DTYPES
                and self.b_dtype in _MXF8F6F4_DTYPES
                and not (self.mma_a_dtype.width == 4 and self.b_dtype.width == 4)
            )
            self.use_mxf8_mma = (
                pair_in_matrix
                and self.acc_dtype == Float32
                and self.cta_tile_shape_mnk[0] % 128 == 0
                # the SF layout is 4-SF (128-k at vec 32) granular
                and tile_k_resolved % 128 == 0
                # ptxas-target gate, not a dispatch gate (see docstring): mirror
                # the op's own __post_init__ admissibility check
                and mma_arch in warp.MmaMXF8Op.admissible_archs
            )
            if const_expr(not self.use_mxf8_mma and self.mma_a_dtype.width < 16):
                # The Ada-instruction fallback (m16n8k32, sm_89+: H100 CI
                # proxy legs, or tiles the SF fragment helpers can't cover)
                # exists for fp8 pairs only — including MIXED e4m3 x e5m2
                # (independent PTX qualifiers, MmaFP8MixedOp); fp6/fp4 pairs
                # have none (the SM89 atom's verifier admits e4m3/e5m2 only).
                assert self.mma_a_dtype.width == 8 and self.b_dtype.width == 8, (
                    f"SM120 GEMM with sub-byte operands ({self.mma_a_dtype} x {self.b_dtype}) "
                    f"requires the kind::mxf8f6f4 path: an sm_120a/f or sm_121a/f compile "
                    f"target, tile_M % 128 == 0, and tile_K % 128 == 0 (no Ada fallback)"
                )
        # Pairs served by kind::mxf8f6f4 with independent a/b dtype qualifiers
        # (genuinely mixed, or same-dtype fp6 which has no dedicated op);
        # same-dtype fp8 stays on MmaMXF8Op, same-dtype fp4 on MXF4/NVF4.
        self.use_mxf8f6f4_op = self.use_mxf8_mma and (
            self.mma_a_dtype != self.b_dtype or self.mma_a_dtype.width == 6
        )
        # Sub-byte sides of a kind::mxf8f6f4 pair are TMA-loaded via the
        # padded tensormaps — 16U4_ALIGN8B for fp4 (8 packed-nibble bytes + 8
        # pad bytes per 16 elements), 16U6_ALIGN16B for fp6 (12 data + 4 pad
        # bytes) — so smem storage and TMA-internal dtype are byte-domain
        # (Int8); ldsm.b4x16_p64 / b6x16_p32 expands into byte lanes at s2r
        # time. Only fp4 additionally needs the << 2 register shift (see
        # FP4_SHIFT_BITS). Same-dtype fp4 (kind::mxf4/mxf4nvf4) stays PACKED
        # throughout — regular fp4 smem, plain 16-bit ldmatrix, no shift.
        self.a_fp4_in_mixed = self.use_mxf8f6f4_op and self.mma_a_dtype.width == 4
        self.b_fp4_in_mixed = self.use_mxf8f6f4_op and self.b_dtype.width == 4
        if const_expr(self.use_mxf8f6f4_op):
            if const_expr(self.mma_a_dtype.width < 8):
                self.a_smem_dtype = cutlass.Int8
                self.a_tma_internal_dtype = cutlass.Int8
            if const_expr(self.b_dtype.width < 8):
                self.b_smem_dtype = cutlass.Int8
                self.b_tma_internal_dtype = cutlass.Int8
        if const_expr(self.mma_a_dtype.width == 16):
            op = warp.MmaF16BF16Op(self.mma_a_dtype, self.acc_dtype, self.mma_inst_mnk)
        elif const_expr(self.use_mxf4_op):
            if const_expr(self.sf_vec_size == 16):
                op = warp.MmaMXF4NVF4Op(self.mma_a_dtype, self.acc_dtype, cutlass.Float8E4M3FN)
            else:
                op = warp.MmaMXF4Op(self.mma_a_dtype, self.acc_dtype, cutlass.Float8E8M0FNU)
        elif const_expr(self.use_mxf8f6f4_op):
            op = MmaMXF8F6F4OpFull(
                self.mma_a_dtype, self.b_dtype, self.acc_dtype, cutlass.Float8E8M0FNU
            )
        elif const_expr(self.use_mxf8_mma):
            op = warp.MmaMXF8Op(self.mma_a_dtype, self.acc_dtype, cutlass.Float8E8M0FNU)
        elif const_expr(self.mma_a_dtype != self.b_dtype):
            # mixed-fp8 Ada fallback (independent .e4m3/.e5m2 qualifiers)
            op = MmaFP8MixedOp(
                self.mma_a_dtype, self.acc_dtype, self.mma_inst_mnk, b_dtype=self.b_dtype
            )
        else:
            op = warp.MmaFP8Op(self.mma_a_dtype, self.acc_dtype, self.mma_inst_mnk)
        tC = cute.make_layout(self.atom_layout_mnk)
        atom_m, atom_n, atom_k = self.atom_layout_mnk
        # Each warp owns mma_n_warp_run consecutive N columns: 16 by default
        # (for STSM and for gated epilogue), 32 when a vec-32 row SFD wants
        # whole SF vectors warp-local (see _setup_attributes).
        permutation_n = cute.make_ordered_layout(
            (self.mma_inst_mnk[1], atom_n, self.mma_n_warp_run // self.mma_inst_mnk[1]),
            order=(0, 2, 1),
        )
        permutation_mnk = (
            atom_m * self.mma_inst_mnk[0],
            permutation_n,
            atom_k * self.mma_inst_mnk[2],
        )
        self.tiled_mma = cute.make_tiled_mma(op, tC, permutation_mnk=permutation_mnk)
        tile_k = (
            self.cta_tile_shape_mnk[2]
            if self.cta_tile_shape_mnk[2] > 0
            else self.mma_inst_mnk[2] * 4
        )
        assert tile_k > 0, "CTA tile K must be positive"
        assert tile_k % self.mma_inst_mnk[2] == 0, (
            f"CTA tile K ({tile_k}) must be divisible by MMA instruction K ({self.mma_inst_mnk[2]})"
        )
        if const_expr(self.blockscaled):
            assert tile_k >= 2 * self.mma_inst_mnk[2], (
                f"Blockscaled SM120 CTA tile K ({tile_k}) must cover at least 2 MMA "
                f"k-blocks ({2 * self.mma_inst_mnk[2]}) for register-pipelined preload"
            )
        if self.transform_a is not None and self.transform_a.tile_k is not None:
            assert tile_k == self.transform_a.tile_k, (
                f"transform_a requires tile_K == {self.transform_a.tile_k}, got {tile_k}"
            )
        self.cta_tile_shape_mnk = (self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1], tile_k)

    def canonical_a_load(self, tiled_mma, sA, tidx, tCrA):
        """The canonical A produce for the warp-MMA mainloop: the same
        ldmatrix seam as SM90 RS (identical fragment atoms), with the smem
        major passed explicitly — the warp MMA ops carry no major mode
        (operand layout is fixed K-major; the smem major only picks LDSM vs
        LDSM.T). K-major fp8 A rides the 16-bit LDSM atom typed at fp8 (a
        k-major byte pair is one 16-bit unit); M-major fp8 A uses the
        transposing m16n16.trans.b8 atom (sm_100+/sm_120+)."""
        atom = None
        position_independent = True
        if const_expr(self.use_mxf8f6f4_op and self.mma_a_dtype.width < 8):
            # Sub-byte side of a kind::mxf8f6f4 pair: smem holds padded
            # ALIGN8B/ALIGN16B groups; ldsm.b4x16_p64 / b6x16_p32 expands into
            # byte lanes (k-major only, no transposing variant). Plain
            # partition — the padded source addressing lives in the atom's
            # value layout.
            atom = _subbyte_ldmatrix_atom(self.mma_a_dtype)
            position_independent = False
        elif const_expr(self.mma_a_dtype.width == 8 and self.a_layout.is_m_major_a()):
            atom = _nmajor_fp8_ldmatrix_atom(self.mma_a_dtype)
            position_independent = False
        elif const_expr(self.mma_a_dtype.width < 16):
            # K-major fp8, and the packed same-dtype fp4 kinds (a k-major
            # nibble quartet is one 16-bit unit)
            atom = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.mma_a_dtype
            )
        return quack_sm90_utils.canonical_a_load_s2r(
            tiled_mma,
            sA,
            tidx,
            tCrA,
            position_independent=position_independent,
            transpose=self.a_layout.is_m_major_a(),
            atom=atom,
        )

    def _init_mma_state(
        self, tiled_mma, sA, sB, sAuxA, mAuxA_mkl, sSFA, sSFB, tidx, warp_group_idx
    ):
        # ldmatrix copy atom for SMEM → RMEM (B side; A goes through the
        # copy_block seam below)
        if const_expr(self._use_nmajor_fp8_b()):
            # n-major fp8 B (dense or blockscaled): transposing b8 ldmatrix
            # with a hand-built TV layout (make_tiled_copy_B hits an np/h
            # mode-order mismatch against m16n8k32's B layout — see
            # _nmajor_b_tiled_copy)
            smem_tiled_copy_B = self._nmajor_b_tiled_copy()
        else:
            if const_expr(self.use_mxf8f6f4_op and self.b_dtype.width < 8):
                # sub-byte B of a kind::mxf8f6f4 pair: padded ALIGN smem +
                # unpacking ldmatrix (see canonical_a_load; k-major only).
                # (Same-dtype fp4 kinds keep packed smem and take the plain
                # 16-bit ldmatrix below.)
                atom_copy_ldmatrix_B = _subbyte_ldmatrix_atom(self.b_dtype)
            else:
                atom_copy_ldmatrix_B = cute.make_copy_atom(
                    warp.LdMatrix8x8x16bOp(self.b_layout.is_n_major_b(), 4),
                    self.b_dtype,
                )
            smem_tiled_copy_B = cute.make_tiled_copy_B(atom_copy_ldmatrix_B, tiled_mma)
        thr_copy_ldmatrix_B = smem_tiled_copy_B.get_slice(tidx)
        tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)

        # Make fragments
        thr_mma = tiled_mma.get_slice(tidx)
        a_owned = self.transform_a is not None and self.transform_a.owns_a_layout
        if const_expr(not a_owned):
            acc, tCsA, tCsB, tCrA, tCrB = sm80_utils.partition_fragment_ABC(
                thr_mma, self.cta_tile_shape_mnk, sA, sB
            )
        else:
            # mA is a storage blob: the A fragment can't be partitioned
            # from sA — build it from the tile shape (the transform's
            # copy_block fills it in fragment order)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C(self.cta_tile_shape_mnk[:2]), Float32
            )
            if const_expr(not self.use_mxf8_mma):
                tCrA = thr_mma.make_fragment_A(
                    thr_mma.partition_shape_A(cute.select(self.cta_tile_shape_mnk, [0, 2]))
                )
            else:
                # the block-scaled atom's fragment verifier rejects
                # shape-built fragments; partition a dummy k-major
                # (tile_M, tile_K) view instead (only shapes are used —
                # the pointer is never dereferenced) and fragment that.
                cA_fake = cute.make_tensor(
                    cute.recast_ptr(sB.iterator, dtype=self.mma_a_dtype),
                    cute.make_ordered_layout(
                        cute.select(self.cta_tile_shape_mnk, [0, 2]), order=(1, 0)
                    ),
                )
                tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(cA_fake))
            tCsB = thr_mma.partition_B(sB)
            tCrB = thr_mma.make_fragment_B(tCsB[None, None, None, 0])

        # Block-scaled fp8 (MmaMXF8Op). Two flavors:
        # - self.blockscaled: REAL scale factors — SF fragments partitioned
        #   from the staged smem SF tensors and copied s2r per k-block
        #   alongside A/B (universal copy; the SF TV layouts are fixed by
        #   the block-scaled MMA atom, see mma_traits_sm120.hpp).
        # - plain fp8 fast path: constant unit-scale fragments (see below).
        tCrSFA, tCrSFB = None, None
        copy_sf_block = None
        if const_expr(self.blockscaled):
            tCrSFA = blackwell_helpers.partition_fragment_SFA(sSFA[None, None, 0], thr_mma, tidx)
            tCrSFB = blackwell_helpers.partition_fragment_SFB(sSFB[None, None, 0], thr_mma, tidx)
            # Normalize to (V, MN, K) — same rest-mode walk as the
            # unit-scale path below. K atoms = k-blocks per tile (one SF
            # fragment slice per mma issue: inst K 32 for fp8/mixed, 64
            # for the packed fp4 kinds).
            k_atoms = self.cta_tile_shape_mnk[2] // self.mma_inst_mnk[2]
            tCrSFA = _sf_group_vmk(tCrSFA, k_atoms)
            tCrSFB = _sf_group_vmk(tCrSFB, k_atoms)
            copy_sf_block = _make_sf_copy_block(
                tiled_mma, self.sf_dtype, sSFA, sSFB, tCrSFA, tCrSFB, tidx
            )
        elif const_expr(self.use_mxf8_mma):
            # Constant unit-scale fragments: the partition helpers only
            # consume layout shapes, so a dummy tensor over any pointer
            # serves; the fragments are filled with ue8m0 1.0 (0x7F) once
            # and never reloaded — the block-scaled instruction is purely a
            # 2x-rate fp8 mma here.
            sfa_layout = blockscaled_layout.sm120_make_smem_layout_sfa(
                tiled_mma, self.cta_tile_shape_mnk, 32, 1
            )
            # the SF blob is 128-N granular (SFB layouts assert it); with
            # constant unit scales any N-slice is identical, so build a
            # single 128-N SFB fragment and broadcast mode-1 to MMA_N below
            # whenever tile_N != 128 (covering 64, 160, 192, 256, ...).
            sfb_tile = (
                self.cta_tile_shape_mnk[0],
                128,
                self.cta_tile_shape_mnk[2],
            )
            sfb_layout = blockscaled_layout.sm120_make_smem_layout_sfb(tiled_mma, sfb_tile, 32, 1)
            sf_ptr = cute.recast_ptr(sB.iterator, dtype=cutlass.Float8E8M0FNU)
            sSFA_like = cute.make_tensor(sf_ptr, sfa_layout)
            sSFB_like = cute.make_tensor(sf_ptr, sfb_layout)
            tCrSFA = blackwell_helpers.partition_fragment_SFA(
                sSFA_like[None, None, 0], thr_mma, tidx
            )
            tCrSFB = blackwell_helpers.partition_fragment_SFB(
                sSFB_like[None, None, 0], thr_mma, tidx
            )

            # Normalize to (V, MN, K): the raw fragments grow extra
            # rest-M/N modes past 128 rows (e.g. tile_N=256 -> rank 4
            # with a size-2 block mode BEFORE K) — grouping blindly from
            # mode 2 folds that block mode into K and scrambles the
            # per-k-block slices (read-out-of-fragment ue8m0 bytes decode
            # to NaN scales). Walk K off the right by size instead.
            tCrSFA = _sf_group_vmk(tCrSFA, self.cta_tile_shape_mnk[2] // 32)
            tCrSFB = _sf_group_vmk(tCrSFB, self.cta_tile_shape_mnk[2] // 32)
            cute.recast_tensor(tCrSFA, cutlass.Int8).fill(127)
            cute.recast_tensor(tCrSFB, cutlass.Int8).fill(127)
            if const_expr(cute.size(tCrSFB, mode=[1]) != cute.size(tCrB, mode=[1])):
                # Every byte of tCrSFB is the same unit scale (0x7F), so a
                # stride-0 broadcast over mode-1 matches any MMA_N (even
                # non-divisors of 128 like tile_N=160 or 192).
                tCrSFB = cute.composition(
                    tCrSFB,
                    (None, cute.make_layout(cute.size(tCrB, mode=[1]), stride=0), None),
                )

        # A produce seam: the canonical ldmatrix s2r load, or a
        # transform's own produce (e.g. blob LDS + dequant) — same
        # copy_block(stage_idx, b, k_tile) contract as GemmSm90's RS
        # mainloop.
        if const_expr(self.transform_a is not None):
            copy_block = self.transform_a.make_copy_block(
                tiled_mma,
                sA,
                tCrA,
                tidx,
                warp_group_idx,
                sAux=sAuxA,
                mAux=mAuxA_mkl if const_expr(self.transform_a.aux_raw) else None,
            )
        else:
            copy_block = self.canonical_a_load(tiled_mma, sA, tidx, tCrA)
        return acc, (
            tCrA,
            tCrB,
            tCrSFA,
            tCrSFB,
            copy_block,
            copy_sf_block,
            smem_tiled_copy_B,
            tCsB_copy_view,
        )

    @cute.jit
    def _mma_tile(
        self,
        ab_pipeline,
        ab_read_state,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        mma_ctx: tuple,
        k_tile_start: Int32,
        k_tile_cnt: Int32,
        len_k: Int32,
        k_tile_total: Int32,
        warp_group_idx: Int32,
    ):
        from cutlass.cute.experimental import iket

        (
            tCrA,
            tCrB,
            tCrSFA,
            tCrSFB,
            copy_block,
            copy_sf_block,
            smem_tiled_copy_B,
            tCsB_copy_view,
        ) = mma_ctx
        # Hide zero-fill and the ragged-K tail calculation behind the peer WG's MMA.
        acc.fill(0.0)
        sf_valid_insts_last_tile = None
        if const_expr(self.blockscaled):
            # Even dense K can end inside a scale atom. TMA zero-fills the
            # values, not the unused scales in that atom (0 * NaN is NaN).
            # Only the split containing the global tail may mask scales.
            k_valid = len_k - (k_tile_total - 1) * self.cta_tile_shape_mnk[2]
            sf_valid_insts_last_tile = cute.ceil_div(k_valid, self.mma_inst_mnk[2])
            if const_expr(self.split_k > 1) and k_tile_start + k_tile_cnt != k_tile_total:
                sf_valid_insts_last_tile = Int32(self.cta_tile_shape_mnk[2] // self.mma_inst_mnk[2])
        if const_expr(self.pingpong):
            self.pingpong_barrier_sync(warp_group_idx, stage="mma")
        iket.range_push("mma")
        ab_read_state = self.mma(
            ab_pipeline,
            ab_read_state,
            tiled_mma,
            acc,
            k_tile_cnt,
            copy_block,
            smem_tiled_copy_B,
            tCsB_copy_view,
            tCrA,
            tCrB,
            k_tile_start=k_tile_start,
            tCrSFA=tCrSFA,
            tCrSFB=tCrSFB,
            copy_sf_block=copy_sf_block,
            sf_valid_insts_last_tile=sf_valid_insts_last_tile,
        )
        if const_expr(self.pingpong):
            # Cue for next WG's MMA to start
            self.pingpong_barrier_arrive(1 - warp_group_idx, stage="mma")
        iket.range_pop()
        return ab_read_state

    def _use_nmajor_fp8_b(self) -> bool:
        """Whether B uses the hand-built transposing b8 ldmatrix path (both
        dense and blockscaled n-major fp8 B share m16n8k32's B fragment)."""
        return self.b_dtype.width == 8 and self.b_layout.is_n_major_b()

    def _nmajor_b_tiled_copy(self):
        """Tiled copy for n-major fp8 B: ldmatrix.m16n16.x2.trans.b8 with a
        hand-built TV layout, so partition_S / cute.copy work exactly like
        every other B copy (only retile is replaced — see _retile_b).

        Since cutlass-dsl 4.8.1 (verified on 4.8.1 and 4.9.0), the atom's
        Dst layout ``((4,8),(1,4,2,2)):((64,1),(1,16,8,256))`` matches hardware
        delivery 16/16: lane ``(a, b) = (l%4, l//4)`` receives bytes
        ``(kb, np, h)`` at ``n = wn*n_run + b + 8*np, k = 4a + kb + 16h``
        (``h`` = the x2-matrix mode = the k16 half). However, ``m16n8k32``'s
        tiled B layout orders ``h`` inner to ``np`` — ``((kb:4, h:2), np:2)``
        because each MMA atom covers N=8, K=32 — whereas the 16x16x2 ldmatrix
        orders ``np`` inner to ``h`` (matching A's 16x32 atom, which is why
        ``make_tiled_copy_A`` works directly). Passing ``tv_layout_B_tiled``
        through ``make_tiled_copy_B`` therefore transposes ``np`` (8B along N)
        with ``h`` (16 rows along K) in ``layout_src_tv``, producing a
        non-contiguous 64-bit-aligned ``tCsB`` that fails MLIR IR verification
        (128-bit alignment required). Building ``layout_tv`` in the atom's own
        ``(kb, np, h)`` order keeps ``partition_S`` contiguous; M-warps
        duplicate (stride 0), and a widened warp run (``mma_n_warp_run=32`` for
        vec-32 SFD) repeats the atom ``n_run/16`` times along N, 16 columns
        apart. Tested bit-exact against k-major B by
        ``test_blockscaled_gemm_b_n_major_bitwise``,
        ``test_sm120_b_n_major_tiles``, and ``test_quant_out_b_n_major``."""
        atom = _nmajor_fp8_ldmatrix_atom(self.b_dtype)
        atom_m, atom_n, _ = self.atom_layout_mnk
        n_run = self.mma_n_warp_run  # consecutive N per warp (16, or 32 for SFD)
        n_span = n_run * atom_n  # the tiled-mma N span
        # n_run/16 atom invocations per warp along N, 16 columns apart; value
        # modes stay atom-major so each invocation's 16 bytes are contiguous.
        layout_tv = cute.make_layout(
            ((4, 8, atom_m, atom_n), ((4, 2, 2), n_run // 16)),
            stride=((4 * n_span, 1, 0, n_run), ((n_span, 8, 16 * n_span), 16)),
        )
        return cute.make_tiled_copy(atom, layout_tv, (n_span, 32))

    def _retile_b(self, smem_tiled_copy_B, tCrB):
        """``smem_tiled_copy_B.retile(tCrB)``, except for the hand-built
        n-major fp8 B copy: ``tCrB`` has MMA fragment order
        ``(V=(kb:4, h:2), N=(np, g...), K)``, where ``h`` (stride 4) sits
        inside ``np`` (stride 8), whereas ``ldmatrix.m16n16.x2.trans.b8``
        delivers ``(kb:4, np:2, h:2)``. On cutlass-dsl 4.8.1 and 4.9.0,
        ``smem_tiled_copy_B.retile(tCrB)`` cannot permute across the V/N modes
        — it groups ``(fragment-V x next-K-block)`` instead of
        ``(kb, np, h)``, failing ``cute.copy`` mode-1 shape matching. Regroup
        ``tCrB`` by its own modes into ``((kb, np, h), (g...), K)`` instead
        (zero-cost register renaming). Strides come from the fragment layout
        itself, so the ``tile_n=256`` N-rest split around K carries through
        untouched."""
        if const_expr(not self._use_nmajor_fp8_b()):
            return smem_tiled_copy_B.retile(tCrB)
        (kb_s, h_s), n_shp, k_shp = tCrB.layout.shape
        (kb_d, h_d), n_std, k_std = tCrB.layout.stride
        if isinstance(n_shp, int):
            n_shp, n_std = (n_shp,), (n_std,)
        np_size, np_d = n_shp[0], n_std[0]
        assert np_size == self.mma_n_warp_run // 8, (
            f"n-major fp8 B fragment np mode ({np_size}) != warp run {self.mma_n_warp_run} / 8"
        )
        # Profile ((V, rest_v), N, K), congruent with partition_S's
        # ((16, n_run/16), N, K): V = one atom invocation's (kb, np-pair, h)
        # bytes; rest_v = per-warp atom repetitions along N.
        reps = np_size // 2
        n_rest_s = n_shp[1:] if len(n_shp) > 1 else (1,)
        n_rest_d = n_std[1:] if len(n_std) > 1 else (0,)
        layout = cute.make_layout(
            (((kb_s, 2, h_s), reps), n_rest_s, k_shp),
            stride=(((kb_d, np_d, h_d), 2 * np_d if reps > 1 else 0), n_rest_d, k_std),
        )
        return cute.make_tensor(tCrB.iterator, layout)

    @cute.jit
    def mma(
        self,
        ab_pipeline: cutlass.pipeline.PipelineAsync,
        ab_read_state: cutlass.pipeline.PipelineState,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        k_tile_cnt: Int32,
        copy_block: Callable,
        smem_tiled_copy_B: cute.TiledCopy,
        tCsB_copy_view: cute.Tensor,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        k_tile_start: Int32 = 0,
        tCrSFA: Optional[cute.Tensor] = None,
        tCrSFB: Optional[cute.Tensor] = None,
        copy_sf_block: Optional[Callable] = None,
        sf_valid_insts_last_tile: Optional[Int32] = None,
    ) -> cutlass.pipeline.PipelineState:
        """Warp-level MMA mainloop: A produced per k16 block through the
        ``copy_block(stage_idx, b, k_tile)`` seam (canonical ldmatrix s2r, or
        a transform's decode; ``k_tile`` is the GLOBAL k-tile index of the
        produced block, split-k correct via ``k_tile_start``), B via
        ldmatrix, then warp MMA. Same produce rhythm as CUTLASS's SM120
        collective and GemmSm90.mma_rs_interleaved: produce block k+1 (slot 0
        of the next stage at the tile's last block), then MMA block k — the
        warp-synchronous mma.sync needs none of the WGMMA commit-group/wait
        discipline, so the seam contract is the schedule alone.

        For real blockscaled operands, ``copy_sf_block(stage_idx, k_block)``
        copies the SFA/SFB scale fragments smem->rmem alongside each A/B
        k-block (same stage/slot rhythm).

        ``sf_valid_insts_last_tile`` counts instructions touching valid K in
        this split's last tile. Zero the scale fragments of wholly padded
        k-blocks in registers; scales within a partially valid instruction
        still need finite padding."""
        tCrB_copy_view = self._retile_b(smem_tiled_copy_B, tCrB)
        load_sB = partial(cute.copy, smem_tiled_copy_B)

        num_k_blocks = cute.size(tCrA, mode=[2])
        kt = Int32(k_tile_start)  # global k-tile index of the tile being consumed
        # Load first k-block only when k_tile_cnt > 0 (avoids unacquired SMEM
        # reads / copy_block calls on empty K=0 or empty split-K tiles).
        stage = ab_read_state.index
        tCsB_p = tCsB_copy_view[None, None, None, stage]
        if 0 < k_tile_cnt:
            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
            ab_pipeline.consumer_wait(ab_read_state, peek_ab_full_status)
            copy_block(stage, 0, kt)
            load_sB(tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])
            if const_expr(self.a_fp4_in_mixed):
                _fp4_shift_block(tCrA, 0)
            if const_expr(self.b_fp4_in_mixed):
                _fp4_shift_block(tCrB, 0)
            if const_expr(copy_sf_block is not None):
                copy_sf_block(stage, 0)

        for k_tile in cutlass.range(k_tile_cnt - 1, unroll=1):
            for k in cutlass.range_constexpr(num_k_blocks):
                k_next = 0 if k + 1 == num_k_blocks else k + 1
                if const_expr(k == num_k_blocks - 1):
                    # TMA writes this smem stage through the async proxy, while ldmatrix
                    # reads it through the generic proxy. Fence before release so the
                    # producer's next async-proxy write cannot race those reads; sync the
                    # warp because only one lane signals the empty mbarrier.
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    ab_pipeline.consumer_release(ab_read_state)
                    ab_read_state.advance()
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
                    stage = ab_read_state.index
                    tCsB_p = tCsB_copy_view[None, None, None, stage]
                    ab_pipeline.consumer_wait(ab_read_state, peek_ab_full_status)
                # the wrap load is the NEXT tile's slot-0 preload
                copy_block(stage, k_next, kt + 1 if k == num_k_blocks - 1 else kt)
                load_sB(tCsB_p[None, None, k_next], tCrB_copy_view[None, None, k_next])
                if const_expr(self.a_fp4_in_mixed):
                    _fp4_shift_block(tCrA, k_next)
                if const_expr(self.b_fp4_in_mixed):
                    _fp4_shift_block(tCrB, k_next)
                if const_expr(copy_sf_block is not None):
                    copy_sf_block(stage, k_next)
                if const_expr(tCrSFA is not None):
                    # block-scaled mma: the constant unit-scale SF fragments
                    # ride as list operands (see kernel())
                    cute.gemm(
                        tiled_mma,
                        acc,
                        [tCrA[None, None, k], tCrSFA[None, None, k]],
                        [tCrB[None, None, k], tCrSFB[None, None, k]],
                        acc,
                    )
                else:
                    cute.gemm(tiled_mma, acc, tCrA[None, None, k], tCrB[None, None, k], acc)
            kt += 1

        # Last k-tile (hoisted)
        if 0 < k_tile_cnt:
            for k in cutlass.range_constexpr(num_k_blocks):
                k_next = 0 if k + 1 == num_k_blocks else k + 1
                if const_expr(k == num_k_blocks - 1):
                    # TMA writes this smem stage through the async proxy, while ldmatrix
                    # reads it through the generic proxy. Fence before release so the
                    # producer's next async-proxy write cannot race those reads; sync the
                    # warp because only one lane signals the empty mbarrier.
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    ab_pipeline.consumer_release(ab_read_state)
                    ab_read_state.advance()
                if const_expr(k_next > 0):
                    copy_block(stage, k_next, kt)
                    load_sB(tCsB_p[None, None, k_next], tCrB_copy_view[None, None, k_next])
                    if const_expr(self.a_fp4_in_mixed):
                        _fp4_shift_block(tCrA, k_next)
                    if const_expr(self.b_fp4_in_mixed):
                        _fp4_shift_block(tCrB, k_next)
                    if const_expr(copy_sf_block is not None):
                        copy_sf_block(stage, k_next)
                        # The outer k_tile_cnt > 0 guarantees k == 0 is valid; zero
                        # all-padding k_next > 0 scale fragments in registers rather
                        # than branching around the MMA block (which spills in pingpong).
                        if const_expr(sf_valid_insts_last_tile is not None):
                            scale_vec = self.mma_inst_mnk[2] // self.sf_vec_size
                            valid = k_next < sf_valid_insts_last_tile
                            _mask_sf_block(tCrSFA, k_next, valid, scale_vec)
                            _mask_sf_block(tCrSFB, k_next, valid, scale_vec)
                if const_expr(tCrSFA is not None):
                    cute.gemm(
                        tiled_mma,
                        acc,
                        [tCrA[None, None, k], tCrSFA[None, None, k]],
                        [tCrB[None, None, k], tCrSFB[None, None, k]],
                        acc,
                    )
                else:
                    cute.gemm(tiled_mma, acc, tCrA[None, None, k], tCrB[None, None, k], acc)

        return ab_read_state

    def _compute_tile_shape_or_override(
        self,
        cta_tile_shape_mnk: Tuple[int, int, int],
        atom_layout_mnk: Tuple[int, int, int],
        element_type: Optional[Type[cutlass.Numeric]] = None,
        epi_tile_override: Tuple[int, int] | None = None,
    ) -> Tuple[int, int]:
        """Compute the epilogue tile shape or use override if provided.

        :param cta_tile_shape_mnk: CTA tile shape (M,N,K)
        :type cta_tile_shape_mnk: Tuple[int, int, int]
        :param element_type: Data type of elements
        :type element_type: type[cutlass.Numeric]
        :param epi_tile_override: Optional override for epilogue tile shape
        :type epi_tile_override: Tuple[int, int] or None

        :return: Computed epilogue tile shape
        :rtype: Tuple[int, int]
        """
        if epi_tile_override is not None:
            return epi_tile_override
        n_perf = 64 if element_type is not None and element_type.width == 8 else 32
        # The epilogue tile must cover the tiled MMA's warp spans, or the r2s
        # partition wraps across warps (permuted/duplicated corruption): M is
        # atom_m * 16 rows (hit by the (8,1,1) W4 layout whose span is 128 >
        # the default 64), N is mma_n_warp_run * atom_n columns (64 when the
        # run is widened to 32 for vec-32 SFD; a 32-column subtile then holds
        # a single warp's columns while the copy's N period is 64 — caught as
        # a cute.copy size mismatch in epi_load_acc_subtile). An active row
        # SFD additionally needs the subtile to cover whole SF vectors
        # (_sfd_epi_n_min, up to 64 acc columns for a gated postact vector).
        m_span = atom_layout_mnk[0] * 16
        n_span = max(self.mma_n_warp_run * atom_layout_mnk[1], getattr(self, "_sfd_epi_n_min", 0))
        tile_m = max(math.gcd(64, cute.size(cta_tile_shape_mnk, mode=[0])), m_span)
        tile_n = max(math.gcd(n_perf, cute.size(cta_tile_shape_mnk, mode=[1])), n_span)
        return (tile_m, tile_n)
