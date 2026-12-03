"""Mixed preferred/fallback cluster launches for SM100 CLC-persistent GEMMs.

Fallback support is on by default whenever CLC dynamic scheduling is enabled
(``is_dynamic_persistent=True``): one kernel body carries both cluster shapes'
load TMA atoms and selects atoms, multicast masks and barrier arrive counts at
runtime from the cluster's actual shape, and the driver may launch any mix of
preferred- and fallback-shaped clusters. The driver only falls back under
resource pressure, so the mixed-launch tests validate "correct for ANY mix",
while the forced tests deterministically execute the fallback path by shrinking
the preferred launch shape to the fallback shape (every cluster then launches
fallback-shaped and the runtime predicate selects the fallback atoms/masks/counts
of the production kernel).

Problem sizes are chosen to overfill the GPU (grid > SM count, counted at the
FALLBACK shape for the forced tests) so the CLC pending pool is non-empty and
work stealing actually happens — under-filled grids retire on their initial
tile and never exercise the steal decode.

Mixed-launch (preferred-shape) tests are limited to cluster size <= 2: CLC
scheduling with cluster sizes >= 4 — e.g. (2,2), (4,1), (4,2), (2,4) — hangs
under GPU contention on unmodified main, independent of fallback support. The
forced tests launch at the fallback shape (size <= 2), so they additionally
cover a 2-CTA preferred (2,2) whose fallback is the intact (2,1) pair.

The retirement drain (``cancel_pending_tail``) runs in preferred-shaped clusters
only, so no forced test exercises it; the mixed-launch tests do, for whichever
clusters the driver launches preferred-shaped.
"""

import math

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.runtime import from_dlpack

import quack.gemm as gemm_module
from quack.cute_dsl_utils import get_compile_target_capacity, get_device_capacity
from quack.gemm import gemm as quack_gemm
from quack.gemm_sm100 import GemmSm100
from quack.tile_scheduler import (
    RasterOrderOption,
    VarlenMTileScheduler,
    VarlenMTileSchedulerArguments,
)

requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] not in (10, 11)
    or get_compile_target_capacity()[0] not in (10, 11)
    or get_device_capacity()[0] not in (10, 11),
    reason="Mixed (preferred/fallback) cluster launch is SM100/SM110 only",
)

DTYPE = torch.bfloat16
ATOL, RTOL = 2e-5, torch.finfo(DTYPE).eps

# (tile_M, tile_N, cluster_M, cluster_N): upstream-healthy CLC cluster shapes
# with a differing fallback. (1,2) exercises the N-remainder of the preferred
# footprint, (2,1) with tile_M=64 (1-CTA MMA) the M-remainder.
CONFIGS = [
    (128, 256, 1, 2),  # 1-CTA MMA, fallback (1,1), rem_n path
    (64, 256, 2, 1),  # 1-CTA MMA, fallback (1,1), rem_m path
]
# Forced-path only (launches at the size-2 fallback, never a size-4/8 cluster):
# 2-CTA MMA whose fallback keeps the pair — per-shape A multicast atoms, the
# pair's SFB/B 2SM atoms, and the pair-intact sched pipeline. The size-8 shapes
# are in the SM100 autotune sweep (gemm_config._get_sm100_configs, CLC only).
FORCED_CONFIGS = CONFIGS + [
    (128, 256, 2, 2),  # 2-CTA MMA, fallback (2,1), rem_n path
    (256, 128, 4, 1),  # 2-CTA MMA, fallback (2,1), rem_m path (pair offset 2)
    (256, 256, 4, 2),  # 2-CTA MMA, fallback (2,1), rem_m + rem_n (size 8)
    (256, 256, 2, 4),  # 2-CTA MMA, fallback (2,1), rem_n path (size 8)
]


def _run_gemm(A, B, D, tile_M, tile_N, cluster_M, cluster_N, **kwargs):
    quack_gemm(
        A,
        B,
        D,
        C=kwargs.pop("C", None),
        tile_count_semaphore=None,
        tile_M=tile_M,
        tile_N=tile_N,
        cluster_M=cluster_M,
        cluster_N=cluster_N,
        persistent=True,
        is_dynamic_persistent=True,  # CLC scheduling: fallback support is on
        **kwargs,
    )


@pytest.fixture
def force_fallback(monkeypatch):
    """Give forced compiles their own key (including in async workers)."""
    monkeypatch.setattr(gemm_module, "_gemm_plan_cache", {})
    build = gemm_module.build_gemm_epi_plan

    def build_forced(*args, post_init_attrs=(), **kwargs):
        return build(
            *args, post_init_attrs=(*post_init_attrs, ("_force_fallback_branch", True)), **kwargs
        )

    monkeypatch.setattr(gemm_module, "build_gemm_epi_plan", build_forced)


def test_fallback_cluster_defaults():
    """Derivation rules: (2,1) with 2-CTA MMA (pair stays intact), (1,1)
    otherwise; disabled when the preferred cluster already is the fallback
    shape or when CLC persistence is off."""

    def mk(mma_tiler, cluster, **kw):
        return GemmSm100(Float32, BFloat16, mma_tiler, cluster, **kw)

    assert mk((256, 128), (2, 1, 1)).fallback_cluster_shape_mnk is None  # 2cta, equal
    assert mk((256, 128), (4, 2, 1)).fallback_cluster_shape_mnk == (2, 1, 1)  # 2cta
    assert mk((128, 128), (2, 2, 1)).fallback_cluster_shape_mnk == (2, 1, 1)  # 2cta (tile_m 128)
    assert mk((128, 128), (1, 2, 1)).fallback_cluster_shape_mnk == (1, 1, 1)  # 1cta
    assert mk((128, 128), (1, 1, 1)).fallback_cluster_shape_mnk is None  # equal
    clc_off = mk((256, 128), (4, 2, 1), use_clc_persistence=False)
    assert clc_off.fallback_cluster_shape_mnk is None


@cute.kernel
def _decode_grants(params: VarlenMTileScheduler.Params, out: cute.Tensor):
    sched = VarlenMTileScheduler.create(params)
    for i in cutlass.range_constexpr(2):
        # Two grants to a 2x1 cluster, both starting in the middle of a 4x2
        # footprint. The second is behind the first in the varlen batch scan.
        x, y = ((22, 1), (6, 0))[i]
        tile = sched._decode_clc_grant(Int32(x), Int32(y), Int32(0), Int32(1))
        m, n, _, batch = tile.tile_idx
        if cute.arch.lane_idx() == 0:
            rank = cute.arch.block_idx_in_cluster()
            out[i, rank, 0] = m
            out[i, rank, 1] = n
            out[i, rank, 2] = batch
            out[i, rank, 3] = Int32(tile.is_valid_tile)


@cute.jit
def _launch_decode_grants(cu: cute.Tensor, out: cute.Tensor):
    # NONE builds the same preferred-footprint decode without a CLC response ring.
    params = VarlenMTileScheduler.to_underlying_arguments(
        VarlenMTileSchedulerArguments(
            (None, 2, 3), Int32(23), cu, RasterOrderOption.AlongN, Int32(1), (1, 1), (4, 2, 1)
        )
    )
    _decode_grants(params, out).launch(grid=(2, 1, 1), block=(32, 1, 1), cluster=(2, 1, 1))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10, 11),
    reason="requires a 2-CTA cluster",
)
def test_fallback_grant_decode():
    """Test the production decoder on real CTA ranks, without depending on hardware steals."""
    # Three batches of 8, 11, 4 M tiles -> 2, 3, 1 preferred M clusters.
    cu = torch.tensor([0, 8, 19, 23], dtype=torch.int32, device="cuda")
    out = torch.full((2, 2, 4), -1, dtype=torch.int32, device="cuda")
    _launch_decode_grants(from_dlpack(cu), from_dlpack(out))
    torch.testing.assert_close(
        out,
        out.new_tensor(
            [
                [[2, 1, 2, 1], [3, 1, 2, 1]],  # preferred cluster 5: first in batch 2
                [[6, 0, 0, 1], [7, 0, 0, 1]],  # preferred cluster 1: second in batch 0
            ]
        ),
    )


@requires_sm100
@pytest.mark.parametrize("tile_M,tile_N,cluster_M,cluster_N", CONFIGS)
def test_gemm_mixed_cluster_launch(tile_M, tile_N, cluster_M, cluster_N):
    """Numerics under a real mixed launch with active CLC stealing: the driver
    picks the preferred/fallback mix at runtime, so the result must be correct
    for any mix (all-preferred on an idle GPU included)."""
    torch.manual_seed(0)
    l, m, n, k = 4, 2048, 1536, 512  # grid >> SM count: steals guaranteed
    A = torch.randn(l, m, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    B = torch.randn(l, n, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    D = torch.empty(l, m, n, dtype=DTYPE, device="cuda")
    _run_gemm(A, B, D, tile_M, tile_N, cluster_M, cluster_N)
    ref = torch.bmm(A.float(), B.float().mT).to(DTYPE)
    torch.testing.assert_close(D, ref, atol=ATOL, rtol=RTOL)


@requires_sm100
@pytest.mark.parametrize("has_C", [False, True])
@pytest.mark.parametrize("tile_M,tile_N,cluster_M,cluster_N", FORCED_CONFIGS)
def test_gemm_forced_fallback_branch(force_fallback, tile_M, tile_N, cluster_M, cluster_N, has_C):
    """Deterministically execute the FALLBACK path of the production kernel
    with CLC steals active. This is the regression test for the
    CLC scheduler's preferred-unit remainder decode: reverting it (adding the
    runtime block_in_cluster_idx instead of the CTA remainder modulo the
    preferred shape) makes fallback clusters at non-zero offsets inside a
    preferred footprint compute duplicate tiles and skip others — caught here
    as a numerical mismatch. has_C additionally routes the epi-load warp
    through the runtime-selected sched-pipeline arrive counts.
    """
    torch.manual_seed(1)
    l, m, n, k = 4, 2048, 1536, 512  # >= 384 CTAs: > SM count even as (2,1) pairs
    A = torch.randn(l, m, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    B = torch.randn(l, n, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    C = torch.randn(l, m, n, dtype=DTYPE, device="cuda") if has_C else None
    D = torch.empty(l, m, n, dtype=DTYPE, device="cuda")
    kwargs = dict(C=C, alpha=1.0, beta=0.5) if has_C else {}
    _run_gemm(A, B, D, tile_M, tile_N, cluster_M, cluster_N, **kwargs)
    ref = torch.bmm(A.float(), B.float().mT)
    if has_C:
        ref = ref + 0.5 * C.float()
    torch.testing.assert_close(D, ref.to(DTYPE), atol=ATOL, rtol=RTOL)


@requires_sm100
def test_gemm_forced_fallback_split_k(force_fallback):
    """Forced fallback path with serial split-K: the split index rides the
    work-id z decode, which must stay consistent with the remainder decode.
    8 x 6 tiles x 4 batches x 2 splits = 384 CTAs at the (1,1) fallback, well
    over the SM count, so the stolen-work decode runs too."""
    torch.manual_seed(3)
    l, m, n, k = 4, 1024, 1536, 4096  # K-heavy: split_k's home turf
    A = torch.randn(l, m, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    B = torch.randn(l, n, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    D = torch.empty(l, m, n, dtype=DTYPE, device="cuda")
    _run_gemm(A, B, D, tile_M=128, tile_N=256, cluster_M=1, cluster_N=2, split_k=2)
    ref = torch.bmm(A.float(), B.float().mT).to(DTYPE)
    torch.testing.assert_close(D, ref, atol=ATOL, rtol=RTOL)


@requires_sm100
def test_gemm_forced_fallback_varlen_m(force_fallback):
    """Forced fallback path on the varlen_m scheduler: exercises the
    remainder decode in VarlenMTileScheduler and the forward-window scan reset
    when a stolen work id regresses (fallback grids raster across rows)."""
    torch.manual_seed(2)
    num_groups, n, k = 16, 1024, 512
    lens = [384, 1024, 128, 896, 640, 512, 768, 256] * 2  # ragged, not tile-aligned
    cu_seqlens_m = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32).cuda()
    total_m = sum(lens)
    A = torch.randn(total_m, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    B = torch.randn(num_groups, n, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    D = torch.empty(total_m, n, dtype=DTYPE, device="cuda")
    _run_gemm(A, B, D, tile_M=128, tile_N=256, cluster_M=1, cluster_N=2, cu_seqlens_m=cu_seqlens_m)
    ref_parts = []
    for i in range(num_groups):
        s, e = cu_seqlens_m[i].item(), cu_seqlens_m[i + 1].item()
        ref_parts.append(A[s:e].float() @ B[i].float().T)
    ref = torch.cat(ref_parts).to(DTYPE)
    torch.testing.assert_close(D, ref, atol=ATOL, rtol=RTOL)


@requires_sm100
@pytest.mark.parametrize("cluster_M,cluster_N", [(4, 2), (2, 4)])
def test_gemm_forced_fallback_blockscaled(force_fallback, cluster_M, cluster_N):
    """Forced fallback path with MXFP8 blockscaled operands: the only
    execution of the fallback SFA/SFB atoms (the size-8 rows in
    test_gemm_sm100_blockscaled run static/preferred, and the dense forced
    tests have no SF loads). (4,2)->(2,1) shrinks both multicast extents, so
    SFA and the chunk-granular SFB both take their fallback atom/mask;
    (2,4)->(2,1) keeps cluster M, so B/SFB reuse the preferred copy while
    A/SFA fall back."""
    from quack.blockscaled.utils import (
        create_blockscaled_operand_quantized,
        create_blockscaled_operand_tensor,
        scale_view_for_kernel,
    )

    torch.manual_seed(4)
    l, m, n, k, sf_vec = 4, 2048, 1536, 512, 32  # 384 CTAs: steals active
    a_ref, mA, a_sc = create_blockscaled_operand_quantized(l, m, k, False, sf_vec)
    b_ref, mB, b_sc = create_blockscaled_operand_quantized(l, n, k, False, sf_vec)
    _, mD = create_blockscaled_operand_tensor(l, m, n, False, BFloat16, init="empty")
    _run_gemm(
        mA.permute(2, 0, 1),
        mB.permute(2, 0, 1),
        mD.permute(2, 0, 1),
        tile_M=256,
        tile_N=256,
        cluster_M=cluster_M,
        cluster_N=cluster_N,
        SFA=scale_view_for_kernel(a_sc, m, k // sf_vec, l),
        SFB=scale_view_for_kernel(b_sc, n, k // sf_vec, l),
        bs_format_a="mxfp8_e4m3",
        bs_format_b="mxfp8_e4m3",
    )
    ref = torch.einsum("mkl,nkl->mnl", a_ref, b_ref)
    err = (mD.float() - ref).abs().max().item()
    assert err < 5e-3, f"quack vs dequant max_err={err}"
