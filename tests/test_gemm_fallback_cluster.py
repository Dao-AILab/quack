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

The retirement drain (``cancel_pending_tail``) is compiled in only when
``grid_may_exceed_work`` (``varlen_m``) and runs in preferred-shaped clusters
only, so dense mixed-launch tests and forced-fallback tests do not execute it;
``test_gemm_mixed_cluster_varlen_m`` exercises that path with a padding-heavy
ragged ``cu_seqlens_m``.
"""

import math

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.runtime import from_dlpack

import quack.epilogue.frontend as epi_frontend
from quack.gemm_config import GemmConfig
from quack.epilogue.library import linear
from quack.blockscaled.utils import (
    create_blockscaled_operand_quantized,
    create_blockscaled_operand_tensor,
    scale_view_for_kernel,
)
from quack.cute_dsl_utils import get_compile_target_capacity, get_device_capacity
from quack.gemm_kernel.sm100 import GemmSm100
from quack.tile_scheduler import (
    PersistenceMode,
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
# block, (2,1) with tile_M=64 (1-CTA MMA) the M-remainder.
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
    linear(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=tile_M,
            tile_n=tile_N,
            cluster_m=cluster_M,
            cluster_n=cluster_N,
            pingpong=False,
            is_dynamic_persistent=True,
        ),
        c=kwargs.pop("C", None),
        **kwargs,
    )


@pytest.fixture
def force_fallback(monkeypatch):
    """Give forced compiles their own key (including in async workers)."""
    monkeypatch.setattr(linear, "_plan_cache", {})
    monkeypatch.setattr(linear, "_call_cache", {})
    build = epi_frontend.build_gemm_epi_plan

    def build_forced(*args, post_init_attrs=(), **kwargs):
        return build(
            *args, post_init_attrs=(*post_init_attrs, ("_force_fallback_branch", True)), **kwargs
        )

    monkeypatch.setattr(epi_frontend, "build_gemm_epi_plan", build_forced)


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
    assert mk((256, 128), (4, 2, 1)).launch_cluster_shape_mnk == (8, 1, 1)  # flat
    clc_off = mk((256, 128), (4, 2, 1), use_clc_persistence=False)
    assert clc_off.fallback_cluster_shape_mnk is None
    assert clc_off.launch_cluster_shape_mnk == clc_off.cluster_shape_mnk
    # post_init_attrs setattr's use_clc_persistence after construction; the
    # fallback and CLC throttle must follow the final value (the scheduler
    # mode does), or a static-scheduler kernel launches with a fallback
    # cluster (duplicate tiles, signals to nonexistent peer ranks).
    flipped = mk((128, 256), (1, 2, 1), use_clc_persistence=True)
    flipped.use_clc_persistence = False
    assert flipped.fallback_cluster_shape_mnk is None
    assert flipped.clc_throttle_barrier is None
    flipped.use_clc_persistence = True
    assert flipped.fallback_cluster_shape_mnk == (1, 1, 1)
    assert flipped.clc_throttle_barrier is not None
    # Disabling is_persistent resolves the scheduler to PersistenceMode.NONE
    # before checking use_clc_persistence; fallback and throttle must disable too.
    flipped.is_persistent = False
    assert flipped.fallback_cluster_shape_mnk is None
    assert flipped.clc_throttle_barrier is None
    flipped.is_persistent = True
    assert flipped.fallback_cluster_shape_mnk == (1, 1, 1)
    assert flipped.clc_throttle_barrier is not None
    # Explicit post_init_attrs override of clc_throttle_barrier stays supported.
    flipped.clc_throttle_barrier = None
    assert flipped.clc_throttle_barrier is None


@cute.kernel
def _decode_grants(params: VarlenMTileScheduler.Params, out: cute.Tensor):
    sched = VarlenMTileScheduler.create(params)
    for i in cutlass.range_constexpr(2):
        # Two grants to a 2x1 cluster, both starting inside an 8-CTA (logically 4x2)
        # preferred block. The second is behind the first in the varlen batch scan.
        x = (5 * 8 + 6, 1 * 8 + 2)[i]
        tile = sched._decode_clc_grant(Int32(x), Int32(0), Int32(1))
        m, n, _, batch = tile.tile_idx
        if cute.arch.lane_idx() == 0:
            rank = cute.arch.block_idx_in_cluster()
            out[i, rank, 0] = m
            out[i, rank, 1] = n
            out[i, rank, 2] = batch
            out[i, rank, 3] = Int32(tile.is_valid_tile)


@cute.jit
def _launch_decode_grants(cu: cute.Tensor, out: cute.Tensor):
    # NONE builds the same preferred-block decode without a CLC response ring.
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


@cute.kernel
def _store_grid_x(grid_x: Int32, out: cute.Tensor):
    if cute.arch.lane_idx() == 0:
        out[0] = grid_x


@cute.jit
def _launch_varlen_grid(cu: cute.Tensor, out: cute.Tensor, total_m: Int32, num_batch: Int32):
    # cta tile_m=128, cluster (4,2,1): block_size=512, ncluster_n=1 (ntile_n=2)
    params = VarlenMTileScheduler.to_underlying_arguments(
        VarlenMTileSchedulerArguments(
            (None, 2, num_batch),
            total_m,
            cu,
            RasterOrderOption.AlongN,
            Int32(1),
            (128, 256),
            (4, 2, 1),
            persistence_mode=PersistenceMode.CLC,
        )
    )
    grid = VarlenMTileScheduler.get_grid_shape(params, Int32(148))
    _store_grid_x(Int32(grid[0]), out).launch(grid=(1, 1, 1), block=(32, 1, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("total_m,num_batch", [(2**22, 2**22), (1536, 3), (0, 10000)])
def test_varlen_m_grid_no_int32_overflow(total_m, num_batch):
    """get_grid_shape's bound numerator total_m + L*(block-1) is 2^31 at
    block_size=512 with 2^22 one-row sequences: it must not wrap Int32
    negative when the true cluster count fits (cluster_M=4 candidates)."""
    cu = torch.zeros(2, dtype=torch.int32, device="cuda")
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _launch_varlen_grid(from_dlpack(cu), from_dlpack(out), Int32(total_m), Int32(num_batch))
    block = 512
    expect = 8 * ((total_m + num_batch * (block - 1)) // block)  # CTAs per 4x2 cluster
    assert out.item() == expect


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
    CLC scheduler's decode (decode_flat_x): taking a CTA's rank in its own
    cluster as its tile offset, instead of its position in the preferred
    block, makes fallback clusters that start inside a block compute
    duplicate tiles and skip others — caught here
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
    when a stolen work id regresses."""
    torch.manual_seed(2)
    num_groups, n, k = 16, 1024, 512
    lens = [350, 1000, 100, 850, 610, 490, 730, 220] * 2  # ragged, not tile-aligned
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
@pytest.mark.parametrize("tile_M,tile_N,cluster_M,cluster_N", CONFIGS)
def test_gemm_mixed_cluster_varlen_m(tile_M, tile_N, cluster_M, cluster_N):
    """Real mixed-launch varlen_m with heavy grid padding so preferred clusters
    retire on decoded phantoms and execute ``cancel_pending_tail``."""
    torch.manual_seed(4)
    num_groups, n, k = 64, 1024, 512
    lens = [32, 96, 160, 224, 64, 192, 128, 48] * 8  # ragged, heavy grid padding
    cu_seqlens_m = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32).cuda()
    total_m = sum(lens)
    A = torch.randn(total_m, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    B = torch.randn(num_groups, n, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    D = torch.full((total_m, n), float("nan"), dtype=DTYPE, device="cuda")
    _run_gemm(A, B, D, tile_M, tile_N, cluster_M, cluster_N, cu_seqlens_m=cu_seqlens_m)
    ref_parts = []
    for i in range(num_groups):
        s, e = cu_seqlens_m[i].item(), cu_seqlens_m[i + 1].item()
        ref_parts.append(A[s:e].float() @ B[i].float().T)
    ref = torch.cat(ref_parts).to(DTYPE)
    torch.testing.assert_close(D, ref, atol=ATOL, rtol=RTOL)


BLOCKSCALED_FORCED_CONFIGS = [
    (128, 128, 2, 1, 1024, 1024),  # 1-CTA, fallback (1,1), B/SFB mcast changes
    (256, 192, 2, 2, 2048, 1536),  # 2-CTA, fallback (2,1), A/SFA mcast changes + 192-N SFB window
    (256, 256, 4, 1, 2048, 1536),  # 2-CTA, fallback (2,1), B/SFB mcast changes (4 -> 2)
    (256, 256, 4, 2, 2048, 1536),  # 2-CTA, fallback (2,1), both A/SFA and B/SFB mcast change
    (256, 256, 2, 4, 2048, 1536),  # 2-CTA, fallback (2,1), A/SFA fall back while B/SFB reuse pref
]


@requires_sm100
@pytest.mark.parametrize("tile_M,tile_N,cluster_M,cluster_N,m,n", BLOCKSCALED_FORCED_CONFIGS)
def test_gemm_forced_fallback_blockscaled(
    force_fallback, tile_M, tile_N, cluster_M, cluster_N, m, n
):
    """Forced fallback path with MXFP8 blockscaled operands: deterministically
    exercises fallback SFA/SFB multicast TMA descriptors with CLC steals active."""
    torch.manual_seed(4)
    l, k, sf_vec = 4, 512, 32  # >= 384 CTAs: steals active
    a_ref, mA, a_sc = create_blockscaled_operand_quantized(l, m, k, False, sf_vec)
    b_ref, mB, b_sc = create_blockscaled_operand_quantized(l, n, k, False, sf_vec)
    _, mD = create_blockscaled_operand_tensor(l, m, n, False, BFloat16, init="empty")
    _run_gemm(
        mA.permute(2, 0, 1),
        mB.permute(2, 0, 1),
        mD.permute(2, 0, 1),
        tile_M=tile_M,
        tile_N=tile_N,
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


@requires_sm100
@pytest.mark.parametrize("dynamic,flip", [(True, False), (False, True)])
def test_post_init_use_clc_persistence_flip(dynamic, flip):
    """EpiMod._gemm with post_init_attrs flipping use_clc_persistence: the
    fallback launch, load atoms, sched stages and CLC throttle must all
    follow the flipped value (regression: fallback/throttle were frozen in
    GemmSm100.__init__, so dynamic=True + flip to False launched a static
    scheduler with a fallback cluster)."""
    from quack.epilogue.frontend import gemm_epilogue

    @gemm_epilogue()
    def ident(acc):
        return {"D": acc}

    torch.manual_seed(5)
    m, n, k = 1024, 1536, 512
    A = torch.randn(m, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    B = torch.randn(k, n, dtype=DTYPE, device="cuda") / math.sqrt(k)
    D = torch.empty(m, n, dtype=DTYPE, device="cuda")
    ident._gemm(
        A,
        B,
        D,
        config=GemmConfig(
            tile_m=128,
            tile_n=256,
            cluster_m=1,
            cluster_n=2,
            pingpong=False,
            is_dynamic_persistent=dynamic,
        ),
        post_init_attrs=(("use_clc_persistence", flip),),
        epi_args={},
    )
    ref = (A.float() @ B.float()).to(DTYPE)
    torch.testing.assert_close(D, ref, atol=ATOL, rtol=RTOL)


@requires_sm100
def test_gemm_dense_k0_clears_accumulator():
    """Dense K=0 through the low-level gemm: the MMA loop runs no iterations,
    so the epilogue must zero the accumulator instead of copying stale TMEM
    (dirty it with a real GEMM first; sliced operands keep valid strides)."""
    torch.manual_seed(6)
    l, m, n, k = 2, 1024, 768, 512
    A = torch.randn(l, m, k, dtype=DTYPE, device="cuda")
    B = torch.randn(l, n, k, dtype=DTYPE, device="cuda")
    D = torch.empty(l, m, n, dtype=DTYPE, device="cuda")
    _run_gemm(A, B, D, tile_M=128, tile_N=256, cluster_M=1, cluster_N=2)
    A0 = torch.randn(l, m, 8, dtype=DTYPE, device="cuda")[:, :, :0]
    B0 = torch.randn(l, n, 8, dtype=DTYPE, device="cuda")[:, :, :0]
    D0 = torch.full((l, m, n), 7.0, dtype=DTYPE, device="cuda")
    _run_gemm(A0, B0, D0, tile_M=128, tile_N=256, cluster_M=1, cluster_N=2)
    assert torch.equal(D0, torch.zeros_like(D0))


@cute.kernel
def _pdl_producer(dst: cute.Tensor, value, delay_iters: Int32):
    # Launch dependents early, sleep, THEN write the input they need.
    cute.arch.griddepcontrol_launch_dependents()
    for _ in cutlass.range(delay_iters):
        cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[Int32(10000)])
    if cute.arch.thread_idx()[0] == 0 and cute.arch.block_idx()[0] == 0:
        dst[0] = value
        cute.arch.fence_acq_rel_gpu()


@cute.jit
def _launch_pdl_producer(dst: cute.Tensor, value, delay_iters: Int32, stream):
    _pdl_producer(dst, value, delay_iters).launch(
        grid=(8, 1, 1), block=(128, 1, 1), cluster=(1, 1, 1), stream=stream, use_pdl=True
    )


@requires_sm100
def test_dense_pdl_predecessor_writes_alpha():
    """Dense epilogue warps read alpha before waiting for the first accumulator."""
    import cuda.bindings.driver as cuda

    with torch.cuda.stream(torch.cuda.Stream()):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        A = torch.ones((128, 1024), device="cuda", dtype=DTYPE).to(torch.float8_e4m3fn)
        B = torch.ones((4096, 1024), device="cuda", dtype=DTYPE).to(torch.float8_e4m3fn)
        D = torch.empty((128, 4096), device="cuda", dtype=DTYPE)
        ref = (2 * (A.float() @ B.float().T)).to(DTYPE)
        alpha = torch.ones(1, device="cuda", dtype=torch.float32)
        args = (from_dlpack(alpha), Float32(2), Int32(500), stream)
        produce = cute.compile(_launch_pdl_producer, *args)
        for _ in range(3):  # First call warms GEMM; subsequent launches can overlap.
            alpha.fill_(1)
            produce(*args)
            linear(
                A,
                B.mT,
                out={"D": D},
                config=GemmConfig(
                    tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
                ),
                alpha=alpha,
            )
            torch.testing.assert_close(D, ref, atol=0, rtol=0)


@requires_sm100
def test_varlen_m_pdl_predecessor_writes_cu_seqlens():
    """PDL predecessor triggers dependents, then rewrites cu_seqlens_m: every
    warp's initial varlen scan must wait (griddepcontrol) or MMA/epilogue
    warps cache the stale partition and desync from the load warp (hang).
    Trial 0 warms the compile; warm trials overlap for real."""
    import cuda.bindings.driver as cuda

    torch.manual_seed(7)
    m, n, k = 384, 1024, 512
    A = torch.randn(m, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    B = torch.randn(2, n, k, dtype=DTYPE, device="cuda") / math.sqrt(k)
    ref = torch.cat([A[:200].float() @ B[0].float().mT, A[200:].float() @ B[1].float().mT]).to(
        DTYPE
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for _ in range(3):
        cu = torch.tensor([0, 384, 384], dtype=torch.int32, device="cuda")  # stale
        D = torch.full((m, n), float("nan"), dtype=DTYPE, device="cuda")
        _launch_pdl_producer(from_dlpack(cu[1:]), Int32(200), Int32(500), stream)
        linear(
            A,
            B.mT,
            out={"D": D},
            config=GemmConfig(
                tile_m=128, tile_n=256, cluster_m=1, pingpong=False, is_dynamic_persistent=True
            ),
            cu_seqlens_m=cu,
        )
        torch.testing.assert_close(D, ref, atol=ATOL, rtol=RTOL)
