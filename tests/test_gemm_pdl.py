"""PDL (programmatic dependent launch) ordering tests across SM90, SM100, and SM120.

Each test launches a 1-CTA predecessor kernel that triggers dependent grids immediately via
``griddepcontrol.launch_dependents``, spins, and only then writes metadata (``cu_seqlens_m``,
``cu_seqlens_k``, ``A_idx``) or reads the dependent GEMM's output buffer ``D``. Every warp role
in the dependent GEMM that reads/writes gmem before synchronizing on an already-gated pipeline
must execute ``griddepcontrol.wait`` first.
"""

import math
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import T, dsl_user_op

from quack.epilogue.library import linear
from quack.gemm_config import GemmConfig
from quack.compile_utils import make_fake_tensor as fake_tensor

requires_sm90_plus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="PDL requires SM90+",
)

SPIN_CYCLES = 4_000_000
ITERS = 5


@dsl_user_op
def _clock64(*, loc=None, ip=None) -> Int64:
    return Int64(nvvm.read_ptx_sreg_clock64(T.i64(), loc=loc, ip=ip))


class _LateI32Producer:
    @cute.jit
    def __call__(self, mDst: cute.Tensor, mSrc: cute.Tensor, spin: Int64, stream: cuda.CUstream):
        self.kernel(mDst, mSrc, spin).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, mDst: cute.Tensor, mSrc: cute.Tensor, spin: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            start = _clock64()
            while _clock64() - start < spin:
                pass
            for i in cutlass.range(cute.size(mDst), unroll=1):
                mDst[i] = mSrc[i]
            cute.arch.fence_acq_rel_gpu()


class _LateTwoI32Producer:
    @cute.jit
    def __call__(
        self,
        mDst1: cute.Tensor,
        mSrc1: cute.Tensor,
        mDst2: cute.Tensor,
        mSrc2: cute.Tensor,
        spin: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(mDst1, mSrc1, mDst2, mSrc2, spin).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        mDst1: cute.Tensor,
        mSrc1: cute.Tensor,
        mDst2: cute.Tensor,
        mSrc2: cute.Tensor,
        spin: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            start = _clock64()
            while _clock64() - start < spin:
                pass
            for i in cutlass.range(cute.size(mDst1), unroll=1):
                mDst1[i] = mSrc1[i]
            for i in cutlass.range(cute.size(mDst2), unroll=1):
                mDst2[i] = mSrc2[i]
            cute.arch.fence_acq_rel_gpu()


class _LateF32Reader:
    @cute.jit
    def __call__(
        self, mWatch: cute.Tensor, mObserved: cute.Tensor, spin: Int64, stream: cuda.CUstream
    ):
        self.kernel(mWatch, mObserved, spin).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, mWatch: cute.Tensor, mObserved: cute.Tensor, spin: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            start = _clock64()
            while _clock64() - start < spin:
                pass
            mObserved[0] = mWatch[0]
            cute.arch.fence_acq_rel_gpu()


class _LateI64Producer:
    @cute.jit
    def __call__(self, mDst: cute.Tensor, mSrc: cute.Tensor, spin: Int64, stream: cuda.CUstream):
        self.kernel(mDst, mSrc, spin).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, mDst: cute.Tensor, mSrc: cute.Tensor, spin: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            start = _clock64()
            while _clock64() - start < spin:
                pass
            for i in cutlass.range(cute.size(mDst), unroll=1):
                mDst[i] = mSrc[i]
            cute.arch.fence_acq_rel_gpu()


@cache
def _producers():
    p1 = cute.compile(
        _LateI32Producer(),
        fake_tensor(Int32, (cutlass.sym_int32(),), 1),
        fake_tensor(Int32, (cutlass.sym_int32(),), 1),
        Int64(0),
        cute.runtime.make_fake_stream(),
    )
    p2 = cute.compile(
        _LateTwoI32Producer(),
        fake_tensor(Int32, (cutlass.sym_int32(),), 1),
        fake_tensor(Int32, (cutlass.sym_int32(),), 1),
        fake_tensor(Int32, (cutlass.sym_int32(),), 1),
        fake_tensor(Int32, (cutlass.sym_int32(),), 1),
        Int64(0),
        cute.runtime.make_fake_stream(),
    )
    p_read = cute.compile(
        _LateF32Reader(),
        fake_tensor(Float32, (cutlass.sym_int32(),), 1),
        fake_tensor(Float32, (cutlass.sym_int32(),), 1),
        Int64(0),
        cute.runtime.make_fake_stream(),
    )
    p_i64 = cute.compile(
        _LateI64Producer(),
        fake_tensor(Int64, (cutlass.sym_int32(),), 1),
        fake_tensor(Int64, (cutlass.sym_int32(),), 1),
        Int64(0),
        cute.runtime.make_fake_stream(),
    )
    return p1, p2, p_read, p_i64


@requires_sm90_plus
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("pingpong", [False, True])
def test_pdl_varlen_m(dynamic, pingpong):
    major = torch.cuda.get_device_capability()[0]
    if dynamic and major < 10:
        pytest.skip("CLC dynamic persistence requires SM100+")
    if pingpong and major in (10, 11):
        pytest.skip("pingpong is SM90/SM120 only")

    p1, _, _, _ = _producers()
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(0)
    old_cu = [0, 100, 512]
    new_cu = [0, 200, 512]
    total_m, n, k, L = 512, 256, 256, 2
    A = torch.randn(total_m, k, device=dev, dtype=dt) / math.sqrt(k)
    B = torch.randn(L, n, k, device=dev, dtype=dt) / math.sqrt(k)
    cu = torch.tensor(old_cu, device=dev, dtype=torch.int32)
    cu_old = cu.clone()
    cu_new = torch.tensor(new_cu, device=dev, dtype=torch.int32)
    D = torch.empty(total_m, n, device=dev, dtype=dt)

    ref = torch.empty(total_m, n, device=dev, dtype=torch.float32)
    for g in range(L):
        s, e = new_cu[g], new_cu[g + 1]
        ref[s:e] = A[s:e].float() @ B[g].float().T

    cfg = GemmConfig(
        tile_m=128, tile_n=128, cluster_m=1, pingpong=pingpong, is_dynamic_persistent=dynamic
    )
    inputs = dict(out={"D": D}, cu_seqlens_m=cu)
    plan = linear.plan(A, B.mT, config=cfg, **inputs)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cu.copy_(cu_new)
    plan.run(A, B.mT, **inputs)
    torch.cuda.synchronize()
    p1(cu, cu_new, Int64(0), stream)
    torch.cuda.synchronize()
    tol = 0.05 * max(ref.abs().max().item(), 1.0)
    assert (D.float() - ref).abs().max().item() < tol

    for _ in range(ITERS):
        cu.copy_(cu_old)
        D.fill_(float("nan"))
        torch.cuda.synchronize()
        p1(cu, cu_new, Int64(SPIN_CYCLES), stream)
        plan.run(A, B.mT, **inputs)
        torch.cuda.synchronize()
        assert (D.float() - ref).nan_to_num(nan=float("inf")).abs().max().item() < tol


@requires_sm90_plus
@pytest.mark.parametrize("use_tma_gather", [False, True])
def test_pdl_varlen_m_gather_a(use_tma_gather):
    major = torch.cuda.get_device_capability()[0]
    if use_tma_gather and major not in (10, 11):
        pytest.skip("TMA gather is SM100/SM110 only")

    _, p2, _, _ = _producers()
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(1)
    old_cu = [0, 100, 512]
    new_cu = [0, 200, 512]
    total_m, n, k, L = 512, 256, 256, 2
    A_src = torch.randn(total_m * 2, k, device=dev, dtype=dt) / math.sqrt(k)
    B = torch.randn(L, n, k, device=dev, dtype=dt) / math.sqrt(k)
    idx_old = torch.arange(0, total_m, device=dev, dtype=torch.int32)
    idx_new = torch.arange(total_m, total_m * 2, device=dev, dtype=torch.int32)
    idx = idx_old.clone()
    cu = torch.tensor(old_cu, device=dev, dtype=torch.int32)
    cu_old = cu.clone()
    cu_new = torch.tensor(new_cu, device=dev, dtype=torch.int32)
    D = torch.empty(total_m, n, device=dev, dtype=dt)

    A_ref = A_src[idx_new]
    ref = torch.empty(total_m, n, device=dev, dtype=torch.float32)
    for g in range(L):
        s, e = new_cu[g], new_cu[g + 1]
        ref[s:e] = A_ref[s:e].float() @ B[g].float().T

    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        pingpong=False,
        is_dynamic_persistent=False,
        use_tma_gather=use_tma_gather,
    )
    inputs = dict(out={"D": D}, cu_seqlens_m=cu, A_idx=idx)
    plan = linear.plan(A_src, B.mT, config=cfg, **inputs)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cu.copy_(cu_new)
    idx.copy_(idx_new)
    plan.run(A_src, B.mT, **inputs)
    torch.cuda.synchronize()
    p2(cu, cu_new, idx, idx_new, Int64(0), stream)
    torch.cuda.synchronize()
    tol = 0.05 * max(ref.abs().max().item(), 1.0)
    assert (D.float() - ref).abs().max().item() < tol

    for _ in range(ITERS):
        cu.copy_(cu_old)
        idx.copy_(idx_old)
        D.fill_(float("nan"))
        torch.cuda.synchronize()
        p2(cu, cu_new, idx, idx_new, Int64(SPIN_CYCLES), stream)
        plan.run(A_src, B.mT, **inputs)
        torch.cuda.synchronize()
        assert (D.float() - ref).nan_to_num(nan=float("inf")).abs().max().item() < tol


@requires_sm90_plus
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("pingpong", [False, True])
def test_pdl_varlen_k(dynamic, pingpong):
    major = torch.cuda.get_device_capability()[0]
    if dynamic and major < 10:
        pytest.skip("CLC dynamic persistence requires SM100+")
    if pingpong and major in (10, 11):
        pytest.skip("pingpong is SM90/SM120 only")

    p1, _, _, _ = _producers()
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(2)
    old_cu = [0, 0, 512]
    new_cu = [0, 256, 512]
    m, n, total_k, L = 256, 256, 512, 2
    A = (torch.randn(total_k, m, device=dev, dtype=dt) / math.sqrt(256)).T
    B = (torch.randn(total_k, n, device=dev, dtype=dt) / math.sqrt(256)).T
    cu = torch.tensor(old_cu, device=dev, dtype=torch.int32)
    cu_old = cu.clone()
    cu_new = torch.tensor(new_cu, device=dev, dtype=torch.int32)
    D = torch.empty(L, m, n, device=dev, dtype=dt)

    ref = torch.empty(L, m, n, device=dev, dtype=torch.float32)
    for g in range(L):
        s, e = new_cu[g], new_cu[g + 1]
        ref[g] = A[:, s:e].float() @ B[:, s:e].float().T

    cfg = GemmConfig(
        tile_m=128, tile_n=128, cluster_m=1, pingpong=pingpong, is_dynamic_persistent=dynamic
    )
    inputs = dict(out={"D": D}, cu_seqlens_k=cu)
    plan = linear.plan(A, B.mT, config=cfg, **inputs)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cu.copy_(cu_new)
    plan.run(A, B.mT, **inputs)
    torch.cuda.synchronize()
    p1(cu, cu_new, Int64(0), stream)
    torch.cuda.synchronize()
    tol = 0.05 * max(ref.abs().max().item(), 1.0)
    assert (D.float() - ref).abs().max().item() < tol

    for _ in range(ITERS):
        cu.copy_(cu_old)
        D.fill_(float("nan"))
        torch.cuda.synchronize()
        p1(cu, cu_new, Int64(SPIN_CYCLES), stream)
        plan.run(A, B.mT, **inputs)
        torch.cuda.synchronize()
        assert (D.float() - ref).nan_to_num(nan=float("inf")).abs().max().item() < tol


@requires_sm90_plus
@pytest.mark.parametrize("persistent", [True, False])
def test_pdl_dense_k_zero_war(persistent):
    """Dense K=0 GEMM skips ab_pipeline.consumer_wait; math/epilogue warps must still
    wait on PDL before overwriting D (and zero the accumulator on SM90/SM100/SM120)."""
    major = torch.cuda.get_device_capability()[0]
    if not persistent and major in (10, 11):
        pytest.skip("GemmSm100 is always persistent")
    _, _, p_read, _ = _producers()
    dev = "cuda"
    A = torch.randn(1, 128, 8, device=dev, dtype=torch.bfloat16)[:, :, :0]
    B = torch.randn(1, 128, 8, device=dev, dtype=torch.bfloat16)[:, :, :0]
    D = torch.full((1, 128, 128), 7.0, device=dev, dtype=torch.float32)
    obs = torch.zeros(1, device=dev, dtype=torch.float32)

    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        pingpong=False,
        is_dynamic_persistent=False,
        persistent=persistent,
    )
    inputs = dict(
        out={"D": D},
    )
    plan = linear.plan(A, B.mT, config=cfg, **inputs)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    plan.run(A, B.mT, **inputs)
    torch.cuda.synchronize()
    p_read(D.view(-1), obs, Int64(0), stream)
    torch.cuda.synchronize()

    for _ in range(ITERS):
        D.fill_(7.0)
        obs.fill_(-1.0)
        torch.cuda.synchronize()
        p_read(D.view(-1), obs, Int64(SPIN_CYCLES), stream)
        plan.run(A, B.mT, **inputs)
        torch.cuda.synchronize()
        assert obs.item() == 7.0, f"K=0 GEMM overwrote D before predecessor read it: {obs.item()}"
        assert torch.equal(D, torch.zeros_like(D))


@requires_sm90_plus
def test_pdl_dropout_aux_raw():
    """Dropout transform (aux_raw=True) reads [seed, offset] directly from gmem inside
    make_copy_block before ab_pipeline.consumer_wait; math/MMA warps must wait on PDL first."""
    major = torch.cuda.get_device_capability()[0]
    if major not in (9, 12):
        pytest.skip("dropout A-transform is SM90/SM120 only")

    from quack.epilogue.library import identity_epi
    from quack.operand_transform import dropout_a

    _, _, _, p_i64 = _producers()
    dev = "cuda"
    torch.manual_seed(11)
    m, k = 256, 512
    A = torch.randn(m, k, device=dev, dtype=torch.bfloat16) / math.sqrt(k)
    Ikn = torch.eye(k, device=dev, dtype=torch.bfloat16)
    seed_old = torch.tensor([1234, 0], device=dev, dtype=torch.int64)
    seed_new = torch.tensor([5678, 1], device=dev, dtype=torch.int64)
    seed = seed_new.clone()
    drop = dropout_a(0.5)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        tile_k=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=False,
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    # Warmup & reference with NEW seed
    ref = identity_epi(A, Ikn, transform_a=drop, transform_operands={"seed": seed}, config=cfg)[
        "D"
    ].clone()
    torch.cuda.synchronize()
    p_i64(seed, seed_new, Int64(0), stream)
    torch.cuda.synchronize()

    for _ in range(ITERS):
        seed.copy_(seed_old)
        torch.cuda.synchronize()
        p_i64(seed, seed_new, Int64(SPIN_CYCLES), stream)
        out = identity_epi(A, Ikn, transform_a=drop, transform_operands={"seed": seed}, config=cfg)[
            "D"
        ]
        torch.cuda.synchronize()
        assert torch.equal(out, ref), "dropout read stale [seed, offset] before PDL predecessor"


@requires_sm90_plus
@pytest.mark.parametrize("dynamic", [False, True])
def test_pdl_batch_idx_permute(dynamic):
    """Dense batched GEMM with batch_idx_permute reads the permutation table from gmem
    during initial_work_tile_info(); MMA/math/epilogue warps must wait on PDL first or
    they write AB-load's new batch operands into the old destination batch."""
    major = torch.cuda.get_device_capability()[0]
    if dynamic and major < 10:
        pytest.skip("CLC dynamic persistence requires SM100+")

    p1, _, _, _ = _producers()
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(3)
    L, m, n, k = 2, 128, 128, 256
    A = torch.randn(L, m, k, device=dev, dtype=dt) / math.sqrt(k)
    B = torch.randn(L, n, k, device=dev, dtype=dt) / math.sqrt(k)
    # Distinct per-batch products (+K vs -K) so swapping batch destinations is unmistakable.
    A[0] += 1.0
    A[1] -= 1.0
    B[0] += 1.0
    B[1] += 1.0
    D = torch.empty(L, m, n, device=dev, dtype=dt)
    perm_old = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    perm_new = torch.tensor([1, 0], device=dev, dtype=torch.int32)
    perm = perm_new.clone()

    ref = torch.stack([A[g].float() @ B[g].float().T for g in range(L)])
    cfg = GemmConfig(
        tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=dynamic
    )
    inputs = dict(out={"D": D}, batch_idx_permute=perm)
    plan = linear.plan(A, B.mT, config=cfg, **inputs)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    plan.run(A, B.mT, **inputs)
    torch.cuda.synchronize()
    p1(perm, perm_new, Int64(0), stream)
    torch.cuda.synchronize()
    tol = 0.05 * max(ref.abs().max().item(), 1.0)
    assert (D.float() - ref).abs().max().item() < tol

    for _ in range(ITERS):
        perm.copy_(perm_old)
        D.fill_(float("nan"))
        torch.cuda.synchronize()
        p1(perm, perm_new, Int64(SPIN_CYCLES), stream)
        plan.run(A, B.mT, **inputs)
        torch.cuda.synchronize()
        assert (D.float() - ref).nan_to_num(nan=float("inf")).abs().max().item() < tol


def test_tile_scheduler_work_decode_reads_gmem_contract():
    """Every TileScheduler subclass must explicitly declare work_decode_reads_gmem
    in its own __dict__ so new gmem-reading schedulers cannot silently inherit False."""
    from types import SimpleNamespace

    from quack.tile_scheduler import TileScheduler, TriangularTileScheduler, VarlenMTileScheduler

    def _all_subclasses(cls):
        out = [cls]
        for sub in cls.__subclasses__():
            out.extend(_all_subclasses(sub))
        return out

    for cls in _all_subclasses(TileScheduler):
        assert "work_decode_reads_gmem" in cls.__dict__, (
            f"{cls.__name__} must explicitly define work_decode_reads_gmem(cls, params)"
        )

    assert not TileScheduler.work_decode_reads_gmem(SimpleNamespace(batch_idx_permute=None))
    assert TileScheduler.work_decode_reads_gmem(SimpleNamespace(batch_idx_permute=object()))
    assert not TriangularTileScheduler.work_decode_reads_gmem(SimpleNamespace())
    assert VarlenMTileScheduler.work_decode_reads_gmem(SimpleNamespace())

    with pytest.raises(TypeError, match="work_decode_reads_gmem"):

        class _BadScheduler(TileScheduler):
            pass


@requires_sm90_plus
def test_pdl_sm100_2cta_cluster_varlen_m():
    """2-CTA cluster (2, 1) on SM100 exercises the non-leader CTA epilogue path under PDL."""
    if torch.cuda.get_device_capability()[0] not in (10, 11):
        pytest.skip("2-CTA MMA cluster requires SM100/SM110")

    p1, _, _, _ = _producers()
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(4)
    old_cu = [0, 100, 1024]
    new_cu = [0, 400, 1024]
    total_m, n, k, L = 1024, 512, 256, 2
    A = torch.randn(total_m, k, device=dev, dtype=dt) / math.sqrt(k)
    B = torch.randn(L, n, k, device=dev, dtype=dt) / math.sqrt(k)
    cu = torch.tensor(old_cu, device=dev, dtype=torch.int32)
    cu_old = cu.clone()
    cu_new = torch.tensor(new_cu, device=dev, dtype=torch.int32)
    D = torch.empty(total_m, n, device=dev, dtype=dt)

    ref = torch.empty(total_m, n, device=dev, dtype=torch.float32)
    for g in range(L):
        s, e = new_cu[g], new_cu[g + 1]
        ref[s:e] = A[s:e].float() @ B[g].float().T

    cfg = GemmConfig(
        tile_m=256, tile_n=256, cluster_m=2, pingpong=False, is_dynamic_persistent=True
    )
    inputs = dict(out={"D": D}, cu_seqlens_m=cu)
    plan = linear.plan(A, B.mT, config=cfg, **inputs)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cu.copy_(cu_new)
    plan.run(A, B.mT, **inputs)
    torch.cuda.synchronize()
    p1(cu, cu_new, Int64(0), stream)
    torch.cuda.synchronize()
    tol = 0.05 * max(ref.abs().max().item(), 1.0)
    assert (D.float() - ref).abs().max().item() < tol

    for _ in range(ITERS):
        cu.copy_(cu_old)
        D.fill_(float("nan"))
        torch.cuda.synchronize()
        p1(cu, cu_new, Int64(SPIN_CYCLES), stream)
        plan.run(A, B.mT, **inputs)
        torch.cuda.synchronize()
        assert (D.float() - ref).nan_to_num(nan=float("inf")).abs().max().item() < tol


@requires_sm90_plus
def test_pdl_sm90_dynamic_semaphore_varlen_m():
    """SM90 dynamic persistent scheduler (tile_count_semaphore) with varlen_m under PDL."""
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("SM90 dynamic semaphore scheduler test")

    p1, _, _, _ = _producers()
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(5)
    old_cu = [0, 100, 512]
    new_cu = [0, 200, 512]
    total_m, n, k, L = 512, 256, 256, 2
    A = torch.randn(total_m, k, device=dev, dtype=dt) / math.sqrt(k)
    B = torch.randn(L, n, k, device=dev, dtype=dt) / math.sqrt(k)
    cu = torch.tensor(old_cu, device=dev, dtype=torch.int32)
    cu_old = cu.clone()
    cu_new = torch.tensor(new_cu, device=dev, dtype=torch.int32)
    D = torch.empty(total_m, n, device=dev, dtype=dt)
    sem = torch.zeros(1, device=dev, dtype=torch.int32)

    ref = torch.empty(total_m, n, device=dev, dtype=torch.float32)
    for g in range(L):
        s, e = new_cu[g], new_cu[g + 1]
        ref[s:e] = A[s:e].float() @ B[g].float().T

    cfg = GemmConfig(
        tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=True
    )
    inputs = dict(out={"D": D}, cu_seqlens_m=cu)
    plan = linear.plan(A, B.mT, config=cfg, **inputs)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cu.copy_(cu_new)
    sem.zero_()
    plan.run(A, B.mT, tile_count_semaphore=sem, **inputs)
    torch.cuda.synchronize()
    p1(cu, cu_new, Int64(0), stream)
    torch.cuda.synchronize()
    tol = 0.05 * max(ref.abs().max().item(), 1.0)
    assert (D.float() - ref).abs().max().item() < tol

    for _ in range(ITERS):
        cu.copy_(cu_old)
        sem.zero_()
        D.fill_(float("nan"))
        torch.cuda.synchronize()
        p1(cu, cu_new, Int64(SPIN_CYCLES), stream)
        plan.run(A, B.mT, tile_count_semaphore=sem, **inputs)
        torch.cuda.synchronize()
        assert (D.float() - ref).nan_to_num(nan=float("inf")).abs().max().item() < tol


@requires_sm90_plus
@pytest.mark.parametrize("pingpong", [False, True])
def test_pdl_device_scalar_alpha(pingpong):
    """Device-pointer epilogue scalars (e.g. alpha) are resolved in epi_resolve_params()
    before the persistent tile loop and before ab_pipeline/acc_pipeline wait; math/epilogue
    warps must wait on PDL first across SM90, SM100, and SM120."""
    major = torch.cuda.get_device_capability()[0]
    if pingpong and major in (10, 11):
        pytest.skip("pingpong is SM90/SM120 only")

    p1, _, _, _ = _producers()
    dev, dt = "cuda", torch.bfloat16
    torch.manual_seed(6)
    m, n, k = 256, 256, 512
    A = torch.randn(1, m, k, device=dev, dtype=dt) / math.sqrt(k)
    B = torch.randn(1, n, k, device=dev, dtype=dt) / math.sqrt(k)
    D = torch.empty(1, m, n, device=dev, dtype=dt)
    alpha_old = torch.tensor([1.0], device=dev, dtype=torch.float32)
    alpha_new = torch.tensor([3.0], device=dev, dtype=torch.float32)
    alpha = alpha_new.clone()

    ref = 3.0 * (A[0].float() @ B[0].float().T).unsqueeze(0)
    cfg = GemmConfig(
        tile_m=128, tile_n=128, cluster_m=1, pingpong=pingpong, is_dynamic_persistent=False
    )
    inputs = dict(out={"D": D}, alpha=alpha)
    plan = linear.plan(A, B.mT, config=cfg, **inputs)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    plan.run(A, B.mT, **inputs)
    torch.cuda.synchronize()
    p1(alpha.view(torch.int32), alpha_new.view(torch.int32), Int64(0), stream)
    torch.cuda.synchronize()
    tol = 0.05 * max(ref.abs().max().item(), 1.0)
    assert (D.float() - ref).abs().max().item() < tol

    for _ in range(ITERS):
        alpha.copy_(alpha_old)
        D.fill_(float("nan"))
        torch.cuda.synchronize()
        p1(alpha.view(torch.int32), alpha_new.view(torch.int32), Int64(SPIN_CYCLES), stream)
        plan.run(A, B.mT, **inputs)
        torch.cuda.synchronize()
        assert (D.float() - ref).nan_to_num(nan=float("inf")).abs().max().item() < tol
