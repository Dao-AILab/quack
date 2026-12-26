import torch
import pytest

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cute.runtime import from_dlpack

from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm_symmetric
from quack.tile_scheduler import (
    RasterOrderOption,
    TileSchedulerArguments,
    TriangularTileScheduler,
)


def test_symmetric_sm80_caller_layout(monkeypatch):
    """Use the SM80 host path up to compilation, then run on the available GPU."""
    import quack.gemm_interface as gi
    import quack.gemm_symmetric as sym

    device = torch.device("cuda")
    cap = gi.get_device_capacity(device)
    build = sym.build_gemm_epi_plan

    def build_on_device(cls, target, A, B, D, **kwargs):
        assert cls is sym.GemmSymmetricSm80 and target == (8, 0)
        assert A is a and B is b and D is d and kwargs["epi_values"].get("c") is c
        assert kwargs["b_kn"] and kwargs["epi_values"].get("mAuxOut") is None
        return build(sym._SM_TO_SYMMETRIC_CLS[cap[0]], cap, A, B, D, **kwargs)

    monkeypatch.setattr(gi, "get_device_capacity", lambda device: (8, 0))
    monkeypatch.setattr(sym, "get_device_capacity", lambda device: (8, 0))
    monkeypatch.setattr(sym, "build_gemm_epi_plan", build_on_device)
    monkeypatch.setattr(sym, "_gemm_symmetric_plan_cache", {})
    monkeypatch.setattr(gi._SYMMETRIC_GEMM_MOD, "_call_cache", {})
    torch.manual_seed(42)
    for alpha in (0.5, 0.25):  # Cold plan and warm replay with fresh pointers.
        a = torch.randn(256, 512, device=device, dtype=torch.bfloat16)
        b = a.mT
        c = a.new_empty(256, 256).normal_()
        c = c + c.mT
        d = torch.empty_like(c)
        gemm_symmetric(a, b, C=c, out=d, alpha=alpha)
        ref = alpha * (a.float() @ b.float()) + c.float()
        baseline = alpha * (a @ b) + c
        assert (d - ref).abs().max() <= 2 * (baseline - ref).abs().max() + 1e-6
        torch.testing.assert_close(d, d.mT, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("L", [1, 3, 10])
@pytest.mark.parametrize("M", [128, 512, 1024, 4096])
@pytest.mark.parametrize("K", [128, 512, 2048])
@pytest.mark.parametrize(("has_C", "beta"), [(False, 1.0), (True, 1.0), (True, 0.5)])
@pytest.mark.parametrize("alpha", [1.0, 2.5])
# scalar_kind=tensor wraps alpha/beta in 0-d cuda tensors. Regression: the
# wrapper used to silently coerce non-float scalars to 1.0.
@pytest.mark.parametrize("scalar_kind", ["float", "tensor"])
def test_symmetric_gemm(dtype, L, M, K, has_C, alpha, beta, scalar_kind):
    device = "cuda"
    torch.manual_seed(42)

    a = torch.empty_strided((L, M, K), (M * K, 1, M), dtype=dtype, device=device)
    a.uniform_(-2, 2)

    C = None
    if has_C:
        C = torch.randn(L, M, M, dtype=dtype, device=device)
        for l in range(L):
            C[l, :, :] = (C[l, :, :] + C[l, :, :].T) / 2

    a_ref = a.detach().clone().float()
    C_ref = C.detach().clone().float() if C is not None else None
    a_pt = a.detach().clone().to(dtype)
    C_pt = C.detach().clone().to(dtype) if C is not None else None

    if scalar_kind == "tensor":
        alpha_arg = torch.tensor(alpha, device=device, dtype=torch.float32)
        beta_arg = torch.tensor(beta, device=device, dtype=torch.float32)
    else:
        alpha_arg, beta_arg = alpha, beta

    out = gemm_symmetric(a, a.transpose(-2, -1), C=C, alpha=alpha_arg, beta=beta_arg)

    # baddbmm only accepts python scalars; reference always uses the float values.
    out_ref = torch.baddbmm(
        C_ref if C_ref is not None else torch.zeros(L, M, M, dtype=torch.float32, device=device),
        a_ref,
        a_ref.transpose(-2, -1),
        beta=beta if C_ref is not None else 0.0,
        alpha=alpha,
    )
    out_pt = torch.baddbmm(
        C_pt if C_pt is not None else torch.zeros(L, M, M, dtype=dtype, device=device),
        a_pt,
        a_pt.transpose(-2, -1),
        beta=beta if C_pt is not None else 0.0,
        alpha=alpha,
    )

    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-6


# ---- Empty-input tests for gemm_symmetric (out = alpha * A @ A.T + beta * C).
@pytest.mark.parametrize("zero_dim", ["M", "K"])
@pytest.mark.parametrize("has_C", [False, True])
def test_gemm_symmetric_empty(zero_dim, has_C):
    L, M, K = 3, 1024, 1024
    if zero_dim == "M":
        M = 0
    if zero_dim == "K":
        K = 0
    A = torch.empty_strided((L, M, K), (M * K, 1, M), dtype=torch.bfloat16, device="cuda")
    if A.numel() > 0:
        A.uniform_(-2, 2)
    C = torch.randn(L, M, M, dtype=torch.bfloat16, device="cuda") if has_C else None
    if C is not None:
        for l in range(L):
            C[l] = (C[l] + C[l].T) / 2
    out = gemm_symmetric(A, A.transpose(-2, -1), C=C)
    assert out.shape == (L, M, M)
    if K == 0 and has_C:
        # K=0: A @ A.T = 0; out = 0 + 1.0 * C = C.
        assert torch.equal(out, C)


@pytest.mark.parametrize("scalar_kind", ["alpha", "beta"])
def test_gemm_symmetric_tensor_scalar_k0(scalar_kind):
    """Tensor alpha / beta on the K=0 fast path. The K>0 case is folded into
    test_symmetric_gemm via the scalar_kind='tensor' parametrization."""
    torch.manual_seed(0)
    L, M = 3, 1024
    A = torch.empty_strided((L, M, 0), (0, 1, M), dtype=torch.bfloat16, device="cuda")
    C = torch.randn(L, M, M, dtype=torch.bfloat16, device="cuda")
    for l in range(L):
        C[l] = (C[l] + C[l].T) / 2
    val = 2.5 if scalar_kind == "alpha" else 0.5
    val_t = torch.tensor(val, device="cuda", dtype=torch.float32)
    out_tensor = gemm_symmetric(A, A.transpose(-2, -1), C=C.clone(), **{scalar_kind: val_t})
    out_float = gemm_symmetric(A, A.transpose(-2, -1), C=C.clone(), **{scalar_kind: val})
    assert torch.equal(out_tensor, out_float)


def test_gemm_symmetric_dynamic_semaphore_reuse():
    """TriangularTileScheduler DYNAMIC atomic_inc wraps on triangular tile count M*(M+1)/2 * L."""
    import quack.gemm_symmetric as sym_mod

    device = "cuda"
    if get_device_capacity(torch.device(device))[0] != 9:
        pytest.skip("SM90 dynamic-persistent semaphore path only")

    sem = torch.zeros(1, dtype=torch.int32, device=device)
    cases = [
        # (L, M, K, tile_M, tile_N, cluster_M, cluster_N)
        (1, 256, 256, 128, 128, 1, 1),  # 2x2 clusters, W=3 < P
        (2, 2048, 256, 128, 128, 1, 1),  # 16x16 clusters x 2, W=272 > P
        (1, 512, 256, 128, 256, 2, 1),  # clustered 2x2 (256x256 footprint), W=3 < P
        (4, 2048, 256, 128, 256, 2, 1),  # clustered 8x8 x 4, W=144 > P
    ]
    for L, M, K, tile_m, tile_n, cluster_m, cluster_n in cases:
        torch.manual_seed(L * 100 + M + cluster_m)
        for r in range(3):
            A = torch.randn((L, M, K), device=device, dtype=torch.bfloat16) / (K**0.5)
            D = torch.full((L, M, M), float("nan"), device=device, dtype=torch.bfloat16)
            sym_mod.gemm_symmetric(
                A,
                A,
                D,
                C=None,
                tile_count_semaphore=sem,
                tile_M=tile_m,
                tile_N=tile_n,
                cluster_M=cluster_m,
                cluster_N=cluster_n,
                pingpong=False,
                persistent=True,
                is_dynamic_persistent=True,
            )
            assert sem.item() == 0, (
                f"sem not wrapped to 0 for {(L, M, cluster_m)} repeat {r}: {sem.item()}"
            )
            ref = torch.bmm(A.float(), A.float().transpose(-2, -1))
            pt = torch.bmm(A, A.transpose(-2, -1))
            assert torch.isfinite(D).all()
            assert (D - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-4


@cute.kernel
def _decode_triangle(params, out: cute.Tensor, n: Int32):
    sched = TriangularTileScheduler.create(params)
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tidx
    if i < n:
        cid_m, cid_n = sched._swizzle_cta(i)
        out[i, 0] = cid_m
        out[i, 1] = cid_n
    if i == 0:
        out[n, 0] = params.num_clusters_per_problem_fdd.divisor


@cute.jit
def _launch_decode_triangle(
    out: cute.Tensor,
    ncluster: Int32,
    width: Int32,
    n: Int32,
    tile_mn: cutlass.Constexpr[tuple],
):
    params = TriangularTileScheduler.to_underlying_arguments(
        TileSchedulerArguments(
            (ncluster, ncluster, Int32(1)),
            RasterOrderOption.Heuristic,
            width,
            (1, 1, 1),
            cta_tile_shape_mn=tile_mn,
        )
    )
    grid = (cute.ceil_div(n, 256), 1, 1)
    _decode_triangle(params, out, n).launch(grid=grid, block=(256, 1, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "tile_mn",
    [
        (256, 256),
        (256, 128),
        (128, 256),
        (256, 192),
        (256, 160),
        (256, 208),
        (128, 192),
        (64, 512),
        (64, 1024),
        (192, 1024),  # the longest period, 16
    ],
)
def test_triangular_decode_covers_the_triangle_once(tile_mn):
    """Every cluster of the lower triangle exactly once, for odd and even sizes and strip widths
    that don't divide them. (A float sqrt decode used to repeat a tile at width 7, size 21.)"""
    tile_m, tile_n = tile_mn
    out = torch.zeros(1 << 20, 2, dtype=torch.int32, device="cuda")
    mOut = from_dlpack(out)
    fn = cute.compile(_launch_decode_triangle, mOut, Int32(8), Int32(8), Int32(36), tile_mn)
    for size in (1, 2, 3, 7, 8, 9, 21, 22, 63, 64, 65, 333, 1000):
        rows = torch.arange(size, device="cuda")
        row_len = -(-(rows + 1) * tile_m // tile_n)
        n = int(row_len.sum())
        row_start = row_len.cumsum(0) - row_len
        for width in (1, 2, 3, 7, 8, 64):
            out.fill_(-1)
            fn(mOut, Int32(size), Int32(width), Int32(n))
            assert out[n, 0] == n, (width, size)  # the number of clusters it schedules
            m, c = out[:n].long().unbind(1)
            assert ((m >= 0) & (m < size)).all(), (width, size)
            assert ((c >= 0) & (c < row_len[m])).all(), (width, size)
            assert (torch.bincount(row_start[m] + c, minlength=n) == 1).all(), (width, size)


def _footprint_cases():
    """(tile_m, tile_n, cluster_m, cluster_n, pingpong, dynamic, expected diagonal block)"""
    sm = get_device_capacity(torch.device("cuda"))[0] if torch.cuda.is_available() else 0
    if sm == 9:
        return [
            (128, 192, 2, 1, True, False, 256),
            (128, 192, 2, 1, True, True, 256),
            (128, 192, 1, 2, True, False, 384),
            (128, 208, 2, 1, True, False, 256),
            (128, 160, 1, 1, True, False, 128),
            (128, 256, 1, 1, False, False, 256),
            (256, 192, 1, 1, False, False, 256),
            (256, 128, 1, 1, False, False, 256),
            (128, 128, 2, 2, True, False, 256),  # square
        ]
    if sm in (10, 11):
        return [
            (256, 192, 2, 1, False, True, 256),
            (256, 128, 2, 1, False, False, 128),
            (256, 256, 2, 2, False, True, 512),
            (128, 192, 1, 1, False, True, 128),
            (128, 256, 1, 1, False, True, 256),
            (256, 128, 2, 2, False, True, 256),  # square
            # 64 rows per CTA: tile_n must divide the block
            (128, 128, 2, 2, False, True, 256),
            (128, 128, 4, 1, False, True, 128),
            (128, 192, 2, 1, False, True, 192),
            (128, 256, 2, 1, False, True, 256),
            (128, 192, 4, 1, False, True, 192),
            (128, 192, 2, 2, False, True, 384),
            (128, 160, 2, 2, False, True, 320),
        ]
    if sm == 12:
        return [(128, 192, 1, 1, False, True, 128), (128, 256, 1, 1, False, True, 256)]
    return []


@pytest.mark.parametrize("case", _footprint_cases(), ids=lambda c: "x".join(map(str, c[:6])))
def test_symmetric_footprint(case):
    """Clusters can straddle the diagonal: each element must be written once, by the right tile."""
    tile_m, tile_n, cluster_m, cluster_n, pingpong, dynamic, diag_block = case
    config = GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        pingpong=pingpong,
        is_dynamic_persistent=dynamic,
    )
    K = 256
    # One tile, partial last rows and columns, odd and even cluster rows, many swizzle groups.
    for L, M in [(1, 64), (1, 256), (1, 704), (2, 1000), (3, 1536), (1, 2064), (1, 5200)]:
        torch.manual_seed(M)
        a = torch.randn(L, M, K, device="cuda", dtype=torch.bfloat16) / K**0.5
        c = torch.randn(L, M, M, device="cuda", dtype=torch.bfloat16)
        c = c + c.mT
        ref = torch.baddbmm(c.float(), a.float(), a.float().mT)
        tol = 2 * (torch.baddbmm(c, a, a.mT) - ref).abs().max() + 1e-6

        out = torch.full_like(c, float("nan"))
        gemm_symmetric(a, a.mT, C=c, out=out, config=config)
        assert (out - ref).abs().max() < tol, (L, M)
        assert torch.equal(out, out.mT)

        # D aliasing C: a tile must not read C where another tile's mirror already wrote D
        # and then store the result.
        gemm_symmetric(a, a.mT, C=c, out=c, config=config)
        assert torch.equal(c, out), (L, M)

        # An asymmetric product distinguishes direct stores (including the entire diagonal
        # block) from mirrors, even one element across a block boundary.
        b = torch.randn(L, K, M, device="cuda", dtype=torch.bfloat16) / K**0.5
        out.fill_(float("nan"))
        gemm_symmetric(a, b, out=out, config=config)
        block = torch.arange(M, device=a.device) // diag_block
        direct = block[:, None] >= block[None, :]
        full = a.float() @ b.float()
        ref = torch.where(direct, full, full.mT)
        pt = a @ b
        tol = 2 * (torch.where(direct, pt, pt.mT) - ref).abs().max() + 1e-6
        assert (out - ref).abs().max() < tol, (L, M)
        assert torch.equal(out, torch.where(direct, out, out.mT)), (L, M)
