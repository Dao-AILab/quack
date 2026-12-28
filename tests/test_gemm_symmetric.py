from dataclasses import replace

import torch
import pytest

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cute.runtime import from_dlpack

from quack.cute_dsl_utils import get_device_capacity
from quack.epilogue.frontend import gemm_epilogue
from quack.gemm_config import GemmConfig, symmetric_config_valid, symmetric_configs
from quack.gemm_interface import gemm_symmetric
from quack.gemm_symmetric import SymmetricKernelMixin, symmetric
from quack.rounding import RoundingMode
from quack.tile_scheduler import (
    RasterOrderOption,
    TileSchedulerArguments,
    TriangularTileScheduler,
)

_SM = get_device_capacity(torch.device("cuda"))[0] if torch.cuda.is_available() else None


def test_symmetric_sm80_caller_layout(monkeypatch):
    """Use the SM80 host path up to compilation, then run on the available GPU."""
    import quack.epilogue.frontend as frontend
    import quack.gemm_runtime.autotune as autotune
    from quack.gemm_kernel.sm80 import GemmSm80

    device = torch.device("cuda")
    cap = get_device_capacity(device)
    build = frontend.build_gemm_epi_plan
    built = []

    def build_on_device(cls, target, A, B, D, *, minted_by, **kwargs):
        assert issubclass(cls, GemmSm80) and target == (8, 0)
        assert A is a and B is b and D is d and kwargs["epi_values"].get("c") is c
        assert kwargs["b_kn"] and kwargs["epi_values"].get("mAuxOut") is None
        mod, (kinds, _, *rest) = minted_by
        mint_key = (kinds, cap[0], *rest)
        built.append(mint_key)
        cls = mod._mint(*mint_key)
        return build(cls, cap, A, B, D, minted_by=(mod, mint_key), **kwargs)

    monkeypatch.setattr(frontend, "get_device_capacity", lambda device: (8, 0))
    monkeypatch.setattr(autotune, "get_device_capacity", lambda device: (8, 0))
    monkeypatch.setattr(frontend, "build_gemm_epi_plan", build_on_device)
    monkeypatch.setattr(symmetric, "_plan_cache", {})
    monkeypatch.setattr(symmetric, "_call_cache", {})
    torch.manual_seed(42)
    for alpha in (0.5, 0.25):  # Cold plan and warm replay with fresh pointers.
        a = torch.randn(256, 512, device=device, dtype=torch.bfloat16)
        b = a.mT
        c = a.new_empty(256, 256).normal_()
        c = c + c.mT
        d = torch.empty_like(c)
        gemm_symmetric(a, b, C=c, out=d, alpha=alpha, tuned=False)
        ref = alpha * (a.float() @ b.float()) + c.float()
        baseline = alpha * (a @ b) + c
        assert (d - ref).abs().max() <= 2 * (baseline - ref).abs().max() + 1e-6
        torch.testing.assert_close(d, d.mT, rtol=0, atol=0)
    assert len(built) == 1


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

    out = gemm_symmetric(a, a.transpose(-2, -1), C=C, alpha=alpha_arg, beta=beta_arg, tuned=False)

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
    # Tuning K=0 compiles every candidate, so do it for one case only.
    out = gemm_symmetric(A, A.transpose(-2, -1), C=C, tuned=has_C)
    assert out.shape == (L, M, M)
    if K == 0 and has_C:
        # K=0: A @ A.T = 0; out = 0 + 1.0 * C = C.
        assert torch.equal(out, C)


@pytest.mark.parametrize("scalar_kind", ["alpha", "beta"])
def test_gemm_symmetric_tensor_scalar_k0(scalar_kind):
    """Tensor alpha / beta at K=0. The K>0 case is folded into
    test_symmetric_gemm via the scalar_kind='tensor' parametrization."""
    torch.manual_seed(0)
    L, M = 3, 1024
    A = torch.empty_strided((L, M, 0), (0, 1, M), dtype=torch.bfloat16, device="cuda")
    C = torch.randn(L, M, M, dtype=torch.bfloat16, device="cuda")
    for l in range(L):
        C[l] = (C[l] + C[l].T) / 2
    val = 2.5 if scalar_kind == "alpha" else 0.5
    val_t = torch.tensor(val, device="cuda", dtype=torch.float32)
    out_tensor = gemm_symmetric(A, A.mT, C=C, **{scalar_kind: val_t}, tuned=False)
    out_float = gemm_symmetric(A, A.mT, C=C, **{scalar_kind: val}, tuned=False)
    assert torch.equal(out_tensor, out_float)


def test_gemm_symmetric_dynamic_semaphore_reuse():
    """TriangularTileScheduler DYNAMIC atomic_inc wraps on triangular tile count M*(M+1)/2 * L."""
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
        config = GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            pingpong=False,
            is_dynamic_persistent=True,
        )
        for r in range(3):
            A = torch.randn((L, M, K), device=device, dtype=torch.bfloat16) / (K**0.5)
            D = torch.full((L, M, M), float("nan"), device=device, dtype=torch.bfloat16)
            symmetric._gemm(
                A, A.mT, D, epi_args={}, config=config, tile_count_semaphore=sem, split_k=1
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
    if _SM == 9:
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
    if _SM in (10, 11):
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
    if _SM == 12:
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


@pytest.mark.parametrize("sm", [8, 9, 10, 11, 12])
def test_symmetric_candidates_are_valid(sm):
    """The first one is the default, so it must also work with blockscaled inputs."""
    configs = symmetric_configs(sm)
    assert len(set(configs)) == len(configs)
    assert all(symmetric_config_valid(c, device_capacity=sm) for c in configs)
    if sm >= 10:
        assert symmetric_config_valid(configs[0], device_capacity=sm, blockscaled=True)


@pytest.mark.parametrize(
    "config",
    symmetric_configs(_SM) if _SM else [],
    ids=lambda c: f"{c.tile_m}x{c.tile_n}x{c.cluster_m}x{c.cluster_n}x{c.pingpong}",
)
def test_symmetric_candidate(config):
    """Tuning can pick any candidate, so each must be correct on its own."""
    torch.manual_seed(0)
    a = torch.randn(1000, 256, device="cuda", dtype=torch.bfloat16) / 16
    c = torch.randn(1000, 1000, device="cuda", dtype=torch.bfloat16)
    c = c + c.mT
    out = gemm_symmetric(a, a.mT, C=c, config=config)
    ref = a.float() @ a.float().mT + c.float()
    assert (out - ref).abs().max() < 2 * ((a @ a.mT + c) - ref).abs().max() + 1e-6
    assert torch.equal(out, out.mT)


@pytest.fixture
def tuners(monkeypatch, tmp_path):
    """Forget every tuning decision. Returns the tuners that the test creates."""
    import quack.gemm_runtime.autotune as autotune

    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(autotune, "_MOD_TUNERS", {})
    monkeypatch.setattr(symmetric, "_call_cache", {})
    return autotune._MOD_TUNERS


@pytest.mark.long_running
@pytest.mark.parametrize("use_compile", [False, True])
def test_symmetric_tuned(use_compile, tuners):
    """Tuning runs the kernel many times, but the caller must see out = A @ A.T + out once."""
    fn = lambda a, c, out: gemm_symmetric(a, a.mT, C=c, out=out, alpha=0.5)
    if use_compile:
        fn = torch.compile(fn, fullgraph=True)
    torch.manual_seed(0)
    a = torch.randn(640, 256, device="cuda", dtype=torch.bfloat16) / 16
    c0 = torch.randn(640, 640, device="cuda", dtype=torch.bfloat16)
    c0 = c0 + c0.mT
    ref = 0.5 * (a.float() @ a.float().mT) + c0.float()
    tol = 2 * ((0.5 * (a @ a.mT) + c0) - ref).abs().max() + 1e-6
    a_before = a.clone()
    for _ in range(2):  # tune, then replay
        c = c0.clone()
        fn(a, c, c)
        assert (c - ref).abs().max() < tol
        assert torch.equal(c, c.mT)
    assert torch.equal(a, a_before)

    configs = symmetric_configs(_SM)
    (tuner,) = tuners.values()
    assert len(tuner.cache) == 1  # one shape, tuned once
    assert next(iter(tuner.cache.values())).kwargs["config"] in configs
    # tuned=False and an explicit config don't tune.
    gemm_symmetric(a[:512], a[:512].mT, tuned=False)
    gemm_symmetric(a[:512], a[:512].mT, config=configs[-1])
    assert len(tuners) == 1 and len(tuner.cache) == 1


def test_symmetric_tuning_fallback(monkeypatch, tuners):
    """Without memory for private inputs, a tuned call uses the default config."""
    import quack.autotuner as autotuner

    def no_memory(*args):
        raise autotuner.TuningUnavailable("no memory")

    monkeypatch.setattr(autotuner, "_private_inputs", no_memory)
    a = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) / 16
    with pytest.warns(RuntimeWarning, match="fell back to the default config"):
        out = gemm_symmetric(a, a.mT)
    assert torch.equal(out, gemm_symmetric(a, a.mT, tuned=False))
    (tuner,) = tuners.values()
    (choice,) = tuner.cache.values()
    assert choice.kwargs["config"] == symmetric_configs(_SM)[0]


@pytest.mark.parametrize("use_compile", [False, True])
@pytest.mark.parametrize(
    "kwargs", [{}, {"tuned": False}, {"config": symmetric_configs(_SM or 9)[0]}]
)
def test_symmetric_rejects_non_square(use_compile, kwargs):
    """The mirrored store of a non-square D would be out of bounds."""
    a = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(128, 384, device="cuda", dtype=torch.bfloat16)
    fn = lambda a, b: gemm_symmetric(a, b, **kwargs)
    with pytest.raises(Exception, match="requires a square output"):
        (torch.compile(fn) if use_compile else fn)(a, b)
    # The mod itself is guarded too: gemm_symmetric isn't the only way to call it.
    if kwargs:
        with pytest.raises(ValueError, match="requires a square output"):
            symmetric(a, b, **kwargs)
    else:
        with pytest.raises(ValueError, match="No configs after pruning"):
            symmetric(a, b)


@pytest.mark.parametrize("kwargs", [{"swap_ab": True}, {"split_k": 2}])
def test_symmetric_rejects_config(kwargs):
    config = replace(symmetric_configs(_SM)[0], **kwargs)
    a = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not support swap_ab, split_k > 1"):
        gemm_symmetric(a, a.mT, config=config)


@pytest.mark.parametrize("kwargs", [{"rounding_mode": RoundingMode.RS}, {"split_k": 2}])
def test_symmetric_mod_rejects_unsupported(kwargs):
    """The mod takes every EpiMod argument. These would give a wrong or asymmetric mirror."""
    a = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(256, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not support stochastic rounding"):
        symmetric(a, a.mT, out={"D": out}, config=symmetric_configs(_SM)[0], **kwargs)
    assert not out.any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("case", _footprint_cases(), ids=lambda c: "x".join(map(str, c[:4])))
def test_symmetric_add_to_output(case, dtype):
    """TMA adds to D and to its mirror. Each element of D must get its update exactly once."""
    tile_m, tile_n, cluster_m, cluster_n, pingpong, dynamic, _ = case
    config = GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        pingpong=pingpong,
        is_dynamic_persistent=dynamic,
    )
    torch.manual_seed(0)
    for lead, m in (((), 1000), ((3,), 384)):
        a = torch.randn(*lead, m, 256, device="cuda", dtype=torch.bfloat16) / 16
        delta = torch.empty(*lead, m, m, device="cuda", dtype=dtype)
        symmetric(a, a.mT, out={"D": delta}, config=config)
        # Not symmetric: each half must keep its own old values.
        old = torch.randn_like(delta)
        out = old.clone()
        for _ in range(2):  # cold, then replay
            expected = out + delta
            symmetric(a, a.mT, out={"D": out}, config=config, add_to_output=True)
            assert torch.equal(out, expected)


def test_symmetric_async_compile(through_pool, monkeypatch):
    """A pool worker must rebuild the class with its kernel mixin. Without it, the kernel would
    be a plain GEMM that computes every tile and mirrors nothing."""
    from quack.gemm_runtime.host import _compile_gemm_epi

    monkeypatch.setattr(symmetric, "_plan_cache", {})
    monkeypatch.setattr(symmetric, "_call_cache", {})
    torch.manual_seed(0)
    m = 640
    a = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16) / 16
    # A product that isn't symmetric shows which half was computed and which was mirrored.
    b = torch.randn(256, m, device="cuda", dtype=torch.bfloat16) / 16
    config = symmetric_configs(_SM)[0]
    out, compiled = through_pool(
        lambda: gemm_symmetric(a, b, config=config), cold=(_compile_gemm_epi,)
    )
    assert compiled == 1, "the compile did not go through the pool"
    # The default config's footprint is square, so its blocks are stored directly or mirrored.
    block = torch.arange(m, device="cuda") // (config.tile_n * config.cluster_n)
    direct = block[:, None] >= block[None, :]
    assert not direct.all()
    ref, pt = a.float() @ b.float(), a @ b
    tol = 2 * (pt - ref).abs().max() + 1e-6
    assert (out - torch.where(direct, ref, ref.mT)).abs().max() < tol
    assert torch.equal(out, torch.where(direct, out, out.mT))


class _OtherMixin(SymmetricKernelMixin):
    pass


def test_kernel_mixin_is_part_of_identity(monkeypatch):
    import quack.gemm_runtime.identity as identity

    # An equal mod would replace ``symmetric`` in the registry for later tests.
    monkeypatch.setattr(identity, "MODS_BY_DIGEST", {})
    fn = symmetric.fn
    make = lambda **kw: gemm_epilogue(extra_ops=symmetric.extra_ops, **kw)(fn)
    mods = [make(), make(kernel_mixin=SymmetricKernelMixin), make(kernel_mixin=_OtherMixin)]
    assert len({m.semantic_digest for m in mods}) == 3
    assert mods[1] == symmetric

    class Local(SymmetricKernelMixin):
        pass

    with pytest.raises(ValueError, match="module level"):
        make(kernel_mixin=Local)
