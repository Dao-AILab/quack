# Copyright (C) 2025, Tri Dao.
import math
import pytest
import torch

from quack.epilogue.library import linear
from quack.gemm_config import GemmConfig
from quack.cute_dsl_utils import get_compile_target_capacity, get_device_capacity
from quack.gemm_interface import (
    QuantizedOut,
    gemm,
    gemm_ref,
    gemm_add,
    gemm_add_ref,
    gemm_add_inplace,
    gemm_act,
    gemm_dact,
    gemm_act_ref,
    gemm_dact_ref,
    gemm_gated,
    gemm_dgated,
    gemm_gated_ref,
    gemm_dgated_ref,
)

sm100_tma_gather_only = pytest.mark.skipif(
    not torch.cuda.is_available() or get_device_capacity(torch.device("cuda"))[0] not in (10, 11),
    reason="TMA gather tests require SM100/SM110",
)


def assert_aliased(a, b) -> None:
    """Assert two tensors share storage."""
    assert a.data_ptr() == b.data_ptr()


def generate_A_with_gather(total_m, k, device, dtype, gather_A=False):
    """Generate A matrix and optionally A_idx for gather_A case.

    Args:
        total_m: Number of rows needed
        k: Number of columns
        device: Device to create tensors on
        dtype: Data type of tensors
        gather_A: Whether to create gather indices

    Returns:
        A: Matrix of shape (larger_m, k) if gather_A else (total_m, k)
        A_idx: Index tensor of shape (total_m,) if gather_A else None
    """
    if gather_A:
        # Create random indices for gathering from a larger A matrix
        larger_m = total_m * 2  # Make A larger than needed
        A = torch.randn((larger_m, k), device=device, dtype=dtype)
        # Create random indices to gather from A
        A_idx = torch.randperm(larger_m, device=device, dtype=torch.int32)[:total_m]
    else:
        A = torch.randn((total_m, k), device=device, dtype=dtype)
        A_idx = None
    return A, A_idx


def run_pinned_varlen_m_gemm(
    A,
    B,
    out,
    cu_seqlens_m,
    A_idx,
    *,
    tile_M=256,
    tile_N=256,
    tile_K=None,
    cluster_M=2,
    dynamic_persistent=False,
    use_tma_gather=False,
):
    gemm(
        A,
        B.mT,
        out=out,
        config=GemmConfig(
            tile_m=tile_M,
            tile_n=tile_N,
            cluster_m=cluster_M,
            pingpong=False,
            is_dynamic_persistent=dynamic_persistent,
            tile_k=tile_K,
            use_tma_gather=use_tma_gather,
        ),
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
    )


@sm100_tma_gather_only
@pytest.mark.parametrize("tile_cluster", [(128, 128, 1), (256, 256, 2)])
@pytest.mark.parametrize("dynamic_persistent", [False, True])
@pytest.mark.parametrize("B_major", ["k", "n"])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1024])
@pytest.mark.parametrize("k", [512])
def test_gemm_varlen_m_tma_gather_matches_cpasync(
    k,
    n,
    input_dtype,
    B_major,
    dynamic_persistent,
    tile_cluster,
):
    tile_M, tile_N, cluster_M = tile_cluster
    device = "cuda"
    torch.random.manual_seed(42)
    num_groups = 4
    seq_lens = torch.randint(96, 320, (num_groups,), device=device)
    total_m = seq_lens.sum().item()
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A=True)
    if B_major == "k":
        B = torch.randn((num_groups, n, k), device=device, dtype=input_dtype) / math.sqrt(k)
    else:
        B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype).permute(0, 2, 1)
        B /= math.sqrt(k)

    out_cpasync = torch.empty((total_m, n), device=device, dtype=input_dtype)
    out_tma = torch.empty_like(out_cpasync)

    run_pinned_varlen_m_gemm(
        A,
        B,
        out_cpasync,
        cu_seqlens_m,
        A_idx,
        tile_M=tile_M,
        tile_N=tile_N,
        cluster_M=cluster_M,
        dynamic_persistent=dynamic_persistent,
        use_tma_gather=False,
    )
    run_pinned_varlen_m_gemm(
        A,
        B,
        out_tma,
        cu_seqlens_m,
        A_idx,
        tile_M=tile_M,
        tile_N=tile_N,
        cluster_M=cluster_M,
        dynamic_persistent=dynamic_persistent,
        use_tma_gather=True,
    )

    out_ref = gemm_ref(
        A.float(),
        B.mT.float(),
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
    )
    out_pt = gemm_ref(A, B.mT, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx)

    assert out_tma.shape == (total_m, n)
    assert (out_tma - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5
    assert (out_cpasync - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5
    torch.testing.assert_close(out_tma, out_cpasync, atol=3e-2, rtol=1e-3)


@sm100_tma_gather_only
@pytest.mark.parametrize("tile_cluster", [(128, 128, 1), (256, 256, 2)])
def test_gemm_varlen_m_tma_gather_tile_k128(tile_cluster):
    """Test TMA gather4 varlen_m with tile_K=128 (k_atoms=2 for bf16)."""
    tile_M, tile_N, cluster_M = tile_cluster
    device = "cuda"
    input_dtype = torch.bfloat16
    n, k = 1024, 512
    torch.random.manual_seed(42)
    num_groups = 4
    seq_lens = torch.randint(96, 320, (num_groups,), device=device)
    total_m = seq_lens.sum().item()
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A=True)
    B = torch.randn((num_groups, n, k), device=device, dtype=input_dtype) / math.sqrt(k)
    out_tma = torch.empty((total_m, n), device=device, dtype=input_dtype)

    run_pinned_varlen_m_gemm(
        A,
        B,
        out_tma,
        cu_seqlens_m,
        A_idx,
        tile_M=tile_M,
        tile_N=tile_N,
        tile_K=128,
        cluster_M=cluster_M,
        use_tma_gather=True,
    )

    out_ref = gemm_ref(A.float(), B.mT.float(), cu_seqlens_m=cu_seqlens_m, A_idx=A_idx)
    out_pt = gemm_ref(A, B.mT, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx)
    assert (out_tma - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5


@pytest.mark.parametrize("pre_allocate_out", [False, True])
@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("alpha_is_tensor", [False, True])
@pytest.mark.parametrize("alpha", [1.0, 1.7])
# @pytest.mark.parametrize("alpha_is_tensor", [False])
# @pytest.mark.parametrize("alpha", [1.0])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
# @pytest.mark.parametrize("dynamic_scheduler", [True])
@pytest.mark.parametrize("B_major", ["k", "n"])
# @pytest.mark.parametrize("B_major", ["k"])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1504, 2048, 4096])
@pytest.mark.parametrize("k", [736, 1024, 8192])
# @pytest.mark.parametrize("n", [2048])
# @pytest.mark.parametrize("k", [736])
@pytest.mark.parametrize("num_groups", [3, 5])
# @pytest.mark.parametrize("num_groups", [4])
def test_gemm_varlen_m(
    num_groups,
    k,
    n,
    input_dtype,
    B_major,
    dynamic_scheduler,
    alpha,
    alpha_is_tensor,
    has_bias,
    gather_A,
    pre_allocate_out,
):
    """Test GEMM with variable length M dimension using cu_seqlens_m."""
    device = "cuda"
    torch.random.manual_seed(0)
    seq_lens = torch.randint(8192 - 1024, 8192 + 1024, (num_groups,), device=device)
    total_m = seq_lens.sum().item()
    # Create cumulative sequence lengths (num_groups + 1)
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A)
    B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype) / math.sqrt(k)
    if B_major == "k":
        B = B.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    if alpha_is_tensor:
        alpha = torch.tensor(alpha, device=device, dtype=torch.float32)
    bias = torch.randn(num_groups, n, device=device) if has_bias else None
    out_buf = (
        torch.empty((total_m, n), device=device, dtype=input_dtype) if pre_allocate_out else None
    )
    out = gemm(
        A,
        B,
        out=out_buf,
        bias=bias,
        alpha=alpha,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    if pre_allocate_out:
        assert_aliased(out, out_buf)
    A_f, B_f = A.float(), B.float()
    out_ref = gemm_ref(A_f, B_f, bias=bias, alpha=alpha, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx)
    del A_f, B_f
    out_pt = gemm_ref(A, B, bias=bias, alpha=alpha, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx)
    assert out.shape == (total_m, n), (
        f"Output shape mismatch: {out.shape} vs expected ({total_m}, {n})"
    )
    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5


@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [False])
@pytest.mark.parametrize("beta_is_tensor", [False, True])
@pytest.mark.parametrize("alpha_is_tensor", [False, True])
@pytest.mark.parametrize("beta", [0.5, 1.0])
@pytest.mark.parametrize("alpha", [1.0, 1.5])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
# @pytest.mark.parametrize("dynamic_scheduler", [False])
@pytest.mark.parametrize("B_major", ["k", "n"])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1504, 2048, 4096])
@pytest.mark.parametrize("k", [736, 1024, 8192])
@pytest.mark.parametrize("num_groups", [3, 5])
def test_gemm_add_varlen_m(
    num_groups,
    k,
    n,
    input_dtype,
    B_major,
    dynamic_scheduler,
    alpha,
    beta,
    alpha_is_tensor,
    beta_is_tensor,
    gather_A,
):
    """Test GEMM with addition and variable length M dimension using cu_seqlens_m."""
    device = "cuda"
    torch.random.manual_seed(0)
    seq_lens = torch.randint(8192 - 1024, 8192 + 1024, (num_groups,), device=device)
    total_m = seq_lens.sum().item()
    # Create cumulative sequence lengths (num_groups + 1)
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A)
    B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype) / math.sqrt(k)
    C = torch.randn((total_m, n), device=device, dtype=input_dtype)
    if B_major == "k":
        B = B.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    if alpha_is_tensor:
        alpha = torch.tensor(alpha, device=device, dtype=torch.float32)
    if beta_is_tensor:
        beta = torch.tensor(beta, device=device, dtype=torch.float32)
    out = gemm_add(
        A,
        B,
        C,
        alpha=alpha,
        beta=beta,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    alpha_val = alpha.item() if torch.is_tensor(alpha) else alpha
    beta_val = beta.item() if torch.is_tensor(beta) else beta
    A_f, B_f, C_f = A.float(), B.float(), C.float()
    out_ref = gemm_add_ref(
        A_f,
        B_f,
        C_f,
        alpha=alpha_val,
        beta=beta_val,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
    )
    del A_f, B_f, C_f
    out_pt = gemm_add_ref(
        A, B, C, alpha=alpha_val, beta=beta_val, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx
    )
    assert out.shape == (total_m, n), (
        f"Output shape mismatch: {out.shape} vs expected ({total_m}, {n})"
    )
    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5


@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [False])
@pytest.mark.parametrize("beta_is_tensor", [False, True])
@pytest.mark.parametrize("alpha_is_tensor", [False, True])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("alpha", [1.0, 2.0])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
# @pytest.mark.parametrize("dynamic_scheduler", [False])
@pytest.mark.parametrize("B_major", ["k", "n"])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1024, 1504])
@pytest.mark.parametrize("k", [512, 768])
@pytest.mark.parametrize("num_groups", [2, 4])
def test_gemm_add_inplace_varlen_m(
    num_groups,
    k,
    n,
    input_dtype,
    B_major,
    dynamic_scheduler,
    alpha,
    beta,
    alpha_is_tensor,
    beta_is_tensor,
    gather_A,
):
    """Test in-place GEMM with addition and variable length M dimension: out = alpha * A @ B + beta * out."""
    device = "cuda"
    torch.random.manual_seed(42)
    seq_lens = torch.randint(100, 500, (num_groups,), device=device)
    total_m = seq_lens.sum().item()
    # Create cumulative sequence lengths (num_groups + 1)
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A)
    B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype) / math.sqrt(k)
    out = torch.randn((total_m, n), device=device, dtype=input_dtype)
    if B_major == "k":
        B = B.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    if alpha_is_tensor:
        alpha = torch.tensor(alpha, device=device, dtype=torch.float32)
    if beta_is_tensor:
        beta = torch.tensor(beta, device=device, dtype=torch.float32)
    # Save original out for reference computation
    out_og = out.clone()
    gemm_add_inplace(
        A,
        B,
        out,
        alpha=alpha,
        beta=beta,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    alpha_val = alpha.item() if torch.is_tensor(alpha) else alpha
    beta_val = beta.item() if torch.is_tensor(beta) else beta
    A_f, B_f, out_og_f = A.float(), B.float(), out_og.float()
    out_ref = gemm_add_ref(
        A_f,
        B_f,
        out_og_f,
        out=None,
        alpha=alpha_val,
        beta=beta_val,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
    )
    del A_f, B_f, out_og_f
    out_pt = gemm_add_ref(
        A,
        B,
        out_og,
        out=None,
        alpha=alpha_val,
        beta=beta_val,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
    )
    assert out.shape == (total_m, n), (
        f"Output shape mismatch: {out.shape} vs expected ({total_m}, {n})"
    )
    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-4


@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [False])
@pytest.mark.parametrize("activation", [None, "relu", "gelu_tanh_approx"])
# @pytest.mark.parametrize("activation", [None])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
# @pytest.mark.parametrize("dynamic_scheduler", [False])
@pytest.mark.parametrize("B_major", ["k", "n"])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1024, 1504])
@pytest.mark.parametrize("k", [512, 768])
@pytest.mark.parametrize("num_groups", [2, 4])
def test_gemm_act_varlen_m(
    num_groups,
    k,
    n,
    input_dtype,
    B_major,
    dynamic_scheduler,
    activation,
    gather_A,
):
    """Test GEMM with activation and variable length M dimension."""
    device = "cuda"
    torch.random.manual_seed(42)
    seq_lens = torch.randint(100, 500, (num_groups,), device=device)
    total_m = seq_lens.sum().item()
    # Create cumulative sequence lengths (num_groups + 1)
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A)
    B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype) / math.sqrt(k)
    C = torch.randn((total_m, n), device=device, dtype=input_dtype) * 0.1
    if B_major == "k":
        B = B.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    # Test with kernel
    preact, postact = gemm_act(
        A,
        B,
        C,
        activation=activation,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    assert preact.shape == (total_m, n)
    assert postact.shape == (total_m, n)
    # Compare with reference
    A_f, B_f, C_f = A.float(), B.float(), C.float()
    preact_ref, postact_ref = gemm_act_ref(
        A_f,
        B_f,
        C_f,
        activation=activation,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
    )
    del A_f, B_f, C_f
    preact_pt, postact_pt = gemm_act_ref(
        A, B, C, activation=activation, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx
    )
    assert (preact - preact_ref).abs().max() < 2 * (preact_pt - preact_ref).abs().max() + 1e-5
    assert (postact - postact_ref).abs().max() < 2 * (postact_pt - postact_ref).abs().max() + 1e-5


@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [False])
@pytest.mark.parametrize("activation", [None, "relu", "gelu_tanh_approx"])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
# @pytest.mark.parametrize("dynamic_scheduler", [False])
@pytest.mark.parametrize("B_major", ["k", "n"])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("colvec_reduce", [False, True])
@pytest.mark.parametrize("has_colvec_scale", [False, True])
@pytest.mark.parametrize("n", [1024, 1504])
@pytest.mark.parametrize("k", [512, 768])
@pytest.mark.parametrize("num_groups", [2, 4])
def test_gemm_dact_varlen_m(
    num_groups,
    k,
    n,
    has_colvec_scale,
    colvec_reduce,
    input_dtype,
    B_major,
    dynamic_scheduler,
    activation,
    gather_A,
):
    """Test GEMM with activation gradient and variable length M dimension."""
    device = "cuda"
    torch.random.manual_seed(42)
    seq_lens = torch.randint(100, 500, (num_groups,), device=device)
    total_m = seq_lens.sum().item()
    # Create cumulative sequence lengths (num_groups + 1)
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A)
    B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype) / math.sqrt(k)
    PreAct = torch.randn((total_m, n), device=device, dtype=input_dtype) * 0.1
    if B_major == "k":
        B = B.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    colvec_scale = torch.randn(total_m, device=device) if has_colvec_scale else None
    # Test with kernel
    dx, postact, *rest = gemm_dact(
        A,
        B,
        PreAct,
        activation=activation,
        colvec_scale=colvec_scale,
        colvec_reduce=colvec_reduce,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    if colvec_reduce:
        colvec_reduce_out = rest[0]
    assert dx.shape == (total_m, n)
    assert postact.shape == (total_m, n)
    # Compare with reference
    A_f, B_f, P_f = A.float(), B.float(), PreAct.float()
    dx_ref, postact_ref = gemm_dact_ref(
        A_f,
        B_f,
        P_f,
        activation=activation,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
    )
    del P_f
    dx_pt, postact_pt = gemm_dact_ref(
        A, B, PreAct, activation=activation, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx
    )
    if colvec_reduce:
        colvec_reduce_ref = (
            postact_ref * gemm_ref(A_f, B_f, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx)
        ).sum(dim=-1)
        colvec_reduce_pt = (
            postact_pt * gemm_ref(A, B, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx)
        ).sum(dim=-1)
    del A_f, B_f
    if has_colvec_scale:
        dx_ref *= colvec_scale.float()[:, None]
        postact_ref *= colvec_scale.float()[:, None]
        dx_pt *= colvec_scale[:, None]
        postact_pt *= colvec_scale[:, None]
    assert (dx - dx_ref).abs().max() < 2 * (dx_pt - dx_ref).abs().max() + 1e-5
    assert (postact - postact_ref).abs().max() < 2 * (postact_pt - postact_ref).abs().max() + 1e-5
    if colvec_reduce:
        assert (colvec_reduce_out - colvec_reduce_ref).abs().max() < 2 * (
            colvec_reduce_pt - colvec_reduce_ref
        ).abs().max() + 1e-5


@pytest.mark.parametrize("pre_allocate_out", [False, True])
@pytest.mark.parametrize("gather_A", [False, True])
@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
@pytest.mark.parametrize("B_major", ["k", "n"])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("n", [1024, 1504])
@pytest.mark.parametrize("k", [512, 768])
@pytest.mark.parametrize("num_groups", [2, 4])
def test_gemm_gated_varlen_m(
    num_groups,
    k,
    n,
    has_bias,
    input_dtype,
    B_major,
    dynamic_scheduler,
    activation,
    gather_A,
    pre_allocate_out,
):
    """Test GEMM with gated activation and variable length M dimension."""
    device = "cuda"
    torch.random.manual_seed(42)
    seq_lens = torch.randint(50, 300, (num_groups,), device="cpu")
    total_m = seq_lens.sum().item()
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32), seq_lens.cumsum(0).to(torch.int32)]
    )
    cu_seqlens_m = cu_seqlens_m.to(device)
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A)
    B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype) / math.sqrt(k)
    C = torch.randn((total_m, n), device=device, dtype=input_dtype) * 0.1
    bias = torch.randn(num_groups, n, device=device) if has_bias else None
    if B_major == "k":
        B = B.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    if pre_allocate_out:
        preact_buf = torch.empty((total_m, n), device=device, dtype=input_dtype)
        postact_buf = torch.empty((total_m, n // 2), device=device, dtype=input_dtype)
    else:
        preact_buf, postact_buf = None, None
    # Test with kernel
    preact, postact = gemm_gated(
        A,
        B,
        C,
        bias=bias,
        activation=activation,
        preact_out=preact_buf,
        postact_out=postact_buf,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    if pre_allocate_out:
        assert_aliased(preact, preact_buf)
        assert_aliased(postact, postact_buf)
    assert preact.shape == (total_m, n)
    assert postact.shape == (total_m, n // 2)
    # Compare with reference
    A_f, B_f, C_f = A.float(), B.float(), C.float()
    preact_ref, postact_ref = gemm_gated_ref(
        A_f,
        B_f,
        C_f,
        bias=bias,
        activation=activation,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
    )
    del A_f, B_f, C_f
    preact_pt, postact_pt = gemm_gated_ref(
        A, B, C, bias=bias, activation=activation, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx
    )
    assert (preact - preact_ref).abs().max() < 2 * (preact_pt - preact_ref).abs().max() + 1e-5
    assert (postact - postact_ref).abs().max() < 2 * (postact_pt - postact_ref).abs().max() + 1e-5


@pytest.mark.parametrize("pre_allocate_out", [False, True])
@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [False])
@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
# @pytest.mark.parametrize("dynamic_scheduler", [False])
@pytest.mark.parametrize("B_major", ["k", "n"])
# @pytest.mark.parametrize("B_major", ["k"])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("colvec_reduce", [False, True])
@pytest.mark.parametrize("has_colvec_scale", [False, True])
# @pytest.mark.parametrize("has_colvec_scale", [True])
@pytest.mark.parametrize("n", [1024, 1504])
@pytest.mark.parametrize("k", [512, 768])
# @pytest.mark.parametrize("n", [1024])
# @pytest.mark.parametrize("k", [512])
@pytest.mark.parametrize("num_groups", [2, 4])
# @pytest.mark.parametrize("num_groups", [2])
def test_gemm_dgated_varlen_m(
    num_groups,
    k,
    n,
    has_colvec_scale,
    colvec_reduce,
    input_dtype,
    B_major,
    dynamic_scheduler,
    activation,
    gather_A,
    pre_allocate_out,
):
    """Test GEMM with gated activation gradient and variable length M dimension."""
    device = "cuda"
    torch.random.manual_seed(42)
    seq_lens = torch.randint(50, 300, (num_groups,), device="cpu")
    total_m = seq_lens.sum().item()
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32), seq_lens.cumsum(0).to(torch.int32)]
    )
    cu_seqlens_m = cu_seqlens_m.to(device)
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A)
    B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype) / math.sqrt(k)
    PreAct = torch.randn((total_m, 2 * n), device=device, dtype=input_dtype) * 0.1
    if B_major == "k":
        B = B.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    colvec_scale = torch.randn(total_m, device=device) if has_colvec_scale else None
    if pre_allocate_out:
        dx_buf = torch.empty((total_m, 2 * n), device=device, dtype=input_dtype)
        postact_buf = torch.empty((total_m, n), device=device, dtype=input_dtype)
    else:
        dx_buf, postact_buf = None, None
    # Test with kernel
    dx, postact, *rest = gemm_dgated(
        A,
        B,
        PreAct,
        colvec_scale=colvec_scale,
        activation=activation,
        dx_out=dx_buf,
        postact_out=postact_buf,
        colvec_reduce=colvec_reduce,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    if pre_allocate_out:
        assert_aliased(dx, dx_buf)
        assert_aliased(postact, postact_buf)
    if colvec_reduce:
        colvec_reduce_out = rest[0]
    assert dx.shape == (total_m, 2 * n)
    assert postact.shape == (total_m, n)
    # Compare with reference
    A_f, B_f, P_f = A.float(), B.float(), PreAct.float()
    dx_ref, postact_ref = gemm_dgated_ref(
        A_f,
        B_f,
        P_f,
        activation=activation,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
    )
    del P_f
    dx_pt, postact_pt = gemm_dgated_ref(
        A, B, PreAct, activation=activation, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx
    )
    if colvec_reduce:
        colvec_reduce_ref = (
            postact_ref * gemm_ref(A_f, B_f, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx)
        ).sum(dim=-1)
        colvec_reduce_pt = (
            postact_pt * gemm_ref(A, B, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx)
        ).sum(dim=-1)
    del A_f, B_f
    if has_colvec_scale:
        dx_ref *= colvec_scale.float()[:, None]
        postact_ref *= colvec_scale.float()[:, None]
        dx_pt *= colvec_scale[:, None]
        postact_pt *= colvec_scale[:, None]
    assert (dx - dx_ref).abs().max() < 2 * (dx_pt - dx_ref).abs().max() + 1e-5
    assert (postact - postact_ref).abs().max() < 2 * (postact_pt - postact_ref).abs().max() + 1e-5
    if colvec_reduce:
        assert (colvec_reduce_out - colvec_reduce_ref).abs().max() < 2 * (
            colvec_reduce_pt - colvec_reduce_ref
        ).abs().max() + 1e-5


@pytest.mark.parametrize("pre_allocate_out", [False, True])
@pytest.mark.parametrize("gather_A", [False, True])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1504])
@pytest.mark.parametrize("k", [736])
@pytest.mark.parametrize("num_groups", [3])
def test_gemm_varlen_m_concat(
    num_groups, k, n, input_dtype, has_bias, dynamic_scheduler, gather_A, pre_allocate_out
):
    """Test GEMM varlen_m with concat_layout=("B",) for MoE forward/backward."""
    device = "cuda"
    torch.random.manual_seed(0)
    seq_lens = torch.randint(100, 200, (num_groups,), device=device)
    total_m = seq_lens.sum().item()
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A)
    B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype) / math.sqrt(k)
    bias = torch.randn(num_groups, n, device=device) if has_bias else None
    concat = ("B",)
    out_buf = (
        torch.empty((total_m, n), device=device, dtype=input_dtype) if pre_allocate_out else None
    )
    out = gemm(
        A,
        B,
        out=out_buf,
        bias=bias,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
        concat_layout=concat,
    )
    if pre_allocate_out:
        assert_aliased(out, out_buf)
    out_ref = gemm_ref(
        A.float(),
        B.float(),
        bias=bias,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        concat_layout=concat,
    )
    out_pt = gemm_ref(A, B, bias=bias, cu_seqlens_m=cu_seqlens_m, A_idx=A_idx, concat_layout=concat)
    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5


@pytest.mark.parametrize("pre_allocate_out", [False, True])
@pytest.mark.parametrize("gather_A", [False, True])
@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1504])
@pytest.mark.parametrize("k", [736])
@pytest.mark.parametrize("num_groups", [3])
def test_gemm_gated_varlen_m_concat(
    num_groups,
    k,
    n,
    input_dtype,
    has_bias,
    dynamic_scheduler,
    activation,
    gather_A,
    pre_allocate_out,
):
    """Test gated GEMM varlen_m with concat_layout=("B",) for MoE forward."""
    device = "cuda"
    torch.random.manual_seed(0)
    seq_lens = torch.randint(100, 200, (num_groups,), device=device)
    total_m = seq_lens.sum().item()
    cu_seqlens_m = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(total_m, k, device, input_dtype, gather_A)
    B = torch.randn((num_groups, k, n), device=device, dtype=input_dtype) / math.sqrt(k)
    bias = torch.randn(num_groups, n, device=device) if has_bias else None
    concat = ("B",)
    if pre_allocate_out:
        preact_buf = torch.empty((total_m, n), device=device, dtype=input_dtype)
        postact_buf = torch.empty((total_m, n // 2), device=device, dtype=input_dtype)
    else:
        preact_buf, postact_buf = None, None
    preact, postact = gemm_gated(
        A,
        B,
        bias=bias,
        activation=activation,
        preact_out=preact_buf,
        postact_out=postact_buf,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
        concat_layout=concat,
    )
    if pre_allocate_out:
        assert_aliased(preact, preact_buf)
        assert_aliased(postact, postact_buf)
    preact_ref, postact_ref = gemm_gated_ref(
        A.float(),
        B.float(),
        bias=bias,
        activation=activation,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        concat_layout=concat,
    )
    preact_pt, postact_pt = gemm_gated_ref(
        A,
        B,
        bias=bias,
        activation=activation,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=A_idx,
        concat_layout=concat,
    )
    assert (preact - preact_ref).abs().max() < 2 * (preact_pt - preact_ref).abs().max() + 1e-5
    assert (postact - postact_ref).abs().max() < 2 * (postact_pt - postact_ref).abs().max() + 1e-5


# ---- Empty-input tests for varlen_m. total_m=0 is the FSDP-style empty shard:
# the cu_seqlens are all zero, so the (total_m, N) output has zero rows.
def _zero_cu_seqlens(L, device="cuda"):
    return torch.zeros(L + 1, dtype=torch.int32, device=device)


def _make_cu_seqlens(L, total_m, device="cuda"):
    cu = _zero_cu_seqlens(L, device)
    if total_m > 0:
        per = total_m // L
        cu[1:] = torch.arange(per, total_m + 1, per, dtype=torch.int32, device=device)
    return cu


@pytest.mark.parametrize("zero_dim", ["total_m", "N", "K"])
def test_gemm_varlen_m_empty(zero_dim):
    L, total_m, K, N = 4, 4096, 4096, 4096
    if zero_dim == "total_m":
        total_m = 0
    if zero_dim == "N":
        N = 0
    if zero_dim == "K":
        K = 0
    cu_seqlens_m = _make_cu_seqlens(L, total_m)
    A = torch.randn(total_m, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(L, K, N, device="cuda", dtype=torch.bfloat16)
    out = gemm(A, B, cu_seqlens_m=cu_seqlens_m, tuned=False)
    assert out.shape == (total_m, N)
    if K == 0:
        assert torch.all(out == 0)


@pytest.mark.parametrize("zero_dim", ["total_m", "N", "K"])
def test_gemm_add_varlen_m_empty(zero_dim):
    L, total_m, K, N = 4, 4096, 4096, 4096
    if zero_dim == "total_m":
        total_m = 0
    if zero_dim == "N":
        N = 0
    if zero_dim == "K":
        K = 0
    cu_seqlens_m = _make_cu_seqlens(L, total_m)
    A = torch.randn(total_m, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(L, K, N, device="cuda", dtype=torch.bfloat16)
    C = torch.randn(total_m, N, device="cuda", dtype=torch.bfloat16)
    out = gemm_add(A, B, C, cu_seqlens_m=cu_seqlens_m, tuned=False)
    assert out.shape == (total_m, N)
    if K == 0:
        assert torch.equal(out, C)


@pytest.mark.parametrize("zero_dim", ["total_m", "N", "K"])
def test_gemm_act_varlen_m_empty(zero_dim):
    L, total_m, K, N = 4, 4096, 4096, 4096
    if zero_dim == "total_m":
        total_m = 0
    if zero_dim == "N":
        N = 0
    if zero_dim == "K":
        K = 0
    cu_seqlens_m = _make_cu_seqlens(L, total_m)
    A = torch.randn(total_m, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(L, K, N, device="cuda", dtype=torch.bfloat16)
    preact, postact = gemm_act(A, B, activation="relu", cu_seqlens_m=cu_seqlens_m, tuned=False)
    assert preact.shape == (total_m, N)
    assert postact.shape == (total_m, N)


@pytest.mark.parametrize("zero_dim", ["total_m", "N", "K"])
def test_gemm_dact_varlen_m_empty(zero_dim):
    L, total_m, K, N = 4, 4096, 4096, 4096
    if zero_dim == "total_m":
        total_m = 0
    if zero_dim == "N":
        N = 0
    if zero_dim == "K":
        K = 0
    cu_seqlens_m = _make_cu_seqlens(L, total_m)
    A = torch.randn(total_m, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(L, K, N, device="cuda", dtype=torch.bfloat16)
    PreAct = torch.randn(total_m, N, device="cuda", dtype=torch.bfloat16)
    out = gemm_dact(A, B, PreAct, activation="relu", cu_seqlens_m=cu_seqlens_m, tuned=False)
    dx, postact = out[0], out[1]
    assert dx.shape == (total_m, N)
    assert postact.shape == (total_m, N)


def test_gemm_varlen_m_add_to_output_direct():
    """Direct linear(..., add_to_output=True) with varlen_m (TMA reduce-add + ragged D)."""
    device = "cuda"
    torch.random.manual_seed(101)
    seqlens = [100, 0, 260, 150]
    total_m, n, k = sum(seqlens), 512, 256
    cu = torch.tensor([0, 100, 100, 360, 510], dtype=torch.int32, device=device)
    A = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B = torch.randn((len(seqlens), n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    D_init = torch.randn((total_m, n), device=device, dtype=torch.bfloat16) * 0.5
    D = D_init.clone()
    linear(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
        ),
        cu_seqlens_m=cu,
        add_to_output=True,
    )
    ref = gemm_add_ref(A.float(), B.mT.float(), D_init.float(), cu_seqlens_m=cu)
    pt = gemm_add_ref(A, B.mT, D_init, cu_seqlens_m=cu)
    assert (D - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-4


@pytest.mark.parametrize("num_groups", [4, 40])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
def test_gemm_varlen_m_batch_idx_permute(num_groups, dynamic_scheduler):
    """VarlenMTileScheduler with batch_idx_permute (small and >32-batch multi-window scans + empty)."""
    device = "cuda"
    torch.random.manual_seed(105 + num_groups)
    if num_groups == 4:
        seq_lens = torch.tensor([150, 0, 260, 100], dtype=torch.int32, device=device)
        perm = torch.tensor([1, 3, 0, 2], dtype=torch.int32, device=device)
    else:
        seq_lens = torch.randint(0, 200, (num_groups,), dtype=torch.int32, device=device)
        seq_lens[::7] = 0  # sprinkle empty sequences across multiple 32-lane scan windows
        perm = torch.randperm(num_groups, dtype=torch.int32, device=device)
        perm = torch.stack((torch.zeros_like(perm), perm), dim=1)[:, 1]
    total_m = int(seq_lens.sum().item())
    n, k = 384, 256
    cu = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B = torch.randn((num_groups, k, n), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    out = gemm(
        A,
        B,
        cu_seqlens_m=cu,
        batch_idx_permute=perm,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    ref = gemm_ref(A.float(), B.float(), cu_seqlens_m=cu)
    pt = gemm_ref(A, B, cu_seqlens_m=cu)
    assert (out - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-4

    # Warm plan must not skip shape validation when a shortened batch_idx_permute is passed.
    if num_groups == 4 and not dynamic_scheduler:
        with pytest.raises(ValueError, match="batch_idx_permute"):
            gemm(
                A,
                B,
                out=out,
                config=GemmConfig(
                    tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
                ),
                cu_seqlens_m=cu,
                batch_idx_permute=perm[:-1],
            )


def test_gemm_varlen_m_gather_dynamic_persistent():
    """gather_A + is_dynamic_persistent=True must be valid and accurate on both SM90 and SM100."""
    from quack.gemm_config import GemmConfig
    from quack.gemm_runtime.autotune import config_valid

    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=(cap == 9),
        is_dynamic_persistent=True,
        device_capacity=cap,
    )
    assert config_valid(cfg, device_capacity=cap, gather_A=True, varlen_m=True)
    torch.random.manual_seed(102)
    cu = torch.tensor([0, 100, 0 + 100, 310], dtype=torch.int32, device=device)
    total_m, n, k = 310, 512, 256
    A, A_idx = generate_A_with_gather(total_m, k, device, torch.bfloat16, gather_A=True)
    A = A / math.sqrt(k)
    B = torch.randn((3, k, n), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    out = gemm(A, B, cu_seqlens_m=cu, A_idx=A_idx, config=cfg, tuned=False)
    ref = gemm_ref(A.float(), B.float(), cu_seqlens_m=cu, A_idx=A_idx)
    pt = gemm_ref(A, B, cu_seqlens_m=cu, A_idx=A_idx)
    assert (out - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-5


def test_gemm_varlen_m_residual_layout():
    """Ragged residual loads require a strided M axis, even without a reduction sink."""
    torch.manual_seed(42)
    m, n, k = 256, 128, 64
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = a.new_empty(3, k, n).normal_() / math.sqrt(k)
    cu = torch.tensor([0, 72, 72, m], device=a.device, dtype=torch.int32)
    c = a.new_empty(n, m).normal_().T
    cfg = GemmConfig(tile_m=128, tile_n=128, cluster_m=1, pingpong=False)
    with pytest.raises(ValueError, match=r"(?i)varlen_m: c must be N-major"):
        gemm_add(a, b, c, cu_seqlens_m=cu, config=cfg)

    c = c.contiguous()
    out = gemm_add(a, b, c, cu_seqlens_m=cu, config=cfg)
    ref = gemm_add_ref(a.float(), b.float(), c.float(), cu_seqlens_m=cu)
    baseline = gemm_add_ref(a, b, c, cu_seqlens_m=cu)
    assert (out - ref).abs().max() < 2 * (baseline - ref).abs().max() + 1e-5


def test_gemm_varlen_m_call_cache_warm_replay():
    """linear._call_cache must cache varlen calls and replay with fresh pointers/seqlens."""
    from quack.gemm_interface import linear

    device = "cuda"
    torch.random.manual_seed(103)
    total_m, n, k = 300, 256, 128
    cu1 = torch.tensor([0, 100, 300], dtype=torch.int32, device=device)
    cu2 = torch.tensor([0, 210, 300], dtype=torch.int32, device=device)
    A1 = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B1 = torch.randn((2, k, n), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    A2 = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B2 = torch.randn((2, k, n), device=device, dtype=torch.bfloat16) / math.sqrt(k)

    linear._call_cache.clear()
    out1 = gemm(A1, B1, cu_seqlens_m=cu1, tuned=False)
    assert len(linear._call_cache) == 1
    out2 = gemm(A2, B2, cu_seqlens_m=cu2, tuned=False)
    assert len(linear._call_cache) == 1

    ref1 = gemm_ref(A1.float(), B1.float(), cu_seqlens_m=cu1)
    pt1 = gemm_ref(A1, B1, cu_seqlens_m=cu1)
    ref2 = gemm_ref(A2.float(), B2.float(), cu_seqlens_m=cu2)
    pt2 = gemm_ref(A2, B2, cu_seqlens_m=cu2)
    assert (out1 - ref1).abs().max() < 2 * (pt1 - ref1).abs().max() + 1e-5
    assert (out2 - ref2).abs().max() < 2 * (pt2 - ref2).abs().max() + 1e-5


@pytest.mark.parametrize("gather_A", [False, True])
def test_gemm_rms_and_norm_act_varlen_m(gather_A):
    """gemm_rms and gemm_norm_act wrappers with cu_seqlens_m (+ gather_A)."""
    from quack.gemm_interface import gemm_norm_act, gemm_rms

    device = "cuda"
    torch.random.manual_seed(104)
    seqlens = [150, 0, 210]
    total_m, k, n = sum(seqlens), 256, 512
    L = len(seqlens)
    cu = torch.tensor([0, 150, 150, 360], dtype=torch.int32, device=device)
    A, A_idx = generate_A_with_gather(total_m, k, device, torch.bfloat16, gather_A=gather_A)
    A = A / math.sqrt(k)
    B = torch.randn((L, k, n), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    C = torch.randn((total_m, n), device=device, dtype=torch.bfloat16) * 0.2
    w = torch.randn((L, n), device=device, dtype=torch.float32) * 0.5 + 1.0

    D_rms, rstd = gemm_rms(A, B, C=C, norm_weight=w, cu_seqlens_m=cu, A_idx=A_idx, tuned=False)
    raw_ref = gemm_add_ref(A.float(), B.float(), C.float(), cu_seqlens_m=cu, A_idx=A_idx)
    rstd_ref = torch.rsqrt(raw_ref.square().mean(dim=-1) + 1e-6)
    w_exp = torch.cat([w[i].expand(s, -1) for i, s in enumerate(seqlens)])
    assert (D_rms.float() - raw_ref * w_exp).abs().max() < 5e-2
    torch.testing.assert_close(rstd, rstd_ref, atol=2e-2, rtol=2e-2)

    preact, postact = gemm_norm_act(
        A,
        B,
        rstd=rstd,
        C=C,
        activation="silu",
        store_preact=True,
        cu_seqlens_m=cu,
        A_idx=A_idx,
        tuned=False,
    )
    pre_ref = raw_ref * rstd_ref[:, None]
    post_ref = torch.nn.functional.silu(pre_ref)
    assert (preact.float() - pre_ref).abs().max() < 5e-2
    assert (postact.float() - post_ref).abs().max() < 5e-2


@pytest.mark.parametrize("mode_name", ["SERIAL", "PARALLEL"])
@pytest.mark.parametrize("cluster_m", [1, 2])
def test_gemm_varlen_m_split_k(mode_name, cluster_m):
    """split_k > 1 under varlen_m (SERIAL/PARALLEL, 1-CTA and 2-CTA clusters, ragged + empty + perm)."""
    from quack.gemm_config import GemmConfig, SplitKMode

    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    if cap == 12 and cluster_m > 1:
        pytest.skip("SM120 does not support cluster_m > 1")
    mode = getattr(SplitKMode, mode_name)
    torch.random.manual_seed(106 + cluster_m)
    # 100 < 128 tests OOB peer CTA under cluster_m=2 (must not collide with next sequence's sem/ws)
    seqlens = [100, 0, 260, 150]
    total_m, n, k = sum(seqlens), 256, 1024
    L = len(seqlens)
    cu = torch.tensor([0, 100, 100, 360, 510], dtype=torch.int32, device=device)
    perm = torch.tensor([2, 1, 3, 0], dtype=torch.int32, device=device)
    A = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B = torch.randn((L, k, n), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    C = torch.randn((total_m, n), device=device, dtype=torch.bfloat16) * 0.2
    bias = torch.randn((L, n), device=device, dtype=torch.float32) * 0.1
    cfg = GemmConfig(
        tile_m=256 if (cap in (10, 11) and cluster_m == 2) else 128,
        tile_n=128,
        cluster_m=cluster_m,
        cluster_n=1,
        pingpong=(cap == 9),
        is_dynamic_persistent=(cap >= 10),
        device_capacity=cap,
    )
    out = gemm(
        A,
        B,
        bias=bias,
        cu_seqlens_m=cu,
        batch_idx_permute=perm,
        split_k=4,
        split_k_mode=mode,
        config=cfg,
        tuned=False,
    )
    ref = gemm_ref(A.float(), B.float(), bias=bias, cu_seqlens_m=cu)
    pt = gemm_ref(A, B, bias=bias, cu_seqlens_m=cu)
    assert (out - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-4

    out_add = gemm_add(
        A,
        B,
        C,
        bias=bias,
        cu_seqlens_m=cu,
        split_k=4,
        split_k_mode=mode,
        config=cfg,
        tuned=False,
    )
    ref_add = gemm_add_ref(A.float(), B.float(), C.float(), bias=bias, cu_seqlens_m=cu)
    pt_add = gemm_add_ref(A, B, C, bias=bias, cu_seqlens_m=cu)
    assert (out_add - ref_add).abs().max() < 2 * (pt_add - ref_add).abs().max() + 1e-4

    from dataclasses import replace
    from quack.epilogue.library import linear

    d = torch.empty_like(out)
    args = dict(c=C, bias=bias, cu_seqlens_m=cu, out={"D": d})
    plan = linear.plan(A, B, **args, split_k_mode=mode, config=replace(cfg, split_k=4))
    assert plan.gemm_plan.split_k == 4
    plan.run(A, B, **args)
    assert (d - ref_add).abs().max() < 2 * (pt_add - ref_add).abs().max() + 1e-4


@pytest.mark.parametrize("mode_name", ["SERIAL", "PARALLEL"])
def test_gemm_varlen_m_split_k_blockscaled(mode_name):
    """Blockscaled MXFP8 varlen_m + split_k > 1 on SM100/SM120."""
    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    if cap not in (10, 11, 12) or get_compile_target_capacity()[0] < 10:
        pytest.skip("Blockscaled GEMM requires an SM100/SM110/SM120 compile target")
    import cutlass
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.blockscaled.utils import create_blockscaled_varlen_m_operands
    from quack.gemm_config import SplitKMode

    mode = getattr(SplitKMode, mode_name)
    seqlens = [100, 200, 150]
    n, k = 256, 1024
    torch.manual_seed(107)
    a_ref_dq, b_ref_dq, qa, qb, sfa, sfb, cu = create_blockscaled_varlen_m_operands(
        len(seqlens),
        0,
        n,
        k,
        32,
        cutlass.Float8E4M3FN,
        cutlass.Float8E8M0FNU,
        seqlens_m=seqlens,
        b_major="k",
    )
    B = qb.permute(2, 1, 0)
    A_op = BlockScaledOperand.from_parts(qa, sfa, "mxfp8_e4m3")
    B_op = BlockScaledOperand.from_parts(B, sfb, "mxfp8_e4m3", quant_dim=-2)
    out = gemm(A_op, B_op, cu_seqlens_m=cu, split_k=4, split_k_mode=mode, tuned=False)
    cu_list = cu.tolist()
    ref = torch.cat(
        [a_ref_dq[cu_list[i] : cu_list[i + 1]] @ b_ref_dq[i].T for i in range(len(seqlens))]
    )
    assert (out.float() - ref).abs().max().item() < 1e-2


def test_gemm_varlen_m_sfd_col():
    """Column-direction quantized output (dim=-2) under varlen_m with ragged + empty seqs.

    Scales sequence 2 by 100x and adds a large bias to verify OOB rows past a sequence end are
    zero-masked before the vertical amax reduction (no cross-sequence or bias contamination).
    """
    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    if cap not in (10, 11, 12) or get_compile_target_capacity()[0] < 10:
        pytest.skip("SFDCol requires an SM100/SM110/SM120 compile target")
    from quack.blockscaled.utils import dequant_operand, unpack_scale_blocked_to_2d

    torch.random.manual_seed(108)
    seqlens = [100, 0, 195, 50]
    total_m, n, k = sum(seqlens), 256, 256
    L = len(seqlens)
    cu = torch.tensor([0, 100, 100, 295, 345], dtype=torch.int32, device=device)
    A = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    A[100:295] *= (
        50.0  # huge seq 2 right after ragged seq 0 (rows 96..99 share a 32-row block with OOB)
    )
    B = torch.randn((L, k, n), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    bias = torch.full((L, n), 10.0, device=device, dtype=torch.float32)
    bias[0] = 0.0  # small output on seq 0; non-zero bias on seq 2/3
    out_op = gemm(
        A, B, bias=bias, out_dtype=QuantizedOut("mxfp8_e4m3", dim=-2), cu_seqlens_m=cu, tuned=False
    )
    assert out_op.qdata.shape == (total_m, n)
    assert out_op.quant_dim == -2
    q_f32 = dequant_operand(out_op.qdata, out_op.format)
    ref = gemm_ref(A.float(), B.float(), bias=bias, cu_seqlens_m=cu)
    # Verify every sequence independently using its tile-aligned padded rm_k region
    cu_list = cu.tolist()
    for b in range(L):
        s, e = cu_list[b], cu_list[b + 1]
        if s == e:
            continue
        m_b = e - s
        rm_k_off = s // 128 + b
        rm_k_cnt = (m_b + 127) // 128
        sf_b = out_op.scale[:, :, rm_k_off : rm_k_off + rm_k_cnt]  # (1, rn, rm_k_b, 32, 4, 4)
        sf_2d = unpack_scale_blocked_to_2d(sf_b, n, rm_k_cnt * 4)[0].float()  # (N, rm_k_b * 4)
        sf_rows = sf_2d.T.repeat_interleave(32, dim=0)[:m_b]  # (m_b, N)
        dq_b = q_f32[s:e] * sf_rows
        ref_b = ref[s:e]
        assert (dq_b - ref_b).abs().max() < 0.1 * ref_b.abs().max() + 1e-2


def test_gemm_varlen_m_dynamic_semaphore_reuse():
    """VarlenMTileScheduler DYNAMIC auto-resets tile_count_semaphore back to 0 without host memset.

    Reuses one pre-zeroed 1-element semaphore across W==0, 0<W<P, W>P (crossing 31/32 batch
    window + trailing empties + batch_idx_permute), split_k>1 + cluster_M=2, and CUDA graph
    replays, checking both numerical correctness on NaN-prefilled outputs and sem == 0.
    """
    device = "cuda"
    if get_device_capacity(torch.device(device))[0] != 9:
        pytest.skip("SM90 dynamic-persistent semaphore path only")

    sem = torch.zeros(1, dtype=torch.int32, device=device)

    def _run_and_check(
        seqlens,
        n,
        k,
        *,
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        pingpong=False,
        split_k=1,
        permute=False,
        repeats=2,
        seed=300,
    ):
        torch.manual_seed(seed)
        L = len(seqlens)
        cu = torch.tensor(
            [0] + list(torch.tensor(seqlens).cumsum(0).tolist()),
            dtype=torch.int32,
            device=device,
        )
        total_m = sum(seqlens)
        perm = torch.randperm(L, dtype=torch.int32, device=device) if permute else None
        for r in range(repeats):
            A = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
            B = torch.randn((L, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
            D = torch.full((total_m, n), float("nan"), device=device, dtype=torch.bfloat16)
            plan = linear.plan(
                A,
                B.mT,
                out={"D": D},
                config=GemmConfig(
                    tile_m=tile_m,
                    tile_n=tile_n,
                    cluster_m=cluster_m,
                    pingpong=pingpong,
                    is_dynamic_persistent=True,
                ),
                cu_seqlens_m=cu,
                batch_idx_permute=perm,
                split_k=split_k,
            )
            plan.run(
                A,
                B.mT,
                out={"D": D},
                cu_seqlens_m=cu,
                batch_idx_permute=perm,
                tile_count_semaphore=sem,
            )
            assert sem.item() == 0, f"sem not reset to 0 after repeat {r}: got {sem.item()}"
            if total_m > 0:
                ref = gemm_ref(A.float(), B.float().mT, cu_seqlens_m=cu)
                pt = gemm_ref(A, B.mT, cu_seqlens_m=cu)
                assert torch.isfinite(D).all()
                assert (D - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-4

    # 1. W == 0 (all-empty sequences, both empty storage and non-empty padded storage)
    _run_and_check([0, 0, 0], n=128, k=128, repeats=2, seed=301)
    cu_zero = torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=device)
    A_pad = torch.randn((128, 128), device=device, dtype=torch.bfloat16)
    B_pad = torch.randn((3, 128, 128), device=device, dtype=torch.bfloat16)
    D_pad = torch.full((128, 128), float("nan"), device=device, dtype=torch.bfloat16)
    plan = linear.plan(
        A_pad,
        B_pad.mT,
        out={"D": D_pad},
        config=GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=True
        ),
        cu_seqlens_m=cu_zero,
    )
    plan.run(A_pad, B_pad.mT, out={"D": D_pad}, cu_seqlens_m=cu_zero, tile_count_semaphore=sem)
    assert sem.item() == 0

    # 2. 0 < W < P (2 tiles < P persistent clusters) and exact W == P (L=1 -> total_clusters_max == W)
    _run_and_check([64, 0, 80], n=128, k=256, repeats=3, seed=302)
    _run_and_check([128], n=512, k=256, repeats=3, seed=308)

    # 3. W > P across 31/32 batch window boundary + trailing empty groups (unpermuted & permuted)
    seqlens_many = [130 if i % 3 != 0 else 0 for i in range(34)] + [0, 0]
    _run_and_check(seqlens_many, n=1024, k=256, pingpong=True, repeats=2, seed=303)
    _run_and_check(seqlens_many, n=1024, k=256, pingpong=True, permute=True, repeats=2, seed=304)

    # 4. split_k > 1 + cluster_M = 2 (both W < P and W > P)
    _run_and_check([100, 0, 140], n=128, k=512, cluster_m=2, split_k=4, repeats=2, seed=305)
    _run_and_check(
        [260, 0, 390, 270, 520], n=1024, k=512, cluster_m=2, split_k=4, repeats=2, seed=306
    )

    # 5. CUDA graph capture + 3 replays with W > P (256 tiles > 132 H100 SMs) so replays
    # exercise actual dynamic work stealing on outputs with NO memset on sem inside the graph.
    torch.manual_seed(307)
    seqlens_g = [512, 0, 1024, 512]
    total_m, n, k, L = sum(seqlens_g), 2048, 256, len(seqlens_g)
    cu_g = torch.tensor([0, 512, 512, 1536, 2048], dtype=torch.int32, device=device)
    A_g = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B_g = torch.randn((L, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    D_g = torch.full((total_m, n), float("nan"), device=device, dtype=torch.bfloat16)
    # Warmup compile before capture
    plan = linear.plan(
        A_g,
        B_g.mT,
        out={"D": D_g},
        config=GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=True, is_dynamic_persistent=True
        ),
        cu_seqlens_m=cu_g,
    )
    plan.run(A_g, B_g.mT, out={"D": D_g}, cu_seqlens_m=cu_g, tile_count_semaphore=sem)
    assert sem.item() == 0
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        plan.run(A_g, B_g.mT, out={"D": D_g}, cu_seqlens_m=cu_g, tile_count_semaphore=sem)
    for r in range(3):
        A_g.copy_(torch.randn_like(A_g) / math.sqrt(k))
        B_g.copy_(torch.randn_like(B_g) / math.sqrt(k))
        D_g.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert sem.item() == 0, f"sem not reset after graph replay {r}: got {sem.item()}"
        ref = gemm_ref(A_g.float(), B_g.float().mT, cu_seqlens_m=cu_g)
        pt = gemm_ref(A_g, B_g.mT, cu_seqlens_m=cu_g)
        assert torch.isfinite(D_g).all()
        assert (D_g - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-4


def _overhang_colvec_fn(acc):
    return {"D": acc, "rowsum": acc}


def _overhang_mfold_fn(acc):
    return {"D": acc, "colsum": acc, "totalsum": acc}


@pytest.mark.parametrize("cluster_m", [1, 2])
def test_gemm_varlen_m_tma_a_overhang_and_mfold_zero_fill(cluster_m):
    """Plain 2D TMA A on SM90 must not leak next-sequence NaNs into D/ColVecReduce,
    while active M-fold sinks (RowVecReduce / ScalarReduce) must still zero-fill OOB A rows."""
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.ops import ColVecReduce, RowVecReduce, ScalarReduce

    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    if cluster_m > 1 and cap not in (9, 10, 11):
        pytest.skip("cluster_m > 1 requires SM90/SM100/SM110")

    torch.manual_seed(414)
    # seq 0 has 100 rows (< 128 partial tile, and odd tile count = 1 so cluster_m=2 CTA 1 is
    # entirely past seq 0's end and reads rows [128, 256) inside seq 1). Seq 1 is poisoned with NaNs.
    seqlens = [100, 180, 64]
    total_m, k, n = sum(seqlens), 256, 384
    cu = torch.tensor([0, 100, 280, 344], device=device, dtype=torch.int32)
    a = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    a[100:280] = float("nan")
    b = torch.randn((len(seqlens), k, n), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    c = torch.randn((total_m, n), device=device, dtype=torch.bfloat16) * 0.25
    tile_m = 256 if (cluster_m == 2 and cap in (10, 11)) else 128
    cfg = GemmConfig(tile_m=tile_m, tile_n=192, cluster_m=cluster_m, pingpong=False)

    # 1. No M-fold sink: gemm and gemm_add on seq 0 and seq 2 must stay finite and accurate
    # even when seq 0's TMA A load box overhangs into seq 1's NaN rows.
    out = gemm(a, b, cu_seqlens_m=cu, config=cfg, tuned=False)
    out_add = gemm_add(a, b, c, cu_seqlens_m=cu, config=cfg, tuned=False)
    ref0 = a[:100].float() @ b[0].float()
    pt0 = (a[:100] @ b[0]).float()
    ref2 = a[280:].float() @ b[2].float()
    pt2 = (a[280:] @ b[2]).float()
    assert torch.isfinite(out[:100]).all() and torch.isfinite(out[280:]).all()
    assert (out[:100].float() - ref0).abs().max() < 2 * (pt0 - ref0).abs().max() + 1e-5
    assert (out[280:].float() - ref2).abs().max() < 2 * (pt2 - ref2).abs().max() + 1e-5
    ref0_add = ref0 + c[:100].float()
    pt0_add = (a[:100] @ b[0] + c[:100]).float()
    assert torch.isfinite(out_add[:100]).all() and torch.isfinite(out_add[280:]).all()
    assert (out_add[:100].float() - ref0_add).abs().max() < 2 * (
        pt0_add - ref0_add
    ).abs().max() + 1e-5

    # 2. ColVecReduce (folds_n=True, folds_m=False) also stays uncorrupted on seq 0 / seq 2.
    colvec_mod = gemm_epilogue(reduces={"rowsum": ColVecReduce("rowsum")})(_overhang_colvec_fn)
    d_col = torch.empty((total_m, n), device=device, dtype=torch.bfloat16)
    rowsum_op = colvec_mod.sinks["rowsum"]
    cta_m = tile_m // 2 if (cluster_m == 2 and cap in (10, 11)) else tile_m
    rowsum_buf = torch.empty(
        rowsum_op.sink_alloc_shape((total_m,), n, cta_m, 192),
        device=device,
        dtype=torch.float32,
    )
    colvec_mod(a, b, out={"D": d_col}, config=cfg, cu_seqlens_m=cu, rowsum=rowsum_buf)
    rowsum = rowsum_op.host_finalize(rowsum_buf)
    assert torch.isfinite(rowsum[:100]).all() and torch.isfinite(rowsum[280:]).all()
    torch.testing.assert_close(rowsum[:100], ref0.sum(-1), atol=2e-2, rtol=1e-2)

    # 3. Active M-fold sinks (RowVecReduce & ScalarReduce) must zero-fill OOB A rows so seq 0's
    # reduction is not poisoned by seq 1's NaNs.
    mfold_mod = gemm_epilogue(
        reduces={
            "colsum": RowVecReduce("colsum"),
            "totalsum": ScalarReduce("totalsum"),
        }
    )(_overhang_mfold_fn)
    d_mf = torch.empty((total_m, n), device=device, dtype=torch.bfloat16)
    colsum_op = mfold_mod.sinks["colsum"]
    totalsum_op = mfold_mod.sinks["totalsum"]
    colsum_buf = torch.empty(
        colsum_op.sink_alloc_shape((total_m,), n, cta_m, 192, num_seqs=len(seqlens)),
        device=device,
        dtype=torch.float32,
    )
    totalsum_buf = torch.empty(
        totalsum_op.sink_alloc_shape((total_m,), n, cta_m, 192, num_seqs=len(seqlens)),
        device=device,
        dtype=torch.float32,
    )
    mfold_mod(
        a,
        b,
        out={"D": d_mf},
        config=cfg,
        cu_seqlens_m=cu,
        colsum=colsum_buf,
        totalsum=totalsum_buf,
    )
    colsum = colsum_op.host_finalize_varlen(colsum_buf, cu, cta_m)
    totalsum = totalsum_op.host_finalize_varlen(totalsum_buf, cu, cta_m)
    assert torch.isfinite(colsum[0]).all() and torch.isfinite(colsum[2]).all()
    assert torch.isfinite(totalsum[0]) and torch.isfinite(totalsum[2])
    torch.testing.assert_close(colsum[0], ref0.sum(0), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(colsum[2], ref2.sum(0), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(totalsum[0], ref0.sum(), atol=1.0, rtol=1e-2)
    torch.testing.assert_close(totalsum[2], ref2.sum(), atol=1.0, rtol=1e-2)


def test_sm90_varlen_m_tma_a_zero_fill_predicate():
    """Generated @gemm_epilogue kernels enable zero_fill on A iff an active folds_m op is passed;
    hand-written epilogue classes without _epi_ops_complete=True retain zero_fill=True."""
    from types import SimpleNamespace
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.ops import ColVecReduce, RowVecReduce, ScalarReduce
    from quack.gemm_kernel.tma import GemmTmaBase

    colvec_mod = gemm_epilogue(reduces={"rowsum": ColVecReduce("rowsum")})(_overhang_colvec_fn)
    mfold_mod = gemm_epilogue(
        reduces={"colsum": RowVecReduce("colsum"), "totalsum": ScalarReduce("totalsum")}
    )(_overhang_mfold_fn)

    lin_inst = object.__new__(linear._kernel_class(90))
    col_inst = object.__new__(colvec_mod._kernel_class(90))
    mf_inst = object.__new__(mfold_mod._kernel_class(90))

    assert not lin_inst._varlen_m_zero_fill_a(SimpleNamespace(c=None))
    assert not lin_inst._varlen_m_zero_fill_a(SimpleNamespace(c=object()))
    assert not col_inst._varlen_m_zero_fill_a(SimpleNamespace(rowsum=object()))
    assert not mf_inst._varlen_m_zero_fill_a(SimpleNamespace(colsum=None, totalsum=None))
    assert mf_inst._varlen_m_zero_fill_a(SimpleNamespace(colsum=object(), totalsum=None))
    assert mf_inst._varlen_m_zero_fill_a(SimpleNamespace(colsum=None, totalsum=object()))

    class HandWrittenGemm(GemmTmaBase):
        _epi_ops = ()

    hw_inst = object.__new__(HandWrittenGemm)
    assert hw_inst._varlen_m_zero_fill_a(SimpleNamespace())
