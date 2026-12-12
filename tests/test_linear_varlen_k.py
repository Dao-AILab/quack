# Copyright (C) 2025, Tri Dao.
import math
import pytest
import torch

from quack.cute_dsl_utils import get_compile_target_capacity, get_device_capacity
from quack.gemm import gemm as quack_gemm
from quack.gemm_interface import (
    gemm,
    gemm_ref,
    gemm_add,
    gemm_add_ref,
    gemm_add_inplace,
)

sm100_tma_gather_only = pytest.mark.skipif(
    not torch.cuda.is_available() or get_device_capacity(torch.device("cuda"))[0] not in (10, 11),
    reason="TMA gather tests require SM100/SM110",
)


def assert_aliased(a, b) -> None:
    """Assert two tensors share storage."""
    assert a.data_ptr() == b.data_ptr()


def generate_A_with_gather(m, total_k, device, dtype, gather_A=False):
    """Generate A matrix and optionally A_idx for gather_A case with varlen_k.

    Args:
        m: Number of rows
        total_k: Number of columns needed
        device: Device to create tensors on
        dtype: Data type of tensors
        gather_A: Whether to create gather indices

    Returns:
        A: Matrix of shape (m, larger_k) if gather_A else (m, total_k)
        A_idx: Index tensor of shape (total_k,) if gather_A else None
    """
    if gather_A:
        # Create random indices for gathering from a larger A matrix
        larger_k = total_k * 2  # Make A larger than needed
        A = torch.randn((m, larger_k), device=device, dtype=dtype)
        # Make A m-major
        A = A.T.contiguous().T
        # Create random indices to gather from A
        A_idx = torch.randperm(larger_k, device=device, dtype=torch.int32)[:total_k]
    else:
        A = torch.randn((m, total_k), device=device, dtype=dtype)
        # Make A m-major
        A = A.T.contiguous().T
        A_idx = None
    return A, A_idx


def run_lowlevel_varlen_k_gemm(
    A,
    B,
    out,
    cu_seqlens_k,
    A_idx,
    *,
    tile_M=256,
    tile_N=256,
    tile_K=None,
    cluster_M=2,
    dynamic_persistent=False,
    use_tma_gather=False,
):
    device_capacity = get_device_capacity(A.device)[0]
    tile_count_semaphore = (
        torch.zeros(1, dtype=torch.int32, device=A.device)
        if dynamic_persistent and device_capacity == 9
        else None
    )
    quack_gemm(
        A,
        B,
        out,
        C=None,
        tile_count_semaphore=tile_count_semaphore,
        tile_M=tile_M,
        tile_N=tile_N,
        tile_K=tile_K,
        cluster_M=cluster_M,
        cluster_N=1,
        persistent=True,
        is_dynamic_persistent=dynamic_persistent,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        use_tma_gather=use_tma_gather,
    )


def test_varlen_k_output_batch_count():
    a = torch.randn(256, 128, dtype=torch.bfloat16, device="cuda").T
    b = torch.randn_like(a)
    cu = torch.tensor([0, 128, 256], dtype=torch.int32, device="cuda")

    def run(count):
        out = a.new_empty((count, 128, 128))
        run_lowlevel_varlen_k_gemm(a, b, out, cu, None, tile_M=128, tile_N=128, cluster_M=1)
        return out

    ref = torch.stack([x.float() @ y.float().T for x, y in zip(a.chunk(2, 1), b.chunk(2, 1))])
    torch.testing.assert_close(run(2), ref.bfloat16(), atol=1e-2, rtol=1e-2)
    for count in (1, 3):
        with pytest.raises(ValueError, match="varlen_k D.*num_seqs=2"):
            run(count)


@sm100_tma_gather_only
@pytest.mark.parametrize("tile_cluster", [(128, 128, 1), (256, 256, 2)])
@pytest.mark.parametrize("dynamic_persistent", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1024])
@pytest.mark.parametrize("m", [2048])
def test_gemm_varlen_k_tma_gather_matches_cpasync(
    m,
    n,
    input_dtype,
    dynamic_persistent,
    tile_cluster,
):
    """Compare TMA gather vs cp.async gather for varlen_k."""
    tile_M, tile_N, cluster_M = tile_cluster
    device = "cuda"
    torch.random.manual_seed(42)
    num_groups = 4
    # Use K values divisible by tile_K (64 for bf16) to avoid partial-tile edge cases
    seq_lens = torch.randint(2, 6, (num_groups,), device="cpu") * 64
    total_k = seq_lens.sum().item()
    cu_seqlens_k = torch.cat(
        [torch.zeros(1, dtype=torch.int32), seq_lens.cumsum(0).to(torch.int32)]
    ).to(device)
    A, A_idx = generate_A_with_gather(m, total_k, device, input_dtype, gather_A=True)
    # B for quack_gemm varlen_k: 2D (n, total_k), n-major (stride(-2)==1)
    B_ref = torch.randn((total_k, n), device=device, dtype=input_dtype) / math.sqrt(
        total_k / num_groups
    )
    B = B_ref.T  # (n, total_k) with n contiguous — stride(-2)==1

    out_cpasync = torch.empty((num_groups, m, n), device=device, dtype=input_dtype)
    out_tma = torch.empty_like(out_cpasync)

    run_lowlevel_varlen_k_gemm(
        A,
        B,
        out_cpasync,
        cu_seqlens_k,
        A_idx,
        tile_M=tile_M,
        tile_N=tile_N,
        cluster_M=cluster_M,
        dynamic_persistent=dynamic_persistent,
        use_tma_gather=False,
    )
    run_lowlevel_varlen_k_gemm(
        A,
        B,
        out_tma,
        cu_seqlens_k,
        A_idx,
        tile_M=tile_M,
        tile_N=tile_N,
        cluster_M=cluster_M,
        dynamic_persistent=dynamic_persistent,
        use_tma_gather=True,
    )

    # gemm_ref expects B as (total_K, N)
    out_ref = gemm_ref(
        A.float(),
        B_ref.float(),
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
    )
    out_pt = gemm_ref(A, B_ref, cu_seqlens_k=cu_seqlens_k, A_idx=A_idx)

    assert out_tma.shape == (num_groups, m, n)
    assert (out_tma - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5
    assert (out_cpasync - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5
    torch.testing.assert_close(out_tma, out_cpasync, atol=3e-2, rtol=1e-3)


@sm100_tma_gather_only
@pytest.mark.parametrize("tile_cluster", [(128, 128, 1), (256, 256, 2)])
def test_gemm_varlen_k_tma_gather_tile_k128(tile_cluster):
    """Test TMA gather4 varlen_k with tile_K=128."""
    tile_M, tile_N, cluster_M = tile_cluster
    device = "cuda"
    input_dtype = torch.bfloat16
    m, n = 1024, 1024
    torch.random.manual_seed(42)
    num_groups = 4
    seq_lens = torch.randint(1, 4, (num_groups,), device="cpu") * 128
    total_k = seq_lens.sum().item()
    cu_seqlens_k = torch.cat(
        [torch.zeros(1, dtype=torch.int32), seq_lens.cumsum(0).to(torch.int32)]
    ).to(device)
    A, A_idx = generate_A_with_gather(m, total_k, device, input_dtype, gather_A=True)
    B_ref = torch.randn((total_k, n), device=device, dtype=input_dtype) / math.sqrt(
        total_k / num_groups
    )
    B = B_ref.T
    out_tma = torch.empty((num_groups, m, n), device=device, dtype=input_dtype)

    run_lowlevel_varlen_k_gemm(
        A,
        B,
        out_tma,
        cu_seqlens_k,
        A_idx,
        tile_M=tile_M,
        tile_N=tile_N,
        tile_K=128,
        cluster_M=cluster_M,
        use_tma_gather=True,
    )

    out_ref = gemm_ref(A.float(), B_ref.float(), cu_seqlens_k=cu_seqlens_k, A_idx=A_idx)
    out_pt = gemm_ref(A, B_ref, cu_seqlens_k=cu_seqlens_k, A_idx=A_idx)
    assert (out_tma - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5


@pytest.mark.parametrize("permute_batch", [False, True])
@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [False])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
# @pytest.mark.parametrize("dynamic_scheduler", [False])
@pytest.mark.parametrize("alpha_is_tensor", [False, True])
# @pytest.mark.parametrize("alpha_is_tensor", [False])
@pytest.mark.parametrize("alpha", [1.0, 0.93])
# @pytest.mark.parametrize("alpha", [1.0])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1024, 1504, 4096])
@pytest.mark.parametrize("m", [2048, 1064, 8192])
# @pytest.mark.parametrize("n", [1024])
# @pytest.mark.parametrize("m", [2048])
@pytest.mark.parametrize("num_groups", [2, 4])
# @pytest.mark.parametrize("num_groups", [2])
def test_gemm_varlen_k(
    num_groups,
    m,
    n,
    input_dtype,
    alpha,
    alpha_is_tensor,
    dynamic_scheduler,
    gather_A,
    permute_batch,
):
    device = "cuda"
    torch.random.manual_seed(42)
    seq_lens = torch.randint(50, 300, (num_groups,), device="cpu")
    total_k = seq_lens.sum().item()
    # Create cumulative sequence lengths (num_groups + 1)
    cu_seqlens_k = torch.cat(
        [torch.zeros(1, dtype=torch.int32), seq_lens.cumsum(0).to(torch.int32)]
    )
    cu_seqlens_k = cu_seqlens_k.to(device)
    A, A_idx = generate_A_with_gather(m, total_k, device, input_dtype, gather_A)
    avg_k = total_k / num_groups
    B = torch.randn((total_k, n), device=device, dtype=input_dtype) / math.sqrt(avg_k)
    if alpha_is_tensor:
        alpha = torch.tensor(alpha, device=device, dtype=torch.float32)
    alpha_val = alpha.item() if torch.is_tensor(alpha) else alpha
    if permute_batch:
        batch_idx_permute = torch.randperm(num_groups, device=device).to(torch.int32)
    else:
        batch_idx_permute = None
    out = gemm(
        A,
        B,
        alpha=alpha,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    assert out.shape == (num_groups, m, n)
    out_ref = gemm_ref(
        A.float(),
        B.float(),
        alpha=alpha_val,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
    )
    out_pt = gemm_ref(A, B, alpha=alpha_val, cu_seqlens_k=cu_seqlens_k, A_idx=A_idx)
    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-4


@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [False])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1024])
@pytest.mark.parametrize("m", [2048])
def test_gemm_varlen_k_with_zero_lengths(
    m,
    n,
    input_dtype,
    gather_A,
):
    device = "cuda"
    torch.random.manual_seed(42)
    seq_lens = torch.tensor([150, 64, 0, 200, 0], device="cpu", dtype=torch.int32)
    num_groups = seq_lens.shape[0]
    total_k = seq_lens.sum().item()
    cu_seqlens_k = torch.cat(
        [torch.zeros(1, dtype=torch.int32), seq_lens.cumsum(0).to(torch.int32)]
    )
    cu_seqlens_k = cu_seqlens_k.to(device)
    A, A_idx = generate_A_with_gather(m, total_k, device, input_dtype, gather_A)
    avg_k = total_k / num_groups
    B = torch.randn((total_k, n), device=device, dtype=input_dtype) / math.sqrt(avg_k)
    out = gemm(
        A,
        B,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        dynamic_scheduler=False,
        tuned=False,
    )
    assert out.shape == (num_groups, m, n)
    out_ref = gemm_ref(
        A.float(),
        B.float(),
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
    )
    out_pt = gemm_ref(A, B, cu_seqlens_k=cu_seqlens_k, A_idx=A_idx)
    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-4


@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [False])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
# @pytest.mark.parametrize("dynamic_scheduler", [False])
@pytest.mark.parametrize("C_major", ["m", "n"])
@pytest.mark.parametrize("alpha_is_tensor", [False, True])
@pytest.mark.parametrize("beta_is_tensor", [False, True])
@pytest.mark.parametrize("beta", [0.0, 1.17])
@pytest.mark.parametrize("alpha", [1.0, 0.93])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1024, 1504])
@pytest.mark.parametrize("m", [2048, 1024])
@pytest.mark.parametrize("num_groups", [2, 4])
def test_gemm_add_varlen_k(
    num_groups,
    m,
    n,
    input_dtype,
    alpha,
    beta,
    alpha_is_tensor,
    beta_is_tensor,
    C_major,
    dynamic_scheduler,
    gather_A,
):
    device = "cuda"
    torch.random.manual_seed(42)
    seq_lens = torch.randint(50, 300, (num_groups,), device="cpu")
    total_k = seq_lens.sum().item()
    # Create cumulative sequence lengths (num_groups + 1)
    cu_seqlens_k = torch.cat(
        [torch.zeros(1, dtype=torch.int32), seq_lens.cumsum(0).to(torch.int32)]
    )
    cu_seqlens_k = cu_seqlens_k.to(device)
    A, A_idx = generate_A_with_gather(m, total_k, device, input_dtype, gather_A)
    # Make A m-major
    A = A.T.contiguous().T
    avg_k = total_k / num_groups
    B = torch.randn((total_k, n), device=device, dtype=input_dtype) / math.sqrt(avg_k)
    C = torch.randn((num_groups, m, n), device=device, dtype=input_dtype)
    if C_major == "m":
        C = C.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    if alpha_is_tensor:
        alpha = torch.tensor(alpha, device=device, dtype=torch.float32)
    if beta_is_tensor:
        beta = torch.tensor(beta, device=device, dtype=torch.float32)
    alpha_val = alpha.item() if torch.is_tensor(alpha) else alpha
    beta_val = beta.item() if torch.is_tensor(beta) else beta
    out = gemm_add(
        A,
        B,
        C,
        alpha=alpha,
        beta=beta,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    assert out.shape == (num_groups, m, n)
    out_ref = gemm_add_ref(
        A.float(),
        B.float(),
        C.float(),
        alpha=alpha_val,
        beta=beta_val,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
    )
    out_pt = gemm_add_ref(
        A, B, C, alpha=alpha_val, beta=beta_val, cu_seqlens_k=cu_seqlens_k, A_idx=A_idx
    )
    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-4


@pytest.mark.parametrize("gather_A", [False, True])
# @pytest.mark.parametrize("gather_A", [False])
@pytest.mark.parametrize("dynamic_scheduler", [False, True])
# @pytest.mark.parametrize("dynamic_scheduler", [False])
@pytest.mark.parametrize("alpha_is_tensor", [False, True])
@pytest.mark.parametrize("beta_is_tensor", [False, True])
@pytest.mark.parametrize("beta", [0.0, 1.17])
@pytest.mark.parametrize("alpha", [1.0, 0.93])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [1024, 1504])
@pytest.mark.parametrize("m", [2048, 1024])
@pytest.mark.parametrize("num_groups", [2, 4])
def test_gemm_add_inplace_varlen_k(
    num_groups,
    m,
    n,
    input_dtype,
    alpha,
    beta,
    alpha_is_tensor,
    beta_is_tensor,
    dynamic_scheduler,
    gather_A,
):
    device = "cuda"
    torch.random.manual_seed(42)
    seq_lens = torch.randint(50, 300, (num_groups,), device="cpu")
    total_k = seq_lens.sum().item()
    # Create cumulative sequence lengths (num_groups + 1)
    cu_seqlens_k = torch.cat(
        [torch.zeros(1, dtype=torch.int32), seq_lens.cumsum(0).to(torch.int32)]
    )
    cu_seqlens_k = cu_seqlens_k.to(device)
    A, A_idx = generate_A_with_gather(m, total_k, device, input_dtype, gather_A)
    # Make A m-major
    A = A.T.contiguous().T
    avg_k = total_k / num_groups
    B = torch.randn((total_k, n), device=device, dtype=input_dtype) / math.sqrt(avg_k)
    out = torch.randn((num_groups, m, n), device=device, dtype=input_dtype)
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
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        tuned=False,
    )
    alpha_val = alpha.item() if torch.is_tensor(alpha) else alpha
    beta_val = beta.item() if torch.is_tensor(beta) else beta
    out_ref = gemm_add_ref(
        A.float(),
        B.float(),
        out_og.float(),
        out=None,  # Don't use in-place for reference
        alpha=alpha_val,
        beta=beta_val,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
    )
    out_pt = gemm_add_ref(
        A,
        B,
        out_og,
        out=None,
        alpha=alpha_val,
        beta=beta_val,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
    )
    assert out.shape == (num_groups, m, n), (
        f"Output shape mismatch: {out.shape} vs expected ({num_groups}, {m}, {n})"
    )
    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-4


@pytest.mark.parametrize("pre_allocate_out", [False, True])
@pytest.mark.parametrize("gather_A", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("n", [512])
@pytest.mark.parametrize("m", [1024])
@pytest.mark.parametrize("num_groups", [3])
def test_gemm_varlen_k_concat_out_m(num_groups, m, n, input_dtype, gather_A, pre_allocate_out):
    """Test varlen_k GEMM with concat_layout={"out"} (MoE dweight backward).

    Covers sonic-moe's down_projection_backward_weight call: cu_seqlens_k + A_idx
    (gather) + concat_layout=("out",) + pre-allocated out= buffer.
    """
    device = "cuda"
    torch.random.manual_seed(0)
    seq_lens = torch.randint(100, 200, (num_groups,), device=device)
    total_k = seq_lens.sum().item()
    cu_seqlens_k = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=device), seq_lens.cumsum(0).to(torch.int32)]
    )
    A, A_idx = generate_A_with_gather(m, total_k, device, input_dtype, gather_A)
    A = A / math.sqrt(total_k)
    B = torch.randn((total_k, n), device=device, dtype=input_dtype) / math.sqrt(total_k)
    concat_layout = ("out",)
    out_buf = (
        torch.empty((num_groups, m, n), device=device, dtype=input_dtype)
        if pre_allocate_out
        else None
    )
    out = gemm(
        A,
        B,
        out=out_buf,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        tuned=False,
        concat_layout=concat_layout,
    )
    out_ref = gemm_ref(
        A.float(),
        B.float(),
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        concat_layout=concat_layout,
    )
    out_pt = gemm_ref(A, B, cu_seqlens_k=cu_seqlens_k, A_idx=A_idx, concat_layout=concat_layout)
    if pre_allocate_out:
        assert_aliased(out, out_buf)
    assert (out - out_ref).abs().max() < 2 * (out_pt - out_ref).abs().max() + 1e-5


# ---- Empty-input tests for varlen_k. total_k=0 means each batch's contraction
# dim is empty (mathematically, output is per-batch zero matrix, then summed).
def _zero_cu_seqlens_k(L, device="cuda"):
    return torch.zeros(L + 1, dtype=torch.int32, device=device)


def _make_cu_seqlens_k(L, total_k, device="cuda"):
    cu = _zero_cu_seqlens_k(L, device)
    if total_k > 0:
        per = total_k // L
        cu[1:] = torch.arange(per, total_k + 1, per, dtype=torch.int32, device=device)
    return cu


@pytest.mark.parametrize("zero_dim", ["total_k", "M", "N"])
def test_gemm_varlen_k_empty(zero_dim):
    L, M, total_k, N = 4, 4096, 4096, 4096
    if zero_dim == "total_k":
        total_k = 0
    if zero_dim == "M":
        M = 0
    if zero_dim == "N":
        N = 0
    cu_seqlens_k = _make_cu_seqlens_k(L, total_k)
    A = torch.randn(M, total_k, device="cuda", dtype=torch.bfloat16)
    A = A.T.contiguous().T  # m-major as required by varlen_k
    B = torch.randn(total_k, N, device="cuda", dtype=torch.bfloat16)
    out = gemm(A, B, cu_seqlens_k=cu_seqlens_k, tuned=False)
    assert out.shape == (L, M, N)
    if total_k == 0:
        assert torch.all(out == 0)


@pytest.mark.parametrize("zero_dim", ["total_k", "M", "N"])
def test_gemm_add_varlen_k_empty(zero_dim):
    L, M, total_k, N = 4, 4096, 4096, 4096
    if zero_dim == "total_k":
        total_k = 0
    if zero_dim == "M":
        M = 0
    if zero_dim == "N":
        N = 0
    cu_seqlens_k = _make_cu_seqlens_k(L, total_k)
    A = torch.randn(M, total_k, device="cuda", dtype=torch.bfloat16)
    A = A.T.contiguous().T
    B = torch.randn(total_k, N, device="cuda", dtype=torch.bfloat16)
    C = torch.randn(L, M, N, device="cuda", dtype=torch.bfloat16)
    out = gemm_add(A, B, C, cu_seqlens_k=cu_seqlens_k, tuned=False)
    assert out.shape == (L, M, N)
    if total_k == 0:
        assert torch.equal(out, C)


@pytest.mark.parametrize("tile_cluster", [(128, 128, 1), (256, 256, 2)])
@pytest.mark.parametrize("use_tma_gather", [False, True])
def test_gemm_varlen_k_gather_poisoned_col0(use_tma_gather, tile_cluster):
    """Ragged varlen_k + gather_A must not read unreferenced A[:, 0] on the last k-tile.

    Poisoning A[:, 0] with inf catches missing -1 OOB index clamping (inf * 0 -> NaN),
    across both 1-CTA and 2-CTA clusters and with an empty middle batch.
    """
    cap = get_device_capacity(torch.device("cuda"))[0]
    if use_tma_gather and cap not in (10, 11):
        pytest.skip("TMA gather requires SM100/SM110")
    tile_M, tile_N, cluster_M = tile_cluster
    if cap == 12 and cluster_M > 1:
        pytest.skip("SM120 does not support cluster_M > 1")
    device = "cuda"
    torch.random.manual_seed(201)
    seqlens = [100, 0, 33, 195]
    total_k, m, n = sum(seqlens), 256, 256
    cu = torch.tensor([0, 100, 100, 133, 328], dtype=torch.int32, device=device)
    A_src = torch.randn((m, total_k + 8), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    A_src = A_src.T.contiguous().T  # m-major
    A_src[:, 0] = float("inf")  # never gathered; OOB index 0 would produce NaN
    A_idx = torch.arange(1, total_k + 1, device=device, dtype=torch.int32)
    B = torch.randn((n, total_k), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    B = B.T.contiguous().T  # n-major
    out = torch.empty((len(seqlens), m, n), device=device, dtype=torch.bfloat16)
    run_lowlevel_varlen_k_gemm(
        A_src,
        B,
        out,
        cu,
        A_idx,
        tile_M=tile_M,
        tile_N=tile_N,
        cluster_M=cluster_M,
        use_tma_gather=use_tma_gather,
    )
    assert torch.isfinite(out).all(), "Poisoned A[:, 0] leaked into ragged varlen_k gather output"
    ref = gemm_ref(A_src.float(), B.mT.float(), cu_seqlens_k=cu, A_idx=A_idx)
    pt = gemm_ref(A_src, B.mT, cu_seqlens_k=cu, A_idx=A_idx)
    assert (out - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-5


def test_gemm_varlen_k_pingpong_small_grid():
    """SM90/SM120 pingpong + varlen_k with fewer tiles than active clusters (invalid init tiles)."""
    from quack.gemm_config import GemmConfig

    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    if cap not in (9, 12):
        pytest.skip("pingpong schedule is SM90/SM120 only")
    torch.random.manual_seed(202)
    cu = torch.tensor([0, 96], dtype=torch.int32, device=device)
    m, n, total_k = 128, 128, 96
    A = (
        (torch.randn((m, total_k), device=device, dtype=torch.bfloat16) / math.sqrt(total_k))
        .T.contiguous()
        .T
    )
    B = torch.randn((total_k, n), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=True,
        is_dynamic_persistent=False,
        device_capacity=cap,
    )
    out = gemm(A, B, cu_seqlens_k=cu, config=cfg, tuned=False)
    ref = gemm_ref(A.float(), B.float(), cu_seqlens_k=cu)
    pt = gemm_ref(A, B, cu_seqlens_k=cu)
    assert (out - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-5


def test_gemm_varlen_k_sfd_col():
    """Column-direction quantized output (out_quant_dim=-2) under varlen_k (dense (L, M, N) D)."""
    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    if cap not in (10, 11, 12) or get_compile_target_capacity()[0] < 10:
        pytest.skip("SFDCol requires an SM100/SM110/SM120 compile target")
    from quack.blockscaled.utils import dequant_operand, unpack_scale_blocked_to_2d

    torch.random.manual_seed(203)
    seqlens = [96, 160, 64]
    total_k, m, n = sum(seqlens), 256, 256
    cu = torch.tensor([0, 96, 256, 320], dtype=torch.int32, device=device)
    A = (
        (torch.randn((m, total_k), device=device, dtype=torch.bfloat16) / math.sqrt(total_k))
        .T.contiguous()
        .T
    )
    B = torch.randn((total_k, n), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    out_op = gemm(A, B, out_dtype="mxfp8_e4m3", out_quant_dim=-2, cu_seqlens_k=cu, tuned=False)
    assert out_op.qdata.shape == (len(seqlens), m, n)
    assert out_op.quant_dim == -2
    # Column-direction scale factors are blocked over (L, rn, rm_k, 32, 4, 4)
    q_f32 = dequant_operand(out_op.qdata, out_op.format)
    sf_2d = unpack_scale_blocked_to_2d(out_op.scale, n, m // 32).float()  # (L, N, M/32)
    dq = q_f32 * sf_2d.transpose(-1, -2).repeat_interleave(32, dim=-2)
    ref = gemm_ref(A.float(), B.float(), cu_seqlens_k=cu)
    assert (dq - ref).abs().max() < 0.1 * ref.abs().max() + 1e-2

    # Ragged M=8 (< 32) with large bias cancelling GEMM output: OOB rows 8..31 must be
    # masked to 0 before the vertical amax reduction so the bias doesn't inflate the scale.
    m_small = 8
    A_s = torch.full((m_small, total_k), 1.0, device=device, dtype=torch.bfloat16).T.contiguous().T
    B_s = torch.full((total_k, n), 1.0 / 96.0, device=device, dtype=torch.bfloat16)
    bias_s = torch.full((len(seqlens), n), -1.0, device=device, dtype=torch.float32)
    # Batch 0 has K=96 -> A@B == 1.0, + bias(-1.0) == 0.0 on rows 0..7, while OOB rows 8..31
    # would see bias=-1.0 without OOB masking!
    out_s = gemm(
        A_s,
        B_s,
        bias=bias_s,
        out_dtype="mxfp8_e4m3",
        out_quant_dim=-2,
        cu_seqlens_k=cu,
        tuned=False,
    )
    sf_b0 = unpack_scale_blocked_to_2d(out_s.scale[0:1], n, 1)[0, :, 0].float()
    assert sf_b0.abs().max().item() < 1e-3, (
        f"OOB bias leaked into ragged M=8 SFDCol scale: max scale={sf_b0.abs().max().item()}"
    )


def test_gemm_varlen_k_swap_ab():
    """swap_ab=True (trace-time swap) under non-gather varlen_k, including empty + ragged K."""
    from quack.gemm_config import GemmConfig

    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    torch.random.manual_seed(204)
    seqlens = [96, 0, 160, 65]
    total_k, m, n = sum(seqlens), 256, 384
    L = len(seqlens)
    cu = torch.tensor([0, 96, 96, 256, 321], dtype=torch.int32, device=device)
    A = (
        (torch.randn((m, total_k), device=device, dtype=torch.bfloat16) / math.sqrt(total_k))
        .T.contiguous()
        .T
    )
    B = torch.randn((total_k, n), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    C = torch.randn((L, m, n), device=device, dtype=torch.bfloat16) * 0.2
    bias = torch.randn((L, n), device=device, dtype=torch.float32) * 0.1
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=(cap >= 10),
        swap_ab=True,
        device_capacity=cap,
    )
    out = gemm(A, B, bias=bias, cu_seqlens_k=cu, config=cfg, tuned=False)
    ref = gemm_ref(A.float(), B.float(), bias=bias, cu_seqlens_k=cu)
    pt = gemm_ref(A, B, bias=bias, cu_seqlens_k=cu)
    assert (out - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-4

    out_add = gemm_add(A, B, C, bias=bias, cu_seqlens_k=cu, config=cfg, tuned=False)
    ref_add = gemm_add_ref(A.float(), B.float(), C.float(), bias=bias, cu_seqlens_k=cu)
    pt_add = gemm_add_ref(A, B, C, bias=bias, cu_seqlens_k=cu)
    assert (out_add - ref_add).abs().max() < 2 * (pt_add - ref_add).abs().max() + 1e-4


def test_gemm_varlen_k_out_transposed():
    """out_transposed=True quantized output under varlen_k on SM100+."""
    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    if cap not in (10, 11, 12) or get_compile_target_capacity()[0] < 10:
        pytest.skip("Quantized output requires an SM100/SM110/SM120 compile target")
    from quack.blockscaled.utils import dequant_operand, unpack_scale_blocked_to_2d

    torch.random.manual_seed(205)
    seqlens = [96, 160, 64]
    total_k, m, n = sum(seqlens), 256, 384
    cu = torch.tensor([0, 96, 256, 320], dtype=torch.int32, device=device)
    A = (
        (torch.randn((m, total_k), device=device, dtype=torch.bfloat16) / math.sqrt(total_k))
        .T.contiguous()
        .T
    )
    B = torch.randn((total_k, n), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    out_op = gemm(
        A,
        B,
        out_dtype="mxfp8_e4m3",
        out_quant_dim=-2,
        out_transposed=True,
        cu_seqlens_k=cu,
        tuned=False,
    )
    assert out_op.qdata.shape == (len(seqlens), n, m)
    assert out_op.quant_dim == -1
    q_f32 = dequant_operand(out_op.qdata, out_op.format)
    sf_2d = unpack_scale_blocked_to_2d(out_op.scale, n, m // 32).float()
    dq = q_f32 * sf_2d.repeat_interleave(32, dim=-1)
    ref_t = gemm_ref(A.float(), B.float(), cu_seqlens_k=cu).transpose(-1, -2)
    assert (dq - ref_t).abs().max() < 0.1 * ref_t.abs().max() + 1e-2


@pytest.mark.parametrize(
    "mode_name",
    ["SERIAL", "PARALLEL", "SEPARATE"],
)
def test_gemm_varlen_k_split_k(mode_name):
    """split_k > 1 under varlen_k across SERIAL/PARALLEL/SEPARATE with empty, short, and long K."""
    from quack.gemm_config import SplitKMode

    device = "cuda"
    torch.random.manual_seed(206)
    mode = getattr(SplitKMode, mode_name)
    # 0 -> empty group, 32 -> 1 k-tile (< split_k=4, so 3 empty splits), 160 -> ragged, 512 -> full
    seqlens = [0, 32, 160, 512]
    total_k, m, n = sum(seqlens), 256, 256
    L = len(seqlens)
    cu = torch.tensor([0, 0, 32, 192, 704], dtype=torch.int32, device=device)
    A = (
        (torch.randn((m, total_k), device=device, dtype=torch.bfloat16) / math.sqrt(total_k))
        .T.contiguous()
        .T
    )
    B = torch.randn((total_k, n), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    C = torch.randn((L, m, n), device=device, dtype=torch.bfloat16) * 0.2
    bias = torch.randn((L, n), device=device, dtype=torch.float32) * 0.1

    out = gemm(A, B, bias=bias, cu_seqlens_k=cu, split_k=4, split_k_mode=mode, tuned=False)
    ref = gemm_ref(A.float(), B.float(), bias=bias, cu_seqlens_k=cu)
    pt = gemm_ref(A, B, bias=bias, cu_seqlens_k=cu)
    assert (out - ref).abs().max() < 2 * (pt - ref).abs().max() + 1e-4

    out_add = gemm_add(
        A, B, C, bias=bias, cu_seqlens_k=cu, split_k=4, split_k_mode=mode, tuned=False
    )
    ref_add = gemm_add_ref(A.float(), B.float(), C.float(), bias=bias, cu_seqlens_k=cu)
    pt_add = gemm_add_ref(A, B, C, bias=bias, cu_seqlens_k=cu)
    assert (out_add - ref_add).abs().max() < 2 * (pt_add - ref_add).abs().max() + 1e-4


@pytest.mark.parametrize("mode_name", ["SERIAL", "PARALLEL"])
def test_gemm_varlen_k_split_k_blockscaled(mode_name):
    """Blockscaled MXFP8 varlen_k + split_k > 1 with 0xFF-poisoned SF pad on SM100/SM120."""
    device = "cuda"
    cap = get_device_capacity(torch.device(device))[0]
    if cap not in (10, 11, 12) or get_compile_target_capacity()[0] < 10:
        pytest.skip("Blockscaled GEMM requires an SM100/SM110/SM120 compile target")
    import cutlass
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.blockscaled.utils import create_blockscaled_varlen_k_operands
    from quack.gemm_config import SplitKMode

    mode = getattr(SplitKMode, mode_name)
    seqlens_k = [65, 256, 390]
    m, n = 256, 256
    torch.manual_seed(207)
    a_ref_list, b_ref_list, qa, qb, sfa, sfb, cu_k = create_blockscaled_varlen_k_operands(
        len(seqlens_k),
        0,
        m,
        n,
        32,
        cutlass.Float8E4M3FN,
        cutlass.Float8E8M0FNU,
        seqlens_k=seqlens_k,
        sf_pad_byte=0xFF,
    )
    A_op = BlockScaledOperand.from_parts(qa, sfa, "mxfp8_e4m3")
    B_op = BlockScaledOperand.from_parts(qb.mT, sfb, "mxfp8_e4m3", quant_dim=-2)
    out = gemm(A_op, B_op, cu_seqlens_k=cu_k, split_k=4, split_k_mode=mode, tuned=False)
    ref = torch.stack([a @ b.T for a, b in zip(a_ref_list, b_ref_list)])
    assert (out.float() - ref).abs().max().item() < 1e-2


def test_gemm_symmetric_varlen_k():
    """gemm_symmetric with cu_seqlens_k (grouped Gram matrices A @ A.T), including empty + ragged K."""
    from quack.gemm_interface import gemm_symmetric

    device = "cuda"
    torch.random.manual_seed(208)
    seqlens = [0, 96, 195]
    total_k, m = sum(seqlens), 512
    cu = torch.tensor([0, 0, 96, 291], dtype=torch.int32, device=device)
    A = (
        (torch.randn((m, total_k), device=device, dtype=torch.bfloat16) / math.sqrt(total_k))
        .T.contiguous()
        .T
    )
    out1 = gemm_symmetric(A, A.mT, cu_seqlens_k=cu)
    # Second call exercises _SymmetricGemmMod._call_cache warm replay
    out2 = gemm_symmetric(A, A.mT, cu_seqlens_k=cu)
    ref = gemm_ref(A.float(), A.mT.float(), cu_seqlens_k=cu)
    pt = gemm_ref(A, A.mT, cu_seqlens_k=cu)
    tol = 2 * (pt - ref).abs().max() + 1e-4
    assert (out1 - ref).abs().max() < tol
    assert torch.equal(out1, out2)


@pytest.mark.parametrize("gather_A", [False, True])
@pytest.mark.parametrize("activation", ["silu", "swiglu"])
def test_gemm_act_and_dact_varlen_k(gather_A, activation):
    """gemm_act and gemm_dact (non-gated and gated) wrappers with cu_seqlens_k (+ gather_A)."""
    from quack.gemm_interface import gemm_act, gemm_act_ref, gemm_dact, gemm_dact_ref

    device = "cuda"
    torch.random.manual_seed(209 + int(gather_A))
    seqlens = [100, 0, 160]
    total_k, m, n = sum(seqlens), 256, 256
    L = len(seqlens)
    cu = torch.tensor([0, 100, 100, 260], dtype=torch.int32, device=device)
    A, A_idx = generate_A_with_gather(m, total_k, device, torch.bfloat16, gather_A=gather_A)
    A = A / math.sqrt(total_k)
    B = torch.randn((total_k, n), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    C = torch.randn((L, m, n), device=device, dtype=torch.bfloat16) * 0.2
    bias = torch.randn((L, n), device=device, dtype=torch.float32) * 0.1

    preact, postact = gemm_act(
        A,
        B,
        C=C,
        bias=bias,
        activation=activation,
        cu_seqlens_k=cu,
        A_idx=A_idx,
        tuned=False,
    )
    pre_ref, post_ref = gemm_act_ref(
        A.float(),
        B.float(),
        C.float(),
        bias=bias,
        activation=activation,
        cu_seqlens_k=cu,
        A_idx=A_idx,
    )
    pre_pt, post_pt = gemm_act_ref(
        A, B, C, bias=bias, activation=activation, cu_seqlens_k=cu, A_idx=A_idx
    )
    assert (preact - pre_ref).abs().max() < 2 * (pre_pt - pre_ref).abs().max() + 1e-4
    assert (postact - post_ref).abs().max() < 2 * (post_pt - post_ref).abs().max() + 1e-4

    is_gated = activation == "swiglu"
    PreAct = (
        torch.randn((L, m, n * 2 if is_gated else n), device=device, dtype=torch.bfloat16) * 0.2
    )
    colvec_scale = torch.randn((L, m), device=device, dtype=torch.float32) * 0.5 + 1.0
    dx, postact_d, col_red = gemm_dact(
        A,
        B,
        PreAct,
        activation=activation,
        colvec_scale=colvec_scale,
        colvec_reduce=True,
        cu_seqlens_k=cu,
        A_idx=A_idx,
        tuned=False,
    )
    dx_ref, post_d_ref = gemm_dact_ref(
        A.float(), B.float(), PreAct.float(), activation=activation, cu_seqlens_k=cu, A_idx=A_idx
    )
    dx_pt, post_d_pt = gemm_dact_ref(
        A, B, PreAct, activation=activation, cu_seqlens_k=cu, A_idx=A_idx
    )
    col_ref = (post_d_ref * gemm_ref(A.float(), B.float(), cu_seqlens_k=cu, A_idx=A_idx)).sum(-1)
    dx_ref = dx_ref * colvec_scale[..., None]
    post_d_ref = post_d_ref * colvec_scale[..., None]
    dx_pt = dx_pt * colvec_scale[..., None]
    post_d_pt = post_d_pt * colvec_scale[..., None]
    assert (dx - dx_ref).abs().max() < 2 * (dx_pt - dx_ref).abs().max() + 1e-3
    assert (postact_d - post_d_ref).abs().max() < 2 * (post_d_pt - post_d_ref).abs().max() + 1e-3
    assert (col_red - col_ref).abs().max() < 5e-2

    if is_gated and not gather_A:
        # Also verify M-major m_packed PreAct=(L, 2*M, N) with non-square M != N
        PreAct_m = (
            torch.randn((L, n, m * 2), device=device, dtype=torch.bfloat16).transpose(-1, -2) * 0.2
        )
        dx_m, post_m = gemm_dact(
            A, B, PreAct_m, activation=activation, cu_seqlens_k=cu, tuned=False
        )
        dx_m_ref, post_m_ref = gemm_dact_ref(
            A.float(), B.float(), PreAct_m.float(), activation=activation, cu_seqlens_k=cu
        )
        dx_m_pt, post_m_pt = gemm_dact_ref(A, B, PreAct_m, activation=activation, cu_seqlens_k=cu)
        assert (dx_m - dx_m_ref).abs().max() < 2 * (dx_m_pt - dx_m_ref).abs().max() + 1e-3
        assert (post_m - post_m_ref).abs().max() < 2 * (post_m_pt - post_m_ref).abs().max() + 1e-3
