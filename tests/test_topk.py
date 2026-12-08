# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Tri Dao.

import pytest
import torch


from quack.topk import topk, topk_fwd, topk_bwd

torch._dynamo.config.cache_size_limit = 1024
torch._dynamo.config.accumulated_cache_size_limit = 1024

TOLERANCES = {
    torch.bfloat16: (1e-2, 1e-2),
    torch.float16: (1e-3, 1e-3),
    torch.float32: (1e-3, 5e-4),
}


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16, torch.float32])
# @pytest.mark.parametrize("input_dtype", [torch.float32])
@pytest.mark.parametrize(
    "N, k",
    [(64, 16), (128, 32), (256, 16), (512, 32), (1024, 32), (4096, 32), (4096, 64), (4096, 128)],
    # [(64, 16)],
)
@pytest.mark.parametrize("M", [1, 37, 199])
# @pytest.mark.parametrize("M", [1])
@pytest.mark.parametrize("softmax", [False, True])
# @pytest.mark.parametrize("softmax", [False])
@pytest.mark.parametrize("use_compile", [False, True])
# @pytest.mark.parametrize("use_compile", [False])
def test_topk(M, N, k, input_dtype, softmax, use_compile):
    """Test TopK forward/backward against PyTorch reference implementation."""
    device = "cuda"
    atol, rtol = TOLERANCES[input_dtype]
    function = torch.compile(topk, fullgraph=True) if use_compile else topk

    torch.random.manual_seed(0)
    # Create input tensors
    x = torch.randn(M, N, device=device, dtype=input_dtype, requires_grad=True)
    out_val, out_idx = function(x, k, softmax=softmax)
    out_val_ref, out_idx_ref = torch.topk(x.detach(), k, dim=-1, largest=True, sorted=True)
    if softmax:
        out_val_ref = torch.softmax(out_val_ref.float(), dim=-1).to(input_dtype)

    dvalues = torch.randn_like(out_val)
    out_val.backward(dvalues)

    # Check output shape and dtype
    assert out_val.shape == (M, k)
    assert out_val.dtype == input_dtype
    # Check accuracy - values should match the reference
    torch.testing.assert_close(out_val, out_val_ref, atol=atol, rtol=rtol)

    if not softmax:
        # 1. Values should be in descending order
        assert torch.all(out_val[:, :-1] >= out_val[:, 1:]), "Some rows not in descending order"
        # 2. Values indexed at output indices should match output values
        indexed_vals = torch.gather(x, 1, out_idx.long())
        torch.testing.assert_close(indexed_vals, out_val, atol=atol, rtol=rtol)

        # Backward check
        dx_ref = torch.zeros_like(x)
        dx_ref.scatter_(1, out_idx.long(), dvalues)
        torch.testing.assert_close(x.grad, dx_ref, atol=1e-3, rtol=1e-3)
    else:
        # For softmax case, check that probabilities sum to 1
        torch.testing.assert_close(
            out_val.float().sum(dim=-1),
            torch.ones(M, device=device, dtype=torch.float32),
            atol=1e-2,
            rtol=1e-2,
            msg="Softmax probabilities don't sum to 1",
        )
        dot = (dvalues.float() * out_val.float()).sum(dim=1, keepdim=True)
        grad_topk = out_val.float() * (dvalues.float() - dot)
        grad_topk = grad_topk.to(input_dtype)
        dx_ref = torch.zeros_like(x)
        dx_ref.scatter_(1, out_idx.long(), grad_topk)
        torch.testing.assert_close(x.grad, dx_ref, atol=1e-3, rtol=1e-3)


# @pytest.mark.parametrize("input_dtype", [torch.float16, torch.float32])
# def test_topk_extreme_values(input_dtype):
#     """Test TopK with extreme input values."""
#     device = "cuda"
#     M, N, k = 16, 64, 16

#     # Test with identical values
#     x_uniform = torch.full((M, N), 1.0, device=device, dtype=input_dtype)
#     out_uniform = topk(x_uniform, k)
#     # All output values should be 1.0
#     expected = torch.full((M, k), 1.0, device=device, dtype=input_dtype)
#     torch.testing.assert_close(out_uniform, expected, atol=1e-3, rtol=1e-3)

#     # Test with large range of values
#     x_range = torch.arange(N, dtype=input_dtype, device=device).unsqueeze(0).expand(M, -1)
#     out_range = topk(x_range, k)
#     # Should get the largest k values in descending order
#     expected_range = torch.arange(N-1, N-k-1, -1, dtype=input_dtype, device=device).unsqueeze(0).expand(M, -1)
#     torch.testing.assert_close(out_range, expected_range, atol=1e-6, rtol=1e-6)


# def test_topk_edge_cases():
#     """Test TopK edge cases."""
#     device = "cuda"

#     # Test k=1 (single maximum)
#     M, N = 8, 64
#     x = torch.randn(M, N, device=device, dtype=torch.float32)
#     out_val = topk(x, 1)
#     out_val_ref = torch.max(x, dim=-1, keepdim=True)[0]
#     torch.testing.assert_close(out_val, out_val_ref, atol=1e-6, rtol=1e-6)

#     # Test with negative values
#     x_neg = torch.randn(M, N, device=device, dtype=torch.float32) - 10.0
#     out_neg = topk(x_neg, 8)
#     out_ref_neg, _ = torch.topk(x_neg, 8, dim=-1, largest=True, sorted=True)
#     torch.testing.assert_close(out_neg, out_ref_neg, atol=1e-6, rtol=1e-6)


def test_topk_fwd_empty():
    """topk_fwd must handle zero-batch inputs without launching a kernel."""
    N, k = 4096, 8
    x = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    values, indices = topk_fwd(x, k)
    assert values.shape == (0, k) and indices.shape == (0, k)


def test_topk_bwd_empty():
    """topk_bwd must handle zero-batch inputs without launching a kernel."""
    N, k = 4096, 8
    dvalues = torch.empty(0, k, device="cuda", dtype=torch.bfloat16)
    indices = torch.empty(0, k, device="cuda", dtype=torch.int32)
    dx = topk_bwd(dvalues, None, indices, N=N)
    assert dx.shape == (0, N)


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("softmax", [False, True])
def test_topk_bwd_zero_k(input_dtype, softmax):
    """topk_bwd with k=0 must return an all-zero gradient even with dirty allocator memory."""
    M, N = 37, 512
    dvalues = torch.empty(M, 0, device="cuda", dtype=input_dtype)
    values = torch.empty(M, 0, device="cuda", dtype=input_dtype) if softmax else None
    indices = torch.empty(M, 0, device="cuda", dtype=torch.int32)
    poison = torch.full((M, N), float("nan"), device="cuda", dtype=input_dtype)
    del poison
    dx = topk_bwd(dvalues, values, indices, N=N, softmax=softmax)
    assert dx.shape == (M, N) and dx.dtype == input_dtype
    assert torch.equal(dx, torch.zeros_like(dx))


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("M, N, k", [(37, 256, 16), (17, 600, 16)])
@pytest.mark.parametrize("softmax", [False, True])
def test_topk_bwd_dirty_output_memory(M, N, k, input_dtype, softmax):
    """topk_bwd allocates dx with torch.empty and must overwrite every column of a dirty buffer."""
    torch.random.manual_seed(0)
    dvalues = torch.randn(M, k, device="cuda", dtype=input_dtype)
    values = (
        torch.softmax(torch.randn(M, k, device="cuda", dtype=torch.float32), dim=-1).to(input_dtype)
        if softmax
        else None
    )
    indices = torch.stack([torch.randperm(N, device="cuda")[:k] for _ in range(M)]).to(torch.int32)

    # Warm up compilation so the poisoned block below is handed directly to dx.
    _ = topk_bwd(dvalues, values, indices, N=N, softmax=softmax)
    poison = torch.full((M, N), float("nan"), device="cuda", dtype=input_dtype)
    del poison

    dx = topk_bwd(dvalues, values, indices, N=N, softmax=softmax)
    if softmax:
        dot = (dvalues.float() * values.float()).sum(dim=1, keepdim=True)
        grad_topk = (values.float() * (dvalues.float() - dot)).to(input_dtype)
    else:
        grad_topk = dvalues
    dx_ref = torch.zeros((M, N), device="cuda", dtype=input_dtype)
    dx_ref.scatter_(1, indices.long(), grad_topk)

    unselected = torch.ones((M, N), device="cuda", dtype=torch.bool)
    unselected.scatter_(1, indices.long(), False)
    assert torch.equal(dx[unselected], torch.zeros_like(dx[unselected]))
    atol, rtol = TOLERANCES[input_dtype]
    torch.testing.assert_close(dx, dx_ref, atol=atol, rtol=rtol)
