# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Tri Dao.

import pytest
import torch


from quack.topk import topk, topk_fwd, topk_bwd

TOLERANCES = {
    torch.bfloat16: (1e-2, 1e-2),
    torch.float16: (1e-3, 1e-3),
    torch.float32: (1e-3, 5e-4),
}


@pytest.mark.parametrize(
    "input_dtype, values_dtype",
    [
        (torch.bfloat16, None),
        (torch.float16, None),
        (torch.float32, None),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
        (torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize(
    "N, k",
    [
        (64, 1),
        (64, 4),
        (128, 2),
        (256, 8),
        (64, 16),
        (256, 16),
        (512, 32),
        (1024, 32),
        (4096, 32),
        (4096, 64),
        (4096, 128),
    ],
)
@pytest.mark.parametrize("M", [1, 199])
@pytest.mark.parametrize("softmax", [False, True])
@pytest.mark.parametrize("use_compile", [False, True])
def test_topk(M, N, k, input_dtype, values_dtype, softmax, use_compile):
    """Test TopK forward/backward against PyTorch reference implementation."""
    device = "cuda"
    eff_values_dtype = values_dtype or input_dtype
    if input_dtype in (torch.bfloat16, torch.float16) and eff_values_dtype == torch.float32:
        val_atol, val_rtol = (1e-5, 1e-5)
    else:
        in_atol, in_rtol = TOLERANCES[input_dtype]
        out_atol, out_rtol = TOLERANCES[eff_values_dtype]
        val_atol, val_rtol = max(in_atol, out_atol), max(in_rtol, out_rtol)
    function = torch.compile(topk, fullgraph=True) if use_compile else topk

    torch.random.manual_seed(0)
    # Create input tensors; for M > 1, include all-positive, mixed-sign, and all-negative
    # top-k rows so index sign decoding is exercised across all threads_per_row lanes.
    x_data = torch.randn(M, N, device=device, dtype=torch.float32)
    if M > 1:
        mid, end = M // 3, 2 * M // 3
        if k >= 2:
            # Shift middle rows by their (k // 2)-th largest value so ~half of top-k is >= 0
            # and ~half is < 0, regardless of N and k.
            pivot = x_data[mid:end].kthvalue(N - k // 2 + 1, dim=-1, keepdim=True).values
            x_data[mid:end] -= pivot
        x_data[end:] -= 5.0
    x = x_data.to(input_dtype).requires_grad_(True)
    out_val, out_idx = function(x, k, softmax=softmax, values_dtype=values_dtype)
    out_val_ref, _ = torch.topk(x.detach().float(), k, dim=-1, largest=True, sorted=True)
    if softmax:
        out_val_ref = torch.softmax(out_val_ref, dim=-1)
    out_val_ref = out_val_ref.to(eff_values_dtype)

    dvalues = torch.randn_like(out_val)
    out_val.backward(dvalues)

    # Check output shape and dtype
    assert out_val.shape == (M, k)
    assert out_val.dtype == eff_values_dtype
    assert out_idx.dtype == torch.int32
    assert x.grad.dtype == input_dtype
    assert (out_idx.sort(dim=-1).values.diff(dim=-1) != 0).all(), "duplicate indices in a row"
    # Check accuracy - values should match the reference
    torch.testing.assert_close(out_val, out_val_ref, atol=val_atol, rtol=val_rtol)

    if not softmax:
        # 1. Values should be in descending order
        assert torch.all(out_val[:, :-1] >= out_val[:, 1:]), "Some rows not in descending order"
        # 2. Values indexed at output indices should match output values
        indexed_vals = torch.gather(x.detach(), 1, out_idx.long()).to(eff_values_dtype)
        torch.testing.assert_close(indexed_vals, out_val, atol=val_atol, rtol=val_rtol)

        # Backward check
        dx_ref = torch.zeros_like(x)
        dx_ref.scatter_(1, out_idx.long(), dvalues.to(input_dtype))
        torch.testing.assert_close(x.grad, dx_ref, atol=1e-3, rtol=1e-3)
    else:
        indexed_vals = torch.softmax(
            torch.gather(x.detach().float(), 1, out_idx.long()), dim=-1
        ).to(eff_values_dtype)
        torch.testing.assert_close(indexed_vals, out_val, atol=val_atol, rtol=val_rtol)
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
        dx_atol, dx_rtol = TOLERANCES[input_dtype]
        torch.testing.assert_close(x.grad, dx_ref, atol=dx_atol, rtol=dx_rtol)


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


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fill", [-1e10, "min"])
@pytest.mark.parametrize("N", [128, 4096])
def test_topk_softmax_fully_masked_row(input_dtype, fill, N):
    """A row where every logit is the mask fill: the top-k softmax is uniform
    (1/k), not NaN. Subtracting the max before scaling by log2_e keeps the
    rounded fill * log2_e out of exp2."""
    fill = torch.finfo(input_dtype).min if fill == "min" else fill
    k = 8
    x = torch.randn(2, N, device="cuda").to(input_dtype)
    x[0] = fill
    values, _ = topk_fwd(x, k, softmax=True)
    torch.testing.assert_close(
        values[0].float(), torch.full((k,), 1.0 / k, device="cuda"), atol=1e-3, rtol=0
    )
    ref = torch.softmax(torch.topk(x[1].float(), k).values, dim=-1)
    torch.testing.assert_close(values[1].float(), ref, atol=1e-2, rtol=1e-2)


def test_topk_fwd_empty():
    """topk_fwd must handle zero-batch inputs without launching a kernel."""
    N, k = 4096, 8
    x = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    values, indices = topk_fwd(x, k)
    assert values.shape == (0, k) and values.dtype == torch.bfloat16 and indices.shape == (0, k)
    values_f32, indices_f32 = topk_fwd(x, k, values_dtype=torch.float32)
    assert (
        values_f32.shape == (0, k)
        and values_f32.dtype == torch.float32
        and indices_f32.shape == (0, k)
    )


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


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("N, k", [(64, 8), (512, 32), (4096, 32)])
@pytest.mark.parametrize("softmax", [False, True])
def test_topk_nan_and_inf_propagation(input_dtype, N, k, softmax):
    """topk must propagate NaNs, keep +/-inf ordered, and emit unique in-bounds indices."""
    torch.random.manual_seed(42)
    M = 6
    x = torch.randn(M, N, device="cuda", dtype=input_dtype)
    # Row 0: single NaN at col 0; Row 1: two NaNs at interior/tail cols;
    # Row 2: negative sNaN/qNaN payload + +inf + -inf; Row 3: first half -inf (saturation check);
    # Row 4: all -inf; Row 5: clean finite control.
    x[0, 0] = float("nan")
    x[1, k // 2] = float("nan")
    x[1, N - 1] = float("nan")
    if input_dtype == torch.float32:
        x.view(torch.int32)[2, 3] = -0x7FFFFF  # negative sNaN 0xFF800001
    else:
        x[2, 3] = -float("nan")
    x[2, 7] = float("inf")
    x[2, 11] = float("-inf")
    x[3, : N // 2] = float("-inf")
    x[4, :] = float("-inf")

    vals, idx = topk(x, k, softmax=softmax)
    ref_vals, _ = torch.topk(x.float(), k, dim=-1, largest=True, sorted=True)

    assert ((idx >= 0) & (idx < N)).all()
    for r in range(M):
        assert torch.unique(idx[r]).numel() == k, f"duplicate indices in row {r}: {idx[r].tolist()}"

    if not softmax:
        assert torch.equal(torch.isnan(vals), torch.isnan(ref_vals))
        assert torch.equal(torch.isposinf(vals), torch.isposinf(ref_vals))
        assert torch.equal(torch.isneginf(vals), torch.isneginf(ref_vals))
        gathered = torch.gather(x, 1, idx.long())
        tol = TOLERANCES[input_dtype]
        torch.testing.assert_close(vals, gathered, atol=tol[0], rtol=tol[1], equal_nan=True)
    else:
        ref_probs = torch.softmax(ref_vals, dim=-1).to(input_dtype)
        assert torch.equal(torch.isnan(vals), torch.isnan(ref_probs))
        tol = TOLERANCES[input_dtype]
        torch.testing.assert_close(vals[5], ref_probs[5], atol=tol[0], rtol=tol[1])
