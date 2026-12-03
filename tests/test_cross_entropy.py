# Copyright (c) 2025, Tri Dao.

import pytest
import torch
import torch.nn.functional as F

from quack.cross_entropy import cross_entropy_fwd, cross_entropy_bwd, cross_entropy

torch._dynamo.config.cache_size_limit = 1024
torch._dynamo.config.accumulated_cache_size_limit = 1024


# Grid-reduction rationale: N values cover one unaligned-small (192, 668), one
# aligned-small (1024), one unaligned-medium (1128), interior multi-stage (4096,
# 32768), and the SMEM-edge / realistic-vocab band (128256 = Llama 3 vocab, 262144).
# Adjacent values to those (256, 512, 760, 2048, 8192, 16384, 65536, 131072, 256128)
# share the same kernel regime as a neighbor.
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16, torch.float32])
# @pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "N",
    [192, 668, 1024, 1128, 4096, 32768, 128256, 262144],
)
# @pytest.mark.parametrize("M", [1])
@pytest.mark.parametrize("M", [1, 289])
@pytest.mark.parametrize("has_weight", [False, True])
@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy(M, N, input_dtype, has_weight, use_compile):
    """Test Cross Entropy forward+backward against PyTorch reference.

    Runs the same shape both without ignore_index and with ignore_index=-100 masking
    ~30% of targets, to fold what was previously `test_cross_entropy_ignore_index`
    into a single autograd-path test.
    """
    major, _ = torch.cuda.get_device_capability()
    if major == 12 and input_dtype == torch.float32 and N > 131072:
        pytest.skip("SM12x: fp32 exceeds 99 KB SMEM")
    device = "cuda"
    atol, rtol = 5e-5, 1e-5
    torch.random.manual_seed(0)
    # Create input tensors (scale down to avoid overflow)
    x = (0.1 * torch.randn(M, N, device=device, dtype=input_dtype)).requires_grad_()
    target = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    weight = (torch.rand(N, device=device, dtype=torch.float32) + 0.1) if has_weight else None
    x_ref = x.detach().clone().float().requires_grad_()
    target_ref = target.detach().clone()
    # Run all kernel calls (fwd + bwd) first, then do numerical assertions.
    function = torch.compile(cross_entropy, fullgraph=True) if use_compile else cross_entropy
    # --- No ignore_index ---
    loss = function(x, target, weight=weight, reduction="none")
    loss_ref = F.cross_entropy(x_ref, target_ref, weight=weight, reduction="none")
    dloss = torch.randn_like(loss)
    torch.cuda.synchronize()
    (dx,) = torch.autograd.grad(loss, x, grad_outputs=dloss)
    (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=dloss)
    # --- With ignore_index (masking ~30% of targets) ---
    ignore_index = -100  # PyTorch default; targets randint'd in [0, N) so won't collide
    ignore_mask = torch.rand(M, device=device) < 0.3
    target_ig = target.detach().clone()
    target_ig[ignore_mask] = ignore_index
    x_ig = x.detach().clone().requires_grad_()
    x_ref_ig = x.detach().clone().float().requires_grad_()
    loss_ig = function(x_ig, target_ig, weight=weight, reduction="none", ignore_index=ignore_index)
    loss_ref_ig = F.cross_entropy(
        x_ref_ig, target_ig, weight=weight, reduction="none", ignore_index=ignore_index
    )
    dloss_ig = torch.randn_like(loss_ig)
    torch.cuda.synchronize()
    (dx_ig,) = torch.autograd.grad(loss_ig, x_ig, grad_outputs=dloss_ig)
    (dx_ref_ig,) = torch.autograd.grad(loss_ref_ig, x_ref_ig, grad_outputs=dloss_ig)

    # --- Assertions: no ignore_index ---
    assert loss.shape == (M,)
    assert loss.dtype == torch.float32
    assert dx.shape == x.shape
    torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)
    assert (loss >= 0).all()
    assert not torch.isnan(loss).any()
    assert not torch.isinf(loss).any()
    torch.testing.assert_close(dx, dx_ref.to(input_dtype), atol=atol, rtol=rtol)
    # --- Assertions: with ignore_index ---
    assert dx_ig.shape == x.shape
    assert (loss_ig[ignore_mask] == 0).all(), "Loss should be 0 for ignored indices"
    if (~ignore_mask).any():
        torch.testing.assert_close(
            loss_ig[~ignore_mask], loss_ref_ig[~ignore_mask], atol=atol, rtol=rtol
        )
    torch.testing.assert_close(dx_ig, dx_ref_ig.to(input_dtype), atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "M,N,input_dtype,has_weight",
    [(4096, 128256, torch.bfloat16, False), (20, 1024, torch.float32, True)],
)
@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy_lse_partial(M, N, input_dtype, has_weight, use_compile):
    """Test Cross Entropy forward pass against reference implementation."""
    assert N % 128 == 0, "N must be multiple of 128 for lse_partial"
    device = "cuda"
    atol, rtol = 5e-5, 1e-5
    torch.random.manual_seed(0)
    # Create input tensors (scale down to avoid overflow)
    x = (0.1 * torch.randn(M, N, device=device, dtype=input_dtype)).requires_grad_()
    target = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    with torch.no_grad():
        lse_partial = x.view(M, N // 128, 128).float().logsumexp(dim=-1)
    x_ref = x.detach().clone().requires_grad_()
    target_ref = target.detach().clone()
    # Dispatch fwd + bwd before any numerical asserts.
    function = torch.compile(cross_entropy, fullgraph=True) if use_compile else cross_entropy
    weight = torch.rand(N * 2, device=device)[::2] if has_weight else None
    loss = function(x, target, lse_partial=lse_partial, weight=weight, reduction="none")
    loss_ref = F.cross_entropy(x_ref.float(), target_ref, weight=weight, reduction="none")
    dloss = torch.randn_like(loss)
    torch.cuda.synchronize()
    (dx,) = torch.autograd.grad(loss, x, grad_outputs=dloss)
    (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=dloss)

    assert loss.shape == (M,)
    assert loss.dtype == torch.float32
    assert dx.shape == x.shape
    torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)
    assert (loss >= 0).all()
    assert not torch.isnan(loss).any()
    assert not torch.isinf(loss).any()
    torch.testing.assert_close(dx, dx_ref.to(input_dtype), atol=atol, rtol=rtol)


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy_extreme_values(input_dtype, use_compile):
    """Test Cross Entropy with extreme input values."""
    device = "cuda"
    M, N = 16, 1024
    function = (
        torch.compile(cross_entropy_fwd, fullgraph=True) if use_compile else cross_entropy_fwd
    )
    # Test with large positive values
    x_large = torch.full((M, N), 10.0, device=device, dtype=input_dtype)
    target = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    loss_large = function(x_large, target)
    # Should be around log(N) since all logits are equal
    expected_large = torch.full_like(loss_large, torch.log(torch.tensor(N, dtype=torch.float32)))
    torch.testing.assert_close(loss_large, expected_large, atol=1e-2, rtol=1e-2)
    # Test with large negative values
    x_small = torch.full((M, N), -10.0, device=device, dtype=input_dtype)
    loss_small = function(x_small, target)
    # Should also be around log(N)
    torch.testing.assert_close(loss_small, expected_large, atol=1e-2, rtol=1e-2)
    # Test with one-hot like scenario (one large value, rest small)
    x_onehot = torch.full((M, N), -10.0, device=device, dtype=input_dtype)
    # Set the target class to have large logit
    for i in range(M):
        x_onehot[i, target[i]] = 10.0
    loss_onehot = function(x_onehot, target)
    # Should be close to 0 since target class has highest probability
    assert (loss_onehot < 1.0).all()


@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy_numerical_stability(use_compile):
    """Test that cross entropy is numerically stable."""
    device = "cuda"
    M, N = 8, 512
    function = (
        torch.compile(cross_entropy_fwd, fullgraph=True) if use_compile else cross_entropy_fwd
    )
    # Create input with a wide range of values
    x = torch.randn(M, N, device=device, dtype=torch.float32)
    target = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    # Add large constant to test numerical stability
    x_shifted = x + 100.0
    loss = function(x, target)
    loss_shifted = function(x_shifted, target)
    # Results should be identical (cross entropy is translation invariant)
    torch.testing.assert_close(loss, loss_shifted, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy_edge_targets(use_compile):
    """Test cross entropy with edge case targets."""
    device = "cuda"
    M, N = 16, 1024
    function = (
        torch.compile(cross_entropy_fwd, fullgraph=True) if use_compile else cross_entropy_fwd
    )
    x = 0.1 * torch.randn(M, N, device=device, dtype=torch.float32)
    # Test with target = 0 (first class)
    target_first = torch.zeros(M, device=device, dtype=torch.int64)
    loss_first = function(x, target_first)
    loss_ref_first = F.cross_entropy(x, target_first, reduction="none")
    torch.testing.assert_close(loss_first, loss_ref_first, atol=1e-4, rtol=1e-4)
    # Test with target = N-1 (last class)
    target_last = torch.full((M,), N - 1, device=device, dtype=torch.int64)
    loss_last = function(x, target_last)
    loss_ref_last = F.cross_entropy(x, target_last, reduction="none")
    torch.testing.assert_close(loss_last, loss_ref_last, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy_ignore_index_edge_cases(use_compile):
    """Test Cross Entropy ignore_index with edge cases."""
    device = "cuda"
    M, N = 16, 1024
    function = (
        torch.compile(cross_entropy_fwd, fullgraph=True) if use_compile else cross_entropy_fwd
    )

    x = 0.1 * torch.randn(M, N, device=device, dtype=torch.float32)
    # Test with all targets being ignore_index
    ignore_index = 0
    target_all_ignored = torch.zeros(M, device=device, dtype=torch.int64)
    loss_all_ignored = function(x, target_all_ignored, ignore_index=ignore_index)
    assert (loss_all_ignored == 0).all(), "All losses should be 0 when all targets are ignored"
    # Test with no targets being ignore_index
    ignore_index = -1  # Use -1 as ignore index (no valid targets will have this value)
    target_none_ignored = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    loss_none_ignored = function(x, target_none_ignored, ignore_index=ignore_index)
    loss_ref = F.cross_entropy(x, target_none_ignored, reduction="none")
    torch.testing.assert_close(loss_none_ignored, loss_ref, atol=1e-4, rtol=1e-4)
    # Test with default ignore_index (-100)
    target_with_default = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    target_with_default[
        0
    ] = -100  # Won't actually be -100 due to randint range, just for illustration
    # Since -100 is out of valid range [0, N), it won't match any targets
    loss_default = function(x, target_with_default)  # Uses default ignore_index=-100
    loss_ref_default = F.cross_entropy(x, target_with_default, reduction="none")
    torch.testing.assert_close(loss_default, loss_ref_default, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("N", [192, 1024, 32768, 128256])
@pytest.mark.parametrize("M", [1, 77, 289])
@pytest.mark.parametrize("has_weight", [False, True])
@pytest.mark.parametrize("inplace_backward", [False, True])
@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy_fwd_with_grad(M, N, input_dtype, has_weight, inplace_backward, use_compile):
    """Test Cross Entropy forward pass with gradient computation."""
    device = "cuda"
    atol, rtol = 1e-4, 1e-4
    torch.random.manual_seed(0)
    x = (0.1 * torch.randn(M, N, device=device, dtype=input_dtype)).requires_grad_()
    target = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    weight = (torch.rand(N, device=device, dtype=torch.float32) + 0.1) if has_weight else None
    x_ref = x.detach().clone().float().requires_grad_()
    target_ref = target.detach().clone()
    # Test forward with gradient computation
    function = (
        torch.compile(cross_entropy_fwd, fullgraph=True) if use_compile else cross_entropy_fwd
    )
    if inplace_backward:
        x_copy = x.detach().clone()
        x_copy_first = x_copy
        loss, lse, dx = function(
            x_copy, target, weight=weight, return_lse=True, return_dx=True, inplace_backward=True
        )
    else:
        loss, lse, dx = function(
            x, target, weight=weight, return_lse=True, return_dx=True, inplace_backward=False
        )

    # Test with ignore_index
    ignore_index = -100  # PyTorch default; targets randint'd in [0, N) so won't collide
    ignore_mask = torch.rand(M, device=device) < 0.3
    target[ignore_mask] = ignore_index
    if inplace_backward:
        x_copy = x.detach().clone()
        loss_ig, lse_ig, dx_ig = function(
            x_copy,
            target,
            weight=weight,
            ignore_index=ignore_index,
            return_lse=True,
            return_dx=True,
            inplace_backward=True,
        )
    else:
        loss_ig, lse_ig, dx_ig = function(
            x,
            target,
            weight=weight,
            ignore_index=ignore_index,
            return_lse=True,
            return_dx=True,
            inplace_backward=False,
        )
    # Reference implementation
    loss_ref = F.cross_entropy(x_ref, target_ref, weight=weight, reduction="none")
    lse_ref = torch.logsumexp(x_ref, dim=-1)
    dloss = torch.ones_like(loss_ref)  # Need dloss to be 1.0
    (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=dloss)

    # Reference with ignore_index
    x_ref2 = x.detach().clone().float().requires_grad_()
    loss_ref_ig = F.cross_entropy(
        x_ref2, target, weight=weight, reduction="none", ignore_index=ignore_index
    )
    (dx_ref_ig,) = torch.autograd.grad(loss_ref_ig, x_ref2, grad_outputs=dloss)
    if inplace_backward:
        assert dx is x_copy_first, "inplace_backward should modify x in-place"
        assert dx_ig is x_copy
    else:
        assert dx is not x, "non-inplace should create new tensor"
        assert dx_ig is not x
    torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(lse, lse_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(dx, dx_ref.to(input_dtype), atol=atol, rtol=rtol)
    # Check that losses are zero for ignored indices
    assert (loss_ig[ignore_mask] == 0).all(), "Loss should be 0 for ignored indices"
    # Check accuracy for non-ignored indices
    if (~ignore_mask).any():
        torch.testing.assert_close(
            loss_ig[~ignore_mask], loss_ref_ig[~ignore_mask], atol=atol, rtol=rtol
        )
    torch.testing.assert_close(dx_ig, dx_ref_ig.to(input_dtype), atol=atol, rtol=rtol)


def test_cross_entropy_fwd_empty():
    """cross_entropy_fwd must handle zero-batch inputs without launching a kernel."""
    N = 4096
    x = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    target = torch.empty(0, dtype=torch.int64, device="cuda")
    loss, lse = cross_entropy_fwd(x, target, return_lse=True)
    assert loss.shape == (0,) and lse.shape == (0,)


def test_cross_entropy_bwd_empty():
    """cross_entropy_bwd must handle zero-batch inputs without launching a kernel."""
    N = 4096
    x = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    target = torch.empty(0, dtype=torch.int64, device="cuda")
    dloss = torch.empty(0, device="cuda", dtype=torch.float32)
    lse = torch.empty(0, device="cuda", dtype=torch.float32)
    dx = cross_entropy_bwd(x, target, dloss, lse)
    assert dx.shape == x.shape and dx.numel() == 0


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("N", [1024, 32768, 128256])
@pytest.mark.parametrize(
    "M,weight_dtype,weight_stride,ignore_index",
    [(77, torch.float32, 1, -100), (289, torch.float16, 2, 2**32 + 3)],
)
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy_weight_reduction(
    M, N, input_dtype, weight_dtype, weight_stride, ignore_index, reduction, use_compile
):
    """Test weighted cross entropy with different reduction modes."""
    major, _ = torch.cuda.get_device_capability()
    if major == 12 and input_dtype == torch.float32 and N > 131072:
        pytest.skip("SM12x: fp32 exceeds 99 KB SMEM")
    device = "cuda"
    atol, rtol = 1e-4, 1e-4
    torch.random.manual_seed(0)

    x = (0.1 * torch.randn(M, N, device=device, dtype=input_dtype)).requires_grad_()
    target = torch.randint(1, N, (M,), device=device, dtype=torch.int64)
    target[::8] = ignore_index
    target[1] = 3  # Remains a real class even when the ignore label wraps to 3 in int32.
    weight = (torch.rand(N * weight_stride, device=device) + 0.1).to(weight_dtype)[::weight_stride]
    if reduction == "mean" and weight_dtype == torch.float16:
        weight *= 2048  # The summed weight exceeds the fp16 range.
    weight[0] = torch.inf  # This class is never selected.

    x_ref = x.detach().clone().float().requires_grad_()
    target_ref = target.detach().clone()

    function = torch.compile(cross_entropy, fullgraph=True) if use_compile else cross_entropy
    loss = function(x, target, weight=weight, ignore_index=ignore_index, reduction=reduction)
    loss_ref = F.cross_entropy(
        x_ref, target_ref, weight=weight.float(), ignore_index=ignore_index, reduction=reduction
    )

    if reduction in ("mean", "sum"):
        loss.backward()
        loss_ref.backward()

    torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)
    if reduction in ("mean", "sum"):
        torch.testing.assert_close(x.grad, x_ref.grad.to(input_dtype), atol=atol, rtol=rtol)


def test_cross_entropy_bwd_stride0_dloss():
    """dloss with stride 0 (e.g., scalar broadcast) must be handled by the backward kernel."""
    device = "cuda"
    M, N = 77, 1024
    torch.random.manual_seed(0)
    x = 0.1 * torch.randn(M, N, device=device, dtype=torch.bfloat16)
    target = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    lse = torch.logsumexp(x.float(), dim=-1)
    # Scalar grad broadcast to (M,) — stride-0 in the only dim.
    dloss = torch.ones((), device=device, dtype=torch.float32).expand(M)
    assert dloss.stride() == (0,)
    dx = cross_entropy_bwd(x, target, dloss, lse)
    # Reference: dloss=1 means dx = softmax(x) - one_hot(target)
    x_ref = x.float().requires_grad_()
    loss_ref = F.cross_entropy(x_ref, target, reduction="none")
    (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=torch.ones_like(loss_ref))
    torch.testing.assert_close(dx, dx_ref.to(torch.bfloat16), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["stride_only", "ptr_shifted", "transposed", "odd_n"])
def test_cross_entropy_strided_and_unaligned(input_dtype, layout):
    """Cross entropy fwd (with and without fused dx) and bwd must derive alignment from
    actual strides/pointers and support odd N bf16 without 16-bit cp.async."""
    from quack.cross_entropy import cross_entropy_bwd_out, cross_entropy_fwd_out

    device = "cuda"
    atol, rtol = (1e-4, 1e-4) if input_dtype == torch.float32 else (2e-2, 2e-2)
    torch.random.manual_seed(0)
    M = 17
    if layout == "stride_only":
        backing = 0.1 * torch.randn(M, 5, device=device, dtype=input_dtype)
        x = backing[:, :4]
        assert x.data_ptr() % 16 == 0 and x.stride() == (5, 1)
    elif layout == "ptr_shifted":
        backing = 0.1 * torch.randn(M, 8, device=device, dtype=input_dtype)
        x = backing[:, 1:5]
        assert x.stride() == (8, 1) and x.data_ptr() % 16 != 0
    elif layout == "transposed":
        x = (0.1 * torch.randn(4, M, device=device, dtype=input_dtype)).t()
        assert x.stride() == (1, 17)
    elif layout == "odd_n":
        x = 0.1 * torch.randn(M, 5, device=device, dtype=input_dtype)

    N = x.size(1)
    target = torch.randint(0, N, (M * 2,), device=device, dtype=torch.int64)[::2]
    weight = (torch.rand(N * 2, device=device, dtype=torch.float32) + 0.1)[::2]

    # Autograd fwd + bwd path.
    x_leaf = x.detach().requires_grad_(True)
    x_ref = x.detach().float().requires_grad_(True)
    loss = cross_entropy(x_leaf, target, weight=weight, reduction="none")
    loss_ref = F.cross_entropy(x_ref, target, weight=weight, reduction="none")
    dloss = torch.randn_like(loss)
    (dx,) = torch.autograd.grad(loss, x_leaf, grad_outputs=dloss)
    (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=dloss, retain_graph=True)
    torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(dx, dx_ref.to(input_dtype), atol=atol, rtol=rtol)

    # Fused fwd+dx path with strided dx output buffer.
    loss_out = torch.empty(M, device=device, dtype=torch.float32)
    lse_out = torch.empty(M, device=device, dtype=torch.float32)
    dx_out = torch.empty(M, N + 1, device=device, dtype=input_dtype)[:, :N]
    cross_entropy_fwd_out(x, target, None, loss_out, lse_out, dx_out, weight)
    (dx_unit_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=torch.ones_like(loss_ref))
    torch.testing.assert_close(loss_out, loss_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(dx_out, dx_unit_ref.to(input_dtype), atol=atol, rtol=rtol)

    # Direct bwd_out with strided dx buffer.
    dx_bwd_out = torch.empty(M, N + 1, device=device, dtype=input_dtype)[:, :N]
    cross_entropy_bwd_out(x, target, dloss, lse_out, dx_bwd_out, weight)
    torch.testing.assert_close(dx_bwd_out, dx_ref.to(input_dtype), atol=atol, rtol=rtol)


def test_cross_entropy_strided_target_logit():
    """2D target_logit with K != N and non-divisible row stride must not inherit x's div."""
    device = "cuda"
    torch.random.manual_seed(0)
    M, N, K = 17, 16, 11
    x = 0.1 * torch.randn(M, N, device=device, dtype=torch.float32)
    tl_backing = 0.1 * torch.randn(M, 13, device=device, dtype=torch.float32)
    target_logit = tl_backing[:, :K]
    assert target_logit.stride() == (13, 1)
    target = torch.randint(0, K, (M,), device=device, dtype=torch.int64)
    loss, lse = cross_entropy_fwd(x, target, target_logit=target_logit, return_lse=True)
    lse_ref = torch.logsumexp(x.float(), dim=-1)
    gathered = target_logit.float().gather(1, target.unsqueeze(1)).squeeze(1)
    loss_ref = lse_ref - gathered
    torch.testing.assert_close(lse, lse_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(loss, loss_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy_weighted_lse_partial(use_compile):
    """Weighted partial-LSE cross entropy: weight length is vocab size V, not lse_partial width."""
    device = "cuda"
    torch.random.manual_seed(0)
    M, V, num_chunks = 17, 1024, 8
    x = (0.1 * torch.randn(M, V, device=device, dtype=torch.bfloat16)).requires_grad_(True)
    target = torch.randint(0, V, (M,), device=device, dtype=torch.int64)
    weight = (torch.rand(2 * V, device=device, dtype=torch.float32) + 0.1)[::2]
    with torch.no_grad():
        lse_partial = x.view(M, num_chunks, V // num_chunks).float().logsumexp(dim=-1)
    function = torch.compile(cross_entropy, fullgraph=True) if use_compile else cross_entropy
    loss = function(x, target, lse_partial=lse_partial, weight=weight, reduction="none")
    dloss = torch.randn_like(loss)
    (dx,) = torch.autograd.grad(loss, x, grad_outputs=dloss)

    x_ref = x.detach().float().requires_grad_(True)
    loss_ref = F.cross_entropy(x_ref, target, weight=weight, reduction="none")
    (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=dloss)
    torch.testing.assert_close(loss, loss_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dx, dx_ref.to(torch.bfloat16), atol=2e-2, rtol=2e-2)


def test_cross_entropy_weight_length_validation():
    # Reject mismatched weight lengths on host instead of indexing OOB in kernel.
    device = "cuda"
    target = torch.zeros(4, device=device, dtype=torch.int64)
    x = torch.zeros(4, 16, device=device)
    lse_partial = x.reshape(4, 2, 8).logsumexp(dim=-1)
    with pytest.raises(AssertionError, match="weight length"):
        cross_entropy_fwd(
            torch.randn(4, 8, device=device, dtype=torch.float32),
            torch.zeros(4, device=device, dtype=torch.int64),
            weight=torch.ones(3, device=device, dtype=torch.float32),
        )
    with pytest.raises(AssertionError, match="weight length"):
        cross_entropy_fwd(
            lse_partial,
            target,
            target_logit=x,
            weight=torch.ones(2, device=device, dtype=torch.float32),
        )
    with pytest.raises(AssertionError, match="weight length"):
        cross_entropy_bwd(
            torch.randn(4, 8, device=device, dtype=torch.float32),
            torch.zeros(4, device=device, dtype=torch.int64),
            torch.ones(4, device=device, dtype=torch.float32),
            torch.zeros(4, device=device, dtype=torch.float32),
            weight=torch.ones(3, device=device, dtype=torch.float32),
        )


def test_cross_entropy_neginf_lse():
    # Non-online path (return_dx=True) with all -inf row must produce -inf LSE, not NaN.
    device = "cuda"
    x_neginf = torch.full((2, 8), float("-inf"), device=device, dtype=torch.float32)
    t_neginf = torch.zeros(2, device=device, dtype=torch.int64)
    _, lse_neginf, dx_neginf = cross_entropy_fwd(
        x_neginf, t_neginf, return_lse=True, return_dx=True
    )
    assert torch.isneginf(lse_neginf).all() and not torch.isnan(lse_neginf).any()
    assert not torch.isnan(dx_neginf).any()


@pytest.mark.parametrize("N", [131076, 150000])
def test_cross_entropy_wide_nonround_padded_cta(N):
    """Wide non-round N leaves the last cluster CTA entirely OOB;
    online_softmax_reduce must not produce NaN."""
    from quack.cute_dsl_utils import max_cluster_size

    props = torch.cuda.get_device_properties()
    dtype = torch.bfloat16
    row_smem_per_cta = N * dtype.itemsize // max_cluster_size(props.major)
    if row_smem_per_cta > props.shared_memory_per_block_optin:
        pytest.skip(f"sm_{props.major}x: exceeds SMEM")
    device = "cuda"
    M = 4
    torch.random.manual_seed(0)
    x = (0.1 * torch.randn(M, N, device=device, dtype=dtype)).requires_grad_(True)
    target = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    loss = cross_entropy(x, target, reduction="none")
    dloss = torch.randn_like(loss)
    (dx,) = torch.autograd.grad(loss, x, grad_outputs=dloss)

    x_ref = x.detach().float().requires_grad_(True)
    loss_ref = F.cross_entropy(x_ref, target, reduction="none")
    (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=dloss)
    assert torch.isfinite(loss).all() and torch.isfinite(dx).all()
    torch.testing.assert_close(loss, loss_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dx, dx_ref.to(dtype), atol=1e-4, rtol=1e-4)
