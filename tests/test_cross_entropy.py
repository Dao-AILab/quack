# Copyright (c) 2025, Tri Dao.

import pytest
import torch
import torch.nn.functional as F

from quack.cross_entropy import cross_entropy_fwd, cross_entropy_bwd, cross_entropy


def _assert_dx_row_sums(dx, dx_ref, dloss, target, weight, ignore_index=-100):
    """Ignored rows of dx are 0 and every row sums to dloss * w[t] * (sum(softmax) - 1) = 0.
    The non-target terms are ~1/N, below atol at large N, so the elementwise check misses them
    dropped or leaked; the row sums don't. Tolerance: rounding dx to its dtype (subnormal floor
    included, for fp16) plus 1e-5 relative for the kernels' fast exp / log."""
    valid = target != ignore_index
    assert (dx[~valid] == 0).all(), "dx must be 0 on ignored rows"
    w_t = weight[target.clamp(min=0)] if weight is not None else 1.0
    scale = torch.where(valid, dloss.abs() * w_t, 0.0)
    fi = torch.finfo(dx.dtype)
    tol = (2 * fi.eps + 1e-5) * scale + 2 * fi.eps * fi.tiny * dx.shape[1] + 1e-6
    err = (dx.float().sum(-1) - dx_ref.float().sum(-1)).abs()
    assert (err <= tol).all(), f"dx row sums off by {err.max().item():.3g}"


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
    _assert_dx_row_sums(dx, dx_ref, dloss, target, weight)
    # --- Assertions: with ignore_index ---
    assert dx_ig.shape == x.shape
    assert (loss_ig[ignore_mask] == 0).all(), "Loss should be 0 for ignored indices"
    if (~ignore_mask).any():
        torch.testing.assert_close(
            loss_ig[~ignore_mask], loss_ref_ig[~ignore_mask], atol=atol, rtol=rtol
        )
    torch.testing.assert_close(dx_ig, dx_ref_ig.to(input_dtype), atol=atol, rtol=rtol)
    _assert_dx_row_sums(dx_ig, dx_ref_ig, dloss_ig, target_ig, weight)


@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("N", [128256])
@pytest.mark.parametrize("M", [4096])
@pytest.mark.parametrize("use_compile", [False, True])
def test_cross_entropy_lse_partial(M, N, input_dtype, use_compile):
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
    loss = function(x, target, lse_partial=lse_partial, reduction="none")
    loss_ref = F.cross_entropy(x_ref.float(), target_ref, reduction="none")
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


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fill", [-torch.inf, -1e10, "min"])
@pytest.mark.parametrize("case", ["target", "padding"])
def test_cross_entropy_fully_masked_row(input_dtype, fill, case):
    """Row 0 is all mask fill, row 1 a normal row. A finite fill (-1e10, finfo.min)
    must give torch's loss (log N with a target, 0 as ignore_index padding) and
    fused dx, on both forward paths; the backward must stay finite (exactly 0 for
    padding). An -inf fill gives an -inf LSE and no NaN dx (torch's dx is NaN)."""
    fill = torch.finfo(input_dtype).min if fill == "min" else fill
    finite = fill != -torch.inf
    N = 8  # dx is 1/8 per element on the masked row, far above the tolerance
    x = torch.randn(2, N, device="cuda").to(input_dtype)
    x[0] = fill
    tgt = torch.tensor([-100 if case == "padding" else 3, 5], device="cuda")
    dx_ref = torch.softmax(x.double(), dim=-1)
    dx_ref[torch.arange(2, device="cuda"), tgt.clamp_min(0)] -= 1
    if case == "padding":
        dx_ref[0] = 0
    loss_ref = F.cross_entropy(x.float(), tgt, reduction="none")
    lse_ref = torch.logsumexp(x.float(), dim=-1)
    for return_dx in (True, False):  # retain the exponentials for dx or only compute the loss
        loss, lse, *dx = cross_entropy_fwd(x, tgt, return_lse=True, return_dx=return_dx)
        torch.testing.assert_close(loss, loss_ref, equal_nan=not finite)
        torch.testing.assert_close(lse, lse_ref)
        if return_dx:
            assert not dx[0].isnan().any()
            if finite or case == "padding":
                torch.testing.assert_close(dx[0].double(), dx_ref, atol=1e-2, rtol=1e-2)
    if not finite:
        return
    for reduction in ("none", "mean"):
        torch.testing.assert_close(
            cross_entropy(x, tgt, reduction=reduction),
            F.cross_entropy(x.float(), tgt, reduction=reduction),
        )
    # The backward rebuilds probs from lse, which has lost log N next to the fill:
    # only finiteness on a masked row with a target, exact zeros for padding.
    dx = cross_entropy_bwd(x, tgt, torch.ones(2, device="cuda"), lse)
    assert torch.isfinite(dx).all()
    rows = slice(None) if case == "padding" else slice(1, 2)
    torch.testing.assert_close(dx[rows].double(), dx_ref[rows], atol=1e-2, rtol=1e-2)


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
    target_with_default[0] = -100
    loss_default = function(x, target_with_default)  # Uses default ignore_index=-100
    loss_ref_default = F.cross_entropy(x, target_with_default, reduction="none")
    torch.testing.assert_close(loss_default, loss_ref_default, atol=1e-4, rtol=1e-4)

    # Test int32 and int64 ignore_index extremes across both int32 and int64 targets (reusing
    # one compiled function so Dynamo also exercises symbolic ignore_index values).
    torch.random.manual_seed(0)
    weight = torch.rand(N, device=device, dtype=torch.float16) + 0.1
    weight[0] = torch.inf  # Unused unless class 0 is actually selected.
    ce_fn = torch.compile(cross_entropy, fullgraph=True) if use_compile else cross_entropy
    for target_dtype in (torch.int32, torch.int64):
        for ig in (-100, 0, -(2**31), 2**31 - 1, 2**32 + 3, -(2**32) - 5, -(2**63), 2**63 - 1):
            target = torch.randint(1, N, (M,), device=device, dtype=target_dtype)
            target[1] = 3  # Valid class even when ig wraps to 3 in int32 (2**32 + 3).
            if target_dtype == torch.int64 or -(2**31) <= ig < 2**31:
                target[::4] = ig
            target_ref = target.to(torch.int64)

            for w, w_ref in [(None, None), (weight, weight.float())]:
                for reduction in ("none", "mean"):
                    x_cur = x.detach().clone().requires_grad_()
                    x_ref = x.detach().clone().requires_grad_()
                    loss = ce_fn(x_cur, target, weight=w, ignore_index=ig, reduction=reduction)
                    loss_ref = F.cross_entropy(
                        x_ref, target_ref, weight=w_ref, ignore_index=ig, reduction=reduction
                    )
                    if reduction == "none":
                        dloss = torch.randn_like(loss)
                        (dx,) = torch.autograd.grad(loss, x_cur, grad_outputs=dloss)
                        (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=dloss)
                    else:
                        (dx,) = torch.autograd.grad(loss, x_cur)
                        (dx_ref,) = torch.autograd.grad(loss_ref, x_ref)
                    torch.testing.assert_close(loss, loss_ref, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(dx, dx_ref, atol=1e-4, rtol=1e-4)

            loss_f, lse_f, dx_f = function(
                x, target, weight=weight, ignore_index=ig, return_lse=True, return_dx=True
            )
            x_ref_f = x.detach().clone().requires_grad_()
            loss_ref_f = F.cross_entropy(
                x_ref_f, target_ref, weight=weight.float(), ignore_index=ig, reduction="none"
            )
            (dx_ref_f,) = torch.autograd.grad(
                loss_ref_f, x_ref_f, grad_outputs=torch.ones_like(loss_ref_f)
            )
            torch.testing.assert_close(loss_f, loss_ref_f, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(lse_f, torch.logsumexp(x, dim=-1), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(dx_f, dx_ref_f, atol=1e-4, rtol=1e-4)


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
    _assert_dx_row_sums(dx, dx_ref, dloss, target_ref, weight)
    # Check that losses are zero for ignored indices
    assert (loss_ig[ignore_mask] == 0).all(), "Loss should be 0 for ignored indices"
    # Check accuracy for non-ignored indices
    if (~ignore_mask).any():
        torch.testing.assert_close(
            loss_ig[~ignore_mask], loss_ref_ig[~ignore_mask], atol=atol, rtol=rtol
        )
    torch.testing.assert_close(dx_ig, dx_ref_ig.to(input_dtype), atol=atol, rtol=rtol)
    _assert_dx_row_sums(dx_ig, dx_ref_ig, dloss, target, weight)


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


def test_cross_entropy_class_and_token_weights():
    from quack.cross_entropy import cross_entropy_fwd_out

    torch.manual_seed(42)
    x = torch.randn(5, 128, device="cuda", requires_grad=True)
    target = torch.tensor([7, 7, -100, 23, 0], device=x.device)
    weight = torch.rand(x.size(1), device=x.device)
    # Repeated labels have different token weights; ignored rows must not read NaN.
    loss_weight = torch.tensor([0.25, 2.0, float("nan"), 0.0, 1.0], device=x.device)
    loss_ref = F.cross_entropy(x, target, weight=weight, reduction="none")
    loss_ref = loss_ref * loss_weight.masked_fill(target == -100, 0)
    (dx_ref,) = torch.autograd.grad(loss_ref.sum(), x)

    loss, dx = torch.empty_like(loss_weight), torch.empty_like(x)
    cross_entropy_fwd_out(x.detach(), target, None, loss, None, dx, weight, loss_weight=loss_weight)
    torch.testing.assert_close(loss, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dx, dx_ref, atol=1e-6, rtol=1e-5)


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


def test_cross_entropy_dx_pool_carveout(through_pool, tmp_path):
    """The GPU-blind compiler must account for the staged logits in the occupancy hint."""
    from cutlass import BFloat16, Int64

    from quack.cache import EXPORT_FUNC_NAME
    from quack.cross_entropy import CrossEntropy, CrossEntropySpec

    # A cold key with a padded, clustered tile and different maxima across warps.
    n = 32744
    x = torch.randn(4, n, device="cuda", dtype=torch.bfloat16)
    x[:, -1] = 9
    target = torch.tensor([0, n // 2, n - 2, n - 1], device="cuda")
    (loss, dx), compiled = through_pool(
        lambda: cross_entropy_fwd(x, target, return_dx=True), cold=[CrossEntropy.compile]
    )
    assert compiled == 1
    ref = x.float().requires_grad_()
    loss_ref = F.cross_entropy(ref, target, reduction="none")
    (dx_ref,) = torch.autograd.grad(loss_ref.sum(), ref)
    torch.testing.assert_close(loss, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dx, dx_ref.to(x.dtype), atol=1e-8, rtol=1e-2)

    # Missing launch attributes affect performance, not the numerical result.
    (pool_obj,) = tmp_path.rglob("*.o")
    spec = CrossEntropySpec(
        dtype=BFloat16,
        target_dtype=Int64,
        target_logit_dtype=None,
        target_logit_ndim=None,
        weight_dtype=None,
        loss_weight_dtype=None,
        N=n,
        has_lse=False,
        has_dx=True,
        vecsize=8,
    )
    direct = CrossEntropy.compile.__wrapped__(spec)
    direct_obj = tmp_path / "direct.o"
    direct.export_to_c(object_file_path=str(direct_obj), function_name=EXPORT_FUNC_NAME)
    assert pool_obj.read_bytes() == direct_obj.read_bytes()


def test_cross_entropy_inplace_no_gmem_target_logit_load():
    """target_logit=None must read x[row, target] from sX, emitting zero ld.global on mX (#289)."""
    import math
    import re
    import cutlass.cute as cute
    from cutlass import Float32, Int32
    from quack.compile_utils import make_fake_tensor as fake_tensor
    from quack.cross_entropy import CrossEntropy

    props = torch.cuda.get_device_properties()
    N = 152064 if props.major >= 9 else 16384
    div = math.gcd(128 // Float32.width, N)

    def count_ld_global(with_explicit_tl: bool):
        batch_sym = cute.sym_int()
        tl_cute = (
            fake_tensor(Float32, (batch_sym, cute.sym_int()), divisibility=1, leading_dim=None)
            if with_explicit_tl
            else None
        )
        compiled = cute.compile(
            CrossEntropy(Float32, N, vecsize=div),
            fake_tensor(Float32, (batch_sym, N), div),
            fake_tensor(Int32, (batch_sym,)),
            tl_cute,
            fake_tensor(Float32, (batch_sym,)),
            None,
            fake_tensor(Float32, (batch_sym, N), div),
            None,
            None,
            Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --keep-ptx",
        )
        return re.findall(r"^\s*(?:@\S+\s+)?ld\.global\b.*", compiled.__ptx__, flags=re.M)

    ld_none = count_ld_global(with_explicit_tl=False)
    ld_explicit = count_ld_global(with_explicit_tl=True)
    # target_logit=None loads only mTarget[row] via ld.global (mX uses cp.async into sX),
    # eliminating the extra scalar ld.global emitted for an explicit 2D target_logit.
    assert len(ld_none) == 1, f"Expected 1 ld.global (mTarget only), got {ld_none}"
    assert len(ld_explicit) == len(ld_none) + 1, (
        f"Expected +1 ld.global with explicit target_logit, got {ld_explicit}"
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("N", [5, 6, 64, 1024, 32768, 150000, 152064])
@pytest.mark.parametrize("ignore_index", [-100, 0])
def test_cross_entropy_inplace_dx_bitwise_and_ref(dtype, N, ignore_index):
    """In-place dx=x with target_logit=None must match out-of-place bitwise and PyTorch reference (#289)."""
    from quack.cross_entropy import cross_entropy_fwd_out
    from quack.cute_dsl_utils import max_cluster_size

    props = torch.cuda.get_device_properties()
    row_smem_per_cta = N * dtype.itemsize // max_cluster_size(props.major)
    if row_smem_per_cta + 4096 > props.shared_memory_per_block_optin:
        pytest.skip(f"sm_{props.major}x: exceeds SMEM")

    device = "cuda"
    M = 37
    g = torch.Generator(device=device).manual_seed(N * 13 + M)
    x0 = (torch.randn(M, N, device=device, generator=g) * 2.5).to(dtype)
    target = torch.randint(0, N, (M,), device=device, generator=g)
    # Deterministically pin boundary targets: col 0, last valid col N-1, second vector iteration,
    # and CTA tile boundaries (adjacent CTAs when clustered).
    pinned = [0, N - 1, min(N - 1, 256 * 4 + 3), min(N - 1, N // 2 - 1), min(N - 1, N // 2)]
    for idx_r, col in enumerate(pinned):
        if col >= 0:
            target[idx_r * 2 + 1] = col
    target[::5] = ignore_index
    weight = torch.rand(N, device=device, generator=g, dtype=torch.float32) + 0.1

    loss_sep = torch.empty(M, device=device, dtype=torch.float32)
    lse_sep = torch.empty(M, device=device, dtype=torch.float32)
    dx_sep = torch.empty_like(x0)
    cross_entropy_fwd_out(x0, target, None, loss_sep, lse_sep, dx_sep, weight, ignore_index)

    x_inp = x0.clone()
    loss_inp = torch.empty(M, device=device, dtype=torch.float32)
    lse_inp = torch.empty(M, device=device, dtype=torch.float32)
    cross_entropy_fwd_out(x_inp, target, None, loss_inp, lse_inp, x_inp, weight, ignore_index)

    assert torch.equal(loss_inp, loss_sep)
    assert torch.equal(lse_inp, lse_sep)
    assert torch.equal(x_inp, dx_sep)

    x_ref = x0.float().requires_grad_(True)
    lse_ref = torch.logsumexp(x_ref.detach(), dim=-1)
    loss_ref = F.cross_entropy(
        x_ref, target, weight=weight, reduction="none", ignore_index=ignore_index
    )
    (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=torch.ones_like(loss_ref))
    atol, rtol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 2e-2)
    # LSE must match reference on all rows (including ignored rows, which bwd reads).
    torch.testing.assert_close(lse_inp, lse_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(loss_inp, loss_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_inp, dx_ref.to(dtype), atol=atol, rtol=rtol)


@pytest.mark.long_running
def test_cross_entropy_inplace_fp32_cluster_replay():
    """Repeated fp32 152k-vocab in-place calls on clustered GPUs (#289)."""
    from quack.cross_entropy import cross_entropy_fwd_out
    from quack.cute_dsl_utils import max_cluster_size

    props = torch.cuda.get_device_properties()
    N, M = 152064, 512
    if (
        props.major < 9
        or (N * 4 // max_cluster_size(props.major) + 4096) > props.shared_memory_per_block_optin
    ):
        pytest.skip("Requires SM90+ with enough SMEM for fp32 N=152064")

    device = "cuda"
    g = torch.Generator(device=device).manual_seed(N * 7 + M)
    x0 = torch.randn(M, N, device=device, generator=g, dtype=torch.float32) * 3.0
    target = torch.randint(0, N, (M,), device=device, generator=g)

    loss_ref = F.cross_entropy(x0, target, reduction="none")
    loss_sep = torch.empty(M, device=device, dtype=torch.float32)
    dx_sep = torch.empty_like(x0)
    cross_entropy_fwd_out(x0, target, None, loss_sep, None, dx_sep, None, -100)
    torch.testing.assert_close(loss_sep, loss_ref, atol=1e-4, rtol=1e-4)

    x = torch.empty_like(x0)
    loss = torch.empty(M, device=device, dtype=torch.float32)
    for _ in range(200):
        x.copy_(x0)
        cross_entropy_fwd_out(x, target, None, loss, None, x, None, -100)
        assert torch.equal(loss, loss_sep)


def test_cross_entropy_target_logit_aliasing_and_invalid_targets():
    """Test supported target_logit/dx aliasing cases (target_logit is x, disjoint slices,
    padded-column holes, cloned 1D gathered) and all-ignored + out-of-range label behavior."""
    from quack.cross_entropy import cross_entropy_fwd_out

    device = "cuda"
    M, N = 16, 1024
    torch.random.manual_seed(0)
    slab = 0.1 * torch.randn(2, M, N, device=device, dtype=torch.float32)
    x, tl_disjoint = slab[0], slab[1]
    target = torch.randint(0, N, (M,), device=device, dtype=torch.int64)
    loss = torch.empty(M, device=device, dtype=torch.float32)

    # 1. Disjoint slices sharing one UntypedStorage are valid.
    dx_copy = x.clone()
    slab_work = slab.clone()
    cross_entropy_fwd_out(slab_work[0], target, slab_work[1], loss, None, slab_work[0], None, -100)
    lse_ref = torch.logsumexp(dx_copy, dim=-1)
    loss_ref = lse_ref - tl_disjoint.gather(1, target[:, None])[:, 0]
    torch.testing.assert_close(loss, loss_ref, atol=1e-5, rtol=1e-5)

    # 2. Padded-column layouts (disjoint elements in one allocation) are valid.
    pad_slab = 0.1 * torch.randn(M, N + 1, device=device, dtype=torch.float32)
    for dx_view, tl_view in [
        (pad_slab[:, :N], pad_slab[:, N]),
        (pad_slab[:, :N], pad_slab[0, N].expand(M)),
        (pad_slab[:, 1:], pad_slab[:, 0]),
    ]:
        pad_work = pad_slab.clone()
        dx_w = pad_work[:, :N] if dx_view.storage_offset() == 0 else pad_work[:, 1:]
        tl_w = (
            pad_work[:, N]
            if tl_view.stride(0) != 0 and dx_view.storage_offset() == 0
            else (pad_work[0, N].expand(M) if tl_view.stride(0) == 0 else pad_work[:, 0])
        )
        x_orig = dx_w.clone()
        tl_orig = tl_w.clone()
        cross_entropy_fwd_out(dx_w, target, tl_w, loss, None, dx_w, None, -100)
        torch.testing.assert_close(
            loss, torch.logsumexp(x_orig, dim=-1) - tl_orig, atol=1e-5, rtol=1e-5
        )

    # 3. target_logit is x with dx is x normalizes to the sX path; cloned 1D gathered is disjoint.
    x_same = dx_copy.clone()
    cross_entropy_fwd_out(x_same, target, x_same, loss, None, x_same, None, -100)
    torch.testing.assert_close(
        loss, lse_ref - dx_copy.gather(1, target[:, None])[:, 0], atol=1e-5, rtol=1e-5
    )
    tl_1d_cloned = dx_copy.gather(1, target[:, None]).squeeze(1).clone()
    x_1d_work = dx_copy.clone()
    cross_entropy_fwd_out(x_1d_work, target, tl_1d_cloned, loss, None, x_1d_work, None, -100)
    torch.testing.assert_close(
        loss, torch.logsumexp(dx_copy, dim=-1) - tl_1d_cloned, atol=1e-5, rtol=1e-5
    )

    # 4. All-ignored rows with fused in-place dx + LSE: loss == 0, dx == 0, lse == logsumexp(x).
    x_all_ig = x.clone()
    lse_all_ig = torch.empty(M, device=device, dtype=torch.float32)
    t_all_ig = torch.full((M,), -100, device=device, dtype=torch.int64)
    cross_entropy_fwd_out(x_all_ig, t_all_ig, None, loss, lse_all_ig, x_all_ig, None, -100)
    assert (loss == 0).all() and (x_all_ig == 0).all()
    torch.testing.assert_close(lse_all_ig, torch.logsumexp(x, dim=-1), atol=1e-5, rtol=1e-5)

    # 5. Out-of-range non-ignored targets (negative != ignore_index, >= N, padded tile tail,
    # int64 low-32-bit aliases of valid classes and ignore_index) must write deterministic NaN
    # loss and NaN gradient rows without faulting on weight or sX across fwd, fused dx, bwd,
    # and weighted mean reduction.
    N_unaligned, ignore_index = 1000, -100  # tiler_mn[1] = 1024 -> [1000, 1024) is -inf padding
    w_oob = torch.rand(N_unaligned, device=device, dtype=torch.float32) + 0.5
    target_cases = [
        (
            torch.tensor(
                [
                    3,
                    ignore_index,
                    -1,
                    N_unaligned,
                    1010,
                    (1 << 32) + 5,
                    (1 << 32) + ignore_index,
                    7,
                ],
                device=device,
                dtype=torch.int64,
            ),
            torch.tensor([False, False, True, True, True, True, True, False], device=device),
        ),
        (
            torch.tensor(
                [3, ignore_index, -1, N_unaligned, 1010, 7], device=device, dtype=torch.int32
            ),
            torch.tensor([False, False, True, True, True, False], device=device),
        ),
    ]
    for t_oob, invalid in target_cases:
        M_oob = t_oob.shape[0]
        x_oob = 0.1 * torch.randn(M_oob, N_unaligned, device=device, dtype=torch.float32)
        dloss_oob = torch.randn(M_oob, device=device, dtype=torch.float32)
        lse_oob = torch.logsumexp(x_oob, dim=-1)
        for weight_oob in (None, w_oob):
            x_ref = x_oob[~invalid].requires_grad_(True)
            t_ref = t_oob[~invalid].to(torch.int64)
            loss_ref = F.cross_entropy(
                x_ref, t_ref, weight=weight_oob, reduction="none", ignore_index=ignore_index
            )
            (dx_unit_ref,) = torch.autograd.grad(
                loss_ref, x_ref, grad_outputs=torch.ones_like(loss_ref), retain_graph=True
            )
            (dx_ref,) = torch.autograd.grad(loss_ref, x_ref, grad_outputs=dloss_oob[~invalid])

            # Fused fwd + in-place dx (both target_logit=None and explicit target_logit=x_oob).
            for tl in (None, x_oob):
                loss_oob = torch.full((M_oob,), -42.0, device=device, dtype=torch.float32)
                x_work = x_oob.clone()
                cross_entropy_fwd_out(
                    x_work, t_oob, tl, loss_oob, None, x_work, weight_oob, ignore_index
                )
                assert torch.isnan(loss_oob[invalid]).all()
                torch.testing.assert_close(loss_oob[~invalid], loss_ref, atol=1e-5, rtol=1e-5)
                assert torch.isnan(x_work[invalid]).all()
                torch.testing.assert_close(x_work[~invalid], dx_unit_ref, atol=1e-5, rtol=1e-5)

            # Standalone backward.
            dx_bwd = cross_entropy_bwd(
                x_oob, t_oob, dloss_oob, lse_oob, weight=weight_oob, ignore_index=ignore_index
            )
            assert torch.isnan(dx_bwd[invalid]).all()
            torch.testing.assert_close(dx_bwd[~invalid], dx_ref, atol=1e-5, rtol=1e-5)

        # Weighted reduction="mean" must not OOB-index weight on raw labels.
        x_mean = x_oob.clone().requires_grad_(True)
        loss_mean = cross_entropy(
            x_mean, t_oob, weight=w_oob, ignore_index=ignore_index, reduction="mean"
        )
        assert torch.isnan(loss_mean)
        (dx_mean,) = torch.autograd.grad(loss_mean, x_mean)
        x_mean_ref = x_oob[~invalid].requires_grad_(True)
        loss_mean_ref = F.cross_entropy(
            x_mean_ref,
            t_oob[~invalid].to(torch.int64),
            weight=w_oob,
            ignore_index=ignore_index,
            reduction="mean",
        )
        (dx_mean_ref,) = torch.autograd.grad(loss_mean_ref, x_mean_ref)
        assert torch.isnan(dx_mean[invalid]).all()
        torch.testing.assert_close(dx_mean[~invalid], dx_mean_ref, atol=1e-5, rtol=1e-5)
