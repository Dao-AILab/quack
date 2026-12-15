# Copyright (c) 2025, Tri Dao.

import pytest
import torch

from quack.cute_dsl_utils import get_device_capacity
from quack.linear_cross_entropy import (
    chunked_linear_cross_entropy,
    linear_cross_entropy_func_ref,
    scaled_exp_lce_supported,
    scaled_exp_linear_cross_entropy,
    scaled_exp_linear_cross_entropy_fwd,
)


def _make_loss_weight(target, dtype, ignore_index=-100):
    if dtype is None:
        return None
    weights = torch.rand(*target.shape, 2, device=target.device, dtype=dtype)[..., 0]
    weights[..., ::7] = 0
    weights[target == ignore_index] = float("nan")
    return weights


def _linear_ce_ref(x, weight, target, reduction="mean", ignore_index=-100, loss_weight=None):
    if loss_weight is None:
        return linear_cross_entropy_func_ref(
            x, weight, None, target, ignore_index=ignore_index, reduction=reduction
        )
    loss = linear_cross_entropy_func_ref(
        x, weight, None, target, ignore_index=ignore_index, reduction="none"
    ).float()
    loss = (loss * loss_weight.float().masked_fill(target == ignore_index, 0)).sum()
    return loss if reduction == "sum" else loss / (target != ignore_index).sum()


def _assert_grad_sums(x, weight, weight_pt, target, ignore_index=-100):
    """Ignored rows of dx are 0, and sum_v dW[v] = sum_i (sum_v dlogits[i, v]) x_i is exactly 0.
    The non-target softmax terms are ~1/V: at mean-reduction scale or large V the elementwise
    bounds miss them leaked or dropped, but the vocab sum of dW doesn't. Tolerance: 4x the
    same-dtype baseline's deviation from 0."""
    assert (x.grad[target == ignore_index] == 0).all(), "dx must be 0 on ignored rows"
    vsum = weight.grad.float().sum(0).abs().max()
    assert vsum < 4 * weight_pt.grad.float().sum(0).abs().max() + 1e-5


def _require_scaled_exp(x, weight, chunk_size, reduction="mean"):
    arch = torch.cuda.get_device_capability(x.device)
    if arch not in ((9, 0), (12, 0)) or get_device_capacity(x.device) != arch:
        pytest.skip("scaled-exp LCE requires native SM90 or SM120 dispatch")
    # These shapes must opt in on both architectures, not silently skip the tests.
    assert scaled_exp_lce_supported(x, weight, chunk_size, reduction)


@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("V", [32000, 50264, 128256])
# @pytest.mark.parametrize("V", [32000])
@pytest.mark.parametrize("d", [768, 1024])
# @pytest.mark.parametrize("d", [768])
@pytest.mark.parametrize("B_L", [8, 16, 24])
@pytest.mark.parametrize("chunk_size", [16])
@pytest.mark.parametrize("loss_weight_dtype", [None, torch.float32])
def test_chunked_linear_cross_entropy(
    B_L, d, V, chunk_size, reduction, input_dtype, loss_weight_dtype
):
    """Test chunked linear cross entropy against reference implementation."""
    device = "cuda"
    atol, rtol = 1e-3, 1e-3
    torch.random.manual_seed(0)
    x = (torch.randn(B_L, d, device=device, dtype=input_dtype) * 0.1).requires_grad_()
    weight = (torch.randn(V, d, device=device, dtype=input_dtype) / (d**0.5)).requires_grad_()
    target = torch.randint(0, V, (B_L,), device=device, dtype=torch.int64)
    loss_weight = _make_loss_weight(target, loss_weight_dtype)
    x_ref = x.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    x_pt = x.detach().clone().requires_grad_(True)
    weight_pt = weight.detach().clone().requires_grad_(True)
    loss_ref = _linear_ce_ref(
        x_ref.float(),
        weight_ref.float(),
        target,
        reduction=reduction,
        loss_weight=loss_weight,
    )
    loss_pt = _linear_ce_ref(x_pt, weight_pt, target, reduction=reduction, loss_weight=loss_weight)
    # Chunked implementation
    loss = chunked_linear_cross_entropy(
        x,
        weight,
        target,
        chunk_size=chunk_size,
        reduction=reduction,
        tuned=False,
        loss_weight=loss_weight,
    )
    assert (loss - loss_ref).abs().max() < (
        3 * (loss_pt - loss_ref).abs().max() + 1e-5 * loss_ref.abs().max() + 1e-5
    )
    loss.backward()
    loss_ref.backward()
    loss_pt.backward()
    assert (x.grad - x_ref.grad).abs().max() < 2 * (x_pt.grad - x_ref.grad).abs().max() + 1e-4
    assert (weight.grad - weight_ref.grad).abs().max() < 2 * (
        weight_pt.grad - weight_ref.grad
    ).abs().max() + 1e-4
    _assert_grad_sums(x, weight, weight_pt, target)


@pytest.mark.parametrize("use_scaled_exp", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("V", [1536, 2048])  # full / partial final tile on SM90
@pytest.mark.parametrize("d", [512, 768])  # dx/dw tile_N 256 / 192
@pytest.mark.parametrize("B_L", [128, 600, 1024])  # single chunk / ragged padded / multi-chunk
@pytest.mark.parametrize("loss_weight_dtype", [None, torch.float16, torch.bfloat16, torch.float32])
def test_scaled_exp_linear_cross_entropy(B_L, d, V, reduction, use_scaled_exp, loss_weight_dtype):
    """Scaled-exp pipeline vs fp32 reference at bf16-baseline-relative
    tolerance, across chunk shapes (incl. the padded ragged last chunk) and
    both gemm1 / grad-GEMM tile classes, with ignored targets mixed in.
    use_scaled_exp=False pins the base pipeline at the same shapes."""
    device = "cuda"
    chunk_size = 256
    ignore_index = -100
    torch.random.manual_seed(0)
    x = (torch.randn(B_L, d, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    weight = (torch.randn(V, d, device=device, dtype=torch.bfloat16) / (d**0.5)).requires_grad_()
    target = torch.randint(0, V, (B_L,), device=device, dtype=torch.int64)
    target[torch.rand(B_L, device=device) < 0.15] = ignore_index
    loss_weight = _make_loss_weight(target, loss_weight_dtype)
    if use_scaled_exp:
        _require_scaled_exp(x, weight, chunk_size, reduction)
    x_ref = x.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    x_pt = x.detach().clone().requires_grad_(True)
    weight_pt = weight.detach().clone().requires_grad_(True)
    loss_ref = _linear_ce_ref(
        x_ref.float(),
        weight_ref.float(),
        target,
        reduction=reduction,
        loss_weight=loss_weight,
    )
    loss_pt = _linear_ce_ref(x_pt, weight_pt, target, reduction=reduction, loss_weight=loss_weight)
    loss = chunked_linear_cross_entropy(
        x,
        weight,
        target,
        chunk_size=chunk_size,
        reduction=reduction,
        tuned=False,
        use_scaled_exp=use_scaled_exp,
        loss_weight=loss_weight,
    )
    assert (loss - loss_ref).abs().max() < (
        3 * (loss_pt - loss_ref).abs().max() + 1e-5 * loss_ref.abs().max() + 1e-5
    )
    loss.backward()
    loss_ref.backward()
    loss_pt.backward()
    assert (x.grad - x_ref.grad).abs().max() < 2 * (x_pt.grad - x_ref.grad).abs().max() + 1e-4
    assert (weight.grad - weight_ref.grad).abs().max() < 2 * (
        weight_pt.grad - weight_ref.grad
    ).abs().max() + 1e-4
    _assert_grad_sums(x, weight, weight_pt, target)


@pytest.mark.parametrize("loss_weight_dtype", [None, torch.float32])
def test_scaled_exp_linear_cross_entropy_batched(loss_weight_dtype):
    """(B, L, d) input through the public fn: grads keep the batch shape."""
    device = "cuda"
    B, L, d, V = 3, 100, 768, 1536
    torch.random.manual_seed(2)
    x = (torch.randn(B, L, d, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    weight = (torch.randn(V, d, device=device, dtype=torch.bfloat16) / (d**0.5)).requires_grad_()
    target = torch.randint(0, V, (B, L), device=device, dtype=torch.int64)
    loss_weight = _make_loss_weight(target, loss_weight_dtype)
    _require_scaled_exp(x, weight, 128)
    x_ref = x.detach().float().requires_grad_(True)
    weight_ref = weight.detach().float().requires_grad_(True)
    loss_ref = _linear_ce_ref(
        x_ref.reshape(-1, d),
        weight_ref,
        target.reshape(-1),
        reduction="mean",
        loss_weight=loss_weight.reshape(-1) if loss_weight is not None else None,
    )
    loss = scaled_exp_linear_cross_entropy(
        x, weight, target, chunk_size=128, loss_weight=loss_weight
    )
    assert (loss - loss_ref).abs().max() < 1e-3 * loss_ref.abs().max() + 1e-5
    loss.backward()
    loss_ref.backward()
    assert x.grad.shape == x.shape
    assert (x.grad.float() - x_ref.grad).abs().max() < 1e-2
    assert (weight.grad.float() - weight_ref.grad).abs().max() < 1e-2


@pytest.mark.parametrize("loss_weight_dtype", [None, torch.float32])
def test_chunked_linear_cross_entropy_torch_compile_dispatch(loss_weight_dtype):
    device = "cuda"
    B_L, d, V = 256, 512, 2048
    torch.random.manual_seed(3)
    x0 = torch.randn(B_L, d, device=device, dtype=torch.bfloat16) * 0.1
    w0 = torch.randn(V, d, device=device, dtype=torch.bfloat16) / (d**0.5)
    target = torch.randint(0, V, (B_L,), device=device)
    target[::7] = -100
    loss_weight = _make_loss_weight(target, loss_weight_dtype)
    _require_scaled_exp(x0, w0, 128)

    def f(x, w, loss_weight):
        return chunked_linear_cross_entropy(
            x,
            w,
            target,
            chunk_size=128,
            reduction="sum",
            tuned=False,
            loss_weight=loss_weight,
        )

    compiled = torch.compile(f, fullgraph=True)
    for iteration in range(2 if loss_weight is not None else 1):
        if iteration:
            loss_weight.uniform_()
        x_e, w_e = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        loss_e = f(x_e, w_e, loss_weight)
        loss_e.backward()
        x_c, w_c = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        loss_c = compiled(x_c, w_c, loss_weight)
        loss_c.backward()
        torch.testing.assert_close(loss_c, loss_e.detach(), atol=1e-6, rtol=1e-6)
        assert torch.equal(x_c.grad, x_e.grad), "compiled dx != eager scaled-exp dx"
        assert torch.equal(w_c.grad, w_e.grad), "compiled dw != eager scaled-exp dw"

    def f_mean(x, w, loss_weight):
        return chunked_linear_cross_entropy(
            x, w, target, chunk_size=128, tuned=False, loss_weight=loss_weight
        )

    # Inductor and aten reciprocals may differ by one fp32 ulp for mean reduction.
    compiled_mean = torch.compile(f_mean, fullgraph=True)
    for iteration in range(2 if loss_weight is not None else 1):
        if iteration:
            loss_weight.uniform_()
        x_m, w_m = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        f_mean(x_m, w_m, loss_weight).backward()
        x_mc, w_mc = x0.clone().requires_grad_(), w0.clone().requires_grad_()
        compiled_mean(x_mc, w_mc, loss_weight).backward()
        torch.testing.assert_close(x_mc.grad, x_m.grad, atol=1e-6, rtol=1e-2)
        torch.testing.assert_close(w_mc.grad, w_m.grad, atol=1e-6, rtol=1e-2)


@pytest.mark.parametrize("use_scaled_exp", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("chunk_size", [256, 1024])
@pytest.mark.parametrize("loss_weight_dtype", [None, torch.float32])
def test_chunked_linear_cross_entropy_ignore_index(
    input_dtype, reduction, chunk_size, use_scaled_exp, loss_weight_dtype
):
    """Test chunked linear cross entropy with ignore_index."""
    device = "cuda"
    B_L, d, V = 1024, 512, 2048
    ignore_index = V - 1
    atol, rtol = 1e-3, 1e-3
    torch.random.manual_seed(42)
    x = (torch.randn(B_L, d, device=device, dtype=input_dtype) * 0.1).requires_grad_()
    weight = (torch.randn(V, d, device=device, dtype=input_dtype) / (d**0.5)).requires_grad_()
    target = torch.randint(0, V, (B_L,), device=device, dtype=torch.int64)
    x_ref = x.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    x_pt = x.detach().clone().requires_grad_(True)
    weight_pt = weight.detach().clone().requires_grad_(True)
    # Set some targets to ignore_index
    ignore_mask = torch.rand(B_L, device=device) < 0.2
    target[ignore_mask] = ignore_index
    loss_weight = _make_loss_weight(target, loss_weight_dtype, ignore_index)
    loss_ref = _linear_ce_ref(
        x_ref.float(),
        weight_ref.float(),
        target,
        ignore_index=ignore_index,
        reduction=reduction,
        loss_weight=loss_weight,
    )
    loss_pt = _linear_ce_ref(
        x_pt,
        weight_pt,
        target,
        ignore_index=ignore_index,
        reduction=reduction,
        loss_weight=loss_weight,
    )
    if use_scaled_exp:
        _require_scaled_exp(x, weight, chunk_size, reduction)
    # Chunked implementation
    loss = chunked_linear_cross_entropy(
        x,
        weight,
        target,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        reduction=reduction,
        tuned=False,
        use_scaled_exp=use_scaled_exp,
        loss_weight=loss_weight,
    )
    assert (loss - loss_ref).abs().max() < (
        3 * (loss_pt - loss_ref).abs().max() + 1e-5 * loss_ref.abs().max() + 1e-5
    )
    loss.backward()
    loss_ref.backward()
    loss_pt.backward()
    assert (x.grad - x_ref.grad).abs().max() < 2 * (x_pt.grad - x_ref.grad).abs().max() + 1e-4
    assert (weight.grad - weight_ref.grad).abs().max() < 2 * (
        weight_pt.grad - weight_ref.grad
    ).abs().max() + 1e-4
    _assert_grad_sums(x, weight, weight_pt, target, ignore_index)


@pytest.mark.parametrize("use_scaled_exp", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("chunk_size", [256, 1024])
@pytest.mark.parametrize("loss_weight_dtype", [None, torch.float32])
def test_chunked_linear_cross_entropy_no_grad(
    reduction, chunk_size, use_scaled_exp, loss_weight_dtype
):
    """Loss-only path (no_grad / nothing requires grad): must match the
    training-path loss while skipping the dx/dw GEMMs and fp32 accumulator."""
    device = "cuda"
    B_L, d, V = 1024, 512, 2048
    torch.random.manual_seed(0)
    x = (torch.randn(B_L, d, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_()
    weight = (torch.randn(V, d, device=device, dtype=torch.bfloat16) / (d**0.5)).requires_grad_()
    target = torch.randint(0, V, (B_L,), device=device, dtype=torch.int64)
    loss_weight = _make_loss_weight(target, loss_weight_dtype)
    if use_scaled_exp:
        _require_scaled_exp(x, weight, chunk_size, reduction)
    loss_train = chunked_linear_cross_entropy(
        x,
        weight,
        target,
        chunk_size=chunk_size,
        reduction=reduction,
        tuned=False,
        use_scaled_exp=use_scaled_exp,
        loss_weight=loss_weight,
    )
    with torch.no_grad():
        loss_eval = chunked_linear_cross_entropy(
            x,
            weight,
            target,
            chunk_size=chunk_size,
            reduction=reduction,
            tuned=False,
            use_scaled_exp=use_scaled_exp,
            loss_weight=loss_weight,
        )
    assert not loss_eval.requires_grad
    assert torch.allclose(loss_eval, loss_train.detach(), atol=1e-5, rtol=1e-5)
    loss_frozen = chunked_linear_cross_entropy(
        x.detach(),
        weight.detach(),
        target,
        chunk_size=chunk_size,
        reduction=reduction,
        tuned=False,
        use_scaled_exp=use_scaled_exp,
        loss_weight=loss_weight,
    )
    assert not loss_frozen.requires_grad
    torch.testing.assert_close(loss_frozen, loss_eval, atol=1e-5, rtol=1e-5)
    loss_ref = _linear_ce_ref(
        x.float(),
        weight.float(),
        target,
        reduction=reduction,
        loss_weight=loss_weight,
    )
    torch.testing.assert_close(loss_eval, loss_ref, atol=0.003, rtol=0.003)


@pytest.mark.parametrize("use_scaled_exp", [False, True])
@pytest.mark.parametrize("frozen", ["x", "weight"])
@pytest.mark.parametrize("chunk_size", [256, 1024])  # 1024 = single chunk (deferred-dw edge)
@pytest.mark.parametrize("loss_weight_dtype", [None, torch.float32])
def test_chunked_linear_cross_entropy_partial_grad(
    frozen, chunk_size, use_scaled_exp, loss_weight_dtype
):
    """One input frozen: its gradient GEMMs are skipped, the other's gradient
    is unchanged vs the both-require-grad run."""
    device = "cuda"
    B_L, d, V = 1024, 512, 2048
    torch.random.manual_seed(0)
    x0 = torch.randn(B_L, d, device=device, dtype=torch.bfloat16) * 0.1
    w0 = torch.randn(V, d, device=device, dtype=torch.bfloat16) / (d**0.5)
    target = torch.randint(0, V, (B_L,), device=device, dtype=torch.int64)
    loss_weight = _make_loss_weight(target, loss_weight_dtype)

    if use_scaled_exp:
        _require_scaled_exp(x0, w0, chunk_size)
    x_full, w_full = x0.clone().requires_grad_(), w0.clone().requires_grad_()
    chunked_linear_cross_entropy(
        x_full,
        w_full,
        target,
        chunk_size=chunk_size,
        tuned=False,
        use_scaled_exp=use_scaled_exp,
        loss_weight=loss_weight,
    ).backward()

    x = x0.clone().requires_grad_(frozen != "x")
    w = w0.clone().requires_grad_(frozen != "weight")
    chunked_linear_cross_entropy(
        x,
        w,
        target,
        chunk_size=chunk_size,
        tuned=False,
        use_scaled_exp=use_scaled_exp,
        loss_weight=loss_weight,
    ).backward()
    if frozen == "x":
        assert x.grad is None
        assert torch.allclose(w.grad, w_full.grad, atol=1e-5, rtol=1e-3)
    else:
        assert w.grad is None
        assert torch.allclose(x.grad, x_full.grad, atol=1e-5, rtol=1e-3)


def test_scaled_exp_lce_dw_single_rounding():
    # One token, uniform logits: every non-target dW row is exactly X/V
    # rounded once. Rounding 1/V to bf16 before multiplying gives different bits.
    x = torch.arange(1, 257, device="cuda", dtype=torch.bfloat16)[None, :]
    w = torch.zeros(384, x.size(1), device=x.device, dtype=x.dtype, requires_grad=True)
    _require_scaled_exp(x, w, 128, "sum")
    target = torch.zeros(1, device=x.device, dtype=torch.long)
    scaled_exp_linear_cross_entropy(x, w, target, chunk_size=128, reduction="sum").backward()
    expected = (x.float() / len(w)).to(w.dtype)
    torch.testing.assert_close(w.grad[1:], expected.expand_as(w.grad[1:]), atol=0, rtol=0)


@pytest.mark.parametrize("tile_n,n", [(128, 256), (192, 384), (256, 512), (192, 128), (192, 256)])
def test_scaled_exp_nontarget_guard(tile_n, n):
    # Each target dominates its row. Including even one target in the sum
    # destroys the tiny loss. Exercise every column, including partial tiles.
    torch.manual_seed(42)
    x = torch.eye(n, dtype=torch.bfloat16, device="cuda")
    y = torch.randperm(n, device=x.device)
    w = 24 * x[y.argsort()]
    _require_scaled_exp(x, w, 128, "sum")
    loss, dx, dw = scaled_exp_linear_cross_entropy_fwd(x, w, y, 128, tile_n1=tile_n)
    # X is the identity, so dW is dZ.T and every entry is known analytically.
    other = torch.exp(torch.tensor(-24.0, device=x.device, dtype=torch.float64))
    mass = (n - 1) * other
    dz = torch.ones_like(x, dtype=torch.float64) * (other / (1 + mass))
    dz[torch.arange(n, device=x.device), y] = -mass / (1 + mass)
    torch.testing.assert_close(loss.double(), mass.log1p().expand(n), atol=0, rtol=1e-5)
    torch.testing.assert_close(dw.double(), dz.T, atol=0, rtol=1e-2)
    torch.testing.assert_close(dx.double(), dz @ w.double(), atol=0, rtol=1e-2)


@pytest.mark.parametrize("vocab,gap", [(256, 100), (384, 100), (512, 100), (256, 75)])
def test_scaled_exp_target_tile_rebase(vocab, gap):
    # At gap=100 the unrebased target overflows. At 75 the other entries
    # in the target tile remain representable, so we check their rescaling too.
    x = torch.ones(1, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.zeros(vocab, 256, device=x.device, dtype=x.dtype)
    w[0, 0] = gap
    w.requires_grad_()
    _require_scaled_exp(x, w, 128, "sum")
    y = torch.full((1,), vocab - 1, device=x.device, dtype=torch.long)
    loss = scaled_exp_linear_cross_entropy(x, w, y, chunk_size=128, reduction="sum")
    ref = linear_cross_entropy_func_ref(x.double(), w.double(), None, y, reduction="sum")
    torch.testing.assert_close(loss.double(), ref, atol=1e-5, rtol=0)
    for grad, expected in zip(torch.autograd.grad(loss, (x, w)), torch.autograd.grad(ref, (x, w))):
        torch.testing.assert_close(grad, expected, atol=1e-36, rtol=1e-2)


def test_scaled_exp_negative_ragged_vocab():
    # Three N tiles (last partial), four lanes in the glue reduction. A zero
    # padding logit would dominate the max; a zero padding exponent makes 0*inf.
    x = torch.ones(1, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(512, 256, device=x.device, dtype=x.dtype)
    w[:, 0] = -128
    w.requires_grad_()
    _require_scaled_exp(x, w, 128, "sum")
    y = torch.full((1,), len(w) - 1, device=x.device, dtype=torch.long)
    loss = scaled_exp_linear_cross_entropy(x, w, y, chunk_size=128, reduction="sum", tile_n1=192)
    ref = linear_cross_entropy_func_ref(x.double(), w.double(), None, y, reduction="sum")
    torch.testing.assert_close(loss.double(), ref, atol=1e-5, rtol=0)
    (dw,) = torch.autograd.grad(loss, w)
    (dw_ref,) = torch.autograd.grad(ref, w)
    torch.testing.assert_close(dw, dw_ref, atol=0, rtol=1e-2)


def test_scaled_exp_lce_out_of_range_target():
    """Out-of-range non-ignored labels (-1, V, int64 low-32-bit alias, boundary rows) give NaN loss
    and NaN grad on the bad rows / dW while leaving other rows' dx bitwise identical to ignoring
    them; loss-only gives NaN on out-of-range rows, 0 on ignored rows, and matches fp32 ref."""
    from quack.linear_cross_entropy import _scaled_exp_lce_loss_only

    M, D, V = 128, 192, 1024
    x0 = torch.empty(M, D, device="cuda", dtype=torch.bfloat16)
    w0 = torch.empty(V, D, device="cuda", dtype=torch.bfloat16)
    _require_scaled_exp(x0, w0, M, "sum")
    torch.random.manual_seed(0)
    x0.normal_(0, 0.5)
    w0.normal_(0, D**-0.5)
    t0 = torch.randint(0, V, (M,), device="cuda", dtype=torch.int64)

    # Grad path: int64 (boundary rows 0 and M-1, interior rows, int64 low-32-bit alias) and int32
    bad_rows = [0, 5, 9, M - 1]
    good_mask = torch.ones(M, dtype=torch.bool, device="cuda")
    good_mask[bad_rows] = False

    def run(t_base, labels):
        x, w, t = x0.clone().requires_grad_(), w0.clone().requires_grad_(), t_base.clone()
        t[bad_rows] = torch.tensor(labels, device="cuda", dtype=t.dtype)
        loss = chunked_linear_cross_entropy(x, w, t, M, reduction="sum", use_scaled_exp=True)
        loss.backward()
        return loss.detach(), x.grad, w.grad

    for dtype, bad_labels in [
        (torch.int64, [-1, V, 3 + 2**32, V + 17]),
        (torch.int32, [-1, V, -(1 << 31), V + 17]),
    ]:
        t_base = t0.to(dtype)
        loss_ref, dx_ref, _ = run(t_base, [-100] * len(bad_rows))
        loss, dx, dw = run(t_base, bad_labels)
        assert torch.isfinite(loss_ref) and torch.isnan(loss)
        assert torch.isnan(dx[bad_rows]).all() and torch.isnan(dw).all()
        torch.testing.assert_close(dx[good_mask], dx_ref[good_mask], atol=0, rtol=0)

    # Loss-only path: per-row NaN on out-of-range, 0 on ignored, ref match on valid rows
    t = t0.clone()
    t[:4] = torch.tensor([-1, V, 3 + 2**32, -100], device="cuda")
    with torch.no_grad():
        loss_rows = _scaled_exp_lce_loss_only(x0, w0, t, -100)
        loss_pub = chunked_linear_cross_entropy(x0, w0, t, M, reduction="sum", use_scaled_exp=True)
    logits = x0[4:].float() @ w0.float().T
    ref = torch.logsumexp(logits, -1) - logits.gather(1, t[4:, None])[:, 0]
    assert torch.isnan(loss_rows[:3]).all() and loss_rows[3] == 0
    assert torch.isnan(loss_pub)
    torch.testing.assert_close(loss_rows[4:], ref, atol=2e-2, rtol=1e-2)


def test_lce_glue_int64_row_offsets():
    """chunk * V > 2^31 (issue #305): the glue's E[i, y] target-fix store must use 64-bit row
    offsets. Rows past 2^31 / V must match a run on a short tail slice of the same chunk (whose
    offsets fit in int32), and the target fix must be the only write into E."""
    from quack.linear_cross_entropy import lce_glue

    M, D, V = 16384, 64, 131200  # (M - 1) * V + V - 1 > 2^31 - 1
    tile_n1 = 128
    T = V // tile_n1
    torch.random.manual_seed(0)
    kk = torch.randint(-3, 4, (M, T), device="cuda").float()
    sum_exp = torch.rand(M, T, device="cuda") + 0.5
    zy = torch.randn(M, device="cuda")
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    target = torch.randint(0, V, (M,), device="cuda")
    target[-1] = V - 1

    def run(rows):
        m = len(range(M)[rows])
        E = torch.zeros(m, V, device="cuda", dtype=torch.bfloat16)
        loss, v = torch.empty(m, device="cuda"), torch.empty(m, device="cuda")
        xs = torch.empty(m, D, device="cuda", dtype=torch.bfloat16)
        args = (kk[rows], sum_exp[rows], x[rows], target[rows], zy[rows], E, loss, None, v, xs)
        lce_glue(*args, tile_n1)
        return E, loss, v, xs

    E, loss, v, xs = run(slice(None))
    tail = M - 128
    E_t, loss_t, v_t, xs_t = run(slice(tail, None))
    assert torch.isfinite(E_t[torch.arange(128), target[tail:]]).all()
    assert torch.equal(E[tail:], E_t)
    assert torch.equal(loss[tail:], loss_t) and torch.equal(v[tail:], v_t)
    assert torch.equal(xs[tail:], xs_t)
    assert E.count_nonzero() == (E[torch.arange(M), target] != 0).sum()


@pytest.mark.parametrize("use_scaled_exp", [False, True])
def test_linear_cross_entropy_loss_weight_validation(use_scaled_exp):
    x = torch.zeros(8, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(256, 128, device=x.device, dtype=x.dtype)
    target = torch.zeros(8, device=x.device, dtype=torch.long)
    # The same number of elements is not enough: validate before flattening.
    with pytest.raises(ValueError, match="loss_weight must have the same shape as target"):
        chunked_linear_cross_entropy(
            x, w, target, use_scaled_exp=use_scaled_exp, loss_weight=x[:, :1]
        )
    with pytest.raises(ValueError, match="loss_weight must be an fp16/bf16/fp32 tensor"):
        chunked_linear_cross_entropy(
            x, w, target, use_scaled_exp=use_scaled_exp, loss_weight=target
        )
    loss_weight = torch.ones_like(target, dtype=torch.float32, requires_grad=True)
    for training in (False, True):
        with pytest.raises(ValueError, match="loss_weight must not require gradients"):
            chunked_linear_cross_entropy(
                x.requires_grad_(training),
                w,
                target,
                use_scaled_exp=use_scaled_exp,
                loss_weight=loss_weight,
            )


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_scaled_exp_unit_weights_square_dx(reduction):
    torch.manual_seed(23)
    x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) / 8).requires_grad_()
    _require_scaled_exp(x, w, 128, reduction)
    target = torch.randint(256, (128,), device="cuda")
    target[::11] = -100
    loss = scaled_exp_linear_cross_entropy(x, w, target, chunk_size=128, reduction=reduction)
    weighted_loss = scaled_exp_linear_cross_entropy(
        x,
        w,
        target,
        chunk_size=128,
        reduction=reduction,
        loss_weight=torch.ones((), device=x.device).expand_as(target),  # stride 0
    )
    torch.testing.assert_close(weighted_loss, loss, rtol=0, atol=0)
    grads = torch.autograd.grad(loss, (x, w))
    weighted_grads = torch.autograd.grad(weighted_loss, (x, w))
    for actual, expected in zip(weighted_grads, grads):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
