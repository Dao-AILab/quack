# tests/test_layernorm.py

import math

import pytest
import torch

from quack.cute_dsl_utils import get_device_capacity
from quack.rmsnorm import (
    layernorm_bwd,
    layernorm_fwd,
    layernorm_mean_ref,
    layernorm_ref,
    layernorm_rstd_ref,
)
from quack.rmsnorm_config import (
    RmsNormBwdConfig,
    RmsNormFwdConfig,
    _max_dynamic_smem_bytes,
)

# (atol, rtol) per dtype: fwd is a single normalization, bwd chains two
# reductions (mean/var grads) so its low-precision noise budget is larger.
TOLERANCES_FWD = {
    torch.bfloat16: (1e-2, 1e-2),
    torch.float16: (1e-3, 1e-3),
    torch.float32: (1e-4, 1e-4),
}
TOLERANCES_BWD = {
    torch.bfloat16: (2e-2, 2e-2),
    torch.float16: (5e-3, 5e-3),
    torch.float32: (1e-4, 1e-4),
}


@pytest.mark.parametrize("has_bias", [True, False])
# eps does not change the kernel path, so a single value suffices.
@pytest.mark.parametrize("eps", [1e-6])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16, torch.float32])
# M=4096 makes each persistent CTA iterate multiple rows, exercising the
# 4-slot reduction-buffer cycling and phase flips of the LayerNorm bwd path.
@pytest.mark.parametrize("M", [1, 37, 199, 4096])
@pytest.mark.parametrize(
    "N", [256, 512, 760, 1024, 1128, 2048, 4096, 8192, 12288, 16384, 32768, 65536, 131072, 262144]
)
def test_layernorm_forward_backward(M, N, input_dtype, eps, has_bias):
    """Test LayerNorm fwd + bwd against a float32 torch autograd reference.

    The bwd consumes exactly what the fwd kernel stores (rstd, mean), like a
    training step would. Where the bwd kernel doesn't support the shape, the
    fwd is still validated (skip_bwd), mirroring test_rmsnorm_forward_backward.
    """
    # Skip shapes that exceed per-CTA opt-in dynamic SMEM on lower-SMEM / smaller-cluster GPUs.
    # For the power-of-2 N grid above (all N <= 262144 fit on SM90/SM100 227 KB, max cluster 16):
    # - SM120 (99 KB, max cluster 8): skips fwd for N > 131072 (fp32); skips bwd for
    #   N > 131072 (bf16/fp16) and N > 65536 (fp32).
    # - SM80 (163 KB, no clusters): skips fwd for N > 65536 (bf16/fp16) / N > 32768 (fp32);
    #   skips bwd for N > 32768 (bf16/fp16) / N > 16384 (fp32).
    # - SM86/SM89 (99 KB, no clusters): skips fwd for N > 32768 (bf16/fp16) / N > 16384 (fp32);
    #   skips bwd for N > 16384 (bf16/fp16) / N > 8192 (fp32).
    device = "cuda"
    major, _ = get_device_capacity()
    cap = _max_dynamic_smem_bytes()
    x_bits = input_dtype.itemsize * 8
    vecsize = math.gcd(N, 128 // max(x_bits, 32))  # weight is fp32
    fwd_cfg = RmsNormFwdConfig.from_analytical_heuristic(
        N, x_bits, is_layernorm=True, vecsize=vecsize
    )
    if (
        cap
        and fwd_cfg.smem_bytes(N, x_bits, vecsize=vecsize, arch_major=major, is_layernorm=True)
        > cap
    ):
        pytest.skip(f"sm_{major}x: fwd exceeds {cap} B opt-in SMEM")
    bwd_cfg = RmsNormBwdConfig.from_analytical_heuristic(
        N,
        x_bits,
        x_bits,
        T_hint=M,
        num_acc=1 + int(has_bias),
        vecsize=vecsize,
        is_layernorm=True,
    )
    skip_bwd = bool(
        cap
        and bwd_cfg.smem_bytes(
            N, x_bits, x_bits, vecsize=vecsize, arch_major=major, is_layernorm=True
        )
        > cap
    )

    fwd_atol, fwd_rtol = TOLERANCES_FWD[input_dtype]
    bwd_atol, bwd_rtol = TOLERANCES_BWD[input_dtype]

    torch.random.manual_seed(0)
    # Per-row scale and shift: rstd and mean differ per row and are far from 1 and 0, so bwd
    # bugs in how they enter dx/dw (wrong row, uncentered x_hat) are not hidden.
    row = lambda lo, hi: torch.empty(M, 1, device=device).uniform_(lo, hi)
    x = (torch.randn(M, N, device=device) * row(1, 4) + row(-2, 2)).to(input_dtype)
    weight = torch.randn(N, device=device, dtype=torch.float32)

    # fp32 ground truth: same (dtype-rounded) inputs, all math in fp32.
    x_ref = x.float().requires_grad_()
    w_ref = weight.detach().clone().requires_grad_()
    b_ref = torch.zeros(N, device=device, dtype=torch.float32, requires_grad=True)
    out_ref = torch.nn.functional.layer_norm(x_ref, (N,), w_ref, b_ref, eps=eps)

    out, rstd, mean = layernorm_fwd(x, weight, eps=eps, return_rstd=True, return_mean=True)
    if not skip_bwd:
        # +-0.5 x (out + w) = +-0.5 x w * (1 + x_hat) per row makes both correction terms,
        # mean(x_hat * w * dout) and mean(w * dout), O(1); with independent randn they are
        # O(1/sqrt(N)) and dropping one passes the bf16/fp16 tolerances for large N.
        sign = torch.randn(M, 1, device=device).sign()
        dout = torch.randn(M, N, device=device) + 0.5 * sign * (out_ref.detach() + weight)
        dout = dout.to(input_dtype)
        dx, dw, db = layernorm_bwd(x, weight, dout, rstd, mean, has_bias=has_bias)
        out_ref.backward(dout.float())

    # Forward: shapes, dtypes, numerics.
    assert out.shape == x.shape
    assert out.dtype == input_dtype
    assert rstd.shape == (M,) and rstd.dtype == torch.float32
    assert mean.shape == (M,) and mean.dtype == torch.float32
    torch.testing.assert_close(out, out_ref.detach().to(input_dtype), atol=fwd_atol, rtol=fwd_rtol)
    torch.testing.assert_close(rstd, layernorm_rstd_ref(x, eps=eps), atol=6e-4, rtol=6e-4)
    torch.testing.assert_close(mean, layernorm_mean_ref(x), atol=6e-4, rtol=6e-4)
    if skip_bwd:
        return

    # Backward: shapes, dtypes, numerics.
    assert dx.shape == x.shape and dx.dtype == input_dtype
    assert dw.shape == (N,) and dw.dtype == torch.float32
    torch.testing.assert_close(dx, x_ref.grad.to(input_dtype), atol=bwd_atol, rtol=bwd_rtol)
    # dw/db reduce over M rows in fp32 but in a different summation order than
    # the reference, so the error grows with sqrt(M).
    sum_atol = 5e-6 * (M**0.5) if input_dtype == torch.float32 else 1e-3 * (M**0.5)
    torch.testing.assert_close(dw, w_ref.grad, atol=sum_atol, rtol=1e-3)
    if has_bias:
        assert db.shape == (N,) and db.dtype == torch.float32
        torch.testing.assert_close(db, b_ref.grad, atol=sum_atol, rtol=1e-3)
    else:
        assert db is None


def test_layernorm_fwd_return_arity():
    """Return-arity contract: each (return_rstd, return_mean) toggle pair returns
    the right shape tuple. Numerical correctness (with both flags True) is covered
    by test_layernorm_forward_backward; here we only check that the alternate
    arities don't crash and return the right shapes."""
    device = "cuda"
    M, N = 37, 1024
    torch.random.manual_seed(0)
    x = torch.randn(M, N, device=device, dtype=torch.bfloat16)
    weight = torch.randn(N, device=device, dtype=torch.float32)

    out_r, rstd_only = layernorm_fwd(x, weight, return_rstd=True, return_mean=False)
    assert out_r.shape == x.shape and rstd_only.shape == (M,) and rstd_only.dtype == torch.float32
    out_m, mean_only = layernorm_fwd(x, weight, return_rstd=False, return_mean=True)
    assert out_m.shape == x.shape and mean_only.shape == (M,) and mean_only.dtype == torch.float32
    out_only = layernorm_fwd(x, weight, return_rstd=False, return_mean=False)
    assert isinstance(out_only, torch.Tensor) and out_only.shape == x.shape


def test_layernorm_forward_masks_oob_variance_lanes():
    """Regression: ragged N must not include padding lanes in LayerNorm variance."""
    device = "cuda"
    M, N = 3, 769  # N is not a full copy/reduction tile, so the last tile has OOB lanes.
    eps = 1e-5

    cols = torch.arange(N, device=device, dtype=torch.float32)
    rows = torch.arange(M, device=device, dtype=torch.float32).unsqueeze(1)
    x = 1000.0 + rows * 100.0 + ((cols % 17) - 8.0) / 8.0
    weight = torch.ones(N, device=device, dtype=torch.float32)

    out, rstd, mean = layernorm_fwd(x, weight, eps=eps, return_rstd=True, return_mean=True)
    out_ref = layernorm_ref(x, weight, eps=eps)
    rstd_ref_val = layernorm_rstd_ref(x, eps=eps)
    mean_ref_val = layernorm_mean_ref(x)

    torch.testing.assert_close(out, out_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(rstd, rstd_ref_val, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mean, mean_ref_val, atol=1e-5, rtol=1e-5)


def test_layernorm_input_validation():
    """Test input validation and error handling."""
    device = "cuda"

    # Test 3D input (should fail)
    x_3d = torch.randn(2, 32, 1024, device=device, dtype=torch.float16)
    weight = torch.randn(1024, device=device, dtype=torch.float32)

    with pytest.raises(AssertionError, match="Input must be 2D"):
        layernorm_fwd(x_3d, weight)

    # Test weight dimension mismatch
    x = torch.randn(32, 1024, device=device, dtype=torch.float16)
    weight_wrong = torch.randn(512, device=device, dtype=torch.float32)

    with pytest.raises(
        ValueError, match=r"no kernel for x: float16\[32, 1024\].* weight: float32\[512\]"
    ):
        layernorm_fwd(x, weight_wrong)

    # Test CPU tensors (should fail)
    x_cpu = torch.randn(32, 1024, dtype=torch.float16)
    weight_cpu = torch.randn(1024, dtype=torch.float32)

    # The dispatch key describes CUDA tensors only: there is no kernel for these.
    with pytest.raises(ValueError, match=r"no kernel for x: float16\[32, 1024\] on cpu"):
        layernorm_fwd(x_cpu, weight_cpu)

    # Test unsupported dtype
    x = torch.randn(32, 1024, device=device, dtype=torch.float64)
    weight = torch.randn(1024, device=device, dtype=torch.float32)

    with pytest.raises(AssertionError, match="Unsupported dtype"):
        layernorm_fwd(x, weight)

    # Test wrong weight dtype
    x = torch.randn(32, 1024, device=device, dtype=torch.float16)
    weight_wrong_dtype = torch.randn(1024, device=device, dtype=torch.float16)

    with pytest.raises(AssertionError, match="Weight must be float32"):
        layernorm_fwd(x, weight_wrong_dtype)
