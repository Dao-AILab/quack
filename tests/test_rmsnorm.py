# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.

import math

import pytest
import torch

from quack.autotuner import AutotuneConfig
from quack.cute_dsl_utils import get_device_capacity
from quack.rmsnorm import (
    RMSNorm,
    RMSNormBackward,
    _compile_rmsnorm_bwd_kernel,
    _compile_rmsnorm_fwd_kernel,
    layernorm_bwd,
    layernorm_fwd,
    layernorm_mean_ref,
    layernorm_ref,
    layernorm_rstd_ref,
    rmsnorm,
    rmsnorm_bwd,
    rmsnorm_bwd_ref,
    rmsnorm_bwd_tuned,
    rmsnorm_fwd,
    rmsnorm_fwd_tuned,
    rmsnorm_ref,
)
from quack.rmsnorm_config import (
    RmsNormBwdConfig,
    RmsNormFwdConfig,
    _max_dynamic_smem_bytes,
    prune_invalid_rmsnorm_bwd_configs,
    prune_invalid_rmsnorm_fwd_configs,
    resolve_rmsnorm_fwd_config,
)

torch._dynamo.config.cache_size_limit = 1024
torch._dynamo.config.accumulated_cache_size_limit = 1024

TOLERANCES = {
    torch.bfloat16: 1e-1,
    torch.float16: 1e-2,
    torch.float32: 1e-4,
}


# Grid-reduction rationale: eps does not change the kernel path, fp16 weight_dtype
# shares the 16-bit weight-load codegen with bf16, and the dropped N / M values are
# interior to regimes already covered by their neighbors.
@pytest.mark.parametrize("eps", [1e-6])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32, None])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16, torch.float32])
# @pytest.mark.parametrize("input_dtype", [torch.float32])
@pytest.mark.parametrize(
    "N",
    [192, 256, 760, 1024, 1128, 4096, 32768, 131072, 262144],
)
# @pytest.mark.parametrize("M", [1])
@pytest.mark.parametrize("M", [1, 199, 8 * 1024])
@pytest.mark.parametrize("use_compile", [False, True])
# @pytest.mark.parametrize("use_compile", [False])
def test_rmsnorm_forward_backward(M, N, input_dtype, weight_dtype, eps, use_compile):
    """Test RMSNorm forward pass against reference implementation."""
    if N >= 256 * 1024 and input_dtype == torch.float32 and M >= 8 * 1024:
        pytest.skip("Skipping large tensor test for float32 to avoid OOM")
    # Skip shapes that exceed per-CTA opt-in dynamic SMEM on lower-SMEM / smaller-cluster GPUs.
    # For the power-of-2 N grid above (all N <= 262144 fit on SM90/SM100 227 KB, max cluster 16):
    # - SM120 (99 KB, max cluster 8): skips fwd for N > 131072 (fp32); skips bwd for
    #   N > 131072 (bf16/fp16) and N > 65536 (fp32).
    # - SM80 (163 KB, no clusters): skips fwd for N > 65536 (bf16/fp16) / N > 32768 (fp32);
    #   skips bwd for N > 32768 (bf16/fp16) / N > 16384 (fp32).
    # - SM86/SM89 (99 KB, no clusters): skips fwd for N > 32768 (bf16/fp16) / N > 16384 (fp32);
    #   skips bwd for N > 16384 (bf16/fp16) / N > 8192 (fp32).
    major, _ = get_device_capacity()
    cap = _max_dynamic_smem_bytes()
    x_bits = input_dtype.itemsize * 8
    w_bits = weight_dtype.itemsize * 8 if weight_dtype is not None else x_bits
    vecsize = math.gcd(N, 128 // max(x_bits, w_bits))
    fwd_cfg = RmsNormFwdConfig.from_analytical_heuristic(N, x_bits, vecsize=vecsize)
    if cap and fwd_cfg.smem_bytes(N, x_bits, vecsize=vecsize, arch_major=major) > cap:
        pytest.skip(f"sm_{major}x: fwd exceeds {cap} B opt-in SMEM")
    bwd_cfg = RmsNormBwdConfig.from_analytical_heuristic(
        N, x_bits, x_bits, T_hint=M, num_acc=int(weight_dtype is not None), vecsize=vecsize
    )
    skip_bwd = bool(
        cap and bwd_cfg.smem_bytes(N, x_bits, x_bits, vecsize=vecsize, arch_major=major) > cap
    )
    torch.cuda.empty_cache()
    device = "cuda"
    atol = TOLERANCES[input_dtype]
    torch.random.manual_seed(0)
    x = torch.randn(M, N, device=device, dtype=input_dtype, requires_grad=True)
    if weight_dtype is not None:
        weight = torch.randn(N, device=device, dtype=weight_dtype, requires_grad=True)
    else:
        weight = None
    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_() if weight is not None else None
    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm
    # Compile ref for large inputs so eager autograd intermediates don't OOM 32 GiB GPUs (e.g. 5090).
    compile_ref = N >= 128 * 1024 and M >= 8 * 1024
    ref_function = torch.compile(rmsnorm_ref) if compile_ref else rmsnorm_ref
    # Run all kernel calls (fwd + bwd) first, then do numerical assertions.
    # and bwd kernels to be dispatched (and therefore compiled). `assert_close` raises
    # on fake tensors, so run all kernel calls FIRST, then do numerical assertions.
    out = function(x, weight, eps=eps)
    out_ref = ref_function(x_ref, weight_ref, eps=eps)
    if not skip_bwd:
        grad_out = torch.randn_like(out)
        torch.cuda.synchronize()
        out.backward(grad_out)
        out_ref.backward(grad_out)

    assert out.shape == x.shape
    assert out.dtype == input_dtype
    # assert_close upcasts both operands to fp32 and allocates diff/mask
    # temporaries (~7x the operand size). For the largest shapes here (4 GiB
    # operands on top of 28 GiB of live tensors) that transient pushed peak
    # memory to ~56 GiB. Chunk the comparison for operands >= 1 GiB, and free
    # each tensor as soon as it has been checked, keeping the peak at ~30 GiB.
    n_chunks = 16 if x.numel() * x.element_size() >= 2**30 else 1

    def assert_close(actual, expected, atol):
        for actual_c, expected_c in zip(actual.chunk(n_chunks), expected.chunk(n_chunks)):
            torch.testing.assert_close(actual_c, expected_c, atol=atol, rtol=1e-3)

    assert_close(out, out_ref, atol)
    if skip_bwd:
        return
    del out, out_ref, grad_out
    assert_close(x.grad, x_ref.grad, atol)
    x.grad = x_ref.grad = None
    if weight_dtype is not None:
        if weight_dtype == torch.float32:
            # Kernel and reference reduce dout*x_hat in float32 but in different summation
            # orders, so the error grows with sqrt(M) (number of rows being reduced).
            weight_atol = 5e-6 * (M**0.5)
        else:
            # bf16/fp16: different reduction orders can land on different ULPs.
            # Tolerance = 1 ULP at the magnitude of the largest gradient.
            weight_atol = 2 * torch.finfo(weight_dtype).eps * weight_ref.grad.abs().max()
        torch.testing.assert_close(weight.grad, weight_ref.grad, atol=weight_atol, rtol=1e-3)


@pytest.mark.parametrize("use_compile", [False, True])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("N", [1024, 4096, 32768])
@pytest.mark.parametrize("M", [1, 199, 8 * 1024])
def test_rmsnorm_weight_offset(M, N, input_dtype, weight_dtype, use_compile):
    """Gemma-style RMSNorm: out = x_hat * (1 + w) with zero-init weight, fwd + bwd."""
    device = "cuda"
    atol = TOLERANCES[input_dtype]
    torch.random.manual_seed(0)
    x = torch.randn(M, N, device=device, dtype=input_dtype, requires_grad=True)
    # Zero-init plus noise: the regime weight_offset=1.0 exists for. A plain
    # w-multiply bug would show up as out ≈ 0 instead of out ≈ x_hat.
    weight = (0.1 * torch.randn(N, device=device, dtype=weight_dtype)).requires_grad_()
    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm

    out = function(x, weight, weight_offset=1.0)
    out_ref = rmsnorm_ref(x_ref, weight_ref, weight_offset=1.0)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    out_ref.backward(grad_out)

    torch.testing.assert_close(out, out_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=1e-3)
    # dw is unaffected by the offset (d out/d w is x_hat either way); same
    # summation-order tolerances as test_rmsnorm_forward_backward.
    if weight_dtype == torch.float32:
        weight_atol = 5e-6 * (M**0.5)
    else:
        weight_atol = 2 * torch.finfo(weight_dtype).eps * weight_ref.grad.abs().max()
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=weight_atol, rtol=1e-3)


@pytest.mark.parametrize("use_compile", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_rmsnorm_noncontiguous_grad(input_dtype, use_compile):
    """Test RMSNorm with 3D input where backward produces non-contiguous gradients (issue #88)."""
    device = "cuda"
    atol = TOLERANCES[input_dtype]
    torch.random.manual_seed(0)
    # 3D input: backward grad from .sum() is non-contiguous after reshape
    x = torch.randn(2, 1024, 256, device=device, dtype=input_dtype, requires_grad=True)
    w = torch.ones(256, device=device, dtype=torch.float32)
    x_ref = x.detach().clone().requires_grad_()
    w_ref = w.detach().clone()
    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm
    out = function(x, w, eps=1e-6)
    out_ref = rmsnorm_ref(x_ref, w_ref, eps=1e-6)
    out.sum().backward()
    out_ref.sum().backward()
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=1e-3)


def test_rmsnorm_compile_2d_then_4d():
    """Regression test: torch.compile(rmsnorm) must work when called first with 2D input
    (standard) then 4D input (per-head), without dynamo.reset() in between."""
    torch._dynamo.reset()
    f = torch.compile(rmsnorm, fullgraph=True)
    device = "cuda"
    atol = TOLERANCES[torch.bfloat16]

    # Step 1: 2D input, 1D weight
    x = torch.randn(32, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, device=device, dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    w_ref = w.detach().clone().requires_grad_()
    out = f(x, w, eps=1e-5)
    out_ref = rmsnorm_ref(x_ref, w_ref, eps=1e-5)
    out.sum().backward()
    out_ref.sum().backward()
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=1e-3)

    # Step 2: 4D input, 2D per-head weight + bias + residual (different rank, different args)
    x4 = torch.randn(2, 16, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(4, 64, device=device, dtype=torch.float32, requires_grad=True)
    b2 = torch.randn(4, 64, device=device, dtype=torch.float32, requires_grad=True)
    r4 = torch.randn(2, 16, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    x4_ref = x4.detach().clone().requires_grad_()
    w2_ref = w2.detach().clone().requires_grad_()
    b2_ref = b2.detach().clone().requires_grad_()
    r4_ref = r4.detach().clone().requires_grad_()
    out2 = f(x4, w2, bias=b2, residual=r4, eps=1e-6)
    out2_ref = rmsnorm_ref(x4_ref, w2_ref, bias=b2_ref, residual=r4_ref, eps=1e-6)
    if isinstance(out2_ref, tuple):
        out2_ref = out2_ref[0]
    out2.sum().backward()
    out2_ref.sum().backward()
    torch.testing.assert_close(out2, out2_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x4.grad, x4_ref.grad, atol=atol, rtol=1e-3)
    torch.testing.assert_close(w2.grad, w2_ref.grad, atol=atol, rtol=1e-3)
    torch.testing.assert_close(b2.grad, b2_ref.grad, atol=atol, rtol=1e-3)
    torch.testing.assert_close(r4.grad, r4_ref.grad, atol=atol, rtol=1e-3)


@pytest.mark.parametrize("use_compile", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("use_bias,use_residual", [(False, False), (True, True)])
@pytest.mark.parametrize(
    "B,S,H,D",
    [
        (2, 16, 4, 64),  # typical multi-head QK rmsnorm
        (1, 1, 32, 128),  # single token, many heads (different smem layout per head)
    ],
)
def test_rmsnorm_qk(B, S, H, D, use_compile, input_dtype, use_bias, use_residual):
    device = "cuda"
    eps = 1e-6
    atol = TOLERANCES[input_dtype]
    torch.random.manual_seed(0)

    x = torch.randn(B, S, H, D, device=device, dtype=input_dtype, requires_grad=True)
    weight = torch.randn(H, D, device=device, dtype=torch.float32, requires_grad=True)
    bias = (
        torch.randn(H, D, device=device, dtype=torch.float32, requires_grad=True)
        if use_bias
        else None
    )
    residual = (
        torch.randn(B, S, H, D, device=device, dtype=input_dtype, requires_grad=True)
        if use_residual
        else None
    )

    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    bias_ref = bias.detach().clone().requires_grad_() if bias is not None else None
    residual_ref = residual.detach().clone().requires_grad_() if residual is not None else None

    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm
    out = function(x, weight, bias=bias, residual=residual, eps=eps)
    out_ref = rmsnorm_ref(x_ref, weight_ref, bias=bias_ref, residual=residual_ref, eps=eps)
    if residual is not None:
        out_ref = out_ref[0]

    grad_out = torch.randn_like(out)
    torch.cuda.synchronize()
    out.backward(grad_out)
    out_ref.backward(grad_out)

    torch.testing.assert_close(out, out_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=1e-3)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=atol, rtol=1e-3)
    if bias is not None:
        torch.testing.assert_close(bias.grad, bias_ref.grad, atol=atol, rtol=1e-3)
    if residual is not None:
        torch.testing.assert_close(residual.grad, residual_ref.grad, atol=atol, rtol=1e-3)


@pytest.mark.parametrize("use_compile", [False, True])
# @pytest.mark.parametrize("use_compile", [False])
def test_rmsnorm_strided_tensor(use_compile):
    """Test RMSNorm with strided tensor input where shape is (8, 4096, 512) and stride is (sth, 576, 1)."""
    device = "cuda"
    dtype = torch.bfloat16
    atol = 1e-1
    eps = 1e-5
    # Create a larger tensor with 576 features
    full_tensor = torch.randn(8, 4096, 576, device=device, dtype=dtype)
    # Take a slice of the top 512 dimensions - this creates a strided view
    x = full_tensor[:, :, :512].detach().requires_grad_()
    # Create weight tensor
    weight = torch.randn(512, device=device, dtype=torch.float32, requires_grad=True)
    # Reference implementation
    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm
    out = function(x, weight, eps=eps)
    out_ref = rmsnorm_ref(x_ref, weight_ref, eps=eps)
    grad_out = torch.randn_like(out)
    torch.cuda.synchronize()
    out.backward(grad_out)
    out_ref.backward(grad_out)
    assert out.shape == x.shape
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=1e-3)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=atol, rtol=1e-3)


@pytest.mark.parametrize("eps", [1e-5])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "N",
    [131072, 262144],
    # [262144]
)
@pytest.mark.parametrize("M", [32 * 1024])
@pytest.mark.parametrize("use_compile", [False, True])
def test_rmsnorm_large_tensor(M, N, input_dtype, eps, use_compile):
    """Test RMSNorm forward pass against reference implementation."""
    n_chunks = 16
    # x + out must be fully materialized for the kernel call (irreducible);
    # the reference is computed and compared one M/n_chunks-row chunk at a
    # time (rmsnorm is row-wise, so chunking over M is exact), so out_ref
    # never fully materializes. Budget: 2 full tensors + ~3 chunk-sized
    # temporaries (out_ref chunk, diff, abs). Gate on *free* memory so a
    # partially-occupied GPU on a shared machine skips instead of OOMing.
    peak_bytes = 2 * M * N * 2 + 3 * (M // n_chunks) * N * 2
    # Release cache reserved by earlier tests in this worker before measuring,
    # otherwise it counts as "used" and forces a spurious skip.
    torch.cuda.empty_cache()
    free_bytes = torch.cuda.mem_get_info()[0]
    if peak_bytes > free_bytes * 0.9:
        pytest.skip(
            f"Insufficient free VRAM ({free_bytes // 2**30} GiB free,"
            f" need ~{peak_bytes // 2**30} GiB)"
        )
    device = "cuda"
    atol = TOLERANCES[input_dtype]
    torch.random.manual_seed(0)
    x = torch.randn(M, N, device=device, dtype=input_dtype, requires_grad=False)
    weight = torch.randn(N, device=device, dtype=torch.float32, requires_grad=False)
    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm
    out = function(x, weight, eps=eps)
    # Need to compile the ref, otherwise it OOMs. All chunks share one shape,
    # so only the first chunk pays the compile.
    rmsnorm_compiled = torch.compile(rmsnorm_ref)
    for x_c, out_c in zip(x.chunk(n_chunks), out.chunk(n_chunks)):
        out_ref_c = rmsnorm_compiled(x_c, weight, eps=eps)
        assert (out_c - out_ref_c).abs().max() < atol


def test_rmsnorm_input_validation():
    """Test input validation and error handling."""
    device = "cuda"

    # Test 3D input (should now work since rmsnorm was updated to accept 3D inputs)
    x_3d = torch.randn(2, 32, 1024, device=device, dtype=torch.float16)
    weight = torch.randn(1024, device=device, dtype=torch.float32)

    # This should not raise an exception now
    out = rmsnorm(x_3d, weight)
    # Verify output shape matches input shape
    assert out.shape == x_3d.shape
    # Verify output dtype matches input dtype
    assert out.dtype == x_3d.dtype

    # Test weight dimension mismatch
    x = torch.randn(32, 1024, device=device, dtype=torch.float16)
    weight_wrong = torch.randn(512, device=device, dtype=torch.float32)

    with pytest.raises(ValueError, match="Mismatched mW.shape[0]*"):
        rmsnorm(x, weight_wrong)

    # Test CPU tensors (should fail)
    x_cpu = torch.randn(32, 1024, dtype=torch.float16)
    weight_cpu = torch.randn(1024, dtype=torch.float32)

    # Eager calls bypass the torch.library dispatcher, so TVM-FFI performs the
    # device validation directly.
    with pytest.raises(ValueError, match="expected device_type=cuda"):
        rmsnorm(x_cpu, weight_cpu)

    # Test unsupported dtype
    x = torch.randn(32, 1024, device=device, dtype=torch.float64)
    weight = torch.randn(1024, device=device, dtype=torch.float32)

    with pytest.raises(AssertionError, match="Unsupported dtype"):
        rmsnorm(x, weight)

    # Test wrong weight dtype
    x = torch.randn(32, 1024, device=device, dtype=torch.float16)
    weight_wrong_dtype = torch.randn(1024, device=device, dtype=torch.float64)

    with pytest.raises(AssertionError, match="Weight must be float32, float16 or bfloat16"):
        rmsnorm(x, weight_wrong_dtype)


def test_rmsnorm_compile_cache():
    """Test that compile cache works correctly for repeated calls."""
    device = "cuda"
    M, N = 32, 1024
    eps = 1e-6

    # Clear cache
    _compile_rmsnorm_fwd_kernel.cache_clear()
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 0

    x1 = torch.randn(M, N, device=device, dtype=torch.float16)
    weight1 = torch.randn(N, device=device, dtype=torch.float32)

    # First call should compile
    out1 = rmsnorm_fwd(x1, weight1, eps=eps)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 1

    # Same shape should reuse cache
    x2 = torch.randn(M, N, device=device, dtype=torch.float16)
    weight2 = torch.randn(N, device=device, dtype=torch.float32)
    out2 = rmsnorm_fwd(x2, weight2, eps=eps)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 1

    # Changing batch size should reuse cache
    x2 = torch.randn(M * 2, N, device=device, dtype=torch.float16)
    weight2 = torch.randn(N, device=device, dtype=torch.float32)
    out2 = rmsnorm_fwd(x2, weight2, eps=eps)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 1

    # Different shape should create new cache entry
    x3 = torch.randn(M, N * 2, device=device, dtype=torch.float16)
    weight3 = torch.randn(N * 2, device=device, dtype=torch.float32)
    out3 = rmsnorm_fwd(x3, weight3, eps=eps)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 2

    # Different dtype should create new cache entry
    x4 = torch.randn(M, N, device=device, dtype=torch.float32)
    weight4 = torch.randn(N, device=device, dtype=torch.float32)
    out4 = rmsnorm_fwd(x4, weight4, eps=eps)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 3


@pytest.mark.parametrize("is_layernorm", [False, True])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_rmsnorm_fwd_compile_cache_shares_N(input_dtype, is_layernorm):
    """Row widths covered by the same tiles share one compiled kernel, in either call order."""
    device = "cuda"
    M, eps = 37, 1e-6
    # With tpr=128 and 16-byte fp32 weight loads (vecsize=4, quantum=512), these share a
    # 2560-wide tile; 2560 fills it exactly (static_N=True) and gets its own kernel.
    Ns = [2056, 2176, 2304, 2556, 2560]
    for order in (Ns, Ns[::-1]):
        _compile_rmsnorm_fwd_kernel.cache_clear()
        for N in order:
            torch.random.manual_seed(N)
            x = torch.randn(M, N, device=device, dtype=input_dtype)
            weight = torch.randn(N, device=device, dtype=torch.float32)
            if is_layernorm:
                out, rstd, mean = layernorm_fwd(
                    x, weight, eps=eps, return_rstd=True, return_mean=True
                )
                torch.testing.assert_close(
                    out, layernorm_ref(x, weight, eps=eps), atol=TOLERANCES[input_dtype], rtol=1e-3
                )
                torch.testing.assert_close(
                    rstd, layernorm_rstd_ref(x, eps=eps), atol=1e-4, rtol=1e-3
                )
                torch.testing.assert_close(mean, layernorm_mean_ref(x), atol=1e-4, rtol=1e-3)
            else:
                out, _, rstd = rmsnorm_fwd(x, weight, eps=eps, store_rstd=True)
                torch.testing.assert_close(
                    out, rmsnorm_ref(x, weight, eps=eps), atol=TOLERANCES[input_dtype], rtol=1e-3
                )
                rstd_ref = torch.rsqrt(x.float().square().mean(-1) + eps)
                torch.testing.assert_close(rstd, rstd_ref, atol=1e-4, rtol=1e-3)
        assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 2


def test_rmsnorm_fwd_compile_cache_shares_N_layernorm_tpr32():
    """LayerNorm keeps tpr=32 up to N=1536 and shares tiles cleanly across the boundary."""
    device = "cuda"
    M, eps = 37, 1e-6
    _compile_rmsnorm_fwd_kernel.cache_clear()
    # bf16/fp32 (vecsize=4): tpr=32 has quantum=128 so [1416, 1472, 1528] share tile_N=1536
    # (1 compile), 1536 fills it (2nd compile), and 1544 switches to tpr=64 (3rd compile).
    for N in [1416, 1472, 1528, 1536, 1544]:
        torch.random.manual_seed(N)
        x = torch.randn(M, N, device=device, dtype=torch.bfloat16)
        weight = torch.randn(N, device=device, dtype=torch.float32)
        out, rstd, mean = layernorm_fwd(x, weight, eps=eps, return_rstd=True, return_mean=True)
        torch.testing.assert_close(
            out, layernorm_ref(x, weight, eps=eps), atol=TOLERANCES[torch.bfloat16], rtol=1e-3
        )
        torch.testing.assert_close(rstd, layernorm_rstd_ref(x, eps=eps), atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(mean, layernorm_mean_ref(x), atol=1e-4, rtol=1e-3)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 3


def test_rmsnorm_fwd_compile_cache_alignment():
    """Rows with the same tile width but different alignment get separate kernels."""
    device = "cuda"
    M, eps = 37, 1e-6
    _compile_rmsnorm_fwd_kernel.cache_clear()
    # All cover a 2560-wide tile in fp32 (tpr=128), with vector sizes 4, 2 and 1.
    for N in [2556, 2558, 2559, 2556, 2558, 2559]:
        torch.random.manual_seed(N)
        x = torch.randn(M, N, device=device, dtype=torch.float32)
        weight = torch.randn(N, device=device, dtype=torch.float32)
        out, _, _ = rmsnorm_fwd(x, weight, eps=eps)
        torch.testing.assert_close(out, rmsnorm_ref(x, weight, eps=eps), atol=1e-4, rtol=1e-3)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 3


def test_rmsnorm_fwd_compile_cache_strided_and_shifted():
    """TVM-FFI fast path must reject misaligned/strided views on warm shared kernels and fall
    back to the actual vecsize, while non-contiguous outputs still raise ValueError."""
    from quack.rmsnorm import _rmsnorm_fwd

    device = "cuda"
    M, eps = 19, 1e-6
    dtype = torch.bfloat16
    _compile_rmsnorm_fwd_kernel.cache_clear()

    # Warm dynamic-N vecsize=8 kernel (tpr=128, quantum=1024, tile_N=3072).
    torch.random.manual_seed(0)
    x0 = torch.randn(M, 2056, device=device, dtype=dtype)
    w0 = torch.randn(2056, device=device, dtype=dtype)
    out0, _, _ = rmsnorm_fwd(x0, w0, eps=eps)
    torch.testing.assert_close(
        out0, rmsnorm_ref(x0, w0, eps=eps), atol=TOLERANCES[dtype], rtol=1e-3
    )
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 1

    # Another aligned width in the same bucket reuses the warm fast-path entry.
    x1 = torch.randn(M, 2176, device=device, dtype=dtype)
    w1 = torch.randn(2176, device=device, dtype=dtype)
    out1, _, _ = rmsnorm_fwd(x1, w1, eps=eps)
    torch.testing.assert_close(
        out1, rmsnorm_ref(x1, w1, eps=eps), atol=TOLERANCES[dtype], rtol=1e-3
    )
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 1

    # Pointer-shifted N=2056 view: fast path TVM-FFI rejects ptr alignment -> falls back to
    # vecsize=1 (tile_N=2176, static_N=False).
    x_shifted = torch.randn(M, 2064, device=device, dtype=dtype)[:, 1:2057]
    assert x_shifted.data_ptr() % 16 != 0
    out_s, _, _ = rmsnorm_fwd(x_shifted, w0, eps=eps)
    torch.testing.assert_close(
        out_s, rmsnorm_ref(x_shifted, w0, eps=eps), atol=TOLERANCES[dtype], rtol=1e-3
    )
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 2

    # Odd row-strided N=2056 and shifted N=2100 both share that vecsize=1 tile_N=2176 kernel.
    x_strided = torch.randn(M, 2057, device=device, dtype=dtype)[:, :2056]
    assert x_strided.stride() == (2057, 1)
    out_st, _, _ = rmsnorm_fwd(x_strided, w0, eps=eps)
    torch.testing.assert_close(
        out_st, rmsnorm_ref(x_strided, w0, eps=eps), atol=TOLERANCES[dtype], rtol=1e-3
    )
    x_sh2 = torch.randn(M, 2108, device=device, dtype=dtype)[:, 1:2101]
    w2 = torch.randn(2100, device=device, dtype=dtype)
    out_s2, _, _ = rmsnorm_fwd(x_sh2, w2, eps=eps)
    torch.testing.assert_close(
        out_s2, rmsnorm_ref(x_sh2, w2, eps=eps), atol=TOLERANCES[dtype], rtol=1e-3
    )
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 2

    # Non-unit last-dim output on a warm shared kernel still raises ValueError.
    bad_out = torch.empty(2056, M, device=device, dtype=dtype).t()
    with pytest.raises(ValueError, match="contiguous"):
        _rmsnorm_fwd(x0, w0, bad_out, eps=eps)


def test_rmsnorm_fwd_compile_cache_shares_N_residual():
    """Rows that share a multi-CTA tile, with residual, residual_out and rstd."""
    device = "cuda"
    M, eps = 37, 1e-6
    _compile_rmsnorm_fwd_kernel.cache_clear()
    # Both cover a 20480-wide tile (cluster_n > 1 on SM90+).
    for N in [20000, 20032]:
        torch.random.manual_seed(N)
        x = torch.randn(M, N, device=device, dtype=torch.bfloat16)
        residual = torch.randn(M, N, device=device, dtype=torch.bfloat16)
        weight = torch.randn(N, device=device, dtype=torch.float32)
        out, residual_out, rstd = rmsnorm_fwd(
            x, weight, residual=residual, residual_dtype=torch.float32, store_rstd=True, eps=eps
        )
        out_ref, residual_out_ref = rmsnorm_ref(x, weight, residual=residual.float(), eps=eps)
        torch.testing.assert_close(out, out_ref, atol=TOLERANCES[torch.bfloat16], rtol=1e-3)
        torch.testing.assert_close(residual_out, residual_out_ref, atol=1e-5, rtol=1e-5)
        rstd_ref = torch.rsqrt(residual_out_ref.square().mean(-1) + eps)
        torch.testing.assert_close(rstd, rstd_ref, atol=1e-4, rtol=1e-3)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 1


def test_rmsnorm_fwd_compile_cache_shares_N_config():
    """Rows that share a tile under an explicit config with a capped cluster and gmem reload."""
    from quack.cute_dsl_utils import torch2cute_dtype_map

    device = "cuda"
    M, eps = 37, 1e-6
    config = RmsNormFwdConfig(
        num_threads=128, threads_per_row=128, cluster_n=4, reload_from="gmem", delay_w_load=True
    )
    _compile_rmsnorm_fwd_kernel.cache_clear()
    # cluster_n is capped to 2 on SM90+ (tile_N=4096) or 1 on SM8x (tile_N=3072) for both.
    for N in [2056, 3000]:
        torch.random.manual_seed(N)
        x = torch.randn(M, N, device=device, dtype=torch.bfloat16)
        weight = torch.randn(N, device=device, dtype=torch.bfloat16)
        out = torch.empty_like(x)
        rmsnorm_fwd_tuned.fn(x, weight, out, eps=eps, config=config)
        torch.testing.assert_close(
            out, rmsnorm_ref(x, weight, eps=eps), atol=TOLERANCES[torch.bfloat16], rtol=1e-3
        )
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 1

    # Direct compilation with an uncapped cluster_n must be rejected.
    bf16 = torch2cute_dtype_map[torch.bfloat16]
    with pytest.raises(ValueError, match="cluster_n must be capped"):
        _compile_rmsnorm_fwd_kernel.__wrapped__(
            bf16,
            bf16,
            None,
            bf16,
            None,
            None,
            False,
            False,
            False,
            False,
            0.0,
            4096,
            False,
            8,
            config,
        )


def test_rmsnorm_fwd_compile_cache_shares_N_layernorm_empty_peer_cta():
    """Shared clustered LayerNorm with an all-OOB peer CTA must mask OOB variance lanes."""
    major = _device_capacity_or_skip()
    if major < 9:
        pytest.skip("cluster_n > 1 requires SM90+")
    device = "cuda"
    M, eps = 19, 1e-6
    config = RmsNormFwdConfig(
        num_threads=128, threads_per_row=128, cluster_n=4, reload_from=None, delay_w_load=False
    )
    _compile_rmsnorm_fwd_kernel.cache_clear()
    # fp32 vecsize=4, row_quantum=512, cluster_n=4 -> tile_N=4096, tiler_mn[1]=1024.
    # Peer CTA 3 starts at col 3072 > N and owns zero in-bounds columns.
    for N in [2052, 2060]:
        torch.random.manual_seed(N)
        # Large mean offset + modest variance amplifies any unmasked OOB variance error.
        x = 10.0 + 0.5 * torch.randn(M, N, device=device, dtype=torch.float32)
        weight = torch.randn(N, device=device, dtype=torch.float32)
        bias = torch.randn(N, device=device, dtype=torch.float32)
        out = torch.empty_like(x)
        rstd = torch.empty(M, device=device, dtype=torch.float32)
        mean = torch.empty(M, device=device, dtype=torch.float32)
        rmsnorm_fwd_tuned.fn(
            x,
            weight,
            out,
            bias=bias,
            rstd=rstd,
            mean=mean,
            eps=eps,
            is_layernorm=True,
            config=config,
        )
        out_ref = torch.nn.functional.layer_norm(x, (N,), weight, bias, eps=eps)
        torch.testing.assert_close(out, out_ref, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(rstd, layernorm_rstd_ref(x, eps=eps), atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(mean, layernorm_mean_ref(x), atol=1e-4, rtol=1e-3)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 1


def test_rmsnorm_fwd_compile_cache_shares_N_per_head_and_weight_offset():
    """Ragged per-head 3D inputs with weight_offset share a single dynamic-N kernel."""
    device = "cuda"
    M, H, eps = 13, 4, 1e-6
    _compile_rmsnorm_fwd_kernel.cache_clear()
    # bf16/bf16 (vecsize=8), tpr=32 -> quantum=256; 320 and 448 both share tile_N=512.
    for N in [320, 448]:
        torch.random.manual_seed(N)
        x = torch.randn(M, H, N, device=device, dtype=torch.bfloat16)
        weight = torch.randn(H, N, device=device, dtype=torch.bfloat16)
        out, _, rstd = rmsnorm_fwd(x, weight, eps=eps, store_rstd=True, weight_offset=1.0)
        out_ref = rmsnorm_ref(x, weight, eps=eps, weight_offset=1.0)
        rstd_ref = torch.rsqrt(x.float().square().mean(-1) + eps)
        torch.testing.assert_close(out, out_ref, atol=TOLERANCES[torch.bfloat16], rtol=1e-3)
        torch.testing.assert_close(rstd, rstd_ref, atol=1e-4, rtol=1e-3)
    assert _compile_rmsnorm_fwd_kernel.cache_info().currsize == 1


def test_rmsnorm_fwd_discordant_dispatch_and_compile_arch(monkeypatch):
    """Padded tile_N must not fail smem validation under discordant QUACK_ARCH vs CUTE_DSL_ARCH."""
    import cutlass.cute as cute
    from quack.cute_dsl_utils import (
        _get_device_capacity_cached,
        get_compile_target_capacity,
        torch2cute_dtype_map,
    )
    from quack.rmsnorm import _resolve_fwd_launch

    bf16 = torch2cute_dtype_map[torch.bfloat16]
    # Under QUACK_ARCH=120 (99 KB smem, max c8) and compile target sm_90 (max c16):
    # N=100352 fits SM120 at c8 (100488 <= 101376 B), while sm_90 buckets to c16/tile_N=102400.
    # Re-validating tile_N=102400 against SM120 would falsely overflow (102536 > 101376 B).
    cfg = RmsNormFwdConfig(
        num_threads=128, threads_per_row=32, cluster_n=16, reload_from=None, delay_w_load=False
    )
    captured = {}

    def _fake_compile(op, *args, **kwargs):
        captured["op"] = op
        return op

    monkeypatch.setenv("QUACK_ARCH", "120")
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_90")
    monkeypatch.setattr(cute, "compile", _fake_compile)
    _get_device_capacity_cached.cache_clear()
    get_compile_target_capacity.cache_clear()
    _resolve_fwd_launch.cache_clear()
    try:
        tile_N, static_N, vecsize, resolved = _resolve_fwd_launch(
            bf16, bf16, None, bf16, None, None, 100352, False, cfg, 8
        )
        assert (tile_N, static_N, vecsize, resolved.cluster_n) == (102400, False, 8, 16)
        _compile_rmsnorm_fwd_kernel.__wrapped__(
            bf16,
            bf16,
            None,
            bf16,
            None,
            None,
            False,
            False,
            False,
            False,
            0.0,
            tile_N,
            static_N,
            vecsize,
            resolved,
        )
        assert captured["op"].N == 102400 and captured["op"]._cluster_n_val == 16
    finally:
        monkeypatch.undo()
        _get_device_capacity_cached.cache_clear()
        get_compile_target_capacity.cache_clear()
        _resolve_fwd_launch.cache_clear()


@pytest.mark.parametrize("use_compile", [False, True])
def test_rmsnorm_with_bias(use_compile):
    """Test RMSNorm with bias parameter - both forward and backward."""
    device = "cuda"
    M, N = 32, 1024
    eps = 1e-6
    input_dtype = torch.float16
    weight_dtype = torch.float32
    bias_dtype = torch.float32

    torch.random.manual_seed(0)
    x = torch.randn(M, N, device=device, dtype=input_dtype, requires_grad=True)
    weight = torch.randn(N, device=device, dtype=weight_dtype, requires_grad=True)
    bias = torch.randn(N, device=device, dtype=bias_dtype, requires_grad=True)

    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    bias_ref = bias.detach().clone().requires_grad_()

    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm
    out = function(x, weight, bias=bias, eps=eps)
    out_ref = rmsnorm_ref(x_ref, weight_ref, bias=bias_ref, eps=eps)

    grad_out = torch.randn_like(out)
    torch.cuda.synchronize()
    out.backward(grad_out)
    out_ref.backward(grad_out)

    assert out.shape == x.shape
    assert out.dtype == input_dtype
    torch.testing.assert_close(out, out_ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(bias.grad, bias_ref.grad, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("backward_type", ["only_output", "both"])
@pytest.mark.parametrize("use_compile", [False, True])
def test_rmsnorm_with_residual(backward_type, use_compile):
    """Test RMSNorm with residual connection - both forward and backward."""
    device = "cuda"
    M, N = 32, 1024
    eps = 1e-6
    input_dtype = torch.float16
    weight_dtype = torch.float32

    torch.random.manual_seed(0)
    x = torch.randn(M, N, device=device, dtype=input_dtype, requires_grad=True)
    weight = torch.randn(N, device=device, dtype=weight_dtype, requires_grad=True)
    residual = torch.randn(M, N, device=device, dtype=input_dtype, requires_grad=True)

    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    residual_ref = residual.detach().clone().requires_grad_()

    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm
    out, residual_out = function(x, weight, residual=residual, eps=eps, prenorm=True)
    out_ref, residual_out_ref = rmsnorm_ref(x_ref, weight_ref, residual=residual_ref, eps=eps)

    grad_out = torch.randn_like(out)
    torch.cuda.synchronize()
    if backward_type == "only_residual":
        residual_out.backward(grad_out)
        residual_out_ref.backward(grad_out)
    elif backward_type == "only_output":
        out.backward(grad_out)
        out_ref.backward(grad_out)
    else:
        (out + residual_out).backward(grad_out)
        (out_ref + residual_out_ref).backward(grad_out)

    assert out.shape == x.shape
    assert out.dtype == input_dtype
    torch.testing.assert_close(out, out_ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(residual_out, residual_out_ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(residual.grad, residual_ref.grad, atol=1e-2, rtol=1e-3)


def test_amp_bf16_training():
    """
    Test amp bf16 training works
    """
    device = "cuda"
    M, N = 32768, 1024
    eps = 1e-6
    dy = torch.randn(M, N, device=device, dtype=torch.bfloat16, requires_grad=True)
    x = torch.randn(M, N, device=device, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(N, device=device, dtype=torch.float32, requires_grad=True)
    rstd = torch.randn(M, device=device, dtype=torch.float32, requires_grad=True)
    dx, dw, _, _ = rmsnorm_bwd(x, weight, dy, rstd)
    assert dx is not None
    assert dw is not None


@pytest.mark.parametrize("use_compile", [False, True])
def test_rmsnorm_prenorm_false(use_compile):
    """Test RMSNorm with prenorm=False - residual input but no residual output."""
    device = "cuda"
    M, N = 32, 1024
    eps = 1e-6
    input_dtype = torch.float16
    weight_dtype = torch.float32

    torch.random.manual_seed(0)
    x = torch.randn(M, N, device=device, dtype=input_dtype, requires_grad=True)
    weight = torch.randn(N, device=device, dtype=weight_dtype, requires_grad=True)
    residual = torch.randn(M, N, device=device, dtype=input_dtype, requires_grad=True)

    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    residual_ref = residual.detach().clone().requires_grad_()

    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm
    out = function(x, weight, residual=residual, eps=eps, prenorm=False)

    assert isinstance(out, torch.Tensor)
    assert out.shape == x.shape
    assert out.dtype == input_dtype

    out_ref, residual_out_ref = rmsnorm_ref(x_ref, weight_ref, residual=residual_ref, eps=eps)

    grad_out = torch.randn_like(out)
    torch.cuda.synchronize()
    out.backward(grad_out)
    out_ref.backward(grad_out)

    torch.testing.assert_close(out, out_ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(residual.grad, residual_ref.grad, atol=1e-2, rtol=1e-3)


@pytest.mark.parametrize("use_compile", [False, True])
def test_rmsnorm_residual_dtype_override(use_compile):
    """Regression test: user-supplied residual_dtype must not be overwritten by residual.dtype.

    Passing a bf16 residual together with residual_dtype=torch.float32 should produce an fp32
    residual_out holding the full-precision (x + residual) sum (the kernel accumulates in fp32
    and casts only at the final store).
    """
    device = "cuda"
    M, N = 32, 1024
    eps = 1e-6
    input_dtype = torch.bfloat16
    weight_dtype = torch.float32

    torch.random.manual_seed(0)
    x = torch.randn(M, N, device=device, dtype=input_dtype)
    weight = torch.randn(N, device=device, dtype=weight_dtype)
    residual = torch.randn(M, N, device=device, dtype=input_dtype)

    out, residual_out, _ = rmsnorm_fwd(
        x, weight, residual=residual, residual_dtype=torch.float32, eps=eps
    )
    assert residual_out.dtype == torch.float32, (
        f"residual_out dtype overridden: got {residual_out.dtype}, expected float32"
    )
    expected_residual_f32 = x.float() + residual.float()
    torch.testing.assert_close(residual_out, expected_residual_f32, atol=0.0, rtol=0.0)
    assert out.dtype == input_dtype

    function = torch.compile(rmsnorm, fullgraph=True) if use_compile else rmsnorm
    out_hl, residual_out_hl = function(
        x, weight, residual=residual, residual_dtype=torch.float32, eps=eps, prenorm=True
    )
    assert residual_out_hl.dtype == torch.float32
    torch.testing.assert_close(residual_out_hl, expected_residual_f32, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("store_rstd", [False, True])
def test_rmsnorm_fwd_empty(store_rstd):
    """rmsnorm_fwd must not launch a kernel when the input has zero elements
    (e.g. uneven FSDP shards), and must return correctly-shaped empty outputs."""
    dtype = torch.bfloat16
    N = 4096
    x = torch.empty(0, N, device="cuda", dtype=dtype)
    weight = torch.randn(N, device="cuda", dtype=dtype)
    out, residual_out, rstd = rmsnorm_fwd(x, weight, store_rstd=store_rstd)
    assert out.shape == x.shape and out.numel() == 0
    # No residual passed in: residual_out aliases x (and is empty).
    assert residual_out.shape == x.shape and residual_out.numel() == 0
    if store_rstd:
        assert rstd.shape == x.shape[:-1] and rstd.numel() == 0
    else:
        assert rstd is None


@pytest.mark.parametrize("has_bias", [False, True])
def test_rmsnorm_bwd_empty(has_bias):
    """rmsnorm_bwd must not launch a kernel when inputs have zero elements,
    and dw / db must reduce to zero (the gradient over an empty batch)."""
    dtype = torch.bfloat16
    N = 4096
    x = torch.empty(0, N, device="cuda", dtype=dtype)
    weight = torch.randn(N, device="cuda", dtype=dtype)
    dout = torch.empty(0, N, device="cuda", dtype=dtype)
    rstd = torch.empty(0, device="cuda", dtype=torch.float32)
    dx, dw, db, dresidual = rmsnorm_bwd(x, weight, dout, rstd, has_bias=has_bias)
    assert dx.shape == x.shape and dx.numel() == 0
    assert dw is not None and dw.shape == weight.shape
    assert torch.all(dw == 0)
    if has_bias:
        assert db is not None and db.shape == weight.shape
        assert torch.all(db == 0)
    else:
        assert db is None
    assert dresidual is None


# ---------------------------------------------------------------------------
# Tuned-path tests: mirror tests/test_linear.py::test_gemm — drive the
# autotune-decorated fn directly with an explicit config (bypassing the search)
# to exercise the plumbing for specific knob combinations, plus one end-to-end
# autotune dispatch test for sanity.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threads_per_row", [32, 64])
def test_rmsnorm_degenerate_cluster_config_is_clamped(threads_per_row):
    """A clustered config whose single CTA tile already spans the whole row
    (tiler_mn[1] >= N) must still compute correct fwd/bwd, not double-count.

    Before the fix, local_tile collapsed every peer CTA onto tile 0, so the
    cluster reduction summed the full row cluster_n times and scaled rstd by
    ~1/sqrt(cluster_n) (e.g. 0.7071 for N=256, cluster_n=2). The runtime clamp
    in ReductionBase._cap_cluster_n drops cluster_n back to a value where each
    peer owns a distinct tile, restoring correctness.
    """
    device_capacity = _device_capacity_or_skip()
    if device_capacity < 9:
        pytest.skip("SM8x lacks cluster support")
    torch.random.manual_seed(0)
    device = "cuda"
    M, N = 256, 256  # vecsize=8 -> 32 vec-blocks; tpr*cluster_n=64/128 >= 32 => degenerate
    dtype = torch.bfloat16

    x = torch.randn(M, N, device=device, dtype=dtype)
    weight = torch.randn(N, device=device, dtype=dtype) * 0.1
    out = torch.empty_like(x)
    rstd = torch.empty(M, device=device, dtype=torch.float32)

    fwd_config = RmsNormFwdConfig(
        num_threads=128,
        threads_per_row=threads_per_row,
        cluster_n=2,  # degenerate at N=256: tile_n >= N
        reload_from=None,
        delay_w_load=False,
    )
    rmsnorm_fwd_tuned.fn(
        x,
        weight,
        out,
        bias=None,
        rstd=rstd,
        mean=None,
        residual=None,
        residual_out=None,
        eps=1e-6,
        is_layernorm=False,
        per_head=False,
        config=fwd_config,
    )
    out_ref = rmsnorm_ref(x, weight, eps=1e-6)
    rstd_ref = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
    # The bug corrupted rstd by ~1/sqrt(2); require it close (not off by 30%).
    torch.testing.assert_close(rstd, rstd_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out, out_ref, atol=2 * TOLERANCES[dtype], rtol=1e-3)

    # Backward must be correct too.
    dout = torch.randn(M, N, device=device, dtype=dtype)
    dx = torch.empty_like(x)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count * 2
    dw_partial = torch.empty((sm_count, N), device=device, dtype=torch.float32)
    bwd_config = RmsNormBwdConfig(
        num_threads=128,
        threads_per_row=threads_per_row,
        cluster_n=2,
        reload_wdy=None,
        reload_x=None,
        use_tma=False,
        smem_stages=2,
    )
    rmsnorm_bwd_tuned.fn(
        x,
        weight,
        dout,
        rstd_ref,
        dx,
        dw_partial=dw_partial,
        db_partial=None,
        dresidual_out=None,
        dresidual=None,
        sm_count=sm_count,
        per_head=False,
        has_dw_partial=True,
        has_db_partial=False,
        config=bwd_config,
    )
    dw = dw_partial.sum(dim=0).to(weight.dtype)
    dx_ref, dw_ref = rmsnorm_bwd_ref(x, weight, dout, rstd_ref, eps=1e-6)
    torch.testing.assert_close(dx, dx_ref, atol=2 * TOLERANCES[dtype], rtol=1e-3)
    torch.testing.assert_close(dw, dw_ref, atol=2 * TOLERANCES[dtype], rtol=1e-3)


def _device_capacity_or_skip() -> int:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for tuned-path tests")
    return get_device_capacity(torch.device("cuda"))[0]


@pytest.mark.parametrize("reload_from", [None, "smem", "gmem"])
@pytest.mark.parametrize("cluster_n", [1, 2])
@pytest.mark.parametrize("num_threads,threads_per_row", [(128, 32), (128, 128), (256, 128)])
def test_rmsnorm_fwd_tuned_config(num_threads, threads_per_row, cluster_n, reload_from):
    """Drive rmsnorm_fwd_tuned.fn with an explicit config, bypassing autotune.

    Mirrors test_linear::test_gemm: exercises specific config combinations to
    catch breakage in the tuned-path plumbing (config -> RMSNorm -> compile).
    """
    device_capacity = _device_capacity_or_skip()
    if device_capacity < 9 and cluster_n > 1:
        pytest.skip("SM8x lacks cluster support")
    torch.random.manual_seed(0)
    device = "cuda"
    M, N = 1024, 4096
    dtype = torch.bfloat16
    if threads_per_row * cluster_n > N:
        pytest.skip("Config over-clusters for this N")

    x = torch.randn(M, N, device=device, dtype=dtype)
    weight = torch.randn(N, device=device, dtype=dtype) * 0.1
    out = torch.empty_like(x)
    rstd = torch.empty(M, device=device, dtype=torch.float32)

    config = RmsNormFwdConfig(
        num_threads=num_threads,
        threads_per_row=threads_per_row,
        cluster_n=cluster_n,
        reload_from=reload_from,
        delay_w_load=False,
    )
    rmsnorm_fwd_tuned.fn(
        x,
        weight,
        out,
        bias=None,
        rstd=rstd,
        mean=None,
        residual=None,
        residual_out=None,
        eps=1e-6,
        is_layernorm=False,
        per_head=False,
        config=config,
    )
    out_ref = rmsnorm_ref(x, weight, eps=1e-6)
    # rmsnorm_ref always promotes to fp32 internally, so a gemm-style "kernel
    # vs pt" tolerance would collapse to zero. Tuned configs may pick a
    # different reduction tree than the analytical heuristic, so allow 2x the
    # un-tuned bf16 noise budget.
    torch.testing.assert_close(out, out_ref, atol=2 * TOLERANCES[dtype], rtol=1e-3)


@pytest.mark.parametrize("reload_x", [None, "smem"])
@pytest.mark.parametrize("reload_wdy", [None, "smem"])
@pytest.mark.parametrize("cluster_n", [1, 2])
@pytest.mark.parametrize("num_threads,threads_per_row", [(128, 32), (256, 128)])
def test_rmsnorm_bwd_tuned_config(num_threads, threads_per_row, cluster_n, reload_wdy, reload_x):
    """Drive rmsnorm_bwd_tuned.fn with an explicit config, bypassing autotune."""
    device_capacity = _device_capacity_or_skip()
    if device_capacity < 9 and cluster_n > 1:
        pytest.skip("SM8x lacks cluster support")
    torch.random.manual_seed(0)
    device = "cuda"
    M, N = 1024, 4096
    dtype = torch.bfloat16
    if threads_per_row * cluster_n > N:
        pytest.skip("Config over-clusters for this N")

    x = torch.randn(M, N, device=device, dtype=dtype)
    weight = torch.randn(N, device=device, dtype=dtype) * 0.1
    rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
    dout = torch.randn(M, N, device=device, dtype=dtype)
    dx = torch.empty_like(x)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count * 2
    dw_partial = torch.empty((sm_count, N), device=device, dtype=torch.float32)

    config = RmsNormBwdConfig(
        num_threads=num_threads,
        threads_per_row=threads_per_row,
        cluster_n=cluster_n,
        reload_wdy=reload_wdy,
        reload_x=reload_x,
        use_tma=False,
        smem_stages=2,
    )
    kwargs = dict(dw_partial=dw_partial, has_dw_partial=True, sm_count=sm_count)
    capacity = _max_dynamic_smem_bytes()
    needed = config.smem_bytes(N, 16, 16, vecsize=8, arch_major=device_capacity)
    candidate = AutotuneConfig(config=config)
    # Include a one-row CTA that fits even when the four-row candidate does not.
    other = AutotuneConfig(config=RmsNormBwdConfig(128, 128, 1, None, None, False))
    candidates = prune_invalid_rmsnorm_bwd_configs(
        [candidate, other], dict(x=x, weight=weight, dout=dout, dx=dx)
    )
    if capacity and needed > capacity:
        assert candidates == [other]
        assert needed == 131104  # two bf16 tiles, four rows, two stages + 32 reduction bytes
        major, minor = get_device_capacity()
        with pytest.raises(
            ValueError, match=f"{needed} bytes.*sm_{major}{minor} supports {capacity} bytes"
        ):
            rmsnorm_bwd_tuned.fn(x, weight, dout, rstd, dx, **kwargs, config=config)
        # The explicit config is impossible, not the shape: check the analytical path.
        dx, dw, _, _ = rmsnorm_bwd(x, weight, dout, rstd)
    else:
        assert candidates == [candidate, other]
        rmsnorm_bwd_tuned.fn(x, weight, dout, rstd, dx, **kwargs, config=config)
        dw = dw_partial.sum(dim=0).to(weight.dtype)
    dx_ref, dw_ref = rmsnorm_bwd_ref(x, weight, dout, rstd, eps=1e-6)
    torch.testing.assert_close(dx, dx_ref, atol=2 * TOLERANCES[dtype], rtol=1e-3)
    torch.testing.assert_close(dw, dw_ref, atol=2 * TOLERANCES[dtype], rtol=1e-3)


def test_rmsnorm_bwd_prune_no_smem_fit():
    """Autotune pruners must raise a clear error when every candidate overflows CTA smem."""
    capacity = _max_dynamic_smem_bytes()
    if not capacity:
        pytest.skip("No target arch smem capacity available")
    x = torch.empty(1, 65536, device="meta", dtype=torch.float32)
    bwd_configs = [
        AutotuneConfig(config=RmsNormBwdConfig(128, 128, 1, None, None, False, stages))
        for stages in (3, 2)
    ]
    major, minor = get_device_capacity()
    with pytest.raises(
        ValueError,
        match=f"N=65536, x=32 bits, dout=32 bits: smallest requires 1048608 bytes.*"
        f"sm_{major}{minor} supports {capacity} bytes",
    ):
        prune_invalid_rmsnorm_bwd_configs(bwd_configs, dict(x=x, dout=x))

    fwd_configs = [AutotuneConfig(config=RmsNormFwdConfig(128, 128, 1, None, False))]
    with pytest.raises(
        ValueError,
        match=f"N=65536, x=32 bits: smallest requires 262160 bytes.*"
        f"sm_{major}{minor} supports {capacity} bytes",
    ):
        prune_invalid_rmsnorm_fwd_configs(fwd_configs, dict(x=x))


@pytest.mark.long_running
@pytest.mark.parametrize("N", [4, 1024])  # Partial warp and one warp per row (issue #211).
def test_rmsnorm_fwd_tuned_dispatch(N):
    """End-to-end autotune dispatch: invoke rmsnorm_fwd_tuned (no .fn) so the
    @autotune decorator picks a config from the search space, benchmarks, and
    caches it. Validates the autotune cache key + prune flow."""
    _device_capacity_or_skip()
    torch.random.manual_seed(0)
    device = "cuda"
    M = 256
    dtype = torch.bfloat16
    x = torch.randn(M, N, device=device, dtype=dtype)
    weight = torch.randn(N, device=device, dtype=dtype) * 0.1
    out = torch.empty_like(x)
    rstd = torch.empty(M, device=device, dtype=torch.float32)
    rmsnorm_fwd_tuned(
        x,
        weight,
        out,
        bias=None,
        rstd=rstd,
        mean=None,
        residual=None,
        residual_out=None,
        eps=1e-6,
        is_layernorm=False,
        per_head=False,
    )
    heuristic = RmsNormFwdConfig.from_analytical_heuristic(N, dtype.itemsize * 8)
    assert math.isfinite(rmsnorm_fwd_tuned.configs_timings[AutotuneConfig(config=heuristic)][0])
    out_ref = rmsnorm_ref(x, weight, eps=1e-6)
    # Tuned path may pick a config with a different reduction tree than the
    # analytical heuristic, so allow 2x the un-tuned bf16 noise budget.
    torch.testing.assert_close(out, out_ref, atol=2 * TOLERANCES[dtype], rtol=1e-3)


@pytest.mark.long_running  # ~12 s warm: benchmarks every bwd config
def test_rmsnorm_bwd_tuned_dispatch():
    """End-to-end autotune dispatch for the bwd. See fwd counterpart."""
    _device_capacity_or_skip()
    torch.random.manual_seed(0)
    device = "cuda"
    M, N = 256, 256
    dtype = torch.bfloat16
    x = torch.randn(M, N, device=device, dtype=dtype)
    weight = torch.randn(N, device=device, dtype=dtype) * 0.1
    rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
    dout = torch.randn(M, N, device=device, dtype=dtype)
    dx = torch.empty_like(x)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count * 2
    dw_partial = torch.empty((sm_count, N), device=device, dtype=torch.float32)
    rmsnorm_bwd_tuned(
        x,
        weight,
        dout,
        rstd,
        dx,
        dw_partial=dw_partial,
        db_partial=None,
        dresidual_out=None,
        dresidual=None,
        sm_count=sm_count,
        per_head=False,
        has_dw_partial=True,
        has_db_partial=False,
    )
    assert rmsnorm_bwd_tuned.best_config is not None
    dw = dw_partial.sum(dim=0).to(weight.dtype)
    dx_ref, dw_ref = rmsnorm_bwd_ref(x, weight, dout, rstd, eps=1e-6)
    # Tuned path may pick a config with a different reduction tree than the
    # analytical heuristic, so allow 2x the un-tuned bf16 noise budget.
    torch.testing.assert_close(dx, dx_ref, atol=2 * TOLERANCES[dtype], rtol=1e-3)
    torch.testing.assert_close(dw, dw_ref, atol=2 * TOLERANCES[dtype], rtol=1e-3)


def test_rmsnorm_fwd_config_narrow_rows_tpr():
    """LayerNorm keeps 1 warp/row up to N=1536 across architectures and dtypes; RMSNorm
    bumps to tpr=64 above N=1024, and both use tpr=64 for 1536 < N <= 2048."""

    def tpr(N, width, arch_major, is_layernorm):
        return RmsNormFwdConfig.from_analytical_heuristic(
            N, width, arch_major=arch_major, arch_minor=0, is_layernorm=is_layernorm
        ).threads_per_row

    for arch_major in (8, 9, 10, 12):
        for width in (16, 32):
            assert tpr(1024, width, arch_major, False) == 32
            assert tpr(1024, width, arch_major, True) == 32
            for N in (1152, 1280, 1536):
                assert tpr(N, width, arch_major, True) == 32
                assert tpr(N, width, arch_major, False) == 64
            for N in (1792, 2048):
                assert tpr(N, width, arch_major, True) == 64
                assert tpr(N, width, arch_major, False) == 64
            assert tpr(2304, width, arch_major, True) == 128


def test_rmsnorm_fwd_tuned_requires_config():
    """rmsnorm_fwd_tuned.fn (bypassing autotune) must raise without a config."""
    _device_capacity_or_skip()
    device = "cuda"
    x = torch.zeros(4, 256, device=device, dtype=torch.bfloat16)
    weight = torch.ones(256, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    with pytest.raises(RuntimeError, match="requires a config"):
        rmsnorm_fwd_tuned.fn(x, weight, out)


def test_rmsnorm_bwd_tuned_requires_config():
    """rmsnorm_bwd_tuned.fn (bypassing autotune) must raise without a config."""
    _device_capacity_or_skip()
    device = "cuda"
    M, N = 4, 256
    x = torch.zeros(M, N, device=device, dtype=torch.bfloat16)
    weight = torch.ones(N, device=device, dtype=torch.bfloat16)
    dout = torch.zeros_like(x)
    rstd = torch.ones(M, device=device, dtype=torch.float32)
    dx = torch.empty_like(x)
    with pytest.raises(RuntimeError, match="requires a config"):
        rmsnorm_bwd_tuned.fn(x, weight, dout, rstd, dx)


def test_rmsnorm_bwd_config_sm120_smem_budget():
    """Regression test: SM120 heuristic must stay within 99 KB dynamic smem and max_cluster=8,
    while SM100 (227 KB) and SM90 keep their separate arch ladders.
    """
    sm120_cap = _max_dynamic_smem_bytes(arch_major=12)
    sm100_cap = _max_dynamic_smem_bytes(arch_major=10)
    sm90_cap = _max_dynamic_smem_bytes(arch_major=9)
    assert sm120_cap == 101376
    assert sm100_cap == 232448
    assert sm90_cap == 232448

    # All widths that fit in SM120 99 KB smem (up to 64K fp32 / 128K bf16 with cluster_n=8, stages=1)
    cases = [
        (dw, dout_w, N)
        for dw, dout_w, Ns in [
            (
                32,
                32,
                [1024, 4096, 6144, 6152, 7168, 8192, 10240, 12284, 16384, 32768, 49152, 65536],
            ),
            (16, 16, [1024, 4096, 8192, 12288, 12304, 16384, 24576, 32768, 65536, 98304, 131072]),
            (32, 16, [6144, 8192, 16384, 32768, 65536]),
        ]
        for N in Ns
    ]
    for dw, dout_w, N in cases:
        vecsize = math.gcd(N, 128 // max(dw, dout_w))
        for T_hint in (0, 1, 199, 4096):
            for num_acc in (1, 2):
                for is_ln in (False, True):
                    cfg = RmsNormBwdConfig.from_analytical_heuristic(
                        N,
                        dw,
                        dout_w,
                        arch_major=12,
                        T_hint=T_hint,
                        num_acc=num_acc,
                        vecsize=vecsize,
                        is_layernorm=is_ln,
                    )
                    assert cfg.cluster_n in (1, 2, 4, 8), (
                        f"SM120 cluster_n must be power-of-2 <= 8 for {(N, dw, dout_w)}: {cfg}"
                    )
                    est = cfg.smem_bytes(
                        N,
                        dw,
                        dout_w,
                        vecsize=vecsize,
                        arch_major=12,
                        is_layernorm=is_ln,
                    )
                    assert est <= sm120_cap, (
                        f"SM120 smem overflow for N={N} dw={dw} dout_w={dout_w} T={T_hint}: "
                        f"est={est} > {sm120_cap}, cfg={cfg}"
                    )

    # Specifically verify the previously-failing regimes:
    cfg_8k_f32 = RmsNormBwdConfig.from_analytical_heuristic(8192, 32, 32, arch_major=12)
    assert cfg_8k_f32.cluster_n >= 2 and cfg_8k_f32.smem_stages == 2
    cfg_16k_bf16 = RmsNormBwdConfig.from_analytical_heuristic(16384, 16, 16, arch_major=12)
    assert cfg_16k_bf16.cluster_n >= 2 and cfg_16k_bf16.smem_stages == 2
    cfg_64k_f32 = RmsNormBwdConfig.from_analytical_heuristic(65536, 32, 32, arch_major=12)
    assert cfg_64k_f32.cluster_n == 8 and cfg_64k_f32.smem_stages == 1
    cfg_128k_bf16 = RmsNormBwdConfig.from_analytical_heuristic(131072, 16, 16, arch_major=12)
    assert cfg_128k_bf16.cluster_n == 8 and cfg_128k_bf16.smem_stages == 1

    # SM100 (227 KB smem) must remain single-CTA double-buffered for 8K fp32 and 16K bf16,
    # SM90 uses 2-CTA TMA for 16K bf16, and SM8x stays non-clustered non-TMA with smem_stages=1
    # fallback + reload_wdy/reload_x for wide rows.
    cfg_sm100_8k = RmsNormBwdConfig.from_analytical_heuristic(8192, 32, 32, arch_major=10)
    assert cfg_sm100_8k.cluster_n == 1 and cfg_sm100_8k.smem_stages == 2
    cfg_sm100_16k = RmsNormBwdConfig.from_analytical_heuristic(16384, 16, 16, arch_major=10)
    assert cfg_sm100_16k.cluster_n == 1 and cfg_sm100_16k.smem_stages == 2
    cfg_sm90_16k = RmsNormBwdConfig.from_analytical_heuristic(16384, 16, 16, arch_major=9)
    assert cfg_sm90_16k.cluster_n == 2 and cfg_sm90_16k.use_tma
    cfg_sm80_16k = RmsNormBwdConfig.from_analytical_heuristic(16384, 16, 16, arch_major=8)
    sm8x_cap = _max_dynamic_smem_bytes(8)
    assert (
        cfg_sm80_16k.cluster_n == 1
        and not cfg_sm80_16k.use_tma
        and cfg_sm80_16k.reload_wdy == "smem"
        # A100 (sm_80, 163 KB) fits 2 stages (128 KB); RTX 3090/4090 (sm_86/sm_89, 99 KB) step to 1.
        and cfg_sm80_16k.smem_stages == (2 if sm8x_cap >= 132 * 1024 else 1)
    )
    # Explicitly verify SM86/SM89 (99 KB) steps bf16 16K and fp32 8K down to smem_stages=1
    # while SM80 (163 KB) keeps smem_stages=2 for bf16 16K and steps bf16 32K down to 1.
    assert _max_dynamic_smem_bytes(8, 0) == 166912
    assert _max_dynamic_smem_bytes(8, 6) == 101376
    assert _max_dynamic_smem_bytes(8, 9) == 101376
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(
            16384, 16, 16, arch_major=8, arch_minor=0
        ).smem_stages
        == 2
    )
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(
            16384, 16, 16, arch_major=8, arch_minor=9
        ).smem_stages
        == 1
    )
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(
            8192, 32, 32, arch_major=8, arch_minor=9
        ).smem_stages
        == 1
    )
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(
            8192, 16, 16, arch_major=8, arch_minor=9
        ).smem_stages
        == 2
    )
    cfg_sm80_32k = RmsNormBwdConfig.from_analytical_heuristic(
        32768, 16, 16, arch_major=8, arch_minor=0
    )
    assert (
        cfg_sm80_32k.cluster_n == 1
        and not cfg_sm80_32k.use_tma
        and cfg_sm80_32k.reload_wdy == "smem"
        and cfg_sm80_32k.reload_x == "smem"
        and cfg_sm80_32k.smem_stages == 1
    )

    # TMA alignment guard: non-16B-aligned row strides must disable TMA even when cluster_n >= 2.
    for odd_n, width in ((4097, 32), (8193, 16), (8193, 32), (24577, 16)):
        c_tma = RmsNormBwdConfig(128, 128, 2, "smem", None, True, smem_stages=2)
        assert not c_tma.uses_tma(odd_n, width, width, per_head=False), (
            f"uses_tma must be False for unaligned N={odd_n}, width={width}"
        )

    # Forward heuristic: reload_from="smem" at >=64 elems/thread (fixes 12x LN spill on A100),
    # 256 threads at tile_n >= 16K, and smem fitting bumps cluster_n when residual is present.
    fwd_16k_ln = RmsNormFwdConfig.from_analytical_heuristic(
        16384, 16, arch_major=8, arch_minor=0, is_layernorm=True
    )
    assert fwd_16k_ln.reload_from == "smem" and fwd_16k_ln.num_threads == 256
    fwd_sm120_64k_f32 = RmsNormFwdConfig.from_analytical_heuristic(65536, 32, arch_major=12)
    assert fwd_sm120_64k_f32.cluster_n == 8
    fwd_sm120_res = RmsNormFwdConfig.from_analytical_heuristic(
        16384, 16, arch_major=12, res_width=32
    )
    assert fwd_sm120_res.smem_bytes(16384, 16, vecsize=4, arch_major=12, res_width=32) <= sm120_cap

    # Autotune pruners and host validators must reject configs exceeding live device smem.
    if torch.cuda.is_available():
        smem_max = _max_dynamic_smem_bytes()
        # Construct one multi-row config that overflows any GPU (> 512 KB) and one single-row
        # config (64 KB bwd / 16 KB fwd) that fits every GPU including SM80 and SM120.
        x_dummy = torch.empty((4, 4096), dtype=torch.float32)
        dout_dummy = torch.empty((4, 4096), dtype=torch.float32)
        too_big_bwd = AutotuneConfig(
            config=RmsNormBwdConfig(256, 16, 1, None, None, False, smem_stages=2)
        )
        ok_bwd = AutotuneConfig(
            config=RmsNormBwdConfig(128, 128, 1, "smem", "smem", False, smem_stages=2)
        )
        kept_bwd = prune_invalid_rmsnorm_bwd_configs(
            [too_big_bwd, ok_bwd], {"x": x_dummy, "dout": dout_dummy}
        )
        assert kept_bwd == [ok_bwd], f"smem_max={smem_max}, kept={kept_bwd}"

        too_big_fwd_cfg = RmsNormFwdConfig(256, 8, 1, None, False)
        too_big_fwd = AutotuneConfig(config=too_big_fwd_cfg)
        ok_fwd = AutotuneConfig(config=RmsNormFwdConfig(128, 128, 1, "smem", False))
        kept_fwd = prune_invalid_rmsnorm_fwd_configs([too_big_fwd, ok_fwd], {"x": x_dummy})
        assert kept_fwd == [ok_fwd], f"smem_max={smem_max}, kept={kept_fwd}"
        with pytest.raises(ValueError, match="dynamic shared memory"):
            resolve_rmsnorm_fwd_config(4096, 32, vecsize=4, config=too_big_fwd_cfg)


def test_rmsnorm_bwd_config_wide_16bit_cp_async():
    """SM90/SM100 load wide 256-thread 16-bit clustered tiles (>= 96 B/thread) with cp.async;
    128-thread, narrower, fp32, and mixed-width tiles keep TMA."""

    def cfg(N, width, num_acc=1, arch_major=10, dout_width=None):
        return RmsNormBwdConfig.from_analytical_heuristic(
            N,
            width,
            width if dout_width is None else dout_width,
            arch_major=arch_major,
            num_acc=num_acc,
            is_layernorm=num_acc >= 2,
        )

    for arch_major in (9, 10):
        # 256-thread 16-bit clustered tiles >= 96 B/thread use cp.async for both RMSNorm and LN.
        for N in (196608, 262144):
            for num_acc in (1, 2):
                c = cfg(N, 16, num_acc=num_acc, arch_major=arch_major)
                assert c.cluster_n >= 2 and c.threads_per_row == 256 and not c.use_tma, (
                    arch_major,
                    N,
                    num_acc,
                    c,
                )
        # 128-thread tiles and 256-thread tiles < 96 B/thread keep TMA.
        for N in (65536, 81920, 98304, 131072, 139264, 163840):
            assert cfg(N, 16, num_acc=1, arch_major=arch_major).use_tma, (arch_major, N)
        for N in (65536, 81920, 98304, 131072, 163840):
            assert cfg(N, 16, num_acc=2, arch_major=arch_major).use_tma, (arch_major, N)
        # fp32 and mixed-width tiles keep TMA.
        for N in (65536, 98304, 131072, 262144):
            assert cfg(N, 32, num_acc=1, arch_major=arch_major).use_tma
            assert cfg(N, 32, num_acc=2, arch_major=arch_major).use_tma
            assert cfg(N, 16, dout_width=32, arch_major=arch_major).use_tma


def test_rmsnorm_bwd_config_wide_cluster_tiles():
    """Clustered bwd tiles with > 8K elems/CTA must use 256 threads across all SM90+ archs
    (128 threads spill fp32 dw accumulators: up to 23x on H100, 22x on B200, 10.6x on Thor,
    8x on RTX 5090). At exactly 8K elems/CTA, 16-bit RMSNorm stays at 128 threads while
    LayerNorm and fp32 x use 256 threads.
    """
    # SM90 & SM100 (cluster_n=16): 128K < N < 256K -> 256 threads for every dtype pair.
    for arch_major in (9, 10):
        for dw, dout_w in ((16, 16), (32, 32), (16, 32), (32, 16)):
            for N in (131080, 139264, 163840, 196608, 229376, 245760):
                cfg = RmsNormBwdConfig.from_analytical_heuristic(
                    N, dw, dout_w, arch_major=arch_major
                )
                assert cfg.cluster_n == 16 and cfg.threads_per_row == 256, (
                    arch_major,
                    N,
                    dw,
                    dout_w,
                    cfg,
                )
        # 8K elems/CTA boundary (N=131072): 16-bit RMSNorm stays 128; fp32 x and LN use 256.
        assert (
            RmsNormBwdConfig.from_analytical_heuristic(
                131072, 16, 16, arch_major=arch_major
            ).threads_per_row
            == 128
        )
        assert (
            RmsNormBwdConfig.from_analytical_heuristic(
                131072, 32, 32, arch_major=arch_major
            ).threads_per_row
            == 256
        )
        assert (
            RmsNormBwdConfig.from_analytical_heuristic(
                131072, 16, 16, arch_major=arch_major, num_acc=2, is_layernorm=True
            ).threads_per_row
            == 256
        )
        assert (
            RmsNormBwdConfig.from_analytical_heuristic(
                262144, 16, 16, arch_major=arch_major
            ).threads_per_row
            == 256
        )

    # SM120 (cluster_n=8): 64K < N < 128K -> 256 threads; 64K bf16 stays 128, fp32/LN use 256.
    for N in (65544, 69632, 81920, 98304, 114688, 122880):
        cfg = RmsNormBwdConfig.from_analytical_heuristic(N, 16, 16, arch_major=12)
        assert cfg.cluster_n == 8 and cfg.threads_per_row == 256, (N, cfg)
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(65536, 16, 16, arch_major=12).threads_per_row
        == 128
    )
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(65536, 32, 32, arch_major=12).threads_per_row
        == 256
    )
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(
            65536, 16, 16, arch_major=12, num_acc=2, is_layernorm=True
        ).threads_per_row
        == 256
    )
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(131072, 16, 16, arch_major=12).threads_per_row
        == 256
    )

    # SM110 (spread_cluster=4): 32K < N < 64K -> 256 threads; 32K bf16 stays 128.
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(32768, 16, 16, arch_major=11).threads_per_row
        == 128
    )
    assert (
        RmsNormBwdConfig.from_analytical_heuristic(49152, 16, 16, arch_major=11).threads_per_row
        == 256
    )


@pytest.mark.parametrize(
    "kind,N,dtype,res_dtype,is_ln,cfg",
    [
        ("fwd", 4096, torch.bfloat16, None, False, RmsNormFwdConfig(128, 128, 1, None, False)),
        (
            "fwd",
            4096,
            torch.bfloat16,
            torch.float32,
            True,
            RmsNormFwdConfig(128, 128, 2, "smem", False),
        ),
        (
            "fwd",
            12304,
            torch.bfloat16,
            None,
            True,
            RmsNormFwdConfig(128, 128, 4, "smem", False),
        ),
        (
            "bwd",
            4096,
            torch.bfloat16,
            None,
            False,
            RmsNormBwdConfig(128, 128, 1, "smem", None, False, smem_stages=2),
        ),
        (
            "bwd",
            4096,
            torch.bfloat16,
            None,
            False,
            RmsNormBwdConfig(128, 128, 2, "smem", None, True, smem_stages=2),
        ),
        (
            "bwd",
            4096,
            torch.bfloat16,
            None,
            True,
            RmsNormBwdConfig(128, 128, 2, "smem", None, True, smem_stages=1),
        ),
        (
            "bwd",
            12304,
            torch.bfloat16,
            None,
            True,
            RmsNormBwdConfig(128, 128, 8, "smem", None, True, smem_stages=1),
        ),
        (
            "bwd",
            256,
            torch.float32,
            None,
            False,
            RmsNormBwdConfig(128, 64, 1, None, None, False, smem_stages=1),
        ),
    ],
)
def test_rmsnorm_smem_bytes_matches_compiled_kernel(kind, N, dtype, res_dtype, is_ln, cfg):
    """Verify RmsNorm{Fwd,Bwd}Config.smem_bytes matches MLIR InferKernelSmemUsagePass byte-for-byte."""
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory as cmem
    from quack.compile_utils import make_fake_tensor as fake_tensor
    from quack.cute_dsl_utils import torch2cute_dtype_map

    major = _device_capacity_or_skip()
    if major < 9 and (cfg.cluster_n > 1 or getattr(cfg, "use_tma", False)):
        pytest.skip("cluster/TMA requires SM90+")

    dt_c = torch2cute_dtype_map[dtype]
    f32 = cutlass.Float32
    res_c = torch2cute_dtype_map[res_dtype] if res_dtype is not None else None
    all_w = [dt_c.width, 32] + ([res_c.width] if res_c is not None else [])
    vs = math.gcd(N, 128 // max(all_w))
    b, bp = cute.sym_int(), cute.sym_int()
    out_smem = torch.zeros(1, device="cuda", dtype=torch.int64)
    ob = fake_tensor(cutlass.Int64, (1,))

    @cute.kernel
    def _store_smem_k(val: cutlass.Int64, out: cute.Tensor):
        out[0] = val

    if kind == "fwd":
        op = RMSNorm(dt_c, N, is_layernorm=is_ln, config=cfg, res_dtype=res_c, vecsize=vs)

        @cute.jit
        def _probe_fwd(op: cutlass.Constexpr, x, w, res, out, res_o, rstd, mean, out_b, stream):
            op(x, w, None, res, out, res_o, rstd, mean, cutlass.Float32(1e-6), stream)
            smem = cmem.get_kernel_smem_size(op.kernel)
            _store_smem_k(smem, out_b).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)

        x_f = fake_tensor(dt_c, (b, N), vs)
        w_f = fake_tensor(f32, (N,), vs)
        res_f = fake_tensor(res_c, (b, N), vs) if res_c is not None else None
        r_f = fake_tensor(f32, (b,))
        m_f = fake_tensor(f32, (b,)) if is_ln else None
        k = cute.compile(
            _probe_fwd,
            op,
            x_f,
            w_f,
            res_f,
            x_f,
            res_f,
            r_f,
            m_f,
            ob,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        tx = torch.randn(4, N, device="cuda", dtype=dtype)
        tw = torch.randn(N, device="cuda", dtype=torch.float32)
        tres = torch.randn(4, N, device="cuda", dtype=res_dtype) if res_dtype is not None else None
        tres_o = torch.empty_like(tres) if tres is not None else None
        tr = torch.empty(4, device="cuda", dtype=torch.float32)
        tm = torch.empty(4, device="cuda", dtype=torch.float32) if is_ln else None
        k(tx, tw, tres, torch.empty_like(tx), tres_o, tr, tm, out_smem)
        est = cfg.smem_bytes(
            N,
            dt_c.width,
            vecsize=vs,
            arch_major=major,
            res_width=res_c.width if res_c is not None else 0,
            is_layernorm=is_ln,
        )
    else:
        op = RMSNormBackward(dt_c, N, dout_dtype=dt_c, is_layernorm=is_ln, vecsize=vs, config=cfg)

        @cute.jit
        def _probe_bwd(op: cutlass.Constexpr, x, w, dout, rstd, mean, dx, dw, out_b, stream):
            op(x, w, dout, None, rstd, mean, dx, dw, None, None, 1, stream)
            smem = cmem.get_kernel_smem_size(op.kernel)
            _store_smem_k(smem, out_b).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)

        x_f = fake_tensor(dt_c, (b, N), vs)
        w_f = fake_tensor(f32, (N,), vs)
        r_f = fake_tensor(f32, (b,))
        m_f = fake_tensor(f32, (b,)) if is_ln else None
        dw_f = fake_tensor(f32, (bp, N), vs)
        k = cute.compile(
            _probe_bwd,
            op,
            x_f,
            w_f,
            x_f,
            r_f,
            m_f,
            x_f,
            dw_f,
            ob,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        tx = torch.randn(4, N, device="cuda", dtype=dtype)
        tw = torch.randn(N, device="cuda", dtype=torch.float32)
        tr = torch.ones(4, device="cuda", dtype=torch.float32)
        tm = torch.zeros(4, device="cuda", dtype=torch.float32) if is_ln else None
        tdw = torch.empty(4, N, device="cuda", dtype=torch.float32)
        k(tx, tw, tx, tr, tm, torch.empty_like(tx), tdw, out_smem)
        est = cfg.smem_bytes(
            N, dt_c.width, dt_c.width, vecsize=vs, arch_major=major, is_layernorm=is_ln
        )

    actual = int(out_smem.item())
    assert actual == est, (
        f"{kind} smem_bytes mismatch for N={N} dt={dtype} ln={is_ln} cfg={cfg}: "
        f"model={est} vs compiled={actual}"
    )


@pytest.mark.long_running
@pytest.mark.parametrize(
    "M,N,dtype",
    [
        (199, 6152, torch.float32),  # ragged tile_n rounding over 99 KB at cn=1
        (199, 8192, torch.float32),  # row_bytes=32 KB (16 KB < row_bytes < 48 KB)
        (199, 12304, torch.bfloat16),  # ragged tile_n rounding over 99 KB at cn=1
        (199, 16384, torch.bfloat16),  # row_bytes=32 KB
        (1024, 65536, torch.float32),  # SM120 single-stage fallback, multi-iter persistent loop
        (199, 98304, torch.bfloat16),  # SM120 c8 12K elems/CTA: 256 threads
        (1024, 131072, torch.bfloat16),  # SM120 single-stage fallback, multi-iter persistent loop
        (199, 180224, torch.float32),  # SM90/SM100 c16 11K elems/CTA fp32: 256 threads
        (199, 196608, torch.bfloat16),  # SM90/SM100 c16 12K elems/CTA: 256 threads, cp.async
    ],
)
def test_rmsnorm_layernorm_bwd_smem_boundary_shapes(M, N, dtype):
    """End-to-end numerical regression test on SM120 smem-boundary and SM90/SM100 cp.async shapes
    for RMSNorm & LayerNorm."""
    major = _device_capacity_or_skip()
    cap = _max_dynamic_smem_bytes()
    x_bits = dtype.itemsize * 8
    vecsize = math.gcd(N, 128 // max(x_bits, 32))
    bwd_cfg = RmsNormBwdConfig.from_analytical_heuristic(
        N, x_bits, x_bits, T_hint=M, num_acc=2, vecsize=vecsize, is_layernorm=True
    )
    if (
        cap
        and bwd_cfg.smem_bytes(
            N, x_bits, x_bits, vecsize=vecsize, arch_major=major, is_layernorm=True
        )
        > cap
    ):
        pytest.skip(f"sm_{major}x: bwd exceeds {cap} B opt-in SMEM")
    if major == 12:
        # Ensure heuristic actually exercises the intended SM120 paths.
        if (dtype == torch.float32 and N == 65536) or (dtype == torch.bfloat16 and N == 131072):
            assert bwd_cfg.cluster_n == 8 and bwd_cfg.smem_stages == 1
        else:
            assert bwd_cfg.cluster_n >= 2

    device = "cuda"
    atol = TOLERANCES[dtype]
    torch.random.manual_seed(0)

    x = torch.randn(M, N, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(N, device=device, dtype=torch.float32, requires_grad=True)
    dout = torch.randn(M, N, device=device, dtype=dtype)

    # RMSNorm fwd + bwd
    x_ref = x.detach().clone().requires_grad_()
    w_ref = w.detach().clone().requires_grad_()
    out = rmsnorm(x, w, eps=1e-6)
    out_ref = rmsnorm_ref(x_ref, w_ref, eps=1e-6)
    out.backward(dout)
    out_ref.backward(dout)
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=1e-3)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=5e-6 * (M**0.5), rtol=1e-3)

    # LayerNorm fwd + bwd (with bias -> num_acc=2)
    x_ln = x.detach().clone()
    w_ln = w.detach().clone()
    x_ln_ref = x_ln.float().requires_grad_()
    w_ln_ref = w_ln.clone().requires_grad_()
    b_ln_ref = torch.zeros(N, device=device, dtype=torch.float32, requires_grad=True)
    out_ln, rstd, mean = layernorm_fwd(x_ln, w_ln, eps=1e-6, return_rstd=True, return_mean=True)
    dx_ln, dw_ln, db_ln = layernorm_bwd(x_ln, w_ln, dout, rstd, mean, has_bias=True)
    out_ln_ref = torch.nn.functional.layer_norm(x_ln_ref, (N,), w_ln_ref, b_ln_ref, eps=1e-6)
    out_ln_ref.backward(dout.float())
    torch.testing.assert_close(out_ln, out_ln_ref.detach().to(dtype), atol=atol, rtol=1e-2)
    torch.testing.assert_close(dx_ln, x_ln_ref.grad.to(dtype), atol=atol, rtol=2e-2)
    sum_atol = 5e-6 * (M**0.5) if dtype == torch.float32 else 1e-3 * (M**0.5)
    torch.testing.assert_close(dw_ln, w_ln_ref.grad, atol=sum_atol, rtol=1e-3)
    torch.testing.assert_close(db_ln, b_ln_ref.grad, atol=sum_atol, rtol=1e-3)


@pytest.mark.parametrize(
    "N,dtype",
    [
        (4097, torch.float32),  # 16388 B (% 16 == 4), vecsize=1 (32-bit cp.async)
        (8193, torch.float32),  # 32772 B (% 16 == 4), cn=2 -> 8193 // 2 == 4096 (old bug!)
        (16390, torch.bfloat16),  # 32780 B (% 16 == 12), vecsize=2 (32-bit cp.async)
        (24580, torch.bfloat16),  # 49160 B (% 16 == 8), cn=8 -> 24580 // 8 == 3072 (old bug!)
    ],
)
def test_rmsnorm_bwd_odd_n_tma_guard(N, dtype):
    """Regression test: unaligned row strides (N*bytes % 16 != 0) must disable TMA cleanly."""
    major = _device_capacity_or_skip()
    cap = _max_dynamic_smem_bytes()
    x_bits = dtype.itemsize * 8
    vecsize = math.gcd(N, 128 // max(x_bits, 32))
    bwd_cfg = RmsNormBwdConfig.from_analytical_heuristic(
        N, x_bits, x_bits, T_hint=37, num_acc=2, vecsize=vecsize, is_layernorm=True
    )
    assert not bwd_cfg.uses_tma(N, x_bits, x_bits, per_head=False)
    if (
        cap
        and bwd_cfg.smem_bytes(
            N, x_bits, x_bits, vecsize=vecsize, arch_major=major, is_layernorm=True
        )
        > cap
    ):
        pytest.skip(f"sm_{major}x: exceeds {cap} B opt-in SMEM")

    M = 37
    atol = TOLERANCES[dtype]
    torch.random.manual_seed(0)
    x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(N, device="cuda", dtype=torch.float32, requires_grad=True)
    dout = torch.randn(M, N, device="cuda", dtype=dtype)
    x_ref = x.detach().clone().requires_grad_()
    w_ref = w.detach().clone().requires_grad_()
    out = rmsnorm(x, w, eps=1e-6)
    out_ref = rmsnorm_ref(x_ref, w_ref, eps=1e-6)
    out.backward(dout)
    out_ref.backward(dout)
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=1e-3)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=5e-6 * (M**0.5), rtol=1e-3)


@pytest.mark.parametrize(
    "N,cfg",
    [
        (4096, RmsNormBwdConfig(128, 128, 1, "smem", None, False, smem_stages=1)),
        (4096, RmsNormBwdConfig(128, 128, 1, "smem", None, True, smem_stages=1)),
        (4096, RmsNormBwdConfig(128, 128, 2, "smem", None, True, smem_stages=1)),
        (512, RmsNormBwdConfig(128, 64, 1, None, None, False, smem_stages=1)),
    ],
)
def test_rmsnorm_bwd_smem_stages_1_explicit(N, cfg):
    """Exercise smem_stages=1 across cp.async, TMA, clustered, and multi-row paths on every GPU."""
    major = _device_capacity_or_skip()
    if major < 9 and (cfg.cluster_n > 1 or cfg.use_tma):
        pytest.skip("cluster/TMA requires SM90+")
    M = 199
    dtype = torch.bfloat16
    torch.random.manual_seed(0)
    x = torch.randn(M, N, device="cuda", dtype=dtype)
    w = torch.randn(N, device="cuda", dtype=torch.float32)
    dout = torch.randn(M, N, device="cuda", dtype=dtype)
    rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
    dx = torch.empty_like(x)
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count * 2
    dw_partial = torch.empty((sm_count, N), device="cuda", dtype=torch.float32)
    rmsnorm_bwd_tuned.fn(
        x,
        w,
        dout,
        rstd,
        dx,
        dw_partial=dw_partial,
        has_dw_partial=True,
        has_db_partial=False,
        config=cfg,
    )
    dx_ref, dw_ref = rmsnorm_bwd_ref(x, w, dout, rstd, eps=1e-6)
    torch.testing.assert_close(dx, dx_ref, atol=TOLERANCES[dtype], rtol=1e-3)
    torch.testing.assert_close(dw_partial.sum(dim=0), dw_ref, atol=5e-6 * (M**0.5), rtol=1e-3)


def test_rmsnorm_bwd_through_pool(through_pool):
    """Verify _compile_rmsnorm_bwd_kernel submits cleanly to the async-compile pool."""
    _device_capacity_or_skip()
    # Use an N not shared with other tests so the session async-compile pool
    # hasn't already marked this sha done in the global CACHE_DIR under --async-compile.
    M, N = 64, 1040
    dtype = torch.bfloat16
    torch.random.manual_seed(0)
    x = torch.randn(M, N, device="cuda", dtype=dtype)
    w = torch.randn(N, device="cuda", dtype=torch.float32)
    dout = torch.randn(M, N, device="cuda", dtype=dtype)
    rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)

    def _call():
        return rmsnorm_bwd(x, w, dout, rstd)

    (dx, dw, *_), n_submitted = through_pool(_call, cold=(_compile_rmsnorm_bwd_kernel,))
    assert n_submitted >= 1
    dx_ref, dw_ref = rmsnorm_bwd_ref(x, w, dout, rstd, eps=1e-6)
    torch.testing.assert_close(dx, dx_ref, atol=TOLERANCES[dtype], rtol=1e-3)
    torch.testing.assert_close(dw, dw_ref, atol=5e-6 * (M**0.5), rtol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_layernorm", [False, True])
@pytest.mark.parametrize("layout", ["stride_only", "ptr_shifted", "transposed", "odd_n"])
def test_rmsnorm_strided_and_unaligned(dtype, is_layernorm, layout):
    """RMSNorm and LayerNorm fwd/bwd must derive alignment from actual strides/pointers
    and handle vecsize * width < 32 bits (odd N bf16) with explicit OOB zero-fill."""
    from quack.rmsnorm import layernorm_bwd, layernorm_fwd, layernorm_mean_ref, layernorm_rstd_ref

    device = "cuda"
    atol = TOLERANCES[dtype]
    torch.random.manual_seed(0)
    M = 17
    if layout == "stride_only":
        x = torch.randn(M, 5, device=device, dtype=dtype)[:, :4]
        assert x.data_ptr() % 16 == 0 and x.stride() == (5, 1)
    elif layout == "ptr_shifted":
        x = torch.randn(M, 8, device=device, dtype=dtype)[:, 1:5]
        assert x.stride() == (8, 1) and x.data_ptr() % 16 != 0
    elif layout == "transposed":
        x = torch.randn(4, M, device=device, dtype=dtype).t()
        assert x.stride() == (1, 17)
    elif layout == "odd_n":
        x = torch.randn(M, 5, device=device, dtype=dtype)

    N = x.size(1)
    w = torch.randn(N + 2, device=device, dtype=torch.float32)[1 : N + 1]
    b = torch.randn(N + 2, device=device, dtype=torch.float32)[1 : N + 1]
    dout = torch.randn(M, N + 1, device=device, dtype=dtype)[:, :N]

    if is_layernorm:
        out, rstd, mean = layernorm_fwd(x, w, bias=b, eps=1e-6, return_rstd=True, return_mean=True)
        dx, dw, db = layernorm_bwd(x, w, dout, rstd, mean, has_bias=True)
        x_ref = x.detach().float().requires_grad_(True)
        w_ref = w.detach().float().requires_grad_(True)
        b_ref = b.detach().float().requires_grad_(True)
        out_ref = torch.nn.functional.layer_norm(x_ref, (N,), w_ref, b_ref, eps=1e-6)
        out_ref.backward(dout.float())
        torch.testing.assert_close(out, out_ref.to(dtype), atol=atol, rtol=1e-3)
        torch.testing.assert_close(rstd, layernorm_rstd_ref(x, eps=1e-6), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(mean, layernorm_mean_ref(x), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(dx, x_ref.grad.to(dtype), atol=atol, rtol=2e-2)
        torch.testing.assert_close(dw, w_ref.grad, atol=5e-4, rtol=1e-3)
        torch.testing.assert_close(db, b_ref.grad, atol=5e-4, rtol=1e-3)
    else:
        res = torch.randn(M, N + 1, device=device, dtype=dtype)[:, :N]
        x_leaf = x.detach().requires_grad_(True)
        w_leaf = w.detach().requires_grad_(True)
        res_leaf = res.detach().requires_grad_(True)
        out = rmsnorm(x_leaf, w_leaf, residual=res_leaf, eps=1e-6)
        out.backward(dout)

        x_ref = x.detach().float().requires_grad_(True)
        w_ref = w.detach().float().requires_grad_(True)
        res_ref = res.detach().float().requires_grad_(True)
        h_ref = x_ref + res_ref
        rstd_ref = torch.rsqrt(h_ref.square().mean(dim=-1, keepdim=True) + 1e-6)
        out_ref = h_ref * rstd_ref * w_ref
        out_ref.backward(dout.float())

        torch.testing.assert_close(out, out_ref.to(dtype), atol=atol, rtol=1e-3)
        torch.testing.assert_close(x_leaf.grad, x_ref.grad.to(dtype), atol=atol, rtol=2e-2)
        torch.testing.assert_close(res_leaf.grad, res_ref.grad.to(dtype), atol=atol, rtol=2e-2)
        w_atol = 5e-4 if dtype == torch.float32 else 5e-2
        torch.testing.assert_close(w_leaf.grad, w_ref.grad, atol=w_atol, rtol=1e-2)
        # Also verify tight agreement against the bf16-saved residual_out backward reference.
        h_saved = (x.float() + res.float()).to(dtype).float()
        rstd_saved = torch.rsqrt(
            (x.float() + res.float()).square().mean(dim=-1, keepdim=True) + 1e-6
        )
        dw_saved_ref = (dout.float() * h_saved * rstd_saved).sum(dim=0)
        torch.testing.assert_close(w_leaf.grad, dw_saved_ref, atol=5e-4, rtol=1e-3)


@pytest.mark.parametrize(
    "case", ["x_strided", "x_ptr_shifted", "dres_strided", "per_head", "dw_partial_strided"]
)
def test_rmsnorm_bwd_strided_tma_and_partial_alignment(case):
    """TMA must be disabled when x/dout row stride or base pointer is not 16B-aligned
    even when N*bytes % 16 == 0, and misaligned dresidual_out/per-head/dw_partial must work."""
    from quack.rmsnorm import _rmsnorm_bwd, get_sm_count

    _device_capacity_or_skip()
    device = "cuda"
    dtype = torch.bfloat16
    atol = TOLERANCES[dtype]
    torch.random.manual_seed(0)

    if case == "per_head":
        M, H, N = 8, 4, 64
        x = (
            torch.randn(M, H, N + 1, device=device, dtype=dtype)[..., :N]
            .detach()
            .requires_grad_(True)
        )
        w = (
            torch.randn(H, N + 1, device=device, dtype=torch.float32)[..., :N]
            .detach()
            .requires_grad_(True)
        )
        dout = torch.randn(M, H, N + 1, device=device, dtype=dtype)[..., :N]
        out = rmsnorm(x, w, eps=1e-6)
        out.backward(dout)
        x_ref = x.detach().float().requires_grad_(True)
        w_ref = w.detach().float().requires_grad_(True)
        out_ref = x_ref * torch.rsqrt(x_ref.square().mean(dim=-1, keepdim=True) + 1e-6) * w_ref
        out_ref.backward(dout.float())
        torch.testing.assert_close(out, out_ref.to(dtype), atol=atol, rtol=1e-3)
        torch.testing.assert_close(x.grad, x_ref.grad.to(dtype), atol=atol, rtol=2e-2)
        torch.testing.assert_close(w.grad, w_ref.grad, atol=5e-4, rtol=1e-3)
        return

    if case == "dw_partial_strided":
        M, N = 17, 24
        x = torch.randn(M, N, device=device, dtype=dtype)
        w = torch.randn(N, device=device, dtype=dtype)
        dout = torch.randn(M, N, device=device, dtype=dtype)
        rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
        sm_count = get_sm_count(N, x.device)
        dx = torch.empty(M, N, device=device, dtype=dtype)
        dw_partial = torch.empty(sm_count, N + 1, device=device, dtype=torch.float32)[:, :N]
        assert dw_partial.stride() == (N + 1, 1)
        _rmsnorm_bwd(x, w, dout, rstd, dx, dw_partial, None, None, None, sm_count)
        dx_ref, dw_ref = rmsnorm_bwd_ref(x, w, dout, rstd, eps=1e-6)
        torch.testing.assert_close(dx, dx_ref, atol=atol, rtol=2e-2)
        torch.testing.assert_close(dw_partial.sum(dim=0).to(dtype), dw_ref, atol=atol, rtol=2e-2)
        return

    # N=4096 bf16 (8192 B % 16 == 0): heuristic enables TMA on SM90+ when aligned.
    M, N = 17, 4096
    w = torch.randn(N, device=device, dtype=torch.float32)
    dout = torch.randn(M, N, device=device, dtype=dtype)
    dres_out = None
    if case == "x_strided":
        x = torch.randn(M, N + 1, device=device, dtype=dtype)[:, :N]
        assert x.stride() == (N + 1, 1)
    elif case == "x_ptr_shifted":
        x = torch.randn(M, N + 8, device=device, dtype=dtype)[:, 1 : N + 1]
        assert x.stride() == (N + 8, 1) and x.data_ptr() % 16 != 0
    elif case == "dres_strided":
        x = torch.randn(M, N, device=device, dtype=dtype)
        dres_out = torch.randn(M, N + 1, device=device, dtype=dtype)[:, :N]
        assert dres_out.stride() == (N + 1, 1)

    rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
    dx, dw, _, _ = rmsnorm_bwd(x, w, dout, rstd, dresidual_out=dres_out)
    dx_ref, dw_ref = rmsnorm_bwd_ref(x, w, dout, rstd, eps=1e-6)
    if dres_out is not None:
        dx_ref = (dx_ref.float() + dres_out.float()).to(dtype)
    torch.testing.assert_close(dx, dx_ref, atol=atol, rtol=2e-2)
    torch.testing.assert_close(dw, dw_ref, atol=5e-4, rtol=1e-3)


@pytest.mark.parametrize(
    "x_dtype,dout_dtype",
    [
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
    ],
)
def test_rmsnorm_bwd_multiwave_mixed_sync_async_and_shifted_db(x_dtype, dout_dtype):
    """Exercise RMSNormBackward main-loop OOB fill over multiple waves (sm_count=1, M=17),
    3 smem stages, padded N=133, mixed sync/async x & dout copies, and shifted dw/db_partial."""
    _device_capacity_or_skip()
    device = "cuda"
    M, N = 17, 133
    torch.random.manual_seed(0)
    x = torch.randn(M, N + 1, device=device, dtype=x_dtype)[:, :N]
    dout = torch.randn(M, N + 1, device=device, dtype=dout_dtype)[:, :N]
    w = torch.randn(N, device=device, dtype=torch.float32)
    b = torch.randn(N, device=device, dtype=torch.float32)
    mean = x.float().mean(dim=-1)
    rstd = torch.rsqrt(((x.float() - mean.unsqueeze(1)) ** 2).mean(dim=-1) + 1e-6)
    dx = torch.empty(M, N + 1, device=device, dtype=x_dtype)[:, :N]
    # sm_count=1 forces 17/2 = 9 waves through the main-loop prefetch and OOB fill.
    dw_partial = torch.empty(1, N + 2, device=device, dtype=torch.float32)[:, 1 : N + 1]
    db_partial = torch.empty(1, N + 2, device=device, dtype=torch.float32)[:, 1 : N + 1]
    assert dw_partial.data_ptr() % 16 != 0 and db_partial.data_ptr() % 16 != 0
    cfg = RmsNormBwdConfig(
        num_threads=128,
        threads_per_row=64,
        cluster_n=1,
        reload_wdy=None,
        reload_x=None,
        use_tma=False,
        smem_stages=3,
    )
    rmsnorm_bwd_tuned.fn(
        x,
        w,
        dout,
        rstd,
        dx,
        dw_partial=dw_partial,
        db_partial=db_partial,
        sm_count=1,
        has_dw_partial=True,
        has_db_partial=True,
        mean=mean,
        is_layernorm=True,
        config=cfg,
    )
    x_ref = x.detach().float().requires_grad_(True)
    w_ref = w.detach().float().requires_grad_(True)
    b_ref = b.detach().float().requires_grad_(True)
    out_ref = torch.nn.functional.layer_norm(x_ref, (N,), w_ref, b_ref, eps=1e-6)
    out_ref.backward(dout.float())
    atol = max(TOLERANCES[x_dtype], TOLERANCES[dout_dtype])
    torch.testing.assert_close(dx, x_ref.grad.to(x_dtype), atol=atol, rtol=2e-2)
    torch.testing.assert_close(dw_partial.sum(dim=0), w_ref.grad, atol=5e-3, rtol=2e-2)
    torch.testing.assert_close(db_partial.sum(dim=0), b_ref.grad, atol=5e-3, rtol=2e-2)


def test_rmsnorm_alignment_tuning_key_empty_and_overlap_edges(monkeypatch):
    """Verify: (1) alignment-sensitive autotune keys distinguish aligned vs shifted views
    that have different smem footprints; (2) empty M=0 bwd zeros dw/db_partial;
    (3) M>0,N=0 fwd raises; (4) overlapping outputs raise and singleton last-dim works."""
    from quack.rmsnorm import _compile_rmsnorm_bwd_kernel, _rmsnorm_bwd, _rmsnorm_fwd
    from quack.rmsnorm_config import prune_invalid_rmsnorm_bwd_configs, rmsnorm_bwd_tuning_key

    _device_capacity_or_skip()
    device = "cuda"
    # Concrete H100 smem divergence case: N=4616 bf16, nt=256/tpr=64/c1/3 stages/no TMA
    # uses 224320 B at vec=1 (fits 232448 B) vs 245824 B at vec=8 (overflows).
    M, N = 8, 4616
    backing = torch.randn(M, N + 8, device=device, dtype=torch.bfloat16)
    x_aligned = backing[:, :N]
    x_shifted = backing[:, 1 : N + 1]
    assert x_aligned.stride() == x_shifted.stride()
    dout_aligned = torch.randn(M, N, device=device, dtype=torch.bfloat16)
    dx_aligned = torch.empty(M, N, device=device, dtype=torch.bfloat16)
    k_aligned = rmsnorm_bwd_tuning_key(dict(x=x_aligned, dout=dout_aligned, dx=dx_aligned))
    k_shifted = rmsnorm_bwd_tuning_key(dict(x=x_shifted, dout=dout_aligned, dx=dx_aligned))
    assert k_aligned != k_shifted
    assert k_aligned == (8, True) and k_shifted == (1, False)

    edge_cfg = AutotuneConfig(config=RmsNormBwdConfig(256, 64, 1, None, None, False, smem_stages=3))
    major = _device_capacity_or_skip()
    if major in (9, 10):
        assert (
            len(
                prune_invalid_rmsnorm_bwd_configs(
                    [edge_cfg], dict(x=x_shifted, dout=dout_aligned, dx=dx_aligned)
                )
            )
            == 1
        )
        with pytest.raises(ValueError, match="dynamic shared memory"):
            prune_invalid_rmsnorm_bwd_configs(
                [edge_cfg], dict(x=x_aligned, dout=dout_aligned, dx=dx_aligned)
            )
        # Launching edge_cfg on x_shifted must succeed (speculative vec=8 resolution
        # overflows smem, so the fast path must fall through to actual vec=1 resolution).
        rstd_edge = torch.rsqrt(x_shifted.float().pow(2).mean(dim=-1) + 1e-6)
        dx_shifted = torch.empty_like(dx_aligned)
        rmsnorm_bwd_tuned.fn(
            x_shifted,
            None,
            dout_aligned,
            rstd_edge,
            dx_shifted,
            sm_count=16,
            config=edge_cfg.kwargs["config"],
        )
        dx_ref, _ = rmsnorm_bwd_ref(x_shifted.contiguous(), None, dout_aligned, rstd_edge)
        torch.testing.assert_close(dx_shifted, dx_ref, atol=TOLERANCES[torch.bfloat16], rtol=1e-3)

        # Warm M=1 TMA cache entry must NOT be dispatched for an odd row stride on x or dout
        # (TVM-FFI skips stride checks for extent-1 dims).
        w_tma = torch.randn(4096, device=device, dtype=torch.float32)
        x_m1 = torch.randn(1, 4096, device=device, dtype=torch.bfloat16)
        d_m1 = torch.randn(1, 4096, device=device, dtype=torch.bfloat16)
        r_m1 = torch.rand(1, device=device, dtype=torch.float32) + 0.5
        rmsnorm_bwd(x_m1, w_tma, d_m1, r_m1)
        tma_keys = [
            k
            for k in _compile_rmsnorm_bwd_kernel.cache
            if k[0] == 4096 and k[-1] is True and k[-2].use_tma
        ]
        assert tma_keys, "Expected warmed N=4096 TMA backward kernel in cache"
        for k in tma_keys:
            orig_fn = _compile_rmsnorm_bwd_kernel.cache[k]

            def _guarded_tma(x_arg, w_arg, d_arg, *rest, _fn=orig_fn):
                assert (x_arg.stride(0) * x_arg.element_size()) % 16 == 0, x_arg.stride()
                assert (d_arg.stride(0) * d_arg.element_size()) % 16 == 0, d_arg.stride()
                return _fn(x_arg, w_arg, d_arg, *rest)

            monkeypatch.setitem(_compile_rmsnorm_bwd_kernel.cache, k, _guarded_tma)

        x_m1_odd = torch.randn(2 * 4097, device=device, dtype=torch.bfloat16).as_strided(
            (1, 4096), (4097, 1)
        )
        d_m1_odd = torch.randn(2 * 4097, device=device, dtype=torch.bfloat16).as_strided(
            (1, 4096), (4097, 1)
        )
        for x_case, d_case in ((x_m1_odd, d_m1), (x_m1, d_m1_odd)):
            dx_odd, dw_odd, _, _ = rmsnorm_bwd(x_case, w_tma, d_case, r_m1)
            dx_odd_ref, dw_odd_ref = rmsnorm_bwd_ref(
                x_case.contiguous(), w_tma, d_case.contiguous(), r_m1
            )
            torch.testing.assert_close(
                dx_odd, dx_odd_ref, atol=TOLERANCES[torch.bfloat16], rtol=1e-3
            )
            torch.testing.assert_close(dw_odd, dw_odd_ref, atol=1e-3, rtol=1e-3)

    # Empty M=0 bwd must zero non-empty dw_partial / db_partial through both direct and tuned paths.
    dw_p = torch.full((4, 16), 99.0, device=device, dtype=torch.float32)
    db_p = torch.full((4, 16), 99.0, device=device, dtype=torch.float32)
    _rmsnorm_bwd(
        torch.empty(0, 16, device=device, dtype=torch.float32),
        torch.ones(16, device=device, dtype=torch.float32),
        torch.empty(0, 16, device=device, dtype=torch.float32),
        torch.empty(0, device=device, dtype=torch.float32),
        torch.empty(0, 16, device=device, dtype=torch.float32),
        dw_p,
        db_p,
        sm_count=4,
    )
    assert torch.all(dw_p == 0) and torch.all(db_p == 0)

    dw_p2 = torch.full((4, 16), 77.0, device=device, dtype=torch.float32)
    db_p2 = torch.full((4, 16), 77.0, device=device, dtype=torch.float32)
    rmsnorm_bwd_tuned(
        torch.empty(0, 16, device=device, dtype=torch.float32),
        torch.ones(16, device=device, dtype=torch.float32),
        torch.empty(0, 16, device=device, dtype=torch.float32),
        torch.empty(0, device=device, dtype=torch.float32),
        torch.empty(0, 16, device=device, dtype=torch.float32),
        dw_partial=dw_p2,
        db_partial=db_p2,
        sm_count=4,
        has_dw_partial=True,
        has_db_partial=True,
    )
    assert torch.all(dw_p2 == 0) and torch.all(db_p2 == 0)

    # reload_from="gmem" with M=1, N=128, nt=128/tpr=64 (tail CTA has row >= M) must not read OOB.
    x_tail = torch.randn(1, 128, device=device, dtype=torch.float32)
    w_tail = torch.randn(128, device=device, dtype=torch.float32)
    out_tail = torch.empty_like(x_tail)
    rstd_tail = torch.empty(1, device=device, dtype=torch.float32)
    mean_tail = torch.empty(1, device=device, dtype=torch.float32)
    rmsnorm_fwd_tuned.fn(
        x_tail,
        w_tail,
        out_tail,
        rstd=rstd_tail,
        mean=mean_tail,
        eps=1e-6,
        is_layernorm=True,
        config=RmsNormFwdConfig(128, 64, 1, "gmem", False),
    )
    torch.testing.assert_close(
        out_tail,
        torch.nn.functional.layer_norm(x_tail, (128,), w_tail, None, eps=1e-6),
        atol=1e-4,
        rtol=1e-4,
    )

    # Autotuner must distinguish declared scalar keys passed positionally (not just as kwargs).
    from quack.autotuner import Autotuner

    calls = []

    def _dummy(a, flag=False, config=None):
        calls.append((flag, config))

    tuner = Autotuner(
        _dummy,
        key=["flag"],
        configs=[AutotuneConfig(config=0), AutotuneConfig(config=1)],
        do_bench=lambda fn, quantiles=None: (fn(), [1.0, 1.0, 1.0])[1],
        cache_results=False,
    )
    t_small = torch.empty(4, 4, device=device)
    tuner(t_small, False)
    tuner(t_small, True)
    assert len(tuner.cache) == 2

    # M>0, N=0 fwd must raise rather than leave rstd/mean uninitialized.
    with pytest.raises(ValueError, match="N > 0"):
        _rmsnorm_fwd(
            torch.empty(4, 0, device=device, dtype=torch.float32),
            None,
            torch.empty(4, 0, device=device, dtype=torch.float32),
            rstd=torch.empty(4, device=device, dtype=torch.float32),
        )

    # Non-unit last-dim output stride must be rejected; singleton last-dim view must work.
    bad_out = torch.empty(4, 4, device=device, dtype=torch.float32).t()
    with pytest.raises(ValueError, match="contiguous"):
        _rmsnorm_fwd(torch.randn(4, 4, device=device, dtype=torch.float32), None, bad_out)

    x1 = torch.randn(7, 1, device=device, dtype=torch.float32)
    out1 = torch.empty(1, 7, device=device, dtype=torch.float32).t()
    assert out1.shape == (7, 1) and out1.stride() == (1, 7)
    _rmsnorm_fwd(x1, None, out1, eps=1e-6)
    torch.testing.assert_close(out1, rmsnorm_ref(x1, eps=1e-6), atol=1e-4, rtol=1e-4)
