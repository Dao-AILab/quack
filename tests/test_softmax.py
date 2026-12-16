# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.

import pytest
import torch
import torch.nn.functional as F

from quack.cute_dsl_utils import max_cluster_size
from quack.softmax import softmax, softmax_fwd, softmax_bwd

TOLERANCES = {
    torch.bfloat16: (1e-2, 1e-2),
    torch.float16: (1e-3, 1e-3),
    torch.float32: (1e-4, 1e-4),
}


# Grid-reduction rationale: M=37 shares the small-batch tile choice with M=199.
# Dropped N values (512, 2048, 8192, 16384, 65536) are interior to regimes already
# covered by their neighbors (single-stage / multi-stage / SMEM-edge).
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16, torch.float32])
# @pytest.mark.parametrize("input_dtype", [torch.float32])
@pytest.mark.parametrize(
    "N",
    [192, 256, 760, 1024, 1128, 4000, 4096, 32768, 131072, 262144],
)
@pytest.mark.parametrize("M", [1, 199])
@pytest.mark.parametrize("use_compile", [False, True])
# @pytest.mark.parametrize("M", [1])
def test_softmax(M, N, input_dtype, use_compile):
    """Test Softmax forward and backward passes against reference implementation."""
    # The bwd stages the y and dy rows in SMEM, split over at most max_cluster_size
    # CTAs (the fwd normally loads directly into registers and only allocates the
    # reduction buffer in SMEM; the 4096-wide Hopper forward stages the input row).
    # Skip bwd when 2 * row_smem_per_cta exceeds opt-in SMEM: e.g.
    # fp32 N > 64K and fp16/bf16 N > 128K on SM12x (99 KB, cluster <= 8), and fp32
    # N > 128K on SM110 (227 KB, cluster <= 8).
    props = torch.cuda.get_device_properties()
    row_smem_per_cta = N * input_dtype.itemsize // max_cluster_size(props.major)
    skip_bwd = 2 * row_smem_per_cta > props.shared_memory_per_block_optin
    device = "cuda"
    atol, rtol = TOLERANCES[input_dtype]
    function = torch.compile(softmax, fullgraph=True) if use_compile else softmax

    torch.random.manual_seed(0)
    # Create input tensors (scale down to avoid overflow in softmax)
    x = (0.1 * torch.randn(M, N, device=device, dtype=input_dtype)).requires_grad_()
    x_ref = x.detach().clone().requires_grad_(True)

    # Run all kernel calls (fwd + autograd.grad for bwd) first, then do the
    # numerical / property assertions.
    out = function(x)
    out_ref = F.softmax(x_ref, dim=-1)
    if not skip_bwd:
        dy = torch.randn_like(out)
        torch.cuda.synchronize()  # without sync, torch.autograd gets wrong results
        (dx,) = torch.autograd.grad(out, x, grad_outputs=dy)
        (dx_ref,) = torch.autograd.grad(out_ref, x_ref, grad_outputs=dy)

    assert out.shape == x.shape
    assert out.dtype == input_dtype
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)
    sums = torch.sum(out, dim=-1)
    torch.testing.assert_close(sums, torch.ones_like(sums), atol=1e-4, rtol=1e-4)
    assert (out >= 0).all()
    assert (out <= 1).all()
    if skip_bwd:
        return
    assert dx.shape == dy.shape
    assert dx.dtype == input_dtype
    torch.testing.assert_close(dx, dx_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("use_compile", [False, True])
def test_softmax_extreme_values(input_dtype, use_compile):
    """Test Softmax with extreme input values."""
    device = "cuda"
    M, N = 16, 1024
    function = torch.compile(softmax, fullgraph=True) if use_compile else softmax

    x_large = torch.full((M, N), 10.0, device=device, dtype=input_dtype)
    out_large = function(x_large)
    # Should be uniform since all values are the same
    expected = torch.full_like(out_large, 1.0 / N)
    torch.testing.assert_close(out_large, expected, atol=1e-3, rtol=1e-3)
    # Test with large negative values
    x_small = torch.full((M, N), -10.0, device=device, dtype=input_dtype)
    out_small = function(x_small)
    # Should also be uniform
    torch.testing.assert_close(out_small, expected, atol=1e-3, rtol=1e-3)
    # Test with mixed extreme values
    x_mixed = torch.zeros((M, N), device=device, dtype=input_dtype)
    x_mixed[:, 0] = 10.0
    x_mixed[:, 1:] = -10.0
    out_mixed = function(x_mixed)
    # First column should be close to 1, rest close to 0
    assert (out_mixed[:, 0] > 0.99).all()
    assert (out_mixed[:, 1:] < 0.01).all()


@pytest.mark.parametrize("use_compile", [False, True])
def test_softmax_numerical_stability(use_compile):
    """Test that softmax is numerically stable."""
    device = "cuda"
    M, N = 8, 512
    function = torch.compile(softmax, fullgraph=True) if use_compile else softmax

    x = torch.randn(M, N, device=device, dtype=torch.float32)
    x_shifted = x + 100.0
    out = function(x)
    out_shifted = function(x_shifted)
    torch.testing.assert_close(out, out_shifted, atol=1e-6, rtol=1e-6)


def test_softmax_fwd_pool_carveout(through_pool, tmp_path):
    """A GPU-blind compile must preserve the occupancy hint's SMEM carveout."""
    from cutlass import BFloat16

    from quack.cache import EXPORT_FUNC_NAME
    from quack.softmax import Softmax

    # A cold key for the session pool, with 256 threads and 3 CTAs/SM.
    n = 32752
    x = torch.randn(4, n, device="cuda", dtype=torch.bfloat16)
    out, compiled = through_pool(lambda: softmax_fwd(x), cold=[Softmax.compile])
    assert compiled == 1
    torch.testing.assert_close(out, F.softmax(x.float(), dim=-1).to(x.dtype), atol=1e-6, rtol=2e-2)

    # Numerics alone can't detect a dropped launch attribute. Export the same
    # specialization in this GPU-visible process, bypassing both cache layers.
    (pool_obj,) = tmp_path.rglob("*.o")
    direct = Softmax.compile.__wrapped__(BFloat16, BFloat16, n, 8)
    direct_obj = tmp_path / "direct.o"
    direct.export_to_c(object_file_path=str(direct_obj), function_name=EXPORT_FUNC_NAME)
    assert pool_obj.read_bytes() == direct_obj.read_bytes()


def test_softmax_fwd_empty():
    """softmax_fwd must handle zero-batch inputs without launching a kernel."""
    N = 4096
    x = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    out = softmax_fwd(x)
    assert out.shape == x.shape and out.numel() == 0


def test_softmax_bwd_empty():
    """softmax_bwd must handle zero-batch inputs without launching a kernel."""
    N = 4096
    dy = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    y = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    dx = softmax_bwd(dy, y)
    assert dx.shape == dy.shape and dx.numel() == 0


@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "layout", ["stride_only", "ptr_shifted", "transposed", "odd_n", "wide_strided"]
)
def test_softmax_strided_and_unaligned(input_dtype, layout):
    """Softmax fwd and bwd must derive vectorization from actual stride/pointer alignment
    and fall back cleanly when vecsize * width < 32 bits (no 16-bit cp.async)."""
    from quack.softmax import _softmax_backward, _softmax_fwd

    device = "cuda"
    atol, rtol = TOLERANCES[input_dtype]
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
    elif layout == "wide_strided":
        backing = 0.1 * torch.randn(M, 257, device=device, dtype=input_dtype)
        x = backing[:, :256]
        assert x.stride() == (257, 1)

    x_leaf = x.detach().requires_grad_(True)
    x_ref = x.detach().float().requires_grad_(True)
    out = softmax(x_leaf)
    out_ref = F.softmax(x_ref, dim=-1)
    # Also feed a strided upstream gradient dy.
    N = x.size(1)
    dy_backing = torch.randn(M, N + 1, device=device, dtype=input_dtype)
    dy = dy_backing[:, :N]
    (dx,) = torch.autograd.grad(out, x_leaf, grad_outputs=dy)
    (dx_ref,) = torch.autograd.grad(out_ref, x_ref, grad_outputs=dy.float())

    torch.testing.assert_close(out, out_ref.to(input_dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dx, dx_ref.to(input_dtype), atol=atol, rtol=rtol)

    # Also exercise caller-supplied strided output buffers directly.
    if layout in ("stride_only", "ptr_shifted"):
        out_buf = torch.empty(M, N + 1, device=device, dtype=input_dtype)[:, :N]
        dx_buf = torch.empty(M, N + 1, device=device, dtype=input_dtype)[:, :N]
        _softmax_fwd(x, out_buf)
        _softmax_backward(dy, out_buf, dx_buf)
        torch.testing.assert_close(out_buf, out_ref.to(input_dtype), atol=atol, rtol=rtol)
        torch.testing.assert_close(dx_buf, dx_ref.to(input_dtype), atol=atol, rtol=rtol)


@pytest.mark.parametrize("fill", [-torch.inf, -1e10, "min"])
@pytest.mark.parametrize("N,dtype", [(4096, torch.float32), (32768, torch.bfloat16)])
def test_softmax_mask(N, dtype, fill):
    # Leave whole warps (and, for the wide row, CTAs) at -inf or a large finite
    # mask fill (-1e10, finfo.min). Their maxima must not poison the sum or
    # replace a legitimate negative row maximum. Row 2 is all fill: torch maps
    # all -inf to NaN and finite fills to uniform.
    fill_val = torch.finfo(dtype).min if fill == "min" else fill
    x = torch.full((3, N), fill_val, dtype=dtype, device="cuda")
    kept = -200 - torch.arange(8, device="cuda", dtype=dtype)
    x[0, :8] = kept
    x[1, -8:] = kept
    ref = F.softmax(x.float(), dim=-1).to(dtype)
    torch.testing.assert_close(
        softmax_fwd(x),
        ref,
        atol=0,
        rtol=TOLERANCES[dtype][1],
        equal_nan=(fill == -torch.inf),
    )


@pytest.mark.parametrize("N", [131076, 151936])
def test_softmax_wide_nonround_padded_cta(N):
    """A trailing CTA containing only padding must contribute zero mass at both
    vec=4 (131076) and vec=8 (151936, Qwen vocabulary size)."""
    props = torch.cuda.get_device_properties()
    dtype = torch.bfloat16
    row_smem_per_cta = N * dtype.itemsize // max_cluster_size(props.major)
    if 2 * row_smem_per_cta > props.shared_memory_per_block_optin:
        pytest.skip(f"sm_{props.major}x: exceeds SMEM")
    device = "cuda"
    M = 4
    atol, rtol = TOLERANCES[dtype]
    torch.random.manual_seed(0)
    x = (0.1 * torch.randn(M, N, device=device, dtype=dtype)).requires_grad_(True)
    x_ref = x.detach().float().requires_grad_(True)
    out = softmax(x)
    out_ref = F.softmax(x_ref, dim=-1)
    dy = torch.randn_like(out)
    (dx,) = torch.autograd.grad(out, x, grad_outputs=dy)
    (dx_ref,) = torch.autograd.grad(out_ref, x_ref, grad_outputs=dy.float())
    assert torch.isfinite(out).all() and torch.isfinite(dx).all()
    torch.testing.assert_close(
        out.float().sum(dim=-1), torch.ones(M, device=device), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(out, out_ref.to(dtype), atol=1e-6, rtol=2e-2)
    torch.testing.assert_close(dx, dx_ref.to(dtype), atol=1e-6, rtol=2e-2)


def test_softmax_singleton_and_noncontiguous_outputs():
    """Singleton last-dim output views must work; non-unit last-dim output stride must fail."""
    from quack.softmax import _softmax_fwd

    device = "cuda"
    M = 7
    x = torch.randn(M, 1, device=device, dtype=torch.float32)
    out_singleton = torch.empty(1, M, device=device, dtype=torch.float32).t()
    assert out_singleton.shape == (M, 1) and out_singleton.stride() == (1, M)
    _softmax_fwd(x, out_singleton)
    torch.testing.assert_close(out_singleton, torch.ones_like(out_singleton))

    bad_out = torch.empty(4, M, device=device, dtype=torch.float32).t()
    with pytest.raises(ValueError, match="contiguous"):
        _softmax_fwd(torch.randn(M, 4, device=device, dtype=torch.float32), bad_out)


def test_softmax_4096_restores_smem_staging():
    """The 4096-wide 16-bit Hopper tile stages its input row through SMEM again."""
    from quack.softmax import Softmax

    assert Softmax.smem_bytes(16, 4096, 8, 9) == 16416
    assert Softmax.smem_bytes(16, 1024, 8, 9) == 32
