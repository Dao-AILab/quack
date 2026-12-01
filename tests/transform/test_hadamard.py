import math
import os

import cutlass
import pytest
import torch

from quack.cute_dsl_utils import get_device_capacity, torch2cute_dtype_map
from quack.transform.hadamard import (
    HadamardTransform,
    HadamardTransformPlan,
    _select_smem_schedule,
    hadamard_transform,
    hadamard_transform_fwd,
    hadamard_transform_ref,
)


torch._dynamo.config.cache_size_limit = 1024
torch._dynamo.config.accumulated_cache_size_limit = 1024

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

TOLERANCES = {
    torch.bfloat16: (1e-1, 2e-2),
    torch.float16: (3e-2, 2e-2),
    torch.float32: (1e-4, 1e-4),
}

POWER_OF_2_DIMS = [
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
]


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("N", POWER_OF_2_DIMS)
def test_hadamard_transform_correctness(N, dtype):
    torch.manual_seed(0)
    x = torch.randn(15, N, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(N)

    out = hadamard_transform(x, scale=scale)
    out_ref = hadamard_transform_ref(x_ref, scale=scale)

    dy = torch.randn_like(out)
    out.backward(dy)
    out_ref.backward(dy)

    assert out.shape == x.shape
    assert out.dtype == dtype
    atol, rtol = TOLERANCES[dtype]
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=rtol)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("N", [24, 137, 1000, 20000, 20001])
def test_hadamard_transform_non_power_of_two(N, dtype):
    torch.manual_seed(1)
    x = torch.randn(5, N, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(1 << (N - 1).bit_length())

    out = hadamard_transform(x, scale=scale)
    out_ref = hadamard_transform_ref(x_ref, scale=scale)

    dy = torch.randn_like(out)
    out.backward(dy)
    out_ref.backward(dy)

    atol, rtol = TOLERANCES[dtype]
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=rtol)


@requires_cuda
def test_hadamard_transform_compile():
    torch.manual_seed(3)
    dtype = torch.bfloat16
    x = torch.randn(3, 256, device="cuda", dtype=dtype)
    fn = torch.compile(hadamard_transform, fullgraph=True)

    out = fn(x, scale=0.5)
    out_ref = hadamard_transform_ref(x, scale=0.5)

    atol, rtol = TOLERANCES[dtype]
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)


@requires_cuda
def test_hadamard_transform_empty_batch():
    x = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    out = hadamard_transform_fwd(x)
    assert out.shape == x.shape and out.numel() == 0


def test_hadamard_smem_schedule():
    bf16 = torch2cute_dtype_map[torch.bfloat16]
    fp16 = torch2cute_dtype_map[torch.float16]
    fp32 = torch2cute_dtype_map[torch.float32]

    # SM90 / SM100 / SM103 (227 KB): full staged-SMEM + persistent 32K bf16/fp16 fits.
    assert _select_smem_schedule(bf16, 32768, 232448) == (True, None)
    assert _select_smem_schedule(fp16, 32768, 232448) == (True, None)
    assert _select_smem_schedule(fp32, 32768, 232448) == (False, None)

    # SM80 (163 KB): 128 KB full exchange fits, but 192 KB with persistent sX does not.
    assert _select_smem_schedule(bf16, 32768, 166912) == (False, None)
    assert _select_smem_schedule(fp16, 32768, 166912) == (False, None)
    assert _select_smem_schedule(fp32, 32768, 166912) == (False, None)

    # SM86 / SM89 / SM120 (99 KB): N_padded=32768 overflows 128 KB -> chunked exchange;
    # N <= 16384 stays on the standard staged-SMEM path.
    for dtype in (bf16, fp16, fp32):
        for N in (20000, 20001, 32768):
            persistent, chunk_size = _select_smem_schedule(dtype, N, 101376)
            assert not persistent
            assert chunk_size == 16
            plan = HadamardTransformPlan(
                dtype, N, persistent=persistent, exchange_chunk_size=chunk_size
            )
            assert plan.smem_bytes() <= 101376
            assert not plan.use_tail_direct_store
        assert _select_smem_schedule(dtype, 16384, 101376) == (False, None)

    # On the active device (when known), every supported shape must fit its SMEM budget.
    if os.environ.get("QUACK_ARCH") is not None or torch.cuda.is_available():
        major, minor = get_device_capacity()
        active_cap = cutlass.memory.get_smem_capacity_in_bytes(f"sm_{major}{minor}")
        for dtype in (bf16, fp16, fp32):
            for N in (*POWER_OF_2_DIMS[1:], 20000, 20001):
                persistent, chunk_size = _select_smem_schedule(dtype, N, active_cap)
                plan = HadamardTransformPlan(
                    dtype, N, persistent=persistent, exchange_chunk_size=chunk_size
                )
                assert plan.smem_bytes() <= active_cap


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "N,chunk_size",
    [
        (4096, 8),
        (8192, 2),
        (16384, 16),
        (20001, 1),
        (32768, 16),
    ],
)
def test_hadamard_chunked_exchange_correctness(N, chunk_size, dtype):
    """Exercise the bounded-SMEM chunked cross-warp path directly on all GPUs."""
    torch.manual_seed(7)
    x = torch.randn(5, N, device="cuda", dtype=dtype)
    out = torch.empty_like(x)
    scale = 1.0 / math.sqrt(1 << (N - 1).bit_length())
    # Match production's positional call spelling so @jit_cache shares one key.
    compiled = HadamardTransform.compile(torch2cute_dtype_map[dtype], N, False, chunk_size)
    compiled(x, out, scale, 0)
    out_ref = hadamard_transform_ref(x, scale=scale)
    atol, rtol = TOLERANCES[dtype]
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)
