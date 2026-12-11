import math
import os

import cutlass
import pytest
import torch

from quack.cute_dsl_utils import get_device_capacity, torch2cute_dtype_map
from quack.transform.hadamard import (
    HadamardTransform,
    HadamardTransformPlan,
    _chunked_swizzle_params,
    _exchange_swizzle_params,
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


def _apply_swizzle(idx: int, B: int, M: int, S: int) -> int:
    mask = ((1 << B) - 1) << (M + S)
    return idx ^ ((idx & mask) >> S)


def test_hadamard_smem_swizzle_bank_conflicts():
    """Verify 0 intra-warp fp32 SMEM bank conflicts for all default exchange and chunked shapes.

    Covers all default `N > 128` staged plans (`threads_per_transform >= 32`), representative
    non-power-of-two `N` with/without tail direct store, and all valid chunk sizes up to `ept`.
    """
    bf16 = torch2cute_dtype_map[torch.bfloat16]
    fp32 = torch2cute_dtype_map[torch.float32]

    # 1. Full staged SMEM exchange (threads_per_transform >= 32).
    test_ns = [n for n in POWER_OF_2_DIMS if n > 128] + [137, 255, 511, 1000, 8191, 16383, 20001]
    seen_configs: set[tuple[int, int, int]] = set()
    for dtype in (bf16, fp32):
        for N in test_ns:
            for tds in (True, False):
                plan = HadamardTransformPlan(dtype, N, tail_direct_store_enabled=tds)
                assert not plan.use_shuffle
                tpt = plan.threads_per_transform
                ept = plan.ept
                assert tpt >= 32
                for stage, bit_shift in enumerate(plan.bit_shifts):
                    if stage == plan.stages - 1 and plan.use_tail_direct_store:
                        continue
                    cfg = (tpt, ept, bit_shift)
                    if cfg in seen_configs:
                        continue
                    seen_configs.add(cfg)

                    radix = 1 << bit_shift
                    # Derive expected vector width independently from kernel geometry, not from M.
                    vec = min(4, radix)
                    B, M, S = _exchange_swizzle_params(bit_shift, plan.log_threads_per_transform)
                    assert B >= 0 and M >= 0 and S >= B, f"invalid swizzle {(B, M, S)} for {cfg}"
                    assert (1 << M) == vec, f"unexpected M={M} for vec={vec} in {cfg}"
                    if B > 0:
                        # Swizzle source bits must not fall inside v_lo (breaks autovec_copy).
                        assert M + S >= bit_shift, f"source overlaps v_lo: {(B, M, S)} for {cfg}"

                    phase_lanes = 32 // vec
                    # Check warp 0 and the last warp to cover nonzero warp bits.
                    warps = {0, tpt // 32 - 1}
                    for warp in warps:
                        # Store (`STS.32`): 32 lanes hit 32 distinct banks for every value slot.
                        for v in range(ept):
                            banks = {
                                _apply_swizzle((warp * 32 + lane) + v * tpt, B, M, S) & 31
                                for lane in range(32)
                            }
                            assert len(banks) == 32, f"store conflict for {cfg} warp={warp} v={v}"

                        # Load (`LDS.64`/`LDS.128`): each (32 // vec)-lane phase hits 32 banks.
                        for v_hi in range(ept // radix):
                            for v_lo_base in range(0, radix, vec):
                                for phase in range(0, 32, phase_lanes):
                                    banks = {
                                        _apply_swizzle(
                                            (warp * 32 + lane) * radix
                                            + (v_lo_base + d)
                                            + v_hi * tpt * radix,
                                            B,
                                            M,
                                            S,
                                        )
                                        & 31
                                        for lane in range(phase, phase + phase_lanes)
                                        for d in range(vec)
                                    }
                                    assert len(banks) == 32, (
                                        f"load conflict for {cfg} warp={warp} "
                                        f"v_hi={v_hi} v_lo={v_lo_base} phase={phase}"
                                    )

    # Custom sub-warp ept schedules (tpt < 32) must still produce legal CuTe swizzle params.
    for log_tpt in range(1, 5):
        for bit_shift in range(1, 8):
            B, M, S = _exchange_swizzle_params(bit_shift, log_tpt)
            assert B >= 0 and M >= 0 and S >= B

    # 2. Bounded-SMEM chunked cross-warp exchange: all cross-warp N and valid chunk sizes up to ept.
    for N in (2048, 4096, 8192, 16384, 32768):
        plan_base = HadamardTransformPlan(bf16, N)
        tpt = plan_base.threads_per_transform
        num_warps = tpt // 32
        lanes_per_group = 32 // num_warps
        chunk_size = 1
        while chunk_size <= plan_base.ept:
            # Derive vec, strides, and phases independently from kernel geometry, not from M.
            vec = min(4, chunk_size)
            B, M, S = _chunked_swizzle_params(chunk_size, num_warps)
            assert B >= 0 and M >= 0 and S >= B
            assert (1 << M) == vec, f"unexpected M={M} for vec={vec} N={N} chunk={chunk_size}"
            num_vecs = chunk_size // vec
            phase_lanes = 32 // vec
            stride1 = vec
            stride2 = stride1 * num_warps
            stride3 = stride2 * lanes_per_group
            stride4 = stride3 * num_warps
            for warp in {0, num_warps - 1}:
                for v_idx in range(num_vecs):
                    for phase in range(0, 32, phase_lanes):
                        store_banks = set()
                        trans_banks = set()
                        for lane in range(phase, phase + phase_lanes):
                            lane_lo = lane & (num_warps - 1)
                            lane_hi = lane // num_warps
                            for d in range(vec):
                                s_idx = (
                                    d
                                    + lane_lo * stride1
                                    + lane_hi * stride2
                                    + warp * stride3
                                    + v_idx * stride4
                                )
                                t_idx = (
                                    d
                                    + warp * stride1
                                    + lane_hi * stride2
                                    + lane_lo * stride3
                                    + v_idx * stride4
                                )
                                store_banks.add(_apply_swizzle(s_idx, B, M, S) & 31)
                                trans_banks.add(_apply_swizzle(t_idx, B, M, S) & 31)
                        assert len(store_banks) == 32, (
                            f"chunked store conflict N={N} chunk={chunk_size} warp={warp}"
                        )
                        assert len(trans_banks) == 32, (
                            f"chunked trans conflict N={N} chunk={chunk_size} warp={warp}"
                        )
            chunk_size *= 2
