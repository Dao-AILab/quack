# Copyright (c) 2026, Tri Dao.
"""Tests for hardware and software converters: stochastic rounding (all 5 dtypes), and
round-to-nearest e2m1 and e8m0.

Stochastic-rounding contract under test (Blackwell sm_100a / sm_103a PTX cvt.rs.satfinite semantics):
- bf16x2: 16 rbits/value (v0 <- r[15:0], v1 <- r[31:16]), exact for all f32.
- f16x2: 13 rbits/value (v0 <- r[12:0], v1 <- r[28:16]), exact for normals,
  13-bit add-and-truncate on subnormals.
- e4m3x4 / e5m2x4: 16 rbits/value shared across pairs with odd lanes
  bit-reversed (v0 <- r[15:0], v1 <- bitrev16(r[15:0]), v2 <- r[31:16],
  v3 <- bitrev16(r[31:16])).
- e2m1x4: 16 rbits/value shared across {b2,b0}/{b3,b1} byte pairs with odd
  lanes bit-reversed (v0 <- {b2,b0}, v1 <- bitrev16({b2,b0}), v2 <- {b3,b1},
  v3 <- bitrev16({b3,b1})).

All software emulations match hardware BITWISE on both sm_100a and sm_103a, so
every bitwise test and the end-to-end Philox fragment test run against the same
reference model on both hw and sw targets (no hw skips). Independently of the
reference model, exhaustive 65536-pair sweeps verify round-up count ==
floor(65536 * frac) on every slot for both sw and hw.
"""

import numpy as np
import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Arch, Float32, Int32, Uint32
from cutlass.cute.runtime import from_dlpack

from quack.blockscaled.convert import (
    arch_has_e2m1_cvt,
    cvt_e8m0_f32_sw,
    cvt_f32_e8m0_rp_sw,
    cvt_f32x4_e2m1x4_rn_sw,
    cvt_f32x8_e2m1x8_rn_sw,
)
from quack.cute_dsl_utils import get_compile_target_capacity
from quack.rounding import (
    BF16_MAX_NORM,
    PHILOX_KEY_A,
    PHILOX_KEY_B,
    PHILOX_N_ROUNDS_DEFAULT,
    PHILOX_ROUND_A,
    PHILOX_ROUND_B,
    _bits_f32,
    _f32_bits,
    _has_e2m1_cvt,
    _use_hw_cvt,
    convert_f32_frag,
    convert_f32_frag_sr,
    cvt_f32x2_bf16x2_rs,
    cvt_f32x2_bf16x2_rs_sw,
    cvt_f32x2_e4m3x2_rs_sw,
    cvt_f32x2_e5m2x2_rs_sw,
    cvt_f32x2_f16x2_rs,
    cvt_f32x2_f16x2_rs_sw,
    cvt_f32x4_e2m1x4_rs,
    cvt_f32x4_e2m1x4_rs_direct,
    cvt_f32x4_e2m1x4_rs_sw,
    cvt_f32x4_f8x4_rs,
    cvt_f32x4_f8x4_rs_sw,
)

if not torch.cuda.is_available():
    pytest.skip(reason="needs CUDA", allow_module_level=True)

TARGET_CAP = tuple(get_compile_target_capacity())
TARGET_ARCH = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
# Independently derived from the target arch enum (not from production predicates)
# so a broken _use_hw_cvt() / _has_e2m1_cvt() cannot silently skip HW tests.
HAS_HW_CVT = TARGET_ARCH in (Arch.sm_100a, Arch.sm_103a)
HAS_DIRECT_E2M1_CVT = TARGET_ARCH >= Arch.sm_100 and TARGET_ARCH.suffix in ("a", "f")
HAS_F8_CVT = TARGET_CAP >= (8, 9)


def test_arch_dispatch_predicates():
    assert _use_hw_cvt() == HAS_HW_CVT
    assert _has_e2m1_cvt() == HAS_DIRECT_E2M1_CVT
    assert arch_has_e2m1_cvt() == HAS_DIRECT_E2M1_CVT


# ---------------------------------------------------------------------------
# Exact host reference models
# ---------------------------------------------------------------------------


def bitrev16(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32) & 0xFFFF
    x = ((x & 0x5555) << 1) | ((x >> 1) & 0x5555)
    x = ((x & 0x3333) << 2) | ((x >> 2) & 0x3333)
    x = ((x & 0x0F0F) << 4) | ((x >> 4) & 0x0F0F)
    x = ((x & 0x00FF) << 8) | ((x >> 8) & 0x00FF)
    return x


def _build_grid(ebits: int, mbits: int, max_code: int) -> np.ndarray:
    """Sorted non-negative finite representable grid values for an IEEE-like float."""
    bias = (1 << (ebits - 1)) - 1
    codes = np.arange(max_code + 1, dtype=np.int64)
    e = codes >> mbits
    m = codes & ((1 << mbits) - 1)
    scale = float(1 << mbits)
    return np.where(
        e == 0,
        (m / scale) * (2.0 ** (1 - bias)),
        (1.0 + m / scale) * np.exp2(e - bias),
    ).astype(np.float64)


F16_GRID = _build_grid(5, 10, 0x7BFF)
E4M3_GRID = _build_grid(4, 3, 0x7E)
E5M2_GRID = _build_grid(5, 2, 0x7B)
E2M1_GRID = _build_grid(2, 1, 0x7)
E2M1_VALUES = np.concatenate([E2M1_GRID, -E2M1_GRID])


def _ref_grid_rs(
    x: np.ndarray,
    r_k: np.ndarray,
    grid: np.ndarray,
    k: int,
    sign_shift: int,
    nan_code: int,
    max_code: int,
) -> np.ndarray:
    """Exact K-rbit add-and-truncate SR reference on a representable float grid."""
    assert x.dtype == np.float32
    xb = x.view(np.uint32)
    sign = (xb >> 31).astype(np.uint32)
    with np.errstate(invalid="ignore"):
        a = np.abs(x.astype(np.float64))
    cell = np.clip(np.searchsorted(grid, a, side="right") - 1, 0, max_code)
    g = grid[cell]
    ulp = grid[np.minimum(cell + 1, max_code)] - g
    interior = cell < max_code
    frac = np.where(interior, (a - g) / np.where(interior, ulp, 1.0), 0.0)
    dtop = np.floor(frac * float(1 << k)).astype(np.int64)
    carry = (dtop + r_k.astype(np.int64)) >= (1 << k)
    code = (cell + np.where(interior, carry, 0)).astype(np.uint32)
    code = np.where(a > grid[max_code], max_code, code)
    res = (sign << sign_shift) | code
    return np.where(np.isnan(x), nan_code, res).astype(np.uint32)


def ref_bf16_rs(x: np.ndarray, r16: np.ndarray) -> np.ndarray:
    """Exact bf16 16-rbit SR reference (uint16 codes)."""
    assert x.dtype == np.float32
    xb = x.view(np.uint32)
    sign = (xb >> 31).astype(np.uint32)
    mag = xb & np.uint32(0x7FFFFFFF)
    in_range = mag <= np.uint32(0x7F7F0000)
    added = np.where(in_range, (xb.astype(np.uint64) + r16.astype(np.uint64)).astype(np.uint32), xb)
    code = np.where(in_range, added >> 16, (sign << 15) | np.uint32(0x7F7F))
    return np.where(np.isnan(x), np.uint32(0x7FFF), code).astype(np.uint16)


def ref_f16_rs(x: np.ndarray, r13: np.ndarray) -> np.ndarray:
    return _ref_grid_rs(x, r13 & 0x1FFF, F16_GRID, 13, 15, 0x7FFF, 0x7BFF).astype(np.uint16)


def ref_e4m3_rs(x: np.ndarray, r16: np.ndarray) -> np.ndarray:
    return _ref_grid_rs(x, r16, E4M3_GRID, 16, 7, 0x7F, 0x7E).astype(np.uint8)


def ref_e5m2_rs(x: np.ndarray, r16: np.ndarray) -> np.ndarray:
    return _ref_grid_rs(x, r16, E5M2_GRID, 16, 7, 0x7F, 0x7B).astype(np.uint8)


def ref_e2m1_rs(x: np.ndarray, r16: np.ndarray) -> np.ndarray:
    return _ref_grid_rs(x, r16, E2M1_GRID, 16, 3, 0x7, 0x7).astype(np.uint8)


def f8_quad_r16(r_np: np.ndarray) -> list[np.ndarray]:
    """Hardware/software 16-rbit mapping for f8x4: {b1,b0} and {b3,b2}, odd lanes bitrev16."""
    lo = r_np & 0xFFFF
    hi = (r_np >> 16) & 0xFFFF
    return [lo, bitrev16(lo), hi, bitrev16(hi)]


def e2m1_quad_r16(r_np: np.ndarray) -> list[np.ndarray]:
    """Hardware/software 16-rbit mapping for e2m1x4: {b2,b0} and {b3,b1}, odd lanes bitrev16."""
    b0 = r_np & 0xFF
    b1 = (r_np >> 8) & 0xFF
    b2 = (r_np >> 16) & 0xFF
    b3 = (r_np >> 24) & 0xFF
    p01 = (b2 << 8) | b0
    p23 = (b3 << 8) | b1
    return [p01, bitrev16(p01), p23, bitrev16(p23)]


def decode_e2m1(nib: np.ndarray) -> np.ndarray:
    return E2M1_VALUES[nib.astype(np.int64)]


def decode_f8(code: np.ndarray, f8_kind: str) -> np.ndarray:
    grid = E4M3_GRID if f8_kind == "e4m3" else E5M2_GRID
    sign = np.where((code >> 7) != 0, -1.0, 1.0)
    return sign * grid[(code & 0x7F).astype(np.int64)]


# ---------------------------------------------------------------------------
# Generic x2 / x4 kernel runners
# ---------------------------------------------------------------------------


def _make_cvt_launch(cvt_fn, group: int):
    @cute.kernel
    def _cvt_kernel(mX: cute.Tensor, mR: cute.Tensor, mOut: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * 256 + tidx
        if i < cute.size(mR.shape):
            vals = [mX[group * i + j] for j in range(group)]
            packed = cvt_fn(*vals, Uint32(mR[i]))
            mOut[i] = Uint32(packed).to(Int32)

    @cute.jit
    def _cvt_launch(mX: cute.Tensor, mR: cute.Tensor, mOut: cute.Tensor):
        _cvt_kernel(mX, mR, mOut).launch(
            grid=(cute.ceil_div(cute.size(mR.shape), 256), 1, 1), block=(256, 1, 1)
        )

    return _cvt_launch


_fn_cache = {}


def _run_cvt(key: str, group: int, cvt_fn, x: torch.Tensor, rand: torch.Tensor) -> np.ndarray:
    n = rand.numel()
    out = torch.empty(n, dtype=torch.int32, device="cuda")
    if (key, n) not in _fn_cache:
        _fn_cache[(key, n)] = cute.compile(
            _make_cvt_launch(cvt_fn, group),
            from_dlpack(x),
            from_dlpack(rand),
            from_dlpack(out),
        )
    _fn_cache[(key, n)](from_dlpack(x), from_dlpack(rand), from_dlpack(out))
    torch.cuda.synchronize()
    return out.cpu().numpy().view(np.uint32)


_E2M1_CVTS = {
    "sw": cvt_f32x4_e2m1x4_rs_sw,
    "direct": cvt_f32x4_e2m1x4_rs_direct,
    "hw": cvt_f32x4_e2m1x4_rs,
}
E2M1_VARIANTS = (
    ["sw"] + (["direct"] if HAS_DIRECT_E2M1_CVT else []) + (["hw"] if HAS_HW_CVT else [])
)


def _f8_pair_as_quad(f8_kind: str):
    pair_fn = cvt_f32x2_e4m3x2_rs_sw if f8_kind == "e4m3" else cvt_f32x2_e5m2x2_rs_sw

    def fn(v0, v1, v2, v3, rand, *, loc=None, ip=None):
        lo = pair_fn(v0, v1, rand, loc=loc, ip=ip)
        hi = pair_fn(v2, v3, Uint32(rand) >> 16, loc=loc, ip=ip)
        return Int32(Uint32(lo) | (Uint32(hi) << 16))

    return fn


_F8_CVTS = {
    ("e4m3", "sw"): lambda a, b, c, d, r, **kw: cvt_f32x4_f8x4_rs_sw(a, b, c, d, r, "e4m3", **kw),
    ("e4m3", "sw_pair"): _f8_pair_as_quad("e4m3"),
    ("e4m3", "hw"): lambda a, b, c, d, r, **kw: cvt_f32x4_f8x4_rs(a, b, c, d, r, "e4m3", **kw),
    ("e5m2", "sw"): lambda a, b, c, d, r, **kw: cvt_f32x4_f8x4_rs_sw(a, b, c, d, r, "e5m2", **kw),
    ("e5m2", "sw_pair"): _f8_pair_as_quad("e5m2"),
    ("e5m2", "hw"): lambda a, b, c, d, r, **kw: cvt_f32x4_f8x4_rs(a, b, c, d, r, "e5m2", **kw),
}
F8_VARIANTS = (["sw", "sw_pair"] if HAS_F8_CVT else []) + (["hw"] if HAS_HW_CVT else [])

_F16_BF16_CVTS = {
    ("bf16", "sw"): cvt_f32x2_bf16x2_rs_sw,
    ("bf16", "hw"): cvt_f32x2_bf16x2_rs,
    ("f16", "sw"): cvt_f32x2_f16x2_rs_sw,
    ("f16", "hw"): cvt_f32x2_f16x2_rs,
}
PAIR_VARIANTS = ["sw"] + (["hw"] if HAS_HW_CVT else [])


def run_e2m1_quads(x: torch.Tensor, rand: torch.Tensor, variant: str = "sw") -> np.ndarray:
    return _run_cvt(f"e2m1_{variant}", 4, _E2M1_CVTS[variant], x, rand).astype(np.uint16)


def run_f8_quads(x: torch.Tensor, rand: torch.Tensor, f8_kind: str, variant: str) -> np.ndarray:
    return _run_cvt(f"{f8_kind}_{variant}", 4, _F8_CVTS[(f8_kind, variant)], x, rand)


def run_pairs(x: torch.Tensor, rand: torch.Tensor, kind: str, variant: str) -> np.ndarray:
    return _run_cvt(f"{kind}_{variant}", 2, _F16_BF16_CVTS[(kind, variant)], x, rand)


# ---------------------------------------------------------------------------
# Bitwise checking helpers
# ---------------------------------------------------------------------------


def check_e2m1_bitwise(x: torch.Tensor, rand: torch.Tensor, variant: str):
    packed = run_e2m1_quads(x, rand, variant)
    x_np = x.cpu().numpy().reshape(-1, 4)
    r_np = rand.cpu().numpy().view(np.uint32)
    r16s = e2m1_quad_r16(r_np)
    packed_ref = np.zeros(r_np.size, dtype=np.uint16)
    for j in range(4):
        nibs = ref_e2m1_rs(np.ascontiguousarray(x_np[:, j]), r16s[j]).astype(np.uint16)
        packed_ref |= nibs << (4 * j)
    mismatch = packed != packed_ref
    if mismatch.any():
        idx = np.flatnonzero(mismatch)[:10]
        detail = "\n".join(
            f"  quad {i}: x={x_np[i]} bits={[hex(b) for b in x_np[i].view(np.uint32)]} "
            f"rand={r_np[i]:#010x} got={packed[i]:#06x} want={packed_ref[i]:#06x}"
            for i in idx
        )
        pytest.fail(f"{variant}: {mismatch.sum()}/{packed.size} quads mismatch:\n{detail}")


def check_f8_bitwise(x: torch.Tensor, rand: torch.Tensor, f8_kind: str, variant: str):
    packed = run_f8_quads(x, rand, f8_kind, variant)
    x_np = x.cpu().numpy().reshape(-1, 4)
    r_np = rand.cpu().numpy().view(np.uint32)
    r16s = f8_quad_r16(r_np)
    ref_fn = ref_e4m3_rs if f8_kind == "e4m3" else ref_e5m2_rs
    packed_ref = np.zeros(r_np.size, dtype=np.uint32)
    for j in range(4):
        b = ref_fn(np.ascontiguousarray(x_np[:, j]), r16s[j]).astype(np.uint32)
        packed_ref |= b << (8 * j)
    mismatch = packed != packed_ref
    if mismatch.any():
        idx = np.flatnonzero(mismatch)[:10]
        detail = "\n".join(
            f"  quad {i}: x={x_np[i]} bits={[hex(b) for b in x_np[i].view(np.uint32)]} "
            f"rand={r_np[i]:#010x} got={packed[i]:#010x} want={packed_ref[i]:#010x}"
            for i in idx
        )
        pytest.fail(
            f"{f8_kind}/{variant}: {mismatch.sum()}/{packed.size} quads mismatch:\n{detail}"
        )


def _special_values(grid: np.ndarray) -> np.ndarray:
    vals = [
        0.0,
        6.5,
        7.0,
        8.0,
        100.0,
        448.0,
        480.0,
        57344.0,
        65504.0,
        65536.0,
        3.4028235e38,
        np.inf,
    ]
    for g in grid[1:]:
        g32 = np.float32(g)
        vals += [
            g32,
            np.nextafter(g32, np.float32(-np.inf)),
            np.nextafter(g32, np.float32(np.inf)),
        ]
    for e in range(-149, 128, 3):
        p = np.float32(2.0**e)
        vals += [p, np.nextafter(p, np.float32(-np.inf)), np.nextafter(p, np.float32(np.inf))]
    bits = [
        0x00000001,  # min subnormal
        0x007FFFFF,  # max subnormal
        0x00800000,  # min normal
        0x33800000,  # 2^-24
        0x38000000,  # 2^-15
        0x3F7FFFFF,  # just under 1.0
        0x7F7F0000,  # BF16_MAX_NORM
        0x7F7F0001,  # just above BF16_MAX_NORM
        0x7F800001,  # signaling NaN, min payload
        0x7FC00000,  # canonical quiet NaN
        0x7FFFFFFF,  # max-payload NaN
    ]
    x = np.array(vals, dtype=np.float32)
    bits_np = np.array(bits, dtype=np.uint32)
    return np.concatenate(
        [x, -x, bits_np.view(np.float32), (bits_np | 0x80000000).view(np.float32)]
    )


# ---------------------------------------------------------------------------
# E2M1 (FP4) bitwise & 16-rbit exhaustive tests (sw, direct, AND hw)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", E2M1_VARIANTS)
@pytest.mark.parametrize("seed", [0, 1])
def test_e2m1_rs_random_bits(seed, variant):
    """4M pure-bit-random f32 (NaN payloads, Infs, denormals, full exponent
    range) x random rand words, bitwise vs the 16-rbit reference model."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_vals = 1 << 22
    x = torch.randint(
        -(2**31), 2**31 - 1, (n_vals,), generator=gen, dtype=torch.int32, device="cuda"
    ).view(torch.float32)
    rand = torch.randint(
        -(2**31), 2**31 - 1, (n_vals // 4,), generator=gen, dtype=torch.int32, device="cuda"
    )
    check_e2m1_bitwise(x, rand, variant)


@pytest.mark.parametrize("variant", E2M1_VARIANTS)
def test_e2m1_rs_in_range(variant):
    """4M values concentrated across every e2m1 cell and subnormal knee."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    n_vals = 1 << 22
    u = torch.rand(n_vals // 2, generator=gen, device="cuda") * 16 - 8
    exps = torch.randint(-20, 5, (n_vals // 2,), generator=gen, device="cuda", dtype=torch.int32)
    m = torch.rand(n_vals // 2, generator=gen, device="cuda") * 2 - 1
    x = torch.cat([u, m * torch.pow(2.0, exps.float())]).float()
    rand = torch.randint(
        -(2**31), 2**31 - 1, (n_vals // 4,), generator=gen, dtype=torch.int32, device="cuda"
    )
    check_e2m1_bitwise(x, rand, variant)


@pytest.mark.parametrize("variant", E2M1_VARIANTS)
def test_e2m1_rs_specials(variant):
    """Specials (NaNs, +-Inf, +-0, subnormals, grid neighbors, clamp) across all 4 slots."""
    sp = _special_values(E2M1_GRID)
    n = ((sp.size + 3) // 4) * 4
    x_np = np.concatenate([np.roll(np.resize(sp, n), shift) for shift in range(4)])
    rng = np.random.default_rng(0)
    for rand_np in [
        np.zeros(x_np.size // 4, dtype=np.uint32),
        np.full(x_np.size // 4, 0xFFFFFFFF, dtype=np.uint32),
        np.full(x_np.size // 4, 0x55555555, dtype=np.uint32),
        rng.integers(0, 1 << 32, x_np.size // 4, dtype=np.uint32),
    ]:
        check_e2m1_bitwise(
            torch.from_numpy(x_np).cuda(),
            torch.from_numpy(rand_np.view(np.int32)).cuda(),
            variant,
        )


@pytest.mark.parametrize("variant", E2M1_VARIANTS)
def test_e2m1_rs_16_rbits_exhaustive(variant):
    """16-rbit probe on sw, direct, and hw (sm_100a & sm_103a): sweep all 65536
    values of each slot's shared byte pair ({2,0} for v0/v1, {3,1} for v2/v3).
    Checks both round-up count == floor(65536 * frac) and exact per-rand carry
    pattern (catches missing bit-reversal or byte permutation), plus the exact
    16-rbit underflow cutoff at 2^-17."""
    rng = np.random.default_rng(0)
    hi, lo = np.meshgrid(np.arange(256, dtype=np.uint32), np.arange(256, dtype=np.uint32))
    for slot, (bh, bl) in {0: (2, 0), 1: (0, 2), 2: (3, 1), 3: (1, 3)}.items():
        r_np = (hi.reshape(-1) << (8 * bh)) | (lo.reshape(-1) << (8 * bl))
        r_t = torch.from_numpy(r_np.view(np.int32)).cuda()
        r16_slot = e2m1_quad_r16(r_np)[slot]
        for c in range(7):
            for sign in (1.0, -1.0):
                x = np.float32(sign * rng.uniform(E2M1_GRID[c], E2M1_GRID[c + 1]))
                x_np = np.zeros((65536, 4), dtype=np.float32)
                x_np[:, slot] = x
                packed = run_e2m1_quads(torch.from_numpy(x_np.reshape(-1)).cuda(), r_t, variant)
                nibs = ((packed >> (4 * slot)) & 0xF).astype(np.uint8)
                vals = np.abs(decode_e2m1(nibs))
                up_count = int((vals > abs(float(x))).sum())
                frac = (abs(np.float64(x)) - E2M1_GRID[c]) / (E2M1_GRID[c + 1] - E2M1_GRID[c])
                want = int(np.floor(frac * 65536.0))
                assert up_count == want, (variant, slot, c, float(x), up_count, want)
                ref_nibs = ref_e2m1_rs(np.full(65536, x, dtype=np.float32), r16_slot)
                np.testing.assert_array_equal(nibs, ref_nibs)
    # Deterministic 16-rbit underflow cutoff: min subnormal 0.5 * 2^-16 = 2^-17
    cut = np.float32(2.0**-17)
    x_cut = np.array([np.nextafter(cut, np.float32(0.0)), cut, 0.0, 0.0], dtype=np.float32)
    r_all1 = np.array([0xFFFFFFFF], dtype=np.uint32)
    packed = run_e2m1_quads(
        torch.from_numpy(x_cut).cuda(), torch.from_numpy(r_all1.view(np.int32)).cuda(), variant
    )
    assert (packed[0] & 0xF) == 0 and ((packed[0] >> 4) & 0xF) == 1


# ---------------------------------------------------------------------------
# FP8 (E4M3 / E5M2) bitwise & 16-rbit exhaustive tests (sw, sw_pair, AND hw)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not F8_VARIANTS, reason="f8 sw/hw cvt requires sm_89+")
@pytest.mark.parametrize("f8_kind", ["e4m3", "e5m2"])
@pytest.mark.parametrize("variant", F8_VARIANTS)
def test_f8_rs_bitwise(f8_kind, variant):
    """2M bit-random + in-range/subnormal f32 values, bitwise vs 16-rbit reference."""
    gen = torch.Generator(device="cuda").manual_seed(11)
    n_vals = 1 << 21
    x_bit = torch.randint(
        -(2**31), 2**31 - 1, (n_vals // 2,), generator=gen, dtype=torch.int32, device="cuda"
    ).view(torch.float32)
    exps = torch.randint(-26, 17, (n_vals // 2,), generator=gen, device="cuda", dtype=torch.int32)
    mant = torch.rand(n_vals // 2, generator=gen, device="cuda") * 2 - 1
    x = torch.cat([x_bit, (mant * torch.pow(2.0, exps.float())).float()]).contiguous()
    rand = torch.randint(
        -(2**31), 2**31 - 1, (n_vals // 4,), generator=gen, dtype=torch.int32, device="cuda"
    )
    check_f8_bitwise(x, rand, f8_kind, variant)


@pytest.mark.skipif(not F8_VARIANTS, reason="f8 sw/hw cvt requires sm_89+")
@pytest.mark.parametrize("f8_kind", ["e4m3", "e5m2"])
@pytest.mark.parametrize("variant", F8_VARIANTS)
def test_f8_rs_specials(f8_kind, variant):
    grid = E4M3_GRID if f8_kind == "e4m3" else E5M2_GRID
    sp = _special_values(grid)
    n = ((sp.size + 3) // 4) * 4
    x_np = np.concatenate([np.roll(np.resize(sp, n), shift) for shift in range(4)])
    rng = np.random.default_rng(1)
    for rand_np in [
        np.zeros(x_np.size // 4, dtype=np.uint32),
        np.full(x_np.size // 4, 0xFFFFFFFF, dtype=np.uint32),
        np.full(x_np.size // 4, 0x55555555, dtype=np.uint32),
        rng.integers(0, 1 << 32, x_np.size // 4, dtype=np.uint32),
    ]:
        check_f8_bitwise(
            torch.from_numpy(x_np).cuda(),
            torch.from_numpy(rand_np.view(np.int32)).cuda(),
            f8_kind,
            variant,
        )


@pytest.mark.skipif(not F8_VARIANTS, reason="f8 sw/hw cvt requires sm_89+")
@pytest.mark.parametrize("f8_kind", ["e4m3", "e5m2"])
@pytest.mark.parametrize("variant", [v for v in F8_VARIANTS if v != "sw_pair"])
def test_f8_rs_16_rbits_exhaustive(f8_kind, variant):
    """16-rbit probe for e4m3/e5m2 (sw & hw): sweep all 65536 values of each
    pair's 16-bit half ({1,0} for v0/v1, {3,2} for v2/v3) on subnormal, knee,
    normal, and top cells — checking both count == floor(65536 * frac) and
    exact per-rand carry bitmap, plus the exact 16-rbit underflow cutoff."""
    if f8_kind == "e4m3":
        grid, ref_fn = E4M3_GRID, ref_e4m3_rs
        cells = [0, 1, 7, 8, 56, 57, len(grid) - 2]  # knee at cell 8 (2^-6)
        cutoff = np.float32(2.0**-25)  # min subnormal 2^-9 * 2^-16
    else:
        grid, ref_fn = E5M2_GRID, ref_e5m2_rs
        cells = [0, 1, 3, 4, 60, 61, len(grid) - 2]  # knee at cell 4 (2^-14)
        cutoff = np.float32(2.0**-32)  # min subnormal 2^-16 * 2^-16
    rng = np.random.default_rng(2)
    hi, lo = np.meshgrid(np.arange(256, dtype=np.uint32), np.arange(256, dtype=np.uint32))
    for slot, (bh, bl) in {0: (1, 0), 1: (0, 1), 2: (3, 2), 3: (2, 3)}.items():
        r_np = (hi.reshape(-1) << (8 * bh)) | (lo.reshape(-1) << (8 * bl))
        r_t = torch.from_numpy(r_np.view(np.int32)).cuda()
        r16_slot = f8_quad_r16(r_np)[slot]
        for c in cells:
            x = np.float32(rng.uniform(grid[c], grid[c + 1]))
            x_np = np.zeros((65536, 4), dtype=np.float32)
            x_np[:, slot] = x
            packed = run_f8_quads(torch.from_numpy(x_np.reshape(-1)).cuda(), r_t, f8_kind, variant)
            codes = ((packed >> (8 * slot)) & 0xFF).astype(np.uint8)
            vals = np.abs(decode_f8(codes, f8_kind))
            up_count = int((vals > float(x)).sum())
            frac = (np.float64(x) - grid[c]) / (grid[c + 1] - grid[c])
            want = int(np.floor(frac * 65536.0))
            assert up_count == want, (f8_kind, variant, slot, c, float(x), up_count, want)
            ref_codes = ref_fn(np.full(65536, x, dtype=np.float32), r16_slot)
            np.testing.assert_array_equal(codes, ref_codes)
    # Deterministic 16-rbit underflow cutoff: nextafter(cutoff, 0) -> 0, cutoff -> 1
    x_cut = np.array([np.nextafter(cutoff, np.float32(0.0)), cutoff, 0.0, 0.0], dtype=np.float32)
    r_all1 = np.array([0xFFFFFFFF], dtype=np.uint32)
    packed = run_f8_quads(
        torch.from_numpy(x_cut).cuda(),
        torch.from_numpy(r_all1.view(np.int32)).cuda(),
        f8_kind,
        variant,
    )
    assert (packed[0] & 0xFF) == 0 and ((packed[0] >> 8) & 0xFF) == 1


# ---------------------------------------------------------------------------
# BF16 / FP16 bitwise tests (sw AND hw)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["bf16", "f16"])
@pytest.mark.parametrize("variant", PAIR_VARIANTS)
def test_f16_bf16_rs_bitwise(kind, variant):
    """Bit-random + in-range + subnormal + special f32 values vs exact reference."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    n_vals = 1 << 20
    x_bit = torch.randint(
        -(2**31), 2**31 - 1, (n_vals // 2,), generator=gen, dtype=torch.int32, device="cuda"
    ).view(torch.float32)
    exps = torch.randint(-28, 18, (n_vals // 2,), generator=gen, device="cuda", dtype=torch.int32)
    mant = torch.rand(n_vals // 2, generator=gen, device="cuda") * 2 - 1
    sp_anchors = np.array(
        [
            0.0,
            2.0**-133,
            2.0**-126,
            2.0**-37,
            2.0**-24,
            2.0**-15,
            2.0**-14,
            65504.0,
            BF16_MAX_NORM,
        ],
        dtype=np.float64,
    )
    sp = _special_values(sp_anchors)
    sp = sp[: (sp.size // 2) * 2]
    x = torch.cat(
        [x_bit, (mant * torch.pow(2.0, exps.float())).float(), torch.from_numpy(sp).cuda()]
    ).contiguous()
    rand = torch.randint(
        -(2**31), 2**31 - 1, (x.numel() // 2,), generator=gen, dtype=torch.int32, device="cuda"
    )
    packed = run_pairs(x, rand, kind, variant)
    x_np = x.cpu().numpy().reshape(-1, 2)
    r_np = rand.cpu().numpy().view(np.uint32)
    ref_fn = ref_bf16_rs if kind == "bf16" else ref_f16_rs
    c0 = ref_fn(np.ascontiguousarray(x_np[:, 0]), r_np & 0xFFFF).astype(np.uint32)
    c1 = ref_fn(np.ascontiguousarray(x_np[:, 1]), (r_np >> 16) & 0xFFFF).astype(np.uint32)
    packed_ref = c0 | (c1 << 16)
    mismatch = packed != packed_ref
    assert not mismatch.any(), f"{kind}/{variant}: {mismatch.sum()}/{packed.size} pairs mismatch"


# ---------------------------------------------------------------------------
# Fragment-level: convert_f32_frag_sr through Philox (runs on BOTH hw and sw)
# ---------------------------------------------------------------------------

N_PER_THREAD = 32
N_THREADS = 128


def _make_frag_launch(dst_dtype):
    elems_per_i32 = 32 // dst_dtype.width

    @cute.kernel
    def _frag_kernel(mX: cute.Tensor, mOut: cute.Tensor, seed: Int32, offset_base: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        frag = cute.make_rmem_tensor(cute.make_layout(N_PER_THREAD), Float32)
        for j in cutlass.range_constexpr(N_PER_THREAD):
            frag[j] = mX[tidx * N_PER_THREAD + j]
        out = convert_f32_frag_sr(frag, dst_dtype, seed, offset_base + tidx)
        out_i32 = cute.recast_tensor(out, Int32)
        for j in cutlass.range_constexpr(N_PER_THREAD // elems_per_i32):
            mOut[tidx * (N_PER_THREAD // elems_per_i32) + j] = out_i32[j]

    @cute.jit
    def _frag_launch(mX: cute.Tensor, mOut: cute.Tensor, seed: Int32, offset_base: Int32):
        _frag_kernel(mX, mOut, seed, offset_base).launch(grid=(1, 1, 1), block=(N_THREADS, 1, 1))

    return _frag_launch


def philox4_py(counter: int, key: int, n_rounds: int = PHILOX_N_ROUNDS_DEFAULT):
    M = 0xFFFFFFFF
    c0, c1, c2, c3 = counter & M, 0, 0, 0
    k0, k1 = key & M, 0
    for _ in range(n_rounds):
        prod_b = PHILOX_ROUND_B * c2
        prod_a = PHILOX_ROUND_A * c0
        c0 = ((prod_b >> 32) ^ c1 ^ k0) & M
        c2 = ((prod_a >> 32) ^ c3 ^ k1) & M
        c1 = prod_b & M
        c3 = prod_a & M
        k0 = (k0 + PHILOX_KEY_A) & M
        k1 = (k1 + PHILOX_KEY_B) & M
    return c0, c1, c2, c3


FRAG_DTYPES = [cutlass.BFloat16, cutlass.Float16, cutlass.Float4E2M1FN] + (
    [cutlass.Float8E4M3FN, cutlass.Float8E5M2] if HAS_F8_CVT else []
)


FRAG_PATHS = ["hw", "sw"] if HAS_HW_CVT else ["sw"]


# Thread IDs, the first offset that aliased batch 1, and the last valid block.
@pytest.mark.parametrize("offset_base", [0, 1 << 16, (1 << 28) - N_THREADS])
@pytest.mark.parametrize("path", FRAG_PATHS)
@pytest.mark.parametrize("dst_dtype", FRAG_DTYPES)
@pytest.mark.parametrize("seed", [0, 12345])
@pytest.mark.filterwarnings("error:(?s).*TYPE_INT_LITERAL_OUT_OF_RANGE")
def test_frag_sr_philox_wiring(path, dst_dtype, seed, offset_base, monkeypatch):
    """convert_f32_frag_sr end-to-end on BOTH hw and sw dispatch paths:
    verifies actual converter dispatch (via trace-time spy + poisoned opposite
    path), Philox counter layout, bit-exact hw/sw parity, and packed vector
    bitcast against the exact host model."""
    import quack.rounding as rounding_mod

    if path == "sw":
        monkeypatch.setattr(rounding_mod, "_use_hw_cvt", lambda: False)

    hw_attr, sw_attr = {
        cutlass.BFloat16: ("cvt_f32x2_bf16x2_rs", "cvt_f32x2_bf16x2_rs_sw"),
        cutlass.Float16: ("cvt_f32x2_f16x2_rs", "cvt_f32x2_f16x2_rs_sw"),
        cutlass.Float8E4M3FN: ("cvt_f32x4_f8x4_rs", "cvt_f32x4_f8x4_rs_sw"),
        cutlass.Float8E5M2: ("cvt_f32x4_f8x4_rs", "cvt_f32x4_f8x4_rs_sw"),
        cutlass.Float4E2M1FN: (
            "cvt_f32x4_e2m1x4_rs",
            "cvt_f32x4_e2m1x4_rs_direct" if HAS_DIRECT_E2M1_CVT else "cvt_f32x4_e2m1x4_rs_sw",
        ),
    }[dst_dtype]
    want_attr, forbid_attr = (hw_attr, sw_attr) if path == "hw" else (sw_attr, hw_attr)

    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_vals = N_THREADS * N_PER_THREAD
    x = (torch.rand(n_vals, generator=gen, device="cuda") * 16 - 8).float()
    elems_per_i32 = 32 // dst_dtype.width
    out = torch.empty(n_vals // elems_per_i32, dtype=torch.int32, device="cuda")
    args = (from_dlpack(x), from_dlpack(out), Int32(seed), Int32(offset_base))
    key = f"frag_{path}_{dst_dtype.__name__}"
    if key not in _fn_cache:
        orig_want = getattr(rounding_mod, want_attr)
        calls = [0]

        def spy(*args, **kwargs):
            calls[0] += 1
            return orig_want(*args, **kwargs)

        def forbid(*args, **kwargs):
            raise AssertionError(f"path={path!r} unexpectedly dispatched to {forbid_attr}")

        monkeypatch.setattr(rounding_mod, want_attr, spy)
        monkeypatch.setattr(rounding_mod, forbid_attr, forbid)
        _fn_cache[key] = cute.compile(_make_frag_launch(dst_dtype), *args)
        assert calls[0] > 0, f"path={path!r} did not dispatch to {want_attr}"
    _fn_cache[key](*args)
    torch.cuda.synchronize()
    got = out.cpu().numpy().view(np.uint32)

    # Model the counter independently of the kernel constants, once per Philox batch.
    batch_size = 8 if dst_dtype.width == 16 else 16
    words = np.array(
        [
            philox4_py((batch << 28) | (offset_base + t), seed)
            for t in range(N_THREADS)
            for batch in range(N_PER_THREAD // batch_size)
        ],
        dtype=np.uint32,
    ).reshape(-1)
    if dst_dtype.width == 16:
        ref_fn = ref_bf16_rs if dst_dtype is cutlass.BFloat16 else ref_f16_rs
        r16s = [words & 0xFFFF, words >> 16]
    elif dst_dtype.width == 8:
        ref_fn = ref_e4m3_rs if dst_dtype is cutlass.Float8E4M3FN else ref_e5m2_rs
        r16s = f8_quad_r16(words)
    else:
        ref_fn = ref_e2m1_rs
        r16s = e2m1_quad_r16(words)
    codes = ref_fn(x.cpu().numpy(), np.stack(r16s, axis=1).reshape(-1))
    if dst_dtype.width == 4:
        codes = codes[0::2] | (codes[1::2] << 4)
    np.testing.assert_array_equal(got, codes.view(np.uint32))


# ---------------------------------------------------------------------------
# Round-to-nearest e2m1 and e8m0: software (any sm_80+ target) and hardware (sm_100+)
# ---------------------------------------------------------------------------

RN_VARIANTS = ["sw"] + (["hw"] if HAS_DIRECT_E2M1_CVT else [])


def _e8m0_reg():
    """One e8m0 register, as its byte and as the e8m0 value."""
    byte = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Uint8)
    return byte, cute.recast_tensor(byte, cutlass.Float8E8M0FNU)


def cvt_f32_e8m0_hw(x):
    byte, val = _e8m0_reg()
    val[0] = cutlass.Float8E8M0FNU(x)
    return Uint32(byte[0])


def cvt_e8m0_f32_hw(b):
    byte, val = _e8m0_reg()
    byte[0] = cutlass.Uint8(b)
    return val[0].to(Float32)


def cvt_f32x4_e2m1x4_hw(*vals):
    frag = cute.make_rmem_tensor(cute.make_layout(8), Float32)  # .to() packs whole 32-bit words
    for j in range(8):
        frag[j] = vals[j % 4]
    return cute.recast_tensor(frag.to(cutlass.Float4E2M1FN), cutlass.Uint16)[0]


def cvt_f32x8_e2m1x8_hw(*vals):
    frag = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    for j in range(8):
        frag[j] = vals[j]
    return cute.recast_tensor(frag.to(cutlass.Float4E2M1FN), Int32)[0]


def ref_e8m0_rp(x: torch.Tensor) -> torch.Tensor:
    """Smallest 2^(b-127) >= |x|; 255 above 2^127, inf and NaN. In f64, so f32 subnormals are
    ordinary values."""
    a = x.double().abs()
    mant, e = torch.frexp(a)
    b = torch.where(mant == 0.5, e - 1, e) + 127
    b = torch.where(a == 0, 0, b.clamp(0, 255))
    return torch.where(a.isfinite(), b, 255).to(torch.uint8)


def ref_e2m1_rn(x: torch.Tensor) -> torch.Tensor:
    """Nearest e2m1 code, ties to the even code; |x| > 6 saturates, NaN is +6."""
    grid = torch.from_numpy(E2M1_GRID).to(x.device)
    mids = (grid[1:] + grid[:-1]) / 2
    a = x.double().abs()
    code = torch.bucketize(a, mids)  # a tie gives the lower code
    code += (code % 2 == 1) & (a == mids[code.clamp(max=6)])
    code = torch.where(x.isnan(), 7, code | (torch.signbit(x).long() << 3))
    return code.to(torch.uint8)


def _make_all_bits_launch(cvt_fn, group: int):
    """out[i] = cvt_fn of the ``group`` f32s whose bit patterns start at base + group * i."""

    @cute.kernel
    def _kernel(mOut: cute.Tensor, base: Uint32):
        i = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        vals = [_bits_f32(base + Uint32(group * i + j)) for j in range(group)]
        mOut[i] = mOut.element_type(cvt_fn(*vals))

    @cute.jit
    def _launch(mOut: cute.Tensor, base: Uint32):
        _kernel(mOut, base).launch(grid=(cute.size(mOut.shape) // 256, 1, 1), block=(256, 1, 1))

    return _launch


@pytest.mark.parametrize("variant", RN_VARIANTS)
@pytest.mark.parametrize("dst", ["e2m1", "e2m1x8", "e8m0"])
def test_rn_all_f32(dst, variant):
    """All 2^32 inputs, against an exact reference. On sm_100+ the instruction is checked too, so
    software and hardware agree on every input."""
    if dst == "e2m1":
        cvt_fn = cvt_f32x4_e2m1x4_rn_sw if variant == "sw" else cvt_f32x4_e2m1x4_hw
        group, ref_fn, dtype = 4, ref_e2m1_rn, torch.uint16
    elif dst == "e2m1x8":
        cvt_fn = cvt_f32x8_e2m1x8_rn_sw if variant == "sw" else cvt_f32x8_e2m1x8_hw
        group, ref_fn, dtype = 8, ref_e2m1_rn, torch.int32
    else:
        cvt_fn = cvt_f32_e8m0_rp_sw if variant == "sw" else cvt_f32_e8m0_hw
        group, ref_fn, dtype = 1, ref_e8m0_rp, torch.uint8
    chunk = 1 << 26
    out = torch.empty(chunk // group, dtype=dtype, device="cuda")
    offsets = torch.arange(chunk, device="cuda")
    fn = cute.compile(_make_all_bits_launch(cvt_fn, group), from_dlpack(out), Uint32(0))
    for base in range(0, 1 << 32, chunk):
        fn(from_dlpack(out), Uint32(base))
        bits = base + offsets
        x = torch.where(bits >= 1 << 31, bits - (1 << 32), bits).int().view(torch.float32)
        want = ref_fn(x)
        got = out
        if dst in ("e2m1", "e2m1x8"):
            got = out.view(torch.uint8)
            got = torch.stack([got & 0xF, got >> 4], dim=1).view(-1)
        bad = (got != want).nonzero().view(-1)
        assert bad.numel() == 0, f"{bad.numel()} differ from base {base:#x}: " + ", ".join(
            f"{base + i:#010x} ({x[i].item()}): {got[i].item()} != {want[i].item()}"
            for i in bad[:8].tolist()
        )


@pytest.mark.parametrize("variant", RN_VARIANTS)
def test_e8m0_to_f32_all_bytes(variant):
    cvt_fn = cvt_e8m0_f32_sw if variant == "sw" else cvt_e8m0_f32_hw

    @cute.kernel
    def _kernel(mOut: cute.Tensor):
        b = cute.arch.thread_idx()[0]
        mOut[b] = Int32(_f32_bits(cvt_fn(Uint32(b))))  # bits, so nothing flushes 2^-127

    @cute.jit
    def _launch(mOut: cute.Tensor):
        _kernel(mOut).launch(grid=(1, 1, 1), block=(256, 1, 1))

    out = torch.empty(256, dtype=torch.int32, device="cuda")
    cute.compile(_launch, from_dlpack(out))(from_dlpack(out))
    want = torch.exp2(torch.arange(256, dtype=torch.float64) - 127).float().view(torch.int32)
    want[255] = 0x7FFF0000  # the hardware's NaN
    assert torch.equal(out.cpu(), want)


@pytest.mark.parametrize("path", RN_VARIANTS)
def test_convert_frag_e2m1(path, monkeypatch):
    """convert_f32_frag for e2m1: dispatch spy, element order, and special values."""
    import quack.rounding as rounding_mod

    if path == "sw":
        monkeypatch.setattr(rounding_mod, "_has_e2m1_cvt", lambda: False)
    calls = []
    orig_sw = rounding_mod.cvt_f32x8_e2m1x8_rn_sw
    monkeypatch.setattr(
        rounding_mod,
        "cvt_f32x8_e2m1x8_rn_sw",
        lambda *a, **kw: calls.append(1) or orig_sw(*a, **kw),
    )

    @cute.kernel
    def _kernel(mX: cute.Tensor, mOut: cute.Tensor):
        t = cute.arch.thread_idx()[0]
        frag = cute.make_rmem_tensor(cute.make_layout(N_PER_THREAD), Float32)
        for j in cutlass.range_constexpr(N_PER_THREAD):
            frag[j] = mX[t * N_PER_THREAD + j]
        out = cute.recast_tensor(convert_f32_frag(frag, cutlass.Float4E2M1FN), Int32)
        for j in cutlass.range_constexpr(N_PER_THREAD // 8):
            mOut[t * (N_PER_THREAD // 8) + j] = out[j]

    @cute.jit
    def _launch(mX: cute.Tensor, mOut: cute.Tensor):
        _kernel(mX, mOut).launch(grid=(1, 1, 1), block=(N_THREADS, 1, 1))

    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.rand(N_THREADS * N_PER_THREAD, generator=gen, device="cuda") * 16 - 8
    # Inject critical boundaries: ±0, ±Inf, ±NaN, and exact midpoints.
    specials = torch.tensor(
        [
            0.0,
            -0.0,
            float("inf"),
            float("-inf"),
            float("nan"),
            -float("nan"),
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            -0.25,
            -0.75,
            -5.0,
        ],
        dtype=torch.float32,
        device="cuda",
    )
    x[: specials.numel()] = specials
    out = torch.empty(x.numel() // 8, dtype=torch.int32, device="cuda")
    args = (from_dlpack(x), from_dlpack(out))
    cute.compile(_launch, *args)(*args)
    assert bool(calls) == (path == "sw")
    want = ref_e2m1_rn(x)
    assert torch.equal(out.view(torch.uint8), want[0::2] | (want[1::2] << 4))


@pytest.mark.parametrize("path", RN_VARIANTS)
def test_convert_frag_e8m0(path, monkeypatch):
    """convert_f32_frag for e8m0: dispatch spy, subnormals, exact powers of 2, and specials."""
    import quack.rounding as rounding_mod

    if path == "sw":
        monkeypatch.setattr(rounding_mod, "_has_e2m1_cvt", lambda: False)
    calls = []
    orig_sw = rounding_mod.cvt_f32_e8m0_rp_sw
    monkeypatch.setattr(
        rounding_mod, "cvt_f32_e8m0_rp_sw", lambda *a, **kw: calls.append(1) or orig_sw(*a, **kw)
    )

    @cute.kernel
    def _kernel(mX: cute.Tensor, mOut: cute.Tensor):
        t = cute.arch.thread_idx()[0]
        frag = cute.make_rmem_tensor(cute.make_layout(16), Float32)
        for j in cutlass.range_constexpr(16):
            frag[j] = mX[t * 16 + j]
        out = cute.recast_tensor(convert_f32_frag(frag, cutlass.Float8E8M0FNU), cutlass.Uint8)
        for j in cutlass.range_constexpr(16):
            mOut[t * 16 + j] = out[j]

    @cute.jit
    def _launch(mX: cute.Tensor, mOut: cute.Tensor):
        _kernel(mX, mOut).launch(grid=(1, 1, 1), block=(N_THREADS, 1, 1))

    gen = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(N_THREADS * 16, generator=gen, device="cuda") * 100.0
    specials = torch.tensor(
        [
            0.0,
            -0.0,
            2.0**-127,
            2.0**-126,
            2.0**127,
            -(2.0**127),
            3.4e38,
            float("inf"),
            float("-inf"),
            float("nan"),
            -float("nan"),
        ],
        dtype=torch.float32,
        device="cuda",
    )
    x[: specials.numel()] = specials
    out = torch.empty(x.numel(), dtype=torch.uint8, device="cuda")
    args = (from_dlpack(x), from_dlpack(out))
    cute.compile(_launch, *args)(*args)
    assert bool(calls) == (path == "sw")
    assert torch.equal(out, ref_e8m0_rp(x))
