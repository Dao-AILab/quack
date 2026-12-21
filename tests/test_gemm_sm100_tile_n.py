# Copyright (c) 2026, QuACK team.
"""SM100 GEMMs at every tcgen05 MMA width: config space, gemm_config.sm100_tile_n_ok, correctness.

tcgen05 dense MMAs take N = 8..256 step 8 (1-CTA, M 64 / 128) and 16..256 step 16 (2-CTA,
M 128 / 256), i.e. a multiple of 8 B columns per CTA; operand / output layouts and block scales
add the rules sm100_tile_n_ok states. The GPU tests run every case through the explicit-config
path, expecting the right result where the rule allows the config and a ValueError elsewhere.
"""

import dataclasses
from functools import partial

import pytest
import torch

import cutlass

from quack.blockscaled.operand import BlockScaledFormat, BlockScaledOperand
from quack.blockscaled.utils import blockscaled_quantize
from quack.gemm import GemmDefaultSm100
from quack.gemm_config import (
    GemmConfig,
    _get_sm100_configs,
    is_2cta_sm100,
    sm100_blockscaled_extent_ok,
    sm100_tile_n_ok,
)
from quack.gemm_interface import gemm, gemm_blockscaled_ref
from quack.gemm_runtime.autotune import config_valid

requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 11),
    reason="SM100-family tcgen05 GEMM",
)

KINDS = [(64, 1), (128, 1), (128, 2), (256, 2)]  # (tile_m, cluster_m); cluster_m 2 is 2-CTA


def _config(tile_m, tile_n, cluster_m, swap_ab=False, cap=10):
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        swap_ab=swap_ab,
        pingpong=False,
        is_dynamic_persistent=True,
        device_capacity=cap,
    )


def test_config_space():
    configs = _get_sm100_configs()
    assert len(configs) == len(set(configs))
    shapes = {
        (2 if is_2cta_sm100(c.tile_m, c.cluster_m) else 1, c.tile_m, min(c.tile_n, 256))
        for c in configs
    }
    assert shapes == {(1, m, n) for m in (64, 128) for n in range(8, 257, 8)} | {
        (2, m, n) for m in (128, 256) for n in range(16, 257, 16)
    }
    # The additions (M64, 4x1 clusters, the other widths) follow the tuned set, without TMA gather.
    tuned_n = (16, 32, 64, 128, 160, 192, 224, 256, 512)
    added = [
        c.tile_m == 64 or (c.cluster_m, c.cluster_n) == (4, 1) or c.tile_n not in tuned_n
        for c in configs
    ]
    assert added == sorted(added)
    assert not any(c.use_tma_gather for c, a in zip(configs, added) if a)


@pytest.mark.parametrize("tile_m,cluster_m", KINDS)
@pytest.mark.parametrize("tile_n", range(8, 265, 8))
def test_tile_n_rules(tile_m, cluster_m, tile_n):
    two_cta = cluster_m == 2
    n_cta = tile_n // (2 if two_cta else 1)  # B columns per CTA
    n_warp = tile_n // (2 if two_cta and tile_m == 128 else 1)  # output columns per epi warp
    legal = tile_n <= 256 and n_cta % 8 == 0
    ok = partial(sm100_tile_n_ok, tile_m, tile_n, cluster_m)
    assert ok() == ok(b=(16, True)) == ok(b=(32, False)) == legal
    assert ok(b=(32, True)) == (legal and n_cta % 32 == 0)
    assert ok(b=(8, True)) == (legal and n_cta % 16 == 0)
    assert ok(outs=((16, True), (8, False))) == (legal and n_warp % 8 == 0)
    assert ok(outs=((8, True),)) == (legal and n_warp % 16 == 0)
    if tile_m != 64:  # block-scaled: 2-CTA needs tile_m 256
        step = 16 if tile_m == 256 else 8
        bs = partial(sm100_tile_n_ok, tile_m, tile_n, cluster_m, blockscaled=True)
        # TMEM: below 256, 2 acc stages + up to 48 SF columns
        assert bs() == (tile_n % step == 0 and (tile_n <= 232 or tile_n == 256))
        assert bs(tmem_cols=576) == (tile_n % step == 0 and tile_n <= 256)
    extent_ok = partial(sm100_blockscaled_extent_ok, tile_n)
    assert extent_ok(None) == extent_ok(tile_n + 8) == (tile_n % 64 == 0)
    assert extent_ok(tile_n) and extent_ok(tile_n - 4)


def test_config_valid_reads_operand_layouts():
    A = torch.empty(300, 512, dtype=torch.float32)  # K-major
    B = torch.empty(512, 1000, dtype=torch.float32)  # (K, N) N-major
    valid = partial(config_valid, device_capacity=10, m=300, n=1000)
    narrow, wide = _config(128, 16, 1), _config(128, 32, 1)
    assert valid(narrow) and valid(narrow, operands=dict(A=A, B=B.mT.contiguous().mT))
    assert not valid(narrow, operands=dict(A=A, B=B)) and valid(wide, operands=dict(A=A, B=B))
    # swap_ab puts A on the kernel's N side
    swap = partial(dataclasses.replace, swap_ab=True)
    assert valid(swap(narrow), operands=dict(A=A, B=B))
    assert not valid(swap(narrow), operands=dict(A=A.mT.contiguous().mT, B=B))
    D = torch.empty(300, 1000, dtype=torch.float8_e4m3fn)  # N-major 8-bit output
    assert not valid(_config(128, 8, 1), operands=dict(D=D))
    assert valid(_config(128, 16, 1), operands=dict(D=D))
    assert valid(swap(_config(128, 8, 1)), operands=dict(D=D))
    # block-scaled widths below 64: only as the single tile along kernel N
    bs = partial(valid, _config(128, 24, 1), blockscaled=True)
    assert not bs() and not valid(_config(128, 24, 1), blockscaled=True, m=24, n=1000)
    assert valid(_config(128, 24, 1), blockscaled=True, m=300, n=24)
    assert valid(_config(128, 24, 1, swap_ab=True), blockscaled=True, m=24, n=1000)


@requires_sm100
@pytest.mark.parametrize("tile_m,cluster_m,tile_n", [(128, 1, 8), (128, 1, 16), (64, 1, 32)])
def test_gemm_gated(tile_m, cluster_m, tile_n):
    """The gated aux output is half of D's width (8 bf16 columns need tile_n 16), and its SM100
    store needs one M row per epilogue thread (no 1-CTA tile_m=64)."""
    from quack.epilogue.library import linear_act_mod

    torch.manual_seed(0)
    A = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) / 16
    B = (torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) / 16).mT
    cfg = _config(tile_m, tile_n, cluster_m, cap=torch.cuda.get_device_capability()[0])
    run = partial(linear_act_mod("swiglu", gated=True), A, B, config=cfg, tuned=False)
    if tile_n < 16 or tile_m == 64:
        with pytest.raises(ValueError, match="Invalid GemmConfig"):
            run()
        return
    res, ref = run(), A.float() @ B.float()
    assert ((res["D"].float() - ref).norm() / ref.norm()).item() < 2e-2


def test_can_implement():
    def can(ab, tile, cluster_m, b_major="k", d=cutlass.BFloat16):
        args = (cutlass.Float32, d, tile, (cluster_m, 1), 1024, 1024, 1024, 1, "k", b_major, "n")
        return GemmDefaultSm100.can_implement(ab, ab, *args)

    assert can(cutlass.BFloat16, (128, 24), 1) and not can(cutlass.BFloat16, (128, 12), 1)
    assert can(cutlass.BFloat16, (256, 48), 2) and not can(cutlass.BFloat16, (256, 40), 2)
    assert not can(cutlass.TFloat32, (128, 16), 1, b_major="n")
    assert can(cutlass.TFloat32, (128, 32), 1, b_major="n")
    fp8 = partial(can, cutlass.Float8E4M3FN, d=cutlass.Float8E4M3FN)
    assert not fp8((128, 8), 1) and fp8((128, 16), 1) and not fp8((128, 48), 2)
    mx = BlockScaledFormat.from_name("mxfp8_e4m3")
    bs = partial(GemmDefaultSm100.can_implement, mx, mx, cutlass.Float32, cutlass.BFloat16)
    assert bs((128, 24), (1, 1), 1024, 24, 1024, 1, "k", "k", "n")
    assert not bs((128, 24), (1, 1), 1024, 1024, 1024, 1, "k", "k", "n")


# ---- GPU: every case through gemm(config=...), right result or rejected by the rule ---------

WIDTHS = {
    (64, 1): [8, 24, 40, 136, 248],
    (128, 1): [8, 16, 24, 48, 136, 248],
    (128, 2): [16, 32, 48, 80, 144, 240],
    (256, 2): [16, 48, 80, 144, 240],
}
CASES = [(tm, cm, n) for (tm, cm), ns in WIDTHS.items() for n in ns]
F8 = torch.float8_e4m3fn
OPERANDS = {  # (A / B dtype, N-major B, output dtype, swap_ab)
    "bf16": (torch.bfloat16, False, torch.bfloat16, False),
    "bf16_n_major_b": (torch.bfloat16, True, torch.bfloat16, False),
    "bf16_swap_ab": (torch.bfloat16, False, torch.bfloat16, True),
    "tf32_n_major_b": (torch.float32, True, torch.float32, False),
    "fp8": (F8, False, torch.bfloat16, False),
    "fp8_fp8_out": (F8, False, F8, False),
}


def _check(run, ref, allowed, tol):
    if not allowed:
        with pytest.raises(ValueError, match="Invalid GemmConfig"):
            run()
        return
    out = run().float()
    assert ((out - ref).norm() / ref.norm()).item() < tol


@requires_sm100
@pytest.mark.parametrize("tile_m,cluster_m,tile_n", CASES)
@pytest.mark.parametrize("operands", OPERANDS)
def test_gemm(tile_m, cluster_m, tile_n, operands):
    dtype, b_n_major, out_dtype, swap_ab = OPERANDS[operands]
    M, N, K = 300, 1008, 512  # ragged on both sides; 8-bit output rows of 16 bytes
    torch.manual_seed(0)
    A = (torch.randn(M, K, device="cuda") / 4).to(dtype)
    B = torch.randn(K, N, device="cuda") / 4
    B = (B if b_n_major else B.mT.contiguous().mT).to(dtype)
    bits = dtype.itemsize * 8
    allowed = swap_ab or sm100_tile_n_ok(
        tile_m, tile_n, cluster_m, b=(bits, b_n_major), outs=((out_dtype.itemsize * 8, True),)
    )
    cap = torch.cuda.get_device_capability()[0]
    cfg = _config(tile_m, tile_n, cluster_m, swap_ab, cap)
    run = partial(gemm, A, B, out_dtype=out_dtype, config=cfg, tuned=False)
    _check(run, A.float() @ B.float(), allowed, 4e-2 if out_dtype == F8 else 2e-2)


@requires_sm100
@pytest.mark.parametrize("tile_m,cluster_m,tile_n", [(64, 1, 40), (128, 1, 24), (256, 2, 80)])
def test_gemm_varlen_m(tile_m, cluster_m, tile_n):
    torch.manual_seed(0)
    K, N, seqlens = 256, 720, [100, 37, 260, 1]
    cu = torch.tensor([0, *torch.tensor(seqlens).cumsum(0)], device="cuda", dtype=torch.int32)
    A = (torch.randn(sum(seqlens), K, device="cuda") / 4).to(torch.bfloat16)
    B = (torch.randn(len(seqlens), N, K, device="cuda") / 4).to(torch.bfloat16).mT
    cfg = _config(tile_m, tile_n, cluster_m, cap=torch.cuda.get_device_capability()[0])
    out = gemm(A, B, cu_seqlens_m=cu, out_dtype=torch.bfloat16, config=cfg, tuned=False)
    ref = torch.cat([A[cu[i] : cu[i + 1]].float() @ B[i].float() for i in range(len(seqlens))])
    assert ((out.float() - ref).norm() / ref.norm()).item() < 2e-2


@requires_sm100
@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4", "mxfp4"])
@pytest.mark.parametrize(
    "tile_m,cluster_m,tile_n,m,n,swap_ab",
    [
        (128, 1, 8, 384, 8, False),
        (128, 1, 24, 384, 16, False),
        (128, 1, 96, 384, 88, False),
        (128, 1, 136, 384, 136, False),
        (128, 1, 232, 384, 232, False),
        (128, 1, 240, 384, 240, False),  # 2 x 240 acc + 48 SF (nvfp4) > 512 TMEM columns
        (256, 2, 48, 384, 48, False),
        (256, 2, 144, 384, 144, False),
        (128, 1, 32, 24, 1024, True),  # decode-size M: the tokens are the kernel's N
        (256, 2, 48, 48, 1024, True),
        (128, 1, 96, 256, 384, False),  # N tiles would start 32 / 96 N into a scale atom
    ],
)
def test_gemm_blockscaled(fmt, tile_m, cluster_m, tile_n, m, n, swap_ab):
    torch.manual_seed(0)
    k, fmt_obj = 512, BlockScaledFormat.from_name(fmt)
    a, w = (torch.randn(r, k, device="cuda", dtype=torch.bfloat16) * k**-0.5 for r in (m, n))
    A, W = (BlockScaledOperand.from_parts(*blockscaled_quantize(t, fmt), fmt_obj) for t in (a, w))
    allowed = sm100_tile_n_ok(
        tile_m, tile_n, cluster_m, blockscaled=True
    ) and sm100_blockscaled_extent_ok(tile_n, m if swap_ab else n)
    cfg = _config(tile_m, tile_n, cluster_m, swap_ab, torch.cuda.get_device_capability()[0])
    ref = gemm_blockscaled_ref(A, W.mT).float()
    _check(partial(gemm, A, W.mT, config=cfg, tuned=False), ref, allowed, 5e-3)
