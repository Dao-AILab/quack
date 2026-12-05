# Copyright (c) 2026, QuACK team.
"""Rubin wide-K MMA selection and ragged-K correctness."""

import math

import pytest
import torch

import cutlass

from quack.epilogue.library import linear
from quack.gemm_interface import gemm
from quack.gemm_config import GemmConfig
from quack.blockscaled.utils import (
    blockscaled_gemm_reference,
    create_blockscaled_operand_tensor,
    create_blockscaled_scale_tensor,
)
from quack.gemm import GemmDefaultSm100
from quack.gemm_kernel.sm100 import GemmSm100
from quack.sm100_utils import MmaKind

# Numerical tests need Rubin hardware; the selection matrix runs anywhere
# by pinning capacity_arch to (10, 7).
requires_rubin = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="Rubin (sm_107) wide-K MMA forms",
)

TILES = [((128, 128), (1, 1)), ((256, 256), (2, 1)), ((256, 192), (2, 1)), ((128, 64), (1, 1))]
FORMATS = {
    "mxfp8_e4m3": (cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
    "mxfp4": (cutlass.Float4E2M1FN, cutlass.Float8E8M0FNU, 32),
    "nvfp4": (cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16),
}


def _wide_k_selected(
    ab_dtype,
    tile,
    cluster,
    sf_vec_size=None,
    tile_k=0,
    varlen_k=False,
    unpack=False,
    b_dtype=None,
    b_major_mode=None,
):
    gemm_op = GemmDefaultSm100(
        cutlass.Float32, ab_dtype, (*tile, tile_k), (*cluster, 1), sf_vec_size=sf_vec_size
    )
    gemm_op.varlen_k = varlen_k
    gemm_op.a_unpack = gemm_op.b_unpack = unpack
    if b_major_mode is not None:
        gemm_op.b_major_mode = b_major_mode
    b_dtype = b_dtype if b_dtype is not None else ab_dtype
    kind = MmaKind.for_operands(ab_dtype, b_dtype, sf_vec_size is not None)
    return gemm_op._mma_inst_bits_k(kind, ab_dtype, b_dtype) == 512


@pytest.fixture(autouse=True)
def _pin_rubin_capacity_arch(monkeypatch):
    monkeypatch.setattr(GemmSm100, "capacity_arch", property(lambda self: (10, 7)))


@pytest.mark.parametrize(
    "ab_dtype,sf_vec_size,tile,cluster,tile_k,varlen_k,expected",
    [
        (cutlass.Float8E4M3FN, None, (128, 256), (1, 1), 0, False, True),
        (cutlass.Float8E4M3FN, None, (256, 256), (2, 1), 0, False, True),
        (cutlass.Float8E4M3FN, 32, (256, 192), (2, 1), 0, False, True),
        (cutlass.Float4E2M1FN, 16, (128, 64), (1, 1), 0, False, True),
        (cutlass.Float8E4M3FN, None, (256, 256), (2, 1), 256, False, True),
        # No wide fp8 form at 64 rows per CTA.
        (cutlass.Float8E4M3FN, None, (64, 256), (1, 1), 0, False, False),
        (cutlass.Float8E4M3FN, None, (128, 256), (2, 1), 0, False, False),
        # tile_k=96 is only narrow-instruction aligned.
        (cutlass.Float8E4M3FN, None, (256, 256), (2, 1), 96, False, False),
        # Arbitrary pad scales require narrow mxfp8.
        (cutlass.Float8E4M3FN, 32, (256, 256), (2, 1), 0, True, False),
        (cutlass.BFloat16, None, (256, 256), (2, 1), 0, False, False),
    ],
)
def test_wide_k_selection(ab_dtype, sf_vec_size, tile, cluster, tile_k, varlen_k, expected):
    selected = _wide_k_selected(ab_dtype, tile, cluster, sf_vec_size, tile_k, varlen_k)
    assert selected is expected


def test_wide_k_selection_edges():
    # int8/uint8 map to kind::f8f6f4 by width but the wide op is fp8-only
    # (kind::i8); selecting wide crashed in the DSL Rubin helper.
    assert not _wide_k_selected(cutlass.Int8, (256, 256), (2, 1))
    assert not _wide_k_selected(cutlass.Uint8, (256, 256), (2, 1))
    assert _wide_k_selected(cutlass.Float8E5M2, (256, 256), (2, 1))
    # TMA-unpacked sub-byte (byte-container smem) is the K=32 packing; the
    # K=64 form expects packed elements (PTX 9.7.18.10.4.4).
    assert not _wide_k_selected(cutlass.Float6E2M3FN, (256, 256), (2, 1), 32, unpack=True)
    assert not _wide_k_selected(
        cutlass.Float8E4M3FN, (256, 256), (2, 1), 32, unpack=True, b_dtype=cutlass.Float4E2M1FN
    )
    # K96 (384-bit) fp4 form is deliberately not selected.
    assert not _wide_k_selected(cutlass.Float4E2M1FN, (256, 256), (2, 1), 32, tile_k=192)
    # 2-CTA MN-major FP8 B requires inst_N % 32 == 0 on Rubin wide-K; tile_n=16
    # (present in _get_sm100_configs) must fall back to narrow-K instead of
    # crashing in the Rubin MMA helper.
    from cutlass.cute.nvgpu import OperandMajorMode

    assert not _wide_k_selected(
        cutlass.Float8E4M3FN, (256, 16), (2, 1), b_major_mode=OperandMajorMode.MN
    )
    assert not _wide_k_selected(
        cutlass.Float8E4M3FN, (256, 48), (2, 1), b_major_mode=OperandMajorMode.MN
    )
    assert _wide_k_selected(
        cutlass.Float8E4M3FN, (256, 32), (2, 1), b_major_mode=OperandMajorMode.MN
    )
    assert _wide_k_selected(
        cutlass.Float8E4M3FN, (256, 16), (2, 1), b_major_mode=OperandMajorMode.K
    )
    assert _wide_k_selected(
        cutlass.Float8E4M3FN, (128, 16), (1, 1), b_major_mode=OperandMajorMode.MN
    )
    # varlen_k pad scales force narrow for every blockscaled kind.
    assert not _wide_k_selected(cutlass.Float4E2M1FN, (256, 256), (2, 1), 32, varlen_k=True)
    assert not _wide_k_selected(cutlass.Float4E2M1FN, (256, 256), (2, 1), 16, varlen_k=True)
    # Dense fp8 varlen_k has no SF pad: wide stays.
    assert _wide_k_selected(cutlass.Float8E4M3FN, (256, 256), (2, 1), varlen_k=True)
    # _force_narrow_k forces narrow 256-bit form for ragged dense blockscaled K.
    op = GemmDefaultSm100(
        cutlass.Float32, cutlass.Float8E4M3FN, (256, 256, 0), (2, 1, 1), sf_vec_size=32
    )
    op.varlen_k = op.a_unpack = op.b_unpack = False
    assert op._mma_inst_bits_k(MmaKind.MXF8F6F4, cutlass.Float8E4M3FN, cutlass.Float8E4M3FN) == 512
    op._force_narrow_k = True
    assert op._mma_inst_bits_k(MmaKind.MXF8F6F4, cutlass.Float8E4M3FN, cutlass.Float8E4M3FN) == 256


def test_build_plan_forces_narrow_k_for_ragged_dense_blockscaled(monkeypatch):
    from quack.gemm_runtime import host

    seen = []
    monkeypatch.setattr(host, "get_max_active_clusters", lambda *a, **kw: 1)
    monkeypatch.setattr(host, "get_compile_target_capacity", lambda: (10, 7))
    monkeypatch.setattr(
        host,
        "_compile_gemm_epi",
        lambda *a, **kw: seen.append(dict(kw.get("post_init_attrs", ()))) or object(),
    )

    def _plan(dtype, sf_dtype, vec, k_storage, *, breuse=False, varlen_k=False, cap=(10, 7)):
        A = torch.empty((1, 256, k_storage), dtype=dtype)
        B = torch.empty((1, 256, k_storage), dtype=dtype)
        D = torch.empty((1, 256, 256), dtype=torch.bfloat16)
        host.build_gemm_epi_plan(
            GemmDefaultSm100,
            cap,
            A,
            B,
            D,
            epi_values={},
            tile_M=512 if breuse else 256,
            tile_N=256,
            cluster_M=2,
            cluster_N=1,
            sf_dtype=sf_dtype,
            sf_vec_size=vec,
            breuse=breuse,
            varlen_k=varlen_k,
        )
        return seen[-1].get("_force_narrow_k", False)

    # mxfp8: wide inst_k=64 -> K=288/352 force narrow, K=320/512 stay wide.
    assert _plan(torch.float8_e4m3fn, cutlass.Float8E8M0FNU, 32, 288) is True
    assert _plan(torch.float8_e4m3fn, cutlass.Float8E8M0FNU, 32, 352) is True
    assert _plan(torch.float8_e4m3fn, cutlass.Float8E8M0FNU, 32, 320) is False
    assert _plan(torch.float8_e4m3fn, cutlass.Float8E8M0FNU, 32, 512) is False
    # fp4x2: wide inst_k=128 (storage 64) -> K=320 (storage 160) forces narrow, K=384 stays wide.
    assert _plan(torch.float4_e2m1fn_x2, cutlass.Float8E8M0FNU, 32, 160) is True
    assert _plan(torch.float4_e2m1fn_x2, cutlass.Float8E8M0FNU, 32, 192) is False
    assert _plan(torch.float4_e2m1fn_x2, cutlass.Float8E4M3FN, 16, 160) is True
    # breuse always needs the wide-K form.
    assert _plan(torch.float8_e4m3fn, cutlass.Float8E8M0FNU, 32, 288, breuse=True) is False
    # The compile target decides, not the dispatch arch (QUACK_ARCH=100 on Rubin).
    assert _plan(torch.float8_e4m3fn, cutlass.Float8E8M0FNU, 32, 288, cap=(10, 0)) is True
    assert _plan(torch.float8_e4m3fn, cutlass.Float8E8M0FNU, 32, 320, cap=(10, 0)) is False
    monkeypatch.setattr(host, "get_compile_target_capacity", lambda: (10, 3))
    assert _plan(torch.float8_e4m3fn, cutlass.Float8E8M0FNU, 32, 288) is False


@requires_rubin
@pytest.mark.parametrize("tile,cluster", TILES)
@pytest.mark.parametrize(
    "fmt,k",
    [
        ("mxfp8_e4m3", 512),
        ("mxfp8_e4m3", 320),  # wide, one skipped all-pad instruction in last k-tile
        ("mxfp8_e4m3", 288),  # ends mid wide instruction -> host narrow fallback
        ("mxfp4", 512),
        ("mxfp4", 384),  # One all-pad instruction in the last k-tile.
        ("nvfp4", 512),
        ("nvfp4", 640),
    ],
)
def test_blockscaled_wide_k(fmt, k, tile, cluster):
    ab_dtype, sf_dtype, sf_vec_size = FORMATS[fmt]
    assert _wide_k_selected(ab_dtype, tile, cluster, sf_vec_size)
    m, n, l = 512, 384, 1
    torch.manual_seed(0)
    a_ref, mA = create_blockscaled_operand_tensor(l, m, k, False, ab_dtype)
    b_ref, mB = create_blockscaled_operand_tensor(l, n, k, False, ab_dtype)
    _, mD = create_blockscaled_operand_tensor(l, m, n, False, cutlass.BFloat16, init="empty")
    sfa_ref, mSFA = create_blockscaled_scale_tensor(l, m, k, sf_vec_size, sf_dtype)
    sfb_ref, mSFB = create_blockscaled_scale_tensor(l, n, k, sf_vec_size, sf_dtype)
    linear(
        mA.permute(2, 0, 1),
        mB.permute(2, 0, 1).mT,
        out={"D": mD.permute(2, 0, 1)},
        config=GemmConfig(
            tile_m=tile[0],
            tile_n=tile[1],
            cluster_m=cluster[0],
            cluster_n=cluster[1],
            pingpong=False,
            is_dynamic_persistent=True,
        ),
        SFA=mSFA,
        SFB=mSFB,
        bs_format_a=fmt,
        bs_format_b=fmt,
    )
    ref = blockscaled_gemm_reference(a_ref, b_ref, sfa_ref, sfb_ref)
    torch.testing.assert_close(mD.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
@pytest.mark.parametrize(
    "fmt,k",
    [
        ("mxfp8_e4m3", 288),  # ends mid wide inst -> narrow fallback skips pad slots 1..3
        ("mxfp8_e4m3", 352),  # ends mid wide inst -> narrow fallback skips pad slot 3
        ("mxfp8_e4m3", 320),  # wide-aligned -> wide inst 1 skipped whole
        ("mxfp4", 320),  # ends mid wide inst -> narrow fallback skips pad slots 2..3
        ("mxfp4", 384),  # wide-aligned -> wide inst 1 skipped whole
        ("nvfp4", 320),  # ends mid wide inst -> narrow fallback
        ("nvfp4", 640),  # wide-aligned -> wide inst 1 skipped whole
    ],
)
def test_blockscaled_ragged_k_poisoned_pad_scales(fmt, k):
    """Poisoning unused K-pad scale slots with 0xFF (NaN in e8m0/e4m3) must
    not poison dense blockscaled GEMM output on Rubin (parity with SM100)."""
    ab_dtype, sf_dtype, sf_vec_size = FORMATS[fmt]
    m, n, l = 256, 256, 1
    torch.manual_seed(0)
    a_ref, mA = create_blockscaled_operand_tensor(l, m, k, False, ab_dtype)
    b_ref, mB = create_blockscaled_operand_tensor(l, n, k, False, ab_dtype)
    _, mD = create_blockscaled_operand_tensor(l, m, n, False, cutlass.BFloat16, init="empty")
    sfa_ref, mSFA = create_blockscaled_scale_tensor(l, m, k, sf_vec_size, sf_dtype)
    sfb_ref, mSFB = create_blockscaled_scale_tensor(l, n, k, sf_vec_size, sf_dtype)
    sf_k = (k + sf_vec_size - 1) // sf_vec_size
    last_valid_slots = sf_k % 4
    if last_valid_slots != 0:
        mSFA.view(torch.uint8)[:, :, -1, :, :, last_valid_slots:] = 0xFF
        mSFB.view(torch.uint8)[:, :, -1, :, :, last_valid_slots:] = 0xFF
    linear(
        mA.permute(2, 0, 1),
        mB.permute(2, 0, 1).mT,
        out={"D": mD.permute(2, 0, 1)},
        config=GemmConfig(
            tile_m=256,
            tile_n=256,
            cluster_m=2,
            cluster_n=1,
            pingpong=False,
            is_dynamic_persistent=True,
        ),
        SFA=mSFA,
        SFB=mSFB,
        bs_format_a=fmt,
        bs_format_b=fmt,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(mD.float()).all(), f"NaN/Inf leaked from 0xFF pad scales ({fmt} K={k})"
    ref = blockscaled_gemm_reference(a_ref, b_ref, sfa_ref, sfb_ref)
    torch.testing.assert_close(mD.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
@pytest.mark.parametrize("use_c", [False, True])
def test_blockscaled_ragged_k_asymmetric_tile_high_stage(use_c):
    """Ragged-K MXFP8 (_force_narrow_k -> MmaMXF8F6F4Op) on asymmetric (256, 64, 2x1)
    with long K=4128 (4096 + 32) exercises every pipeline stage and guards against
    sB crossing 256 KiB under NVIDIA/cutlass#3986."""
    from quack.blockscaled.operand import BlockScaledFormat
    from quack.blockscaled.utils import (
        blockscaled_gemm_reference,
        create_blockscaled_operand_tensor,
        create_blockscaled_scale_tensor,
    )

    torch.manual_seed(42)
    m, n, k = 512, 256, 4128
    fmt = BlockScaledFormat.from_cutlass_dtypes(
        cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32
    ).name
    a_ref, mA = create_blockscaled_operand_tensor(1, m, k, False, cutlass.Float8E4M3FN)
    b_ref, mB = create_blockscaled_operand_tensor(1, n, k, False, cutlass.Float8E4M3FN)
    sfa_ref, mSFA = create_blockscaled_scale_tensor(1, m, k, 32, cutlass.Float8E8M0FNU)
    sfb_ref, mSFB = create_blockscaled_scale_tensor(1, n, k, 32, cutlass.Float8E8M0FNU)
    mSFA.view(torch.uint8)[:, :, -1, :, :, 1:] = 0xFF
    mSFB.view(torch.uint8)[:, :, -1, :, :, 1:] = 0xFF
    ref = blockscaled_gemm_reference(a_ref, b_ref, sfa_ref, sfb_ref)
    if use_c:
        c_ref, mC = create_blockscaled_operand_tensor(1, m, n, False, cutlass.Float32)
        ref = ref + c_ref.float()
    else:
        mC = None
    _, mD = create_blockscaled_operand_tensor(1, m, n, False, cutlass.Float32, init="empty")
    linear(
        mA.permute(2, 0, 1),
        mB.permute(2, 0, 1).mT,
        c=mC.permute(2, 0, 1) if mC is not None else None,
        out={"D": mD.permute(2, 0, 1)},
        config=GemmConfig(
            tile_m=256,
            tile_n=64,
            cluster_m=2,
            cluster_n=1,
            pingpong=False,
            is_dynamic_persistent=True,
        ),
        SFA=mSFA,
        SFB=mSFB,
        bs_format_a=fmt,
        bs_format_b=fmt,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(mD.float()).all()
    torch.testing.assert_close(mD.float(), ref, atol=1e-3, rtol=1e-3)


@requires_rubin
def test_blockscaled_quant_out_mxfp4_ragged_chain():
    """out_dtype='mxfp4' with tile_N=64, N=320 leaves slots [2:] of the last
    rk atom untouched; downstream mxfp4 GEMM on Rubin must stay NaN-free even
    when those slots hold 0xFF."""
    import quack.gemm_interface as gi
    from quack.blockscaled.utils import BlockScaledOperand
    from quack.gemm_config import GemmConfig

    torch.manual_seed(0)
    A0 = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda") / 16
    B0 = torch.randn(256, 320, dtype=torch.bfloat16, device="cuda") / 16
    cfg_q = GemmConfig(tile_m=128, tile_n=64, cluster_m=1, cluster_n=1, device_capacity=10)
    q_out = gi.gemm(A0, B0, out_dtype="mxfp4", config=cfg_q)
    q_out.scale.view(torch.uint8)[:, -1, :, :, 2:] = 0xFF
    W1 = BlockScaledOperand.quantize(
        torch.randn(256, 320, dtype=torch.bfloat16, device="cuda") / 16, "mxfp4"
    ).mT
    out = gi.gemm(q_out, W1, tuned=False)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    ref = q_out.dequantize(torch.float32) @ W1.dequantize(torch.float32)
    torch.testing.assert_close(out.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
@pytest.mark.parametrize("tile,cluster", TILES)
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("mn_major", [False, True])
def test_fp8_dense_wide_k(dtype, tile, cluster, mn_major):
    # MN-major fp8 wide-K (transpose is 8-bit-legal); sub-byte MN-major asserts at compile.
    assert _wide_k_selected(cutlass.Float8E4M3FN, tile, cluster)
    m, n, k = 512, 384, 1024
    torch.manual_seed(0)
    if mn_major:
        A = (torch.randn(k, m, device="cuda") / math.sqrt(k)).to(dtype).mT
        B = (torch.randn(k, n, device="cuda") / math.sqrt(k)).to(dtype).mT
    else:
        A = (torch.randn(m, k, device="cuda") / math.sqrt(k)).to(dtype)
        B = (torch.randn(n, k, device="cuda") / math.sqrt(k)).to(dtype)
    D = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    gemm(
        A,
        B.mT,
        out=D,
        config=GemmConfig(
            tile_m=tile[0],
            tile_n=tile[1],
            cluster_m=cluster[0],
            cluster_n=cluster[1],
            pingpong=False,
            is_dynamic_persistent=False,
        ),
    )
    torch.cuda.synchronize()
    ref = A.float() @ B.float().mT
    torch.testing.assert_close(D.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)
