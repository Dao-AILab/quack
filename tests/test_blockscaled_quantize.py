# Copyright (c) 2026, Tri Dao.
"""Tests for the MX quantizers (quack/blockscaled/quantize.py): scale modes and
the dim0 ("columnwise") variant used by training linears (dgrad/wgrad).

Pure-PyTorch quantizers — CPU-runnable; the GEMM-side orientation tests live in
test_gemm_blockscaled.py.
"""

import pytest
import torch

from quack.blockscaled.operand import MXFP4, MXFP8_E4M3, MXFP8_E5M2, BlockScaledOperand
from quack.blockscaled.quantize import (
    F4_E2M1_MAX,
    F6_E2M3_MAX,
    F6_E3M2_MAX,
    F8E4M3_MAX,
    quantize_tensor,
)
from quack.blockscaled.utils import blockscaled_quantize_dim0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_to_mx_rceil_never_saturates(dtype):
    """RCEIL picks the smallest power-of-two scale with max_abs/scale <= 448:
    the quantized block max never clips, across many magnitude decades."""
    torch.manual_seed(0)
    exp = 4 if dtype == torch.float16 else 6
    x = torch.randn(64, 256, dtype=dtype) * torch.logspace(-exp, exp, 64).unsqueeze(1).to(dtype)
    q, s = quantize_tensor(x, "mxfp8_e4m3", scaling_mode="rceil")
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float8_e8m0fnu
    scale = s.to(torch.float32).repeat_interleave(32, -1)
    assert (x.float().abs() / scale).max() <= F8E4M3_MAX
    assert q.to(torch.float32).abs().max() <= F8E4M3_MAX


@pytest.mark.parametrize(
    "fmt,amax,clipped,rounded",
    [
        ("mxfp8_e4m3", 500.0, 448.0, 256.0),
        ("mxfp8_e5m2", 64000.0, 57344.0, 32768.0),
        ("mxfp4", 7.0, 6.0, 4.0),
        ("mxfp6_e2m3_packed", 7.75, 7.5, 4.0),
        ("mxfp6_e3m2_packed", 31.0, 28.0, 16.0),
    ],
)
def test_mx_defaults_to_rceil(fmt, amax, clipped, rounded):
    """Just above the format maximum, floor clips at scale 1; rceil uses scale 2."""
    from quack.blockscaled.operand import BlockScaledFormat
    from quack.blockscaled.quantize import dequant_operand

    fmt = BlockScaledFormat.from_name(fmt)
    v = torch.full((1, 32), amax)
    v[0, 1:] = 1.0
    qf, sf = quantize_tensor(v, fmt, scaling_mode="floor")
    qc, sc = quantize_tensor(v, fmt)
    assert sf.float().item() == 1.0 and sc.float().item() == 2.0
    assert dequant_operand(qf.view(fmt.qdata_dtype), fmt)[0, 0].item() == clipped
    assert dequant_operand(qc.view(fmt.qdata_dtype), fmt)[0, 0].item() == rounded


@pytest.mark.parametrize("scaling_mode", ["rceil", "floor"])
def test_to_mx_edge_cases(scaling_mode):
    """Zero, denormal, inf, NaN blocks produce sane biased scales."""
    e = torch.tensor(
        [[0.0] * 32, [1e-40] * 32, [float("inf")] * 32, [float("nan")] * 32],
        dtype=torch.float32,
    )
    q, s = quantize_tensor(e, "mxfp8_e4m3", scaling_mode=scaling_mode)
    biased = s.view(torch.uint8).flatten().tolist()
    assert biased[0] <= 1  # zero block: minimal scale
    assert biased[3] == 255  # NaN: sentinel
    # inf: rceil saturates the exponent to the sentinel; floor lands on
    # 2^(128 - 8) = biased 247 (inherited torchao behavior)
    assert biased[2] == (255 if scaling_mode == "rceil" else 247)
    assert torch.isfinite(q.to(torch.float32)[:2]).all()


@pytest.mark.parametrize("scaling_mode", ["rceil", "floor"])
@pytest.mark.parametrize("shape", [(128, 320), (32, 32), (4096, 96), (2, 128, 96)])
@pytest.mark.parametrize("fmt_name", ["mxfp8_e4m3", "mxfp8_e5m2"])
def test_to_mx_dim0_matches_transposed_rowwise(scaling_mode, shape, fmt_name):
    """dim=-2 quantization (2D/3D, e4m3/e5m2) must be bit-identical to rowwise on
    the transpose — same values, no transposed hp copy, only the layout differs."""
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.bfloat16)
    q0, s0 = quantize_tensor(x, fmt_name, dim=-2, scaling_mode=scaling_mode)
    qt, st = quantize_tensor(
        x.transpose(-2, -1).contiguous(), fmt_name, dim=-1, scaling_mode=scaling_mode
    )
    assert q0.shape == x.shape and s0.shape == (*shape[:-2], shape[-2] // 32, shape[-1])
    assert torch.equal(q0.view(torch.uint8), qt.transpose(-2, -1).contiguous().view(torch.uint8))
    assert torch.equal(s0.view(torch.uint8), st.transpose(-2, -1).contiguous().view(torch.uint8))


@pytest.mark.parametrize("fmt", ["nvfp4", MXFP4])
def test_quantize_dim0_rejects_other_formats(fmt):
    """Packed sub-byte formats whose dim0 quantizer isn't written yet are rejected."""
    x = torch.randn(64, 96, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="not implemented yet"):
        blockscaled_quantize_dim0(x, fmt)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_to_nvfp4_accepts_fp16(dtype):
    torch.manual_seed(0)
    x = torch.randn(32, 64, dtype=dtype)
    q, s, pts = quantize_tensor(x, "nvfp4")
    q_ref, s_ref, _ = quantize_tensor(x.float(), "nvfp4")
    assert torch.equal(q, q_ref) and pts.item() == 1.0
    torch.testing.assert_close(s.float(), s_ref.float(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "fmt_name,max_val",
    [
        ("mxfp4", F4_E2M1_MAX),
        ("mxfp6_e2m3_packed", F6_E2M3_MAX),
        ("mxfp6_e3m2_packed", F6_E3M2_MAX),
    ],
)
def test_subbyte_mx_rceil_never_saturates(fmt_name, max_val):
    """RCEIL mode on MXFP4/MXFP6 picks the smallest power-of-two scale with
    max_abs / scale <= max_val (matching hardware SFD / OCP MX semantics)."""
    torch.manual_seed(0)
    x = torch.randn(32, 128, dtype=torch.float32) * torch.logspace(-3, 3, 32).unsqueeze(1)
    q_ceil, s_ceil = quantize_tensor(x, fmt_name, scaling_mode="rceil")
    scale = s_ceil.to(torch.float32).repeat_interleave(32, -1)
    assert (x.abs() / scale).max() <= max_val
    # The compiled container default must match explicit rceil.
    op = BlockScaledOperand.quantize(x, fmt_name)
    assert torch.equal(op.qdata.view(torch.uint8), q_ceil)


@pytest.mark.parametrize(
    "fmt_a,fmt_b,k,tile_k,splits",
    [
        ("mxfp8", "mxfp8", 256, None, [1]),
        ("mxfp8", "mxfp8", 512, None, [1, 2]),
        ("nvfp4", "nvfp4", 512, None, [1]),
        ("mxfp6_e3m2_packed", "mxfp8", 512, None, [1, 2]),
        ("mxfp4", "mxfp8", 512, None, [1, 2]),
        ("mxfp4", "mxfp4", 1024, 128, [1, 2, 4]),
    ],
)
def test_expand_split_k_configs_blockscaled(monkeypatch, fmt_a, fmt_b, k, tile_k, splits):
    """Each split needs two logical K tiles, independent of physical packing."""
    from types import SimpleNamespace
    from quack.autotuner import AutotuneConfig
    from quack.blockscaled.operand import BlockScaledFormat
    from quack.gemm_config import GemmConfig
    from quack.gemm_runtime.autotune import expand_split_k_configs

    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(multi_processor_count=148)
    )
    cfg = GemmConfig(tile_n=128, tile_k=tile_k, cluster_m=1, device_capacity=10)

    def operand(name):
        fmt = BlockScaledFormat.from_name(name)
        return torch.empty((128, fmt.storage_k(k)), dtype=fmt.qdata_dtype)

    configs = expand_split_k_configs(
        [AutotuneConfig(config=cfg)],
        operand(fmt_a),
        operand(fmt_b).mT,
        10,
        blockscaled=True,
        bs_format_a=fmt_a,
        bs_format_b=fmt_b,
    )
    assert [c.kwargs["config"].split_k for c in configs] == splits


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled quantizer runs on CUDA")
@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", MXFP8_E4M3, "mxfp8_e5m2", MXFP8_E5M2])
@pytest.mark.parametrize("shape", [(128, 160), (2, 128, 160)])
def test_quantize_dim0_format_names(fmt, shape):
    """dim0 supports 2D/3D MXFP8 (e4m3 & e5m2) and matches transposed rowwise."""
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    q, sf = blockscaled_quantize_dim0(x, fmt)
    ref = BlockScaledOperand.quantize(x.mT.contiguous(), fmt).mT
    assert torch.equal(q.view(torch.uint8), ref.qdata.view(torch.uint8))
    assert torch.equal(sf.view(torch.uint8), ref.scale.view(torch.uint8))


def test_quantize_edge_case_regressions():
    """Verify unaligned-N dim=-2 keeps TMA-legal K-major stride, E5M2 FLOOR clamps
    identically under torch.compile, and quantize_tensor validates before compiled dispatch."""
    # 1. Unaligned N=72 with dim=-2 falls back to K-major (stride 256 % 16 == 0, not 72)
    w = torch.randn(256, 72, dtype=torch.bfloat16)
    op = BlockScaledOperand.quantize(w, "mxfp8_e4m3", dim=-2)
    assert op.qdata.stride(-2) == 1 and op.qdata.stride(-1) % 16 == 0

    # 2. E5M2 FLOOR clamps 64000 -> 57344 in both eager and compiled (no inf)
    v = torch.full((32, 32), 64000.0, dtype=torch.float32)
    q_e, s_e = quantize_tensor(v, "mxfp8_e5m2", scaling_mode="floor", compiled=False)
    q_c, s_c = quantize_tensor(v, "mxfp8_e5m2", scaling_mode="floor", compiled=True)
    assert torch.isfinite(q_e.float()).all() and torch.equal(
        q_e.view(torch.uint8), q_c.view(torch.uint8)
    )
    assert torch.equal(s_e.view(torch.uint8), s_c.view(torch.uint8))

    # 3. Validation runs before compiled dispatch
    x = torch.randn(32, 32, dtype=torch.bfloat16)
    pts = torch.tensor(1.0)
    with pytest.raises(AssertionError, match="per_tensor_scale"):
        quantize_tensor(x, "mxfp8_e4m3", per_tensor_scale=pts, compiled=True)
    with pytest.raises(ValueError, match="per_tensor_scale"):
        BlockScaledOperand.quantize(x, "mxfp8_e4m3", dim=-2, per_tensor_scale=pts)
