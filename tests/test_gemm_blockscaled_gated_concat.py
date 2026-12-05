# Copyright (c) 2026, Tri Dao.
"""Blockscaled gated GEMM with B in the concat [gate; up] layout, and gemm_act
with a quantized (blockscaled) postact.

MLP checkpoints store the merged gate_up weight as [gate; up] along N. A gated
GEMM pairs gate and up columns, so without concat_layout the caller keeps a
second, row-interleaved copy of the weight. With ``concat_layout=("B",)`` the
values stay in concat order; only the scale factors are re-ordered once
(:func:`quack.blockscaled.interleave_gated_scale`, 1/8 of the value bytes for
nvfp4, 1/32 for mxfp8). Results must be bit-identical to the interleaved weight.
"""

import pytest
import torch
import torch.nn.functional as F

from quack.blockscaled import (
    MXFP8_E4M3,
    NVFP4,
    BlockScaledOperand,
    interleave_gated_scale,
    nvfp4_per_tensor_scale,
)
from quack.cute_dsl_utils import get_device_capacity
from quack.epilogue.library import swiglu_quant_mod
from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm, gemm_act

if get_device_capacity()[0] != 10:
    pytest.skip(reason="blockscaled gated concat_layout is SM100-only", allow_module_level=True)

FORMATS = {"nvfp4": NVFP4, "mxfp8": MXFP8_E4M3}


def _cfg(tile_m, tile_n, cluster_m, dynamic):
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=dynamic,
        device_capacity=10,
    )


CONFIGS = {
    "128x128": _cfg(128, 128, 1, False),
    "128x64dyn": _cfg(128, 64, 1, True),
    "256x256c2dyn": _cfg(256, 256, 2, True),
}


def _quantize(t, fmt, per_tensor):
    kw = {}
    if per_tensor and fmt is NVFP4:
        kw["per_tensor_scale"] = nvfp4_per_tensor_scale(t.float().abs().amax()).reshape(1)
    return BlockScaledOperand.quantize(t, fmt, **kw)


def _weights(I, K, fmt, per_tensor, seed=0):
    """(N=2I, K) gate_up weight: interleaved operand, and concat values + interleaved SF."""
    torch.manual_seed(seed)
    w = torch.randn(2 * I, K, device="cuda", dtype=torch.bfloat16) * 0.05
    w_il = torch.stack([w[:I], w[I:]], dim=1).reshape(2 * I, K)
    pts = None
    if per_tensor and fmt is NVFP4:
        pts = nvfp4_per_tensor_scale(w.float().abs().amax()).reshape(1)
    kw = {} if pts is None else {"per_tensor_scale": pts}
    W_il = BlockScaledOperand.quantize(w_il, fmt, **kw)
    W_cat = BlockScaledOperand.quantize(w, fmt, **kw)
    W_cat = BlockScaledOperand.from_parts(
        W_cat.qdata,
        interleave_gated_scale(W_cat.scale, 2 * I, K // fmt.sf_vec_size),
        fmt,
        per_tensor_scale=W_cat.per_tensor_scale,
    )
    return w, W_il, W_cat


@pytest.mark.parametrize("fmt_name", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("I", [1024, 1056, 2048])
def test_interleave_gated_scale(fmt_name, I):
    """Helper == the scales of the row-interleaved weight (byte for byte)."""
    fmt, K = FORMATS[fmt_name], 512
    _, W_il, W_cat = _weights(I, K, fmt, per_tensor=False)
    n_bytes = W_il.scale.numel()
    assert torch.equal(
        W_cat.scale.contiguous().view(torch.uint8).flatten()[:n_bytes],
        W_il.scale.contiguous().view(torch.uint8).flatten(),
    )


@pytest.mark.parametrize("fmt_name", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("M", [1, 200, 512])
@pytest.mark.parametrize("cfg_name", list(CONFIGS))
def test_gemm_act_concat_bf16_postact(fmt_name, M, cfg_name):
    fmt, I, K = FORMATS[fmt_name], 1536, 1024
    _, W_il, W_cat = _weights(I, K, fmt, per_tensor=True)
    A = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), fmt, per_tensor=True)
    cfg = CONFIGS[cfg_name]
    _, ref = gemm_act(A, W_il.mT, activation="swiglu", store_preact=False, tuned=False, config=cfg)
    _, out = gemm_act(
        A,
        W_cat.mT,
        activation="swiglu",
        store_preact=False,
        tuned=False,
        config=cfg,
        concat_layout=("B",),
    )
    assert torch.equal(out, ref)


@pytest.mark.parametrize("fmt_name", ["nvfp4", "mxfp8"])
def test_gemm_act_concat_bf16_postact_tuned(fmt_name):
    fmt, M, I, K = FORMATS[fmt_name], 300, 1536, 1024
    w, _, W_cat = _weights(I, K, fmt, per_tensor=False)
    A = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), fmt, per_tensor=False)
    _, out = gemm_act(A, W_cat.mT, activation="swiglu", store_preact=False, concat_layout=("B",))
    pre = A.dequantize().float() @ BlockScaledOperand.quantize(w, fmt).dequantize().float().t()
    ref = F.silu(pre[:, :I]) * pre[:, I:]
    assert ((out.float() - ref).norm() / ref.norm()).item() < 0.02


@pytest.mark.parametrize("fmt_name", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("M", [1, 200, 512])
@pytest.mark.parametrize("cfg_name", list(CONFIGS))
def test_quant_mod_concat(fmt_name, M, cfg_name):
    """swiglu_quant_mod (quantized postact + SF in one kernel): concat == interleaved."""
    fmt, I, K = FORMATS[fmt_name], 1536, 1024
    _, W_il, W_cat = _weights(I, K, fmt, per_tensor=False)
    A = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), fmt, per_tensor=False)
    vec, cfg = fmt.sf_vec_size, CONFIGS[cfg_name]
    six = lambda s: s if s.ndim == 6 else s.unsqueeze(0)  # noqa: E731

    def run(W, concat):
        cols = I // 2 if fmt is NVFP4 else I
        q = torch.zeros(M, cols, dtype=torch.uint8, device="cuda")
        sf = torch.zeros(
            1, (M + 127) // 128, (I // vec + 3) // 4, 32, 4, 4, dtype=torch.uint8, device="cuda"
        )
        kw = dict(
            out={"postact": q.view(fmt.qdata_dtype)},
            store_d=False,
            tuned=False,
            config=cfg,
            postact_sf=sf.view(fmt.scale_dtype),
            SFA=six(A.scale),
            SFB=six(W.scale),
            bs_format_a=fmt.name,
            bs_format_b=fmt.name,
        )
        if fmt is NVFP4:
            kw["sfd_norm_const"] = 1.0
        if concat:
            kw["concat_layout"] = ("B",)
        swiglu_quant_mod(A.qdata, W.qdata.mT, **kw)
        return q, sf

    q_ref, sf_ref = run(W_il, False)
    q, sf = run(W_cat, True)
    assert torch.equal(q, q_ref) and torch.equal(sf, sf_ref)


@pytest.mark.parametrize("fmt_name", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("per_tensor", [False, True])
@pytest.mark.parametrize("concat", [False, True])
@pytest.mark.parametrize("M", [1, 300])
def test_gemm_act_quant_postact(fmt_name, per_tensor, concat, M):
    """gemm_act(postact_dtype=<blockscaled>) returns a BlockScaledOperand whose error vs
    the fp32 reference matches quantizing the fp32 reference directly, and which feeds
    the next GEMM as A."""
    fmt, I, K = FORMATS[fmt_name], 1536, 1024
    if per_tensor and fmt is not NVFP4:
        pytest.skip("per-tensor scale is nvfp4-only")
    w, W_il, W_cat = _weights(I, K, fmt, per_tensor=per_tensor)
    A = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), fmt, per_tensor)
    pre = A.dequantize().float() @ W_il.dequantize().float().t()
    ref = F.silu(pre[:, 0::2]) * pre[:, 1::2]
    pts = nvfp4_per_tensor_scale(ref.abs().amax()).reshape(1) if per_tensor else None
    cfg = CONFIGS["128x128"]
    kw = dict(activation="swiglu", postact_dtype=fmt.name, tuned=False, config=cfg)
    if pts is not None:
        kw["postact_per_tensor_scale"] = pts
    _, h = gemm_act(
        A, (W_cat if concat else W_il).mT, concat_layout=("B",) if concat else None, **kw
    )
    assert isinstance(h, BlockScaledOperand) and h.format == fmt and tuple(h.shape) == (M, I)
    rel = lambda x: ((x.float() - ref).norm() / ref.norm()).item()  # noqa: E731
    qkw = {} if pts is None else {"per_tensor_scale": pts}
    floor = rel(BlockScaledOperand.quantize(ref, fmt, **qkw).dequantize())
    assert rel(h.dequantize()) <= 1.1 * floor + 1e-3
    if concat:
        _, h_il = gemm_act(A, W_il.mT, **kw)
        assert torch.equal(h.qdata.view(torch.uint8), h_il.qdata.view(torch.uint8))
        assert torch.equal(h.scale.view(torch.uint8), h_il.scale.view(torch.uint8))
    wd = torch.randn(K, I, device="cuda", dtype=torch.bfloat16) * 0.05
    Wd = BlockScaledOperand.quantize(wd, fmt)
    y = gemm(h, Wd.mT)
    y_ref = h.dequantize().float() @ Wd.dequantize().float().t()
    assert ((y.float() - y_ref).norm() / y_ref.norm()).item() < 1e-2


@pytest.mark.parametrize("fmt_name", ["nvfp4", "mxfp8"])
def test_gemm_act_quant_postact_cuda_graph(fmt_name):
    """Capture once, replay on new inputs: same bytes as eager."""
    fmt, M, I, K = FORMATS[fmt_name], 256, 1536, 1024
    _, _, W_cat = _weights(I, K, fmt, per_tensor=False)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    A = _quantize(x, fmt, per_tensor=False)
    kw = dict(
        activation="swiglu",
        postact_dtype=fmt.name,
        tuned=False,
        config=CONFIGS["128x128"],
        concat_layout=("B",),
    )
    gemm_act(A, W_cat.mT, **kw)  # compile outside the graph
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _, h_graph = gemm_act(A, W_cat.mT, **kw)
    A2 = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), fmt, per_tensor=False)
    A.qdata.copy_(A2.qdata)
    A.scale.copy_(A2.scale)
    g.replay()
    torch.cuda.synchronize()
    _, h_eager = gemm_act(A2, W_cat.mT, **kw)
    assert torch.equal(h_graph.qdata.view(torch.uint8), h_eager.qdata.view(torch.uint8))
    assert torch.equal(h_graph.scale.view(torch.uint8), h_eager.scale.view(torch.uint8))


def test_gemm_act_quant_postact_rejects():
    fmt, M, I, K = NVFP4, 128, 1024, 512
    _, W_il, _ = _weights(I, K, fmt, per_tensor=False)
    A = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), fmt, per_tensor=False)
    with pytest.raises(NotImplementedError):
        gemm_act(A, W_il.mT, activation="relu", postact_dtype="nvfp4")
    with pytest.raises(NotImplementedError):
        gemm_act(
            A,
            W_il.mT,
            activation="swiglu",
            postact_dtype="nvfp4",
            bias=torch.zeros(2 * I, device="cuda", dtype=torch.bfloat16),
        )


@pytest.mark.parametrize("fmt_name", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("M", [1, 300])
def test_gemm_act_quant_postact_preallocated(fmt_name, M):
    """postact_out=<BlockScaledOperand> writes in place: same bytes as the allocating call."""
    fmt, I, K = FORMATS[fmt_name], 1536, 1024
    per_tensor = fmt is NVFP4
    _, _, W_cat = _weights(I, K, fmt, per_tensor=per_tensor)
    A = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), fmt, per_tensor)
    pts = torch.full((1,), 0.01, device="cuda") if per_tensor else None
    kw = dict(activation="swiglu", postact_dtype=fmt.name, tuned=False, config=CONFIGS["128x128"])
    _, ref = gemm_act(
        A, W_cat.mT, concat_layout=("B",), postact_per_tensor_scale=pts, **kw
    )  # fmt: skip
    cols = I // 2 if fmt is NVFP4 else I
    q = torch.full((M, cols), 0x77, dtype=torch.uint8, device="cuda")
    sf = torch.zeros(
        (M + 127) // 128,
        (I // fmt.sf_vec_size + 3) // 4,
        32,
        4,
        4,
        dtype=torch.uint8,
        device="cuda",
    )
    out = BlockScaledOperand.from_parts(
        q.view(fmt.qdata_dtype), sf.view(fmt.scale_dtype), fmt, per_tensor_scale=pts
    )
    _, h = gemm_act(A, W_cat.mT, concat_layout=("B",), postact_out=out, **kw)
    assert h.qdata.data_ptr() == q.data_ptr()
    assert torch.equal(q, ref.qdata.view(torch.uint8))
    assert torch.equal(sf, ref.scale.view(torch.uint8))


@pytest.mark.parametrize("M", [1, 300])
def test_gemm_act_quant_postact_sfd_norm_const(M):
    """postact_sfd_norm_const (the reciprocal of the nvfp4 per-tensor scale) is
    passed to the kernel as is, with the GEMM as the only kernel launched. It
    matches postact_per_tensor_scale up to the FP32 rounding of 1/(1/c); the
    bytes are equal for this constant."""
    fmt, I, K = NVFP4, 1536, 1024
    _, _, W_cat = _weights(I, K, fmt, per_tensor=True)
    A = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), fmt, True)
    pts = torch.full((1,), 0.01, device="cuda")
    norm = pts.reciprocal()
    # As vLLM calls it: operands without per-tensor scales and an explicit
    # alpha, so no launch folds the operand scales into alpha.
    alpha = (A.per_tensor_scale * W_cat.per_tensor_scale).float()
    A = BlockScaledOperand.from_parts(A.qdata, A.scale, fmt)
    W_cat = BlockScaledOperand.from_parts(W_cat.qdata, W_cat.scale, fmt)
    kw = dict(
        activation="swiglu", postact_dtype="nvfp4", alpha=alpha, tuned=False,
        config=CONFIGS["128x128"],
    )  # fmt: skip
    _, ref = gemm_act(A, W_cat.mT, concat_layout=("B",), postact_per_tensor_scale=pts, **kw)
    _, h = gemm_act(A, W_cat.mT, concat_layout=("B",), postact_sfd_norm_const=norm, **kw)
    assert torch.equal(h.qdata.view(torch.uint8), ref.qdata.view(torch.uint8))
    assert torch.equal(h.scale.view(torch.uint8), ref.scale.view(torch.uint8))
    # Tensor constant, no postact_out: the caller holds the scale.
    assert h.per_tensor_scale is None
    # Python float constant: the result carries 1/c and dequantizes like ref.
    _, hf = gemm_act(A, W_cat.mT, concat_layout=("B",), postact_sfd_norm_const=100.0, **kw)
    assert torch.allclose(hf.per_tensor_scale, torch.full_like(hf.per_tensor_scale, 0.01))
    torch.testing.assert_close(hf.dequantize(), ref.dequantize(), atol=0, rtol=1e-6)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            gemm_act(A, W_cat.mT, concat_layout=("B",), postact_sfd_norm_const=bad, **kw)
    # A postact_out with a per_tensor_scale: the result carries it.
    out_pts = BlockScaledOperand.from_parts(
        h.qdata.clone(), h.scale.clone(), fmt, per_tensor_scale=pts
    )
    _, h2 = gemm_act(A, W_cat.mT, concat_layout=("B",), postact_out=out_pts,
                     postact_sfd_norm_const=norm, **kw)  # fmt: skip
    assert h2.per_tensor_scale is not None and torch.equal(h2.per_tensor_scale, pts)
    # Preallocated output without a per_tensor_scale: one launch, the GEMM.
    out = BlockScaledOperand.from_parts(h.qdata.clone(), h.scale.clone(), fmt)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        gemm_act(A, W_cat.mT, concat_layout=("B",), postact_out=out,
                 postact_sfd_norm_const=norm, **kw)  # fmt: skip
        torch.cuda.synchronize()
    kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert len(kernels) == 1, [e.name for e in kernels]
    assert torch.equal(out.qdata.view(torch.uint8), ref.qdata.view(torch.uint8))
    with pytest.raises(AssertionError):
        gemm_act(A, W_cat.mT, concat_layout=("B",), postact_per_tensor_scale=pts,
                 postact_sfd_norm_const=norm, **kw)  # fmt: skip
    A8 = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), MXFP8_E4M3, False)
    _, _, W8 = _weights(I, K, MXFP8_E4M3, per_tensor=False)
    with pytest.raises(AssertionError):
        gemm_act(A8, W8.mT, concat_layout=("B",), activation="swiglu",
                 postact_dtype="mxfp8_e4m3", postact_sfd_norm_const=1.0)  # fmt: skip


def test_gemm_act_quant_postact_rejects_wrong_quant_axis():
    """A square operand quantized along the wrong axis passes every shape check;
    the contraction-axis check must reject it, as plain gemm_act does."""
    fmt, K = MXFP8_E4M3, 1024
    _, W_il, _ = _weights(K // 2, K, fmt, per_tensor=False)
    x = torch.randn(K, K, device="cuda", dtype=torch.bfloat16)
    A_bad = BlockScaledOperand.quantize(x, fmt, dim=-2)
    kw = dict(activation="swiglu", postact_dtype=fmt.name, tuned=False, config=CONFIGS["128x128"])
    with pytest.raises(ValueError, match="last dim"):
        gemm_act(A_bad, W_il.mT, **kw)
    with pytest.raises(ValueError, match="dim -2"):
        gemm_act(BlockScaledOperand.quantize(x, fmt), W_il, **kw)


@pytest.mark.parametrize("fmt_name", ["nvfp4", "mxfp8"])
def test_gemm_act_quant_postact_out_validation(fmt_name):
    """A preallocated postact_out with column-direction scales or a wrong scale
    extent is rejected before launch (the kernel would truncate scale writes).
    (nvfp4 containers already refuse quant_dim=-2 at construction.)"""
    fmt, M, I, K = FORMATS[fmt_name], 128, 1024, 512
    _, _, W_cat = _weights(I, K, fmt, per_tensor=False)
    A = _quantize(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), fmt, per_tensor=False)
    kw = dict(
        activation="swiglu", postact_dtype=fmt.name, tuned=False,
        config=CONFIGS["128x128"], concat_layout=("B",),
    )  # fmt: skip
    _, h = gemm_act(A, W_cat.mT, **kw)
    if fmt is not NVFP4:
        # Column-direction output of the same (M, I) shape, as gemm(out_quant_dim=-2) makes.
        sf_col = torch.zeros(
            (I + 127) // 128, (M // fmt.sf_vec_size + 3) // 4, 32, 4, 4,
            dtype=fmt.scale_dtype, device="cuda",
        )  # fmt: skip
        col = BlockScaledOperand.from_parts(h.qdata.clone(), sf_col, fmt, quant_dim=-2)
        with pytest.raises(ValueError, match="quant_dim"):
            gemm_act(A, W_cat.mT, postact_out=col, **kw)
    rk = (I // fmt.sf_vec_size + 3) // 4
    short = torch.zeros(1, rk - 1, 32, 4, 4, dtype=fmt.scale_dtype, device="cuda")
    with pytest.raises(ValueError):
        bad = BlockScaledOperand.from_parts(h.qdata.clone(), short, fmt)
        gemm_act(A, W_cat.mT, postact_out=bad, **kw)


@pytest.mark.parametrize("fmt_name", ["nvfp4", "mxfp8"])
def test_gemm_act_quant_postact_empty(fmt_name):
    """M = 0 returns an empty operand without a launch; K = 0 is rejected
    (same contract as gemm's quantized output)."""
    fmt, I, K = FORMATS[fmt_name], 1024, 512
    w = torch.randn(K, 2 * I, device="cuda", dtype=torch.bfloat16)
    kw = dict(activation="swiglu", postact_dtype=fmt.name, tuned=False, config=CONFIGS["128x128"])
    _, h = gemm_act(torch.empty(0, K, device="cuda", dtype=torch.bfloat16), w, **kw)
    assert isinstance(h, BlockScaledOperand) and tuple(h.shape) == (0, I)
    a0 = torch.empty(128, 0, device="cuda", dtype=torch.bfloat16)
    b0 = torch.empty(0, 2 * I, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="K == 0"):
        gemm_act(a0, b0, **kw)
