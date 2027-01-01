# Copyright (c) 2026, Tri Dao.
"""Quantized-output GEMM (SFD epilogue): mxfp8 / mxfp4 / nvfp4 D on SM100/SM120.

The kernel quantizes the fp32 epilogue values per SF vector (32 elements along
N for e8m0 scales, 16 for e4m3), stores the scale bytes in the blocked
(rm, rk, 32, 4, 4) layout, and writes D scaled by the reciprocal of the
quantized scale. Rounding matches the hardware cvt semantics: f32->e8m0 rounds
toward +inf (cvt.rp), f32->e4m3 / f32->e2m1 round to nearest even, saturating.

Exactness tests use B = identity so the GEMM result (and hence every amax) is
bit-exact against the reference; random-B tests bound the dequantized error by
the quantization step.
"""

import pytest
import torch

from quack.epilogue.library import linear
from quack.gemm_config import GemmConfig, SplitKMode
from quack.gemm_interface import gemm
from quack.blockscaled import BlockScaledFormat, BlockScaledOperand, QuantizedOut
from quack.blockscaled.quantize import dequant_operand, unpack_scale_blocked_to_2d
from quack.cute_dsl_utils import get_compile_target_capacity, get_device_capacity


if get_device_capacity()[0] not in (10, 11, 12):
    pytest.skip(reason="Quantized-output GEMM requires SM100/SM110/SM120", allow_module_level=True)

# Dispatch arch (QUACK_ARCH) is not enough: the SFD epilogue's f32->e8m0 and
# f32->e2m1 cvts have no pre-SM100 encoding, so the H100 proxy legs
# (QUACK_ARCH=120 compiled for sm_90a) fail in NVVM, not at dispatch.
if get_compile_target_capacity()[0] < 10:
    pytest.skip(
        reason="Quantized-output cvts (f32->e8m0/e2m1) need an sm_100+/sm_120+ compile target",
        allow_module_level=True,
    )

# SM120 (SM90-style register epilogue): full parity — both directions and
# aux-target (minted-mod postact) quantization run.
IS_SM120 = get_device_capacity()[0] == 12


def skip_unsupported(fmt=None, col=False, aux=False):
    pass


DTYPE_MAX = {torch.float8_e4m3fn: 448.0, torch.float4_e2m1fn_x2: 6.0}


def fmt_props(fmt: str):
    f = BlockScaledFormat.from_name(fmt)
    return f.qdata_dtype, f.scale_dtype, f.sf_vec_size


def ceil_div(a, b):
    return (a + b - 1) // b


def quant_ref(x: torch.Tensor, fmt: str, norm_const: float = 1.0):
    """Reference quantization matching the kernel exactly.

    Returns (q_float, sf_bytes, scale_float): q_float holds the quantized
    values (already representable in the value dtype), sf_bytes the raw SF
    bytes, scale_float the dequantized scale.
    """
    val_dtype, scale_dtype, vec = fmt_props(fmt)
    dmax = DTYPE_MAX[val_dtype]
    m, n = x.shape
    xb = x.reshape(m, n // vec, vec).float()
    amax = xb.abs().amax(-1)
    scale = amax / dmax * norm_const
    if scale_dtype == torch.float8_e8m0fnu:
        # cvt.rp.satfinite.ue8m0x2.f32: round exponent up
        mant, exp = torch.frexp(scale)
        e = torch.where(mant == 0.5, exp - 1, exp)
        e = torch.where(scale == 0, torch.full_like(exp, -127), e).clamp(-127, 127)
        sf_bytes = (e + 127).to(torch.uint8)
        scale_q = torch.pow(2.0, e.float())
    else:
        sf_e4m3 = scale.clamp(max=448.0).to(torch.float8_e4m3fn)
        sf_bytes = sf_e4m3.view(torch.uint8)
        scale_q = sf_e4m3.float()
    rcp = torch.where(
        scale_q > 0,
        norm_const / scale_q,
        torch.full_like(scale_q, torch.finfo(torch.float32).max),
    )
    q = (xb * rcp.unsqueeze(-1)).clamp(-dmax, dmax)
    if val_dtype == torch.float4_e2m1fn_x2:
        # snap to the fp4 grid (RNE): {0, .5, 1, 1.5, 2, 3, 4, 6}
        q = q.to(torch.float32).reshape(m, n)
        grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
        sign = q.sign()
        mag = q.abs()
        # round-half-even between adjacent grid points
        idx = torch.searchsorted(grid, mag)
        lo = grid[(idx - 1).clamp(min=0)]
        hi = grid[idx.clamp(max=7)]
        pick_hi = (mag - lo > hi - mag) | ((mag - lo == hi - mag) & (idx % 2 == 0))
        q = sign * torch.where(pick_hi, hi, lo)
    else:
        q = q.reshape(m, n).to(val_dtype).float()
    return q, sf_bytes, scale_q


def out_values(out: torch.Tensor) -> torch.Tensor:
    return dequant_operand(out) if out.dtype == torch.float4_e2m1fn_x2 else out.float()


def assert_scales_match(sf_2d: torch.Tensor, ref: torch.Tensor, fmt: str, rtol: float = 1e-3):
    """Each block's scale is the one ``quant_ref`` picks for ``ref``, allowing
    the block amax to differ by ``rtol`` (accumulation order).

    The value-error bounds are relative to the kernel's own scale, so an
    oversized scale (smaller values, less precision) would pass them. The scale
    rounding is monotone in amax, so the kernel's scale must lie between the
    scales of ``ref * (1 - rtol)`` and ``ref * (1 + rtol)``. All-zero blocks
    must get the zero scale; NaN scales fail.
    """
    _, _, vec = fmt_props(fmt)
    m, n = ref.shape
    nb = ceil_div(n, vec)
    padded = torch.nn.functional.pad(ref.float(), (0, nb * vec - n))  # zeros keep amax
    lo = quant_ref(padded * (1 - rtol), fmt)[2]
    hi = quant_ref(padded * (1 + rtol), fmt)[2]
    got = sf_2d[:, :nb].float()
    bad = ~((got >= lo) & (got <= hi))
    if bad.any():
        i, j = bad.nonzero()[0].tolist()
        raise AssertionError(
            f"{int(bad.sum())}/{bad.numel()} block scales off, first at block ({i}, {j}): "
            f"{got[i, j].item()} not in [{lo[i, j].item()}, {hi[i, j].item()}]"
        )


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("mnk", [(256, 256, 256), (128, 448, 64)])
def test_quant_out_exact(fmt, mnk):
    """B = identity => D == A exactly => SF bytes and D values must be exact."""
    skip_unsupported(fmt)
    torch.manual_seed(0)
    m, n, k = mnk
    device = "cuda"
    _, _, vec = fmt_props(fmt)
    A = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    B = torch.eye(k, n, dtype=torch.bfloat16, device=device)
    res = gemm(A, B, out_dtype=fmt, tuned=False)
    assert isinstance(res, BlockScaledOperand) and res.format.name == fmt
    ref_x = A.float() @ B.float()
    q_ref, sf_ref, scale_ref = quant_ref(ref_x, fmt)

    sf_2d = unpack_scale_blocked_to_2d(res.scale.unsqueeze(0), m, ceil_div(n, vec))[0]
    assert torch.equal(sf_2d.view(torch.uint8), sf_ref), "SF bytes mismatch"
    torch.testing.assert_close(out_values(res.qdata), q_ref, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("alpha,bias", [(1.0, False), (2.0, True)])
@pytest.mark.parametrize(
    "mnk",
    [
        (256, 512, 256),
        (257, 208, 128),  # ragged M and N (partial SF atoms)
        (100, 96, 64),
    ],
)
def test_quant_out_random(fmt, alpha, bias, mnk):
    """Random B: dequantized output within the per-block quantization step."""
    skip_unsupported(fmt)
    torch.manual_seed(0)
    m, n, k = mnk
    device = "cuda"
    val_dtype, _, vec = fmt_props(fmt)
    if val_dtype == torch.float4_e2m1fn_x2 and n % 32 != 0:
        pytest.skip("fp4 output requires N % 32 == 0")
    A = torch.randn(m, k, dtype=torch.bfloat16, device=device) / k**0.25
    B = torch.randn(k, n, dtype=torch.bfloat16, device=device) / k**0.25
    rowvec = torch.randn(n, dtype=torch.bfloat16, device=device) if bias else None
    res = gemm(A, B, bias=rowvec, alpha=alpha, out_dtype=fmt, tuned=False)

    ref = alpha * (A.float() @ B.float())
    if bias:
        ref = ref + rowvec.float()
    sf_2d = unpack_scale_blocked_to_2d(res.scale.unsqueeze(0), m, ceil_div(n, vec))[0].float()
    scale = sf_2d.repeat_interleave(vec, -1)[:, :n]
    deq = out_values(res.qdata) * scale
    # Worst-case rounding error is half the largest bin gap, in units of the
    # scale: e4m3 -> (448-416)/2 = 16, e2m1 -> (6-4)/2 = 1.
    half_gap = 16.0 if val_dtype == torch.float8_e4m3fn else 1.0
    bound = scale * half_gap * 1.05 + 1e-2
    assert ((deq - ref).abs() <= bound).all(), (
        f"max err {(deq - ref).abs().max().item()} vs bound {bound.max().item()}"
    )
    assert_scales_match(sf_2d, ref, fmt)
    # no NaN scale bytes (poison) inside the covered region
    assert not torch.isnan(sf_2d[:, : ceil_div(n, vec)]).any()


def test_quant_out_batched():
    torch.manual_seed(0)
    l, m, n, k = 2, 256, 256, 128
    A = torch.randn(l, m, k, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(l, k, n, dtype=torch.bfloat16, device="cuda") / k**0.5
    res = gemm(A, B, out_dtype="mxfp8_e4m3", tuned=False)
    out, out_sf = res.qdata, res.scale
    assert out.shape == (l, m, n) and out_sf.shape[0] == l
    vec = 32
    for li in range(l):
        ref = A[li].float() @ B[li].float()
        sf_2d = unpack_scale_blocked_to_2d(out_sf[li : li + 1], m, n // vec)[0].float()
        deq = out[li].float() * sf_2d.repeat_interleave(vec, -1)
        bound = sf_2d.repeat_interleave(vec, -1) * 16.0 + 1e-2
        assert ((deq - ref).abs() <= bound).all()


@pytest.mark.parametrize("device_scale", [False, True])
def test_quant_out_nvfp4_per_tensor_scale(device_scale):
    """nvfp4 with global (second-level) scale: dequant = out * sf * pts."""
    skip_unsupported("nvfp4")
    torch.manual_seed(0)
    m, n, k, vec = 256, 256, 128, 16
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    B = torch.eye(k, n, dtype=torch.bfloat16, device="cuda")
    ref = A.float() @ B.float()
    pts = (ref.abs().max() / (448.0 * 6.0)).item()
    scale = torch.tensor(pts, device="cuda") if device_scale else pts
    res = gemm(A, B, out_dtype=QuantizedOut("nvfp4", per_tensor_scale=scale), tuned=False)
    assert res.per_tensor_scale is not None and res.per_tensor_scale.item() == pytest.approx(pts)
    q_ref, sf_ref, scale_ref = quant_ref(ref, "nvfp4", norm_const=1.0 / pts)
    sf_2d = unpack_scale_blocked_to_2d(res.scale.unsqueeze(0), m, n // vec)[0]
    assert torch.equal(sf_2d.view(torch.uint8), sf_ref)
    deq = out_values(res.qdata) * sf_2d.float().repeat_interleave(vec, -1) * pts
    bound = sf_2d.float().repeat_interleave(vec, -1) * pts * 1.01 + 1e-3
    assert ((deq - ref).abs() <= bound).all()


def test_quant_out_blockscaled_input():
    """nvfp4 inputs (SFA/SFB) with nvfp4 quantized output — the fc1->fc2 shape."""
    skip_unsupported("nvfp4")
    torch.manual_seed(0)
    m, n, k = 256, 512, 256
    A_hp = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") / k**0.5
    B_hp = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / k**0.5
    opA = BlockScaledOperand.quantize(A_hp, "nvfp4")
    opB = BlockScaledOperand.quantize(B_hp, "nvfp4")
    res = gemm(opA, opB.mT, out_dtype="nvfp4", tuned=False)

    a_deq = dequant_operand(opA.qdata) * unpack_scale_blocked_to_2d(
        opA.scale.unsqueeze(0), m, k // 16
    )[0].float().repeat_interleave(16, -1)
    b_deq = dequant_operand(opB.qdata) * unpack_scale_blocked_to_2d(
        opB.scale.unsqueeze(0), n, k // 16
    )[0].float().repeat_interleave(16, -1)
    ref = a_deq @ b_deq.t()
    sf_2d = unpack_scale_blocked_to_2d(res.scale.unsqueeze(0), m, n // 16)[0].float()
    deq = out_values(res.qdata) * sf_2d.repeat_interleave(16, -1)
    bound = sf_2d.repeat_interleave(16, -1) * 1.01 + 1e-2
    assert ((deq - ref).abs() <= bound).all()


@pytest.mark.skipif(IS_SM120, reason="SM100 epilogue")
def test_epi_tile_n_override_rejects_multiple_nvfp4_atoms():
    from quack.cache import async_compile
    from quack.gemm_interface import _alloc_blockscaled_out

    a = torch.empty(128, 256, dtype=torch.bfloat16, device="cuda")
    b = torch.empty(256, 256, dtype=a.dtype, device=a.device)
    d, sf = _alloc_blockscaled_out((128, 256), BlockScaledFormat.from_name("nvfp4"), a.device)
    cfg = GemmConfig(tile_m=128, tile_n=256, cluster_m=1, pingpong=False)
    with async_compile.suppress_pool(), pytest.raises(ValueError, match="row SFD atom width"):
        linear._gemm(
            a,
            b.T,
            d,
            config=cfg,
            epi_args={"mSFD": sf.unsqueeze(0)},
            post_init_attrs=(("_epi_tile_n_override", 128),),
        )


def test_quant_out_blockscaled_input_mx():
    """mxfp8 blockscaled inputs (real e8m0 SFA/SFB) with mxfp8 quantized
    output. On SM120 this exercises the widened 32-column warp run together
    with real SF operand fragments; the wide row magnitudes make any SF byte
    misplacement (operand or output side) exceed the quantization bound."""
    torch.manual_seed(0)
    m, n, k = 256, 512, 256
    row_a = torch.logspace(-3, 3, m, device="cuda").bfloat16()[:, None]
    row_b = torch.logspace(-2, 2, n, device="cuda").bfloat16()[:, None]
    A_hp = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * row_a / k**0.5
    B_hp = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * row_b / k**0.5
    opA = BlockScaledOperand.quantize(A_hp, "mxfp8_e4m3")
    opB = BlockScaledOperand.quantize(B_hp, "mxfp8_e4m3")
    res = gemm(opA, opB.mT, out_dtype="mxfp8_e4m3", tuned=False)

    a_deq = opA.qdata.float() * unpack_scale_blocked_to_2d(opA.scale.unsqueeze(0), m, k // 32)[
        0
    ].float().repeat_interleave(32, -1)
    b_deq = opB.qdata.float() * unpack_scale_blocked_to_2d(opB.scale.unsqueeze(0), n, k // 32)[
        0
    ].float().repeat_interleave(32, -1)
    ref = a_deq @ b_deq.t()
    sf_2d = unpack_scale_blocked_to_2d(res.scale.unsqueeze(0), m, n // 32)[0].float()
    scale = sf_2d.repeat_interleave(32, -1)
    deq = res.qdata.float() * scale
    assert ((deq - ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all()


def test_quant_out_preallocated():
    torch.manual_seed(0)
    m, n, k = 256, 256, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(k, n, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(m, n, dtype=torch.float8_e4m3fn, device="cuda")
    out_sf = torch.empty(m // 128, n // 128, 32, 4, 4, dtype=torch.float8_e8m0fnu, device="cuda")
    container = BlockScaledOperand.from_parts(out, out_sf, "mxfp8_e4m3")
    res = gemm(A, B, out=container, out_dtype=QuantizedOut("mxfp8"), tuned=False)
    assert res.qdata is out and res.scale is out_sf
    ref = gemm(A, B, out_dtype="mxfp8_e4m3", tuned=False)
    assert torch.equal(out.view(torch.uint8), ref.qdata.view(torch.uint8))
    assert torch.equal(out_sf.view(torch.uint8), ref.scale.view(torch.uint8))
    with pytest.raises(ValueError, match="quant_dim=-2"):
        gemm(A, B, out=container, out_dtype=QuantizedOut("mxfp8", dim=-2), tuned=False)


@pytest.mark.parametrize("k", [0, 128])
def test_preallocated_nvfp4_scale(k):
    """The caller's container and the returned view must decode the same bytes."""
    from quack.gemm_interface import gemm_act

    a = torch.zeros(128, k, device="cuda", dtype=torch.bfloat16)
    b = a.T
    bias = torch.full((128,), 3.0, device=a.device, dtype=a.dtype)
    spec = QuantizedOut("nvfp4", per_tensor_scale=2.0)
    buf = gemm(a, b, out_dtype=spec, tuned=False)
    ref = bias.float().expand(128, 128)
    result = gemm(a, b, bias=bias, out=buf, out_dtype="nvfp4", tuned=False)
    for view in (buf, result):
        torch.testing.assert_close(view.dequantize(torch.float32), ref, rtol=0, atol=0)
        assert view.per_tensor_scale.item() == 2.0

    # The same contract applies to the auxiliary activation store.
    _, post = gemm_act(
        a,
        b,
        bias=bias / 2,
        activation="relu",
        store_preact=False,
        postact_out=buf,
        postact_dtype="nvfp4",
        tuned=False,
    )
    for view in (buf, post):
        torch.testing.assert_close(view.dequantize(torch.float32), ref / 2, rtol=0, atol=0)
    with pytest.raises(ValueError, match="per_tensor_scale"):
        gemm(a, b, out=buf, out_dtype=QuantizedOut("nvfp4", per_tensor_scale=0.5), tuned=False)
    torch.testing.assert_close(buf.dequantize(torch.float32), ref / 2, rtol=0, atol=0)


def test_quant_out_varlen_k():
    """varlen_k with quantized output: (L, m, n) out, per-batch SFD."""
    torch.manual_seed(0)
    m, n = 256, 512
    seqk = [192, 64, 320]
    L = len(seqk)
    cu_k = torch.tensor([0] + list(torch.tensor(seqk).cumsum(0)), dtype=torch.int32, device="cuda")
    total_k = sum(seqk)
    A = (torch.randn(total_k, m, dtype=torch.bfloat16, device="cuda") / 4).T  # m-major
    B = torch.randn(total_k, n, dtype=torch.bfloat16, device="cuda") / 4  # n-major
    res = gemm(A, B, out_dtype="mxfp8_e4m3", cu_seqlens_k=cu_k, tuned=False)
    out, out_sf = res.qdata, res.scale
    assert out.shape == (L, m, n) and out_sf.shape == (L, 2, 4, 32, 4, 4)
    for b in range(L):
        ref = A[:, cu_k[b] : cu_k[b + 1]].float() @ B[cu_k[b] : cu_k[b + 1]].float()
        sf_2d = unpack_scale_blocked_to_2d(out_sf[b : b + 1], m, n // 32)[0].float()
        scale = sf_2d.repeat_interleave(32, -1)
        deq = out[b].float() * scale
        assert ((deq - ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all()


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
def test_quant_out_varlen_m(fmt):
    """varlen_m with quantized output: (total_m, n) out, one M-padded SFD buffer
    with tile-aligned per-batch padding (feeds the next varlen_m blockscaled
    GEMM's A input directly)."""
    skip_unsupported(fmt)
    torch.manual_seed(0)
    n, k = 512, 256
    seqm = [200, 128, 300]  # non-multiples of 128 included
    L = len(seqm)
    val_dtype, _, vec = fmt_props(fmt)
    cu_m = torch.tensor([0] + list(torch.tensor(seqm).cumsum(0)), dtype=torch.int32, device="cuda")
    total_m = sum(seqm)
    A = torch.randn(total_m, k, dtype=torch.bfloat16, device="cuda") / 4
    B = torch.randn(L, k, n, dtype=torch.bfloat16, device="cuda") / 4
    res = gemm(A, B, out_dtype=fmt, cu_seqlens_m=cu_m, tuned=False)
    out, out_sf = res.qdata, res.scale
    exp_rm = ceil_div(total_m, 128) + (L - 1)
    assert out_sf.shape == (1, exp_rm, ceil_div(n, 4 * vec), 32, 4, 4)
    sf_all = unpack_scale_blocked_to_2d(out_sf, exp_rm * 128, n // vec)[0].float()
    half_gap = 16.0 if val_dtype == torch.float8_e4m3fn else 1.0
    for b in range(L):
        lo, hi = cu_m[b].item(), cu_m[b + 1].item()
        ref = A[lo:hi].float() @ B[b].float()
        row0 = (lo // 128 + b) * 128  # tile-aligned padded row offset
        scale = sf_all[row0 : row0 + hi - lo].repeat_interleave(vec, -1)
        deq = out_values(out[lo:hi]) * scale
        bound = scale * half_gap * 1.05 + 1e-2
        if fmt == "nvfp4":
            bound = bound + 6.0 * 2.0**-10  # subnormal e4m3 SF rounding
        assert ((deq - ref).abs() <= bound).all(), f"batch {b}"


def test_quant_out_varlen_m_chain():
    """MoE-style chain: varlen_m bf16 -> nvfp4 quantized out, consumed directly
    as the blockscaled A input of a varlen_m nvfp4 GEMM."""
    skip_unsupported("nvfp4")
    torch.manual_seed(1)
    seqm = [200, 128, 300]
    L = len(seqm)
    cu_m = torch.tensor([0] + list(torch.tensor(seqm).cumsum(0)), dtype=torch.int32, device="cuda")
    total_m = sum(seqm)
    k1, n1, n2 = 256, 512, 256
    A = torch.randn(total_m, k1, dtype=torch.bfloat16, device="cuda") / 4
    W1 = torch.randn(L, k1, n1, dtype=torch.bfloat16, device="cuda") / 4
    x1_op = gemm(A, W1, out_dtype="nvfp4", cu_seqlens_m=cu_m, tuned=False)

    W2 = torch.randn(L, n1, n2, dtype=torch.bfloat16, device="cuda") / 16
    w2_ops = [BlockScaledOperand.quantize(W2[b].t().contiguous(), "nvfp4") for b in range(L)]
    qw2 = torch.stack([op.qdata for op in w2_ops])
    sfw2 = torch.stack([op.scale for op in w2_ops])
    w2_op = BlockScaledOperand.from_parts(qw2, sfw2, "nvfp4")
    out2 = gemm(x1_op, w2_op.mT, out_dtype=torch.bfloat16, cu_seqlens_m=cu_m, tuned=False)

    exp_rm = ceil_div(total_m, 128) + (L - 1)
    sf_all = unpack_scale_blocked_to_2d(x1_op.scale, exp_rm * 128, n1 // 16)[0].float()
    for b in range(L):
        lo, hi = cu_m[b].item(), cu_m[b + 1].item()
        row0 = (lo // 128 + b) * 128
        x1 = dequant_operand(x1_op.qdata[lo:hi]) * sf_all[row0 : row0 + hi - lo].repeat_interleave(
            16, -1
        )
        sfw_2d = unpack_scale_blocked_to_2d(sfw2[b : b + 1], n2, n1 // 16)[0].float()
        w2 = dequant_operand(qw2[b]) * sfw_2d.repeat_interleave(16, -1)
        ref2 = x1 @ w2.t()
        rel = (out2[lo:hi].float() - ref2).abs().max().item() / ref2.abs().max().item()
        assert rel < 0.03, f"batch {b}: {rel}"


def col_quant_ref(x, fmt):
    """Column quantize reference: SF per vec rows of each column.
    Returns (sf_bytes (n, m//vec), scale (m//vec, n))."""
    val_dtype, scale_dtype, vec = fmt_props(fmt)
    dmax = DTYPE_MAX[val_dtype]
    m, n = x.shape
    amax = x.reshape(m // vec, vec, n).abs().amax(1)
    scale = amax / dmax
    if scale_dtype == torch.float8_e8m0fnu:
        mant, e = torch.frexp(scale)
        e = torch.where(mant == 0.5, e - 1, e)
        e = torch.where(scale == 0, torch.full_like(e, -127), e).clamp(-127, 127)
        return (e + 127).to(torch.uint8).T.contiguous(), torch.pow(2.0, e.float())
    sf8 = scale.clamp(max=448.0).to(torch.float8_e4m3fn)
    return sf8.view(torch.uint8).T.contiguous(), sf8.float()


def test_quant_out_col_exact():
    """Column-direction SFD (SF vectors along M, for backward consumers):
    B = identity => SF bytes exact. fp8 values only (fp4 packs along N)."""
    skip_unsupported(col=True)
    torch.manual_seed(0)
    fmt = "mxfp8_e4m3"
    m, n, k = 256, 256, 128
    _, _, vec = fmt_props(fmt)
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    B = torch.eye(k, n, dtype=torch.bfloat16, device="cuda")
    res = gemm(A, B, out_dtype=QuantizedOut(fmt, dim=-2), tuned=False)
    assert res.quant_dim == -2
    ref = A.float() @ B.float()
    sf_ref, scale_ref = col_quant_ref(ref, fmt)
    sf_2d = unpack_scale_blocked_to_2d(res.scale.unsqueeze(0), n, m // vec)[0]
    assert torch.equal(sf_2d.view(torch.uint8), sf_ref)
    scale_mn = sf_2d.float().T.repeat_interleave(vec, 0)
    deq = out_values(res.qdata) * scale_mn
    bound = scale_mn * 16.0 * 1.05 + 1e-2
    assert ((deq - ref).abs() <= bound).all()


def test_transposed_bias_partial_scale_vector():
    """Padded lanes see the broadcast bias, not the cancellation in live rows."""
    skip_unsupported(col=True)
    a = torch.ones(48, 128, device="cuda", dtype=torch.bfloat16)
    b = a.new_full((128, 128), -1 / 128)
    c = a.new_full((48, 128), 2**-20)
    bias = a.new_ones(128)
    result = gemm(
        a,
        b,
        c=c,
        bias=bias,
        out_dtype=QuantizedOut("mxfp8_e4m3", dim=-2, transposed=True),
        tuned=False,
    )
    ref = (a.float() @ b.float() + c.float() + bias.float()).mT.contiguous()
    values, scales, _ = quant_ref(torch.nn.functional.pad(ref, (0, 16)), "mxfp8_e4m3")
    got = unpack_scale_blocked_to_2d(result.scale.unsqueeze(0), 128, 2)[0]
    assert torch.equal(got.view(torch.uint8), scales)
    torch.testing.assert_close(result.qdata.float(), values[:, :48], atol=0, rtol=0)


def test_quant_out_col_random():
    """Column SFD with random B, ragged M (partial stripes) and batching."""
    skip_unsupported(col=True)
    torch.manual_seed(0)
    l, m, n, k = 2, 200, 512, 256
    A = torch.randn(l, m, k, dtype=torch.bfloat16, device="cuda") / 4
    B = torch.randn(l, k, n, dtype=torch.bfloat16, device="cuda") / 4
    res = gemm(A, B, out_dtype=QuantizedOut("mxfp8_e4m3", dim=-2), tuned=False)
    out, out_sf = res.qdata, res.scale
    assert out_sf.shape == (l, n // 128, 2, 32, 4, 4)
    for li in range(l):
        ref = A[li].float() @ B[li].float()
        sf_2d = unpack_scale_blocked_to_2d(out_sf[li : li + 1], n, 8)[0].float()
        scale_mn = sf_2d.T.repeat_interleave(32, 0)[:m]
        deq = out[li].float() * scale_mn
        assert ((deq - ref).abs() <= scale_mn * 16.0 * 1.05 + 1e-2).all()


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
@pytest.mark.parametrize("residual", [False, True])
def test_quant_out_transposed(fmt, residual):
    """Transposed output (dim=-2): D^T as a (N, M) row-quantized operand
    — the swapped-GEMM route through the ordinary row path, giving values
    contiguous along the consumer's K = M. B = identity makes SF bytes and
    values exact against row-quantizing ref^T. fp4 packs along M here, which
    the n-major col path cannot express; for fp8 the SF bytes and values must
    also be bit-identical to the col path's (same amax sets, same cvt)."""
    torch.manual_seed(0)
    m, n, k = 256, 320, 256
    _, _, vec = fmt_props(fmt)
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    B = torch.eye(k, n, dtype=torch.bfloat16, device="cuda")
    kwargs = dict(tuned=False)
    ref = A.float() @ B.float()
    if residual:
        c = torch.randn(m, n, dtype=A.dtype, device=A.device)
        bias = torch.randn(n, dtype=A.dtype, device=A.device)
        kwargs.update(c=c, beta=-0.5, bias=bias)
        ref = ref - 0.5 * c.float() + bias.float()
        row = gemm(A, B, out_dtype=fmt, **kwargs)
        q_row, sf_row, _ = quant_ref(ref, fmt)
        sf = unpack_scale_blocked_to_2d(row.scale.unsqueeze(0), m, ceil_div(n, vec))[0]
        assert torch.equal(sf.view(torch.uint8), sf_row)
        torch.testing.assert_close(out_values(row.qdata), q_row, rtol=0, atol=0)
    res = gemm(A, B, out_dtype=QuantizedOut(fmt, dim=-2, transposed=True), **kwargs)
    assert isinstance(res, BlockScaledOperand) and res.qdata.shape[0] == n
    ref_t = ref.T.contiguous()  # (n, m)
    q_ref, sf_ref, _ = quant_ref(ref_t, fmt)
    sf_2d = unpack_scale_blocked_to_2d(res.scale.unsqueeze(0), n, ceil_div(m, vec))[0]
    assert torch.equal(sf_2d.view(torch.uint8), sf_ref), "SF bytes mismatch"
    torch.testing.assert_close(out_values(res.qdata), q_ref, rtol=0, atol=0)
    if fmt == "mxfp8_e4m3":
        res_col = gemm(A, B, out_dtype=QuantizedOut(fmt, dim=-2), **kwargs)
        assert torch.equal(res.scale.view(torch.uint8), res_col.scale.view(torch.uint8))
        assert torch.equal(
            res.qdata.view(torch.uint8).T.contiguous(), res_col.qdata.view(torch.uint8)
        )


def test_quant_out_16dp_row():
    """tile_m 64 (16dp256b tmem load): row SFD stays bit-exact; the layout-
    derived store width falls back to byte stores (thread slots interleave)."""

    torch.manual_seed(0)
    m, n, k = 256, 256, 128
    A = torch.randn(1, m, k, dtype=torch.bfloat16, device="cuda")
    B = torch.eye(n, k, dtype=torch.bfloat16, device="cuda").unsqueeze(0)
    D = torch.empty(1, m, n, dtype=torch.float8_e4m3fn, device="cuda")
    SFD = torch.full((1, 2, 2, 32, 4, 4), 255, dtype=torch.uint8, device="cuda").view(
        torch.float8_e8m0fnu
    )
    linear._gemm(
        A,
        B.mT,
        D,
        config=GemmConfig(
            tile_m=64, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
        ),
        epi_args={"mSFD": SFD},
    )
    torch.cuda.synchronize()
    ref = A[0].float() @ B[0].float().T
    q_ref, sf_ref, _ = quant_ref(ref, "mxfp8_e4m3")
    sf_2d = unpack_scale_blocked_to_2d(SFD, m, n // 32)[0]
    assert torch.equal(sf_2d.view(torch.uint8), sf_ref)
    torch.testing.assert_close(D[0].float(), q_ref, rtol=0, atol=0)


def test_quant_out_regression_no_sfd():
    """Adding the SFD epi op must not change the plain-output path."""
    torch.manual_seed(0)
    m, n, k = 256, 256, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(k, n, dtype=torch.bfloat16, device="cuda")
    out = gemm(A, B, tuned=False)
    ref = A.float() @ B.float()
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
def test_quant_out_stochastic_rounding(fmt):
    """RS quantized output: SF bytes stay RN/ceil (bit-equal to the RN run);
    values are stochastically rounded through cvt.rs (hw fp8x4/e2m1x4 on
    sm_100a/103a, sw emulation elsewhere) — deterministic per seed,
    seed-sensitive, within one full quantization bin of the reference, and
    unbiased (the seed-average converges to the reference, unlike RN whose
    error is parked at up to half a bin)."""
    from quack.rounding import RoundingMode

    torch.manual_seed(0)
    m, n, k = 256, 256, 256
    device = "cuda"
    val_dtype, _, vec = fmt_props(fmt)
    A = torch.randn(m, k, dtype=torch.bfloat16, device=device) / k**0.25
    B = torch.randn(k, n, dtype=torch.bfloat16, device=device) / k**0.25

    def run_rs(seed):
        return gemm(A, B, out_dtype=fmt, tuned=False, rounding_mode=RoundingMode.RS, sr_seed=seed)

    res_rn = gemm(A, B, out_dtype=fmt, tuned=False)
    res1, res1b, res2 = run_rs(7), run_rs(7), run_rs(8)
    # The SF/rescale path is rounding-mode invariant: bytes bit-equal to RN.
    assert torch.equal(res1.scale.view(torch.uint8), res_rn.scale.view(torch.uint8))
    assert torch.equal(res1.qdata.view(torch.uint8), res1b.qdata.view(torch.uint8))
    assert not torch.equal(res1.qdata.view(torch.uint8), res2.qdata.view(torch.uint8))
    assert not torch.equal(res1.qdata.view(torch.uint8), res_rn.qdata.view(torch.uint8))

    ref = A.float() @ B.float()
    sf_2d = unpack_scale_blocked_to_2d(res1.scale.unsqueeze(0), m, ceil_div(n, vec))[0].float()
    scale = sf_2d.repeat_interleave(vec, -1)[:, :n]
    # SR picks the floor or ceil neighbor: error within one FULL bin gap
    # (RN is within half), in units of the scale.
    full_gap = 32.0 if val_dtype == torch.float8_e4m3fn else 2.0
    bound = scale * full_gap * 1.05 + 1e-2
    deq1 = out_values(res1.qdata) * scale
    assert ((deq1 - ref).abs() <= bound).all(), (
        f"max err {(deq1 - ref).abs().max().item()} vs bound {bound.max().item()}"
    )
    # Unbiasedness: the mean over seeds converges to ref. Normalized by the
    # local bin gap, the mean of n_seeds samples has std <= 0.5/sqrt(n_seeds)
    # ~ 0.055; RN's deterministic error is uniform in [-0.5, 0.5] (mean |err|
    # ~ 0.25), so the thresholds separate the two cleanly. The local gap is
    # bounded below by ulp(q): for e4m3 that's q/8 at the wide end of a
    # binade, for e2m1 the {0.5, 1} gaps; use the reference-magnitude bin.
    n_seeds = 80
    acc = torch.zeros_like(ref)
    for s in range(n_seeds):
        acc += out_values(run_rs(1000 + s).qdata)
    mean_deq = (acc / n_seeds) * scale
    if val_dtype == torch.float8_e4m3fn:
        gap = (2.0 ** torch.floor(torch.log2((ref / scale).abs().clamp(min=2**-6)))) / 8
        gap = gap.clamp(min=2**-9)
    else:
        grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
        idx = torch.searchsorted(grid, (ref / scale).abs().clamp(max=6.0)).clamp(1, 7)
        gap = grid[idx] - grid[idx - 1]
    bias = ((mean_deq - ref) / (gap * scale)).abs()
    assert bias.mean() < 0.12, f"mean bias {bias.mean():.3f} bins (SR should be ~0.045)"
    assert bias.max() < 0.6, f"max bias {bias.max():.3f} bins"


# --- Quantized gated postact (swiglu FC1 fusion) via the minted-mod path ------


@pytest.mark.parametrize(
    "fmt,activation",
    [
        ("mxfp8_e4m3", "swiglu"),
        ("mxfp4", "swiglu"),
        ("nvfp4", "swiglu"),
        ("mxfp8_e4m3", "reglu"),
    ],
)
def test_quant_postact_gated(fmt, activation):
    """gemm + gated activation + quantized postact: SF slots live in acc space
    (one vector of vec postact values = 2*vec acc columns of interleaved gate/up)."""
    skip_unsupported(fmt, aux=True)
    from quack.epilogue.library import gated_quant_mod

    torch.manual_seed(0)
    l, m, N, k = 1, 256, 1024, 256
    n_post = N // 2
    val_dtype, sf_dtype, vec = fmt_props(fmt)
    n_stored = n_post // 2 if val_dtype == torch.float4_e2m1fn_x2 else n_post
    A = torch.randn(l, m, k, dtype=torch.bfloat16, device="cuda") / k**0.25
    B = torch.randn(l, N, k, dtype=torch.bfloat16, device="cuda") / k**0.25
    postact = torch.empty(l, m, n_stored, dtype=val_dtype, device="cuda")
    sf = torch.empty(
        l, ceil_div(m, 128), ceil_div(n_post, 4 * vec), 32, 4, 4, dtype=sf_dtype, device="cuda"
    )
    mod = gated_quant_mod(activation)
    cfg = GemmConfig(
        tile_m=128, tile_n=256, cluster_m=1, pingpong=False, is_dynamic_persistent=False
    )
    # A short scale tensor silently truncates stores. Validate the gated
    # logical width, not the GEMM width or the number of packed bytes.
    with pytest.raises(ValueError, match="postact_sf shape"):
        mod(A, B.mT, out={"postact": postact}, config=cfg, store_d=False, postact_sf=sf[:, :, :-1])
    mod(A, B.mT, out={"postact": postact}, config=cfg, store_d=False, postact_sf=sf)
    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    act = {"swiglu": torch.nn.functional.silu, "reglu": torch.relu}[activation]
    post_ref = act(x[..., 0::2]) * x[..., 1::2]
    sf_2d = unpack_scale_blocked_to_2d(sf, m, n_post // vec).float()
    scale = sf_2d.repeat_interleave(vec, -1)
    deq = out_values(postact[0]) * scale
    half_gap = 16.0 if val_dtype == torch.float8_e4m3fn else 1.0
    bound = scale * half_gap * 1.05 + 1e-2
    if fmt == "nvfp4":
        bound = bound + 6.0 * 2.0**-10  # subnormal e4m3 SF rounding
    assert ((deq - post_ref[0]).abs() <= bound).all(), (
        f"max err {(deq - post_ref[0]).abs().max().item()}"
    )
    assert_scales_match(sf_2d[0], post_ref[0], fmt)

    if not IS_SM120 and fmt == "nvfp4":
        wide = torch.empty_like(postact)
        wide_sf = torch.empty_like(sf)
        wide.view(torch.uint8).fill_(0xFF)
        wide_sf.view(torch.uint8).fill_(0xFF)
        mod._gemm(
            A,
            B.mT,
            None,
            config=cfg,
            epi_args={"postact": wide, "postact_sf": wide_sf},
            post_init_attrs=(("_epi_tile_n_override", 128),),
        )
        assert torch.equal(wide.view(torch.uint8), postact.view(torch.uint8))
        assert torch.equal(wide_sf.view(torch.uint8), sf.view(torch.uint8))


def test_quant_postact_nvfp4_norm_const():
    """nvfp4 postact with the per-tensor second level folded via sfd_norm_const."""
    skip_unsupported("nvfp4", aux=True)
    from quack.epilogue.library import swiglu_quant_mod

    torch.manual_seed(0)
    l, m, N, k = 1, 256, 1024, 256
    n_post = N // 2
    A = torch.randn(l, m, k, dtype=torch.bfloat16, device="cuda") / k**0.25
    B = torch.randn(l, N, k, dtype=torch.bfloat16, device="cuda") / k**0.25
    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    post_ref = (torch.nn.functional.silu(x[..., 0::2]) * x[..., 1::2])[0]
    pts = (post_ref.abs().max() / (448.0 * 6.0)).item()
    postact = torch.empty(l, m, n_post // 2, dtype=torch.float4_e2m1fn_x2, device="cuda")
    sf = torch.empty(
        l,
        ceil_div(m, 128),
        ceil_div(n_post, 64),
        32,
        4,
        4,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    swiglu_quant_mod(
        A,
        B.mT,
        out={"postact": postact},
        config=GemmConfig(
            tile_m=128, tile_n=256, cluster_m=1, pingpong=False, is_dynamic_persistent=False
        ),
        store_d=False,
        postact_sf=sf,
        sfd_norm_const=1.0 / pts,
    )
    sf_2d = unpack_scale_blocked_to_2d(sf, m, n_post // 16).float()
    scale = sf_2d.repeat_interleave(16, -1) * pts
    deq = out_values(postact[0]) * scale
    bound = scale * 1.05 + 1e-3
    assert ((deq - post_ref).abs() <= bound).all()


def test_quant_out_b_n_major():
    """N-major fp8 B must give bit-identical quantized values and SF bytes to K-major
    B. On SM120 the vec-32 mxfp8 SFD output widens the warp's N run to 32 columns, so
    the N-major B copy issues two 16-column ldmatrix atoms per warp
    (GemmSm120._nmajor_b_tiled_copy, _retile_b)."""
    m, n, k = 256, 320, 512

    def quantized(rows, seed):
        torch.manual_seed(seed)
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
        return BlockScaledOperand.quantize(x, "mxfp8_e4m3")

    A, W = quantized(m, 0), quantized(n, 1)
    W_n_major = BlockScaledOperand.from_parts(
        W.qdata.t().contiguous(), W.scale, W.format, quant_dim=-2
    )
    out_kmaj = gemm(A, W.mT, out_dtype="mxfp8_e4m3", tuned=False)
    out = gemm(A, W_n_major, out_dtype="mxfp8_e4m3", tuned=False)
    assert torch.equal(out.qdata.view(torch.uint8), out_kmaj.qdata.view(torch.uint8)), (
        "n-major quantized values != k-major"
    )
    assert torch.equal(out.scale.view(torch.uint8), out_kmaj.scale.view(torch.uint8)), (
        "n-major SF bytes != k-major"
    )


# Every blockscaled-legal CTA tile_n (multiples of 64 in [64, 256]); SM120
# also exercises tile_n=160 on dense inputs (row MX cross-warp sExch path).
# 192 does not cover whole 128-column SF atoms AND crosses an atom boundary
# from a mid-atom origin (every odd N tile).
TILE_N_VALS = [64, 128, 192, 256]
TILE_N_VALS_DENSE = [64, 128, 160, 192, 256] if IS_SM120 else TILE_N_VALS
# SM120 has no TMA multicast, so its GEMM only takes cluster shape (1, 1, 1).
TILE_M_CLUSTER_VALS = [(128, 1)] if IS_SM120 else [(128, 1), (256, 2)]


@pytest.fixture(scope="module")
def tile_n_exact_data():
    """Shared exact-identity inputs and PyTorch references for tile_n sweeps.

    m=256, n=k=1536 is divisible by 64, 128, 192, and 256 (8 tiles at tile_n=192,
    so odd tiles start mid-atom) and exercises odd + partial-last tiles at SM120's
    tile_n=160. Kept pure-PyTorch so pytest's --async-compile fans out every
    tile config in parallel without deferring fixture setup.
    """
    torch.manual_seed(0)
    m, n, k = 256, 1536, 1536
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    # Scale alternating 32-col blocks so MXFP8 SF bytes alternate between <0x80
    # and >=0x80, catching any sign-extension bug in packed u8 -> u16/u32 stores.
    blk_scale = torch.where((torch.arange(k, device="cuda") // 32) % 2 == 0, 512.0, 1.0).to(
        torch.bfloat16
    )
    A = A * blk_scale
    B = torch.eye(k, n, dtype=torch.bfloat16, device="cuda")
    ref = A.float()  # A @ eye == A exactly
    row_refs = {fmt: quant_ref(ref, fmt)[:2] for fmt in ("mxfp8_e4m3", "mxfp4", "nvfp4")}
    sf_mx = row_refs["mxfp8_e4m3"][1]
    assert (sf_mx >= 0x80).any() and (sf_mx < 0x80).any()
    q_col_t, sf_col_ref, _ = quant_ref(ref.T.contiguous(), "mxfp8_e4m3")
    col_ref = (q_col_t.T.contiguous(), sf_col_ref)
    post = ref[:, 0::2].relu() * ref[:, 1::2]
    gated_refs = {fmt: quant_ref(post, fmt)[:2] for fmt in ("mxfp8_e4m3", "nvfp4")}
    return A, B, row_refs, col_ref, gated_refs


@pytest.mark.parametrize("tile_n", TILE_N_VALS_DENSE)
@pytest.mark.parametrize("tile_m,cluster_m", TILE_M_CLUSTER_VALS)
def test_quant_out_col_exact_tile_n(tile_n_exact_data, tile_n, tile_m, cluster_m):
    """Column-direction SFD (dim=-2): SF bytes must not depend on
    the CTA tile. Regression: with tile_n=192, bytes of columns past a
    128-column atom boundary wrapped into the previous atom."""
    skip_unsupported(col=True)
    from quack.gemm_config import GemmConfig
    from quack.gemm_interface import linear

    A, B, _, (q_ref, sf_ref), _ = tile_n_exact_data
    m, n = A.shape[0], B.shape[1]
    out = torch.full((m, n), 0x55, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    sf = torch.full(
        (1, ceil_div(n, 128), ceil_div(m, 128), 32, 4, 4), 0x55, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e8m0fnu)
    cfg = GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=False,
    )
    linear(A, B, out={"D": out}, mSFDCol=sf, config=cfg)
    sf_2d = unpack_scale_blocked_to_2d(sf, n, m // 32)[0]
    bad = (sf_2d.view(torch.uint8) != sf_ref).sum().item()
    assert bad == 0, f"tile_n={tile_n}: {bad} of {sf_ref.numel()} SF bytes wrong"
    torch.testing.assert_close(out.float(), q_ref, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("tile_n", TILE_N_VALS_DENSE)
@pytest.mark.parametrize("tile_m,cluster_m", TILE_M_CLUSTER_VALS)
def test_quant_out_exact_tile_n(tile_n_exact_data, fmt, tile_n, tile_m, cluster_m):
    """SF bytes and values must not depend on the CTA tile. Regression: with
    tile_n=192 the mxfp8 / mxfp4 SF slots past an atom boundary wrapped into
    the previous atom (wrong rows), leaving their own bytes unwritten."""
    skip_unsupported(fmt)
    from quack.gemm_config import GemmConfig
    from quack.gemm_interface import _alloc_blockscaled_out, linear

    A, B, row_refs, _, _ = tile_n_exact_data
    q_ref, sf_ref = row_refs[fmt]
    m, n = A.shape[0], B.shape[1]
    _, _, vec = fmt_props(fmt)
    out, sfd = _alloc_blockscaled_out((m, n), BlockScaledFormat.from_name(fmt), "cuda")
    out.view(torch.uint8).fill_(0x55)
    sfd.view(torch.uint8).fill_(0x55)  # a slot the kernel skips stays visible
    config = GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=False,
    )
    linear(A, B, out={"D": out}, mSFD=sfd.unsqueeze(0), config=config)
    sf_2d = unpack_scale_blocked_to_2d(sfd.unsqueeze(0), m, ceil_div(n, vec))[0]
    assert torch.equal(sf_2d.view(torch.uint8), sf_ref), "SF bytes mismatch"
    torch.testing.assert_close(out_values(out), q_ref, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
@pytest.mark.parametrize("tile_n", TILE_N_VALS)
@pytest.mark.parametrize("tile_m,cluster_m", TILE_M_CLUSTER_VALS)
def test_quant_postact_gated_tile_n(tile_n_exact_data, fmt, tile_n, tile_m, cluster_m):
    """Gated (aux-target) quantized postact for every tile_n: the SF atom
    covers 2x the acc columns here, so fractional-atom tiles cross atoms at
    tile_n=192 for both MXFP8 (256-col atoms) and NVFP4 (128-col atoms)."""
    skip_unsupported(fmt, aux=True)
    from quack.epilogue.library import gated_quant_mod

    A, B, _, _, gated_refs = tile_n_exact_data
    q_ref, sf_ref = gated_refs[fmt]
    m, N = A.shape[0], B.shape[1]
    n_post = N // 2
    val_dtype, sf_dtype, vec = fmt_props(fmt)
    n_stored = n_post // 2 if val_dtype == torch.float4_e2m1fn_x2 else n_post
    postact = torch.full((1, m, n_stored), 0x55, dtype=torch.uint8, device="cuda").view(val_dtype)
    sf = torch.full(
        (1, ceil_div(m, 128), ceil_div(n_post, 4 * vec), 32, 4, 4),
        0x55,
        dtype=torch.uint8,
        device="cuda",
    ).view(sf_dtype)
    gated_quant_mod("reglu")(
        A.unsqueeze(0),
        B.unsqueeze(0).mT,
        out={"postact": postact},
        config=GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            cluster_m=cluster_m,
            pingpong=False,
            is_dynamic_persistent=False,
        ),
        store_d=False,
        postact_sf=sf,
    )
    sf_2d = unpack_scale_blocked_to_2d(sf, m, n_post // vec)[0]
    assert torch.equal(sf_2d.view(torch.uint8), sf_ref), "SF bytes mismatch"
    torch.testing.assert_close(out_values(postact[0]), q_ref, rtol=0, atol=0)


@pytest.mark.parametrize("n", [208, 448])
def test_quant_out_tile_n_192_ragged_n(n):
    """Ragged N (partial last SF atom) with tile_n=192: odd N-tile starts
    mid-atom and must stop at the padded SF extent without OOB or skipped slots."""
    from quack.gemm_config import GemmConfig
    from quack.gemm_interface import _alloc_blockscaled_out, linear

    torch.manual_seed(0)
    fmt = "mxfp8_e4m3"
    m, k = 256, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") / k**0.25
    B = torch.randn(k, n, dtype=torch.bfloat16, device="cuda") / k**0.25
    out, sfd = _alloc_blockscaled_out((m, n), BlockScaledFormat.from_name(fmt), "cuda")
    sfd.view(torch.uint8).fill_(0x55)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=192,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=False,
    )
    linear(A, B, out={"D": out}, mSFD=sfd.unsqueeze(0), config=cfg)
    ref = A.float() @ B.float()
    sf_2d = unpack_scale_blocked_to_2d(sfd.unsqueeze(0), m, ceil_div(n, 32))[0].float()
    scale = sf_2d.repeat_interleave(32, -1)[:, :n]
    deq = out.float() * scale
    assert ((deq - ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all()
    assert_scales_match(sf_2d, ref, fmt)


def test_quant_out_16dp_tile_n_192():
    """tile_m=64 (16dp256b) + tile_n=192: fractional SF atoms along both M and N."""

    torch.manual_seed(0)
    m, n, k = 256, 576, 576
    A = torch.randn(1, m, k, dtype=torch.bfloat16, device="cuda")
    B = torch.eye(n, k, dtype=torch.bfloat16, device="cuda").unsqueeze(0)
    D = torch.empty(1, m, n, dtype=torch.float8_e4m3fn, device="cuda")
    SFD = torch.full(
        (1, ceil_div(m, 128), ceil_div(n, 128), 32, 4, 4), 0x55, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e8m0fnu)
    linear._gemm(
        A,
        B.mT,
        D,
        config=GemmConfig(
            tile_m=64, tile_n=192, cluster_m=1, pingpong=False, is_dynamic_persistent=False
        ),
        epi_args={"mSFD": SFD},
    )
    torch.cuda.synchronize()
    ref = A[0].float() @ B[0].float().T
    q_ref, sf_ref, _ = quant_ref(ref, "mxfp8_e4m3")
    sf_2d = unpack_scale_blocked_to_2d(SFD, m, n // 32)[0]
    assert torch.equal(sf_2d.view(torch.uint8), sf_ref)
    torch.testing.assert_close(D[0].float(), q_ref, rtol=0, atol=0)


def test_quant_out_varlen_m_tile_n_192():
    """varlen_m with tile_n=192: offset_batch_SFA composed with epi-tiled SFD."""
    from quack.gemm_config import GemmConfig
    from quack.gemm_interface import linear

    torch.manual_seed(0)
    fmt = "mxfp8_e4m3"
    n, k = 576, 256
    seqm = [200, 128, 300]
    L = len(seqm)
    cu_m = torch.tensor([0] + list(torch.tensor(seqm).cumsum(0)), dtype=torch.int32, device="cuda")
    total_m = sum(seqm)
    A = torch.randn(total_m, k, dtype=torch.bfloat16, device="cuda") / 4
    B = torch.randn(L, k, n, dtype=torch.bfloat16, device="cuda") / 4
    exp_rm = ceil_div(total_m, 128) + (L - 1)
    out = torch.empty(total_m, n, dtype=torch.float8_e4m3fn, device="cuda")
    sfd = torch.full(
        (1, exp_rm, ceil_div(n, 128), 32, 4, 4), 0x55, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e8m0fnu)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=192,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=False,
    )
    linear(A, B, out={"D": out}, cu_seqlens_m=cu_m, mSFD=sfd, config=cfg)
    sf_all = unpack_scale_blocked_to_2d(sfd, exp_rm * 128, n // 32)[0].float()
    for b in range(L):
        lo, hi = cu_m[b].item(), cu_m[b + 1].item()
        ref = A[lo:hi].float() @ B[b].float()
        row0 = (lo // 128 + b) * 128
        scale = sf_all[row0 : row0 + hi - lo].repeat_interleave(32, -1)
        deq = out[lo:hi].float() * scale
        assert ((deq - ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all(), f"batch {b}"
        assert_scales_match(sf_all[row0 : row0 + hi - lo], ref, fmt)


def test_quant_out_blockscaled_input_tile_n_192():
    """mxfp8 blockscaled inputs (SFA/SFB) + mxfp8 quantized out (SFD) at tile_n=192."""
    if IS_SM120:
        pytest.skip("SM120 blockscaled inputs require tile_n in {128, 256}")
    from quack.gemm_config import GemmConfig
    from quack.gemm_interface import _alloc_blockscaled_out, linear

    torch.manual_seed(0)
    fmt = "mxfp8_e4m3"
    m, n, k = 256, 768, 256
    A_hp = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") / k**0.5
    B_hp = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / k**0.5
    opA = BlockScaledOperand.quantize(A_hp, fmt)
    opB = BlockScaledOperand.quantize(B_hp, fmt)
    out, sfd = _alloc_blockscaled_out((m, n), BlockScaledFormat.from_name(fmt), "cuda")
    sfd.view(torch.uint8).fill_(0x55)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=192,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=False,
    )
    linear(opA, opB.mT, out={"D": out}, mSFD=sfd.unsqueeze(0), config=cfg)
    a_deq = opA.qdata.float() * unpack_scale_blocked_to_2d(opA.scale.unsqueeze(0), m, k // 32)[
        0
    ].float().repeat_interleave(32, -1)
    b_deq = opB.qdata.float() * unpack_scale_blocked_to_2d(opB.scale.unsqueeze(0), n, k // 32)[
        0
    ].float().repeat_interleave(32, -1)
    ref = a_deq @ b_deq.t()
    sf_2d = unpack_scale_blocked_to_2d(sfd.unsqueeze(0), m, n // 32)[0].float()
    scale = sf_2d.repeat_interleave(32, -1)
    deq = out.float() * scale
    assert ((deq - ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all()
    assert_scales_match(sf_2d, ref, fmt)


@pytest.mark.parametrize("direction", ["row", "col"])
def test_quant_out_batched_pitched_sf_tile_n_192(direction):
    """Batched + pitched (non-contiguous outer strides) SF view with ragged M/N
    at tile_n=192, verifying guard atoms outside the view stay untouched."""
    from quack.gemm_config import GemmConfig
    from quack.gemm_interface import linear

    torch.manual_seed(0)
    fmt = "mxfp8_e4m3"
    L, m, n, k = 2, 200, 448, 128
    A = torch.randn(L, m, k, dtype=torch.bfloat16, device="cuda") / k**0.25
    B = torch.randn(L, k, n, dtype=torch.bfloat16, device="cuda") / k**0.25
    out = torch.full((L, m, n), 0x55, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    if direction == "row":
        rm, rk = ceil_div(m, 128), ceil_div(n, 128)
    else:
        rm, rk = ceil_div(n, 128), ceil_div(m, 128)
    # Allocate +1 guard atom along both outer SF dims so outer strides are pitched.
    sf_backing = torch.full(
        (L, rm + 1, rk + 1, 32, 4, 4), 0x55, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e8m0fnu)
    sf_view = sf_backing[:, :rm, :rk]
    cfg = GemmConfig(
        tile_m=128,
        tile_n=192,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=False,
    )
    name = "mSFD" if direction == "row" else "mSFDCol"
    with pytest.raises(ValueError, match="non-overlapping"):
        linear.plan(A, B, out={"D": out}, config=cfg, **{name: sf_view[:1].expand_as(sf_view)})
    linear(A, B, out={"D": out}, config=cfg, **{name: sf_view})
    # Guard atoms outside the sliced view must remain untouched.
    assert (sf_backing[:, rm:, :].view(torch.uint8) == 0x55).all(), "row guard atom clobbered"
    assert (sf_backing[:, :, rk:].view(torch.uint8) == 0x55).all(), "col guard atom clobbered"
    for li in range(L):
        ref = A[li].float() @ B[li].float()
        if direction == "row":
            sf_2d = unpack_scale_blocked_to_2d(sf_view[li : li + 1], m, ceil_div(n, 32))[0].float()
            scale = sf_2d.repeat_interleave(32, -1)[:, :n]
            deq = out[li].float() * scale
            assert ((deq - ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all(), f"batch {li}"
            assert_scales_match(sf_2d, ref, fmt)
        else:
            sf_2d = unpack_scale_blocked_to_2d(sf_view[li : li + 1], n, ceil_div(m, 32))[0].float()
            scale = sf_2d.T.repeat_interleave(32, 0)[:m]
            deq = out[li].float() * scale
            assert ((deq - ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all(), f"batch {li}"
            assert_scales_match(sf_2d, ref.T, fmt)


@pytest.mark.long_running
@pytest.mark.parametrize("mode", ["mxfp8", "dense_fp8_b_n_major"])
def test_swiglu_quant_mod_gemm_tuned(mode):
    """Issue #196 regression (M=2000, K=512, H=256):
    - mxfp8: BlockScaledOperand inputs via swiglu_quant_mod.
    - dense_fp8_b_n_major: dense FP8 with default b_kn=False and square qw.mT
      (stride=(1, 512) -> N-major B), which previously hit the 64-bit ldmatrix
      alignment ICE on SM120."""
    from quack.epilogue.library import swiglu_quant_mod

    M, K, H = 2000, 512, 256
    fmt = "mxfp8_e4m3"
    g = torch.Generator(device="cuda").manual_seed(0)
    a_hp = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=g) * K**-0.25
    w_hp = torch.randn(2 * H, K, device="cuda", dtype=torch.bfloat16, generator=g) * K**-0.25

    postact = torch.empty(M, H, device="cuda", dtype=torch.float8_e4m3fn)
    postact_sf = torch.empty(
        1, ceil_div(M, 128), ceil_div(H, 128), 32, 4, 4, dtype=torch.float8_e8m0fnu, device="cuda"
    )
    if mode == "mxfp8":
        A = BlockScaledOperand.quantize(a_hp, fmt)
        W = BlockScaledOperand.quantize(w_hp, fmt)
        swiglu_quant_mod(A, W.mT, store_d=False, out={"postact": postact}, postact_sf=postact_sf)
        pre_ref = A.dequantize(torch.float32) @ W.dequantize(torch.float32).T
    else:
        qa = a_hp.to(torch.float8_e4m3fn)
        qw = w_hp.to(torch.float8_e4m3fn)
        # Logical (K,N) row-major B is the same N-major input as kernel-native qw.mT.
        swiglu_quant_mod(qa, qw, store_d=False, out={"postact": postact}, postact_sf=postact_sf)
        pre_ref = qa.float() @ qw.mT.float().T

    post_ref = torch.nn.functional.silu(pre_ref[..., 0::2]) * pre_ref[..., 1::2]
    sf_2d = unpack_scale_blocked_to_2d(postact_sf, M, H // 32)[0].float()
    scale = sf_2d.repeat_interleave(32, -1)
    deq = postact.float() * scale
    assert ((deq - post_ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all()
    assert_scales_match(sf_2d, post_ref, fmt)


def _assert_quant_matches_ref(res: BlockScaledOperand, ref: torch.Tensor, fmt: str = "mxfp8_e4m3"):
    """Verify quantized output scales and per-element dequantization error."""
    _, _, vec = fmt_props(fmt)
    m, n = ref.shape
    deq = res.dequantize(torch.float32)
    if res.quant_dim == -1:
        sf_2d = unpack_scale_blocked_to_2d(res.scale.unsqueeze(0), m, ceil_div(n, vec))[0].float()
        scale = sf_2d.repeat_interleave(vec, -1)[:, :n]
        if res.per_tensor_scale is not None:
            scale = scale * res.per_tensor_scale.float()
        if fmt == "mxfp8_e4m3":
            assert ((deq - ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all()
            assert_scales_match(sf_2d, ref, fmt)
        else:
            # FP4 step at max (6.0) is 2.0 (half-step 1.0); allow slight gemm rounding.
            assert ((deq - ref).abs() <= scale * 1.15 + 2e-2).all()
    else:
        sf_2d = unpack_scale_blocked_to_2d(res.scale.unsqueeze(0), n, ceil_div(m, vec))[0].float()
        scale = sf_2d.T.repeat_interleave(vec, 0)[:m]
        assert ((deq - ref).abs() <= scale * 16.0 * 1.05 + 1e-2).all()
        assert_scales_match(sf_2d, ref.T, fmt)


@pytest.mark.parametrize("qdim", [-1, -2])
@pytest.mark.parametrize("mode", [SplitKMode.SERIAL, SplitKMode.PARALLEL])
def test_quant_out_split_k(qdim, mode):
    """SFD and SFDCol compose with SERIAL and PARALLEL split_k (and reject SEPARATE)."""
    torch.manual_seed(0)
    m, n, k = 128, 256, 1024
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * k**-0.5
    B = torch.randn(k, n, dtype=torch.bfloat16, device="cuda") * k**-0.5
    ref = A.float() @ B.float()
    res = gemm(
        A,
        B,
        out_dtype=QuantizedOut("mxfp8_e4m3", dim=qdim),
        split_k=2,
        split_k_mode=mode,
        tuned=False,
    )
    _assert_quant_matches_ref(res, ref, "mxfp8_e4m3")
    if qdim == -1 and mode == SplitKMode.SERIAL:
        with pytest.raises(ValueError, match="SEPARATE"):
            gemm(
                A,
                B,
                out_dtype="mxfp8_e4m3",
                split_k=2,
                split_k_mode=SplitKMode.SEPARATE,
                tuned=False,
            )


@pytest.mark.parametrize("qdim", [-1, -2])
@pytest.mark.parametrize("with_bias", [False, True])
def test_quant_out_empty_k(qdim, with_bias):
    """K == 0 quantized output populates zeros (or quantized bias) instead of asserting."""
    m, n = 128, 256
    A = torch.empty(m, 0, dtype=torch.bfloat16, device="cuda")
    B = torch.empty(0, n, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") if with_bias else None
    res = gemm(A, B, bias=bias, out_dtype=QuantizedOut("mxfp8_e4m3", dim=qdim), tuned=False)
    assert isinstance(res, BlockScaledOperand) and res.quant_dim == qdim
    expected = bias.float().expand(m, n) if with_bias else torch.zeros(m, n, device="cuda")
    if with_bias:
        _assert_quant_matches_ref(res, expected, "mxfp8_e4m3")
    else:
        assert (res.dequantize(torch.float32) == 0).all()


@pytest.mark.parametrize("qdim", [-1, -2])
def test_quant_out_empty_k_ragged(qdim):
    """Bias must not leak between sequences that share a partial 128-row stripe."""
    cu = torch.tensor([0, 33, 33, 159], device="cuda", dtype=torch.int32)
    bias = torch.tensor([1.0, 0.0, 64.0], device="cuda")[:, None].expand(-1, 128).contiguous()
    a = torch.empty(159, 0, dtype=torch.bfloat16, device="cuda")
    b = torch.empty(3, 0, 128, dtype=a.dtype, device="cuda")
    spec = QuantizedOut("mxfp8", dim=qdim)
    res = gemm(a, b, cu_seqlens_m=cu, bias=bias, out_dtype=spec, tuned=False)
    for i, lo, hi in [(0, 0, 33), (2, 33, 159)]:
        ref = bias[i].expand(hi - lo, -1)
        if qdim == -1:
            sf = res.scale[0, i : i + 1]
        else:
            sf = res.scale[0, :, i : i + 1]
        part = BlockScaledOperand.from_parts(res.qdata[lo:hi], sf, "mxfp8", quant_dim=qdim)
        torch.testing.assert_close(part.dequantize(torch.float32), ref, atol=0, rtol=0)


@pytest.mark.parametrize("k", [0, 128])
def test_quant_out_concat_bias_transposed(k):
    from quack.gemm_interface import gemm_act

    a = torch.zeros(128, k, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros(256, k, device=a.device, dtype=a.dtype).T
    bias = torch.tensor([1.0, 4.0], device=a.device, dtype=a.dtype).repeat_interleave(128)
    spec = QuantizedOut("mxfp8", dim=-2, transposed=True)
    result = gemm(a, b, bias=bias, concat_layout=("bias",), out_dtype=spec, tuned=False)
    expected = bias.float().view(2, 128).T.reshape(256, 1).expand(256, 128)
    torch.testing.assert_close(result.dequantize(torch.float32), expected, atol=0, rtol=0)

    with pytest.raises(ValueError, match="quantized output does not support concat_layout"):
        gemm(a, b, out_dtype="mxfp8", concat_layout=("out",), tuned=False)
    with pytest.raises(ValueError, match="quantized epilogue output 'mAuxOut'"):
        gemm_act(
            a, b, activation="relu", postact_dtype="mxfp8", concat_layout=("mAuxOut",), tuned=False
        )


def test_compiled_empty_k_preallocated_transpose():
    """Interleave batched bias before broadcasting it down the transposed output."""

    @torch.compile(fullgraph=True)
    def run(a, b, bias, buf):
        return gemm(
            a,
            b,
            bias=bias,
            concat_layout=("bias",),
            out=buf,
            out_dtype=QuantizedOut("nvfp4", dim=-2, transposed=True),
            tuned=False,
        )

    a = torch.empty(2, 128, 0, device="cuda", dtype=torch.bfloat16)
    b = torch.empty(2, 0, 256, device=a.device, dtype=a.dtype)
    bias = torch.tensor([[3.0, 1.5], [-1.5, 6.0]], device=a.device).repeat_interleave(128, -1)
    expected = bias.view(2, 2, 128).mT.reshape(2, 256, 1).expand(2, 256, 128)
    for scale in (0.5, 2.0):
        buf = gemm(
            a, b, out_dtype=QuantizedOut("nvfp4", dim=-2, transposed=True, per_tensor_scale=scale)
        )
        result = run(a, b, bias, buf)
        for view in (buf, result):
            torch.testing.assert_close(view.dequantize(torch.float32), expected, atol=0, rtol=0)
            assert view.per_tensor_scale.item() == scale


def test_quantized_out_compiled_dual_store():
    """The spec is host metadata, but the NVFP4 scale must remain a live graph input."""
    from quack.blockscaled import MXFP8_E4M3
    from quack.gemm_interface import gemm_act

    post_spec = QuantizedOut(MXFP8_E4M3, dim=-2)

    @torch.compile(fullgraph=True)
    def run(a, b, scale):
        return gemm_act(
            a,
            b,
            activation="relu",
            tuned=False,
            out_dtype=QuantizedOut("nvfp4", per_tensor_scale=scale),
            postact_dtype=post_spec,
        )

    torch.manual_seed(0)
    a = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.eye(256, device="cuda", dtype=a.dtype)
    for scale in (0.5, 2.0):
        pre, post = run(a, b, torch.tensor([scale], device=a.device))
        assert pre.per_tensor_scale.item() == scale and post.quant_dim == -2
        q, sf, _ = quant_ref(a.float(), "nvfp4", norm_const=1.0 / scale)
        actual = unpack_scale_blocked_to_2d(pre.scale.unsqueeze(0), 128, 16)[0]
        assert torch.equal(actual.view(torch.uint8), sf)
        torch.testing.assert_close(out_values(pre.qdata), q, rtol=0, atol=0)
        _assert_quant_matches_ref(post, a.float().relu())


def test_quant_out_wrappers():
    """Quantized outputs on gemm_add, gemm_act (row + col aux, gated & non-gated),
    gemm_norm_act, and gemm_rms."""
    from quack.gemm_interface import gemm_act, gemm_add, gemm_norm_act, gemm_rms

    torch.manual_seed(0)
    m, n, k = 128, 256, 256
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * k**-0.5
    B = torch.randn(k, n, dtype=torch.bfloat16, device="cuda") * k**-0.5
    C = torch.randn(m, n, dtype=torch.bfloat16, device="cuda") * 0.1
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1
    d_ab = A.float() @ B.float()

    # gemm_add: row and transposed storage with bias
    ra = gemm_add(A, B, C, bias=bias, out_dtype="mxfp8_e4m3", tuned=False)
    ref_add = d_ab + C.float() + bias.float()
    _assert_quant_matches_ref(ra, ref_add, "mxfp8_e4m3")
    rat = gemm_add(
        A,
        B,
        C,
        bias=bias,
        out_dtype=QuantizedOut("mxfp8_e4m3", dim=-2, transposed=True),
        tuned=False,
    )
    _assert_quant_matches_ref(rat, ref_add.T.contiguous(), "mxfp8_e4m3")

    # gemm_act: gated row + col (B3), plus non-gated dual quant with independent pts
    _, post_g = gemm_act(
        A, B, activation="swiglu", store_preact=False, postact_dtype="mxfp8_e4m3", tuned=False
    )
    _, post_gc = gemm_act(
        A,
        B,
        activation="swiglu",
        store_preact=False,
        postact_dtype=QuantizedOut("mxfp8_e4m3", dim=-2),
        tuned=False,
    )
    ref_swiglu = torch.nn.functional.silu(d_ab[:, ::2]) * d_ab[:, 1::2]
    _assert_quant_matches_ref(post_g, ref_swiglu, "mxfp8_e4m3")
    _assert_quant_matches_ref(post_gc, ref_swiglu, "mxfp8_e4m3")

    pre_q, post_q = gemm_act(
        A,
        B,
        activation="silu",
        out_dtype="mxfp8_e4m3",
        postact_dtype=QuantizedOut("nvfp4", per_tensor_scale=0.5),
        tuned=False,
    )
    ref_silu = torch.nn.functional.silu(d_ab)
    _assert_quant_matches_ref(pre_q, d_ab, "mxfp8_e4m3")
    _assert_quant_matches_ref(post_q, ref_silu, "nvfp4")

    # gemm_norm_act: col aux quant
    rstd = torch.full((m,), 0.5, dtype=torch.float32, device="cuda")
    _, pn = gemm_norm_act(
        A,
        B,
        rstd=rstd,
        activation="relu",
        postact_dtype=QuantizedOut("mxfp8_e4m3", dim=-2),
        tuned=False,
    )
    ref_na = torch.relu(d_ab * 0.5)
    _assert_quant_matches_ref(pn, ref_na, "mxfp8_e4m3")

    # gemm_rms: quantized D_out
    w_rms = torch.full((n,), 1.5, dtype=torch.bfloat16, device="cuda")
    d_rms, rstd_out = gemm_rms(A, B, norm_weight=w_rms, out_dtype="mxfp8_e4m3", tuned=False)
    ref_rms = d_ab * 1.5
    _assert_quant_matches_ref(d_rms, ref_rms, "mxfp8_e4m3")
    ref_rstd = torch.rsqrt(d_ab.square().mean(dim=-1) + 1e-6)
    torch.testing.assert_close(rstd_out, ref_rstd, rtol=1e-2, atol=1e-2)


def test_quant_out_edge_case_regressions():
    """Verify quantized-output edge cases:
    1. Independent norm_const: preact NVFP4 pts=0.5 must NOT leak into postact MXFP8.
    2. SM120 gated preact row SFD + dense gated postact must keep mma_n_warp_run=16.
    3. Undersized preallocated SF on gemm_act is rejected.
    4. K=0 NVFP4 preserves e4m3 subnormal scales (bias=3/256 -> SF=1/512, q=6)."""
    from quack.gemm_interface import gemm_act

    torch.manual_seed(0)
    m, n, k = 128, 256, 256
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * k**-0.5
    B = torch.randn(k, n, dtype=torch.bfloat16, device="cuda") * k**-0.5
    d_ab = A.float() @ B.float()

    # 1. preact NVFP4 pts=0.5, postact MXFP8 (no norm_const leak)
    pre_nv, post_mx = gemm_act(
        A,
        B,
        activation="silu",
        out_dtype=QuantizedOut("nvfp4", per_tensor_scale=0.5),
        postact_dtype="mxfp8_e4m3",
        tuned=False,
    )
    _assert_quant_matches_ref(pre_nv, d_ab, "nvfp4")
    _assert_quant_matches_ref(post_mx, torch.nn.functional.silu(d_ab), "mxfp8_e4m3")
    with pytest.raises(ValueError, match="stored preactivation"):
        gemm_act(
            A,
            B,
            activation="silu",
            store_preact=False,
            out_dtype=QuantizedOut("nvfp4", per_tensor_scale=0.5),
        )
    with pytest.raises(ValueError, match="only supported by gemm and gemm_add"):
        gemm_act(
            A, B, activation="relu", postact_dtype=QuantizedOut("mxfp8", dim=-2, transposed=True)
        )
    with pytest.raises(ValueError, match="per_tensor_scale"):
        QuantizedOut("mxfp8", per_tensor_scale=0.5)
    with pytest.raises(ValueError, match="requires dim=-2"):
        QuantizedOut("mxfp8", transposed=True)

    # 2. gated preact row SFD + dense bf16 postact (must not permute 8-col groups on SM120)
    pre_g, post_bf16 = gemm_act(
        A,
        B,
        activation="swiglu",
        out_dtype="mxfp8_e4m3",
        postact_dtype=torch.bfloat16,
        tuned=False,
    )
    _assert_quant_matches_ref(pre_g, d_ab, "mxfp8_e4m3")
    ref_sw = torch.nn.functional.silu(d_ab[:, ::2]) * d_ab[:, 1::2]
    torch.testing.assert_close(post_bf16.float(), ref_sw, rtol=2e-2, atol=2e-2)

    # 3. Undersized preallocated SF rejected on gemm_act
    bad_q = torch.empty(m, n, dtype=torch.float8_e4m3fn, device="cuda")
    bad_sf = torch.empty(1, 1, 32, 4, 4, dtype=torch.float8_e8m0fnu, device="cuda")
    bad_op = BlockScaledOperand.from_parts(bad_q, bad_sf, "mxfp8_e4m3")
    with pytest.raises(ValueError, match="does not cover"):
        gemm_act(
            A, B, activation="relu", postact_out=bad_op, postact_dtype="mxfp8_e4m3", tuned=False
        )

    # 4. K=0 NVFP4 subnormal e4m3 scale matches hardware cvt (3/256 -> SF=1/512, q=6)
    A0 = torch.empty(128, 0, dtype=torch.bfloat16, device="cuda")
    B0 = torch.empty(0, 128, dtype=torch.bfloat16, device="cuda")
    b_sub = torch.full((128,), 3.0 / 256.0, dtype=torch.bfloat16, device="cuda")
    r0 = gemm(A0, B0, bias=b_sub, out_dtype="nvfp4", tuned=False)
    sf0 = unpack_scale_blocked_to_2d(r0.scale.unsqueeze(0), 128, 8)[0].float()
    torch.testing.assert_close(sf0, torch.full_like(sf0, 1.0 / 512.0), rtol=0, atol=0)
    torch.testing.assert_close(out_values(r0.qdata), torch.full((128, 128), 6.0, device="cuda"))
