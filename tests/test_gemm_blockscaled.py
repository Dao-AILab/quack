# Copyright (c) 2026, Tri Dao.
"""Blockscaled GEMM tests for every blockscaled GPU (SM100/SM110 and SM120): the
unified interface (gemm, gemm_add, gemm_act, ...), explicit tile/cluster sweeps
through the raw-tensor linear, and split-K. Arch-specific kernel configs
live in test_gemm_sm100_blockscaled.py and test_gemm_sm120_mxfp8.py.

Interface operands are BlockScaledOperand containers - the only accepted blockscaled
operand form ((data, scale_factor) tuples are rejected, see
test_tuple_operand_rejected).

Layout contract (see quack/gemm_interface.py and AI/blockscaled_api.md):
  A:   (M, K) or (L, M, K)   fp8 e4m3/e5m2, packed fp4x2 (K/2 bytes), or packed fp6 (3K/4 bytes)
  B:   (K, N) or (L, K, N)   K-contiguous (pass W.mT of an (N, K) weight); A/B formats are
       independent under kind::mxf8f6f4 (nvfp4 pairs only with itself)
  SF:  (rm, rk, 32, 4, 4) or (L, rm, rk, 32, 4, 4) with rm = ceil(rows / 128),
       rk = ceil(K / VEC / 4); inner block strides (16, 4, 1) (one contiguous 512 B atom).
       All format properties come from the BlockScaledFormat descriptor.
"""

import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

import cutlass

from quack.blockscaled.quantize import nvfp4_per_tensor_scale
from quack.blockscaled.operand import BlockScaledFormat, BlockScaledOperand
from quack.blockscaled.utils import blockscaled_quantize, scale_blocked_for_cublas
from quack.blockscaled.utils import blockscaled_quantize_dim0
from quack.blockscaled.utils import (
    create_blockscaled_varlen_k_operands,
    create_blockscaled_varlen_m_operands,
)
from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_config import GemmConfig, SplitKMode
from quack.gemm_interface import (
    act_to_pytorch_fn_map,
    gated_to_pytorch_fn_map,
    gemm,
    gemm_act,
    gemm_add,
    gemm_add_inplace,
    gemm_blockscaled_ref,
    gemm_dact,
    gemm_dgated,
    gemm_norm_act,
    gemm_rms,
    gemm_symmetric,
    linear,
)


# Blockscaled GEMMs need SM100/SM110/SM120, so the whole file is gated. Host-only checks that
# should also run on the H100 CI live in test_gemm_sm100_blockscaled.py.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="SM100+ required",
)

# Explicit tile/cluster sweeps: 1-CTA and 2-CTA tiles with their clusters on SM100. SM120 has
# no TMA multicast, so its GEMM takes only 1x1 clusters: same tiles, cluster 1x1.
_TILE_CLUSTERS = [
    ((128, 128), (1, 1)),
    ((128, 256), (1, 2)),
    ((256, 128), (2, 1)),
    ((256, 256), (2, 2)),
]
if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12:
    _TILE_CLUSTERS = [(tile, (1, 1)) for tile, _ in _TILE_CLUSTERS]

# format: (cutlass ab dtype, sf dtype, sf_vec_size), for the raw-tensor varlen generators
_CUTLASS_DTYPES = {
    "mxfp8_e4m3": (cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
    "mxfp8_e5m2": (cutlass.Float8E5M2, cutlass.Float8E8M0FNU, 32),
    "mxfp4": (cutlass.Float4E2M1FN, cutlass.Float8E8M0FNU, 32),
    "mxfp6_e2m3_packed": (cutlass.Float6E2M3FN, cutlass.Float8E8M0FNU, 32),
    "mxfp6_e3m2_packed": (cutlass.Float6E3M2FN, cutlass.Float8E8M0FNU, 32),
    "nvfp4": (cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16),
}


def _quantized_operands(fmt, m, n, k, batched, seed=0):
    torch.manual_seed(seed)
    L = 2 if batched else 1
    shape_a = (L, m, k) if batched else (m, k)
    shape_w = (L, n, k) if batched else (n, k)
    a_hp = torch.randn(*shape_a, device="cuda", dtype=torch.bfloat16) * k**-0.5
    w_hp = torch.randn(*shape_w, device="cuda", dtype=torch.bfloat16) * k**-0.5
    qa, sfa = blockscaled_quantize(a_hp, fmt)
    qw, sfw = blockscaled_quantize(w_hp, fmt)
    fmt_obj = BlockScaledFormat.from_name(fmt)
    A = BlockScaledOperand.from_parts(qa, sfa, fmt_obj)
    W = BlockScaledOperand.from_parts(qw, sfw, fmt_obj)
    return A, W.mT  # B = (K, N) logical view; qdata stride-swap, scale unchanged


def _rel_err(out, ref):
    return (out.float() - ref.float()).abs().max().item() / (ref.float().abs().max().item() + 1e-9)


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    "shape_mnk",
    [
        (256, 256, 256),
        (512, 512, 512),
        (128, 128, 256),
        (448, 320, 512),  # M, N not multiples of 128 (padded SF rows)
        (1024, 256, 8192),
    ],
)
def test_blockscaled_gemm(fmt, batched, shape_mnk):
    m, n, k = shape_mnk
    A, B = _quantized_operands(fmt, m, n, k, batched)
    out = gemm(A, B, tuned=False)
    ref = gemm_blockscaled_ref(A, B)
    expected_shape = (2, m, n) if batched else (m, n)
    assert out.shape == expected_shape and out.dtype == torch.bfloat16
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, f"{fmt} {shape_mnk} batched={batched}: rel_err={rel}"


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_blockscaled_gemm_out_dtype(out_dtype):
    m, n, k = 256, 256, 512
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    out = gemm(A, B, out_dtype=out_dtype, tuned=False)
    ref = gemm_blockscaled_ref(A, B, out_dtype=out_dtype)
    assert out.dtype == out_dtype
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, f"out_dtype={out_dtype}: rel_err={rel}"


def test_blockscaled_gemm_alpha_and_preallocated_out():
    # nvfp4's per-tensor global scales fold into alpha
    m, n, k = 512, 256, 512
    A, B = _quantized_operands("nvfp4", m, n, k, batched=False)
    alpha = 0.125
    out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    ret = gemm(A, B, out=out, alpha=alpha, tuned=False)
    assert ret is out
    ref = gemm_blockscaled_ref(A, B, alpha=alpha)
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, f"alpha={alpha}: rel_err={rel}"


@pytest.mark.parametrize("a_pad,b_pad", [(1, 3), (3, 5), (5, 1)])
def test_blockscaled_gemm_sf_slice(a_pad, b_pad):
    """Atom-aligned slices of larger SF buffers work (outer strides are free)."""
    m, n, k = 256, 256, 512
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    out_ref = gemm(A, B, tuned=False)

    def with_strided_scale(op, rk_pad):
        rm, rk, *atom = op.scale.shape
        padded = op.scale.new_zeros((rm, rk + rk_pad, *atom))
        scale = padded[:, :rk]
        scale.copy_(op.scale)
        assert not scale.is_contiguous()
        return BlockScaledOperand.from_parts(op.qdata, scale, op.format, quant_dim=op.quant_dim)

    # Independent outer strides: using either packed strides or A's pitch for B is wrong.
    out_slice = gemm(with_strided_scale(A, a_pad), with_strided_scale(B, b_pad), tuned=False)
    assert torch.equal(out_ref, out_slice)
    ref = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    rel = (out_slice.float() - ref).abs().max().item() / ref.abs().max().item()
    assert rel < 5e-3, f"strided scales: rel_err={rel}"


@pytest.mark.parametrize("a_major", ["k", "m"])
@pytest.mark.parametrize("b_major", ["k", "n"])
def test_blockscaled_gemm_major_modes(a_major, b_major):
    """MXFP8 with A in {k,m}-major x B in {k,n}-major through the public interface.

    Majorness is inferred from operand strides; the SF tensors are identical in
    all four cases (the (rm, rk, 32, 4, 4) hardware format does not depend on
    how the operand values are stored).
    """
    m, n, k = 256, 320, 512  # n not a multiple of 128 (padded SF rows)
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    ref = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    qa, bq = A.qdata, B.qdata
    if a_major == "m":
        qa = qa.t().contiguous().t()  # (m, k) with M contiguous
        assert qa.stride() == (1, m)
        A = BlockScaledOperand.from_parts(qa, A.scale, A.format)
    if b_major == "n":
        bq = bq.contiguous()  # (k, n) with N contiguous -> (n, k) n-major after .mT
        assert bq.stride() == (n, 1)
        B = BlockScaledOperand.from_parts(bq, B.scale, B.format, quant_dim=-2)
    out = gemm(A, B, tuned=False)
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, f"A={a_major}-major B={b_major}-major: rel_err={rel}"


@pytest.mark.parametrize(
    "fmt,b_major",
    [
        ("mxfp8_e4m3", "k"),
        ("mxfp8_e4m3", "n"),
        ("mxfp8_e5m2", "k"),
        ("mxfp4", "k"),
        ("nvfp4", "k"),
        ("mxfp6_e2m3_packed", "k"),
        ("mxfp6_e3m2_packed", "k"),
    ],
)
@pytest.mark.parametrize(
    "seqlens_m", [[128, 128, 128], [100, 200, 150], [30, 300, 64, 200], [1, 128, 127, 129]]
)
def test_blockscaled_gemm_varlen_m(seqlens_m, fmt, b_major):
    """Grouped (varlen_m) blockscaled GEMM through the unified interface. SFA is a
    single M-padded buffer (tile-aligned per-batch padding, batch dim 1); SFB stays
    per-expert. Packed sub-byte formats (fp4, fp6) must be K-major."""
    ab_dtype, sf_dtype, sf_vec = _CUTLASS_DTYPES[fmt]
    num_experts = len(seqlens_m)
    n, k = 256, 256
    torch.manual_seed(0)
    a_ref_dq, b_ref_dq, qa, qb, a_sc_contig, b_sc_contig, cu_seqlens_m = (
        create_blockscaled_varlen_m_operands(
            num_experts, 0, n, k, sf_vec, ab_dtype, sf_dtype, seqlens_m=seqlens_m, b_major=b_major
        )
    )
    if fmt.startswith("mxfp6"):  # packed fp6: 3 bytes per 4 values along K
        assert qa.shape[1] == 3 * k // 4 and qb.shape[1] == 3 * k // 4
    SFA, SFB = a_sc_contig, b_sc_contig  # (1, total_padded_rm, rk, 32, 4, 4), (L, rn, rk, 32, 4, 4)
    B = qb.permute(2, 1, 0)  # (n, k_storage, L) -> (L, k_storage, n)
    assert B.stride(-2 if b_major == "k" else -1) == 1
    A_op = BlockScaledOperand.from_parts(qa, SFA, fmt)
    B_op = BlockScaledOperand.from_parts(B, SFB, fmt, quant_dim=-2)
    out = gemm(A_op, B_op, cu_seqlens_m=cu_seqlens_m, tuned=False)

    cu = cu_seqlens_m.tolist()
    ref = torch.cat([a_ref_dq[cu[i] : cu[i + 1]] @ b_ref_dq[i].T for i in range(num_experts)])
    err = (out.float() - ref).abs().max().item()
    assert err < 5e-3, f"varlen_m {fmt} seqlens_m={seqlens_m} max_err={err}"


@pytest.mark.parametrize(
    "seqlens_k",
    [
        [128, 128, 128],
        [128, 256, 128],
        [96, 160, 128],
        [32, 256, 64, 128],
        [100, 220, 65],
        [1, 33, 158, 192],
    ],
)
@pytest.mark.parametrize(
    "a_fmt,b_fmt",
    [("mxfp8_e4m3", "mxfp8_e4m3"), ("mxfp8_e4m3", "mxfp8_e5m2"), ("mxfp8_e5m2", "mxfp8_e4m3")],
)
def test_blockscaled_gemm_varlen_k(seqlens_k, a_fmt, b_fmt):
    """Grouped varlen_k blockscaled GEMM through the unified interface (fp8 only, same
    or mixed e4m3/e5m2: packed fp4/fp6 must be K-major, varlen_k needs m-major A / n-major B). Both SFA and SFB
    are single K-padded buffers (tile-aligned per-batch padding, batch dim 1).
    Per-expert k_i is arbitrary — not even sf_vec(32)-aligned. SF pad bytes are
    TMA-loaded but the ragged-tail MMA skip must never consume them: poisoning
    them with 0xFF (e8m0 NaN) turns any consumed pad into NaN output rows."""
    num_experts = len(seqlens_k)
    m, n, sf_vec = 256, 256, 32
    torch.manual_seed(0)
    a_ref_list, b_ref_list, qa, qb, SFA, SFB, cu_seqlens_k = create_blockscaled_varlen_k_operands(
        num_experts,
        0,
        m,
        n,
        sf_vec,
        _CUTLASS_DTYPES[a_fmt][0],
        seqlens_k=seqlens_k,
        sf_pad_byte=0xFF,  # NaN if consumed
        b_dtype=_CUTLASS_DTYPES[b_fmt][0],
    )
    # Interface takes B as (total_K, N); qb is (n, total_k) n-major so .t() is
    # the (total_k, n) row-major view for trace-time relabeling.
    A_op = BlockScaledOperand.from_parts(qa, SFA, a_fmt)
    B_op = BlockScaledOperand.from_parts(qb.t(), SFB, b_fmt, quant_dim=-2)
    out = gemm(A_op, B_op, cu_seqlens_k=cu_seqlens_k, tuned=False)
    assert out.shape == (num_experts, m, n)

    ref = torch.stack([a_ref_list[i] @ b_ref_list[i].T for i in range(num_experts)])
    err = (out.float() - ref).abs().max().item()
    assert err < 5e-3, f"varlen_k {a_fmt} x {b_fmt} seqlens_k={seqlens_k} max_err={err}"


def test_blockscaled_gemm_vs_cublas():
    """Compare against the cuBLAS MXFP8 path with BF16 output."""
    m, n, k = 512, 512, 512
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    out = gemm(A, B, tuned=False)
    sfa_flat = scale_blocked_for_cublas(A.scale.unsqueeze(0), m, k // 32)
    sfw_flat = scale_blocked_for_cublas(B.scale.unsqueeze(0), n, k // 32)
    out_cublas = torch._scaled_mm(
        A.qdata, B.qdata, scale_a=sfa_flat, scale_b=sfw_flat, out_dtype=torch.bfloat16
    )
    # On SM120 cuBLAS sums partial FP32 accumulators; QuACK accumulates K in
    # one chain per output. They can round to adjacent BF16 values. The
    # absolute floor covers FP32 accumulation error for near-zero dot products.
    torch.testing.assert_close(out, out_cublas, rtol=torch.finfo(out.dtype).eps, atol=1e-7)


def test_blockscaled_gemm_bad_sf_layout_rejected():
    """Bad SF layouts cannot reach the GEMM: the container rejects them at
    construction, and one-sided scale factors are rejected at dispatch."""
    m, n, k = 256, 256, 512
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    # non-contiguous inner block (transposed (4, 4) tail) must be rejected
    with pytest.raises(ValueError, match="inner"):
        BlockScaledOperand.from_parts(A.qdata, A.scale.transpose(-1, -2), A.format)
    # a flattened (rm, rk, 512) form is not part of the contract
    with pytest.raises(ValueError, match="32, 4, 4"):
        BlockScaledOperand.from_parts(A.qdata, A.scale.flatten(-3), A.format)
    # SF on only one operand must be rejected
    with pytest.raises(TypeError, match="both"):
        gemm(A, B.qdata, tuned=False)


def test_blockscaled_gemm_torch_compile():
    """Raw parts as graph inputs, with from_parts staying in one full graph."""
    m, n, k = 256, 256, 512
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    ref = gemm(A, B, tuned=False)

    @torch.compile(dynamic=False, fullgraph=True)
    def f(qa, sfa, b, sfw):
        a_op = BlockScaledOperand.from_parts(qa, sfa, "mxfp8_e4m3")
        b_op = BlockScaledOperand.from_parts(b, sfw, "mxfp8_e4m3", quant_dim=-2)
        return gemm(a_op, b_op, tuned=False)

    out = f(A.qdata, A.scale, B.qdata, B.scale)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("batched", [False, True])
def test_blockscaled_gemm_add(fmt, batched):
    """D = alpha * A@B + beta * C with blockscaled A/B."""
    m, n, k = 512, 256, 512
    A, B = _quantized_operands(fmt, m, n, k, batched)
    ref_mm = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    c_shape = (2, m, n) if batched else (m, n)
    C = torch.randn(c_shape, dtype=torch.bfloat16, device="cuda")

    # The C addend makes |out| ~ 4-5, so bf16 resolution (1 ulp at max magnitude)
    # exceeds a max-normalized 5e-3; bound the error by 2 bf16 ulp at max instead.
    def _max_err_within_2ulp(out, ref, what):
        err = (out.float() - ref.float()).abs().max().item()
        ulp = 2.0 ** (math.floor(math.log2(ref.float().abs().max().item())) - 7)
        assert err <= 2 * ulp, f"{fmt} {what} batched={batched}: max_err={err} > 2*ulp={2 * ulp}"

    alpha, beta = 0.5, 2.0
    out = gemm_add(A, B, C, alpha=alpha, beta=beta, tuned=False)
    ref = (alpha * ref_mm + beta * C.float()).to(torch.bfloat16)
    _max_err_within_2ulp(out, ref, "gemm_add")
    # In-place accumulate (add_to_output path, beta=1)
    acc = C.clone()
    gemm_add_inplace(A, B, acc, tuned=False)
    ref2 = (ref_mm + C.float()).to(torch.bfloat16)
    _max_err_within_2ulp(acc, ref2, "gemm_add_inplace")


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("activation", ["relu", "relu_sq", "gelu_tanh_approx", "swiglu"])
def test_blockscaled_gemm_act(fmt, activation):
    """gemm_act / gemm_gated with blockscaled A/B, checked against the dequant reference."""
    m, n, k = 512, 512, 512
    A, B = _quantized_operands(fmt, m, n, k, batched=False)
    ref_mm = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    preact, postact = gemm_act(A, B, activation=activation, tuned=False)
    assert preact.dtype == torch.bfloat16 and postact.dtype == torch.bfloat16
    if activation == "swiglu":
        gate, up = ref_mm[..., ::2], ref_mm[..., 1::2]
        ref_post = (F.silu(gate) * up).to(torch.bfloat16)
        assert postact.shape == (m, n // 2)
    else:
        act_fn = {
            "relu": F.relu,
            "relu_sq": lambda x: F.relu(x).square(),
            "gelu_tanh_approx": lambda x: F.gelu(x, approximate="tanh"),
        }[activation]
        ref_post = act_fn(ref_mm).to(torch.bfloat16)
        assert postact.shape == (m, n)
    rel_pre = (preact.float() - ref_mm).abs().max().item() / ref_mm.abs().max().item()
    denom = ref_post.float().abs().max().item() + 1e-9
    rel_post = (postact.float() - ref_post.float()).abs().max().item() / denom
    assert rel_pre < 5e-3, f"{fmt} {activation}: preact rel_err={rel_pre}"
    assert rel_post < 1e-2, f"{fmt} {activation}: postact rel_err={rel_post}"


def test_blockscaled_gemm_act_bias_no_preact():
    """Bias broadcast + store_preact=False on the blockscaled act path."""
    m, n, k = 256, 256, 512
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    bias = torch.randn(n, dtype=torch.float32, device="cuda")
    ref_mm = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    preact, postact = gemm_act(A, B, bias=bias, activation="relu", store_preact=False, tuned=False)
    assert preact is None
    ref_post = F.relu(ref_mm + bias).to(torch.bfloat16)
    denom = ref_post.float().abs().max().item() + 1e-9
    rel = (postact.float() - ref_post.float()).abs().max().item() / denom
    assert rel < 1e-2, f"bias+relu: rel_err={rel}"


def _backward_operands(fmt, m, n, k):
    if fmt != "nvfp4_scaled":
        return _quantized_operands(fmt, m, n, k, batched=False)
    # Scales multiply dout, including its contribution to the reduction, but
    # never the saved preactivation or the returned postactivation.
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    a = BlockScaledOperand.quantize(
        x, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(x.float().abs().amax())
    )
    b = BlockScaledOperand.quantize(
        w, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(w.float().abs().amax())
    )
    return a, b.mT


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4", "nvfp4_scaled"])
@pytest.mark.parametrize("activation", ["relu", "gelu_tanh_approx"])
def test_blockscaled_gemm_dact(fmt, activation):
    """gemm_dact with blockscaled A (dout) and B (weight): dout crosses the
    mainloop quantized, PreAct rides the C slot in bf16."""
    m, n, k = 512, 512, 512
    A, B = _backward_operands(fmt, m, n, k)
    preact = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    dout_ref = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    dx, postact = gemm_dact(A, B, preact, activation=activation, tuned=False)
    assert dx.dtype == torch.bfloat16 and postact.dtype == torch.bfloat16
    assert dx.shape == (m, n) and postact.shape == (m, n)
    preact_f = preact.float().requires_grad_(True)
    postact_ref = act_to_pytorch_fn_map[activation](preact_f)
    (dx_ref,) = torch.autograd.grad(postact_ref, preact_f, dout_ref)
    assert _rel_err(dx, dx_ref) < 1e-2, f"{fmt} {activation}: dx"
    assert _rel_err(postact, postact_ref) < 1e-2, f"{fmt} {activation}: postact"


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4", "nvfp4_scaled"])
@pytest.mark.parametrize("scale_reduce", [False, True])
def test_blockscaled_gemm_dgated(fmt, scale_reduce):
    """gemm_dgated with blockscaled A/B: the packed-C/D epilogue (interleaved
    gate/up PreAct, 2*N-wide dx) on the blockscaled mainloop, optionally with
    the colvec scale + reduce sinks."""
    m, n, k = 512, 512, 512
    activation = "swiglu"
    A, B = _backward_operands(fmt, m, n, k)
    dtype = torch.float16 if fmt == "nvfp4_scaled" and scale_reduce else torch.bfloat16
    preact = torch.randn(m, 2 * n, device="cuda", dtype=dtype)
    colvec_scale = torch.randn(m, device="cuda") if scale_reduce else None
    dout_ref = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    dx, postact, *rest = gemm_dgated(
        A,
        B,
        preact,
        activation=activation,
        colvec_scale=colvec_scale,
        colvec_reduce=scale_reduce,
        tuned=False,
    )
    assert dx.dtype == preact.dtype
    assert dx.shape == (m, 2 * n) and postact.shape == (m, n)
    gate = preact.float()[..., ::2].requires_grad_(True)
    up = preact.float()[..., 1::2].requires_grad_(True)
    postact_ref = gated_to_pytorch_fn_map[activation](gate, up)
    dout_scaled = dout_ref * colvec_scale[:, None] if scale_reduce else dout_ref
    dgate, dup = torch.autograd.grad(postact_ref, [gate, up], dout_scaled)
    dx_ref = torch.stack([dgate, dup], dim=-1).reshape(m, 2 * n)
    if scale_reduce:
        # The reduce folds UNSCALED dout; the returned postact is scaled after.
        colvec_reduce_ref = (postact_ref * dout_ref).sum(dim=-1)
        rel = _rel_err(rest[0], colvec_reduce_ref)
        assert rel < 1e-2, f"{fmt}: colvec_reduce rel_err={rel}"
        postact_ref = postact_ref * colvec_scale[:, None]
    assert _rel_err(dx, dx_ref) < 1e-2, f"{fmt}: dx"
    assert _rel_err(postact, postact_ref) < 1e-2, f"{fmt}: postact"


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
def test_blockscaled_gemm_rms(fmt):
    """gemm_rms with blockscaled A/B: normalized D, the rstd from the sq-reduce
    partials, and the premult aux, all against the dequant reference."""
    m, n, k = 512, 512, 512
    eps = 1e-6
    A, B = _quantized_operands(fmt, m, n, k, batched=False)
    norm_weight = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    premult_out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    out, rstd = gemm_rms(
        A, B, norm_weight=norm_weight, premult_out=premult_out, eps=eps, tuned=False
    )
    ref_mm = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    rstd_ref = torch.rsqrt(ref_mm.square().mean(dim=-1) + eps)
    out_ref = ref_mm * norm_weight.float()
    assert out.dtype == torch.bfloat16 and rstd.dtype == torch.float32
    assert _rel_err(out, out_ref) < 1e-2, f"{fmt}: D"
    assert _rel_err(rstd, rstd_ref) < 5e-3, f"{fmt}: rstd"
    assert _rel_err(premult_out, ref_mm) < 5e-3, f"{fmt}: premult"


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("activation", ["gelu_tanh_approx", "swiglu"])
def test_blockscaled_gemm_norm_act(fmt, activation):
    """gemm_norm_act / gemm_norm_gated with blockscaled A/B and an rstd colvec."""
    m, n, k = 512, 512, 512
    A, B = _quantized_operands(fmt, m, n, k, batched=False)
    rstd = torch.rand(m, device="cuda", dtype=torch.float32) + 0.5
    preact, postact = gemm_norm_act(
        A, B, rstd=rstd, activation=activation, store_preact=True, tuned=False
    )
    ref_mm = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    pre_ref = ref_mm * rstd[:, None]
    if activation == "swiglu":
        post_ref = F.silu(pre_ref[..., ::2]) * pre_ref[..., 1::2]
        assert postact.shape == (m, n // 2)
    else:
        post_ref = F.gelu(pre_ref, approximate="tanh")
        assert postact.shape == (m, n)
    assert preact.dtype == torch.bfloat16 and postact.dtype == torch.bfloat16
    assert _rel_err(preact, pre_ref) < 1e-2, f"{fmt} {activation}: preact"
    assert _rel_err(postact, post_ref) < 1e-2, f"{fmt} {activation}: postact"


def test_blockscaled_gemm_rms_norm_act_per_tensor_scale():
    """NVFP4 per-tensor scales through gemm_rms / gemm_norm_act (eager + compile).

    The per-tensor scale must multiply the accumulator BEFORE the sq-reduce and
    the norm scales. RMSNorm's scale invariance makes the normalized output
    nearly insensitive to a dropped scale, so this test pins the outputs that
    DO break: rstd and the premult/preact values (wrong by 1/s if dropped)."""
    m, n, k = 256, 256, 512
    eps = 1e-6
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    xq = BlockScaledOperand.quantize(
        x, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(x.float().abs().amax())
    )
    wq = BlockScaledOperand.quantize(
        w, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(w.float().abs().amax())
    )
    s = (xq.per_tensor_scale * wq.per_tensor_scale).item()
    assert not math.isclose(s, 1.0), "vacuous: scale ~ 1 cannot distinguish dropped scales"
    ref_mm = gemm_blockscaled_ref(xq, wq.mT, out_dtype=torch.float32)  # applies the scales
    rstd_ref = torch.rsqrt(ref_mm.square().mean(dim=-1) + eps)

    def frms(a, b):
        premult = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        out, rstd = gemm_rms(a, b, premult_out=premult, eps=eps, tuned=False)
        return out, rstd, premult

    for fn in (frms, torch.compile(frms, dynamic=False, fullgraph=True)):
        out, rstd, premult = fn(xq, wq.mT)
        assert _rel_err(rstd, rstd_ref) < 5e-3, "per-tensor-scale rms: rstd"
        assert _rel_err(premult, ref_mm) < 5e-3, "per-tensor-scale rms: premult"
        assert _rel_err(out, ref_mm) < 5e-3, "per-tensor-scale rms: D (no norm_weight)"

    rstd_in = torch.rand(m, device="cuda", dtype=torch.float32) + 0.5
    pre_ref = ref_mm * rstd_in[:, None]
    post_ref = F.gelu(pre_ref, approximate="tanh")

    def fna(a, b):
        return gemm_norm_act(
            a, b, rstd=rstd_in, activation="gelu_tanh_approx", store_preact=True, tuned=False
        )

    for fn in (fna, torch.compile(fna, dynamic=False, fullgraph=True)):
        preact, postact = fn(xq, wq.mT)
        assert _rel_err(preact, pre_ref) < 1e-2, "per-tensor-scale norm_act: preact"
        assert _rel_err(postact, post_ref) < 1e-2, "per-tensor-scale norm_act: postact"


def _quantized_symmetric_operand(fmt, m, k, batched=False):
    torch.manual_seed(0)
    shape = (2, m, k) if batched else (m, k)
    a_hp = torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * k**-0.5
    qa, sfa = blockscaled_quantize(a_hp, fmt)
    return BlockScaledOperand.from_parts(qa, sfa, BlockScaledFormat.from_name(fmt))


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("batched", [False, True])
# None: the default, a square cluster footprint. 128 x 256: tiles straddle the diagonal.
@pytest.mark.parametrize("tile_mn", [None, (128, 256)])
def test_blockscaled_gemm_symmetric(fmt, batched, tile_mn):
    """gemm_symmetric with a blockscaled pair (B = A.mT of the same quantized
    tensor): the mirror store must keep the output exactly symmetric, and the
    values must track the dequant reference."""
    m, k = 512, 512
    A = _quantized_symmetric_operand(fmt, m, k, batched=batched)
    config = None
    if tile_mn is not None:
        config = GemmConfig(
            tile_m=tile_mn[0], tile_n=tile_mn[1], cluster_m=1, cluster_n=1, pingpong=False
        )
    out = gemm_symmetric(A, A.mT, config=config, tuned=False)
    ref = gemm_blockscaled_ref(A, A.mT, out_dtype=torch.float32)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, out.mT), f"{fmt}: mirror output is not exactly symmetric"
    assert _rel_err(out, ref) < 5e-3, f"{fmt} batched={batched}"


@pytest.mark.long_running
@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
def test_blockscaled_gemm_symmetric_tuned(fmt):
    """Tuning must skip the candidates that blockscaled inputs can't use."""
    A = _quantized_symmetric_operand(fmt, 512, 512)
    out = gemm_symmetric(A, A.mT)
    assert torch.equal(out, out.mT)
    assert _rel_err(out, gemm_blockscaled_ref(A, A.mT, out_dtype=torch.float32)) < 5e-3


def test_blockscaled_gemm_symmetric_per_tensor_scale():
    """NVFP4 per-tensor scales fold into gemm_symmetric's alpha (as scale^2 —
    both slots are the same tensor), composing with C/beta and an explicit
    alpha; eager + compile."""
    m, k = 256, 512
    torch.manual_seed(0)
    a_hp = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    A = BlockScaledOperand.quantize(
        a_hp, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(a_hp.float().abs().amax())
    )
    c_half = torch.randn(m, m, device="cuda", dtype=torch.bfloat16)
    C = c_half + c_half.mT  # C must be symmetric: the kernel mirrors D tiles
    alpha, beta = 0.375, 0.5
    ref = gemm_blockscaled_ref(A, A.mT, alpha=alpha, out_dtype=torch.float32) + beta * C.float()

    def f(a, c):
        return gemm_symmetric(a, a.mT, C=c, alpha=alpha, beta=beta, tuned=False)

    for fn in (f, torch.compile(f, dynamic=False, fullgraph=True)):
        out = fn(A, C)
        assert _rel_err(out, ref) < 5e-3


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
def test_blockscaled_gemm_tuned(fmt):
    """Autotuned path: config pruning + sweep must produce a correct result."""
    m, n, k = 512, 512, 512
    A, B = _quantized_operands(fmt, m, n, k, batched=False)
    out = gemm(A, B, tuned=True)
    ref = gemm_blockscaled_ref(A, B)
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, f"{fmt} tuned: rel_err={rel}"


def test_blockscaled_gemm_add_tuned():
    """Autotuned gemm_add: the pruned config sweep must also be correct with a C epilogue."""
    m, n, k = 512, 512, 512
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    C = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    out = gemm_add(A, B, C, alpha=0.5, beta=2.0)
    ref = 0.5 * gemm_blockscaled_ref(A, B, out_dtype=torch.float32) + 2.0 * C.float()
    rel = (out.float() - ref).abs().max().item() / ref.abs().max().item()
    assert rel < 5e-3, f"tuned gemm_add: rel_err={rel}"


def _skip_if_not_sm100():
    if get_device_capacity(torch.device("cuda"))[0] not in (10, 11):
        pytest.skip("SM100/SM110 required")


_SWAP_TILES = [(128, 64, 1), (256, 64, 2), (128, 128, 1)]


@pytest.mark.parametrize("tile_m,tile_n,cluster_m", _SWAP_TILES)
@pytest.mark.parametrize(
    "fmt,k",
    [("mxfp8_e4m3", 512), ("mxfp8_e4m3", 288), ("mxfp4", 384), ("nvfp4", 512), ("nvfp4", 384)],
)
@pytest.mark.parametrize(
    "m,n",
    [
        (1, 320),
        (16, 512),
        (40, 448),  # ragged tokens and weight rows
        (64, 384),
        (100, 200),  # tokens span two 64-wide token tiles
    ],
)
def test_blockscaled_gemm_swap_ab(m, n, fmt, k, tile_m, tile_n, cluster_m):
    """swap_ab computes D^T = B^T A^T: SFA/SFB must swap with their operands."""
    _skip_if_not_sm100()
    A, B = _quantized_operands(fmt, m, n, k, batched=False)
    config = GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )
    out = gemm(A, B, config=config, tuned=False)
    assert _rel_err(out, gemm_blockscaled_ref(A, B)) < 5e-3


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("m,n,k", [(16, 512, 512), (40, 448, 384), (128, 256, 512)])
def test_blockscaled_gemm_swap_ab_matches_unswapped(fmt, m, n, k):
    """The swapped and un-swapped GEMMs sum the same scaled products per output element."""
    _skip_if_not_sm100()
    A, B = _quantized_operands(fmt, m, n, k, batched=False)
    base = dict(tile_m=128, cluster_m=1, cluster_n=1, pingpong=False, device_capacity=10)
    out = gemm(A, B, config=GemmConfig(tile_n=128, swap_ab=False, **base), tuned=False)
    out_swap = gemm(A, B, config=GemmConfig(tile_n=64, swap_ab=True, **base), tuned=False)
    torch.testing.assert_close(
        out_swap, out, atol=out.float().abs().max().item() * 2**-7, rtol=2**-7
    )


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
def test_blockscaled_gemm_swap_ab_call_cache_replay(fmt, monkeypatch):
    """Warm linear._call_cache replay uses swap_at_trace and keeps SFA/SFB swapped."""
    from quack.gemm_runtime.host import BoundedPlanCache

    _skip_if_not_sm100()
    config = GemmConfig(
        tile_m=128,
        tile_n=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )
    # Isolate _call_cache so we inspect the exact inserted entry and prove the
    # second call replays from cache without lowering the config again.
    cache = BoundedPlanCache()
    monkeypatch.setattr(linear, "_call_cache", cache)

    A0, B0 = _quantized_operands(fmt, 16, 384, 512, batched=False, seed=0)
    out0 = gemm(A0, B0, config=config, tuned=False)
    assert _rel_err(out0, gemm_blockscaled_ref(A0, B0, out_dtype=torch.float32)) < 5e-3
    assert len(cache) == 1
    replay, _, _ = next(iter(cache.values()))
    assert replay.swapped and replay.gemm_plan.d_transposed

    def _forbid_cold(*_args, **_kwargs):
        raise AssertionError("warm call must hit linear._call_cache")

    monkeypatch.setattr(linear, "_launch_config", _forbid_cold)
    A1, B1 = _quantized_operands(fmt, 16, 384, 512, batched=False, seed=1)
    out1 = gemm(A1, B1, config=config, tuned=False)
    assert _rel_err(out1, gemm_blockscaled_ref(A1, B1, out_dtype=torch.float32)) < 5e-3


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
def test_blockscaled_gemm_swap_ab_bias_and_c(fmt):
    """Under swap_ab the row bias and C still land on the right axes."""
    _skip_if_not_sm100()
    m, n, k = 24, 320, 512
    A, B = _quantized_operands(fmt, m, n, k, batched=False)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    C = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    config = GemmConfig(
        tile_m=128,
        tile_n=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )
    ref = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    out = gemm(A, B, bias=bias, config=config, tuned=False)
    assert _rel_err(out, ref + bias.float()) < 5e-3
    out = gemm_add(A, B, C, config=config, tuned=False)
    assert _rel_err(out, ref + C.float()) < 5e-3


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
def test_blockscaled_gemm_swap_ab_batched(fmt):
    _skip_if_not_sm100()
    A, B = _quantized_operands(fmt, 24, 320, 512, batched=True)
    config = GemmConfig(
        tile_m=128,
        tile_n=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )
    out = gemm(A, B, config=config, tuned=False)
    assert _rel_err(out, gemm_blockscaled_ref(A, B)) < 5e-3


def test_nvfp4_swap_ab_per_tensor_scale():
    """Per-tensor scales fold into alpha identically under swap_ab."""
    _skip_if_not_sm100()
    torch.manual_seed(0)
    m, n, k = 16, 512, 512
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 30.0
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 30.0
    xq = BlockScaledOperand.quantize(
        x, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(x.float().abs().amax())
    )
    wq = BlockScaledOperand.quantize(
        w, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(w.float().abs().amax())
    )
    config = GemmConfig(
        tile_m=128,
        tile_n=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )
    out = gemm(xq, wq.mT, config=config, tuned=False)
    assert _rel_err(out, gemm_blockscaled_ref(xq, wq.mT)) < 5e-3


@pytest.mark.parametrize(
    "fmt_a,fmt_b",
    [
        ("mxfp8_e4m3", "mxfp4"),
        ("mxfp4", "mxfp8_e4m3"),
        ("mxfp8_e4m3", "mxfp6_e3m2_packed"),
        ("mxfp6_e3m2_packed", "mxfp8_e4m3"),
        ("mxfp6_e3m2_packed", "mxfp6_e3m2_packed"),
        ("mxfp8_e4m3", "mxfp8_e5m2"),
    ],
)
def test_blockscaled_gemm_swap_ab_mixed_and_fp6(fmt_a, fmt_b):
    """swap_ab works across mixed A/B blockscaled formats and packed MXFP6 via swap_at_trace."""
    _skip_if_not_sm100()
    torch.manual_seed(0)
    m, n, k = 24, 320, 512
    a_hp = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b_hp = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    A = BlockScaledOperand.quantize(a_hp, fmt_a)
    B = BlockScaledOperand.quantize(b_hp, fmt_b).mT
    config = GemmConfig(
        tile_m=128,
        tile_n=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )
    out = gemm(A, B, config=config, tuned=False)
    assert _rel_err(out, gemm_blockscaled_ref(A, B)) < 5e-3


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
def test_blockscaled_gemm_swap_ab_split_k(fmt):
    """Blockscaled split-K uses the swapped kernel tile domain for scratch."""
    _skip_if_not_sm100()
    A, B = _quantized_operands(fmt, 16, 320, 1024, batched=False)
    config = GemmConfig(
        tile_m=128,
        tile_n=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )
    out = gemm(A, B, split_k=2, split_k_mode=SplitKMode.SERIAL, config=config, tuned=False)
    assert _rel_err(out, gemm_blockscaled_ref(A, B)) < 5e-3


def test_blockscaled_gemm_varlen_k_swap_ab():
    """varlen_k blockscaled (MXFP8) is symmetric in A/B and SFA/SFB, so swap_ab
    matches the unswapped kernel bit-for-bit on SM100/SM110 and SM120."""
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11, 12):
        pytest.skip("requires SM100/SM110/SM120")
    seqlens_k = [128, 320, 64, 256]
    m, n = 128, 256
    a_ref_list, b_ref_list, a_q, b_q, sfa, sfb, cu_k = create_blockscaled_varlen_k_operands(
        len(seqlens_k),
        128,
        m,
        n,
        32,
        cutlass.Float8E4M3FN,
        cutlass.Float8E8M0FNU,
        seqlens_k=seqlens_k,
    )
    A = BlockScaledOperand.from_parts(a_q, sfa, "mxfp8_e4m3", quant_dim=-1)
    B = BlockScaledOperand.from_parts(b_q.mT, sfb, "mxfp8_e4m3", quant_dim=-2)
    cfg = GemmConfig(
        tile_n=128 if cap == 12 else 64, cluster_m=1, swap_ab=True, device_capacity=cap
    )
    out_sw = gemm(A, B, cu_seqlens_k=cu_k, config=cfg)
    out_ns = gemm(A, B, cu_seqlens_k=cu_k, tuned=False)
    assert torch.equal(out_sw, out_ns)
    ref = torch.stack([ar @ br.T for ar, br in zip(a_ref_list, b_ref_list)], dim=0)
    assert _rel_err(out_sw, ref) < 5e-3


@pytest.mark.parametrize(
    "fmt_a,fmt_b",
    [
        ("mxfp8_e4m3", "mxfp8_e4m3"),
        ("mxfp4", "mxfp4"),
        ("nvfp4", "nvfp4"),
        ("mxfp8_e4m3", "mxfp4"),
        ("mxfp6_e3m2_packed", "mxfp8_e4m3"),
        ("mxfp6_e2m3_packed", "mxfp6_e2m3_packed"),
    ],
)
def test_blockscaled_gemm_sm120_swap_ab(fmt_a, fmt_b):
    """SM120 blockscaled swap_ab via swap_at_trace across MXFP8/MXFP4/NVFP4/FP6/mixed."""
    if get_device_capacity(torch.device("cuda"))[0] != 12:
        pytest.skip("requires SM120")
    torch.manual_seed(0)
    m, n, k = 256, 256, 512
    A = BlockScaledOperand.quantize(
        torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.05, fmt_a
    )
    B = BlockScaledOperand.quantize(
        torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05, fmt_b
    ).mT
    cfg = GemmConfig(tile_n=128, cluster_m=1, swap_ab=True, device_capacity=12)
    out = gemm(A, B, config=cfg, tuned=False)
    assert _rel_err(out, gemm_blockscaled_ref(A, B)) < 5e-3


def test_blockscaled_gemm_custom_tile_k():
    """Custom tile_K multiples of 4 * sf_vec_size work on SM100 and SM120."""
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11, 12):
        pytest.skip("requires SM100/SM110/SM120")
    A, B = _quantized_operands("mxfp8_e4m3", 256, 256, 512, batched=False)
    cfg = GemmConfig(tile_n=128, tile_k=256, cluster_m=1, pingpong=False, device_capacity=cap)
    out = gemm(A, B, config=cfg)
    assert _rel_err(out, gemm_blockscaled_ref(A, B)) < 5e-3
    # Non-multiple of 4*32=128 is rejected cleanly for MXFP8.
    with pytest.raises(ValueError, match=r"4 \* sf_vec_size"):
        gemm(A, B, config=replace(cfg, tile_k=192))
    if cap == 12:
        # SM120 requires tile_K >= 128 (>= 2 MMA k-blocks even for NVFP4).
        with pytest.raises(ValueError, match="Invalid GemmConfig"):
            gemm(A, B, config=replace(cfg, tile_k=64))


@pytest.mark.parametrize(
    "fmt_a,fmt_b", [("mxfp8_e4m3", "mxfp8_e4m3"), ("nvfp4", "nvfp4"), ("mxfp8_e4m3", "mxfp4")]
)
def test_blockscaled_epimod_swap_ab(fmt_a, fmt_b):
    """EpiMod (gemm_act, warm _call_cache, and plan/run) supports blockscaled swap_ab."""
    from quack.epilogue.library import linear_act_mod

    _skip_if_not_sm100()
    m, n, k = 24, 320, 512
    config = GemmConfig(
        tile_m=128,
        tile_n=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )
    mod = linear_act_mod("silu", gated=False)
    # Two seeds exercise cold + warm _call_cache replay on EpiMod.__call__
    for seed in (0, 1):
        torch.manual_seed(seed)
        a_hp = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b_hp = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        A = BlockScaledOperand.quantize(a_hp, fmt_a)
        B = BlockScaledOperand.quantize(b_hp, fmt_b).mT
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        preact, postact = gemm_act(A, B, bias=bias, activation="silu", config=config, tuned=False)
        ref_pre = gemm_blockscaled_ref(A, B, out_dtype=torch.float32) + bias.float()
        ref_post = torch.nn.functional.silu(ref_pre)
        assert _rel_err(preact, ref_pre) < 5e-3
        assert _rel_err(postact, ref_post) < 1e-2

    # Exercise EpiMod.plan() + EpiPlan.run() with blockscaled swap_ab
    out_d = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    out_aux = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    plan = mod.plan(
        A,
        B,
        out={"D": out_d, "mAuxOut": out_aux},
        config=config,
        mRowVecBroadcast=bias,
    )
    assert plan.swapped and plan.gemm_plan.d_transposed
    plan.run(A, B, out={"D": out_d, "mAuxOut": out_aux}, mRowVecBroadcast=bias)
    assert _rel_err(out_d, ref_pre) < 5e-3
    assert _rel_err(out_aux, ref_post) < 1e-2


def test_blockscaled_swap_ab_torch_compile_and_edge_cases():
    """Forced-swap torch.compile replay, mixed 5D/6D SFs, and warm misaligned-pointer rejection."""

    _skip_if_not_sm100()
    cfg = GemmConfig(
        tile_m=128,
        tile_n=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )

    # 1. Forced-swap torch.compile (fullgraph=True) cold + replay via native dispatch
    @torch.compile(fullgraph=True)
    def compiled_swap(a_q, a_sf, b_q, b_sf):
        Ao = BlockScaledOperand.from_parts(a_q, a_sf, "mxfp8_e4m3")
        Bo = BlockScaledOperand.from_parts(b_q, b_sf, "mxfp4").mT
        return gemm(Ao, Bo, config=cfg, tuned=False)

    for seed in (0, 1):
        torch.manual_seed(seed)
        a_hp = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16)
        b_hp = torch.randn(320, 512, device="cuda", dtype=torch.bfloat16)
        Ao = BlockScaledOperand.quantize(a_hp, "mxfp8_e4m3")
        Bo = BlockScaledOperand.quantize(b_hp, "mxfp4")
        out_c = compiled_swap(Ao.qdata, Ao.scale, Bo.qdata, Bo.scale)
        assert _rel_err(out_c, gemm_blockscaled_ref(Ao, Bo.mT, out_dtype=torch.float32)) < 5e-3

    # 2. 2D operands with mixed-rank SFs (5D SFA, 6D SFB) and mixed packed side under swap_at_trace
    out_mixed_sf = torch.empty(16, 320, device="cuda", dtype=torch.bfloat16)
    linear(
        Ao.qdata,
        Bo.qdata.mT,
        out={"D": out_mixed_sf},
        config=GemmConfig(
            tile_m=128,
            tile_n=64,
            cluster_m=1,
            pingpong=False,
            is_dynamic_persistent=False,
            swap_ab=True,
        ),
        SFA=Ao.scale,
        SFB=Bo.scale.unsqueeze(0),
        bs_format_a="mxfp8_e4m3",
        bs_format_b="mxfp4",
    )
    assert _rel_err(out_mixed_sf, gemm_blockscaled_ref(Ao, Bo.mT, out_dtype=torch.float32)) < 5e-3

    # 3. Warm cache hit must still reject a misaligned sub-byte TMA-unpack pointer under swap_ab
    big_u8 = torch.empty(320 * 256 + 16, dtype=torch.uint8, device="cuda")
    assert big_u8.data_ptr() % 32 == 0
    misaligned_fp4 = big_u8[16 : 16 + 320 * 256].view(torch.float4_e2m1fn_x2).view(320, 256)
    assert misaligned_fp4.data_ptr() % 32 != 0
    Bo_bad = BlockScaledOperand.from_parts(misaligned_fp4, Bo.scale, "mxfp4").mT
    with pytest.raises(ValueError, match="32-byte aligned"):
        gemm(Ao, Bo_bad, config=cfg, tuned=False)


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4", "mxfp6_e2m3_packed"])
@pytest.mark.parametrize(
    "m,n,k", [(1, 4096, 512), (16, 1024, 1024), (48, 448, 384), (64, 2048, 512), (128, 2048, 512)]
)
def test_blockscaled_gemm_small_m_default(fmt, m, n, k):
    """tuned=False at decode-size M takes the swap_ab default (cold + warm), with and without bias."""

    _skip_if_not_sm100()
    A, B = _quantized_operands(fmt, m, n, k, batched=False)
    ref = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    linear._call_cache.clear()
    out = gemm(A, B, tuned=False)
    assert _rel_err(out, ref) < 5e-3
    # Verify the selector actually chose swap_ab=True and warm _call_cache replays it.
    assert len(linear._call_cache) == 1
    assert next(iter(linear._call_cache.values()))[0].swapped is True
    assert _rel_err(gemm(A, B, tuned=False), ref) < 5e-3
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    assert _rel_err(gemm(A, B, bias=bias, tuned=False), ref + bias.float()) < 5e-3


def test_blockscaled_small_m_default_mixed_epimod_and_compile(monkeypatch):
    """Small-M swap default spans mixed formats, ragged N, EpiMod, and torch.compile."""
    from quack.epilogue.library import linear_act_mod
    import quack.gemm_interface as gi

    _skip_if_not_sm100()
    torch.manual_seed(0)
    # 1. Mixed formats + small/ragged N (N=64, N=320)
    for m, n, k in [(16, 64, 512), (32, 320, 512)]:
        a_hp = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b_hp = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / math.sqrt(k)
        A = BlockScaledOperand.quantize(a_hp, "mxfp8_e4m3")
        B = BlockScaledOperand.quantize(b_hp, "mxfp4").mT
        ref = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
        linear._call_cache.clear()
        out = gemm(A, B, tuned=False)
        assert next(iter(linear._call_cache.values()))[0].swapped is True
        assert _rel_err(out, ref) < 5e-3

    # 2. EpiMod (gemm_act + EpiMod.plan) takes swap_ab=True at small M
    a_hp = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16)
    b_hp = torch.randn(320, 512, device="cuda", dtype=torch.bfloat16) / math.sqrt(512)
    A = BlockScaledOperand.quantize(a_hp, "mxfp8_e4m3")
    B = BlockScaledOperand.quantize(b_hp, "mxfp4").mT
    ref = gemm_blockscaled_ref(A, B, out_dtype=torch.float32)
    mod = linear_act_mod("silu", gated=False)
    mod._call_cache.clear()
    pre, post = gemm_act(A, B, activation="silu", tuned=False)
    assert next(iter(mod._call_cache.values()))[0].swapped is True
    assert _rel_err(pre, ref) < 5e-3
    assert _rel_err(post, torch.nn.functional.silu(ref)) < 1e-2

    out_d = torch.empty(16, 320, device="cuda", dtype=torch.bfloat16)
    out_aux = torch.empty(16, 320, device="cuda", dtype=torch.bfloat16)
    plan = mod.plan(A, B, out={"D": out_d, "mAuxOut": out_aux})
    assert plan.swapped and plan.config.swap_ab
    plan.run(A, B, out={"D": out_d, "mAuxOut": out_aux})
    assert _rel_err(out_d, ref) < 5e-3

    # 3. Native dispatch builds a plan, not an eager _call_cache entry.
    from quack.gemm_runtime.torch_op import _GEMM_EPI_N

    seen_cfgs = []
    orig_plan = gi.linear.plan

    def spy_plan(*args, **kwargs):
        plan = orig_plan(*args, **kwargs)
        seen_cfgs.append(plan.config)
        return plan

    _GEMM_EPI_N.clear()
    monkeypatch.setattr(gi.linear, "plan", spy_plan)

    @torch.compile(fullgraph=True)
    def compiled_bs(a_q, a_sf, b_q, b_sf):
        Ao = BlockScaledOperand.from_parts(a_q, a_sf, "mxfp8_e4m3")
        Bo = BlockScaledOperand.from_parts(b_q, b_sf, "mxfp4").mT
        return gemm(Ao, Bo, tuned=False)

    out_c = compiled_bs(A.qdata, A.scale, B.qdata.mT, B.scale)
    assert len(seen_cfgs) == 1 and seen_cfgs[0].swap_ab
    assert _rel_err(out_c, ref) < 5e-3

    # 4. Negative control: quantized SFD output stays unswapped.
    A8, B8 = _quantized_operands("mxfp8_e4m3", 16, 512, 512, batched=False)
    linear._call_cache.clear()
    out_q = gemm(A8, B8, out_dtype="mxfp8_e4m3", tuned=False)
    assert next(iter(linear._call_cache.values()))[0].swapped is False
    ref_f32 = gemm_blockscaled_ref(A8, B8, out_dtype=torch.float32)
    assert _rel_err(out_q.dequantize(), ref_f32) < 0.1


@pytest.mark.long_running
@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
def test_blockscaled_gemm_tuned_small_m(fmt):
    """The autotuned space keeps blockscaled swap_ab configs (including mixed formats)."""
    _skip_if_not_sm100()
    A, B = _quantized_operands(fmt, 16, 512, 512, batched=False)
    named = dict(A=A.qdata, B=B.qdata, SFA=A.scale, SFB=B.scale, bs_format_a=fmt, bs_format_b=fmt)
    from quack.gemm_runtime.autotune import _get_tuner, _prune_for_mod

    configs = _get_tuner(linear, (), A.device).configs
    kept = _prune_for_mod(linear, None, configs, named)
    assert any(c.kwargs["config"].swap_ab for c in kept)
    mixed = _prune_for_mod(linear, None, configs, {**named, "bs_format_b": "mxfp4"})
    assert any(c.kwargs["config"].swap_ab for c in mixed)
    out = gemm(A, B, tuned=True)
    assert _rel_err(out, gemm_blockscaled_ref(A, B)) < 5e-3


def test_blockscaled_gemm_training_orientations():
    """The three GEMMs of a training linear (Y = X W^T), with the backward
    operands quantized along their reduction dims via blockscaled_quantize_dim0
    and consumed MN-major — data stays row-major throughout, only scales differ:
      fwd:   Y  = X W^T   (X, W rowwise)
      dgrad: dX = dY W    (dY rowwise, W dim0; B (N, K) n-major)
      wgrad: dW = dY^T X  (dY, X dim0; A (N, M) m-major, B (M, K) n-major)
    """
    torch.manual_seed(0)
    m, n, k = 256, 320, 512  # tokens, out-features, in-features
    X = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    W = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    dY = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

    def check(A, B, truth, label, quant_tol):
        out = gemm(A, B, tuned=False)
        ref = gemm_blockscaled_ref(A, B)  # exact dequant reference
        rel_kernel = (out.float() - ref.float()).abs().max() / ref.float().abs().max()
        assert rel_kernel < 5e-3, f"{label}: kernel vs dequant-ref rel={rel_kernel}"
        rel_quant = (out.float() - truth).norm() / truth.norm()
        assert rel_quant < quant_tol, f"{label}: vs bf16 truth rel={rel_quant}"

    # Rowwise (dim -1) quantizations: scales run along K of the (rows, K) view.
    rowwise = lambda t: BlockScaledOperand.from_parts(
        *blockscaled_quantize(t, "mxfp8_e4m3"), "mxfp8_e4m3"
    )
    # dim0 quantizations: scales run along dim 0 (the reduction dim of the
    # MN-major consumption), i.e. quant_dim=-2 on the (dim0, dim1) view; pass
    # directly as a B operand or as .mT for an A operand (.mT flips quant_dim).
    dim0 = lambda t: BlockScaledOperand.from_parts(
        *blockscaled_quantize_dim0(t, "mxfp8_e4m3"), "mxfp8_e4m3", quant_dim=-2
    )

    check(rowwise(X), rowwise(W).mT, X.float() @ W.float().T, "fwd", 0.04)
    check(rowwise(dY), dim0(W), dY.float() @ W.float(), "dgrad", 0.04)
    check(dim0(dY).mT, dim0(X), dY.float().T @ X.float(), "wgrad", 0.04)


# -- BlockScaledOperand-specific regressions (see AI/blockscaled_api.md section 10) --


def test_tuple_operand_rejected():
    """(data, scale_factor) tuple/list operands are removed: TypeError pointing
    at BlockScaledOperand, raised before any kernel work."""
    m, n, k = 256, 256, 256
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    with pytest.raises(TypeError, match="BlockScaledOperand"):
        gemm((A.qdata, A.scale), (B.qdata, B.scale), tuned=False)
    with pytest.raises(TypeError, match="no longer accepted"):
        gemm(A, [B.qdata, B.scale], tuned=False)
    with pytest.raises(TypeError, match="no longer accepted"):
        gemm_add((A.qdata, A.scale), B, torch.zeros(m, n, device="cuda"), tuned=False)


def test_nvfp4_per_tensor_scale_folding():
    """NVFP4 quantized with non-unit per-tensor scales, default alpha: the scales
    product must be folded into alpha automatically. Encodes the silent-accuracy
    trap where dropped scales leave every output off by scale_A * scale_B (all
    unit-scale tests stay green)."""
    m, n, k = 256, 256, 512
    torch.manual_seed(0)
    # Large magnitudes so the per-tensor scales are far from 1.
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 30.0
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 30.0
    xq = BlockScaledOperand.quantize(
        x, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(x.float().abs().amax())
    )
    wq = BlockScaledOperand.quantize(
        w, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(w.float().abs().amax())
    )
    assert xq.per_tensor_scale is not None and xq.per_tensor_scale.item() != 1.0
    out = gemm(xq, wq.mT, tuned=False)
    ref = gemm_blockscaled_ref(xq, wq.mT)
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, f"per-tensor-scale folding: rel_err={rel}"
    # The result must track the hp product (scales applied), not be off by scale_A*scale_B.
    hp = x.float() @ w.float().T
    rel_hp = (out.float() - hp).abs().max().item() / hp.abs().max().item()
    assert rel_hp < 0.2, f"per-tensor scales appear dropped: rel_err vs hp = {rel_hp}"
    # Explicit alpha composes multiplicatively with the folded per-tensor scales.
    out_a = gemm(xq, wq.mT, alpha=0.5, tuned=False)
    ref_a = gemm_blockscaled_ref(xq, wq.mT, alpha=0.5)
    rel_a = (out_a.float() - ref_a.float()).abs().max().item() / ref_a.float().abs().max().item()
    assert rel_a < 5e-3, f"per-tensor-scale+alpha: rel_err={rel_a}"

    # A prepared plan must fold the live alpha, not retain the scalar product
    # computed when the sample operands were bound.
    from quack.epilogue.library import linear

    plan = linear.plan(xq, wq.mT, out={"D": out}, alpha=1.0)
    plan.run(xq, wq.mT, out={"D": out}, alpha=0.5)
    assert _rel_err(out, ref_a) < 5e-3


def test_square_weight_orientation():
    """K == N square weight: the .mT idiom computes x @ w^T correctly, and the
    wrong-axis forms - shape-legal on square weights, previously silent garbage -
    are rejected via the operand's quant_dim (per-slot contraction-axis check)."""
    m, k = 256, 512  # n == k (square weight)
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    w = torch.randn(k, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    xq = BlockScaledOperand.quantize(x, "mxfp8_e4m3")
    wq = BlockScaledOperand.quantize(w, "mxfp8_e4m3")
    out = gemm(xq, wq.mT, tuned=False)
    ref = xq.dequantize(torch.float32) @ wq.dequantize(torch.float32).T
    rel = (out.float() - ref).abs().max().item() / ref.abs().max().item()
    assert rel < 5e-3, f"square-weight orientation: rel_err={rel}"
    # forgetting the .mT: B arrives quantized along its last dim (not K) -> rejected
    with pytest.raises(ValueError, match="B must be quantized along dim -2"):
        gemm(xq, wq, tuned=False)
    with pytest.raises(ValueError, match="B must be quantized along dim -2"):
        gemm_blockscaled_ref(xq, wq)
    with pytest.raises(TypeError, match="BlockScaledOperand"):
        gemm_blockscaled_ref((xq.qdata, xq.scale), wq.mT)
    # stray transpose on A: quantized along dim -2 (not K) -> rejected
    with pytest.raises(ValueError, match="A must be quantized along its last dim"):
        gemm(BlockScaledOperand.quantize(x.mT.contiguous(), "mxfp8_e4m3").mT, wq.mT, tuned=False)
    # quantize(dim=-2) builds the (K, N) B operand directly
    b_direct = BlockScaledOperand.quantize(w, "mxfp8_e4m3", dim=-2)
    out2 = gemm(xq, b_direct, tuned=False)
    ref2 = xq.dequantize(torch.float32) @ b_direct.dequantize(torch.float32)
    rel2 = (out2.float() - ref2).abs().max().item() / ref2.abs().max().item()
    assert rel2 < 5e-3, f"quantize(dim=-2) B operand: rel_err={rel2}"


def test_uint8_scale_view_construction():
    """An NVFP4 scale round-tripped through a uint8 view (e.g. a collective)
    must still compute as vec-16 e4m3. Encodes the old dtype-sniffing decode
    trap where uint8 was assumed to mean e8m0 (vec 32)."""
    m, n, k = 256, 256, 512
    A, B = _quantized_operands("nvfp4", m, n, k, batched=False)
    ref = gemm(A, B, tuned=False)
    A_u8 = BlockScaledOperand.from_parts(A.qdata, A.scale.view(torch.uint8), "nvfp4")
    assert A_u8.scale.dtype == torch.float8_e4m3fn  # canonicalized at construction
    out = gemm(A_u8, B, tuned=False)
    assert torch.equal(out, ref)


def _mixed_operand(fmt, rows, k, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    return BlockScaledOperand.quantize(x, fmt)


def _relayout_packed_operand(op, offset_bytes, row_pad_bytes):
    """Copy packed fp4/fp6 into a view with an explicit base offset and row pitch."""
    rows, storage_k = op.qdata.shape
    row_stride = storage_k + row_pad_bytes
    raw = torch.empty(
        offset_bytes + rows * row_stride,
        dtype=op.qdata.dtype,
        device=op.qdata.device,
    )
    qdata = raw[offset_bytes:].as_strided((rows, storage_k), (row_stride, 1))
    qdata.view(torch.uint8).copy_(op.qdata.view(torch.uint8))
    return BlockScaledOperand.from_parts(qdata, op.scale, op.format, orig_dtype=op.orig_dtype)


_MIXED_PAIRS = [
    # fp8 x fp8 (independent a/b dtypes, no sub-byte unpack)
    ("mxfp8_e4m3", "mxfp8_e5m2"),
    ("mxfp8_e5m2", "mxfp8_e4m3"),
    # packed fp4 x fp8 (sub-byte operand unpacked into 8-bit containers, both orders)
    ("mxfp4", "mxfp8_e4m3"),
    ("mxfp8_e4m3", "mxfp4"),
    ("mxfp4", "mxfp8_e5m2"),
    ("mxfp8_e5m2", "mxfp4"),
    # packed fp6 x fp8 (both orders)
    ("mxfp6_e2m3_packed", "mxfp8_e4m3"),
    ("mxfp8_e4m3", "mxfp6_e2m3_packed"),
    # both operands sub-byte: fp6 x fp6 (mixed and same-dtype), fp6 x fp4, fp4 x fp6
    ("mxfp6_e2m3_packed", "mxfp6_e3m2_packed"),
    ("mxfp6_e2m3_packed", "mxfp6_e2m3_packed"),
    ("mxfp6_e2m3_packed", "mxfp4"),
    ("mxfp4", "mxfp6_e3m2_packed"),
]


@pytest.mark.parametrize("fmt_pair", _MIXED_PAIRS)
@pytest.mark.parametrize(
    "shape_mnk",
    [
        (256, 512, 512),
        (448, 320, 512),  # M, N not multiples of 128 (padded SF rows)
        (256, 256, 8192),  # long K: sub-byte unpack + SF pipeline over many k-tiles
    ],
)
def test_blockscaled_gemm_mixed(fmt_pair, shape_mnk):
    """Mixed A/B element types (kind::mxf8f6f4 takes independent a/b dtypes on
    SM100 and SM120): fp8/fp4/fp6 pairings across {e4m3, e5m2, fp4, fp6_e2m3,
    fp6_e3m2}, including packed sub-byte operands (unpacked into 8-bit
    containers: TMA unpack on SM100, padded tensormaps + unpacking ldmatrix on
    SM120). Checked against both the blockscaled reference and the dequantized
    product. (Both-fp4 runs the single mxf4/mxf4nvf4 atom - scale config from the
    format - and is covered by test_blockscaled_gemm; nvfp4 pairs only with
    itself, see test_mixed_format_pairs.)"""
    fmt_a, fmt_b = fmt_pair
    m, n, k = shape_mnk
    A = _mixed_operand(fmt_a, m, k, seed=0)
    W = _mixed_operand(fmt_b, n, k, seed=1)
    out = gemm(A, W.mT, tuned=False)
    ref = gemm_blockscaled_ref(A, W.mT)
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, f"{fmt_a} x {fmt_b} {shape_mnk}: rel_err={rel}"
    ref_dq = A.dequantize(torch.float32) @ W.dequantize(torch.float32).T
    rel_dq = (out.float() - ref_dq).abs().max().item() / ref_dq.abs().max().item()
    assert rel_dq < 5e-3, f"{fmt_a} x {fmt_b} {shape_mnk}: rel_err vs dequant={rel_dq}"


def test_blockscaled_gemm_add_mixed():
    """Mixed operands (fp8 A x packed fp4 B) through the epilogue frontend."""
    m, n, k = 256, 256, 512
    A = _mixed_operand("mxfp8_e4m3", m, k, seed=0)
    B = _mixed_operand("mxfp4", n, k, seed=1).mT
    C = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    out = gemm_add(A, B, C, alpha=0.5, beta=2.0, tuned=False)
    ref = 0.5 * gemm_blockscaled_ref(A, B, out_dtype=torch.float32) + 2.0 * C.float()
    rel = (out.float() - ref).abs().max().item() / ref.abs().max().item()
    assert rel < 5e-3, f"mixed gemm_add: rel_err={rel}"


def test_blockscaled_gemm_m_major_a_fp4_b():
    """M-major fp8 A with packed fp4 B (which stays K-major). The scale tensor is
    layout-independent; only the qdata strides swap. test_blockscaled_gemm_major_modes
    covers fp8 x fp8."""
    m, n, k = 256, 320, 512
    A, _ = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    W = _mixed_operand("mxfp4", n, k, seed=1)
    ref = gemm_blockscaled_ref(A, W.mT)
    qa_mm = A.qdata.t().contiguous().t()  # (m, k) with M contiguous
    assert qa_mm.stride() == (1, m)
    out = gemm(BlockScaledOperand.from_parts(qa_mm, A.scale, A.format), W.mT, tuned=False)
    rel = _rel_err(out, ref)
    assert rel < 5e-3, f"m-major A x mxfp4: rel_err={rel}"


def _n_major_b(W):
    """(k, n) row-major view of an (n, k) quantized operand: the interface's .mT
    relabel makes it n-major B. The scale tensor is layout-independent."""
    qb_kn = W.qdata.t().contiguous()  # (k, n) with N contiguous
    return BlockScaledOperand.from_parts(qb_kn, W.scale, W.format, quant_dim=-2)


@pytest.mark.parametrize("fmt_a", ["mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "mxfp6_e2m3_packed"])
def test_blockscaled_gemm_b_n_major_bitwise(fmt_a):
    """N-major fp8 B must be bit-identical to K-major B on the same quantized
    operands, under every A format that pairs with fp8 B (same-dtype mxfp8, mixed
    e5m2 x e4m3, fp4 x fp8, fp6 x fp8). On SM120 N-major B goes through the
    transposing ldmatrix (GemmSm120._nmajor_b_tiled_copy)."""
    m, n, k = 256, 320, 512
    A = _mixed_operand(fmt_a, m, k, seed=0)
    W = _mixed_operand("mxfp8_e4m3", n, k, seed=1)
    out_kmaj = gemm(A, W.mT, tuned=False)
    out = gemm(A, _n_major_b(W), tuned=False)
    assert torch.equal(out, out_kmaj), (
        f"{fmt_a} x n-major fp8 B != k-major: "
        f"max_err={(out.float() - out_kmaj.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("unpack_side", ["a", "b"])
@pytest.mark.parametrize("unpack_fmt", ["mxfp4", "mxfp6_e2m3_packed"])
@pytest.mark.parametrize(
    "offset_bytes,row_pad_bytes",
    [(16, 0), (32, 16)],
    ids=["misaligned-base", "misaligned-row-stride"],
)
def test_mixed_unpack_alignment_rejected(unpack_side, unpack_fmt, offset_bytes, row_pad_bytes):
    """U4/U6 TMA unpack rejects bad bases/pitches before issuing a device instruction."""
    m = n = 128
    k = 512
    A = _mixed_operand(unpack_fmt if unpack_side == "a" else "mxfp8_e4m3", m, k, seed=0)
    W = _mixed_operand("mxfp8_e4m3" if unpack_side == "a" else unpack_fmt, n, k, seed=1)

    # Populate the pointer-agnostic plan cache before the offset-only case. The
    # compiled argument signature must still reject the misaligned replacement.
    if row_pad_bytes == 0:
        gemm(A, W.mT, tuned=False)
        torch.cuda.synchronize()
    if unpack_side == "a":
        A = _relayout_packed_operand(A, offset_bytes, row_pad_bytes)
    else:
        W = _relayout_packed_operand(W, offset_bytes, row_pad_bytes)

    unpack_qdata = A.qdata if unpack_side == "a" else W.qdata
    if unpack_fmt == "mxfp4" and row_pad_bytes == 16:
        assert unpack_qdata.stride(0) == 272

    with pytest.raises(ValueError) as exc_info:
        gemm(A, W.mT, tuned=False)
    assert "32" in str(exc_info.value)
    assert "cudaError" not in str(exc_info.value)
    torch.cuda.synchronize()


@pytest.mark.parametrize("unpack_side", ["a", "b"])
@pytest.mark.parametrize("unpack_fmt", ["mxfp4", "mxfp6_e2m3_packed"])
def test_mixed_unpack_aligned_padded_numeric(unpack_side, unpack_fmt):
    """A 32-byte-offset/padded packed view remains a valid unpack source."""
    m = n = 128
    k = 512
    A = _mixed_operand(unpack_fmt if unpack_side == "a" else "mxfp8_e4m3", m, k, seed=0)
    W = _mixed_operand("mxfp8_e4m3" if unpack_side == "a" else unpack_fmt, n, k, seed=1)
    if unpack_side == "a":
        A = _relayout_packed_operand(A, offset_bytes=32, row_pad_bytes=32)
    else:
        W = _relayout_packed_operand(W, offset_bytes=32, row_pad_bytes=32)

    unpack_qdata = A.qdata if unpack_side == "a" else W.qdata
    assert unpack_qdata.data_ptr() % 32 == 0
    assert all(stride == 1 or stride % 32 == 0 for stride in unpack_qdata.stride())
    out = gemm(A, W.mT, tuned=False)
    ref = gemm_blockscaled_ref(A, W.mT)
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, f"aligned padded {unpack_fmt} on {unpack_side}: rel_err={rel}"


def test_mixed_fp4_unpack_k_granule_rejected():
    """Packed sub-byte operands in mixed pairs require logical K % 128 == 0 (the
    TMA-unpack tensormap granule). K=320 satisfies the old quantization rule
    (K % 32 == 0) but violates the unpack granule: the mixed fp4 x fp8 pair must
    be rejected cleanly (ValueError from the compiled arg-spec binding for fp4,
    AssertionError from validate_blockscaled_sf for fp6), not crash or corrupt."""
    m, n, k = 256, 256, 320
    A = _mixed_operand("mxfp4", m, k, seed=0)
    W = _mixed_operand("mxfp8_e4m3", n, k, seed=1)
    with pytest.raises((ValueError, AssertionError)):
        gemm(A, W.mT, tuned=False)


def test_mixed_format_pairs():
    """A and B carry independent formats. nvfp4 pairs only with itself
    (kind::mxf4nvf4 - the e4m3 scales / vec-16 config is per-instruction) and
    is rejected with ValueError at the interface. Everything else - including
    packed sub-byte operands - is hardware-legal under kind::mxf8f6f4: the
    packed gmem operand is TMA-unpacked into 8-bit SMEM containers, so mixed
    packed-fp4 x fp8 pairs must NOT be rejected. (End-to-end numerics for the
    mixed matrix: test_blockscaled_gemm_mixed.)"""
    m, n, k = 256, 256, 512
    A8, B8 = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    A4, B4 = _quantized_operands("nvfp4", m, n, k, batched=False)
    # nvfp4's mxf4nvf4 kind requires nvfp4 on both operands
    with pytest.raises(ValueError, match="cannot pair"):
        gemm(A8, B4, tuned=False)
    with pytest.raises(ValueError, match="cannot pair"):
        gemm(A4, B8, tuned=False)
    # mixed packed-fp4 pairs are legal: pair legality maps to kind::mxf8f6f4
    from quack.blockscaled.operand import (
        MXFP4,
        MXFP6_E2M3_PACKED,
        MXFP8_E4M3,
        mma_kind_for_pair,
    )

    assert mma_kind_for_pair(MXFP4, MXFP8_E4M3) == "mxf8f6f4"
    assert mma_kind_for_pair(MXFP8_E4M3, MXFP4) == "mxf8f6f4"
    assert mma_kind_for_pair(MXFP4, MXFP6_E2M3_PACKED) == "mxf8f6f4"


def test_fp6_k_granule_rejected():
    """fp6 operands require logical K % 128 == 0 (the TMA unpack tensormap
    granule): host-side validation must fail with a clear message instead of a
    spec-binding error at compile. K=192 is quantizable (K % 32 == 0) but not
    unpackable."""
    m, n, k = 256, 256, 192
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    a6 = BlockScaledOperand.quantize(x, "mxfp6_e2m3_packed")
    b6 = BlockScaledOperand.quantize(w, "mxfp6_e3m2_packed")
    assert a6.qdata.shape == (m, 3 * k // 4)  # packed 6-bit storage
    with pytest.raises(AssertionError, match="divisible by 128"):
        gemm(a6, b6.mT, tuned=False)


def test_blockscaled_out_dtype_reserved():
    """out_dtype accepting a BlockScaledFormat is supported on gemm/gemm_add/
    gemm_act/gemm_norm_act/gemm_rms; gemm_dact and gemm_symmetric still reserve
    it, and unknown format names raise ValueError."""
    m, n, k = 256, 256, 512
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    from quack.blockscaled.operand import MXFP8_E4M3

    for out_dtype in (MXFP8_E4M3, "mxfp8_e4m3"):
        res = gemm(A, B, out_dtype=out_dtype, tuned=False)
        assert isinstance(res, BlockScaledOperand) and res.format.name == "mxfp8_e4m3"
    preact = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(NotImplementedError, match="not supported by this wrapper"):
        gemm_dact(A, B, preact, activation="relu", out_dtype="mxfp8_e4m3", tuned=False)
    with pytest.raises(NotImplementedError, match="not supported by this wrapper"):
        gemm_symmetric(A, A.mT, out_dtype="mxfp8_e4m3")
    with pytest.raises(ValueError, match="unknown blockscaled format"):
        gemm(A, B, out_dtype="fp8", tuned=False)


def test_e5m2_from_parts_kernel():
    """from_parts stays a valid e5m2 construction path (pre-quantized data
    with caller-provided scales): unit e8m0 scales, checked against the
    dequant reference."""
    m, n, k = 256, 256, 512
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

    # e8m0 biased exponent 127 == 1.0; from_parts canonicalizes the uint8 view
    unit_sf = lambda rows: pack_scale_2d_to_blocked_contig(
        torch.full((rows, k // 32), 127, dtype=torch.uint8, device="cuda")
    ).squeeze(0)
    xq = BlockScaledOperand.from_parts(x.to(torch.float8_e5m2), unit_sf(m), "mxfp8_e5m2")
    wq = BlockScaledOperand.from_parts(w.to(torch.float8_e5m2), unit_sf(n), "mxfp8_e5m2")
    out = gemm(xq, wq.mT, tuned=False)
    ref = gemm_blockscaled_ref(xq, wq.mT)
    rel = (out.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 5e-3, f"e5m2: rel_err={rel}"


@pytest.mark.parametrize("activation", ["relu", "swiglu"])
def test_gemm_act_per_tensor_scale_alpha(activation):
    """NVFP4 per-tensor scales compose with pre-activation alpha."""
    m, n, k = 256, 256, 512
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.float32)
    xq = BlockScaledOperand.quantize(
        x, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(x.float().abs().amax())
    )
    wq = BlockScaledOperand.quantize(
        w, "nvfp4", per_tensor_scale=nvfp4_per_tensor_scale(w.float().abs().amax())
    )
    alpha = 0.375
    ref_pre = gemm_blockscaled_ref(xq, wq.mT, alpha=alpha, out_dtype=torch.float32) + bias
    ref_post = (
        F.silu(ref_pre[..., ::2]) * ref_pre[..., 1::2]
        if activation == "swiglu"
        else F.relu(ref_pre)
    ).to(torch.bfloat16)

    def f(a, b):
        return gemm_act(a, b, bias=bias, activation=activation, alpha=alpha, tuned=False)

    for fn in (f, torch.compile(f, dynamic=False, fullgraph=True)):
        preact, postact = fn(xq, wq.mT)
        rel_pre = (preact.float() - ref_pre).abs().max() / ref_pre.abs().max()
        rel_post = (postact.float() - ref_post.float()).abs().max() / (
            ref_post.float().abs().max() + 1e-9
        )
        assert rel_pre < 5e-3, f"{activation}: preact rel_err={rel_pre}"
        assert rel_post < 1e-2, f"{activation}: postact rel_err={rel_post}"


def test_blockscaled_gemm_torch_compile_container():
    """BlockScaledOperand as a torch.compile graph input, fullgraph=True
    (attribute reads trace through the frozen dataclass; exercises the
    e8m0->uint8 Inductor workaround)."""
    m, n, k = 256, 256, 512
    A, B = _quantized_operands("mxfp8_e4m3", m, n, k, batched=False)
    ref = gemm(A, B, tuned=False)

    @torch.compile(dynamic=False, fullgraph=True)
    def f(a, b):
        return gemm(a, b, tuned=False)

    out = f(A, B)
    assert torch.equal(out, ref)


def test_blockscaled_quantize_in_graph():
    """Quantize + gemm in one full graph, including container construction."""
    m, n, k = 256, 256, 512
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5

    def f(x, w):
        xq = BlockScaledOperand.quantize(x, "mxfp8_e4m3")
        wq = BlockScaledOperand.quantize(w, "mxfp8_e4m3")
        return gemm(xq, wq.mT, tuned=False)

    ref = f(x, w)
    out = torch.compile(f, dynamic=False, fullgraph=True)(x, w)
    assert torch.equal(out, ref)


# -- Explicit tile/cluster sweeps through linear (raw tensors, SFA/SFB) --


@pytest.mark.parametrize(
    "tile_cluster",
    _TILE_CLUSTERS,
)
@pytest.mark.parametrize("seqlens_k", [[96, 160, 128], [100, 220, 65]])
def test_blockscaled_varlen_k_poisoned_sf_pad(seqlens_k, tile_cluster):
    """For mxfp8 one MMA instruction consumes exactly one SF k-block, so the
    kernel skips the instructions for pad blocks on the ragged last k-tile
    (their A/B values are TMA-zero-filled, contributing nothing) — pad scales
    are never consumed and the gmem SF pad may be arbitrary. Poison it with
    0xFF (e8m0 NaN): any pad byte reaching an MMA would turn whole output rows
    NaN via 0-value x NaN-scale products in the K tail. Instruction issue is a
    leader-only decision, so 2-CTA MMA (tile_M 256) is covered too."""

    (tile_m, tile_n), (cluster_m, cluster_n) = tile_cluster
    num_experts = len(seqlens_k)
    m, n, sf_vec = 256, 256, 32
    torch.manual_seed(0)
    a_ref_list, b_ref_list, mA, mB, SFA, SFB, cu_seqlens_k = create_blockscaled_varlen_k_operands(
        num_experts, 0, m, n, sf_vec, seqlens_k=seqlens_k, sf_pad_byte=0xFF
    )
    mD = torch.empty(num_experts, m, n, dtype=torch.bfloat16, device="cuda")
    linear(
        mA,
        mB.mT,
        out={"D": mD},
        config=GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            pingpong=False,
            is_dynamic_persistent=False,
        ),
        cu_seqlens_k=cu_seqlens_k,
        SFA=SFA,
        SFB=SFB,
        bs_format_a="mxfp8_e4m3",
        bs_format_b="mxfp8_e4m3",
    )
    torch.cuda.synchronize()
    assert not mD.isnan().any(), "NaN leaked from poisoned SF pad into the output"
    for i in range(num_experts):
        ref_i = a_ref_list[i] @ b_ref_list[i].T
        err = (mD[i].float() - ref_i).abs().max().item()
        assert err < 5e-3, f"poisoned pad seqlens_k={seqlens_k} expert={i} max_err={err}"


@pytest.mark.parametrize(
    "tile_cluster",
    _TILE_CLUSTERS,
)
@pytest.mark.parametrize(
    "fmt,b_major", [("mxfp8_e4m3", "k"), ("mxfp8_e4m3", "n"), ("mxfp4", "k"), ("nvfp4", "k")]
)
def test_blockscaled_varlen_m_tile_cluster(fmt, b_major, tile_cluster):
    """varlen_m through linear with explicit 1-CTA/2-CTA tile and cluster
    shapes (the interface picks one config per problem size). Small, non-aligned
    experts: SFA is the tile-aligned M-padded buffer passed as a
    (1, total_padded_rm, rk, 32, 4, 4) view."""

    (tile_m, tile_n), (cluster_m, cluster_n) = tile_cluster
    seqlens_m = [30, 300, 64, 200]
    ab_dtype, sf_dtype, sf_vec = _CUTLASS_DTYPES[fmt]
    num_experts = len(seqlens_m)
    n, k = 256, 256
    torch.manual_seed(0)
    a_ref_dq, b_ref_dq, mA, mB, SFA, SFB, cu_seqlens_m = create_blockscaled_varlen_m_operands(
        num_experts, 0, n, k, sf_vec, ab_dtype, sf_dtype, seqlens_m=seqlens_m, b_major=b_major
    )
    mD = torch.empty(sum(seqlens_m), n, dtype=torch.bfloat16, device="cuda")
    linear(
        mA,
        mB.permute(2, 0, 1).mT,
        out={"D": mD},
        config=GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            pingpong=False,
            is_dynamic_persistent=False,
        ),
        cu_seqlens_m=cu_seqlens_m,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=fmt,
        bs_format_b=fmt,
    )
    torch.cuda.synchronize()
    cu = cu_seqlens_m.tolist()
    ref = torch.cat([a_ref_dq[cu[i] : cu[i + 1]] @ b_ref_dq[i].T for i in range(num_experts)])
    err = (mD.float() - ref).abs().max().item()
    assert err < 5e-3, f"varlen_m {fmt} tile={tile_cluster} max_err={err}"


# -- Split-K --


@pytest.mark.parametrize("split_k_mode", ["serial", "parallel"])
@pytest.mark.parametrize("split_k", [2, 4])
@pytest.mark.parametrize("batched", [False, True])
def test_mxfp8_split_k(batched, split_k, split_k_mode):
    """MXFP8 block-scaled split-K: the dense finalizer-only split-K device path composes
    with block-scaled as-is (the SF loads ride the same k_tile_start-offset copy list as
    A/B; the accumulator is already descaled f32 before the epilogue). split-K must match
    the plain (split_k=1) MXFP8 kernel to within ~1 bf16 ULP and stay deterministic for
    serial."""

    mode = SplitKMode[split_k_mode.upper()]
    # Small M/N, large K -> the regime split-K targets. K a multiple of 32 (sf_vec).
    M, N, K = 256, 256, 8192
    L = 2 if batched else 1
    torch.manual_seed(0)
    shape_A = (L, M, K) if batched else (M, K)
    shape_W = (L, N, K) if batched else (N, K)
    A_hp = torch.randn(*shape_A, device="cuda", dtype=torch.bfloat16) * K**-0.5
    W_hp = torch.randn(*shape_W, device="cuda", dtype=torch.bfloat16) * K**-0.5
    A_q, A_sc = blockscaled_quantize(A_hp, "mxfp8_e4m3")
    W_q, W_sc = blockscaled_quantize(W_hp, "mxfp8_e4m3")
    A_op = BlockScaledOperand.from_parts(A_q, A_sc, "mxfp8_e4m3")
    B_op = BlockScaledOperand.from_parts(
        W_q, W_sc, "mxfp8_e4m3"
    ).mT  # B = (..., K, N) K-contig view

    ref = gemm_blockscaled_ref(A_op, B_op)
    base = gemm(A_op, B_op, tuned=False)  # plain (split_k=1) MXFP8 kernel
    out = gemm(A_op, B_op, split_k=split_k, split_k_mode=mode, tuned=False)
    assert out.shape == ((L, M, N) if batched else (M, N))

    # f32 partials accumulation -> split-K is no less accurate than the plain kernel.
    err = (out.float() - ref.float()).abs().max().item()
    base_err = (base.float() - ref.float()).abs().max().item()
    assert err < 2 * base_err + 5e-3, f"split-K err={err} vs base_err={base_err}"
    # Differs from the plain kernel only by f32 reassociation (~1 bf16 ULP at O(1)).
    assert (out.float() - base.float()).abs().max().item() < 1e-2

    if mode != SplitKMode.PARALLEL:  # arrival-order reduction is not deterministic
        for _ in range(3):
            out2 = gemm(A_op, B_op, split_k=split_k, split_k_mode=mode, tuned=False)
            assert torch.equal(out, out2), "serial split-K is not bitwise deterministic"


@pytest.mark.parametrize("fmt,K", [("mxfp8_e4m3", 288), ("mxfp4", 384), ("nvfp4", 384)])
def test_blockscaled_split_k_ragged_k(fmt, K):
    """With a ragged K only the split holding the last k-tile may skip pad-scale MMA
    instructions; applying the skip to every split's last tile dropped valid K."""

    M, N = 256, 256
    torch.manual_seed(0)
    A_q, A_sc = blockscaled_quantize(
        torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * K**-0.5, fmt
    )
    W_q, W_sc = blockscaled_quantize(
        torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * K**-0.5, fmt
    )
    A_op = BlockScaledOperand.from_parts(A_q, A_sc, fmt)
    B_op = BlockScaledOperand.from_parts(W_q, W_sc, fmt).mT
    ref = gemm_blockscaled_ref(A_op, B_op).float()
    base = gemm(A_op, B_op, tuned=False).float()
    out = gemm(A_op, B_op, split_k=2, split_k_mode=SplitKMode.SERIAL, tuned=False).float()
    base_err = (base - ref).abs().max().item()
    assert (out - ref).abs().max().item() < 2 * base_err + 5e-3


def test_blockscaled_residual_contract(monkeypatch, tmp_path):
    import quack.gemm_runtime.autotune as tuning

    a, b = _quantized_operands("mxfp8_e4m3", 128, 128, 4096, False)
    c = torch.randn(128, 128, device="cuda")
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        pingpong=False,
        device_capacity=get_device_capacity(c.device)[0],
    )
    # A single candidate bypasses pruning, including the split-K expansion.
    configs = [cfg, replace(cfg, is_dynamic_persistent=False)]
    monkeypatch.setattr(tuning, "_config_space", lambda mod, device: configs)
    monkeypatch.setattr(tuning, "_MOD_TUNERS", {})
    monkeypatch.setattr(linear, "_call_cache", {})
    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    result = gemm(a, b, c=c, split_k_mode=SplitKMode.SEPARATE)
    (tuner,) = tuning._MOD_TUNERS.values()
    assert len(tuner.configs_timings) == len(configs)
    direct = linear(a, b, c=c, config=cfg)["D"]
    assert result.dtype == direct.dtype == c.dtype
    ref = gemm_blockscaled_ref(a, b, out_dtype=torch.float32) + c
    assert _rel_err(result, ref) < 1e-3
    assert _rel_err(direct, ref) < 1e-3
    empty = BlockScaledOperand.from_parts(a.qdata[:0], a.scale[:0], a.format)
    with pytest.raises(TypeError, match="both A and B"):
        gemm(empty, c)
    with pytest.raises(ValueError, match="dim -2"):
        gemm(empty, b.mT)


def test_mxfp8_split_k_staged_rejected():
    """Reject SEPARATE in the planner and in direct kernel construction, not SERIAL."""
    from quack.gemm_kernel.sm100 import GemmSm100
    from quack.gemm_kernel.sm120 import GemmSm120

    a, b = _quantized_operands("mxfp8_e4m3", 256, 256, 2048, batched=False)
    out = gemm(a, b, split_k=2, split_k_mode=SplitKMode.SERIAL, tuned=False)
    ref = gemm_blockscaled_ref(a, b, out_dtype=torch.float32)
    assert (out - ref).abs().max() < 2 * (ref.bfloat16() - ref).abs().max() + 1e-4
    with pytest.raises(NotImplementedError, match="SEPARATE"):
        gemm(a, b, split_k=2, split_k_mode=SplitKMode.SEPARATE, tuned=False)
    for kernel in (GemmSm100, GemmSm120):
        with pytest.raises(AssertionError, match="block-scaled split_k does not support SEPARATE"):
            kernel(
                cutlass.Float32,
                cutlass.Float8E4M3FN,
                (128, 128),
                (1, 1, 1),
                sf_vec_size=32,
                split_k=2,
                split_k_mode=SplitKMode.SEPARATE,
            )
