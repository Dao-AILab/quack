# Copyright (C) 2026, Tri Dao.
"""Swap-AB grouped GEMM on ragged N (SM100): A = per-expert weights (E, M, K) k-major, B = the tokens
(total_n, K) expert-major with cu_seqlens_n, D (M, total_n) m-major. Formats: bf16 and mxfp8 (e4m3,
ue8m0 per 32 along K). Blockscaled B scales live in per-block atoms: even-split block j of expert e
owns the MMA's SF window at slot floor(cu[e] / tile_n) + e + j, so every tile's window starts at an
atom boundary."""

from types import SimpleNamespace

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Float32

from quack.blockscaled.quantize import to_mx
from quack.compile_utils import make_fake_stream
from quack.cute_dsl_utils import get_device_capacity, get_max_active_clusters
from quack.gemm import gemm
from quack.gemm_default_epi import GemmDefaultSm100
from quack.gemm_tvm_ffi_utils import (
    make_fake_gemm_tensors,
    make_fake_scheduler_args,
    make_fake_varlen_args,
    make_scheduler_args,
    make_varlen_args,
    varlen_n_sf_atoms,
)

sm100_only = pytest.mark.skipif(
    not torch.cuda.is_available() or get_device_capacity(torch.device("cuda"))[0] not in (10, 11),
    reason="varlen_n (runtime-N MMA) is SM100 only",
)
H, I = 1024, 512
COUNTS = [300, 520, 64, 700, 5]  # thin, one-block, multi-block experts; ragged last blocks


def blocked_sf(scale):
    """(rows, sf_k), rows % 128 == 0 -> the kernel's (rm, rk, 32, 4, 4) blocked atoms (sf_k padded to 4)."""
    rows, sf_k = scale.shape
    rm, rk = rows // 128, -(-sf_k // 4)
    out = torch.zeros(rm, rk, 32, 4, 4, dtype=torch.uint8, device=scale.device)
    r = torch.arange(rows, device=scale.device)[:, None]
    k = torch.arange(sf_k, device=scale.device)[None, :]
    out[r // 128, k // 4, r % 32, (r // 32) % 4, k % 4] = scale.view(torch.uint8)
    return out.view(scale.dtype)


def stack_sf(scales):
    """Per-expert blocked atoms, stacked through a byte view (no e8m0 cat kernel)."""
    return torch.stack([blocked_sf(s).view(torch.uint8) for s in scales]).view(scales.dtype)


def quantize(x, fmt):
    """(..., K) bf16 -> (values, 2-D scales or None, fp32 dequantized)."""
    if fmt == "bf16":
        return x, None, x.float()
    q, s = to_mx(x, 32)
    return q, s, q.float() * s.float().repeat_interleave(32, dim=-1)


def make_problem(device):
    p = SimpleNamespace(E=len(COUNTS), counts=torch.tensor(COUNTS))
    p.total = int(p.counts.sum())
    p.cu = torch.cat([torch.zeros(1, dtype=torch.int32), p.counts.cumsum(0).to(torch.int32)])
    p.cu = p.cu.to(device)
    return p


def assert_bf16_close(got, ref, msg):
    assert (got.float() - ref).abs().max() < 2 * (
        ref.bfloat16().float() - ref
    ).abs().max() + 1e-3, msg


@sm100_only
@pytest.mark.parametrize("fmt", ["bf16", "mxfp8"])
def test_varlen_n_gemm(fmt):
    """quack.gemm.gemm with cu_seqlens_n and y.T as the m-major D; mxfp8 passes the scales."""
    device = torch.device("cuda")
    torch.random.manual_seed(1)
    p = make_problem(device)
    w = torch.randn(p.E, H, I, device=device, dtype=torch.bfloat16) * 0.05
    x = torch.randn(p.total, I, device=device, dtype=torch.bfloat16)
    w_q, w_s, w_dq = quantize(w, fmt)
    x_q, x_s, x_dq = quantize(x, fmt)
    y = torch.empty(p.total, H, device=device, dtype=torch.bfloat16)
    sfs = {}
    if fmt == "mxfp8":
        sfs = dict(
            SFA=stack_sf(w_s),
            SFB=varlen_n_sf_atoms(x_s, p.cu, 256),
            bs_format_a="mxfp8_e4m3",
            bs_format_b="mxfp8_e4m3",
        )
    gemm(w_q, x_q, y.T, None, None, 256, 256, 2, 1, cu_seqlens_n=p.cu, **sfs)
    torch.cuda.synchronize()
    for e in range(p.E):
        ref = x_dq[p.cu[e] : p.cu[e + 1]] @ w_dq[e].T
        assert_bf16_close(y[p.cu[e] : p.cu[e + 1]], ref, f"expert {e}")


@sm100_only
def test_varlen_n_batch_idx_permute():
    """batch_idx_permute reorders the experts' schedule; the output is unchanged."""
    device = torch.device("cuda")
    torch.random.manual_seed(1)
    p = make_problem(device)
    w = torch.randn(p.E, H, I, device=device, dtype=torch.bfloat16) * 0.05
    x = torch.randn(p.total, I, device=device, dtype=torch.bfloat16)
    y = torch.empty(p.total, H, device=device, dtype=torch.bfloat16)
    perm = torch.tensor([3, 0, 4, 1, 2], dtype=torch.int32, device=device)
    gemm(w, x, y.T, None, None, 256, 256, 2, 1, cu_seqlens_n=p.cu, batch_idx_permute=perm)
    torch.cuda.synchronize()
    for e in range(p.E):
        ref = x[p.cu[e] : p.cu[e + 1]].float() @ w[e].float().T
        assert_bf16_close(y[p.cu[e] : p.cu[e + 1]], ref, f"expert {e}")


@sm100_only
@pytest.mark.parametrize("use_clc", [True, False])
def test_varlen_n_schedulers(use_clc):
    """The kernel compiled directly, under CLC and under the static schedule."""
    device = torch.device("cuda")
    torch.random.manual_seed(1)
    bf16 = cutlass.BFloat16
    kernel = GemmDefaultSm100(Float32, bf16, (256, 256), (2, 1, 1), use_clc_persistence=use_clc)
    kernel.b_transposed = kernel.a_transposed = kernel.cd_transposed = False
    kernel.cd_packed = None
    mA, mB, mD, mC, _, _, _, l = make_fake_gemm_tensors(
        bf16, bf16, bf16, None, "k", "k", "m", "n", varlen_n=True
    )
    fn = cute.compile(
        kernel,
        mA,
        mB,
        mD,
        mC,
        GemmDefaultSm100.EpilogueArguments(),
        make_fake_scheduler_args(False, False, l),
        make_fake_varlen_args(False, False, False, None, varlen_n=True),
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )
    p = make_problem(device)
    w = torch.randn(p.E, H, I, device=device, dtype=torch.bfloat16) * 0.05
    x = torch.randn(p.total, I, device=device, dtype=torch.bfloat16)
    y = torch.empty(p.total, H, device=device, dtype=torch.bfloat16)
    clusters = get_max_active_clusters(2, get_device_capacity(device))
    fn(
        w,
        x,
        y.T,
        None,
        GemmDefaultSm100.EpilogueArguments(),
        make_scheduler_args(clusters, 8, None),
        make_varlen_args(None, None, None, cu_seqlens_n=p.cu),
    )
    torch.cuda.synchronize()
    for e in range(p.E):
        ref = x[p.cu[e] : p.cu[e + 1]].float() @ w[e].float().T
        assert_bf16_close(y[p.cu[e] : p.cu[e + 1]], ref, f"expert {e}")
