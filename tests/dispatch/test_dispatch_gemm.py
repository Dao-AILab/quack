# Copyright (c) 2026, QuACK team.
"""GEMM served by quack.dispatch (quack::gemm_epi_n): what compile_call records, and what
resolve() decides when the graph runs."""

from __future__ import annotations

import pytest
import torch
from quack.cute_dsl_utils import get_compile_target_capacity, get_device_capacity
from cutlass import BFloat16 as cutlass_bf16
import torch.nn.functional as F
from quack.gemm_config import default_config
from quack.gemm_interface import gemm, gemm_act, gemm_add
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.library import dgelu_dbias_mod, residual_epi, scaled_mm
from quack.epilogue.ops import ColVecReduce, RowVecLoad, Scalar
from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm_rms, gemm_symmetric

from dispatch_utils import (
    _delta,
    BF,
    _gemm_op,
    _g,
    _close,
    _mm,
    _tup,
    _varlen_ref,
    _rms_ref,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_device_capacity(torch.device("cuda"))[0] < 9,
    reason="GEMM launch recipes require SM90+; GemmSm80.__call__ is not implemented",
)

# QUACK_ARCH=120 on an H100 changes dispatch, not the available MMA instructions.
requires_blockscaled = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_device_capacity()[0] not in (10, 11, 12)
    or get_compile_target_capacity()[0] < 10,
    reason="blockscaled MMA requires an SM100+ compile target",
)


def _check_dispatch(d, calls, misses=None):
    if misses is not None:
        assert d.get("misses", 0) == misses, d
    assert d.get("body", 0) == 0 and d.get("hits", 0) + d.get("misses", 0) == calls, d


@requires_blockscaled
@pytest.mark.parametrize(
    "fmt_a,fmt_b,swap",
    [
        ("mxfp8_e4m3", "mxfp8_e4m3", False),
        ("mxfp8_e4m3", "mxfp8_e5m2", True),
        ("mxfp4", "mxfp4", False),
        ("nvfp4", "nvfp4", False),
        ("mxfp8_e4m3", "mxfp4", False),
        ("mxfp6_e3m2_packed", "mxfp8_e4m3", True),
    ],
)
def test_blockscaled_dispatch(fmt_a, fmt_b, swap):
    """The native recipe binds live packed values and scales, including swapped slots."""
    from quack.blockscaled import BlockScaledOperand

    cap = get_device_capacity(torch.device("cuda"))[0]
    cfg = GemmConfig(tile_m=128, tile_n=128, cluster_m=1, swap_ab=swap, device_capacity=cap)
    fn = torch.compile(lambda a, b: gemm(a, b, config=cfg), fullgraph=True, dynamic=False)
    op = _gemm_op()
    before = op.stats()
    for _ in range(2):
        a = BlockScaledOperand.quantize(_g(192, 512), fmt_a)
        b = BlockScaledOperand.quantize(_g(256, 512), fmt_b).mT
        if swap:
            a = BlockScaledOperand.from_parts(a.qdata, a.scale.unsqueeze(0), fmt_a)
        ref = a.dequantize(torch.float32) @ b.dequantize(torch.float32)
        got = fn(a, b)
        assert (got.float() - ref).abs().max() < 5e-3 * ref.abs().max()
        assert torch.equal(got, gemm(a, b, config=cfg))
    _check_dispatch(_delta(op, before), 2)


@requires_blockscaled
def test_blockscaled_varlen_dispatch():
    """The raw mod binds padded A scales and one B scale grid per sequence."""
    import cutlass
    from quack.blockscaled.utils import create_blockscaled_varlen_m_operands
    from quack.epilogue.library import identity_epi

    lengths = [96, 160, 64]
    ar, br, a, b, sa, sb, cu = create_blockscaled_varlen_m_operands(
        len(lengths),
        0,
        256,
        256,
        32,
        cutlass.Float8E4M3FN,
        cutlass.Float8E8M0FNU,
        seqlens_m=lengths,
        b_major="k",
    )

    def run(a, b, sa, sb, cu):
        return identity_epi(
            a,
            b,
            SFA=sa,
            SFB=sb,
            bs_format_a="mxfp8_e4m3",
            bs_format_b="mxfp8_e4m3",
            cu_seqlens_m=cu,
            tuned=False,
            out_dtype=BF,
        )["D"]

    before = _gemm_op().stats()
    got = torch.compile(run, fullgraph=True)(a, b.permute(2, 1, 0), sa, sb, cu)
    ref = torch.cat([x @ w.T for x, w in zip(ar.split(lengths), br)])
    assert (got.float() - ref).abs().max() < 5e-3 * ref.abs().max()
    _check_dispatch(_delta(_gemm_op(), before), 1)


@requires_blockscaled
def test_blockscaled_bucketed_tuning(monkeypatch, tmp_path):
    """Eager and native calls share one tuning decision per logical K and format pair."""
    from quack.blockscaled import BlockScaledOperand
    from quack.gemm_runtime import autotune
    from quack.gemm_runtime.torch_op import _COMPILE_TUNE_CACHE

    cap = get_device_capacity(torch.device("cuda"))[0]
    configs = [
        GemmConfig(tile_n=128, cluster_m=1, swap_ab=swap, device_capacity=cap)
        for swap in (False, True)
    ]
    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(autotune, "_config_space", lambda mod, device: configs)
    monkeypatch.setattr(autotune, "_MOD_TUNERS", {})
    fn = lambda a, b: gemm(a, b, tuned=True, m_bins=(128, 256), split_k=1)
    compiled = torch.compile(fn, fullgraph=True)
    b = BlockScaledOperand.quantize(_g(256, 512), "mxfp8_e4m3").mT
    _COMPILE_TUNE_CACHE.clear()
    try:
        before = _gemm_op().stats()
        for fmt in ("mxfp6_e3m2_packed", "mxfp6_e2m3_packed"):
            for m, run in ((148, fn), (192, compiled)):
                a = BlockScaledOperand.quantize(_g(m, 512), fmt)
                ref = a.dequantize(torch.float32) @ b.dequantize(torch.float32)
                assert (run(a, b).float() - ref).abs().max() < 5e-3 * ref.abs().max()
        _check_dispatch(_delta(_gemm_op(), before), 2)
        assert len(_COMPILE_TUNE_CACHE) == 2
        assert {k[3:6] for k in _COMPILE_TUNE_CACHE} == {(256, 256, 512)}
    finally:
        _COMPILE_TUNE_CACHE.clear()


def _gemm_cases(M=192, N=512, K=384):
    A, B, C, bias, W = _g(M, K), _g(K, N), _g(M, N), _g(N), _g(N, K)
    cfg = default_config(A.device)
    return {
        "plain": (lambda a, b: gemm(a, b, tuned=False), (A, B), lambda a, b: _mm(a, b)),
        "bias": (
            lambda a, b, bi: gemm(a, b, bias=bi, tuned=False),
            (A, B, bias),
            lambda a, b, bi: _mm(a, b) + bi.float(),
        ),
        "add": (
            lambda a, b, c: gemm_add(a, b, c, alpha=0.5, beta=0.25, tuned=False),
            (A, B, C),
            lambda a, b, c: 0.5 * _mm(a, b) + 0.25 * c.float(),
        ),
        "act": (
            lambda a, b: gemm_act(a, b, activation="silu", tuned=False)[1],
            (A, B),
            lambda a, b: F.silu(_mm(a, b)),
        ),
        "config": (
            lambda a, b: gemm(a, b, config=cfg, tuned=False),
            (A, B),
            lambda a, b: _mm(a, b),
        ),
        "weight_T": (lambda a, w: gemm(a, w.T, tuned=False), (A, W), lambda a, w: _mm(a, w.T)),
    }


@pytest.mark.parametrize("cpp_wrapper", [False, True])
@pytest.mark.parametrize("name", ["plain", "bias", "add", "act", "config", "weight_T"])
def test_gemm_compiled_matches_reference(name, cpp_wrapper):
    op = _gemm_op()
    fn, args, ref = _gemm_cases()[name]
    c = torch.compile(fn, fullgraph=True, options={"cpp_wrapper": True} if cpp_wrapper else {})
    s0 = op.stats()
    for _ in range(3):
        got = c(*args)
    _close(got, ref(*args))
    assert torch.equal(got, fn(*args)), "compiled result differs from eager quack"
    _check_dispatch(_delta(op, s0), 3)


@pytest.mark.parametrize("cpp_wrapper", [False, True])
def test_gemm_varying_m_one_graph(cpp_wrapper):
    """Decode / varlen-style M: one compiled graph; Python runs once per M bucket."""
    op = _gemm_op()
    K, N = 256, 384
    B, bias = _g(K, N), _g(N)
    opts = {"cpp_wrapper": True} if cpp_wrapper else {}
    bins = (8, 64, 512)

    def run(fn, sizes, expect_misses):
        c = torch.compile(fn, fullgraph=True, options=opts)
        a0 = _g(5, K)
        torch._dynamo.mark_dynamic(a0, 0)  # only M is dynamic, as in decode / varlen
        c(a0, B, bias)
        c(_g(6, K), B, bias)
        op.clear()
        s0 = op.stats()
        with torch._dynamo.config.patch(error_on_recompile=True):
            for M in sizes:
                a = _g(M, K)
                _close(c(a, B, bias), _mm(a, B) + bias.float())
        _check_dispatch(_delta(op, s0), len(sizes), expect_misses)

    sizes = (2, 3, 7, 8, 9, 40, 64, 65, 300, 512, 513, 2000, 7, 300)
    # Bucketed by m_bins: (0, 8], (8, 64], (64, 512], (512, inf)
    run(lambda a, b, bi: gemm(a, b, bias=bi, tuned=False, m_bins=bins), sizes, 4)
    # A given config makes every decision independent of M: one key for all sizes.
    cfg = default_config(B.device)
    run(lambda a, b, bi: gemm(a, b, bias=bi, config=cfg, tuned=False), sizes, 1)


def test_gemm_runtime_scalars_are_not_in_the_key():
    """alpha / beta reach the kernel as launch-time scalars: new values, same key."""
    op = _gemm_op()
    A, B, C = _g(64, 256), _g(256, 256), _g(64, 256)
    c = torch.compile(lambda a, b, c_, al, be: gemm_add(a, b, c_, alpha=al, beta=be, tuned=False))
    c(A, B, C, 0.5, 0.25)
    s0 = op.stats()
    for al, be in [(0.5, 0.25), (2.0, -1.0), (0.125, 3.0)]:
        _close(c(A, B, C, al, be), al * _mm(A, B) + be * C.float(), tol=5e-2)
    _check_dispatch(_delta(op, s0), 3, misses=0)


def test_gemm_misaligned_input_raises_like_eager():
    """A misaligned A cannot take a recorded launch: the key says so, and the Python body
    rejects it with the same error eager GEMM gives. (The view is made inside the graph:
    Inductor realigns misaligned graph *inputs* itself.)"""
    op = _gemm_op()
    K, N, M = 256, 256, 32
    B = _g(K, N)
    buf = _g(M * K + 1)
    with pytest.raises(ValueError, match="Misaligned Tensor data"):
        gemm(buf[1:].view(M, K), B, tuned=False)
    c = torch.compile(lambda buf, b: gemm(buf[1:].view(M, K), b, tuned=False), fullgraph=True)
    s0 = op.stats()
    for _ in range(2):
        with pytest.raises(Exception, match="Misaligned Tensor data"):
            c(buf, B)
    d = _delta(op, s0)
    assert d.get("body") == 2 and d.get("hits", 0) == 0, d


def test_linear_func_forward_backward_matches_reference():
    from quack.linear import linear_func

    op = _gemm_op()
    x0 = torch.randn(96, 256, device="cuda", dtype=BF)
    w0 = torch.randn(192, 256, device="cuda", dtype=BF) / 16
    c = torch.compile(lambda a, b: linear_func(a, b, tuned=False), fullgraph=True)
    s0 = op.stats()
    for _ in range(3):
        x, w = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        c(x, w).float().square().sum().backward()
    xr, wr = x0.float().requires_grad_(True), w0.float().requires_grad_(True)
    (xr @ wr.T).square().sum().backward()
    _close(x.grad, xr.grad, tol=5e-2)
    torch.testing.assert_close(w.grad.float(), wr.grad, atol=0.5, rtol=5e-2)
    d = _delta(op, s0)
    # The two backward GEMMs use the dynamic scheduler. Before SM100 that needs a
    # semaphore buffer per call, so they take the Python body: 2 a step.
    if get_device_capacity(torch.device("cuda"))[0] == 9:
        assert d.get("body", 0) == 6 and d["hits"] > 0, d
    else:
        _check_dispatch(d, 9)


def _dgelu_dbias(a, b, preact):
    """dx = (a @ b) * gelu'(preact), gelu(preact), and dbias = dx summed over M. The sum is a
    RowVecReduce: per-M-tile partials, the one sink geometry that ties M down."""
    res = dgelu_dbias_mod(a, b, preact=preact, tuned=False)
    return res["D"], res["postact"], res["dbias"]


def _dgelu_dbias_ref(a, b, c):
    c32 = c.float().requires_grad_(True)
    with torch.enable_grad():
        act = F.gelu(c32, approximate="tanh")
        (dact,) = torch.autograd.grad(act.sum(), c32)
    dx = _mm(a, b) * dact
    return dx, act.detach(), dx.sum(dim=0)


def _gemm_wide_cases(M=192, N=512, K=384, L=3):
    A, B, bias = _g(M, K), _g(K, N), _g(N)
    A3, B3 = _g(L, M, K), _g(L, K, N)
    # VecLoad copies 32 bits: bf16 pairs, but individual fp32 scales.
    bias3 = _g(L, N + 2)[:, 2:]
    sa = (torch.rand(1, 2 * M, device="cuda") + 0.5)[:, 1::2]
    sb = (torch.rand(1, 1, device="cuda") + 0.5).expand(1, N)
    # Contiguous, but only 4-byte aligned.
    cu = torch.tensor([-1, 0, 50, 96, M], device="cuda", dtype=torch.int32)[1:]
    cfg = default_config(A.device)
    cap = get_device_capacity(A.device)[0]  # quack's arch (QUACK_ARCH-aware), not the GPU's
    swap = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        swap_ab=True,
        pingpong=(cap == 9),
        is_dynamic_persistent=(cap >= 10),
        device_capacity=cap,
    )
    bmm = lambda a, b: torch.bmm(a.float(), b.float())
    return {
        "batched": (lambda a, b: gemm(a, b, tuned=False), (A3, B3), bmm),
        "batched_config": (lambda a, b: gemm(a, b, config=cfg, tuned=False), (A3, B3), bmm),
        "batched_bias": (
            lambda a, b, bi: gemm(a, b, bias=bi, tuned=False),
            (A3, B3, bias3),
            lambda a, b, bi: bmm(a, b) + bi.float()[:, None],
        ),
        "varlen": (
            lambda a, b, c: gemm(a, b, cu_seqlens_m=c, tuned=False),
            (A, B3, cu),
            _varlen_ref,
        ),
        "rms": (lambda a, b: gemm_rms(a, b, tuned=False), (A, B), _rms_ref),
        "rms_config": (lambda a, b: gemm_rms(a, b, config=cfg, tuned=False), (A, B), _rms_ref),
        "swap_ab": (
            lambda a, b, bi: gemm(a, b, bias=bi, config=swap, tuned=False),
            (A, B, bias),
            lambda a, b, bi: _mm(a, b) + bi.float(),
        ),
        "row_col": (
            lambda a, b, s_a, s_b: scaled_mm(a, b, sa=s_a, sb=s_b, tuned=False)["D"],
            (A, B, sa, sb),
            lambda a, b, s_a, s_b: _mm(a, b) * s_a.T * s_b,
        ),
        "tile": (
            lambda a, b, r: residual_epi(a, b, res=r, tuned=False)["D"],
            (A, B, _g(M, N)),
            lambda a, b, r: _mm(a, b) + r.float(),
        ),
        "m_tiled_sink": (_dgelu_dbias, (A, B, _g(M, N, scale=1.0)), _dgelu_dbias_ref),
    }


_WIDE = [
    "batched",
    "batched_config",
    "batched_bias",
    "varlen",
    "rms",
    "rms_config",
    "swap_ab",
    "row_col",
    "tile",
    "m_tiled_sink",
]


@pytest.mark.parametrize("cpp_wrapper", [False, True])
@pytest.mark.parametrize("name", _WIDE)
def test_gemm_wide_compiled_matches_reference(name, cpp_wrapper):
    op = _gemm_op()
    fn, args, ref = _gemm_wide_cases()[name]
    c = torch.compile(fn, fullgraph=True, options={"cpp_wrapper": True} if cpp_wrapper else {})
    s0 = op.stats()
    for _ in range(3):
        got = _tup(c(*args))
    d = _delta(op, s0)
    for g, r, e in zip(got, _tup(ref(*args)), _tup(fn(*args)), strict=True):
        # Sums over M or N of bf16-rounded products: looser than a single element.
        _close(g, r, tol=2e-2 if g.dtype == BF else 6e-2)
        # Host-side finalizers (rsqrt, sums) are fused by Inductor: equal up to fp32 ulps.
        torch.testing.assert_close(g, e, atol=0, rtol=0 if g.dtype == BF else 1e-5)
    _check_dispatch(d, 3)


@pytest.mark.parametrize("config", [False, True])
def test_gemm_sink_follows_a_dynamic_m(config):
    """gemm_rms's partials are (M, n_tiles): M is free in their key as in A's and D's, so
    one graph and one recipe serve every M."""
    op = _gemm_op()
    K, N = 256, 384
    B = _g(K, N)
    cfg = default_config(B.device) if config else None
    c = torch.compile(lambda a, b: gemm_rms(a, b, config=cfg, tuned=False), fullgraph=True)
    a0 = _g(5, K)
    torch._dynamo.mark_dynamic(a0, 0)
    c(a0, B)
    c(_g(6, K), B)
    op.clear()
    s0 = op.stats()
    sizes = (3, 64, 300, 1000, 64)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for M in sizes:
            a = _g(M, K)
            d_out, rstd = c(a, B)
            acc, rstd_ref = _rms_ref(a, B)
            _close(d_out, acc)
            _close(rstd, rstd_ref, tol=6e-2)
    _check_dispatch(_delta(op, s0), len(sizes), misses=1)


def test_gemm_m_tiled_sink_keeps_m_exact():
    """Per-M-tile partials are shaped by M, so M stays in the key: a recipe per M, each
    validated against that M."""
    op = _gemm_op()
    K, N = 256, 384
    B = _g(K, N)
    c = torch.compile(_dgelu_dbias, fullgraph=True)
    a0, c0 = _g(5, K), _g(5, N, scale=1.0)
    torch._dynamo.mark_dynamic(a0, 0)
    torch._dynamo.mark_dynamic(c0, 0)
    c(a0, B, c0)
    c(_g(6, K), B, _g(6, N, scale=1.0))
    op.clear()
    s0 = op.stats()
    sizes = (64, 300, 64, 300, 1000)
    for M in sizes:
        a, pre = _g(M, K), _g(M, N, scale=1.0)
        for got, ref in zip(c(a, B, pre), _dgelu_dbias_ref(a, B, pre), strict=True):
            _close(got, ref, tol=2e-2 if got.dtype == BF else 6e-2)
    _check_dispatch(_delta(op, s0), len(sizes), misses=3)


def test_gemm_varlen_sequence_count_mismatch_raises():
    """B's batch must match cu_seqlens_m: the key shows the mismatch and the body raises."""
    K, N = 256, 384
    A, cu = _g(192, K), torch.tensor([0, 96, 192], device="cuda", dtype=torch.int32)
    B = _g(2, K, N)
    torch._dynamo.mark_dynamic(B, 0)
    torch._dynamo.mark_dynamic(cu, 0)
    c = torch.compile(lambda a, b, c_: gemm(a, b, cu_seqlens_m=c_, tuned=False), fullgraph=True)
    _close(c(A, B, cu), _varlen_ref(A, B, cu))
    shared = _g(K, N).unsqueeze(0)  # one weight for every sequence, no copy
    _close(c(A, shared.expand(2, -1, -1), cu), _varlen_ref(A, shared.expand(2, -1, -1), cu))
    for bad in (_g(1, K, N), shared, shared.expand(3, -1, -1)):
        with pytest.raises(ValueError, match="per-sequence"):
            gemm(A, bad, cu_seqlens_m=cu, tuned=False)
        with pytest.raises((RuntimeError, ValueError), match="per-sequence"):
            c(A, bad, cu)


def test_gemm_invalid_operand_raises_like_eager():
    """A bias of the wrong length is not a plannable call: it goes to the body, whose
    body reports it against the real tensors, every time."""
    op = _gemm_op()
    A, B, bad = _g(64, 256), _g(256, 384), _g(1, 392)
    fn = lambda a, b, bi: gemm(a, b, bias=bi, tuned=False)
    with pytest.raises(ValueError, match="bias must have shape"):
        fn(A, B, bad)
    c = torch.compile(fn, fullgraph=True)
    s0 = op.stats()
    for _ in range(2):
        with pytest.raises(Exception, match="bias must have shape"):
            c(A, B, bad)
    d = _delta(op, s0)
    assert d.get("hits", 0) == 0 and d.get("body") == 2, d


def test_gemm_requires_grad_keeps_the_autograd_error():
    """A direct gemm on leaves that require grad must keep failing in backward: such a
    call is not routed to the (mutating) native op."""
    import warnings

    op = _gemm_op()
    A, B = _g(64, 256).requires_grad_(True), _g(256, 384).requires_grad_(True)
    c = torch.compile(lambda a, b: gemm(a, b, tuned=False), fullgraph=True)
    s0 = op.stats()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Error detected in", category=UserWarning)
        with pytest.raises(RuntimeError, match="autograd"):
            c(A, B).sum().backward()
    assert _delta(op, s0) == {}


def test_gemm_symmetric_is_not_served_natively():
    """A mod with a kernel_mixin (symmetric GEMM) keeps its Python op."""
    op = _gemm_op()
    A = _g(256, 256)
    B = A.T.contiguous()
    c = torch.compile(lambda a, b: gemm_symmetric(a, b, tuned=False), fullgraph=True)
    s0 = op.stats()
    got = c(A, B)
    assert torch.equal(got, gemm_symmetric(A, B, tuned=False))
    _close(got, _mm(A, B))
    assert _delta(op, s0) == {}


def test_gemm_caller_sink_is_bound_like_an_output():
    """A caller's partial buffer is an output like D: every element written, M free."""
    from quack.epilogue.library import sq_reduce_mod

    op = _gemm_op()
    sq = sq_reduce_mod()
    K, N = 256, 384
    B = _g(K, N)
    cfg = default_config(B.device)
    n_tiles = -(-N // cfg.tile_n)
    fn = lambda a, b, s: sq(a, b, config=cfg, tuned=False, mColVecReduce=s)["D"]
    c = torch.compile(fn, fullgraph=True)
    a0, s_0 = _g(5, K), torch.empty(5, n_tiles, device="cuda")
    torch._dynamo.mark_dynamic(a0, 0)
    torch._dynamo.mark_dynamic(s_0, 0)
    c(a0, B, s_0)
    c(_g(6, K), B, torch.empty(6, n_tiles, device="cuda"))
    op.clear()
    s0 = op.stats()
    for M in (64, 192, 700):
        a = _g(M, K)
        sink = torch.full((M, n_tiles), float("nan"), device="cuda")
        acc = _mm(a, B)
        _close(c(a, B, sink), acc)
        partials = torch.stack([tile.square().sum(-1) for tile in acc.split(cfg.tile_n, -1)], -1)
        torch.testing.assert_close(sink, partials, atol=1e-2, rtol=6e-2)
    _check_dispatch(_delta(op, s0), 3, misses=1)


@pytest.mark.parametrize("columns", [1, 32])
def test_gemm_pinned_caller_sink_extent(columns):
    """A pinned config requires exact partials, even when tuned is left on."""
    from quack.epilogue.library import sq_reduce_mod

    sq = sq_reduce_mod()
    A, B = _g(192, 256), _g(256, 1024)
    cfg = default_config(B.device)
    bad = torch.empty((192, columns), device="cuda", dtype=torch.float32)
    fn = lambda a, b, s: sq(a, b, config=cfg, tuned=True, mColVecReduce=s)["D"]
    with pytest.raises(ValueError, match="Invalid GemmConfig|mColVecReduce|shape"):
        fn(A, B, bad)
    c = torch.compile(fn, fullgraph=True)
    with pytest.raises(Exception, match="Invalid GemmConfig|mColVecReduce|shape"):
        c(A, B, bad)
    sink = torch.empty((192, -(-1024 // cfg.tile_n)), device=A.device)
    ref = _mm(A, B)
    _close(c(A, B, sink), ref)
    torch.testing.assert_close(sink.sum(-1), ref.square().sum(-1), atol=1e-2, rtol=6e-2)


class _AlignedRows(RowVecLoad):
    def host_validate(self, value, *, m, **kwargs):
        if m % 64:
            raise ValueError("requires M divisible by 64")


@gemm_epilogue(ops={"bias": _AlignedRows("bias")})
def _validated_bias(acc, bias):
    return {"D": acc + bias}


@pytest.mark.long_running
def test_gemm_custom_validator_sees_real_m():
    b, bias = _g(128, 384), _g(384)
    cfg = default_config(b.device)

    def fn(a):
        return _validated_bias(a, b, bias=bias, config=cfg, tuned=False)["D"]

    compiled = torch.compile(fn, dynamic=True, fullgraph=True)
    a = _g(64, 128)
    _close(compiled(a), _mm(a, b) + bias.float())
    for call in (fn, compiled):
        with pytest.raises((ValueError, RuntimeError), match="requires M divisible by 64"):
            call(_g(65, 128))


def test_library_validators_leave_m_free():
    """The library's own validators only compare shapes (ops.shape_only), so a call that
    uses one keeps M out of its key and one resolve serves every M. (The target select of
    lse_target_epi has no native launch yet, so each of these calls is a body call.)"""
    from quack.epilogue.library import lse_target_epi

    op = _gemm_op()
    K, N = 256, 384
    b = _g(K, N)
    cfg = default_config(b.device)
    fn = torch.compile(
        lambda a, t: lse_target_epi(a, b, target=t, config=cfg, tuned=False), fullgraph=True
    )
    make = lambda M: (_g(M, K), torch.randint(0, N, (M,), device="cuda", dtype=torch.int32))
    a0, t0 = make(5)
    torch._dynamo.mark_dynamic(a0, 0)
    torch._dynamo.mark_dynamic(t0, 0)
    fn(a0, t0)
    fn(*make(6))
    op.clear()
    s0 = op.stats()
    with torch._dynamo.config.patch(error_on_recompile=True):
        for M in (3, 64, 300, 1000, 64):
            a, t = make(M)
            out = fn(a, t)
            logits = _mm(a, b)
            _close(out["D"], logits)
            ref = torch.logsumexp(logits, -1) - logits.gather(-1, t.long()[:, None])[:, 0]
            torch.testing.assert_close(out["lse"] - out["target_logit"], ref, atol=2e-2, rtol=2e-2)
    assert _delta(op, s0).get("misses") == 1


class _Percent(Scalar):
    def host_call_arg(self, value, key):
        return super().host_call_arg(value / 100, key)


@gemm_epilogue(ops={"percent": _Percent("percent")})
def _scale_percent(acc, percent):
    return {"D": acc * percent}


def test_gemm_custom_scalar_conversion():
    a, b = _g(192, 256), _g(256, 384)
    fn = torch.compile(
        lambda a, b: _scale_percent(a, b, percent=50.0, tuned=False)["D"], fullgraph=True
    )
    _close(fn(a, b), 0.5 * _mm(a, b))


class _OwnFake(RowVecLoad):
    def host_fake_arg(self, key, fctx):  # how it is compiled, without saying how it is laid out
        return super().host_fake_arg(key, fctx)


@gemm_epilogue(ops={"bias": _OwnFake("bias")})
def _own_fake_bias(acc, bias):
    return {"D": acc + bias}


def test_gemm_binds_a_tensor_only_on_the_layout_its_op_states():
    """An epilogue op's tensor reaches the kernel without the Python host on the layout the
    op states next to its fake tensor (EpiOp.host_layout), and on nothing else: a subclass
    that builds its own fake tensor without stating a layout is served by the body."""
    op = _gemm_op()
    a, b, bias = _g(192, 256), _g(256, 384), _g(384)
    assert RowVecLoad("bias").host_layout((cutlass_bf16, 1)) == (2, -1)  # 32-bit copies
    fn = torch.compile(
        lambda a, b, bias: _own_fake_bias(a, b, bias=bias, tuned=False)["D"], fullgraph=True
    )
    s0 = op.stats()
    for _ in range(2):
        _close(fn(a, b, bias), _mm(a, b) + bias.float())
    # It is a gemm_epi_n call still, whose key resolves to the body: both calls ran there.
    assert _delta(op, s0) == {"misses": 1, "body": 2, "entries": 1}
    stated = torch.compile(lambda a, b, bias: gemm(a, b, bias=bias, tuned=False), fullgraph=True)
    s0 = op.stats()
    for _ in range(2):
        _close(stated(a, b, bias), _mm(a, b) + bias.float())
    _check_dispatch(_delta(op, s0), 2)


def test_gemm_integer_scalar_reaches_a_float_parameter():
    """A launch-time scalar travels in the list its value chose (ints here) while the
    kernel parameter is a float: it must be forwarded and converted, not defaulted."""
    from quack.epilogue.library import scaled_residual

    op = _gemm_op()
    K, N = 256, 384
    B = _g(K, N)

    def by_shape(a, b, c):  # alpha is a SymInt once M is dynamic
        return gemm_add(a, b, c, alpha=a.shape[0], beta=0.5, tuned=False)

    c1 = torch.compile(by_shape, fullgraph=True)
    a0, c0 = _g(5, K), _g(5, N)
    torch._dynamo.mark_dynamic(a0, 0)
    torch._dynamo.mark_dynamic(c0, 0)
    c1(a0, B, c0)
    s0 = op.stats()
    for M in (6, 9, 12):
        a, c = _g(M, K), _g(M, N)
        _close(c1(a, B, c), M * _mm(a, B) + 0.5 * c.float(), tol=5e-2)
    c2 = torch.compile(lambda a, b, c: scaled_residual(a, b, c=c, alpha=2, tuned=False)["D"])
    a, c = _g(64, K), _g(64, N)
    for _ in range(2):
        _close(c2(a, B, c), 2 * _mm(a, B) + c.float())
    _check_dispatch(_delta(op, s0), 5)


def test_gemm_tile_operand_with_a_singleton_dim():
    """An (M, 1) residual viewed from a (1, M) allocation is M-major. The stand-in the
    planner sees must say so too, or the kernel is compiled for the other layout."""
    K, M = 256, 64
    A, B = _g(M, K), _g(K, 1)
    res = _g(1, M).T
    assert res.shape == (M, 1) and res.stride() == (1, M)
    fn = lambda a, b, r: residual_epi(a, b, res=r, tuned=False, m_bins=())["D"]
    c = torch.compile(fn, fullgraph=True)
    ref = _mm(A, B) + res.float()
    _close(fn(A, B, res), ref)
    for _ in range(2):
        _close(c(A, B, res), ref)
    # The same values N-major, at a row pitch the kernel's 16-byte lines do not allow:
    # not a call to launch, and the body rejects it as eager does.
    pitched = _g(M, 3)[:, :1].copy_(res)
    assert pitched.shape == (M, 1) and pitched.stride() == (3, 1)
    with pytest.raises(ValueError, match="divisible by 8"):
        fn(A, B, pitched)
    for _ in range(2):
        with pytest.raises(Exception, match="divisible by 8"):
            c(A, B, pitched)


def test_sinks_say_which_of_their_dims_are_m():
    """``sink_m_dims`` is a second statement of ``sink_alloc_shape``: check the two agree
    for every sink the library defines."""
    import quack.epilogue.library as library

    class CustomShape(ColVecReduce):
        def sink_alloc_shape(self, lead, n, tile_m, tile_n, num_seqs=None):
            return (*lead, 1 + lead[-1] // 512)

    assert CustomShape("partial").sink_m_dims() is None
    sinks = {id(s): s for v in vars(library).values() for s in getattr(v, "sinks", {}).values()}
    assert len({type(s).__name__ for s in sinks.values()}) >= 3
    probes = (10007, 20011)
    for sop in sinks.values():
        dims = sop.sink_m_dims()
        for lead in (lambda m: (m,), lambda m: (3, m)):
            a, b = (sop.sink_alloc_shape(lead(m), 1024, 16, 32) for m in probes)
            follows = tuple(d - len(a) for d in range(len(a)) if (a[d], b[d]) == probes)
            if dims is None:
                assert a != b and follows == (), (type(sop).__name__, a, b)
            else:
                assert dims == follows, (type(sop).__name__, dims, a, b)
                assert all(a[d] == b[d] for d in range(-len(a), 0) if d not in dims)


def test_forgetting_tuned_configs_forgets_the_decisions_made_from_them():
    """A GEMM entry may hold a config that tuning chose. Clearing the tuned configs has to
    clear those entries too, or the config would be replayed instead of tuned again (as
    happened to a test that was deferred on a cold kernel and retried from the top)."""
    from quack.gemm_runtime.torch_op import _COMPILE_TUNE_CACHE

    op = _gemm_op()
    A, B = _g(64, 256), _g(256, 384)
    c = torch.compile(lambda a, b: gemm(a, b, tuned=False), fullgraph=True)
    _close(c(A, B), _mm(A, B))
    assert op.stats()["entries"] >= 1
    _COMPILE_TUNE_CACHE.clear()
    assert op.stats()["entries"] == 0
    s0 = op.stats()
    _close(c(A, B), _mm(A, B))
    assert _delta(op, s0)["misses"] == 1


def test_tuning_oom_reuses_dispatch_decision(monkeypatch, tmp_path):
    """The heuristic is a normal launch decision, but not a timing record."""
    from quack.gemm_interface import linear
    from quack.gemm_runtime.torch_op import _COMPILE_TUNE_CACHE

    attempts = []

    def oom(*args, **kwargs):
        attempts.append(1)
        raise torch.OutOfMemoryError("synthetic inputs")

    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(linear, "_autotune_synthetic", oom)
    op = _gemm_op()
    a, b = _g(128, 256), _g(256, 384)
    _COMPILE_TUNE_CACHE.clear()
    try:
        c = torch.compile(lambda a, b: gemm(a, b, tuned=True, m_bins=(128, 256)), fullgraph=True)
        with pytest.warns(RuntimeWarning, match="autotuning fell back"):
            _close(c(a, b), _mm(a, b))
        before = op.stats()
        a = _g(128, 256)
        _close(c(a, b), _mm(a, b))
        assert _delta(op, before) == {"hits": 1}
        assert attempts == [1] and not list(tmp_path.rglob("*.autotune.json"))
    finally:
        _COMPILE_TUNE_CACHE.clear()


def test_gemm_bins_too_long_for_the_key_take_the_other_ops():
    """M's bin edges travel in the op's policy string, which is bounded. A call with more
    edges than fit is not a gemm_epi_n call: it compiles as before, with the same result."""
    op = _gemm_op()
    A, B = _g(64, 256), _g(256, 384)
    s0 = op.stats()
    for edges in (tuple(range(8, 8 + 200)), (1 << 62,)):
        c = torch.compile(lambda a, b: gemm(a, b, tuned=False, m_bins=edges), fullgraph=True)
        _close(c(A, B), _mm(A, B))
    assert _delta(op, s0) == {}
    few = tuple(range(8, 8 + 60))  # these fit
    c = torch.compile(lambda a, b: gemm(a, b, tuned=False, m_bins=few), fullgraph=True)
    s0 = op.stats()
    _close(c(A, B), _mm(A, B))
    assert _delta(op, s0).get("misses") == 1


def test_gemm_varlen_tunes_on_real_offsets(monkeypatch):
    import quack.gemm_interface as gi

    a, b = _g(192, 256), _g(3, 256, 384)
    cu = torch.tensor([0, 23, 23, 192], device="cuda", dtype=torch.int32)
    seen = []
    import quack.gemm_runtime.autotune as tuning

    real_tune = tuning.tuned_mod_gemm

    def tune(*args, **kwargs):
        seen.append(kwargs["cu_seqlens_m"])
        return real_tune(*args, **kwargs)

    monkeypatch.setattr(tuning, "tuned_mod_gemm", tune)
    monkeypatch.setattr(tuning, "_MOD_TUNERS", {})
    monkeypatch.setattr(tuning, "_config_space", lambda mod, device: [default_config(device)])
    monkeypatch.setattr(gi.linear, "_call_cache", {})
    fn = torch.compile(lambda a, b, c: gemm(a, b, cu_seqlens_m=c, tuned=True), fullgraph=True)
    _close(fn(a, b, cu), _varlen_ref(a, b, cu))
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], cu)


def test_split_k_modes_tune_separately(monkeypatch):
    from quack.gemm_config import SplitKMode
    from quack.gemm_interface import linear
    from quack.gemm_runtime.torch_op import _COMPILE_TUNE_CACHE

    seen = []

    def tune(a, *args, split_k_mode, **kwargs):
        seen.append(split_k_mode)
        return default_config(a.device), 1

    monkeypatch.setattr(linear, "_autotune_synthetic", tune)
    a, b = _g(128, 256), _g(256, 512)
    _COMPILE_TUNE_CACHE.clear()
    try:
        for mode in SplitKMode:
            fn = torch.compile(
                lambda a, b: gemm(a, b, tuned=True, split_k=None, split_k_mode=mode),
                fullgraph=True,
            )
            _close(fn(a, b), _mm(a, b))
        assert seen == list(SplitKMode)
    finally:
        _COMPILE_TUNE_CACHE.clear()


@pytest.mark.filterwarnings("error:quack. trace-time autotuning fell back:RuntimeWarning")
def test_gemm_body_tunes_per_bucket_like_resolve(monkeypatch, tmp_path):
    """A tuned call that resolve() leaves to the body (here: every call) is still tuned
    once per M bucket, with the config and split-K the bucket resolves to, not once per
    exact shape."""
    import quack.gemm_runtime.autotune as epi_autotune
    import quack.gemm_runtime.torch_op as torch_op_mod
    from quack.dispatch import BODY
    from quack.gemm_config import GemmConfig

    op = _gemm_op()
    cap = get_device_capacity(torch.device("cuda"))[0]
    small = [
        GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, device_capacity=cap),
        GemmConfig(
            tile_m=128, tile_n=256, cluster_m=1, cluster_n=1, pingpong=False, device_capacity=cap
        ),
    ]
    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(epi_autotune, "_config_space", lambda mod, device, transform_a=None: small)
    monkeypatch.setattr(epi_autotune, "_MOD_TUNERS", {})
    monkeypatch.setattr(op, "dispatch", op.dispatch._replace(resolve=lambda k: BODY))
    torch_op_mod._COMPILE_TUNE_CACHE.clear()  # and with it the op's entries
    K, N = 256, 512
    B = _g(K, N)
    fn = lambda a, b: gemm_act(a, b, activation="silu", tuned=True, m_bins=(32, 128))[1]
    c = torch.compile(fn, dynamic=True, fullgraph=True)
    s0 = op.stats()
    try:
        for M in (17, 29, 23):
            a = _g(M, K)
            _close(c(a, B), F.silu(_mm(a, B)))
        d = _delta(op, s0)
        assert d.get("hits", 0) == 0 and d["body"] == 3, d
        assert {k[3] for k in torch_op_mod._COMPILE_TUNE_CACHE} == {32}
    finally:
        monkeypatch.undo()
        torch_op_mod._COMPILE_TUNE_CACHE.clear()


_LOAD_EXPORTED_GEMM = """
import sys, torch
import quack.gemm_interface  # noqa: F401  (the user's import; no GEMM call before the load)
a, b, ref = torch.load(sys.argv[2])
out = torch.export.load(sys.argv[1]).module()(a, b)
torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
print("RESULT ok")
"""


@pytest.mark.long_running
def test_exported_gemm_loads_after_importing_gemm_interface(tmp_path):
    """A saved exported program that calls gemm runs in a fresh interpreter once
    quack.gemm_interface is imported: importing it registers the quack:: GEMM ops."""
    import subprocess
    import sys

    class Mm(torch.nn.Module):
        def forward(self, a, b):
            return gemm(a, b)

    a, b = _g(256, 512, scale=1.0), _g(512, 384, scale=1.0)
    ep = torch.export.export(Mm(), (a, b))
    torch.export.save(ep, str(tmp_path / "mm.pt2"))
    torch.save((a, b, a.float() @ b.float()), str(tmp_path / "inputs.pt"))
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            _LOAD_EXPORTED_GEMM,
            str(tmp_path / "mm.pt2"),
            str(tmp_path / "inputs.pt"),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0 and "RESULT ok" in r.stdout, r.stderr[-2000:]
