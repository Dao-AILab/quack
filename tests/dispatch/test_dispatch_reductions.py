# Copyright (c) 2026, QuACK team.
"""The reduction ops served by quack.dispatch (softmax, rmsnorm / layernorm, cross-entropy,
rms_final_reduce, top-k), eager and compiled, against float32 references."""

from __future__ import annotations

import pytest
import torch
from quack.dispatch.runtime import OPS
from quack.softmax import _softmax_backward, _softmax_fwd, softmax, softmax_fwd
import torch.nn.functional as F
from quack.cross_entropy import cross_entropy, cross_entropy_bwd, cross_entropy_fwd
from quack.rms_final_reduce import rms_final_reduce
from quack.rmsnorm import (
    _rmsnorm_bwd,
    layernorm_fwd,
    rmsnorm,
    rmsnorm_fwd,
    rmsnorm_ref,
)
from quack.topk import topk
from quack.softmax import softmax_bwd
from quack.topk import topk_fwd

from dispatch_utils import (
    DTYPES,
    TOL,
    _fwd_op,
    _delta,
    _ref,
    _check_fwd,
    _layouts,
    BF,
    _g,
    _rms_fwd,
    _rms_close,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("N", [1, 7, 256, 1000, 4096])
def test_softmax_fwd_matches_reference(dtype, N):
    for M in (1, 3, 64):
        x = torch.randn(M, N, device="cuda", dtype=dtype)
        _check_fwd(x)


@pytest.mark.parametrize("dtype", DTYPES)
def test_softmax_fwd_layouts(dtype):
    for name, (x, out) in _layouts(dtype).items():
        _check_fwd(x, out)
        _check_fwd(x.clone() if out is x else x, None if out is x else out)  # warm key


@pytest.mark.parametrize("dtype", DTYPES)
def test_softmax_autograd_matches_reference(dtype):
    x = torch.randn(17, 512, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(17, 512, device="cuda", dtype=dtype)
    (softmax(x).float() * w.float()).sum().backward()
    xr = x.detach().float().requires_grad_(True)
    (torch.softmax(xr, dim=-1) * w.float()).sum().backward()
    torch.testing.assert_close(x.grad.float(), xr.grad, atol=TOL[dtype], rtol=5 * TOL[dtype])


def test_backward_op_layouts():
    dtype = torch.float32
    for M, N in [(4, 256), (1, 37), (9, 1000)]:
        y = torch.softmax(torch.randn(M, N, device="cuda", dtype=dtype), dim=-1)
        dy = torch.randn(M, N, device="cuda", dtype=dtype)
        ref = y * (dy - (dy * y).sum(-1, keepdim=True))
        variants = [(dy, y), (dy.t().contiguous().t(), y)]
        buf = torch.empty(M * N + 1, device="cuda", dtype=dtype)
        buf[1:] = dy.reshape(-1)
        variants.append((buf[1:].view(M, N), y))
        for dy_v, y_v in variants:
            dx = torch.empty(M, N, device="cuda", dtype=dtype)
            _softmax_backward(dy_v, y_v, dx)
            torch.testing.assert_close(dx, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("cpp_wrapper", [False, True])
def test_compiled_graph_is_batch_agnostic(cpp_wrapper):
    """One compiled graph, many batch sizes: no recompiles and no new keys."""
    op = _fwd_op()
    opts = {"cpp_wrapper": True} if cpp_wrapper else {}

    def f(x):
        return softmax_fwd(softmax_fwd(x) * 3.0)

    c = torch.compile(f, fullgraph=True, dynamic=True, options=opts)
    c(torch.randn(8, 640, device="cuda", dtype=torch.bfloat16))  # warm
    c(torch.randn(9, 640, device="cuda", dtype=torch.bfloat16))
    s0 = op.stats()
    with torch._dynamo.config.patch(error_on_recompile=True):
        for M in (2, 3, 33, 500, 2049):  # M == 1 is its own graph (torch 0/1 specialization)
            x = torch.randn(M, 640, device="cuda", dtype=torch.bfloat16)
            got = c(x)
            ref = _ref(_ref(x) * 3.0)
            torch.testing.assert_close(got.float() * 640, ref * 640, atol=5e-3, rtol=5e-3)
    d = _delta(op, s0)
    assert d.get("misses", 0) == 0 and d["hits"] == 10, d  # two softmax launches per call


def test_compiled_autograd_matches_reference():
    c = torch.compile(lambda t: softmax(t), fullgraph=True)
    for M in (16, 16, 48):
        x = torch.randn(M, 256, device="cuda", dtype=torch.float32, requires_grad=True)
        w = torch.randn_like(x)
        (c(x) * w).sum().backward()
        xr = x.detach().clone().requires_grad_(True)
        (torch.softmax(xr, dim=-1) * w).sum().backward()
        torch.testing.assert_close(x.grad, xr.grad, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rmsnorm_forward_backward_matches_reference(dtype):
    # The plain dense backward is the functional op (dx and dw_partial allocated by it).
    fwd, bwd = OPS["quack::_rmsnorm_fwd"], OPS["quack::rmsnorm_bwd_f"]
    s_f, s_b = fwd.stats(), bwd.stats()
    for M, N in [(3, 256), (65, 256), (17, 1000)]:
        x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        w = torch.randn(N, device="cuda", dtype=dtype, requires_grad=True)
        g = torch.randn(M, N, device="cuda", dtype=dtype)
        out = rmsnorm(x, w)
        (out.float() * g.float()).sum().backward()
        xr, wr = x.detach().float().requires_grad_(True), w.detach().float().requires_grad_(True)
        ref = rmsnorm_ref(xr, wr)
        (ref * g.float()).sum().backward()
        tol = TOL[dtype]
        torch.testing.assert_close(out.float(), ref, atol=10 * tol, rtol=10 * tol)
        torch.testing.assert_close(x.grad.float(), xr.grad, atol=10 * tol, rtol=5e-2)
        torch.testing.assert_close(w.grad.float(), wr.grad, atol=0.3, rtol=5e-2)
    d_f, d_b = _delta(fwd, s_f), _delta(bwd, s_b)
    assert d_f.get("body", 0) == 0 and d_f.get("hits", 0) + d_f.get("misses", 0) == 3, d_f
    assert d_b.get("body", 0) == 0 and d_b.get("hits", 0) + d_b.get("misses", 0) == 3, d_b


def test_rmsnorm_forward_variants_match_reference():
    N = 512
    x = torch.randn(40, N, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(40, N, device="cuda", dtype=torch.bfloat16)
    tol = dict(atol=5e-2, rtol=5e-2)
    out, _, rstd = rmsnorm_fwd(x, w, bias=b, store_rstd=True)
    torch.testing.assert_close(out.float(), rmsnorm_ref(x, w, bias=b).float(), **tol)
    rstd_ref = torch.rsqrt(x.float().square().mean(-1) + 1e-6)
    torch.testing.assert_close(rstd, rstd_ref, atol=1e-3, rtol=1e-3)
    out, res_out, _ = rmsnorm_fwd(x, w, residual=res)
    ref_out, ref_res = rmsnorm_ref(x, w, residual=res)
    torch.testing.assert_close(out.float(), ref_out.float(), **tol)
    torch.testing.assert_close(res_out.float(), ref_res.float(), **tol)
    out, _, _ = rmsnorm_fwd(x, w, weight_offset=1.0)
    torch.testing.assert_close(out.float(), rmsnorm_ref(x, w, weight_offset=1.0).float(), **tol)
    xf = torch.randn(24, N, device="cuda", dtype=torch.float32)
    wf, bf_ = torch.randn(N, device="cuda"), torch.randn(N, device="cuda")
    out = layernorm_fwd(xf, wf, bf_, eps=1e-5)
    torch.testing.assert_close(out, F.layer_norm(xf, (N,), wf, bf_, eps=1e-5), atol=1e-4, rtol=1e-4)


def test_rmsnorm_layouts_match_reference():
    N, M = 256, 6
    g = lambda *s: torch.randn(*s, device="cuda", dtype=torch.bfloat16)
    w = g(N)
    buf, wbuf = g(M * N + 1), g(N + 1)
    cases = {
        "misaligned x": (buf[1:].view(M, N), w),
        "padded rows": (g(M, N + 8)[:, :N], w),
        "transposed x": (g(N, M).t(), w),
        "misaligned weight": (g(M, N), wbuf[1:]),
        "strided weight": (g(M, N), g(2 * N)[::2]),
    }
    for name, (x, wt) in cases.items():
        for _ in range(2):
            out, _, _ = rmsnorm_fwd(x, wt)
            torch.testing.assert_close(
                out.float(), rmsnorm_ref(x, wt).float(), atol=5e-2, rtol=5e-2, msg=name
            )


@pytest.mark.parametrize("per_head", [False, True])
def test_norm_backward_strided_stats(per_head):
    N = 128
    shape = (17, 3, N) if per_head else (17, N)
    x = torch.randn(shape, device="cuda", requires_grad=True)
    dout = torch.randn_like(x)
    mean = x.detach().mean(-1) if not per_head else None
    centered = x.detach() - mean[:, None] if mean is not None else x.detach()
    rstd = torch.rsqrt(centered.square().mean(-1) + 1e-6)
    # Interleaved scalar statistics, including a non-unit head stride.
    stats = torch.empty(*shape[:-1], 2, device="cuda")
    rstd = stats[..., 1].copy_(rstd)
    if mean is not None:
        mean = stats[..., 0].copy_(mean)
    dx = torch.empty_like(x)
    op = OPS["quack::_rmsnorm_bwd"]
    s0 = op.stats()
    _rmsnorm_bwd(
        x.detach(), None, dout, rstd, dx, None, sm_count=8, mean=mean, is_layernorm=not per_head
    )
    ref = F.rms_norm(x, (N,), eps=1e-6) if per_head else F.layer_norm(x, (N,), eps=1e-6)
    (dx_ref,) = torch.autograd.grad(ref, x, dout)
    torch.testing.assert_close(dx, dx_ref, atol=1e-5, rtol=1e-4)
    assert _delta(op, s0).get("body", 0) == 0


def test_rmsnorm_batch_is_free_forward_and_bucketed_backward():
    N = 384
    w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    fwd, bwd = OPS["quack::_rmsnorm_fwd"], OPS["quack::_rmsnorm_bwd"]
    rmsnorm_fwd(torch.randn(4, N, device="cuda", dtype=torch.bfloat16), w)
    s0 = fwd.stats()
    for M in (1, 2, 9, 100, 1000, 5000):
        x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
        out, _, _ = rmsnorm_fwd(x, w)
        torch.testing.assert_close(out.float(), rmsnorm_ref(x, w).float(), atol=5e-2, rtol=5e-2)
    assert _delta(fwd, s0).get("misses", 0) == 0

    # Backward: the config depends on M through its power-of-two bucket only.
    bwd.clear()
    s0 = bwd.stats()
    sizes = (1, 2, 3, 4, 5, 8, 9, 16, 600, 1024, 700, 3, 9)  # buckets 1,2,4,8,16,1024
    for M in sizes:
        x = torch.randn(M, N, device="cuda", dtype=torch.float32)
        wf = torch.randn(N, device="cuda", dtype=torch.float32)
        dout = torch.randn(M, N, device="cuda", dtype=torch.float32)
        rstd = torch.rsqrt(x.square().mean(-1) + 1e-6)
        dx = torch.empty_like(x)
        dw_partial = torch.empty(8, N, device="cuda", dtype=torch.float32)
        _rmsnorm_bwd(x, wf, dout, rstd, dx, dw_partial)
        xr, wr = x.clone().requires_grad_(True), wf.clone().requires_grad_(True)
        (rmsnorm_ref(xr, wr) * dout).sum().backward()
        torch.testing.assert_close(dx, xr.grad, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(dw_partial.sum(0), wr.grad, atol=1e-3, rtol=1e-3)
    d = _delta(bwd, s0)
    assert d["misses"] == 6 and d.get("body", 0) == 0, d


@pytest.mark.parametrize("cpp_wrapper", [False, True])
def test_rmsnorm_compiled_is_batch_agnostic(cpp_wrapper):
    N = 320
    w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    fwd = OPS["quack::_rmsnorm_fwd"]
    opts = {"cpp_wrapper": True} if cpp_wrapper else {}
    c = torch.compile(lambda x, w: rmsnorm_fwd(x, w)[0], fullgraph=True, options=opts)
    x0 = torch.randn(6, N, device="cuda", dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x0, 0)
    c(x0, w)
    c(torch.randn(7, N, device="cuda", dtype=torch.bfloat16), w)
    s0 = fwd.stats()
    with torch._dynamo.config.patch(error_on_recompile=True):
        for M in (2, 3, 33, 500, 2049):
            x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
            torch.testing.assert_close(
                c(x, w).float(), rmsnorm_ref(x, w).float(), atol=5e-2, rtol=5e-2
            )
    d = _delta(fwd, s0)
    assert d.get("misses", 0) == 0 and d.get("body", 0) == 0 and d["hits"] == 5, d


@pytest.mark.parametrize("dtype", DTYPES)
def test_cross_entropy_matches_reference(dtype):
    fwd = OPS["quack::cross_entropy_fwd_out"]
    N = 1000
    wt = torch.rand(N, device="cuda", dtype=torch.float32) + 0.5
    cross_entropy_fwd(
        torch.randn(4, N, device="cuda", dtype=dtype),
        torch.zeros(4, device="cuda", dtype=torch.int64),
    )
    s0 = fwd.stats()
    for M in (1, 7, 300):
        x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        t = torch.randint(0, N, (M,), device="cuda")
        if M > 2:
            t[1] = -100
        loss = cross_entropy(x, t, reduction="none")
        loss.sum().backward()
        xr = x.detach().float().requires_grad_(True)
        ref = F.cross_entropy(xr, t, reduction="none")
        ref.sum().backward()
        tol = TOL[dtype]
        torch.testing.assert_close(loss, ref, atol=10 * tol, rtol=10 * tol)
        torch.testing.assert_close(x.grad.float(), xr.grad, atol=10 * tol, rtol=5e-2)
        lw = cross_entropy(x.detach(), t, weight=wt, reduction="none")
        ref_w = F.cross_entropy(x.detach().float(), t, weight=wt, reduction="none")
        torch.testing.assert_close(lw, ref_w, atol=10 * tol, rtol=10 * tol)
    d = _delta(fwd, s0)
    # Batch is free: at most one new key each for the lse and the weight variants.
    assert d.get("body", 0) == 0 and d.get("misses", 0) <= 2, d

    # ignore_index is a pass-through scalar: switching between int32 and int64 values
    # reuses the same dispatch entry without body fallback or truncation.
    s1 = fwd.stats()
    x64 = torch.randn(8, N, device="cuda", dtype=dtype, requires_grad=True)
    t64 = torch.randint(0, N, (8,), device="cuda", dtype=torch.int64)
    t64[0] = 2**32 + 3
    t64[1] = 3
    l64 = cross_entropy(x64, t64, ignore_index=2**32 + 3, reduction="none")
    l64.sum().backward()
    x64_ref = x64.detach().float().requires_grad_(True)
    l64_ref = F.cross_entropy(x64_ref, t64, ignore_index=2**32 + 3, reduction="none")
    l64_ref.sum().backward()
    torch.testing.assert_close(l64, l64_ref, atol=10 * TOL[dtype], rtol=10 * TOL[dtype])
    torch.testing.assert_close(x64.grad.float(), x64_ref.grad, atol=10 * TOL[dtype], rtol=5e-2)
    d1 = _delta(fwd, s1)
    assert d1.get("body", 0) == 0 and d1.get("misses", 0) == 0, d1


@pytest.mark.parametrize("broadcast", [False, True])
def test_cross_entropy_strided_scalar_inputs(broadcast):
    """Scalar reads should dispatch directly, without a contiguous copy in the Python body."""
    M, N = 17, 128
    x = torch.randn(M, N, device="cuda", requires_grad=True)
    target = torch.randint(N, (M, 2), device="cuda")[:, 1]
    weight = torch.rand(N, 3, device="cuda")[:, 1]
    if broadcast:
        target = target[:1].expand(M)
        weight = weight[:1].expand(N)
    dloss = torch.randn(M, device="cuda")
    ref = F.cross_entropy(x, target, weight=weight, reduction="none")
    (dx_ref,) = torch.autograd.grad(ref, x, dloss)

    fwd = OPS["quack::cross_entropy_fwd_out"]
    bwd = OPS["quack::cross_entropy_bwd_out"]
    s0, s1 = fwd.stats(), bwd.stats()
    loss, lse = cross_entropy_fwd(x.detach(), target, weight=weight, return_lse=True)
    strided_lse = torch.empty(M, 2, device="cuda")[:, 1].copy_(lse)
    dx = cross_entropy_bwd(x.detach(), target, dloss, strided_lse, weight)
    torch.testing.assert_close(loss, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dx, dx_ref, atol=1e-5, rtol=1e-5)
    assert _delta(fwd, s0).get("body", 0) == 0
    assert _delta(bwd, s1).get("body", 0) == 0


def test_cross_entropy_layouts_come_from_the_kernel():
    """The kernel says how it reads each tensor; resolve only chooses it. Logits it cannot
    read in place are copied (a body call), and an output it cannot write is an error that
    names the argument."""
    from quack.cross_entropy import cross_entropy_fwd_out

    M, N = 9, 128
    x = torch.randn(M, 2 * N, device="cuda")[:, ::2]
    target = torch.randint(N, (M,), device="cuda")
    dloss = torch.randn(M, device="cuda")
    xr = x.clone().requires_grad_()
    ref = F.cross_entropy(xr, target, reduction="none")
    (dx_ref,) = torch.autograd.grad(ref, xr, dloss)

    fwd, bwd = OPS["quack::cross_entropy_fwd_out"], OPS["quack::cross_entropy_bwd_out"]
    s0, s1 = fwd.stats(), bwd.stats()
    loss, lse = cross_entropy_fwd(x, target, return_lse=True)
    dx = cross_entropy_bwd(x, target, dloss, lse)
    torch.testing.assert_close(loss, ref.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dx, dx_ref, atol=1e-5, rtol=1e-5)
    assert _delta(fwd, s0).get("body") == 1 and _delta(bwd, s1).get("body") == 1

    for name in ("loss", "lse"):
        outs = {"loss": torch.empty(M, device="cuda"), "lse": torch.empty(M, device="cuda")}
        outs[name] = torch.empty(M, 2, device="cuda")[:, 0]
        with pytest.raises(ValueError, match=f"{name} must be contiguous along dim -1"):
            cross_entropy_fwd_out(x, target, None, outs["loss"], outs["lse"], None, None)
    dx_bad = torch.empty(N, M, device="cuda").t()
    with pytest.raises(ValueError, match="dx must be contiguous along dim -1"):
        cross_entropy_fwd_out(x, target, None, outs["loss"], None, dx_bad, None)


@pytest.mark.parametrize("cpp_wrapper", [False, True])
def test_cross_entropy_compiled_matches_reference(cpp_wrapper):
    opts = {"cpp_wrapper": True} if cpp_wrapper else {}
    c = torch.compile(
        lambda x, t: cross_entropy(x, t, reduction="mean"), fullgraph=True, options=opts
    )
    for M in (32, 32, 48):
        x = torch.randn(M, 512, device="cuda", dtype=torch.float32, requires_grad=True)
        t = torch.randint(0, 512, (M,), device="cuda")
        c(x, t).backward()
        xr = x.detach().clone().requires_grad_(True)
        ref = F.cross_entropy(xr, t)
        ref.backward()
        torch.testing.assert_close(c(x, t), ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x.grad, xr.grad, atol=1e-5, rtol=1e-3)


def test_singleton_strided_outputs():
    from quack.cross_entropy import cross_entropy_fwd_out
    from quack.rms_final_reduce import _rms_final_reduce_out

    # M is FREE, but is_contiguous still proves the layout for a singleton view.
    x = torch.rand(1, 128, device="cuda")
    target = torch.tensor([3], device="cuda")
    loss, lse, rstd = [torch.empty(2, device="cuda")[::2] for _ in range(3)]
    cross_entropy_fwd_out(x, target, None, loss, lse, None, None)
    _rms_final_reduce_out(x, rstd, 0.25, 1e-6)
    torch.testing.assert_close(loss, F.cross_entropy(x, target, reduction="none"))
    torch.testing.assert_close(lse, x.logsumexp(-1))
    torch.testing.assert_close(rstd, torch.rsqrt(x.sum(-1) * 0.25 + 1e-6))


def test_rms_final_reduce_matches_reference():
    op = OPS["quack::rms_final_reduce_out"]
    rms_final_reduce(torch.rand(4, 96, device="cuda"), 1.0 / 96)
    s0 = op.stats()
    for M in (1, 5, 257):
        x = torch.rand(M, 96, device="cuda", dtype=torch.float32)
        for scale, eps in ((1.0 / 96, 1e-6), (0.5, 1e-3)):  # launch-time scalars
            ref = torch.rsqrt(x.sum(-1) * scale + eps)
            torch.testing.assert_close(rms_final_reduce(x, scale, eps), ref, atol=1e-4, rtol=1e-4)
    d = _delta(op, s0)
    assert d.get("misses", 0) == 0 and d.get("body", 0) == 0 and d["hits"] == 6, d
    x = torch.rand(8, 100, device="cuda")[:, :96]  # padded rows: a narrower kernel or the body
    torch.testing.assert_close(
        rms_final_reduce(x, 0.25), torch.rsqrt(x.sum(-1) * 0.25 + 1e-6), atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("values_dtype", [None, torch.float32, torch.float16])
def test_topk_narrow_rows(k, values_dtype):
    # A bf16 input vector holds 8 values, but the int32 indices cap result vectors at 4.
    x = torch.randn(17, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    fwd, bwd = OPS["quack::_topk_fwd"], OPS["quack::_topk_bwd"]
    s0, s1 = fwd.stats(), bwd.stats()
    values, indices = topk(x, k, values_dtype=values_dtype)
    grad = torch.randn_like(values)
    (dx,) = torch.autograd.grad(values, x, grad)
    eff_dtype = values_dtype or x.dtype
    assert values.dtype == eff_dtype and dx.dtype == x.dtype
    torch.testing.assert_close(values, x.detach().topk(k).values.to(eff_dtype))
    torch.testing.assert_close(values, x.detach().gather(1, indices.long()).to(eff_dtype))
    torch.testing.assert_close(
        dx, torch.zeros_like(x).scatter_(1, indices.long(), grad.to(x.dtype))
    )
    assert _delta(fwd, s0).get("body", 0) == 0
    assert _delta(bwd, s1).get("body", 0) == 0


@pytest.mark.parametrize("compiled", [False, True])
def test_topk_copies_an_input_its_kernel_cannot_read(compiled):
    """A contiguous view that starts one element into its buffer is not 16-byte aligned.
    The kernel's layout says so, and the runtime serves the call with a copy."""
    N, k = 1024, 32
    buf = torch.randn(32 * N + 1, device="cuda")
    # The view is made inside the graph: a misaligned graph *input* may reach the op as an
    # aligned copy, and then there is nothing to repair.
    fn = lambda buf, k: topk(buf[1:].view(32, N), k)
    x = buf[1:].view(32, N)
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    fn = torch.compile(fn, fullgraph=True) if compiled else fn
    op = OPS["quack::_topk_fwd"]
    s0 = op.stats()
    values, indices = fn(buf, k)
    ref = x.topk(k)
    # The kernel orders values by all but their low log2(N) bits, which hold the index.
    torch.testing.assert_close(values, ref.values, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(x.gather(1, indices.long()), ref.values, atol=1e-3, rtol=1e-3)
    assert _delta(op, s0).get("body") == 1


@pytest.mark.parametrize("softmax_", [False, True])
def test_topk_matches_reference(softmax_):
    fwd = OPS["quack::_topk_fwd"]
    N, kk = 1024, 32
    topk(torch.randn(4, N, device="cuda", dtype=torch.float32), kk, softmax=softmax_)
    s0 = fwd.stats()
    for M in (1, 9, 200):
        x = torch.randn(M, N, device="cuda", dtype=torch.float32, requires_grad=True)
        g = torch.randn(M, kk, device="cuda", dtype=torch.float32)
        vals, idx = topk(x, kk, softmax=softmax_)
        (vals * g).sum().backward()
        rv, _ = torch.topk(x.detach(), kk, dim=-1)
        rv = torch.softmax(rv, dim=-1) if softmax_ else rv
        # The kernel sorts with indices packed into the low mantissa bits: values are
        # approximate and near-ties may order differently (as in tests/test_topk.py).
        torch.testing.assert_close(vals, rv, atol=1e-3, rtol=5e-4)
        picked = torch.gather(x.detach(), 1, idx.long())
        ref_vals = torch.softmax(picked, dim=-1) if softmax_ else picked
        torch.testing.assert_close(vals, ref_vals, atol=1e-3, rtol=5e-4)
        xr = x.detach().clone().requires_grad_(True)
        pr = torch.gather(xr, 1, idx.long())
        ((torch.softmax(pr, dim=-1) if softmax_ else pr) * g).sum().backward()
        torch.testing.assert_close(x.grad, xr.grad, atol=1e-3, rtol=1e-3)
    d = _delta(fwd, s0)
    assert d.get("misses", 0) == 0 and d.get("body", 0) == 0 and d["hits"] == 3, d


def test_functional_rmsnorm_backward_matches_reference():
    from quack.rmsnorm import _rmsnorm_bwd_f

    op = OPS["quack::rmsnorm_bwd_f"]
    N = 384
    op.clear()
    s0 = op.stats()
    for M in (5, 6, 7, 8, 200, 5):  # power-of-two buckets (4, 8] and (128, 256]
        x = torch.randn(M, N, device="cuda", dtype=torch.float32)
        w = torch.randn(N, device="cuda", dtype=torch.float32)
        dout = torch.randn(M, N, device="cuda", dtype=torch.float32)
        rstd = torch.rsqrt(x.square().mean(-1) + 1e-6)
        dx, dw_partial = _rmsnorm_bwd_f(x, w, dout, rstd, None, 8)
        assert dx.shape == x.shape and dx.dtype == x.dtype and dx.is_contiguous()
        assert dw_partial.shape == (8, N) and dw_partial.dtype == torch.float32
        xr, wr = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        (rmsnorm_ref(xr, wr) * dout).sum().backward()
        torch.testing.assert_close(dx, xr.grad, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(dw_partial.sum(0), wr.grad, atol=1e-3, rtol=1e-3)
    d = _delta(op, s0)
    assert d["misses"] == 2 and d.get("body", 0) == 0 and d["hits"] == 4, d


@pytest.mark.parametrize("cpp_wrapper", [False, True])
def test_compiled_rmsnorm_training_step_matches_reference(cpp_wrapper, tmp_path, monkeypatch):
    """Forward and backward in one compiled function: both ops replay natively, and the
    cpp_wrapper source calls neither through Python."""
    import glob
    from pathlib import Path

    fwd, bwd = OPS["quack::_rmsnorm_fwd"], OPS["quack::rmsnorm_bwd_f"]
    if cpp_wrapper:
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    N = 448
    c = torch.compile(rmsnorm, fullgraph=True, options={"cpp_wrapper": True} if cpp_wrapper else {})
    s_f, s_b = fwd.stats(), bwd.stats()
    for step in range(3):
        x = torch.randn(48, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(N, device="cuda", dtype=torch.float32, requires_grad=True)
        g = torch.randn(48, N, device="cuda", dtype=torch.bfloat16)
        out = c(x, w)
        out.backward(g)
        xr, wr = x.detach().float().requires_grad_(True), w.detach().clone().requires_grad_(True)
        ref = rmsnorm_ref(xr, wr)
        ref.backward(g.float())
        torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(x.grad.float(), xr.grad, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(w.grad, wr.grad, atol=0.3, rtol=5e-2)
    d_f, d_b = _delta(fwd, s_f), _delta(bwd, s_b)
    assert d_f.get("body", 0) == 0 and d_f.get("hits", 0) + d_f.get("misses", 0) == 3, d_f
    assert d_b.get("body", 0) == 0 and d_b.get("hits", 0) + d_b.get("misses", 0) == 3, d_b
    if cpp_wrapper and fwd.native:
        srcs = [Path(p).read_text() for p in glob.glob(f"{tmp_path}/**/*.main.cpp", recursive=True)]
        used = [s for s in srcs if "quack::" in s]
        assert any("quack::rmsnorm_bwd_f" in s for s in used), "backward op not in the C++ wrapper"
        assert all("custom_op_wrapper" not in s and "gil_scoped_acquire" not in s for s in used)


def test_cross_entropy_target_logit_reinterpreting_x_is_not_x():
    """``target_logit`` may only be dropped when it *is* x. A view of x's memory in
    another dtype has x's address, shape and strides, and different values."""
    M, N = 6, 64
    x = torch.randn(M, N, device="cuda", dtype=torch.float16)
    t = torch.randint(0, N, (M,), device="cuda")
    tl = x.view(torch.bfloat16)
    ref = torch.logsumexp(x.float(), -1) - tl.float().gather(1, t[:, None])[:, 0]
    assert not torch.allclose(ref, F.cross_entropy(x.float(), t, reduction="none"), atol=1e-2)
    for _ in range(2):
        torch.testing.assert_close(
            cross_entropy_fwd(x, t, target_logit=tl), ref, atol=2e-3, rtol=2e-3
        )
    same = cross_entropy_fwd(x, t, target_logit=x)
    torch.testing.assert_close(
        same, F.cross_entropy(x.float(), t, reduction="none"), atol=2e-3, rtol=2e-3
    )


def test_one_compiled_function_serves_dtypes_widths_and_ranks():
    """Nothing about a call is decided when it is traced: one compiled rmsnorm takes
    other dtypes, other N and per-head 3D inputs, and two norms of different N can share
    a module."""
    op = OPS["quack::_rmsnorm_fwd"]
    c = torch.compile(_rms_fwd, fullgraph=True, options={"cpp_wrapper": True})
    s0 = op.stats()
    for shape, dt in [((32, 256), BF), ((64, 1024), BF), ((48, 1024), torch.float16)]:
        x, w = _g(*shape, dtype=dt, scale=1.0), _g(shape[-1], dtype=dt, scale=1.0)
        _rms_close(c(x, w), x, w)
    x, w = torch.randn(40, 199, device="cuda"), torch.randn(199, device="cuda")
    _rms_close(c(x, w), x, w)
    x, w = _g(16, 3, 256, scale=1.0), _g(3, 256, scale=1.0)  # per-head weights, odd H
    got = c(x, w)
    assert torch.equal(got, _rms_fwd(x, w))
    for h in range(3):
        ref = rmsnorm_ref(x[:, h].float(), w[h].float())
        torch.testing.assert_close(got[:, h].float(), ref, atol=5e-2, rtol=5e-2)
    assert _delta(op, s0).get("body", 0) == 0

    class TwoNorms(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Parameter(_g(1024, scale=1.0))
            self.w2 = torch.nn.Parameter(_g(256, scale=1.0))

        def forward(self, x):
            y1 = rmsnorm_fwd(x, weight=self.w1)[0]
            return rmsnorm_fwd(y1.view(x.shape[0] * 4, 256), weight=self.w2)[0].view_as(x)

    mod = TwoNorms()
    c_mod = torch.compile(mod, fullgraph=True, options={"cpp_wrapper": True})
    with torch.no_grad():
        for M in (64, 256):
            x = _g(M, 1024, scale=1.0)
            got = c_mod(x)
            assert torch.equal(got, mod(x))
            y1 = rmsnorm_ref(x.float(), mod.w1.float()).to(BF)
            ref = rmsnorm_ref(y1.view(M * 4, 256).float(), mod.w2.float()).view(M, 1024)
            torch.testing.assert_close(got.float(), ref, atol=5e-2, rtol=5e-2)


def test_fully_dynamic_shapes_need_no_fallback():
    """``dynamic=True`` makes N symbolic as well as M. The traced op is the same; the
    key holds the real N when the graph runs."""
    op = OPS["quack::_rmsnorm_fwd"]
    c = torch.compile(_rms_fwd, dynamic=True, fullgraph=True, options={"cpp_wrapper": True})
    s0 = op.stats()
    for M, N in ((64, 512), (128, 1024), (9, 768)):
        x, w = _g(M, N, scale=1.0), _g(N, scale=1.0)
        _rms_close(c(x, w), x, w)
    assert _delta(op, s0).get("body", 0) == 0  # (the eager comparisons count as calls too)


def test_misaligned_views_streams_and_layernorm():
    M, N = 64, 1024
    c = torch.compile(_rms_fwd, fullgraph=True, options={"cpp_wrapper": True})

    # Contiguous yet 2 bytes off a 16-byte boundary: contiguous() would be a no-op. The
    # views are made inside the graph, so the op meets them as eager does. Passed in as
    # graph *inputs*, Inductor hands the graph aligned copies: right values, but from the
    # aligned kernel, whose wider vectors can round an element differently.
    views = lambda xb, wb: (xb[1 : M * N + 1].view(M, N), wb[1 : N + 1])
    xbuf, wbuf = _g(M * N + 8, scale=1.0), _g(N + 8, scale=1.0)
    x, w = views(xbuf, wbuf)
    assert x.is_contiguous() and x.data_ptr() % 16 and w.data_ptr() % 16
    c_views = torch.compile(
        lambda xb, wb: _rms_fwd(*views(xb, wb)), fullgraph=True, options={"cpp_wrapper": True}
    )
    op = OPS["quack::_rmsnorm_fwd"]
    op.clear()
    s0 = op.stats()
    _rms_close(c_views(xbuf, wbuf), x, w)
    assert _delta(op, s0)["misses"] == 1, "the graph and eager should have met one key"
    _rms_close(c(x, w), x, w, same_kernel=False)

    # The launch must go to torch's *current* stream. x_prod holds NaNs until a copy
    # queued on another stream, behind a backlog, fills it: a launch on any other stream
    # would run ahead of the copy.
    w, src = _g(N, scale=1.0), _g(M, N, scale=1.0)
    burn = _g(2048, 2048), _g(2048, 2048)
    x_prod = torch.full((M, N), float("nan"), device="cuda", dtype=BF)
    torch.cuda.synchronize()
    alt = torch.cuda.Stream()
    with torch.cuda.stream(alt):
        for _ in range(2):
            burn[0] @ burn[1]
        x_prod.copy_(src)
        out = c(x_prod, w)
    alt.synchronize()
    assert not torch.isnan(out).any()
    _rms_close(out, src, w)

    x, w, b = _g(128, N, scale=1.0), torch.randn(N, device="cuda"), torch.randn(N, device="cuda")
    torch._dynamo.mark_dynamic(x, 0)
    c_ln = torch.compile(
        lambda x, w, b: layernorm_fwd(x, w, b, eps=1e-5),
        fullgraph=True,
        options={"cpp_wrapper": True},
    )
    ref = F.layer_norm(x.float(), (N,), w, b, eps=1e-5)
    torch.testing.assert_close(c_ln(x, w, b).float(), ref, atol=5e-2, rtol=5e-2)


def _run_rms_package(_rank, pkg, N):
    loaded = torch._inductor.aoti_load_package(pkg)
    op = OPS["quack::_rmsnorm_fwd"]
    w = _g(N, scale=1.0)
    xs = [_g(M, N, scale=1.0) for M in (64, 512, 2048)]
    s0 = op.stats()
    ys = [loaded(x, w) for x in xs]
    d = _delta(op, s0)  # before _rms_close makes any eager calls
    assert d.get("body", 0) == 0 and d.get("misses") == 1 and d.get("hits") == 2, d
    for x, y in zip(xs, ys, strict=True):
        _rms_close(y, x, w)


@pytest.mark.long_running
def test_export_and_aot_inductor_package(tmp_path):
    """A fresh interpreter must run the package without the exporter's registrations."""

    class Rms(torch.nn.Module):
        def forward(self, x, w):
            return _rms_fwd(x, w)

    N = 1024
    x, w = _g(128, N, scale=1.0), _g(N, scale=1.0)
    batch = torch.export.Dim("M", min=1, max=8192)
    ep = torch.export.export(Rms(), (x, w), dynamic_shapes=({0: batch}, None))
    pkg = torch._inductor.aoti_compile_and_package(ep, package_path=str(tmp_path / "rms.pt2"))
    torch.multiprocessing.spawn(_run_rms_package, args=(pkg, N), nprocs=1)


def test_aliased_and_awkward_inputs_in_compiled_graphs():
    N = 512
    opts = {"cpp_wrapper": True}

    def in_place(x):  # one tensor as the read input and the mutated output
        out = x.clone()
        _softmax_fwd(out, out)
        return out

    x = _g(32, N, scale=1.0)
    torch._dynamo.mark_dynamic(x, 0)
    got = torch.compile(in_place, fullgraph=True, options=opts)(x)
    torch.testing.assert_close(got.float(), _ref(x), atol=2e-2, rtol=2e-2)

    # A padded, offset row-major view: not contiguous, and off the 16-byte grid. (Made
    # inside the graph, like the next one: see test_misaligned_views_streams_and_layernorm.)
    w = _g(N, scale=1.0)
    full = _g(64, N + 8, scale=1.0)
    x = full[:, 1 : N + 1]
    assert not x.is_contiguous() and x.data_ptr() % 16
    c_rms = torch.compile(
        lambda f, w: rmsnorm_fwd(f[:, 1 : N + 1], weight=w)[0], fullgraph=True, options=opts
    )
    got = c_rms(full, w)
    assert torch.equal(got, rmsnorm_fwd(x, weight=w)[0])
    torch.testing.assert_close(got.float(), rmsnorm_ref(x.float(), w.float()), atol=5e-2, rtol=5e-2)

    # A broadcast row (stride 0) from a misaligned base.
    base = torch.randn(1025, device="cuda", dtype=torch.float16)
    x = base[1:].expand(64, 1024)
    assert x.stride() == (0, 1) and x.data_ptr() % 16
    c_sm = torch.compile(lambda b: softmax(b[1:].expand(64, 1024)), fullgraph=True, options=opts)
    got = c_sm(base)
    assert torch.equal(got, softmax(x))
    torch.testing.assert_close(got.float(), _ref(x), atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_softmax", [False, True])
def test_topk_compiled_matches_reference(dtype, use_softmax):
    fwd = OPS["quack::_topk_fwd"]
    N, k = 1024, 32
    c = torch.compile(topk, fullgraph=True, options={"cpp_wrapper": True})
    x0 = torch.randn(32, N, device="cuda", dtype=dtype, requires_grad=True)
    torch._dynamo.mark_dynamic(x0, 0)
    c(x0, k, softmax=use_softmax)[0].sum().backward()
    s0 = fwd.stats()
    for M in (32, 199):
        x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        xe = x.detach().clone().requires_grad_(True)
        dv = torch.randn(M, k, device="cuda", dtype=dtype)
        vals, idxs = c(x, k, softmax=use_softmax)
        vals.backward(dv)
        vals_e, idxs_e = topk(xe, k, softmax=use_softmax)
        vals_e.backward(dv)
        assert torch.equal(vals, vals_e) and torch.equal(idxs, idxs_e)
        assert torch.equal(x.grad, xe.grad)
        # Against torch: the values, and the gradient scattered back through the indices.
        ref = torch.topk(x.detach().float(), k, dim=-1, largest=True, sorted=True)[0]
        grad_k = dv
        if use_softmax:
            ref = torch.softmax(ref, dim=-1)
            dot = (dv.float() * vals.float()).sum(dim=1, keepdim=True)
            grad_k = (vals.float() * (dv.float() - dot)).to(dtype)
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-3
        torch.testing.assert_close(vals.float(), ref, atol=tol, rtol=tol)
        dx_ref = torch.zeros_like(x).scatter_(1, idxs.long(), grad_k)
        torch.testing.assert_close(x.grad, dx_ref, atol=1e-3, rtol=1e-3)
    assert _delta(fwd, s0).get("body", 0) == 0
    assert topk_fwd(x.detach(), k, softmax=use_softmax)[0].shape == (199, k)


class _AutocastSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        with torch.amp.autocast("cuda", enabled=False):
            y = softmax_fwd(x.to(torch.bfloat16))
            ctx.save_for_backward(y)
            return y

    @staticmethod
    def backward(ctx, dy):
        with torch.amp.autocast("cuda", enabled=False):
            (y,) = ctx.saved_tensors
            return softmax_bwd(dy.contiguous(), y)


def test_autocast_inside_autograd_function_backward():
    """Dynamo traces a custom backward speculatively and, if that attempt is abandoned,
    leaves armed autocast hooks behind. An op that inspects nothing at trace time never
    triggers the retry: autocast state is intact afterwards and results match eager."""
    from quack.linear import linear_func

    fwd, bwd = OPS["quack::_softmax_fwd"], OPS["quack::_softmax_backward"]

    def sm_body(t):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return _AutocastSoftmax.apply(t)

    x = torch.randn(32, 256, device="cuda", requires_grad=True)
    c = torch.compile(sm_body, fullgraph=True)
    s_f, s_b = fwd.stats(), bwd.stats()
    y = c(x)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert not torch.is_autocast_enabled("cuda")
    xe = x.detach().clone().requires_grad_(True)
    ye = sm_body(xe)
    ye.backward(dy)
    assert torch.equal(y, ye) and torch.equal(x.grad, xe.grad)
    xr = x.detach().clone().requires_grad_(True)
    yr = torch.softmax(xr, dim=-1)
    yr.backward(dy.float())
    torch.testing.assert_close(y.float(), yr, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x.grad, xr.grad, atol=2e-2, rtol=2e-2)
    d_f, d_b = _delta(fwd, s_f), _delta(bwd, s_b)
    assert d_f.get("body", 0) == 0 and d_b.get("body", 0) == 0, (d_f, d_b)

    def lin_body(a, b):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return linear_func(a, b, tuned=False)

    a = torch.randn(256, 512, device="cuda", requires_grad=True)
    b = (torch.randn(512, 512, device="cuda") / 512**0.5).requires_grad_(True)
    c_lin = torch.compile(lin_body, fullgraph=True)
    y = c_lin(a, b)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert not torch.is_autocast_enabled("cuda")
    ar, br = a.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)
    yr = ar @ br.T
    yr.backward(dy.float())
    torch.testing.assert_close(y.float(), yr, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(a.grad, ar.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(b.grad, br.grad, atol=0.3, rtol=5e-2)


def test_scalars_that_dynamo_made_symbolic():
    """A scalar passed with different values across calls becomes a SymFloat, and an N
    that varies a SymInt, even where control flow has narrowed them to one value. The op
    takes them as they are: their values are read when the graph runs."""
    torch._dynamo.reset()
    f1 = torch.compile(rmsnorm, fullgraph=True)
    x0 = torch.randn(1, 1024, device="cuda", dtype=torch.float16, requires_grad=True)
    w0 = torch.randn(1024, device="cuda", requires_grad=True)
    out0 = f1(x0, w0, weight_offset=1.0)
    ref0 = rmsnorm_ref(x0.detach().float(), w0.detach(), weight_offset=1.0)
    torch.testing.assert_close(out0.float(), ref0, atol=1e-2, rtol=1e-2)

    mk = lambda *s, dt=torch.float16: torch.randn(*s, device="cuda", dtype=dt, requires_grad=True)
    x, w, res = mk(32, 1024), mk(1024, dt=torch.float32), mk(32, 1024)
    xr, wr, rr = (t.detach().clone().requires_grad_() for t in (x, w, res))
    out, res_out = f1(x, w, residual=res, eps=1e-6, prenorm=True)
    out_ref, res_out_ref = rmsnorm_ref(xr, wr, residual=rr, eps=1e-6)
    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    for got, ref in (
        (out, out_ref),
        (res_out, res_out_ref),
        (x.grad, xr.grad),
        (res.grad, rr.grad),
    ):
        torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(w.grad, wr.grad, atol=1e-2, rtol=1e-3)

    torch._dynamo.reset()
    f2 = torch.compile(rmsnorm, fullgraph=True)
    f2(torch.randn(32, 512, device="cuda", dtype=torch.float16), torch.randn(512, device="cuda"))
    x2, r2 = (torch.randn(32, 1024, device="cuda", dtype=torch.float16) for _ in range(2))
    w2 = torch.randn(1024, device="cuda")
    out2, res2 = f2(x2, w2, residual=r2, eps=1e-6, prenorm=True)
    out2_ref, res2_ref = rmsnorm_ref(x2, w2, residual=r2, eps=1e-6)
    torch.testing.assert_close(out2, out2_ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(res2, res2_ref, atol=1e-2, rtol=1e-3)


def test_tracing_a_forward_does_not_compile_its_backward(monkeypatch):
    """Softmax at an N whose forward fits a CTA's shared memory and whose backward does
    not. Compiling the forward with ``requires_grad`` traces the backward too; that must
    only record its op, never build its kernel."""
    import importlib

    sm = importlib.import_module("quack.softmax")
    cap = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    arch = torch.cuda.get_device_capability(0)[0]
    N = next(
        (
            n
            for n in (1 << p for p in range(14, 23))
            if sm.Softmax.smem_bytes(32, n, 4, arch)
            <= cap
            < sm.SoftmaxBackward.smem_bytes(32, 32, n, 4, arch)
        ),
        None,
    )
    if N is None:
        pytest.skip(f"no N fits the forward and overflows the backward at {cap} bytes")

    def forbid(*a, **k):
        raise AssertionError(f"SoftmaxBackward.compile called while tracing the forward: {a}")

    monkeypatch.setattr(sm.SoftmaxBackward, "compile", staticmethod(forbid))
    torch._dynamo.reset()
    x = (0.1 * torch.randn(2, N, device="cuda")).requires_grad_(True)
    out = torch.compile(softmax, fullgraph=True)(x)
    ref = torch.softmax(x.detach(), dim=-1)
    # Outputs are O(1/N): compare scaled values and the row sums.
    torch.testing.assert_close(out * N, ref * N, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out.sum(-1), torch.ones(2, device="cuda"), atol=1e-4, rtol=1e-4)
