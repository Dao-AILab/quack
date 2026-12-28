# Copyright (c) 2026, Tri Dao.
"""End-to-end tests for the redesigned GEMM host/interface stack:

1. Default-marker ``@gemm_epilogue`` port syntax (``RowVec``, ``ColVec``, ``Tile``,
   ``Scalar``, ``= None`` compile-out, optional outputs & sinks, pinned shape checks).
2. Self-contained operand containers (``PackedWeight`` incl. ``int4`` & ``qtip2s``
   and ``n_out < n_full`` rowvec padding/slicing, ``TransformedOperand``) through
   ``EpiMod``, ``EpiPlan.run``, and ``quack.gemm_interface.gemm`` in eager & ``torch.compile``.
3. ``config=`` explicit ``GemmConfig`` pinning across ``gemm``, ``gemm_add``,
   ``gemm_symmetric`` (incl. square-cluster validation), ``gemm_act``, ``gemm_dact``,
   ``gemm_rms``, ``gemm_norm_act`` in both eager and ``torch.compile(fullgraph=True)``.
4. Dynamic scalar values without graph recompilation, configurable ``m_bins``
   dynamic-``M`` bucketing (both sink & autotuned non-sink paths), concurrent CUDA
   streams on ``gemm_w4a16(split_k=2)``, and SM100 blockscaled ``cluster_m=2`` split-K.
"""

import itertools
import math
from functools import partial

import pytest
import torch
import torch.nn.functional as F

from quack.activation import silu as dsl_silu
from quack.activation import swiglu
from quack.cute_dsl_utils import get_compile_target_capacity, get_device_capacity
from quack.epilogue import ColVec, RowVec, Scalar, Tile, gemm_epilogue
from quack.epilogue.frontend import epilogue_from_class, unpack
from quack.epilogue.head_rmsnorm import HeadRstd
from quack.epilogue.library import linear, lse_target_epi
from quack.epilogue.ops import (
    ColVecLoad,
    ColVecReduce,
    ColVecSelect,
    OnlineLSEReduce,
    RowVecReduce,
    ScalarReduce,
    TileStore,
)
from quack.epilogue.scaled_exp import scaled_exp_target_epi
from quack.gemm_config import (
    DEFAULT_M_BINS,
    GemmConfig,
    bucket_dim,
    default_config,
    get_default_m_bins,
    set_default_m_bins,
)
from quack.gemm_interface import (
    QuantizedOut,
    gemm,
    gemm_act,
    gemm_add,
    gemm_blockscaled_ref,
    gemm_dact,
    gemm_norm_act,
    gemm_rms,
    gemm_symmetric,
)
from quack.gemm_runtime.torch_op import _COMPILE_TUNE_CACHE
from quack.gemm_w4 import gemm_w4a16
from quack.operand_transform import PackedWeight, TransformedOperand, a_transform


def _assert_close_vs_fp32(
    out: torch.Tensor, ref_fp32: torch.Tensor, ref_pt: torch.Tensor, eps=1e-5
):
    assert not torch.isnan(out).any(), "output contains NaNs"
    err = (out.float() - ref_fp32.float()).abs().max().item()
    base = (ref_pt.float() - ref_fp32.float()).abs().max().item()
    assert err <= 2.5 * base + eps, f"max diff {err:.3e} > 2.5 * pt_diff {base:.3e} + {eps}"


@gemm_epilogue(
    outputs=(TileStore("aux", optional=True),),
    reduces={"row_sum": ColVecReduce("row_sum", optional=True)},
)
def _default_marker_epi(
    acc,
    c=Tile(),
    bias=RowVec(),
    col=ColVec(),
    alpha=Scalar(neutral=1.0),
):
    x = acc * alpha if alpha is not None else acc
    if c is not None:
        x = x + c
    if bias is not None:
        x = x + bias
    if col is not None:
        x = x * col
    y = dsl_silu(x)
    return {"D": x, "aux": y, "row_sum": y}


@pytest.mark.long_running
@pytest.mark.parametrize("has_c", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("has_col", [False, True])
@pytest.mark.parametrize("alpha", [1.0, 0.75])
@pytest.mark.parametrize("want_aux", [False, True])
@pytest.mark.parametrize("want_sink", [False, True])
def test_default_marker_epilogue_compile_out(has_c, has_bias, has_col, alpha, want_aux, want_sink):
    torch.manual_seed(0)
    M, N, K = 160, 256, 128
    dtype = torch.bfloat16
    A = torch.randn(M, K, device="cuda", dtype=dtype)
    B = torch.randn(K, N, device="cuda", dtype=dtype) / math.sqrt(K)
    C = torch.randn(M, N, device="cuda", dtype=dtype) if has_c else None
    bias = torch.randn(N, device="cuda", dtype=torch.float32) if has_bias else None
    col = torch.randn(M, device="cuda", dtype=torch.float32) if has_col else None

    res = _default_marker_epi(
        A,
        B,
        c=C,
        tuned=False,
        bias=bias,
        col=col,
        alpha=alpha,
        want_outputs=("aux",) if want_aux else (),
        want_sinks=("row_sum",) if want_sink else (),
    )

    def _ref(a_t, b_t, c_t, dt):
        x = (a_t @ b_t) * alpha
        if c_t is not None:
            x = x + c_t
        if bias is not None:
            x = x + (bias if dt == torch.float32 else bias.to(dt))
        if col is not None:
            x = x * (col[:, None] if dt == torch.float32 else col.to(dt)[:, None])
        y = F.silu(x)
        return x, y, y.float().sum(dim=-1)

    x_ref, y_ref, s_ref = _ref(
        A.float(), B.float(), C.float() if C is not None else None, torch.float32
    )
    x_pt, y_pt, s_pt = _ref(A, B, C, dtype)

    _assert_close_vs_fp32(res["D"], x_ref, x_pt, eps=1e-4)
    assert ("aux" in res) == want_aux
    assert ("row_sum" in res) == want_sink
    if want_aux:
        _assert_close_vs_fp32(res["aux"], y_ref, y_pt, eps=1e-4)
    if want_sink:
        _assert_close_vs_fp32(res["row_sum"], s_ref, s_pt, eps=5e-2)


def test_default_marker_pinned_validation():
    M, N, K = 128, 128, 128
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="bias must have shape"):
        _default_marker_epi(A, B, tuned=False, bias=torch.randn(N + 8, device="cuda"))
    with pytest.raises(ValueError, match="col must have shape"):
        _default_marker_epi(A, B, tuned=False, col=torch.randn(2, M, device="cuda"))
    with pytest.raises(TypeError, match="want_outputs"):
        _default_marker_epi(A, B, tuned=False, want_outputs="aux")
    with pytest.raises(ValueError, match="unknown want_sinks"):
        _default_marker_epi(A, B, tuned=False, want_sinks=("bogus",))


@a_transform(args={"u": "colvec_ktile"})
def _scale_a_ktile(x, u):
    return x * u


@pytest.mark.parametrize("fmt_name", ["int4", "qtip2s"])
@pytest.mark.parametrize("use_compile", [False, True])
def test_operand_containers_gemm_and_epimod(fmt_name, use_compile):
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (9, 12):
        pytest.skip("RS A-operand transforms / W4 decode target SM90 and SM120")

    torch.manual_seed(42)
    M, N, K = 128, 320, 256  # N=320 exercises n_out padding -> 384 and slicing back to 320
    act = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w_ref = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    bias = torch.randn(N, device="cuda", dtype=torch.float32)

    from quack.operand_transform.formats import decode_format

    fmt = decode_format(fmt_name)
    q, sf = fmt.quantize_reference(w_ref)
    w_deq = fmt.dequant_reference(q, sf)  # (N, K) fp32
    pw = PackedWeight.from_quantized(q, sf, format=fmt_name)
    assert pw.n_out == N

    def _run_pw(a, bs):
        return gemm(a, pw, bias=bs, alpha=0.5, tuned=False)

    fn_pw = torch.compile(_run_pw, fullgraph=True) if use_compile else _run_pw
    out_gemm = fn_pw(act, bias)
    assert out_gemm.shape == (M, N)
    ref_fp32 = 0.5 * (act.float() @ w_deq.T) + bias
    ref_pt = (0.5 * (act @ w_deq.to(torch.bfloat16).T).float() + bias).to(torch.bfloat16)
    _assert_close_vs_fp32(out_gemm, ref_fp32, ref_pt, eps=2e-3)

    # Both C and the bias have logical N, although the kernel reads padded N.
    def with_residual(a, residual):
        return gemm(a, pw, c=residual, alpha=0.5, beta=-0.75, bias=bias, tuned=False)

    c = act.new_empty(M, N).normal_()
    fn_c = torch.compile(with_residual, fullgraph=True) if use_compile else with_residual
    result = fn_c(act, c)
    _assert_close_vs_fp32(result, ref_fp32 - 0.75 * c.float(), ref_pt - 0.75 * c, eps=2e-3)

    if not use_compile:
        # Eager can pad a logical bias temporarily; a plan must instead bind
        # the same padded metadata it will see when run() rebinds the pointers.
        padded_n = pw.padded_n
        d = act.new_empty(M, padded_n)
        with pytest.raises(ValueError, match="bias.*padded"):
            linear.plan(act, pw, out={"D": d}, bias=bias)
        with pytest.raises(ValueError, match="'c'.*padded"):
            linear.plan(act, pw, c=c, out={"D": d})
        with pytest.raises(ValueError, match="n_full-wide"):
            gemm(act, pw, c=c, out=c, tuned=False)
        assert gemm(act[:0], pw).shape == (0, N)
        empty = d[:0]
        assert gemm(act[:0], pw, out=empty) is empty
        assert gemm(act[:0], pw, out_dtype=torch.float4_e2m1fn_x2).shape == (0, N // 2)
        assert gemm(act, pw._replace(n_out=0)).untyped_storage().nbytes() == 0
        with pytest.raises(ValueError, match="2D"):
            gemm_w4a16(act[:0].unsqueeze(0), pw)
        if fmt_name == "qtip2s":
            pw0 = PackedWeight.from_quantized(q[:, :0], format=fmt_name)
            with pytest.raises(ValueError, match="K mismatch"):
                gemm(act, pw0)
            with pytest.raises(ValueError, match="n_out"):
                gemm(act[:0], pw._replace(n_out=padded_n + 1))
            with pytest.raises(ValueError, match="K > 0"):
                gemm(act[:, :0], pw0, bias=bias)
        inputs = dict(out={"D": d}, alpha=0.5, bias=F.pad(bias, (0, padded_n - N)))
        plan = linear.plan(act, pw, **inputs)
        plan.run(act, pw, **inputs)
        _assert_close_vs_fp32(d[:, :N], ref_fp32, ref_pt, eps=2e-3)

        # Replay reads the newly bound residual, not the sample used for planning.
        plan = linear.plan(act, pw, c=torch.zeros_like(d), beta=0.25, **inputs)
        plan.run(act, pw, c=F.pad(c, (0, padded_n - N)), beta=-0.75, **inputs)
        _assert_close_vs_fp32(d[:, :N], ref_fp32 - 0.75 * c.float(), ref_pt - 0.75 * c, eps=2e-3)

        # A padded destination can double as C for both store paths.
        for beta in (1.0, -0.5):
            d[:, :N].copy_(c)
            gemm(act, pw, c=d, out=d, beta=beta, alpha=0.5, bias=bias, tuned=False)
            _assert_close_vs_fp32(
                d[:, :N], ref_fp32 + beta * c.float(), ref_pt + beta * c, eps=2e-3
            )

    if not use_compile and fmt_name == "int4":
        # EpiPlan.run with PackedWeight (aligned N=384) and TransformedOperand
        N_al = 384
        w_al = torch.randn(N_al, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
        q_al, sf_al = fmt.quantize_reference(w_al)
        w_al_deq = fmt.dequant_reference(q_al, sf_al)
        pw_al = PackedWeight.from_quantized(q_al, sf_al, format="int4")
        out_plan = torch.empty(M, N_al, device="cuda", dtype=torch.bfloat16)
        mod_d = linear
        plan = mod_d.plan(act, pw_al, out={"D": out_plan})
        plan.run(act, pw_al, out={"D": out_plan})
        _assert_close_vs_fp32(
            out_plan, act.float() @ w_al_deq.T, act @ w_al_deq.to(torch.bfloat16).T, eps=2e-3
        )

    if fmt_name == "int4":
        # Value transform container on A (with runtime colvec_ktile strip: (K // 64, M))
        B = torch.randn(K, 256, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
        u = torch.randn(K // 64, M, device="cuda", dtype=torch.bfloat16)
        cfg_rs = GemmConfig(
            tile_m=128,
            tile_n=128,
            tile_k=64,
            cluster_m=1,
            cluster_n=1,
            pingpong=False,
            is_dynamic_persistent=False,
            device_capacity=cap,
        )

        def _run_ta(a, u_in, b_in, bs):
            return gemm(
                TransformedOperand(a, _scale_a_ktile, u=u_in),
                b_in,
                bias=bs,
                config=cfg_rs,
                tuned=False,
            )

        fn_ta = torch.compile(_run_ta, fullgraph=True) if use_compile else _run_ta
        out_ta = fn_ta(act, u, B, bias[:256])
        A_scaled_fp32 = act.float() * u.T.float().repeat_interleave(64, dim=-1)
        A_scaled_pt = act * u.T.repeat_interleave(64, dim=-1)
        ref_ta_fp32 = A_scaled_fp32 @ B.float() + bias[:256]
        ref_ta_pt = (A_scaled_pt @ B).float() + bias[:256]
        _assert_close_vs_fp32(out_ta, ref_ta_fp32, ref_ta_pt, eps=1e-3)


@pytest.mark.long_running
@pytest.mark.parametrize("use_compile", [False, True])
def test_explicit_config_across_public_entrypoints(use_compile):
    torch.manual_seed(7)
    M, N, K = 256, 256, 256
    dtype = torch.bfloat16
    dev = torch.device("cuda")
    cap = get_device_capacity(dev)[0]
    cfg = default_config(dev)
    sym_cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=cap >= 10,
        device_capacity=cap,
    )

    A = torch.randn(M, K, device=dev, dtype=dtype)
    B = torch.randn(K, N, device=dev, dtype=dtype) / math.sqrt(K)
    C = torch.randn(M, N, device=dev, dtype=dtype)
    C_sym = 0.5 * (C + C.T)
    bias = torch.randn(N, device=dev, dtype=torch.float32)
    rstd_in = torch.rand(M, device=dev, dtype=torch.float32) + 0.5

    def _wrap(fn):
        return torch.compile(fn, fullgraph=True) if use_compile else fn

    out_g = _wrap(lambda a, b, bs: gemm(a, b, bias=bs, config=cfg, tuned=False))(A, B, bias)
    _assert_close_vs_fp32(out_g, A.float() @ B.float() + bias, (A @ B).float() + bias, eps=1e-4)

    out_add = _wrap(
        lambda a, b, c: gemm_add(a, b, c, alpha=1.25, beta=0.5, config=cfg, tuned=False)
    )(A, B, C)
    _assert_close_vs_fp32(
        out_add,
        1.25 * (A.float() @ B.float()) + 0.5 * C.float(),
        1.25 * (A @ B) + 0.5 * C,
        eps=1e-4,
    )

    if not use_compile:
        bad_sym_cfg = GemmConfig(
            tile_m=128, tile_n=200, cluster_m=1, cluster_n=1, device_capacity=cap
        )
        with pytest.raises(ValueError, match="supported cluster footprint"):
            gemm_symmetric(A, A.mT, C=C_sym, config=bad_sym_cfg)

    out_sym_buf = torch.full((M, M), float("nan"), device=dev, dtype=dtype)
    out_sym = _wrap(lambda a, c, o: gemm_symmetric(a, a.mT, C=c, out=o, config=sym_cfg))(
        A, C_sym, out_sym_buf
    )
    _assert_close_vs_fp32(
        out_sym, A.float() @ A.float().T + C_sym.float(), A @ A.T + C_sym, eps=1e-3
    )

    pre_act, post_act = _wrap(
        lambda a, b, bs: gemm_act(a, b, bias=bs, activation="silu", config=cfg, tuned=False)
    )(A, B, bias)
    pre_ref = A.float() @ B.float() + bias
    _assert_close_vs_fp32(pre_act, pre_ref, (A @ B).float() + bias, eps=1e-4)
    _assert_close_vs_fp32(post_act, F.silu(pre_ref), F.silu((A @ B + bias.to(dtype))), eps=1e-3)

    dx, dpost, dcol = _wrap(
        lambda a, b, pre, s: gemm_dact(
            a,
            b,
            pre,
            activation="silu",
            colvec_scale=s,
            colvec_reduce=True,
            config=cfg,
            tuned=False,
        )
    )(A, B, pre_act, rstd_in)

    def _dact_silu_ref(a_t, b_t, pre_t, scale_t, dt):
        acc = a_t @ b_t
        sc = scale_t[:, None] if dt == torch.float32 else scale_t.to(dt)[:, None]
        dout = acc * sc
        sig = torch.sigmoid(pre_t.float())
        out_act = (pre_t.float() * sig).to(dt)
        dx_out = (dout.float() * sig * (1.0 + pre_t.float() * (1.0 - sig))).to(dt)
        dpost_out = (out_act * sc).to(dt)
        dcol_out = (out_act.float() * acc.float()).sum(dim=-1)
        return dx_out, dpost_out, dcol_out

    dx_ref, dpost_ref, dcol_ref = _dact_silu_ref(
        A.float(), B.float(), pre_act.float(), rstd_in, torch.float32
    )
    dx_pt, dpost_pt, dcol_pt = _dact_silu_ref(A, B, pre_act, rstd_in, dtype)
    _assert_close_vs_fp32(dx, dx_ref, dx_pt, eps=1e-3)
    _assert_close_vs_fp32(dpost, dpost_ref, dpost_pt, eps=1e-3)
    _assert_close_vs_fp32(dcol, dcol_ref, dcol_pt, eps=5e-2)

    d_rms, rstd_out = _wrap(
        lambda a, b, c, w: gemm_rms(a, b, C=c, norm_weight=w, config=cfg, tuned=False)
    )(A, B, C, bias.to(dtype))
    raw_ref = A.float() @ B.float() + C.float()
    rstd_ref = torch.rsqrt(raw_ref.square().mean(dim=-1) + 1e-6)
    _assert_close_vs_fp32(
        d_rms, raw_ref * bias.to(dtype).float(), (A @ B + C) * bias.to(dtype), eps=1e-3
    )
    assert (rstd_out - rstd_ref).abs().max().item() < 5e-3

    _, norm_post = _wrap(
        lambda a, b, r: gemm_norm_act(a, b, rstd=r, activation="silu", config=cfg, tuned=False)
    )(A, B, rstd_out)
    _assert_close_vs_fp32(
        norm_post,
        F.silu((A.float() @ B.float()) * rstd_out[:, None]),
        F.silu((A @ B).float() * rstd_out[:, None]).to(dtype),
        eps=1e-3,
    )


def test_dynamic_scalar_no_recompile():
    import torch._dynamo.testing

    torch.manual_seed(19)
    M, N, K = 128, 256, 128
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)

    # 1. 1-element device Tensor scalar: zero Dynamo recompilations across values
    cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")

    @torch.compile(backend=cnt, fullgraph=True)
    def scaled_epi_ptr(a, b, alpha_t):
        return _default_marker_epi(a, b, tuned=False, alpha=alpha_t)["D"]

    for alpha in (0.25, 0.75, 1.5):
        alpha_t = torch.tensor([alpha], device="cuda", dtype=torch.float32)
        out = scaled_epi_ptr(A, B, alpha_t)
        _assert_close_vs_fp32(
            out, (A.float() @ B.float()) * alpha, (A @ B).float() * alpha, eps=1e-4
        )
    assert cnt.frame_count == 1, (
        f"expected 1 compiled frame across device-scalar alphas, got {cnt.frame_count}"
    )

    # 2. Python float scalar under dynamic=True + fullgraph=True (SymFloat safe)
    @torch.compile(fullgraph=True, dynamic=True)
    def scaled_epi_imm(a, b, alpha: float):
        return _default_marker_epi(a, b, tuned=False, alpha=alpha)["D"]

    for alpha in (0.25, 1.25):
        out = scaled_epi_imm(A, B, alpha)
        _assert_close_vs_fp32(
            out, (A.float() @ B.float()) * alpha, (A @ B).float() * alpha, eps=1e-4
        )


@pytest.mark.long_running
def test_m_bins_configurability_and_dynamic_compile(monkeypatch, tmp_path):
    import quack.gemm_runtime.autotune as epi_autotune
    import quack.gemm_runtime.torch_op as torch_op_mod

    orig = get_default_m_bins()
    try:
        assert orig == DEFAULT_M_BINS
        set_default_m_bins((64, 256))
        assert get_default_m_bins() == (64, 256)
        assert bucket_dim(19) == 64
        assert bucket_dim(100) == 256
        assert bucket_dim(300) == 512
        assert bucket_dim(37, ()) == 37
        for bad in ((0,), (-1,), (128, 64), (64, 64)):
            with pytest.raises(ValueError):
                set_default_m_bins(bad)
            with pytest.raises(ValueError):
                bucket_dim(32, bad)
    finally:
        set_default_m_bins(orig)

    cap = get_device_capacity(torch.device("cuda"))[0]
    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    small_cfgs = [
        GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, device_capacity=cap),
        GemmConfig(
            tile_m=128, tile_n=256, cluster_m=1, cluster_n=1, pingpong=False, device_capacity=cap
        ),
    ]
    monkeypatch.setattr(
        epi_autotune, "_config_space", lambda mod, device, transform_a=None, **_: small_cfgs
    )
    monkeypatch.setattr(epi_autotune, "_MOD_TUNERS", {})
    torch._dynamo.reset()
    torch_op_mod._COMPILE_TUNE_CACHE.clear()

    torch.manual_seed(11)
    N, K = 512, 256
    dtype = torch.bfloat16
    B1 = torch.randn(K, N, device="cuda", dtype=dtype) / math.sqrt(K)
    B2 = torch.randn(N, N, device="cuda", dtype=dtype) / math.sqrt(N)
    w = torch.randn(N, device="cuda", dtype=dtype)

    # tuned=True exercises _resolve_config_flat + _cold_resolve_config
    def fused_rms_mlp(x):
        h, rstd = gemm_rms(x, B1, norm_weight=w, tuned=True, m_bins=(32, 128, 512))
        _, out = gemm_norm_act(
            h, B2, rstd=rstd, activation="silu", tuned=True, m_bins=(32, 128, 512)
        )
        return out

    import warnings

    compiled_fn = torch.compile(fused_rms_mlp, dynamic=True, fullgraph=True)

    with warnings.catch_warnings(record=True) as caught_warns:
        warnings.simplefilter("always")
        for M in (17, 29, 80, 112, 200):
            x = torch.randn(M, K, device="cuda", dtype=dtype)
            out_c = compiled_fn(x)
            out_e = fused_rms_mlp(x)
            raw = x.float() @ B1.float()
            rstd_ref = torch.rsqrt(raw.square().mean(dim=-1) + 1e-6)
            h_ref = raw * w.float()
            ref_fp32 = F.silu((h_ref @ B2.float()) * rstd_ref[:, None])
            raw_pt = x @ B1
            rstd_pt = torch.rsqrt(raw_pt.float().square().mean(dim=-1) + 1e-6)
            h_pt = (raw_pt.float() * w.float()).to(dtype)
            ref_pt = F.silu((h_pt @ B2).float() * rstd_pt[:, None]).to(dtype)
            _assert_close_vs_fp32(out_c, ref_fp32, ref_pt, eps=2e-3)
            _assert_close_vs_fp32(out_e, ref_fp32, ref_pt, eps=2e-3)
    fallback_warns = [
        w for w in caught_warns if "trace-time autotuning fell back" in str(w.message)
    ]
    assert not fallback_warns, f"unexpected autotune fallback warning: {fallback_warns}"
    from quack.epilogue.library import norm_act_mod, sq_reduce_mod

    expected_buckets = {
        (mod.semantic_digest, m_b)
        for mod in (sq_reduce_mod(has_aux=False), norm_act_mod("silu", gated=False))
        for m_b in (32, 128, 512)
    }
    actual_buckets = {(k[0], k[3]) for k in torch_op_mod._COMPILE_TUNE_CACHE}
    assert actual_buckets == expected_buckets

    # Verify bucketed autotuning reuses one bucket tune across M=17 and M=29
    # (including 2-D A with a 2-D (1, N) bias, 3-D (L=3) A with both 2-D (3, N)
    # and 1-D (N,) bias, and fp8 operands in _cold_resolve_config)
    _COMPILE_TUNE_CACHE.clear()
    bias_2d = torch.randn(1, N, device="cuda", dtype=dtype) * 0.1
    for M in (17, 29):
        x = torch.randn(M, K, device="cuda", dtype=dtype)
        out_b = gemm(x, B1, bias=bias_2d, alpha=0.75, tuned=True, m_bins=(32, 128))
        ref_b = 0.75 * (x.float() @ B1.float()) + bias_2d.float()
        _assert_close_vs_fp32(out_b, ref_b, (0.75 * (x @ B1).float() + bias_2d).to(dtype), eps=1e-3)
    assert len(_COMPILE_TUNE_CACHE) == 1

    x3 = torch.randn(3, 17, K, device="cuda", dtype=dtype) / math.sqrt(K)
    B3 = B1.unsqueeze(0).expand(3, -1, -1).contiguous()
    bias_3_n = torch.randn(3, N, device="cuda", dtype=dtype) * 0.1
    bias_1_n = torch.randn(N, device="cuda", dtype=dtype) * 0.1
    out_3_2d = gemm(x3, B3, bias=bias_3_n, tuned=True, m_bins=(32, 128))
    out_3_1d = gemm(x3, B3, bias=bias_1_n, tuned=True, m_bins=(32, 128))
    _assert_close_vs_fp32(
        out_3_2d,
        x3.float() @ B3.float() + bias_3_n.float().unsqueeze(1),
        x3 @ B3 + bias_3_n.unsqueeze(1),
        eps=1e-3,
    )
    _assert_close_vs_fp32(
        out_3_1d, x3.float() @ B3.float() + bias_1_n.float(), x3 @ B3 + bias_1_n, eps=1e-3
    )
    assert len(_COMPILE_TUNE_CACHE) == 3

    # fp8 sink autotuning under torch.compile (_cold_resolve_config fp8 randn)
    x_fp8 = (torch.randn(128, K, device="cuda") / math.sqrt(K)).to(torch.float8_e4m3fn)
    b_fp8 = ((torch.randn(N, K, device="cuda") / math.sqrt(K)).to(torch.float8_e4m3fn)).mT

    @torch.compile(dynamic=True, fullgraph=True)
    def fp8_rms_fn(a_f8):
        return gemm_rms(a_f8, b_fp8, out_dtype=torch.bfloat16, tuned=True, m_bins=(64, 256))

    with warnings.catch_warnings(record=True) as caught_fp8:
        warnings.simplefilter("always")
        h_fp8, rstd_fp8 = fp8_rms_fn(x_fp8)
    assert not [w for w in caught_fp8 if "trace-time autotuning fell back" in str(w.message)]
    raw_fp8 = x_fp8.float() @ b_fp8.float()
    torch.testing.assert_close(h_fp8.float(), raw_fp8, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(
        rstd_fp8, torch.rsqrt(raw_fp8.square().mean(dim=-1) + 1e-6), atol=5e-2, rtol=5e-2
    )

    # Cold bucket tuning must preserve CUDA RNG state and honor explicit fp32
    # pointer scalars even when torch default dtype is float64.
    _COMPILE_TUNE_CACHE.clear()
    x_rng = torch.randn(64, K, device="cuda", dtype=dtype)
    alpha_ptr = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    orig_def_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        torch.cuda.manual_seed(777)
        out_cold = gemm(x_rng, B1, alpha=alpha_ptr, tuned=True, m_bins=(128,))
        draw_after_cold = torch.randn(16, device="cuda", dtype=torch.float32)
        torch.cuda.manual_seed(777)
        out_warm = gemm(x_rng, B1, alpha=alpha_ptr, tuned=True, m_bins=(128,))
        draw_after_warm = torch.randn(16, device="cuda", dtype=torch.float32)
    finally:
        torch.set_default_dtype(orig_def_dt)
    assert torch.equal(draw_after_cold, draw_after_warm)
    assert torch.equal(out_cold, out_warm)


def test_concurrent_streams_w4_splitk():
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (9, 12):
        pytest.skip("W4 decode targets SM90 and SM120")

    torch.manual_seed(31)
    M, N, K = 32, 256, 2048
    from quack.operand_transform.formats import decode_format

    fmt = decode_format("int4")
    w_ref = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    q, sf_orig = fmt.quantize_reference(w_ref)
    w_deq = fmt.dequant_reference(q, sf_orig)
    blob, sf = fmt.prepare(q, sf_orig)

    act0 = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    act1 = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    ref0 = act0.float() @ w_deq.T
    ref1 = act1.float() @ w_deq.T
    pt0 = act0 @ w_deq.to(torch.bfloat16).T
    pt1 = act1 @ w_deq.to(torch.bfloat16).T

    # Warm compile/cache first
    _ = gemm_w4a16(act0, blob, sf, wformat="int4", split_k=2)
    torch.cuda.synchronize()

    s0 = torch.cuda.Stream()
    s1 = torch.cuda.Stream()
    for _ in range(6):
        with torch.cuda.stream(s0):
            out0 = gemm_w4a16(act0, blob, sf, wformat="int4", split_k=2)
        with torch.cuda.stream(s1):
            out1 = gemm_w4a16(act1, blob, sf, wformat="int4", split_k=2)
        s0.synchronize()
        s1.synchronize()
        _assert_close_vs_fp32(out0, ref0, pt0, eps=2e-3)
        _assert_close_vs_fp32(out1, ref1, pt1, eps=2e-3)


def test_sm100_blockscaled_cluster_m2_splitk():
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11):
        pytest.skip("SM100/SM110 2-CTA vs 1-CTA blockscaled split-K regression test")

    from quack.blockscaled.operand import BlockScaledFormat, BlockScaledOperand
    from quack.blockscaled.utils import blockscaled_quantize

    torch.manual_seed(53)
    # M=192 with tile_m=128, cluster_m=2: dense 2-CTA would use cta_tile_m=64 (m_pad=192),
    # whereas blockscaled uses 1-CTA MMA with cta_tile_m=128 (requiring m_pad=256).
    M, N, K = 192, 256, 512
    a_hp = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    w_hp = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    qa, sfa = blockscaled_quantize(a_hp, "mxfp8_e4m3")
    qw, sfw = blockscaled_quantize(w_hp, "mxfp8_e4m3")
    fmt = BlockScaledFormat.from_name("mxfp8_e4m3")
    A_bs = BlockScaledOperand.from_parts(qa, sfa, fmt)
    B_bs = BlockScaledOperand.from_parts(qw, sfw, fmt).mT

    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        tile_k=None,
        cluster_m=2,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=True,
        device_capacity=cap,
    )
    out = gemm(A_bs, B_bs, config=cfg, split_k=2, tuned=False)
    ref_fp32 = gemm_blockscaled_ref(A_bs, B_bs, out_dtype=torch.float32)
    ref_bf16 = ref_fp32.to(torch.bfloat16)
    _assert_close_vs_fp32(out, ref_fp32, ref_bf16, eps=2e-3)


def test_unified_host_dispatcher():
    """Verify the linear and symmetric mods share GemmEpiPlan / _compile_gemm_epi,
    hit epi_static when all epilogue ops are absent or staged to split-K reduce,
    and preserve exact numerical behavior."""
    from quack.gemm_symmetric import symmetric
    from quack.gemm_config import SplitKMode
    from quack.gemm_runtime.host import GemmEpiPlan

    torch.manual_seed(71)
    M, N, K = 256, 256, 512
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    B = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    D = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    plan = linear.plan(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
        ),
    )
    plan.run(A, B.mT, out={"D": D})
    plan_plain = plan.gemm_plan
    assert isinstance(plan_plain, GemmEpiPlan)
    assert plan_plain.epi_static is not None
    ref_plain = A.float() @ B.float().T
    _assert_close_vs_fp32(D, ref_plain, A @ B.T, eps=1e-3)

    # Staged SEPARATE split-K with alpha + bias + add_to_output routes epilogue to reduce
    A3 = A.unsqueeze(0)
    B3 = B.unsqueeze(0)
    D0 = torch.randn(1, M, N, device="cuda", dtype=torch.bfloat16) * 0.25
    D_sep = D0.clone()
    bias = torch.randn(1, N, device="cuda", dtype=torch.bfloat16) * 0.1
    plan = linear.plan(
        A3,
        B3.mT,
        out={"D": D_sep},
        config=GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
        ),
        alpha=0.75,
        add_to_output=True,
        split_k=2,
        split_k_mode=SplitKMode.SEPARATE,
        bias=bias,
    )
    plan.run(A3, B3.mT, out={"D": D_sep}, alpha=0.75, bias=bias)
    plan_sep = plan.gemm_plan
    assert isinstance(plan_sep, GemmEpiPlan)
    assert plan_sep.epi_static is not None
    assert plan_sep.staged_split_k and plan_sep.staged_add_to_output
    ref_sep_fp32 = D0.float() + 0.75 * (A3.float() @ B3.float().mT) + bias.float().unsqueeze(1)
    ref_sep_bf16 = D0 + (0.75 * (A3 @ B3.mT) + bias.unsqueeze(1)).to(torch.bfloat16)
    _assert_close_vs_fp32(D_sep, ref_sep_fp32, ref_sep_bf16, eps=2e-3)

    # The mirrored store is derived from D at trace time, so the epilogue is static.
    D_sym = torch.empty(M, M, device="cuda", dtype=torch.bfloat16)
    plan_sym = symmetric.plan(
        A,
        A.mT,
        out={"D": D_sym},
        config=GemmConfig(tile_m=128, tile_n=128, cluster_m=1, pingpong=False),
    )
    plan_sym.run(A, A.mT, out={"D": D_sym})
    plan_sym = plan_sym.gemm_plan
    assert isinstance(plan_sym, GemmEpiPlan)
    assert plan_sym.epi_static is not None
    ref_sym_fp32 = A.float() @ A.float().T
    _assert_close_vs_fp32(D_sym, ref_sym_fp32, A @ A.T, eps=1e-3)
    torch.testing.assert_close(D_sym, D_sym.T, atol=0, rtol=0)


@gemm_epilogue(reduces={"rmax": ColVecReduce("rmax", combine="max", check_oob=False)})
def _nocheck_max_epi(acc):
    return {"D": acc, "rmax": acc}


def test_fused_value_transform():
    if get_device_capacity(torch.device("cuda"))[0] not in (9, 12):
        pytest.skip("A-operand transforms require SM90 or SM120")
    torch.manual_seed(83)
    m, n, k = 128, 1408, 256
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / math.sqrt(k)
    b = torch.randn(k, n, device="cuda", dtype=a.dtype) / math.sqrt(k)
    c = a.new_empty(m, n).normal_()
    u = a.new_empty(k // 64, m).normal_()
    transformed = TransformedOperand(a, _scale_a_ktile, u=u)
    # A value transform produces bf16 MMA inputs, not an fp32 intermediate.
    # Accumulate those rounded inputs in fp32 for the reference, including RMS.
    scaled = a * u.T.repeat_interleave(64, dim=-1)
    ref = scaled.float() @ b.float()
    pt = scaled @ b
    result = gemm(transformed, b, c=c, beta=0.5, tuned=False)
    _assert_close_vs_fp32(result, ref + 0.5 * c, pt + 0.5 * c, eps=1e-3)

    pre, post = gemm_act(transformed, b, C=c, activation="relu", tuned=False)
    _assert_close_vs_fp32(pre, ref + c, pt + c, eps=1e-3)
    _assert_close_vs_fp32(post, (ref + c).relu(), (pt + c).relu(), eps=1e-3)
    dx, saved = gemm_dact(transformed, b, c, activation="relu", tuned=False)
    _assert_close_vs_fp32(dx, ref * (c > 0), pt * (c > 0), eps=1e-3)
    torch.testing.assert_close(saved, c.relu(), rtol=0, atol=0)
    raw, rstd = gemm_rms(transformed, b, tuned=False)
    _assert_close_vs_fp32(raw, ref, pt, eps=1e-3)
    ref_rstd = torch.rsqrt(ref.square().mean(-1) + 1e-6)
    torch.testing.assert_close(rstd, ref_rstd, rtol=1e-4, atol=1e-4)
    _, post = gemm_norm_act(transformed, b, rstd=rstd, activation="relu", tuned=False)
    _assert_close_vs_fp32(
        post, ref.relu() * ref_rstd[:, None], (pt.relu() * rstd[:, None]).to(a.dtype), eps=1e-3
    )


def test_compile_fallback_nocheck_sink_and_packed_weight():
    """Verify compile_call fallback config selection filters by device arch,
    checks check_oob=False divisibility on exact N (N=1408 = 11*128, not divisible
    by SM90 default tile_n=192, SM100 default tile_n=256, or bucketed 1536), and
    honors non-pingpong rules + single-bin reuse for PackedWeight + m_bins."""
    import torch._dynamo.testing

    torch.manual_seed(83)
    M, N, K = 128, 1408, 256
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)

    @torch.compile(fullgraph=True, dynamic=True)
    def run_rmax(a, b):
        res = _nocheck_max_epi(a, b, tuned=True, m_bins=(64, 256))
        return res["D"], res["rmax"]

    d_out, rmax_out = run_rmax(A, B)
    ref = A.float() @ B.float()
    _assert_close_vs_fp32(d_out, ref, A @ B, eps=1e-3)
    torch.testing.assert_close(rmax_out, ref.amax(dim=-1), atol=2e-2, rtol=1e-2)

    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap in (9, 12):
        from quack.operand_transform.formats import decode_format

        fmt = decode_format("int4")
        w_ref = torch.randn(256, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
        q, sf = fmt.quantize_reference(w_ref)
        w_deq = fmt.dequant_reference(q, sf)
        pw = PackedWeight.from_quantized(q, sf, format="int4")

        with pytest.raises(NotImplementedError, match="PackedWeight"):
            gemm_act(A, pw, activation="silu")

        cnt_pw = torch._dynamo.testing.CompileCounterWithBackend("inductor")

        @torch.compile(backend=cnt_pw, fullgraph=True, dynamic=True)
        def run_pw_mbins(a):
            return gemm(a, pw, tuned=True, m_bins=(32, 128))

        # M=48, 96, 112 straddle pick_w4_cfg's internal m<=64 threshold while
        # staying inside a single (32, 128) m_bin -> zero recompiles after first call.
        run_pw_mbins(A[:48])
        frames_first = cnt_pw.frame_count
        assert frames_first >= 1
        for m_dyn in (48, 96, 112):
            a_dyn = A[:m_dyn]
            out_pw = run_pw_mbins(a_dyn)
            _assert_close_vs_fp32(
                out_pw,
                a_dyn.float() @ w_deq.T,
                a_dyn @ w_deq.to(torch.bfloat16).T,
                eps=2e-3,
            )
        assert cnt_pw.frame_count == frames_first, (
            f"expected 0 recompiles across M=48,96,112, got {cnt_pw.frame_count - frames_first}"
        )


def test_batched_shared_1d_bias():
    torch.manual_seed(91)
    L, M, N, K = 3, 128, 256, 256
    A_b = torch.randn(L, M, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    B_b = torch.randn(L, K, N, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    bias_1d = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.25
    ref_b_fp32 = A_b.float() @ B_b.float() + bias_1d.float()
    ref_b_bf16 = A_b @ B_b + bias_1d
    for _ in range(2):
        out_b = gemm(A_b, B_b, bias=bias_1d, tuned=False)
        _assert_close_vs_fp32(out_b, ref_b_fp32, ref_b_bf16, eps=1e-3)


def test_staged_split_k_concat_layout_and_scalar_validation():
    from quack.gemm_config import SplitKMode
    from quack.gemm_interface import gemm_add_ref

    torch.manual_seed(92)
    M, N = 128, 256
    A_c = torch.randn(2, M, 512, device="cuda", dtype=torch.bfloat16) / math.sqrt(512)
    B_c = torch.randn(2, 512, N, device="cuda", dtype=torch.bfloat16) / math.sqrt(512)
    C_c = torch.randn(2, M, N, device="cuda", dtype=torch.bfloat16) * 0.5
    for concat in (("C", "bias"), ("C", "out")):
        for bias_dt in (torch.float32, torch.bfloat16) if "bias" in concat else (None,):
            bias_c = (
                torch.randn(N, device="cuda", dtype=bias_dt) * 0.2 if bias_dt is not None else None
            )
            out_c = gemm_add(
                A_c,
                B_c,
                C_c,
                bias=bias_c,
                alpha=0.8,
                beta=0.6,
                concat_layout=concat,
                split_k=2,
                split_k_mode=SplitKMode.SEPARATE,
                tuned=False,
            )
            ref_c_fp32 = gemm_add_ref(
                A_c.float(),
                B_c.float(),
                C_c.float(),
                bias=bias_c.float() if bias_c is not None else None,
                alpha=0.8,
                beta=0.6,
                out_dtype=torch.float32,
                concat_layout=concat,
            )
            ref_c_bf16 = gemm_add_ref(
                A_c,
                B_c,
                C_c,
                bias=bias_c,
                alpha=0.8,
                beta=0.6,
                out_dtype=torch.bfloat16,
                concat_layout=concat,
            )
            _assert_close_vs_fp32(out_c, ref_c_fp32, ref_c_bf16, eps=2e-3)

    D_s = torch.empty(1, M, N, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        linear(
            A_c[:1],
            B_c[:1].mT.contiguous().mT,
            out={"D": D_s},
            config=GemmConfig(
                tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
            ),
            alpha=torch.tensor([0.5], dtype=torch.float32, device="cpu"),
            split_k=2,
            split_k_mode=SplitKMode.SEPARATE,
        )
    with pytest.raises(TypeError, match="scalar 'alpha' tensor must have dtype Float32"):
        linear(
            A_c[:1],
            B_c[:1].mT.contiguous().mT,
            out={"D": D_s},
            config=GemmConfig(
                tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
            ),
            alpha=torch.tensor([0.5], dtype=torch.float16, device="cuda"),
            split_k=2,
            split_k_mode=SplitKMode.SEPARATE,
        )


def test_split_k_one_mode_disk_key_normalized(monkeypatch):
    from quack.cache.jit import _key_to_hash
    import quack.gemm_runtime.host as host_mod
    from quack.gemm_config import SplitKMode

    class _Seen(Exception):
        pass

    seen_keys = []

    def spy(*args, **kwargs):
        seen_keys.append(_key_to_hash((args, tuple(sorted(kwargs.items())))))
        raise _Seen

    A = torch.empty(1, 128, 256, device="cuda", dtype=torch.bfloat16)
    B = torch.empty(1, 256, 256, device="cuda", dtype=torch.bfloat16)
    D = torch.empty(1, 128, 256, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(host_mod, "_compile_gemm_epi", spy)
    for sk_mode in (SplitKMode.SERIAL, 0, SplitKMode.SEPARATE):
        monkeypatch.setattr(linear, "_plan_cache", {})
        monkeypatch.setattr(linear, "_call_cache", {})
        with pytest.raises(_Seen):
            linear(
                A,
                B.mT,
                out={"D": D},
                config=GemmConfig(
                    tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
                ),
                split_k=1,
                split_k_mode=sk_mode,
            )
    assert seen_keys[0] == seen_keys[1] == seen_keys[2]


def test_epilogue_from_class_rejects_local_class():
    import quack.gemm as gemm_mod

    class _LocalGemm(gemm_mod.GemmDefaultSm90):
        pass

    with pytest.raises(ValueError, match="module-level"):
        epilogue_from_class(_LocalGemm)


def test_epimod_asymmetric_5d_6d_sf():
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11, 12) or get_compile_target_capacity()[0] < 10:
        pytest.skip("SM100/SM120 blockscaled")
    from quack.blockscaled.operand import BlockScaledFormat, BlockScaledOperand
    from quack.blockscaled.utils import blockscaled_quantize

    torch.manual_seed(93)
    M, N, K = 128, 256, 256
    a2 = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    w2 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    qa, sfa5 = blockscaled_quantize(a2, "mxfp8_e4m3")
    qw, sfb5 = blockscaled_quantize(w2, "mxfp8_e4m3")
    sfb6 = sfb5.unsqueeze(0)
    D_bs = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    linear(
        qa,
        qw.mT,
        out={"D": D_bs},
        config=GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
        ),
        SFA=sfa5,
        SFB=sfb6,
        bs_format_a="mxfp8_e4m3",
        bs_format_b="mxfp8_e4m3",
    )
    fmt = BlockScaledFormat.from_name("mxfp8_e4m3")
    ref_bs_fp32 = gemm_blockscaled_ref(
        BlockScaledOperand.from_parts(qa, sfa5, fmt),
        BlockScaledOperand.from_parts(qw, sfb5, fmt).mT,
        out_dtype=torch.float32,
    )
    _assert_close_vs_fp32(D_bs, ref_bs_fp32, ref_bs_fp32.to(torch.bfloat16), eps=2e-3)


# ── EpiMod plan()/run(), reduce sinks, varlen_m, swap_ab, StaticEpi ─────────

_CLUSTER_M = (
    2
    if torch.cuda.is_available() and get_device_capacity(torch.device("cuda"))[0] in (9, 10, 11)
    else 1
)
_IFACE_CFG = GemmConfig(
    tile_m=128,
    tile_n=256,
    tile_k=None,
    pingpong=False,
    is_dynamic_persistent=False,
    cluster_m=_CLUSTER_M,
    cluster_n=1,
)
_IFACE_CFG_CM1 = GemmConfig(
    tile_m=128,
    tile_n=256,
    tile_k=None,
    pingpong=False,
    is_dynamic_persistent=False,
    cluster_m=1,
    cluster_n=1,
)
_IFACE_CFG_SWAP = GemmConfig(
    tile_m=128,
    tile_n=256,
    tile_k=None,
    pingpong=False,
    is_dynamic_persistent=False,
    cluster_m=_CLUSTER_M,
    cluster_n=1,
    swap_ab=True,
)


@gemm_epilogue(outputs=("doubled",))
def _bias_double(acc, bias):
    y = acc + bias
    return {"D": y, "doubled": y * 2.0}


@gemm_epilogue(reduces={"sq": ColVecReduce("sq", scaled=True)})
def _sq_reduce(acc):
    return {"D": acc, "sq": (acc, acc)}


@gemm_epilogue(reduces={"colsum": RowVecReduce("colsum")})
def _colsum(acc):
    return {"D": acc, "colsum": acc}


@gemm_epilogue(outputs=(TileStore("postact", elems_per_acc=0.5), "preact"), mode="acc_pair")
def _swiglu_preact(acc):
    gate, up = unpack(acc)
    return {"postact": swiglu(gate, up), "preact": acc}


def _iface_inputs(m=512, n=768, k=256, dtype=torch.bfloat16):
    A = torch.randn(m, k, device="cuda", dtype=dtype) / 8
    B = torch.randn(k, n, device="cuda", dtype=dtype) / 8
    return A, B


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_epi_out_buffers_and_store_d(dtype):
    torch.manual_seed(0)
    A, B = _iface_inputs(dtype=dtype)
    bias = torch.randn(1, B.shape[-1], device="cuda", dtype=torch.float32)
    dbl = torch.empty(A.shape[0], B.shape[-1], device="cuda", dtype=torch.float32)
    res = _bias_double(A, B, config=_IFACE_CFG, bias=bias, out={"doubled": dbl}, store_d=False)
    assert "D" not in res and res["doubled"] is dbl
    ref = 2 * ((A.float() @ B.float()) + bias)
    torch.testing.assert_close(dbl, ref, atol=4e-2, rtol=2e-2)


def test_epi_full_width_output():
    torch.manual_seed(0)
    A, B = _iface_inputs()
    res = _swiglu_preact(A, B, config=_IFACE_CFG, store_d=False)
    ref_preact = A.float() @ B.float()
    ref_gate, ref_up = ref_preact[:, 0::2], ref_preact[:, 1::2]
    ref_postact = F.silu(ref_gate) * ref_up
    assert set(res) == {"postact", "preact"}
    torch.testing.assert_close(res["postact"].float(), ref_postact, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["preact"].float(), ref_preact, atol=2e-2, rtol=2e-2)


def test_epi_scaled_colvec_and_rowvec_reduces():
    torch.manual_seed(0)
    A, B = _iface_inputs()
    ref_d = A.float() @ B.float()

    res_sq = _sq_reduce(A, B, config=_IFACE_CFG)
    torch.testing.assert_close(res_sq["D"].float(), ref_d, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res_sq["sq"], ref_d.square().sum(-1), rtol=1e-3, atol=1e-2)

    # RowVecReduce across both cluster_m=1 and cluster_m=2 (SM100 2-CTA per-CTA tile=64)
    for cfg in ({1: (_IFACE_CFG_CM1,)}).get(_CLUSTER_M, (_IFACE_CFG_CM1, _IFACE_CFG)):
        res_col = _colsum(A, B, config=cfg)
        torch.testing.assert_close(res_col["colsum"], ref_d.sum(0), rtol=1e-3, atol=1e-1)


def test_epi_plan_run_and_reduce_scratch():
    torch.manual_seed(0)
    A, B = _iface_inputs()
    bias = torch.randn(1, B.shape[-1], device="cuda", dtype=torch.float32)

    # 1. plan() must never launch or write output buffers
    poison = {
        "D": torch.full((512, 768), 7.0, device="cuda", dtype=torch.bfloat16),
        "doubled": torch.full((512, 768), 7.0, device="cuda", dtype=torch.bfloat16),
    }
    plan = _bias_double.plan(A, B, out=poison, config=_IFACE_CFG, bias=bias)
    torch.cuda.synchronize()
    assert (poison["D"] == 7.0).all() and (poison["doubled"] == 7.0).all()

    # 2. plan.run() matches eager bit-for-bit across fresh inputs
    eager = _bias_double(A, B, config=_IFACE_CFG, bias=bias)
    plan.run(A, B, out=poison, bias=bias)
    assert torch.equal(poison["D"], eager["D"])
    assert torch.equal(poison["doubled"], eager["doubled"])
    A2, B2 = _iface_inputs()
    plan.run(A2, B2, out=poison, bias=bias)
    eager2 = _bias_double(A2, B2, config=_IFACE_CFG, bias=bias)
    assert torch.equal(poison["D"], eager2["D"])

    # 3. plan-attached scratch carries reduce partials
    eager_sq = _sq_reduce(A, B, config=_IFACE_CFG)
    out_sq = {"D": torch.empty_like(eager_sq["D"])}
    plan_sq = _sq_reduce.plan(A, B, out=out_sq, config=_IFACE_CFG)
    plan_sq.run(A, B, out=out_sq)
    torch.testing.assert_close(plan_sq.scratch["sq"].sum(-1), eager_sq["sq"], rtol=1e-5, atol=1e-5)
    assert torch.equal(out_sq["D"], eager_sq["D"])


def test_epi_tuned_and_compiled_reduce_sinks():
    torch.manual_seed(0)
    A, B = _iface_inputs(m=256, n=512, k=256)
    ref_d = A.float() @ B.float()

    # Eager tuned worst-case sink allocation + warm replay
    res = _sq_reduce(A, B)
    torch.testing.assert_close(res["sq"], ref_d.square().sum(-1), rtol=1e-3, atol=1e-2)
    res2 = _sq_reduce(A, B)
    assert torch.equal(res2["D"], res["D"])

    # Traced reduce-sink finalization under torch.compile
    def f(a, b):
        r = _sq_reduce(a, b, config=_IFACE_CFG)
        return r["D"], r["sq"]

    eager_d, eager_sq = f(A, B)
    comp_d, comp_sq = torch.compile(f, fullgraph=True, dynamic=False)(A, B)
    assert torch.equal(comp_d, eager_d)
    torch.testing.assert_close(comp_sq, eager_sq, rtol=1e-5, atol=1e-5)


@gemm_epilogue(
    reduces={
        "rowsum": ColVecReduce("rowsum"),
        "amax": ColVecReduce("amax", combine="max", transform="abs"),
    }
)
def _rowsum_amax(acc):
    return {"D": acc, "rowsum": acc, "amax": acc}


@pytest.mark.parametrize("tile_n", [16, 128])
def test_epi_colvec_reduce_cta_m64(tile_n):
    """ColVecReduce on 1-CTA 64-row tiles. SM100 loads that accumulator with
    16dp TMEM loads, so the reduce state groups its fragment modes differently
    from the fn's (tRS_rD-shaped) sink values; they only agree by flat index."""
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11):
        pytest.skip("SM100/SM110 TMEM epilogue")
    torch.manual_seed(0)
    A, B = _iface_inputs(m=256, n=512, k=256)
    ref_d = A.float() @ B.float()
    cfg = GemmConfig(
        tile_m=64,
        tile_n=tile_n,
        pingpong=False,
        is_dynamic_persistent=False,
        cluster_m=1,
        cluster_n=1,
        device_capacity=cap,
    )
    res = _sq_reduce(A, B, config=cfg)
    torch.testing.assert_close(res["sq"], ref_d.square().sum(-1), rtol=1e-3, atol=1e-2)
    res = _rowsum_amax(A, B, config=cfg)
    torch.testing.assert_close(res["rowsum"], ref_d.sum(-1), rtol=1e-3, atol=1e-2)
    torch.testing.assert_close(res["amax"], ref_d.abs().amax(-1), rtol=1e-3, atol=1e-2)


@gemm_epilogue(reduces={"lse": OnlineLSEReduce("lse")})
def _lse_reduce(acc):
    return {"D": acc, "lse": acc}


@gemm_epilogue(
    ops={"rstd": HeadRstd("rstd", eps=1e-6)},
    prepass=lambda acc: {"rstd": acc * acc},
    prepass_outs=("rstd",),
)
def _head_rms_m64(acc, rstd):
    return {"D": acc * rstd}


def test_epi_n_folding_sinks_cta_m64():
    """OnlineLSEReduce (regular + ragged OOB), GroupedColStatsBase (HeadRstd,
    MaxLog2), and ColVecSelect on SM100 1-CTA 64-row tiles."""
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11):
        pytest.skip("SM100/SM110 TMEM epilogue")
    torch.manual_seed(0)
    cfg = GemmConfig(
        tile_m=64,
        tile_n=128,
        pingpong=False,
        is_dynamic_persistent=False,
        cluster_m=1,
        cluster_n=1,
        device_capacity=cap,
    )

    # OnlineLSEReduce on aligned and ragged shapes
    for m, n in [(256, 512), (197, 312)]:
        A, B = _iface_inputs(m=m, n=n, k=256)
        ref_d = A.float() @ B.float()
        res = _lse_reduce(A, B, config=cfg)
        lse = torch.logsumexp(res["lse"], dim=-1) if res["lse"].ndim == 2 else res["lse"]
        torch.testing.assert_close(lse, torch.logsumexp(ref_d, dim=-1), rtol=1e-3, atol=2e-2)

    # GroupedColStatsBase (HeadRstd prepass)
    A, B = _iface_inputs(m=256, n=512, k=256)
    ref_d = A.float() @ B.float()
    hd = 64
    ref_h = ref_d.view(256, -1, hd)
    ref_rms = (ref_h * torch.rsqrt(ref_h.square().mean(-1, keepdim=True) + 1e-6)).view(256, 512)
    res_rms = _head_rms_m64(A, B, config=cfg, rstd=hd)
    torch.testing.assert_close(res_rms["D"].float(), ref_rms, rtol=2e-2, atol=2e-2)

    # MaxLog2 + ColVecSelect + ColVecReduce (scaled_exp_target_epi)
    target = torch.randint(0, 512, (256,), device="cuda", dtype=torch.int32)
    max_log2_out = torch.empty((256, 512 // 128), device="cuda", dtype=torch.float32)
    res_se = scaled_exp_target_epi(
        A, B, config=cfg, max_log2=128, target=target, max_log2_out=max_log2_out
    )
    torch.testing.assert_close(
        res_se["target_logit"],
        ref_d[torch.arange(256, device="cuda"), target.long()],
        rtol=1e-3,
        atol=1e-2,
    )
    log2e = 1.4426950408889634
    ref_tiles = ref_d.view(256, 4, 128)
    torch.testing.assert_close(
        max_log2_out, torch.round(ref_tiles.amax(-1) * log2e), rtol=0, atol=1.0
    )
    ref_e = torch.exp2(ref_tiles * log2e - max_log2_out.unsqueeze(-1)).view(256, 512)
    torch.testing.assert_close(res_se["D"].float(), ref_e, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(res_se["sum_exp"], ref_e.sum(-1), rtol=2e-2, atol=2e-2)


_select_only_idx = ColVecLoad("target")


@gemm_epilogue(
    outs={"target_logit": ColVecSelect("target_logit", idx_op=_select_only_idx)},
    extra_ops=(_select_only_idx,),
)
def _select_with_c(acc, c):
    v = acc + c
    return {"D": v, "target_logit": v}


def test_colvec_select_sm100_2cta_tile_m128():
    """ColVecSelect on SM100 2-CTA tile_m=128 (cta_tile_M=64, cluster_m=2):
    each N subtile is split across 2 N-warps so a thread's columns advance by
    step_n = etN // 2, not etN. Covers D-less (aligned & ragged N), with D
    (bf16 row/col, fp32 row), ignore_index preservation, and epi_m_major=True
    with C."""
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11):
        pytest.skip("SM100/SM110 2-CTA TMEM epilogue")
    torch.manual_seed(0)
    m, n, k = 512, 1024, 256
    A = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) / math.sqrt(k) * 4
    weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / math.sqrt(k) * 4
    target = torch.randint(0, n, (m,), device="cuda", dtype=torch.int32)
    for i, col in enumerate(
        [0, 31, 32, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 255, n - 1]
    ):
        target[i] = col
    target[20:32] = -100
    valid = target >= 0
    ref = (A.float() @ weight.float().T).gather(1, target.clamp(min=0).long()[:, None])[:, 0]
    sentinel = -12345.0

    # D-less across tile_n=128, 192 (ragged N=1024), 256
    for tile_n in (128, 192, 256):
        tl = torch.full((m,), sentinel, device="cuda", dtype=torch.float32)
        lse = torch.empty((m, (n + tile_n - 1) // tile_n), device="cuda", dtype=torch.float32)
        lse_target_epi(
            A,
            weight.mT,
            out={},
            config=GemmConfig(
                tile_m=128, tile_n=tile_n, cluster_m=2, pingpong=False, is_dynamic_persistent=False
            ),
            store_d=False,
            target=target,
            lse=lse,
            target_logit=tl,
        )
        torch.testing.assert_close(tl[valid], ref[valid], rtol=1e-3, atol=1e-2)
        assert (tl[~valid] == sentinel).all()

    # With D (row-major bf16, col-major bf16, row-major fp32)
    for D in (
        torch.empty((m, n), device="cuda", dtype=torch.bfloat16),
        torch.empty((n, m), device="cuda", dtype=torch.bfloat16).T,
        torch.empty((m, n), device="cuda", dtype=torch.float32),
    ):
        tl = torch.full((m,), sentinel, device="cuda", dtype=torch.float32)
        lse = torch.empty((m, n // 256), device="cuda", dtype=torch.float32)
        lse_target_epi(
            A,
            weight.mT,
            out={"D": D},
            config=GemmConfig(
                tile_m=128, tile_n=256, cluster_m=2, pingpong=False, is_dynamic_persistent=False
            ),
            target=target,
            lse=lse,
            target_logit=tl,
        )
        torch.testing.assert_close(tl[valid], ref[valid], rtol=1e-3, atol=1e-2)
        assert (tl[~valid] == sentinel).all()

    # Standalone ColVecSelect (epi_m_major=True) with C (shrinks epi_tile_n / step_n)
    C = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
    ref_c = (A.float() @ weight.float().T + C.float()).gather(
        1, target.clamp(min=0).long()[:, None]
    )[:, 0]
    D_c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    tl_c = torch.full((m,), sentinel, device="cuda", dtype=torch.float32)
    _select_with_c(
        A,
        weight.mT,
        out={"D": D_c},
        config=GemmConfig(
            tile_m=128, tile_n=256, cluster_m=2, pingpong=False, is_dynamic_persistent=False
        ),
        target=target,
        target_logit=tl_c,
        c=C,
    )
    torch.testing.assert_close(tl_c[valid], ref_c[valid], rtol=1e-3, atol=1e-2)
    assert (tl_c[~valid] == sentinel).all()


_head_rstd_out_op = HeadRstd("rstd", eps=1e-6)


@gemm_epilogue(
    ops={"rstd": _head_rstd_out_op},
    prepass=lambda acc: {"rstd": acc * acc},
    prepass_outs=("rstd",),
    extra_ops=(_head_rstd_out_op.out("rstd_out"),),
)
def _head_rms_with_out(acc, rstd):
    return {"D": acc * rstd}


def test_grouped_col_stats_sm100_2cta_tile_m128():
    """GroupedColStatsBase (HeadRstd + GroupedColStatsOut, MaxLog2) on SM100
    2-CTA tile_m=128 (cta_tile_M=64, cluster_m=2): each N subtile is split
    across 2 N-warps so a thread's columns advance by step_n = n_e // 2.
    Covers both warp-nested groups (tile_n=128/256, hd=32/64/128/256) and
    warp-bisected groups (tile_n=192, warp_span=96, hd=64)."""
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11):
        pytest.skip("SM100/SM110 2-CTA TMEM epilogue")
    torch.manual_seed(0)
    m, k = 256, 256
    for tile_n, n, head_dims in (
        (256, 512, (32, 64, 128, 256)),
        (128, 512, (32, 64, 128)),
        (192, 384, (32, 64, 96, 192)),
    ):
        A, B = _iface_inputs(m=m, n=n, k=k)
        ref_d = A.float() @ B.float()
        cfg = GemmConfig(
            tile_m=128,
            tile_n=tile_n,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            device_capacity=cap,
        )
        for hd in head_dims:
            ref_h = ref_d.view(m, -1, hd)
            ref_rstd = torch.rsqrt(ref_h.square().mean(-1) + 1e-6)
            ref_rms = (ref_h * ref_rstd.unsqueeze(-1)).view(m, n)
            rstd_out = torch.empty((m, n // hd), device="cuda", dtype=torch.float32)
            res = _head_rms_with_out(A, B, config=cfg, rstd=hd, rstd_out=rstd_out)
            torch.testing.assert_close(res["D"].float(), ref_rms, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(rstd_out, ref_rstd, rtol=1e-2, atol=1e-2)

    # Combined MaxLog2 + ColVecSelect + ColVecReduce on 2-CTA tile_m=128, tile_n=256
    A, B = _iface_inputs(m=m, n=512, k=k)
    ref_d = A.float() @ B.float()
    cfg_256 = GemmConfig(
        tile_m=128,
        tile_n=256,
        pingpong=False,
        is_dynamic_persistent=False,
        cluster_m=2,
        cluster_n=1,
        device_capacity=cap,
    )
    target = torch.randint(0, 512, (m,), device="cuda", dtype=torch.int32)
    max_log2_out = torch.empty((m, 512 // 256), device="cuda", dtype=torch.float32)
    res_se = scaled_exp_target_epi(
        A, B, config=cfg_256, max_log2=256, target=target, max_log2_out=max_log2_out
    )
    torch.testing.assert_close(
        res_se["target_logit"],
        ref_d[torch.arange(m, device="cuda"), target.long()],
        rtol=1e-3,
        atol=1e-2,
    )
    log2e = 1.4426950408889634
    ref_tiles = ref_d.view(m, 2, 256)
    torch.testing.assert_close(
        max_log2_out, torch.round(ref_tiles.amax(-1) * log2e), rtol=0, atol=1.0
    )
    ref_e = torch.exp2(ref_tiles * log2e - max_log2_out.unsqueeze(-1)).view(m, 512)
    torch.testing.assert_close(res_se["D"].float(), ref_e, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(res_se["sum_exp"], ref_e.sum(-1), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "tile_m,tile_n,cluster_m",
    [(64, 128, 1), (128, 128, 1), (128, 128, 2), (256, 128, 2)],
)
def test_epi_colvec_reduce_col_major_d(tile_m, tile_n, cluster_m):
    """ColVecReduce with column-major (M-major) bf16 D on SM100. Even 1-CTA M=128
    and 2-CTA M=128/256 have mismatched reduce-state vs tRS_rD shapes when D is
    M-major (e.g. (((2,2,4),1),2,1) vs ((8,2),2,1))."""
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11):
        pytest.skip("SM100/SM110 TMEM epilogue")
    torch.manual_seed(0)
    A, B = _iface_inputs(m=256, n=512, k=256)
    ref_d = A.float() @ B.float()
    cfg = GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        pingpong=False,
        is_dynamic_persistent=False,
        cluster_m=cluster_m,
        cluster_n=1,
        device_capacity=cap,
    )
    D_sq = torch.empty((512, 256), device="cuda", dtype=torch.bfloat16).T
    res_sq = _sq_reduce(A, B, out={"D": D_sq}, config=cfg)
    torch.testing.assert_close(res_sq["D"].float(), ref_d, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(res_sq["sq"], ref_d.square().sum(-1), rtol=1e-3, atol=1e-2)

    D_rs = torch.empty((512, 256), device="cuda", dtype=torch.bfloat16).T
    res_rs = _rowsum_amax(A, B, out={"D": D_rs}, config=cfg)
    torch.testing.assert_close(res_rs["rowsum"], ref_d.sum(-1), rtol=1e-3, atol=1e-2)
    torch.testing.assert_close(res_rs["amax"], ref_d.abs().amax(-1), rtol=1e-3, atol=1e-2)


def test_epilogue_from_class_static():
    import quack.gemm as gemm_mod

    cap = get_device_capacity(torch.device("cuda"))[0]
    cls_map = {
        9: gemm_mod.GemmDefaultSm90,
        10: gemm_mod.GemmDefaultSm100,
        11: gemm_mod.GemmDefaultSm100,
        12: gemm_mod.GemmDefaultSm120,
    }
    if cap not in cls_map:
        pytest.skip("SM90+ class")
    torch.manual_seed(0)
    A, B = _iface_inputs()
    D = torch.empty(A.shape[0], B.shape[-1], device="cuda", dtype=torch.bfloat16)
    epi = epilogue_from_class(cls_map[cap])
    from dataclasses import replace

    if cap in (10, 11):
        with pytest.raises(ValueError, match="Invalid GemmConfig"):
            epi.plan(A, B, D, epi_args={}, config=replace(_IFACE_CFG, persistent=False))
    with pytest.raises(ValueError, match="no C port"):
        epi.plan(A, B, D, C=torch.ones_like(D), epi_args={}, config=_IFACE_CFG)
    with pytest.raises(ValueError, match="alpha"):
        epi.plan(A, B, D, epi_args={"alpha": 2.0}, config=_IFACE_CFG)
    plan = epi.plan(A, B, D, epi_args={}, config=_IFACE_CFG)
    assert plan.gemm_plan.epi_static is not None
    plan.run(A, B, out={"D": D})
    torch.testing.assert_close(D.float(), A.float() @ B.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("swap", [False, True])
def test_linear_single_contract(swap):
    """Plain and decorated calls share the program, ports and launch metadata."""
    from quack.gemm import gemm as public_gemm

    torch.manual_seed(7)
    a = torch.randn(192, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(384, 256, device=a.device, dtype=a.dtype).T / 16
    c = a.new_empty(192, 384).normal_()
    bias = torch.randn(384, device=a.device)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        swap_ab=swap,
        pingpong=False,
        is_dynamic_persistent=False,
        device_capacity=get_device_capacity(a.device)[0],
    )
    d = torch.empty_like(c)
    kw = dict(c=c, bias=bias, alpha=1.25, beta=0.5)
    plan = linear.plan(a, b, out={"D": d}, config=cfg, **kw)
    import inspect
    import pickle

    assert pickle.loads(pickle.dumps(public_gemm)) is public_gemm
    assert inspect.signature(public_gemm) == inspect.signature(gemm)
    with pytest.raises(TypeError):
        public_gemm(a, b, d)
    with pytest.raises(TypeError):
        linear(a, b, c)
    with pytest.raises(ValueError, match="beta requires c"):
        gemm(a, b, beta=c.new_tensor(1, dtype=torch.float32))
    linear._call_cache.clear()
    for alpha in (1.25, 0.75):
        c.normal_()
        kw["alpha"] = alpha
        ref = alpha * (a.float() @ b.float()) + 0.5 * c.float() + bias
        pt = (alpha * (a @ b).float() + 0.5 * c.float() + bias).bfloat16()
        for call in (
            lambda: public_gemm(a, b, config=cfg, out=d, **kw),
            lambda: linear(a, b, config=cfg, out={"D": d}, **kw),
            lambda: plan.run(a, b, out={"D": d}, **kw),
        ):
            d.fill_(float("nan"))
            call()
            _assert_close_vs_fp32(d, ref, pt)
        (entry,) = linear._call_cache.values()
        assert entry[0].gemm_plan is plan.gemm_plan


def test_legacy_gemm_import_warns():
    from quack.gemm import gemm as old_import
    from quack.gemm_runtime.host import GemmEpiPlan

    torch.manual_seed(7)
    a = torch.randn(192, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(384, 256, device=a.device, dtype=a.dtype) / 16
    c = a.new_empty(192, 384).normal_()
    d = torch.empty_like(c)
    ref = a.float() @ b.float().T + c.float()
    for call in (
        lambda: old_import(a, b, d, c, None, 128, 128, 1, 1),
        lambda: old_import(
            A=a,
            B=b.T,
            b_kn=True,
            D=d,
            C=c,
            tile_count_semaphore=torch.zeros(1, device=a.device, dtype=torch.int32),
            concat_layout=("mRowVecBroadcast", "mColVecBroadcast"),
            tile_M=128,
            tile_N=128,
            cluster_M=1,
            cluster_N=1,
        ),
    ):
        d.fill_(float("nan"))
        with pytest.warns(FutureWarning, match="explicit-tile"):
            plan = call()
        assert isinstance(plan, GemmEpiPlan)
        _assert_close_vs_fp32(d, ref, a @ b.T + c)


def test_plan_never_launches_inside_compile():
    a, b = _iface_inputs()
    d = a.new_ones(a.shape[0], b.shape[1])

    @torch.compile(backend="eager", fullgraph=True)
    def prepare(a, b, d):
        linear.plan(a, b, out={"D": d}, config=_IFACE_CFG)
        return d

    with pytest.raises((torch._dynamo.exc.Unsupported, NotImplementedError)):
        prepare(a, b, d)
    torch.testing.assert_close(d, torch.ones_like(d))
    plan = linear.plan(a, b, out={"D": d}, config=_IFACE_CFG)
    plan.run(a, b, out={"D": d})
    _assert_close_vs_fp32(d, a.float() @ b.float(), a @ b)


def test_linear_ready_allgather_replay():
    """Exercise the scheduler contract without requiring a second GPU or a live collective."""
    from quack.gemm import AllGatherArguments

    torch.manual_seed(7)
    a = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(256, 384, device=a.device, dtype=a.dtype) / 16
    d = a.new_empty(512, 384)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=False,
        device_capacity=get_device_capacity(a.device)[0],
    )
    for i in range(2):
        flags = torch.full((4,), i + 1, device=a.device, dtype=torch.int32)
        gate = AllGatherArguments(flags, flags.new_tensor([i + 1]), 2, i, num_chunks=2)
        if i == 0:
            plan = linear.plan(a, b, out={"D": d}, config=cfg, ag_args=gate)
        a.normal_()
        ref, pt = a.float() @ b.float(), a @ b
        gemm(a, b, out=d, config=cfg, ag_args=gate)
        _assert_close_vs_fp32(d, ref, pt)
        d.fill_(float("nan"))
        plan.run(a, b, out={"D": d}, ag_args=gate)
        _assert_close_vs_fp32(d, ref, pt)
    with pytest.raises(ValueError, match="explicit config"):
        gemm(a, b, ag_args=gate)
    with pytest.raises(ValueError, match="ag_args presence"):
        plan.run(a, b, out={"D": d})
    # Only the required prefix is polled, but every chunk must have a flag.
    with pytest.raises(ValueError, match="flags"):
        plan.run(a, b, out={"D": d}, ag_args=gate._replace(flags=flags[:2]))
    with pytest.raises(ValueError, match="epoch"):
        plan.run(a, b, out={"D": d}, ag_args=gate._replace(epoch=gate.epoch[:0]))


@pytest.mark.parametrize("axis", ["m", "k"])
def test_gather_output_geometry(axis):
    # The gather length replaces M only for ragged M. For ragged K, the
    # number of intervals becomes the output batch count, even for rank-2 A.
    torch.manual_seed(7)
    pool = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) / 8
    idx = torch.randperm(256, device=pool.device, dtype=torch.int32)[:192]
    cu = idx.new_tensor([0, 64, 192])
    a = pool if axis == "m" else pool.T
    b = pool.new_empty((2, 128, 256) if axis == "m" else (192, 256)).normal_()
    parts = pool[idx].float().split([64, 128])
    if axis == "m":
        ref = torch.cat([x @ y for x, y in zip(parts, b.float())])
        wrong = pool.new_empty(256, 256)
    else:
        ref = torch.stack([x.T @ y for x, y in zip(parts, b.float().split([64, 128]))])
        wrong = pool.new_empty(1, 128, 256)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=False,
        device_capacity=get_device_capacity(a.device)[0],
    )
    kw = {f"cu_seqlens_{axis}": cu, "A_idx": idx}
    mod = linear

    def run(a, b):
        return gemm(a, b, config=cfg, **kw), mod(a, b, config=cfg, **kw)["D"]

    for fn in (run, torch.compile(run, fullgraph=True)):
        for result in fn(a, b):
            _assert_close_vs_fp32(result, ref, ref.bfloat16())
    d = pool.new_empty(ref.shape)
    plan = mod.plan(a, b, out={"D": d}, config=cfg, **kw)
    plan.run(a, b, out={"D": d}, **kw)
    _assert_close_vs_fp32(d, ref, ref.bfloat16())
    with pytest.raises(ValueError, match="D must have shape"):
        mod.plan(a, b, out={"D": wrong}, config=cfg, **kw)
    with pytest.raises(ValueError, match="D must have shape"):
        mod(a, b, out={"D": wrong}, config=cfg, **kw)
    with pytest.raises(ValueError, match="D must have shape"):
        gemm(a, b, out=wrong, config=cfg, **kw)
    with pytest.raises(ValueError, match="out must have shape"):
        gemm(a, b, out=d[:0], config=cfg, **kw)
    if axis == "m":
        # Same D and offset metadata as the cached plan, different gather length.
        with pytest.raises(ValueError, match="D must have shape"):
            mod.plan(a, b, out={"D": d}, config=cfg, cu_seqlens_m=cu, A_idx=idx[:128])


@pytest.mark.parametrize("mode", ["SERIAL", "PARALLEL"])
def test_prepared_split_k_buffers(mode):
    from quack.gemm_config import SplitKMode

    torch.manual_seed(8)
    a = torch.randn(128, 1024, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(1024, 384, device=a.device, dtype=a.dtype) / 32
    d = a.new_empty(128, 384)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        pingpong=False,
        is_dynamic_persistent=False,
        swap_ab=True,
        split_k=4,
    )
    plan = linear.plan(a, b, out={"D": d}, config=cfg, split_k_mode=SplitKMode[mode])
    sem, ws = plan.alloc_split_k_buffers(d)
    for _ in range(2):
        a.normal_()
        if mode == "PARALLEL":
            ws.zero_()
        plan.run(a, b, out={"D": d}, split_k_buffers=(sem, ws))
        _assert_close_vs_fp32(d, a.float() @ b.float(), a @ b)
    with pytest.raises(ValueError, match="semaphore shape"):
        plan.run(a, b, out={"D": d}, split_k_buffers=(sem[:1], ws))
    with pytest.raises(ValueError, match="overlapping tiles"):
        plan.run(a, b, out={"D": d}, split_k_buffers=(sem, ws[:, :1].expand_as(ws)))
    if mode == "SERIAL":
        # Any width above one tile selects the sliced protocol. Four splits
        # require three full slices, not just a width larger than one tile.
        partial = ws[: 2 * cfg.tile_m * cfg.tile_n]
        with pytest.raises(ValueError, match="workspace shape"):
            plan.run(a, b, out={"D": d}, split_k_buffers=(sem, partial))


def test_nonpersistent_ragged_gemm():
    if get_device_capacity(torch.device("cuda"))[0] not in (9, 12):
        pytest.skip("nonpersistent grid requires SM90/SM120")
    torch.manual_seed(7)
    a = torch.randn(192, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(2, 256, 384, device=a.device, dtype=a.dtype) / 16
    cu = torch.tensor([0, 64, 192], device=a.device, dtype=torch.int32)
    cfg = GemmConfig(tile_n=128, cluster_m=1, pingpong=False, persistent=False)
    d = gemm(a, b, cu_seqlens_m=cu, config=cfg)
    ref = torch.cat([x.float() @ y.float() for x, y in zip(a.split([64, 128]), b)])
    _assert_close_vs_fp32(d, ref, ref.bfloat16())
    with pytest.raises(ValueError, match="Invalid GemmConfig"):
        gemm(a, b, cu_seqlens_m=cu, config=GemmConfig(cluster_m=1, persistent=False))


def test_epi_plan_dynamic_scheduler_replay():
    # SM90 needs a live counter even on a plan-cache hit. Blackwell uses CLC.
    torch.manual_seed(7)
    a = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    b = a.new_empty(2, 128, 128).normal_()
    idx = torch.arange(192, device=a.device, dtype=torch.int32)
    cu = idx.new_tensor([0, 64, 192])
    d = a.new_empty(192, 128)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=True,
        device_capacity=get_device_capacity(a.device)[0],
    )
    mod = linear
    kw = dict(out={"D": d}, cu_seqlens_m=cu, A_idx=idx)
    plan = mod.plan(a, b, config=cfg, **kw)
    for sem in (None, None, idx.new_zeros(1)):
        a.normal_()
        plan.run(a, b, tile_count_semaphore=sem, **kw)
        ref = torch.cat([a[:64].float() @ b[0].float(), a[64:192].float() @ b[1].float()])
        _assert_close_vs_fp32(d, ref, ref.bfloat16())
    if plan.gemm_plan.scheduler_uses_semaphore:
        with pytest.raises(ValueError, match="requires tile_count_semaphore"):
            mod._gemm(
                a,
                b,
                d,
                config=GemmConfig(
                    tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=True
                ),
                cu_seqlens_m=cu,
                A_idx=idx,
                epi_args={},
            )


def test_epi_varlen_m_and_2d_b_rejected():
    torch.manual_seed(0)
    total_m, n, k = 768, 512, 256
    cu = torch.tensor([0, 128, 448, 768], device="cuda", dtype=torch.int32)
    A = torch.randn(total_m, k, device="cuda", dtype=torch.bfloat16) / 8
    B_2d = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) / 8
    with pytest.raises(ValueError, match="per-sequence"):
        _bias_double(A, B_2d, config=_IFACE_CFG, cu_seqlens_m=cu)

    B_3d = B_2d.unsqueeze(0).expand(3, -1, -1)
    bias = torch.randn(1, n, device="cuda", dtype=torch.float32).expand(3, -1)
    res = _bias_double(A, B_3d, config=_IFACE_CFG, bias=bias, cu_seqlens_m=cu)
    ref = (A.float() @ B_3d[0].float()) + bias[0]
    torch.testing.assert_close(res["D"].float(), ref, atol=2e-2, rtol=2e-2)


@gemm_epilogue()
def _scale_epi(acc, scale):
    return {"D": acc * scale}


def test_epi_swap_at_trace():
    torch.manual_seed(0)
    A, B = _iface_inputs()
    bias = torch.randn(1, B.shape[-1], device="cuda", dtype=torch.float32)
    res = _bias_double(A, B, config=_IFACE_CFG_SWAP, bias=bias)
    ref = (A.float() @ B.float()) + bias
    torch.testing.assert_close(res["D"].float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["doubled"].float(), 2 * ref, atol=4e-2, rtol=2e-2)

    out = {"D": torch.empty_like(res["D"]), "doubled": torch.empty_like(res["doubled"])}
    plan = _bias_double.plan(A, B, out=out, config=_IFACE_CFG_SWAP, bias=bias)
    plan.run(A, B, out=out, bias=bias)
    assert torch.equal(out["D"], res["D"])

    # Caller colvec becomes kernel rowvec under swap_ab
    scale = torch.randn(1, A.shape[0], device="cuda", dtype=torch.float32).abs() + 0.5
    res_sc = _scale_epi(A, B, config=_IFACE_CFG_SWAP, scale=scale)
    torch.testing.assert_close(
        res_sc["D"].float(), (A.float() @ B.float()) * scale[0, :, None], atol=2e-2, rtol=2e-2
    )

    with pytest.raises(ValueError, match="element-mode"):
        _sq_reduce(A, B, config=_IFACE_CFG_SWAP)


# ── Functional custom-op facades & FakeTensorMode ────────────────────────────


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2])
def test_sm90_fp8_tiles_fit_in_registers(dtype):
    """SM90 keeps two accumulators for fp8, so tiles sized for one spill on every K tile."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from quack.gemm_config import sm90_fp8_fits, symmetric_configs
    from quack.gemm_runtime import autotune
    from quack.gemm_symmetric import symmetric

    fp8 = dtype != torch.bfloat16
    with FakeTensorMode():
        A = torch.empty(2048, 4096, device="cuda", dtype=dtype)
        B = torch.empty(4096, 4096, device="cuda", dtype=dtype).mT
        cfg = autotune.select_valid_config(None, A.device, 2048, 4096, A=A, B=B, device_capacity=9)
        sym = autotune.select_valid_config(
            symmetric, A.device, 2048, 2048, A=A, B=A.mT, device_capacity=9
        )
    assert (cfg.tile_m, cfg.tile_n, cfg.pingpong) == (128, 192, not fp8)
    assert not fp8 or sm90_fp8_fits(cfg)
    assert sm90_fp8_fits(sym) if fp8 else sym == symmetric_configs(9)[0]

    if get_device_capacity(torch.device("cuda"))[0] != 9:
        return
    # The sweep keeps the bf16 tiles for bf16, and only tries tiles that fit for fp8
    named = dict(A=A, B=B, D=None)
    configs = autotune._get_tuner(linear, (), torch.device("cuda"), sm90_fp8=fp8).configs
    kept = [c.kwargs["config"] for c in autotune._prune_for_mod(linear, None, configs, named)]
    assert kept and all(sm90_fp8_fits(c) == fp8 for c in kept)
    assert ((128, 160, False) in {(c.tile_m, c.tile_n, c.pingpong) for c in kept}) == fp8
    # If a shape or epilogue rules out every tile that fits, the others stay available
    wide = [c for c in configs if c.kwargs["config"].tile_n == 208]
    assert wide and len(autotune._prune_for_mod(linear, None, wide, named)) == len(wide)


def test_sm90_fp8_fits_uses_the_warp_groups_of_the_kernel():
    import cutlass

    from quack.gemm_config import sm90_fp8_fits
    from quack.gemm_kernel.sm90 import GemmSm90

    fits = {}
    for tile_m, tile_n, pp in itertools.product(
        (64, 128, 192, 256, 320), range(16, 257, 16), (False, True)
    ):
        try:
            gemm = GemmSm90(
                cutlass.Float32, cutlass.Float8E4M3FN, (tile_m, tile_n), (1, 1, 1), pingpong=pp
            )
        except ValueError:
            continue  # not a legal tile
        fits[tile_m, tile_n, pp] = sm90_fp8_fits(
            GemmConfig(tile_m=tile_m, tile_n=tile_n, pingpong=pp)
        )
        three = not pp and gemm.mma_warp_groups == 3
        assert fits[tile_m, tile_n, pp] == (2 * gemm.acc_regs <= (120 if three else 192))
    assert (
        fits[128, 160, False]
        and fits[128, 192, False]
        and fits[256, 96, False]
        and fits[128, 96, True]
    )
    # 192x160 and 320x128 have two warp groups; 192x128 has three, with fewer registers each
    assert not (fits[192, 160, False] or fits[320, 128, False] or fits[192, 128, False])


@gemm_epilogue(
    reduces={
        "rowsum": ColVecReduce("rowsum"),
        "colsum": RowVecReduce("colsum"),
        "sqsum": ScalarReduce("sqsum", transform="sq"),
    }
)
def _all_reduces(acc):
    return {"D": acc, "rowsum": acc, "colsum": acc, "sqsum": acc}


@pytest.mark.parametrize("use_compile", [False, True])
def test_sm90_fp8_tuned_reduce_sinks(monkeypatch, tmp_path, use_compile):
    """The fp8 sweep has narrower tiles than the bf16 one, so it needs more partials per row."""
    from quack.gemm_runtime import autotune

    if get_device_capacity(torch.device("cuda"))[0] != 9:
        pytest.skip("SM90 fp8 tiles")

    def cfg(tile_n):
        return GemmConfig(
            tile_m=128,
            tile_n=tile_n,
            is_dynamic_persistent=False,
            device_capacity=9,
        )

    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        autotune, "get_all_configs", lambda epilogue=None: [cfg(tile_n) for tile_n in (128, 160)]
    )
    monkeypatch.setattr(
        autotune, "_get_sm90_configs", lambda hint, fp8: [cfg(tile_n) for tile_n in (64, 96)]
    )
    monkeypatch.setattr(autotune, "_MOD_TUNERS", {})
    for cache in ("_sink_shape_cache", "_call_cache"):
        monkeypatch.setattr(_all_reduces, cache, {})
    torch._dynamo.reset()
    _COMPILE_TUNE_CACHE.clear()

    torch.manual_seed(0)
    m, n, k = 384, 1536, 512
    A = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 2
    B = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 2

    def fn(A, B):
        return _all_reduces(A, B.mT, out_dtype=torch.bfloat16, tuned=True)

    run = torch.compile(fn, fullgraph=True) if use_compile else fn
    # bf16 first: its sink shapes must not be reused for fp8
    for dtype, tiles in ((torch.bfloat16, (128, 160)), (torch.float8_e4m3fn, (64, 96))):
        a, b = A.to(dtype), B.to(dtype)
        res = run(a, b)
        *_, tuner = autotune._MOD_TUNERS.values()
        (choice,) = tuner.cache.values()
        assert choice.kwargs["config"].tile_n in tiles
        ref = a.float() @ b.float().mT
        want = {
            "D": (ref, 5e-3),
            "rowsum": (ref.sum(-1), 1e-3),
            "colsum": (ref.sum(-2), 1e-3),
            "sqsum": (ref.square().sum(), 1e-3),
        }
        for name, (x, tol) in want.items():
            assert res[name].shape == x.shape
            assert (res[name].float() - x).norm() < tol * x.norm(), name


def test_functional_custom_ops_and_fakes(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from quack.epilogue.library import sq_reduce_mod
    from quack.gemm_runtime.torch_op import _cfg_to_tuple

    if not torch.cuda.is_available() or get_device_capacity(torch.device("cuda"))[0] < 9:
        pytest.skip("needs SM90+")
    cap = get_device_capacity(torch.device("cuda"))[0]

    torch.manual_seed(0)
    m, k, n = 512, 512, 512
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") / math.sqrt(k)
    B = torch.randn(k, n, dtype=torch.bfloat16, device="cuda") / math.sqrt(k)
    C_bf16 = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    C_fp32 = torch.randn(m, n, dtype=torch.float32, device="cuda")
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")

    torch.testing.assert_close(
        torch.ops.quack.gemm(A, B, tuned=False), gemm(A, B, tuned=False), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        torch.ops.quack.gemm_add(A, B, C_bf16, bias=bias, tuned=False),
        gemm_add(A, B, C_bf16, bias=bias, tuned=False),
        atol=1e-5,
        rtol=1e-5,
    )
    out_fp32 = torch.ops.quack.gemm_add(A, B, C_fp32, out_dtype=torch.float32, tuned=False)
    assert out_fp32.dtype == torch.float32
    torch.testing.assert_close(
        out_fp32, gemm_add(A, B, C_fp32, out_dtype=torch.float32, tuned=False), atol=1e-5, rtol=1e-5
    )

    from quack.gemm_interface import gemm_add_inplace

    C_inp = C_bf16.clone()
    compiled_inp = torch.compile(
        lambda a, b, out_c: gemm_add_inplace(a, b, out_c, alpha=0.5, beta=0.75, tuned=False),
        fullgraph=True,
    )
    compiled_inp(A, B, C_inp)
    ref_inp_fp32 = 0.5 * (A.float() @ B.float()) + 0.75 * C_bf16.float()
    ref_inp_bf16 = (0.5 * (A @ B).float() + 0.75 * C_bf16.float()).to(torch.bfloat16)
    _assert_close_vs_fp32(C_inp, ref_inp_fp32, ref_inp_bf16, eps=1e-3)

    with FakeTensorMode():
        fA = torch.empty(64, 32, dtype=torch.bfloat16, device="cuda")
        fB = torch.empty(32, 128, dtype=torch.bfloat16, device="cuda")
        fC = torch.empty(64, 128, dtype=torch.float32, device="cuda")
        f_add = torch.ops.quack.gemm_add(fA, fB, fC, out_dtype=torch.float32)
        assert f_add.shape == (64, 128) and f_add.dtype == torch.float32
        f_g = torch.ops.quack.gemm(fA, fB)
        assert f_g.shape == (64, 128) and f_g.dtype == torch.bfloat16

        # quack::gemm_epi_f fake with a reduce sink must NOT query real CUDA hardware
        rmod = sq_reduce_mod()
        cfg_t = _cfg_to_tuple(
            GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, device_capacity=cap)
        )
        meta_s = repr(
            dict(
                ins_names=("A", "B"),
                out_names=(),
                sink_names=tuple(rmod.sinks),
                mut_op_names=(),
                in_views=(),
                out_views=(),
                c_aliases_d=False,
                store_d=True,
                tuned=False,
                dynamic_scheduler=False,
                concat_layout=None,
                config=cfg_t,
                cap=cap,
                rounding_mode=0,
                bs_format_a=None,
                bs_format_b=None,
                const_ops={},
                float_names=(),
                int_names=(),
                out_dtype=None,
                locator=rmod._module_locator(),
                transform=None,
                add_to_output=False,
            )
        )
        import quack.gemm_runtime.torch_op as torch_op_mod

        def _forbid_gpu_query(*_a, **_kw):
            raise RuntimeError("GPU query forbidden in fake")

        monkeypatch.setattr(torch.cuda, "get_device_capability", _forbid_gpu_query)
        monkeypatch.setattr(torch_op_mod, "get_device_capacity", _forbid_gpu_query)
        f_outs = torch.ops.quack.gemm_epi_f(rmod.semantic_digest, [fA, fB], [], [], meta_s)
        assert f_outs[0].shape == (64, 128) and f_outs[1].shape == (64, 1)


def test_output_extent_before_empty_return():
    from quack.gemm_interface import gemm_ref
    from quack.rounding import RoundingMode

    a, b = _iface_inputs(128, 256, 64)
    c = a.new_ones(128, 256)
    empty = c[:0]
    with pytest.raises(ValueError, match="K mismatch"):
        gemm(a[:, :0], b, c=c)
    with pytest.raises(ValueError, match="K mismatch"):
        gemm(a, b[:0], c=c)
    no_batches = torch.zeros(1, device=a.device, dtype=torch.int32)
    assert gemm(a, b, cu_seqlens_k=no_batches).shape == (0, 128, 256)
    with pytest.raises(ValueError, match="postact_out"):
        gemm_act(a, b, postact_out=empty)
    with pytest.raises(ValueError, match="preact_out"):
        gemm_norm_act(a, b, preact_out=empty)
    with pytest.raises(ValueError, match="dx_out"):
        gemm_dact(a, b, c, dx_out=empty)
    with pytest.raises(ValueError, match="out must have shape"):
        gemm_rms(a, b, out=empty)
    with pytest.raises(ValueError, match="split_k"):
        gemm_act(a[:, :0], b[:0], store_preact=False, split_k=2)
    with pytest.raises(ValueError, match="split_k"):
        gemm_rms(a[:, :0], b[:0], split_k=0)
    y = gemm(a[:, :0], b[:0], c=c, rounding_mode=RoundingMode.RS, tuned=False)
    torch.testing.assert_close(y, c, atol=0, rtol=0)  # representable, so nothing to round
    pre, post = gemm_act(a[:, :0], b[:0], C=c, activation="relu", tuned=False)
    torch.testing.assert_close(pre, c)
    torch.testing.assert_close(post, c.relu())

    # Adding zero must not round the product to bf16 before a requested fp32 store.
    x = a.new_ones(1, 1, 2)
    w = a.new_tensor([[[1.0], [2**-8]]])
    y = gemm_ref(x, w, c=x.new_zeros(1, 1, 1), out_dtype=torch.float32)
    torch.testing.assert_close(y, x.float() @ w.float(), atol=0, rtol=0)


@pytest.mark.long_running
def test_gemm_interface_edge_regressions():
    from quack.epilogue.library import gated_quant_mod
    from quack.gemm_config import SplitKMode
    from quack.gemm_interface import gemm_add_inplace, gemm_add_ref, gemm_ref

    torch.manual_seed(107)
    dev = torch.device("cuda")
    cap = get_device_capacity(dev)[0]

    # 1. Shared rank-1 fp32 concat bias across multiple varlen-M sequences
    cu = torch.tensor([0, 128, 256], device=dev, dtype=torch.int32)
    N_v, K_v = 256, 128
    A_v = torch.randn(256, K_v, device=dev, dtype=torch.bfloat16) / math.sqrt(K_v)
    B_v = torch.randn(2, K_v, N_v, device=dev, dtype=torch.bfloat16) / math.sqrt(K_v)
    bias_backing = torch.full((2, N_v), 1e6, device=dev, dtype=torch.float32)
    bias_backing[0] = torch.randn(N_v, device=dev, dtype=torch.float32) * 0.25
    bias_shared = bias_backing[0]
    out_v = gemm(A_v, B_v, bias=bias_shared, cu_seqlens_m=cu, concat_layout=("bias",), tuned=False)
    ref_v_fp32 = gemm_ref(
        A_v.float(),
        B_v.float(),
        bias=bias_shared,
        cu_seqlens_m=cu,
        out_dtype=torch.float32,
        concat_layout=("bias",),
    )
    ref_v_bf16 = gemm_ref(
        A_v,
        B_v,
        bias=bias_shared.to(torch.bfloat16),
        cu_seqlens_m=cu,
        out_dtype=torch.bfloat16,
        concat_layout=("bias",),
    )
    _assert_close_vs_fp32(out_v, ref_v_fp32, ref_v_bf16, eps=1e-3)

    # 1b. Direct EpiMod call with 16-bit concat bias (handled in-kernel by VecLoad)
    from quack.epilogue.library import linear_act_mod

    bias_bf16 = bias_shared.to(torch.bfloat16)
    res_mod_bias = linear_act_mod("swiglu", gated=True)(
        A_v[:128],
        B_v[0],
        mRowVecBroadcast=bias_bf16,
        concat_layout=("mRowVecBroadcast",),
        tuned=False,
    )
    ref_mb_fp32 = gemm_ref(
        A_v[:128].float(),
        B_v[0].float(),
        bias=bias_bf16.float(),
        out_dtype=torch.float32,
        concat_layout=("bias",),
    )
    ref_mb_bf16 = gemm_ref(
        A_v[:128],
        B_v[0],
        bias=bias_bf16,
        out_dtype=torch.bfloat16,
        concat_layout=("bias",),
    )
    _assert_close_vs_fp32(res_mod_bias["D"], ref_mb_fp32, ref_mb_bf16, eps=1e-3)

    # 2. Aliased C is out when only "out" is in concat_layout (single-pass & SEPARATE split-K)
    A_al = torch.zeros(1, 128, 256, device=dev, dtype=torch.bfloat16)
    B_al = torch.zeros(1, 256, 256, device=dev, dtype=torch.bfloat16)
    C_init = (
        torch.arange(128, device=dev, dtype=torch.bfloat16)
        .view(1, 128, 1)
        .expand(1, 128, 256)
        .contiguous()
    )
    ref_al = gemm_add_ref(
        A_al.float(), B_al.float(), C_init.float(), out_dtype=torch.bfloat16, concat_layout=("out",)
    )
    for sk, sk_mode in ((1, SplitKMode.SERIAL), (2, SplitKMode.SEPARATE)):
        buf_add = C_init.clone()
        gemm_add(
            A_al,
            B_al,
            buf_add,
            out=buf_add,
            concat_layout=("out",),
            split_k=sk,
            split_k_mode=sk_mode,
            tuned=False,
        )
        torch.testing.assert_close(buf_add, ref_al, atol=0, rtol=0)
        buf_inp = C_init.clone()
        gemm_add_inplace(
            A_al,
            B_al,
            buf_inp,
            concat_layout=("out",),
            split_k=sk,
            split_k_mode=sk_mode,
            tuned=False,
        )
        torch.testing.assert_close(buf_inp, ref_al, atol=0, rtol=0)

    # 3. _nocheck_max_epi with varlen_m + gather_A (cluster_n=1 constraint) + N=1408
    A_pool = torch.randn(320, K_v, device=dev, dtype=torch.bfloat16) / math.sqrt(K_v)
    A_idx = torch.randperm(320, device=dev, dtype=torch.int32)[:256]
    B_g = torch.randn(2, K_v, 1408, device=dev, dtype=torch.bfloat16) / math.sqrt(K_v)

    @torch.compile(fullgraph=True)
    def run_gather_rmax(a_p, b_g, cu_m, idx):
        r = _nocheck_max_epi(a_p, b_g, cu_seqlens_m=cu_m, A_idx=idx, tuned=True)
        return r["D"], r["rmax"]

    d_g, rmax_g = run_gather_rmax(A_pool, B_g, cu, A_idx)
    ref_g = torch.cat(
        [
            A_pool[A_idx[:128]].float() @ B_g[0].float(),
            A_pool[A_idx[128:]].float() @ B_g[1].float(),
        ],
        dim=0,
    )
    torch.testing.assert_close(d_g.float(), ref_g, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(rmax_g, ref_g.amax(dim=-1), atol=2e-2, rtol=2e-2)

    # 4. Blockscaled no-OOB sink on SM100 (M=512, N=384 -> tile_n=128 legal fallback)
    if cap in (10, 11):
        from quack.blockscaled.operand import BlockScaledFormat, BlockScaledOperand
        from quack.blockscaled.utils import blockscaled_quantize

        a_bs_hp = torch.randn(512, 256, device=dev, dtype=torch.bfloat16) / 16
        w_bs_hp = torch.randn(384, 256, device=dev, dtype=torch.bfloat16) / 16
        qa_bs, sfa_bs = blockscaled_quantize(a_bs_hp, "mxfp8_e4m3")
        qw_bs, sfw_bs = blockscaled_quantize(w_bs_hp, "mxfp8_e4m3")
        fmt_bs = BlockScaledFormat.from_name("mxfp8_e4m3")
        op_a = BlockScaledOperand.from_parts(qa_bs, sfa_bs, fmt_bs)
        op_b = BlockScaledOperand.from_parts(qw_bs, sfw_bs, fmt_bs).mT

        @torch.compile(fullgraph=True)
        def run_bs_nocheck(qa_i, sfa_i, qw_i, sfw_i):
            a_o = BlockScaledOperand.from_parts(qa_i, sfa_i, fmt_bs)
            b_o = BlockScaledOperand.from_parts(qw_i, sfw_i, fmt_bs).mT
            r = _nocheck_max_epi(a_o, b_o, tuned=True)
            return r["D"], r["rmax"]

        d_bs, rmax_bs = run_bs_nocheck(qa_bs, sfa_bs, qw_bs, sfw_bs)
        ref_bs = gemm_blockscaled_ref(op_a, op_b, out_dtype=torch.float32)
        torch.testing.assert_close(d_bs.float(), ref_bs, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(rmax_bs, ref_bs.amax(dim=-1), atol=5e-2, rtol=5e-2)

    # 5. Caller-supplied sink partial capacity (buf=(M, 2) -> wider tile_n than default)
    n_cs = 384 if cap == 12 else 512
    A_cs = torch.randn(128, 256, device=dev, dtype=torch.bfloat16) / 16
    B_cs = torch.randn(256, n_cs, device=dev, dtype=torch.bfloat16) / 16
    caller_part = torch.empty(128, 2, device=dev, dtype=torch.float32)

    @torch.compile(fullgraph=True)
    def run_caller_sink(a_in, b_in, part_buf):
        return _sq_reduce(a_in, b_in, sq=part_buf, tuned=True)["D"]

    d_cs = run_caller_sink(A_cs, B_cs, caller_part)
    ref_cs = A_cs.float() @ B_cs.float()
    torch.testing.assert_close(d_cs.float(), ref_cs, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        caller_part.sum(dim=-1), ref_cs.square().sum(dim=-1), atol=5e-2, rtol=2e-2
    )

    # The chosen tile uses only a prefix of worst-case caller storage.
    scratch = torch.zeros(128, 32, device=dev)
    got = _sq_reduce(A_cs, B_cs, sq=scratch, tuned=True, m_bins=(128,))["D"]
    torch.testing.assert_close(got.float(), ref_cs, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(scratch.sum(-1), ref_cs.square().sum(-1), atol=5e-2, rtol=2e-2)

    # 6. Shape-derived SymBool operand under dynamic=True across truth-value flip
    @torch.compile(fullgraph=True, dynamic=True)
    def run_symbool_scale(a_in, b_in):
        return _scale_epi(a_in, b_in, scale=(a_in.shape[0] > 64), tuned=False)["D"]

    out_sb_false = run_symbool_scale(A_cs[:48], B_cs)
    out_sb_true = run_symbool_scale(A_cs[:96], B_cs)
    torch.testing.assert_close(
        out_sb_false.float(), torch.zeros_like(out_sb_false, dtype=torch.float32)
    )
    torch.testing.assert_close(
        out_sb_true.float(), A_cs[:96].float() @ B_cs.float(), atol=2e-2, rtol=2e-2
    )

    # 8 & 9. PackedWeight strided activation/output slices + n_out=None empty-M fast path
    if cap in (9, 12):
        from quack.operand_transform.formats import decode_format

        fmt_i4 = decode_format("int4")
        w_i4 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) / 16
        q_i4, sf_i4 = fmt_i4.quantize_reference(w_i4)
        w_i4_deq = fmt_i4.dequant_reference(q_i4, sf_i4)
        blob_i4, sf_prep = fmt_i4.prepare(q_i4, sf_i4)
        pw_none = PackedWeight(blob_i4, sf_prep, format="int4")  # n_out=None
        empty_out = gemm(torch.empty(0, 256, device=dev, dtype=torch.bfloat16), pw_none)
        assert empty_out.shape == (0, 256)

        act_padded = torch.randn(64, 256 + 16, device=dev, dtype=torch.bfloat16) / 16
        act_slice = act_padded[:, :256]
        out_padded = torch.full((64, 256 + 16), -99.0, device=dev, dtype=torch.bfloat16)
        out_slice = out_padded[:, :256]
        gemm(act_slice, pw_none, out=out_slice)
        _assert_close_vs_fp32(
            out_slice,
            act_slice.float() @ w_i4_deq.T,
            act_slice @ w_i4_deq.to(torch.bfloat16).T,
            eps=2e-3,
        )
        assert (out_padded[:, 256:] == -99.0).all()

    # 12. gemm_ref & gemm_add_ref with 2-D A/B and rank-2 (1, N) bias
    bias_1xN = torch.randn(1, n_cs, device=dev, dtype=torch.bfloat16) * 0.2
    C_2d = torch.randn(128, n_cs, device=dev, dtype=torch.bfloat16) * 0.3
    torch.testing.assert_close(
        gemm_ref(A_cs.float(), B_cs.float(), bias=bias_1xN.float()),
        A_cs.float() @ B_cs.float() + bias_1xN.float(),
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        gemm_add_ref(A_cs, B_cs, C_2d, bias=bias_1xN),
        torch.addmm(C_2d, A_cs, B_cs) + bias_1xN,
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        gemm_add_ref(A_cs.float(), B_cs.float(), C_2d.float(), bias=bias_1xN.float()),
        A_cs.float() @ B_cs.float() + C_2d.float() + bias_1xN.float(),
        atol=1e-4,
        rtol=1e-4,
    )

    # Missing coverage #1: AOT functionalization of e8m0 write through a slice view (SM100+/SM120+)

    if cap in (10, 11, 12) and get_compile_target_capacity()[0] >= 10:
        qmod = gated_quant_mod("reglu")
        A_q = torch.randn(1, 256, 128, dtype=torch.bfloat16, device=dev) / 8
        B_q = torch.randn(1, 128, 512, dtype=torch.bfloat16, device=dev) / 8
        qcfg = GemmConfig(tile_m=128, tile_n=256, cluster_m=1, cluster_n=1, device_capacity=cap)
        post_e = torch.empty(1, 256, 256, dtype=torch.float8_e4m3fn, device=dev)
        post_c = torch.empty_like(post_e)
        sf_base_e = torch.full((3, 2, 2, 32, 4, 4), 0xAB, dtype=torch.uint8, device=dev).view(
            torch.float8_e8m0fnu
        )
        sf_base_c = sf_base_e.clone()

        def run_q_epi(a_in, b_in, p_out, sf_slice):
            qmod(
                a_in,
                b_in,
                out={"postact": p_out},
                store_d=False,
                postact_sf=sf_slice,
                config=qcfg,
                tuned=False,
            )

        run_q_epi(A_q, B_q, post_e, sf_base_e[1:2])
        torch.compile(run_q_epi, fullgraph=True)(A_q, B_q, post_c, sf_base_c[1:2])
        assert torch.equal(post_c.view(torch.uint8), post_e.view(torch.uint8))
        assert torch.equal(sf_base_c.view(torch.uint8)[1:2], sf_base_e.view(torch.uint8)[1:2])
        assert (sf_base_c.view(torch.uint8)[0] == 0xAB).all()
        assert (sf_base_c.view(torch.uint8)[2] == 0xAB).all()


def test_config_valid_and_unified_gemm_mods():
    """Verify the single ``config_valid`` predicate and unified ``linear`` /
    ``symmetric`` ``torch.compile`` paths (functional ``out=None`` and
    mutating ``out=...``, ``K=0`` ``add_to_output`` with bias, and symmetric config checks)."""
    from quack.gemm_interface import (
        gemm_add_inplace,
        gemm_add_ref,
        gemm_ref,
    )
    from quack.gemm_runtime.autotune import (
        config_valid,
        sfd_config_valid,
    )
    from quack.gemm_config import symmetric_config_valid

    # 1. Pure config_valid structural checks across SM90 / SM100 / SM120
    assert not config_valid(GemmConfig(cluster_m=1, persistent=False), device_capacity=9)
    assert not config_valid(GemmConfig(cluster_m=1, persistent=False), device_capacity=12)
    nonpersistent = GemmConfig(cluster_m=1, persistent=False, pingpong=False)
    assert config_valid(nonpersistent, device_capacity=9)
    assert not config_valid(nonpersistent, device_capacity=10)
    assert not nonpersistent.dynamic()
    with pytest.raises(ValueError, match="requires a persistent config"):
        nonpersistent.dynamic(force=True)
    assert not config_valid(
        GemmConfig(tile_m=128, tile_n=208, cluster_m=1, cluster_n=1),
        device_capacity=9,
        gather_A=True,
    )
    assert config_valid(
        GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, is_dynamic_persistent=True),
        device_capacity=9,
        gather_A=True,
    )
    assert not config_valid(
        GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=2),
        device_capacity=9,
        gather_A=True,
    )
    # User-constructed GemmConfig (default device_capacity=9) validated against actual SM100/120
    assert not sfd_config_valid(
        GemmConfig(tile_m=128, tile_n=128, cluster_m=2, cluster_n=1),
        device_capacity=10,
    )
    assert sfd_config_valid(
        GemmConfig(tile_m=256, tile_n=128, cluster_m=2, cluster_n=1),
        device_capacity=10,
    )
    assert sfd_config_valid(
        GemmConfig(tile_m=128, tile_n=128, cluster_m=2, cluster_n=1),
        device_capacity=10,
        blockscaled=True,
    )
    assert not sfd_config_valid(
        GemmConfig(tile_m=192, tile_n=128, cluster_m=1, cluster_n=1),
        device_capacity=12,
    )
    assert not config_valid(
        GemmConfig(tile_m=128, tile_n=128, tile_k=None, cluster_m=2, cluster_n=1),
        device_capacity=12,
        blockscaled=True,
    )
    assert not config_valid(
        GemmConfig(tile_m=128, tile_n=128, tile_k=None, cluster_m=1, cluster_n=1, cluster_k=2),
        device_capacity=10,
        blockscaled=True,
    )
    assert not config_valid(
        GemmConfig(tile_m=128, tile_n=128, tile_k=None, cluster_m=3, cluster_n=1),
        device_capacity=10,
        blockscaled=True,
    )
    # SM110 (Jetson Thor): max_cluster_size is 8 (4x4=16 rejected, 4x2=8 accepted)
    # and config_capacity maps 11 <-> 10 symmetrically.
    assert not config_valid(
        GemmConfig(tile_m=128, tile_n=128, tile_k=None, cluster_m=4, cluster_n=4),
        device_capacity=11,
        blockscaled=True,
    )
    assert config_valid(
        GemmConfig(
            tile_m=128, tile_n=128, tile_k=None, cluster_m=4, cluster_n=2, device_capacity=10
        ),
        device_capacity=11,
        match_device_capacity=True,
        blockscaled=True,
    )
    assert config_valid(
        GemmConfig(
            tile_m=128, tile_n=128, tile_k=None, cluster_m=4, cluster_n=2, device_capacity=11
        ),
        device_capacity=10,
        match_device_capacity=True,
        blockscaled=True,
    )
    assert not symmetric_config_valid(
        GemmConfig(tile_m=128, tile_n=128, cluster_m=2, cluster_n=2),
        device_capacity=12,
    )
    assert symmetric_config_valid(
        GemmConfig(tile_m=128, tile_n=256, cluster_m=2, cluster_n=1),
        device_capacity=9,
    )
    # 2-CTA MMA with 64 rows per CTA: the diagonal blocks must not cut through a tile.
    for tile_n, cluster_n, valid in (
        (32, 1, True),
        (256, 1, True),
        (160, 1, False),
        (160, 2, True),
    ):
        config = GemmConfig(tile_m=128, tile_n=tile_n, cluster_m=2, cluster_n=cluster_n)
        assert symmetric_config_valid(config, device_capacity=10) == valid

    # 2. K=0 gemm_add(out=C, bias=bias), varlen_m bias (incl. fp32 C non-mutation), and concat_layout
    C_k0 = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    bias_k0 = torch.randn(64, device="cuda", dtype=torch.float32)
    expected_k0 = (C_k0.float() + bias_k0).to(torch.bfloat16)
    A_k0 = torch.empty(32, 0, device="cuda", dtype=torch.bfloat16)
    B_k0 = torch.empty(0, 64, device="cuda", dtype=torch.bfloat16)
    # K=0 is autotuned like any other call. The calls after this one skip that to save compiles.
    torch.testing.assert_close(
        gemm_add(A_k0, B_k0, C_k0, bias=bias_k0), expected_k0, atol=0, rtol=0
    )
    # In place, the store adds in bf16, so the bias is rounded first, as for K>0.
    expected_k0 = C_k0 + bias_k0.to(torch.bfloat16)
    out_k0 = gemm_add(A_k0, B_k0, C_k0, out=C_k0, bias=bias_k0, tuned=False)
    assert out_k0 is C_k0
    torch.testing.assert_close(out_k0, expected_k0, atol=0, rtol=0)

    cu_k0 = torch.tensor([0, 0, 10, 32], device="cuda", dtype=torch.int32)
    B_var_k0 = torch.empty(3, 0, 64, device="cuda", dtype=torch.bfloat16)
    bias_var_k0 = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
    out_var_k0 = gemm(A_k0, B_var_k0, bias=bias_var_k0, cu_seqlens_m=cu_k0, tuned=False)
    torch.testing.assert_close(
        out_var_k0,
        gemm_ref(A_k0, B_var_k0, bias=bias_var_k0, cu_seqlens_m=cu_k0),
        atol=0,
        rtol=0,
    )
    C_fp32_var = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    C_fp32_orig = C_fp32_var.clone()
    bias_fp32_var = torch.randn(3, 64, device="cuda", dtype=torch.float32)
    out_fp32_var = torch.compile(
        lambda a, b, c, bs, cu: gemm_add(
            a, b, c, bias=bs, cu_seqlens_m=cu, out_dtype=torch.float32, tuned=False
        ),
        fullgraph=True,
    )(A_k0, B_var_k0, C_fp32_var, bias_fp32_var, cu_k0)
    torch.testing.assert_close(C_fp32_var, C_fp32_orig, atol=0, rtol=0)
    torch.testing.assert_close(
        out_fp32_var,
        gemm_add_ref(
            A_k0.float(), B_var_k0.float(), C_fp32_var, bias=bias_fp32_var, cu_seqlens_m=cu_k0
        ),
        atol=0,
        rtol=0,
    )

    bias_cat = torch.arange(64, device="cuda", dtype=torch.bfloat16)
    out_cat_k0 = gemm(A_k0, B_k0, bias=bias_cat, concat_layout=("bias",), tuned=False)
    torch.testing.assert_close(
        out_cat_k0,
        gemm_ref(A_k0, B_k0, bias=bias_cat, concat_layout=("bias",)),
        atol=0,
        rtol=0,
    )
    C_cat_k0 = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    out_add_cat_k0 = gemm_add(
        A_k0, B_k0, C_cat_k0, bias=bias_cat, concat_layout=("bias", "out"), tuned=False
    )
    torch.testing.assert_close(
        out_add_cat_k0,
        gemm_add_ref(A_k0, B_k0, C_cat_k0, bias=bias_cat, concat_layout=("bias", "out")),
        atol=0,
        rtol=0,
    )
    # K=0 mixed-precision fp32 accumulation (256.0 + -255.5 -> 0.5) & fullgraph compile
    C_mp = torch.full((8, 16), 256.0, device="cuda", dtype=torch.bfloat16)
    bias_mp = torch.full((16,), -255.5, device="cuda", dtype=torch.float32)
    out_mp = torch.compile(
        lambda a, b, c, bs: gemm_add(a, b, c, bias=bs, tuned=False), fullgraph=True
    )(
        torch.empty(8, 0, device="cuda", dtype=torch.bfloat16),
        torch.empty(0, 16, device="cuda", dtype=torch.bfloat16),
        C_mp,
        bias_mp,
    )
    torch.testing.assert_close(out_mp, torch.full_like(C_mp, 0.5), atol=0, rtol=0)

    # 3. Unified functional (out=None) & mutating (out=...) torch.compile for plain/add/symmetric
    torch.manual_seed(131)
    M, N, K = 128, 128, 128
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    C = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(N, device="cuda", dtype=torch.float32) * 0.1

    out_fn = torch.compile(
        lambda a, b, bs: gemm(a, b, bias=bs, alpha=0.5, tuned=False), fullgraph=True
    )(A, B, bias)
    _assert_close_vs_fp32(
        out_fn,
        gemm_ref(A.float(), B.float(), bias=bias, alpha=0.5),
        gemm_ref(A, B, bias=bias.to(A.dtype), alpha=0.5),
        eps=1e-3,
    )
    # dynamic=True + fullgraph=True with default alpha=1.0, runtime alpha, split_k, and m_bins
    out_dyn_def = torch.compile(lambda a, b: gemm(a, b, tuned=False), dynamic=True, fullgraph=True)(
        A, B
    )
    _assert_close_vs_fp32(
        out_dyn_def,
        gemm_ref(A.float(), B.float()),
        gemm_ref(A, B),
        eps=1e-3,
    )
    out_dyn_args = torch.compile(
        lambda a, b, al, sk, bins: gemm(a, b, alpha=al, split_k=sk, m_bins=bins, tuned=False),
        dynamic=True,
        fullgraph=True,
    )(A, B, 1.0, 1, (32, 128, 256))
    _assert_close_vs_fp32(
        out_dyn_args,
        gemm_ref(A.float(), B.float()),
        gemm_ref(A, B),
        eps=1e-3,
    )

    out_add_fn = torch.compile(
        lambda a, b, c, bs: gemm_add(a, b, c, bias=bs, alpha=0.5, beta=0.25, tuned=False),
        fullgraph=True,
    )(A, B, C, bias)
    _assert_close_vs_fp32(
        out_add_fn,
        gemm_add_ref(A.float(), B.float(), C.float(), bias=bias, alpha=0.5, beta=0.25),
        gemm_add_ref(A, B, C, bias=bias.to(A.dtype), alpha=0.5, beta=0.25),
        eps=1e-3,
    )

    C_inplace_1 = C.clone()
    torch.compile(
        lambda a, b, c, bs: gemm_add_inplace(a, b, c, bias=bs, alpha=0.5, beta=1.0, tuned=False),
        fullgraph=True,
    )(A, B, C_inplace_1, bias)
    _assert_close_vs_fp32(
        C_inplace_1,
        gemm_add_ref(A.float(), B.float(), C.float(), bias=bias, alpha=0.5, beta=1.0),
        gemm_add_ref(A, B, C, bias=bias.to(A.dtype), alpha=0.5, beta=1.0),
        eps=1e-3,
    )

    # Symmetric functional (out=None) under torch.compile + invalid config rejection
    A_sym = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    C_sym = (0.5 * (C.float() + C.float().mT)).to(torch.bfloat16)
    out_sym = torch.compile(
        lambda a, c: gemm_symmetric(a, a.mT, C=c, alpha=0.5, beta=0.25, tuned=False),
        fullgraph=True,
    )(A_sym, C_sym)
    ref_sym_fp32 = gemm_add_ref(
        A_sym.float(), A_sym.float().mT, C_sym.float(), alpha=0.5, beta=0.25
    )
    ref_sym_bf16 = gemm_add_ref(A_sym, A_sym.mT, C_sym, alpha=0.5, beta=0.25)
    _assert_close_vs_fp32(out_sym, ref_sym_fp32, ref_sym_bf16, eps=1e-3)
    torch.testing.assert_close(out_sym, out_sym.mT, atol=0, rtol=0)

    bad_sym_cfg = GemmConfig(tile_m=128, tile_n=200, cluster_m=1, cluster_n=1)
    with pytest.raises(Exception, match="supported cluster footprint"):
        torch.compile(lambda a: gemm_symmetric(a, a.mT, config=bad_sym_cfg), fullgraph=True)(A_sym)

    # 4. Positional argument compatibility, _module_locator resolution, split_k<=0 guard, and 64-row W4
    pos_sym = gemm_symmetric(A_sym, A_sym.mT, C_sym, None, None, False, 0.5, 0.25, tuned=False)
    _assert_close_vs_fp32(pos_sym, ref_sym_fp32, ref_sym_bf16, eps=1e-3)

    from quack.gemm_runtime.identity import MODS_BY_DIGEST
    from quack.gemm_runtime.torch_op import _resolve
    from quack.gemm_symmetric import symmetric

    for builtin_mod in (linear, symmetric):
        loc = builtin_mod._module_locator()
        assert loc is not None
        saved = MODS_BY_DIGEST.pop(builtin_mod.semantic_digest, None)
        try:
            assert _resolve(builtin_mod.semantic_digest, loc) is builtin_mod
        finally:
            if saved is not None:
                MODS_BY_DIGEST[builtin_mod.semantic_digest] = saved

    with pytest.raises(ValueError, match="split_k"):
        gemm(A, B, m_bins=(128, 256), split_k=0)

    cap_major = get_device_capacity(A.device)[0]
    if cap_major in (9, 12):
        w_q64 = torch.randint(-128, 127, (64, K), device="cuda", dtype=torch.int8)
        pw64 = PackedWeight.from_quantized(w_q64, format="int8")
        out_w64 = gemm(A, pw64, tuned=True)
        ref_w64_fp32 = A.float() @ w_q64.float().mT
        ref_w64_bf16 = A @ w_q64.to(A.dtype).mT
        _assert_close_vs_fp32(out_w64, ref_w64_fp32, ref_w64_bf16, eps=1e-3)


def test_fused_wrappers_k0_semantics():
    """K == 0 in gemm_act, gemm_dact, gemm_rms, and gemm_norm_act must
    evaluate the epilogue on C/bias/PreAct rather than zero-filling."""
    from quack.gemm_interface import (
        gemm_act_ref,
        gemm_dact_ref,
        gemm_norm_act_ref,
        gemm_rms_ref,
    )

    torch.manual_seed(7)
    M, N = 16, 32
    A = torch.empty((M, 0), device="cuda", dtype=torch.bfloat16)
    B = torch.empty((0, N), device="cuda", dtype=torch.bfloat16)
    C = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((N,), device="cuda", dtype=torch.bfloat16)

    # gemm_act (unary & gated)
    for act in ("silu", "swiglu"):
        pre, post = gemm_act(A, B, C=C, bias=bias, activation=act, store_preact=True, tuned=False)
        pre_ref, post_ref = gemm_act_ref(
            A.float(), B.float(), C=C.float(), bias=bias.float(), activation=act, store_preact=True
        )
        torch.testing.assert_close(pre, pre_ref.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(post, post_ref.to(torch.bfloat16), atol=2e-2, rtol=2e-2)

    # gemm_dact (unary & gated) with PreAct, colvec_scale, colvec_reduce
    col_scale = torch.randn((M,), device="cuda", dtype=torch.float32)
    for act in ("silu", "swiglu"):
        pre_in = (
            torch.randn((M, 2 * N), device="cuda", dtype=torch.bfloat16)
            if act == "swiglu"
            else torch.randn((M, N), device="cuda", dtype=torch.bfloat16)
        )
        dx, post, red = gemm_dact(
            A, B, pre_in, activation=act, colvec_scale=col_scale, colvec_reduce=True, tuned=False
        )
        dx_ref, post_ref = gemm_dact_ref(A.float(), B.float(), pre_in.float(), activation=act)
        torch.testing.assert_close(dx, torch.zeros_like(dx), atol=0, rtol=0)
        torch.testing.assert_close(
            post,
            (post_ref * col_scale.unsqueeze(-1)).to(torch.bfloat16),
            atol=2e-2,
            rtol=2e-2,
        )
        torch.testing.assert_close(red, torch.zeros((M,), device="cuda", dtype=torch.float32))

    # gemm_rms with C, norm_weight, premult_out
    w = torch.randn((N,), device="cuda", dtype=torch.bfloat16)
    premult = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    out_rms, rstd = gemm_rms(A, B, C=C, norm_weight=w, premult_out=premult, eps=1e-5, tuned=False)
    ref_rms, ref_rstd = gemm_rms_ref(
        A.float(), B.float(), C=C.float(), norm_weight=w.float(), eps=1e-5
    )
    torch.testing.assert_close(premult, C, atol=0, rtol=0)
    torch.testing.assert_close(out_rms, ref_rms.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(rstd, ref_rstd, atol=1e-5, rtol=1e-5)

    # gemm_norm_act (unary & gated) with C and rstd
    rstd_in = torch.rand((M,), device="cuda", dtype=torch.float32) + 0.5
    for act in ("silu", "swiglu"):
        pre_n, post_n = gemm_norm_act(
            A, B, rstd=rstd_in, C=C, activation=act, store_preact=True, tuned=False
        )
        pre_nr, post_nr = gemm_norm_act_ref(
            A.float(), B.float(), rstd=rstd_in, C=C.float(), activation=act, store_preact=True
        )
        torch.testing.assert_close(pre_n, pre_nr.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(post_n, post_nr.to(torch.bfloat16), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize(
    "fn", ["gemm", "gemm_act", "gemm_dact", "gemm_rms", "gemm_norm_act", "gemm_symmetric"]
)
def test_k0_is_a_zero_product(fn, ragged):
    """K=0 stores bitwise what a K>0 product of zeros does, NaN included."""
    import quack.gemm_interface as gi

    if fn == "gemm_symmetric" and ragged:
        pytest.skip("gemm_symmetric has no varlen_m")

    torch.manual_seed(3)
    m, n = 300, 256
    if fn == "gemm_symmetric":
        m = n
    # Sequences of 33, 0, 126, 1 and 140 rows, several to a 128-row tile.
    cu = torch.tensor([0, 33, 33, 159, 160, m], device="cuda", dtype=torch.int32)
    x = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    row = torch.randn(*((5,) if ragged else ()), n, device="cuda", dtype=torch.bfloat16)
    col = torch.rand(m, device="cuda") + 0.5
    kw = {"cu_seqlens_m": cu} if ragged else {}
    if fn == "gemm":
        kw.update(c=x, beta=-0.75, bias=row)
    elif fn == "gemm_act":
        kw.update(C=x, bias=row, activation="swiglu")
    elif fn == "gemm_dact":
        x[0, 0], x[1, 1] = float("inf"), float("nan")
        kw.update(PreAct=x, activation="silu", colvec_scale=col, colvec_reduce=True)
    elif fn == "gemm_rms":
        kw.update(C=x, norm_weight=row)
    elif fn == "gemm_norm_act":
        kw.update(C=x, rstd=col, activation="silu", store_preact=True)
    else:
        kw.update(C=x + x.T, beta=0.5)

    def run(k):
        a = x.new_zeros(m, k)
        b = a.mT if fn == "gemm_symmetric" else x.new_zeros(*((5,) if ragged else ()), k, n)
        res = getattr(gi, fn)(a, b, **kw, tuned=False)
        return res if isinstance(res, tuple) else (res,)

    got = run(0)
    want = run(64)
    for g, w in zip(got, want, strict=True):
        as_int = {2: torch.int16, 4: torch.int32}[g.element_size()]
        assert torch.equal(g.view(as_int), w.view(as_int))
    if fn == "gemm_dact":
        assert got[0].isnan().sum() == 2  # 0 * act'(x) at the two non-finite inputs


@pytest.mark.parametrize("b_transposed", [False, True])
@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("varlen", [None, "m", "k"])
def test_k0_plan_replay_plain_empty(varlen, swap_ab, b_transposed):
    """plan() and run() take K=0 operands with the strides PyTorch gives them: (1, 1) for (m, 0)."""
    if varlen == "m" and swap_ab:
        pytest.skip("varlen_m does not support swap_ab")
    cfg = GemmConfig(
        tile_m=128, tile_n=128, cluster_m=1, pingpong=False, persistent=True, swap_ab=swap_ab
    )
    torch.manual_seed(7)
    m, n, num_seqs = 300, 264, 3
    kw, lead_b, lead_d = {}, (), ()
    if varlen == "m":
        kw["cu_seqlens_m"] = torch.tensor([0, 33, 33, m], device="cuda", dtype=torch.int32)
        lead_b = (num_seqs,)
    elif varlen == "k":
        kw["cu_seqlens_k"] = torch.zeros(num_seqs + 1, device="cuda", dtype=torch.int32)
        lead_d = (num_seqs,)
    empty = partial(torch.empty, device="cuda", dtype=torch.bfloat16)
    a = empty(m, 0)
    b = empty(*lead_b, n, 0).mT if b_transposed else empty(*lead_b, 0, n)
    assert a.stride() == (1, 1)
    c = torch.randn(*lead_d, m, n, device="cuda", dtype=torch.bfloat16)
    d = torch.full_like(c, float("nan"))
    # Leave a nonzero accumulator behind for a kernel that forgets to clear its own.
    ones = torch.ones(m, 64, device="cuda", dtype=torch.bfloat16)
    linear(ones, ones[:n].mT, config=cfg)
    plan = linear.plan(a, b, out={"D": d}, c=c, config=cfg, **kw)
    plan.run(a, b, out={"D": d}, c=c, **kw)
    torch.testing.assert_close(d, c, rtol=0, atol=0)


@pytest.mark.parametrize("fn", ["gemm", "gemm_act", "gemm_dact", "gemm_rms", "gemm_norm_act"])
def test_k0_pinned_tma_gather(fn):
    """A config pinned for gather_A runs at K=0 too: A_idx still reaches the kernel."""
    import quack.gemm_interface as gi

    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11):
        pytest.skip("TMA gather requires SM100/SM110")
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=2,
        cluster_n=1,
        pingpong=False,
        use_tma_gather=True,
        device_capacity=10,
    )
    torch.manual_seed(5)
    m, n, pool = 300, 256, 64
    cu = torch.tensor([0, 33, 33, m], device="cuda", dtype=torch.int32)
    idx = torch.randint(0, pool, (m,), device="cuda", dtype=torch.int32)
    x = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    kw = {
        "gemm": dict(c=x),
        "gemm_act": dict(C=x, activation="silu"),
        "gemm_dact": dict(PreAct=x, activation="silu"),
        "gemm_rms": dict(C=x),
        "gemm_norm_act": dict(C=x, activation="silu"),
    }[fn]

    def run(k):
        a, b = x.new_zeros(pool, k), x.new_zeros(3, k, n)
        res = getattr(gi, fn)(a, b, cu_seqlens_m=cu, A_idx=idx, config=cfg, **kw)
        return [t for t in (res if isinstance(res, tuple) else (res,)) if t is not None]

    for got, want in zip(run(0), run(256), strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("symmetric", [False, True])
def test_k0_pinned_blockscaled_tile_k(symmetric):
    """tile_k=512 fits in shared memory for mxfp8 but not for bf16, so K=0 must keep the dtype."""
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.gemm_interface import gemm_symmetric

    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (10, 11):
        pytest.skip("Blockscaled 2-CTA config requires SM100/SM110")
    cfg = GemmConfig(
        tile_m=256, tile_n=256, tile_k=512, cluster_m=2, pingpong=False, device_capacity=10
    )
    torch.manual_seed(6)
    m = 512
    c = torch.randn(m, m, device="cuda", dtype=torch.bfloat16)
    c = c + c.T

    def run(k):
        q = torch.zeros(m, k, device="cuda", dtype=torch.float8_e4m3fn)
        sf = torch.zeros(m // 128, k // 128, 32, 4, 4, device="cuda", dtype=torch.uint8)
        sf = sf.view(torch.float8_e8m0fnu)
        a = BlockScaledOperand.from_parts(q, sf, "mxfp8")
        b = BlockScaledOperand.from_parts(q.mT, sf, "mxfp8", quant_dim=-2)
        if symmetric:
            return gemm_symmetric(a, b, C=c, config=cfg)
        return gemm(a, b, c=c, config=cfg)

    for k in (512, 0):
        torch.testing.assert_close(run(k), c, rtol=0, atol=0)


def test_config_valid_and_library_registry():
    """Verify transform arch legality in config_valid, explicit config validation on
    EpiMod, is_2cta_sm100 parity, and pre-registered gated_quant_mod / W4_FORMATS locators."""
    from quack.activation import gate_fn_map
    from quack.epilogue.library import gated_quant_mod, identity_epi
    from quack.gemm_config import cta_tile_shape_m, is_2cta_sm100
    from quack.gemm_runtime.autotune import config_valid
    from quack.gemm_runtime.identity import MODS_BY_DIGEST
    from quack.gemm_runtime.torch_op import _resolve
    from quack.operand_transform.formats import W4_FORMATS, decode_format

    # is_2cta_sm100 <-> cta_tile_shape_m parity
    for tm in (64, 128, 256):
        for cm in (1, 2, 4):
            for bs in (False, True):
                expected = tm // 2 if is_2cta_sm100(tm, cm, bs) else tm
                assert cta_tile_shape_m(tm, cm, 10, bs) == expected
                assert cta_tile_shape_m(tm, cm, 11, bs) == expected

    # Transform arch legality (SM90/SM120 only, and promoting int4sm is SM90-only)
    fmt = decode_format("int4")
    w4_cfg = GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, pingpong=False)
    assert config_valid(w4_cfg, device_capacity=9, transform_a=fmt)
    assert config_valid(w4_cfg, device_capacity=12, transform_a=fmt)
    assert not config_valid(w4_cfg, device_capacity=10, transform_a=fmt)
    assert not config_valid(w4_cfg, device_capacity=8, transform_a=fmt)

    fmt_promote = decode_format("int4sm")
    assert config_valid(w4_cfg, device_capacity=9, transform_a=fmt_promote)
    assert not config_valid(w4_cfg, device_capacity=12, transform_a=fmt_promote)

    # SM120 gated MX aux SF requires tile_n % 64 (vec=32 * acc_mult=2); tile_n=160 must fail.
    from quack.gemm_runtime.autotune import active_sfd_flags

    gq_mod = gated_quant_mod("swiglu")
    sf_e8m0 = torch.empty((1, 1, 1, 32, 4, 4), device="cuda", dtype=torch.float8_e8m0fnu)
    sfd_f, sfd_col_f, min_tn = active_sfd_flags(gq_mod, {"postact_sf": sf_e8m0})
    assert (sfd_f, sfd_col_f, min_tn) == (True, False, 64)
    assert not config_valid(
        GemmConfig(tile_m=128, tile_n=160, cluster_m=1, cluster_n=1, device_capacity=12),
        device_capacity=12,
        mod=gq_mod,
        sfd=sfd_f,
        sfd_col=sfd_col_f,
        sfd_min_tile_n=min_tn,
    )
    assert config_valid(
        GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, device_capacity=12),
        device_capacity=12,
        mod=gq_mod,
        sfd=sfd_f,
        sfd_col=sfd_col_f,
        sfd_min_tile_n=min_tn,
    )

    # Explicit invalid config rejected fail-fast on EpiMod.__call__ and EpiMod.plan
    A = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
    D = torch.empty((128, 128), device="cuda", dtype=torch.bfloat16)
    bad_cfg = GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, cluster_k=2)
    with pytest.raises(ValueError, match="Invalid GemmConfig"):
        identity_epi(A, B, config=bad_cfg)
    with pytest.raises(ValueError, match="Invalid GemmConfig"):
        identity_epi.plan(A, B, out={"D": D}, config=bad_cfg)

    # Pre-registered gated_quant_mod and W4_FORMATS cross-process locators
    for gate_k in gate_fn_map:
        mod = gated_quant_mod(gate_k)
        loc = mod._module_locator()
        assert loc is not None
        saved = MODS_BY_DIGEST.pop(mod.semantic_digest, None)
        try:
            assert _resolve(mod.semantic_digest, loc) is mod
        finally:
            if saved is not None:
                MODS_BY_DIGEST[mod.semantic_digest] = saved

    for name, fobj in W4_FORMATS.items():
        loc = fobj._module_locator()
        assert loc is not None, f"W4_FORMATS[{name!r}] missing _module_locator"
        saved = MODS_BY_DIGEST.pop(fobj.semantic_digest, None)
        try:
            assert _resolve(fobj.semantic_digest, loc, "transform") is fobj
        finally:
            if saved is not None:
                MODS_BY_DIGEST[fobj.semantic_digest] = saved


@pytest.mark.parametrize("batched", [False, True])
def test_plain_gemm_swap_ab_trace(batched):
    """Plain gemm / gemm_add with swap_ab=True uses trace-time relabeling on SM90+
    (both cold and warm _call_cache replay) and matches fp32 reference."""
    from quack.gemm_interface import gemm_add_ref

    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap < 9:
        pytest.skip("trace-time swap_ab requires SM90+")
    torch.manual_seed(13)
    L, M, N, K = 2, 128, 256, 256
    shape_a = (L, M, K) if batched else (M, K)
    shape_b = (L, K, N) if batched else (K, N)
    shape_c = (L, M, N) if batched else (M, N)
    A = torch.randn(shape_a, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    B = torch.randn(shape_b, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    C = torch.randn(shape_c, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((N,), device="cuda", dtype=torch.float32)

    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=cap >= 10,
        swap_ab=True,
        device_capacity=cap,
    )
    # Cold + warm replay on fresh tensors
    for _ in range(2):
        out = gemm_add(A, B, C, bias=bias, alpha=0.5, beta=0.25, config=cfg, tuned=False)
        ref_fp32 = gemm_add_ref(A.float(), B.float(), C.float(), bias=bias, alpha=0.5, beta=0.25)
        ref_bf16 = gemm_add_ref(A, B, C, bias=bias.to(A.dtype), alpha=0.5, beta=0.25)
        _assert_close_vs_fp32(out, ref_fp32, ref_bf16, eps=1e-3)

    # Size-1 N regression: B=(..., K, 1) and C/D=(..., M, 1) have stride(-1) == stride(-2) == 1;
    # dim -2 is the non-trivial contiguous dim, so trace-time swap_ab must not force div-by-8 on it.
    A1 = torch.zeros((1, 168, 8) if batched else (168, 8), device="cuda", dtype=torch.float16)
    A1[..., :, 0] = torch.arange(168, device="cuda", dtype=torch.float16) / 1000
    B1 = torch.zeros((1, 8, 1) if batched else (8, 1), device="cuda", dtype=torch.float16)
    B1[..., 0, 0] = 1
    C1 = torch.zeros((1, 168, 1) if batched else (168, 1), device="cuda", dtype=torch.float16)
    out1 = gemm_add(A1, B1, C1, beta=0.0, config=cfg, tuned=False)
    torch.testing.assert_close(out1.float(), A1.float() @ B1.float(), atol=0, rtol=0)


def test_transform_a_split_k_and_compile_string_format():
    """W4 PackedWeight supports split_k in gemm() / EpiMod.__call__ (both explicit
    and auto via default_config), and bare string transform_a='int4' works under torch.compile."""
    cap = get_device_capacity(torch.device("cuda"))[0]
    if cap not in (9, 12):
        pytest.skip("A-operand transforms require SM90/SM120")
    from quack.epilogue.library import identity_epi
    from quack.operand_transform.formats import decode_format

    torch.manual_seed(19)
    M, N, K = 32, 256, 4096
    A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    W = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    fmt = decode_format("int4")
    q, sf = fmt.quantize_reference(W)
    W_dq = fmt.dequant_reference(q, sf).to(torch.float32)
    pw = PackedWeight.from_quantized(q, sf, format="int4")

    # Verify the W4 heuristic actually selects split_k > 1 for this starved K=4096 shape
    # and that plan() / __call__(split_k=None) preserve it.
    heur_cfg = fmt.default_config(A, pw.blob)
    assert heur_cfg.split_k > 1, f"expected heuristic split_k > 1, got {heur_cfg}"
    D_plan = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    ep = identity_epi.plan(A, pw, out={"D": D_plan}, split_k=None)
    assert ep.gemm_plan.split_k == heur_cfg.split_k

    ref_fp32 = A.float() @ W_dq.mT
    ref_bf16 = A @ W_dq.to(torch.bfloat16).mT

    # Explicit split_k=2 and auto split_k=None (inherits pick_w4_cfg split_k)
    for sk in (2, None):
        out_sk = gemm(A, pw, split_k=sk, tuned=False)
        _assert_close_vs_fp32(out_sk, ref_fp32, ref_bf16, eps=1e-2)

    # Kernel slots are flipped for W4. C is column-major, unlike D, and must
    # be added once after all splits finish, including on warm replay.
    for beta in (0.5, -0.25):
        c = A.new_empty(N, M).normal_(std=0.01).mT
        out_sk = gemm(A, pw, c=c, beta=beta, split_k=2, tuned=False)
        _assert_close_vs_fp32(out_sk, ref_fp32 + beta * c.float(), ref_bf16 + beta * c, eps=1e-4)

    # Bare string transform_a="int4" under torch.compile
    def fn(act, blob, sfb):
        return identity_epi(act, blob, transform_a="int4", transform_sf=sfb, tuned=False)["D"]

    eager = fn(A, pw.blob, pw.sf)
    comp = torch.compile(fn, fullgraph=True, dynamic=False)(A, pw.blob, pw.sf)
    torch.testing.assert_close(comp, eager, atol=0, rtol=0)
    _assert_close_vs_fp32(comp, ref_fp32, ref_bf16, eps=1e-2)


def test_fp4_splitk_k0_and_compile_edge_cases():
    """Regressions for fp4 split-K, K=0 edge cases, and compile split-K sync:
    1. alloc_split_k_kernel_buffers sizes packed fp4 D in logical N (before transpose).
    2. gemm_dact(K=0, dx_out=PreAct) preserves PreAct for postact; m-major (2M, N) PreAct packs M.
    3. K=0 fused stores pack torch.float4_e2m1fn_x2 nibbles.
    4. gemm_rms returns NaN rstd for M>0, N=0, and K=0 keeps the batch dim.
    5. Compiled EpiMod keeps explicit split_k under tuned=True+m_bins and avoids auto split_k>1 under RS.
    6. The default fused split_k=1 overrides config.split_k>1.
    """
    from quack.blockscaled.quantize import dequant_operand
    from quack.epilogue.library import identity_epi
    from quack.gemm_config import SplitKMode
    from quack.gemm_interface import gemm_act, gemm_dact, gemm_norm_act, gemm_rms, gemm_rms_ref
    from quack.gemm_runtime.host import alloc_split_k_kernel_buffers
    from quack.gemm_runtime.torch_op import resolve_bucketed_config
    from quack.rounding import RoundingMode

    dev = torch.device("cuda")
    cap = get_device_capacity(dev)[0]

    # 1. Packed fp4 D split-K scratch uses logical N (512 -> 4 tiles, not 2)
    D_fp4 = torch.empty((256, 256), device=dev, dtype=torch.float4_e2m1fn_x2)  # logical (256, 512)
    sem, ws = alloc_split_k_kernel_buffers(
        D_fp4, 2, SplitKMode.SERIAL, 128, 128, 1, 1, cap, d_transposed=False
    )
    assert sem.shape == (2, 4, 1) and ws.shape == (128 * 128, 2, 4, 1)
    sem_t, ws_t = alloc_split_k_kernel_buffers(
        D_fp4, 2, SplitKMode.SERIAL, 128, 128, 1, 1, cap, d_transposed=True
    )
    assert sem_t.shape == (4, 2, 1) and ws_t.shape == (128 * 128, 4, 2, 1)
    if cap >= 10:
        if get_compile_target_capacity()[0] >= 10:
            torch.manual_seed(31)
            A_f4 = torch.randn((256, 512), device=dev, dtype=torch.bfloat16) / math.sqrt(512)
            B_f4 = torch.randn((512, 512), device=dev, dtype=torch.bfloat16) / math.sqrt(512)
            cfg_f4 = GemmConfig(
                tile_m=128,
                tile_n=128,
                cluster_m=1,
                cluster_n=1,
                pingpong=False,
                is_dynamic_persistent=True,
                device_capacity=cap,
            )
            d_fp4_1 = identity_epi(
                A_f4, B_f4, out_dtype=torch.float4_e2m1fn_x2, config=cfg_f4, split_k=1
            )["D"]
            d_fp4_2 = identity_epi(
                A_f4, B_f4, out_dtype=torch.float4_e2m1fn_x2, config=cfg_f4, split_k=2
            )["D"]
            assert d_fp4_2.shape == (256, 256)
            torch.testing.assert_close(
                dequant_operand(d_fp4_2), dequant_operand(d_fp4_1), atol=0.5, rtol=0.0
            )
            # Also verify every tile column matches fp32 matmul quantized to fp4
            ref_f4 = A_f4.float() @ B_f4.float()
            assert (dequant_operand(d_fp4_2) - ref_f4).abs().mean().item() < 0.35

    # 2. gemm_dact(K=0) aliasing dx_out=PreAct (fp32, activation=None) + m-major (2M, N) dgated
    A_k0 = torch.empty((16, 0), device=dev, dtype=torch.bfloat16)
    B_k0 = torch.empty((0, 32), device=dev, dtype=torch.bfloat16)
    pre_alias = torch.ones((16, 32), device=dev, dtype=torch.float32) * 2.5
    dx_a, post_a = gemm_dact(A_k0, B_k0, pre_alias, activation=None, dx_out=pre_alias)
    assert dx_a is pre_alias
    assert torch.equal(dx_a, torch.zeros_like(dx_a))
    assert torch.equal(post_a, torch.full((16, 32), 2.5, device=dev, dtype=torch.float32))

    pre_m = torch.randn((32, 32), device=dev, dtype=torch.bfloat16).t().contiguous().t()
    assert pre_m.stride(-2) == 1 and pre_m.stride(-1) != 1
    dx_m, post_m, red_m = gemm_dact(A_k0, B_k0, pre_m, activation="swiglu", colvec_reduce=True)
    assert dx_m.shape == (32, 32) and torch.equal(dx_m, torch.zeros_like(dx_m))
    assert red_m.shape == (16,) and torch.equal(red_m, torch.zeros(16, device=dev))
    exp_post_m = (F.silu(pre_m.float()[::2, :]) * pre_m.float()[1::2, :]).to(torch.bfloat16)
    torch.testing.assert_close(post_m, exp_post_m, atol=1e-2, rtol=1e-2)

    # 3. K=0 fused stores with torch.float4_e2m1fn_x2 pack nibbles correctly
    if get_compile_target_capacity()[0] >= 10:  # as for K>0: no f32 -> fp4 cvt before SM100
        vals = torch.tensor([0.5, 1.0, 1.5, 2.0, -0.5, -1.0, 3.0, 4.0], device=dev)
        C_fp4_src = vals.repeat(4, 4)  # (4, 32), all exact FP4 E2M1FN values
        A_k0_s = torch.empty((4, 0), device=dev, dtype=torch.bfloat16)
        B_k0_s = torch.empty((0, 32), device=dev, dtype=torch.bfloat16)
        pre_fp4, post_fp4 = gemm_act(
            A_k0_s,
            B_k0_s,
            C=C_fp4_src,
            activation=None,
            out_dtype=torch.float4_e2m1fn_x2,
            postact_dtype=torch.float4_e2m1fn_x2,
            store_preact=True,
            tuned=False,
        )
        assert pre_fp4.shape == (4, 16) and post_fp4.shape == (4, 16)
        torch.testing.assert_close(dequant_operand(pre_fp4), C_fp4_src, atol=0, rtol=0)
        torch.testing.assert_close(dequant_operand(post_fp4), C_fp4_src, atol=0, rtol=0)

        out_rms_fp4, _ = gemm_rms(
            A_k0_s, B_k0_s, C=C_fp4_src, out_dtype=torch.float4_e2m1fn_x2, tuned=False
        )
        assert out_rms_fp4.shape == (4, 16)
        torch.testing.assert_close(dequant_operand(out_rms_fp4), C_fp4_src, atol=0, rtol=0)

        _, post_na_fp4 = gemm_norm_act(
            A_k0_s,
            B_k0_s,
            C=C_fp4_src,
            activation=None,
            postact_dtype=torch.float4_e2m1fn_x2,
            tuned=False,
        )
        assert post_na_fp4.shape == (4, 16)
        torch.testing.assert_close(dequant_operand(post_na_fp4), C_fp4_src, atol=0, rtol=0)

    # 4. gemm_rms M>0, N=0 -> NaN rstd; batched K=0 takes a batched C, as K>0 does
    out_n0, rstd_n0 = gemm_rms(
        torch.randn((8, 16), device=dev, dtype=torch.bfloat16),
        torch.empty((16, 0), device=dev, dtype=torch.bfloat16),
    )
    assert out_n0.shape == (8, 0) and rstd_n0.shape == (8,) and torch.isnan(rstd_n0).all()

    A_bk0 = torch.empty((3, 8, 0), device=dev, dtype=torch.bfloat16)
    B_bk0 = torch.empty((3, 0, 16), device=dev, dtype=torch.bfloat16)
    C_bk0 = torch.randn((3, 8, 16), device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="c must have shape"):
        gemm_rms(A_bk0, B_bk0, C=C_bk0[0])
    out_br, rstd_br = gemm_rms(A_bk0, B_bk0, C=C_bk0)
    ref_br_d, ref_br_r = gemm_rms_ref(A_bk0.float(), B_bk0.float(), C_bk0.float())
    assert out_br.shape == (3, 8, 16) and rstd_br.shape == (3, 8)
    torch.testing.assert_close(out_br.float(), ref_br_d, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(rstd_br, ref_br_r, atol=1e-4, rtol=1e-4)

    # 5. Compiled EpiMod split_k preservation (explicit > 1) and auto split_k=None + RS -> 1
    A_sk = torch.randn((128, 512), device=dev, dtype=torch.bfloat16) / math.sqrt(512)
    B_sk = torch.randn((512, 128), device=dev, dtype=torch.bfloat16) / math.sqrt(512)
    _, sk_res = resolve_bucketed_config(
        identity_epi,
        A_sk,
        B_sk,
        None,
        tuned=True,
        m_bins=(128, 256),
        split_k=2,
        split_k_mode=SplitKMode.PARALLEL,
    )
    assert sk_res == 2

    def comp_sk_fn(a, b):
        return identity_epi(
            a, b, tuned=True, m_bins=(128, 256), split_k=2, split_k_mode=SplitKMode.PARALLEL
        )["D"]

    out_csk = torch.compile(comp_sk_fn, fullgraph=True, dynamic=False)(A_sk, B_sk)
    _assert_close_vs_fp32(out_csk, A_sk.float() @ B_sk.float(), A_sk @ B_sk, eps=1e-3)

    if cap in (9, 12):
        from quack.operand_transform.formats import decode_format

        fmt = decode_format("int4")
        A_w4 = torch.randn((32, 4096), device=dev, dtype=torch.bfloat16) / math.sqrt(4096)
        W_w4 = torch.randn((256, 4096), device=dev, dtype=torch.bfloat16) / math.sqrt(4096)
        q4, sf4 = fmt.quantize_reference(W_w4)
        pw4 = PackedWeight.from_quantized(q4, sf4, format="int4")
        _, sk_rs = resolve_bucketed_config(
            identity_epi,
            A_w4,
            pw4.blob,
            None,
            tuned=True,
            m_bins=(32, 128),
            transform_a=fmt,
            rounding_mode=RoundingMode.RS,
            split_k=None,
        )
        assert sk_rs == 1

    # 6. The default split_k=1 overrides config.split_k=2.
    cfg_sk2 = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=cap >= 10,
        split_k=2,
        device_capacity=cap,
    )
    A_fw = torch.randn((128, 256), device=dev, dtype=torch.bfloat16) / math.sqrt(256)
    B_fw = torch.randn((256, 128), device=dev, dtype=torch.bfloat16) / math.sqrt(256)
    _, post_fw = gemm_act(A_fw, B_fw, activation="silu", config=cfg_sk2, tuned=False)
    ref_fw = F.silu(A_fw.float() @ B_fw.float())
    _assert_close_vs_fp32(post_fw, ref_fw, F.silu(A_fw @ B_fw), eps=1e-3)


def test_call_cache_keys_pinned_config_by_value(monkeypatch):
    """Regression test for issue #262: eager _call_cache must key pinned GemmConfig
    by value, not id(). Equal fresh configs share one entry, and a different config
    allocated at a freed config's address launches its own kernel plan."""
    import gc
    import quack.epilogue.frontend as epi_frontend
    import quack.gemm_interface as gi
    import quack.gemm_runtime.host as gemm_host
    from quack.epilogue.library import identity_epi
    from quack.gemm_runtime.host import BoundedPlanCache

    dev = torch.device("cuda")
    cap = get_device_capacity(dev)[0]
    torch.manual_seed(262)
    M, N, K = 256, 384, 256
    A = torch.randn((M, K), device=dev, dtype=torch.bfloat16) / math.sqrt(K)
    B = torch.randn((K, N), device=dev, dtype=torch.bfloat16) / math.sqrt(K)
    ref_fp32 = A.float() @ B.float()
    ref_bf16 = A @ B

    def mk(tile_n: int) -> GemmConfig:
        return GemmConfig(
            tile_m=128,
            tile_n=tile_n,
            cluster_m=1,
            cluster_n=1,
            pingpong=False,
            is_dynamic_persistent=False,
            device_capacity=cap,
        )

    launched_plans = []
    orig_run = gemm_host.run_gemm_epi_plan

    def spy_run(plan, *args, **kwargs):
        launched_plans.append(plan)
        return orig_run(plan, *args, **kwargs)

    for mod_ns in (gemm_host, epi_frontend):
        monkeypatch.setattr(mod_ns, "run_gemm_epi_plan", spy_run)

    epi_cache = BoundedPlanCache()
    default_cache = BoundedPlanCache()
    monkeypatch.setattr(identity_epi, "_call_cache", epi_cache)
    monkeypatch.setattr(gi.linear, "_call_cache", default_cache)

    cases = [
        (
            "identity_epi",
            epi_cache,
            lambda cfg, out: identity_epi(A, B, out={"D": out}, tuned=False, config=cfg)["D"],
        ),
        (
            "gemm",
            default_cache,
            lambda cfg, out: gemm(A, B, out=out, tuned=False, config=cfg),
        ),
    ]

    for label, cache, run_fn in cases:
        out = torch.empty((M, N), device=dev, dtype=A.dtype)

        # 1. Populate with a temporary 128x192 config, verify equal fresh instance
        #    shares the exact same cache entry (different id(), same value).
        tmp = mk(192)
        freed_id = id(tmp)
        launched_plans.clear()
        res = run_fn(tmp, out)
        _assert_close_vs_fp32(res, ref_fp32, ref_bf16, eps=1e-3)
        plan_192 = launched_plans[-1]
        assert plan_192.tile_N == 192, f"{label}: expected tile_N=192, got {plan_192.tile_N}"
        assert len(cache) == 1

        same_val = mk(192)
        assert same_val == tmp and id(same_val) != freed_id
        launched_plans.clear()
        res_same = run_fn(same_val, out)
        _assert_close_vs_fp32(res_same, ref_fp32, ref_bf16, eps=1e-3)
        assert len(cache) == 1, f"{label}: equal GemmConfig must share one _call_cache entry"
        assert launched_plans[-1] is plan_192

        # 2. Key holds the GemmConfig by value, not its id(). Delete tmp and try
        #    to reclaim its address with a different config (under id()-keying,
        #    tmp is freed immediately and CPython reuses freed_id within dozens
        #    of allocations; under value-keying, the cache pins tmp and freed_id
        #    cannot be reused while cached).
        assert all(freed_id not in k and same_val in k for k in cache), (
            f"{label}: expected GemmConfig value (not id()) in _call_cache key"
        )
        del tmp
        gc.collect()
        hold, reused = [], None
        for _ in range(4_000):
            c = mk(128)
            if id(c) == freed_id:
                reused = c
                break
            hold.append(c)

        # 3. Calling with the different config (on the reused address if freed)
        #    must dispatch a 128x128 plan rather than hitting the 128x192 entry.
        cfg_128 = reused if reused is not None else mk(128)
        launched_plans.clear()
        res_128 = run_fn(cfg_128, out)
        _assert_close_vs_fp32(res_128, ref_fp32, ref_bf16, eps=1e-3)
        plan_128 = launched_plans[-1]
        assert plan_128.tile_N == 128, (
            f"{label}: stale _call_cache hit on reused id(): "
            f"expected tile_N=128, got {plan_128.tile_N}"
        )
        assert plan_128.compiled_fn is not plan_192.compiled_fn
        assert len(cache) == 2
        del hold


def test_concat_layout_validation_and_fast_paths():
    """Verify concat_layout boundary validation, trace-time fast paths (2D, b_kn,
    swap_at_trace), and _call_cache hits across linear and EpiMod."""
    from dataclasses import replace
    import quack.gemm_interface as gi
    from quack.epilogue.library import linear_act_mod
    from quack.gemm_interface import default_config, gemm_act_ref, gemm_ref

    dev = torch.device("cuda")
    torch.manual_seed(2026)

    # 1. Fail-loud boundary validation
    A = torch.randn(128, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)
    W = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)
    B = W.T  # (256, 256), k-major
    bias = torch.randn(256, device=dev, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="Unknown concat_layout key"):
        gemm(A, B, concat_layout=("D",), tuned=False)
    with pytest.raises(ValueError, match="Unknown concat_layout key"):
        gemm(A, B, concat_layout=("bogus",), tuned=False)

    # Odd extent on non-contiguous matrix dim (B is k-major -> N=255 is non-contiguous)
    B_odd = torch.randn(255, 256, device=dev, dtype=torch.bfloat16).T
    with pytest.raises(ValueError, match="requires even extent"):
        gemm(A, B_odd, concat_layout=("B",), tuned=False)

    # Odd vector length on concat bias
    bias_odd = torch.randn(255, device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires even vector length"):
        gemm(A, B_odd, bias=bias_odd, concat_layout=("bias",), tuned=False)

    # Non-string concat_layout entries rejected at public API boundary
    with pytest.raises(TypeError, match="must be strings"):
        gemm(A, B, concat_layout=(("B", 1),), tuned=False)

    # Ragged varlen_m / varlen_k dims rejected
    cu = torch.tensor([0, 64, 128], device=dev, dtype=torch.int32)
    B_grp = torch.randn(2, 256, 256, device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ragged varlen_m"):
        gemm(A, B_grp, cu_seqlens_m=cu, concat_layout=("A",), tuned=False)
    with pytest.raises(ValueError, match="ragged varlen_m"):
        gemm(A, B_grp, cu_seqlens_m=cu, concat_layout=("out",), tuned=False)
    A_vk = torch.randn(128, 128, device=dev, dtype=torch.bfloat16).T.contiguous().T  # m-major
    B_vk = torch.randn(128, 256, device=dev, dtype=torch.bfloat16)  # n-major
    with pytest.raises(ValueError, match="ragged varlen_k"):
        gemm(A_vk, B_vk, cu_seqlens_k=cu, concat_layout=("B",), tuned=False)

    # 2. linear: 2D + b_kn / swap_at_trace + _call_cache warm replay
    base_cfg = default_config(dev)
    for swap_ab in (False, True):
        cfg = replace(base_cfg, swap_ab=swap_ab)
        cache = gi.linear._call_cache
        cache.clear()
        A1 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)
        B1 = (torch.randn(512, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)).T
        b1 = torch.randn(512, device=dev, dtype=torch.bfloat16)
        out1 = gemm(A1, B1, bias=b1, config=cfg, tuned=False, concat_layout=("B", "bias"))
        assert len(cache) == 1
        replay, _, _ = next(iter(cache.values()))
        assert replay.swapped == swap_ab
        assert replay.gemm_plan.d_transposed == swap_ab

        # Second call with fresh pointers must hit _call_cache and match reference
        A2 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)
        B2 = (torch.randn(512, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)).T
        b2 = torch.randn(512, device=dev, dtype=torch.bfloat16)
        out2 = gemm(A2, B2, bias=b2, config=cfg, tuned=False, concat_layout=("B", "bias"))
        assert len(cache) == 1
        for a_t, b_t, bias_t, out_t in ((A1, B1, b1, out1), (A2, B2, b2, out2)):
            ref_fp32 = gemm_ref(
                a_t.float(),
                b_t.float(),
                bias=bias_t.float(),
                out_dtype=torch.float32,
                concat_layout=("B", "bias"),
            )
            ref_bf16 = gemm_ref(
                a_t, b_t, bias=bias_t, out_dtype=torch.bfloat16, concat_layout=("B", "bias")
            )
            _assert_close_vs_fp32(out_t, ref_fp32, ref_bf16, eps=1e-3)

    # 3. EpiMod: swap_at_trace + b_kn + _call_cache with concat_layout
    mod = linear_act_mod("silu", gated=False)
    for swap_ab in (False, True):
        cfg = replace(base_cfg, swap_ab=swap_ab)
        mod._call_cache.clear()
        A1 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)
        B1 = (torch.randn(512, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)).T
        b1 = torch.randn(512, device=dev, dtype=torch.bfloat16)
        res1 = mod(
            A1,
            B1,
            mRowVecBroadcast=b1,
            config=cfg,
            tuned=False,
            concat_layout=("B", "mRowVecBroadcast"),
        )
        assert len(mod._call_cache) == 1
        A2 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)
        B2 = (torch.randn(512, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)).T
        b2 = torch.randn(512, device=dev, dtype=torch.bfloat16)
        res2 = mod(
            A2,
            B2,
            mRowVecBroadcast=b2,
            config=cfg,
            tuned=False,
            concat_layout=("B", "mRowVecBroadcast"),
        )
        assert len(mod._call_cache) == 1
        for a_t, b_t, bias_t, res_t in ((A1, B1, b1, res1), (A2, B2, b2, res2)):
            pre_fp32, post_fp32 = gemm_act_ref(
                a_t.float(),
                b_t.float(),
                bias=bias_t.float(),
                activation="silu",
                out_dtype=torch.float32,
                postact_dtype=torch.float32,
                concat_layout=("B", "bias"),
            )
            pre_bf16, post_bf16 = gemm_act_ref(
                a_t,
                b_t,
                bias=bias_t,
                activation="silu",
                out_dtype=torch.bfloat16,
                postact_dtype=torch.bfloat16,
                concat_layout=("B", "bias"),
            )
            _assert_close_vs_fp32(res_t["D"], pre_fp32, pre_bf16, eps=1e-3)
            _assert_close_vs_fp32(res_t["mAuxOut"], post_fp32, post_bf16, eps=1e-3)


def test_concat_layout_generalized():
    """Verify lifted concat_layout generalizations: non-gated gemm_act, EpiMod.plan,
    epilogue TileStore, blockscaled GEMM on out/C/bias, and quantized output on A/B/bias."""
    from quack.epilogue.library import gated_quant_mod, linear_act_mod
    from quack.gemm_interface import (
        gemm_act,
        gemm_act_ref,
        gemm_add_inplace,
        gemm_blockscaled_ref,
        gemm_ref,
    )

    dev = torch.device("cuda")
    cap = get_device_capacity(dev)[0]
    torch.manual_seed(2027)

    # 1. Non-gated gemm_act honors concat_layout (no longer silently dropped)
    A = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)
    B = (torch.randn(512, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)).T
    bias = torch.randn(512, device=dev, dtype=torch.bfloat16)
    pre, post = gemm_act(
        A, B, bias=bias, activation="silu", tuned=False, concat_layout=("B", "bias")
    )
    pre_f32, post_f32 = gemm_act_ref(
        A.float(),
        B.float(),
        bias=bias.float(),
        activation="silu",
        out_dtype=torch.float32,
        postact_dtype=torch.float32,
        concat_layout=("B", "bias"),
    )
    pre_bf16, post_bf16 = gemm_act_ref(
        A,
        B,
        bias=bias,
        activation="silu",
        out_dtype=torch.bfloat16,
        postact_dtype=torch.bfloat16,
        concat_layout=("B", "bias"),
    )
    _assert_close_vs_fp32(pre, pre_f32, pre_bf16, eps=1e-3)
    _assert_close_vs_fp32(post, post_f32, post_bf16, eps=1e-3)

    # 2. EpiMod.plan() with concat_layout (decode / CUDA-graph replay)
    gmod = linear_act_mod("swiglu", gated=True)
    d_buf = torch.empty(256, 512, device=dev, dtype=torch.bfloat16)
    p_buf = torch.empty(256, 256, device=dev, dtype=torch.bfloat16)
    plan = gmod.plan(
        A,
        B,
        out={"D": d_buf, "mAuxOut": p_buf},
        mRowVecBroadcast=bias,
        concat_layout=("B", "mRowVecBroadcast"),
    )
    plan.run(A, B, out={"D": d_buf, "mAuxOut": p_buf}, mRowVecBroadcast=bias)
    g_pre_f32, g_post_f32 = gemm_act_ref(
        A.float(),
        B.float(),
        bias=bias.float(),
        activation="swiglu",
        out_dtype=torch.float32,
        postact_dtype=torch.float32,
        concat_layout=("B", "bias"),
    )
    g_pre_bf16, g_post_bf16 = gemm_act_ref(
        A,
        B,
        bias=bias,
        activation="swiglu",
        out_dtype=torch.bfloat16,
        postact_dtype=torch.bfloat16,
        concat_layout=("B", "bias"),
    )
    _assert_close_vs_fp32(d_buf, g_pre_f32, g_pre_bf16, eps=1e-3)
    _assert_close_vs_fp32(p_buf, g_post_f32, g_post_bf16, eps=1e-3)

    # 3. Epilogue TileStore concat (mAuxOut written in concat order along M),
    #    aliased C == postact_out with mismatched concat, and K=0 parity
    smod = linear_act_mod("silu", gated=False)
    res_tile = smod(A, B, tuned=False, concat_layout=("mAuxOut",))
    _, post_cat_f32 = gemm_act_ref(
        A.float(),
        B.float(),
        activation="silu",
        out_dtype=torch.float32,
        postact_dtype=torch.float32,
        concat_layout=("mAuxOut",),
    )
    _, post_cat_bf16 = gemm_act_ref(
        A,
        B,
        activation="silu",
        out_dtype=torch.bfloat16,
        postact_dtype=torch.bfloat16,
        concat_layout=("mAuxOut",),
    )
    _assert_close_vs_fp32(res_tile["mAuxOut"], post_cat_f32, post_cat_bf16, eps=1e-3)

    # 3b. Aliased C == postact_out when only mAuxOut is concat (cold + warm _call_cache hit)
    A_zero = torch.zeros(128, 64, device=dev, dtype=torch.bfloat16)
    B_zero = torch.zeros(64, 256, device=dev, dtype=torch.bfloat16)
    C_rows = (
        torch.arange(128, device=dev, dtype=torch.bfloat16).view(128, 1).expand(128, 256).clone()
    )
    _, ref_alias_f32 = gemm_act_ref(
        A_zero.float(),
        B_zero.float(),
        C=C_rows.float(),
        activation="relu",
        out_dtype=torch.float32,
        postact_dtype=torch.float32,
        concat_layout=("mAuxOut",),
    )
    for _ in range(2):  # 1st cold, 2nd warm _call_cache hit
        buf_alias = C_rows.clone()
        _, out_alias = gemm_act(
            A_zero,
            B_zero,
            C=buf_alias,
            postact_out=buf_alias,
            store_preact=False,
            activation="relu",
            tuned=False,
            concat_layout=("mAuxOut",),
        )
        torch.testing.assert_close(out_alias.float(), ref_alias_f32, atol=0, rtol=0)

    # 3c. K == 0 gemm_act with concat_layout=("mAuxOut",) and ("out",) vs non-empty zero GEMM
    A_k0 = torch.empty(128, 0, device=dev, dtype=torch.bfloat16)
    B_k0 = torch.empty(0, 256, device=dev, dtype=torch.bfloat16)
    for cl in (("mAuxOut",), ("out",), ("out", "mAuxOut")):
        pre_k0, post_k0 = gemm_act(
            A_k0, B_k0, C=C_rows, activation="relu", tuned=False, concat_layout=cl
        )
        pre_nz, post_nz = gemm_act(
            A_zero, B_zero, C=C_rows, activation="relu", tuned=False, concat_layout=cl
        )
        pre_r, post_r = gemm_act_ref(
            A_zero.float(),
            B_zero.float(),
            C=C_rows.float(),
            activation="relu",
            out_dtype=torch.bfloat16,
            postact_dtype=torch.bfloat16,
            concat_layout=cl,
        )
        torch.testing.assert_close(pre_k0, pre_nz, atol=0, rtol=0)
        torch.testing.assert_close(post_k0, post_nz, atol=0, rtol=0)
        torch.testing.assert_close(pre_k0, pre_r, atol=0, rtol=0)
        torch.testing.assert_close(post_k0, post_r, atol=0, rtol=0)

    # 3d. Actual TileLoad concat + unpinned rectangular TileLoad under swap_ab=False and True
    from dataclasses import replace
    from quack.epilogue import gemm_epilogue
    from quack.gemm_interface import default_config

    @gemm_epilogue()
    def _add_tile_epi(acc, tile_in):
        return {"D": acc + tile_in}

    A_rect = torch.randn(2, 128, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)
    B_rect = (torch.randn(2, 256, 256, device=dev, dtype=torch.bfloat16) / math.sqrt(256)).mT
    T_rect = torch.randn(2, 128, 256, device=dev, dtype=torch.bfloat16)
    T_il = T_rect.unflatten(-2, (2, 64)).transpose(-3, -2).flatten(-3, -2)
    base_cfg = default_config(dev)
    for swap_ab in (False, True):
        cfg = replace(base_cfg, swap_ab=swap_ab)
        res_tl = _add_tile_epi(
            A_rect, B_rect, tile_in=T_rect, config=cfg, tuned=False, concat_layout=("tile_in",)
        )
        ref_tl_f32 = torch.bmm(A_rect.float(), B_rect.float()) + T_il.float()
        ref_tl_bf16 = (torch.bmm(A_rect, B_rect) + T_il).to(torch.bfloat16)
        _assert_close_vs_fp32(res_tl["D"], ref_tl_f32, ref_tl_bf16, eps=1e-3)

    # 3e. torch.compile trace-time synthetic autotuning on EpiMod with concat_layout
    @torch.compile(fullgraph=True)
    def run_compiled_concat(a_in, b_in, bias_in):
        return gmod(
            a_in,
            b_in,
            mRowVecBroadcast=bias_in,
            m_bins=(256, 512),
            tuned=True,
            concat_layout=("B", "mRowVecBroadcast"),
        )["mAuxOut"]

    post_comp = run_compiled_concat(A, B, bias)
    _assert_close_vs_fp32(post_comp, g_post_f32, g_post_bf16, eps=1e-3)

    # 4. Blockscaled GEMM + quantized output (SM100/110/120)
    if cap in (10, 11, 12) and get_compile_target_capacity()[0] >= 10:
        from quack.blockscaled.operand import BlockScaledFormat, BlockScaledOperand
        from quack.blockscaled.utils import blockscaled_quantize

        M_bs, N_bs, K_bs = 256, 256, 512
        a_hp = torch.randn(M_bs, K_bs, device=dev, dtype=torch.bfloat16) / math.sqrt(K_bs)
        w_hp = torch.randn(N_bs, K_bs, device=dev, dtype=torch.bfloat16) / math.sqrt(K_bs)
        qa, sfa = blockscaled_quantize(a_hp, "mxfp8_e4m3")
        qw, sfw = blockscaled_quantize(w_hp, "mxfp8_e4m3")
        fmt = BlockScaledFormat.from_name("mxfp8_e4m3")
        A_bs = BlockScaledOperand.from_parts(qa, sfa, fmt)
        B_bs = BlockScaledOperand.from_parts(qw, sfw, fmt).mT
        bias_bs = torch.randn(N_bs, device=dev, dtype=torch.bfloat16)

        # 4a. Blockscaled GEMM with concat on out/C/bias (SwiGLU bwd dW1)
        out_bs = gemm(A_bs, B_bs, bias=bias_bs, concat_layout=("out", "bias"), tuned=False)
        ref_bs_raw = (
            gemm_blockscaled_ref(A_bs, B_bs, out_dtype=torch.float32)
            + torch.stack(
                [bias_bs[: N_bs // 2].float(), bias_bs[N_bs // 2 :].float()], dim=-1
            ).flatten()
        )
        ref_bs = torch.cat([ref_bs_raw[::2], ref_bs_raw[1::2]], dim=0)
        _assert_close_vs_fp32(out_bs, ref_bs, ref_bs.to(torch.bfloat16), eps=2e-3)

        acc_bs = torch.randn(M_bs, N_bs, device=dev, dtype=torch.bfloat16)
        acc_init = acc_bs.clone()
        gemm_add_inplace(A_bs, B_bs, acc_bs, concat_layout=("C", "out"), tuned=False)
        ref_raw_nb = gemm_blockscaled_ref(A_bs, B_bs, out_dtype=torch.float32)
        ref_acc = acc_init.float() + torch.cat([ref_raw_nb[::2], ref_raw_nb[1::2]], dim=0)
        _assert_close_vs_fp32(acc_bs, ref_acc, ref_acc.to(torch.bfloat16), eps=2e-3)

        with pytest.raises(ValueError, match="blockscaled GEMM does not support concat_layout"):
            gemm(A_bs, B_bs, concat_layout=("B",), tuned=False)

        # 4b. Quantized output (SFD and transposed storage) with concat on B/bias (SwiGLU fwd)
        out_q = gemm(
            A, B, bias=bias, out_dtype="mxfp8_e4m3", concat_layout=("B", "bias"), tuned=False
        )
        out_q_dq = out_q.dequantize(torch.float32)
        ref_q_f32 = gemm_ref(
            A.float(),
            B.float(),
            bias=bias.float(),
            out_dtype=torch.float32,
            concat_layout=("B", "bias"),
        )
        ref_q_q, ref_q_sf = blockscaled_quantize(ref_q_f32.to(torch.bfloat16), "mxfp8_e4m3")
        ref_q_dq = BlockScaledOperand.from_parts(ref_q_q, ref_q_sf, fmt).dequantize(torch.float32)
        _assert_close_vs_fp32(out_q_dq, ref_q_f32, ref_q_dq, eps=2e-2)

        out_qt = gemm(
            A,
            B,
            out_dtype=QuantizedOut("mxfp8_e4m3", dim=-2, transposed=True),
            concat_layout=("B",),
            tuned=False,
        )
        out_qt_dq = out_qt.dequantize(torch.float32)
        ref_qt_f32 = gemm_ref(
            A.float(), B.float(), out_dtype=torch.float32, concat_layout=("B",)
        ).mT
        ref_qt_q, ref_qt_sf = blockscaled_quantize(
            ref_qt_f32.contiguous().to(torch.bfloat16), "mxfp8_e4m3"
        )
        ref_qt_dq = BlockScaledOperand.from_parts(ref_qt_q, ref_qt_sf, fmt).dequantize(
            torch.float32
        )
        _assert_close_vs_fp32(out_qt_dq, ref_qt_f32, ref_qt_dq, eps=2e-2)

        # Non-transposed column-direction SFDCol with concat B
        out_qc = gemm(
            A,
            B,
            out_dtype=QuantizedOut("mxfp8_e4m3", dim=-2),
            concat_layout=("B",),
            tuned=False,
        )
        out_qc_dq = out_qc.dequantize(torch.float32)
        _assert_close_vs_fp32(out_qc_dq, ref_qt_f32.mT, ref_qt_dq.mT, eps=2e-2)

        with pytest.raises(ValueError, match="quantized output does not support concat_layout"):
            gemm(A, B, out_dtype="mxfp8_e4m3", concat_layout=("out",), tuned=False)

        # 4c. gated_quant_mod with concat B (quantized SwiGLU postact from concat weight)
        qmod = gated_quant_mod("swiglu")
        A_gq = torch.randn(1, 256, 256, dtype=torch.bfloat16, device=dev) / math.sqrt(256)
        B_gq = (torch.randn(1, 512, 256, dtype=torch.bfloat16, device=dev) / math.sqrt(256)).mT
        qcfg = GemmConfig(tile_m=128, tile_n=256, cluster_m=1, cluster_n=1, device_capacity=cap)
        post_q = torch.empty(1, 256, 256, dtype=torch.float8_e4m3fn, device=dev)
        sf_q = torch.empty((1, 2, 2, 32, 4, 4), dtype=torch.float8_e8m0fnu, device=dev)
        qmod(
            A_gq,
            B_gq,
            out={"postact": post_q},
            store_d=False,
            postact_sf=sf_q,
            config=qcfg,
            tuned=False,
            concat_layout=("B",),
        )
        post_q_dq = BlockScaledOperand.from_parts(
            post_q.squeeze(0), sf_q.squeeze(0), fmt
        ).dequantize(torch.float32)
        _, gq_ref_f32 = gemm_act_ref(
            A_gq.squeeze(0).float(),
            B_gq.squeeze(0).float(),
            activation="swiglu",
            out_dtype=torch.float32,
            postact_dtype=torch.float32,
            concat_layout=("B",),
        )
        gq_ref_q, gq_ref_sf = blockscaled_quantize(gq_ref_f32.to(torch.bfloat16), "mxfp8_e4m3")
        gq_ref_dq = BlockScaledOperand.from_parts(gq_ref_q, gq_ref_sf, fmt).dequantize(
            torch.float32
        )
        _assert_close_vs_fp32(post_q_dq, gq_ref_f32, gq_ref_dq, eps=2e-2)

        with pytest.raises(ValueError, match="quantized epilogue output 'postact'"):
            qmod(
                A_gq,
                B_gq,
                out={"postact": post_q},
                store_d=False,
                postact_sf=sf_q,
                config=qcfg,
                tuned=False,
                concat_layout=("postact",),
            )


def test_per_cta_smem_capacity_and_stage_floor():
    """Each resident CTA pays its own 1 KB CUDA SMEM reserve, and _compute_stages
    trades initial epi_stage down to 1 before rejecting tight budgets (regression
    for ab_stage=0 on SM120 occupancy-2 large-M tiles)."""
    import cutlass
    from quack.cute_dsl_utils import per_cta_smem_capacity
    from quack.gemm import GemmDefaultSm90
    from quack.testing.trace import run_traced

    for physical_kb in (100, 164, 228):
        cap = (physical_kb - 1) * 1024
        assert per_cta_smem_capacity(cap, 1) == cap
        assert per_cta_smem_capacity(cap, 2) == (physical_kb // 2 - 1) * 1024
        assert per_cta_smem_capacity(cap, 4) == (physical_kb // 4 - 1) * 1024

    def _check_stages():
        # SM120 (99 KiB reported) occupancy=2 -> 49 KiB usable/CTA.
        # Tile (576, 16, 64) with 36,864 B A + 2,048 B B + 1,152 B aux = 40,064 B/stage:
        # initial epi_stage=4 leaves 39,936 B (< 1 AB stage); trading to epi_stage=3 fits ab_stage=1.
        epi_args = GemmDefaultSm90.EpilogueArguments()
        ab_stage, epi_stage, epi_c_stage = GemmDefaultSm90._compute_stages(
            cta_tile_shape_mnk=(576, 16, 64),
            a_dtype=cutlass.BFloat16,
            b_dtype=cutlass.BFloat16,
            d_dtype=cutlass.BFloat16,
            epi_tile=(64, 16),
            smem_capacity=99 * 1024,
            occupancy=2,
            epilogue_args=epi_args,
            a_bytes_per_stage_override=36864,
            ab_extra_bytes_per_stage=1152,
        )
        assert (ab_stage, epi_stage, epi_c_stage) == (1, 3, 0)

        # Impossible budget raises ValueError instead of producing ab_stage == 0.
        with pytest.raises(ValueError, match="cannot fit 1 AB stage"):
            GemmDefaultSm90._compute_stages(
                cta_tile_shape_mnk=(576, 16, 64),
                a_dtype=cutlass.BFloat16,
                b_dtype=cutlass.BFloat16,
                d_dtype=cutlass.BFloat16,
                epi_tile=(64, 16),
                smem_capacity=99 * 1024,
                occupancy=2,
                epilogue_args=epi_args,
                a_bytes_per_stage_override=48 * 1024,
                ab_extra_bytes_per_stage=0,
            )

    run_traced(_check_stages)
