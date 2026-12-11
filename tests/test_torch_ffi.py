# Copyright (c) 2026, QuACK team.
"""Tests for quack.torch_ffi (generic C++ TORCH_LIBRARY -> TVM-FFI dispatch)."""

from __future__ import annotations

import glob
import os
from pathlib import Path
import tempfile
import warnings

import pytest
import torch
import torch.nn.functional as F

from quack.torch_ffi import (
    ArgSpec,
    _typed_cache_key,
    get_process_nonce,
    is_available,
    register_plan,
    try_launch,
)
from quack.rmsnorm import layernorm_fwd, rmsnorm, rmsnorm_fwd, rmsnorm_ref
from quack.softmax import Softmax, softmax

pytestmark = [
    pytest.mark.long_running,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not is_available(),
        reason="Requires CUDA GPU and quack C++ TVM-FFI bridge",
    ),
]


def _capture_op_names(fn, *args):
    """Trace fn with fullgraph=True and return target names in the FX graph."""
    seen: list[str] = []

    def spy_backend(gm, example_inputs):
        for n in gm.graph.nodes:
            if n.op == "call_function":
                seen.append(str(n.target))
        return gm

    c = torch.compile(fn, fullgraph=True, backend=spy_backend)
    c(*args)
    return seen


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("N", [199, 1024, 4096])
@pytest.mark.parametrize("with_residual", [False, True])
def test_rmsnorm_fwd_cpp_compile_parity(dtype, N, with_residual):
    torch.manual_seed(0)
    w = torch.randn(N, device="cuda", dtype=dtype)
    bias = torch.randn(N, device="cuda", dtype=dtype) if not with_residual else None

    def fn(x, w, bias, res):
        out, res_out, rstd = rmsnorm_fwd(
            x,
            weight=w,
            bias=bias,
            residual=res,
            eps=1e-6,
            store_rstd=True,
            weight_offset=0.5,
        )
        return out, res_out, rstd

    # Patch cache_size_limit instead of calling dynamo.reset() so cross-shape/dtype
    # cache bugs are never hidden across parametrizations.
    with torch._dynamo.config.patch(cache_size_limit=64):
        x0 = torch.randn(64, N, device="cuda", dtype=dtype)
        res0 = torch.randn(64, N, device="cuda", dtype=dtype) if with_residual else None
        torch._dynamo.mark_dynamic(x0, 0)
        torch._dynamo.mark_static(x0, 1)
        torch._dynamo.mark_static(w, 0)
        if bias is not None:
            torch._dynamo.mark_static(bias, 0)
        if res0 is not None:
            torch._dynamo.mark_dynamic(res0, 0)
            torch._dynamo.mark_static(res0, 1)
        ops_seen = _capture_op_names(fn, x0, w, bias, res0)
        assert any("quack_c.run_tvm_ffi_flat" in s for s in ops_seen), (
            f"Expected quack_c.run_tvm_ffi_flat op, got {ops_seen}"
        )

        c_fn = torch.compile(fn, fullgraph=True, options={"cpp_wrapper": True})

        atol = 1e-1 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 1e-4)
        rtol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)

        for idx, M in enumerate((64, 128, 1024)):
            x = torch.randn(M, N, device="cuda", dtype=dtype)
            res = torch.randn(M, N, device="cuda", dtype=dtype) if with_residual else None
            if idx == 0:
                torch._dynamo.mark_dynamic(x, 0)
                torch._dynamo.mark_static(x, 1)
                if res is not None:
                    torch._dynamo.mark_dynamic(res, 0)
                    torch._dynamo.mark_static(res, 1)

            out_c, res_c, rstd_c = c_fn(x, w, bias, res)
            out_e, res_e, rstd_e = fn(x, w, bias, res)
            torch.cuda.synchronize()

            assert (out_c - out_e).abs().max().item() == 0.0
            assert (rstd_c - rstd_e).abs().max().item() == 0.0
            if with_residual:
                assert (res_c - res_e).abs().max().item() == 0.0

            ref = rmsnorm_ref(x, w=w, bias=bias, residual=res, eps=1e-6, weight_offset=0.5)
            ref_out = ref[0] if with_residual else ref
            torch.testing.assert_close(out_c, ref_out, atol=atol, rtol=rtol)

        # Empty batch M=0 must be handled safely without launching a 0-grid kernel
        x_empty = torch.empty(0, N, device="cuda", dtype=dtype)
        res_empty = torch.empty(0, N, device="cuda", dtype=dtype) if with_residual else None
        out_0, _, rstd_0 = c_fn(x_empty, w, bias, res_empty)
        assert out_0.shape == (0, N) and rstd_0.shape == (0,)


def test_no_dynamo_reset_multiple_shapes_and_dtypes():
    """Calling one compiled rmsnorm_fwd across multiple dtypes, N values, and
    2D -> 3D per-head shapes (incl. odd H=3) WITHOUT dynamo.reset() stays bit-exact."""
    torch.manual_seed(12)
    c_fn = torch.compile(
        lambda x, w: rmsnorm_fwd(x, weight=w, store_rstd=True)[0],
        fullgraph=True,
        options={"cpp_wrapper": True},
    )
    cases = [
        ((32, 256), (256,), torch.bfloat16),
        ((64, 1024), (1024,), torch.bfloat16),
        ((48, 1024), (1024,), torch.float16),
        ((40, 199), (199,), torch.float32),
        ((16, 3, 256), (3, 256), torch.bfloat16),  # 3D per-head with odd H=3
    ]
    for x_shape, w_shape, dt in cases:
        x = torch.randn(*x_shape, device="cuda", dtype=dt)
        w = torch.randn(*w_shape, device="cuda", dtype=dt)
        y_c = c_fn(x, w)
        y_e = rmsnorm_fwd(x, weight=w, store_rstd=True)[0]
        torch.cuda.synchronize()
        assert (y_c - y_e).abs().max().item() == 0.0

    # Real nn.Module with two different static-N RMSNorms (hidden + QK-norm)
    class DualNormMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Parameter(torch.randn(1024, device="cuda", dtype=torch.bfloat16))
            self.w2 = torch.nn.Parameter(torch.randn(256, device="cuda", dtype=torch.bfloat16))

        def forward(self, x):
            y1 = rmsnorm_fwd(x, weight=self.w1)[0]
            y2 = rmsnorm_fwd(y1.view(x.shape[0] * 4, 256), weight=self.w2)[0]
            return y2.view_as(x)

    mod = DualNormMod()
    x_mod = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x_mod, 0)
    ops_dual = _capture_op_names(mod, x_mod)
    assert sum("quack_c.run_tvm_ffi_flat" in s for s in ops_dual) == 2, f"Got {ops_dual}"
    c_mod = torch.compile(mod, fullgraph=True, options={"cpp_wrapper": True})
    for M in (64, 256):
        xm = torch.randn(M, 1024, device="cuda", dtype=torch.bfloat16)
        if M == 64:
            torch._dynamo.mark_dynamic(xm, 0)
        assert (c_mod(xm) - mod(xm)).abs().max().item() == 0.0


def test_dynamic_symbolic_n_fullgraph_fallback():
    """With dynamic=True, fullgraph=True (both M and N symbolic), must cleanly
    fall back to opaque quack::_rmsnorm_fwd with zero graph breaks."""
    torch.manual_seed(11)

    def fn(x, w):
        return rmsnorm_fwd(x, weight=w, store_rstd=True)[0]

    c_fn = torch.compile(fn, dynamic=True, fullgraph=True, options={"cpp_wrapper": True})
    for M, N in ((64, 512), (128, 1024)):
        x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
        y = c_fn(x, w)
        y_ref = fn(x, w)
        torch.cuda.synchronize()
        assert (y - y_ref).abs().max().item() == 0.0


def test_rmsnorm_contiguous_misaligned_and_producer_stream_ordering():
    torch.manual_seed(1)
    M, N = 64, 1024

    # 1. CONTIGUOUS yet 2-byte misaligned views (where tensor.contiguous() is a no-op!)
    buf_x = torch.randn(M * N + 8, device="cuda", dtype=torch.bfloat16)
    buf_w = torch.randn(N + 8, device="cuda", dtype=torch.bfloat16)
    x_misaligned = buf_x[1 : M * N + 1].view(M, N)
    w_misaligned = buf_w[1 : N + 1]
    assert x_misaligned.is_contiguous() and (x_misaligned.data_ptr() % 16) != 0
    assert w_misaligned.is_contiguous() and (w_misaligned.data_ptr() % 16) != 0

    c_fn = torch.compile(
        lambda x, w: rmsnorm_fwd(x, weight=w, store_rstd=True)[0],
        fullgraph=True,
        options={"cpp_wrapper": True},
    )
    out_m = c_fn(x_misaligned, w_misaligned)
    out_m_ref = rmsnorm_fwd(x_misaligned, weight=w_misaligned, store_rstd=True)[0]
    torch.cuda.synchronize()
    assert (out_m - out_m_ref).abs().max().item() == 0.0

    # 2. Non-default stream test WITH asynchronous producer -> consumer dependency:
    # Fill x_prod with NaN on default stream, then burn + overwrite x_prod on s_alt
    # followed immediately by c_fn on s_alt. Wrong stream binding would read NaNs!
    w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    x_src = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    burn_a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    burn_b = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    x_prod = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()

    s_alt = torch.cuda.Stream()
    with torch.cuda.stream(s_alt):
        _ = burn_a @ burn_b
        _ = burn_a @ burn_b
        x_prod.copy_(x_src)
        out_alt = c_fn(x_prod, w)
    s_alt.synchronize()

    assert not torch.isnan(out_alt).any().item(), "Stream binding broken: read stale NaN!"
    out_ref = rmsnorm_fwd(x_src, weight=w, store_rstd=True)[0]
    torch.cuda.synchronize()
    assert (out_alt - out_ref).abs().max().item() == 0.0

    # 3. LayerNorm forward via generic C++ bridge
    x_ln = torch.randn(128, N, device="cuda", dtype=torch.bfloat16)
    w_ln = torch.randn(N, device="cuda", dtype=torch.float32)
    b_ln = torch.randn(N, device="cuda", dtype=torch.float32)
    torch._dynamo.mark_dynamic(x_ln, 0)
    c_ln = torch.compile(
        lambda x, w, b: layernorm_fwd(x, w, b, eps=1e-5),
        fullgraph=True,
        options={"cpp_wrapper": True},
    )
    out_ln = c_ln(x_ln, w_ln, b_ln)
    ref_ln = F.layer_norm(x_ln.float(), (N,), w_ln, b_ln, eps=1e-5).to(torch.bfloat16)
    torch.testing.assert_close(out_ln, ref_ln, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_softmax_fwd_bwd_cpp_compile_parity(dtype):
    torch.manual_seed(2)
    N = 2048
    c_sm = torch.compile(softmax, fullgraph=True, options={"cpp_wrapper": True})

    atol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    rtol = 1e-2 if dtype == torch.bfloat16 else 1e-4

    for idx, M in enumerate((64, 512)):
        x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        if idx == 0:
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_static(x, 1)
        x_ref = x.detach().float().requires_grad_(True)
        dy = torch.randn(M, N, device="cuda", dtype=dtype)

        y = c_sm(x)
        y.backward(dy)

        y_ref = F.softmax(x_ref, dim=-1)
        y_ref.backward(dy.float())

        torch.testing.assert_close(y, y_ref.to(dtype), atol=atol, rtol=rtol)
        torch.testing.assert_close(x.grad, x_ref.grad.to(dtype), atol=atol, rtol=rtol)


def test_gemm_static_tuple_via_generic_run_tvm_ffi():
    """Verify CuTe-DSL GEMM (with nested static TupleParams) dispatches cleanly
    through the single generic quack_c::run_tvm_ffi op under cpp_wrapper=True."""
    from quack.cute_dsl_utils import get_device_capacity
    from quack.gemm_config import default_config
    from quack.gemm_default_epi import (
        GemmDefaultSm80,
        GemmDefaultSm90,
        GemmDefaultSm100,
        GemmDefaultSm120,
    )
    from quack.gemm_runtime.host import build_gemm_epi_plan, run_gemm_epi_plan

    torch.manual_seed(3)
    dev = torch.device("cuda", 0)
    cap = get_device_capacity(dev)
    GemmCls = {
        8: GemmDefaultSm80,
        9: GemmDefaultSm90,
        10: GemmDefaultSm100,
        11: GemmDefaultSm100,
        12: GemmDefaultSm120,
    }[cap[0]]
    cfg = default_config(dev)

    N, K = 1536, 2048
    A0 = torch.randn(128, K, device=dev, dtype=torch.bfloat16) * 0.05
    B = torch.randn(K, N, device=dev, dtype=torch.bfloat16) * 0.05
    D0 = torch.empty(128, N, device=dev, dtype=torch.bfloat16)
    plan = build_gemm_epi_plan(
        GemmCls,
        cap,
        A0,
        B,
        D0,
        None,
        epi_values={},
        tile_M=cfg.tile_m,
        tile_N=cfg.tile_n,
        cluster_M=cfg.cluster_m,
        cluster_N=cfg.cluster_n,
        pingpong=cfg.pingpong,
        persistent=True,
        b_kn=True,
    )
    recipe = (
        ArgSpec.tensor_in(0, req_align=16),
        ArgSpec.tensor_in(1, req_align=16),
        ArgSpec.tensor_out(0),
        ArgSpec.none(),
        ArgSpec.tuple_const(tuple(None for _ in GemmCls.EpilogueArguments._fields)),
        ArgSpec.tuple_const(tuple(plan.scheduler_static)),
        ArgSpec.none(),
        ArgSpec.none(),
        ArgSpec.none(),
    )
    plan_id, nonce = register_plan(plan.compiled_fn, recipe, cache_key=("test_gemm_generic", cap))

    def gemm_fn(A, B):
        D = torch.empty(A.shape[0], B.shape[1], device=A.device, dtype=A.dtype)
        torch.ops.quack_c.run_tvm_ffi(plan_id, nonce, [A, B], [D], [], [])
        return D

    c_gemm = torch.compile(gemm_fn, fullgraph=True, options={"cpp_wrapper": True})
    for idx, M in enumerate((128, 256, 1024)):
        A = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.05
        if idx == 0:
            torch._dynamo.mark_dynamic(A, 0)
        D_c = c_gemm(A, B)
        D_e = torch.empty_like(D_c)
        run_gemm_epi_plan(plan, A, B, D_e, None, {})
        D_ref = (A.float() @ B.float()).to(torch.bfloat16)
        torch.cuda.synchronize()
        assert (D_c - D_e).abs().max().item() == 0.0
        torch.testing.assert_close(D_c, D_ref, atol=5e-2, rtol=2e-2)


def test_autograd_version_bump_on_inplace_overwrite():
    """Overwriting a tensor saved for backward via quack_c::run_tvm_ffi bumps its
    version counter so autograd detects the mutation."""
    from cutlass import Float32

    N = 256
    x = torch.randn(32, N, device="cuda", dtype=torch.float32, requires_grad=True)
    y = x * x
    z = (y * y).sum()
    compiled = Softmax.compile(Float32, Float32, N)
    plan_id, nonce = register_plan(
        compiled,
        (ArgSpec.tensor_in(0, req_align=16), ArgSpec.tensor_out(0)),
        cache_key=("test_ver_bump", N),
    )
    with torch.no_grad():
        torch.ops.quack_c.run_tvm_ffi(plan_id, nonce, [x.detach()], [y], [], [])
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        z.backward()


def test_codegen_no_python_fallback(monkeypatch):
    """Verify emitted cpp_wrapper .main.cpp for quack_c::run_tvm_ffi contains
    zero PyObject_CallObject / custom_op_wrapper calls."""
    torch.manual_seed(4)
    N = 1024
    x = torch.randn(128, N, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, device="cuda", dtype=torch.bfloat16)

    def fn(x, w):
        return rmsnorm_fwd(x, weight=w, store_rstd=True)[0]

    with tempfile.TemporaryDirectory() as tmp_cache:
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", tmp_cache)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_static(x, 1)
        torch._dynamo.mark_static(w, 0)
        c_fn = torch.compile(fn, fullgraph=True, options={"cpp_wrapper": True})
        y = c_fn(x, w)
        y_ref = fn(x, w)
        torch.cuda.synchronize()
        assert (y - y_ref).abs().max().item() == 0.0

        cpp_files = glob.glob(os.path.join(tmp_cache, "**", "*.main.cpp"), recursive=True)
        assert cpp_files, f"Expected emitted .main.cpp in {tmp_cache}"
        matched = [p for p in cpp_files if "quack_c::run_tvm_ffi_flat" in open(p).read()]
        assert matched, "Emitted .main.cpp did not contain quack_c::run_tvm_ffi_flat"
        src = open(matched[0]).read()
        assert "PyObject_CallObject" not in src
        assert "custom_op_wrapper" not in src


def test_aoti_export_rmsnorm_in_process_dynamic():
    """In-process AOTInductor export/reload of generic quack_c::run_tvm_ffi with dynamic M."""
    from cutlass import BFloat16
    from quack.rmsnorm import _compile_rmsnorm_fwd

    torch.manual_seed(5)
    N = 1024
    x = torch.randn(128, N, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    compiled = _compile_rmsnorm_fwd(
        BFloat16, BFloat16, None, BFloat16, None, None, N, True, False, False, False
    )
    recipe = (
        ArgSpec.tensor_in(0, req_align=16),
        ArgSpec.tensor_in(1, req_align=16),
        ArgSpec.none(),
        ArgSpec.none(),
        ArgSpec.tensor_out(0),
        ArgSpec.none(),
        ArgSpec.tensor_out(1),
        ArgSpec.none(),
        ArgSpec.float_scalar(0),
    )
    plan_id, nonce = register_plan(compiled, recipe, cache_key=("test_aoti_generic", N))

    class RmsMod(torch.nn.Module):
        def forward(self, x, w):
            out = torch.empty_like(x)
            rstd = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
            torch.ops.quack_c.run_tvm_ffi(plan_id, nonce, [x, w], [out, rstd], [1e-6], [])
            return out

    m = RmsMod()
    dim_m = torch.export.Dim("M", min=1, max=8192)
    ep = torch.export.export(m, (x, w), dynamic_shapes=({0: dim_m}, None))
    with tempfile.TemporaryDirectory() as tmpd:
        pt2_path = os.path.join(tmpd, "rmsnorm.pt2")
        pkg = torch._inductor.aoti_compile_and_package(ep, package_path=pt2_path)
        loaded = torch._inductor.aoti_load_package(pkg)
        for M in (64, 512, 2048):
            xm = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
            ym = loaded(xm, w)
            yref = rmsnorm_fwd(xm, weight=w, store_rstd=True)[0]
            torch.cuda.synchronize()
            assert (ym - yref).abs().max().item() == 0.0


def test_stale_nonce_rejected():
    from cutlass import BFloat16

    N = 512
    x = torch.randn(32, N, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    compiled = Softmax.compile(BFloat16, BFloat16, N)
    plan_id, nonce = register_plan(
        compiled,
        (ArgSpec.tensor_in(0, req_align=16), ArgSpec.tensor_out(0)),
        cache_key=("test_nonce_generic", N),
    )
    assert nonce == get_process_nonce()
    with pytest.raises(RuntimeError, match="stale cross-process plan_id"):
        torch.ops.quack_c.run_tvm_ffi(plan_id, nonce ^ 1, [x], [out], [], [])
    # Also verify stale nonce is rejected even on empty output tensor!
    x0 = torch.empty(0, N, device="cuda", dtype=torch.bfloat16)
    out0 = torch.empty_like(x0)
    with pytest.raises(RuntimeError, match="stale cross-process plan_id"):
        torch.ops.quack_c.run_tvm_ffi(plan_id, nonce ^ 1, [x0], [out0], [], [])


def test_input_output_alias_deduplicated_under_fullgraph():
    """Passing the same tensor as both read input and mutated output must deduplicate
    into ONE mutable slot so functionalization never clones only one side."""
    from cutlass import BFloat16

    torch.manual_seed(21)
    N = 512

    def inplace_softmax(x):
        out = x.clone()
        ok = try_launch(Softmax.compile, (BFloat16, BFloat16, N), (out, out), outs=(out,), div=8)
        assert ok
        return out

    x = torch.randn(32, N, device="cuda", dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.mark_static(x, 1)
    c_fn = torch.compile(inplace_softmax, fullgraph=True, options={"cpp_wrapper": True})
    y_c = c_fn(x)
    y_ref = F.softmax(x.float(), dim=-1).to(torch.bfloat16)
    torch.cuda.synchronize()
    torch.testing.assert_close(y_c, y_ref, atol=1e-2, rtol=1e-2)

    # Also verify padded+offset row-major misaligned view works via fresh stride-preserving copy
    full = torch.randn(64, N + 8, device="cuda", dtype=torch.bfloat16)
    x_pad_off = full[:, 1 : N + 1]
    assert not x_pad_off.is_contiguous() and (x_pad_off.data_ptr() % 16) != 0
    w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    c_rms = torch.compile(
        lambda t, w: rmsnorm_fwd(t, weight=w)[0], fullgraph=True, options={"cpp_wrapper": True}
    )
    y_po = c_rms(x_pad_off, w)
    y_po_ref = rmsnorm_fwd(x_pad_off, weight=w)[0]
    torch.cuda.synchronize()
    assert (y_po - y_po_ref).abs().max().item() == 0.0

    # Verify @cute_op asserts matching parameter names, kinds, and defaults for cpp= plan
    from quack.dsl import cute_op

    with pytest.raises(ValueError, match="must match op signature"):

        @cute_op("quack::_test_bad_sig", mutates_args=("out",), cpp=lambda a, b: None)
        def _bad(x: torch.Tensor, out: torch.Tensor) -> None:
            pass

    with pytest.raises(ValueError, match="must match op signature"):

        @cute_op(
            "quack::_test_bad_default", mutates_args=("out",), cpp=lambda x, out, eps=2e-6: None
        )
        def _bad_default(x: torch.Tensor, out: torch.Tensor, eps: float = 1e-6) -> None:
            pass

    # Verify misaligned broadcast read (stride 0, ptr % 16 == 2) cleanly falls back & matches eager
    base = torch.randn(1025, device="cuda", dtype=torch.float16)
    x_bcast = base[1:].expand(64, 1024)
    assert x_bcast.stride() == (0, 1) and (x_bcast.data_ptr() % 16) != 0
    c_sm = torch.compile(softmax, fullgraph=True, options={"cpp_wrapper": True})
    y_bcast = c_sm(x_bcast)
    y_bcast_ref = softmax(x_bcast)
    torch.cuda.synchronize()
    assert (y_bcast - y_bcast_ref).abs().max().item() == 0.0

    # Verify typed compile-key distinctness (bool vs int vs float, +0.0 vs -0.0)
    assert _typed_cache_key((True,)) != _typed_cache_key((1,))
    assert _typed_cache_key((1,)) != _typed_cache_key((1.0,))
    assert _typed_cache_key((0.0,)) != _typed_cache_key((-0.0,))


def test_variadic_list_codegen_and_validation_guards(monkeypatch):
    """Verify: (1) variadic quack_c::run_tvm_ffi emits zero-Python C++ on PT 2.15,
    (2) static tuple keys distinguish bool/int/float and +0.0/-0.0,
    (3) req_align=256 and misaligned output tensors are rejected."""
    from cutlass import BFloat16

    # Encoded static tuple cache keys never collide across types or signed zeros
    assert ArgSpec.tuple_const((True,)) != ArgSpec.tuple_const((1,))
    assert ArgSpec.tuple_const((1,)) != ArgSpec.tuple_const((1.0,))
    assert ArgSpec.tuple_const((0.0,)) != ArgSpec.tuple_const((-0.0,))
    assert (
        len({ArgSpec.tuple_const((True,)), ArgSpec.tuple_const((1,)), ArgSpec.tuple_const((1.0,))})
        == 3
    )

    # Invalid req_align rejected instead of silently masked to 0
    with pytest.raises(ValueError, match="Unsupported req_align"):
        ArgSpec.tensor_in(0, req_align=256)

    # Misaligned output tensor rejected in C++
    N = 512
    compiled = Softmax.compile(BFloat16, BFloat16, N)
    plan_id, nonce = register_plan(
        compiled,
        (ArgSpec.tensor_in(0, req_align=16), ArgSpec.tensor_out(0, req_align=16)),
        cache_key=("test_out_align_guard", N),
    )
    x = torch.randn(16, N, device="cuda", dtype=torch.bfloat16)
    bad_buf = torch.empty(16 * N + 8, device="cuda", dtype=torch.bfloat16)
    bad_out = bad_buf[1 : 16 * N + 1].view(16, N)
    with pytest.raises(RuntimeError, match="misaligned output tensor"):
        torch.ops.quack_c.run_tvm_ffi(plan_id, nonce, [x], [bad_out], [], [])

    # Variadic run_tvm_ffi zero-Python codegen check in fresh cache dir
    def fn_var(x):
        out = torch.empty_like(x)
        torch.ops.quack_c.run_tvm_ffi(plan_id, nonce, [x], [out], [], [])
        return out

    with tempfile.TemporaryDirectory() as tmp_cache:
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", tmp_cache)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_static(x, 1)
        c_var = torch.compile(fn_var, fullgraph=True, options={"cpp_wrapper": True})
        y_var = c_var(x)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            y_var, F.softmax(x.float(), dim=-1).to(torch.bfloat16), atol=1e-2, rtol=1e-2
        )
        cpp_files = glob.glob(os.path.join(tmp_cache, "**", "*.main.cpp"), recursive=True)
        matched = [p for p in cpp_files if "quack_c::run_tvm_ffi" in Path(p).read_text()]
        assert matched, f"Expected quack_c::run_tvm_ffi in emitted .main.cpp under {tmp_cache}"
        src = Path(matched[0]).read_text()
        assert "PyObject_CallObject" not in src
        assert "custom_op_wrapper" not in src

    # Default torch.export skips process-local quack_c bridge so exported graphs stay portable
    class NormMod(torch.nn.Module):
        def forward(self, x, w):
            return rmsnorm_fwd(x, weight=w)[0]

    w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    ep = torch.export.export(NormMod(), (x, w))
    exported_ops = [str(n.target) for n in ep.graph.nodes if n.op == "call_function"]
    assert not any("quack_c" in s for s in exported_ops), f"Export leaked quack_c: {exported_ops}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_softmax", [False, True])
def test_topk_fwd_bwd_cpp_compile_parity(dtype, use_softmax):
    """Verify topk_fwd & topk_bwd wired via @cute_op(..., cpp=...) emit quack_c::run_tvm_ffi_flat
    and match PyTorch torch.topk forward & backward numerically."""
    from quack.topk import topk, topk_fwd

    torch.manual_seed(31)
    N, k = 1024, 32
    x0 = torch.randn(32, N, device="cuda", dtype=dtype)
    torch._dynamo.mark_dynamic(x0, 0)
    torch._dynamo.mark_static(x0, 1)
    ops_seen = _capture_op_names(lambda t: topk_fwd(t, k, softmax=use_softmax)[0], x0)
    assert any("quack_c.run_tvm_ffi_flat" in s for s in ops_seen), f"Got {ops_seen}"

    c_topk = torch.compile(topk, fullgraph=True, options={"cpp_wrapper": True})
    atol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    rtol = 1e-2 if dtype == torch.bfloat16 else 5e-4

    for idx, M in enumerate((32, 199)):
        x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        if idx == 0:
            torch._dynamo.mark_dynamic(x, 0)
            torch._dynamo.mark_static(x, 1)
        x_eager = x.detach().clone().requires_grad_(True)
        dv = torch.randn(M, k, device="cuda", dtype=dtype)

        vals, idxs = c_topk(x, k, softmax=use_softmax)
        vals.backward(dv)

        vals_e, idxs_e = topk(x_eager, k, softmax=use_softmax)
        vals_e.backward(dv)
        torch.cuda.synchronize()

        # Bit-exact parity with eager QuACK
        assert (vals - vals_e).abs().max().item() == 0.0
        assert torch.equal(idxs, idxs_e)
        assert (x.grad - x_eager.grad).abs().max().item() == 0.0

        # Numerical parity against float32 reference (using idxs for bf16 tie-breaking)
        vals_ref, _ = torch.topk(x.detach().float(), k, dim=-1, largest=True, sorted=True)
        if use_softmax:
            vals_ref = torch.softmax(vals_ref, dim=-1)
            dot = (dv.float() * vals.float()).sum(dim=1, keepdim=True)
            grad_k = (vals.float() * (dv.float() - dot)).to(dtype)
        else:
            grad_k = dv
        dx_ref = torch.zeros_like(x)
        dx_ref.scatter_(1, idxs.long(), grad_k)
        torch.testing.assert_close(vals, vals_ref.to(dtype), atol=atol, rtol=rtol)
        torch.testing.assert_close(x.grad, dx_ref, atol=1e-3, rtol=1e-3)


def test_gemm_compile_call_cpp_dispatch_variants(monkeypatch):
    """Verify generic C++ dispatch through compile_call (kDynamicTuple + kStaticTuple)
    for gemm+bias, gemm_add (alpha/beta), gemm_act (postact), gemm_rms (sink),
    varlen_m, swap_ab, and 3D batched GEMM under fullgraph=True + cpp_wrapper=True."""
    from quack.gemm_config import GemmConfig
    from quack.gemm_interface import gemm, gemm_act, gemm_add, gemm_rms

    torch.manual_seed(42)
    N, K = 1024, 1024
    B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) * 0.05
    C = torch.randn(256, N, device="cuda", dtype=torch.bfloat16) * 0.05
    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.05
    A = torch.randn(256, K, device="cuda", dtype=torch.bfloat16) * 0.05

    # 1. Plain gemm + bias (dynamic M, static N/K) + zero-Python cpp_wrapper codegen check
    def fn_bias(a, b, bi):
        return gemm(a, b, bias=bi, tuned=False)

    torch._dynamo.mark_dynamic(A, 0)
    ops_bias = _capture_op_names(fn_bias, A, B, bias)
    assert any("quack_c.run_tvm_ffi" in s for s in ops_bias), f"Got {ops_bias}"
    with tempfile.TemporaryDirectory() as tmp_cache:
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", tmp_cache)
        c_bias = torch.compile(fn_bias, fullgraph=True, options={"cpp_wrapper": True})
        for M in (128, 256, 512):
            am = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.05
            if M == 128:
                torch._dynamo.mark_dynamic(am, 0)
            yc = c_bias(am, B, bias)
            ye = fn_bias(am, B, bias)
            yref = (am.float() @ B.float() + bias.float()).to(torch.bfloat16)
            torch.cuda.synchronize()
            assert (yc - ye).abs().max().item() == 0.0
            torch.testing.assert_close(yc, yref, atol=2e-2, rtol=2e-2)
        cpp_files = glob.glob(os.path.join(tmp_cache, "**", "*.main.cpp"), recursive=True)
        matched = [p for p in cpp_files if "quack_c::run_tvm_ffi" in Path(p).read_text()]
        assert matched, f"Expected quack_c::run_tvm_ffi in emitted .main.cpp under {tmp_cache}"
        src = Path(matched[0]).read_text()
        assert "PyObject_CallObject" not in src
        assert "custom_op_wrapper" not in src

    # 2. gemm_add with runtime alpha/beta floats inside kDynamicTuple
    def fn_add(a, b, c):
        return gemm_add(a, b, c, alpha=0.5, beta=0.25, tuned=False)

    ops_add = _capture_op_names(fn_add, A, B, C)
    assert any("quack_c.run_tvm_ffi" in s for s in ops_add), f"Got {ops_add}"
    c_add = torch.compile(fn_add, fullgraph=True, options={"cpp_wrapper": True})
    y_add_c = c_add(A, B, C)
    y_add_e = fn_add(A, B, C)
    y_add_ref = (0.5 * (A.float() @ B.float()) + 0.25 * C.float()).to(torch.bfloat16)
    torch.cuda.synchronize()
    assert (y_add_c - y_add_e).abs().max().item() == 0.0
    torch.testing.assert_close(y_add_c, y_add_ref, atol=2e-2, rtol=2e-2)

    # 3. gemm_act (epilogue auxiliary output tensor `postact` inside kDynamicTuple)
    def fn_act(a, b):
        return gemm_act(a, b, activation="silu", tuned=False)

    ops_act = _capture_op_names(fn_act, A, B)
    assert any("quack_c.run_tvm_ffi" in s for s in ops_act), f"Got {ops_act}"
    c_act = torch.compile(fn_act, fullgraph=True, options={"cpp_wrapper": True})
    pre_c, post_c = c_act(A, B)
    pre_e, post_e = fn_act(A, B)
    pre_ref = (A.float() @ B.float()).to(torch.bfloat16)
    post_ref = F.silu(A.float() @ B.float()).to(torch.bfloat16)
    torch.cuda.synchronize()
    assert (pre_c - pre_e).abs().max().item() == 0.0
    assert (post_c - post_e).abs().max().item() == 0.0
    torch.testing.assert_close(pre_c, pre_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(post_c, post_ref, atol=2e-2, rtol=2e-2)

    # 4. gemm_rms (fused reduce sink partial inside kDynamicTuple + Inductor-fused rsqrt finalizer)
    def fn_rms(a, b):
        return gemm_rms(a, b, tuned=False)

    ops_rms = _capture_op_names(fn_rms, A, B)
    assert any("quack_c.run_tvm_ffi" in s for s in ops_rms), f"Got {ops_rms}"
    c_rms = torch.compile(fn_rms, fullgraph=True, options={"cpp_wrapper": True})
    d_rms_c, rstd_c = c_rms(A, B)
    d_rms_e, rstd_e = fn_rms(A, B)
    ref_mm = A.float() @ B.float()
    rstd_ref = torch.rsqrt(ref_mm.square().mean(dim=-1) + 1e-6)
    torch.cuda.synchronize()
    assert (d_rms_c - d_rms_e).abs().max().item() == 0.0
    # Finalizer rsqrt is fused by Inductor Triton vs eager ATen (~1 fp32 ULP)
    torch.testing.assert_close(rstd_c, rstd_e, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rstd_c, rstd_ref, atol=2e-2, rtol=2e-2)

    # 5. varlen_m GEMM (cu_seqlens_m inside kDynamicTuple VarlenArguments)
    B_3d = torch.randn(2, K, N, device="cuda", dtype=torch.bfloat16) * 0.05
    cu = torch.tensor([0, 96, 256], device="cuda", dtype=torch.int32)

    def fn_varlen(a, b, cu_m):
        return gemm(a, b, cu_seqlens_m=cu_m, tuned=False)

    ops_vl = _capture_op_names(fn_varlen, A, B_3d, cu)
    assert any("quack_c.run_tvm_ffi" in s for s in ops_vl), f"Got {ops_vl}"
    c_vl = torch.compile(fn_varlen, fullgraph=True, options={"cpp_wrapper": True})
    y_vl_c = c_vl(A, B_3d, cu)
    y_vl_e = fn_varlen(A, B_3d, cu)
    y_vl_ref = torch.cat(
        [
            (A[:96].float() @ B_3d[0].float()).to(torch.bfloat16),
            (A[96:].float() @ B_3d[1].float()).to(torch.bfloat16),
        ],
        dim=0,
    )
    torch.cuda.synchronize()
    assert (y_vl_c - y_vl_e).abs().max().item() == 0.0
    torch.testing.assert_close(y_vl_c, y_vl_ref, atol=2e-2, rtol=2e-2)

    # 6. swap_ab=True with bias (zero-view SM90+ swap-at-trace)
    from quack.cute_dsl_utils import get_device_capacity

    cap = get_device_capacity(A.device)[0]
    swap_cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        swap_ab=True,
        pingpong=(cap == 9),
        is_dynamic_persistent=(cap >= 10),
        device_capacity=cap,
    )

    def fn_swap(a, b, bi):
        return gemm(a, b, bias=bi, config=swap_cfg, tuned=False)

    ops_swap = _capture_op_names(fn_swap, A, B, bias)
    assert any("quack_c.run_tvm_ffi" in s for s in ops_swap), f"Got {ops_swap}"
    c_swap = torch.compile(fn_swap, fullgraph=True, options={"cpp_wrapper": True})
    y_sw_c = c_swap(A, B, bias)
    y_sw_e = fn_swap(A, B, bias)
    y_sw_ref = (A.float() @ B.float() + bias.float()).to(torch.bfloat16)
    torch.cuda.synchronize()
    assert (y_sw_c - y_sw_e).abs().max().item() == 0.0
    torch.testing.assert_close(y_sw_c, y_sw_ref, atol=2e-2, rtol=2e-2)

    # 7. 3D batched GEMM
    from quack.gemm_config import default_config

    A_3d = torch.randn(3, 128, K, device="cuda", dtype=torch.bfloat16) * 0.05
    B_3d_b = torch.randn(3, K, N, device="cuda", dtype=torch.bfloat16) * 0.05
    batched_cfg = default_config(A_3d.device)

    def fn_batched(a, b):
        return gemm(a, b, config=batched_cfg, tuned=False)

    ops_3d = _capture_op_names(fn_batched, A_3d, B_3d_b)
    assert any("quack_c.run_tvm_ffi" in s for s in ops_3d), f"Got {ops_3d}"
    c_3d = torch.compile(fn_batched, fullgraph=True, options={"cpp_wrapper": True})
    y_3d_c = c_3d(A_3d, B_3d_b)
    y_3d_e = fn_batched(A_3d, B_3d_b)
    y_3d_ref = torch.bmm(A_3d.float(), B_3d_b.float()).to(torch.bfloat16)
    torch.cuda.synchronize()
    assert (y_3d_c - y_3d_e).abs().max().item() == 0.0
    torch.testing.assert_close(y_3d_c, y_3d_ref, atol=2e-2, rtol=2e-2)

    # 8. Exact compiled_fn identity with eager (catches dropped is_dynamic_persistent / tile_k / num_warps)
    from quack.gemm_interface import _DEFAULT_GEMM_MOD
    from quack.gemm_runtime.torch_op import _build_gemm_cpp_plan_cached, _cfg_to_tuple

    _DEFAULT_GEMM_MOD._call_cache.clear()
    _ = gemm(A, B, bias=bias, tuned=False)
    eager_plan = next(iter(_DEFAULT_GEMM_MOD._call_cache.values()))[0]
    cfg_eager = _DEFAULT_GEMM_MOD._default_cpp_config(A, B, None, {"bias": bias}, False, cap)
    cpp_res = _build_gemm_cpp_plan_cached(
        _DEFAULT_GEMM_MOD.semantic_digest,
        _DEFAULT_GEMM_MOD._module_locator(),
        A.device.index or 0,
        _cfg_to_tuple(cfg_eager),
        (2, "bfloat16", -1),
        (2, "bfloat16", -1),
        None,
        (2, "bfloat16", -1),
        (),
        (),
        (("bias", "row", "bfloat16", "tensor", 1, -1),),
        False,
        False,
    )
    assert cpp_res is not None
    assert cpp_res[1] is eager_plan.compiled_fn

    # 9. _SymmetricGemmMod must NOT misdispatch to _DefaultGemmMod (declines quack_c cleanly)
    from quack.gemm_interface import gemm_symmetric

    As = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    Bs = As.T.contiguous()

    def fn_sym(a, b):
        return gemm_symmetric(a, b)

    ops_sym = _capture_op_names(fn_sym, As, Bs)
    assert not any("quack_c" in s for s in ops_sym), (
        f"Symmetric GEMM leaked into quack_c: {ops_sym}"
    )
    c_sym = torch.compile(fn_sym, fullgraph=True)
    y_sym_c = c_sym(As, Bs)
    y_sym_e = fn_sym(As, Bs)
    torch.cuda.synchronize()
    assert (y_sym_c - y_sym_e).abs().max().item() == 0.0

    # 10. Importing softmax/topk must not pull in torch._dynamo or quack.torch_ffi
    import subprocess
    import sys

    probe = (
        "import sys, quack.softmax, quack.topk; "
        "assert 'torch._dynamo' not in sys.modules, 'torch._dynamo imported eagerly!'; "
        "assert 'quack.torch_ffi' not in sys.modules, 'quack.torch_ffi imported eagerly!'"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)

    # 11. Grad-enabled direct gemm with requires_grad=True declines quack_c (preserves autograd error)
    a_rg = A.detach().clone().requires_grad_(True)
    b_rg = B.detach().clone().requires_grad_(True)

    def fn_rg(a, b, bi):
        return gemm(a, b, bias=bi, tuned=False)

    ops_rg = _capture_op_names(fn_rg, a_rg, b_rg, bias)
    assert not any("quack_c" in s for s in ops_rg), (
        f"requires_grad gemm leaked into quack_c: {ops_rg}"
    )
    c_rg = torch.compile(fn_rg, fullgraph=True)
    # PyTorch's generated defaultBackward node records forward stack metadata and emits a
    # UserWarning when this intentional autograd error is raised during backward().
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Error detected in GeneratedBackwardFor_quack_gemm_epi_f_defaultBackward",
            category=UserWarning,
        )
        with pytest.raises(RuntimeError, match="does not support autograd|autograd"):
            c_rg(a_rg, b_rg, bias).sum().backward()

    # 12. Undersized caller sink with explicit config + default tuned=True declines quack_c & raises
    from quack.epilogue.library import sq_reduce_mod

    sq_mod = sq_reduce_mod()
    bad_sink = torch.empty((256, 1), device="cuda", dtype=torch.float32)

    def fn_bad_sink(a, b, s):
        return sq_mod(a, b, config=batched_cfg, tuned=True, mColVecReduce=s)["D"]

    captured_bs: list[str] = []

    def _cap_bs(gm, example_inputs):
        captured_bs.extend(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        return gm.forward

    c_bs = torch.compile(fn_bad_sink, backend=_cap_bs, fullgraph=True)
    with pytest.raises(ValueError, match="Invalid GemmConfig|mColVecReduce|shape"):
        c_bs(A, B, bad_sink)
    assert not any("quack_c" in s for s in captured_bs), f"Leaked into quack_c: {captured_bs}"

    # 13. varlen_m with dynamic B batch vs cu_seqlens_m rejects mismatch at runtime
    B_dyn = torch.randn(2, K, N, device="cuda", dtype=torch.bfloat16) * 0.05
    cu_dyn = torch.tensor([0, 96, 256], device="cuda", dtype=torch.int32)
    torch._dynamo.mark_dynamic(B_dyn, 0)
    torch._dynamo.mark_dynamic(cu_dyn, 0)
    c_vl_dyn = torch.compile(fn_varlen, fullgraph=True)
    _ = c_vl_dyn(A, B_dyn, cu_dyn)
    B_bad = torch.randn(1, K, N, device="cuda", dtype=torch.bfloat16) * 0.05
    with pytest.raises((RuntimeError, ValueError)):
        c_vl_dyn(A, B_bad, cu_dyn)


def _capture_nested_op_names(fn, *args):
    """Trace fn with fullgraph=True and return {subgraph_name: [op_targets]} for top-level
    and nested GraphModules (e.g. AutogradFunctionApply fwd_body_* / bwd_body_*)."""
    by_mod: dict[str, list[str]] = {}

    def spy_backend(gm, example_inputs):
        by_mod["root"] = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        for name, sub in gm.named_modules():
            if name and isinstance(sub, torch.fx.GraphModule):
                by_mod[name] = [str(n.target) for n in sub.graph.nodes if n.op == "call_function"]
        return gm

    torch.compile(fn, fullgraph=True, backend=spy_backend)(*args)
    return by_mod


def test_autocast_autograd_backward_no_dynamo_state_leak():
    """Regression test:
    1. Calling C++-bridged ops inside autograd.Function.backward with autocast under
       an outer autocast must not trigger Dynamo's UnknownPropertiesDuringBackwardTrace
       cleanup-hook leak, while forward still dispatches through ``quack_c``.
    2. An already-exited autocast block earlier in the graph must NOT cause a later
       context-free autograd.Function.backward to lose ``quack_c`` dispatch.
    3. Non-AMP ``linear_func`` still dispatches forward via ``quack_c`` (and backward
       via ``quack_c`` on SM100+ where dynamic_scheduler is semaphore-free).
    """
    from quack.cute_dsl_utils import get_device_capacity
    from quack.linear import linear_func
    from quack.softmax import softmax_bwd, softmax_fwd

    torch.manual_seed(77)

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

    class _PlainSoftmax(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            y = softmax_fwd(x)
            ctx.save_for_backward(y)
            return y

        @staticmethod
        def backward(ctx, dy):
            (y,) = ctx.saved_tensors
            return softmax_bwd(dy.contiguous(), y)

    # 1a. Active outer + inner autocast around softmax: no leak, fwd uses quack_c, bwd falls back
    x_sm = torch.randn(32, 256, device="cuda", dtype=torch.float32, requires_grad=True)

    def sm_body(t):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return _AutocastSoftmax.apply(t)

    sm_ops = _capture_nested_op_names(sm_body, x_sm)
    fwd_ops = [op for k, ops in sm_ops.items() if k.startswith("fwd_body") for op in ops]
    bwd_ops = [op for k, ops in sm_ops.items() if k.startswith("bwd_body") for op in ops]
    assert any("quack_c.run_tvm_ffi" in s for s in fwd_ops), f"fwd lost quack_c: {sm_ops}"
    assert any("quack._softmax_backward" in s for s in bwd_ops), f"expected bwd fallback: {sm_ops}"

    c_sm = torch.compile(sm_body, fullgraph=True)
    y_sm = c_sm(x_sm)
    dy_sm = torch.randn_like(y_sm)
    y_sm.backward(dy_sm)
    assert not torch.is_autocast_enabled("cuda")
    x_sm_ref = x_sm.detach().clone().requires_grad_(True)
    y_sm_ref = sm_body(x_sm_ref)
    y_sm_ref.backward(dy_sm)
    assert torch.equal(y_sm, y_sm_ref)
    assert torch.equal(x_sm.grad, x_sm_ref.grad)

    # 1b. linear_func under outer autocast: fwd uses quack_c, bwd falls back cleanly without leak
    x_lin = torch.randn(256, 512, device="cuda", dtype=torch.float32, requires_grad=True)
    w_lin = (torch.randn(512, 512, device="cuda", dtype=torch.float32) / 512**0.5).requires_grad_(
        True
    )

    def lin_body(a, b):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return linear_func(a, b, tuned=False)

    lin_ops = _capture_nested_op_names(lin_body, x_lin, w_lin)
    lin_fwd = [op for k, ops in lin_ops.items() if k.startswith("fwd_body") for op in ops]
    lin_bwd = [op for k, ops in lin_ops.items() if k.startswith("bwd_body") for op in ops]
    assert any("quack_c.run_tvm_ffi" in s for s in lin_fwd), f"linear fwd lost quack_c: {lin_ops}"
    assert any("quack.gemm_epi" in s for s in lin_bwd), f"expected linear bwd fallback: {lin_ops}"

    c_lin = torch.compile(lin_body, fullgraph=True)
    y_lin = c_lin(x_lin, w_lin)
    dy_lin = torch.randn_like(y_lin)
    y_lin.backward(dy_lin)
    assert not torch.is_autocast_enabled("cuda")
    x_lin_ref = x_lin.detach().clone().requires_grad_(True)
    w_lin_ref = w_lin.detach().clone().requires_grad_(True)
    y_lin_ref = lin_body(x_lin_ref, w_lin_ref)
    y_lin_ref.backward(dy_lin)
    torch.testing.assert_close(y_lin, y_lin_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x_lin.grad, x_lin_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(w_lin.grad, w_lin_ref.grad, atol=2e-2, rtol=2e-2)

    # 2. Already-exited autocast earlier in graph must NOT disable quack_c in a later plain bwd
    x_plain = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def after_exited_ac(t):
        with torch.amp.autocast("cuda", enabled=False):
            t = t * 1.0
        return _PlainSoftmax.apply(t)

    plain_ops = _capture_nested_op_names(after_exited_ac, x_plain)
    plain_fwd = [op for k, ops in plain_ops.items() if k.startswith("fwd_body") for op in ops]
    plain_bwd = [op for k, ops in plain_ops.items() if k.startswith("bwd_body") for op in ops]
    assert any("quack_c.run_tvm_ffi" in s for s in plain_fwd), (
        f"plain fwd lost quack_c: {plain_ops}"
    )
    assert any("quack_c.run_tvm_ffi" in s for s in plain_bwd), (
        f"plain bwd lost quack_c: {plain_ops}"
    )

    # 3. Non-AMP linear_func keeps quack_c in forward (and backward on SM100+ CLC scheduler)
    x_bf = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_bf = (torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) / 512**0.5).requires_grad_(
        True
    )
    noac_ops = _capture_nested_op_names(lambda a, b: linear_func(a, b, tuned=False), x_bf, w_bf)
    noac_fwd = [op for k, ops in noac_ops.items() if k.startswith("fwd_body") for op in ops]
    noac_bwd = [op for k, ops in noac_ops.items() if k.startswith("bwd_body") for op in ops]
    assert any("quack_c.run_tvm_ffi" in s for s in noac_fwd), (
        f"non-AMP fwd lost quack_c: {noac_ops}"
    )
    if get_device_capacity(x_bf.device)[0] >= 10:
        assert any("quack_c.run_tvm_ffi" in s for s in noac_bwd), (
            f"SM100+ non-AMP linear bwd lost quack_c: {noac_ops}"
        )


def test_rmsnorm_singleton_refined_sym_scalars_cpp_compile():
    """Regression test: singleton-refined SymFloat/SymInt scalars must materialize before
    @assume_constant_result and contiguous stride checks must not trip PyTorch's
    TensorVariable.stride SymInt AssertionError."""
    # 1. Varying weight_offset across calls marks it dynamic (SymFloat); `if weight_offset != 0.0`
    # narrows it to singleton 0.0 while leaving it a SymNodeVariable.
    torch._dynamo.reset()
    f1 = torch.compile(rmsnorm, fullgraph=True)
    x0 = torch.randn(1, 1024, device="cuda", dtype=torch.float16, requires_grad=True)
    w0 = torch.randn(1024, device="cuda", dtype=torch.float32, requires_grad=True)
    _ = f1(x0, w0, weight_offset=1.0)

    x = torch.randn(32, 1024, device="cuda", dtype=torch.float16, requires_grad=True)
    w = torch.randn(1024, device="cuda", dtype=torch.float32, requires_grad=True)
    res = torch.randn(32, 1024, device="cuda", dtype=torch.float16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    w_ref = w.detach().clone().requires_grad_()
    res_ref = res.detach().clone().requires_grad_()

    out, res_out = f1(x, w, residual=res, eps=1e-6, prenorm=True)
    out_ref, res_out_ref = rmsnorm_ref(x_ref, w_ref, residual=res_ref, eps=1e-6)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    out_ref.backward(grad_out)
    torch.testing.assert_close(out, out_ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(res_out, res_out_ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(res.grad, res_ref.grad, atol=1e-2, rtol=1e-3)

    # Also verify quack_c dispatch is preserved (not fallen back) under singleton-refined SymFloat
    torch._dynamo.reset()
    seen_ops: dict[str, list[str]] = {}

    def _spy(gm, example_inputs):
        seen_ops["root"] = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        for name, sub in gm.named_modules():
            if name and hasattr(sub, "graph"):
                seen_ops[name] = [str(n.target) for n in sub.graph.nodes if n.op == "call_function"]
        return gm.forward

    f_spy = torch.compile(rmsnorm, fullgraph=True, backend=_spy)
    _ = f_spy(x0.detach(), w0.detach(), weight_offset=1.0)
    seen_ops.clear()
    _ = f_spy(x.detach(), w.detach(), residual=res.detach(), eps=1e-6, prenorm=True)
    all_ops = [op for ops in seen_ops.values() for op in ops]
    assert any("quack_c.run_tvm_ffi" in s for s in all_ops), (
        f"Expected quack_c dispatch for singleton-refined weight_offset, got {seen_ops}"
    )

    # 2. Varying N across calls marks N dynamic (SymInt); residual.reshape narrows it to
    # singleton 1024, leaving a SymInt in TensorVariable.stride.
    torch._dynamo.reset()
    f2 = torch.compile(rmsnorm, fullgraph=True)
    _ = f2(
        torch.randn(32, 512, device="cuda", dtype=torch.float16),
        torch.randn(512, device="cuda", dtype=torch.float32),
    )
    x2 = torch.randn(32, 1024, device="cuda", dtype=torch.float16)
    w2 = torch.randn(1024, device="cuda", dtype=torch.float32)
    r2 = torch.randn(32, 1024, device="cuda", dtype=torch.float16)
    out2, res2 = f2(x2, w2, residual=r2, eps=1e-6, prenorm=True)
    out2_ref, res2_ref = rmsnorm_ref(x2, w2, residual=r2, eps=1e-6)
    torch.testing.assert_close(out2, out2_ref, atol=1e-2, rtol=1e-3)
    torch.testing.assert_close(res2, res2_ref, atol=1e-2, rtol=1e-3)


def test_softmax_bwd_smem_overflow_declines_cpp_compile(monkeypatch):
    """Regression test: tracing ``torch.compile(softmax)(x)`` with ``requires_grad=True``
    on a shape whose forward fits SMEM but whose backward exceeds per-CTA SMEM (e.g.
    SM120 99 KB at fp32 N=131072 or bf16/fp16 N=262144; SM110 at fp32 N=262144;
    SM90/SM100 at fp32 N=524288) must decline C++ lowering for backward without calling
    ``SoftmaxBackward.compile``, while keeping C++ dispatch for forward."""
    import importlib

    sm_mod = importlib.import_module("quack.softmax")
    topk_mod = importlib.import_module("quack.topk")
    SoftmaxBackward = sm_mod.SoftmaxBackward
    TopKBackward = topk_mod.TopKBackward
    from quack.torch_ffi import get_target_smem_info

    # Static SMEM-budget checks across arch families (SM120 99 KB / c8, SM110 227 KB / c8,
    # SM90 227 KB / c16), including non-power-of-two padding + scratch/barrier boundaries.
    assert Softmax.smem_bytes(32, 131072, 4, 12) <= 101376
    assert Softmax.smem_bytes(32, 262144, 4, 12) > 101376
    assert Softmax.smem_bytes(16, 262144, 8, 12) <= 101376
    assert Softmax.smem_bytes(32, 200703, 1, 12) == 100872 <= 101376
    assert Softmax.smem_bytes(32, 202751, 1, 12) == 101896 > 101376
    assert SoftmaxBackward.smem_bytes(32, 32, 65536, 4, 12) <= 101376
    assert SoftmaxBackward.smem_bytes(32, 32, 131072, 4, 12) > 101376
    assert SoftmaxBackward.smem_bytes(16, 16, 131072, 8, 12) <= 101376
    assert SoftmaxBackward.smem_bytes(16, 16, 262144, 8, 12) > 101376
    assert Softmax.smem_bytes(32, 262144, 4, 11) <= 232448
    assert SoftmaxBackward.smem_bytes(32, 32, 131072, 4, 11) <= 232448
    assert SoftmaxBackward.smem_bytes(32, 32, 262144, 4, 11) > 232448
    assert Softmax.smem_bytes(32, 524288, 4, 9) <= 232448
    assert SoftmaxBackward.smem_bytes(32, 32, 262144, 4, 9) <= 232448
    assert SoftmaxBackward.smem_bytes(32, 32, 524288, 4, 9) > 232448
    assert TopKBackward.smem_bytes(32, 32768, 4) > 101376

    dev_idx = torch.cuda.current_device()
    arch_major, _, smem_cap = get_target_smem_info(dev_idx)
    if smem_cap <= 0:
        pytest.skip("Unknown target SMEM capacity")
    N = None
    cand = 16384
    while cand <= 4 * 1024 * 1024:
        if (
            Softmax.smem_bytes(32, cand, 4, arch_major)
            <= smem_cap
            < SoftmaxBackward.smem_bytes(32, 32, cand, 4, arch_major)
        ):
            N = cand
            break
        cand *= 2
    if N is None:
        pytest.skip(f"No power-of-two fp32 fwd-fits/bwd-overflows witness for smem_cap={smem_cap}")

    # Direct cpp-plan rejection checks for oversized forward and standalone topk_bwd
    N_fwd_over = N * 2
    assert Softmax.smem_bytes(32, N_fwd_over, 4, arch_major) > smem_cap
    x_over = torch.empty((0, N_fwd_over), device="cuda", dtype=torch.float32)
    assert sm_mod._softmax_fwd_cpp(x_over, torch.empty_like(x_over)) is None
    assert (
        topk_mod._topk_bwd_cpp(
            torch.empty((0, 8), device="cuda", dtype=torch.float32),
            None,
            torch.empty((0, 8), device="cuda", dtype=torch.int32),
            8,
            False,
            x_over,
        )
        is None
    )

    def _forbid_bwd_compile(*args, **kwargs):
        raise AssertionError(
            f"SoftmaxBackward.compile should not be called for SMEM-overflowing N={N}: "
            f"args={args} kwargs={kwargs}"
        )

    monkeypatch.setattr(SoftmaxBackward, "compile", staticmethod(_forbid_bwd_compile))
    monkeypatch.setenv("QUACK_TORCH_FFI", "1")
    torch._dynamo.reset()

    torch.manual_seed(0)
    x = (0.1 * torch.randn(2, N, device="cuda", dtype=torch.float32)).requires_grad_(True)
    ops = _capture_nested_op_names(softmax, x)
    fwd_ops = [op for k, v in ops.items() if k.startswith("fwd_body") for op in v]
    bwd_ops = [op for k, v in ops.items() if k.startswith("bwd_body") for op in v]
    assert any("quack_c.run_tvm_ffi" in s for s in fwd_ops), (
        f"Expected quack_c dispatch for forward at N={N}, got {ops}"
    )
    assert any("quack._softmax_backward" in s for s in bwd_ops), (
        f"Expected Python op fallback for SMEM-overflowing backward at N={N}, got {ops}"
    )
    assert not any("quack_c.run_tvm_ffi" in s for s in bwd_ops), (
        f"Oversized backward leaked into quack_c at N={N}: {ops}"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        out = torch.compile(softmax, fullgraph=True)(x)
    bridge_warns = [
        str(w.message)
        for w in caught
        if issubclass(w.category, RuntimeWarning) and "quack:" in str(w.message)
    ]
    assert not bridge_warns, f"Unexpected bridge RuntimeWarnings during trace: {bridge_warns}"
    out_ref = F.softmax(x.detach(), dim=-1)
    # Outputs are O(1/N), so check scaled values and row sums (all-zeros would pass raw atol=1e-4).
    torch.testing.assert_close(out * N, out_ref * N, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(
        out.sum(dim=-1), torch.ones(2, device=x.device, dtype=torch.float32), atol=1e-4, rtol=1e-4
    )
