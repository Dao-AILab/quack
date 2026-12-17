"""Tests for the generic @gemm_epilogue mod autotuner (quack.gemm_runtime.autotune).

Small shapes, injected 2-3 config sweeps (monkeypatched _config_space) so the
suite stays fast; the full-space sweep is exercised by the llama block harness.
"""

import math
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

import quack.gemm_runtime.autotune as epi_autotune
from quack.autotuner import AutotuneConfig
from quack.cute_dsl_utils import get_device_capacity
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.library import linear_act_mod, rms_fused, rstd_swiglu_epi
from quack.gemm_config import GemmConfig
from quack.gemm_runtime.autotune import sink_arg_shapes, tuned_mod_gemm
from quack.operand_transform import a_transform


def _cap():
    return get_device_capacity(torch.device("cuda"))[0]


def _cfg(tile_m, tile_n, cluster_m=1, pingpong=False):
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        pingpong=pingpong,
        device_capacity=_cap(),
    )


@pytest.fixture()
def small_space(monkeypatch, tmp_path):
    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))  # hermetic disk cache
    cfgs = [_cfg(128, 128), _cfg(128, 256), _cfg(128, 192, pingpong=_cap() in (9, 12))]
    monkeypatch.setattr(epi_autotune, "_config_space", lambda mod, device, transform_a=None: cfgs)
    monkeypatch.setattr(epi_autotune, "_MOD_TUNERS", {})
    return cfgs


def _expect_fallback(oom):
    return pytest.warns(RuntimeWarning, match="autotuning fell back") if oom else nullcontext()


@pytest.fixture(params=[False, True], ids=["private", "clone_oom"])
def clone_oom(request, monkeypatch):
    def oom(*a, **kw):
        raise torch.OutOfMemoryError("private inputs")

    if request.param:
        monkeypatch.setattr("quack.autotuner.clone_l2_rotate_inputs", oom)
    return request.param


@pytest.mark.parametrize("api", ["linear", "gemm"])
def test_plain_gemm_accumulates_once(small_space, monkeypatch, clone_oom, api):
    from quack.gemm_interface import gemm, linear

    monkeypatch.setattr(linear, "_call_cache", {})
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a).mT
    storage = torch.randn(256, 272, device="cuda", dtype=torch.float32)
    out = storage[:, 8:-8]
    ref = storage.clone()
    ref[:, 8:-8] += a.float() @ b.float()
    with _expect_fallback(clone_oom):
        if api == "gemm":
            # C is out and beta=1 dispatches to add_to_output with no separate C operand.
            assert gemm(a, b, c=out, out=out, tuned=True) is out
        else:
            linear(a, b, c=out, out={"D": out}, tuned=True)
    torch.testing.assert_close(storage, ref, rtol=1e-4, atol=1e-4)
    (tuner,) = epi_autotune._MOD_TUNERS.values()
    assert len(tuner.cache) == 1
    assert bool(getattr(tuner, "configs_timings", {})) != clone_oom


def test_forced_dynamic_scheduler_only_drops_equivalent_tiles(small_space, monkeypatch):
    from quack.gemm_interface import gemm, linear

    # Keep one unpaired static tile and one dynamic-only tile. Dropping every
    # static config would lose legal candidates on architectures such as SM90.
    dynamic, unpaired, other = small_space
    static = replace(dynamic, is_dynamic_persistent=False)
    unpaired = replace(unpaired, is_dynamic_persistent=False)
    configs = [AutotuneConfig(config=c) for c in (static, unpaired, dynamic, other)]
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a).mT
    out = torch.empty_like(a)
    args = dict(A=a, B=b)
    for forced in (False, True):
        expected = configs[1:] if forced else configs
        assert (
            epi_autotune._prune_for_mod(linear, None, configs, args, dynamic_scheduler=forced)
            == expected
        )
        mod_configs = epi_autotune._prune_for_mod(
            _tuner_ident_epi, None, configs, args, dynamic_scheduler=forced
        )
        assert mod_configs == expected

    tuner = epi_autotune._get_tuner(linear, (), a.device)
    monkeypatch.setattr(tuner, "configs", configs)
    monkeypatch.setattr(linear, "_call_cache", {})
    gemm(a, b, out=out, dynamic_scheduler=True, split_k=1)
    assert set(tuner.configs_timings) | set(tuner.early_exits) == set(configs[1:])
    torch.testing.assert_close(out.float(), a.float() @ b.float(), atol=0.02, rtol=0.01)


def test_tuned_mod_gemm_matches_explicit(small_space, clone_oom):
    """Winner output is bitwise-equal to a public mod call at the same
    config; reduce sink buffers sized worst-case get sliced per config."""
    device = "cuda"
    torch.random.manual_seed(40)
    l, m, n, k = 2, 512, 1536, 736
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    weight = torch.randn((l, n), device=device, dtype=torch.float32)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    premult = torch.empty_like(D)
    shapes = sink_arg_shapes(rms_fused, m, n, l=l)
    assert shapes == {"sqsum": (l, m, (n + 127) // 128)}  # min tile_N in the space
    sqsum = torch.empty(shapes["sqsum"], device=device, dtype=torch.float32)

    args = dict(weight=weight, premult=premult, sqsum=sqsum)
    if not clone_oom:
        # A trace-time caller only wants a config. Even the winning config
        # must not launch on its original outputs or worst-case sink buffer.
        for buf in (D, premult, sqsum):
            buf.fill_(42)
        picked = tuned_mod_gemm(rms_fused, A, B.mT, D, epi_args=args, resolve_only=True)
        for buf in (D, premult, sqsum):
            torch.testing.assert_close(buf, torch.full_like(buf, 42))

    with _expect_fallback(clone_oom):
        res = tuned_mod_gemm(rms_fused, A, B.mT, D, epi_args=args)
    (choice,) = next(iter(epi_autotune._MOD_TUNERS.values())).cache.values()
    assert choice.kwargs["config"] == res.config
    if not clone_oom:
        assert res.config == picked
    n_tiles = (n + res.config.tile_n - 1) // res.config.tile_n
    assert res.sinks["sqsum"].shape == (l, m, n_tiles)

    D2 = torch.empty_like(D)
    premult2 = torch.empty_like(premult)
    sqsum2 = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)
    c = res.config
    rms_fused(A, B.mT, out={"D": D2, "premult": premult2}, config=c, weight=weight, sqsum=sqsum2)
    assert torch.equal(D, D2)
    assert torch.equal(premult, premult2)
    assert torch.equal(res.sinks["sqsum"], sqsum2)
    # And the math is right regardless of which config won.
    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    sq_ref = x.pow(2).unflatten(-1, (n_tiles, c.tile_n)).sum(-1)
    assert (res.sinks["sqsum"] - sq_ref).abs().max().item() < 1e-3 * sq_ref.abs().max().item()


def test_tuned_mod_gemm_cache_hit(small_space, monkeypatch):
    """A warm call must reuse the decision but read the new operand values."""
    device = "cuda"
    torch.random.manual_seed(41)
    l, m, n, k = 2, 384, 1024, 512
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16)
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    postact = torch.empty((l, m, n // 2), device=device, dtype=torch.bfloat16)
    rstd = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5

    def run():
        postact.fill_(float("nan"))
        result = tuned_mod_gemm(
            rstd_swiglu_epi, A, B.mT, D, epi_args=dict(rstd=rstd, postact=postact)
        )
        h = (A.float() @ B.float().mT) * rstd.unsqueeze(-1)
        ref = F.silu(h[..., 0::2]) * h[..., 1::2]
        torch.testing.assert_close(postact.float(), ref, atol=2e-2, rtol=2e-2)
        return result.config

    picked = run()
    (tuner,) = epi_autotune._MOD_TUNERS.values()
    assert len(tuner.cache) == 1
    monkeypatch.setattr(tuner, "_resolve_miss", lambda *a: pytest.fail("expected a memory hit"))
    rstd.mul_(0.5)
    assert run() == picked


def test_bucketed_tile_operand_layout(monkeypatch):
    import quack.gemm_runtime.torch_op as top
    from quack.epilogue.library import residual_epi

    a = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) / 16
    b = torch.randn(256, 384, device=a.device, dtype=a.dtype)
    res = torch.randn(128, 384, device=a.device, dtype=a.dtype)
    layouts = []

    def choose(*args, epi_args, **kwargs):
        tile = epi_args["res"]
        assert tile.shape == (129, 384)
        assert max(tile.stride()) * tile.element_size() % 16 == 0
        layouts.append(tile.stride(-1) == 1)
        return _cfg(128, 128), 1

    monkeypatch.setattr(top, "_COMPILE_TUNE_CACHE", {})
    monkeypatch.setattr(residual_epi, "_autotune_synthetic", choose)
    ref = a.float() @ b.float() + res.float()
    for r in (res, res.T.contiguous().T):
        d = residual_epi(a, b, res=r, m_bins=(129,))["D"]
        torch.testing.assert_close(d.float(), ref, atol=0.02, rtol=0.01)
    assert layouts == [True, False]


def test_bucketed_aux_layout(monkeypatch):
    import quack.gemm_runtime.torch_op as top
    from quack.gemm_interface import gemm_act

    mod = linear_act_mod("relu")
    layouts = []

    def choose(*args, epi_args, **kwargs):
        aux = epi_args["mAuxOut"]
        layouts.append(aux.stride(-1) == 1)
        assert max(aux.stride()) * aux.element_size() % 16 == 0
        return _cfg(128, 128), 1

    monkeypatch.setattr(top, "_COMPILE_TUNE_CACHE", {})
    monkeypatch.setattr(mod, "_autotune_synthetic", choose)
    a = torch.randn(65, 256, device="cuda", dtype=torch.bfloat16) / 16
    b = a.new_empty(256, 256).normal_()
    ref = (a.float() @ b.float()).relu()
    for buf in (a.new_empty(65, 256), a.new_empty(256, 72).T[:65]):
        _, y = gemm_act(a, b, activation="relu", postact_out=buf, m_bins=(65,))
        torch.testing.assert_close(y.float(), ref, atol=0.02, rtol=0.01)
    assert layouts == [True, False]


def test_concat_odd_bucket():
    from quack.gemm_interface import gemm_act

    a = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) / 16
    b = a.new_empty(256, 384).normal_()
    pre, post = gemm_act(a, b, activation="relu", concat_layout=("A",), m_bins=(129,))
    interleaved = torch.stack(a.chunk(2), dim=1).flatten(0, 1)
    ref = interleaved.float() @ b.float()
    torch.testing.assert_close(pre.float(), ref, atol=0.02, rtol=0.01)
    torch.testing.assert_close(post.float(), ref.relu(), atol=0.02, rtol=0.01)


def test_bucket_preserves_operand_geometry():
    from quack.epilogue.library import norm_gelu
    from quack.epilogue.rotary import rope_table_epi

    torch.manual_seed(12)
    a = torch.randn(120, 512, device="cuda", dtype=torch.bfloat16) / 16
    b = torch.randn(512, 704, device=a.device, dtype=a.dtype) / 16
    opts = dict(m_bins=(128,), split_k=2, tuned=True)
    # The bucket is square; the real call has unambiguous row/column vectors.
    r, w = torch.rand(1, 120, device=a.device), torch.rand(1, 128, device=a.device)
    y = norm_gelu(a, b[:, :128], rstd=r, weight=w, **opts)
    x = (a.float() @ b[:, :128].float()) * r.T * w
    torch.testing.assert_close(y["D"].float(), x, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(
        y["postact"].float(), F.gelu(x, approximate="tanh"), atol=1e-3, rtol=1e-2
    )

    # A rotary load has a tile port, but its physical width is 64, not 704.
    table = torch.zeros(120, 64, device=a.device)
    table[:, 1::2] = 1  # rotate every pair by 90 degrees
    bias = torch.randn(1, 704, device=a.device)
    d = rope_table_epi(a, b, cs=table, bias=bias, **opts)["D"]
    x = a.float() @ b.float() + bias
    ref = torch.stack((-x[:, 1::2], x[:, ::2]), -1).flatten(-2)
    torch.testing.assert_close(d.float(), ref, atol=1e-3, rtol=1e-2)


def test_prune_rules(small_space):
    """acc_pair mods on SM90 with half-width outputs keep tile_N % 16 == 0
    (including tile_N=208 via the 1-shuffle STS.32 store); a too-small caller
    sink buffer prunes the finer-tile configs."""
    if _cap() != 9:
        pytest.skip("prune-rule assertions are written for SM90")
    named = dict(
        A=torch.empty((384, 512), device="cuda", dtype=torch.bfloat16),
        B=torch.empty((512, 1024), device="cuda", dtype=torch.bfloat16),
    )
    confs = [AutotuneConfig(config=c) for c in small_space + [_cfg(128, 208)]]
    surv = epi_autotune._prune_for_mod(rstd_swiglu_epi, None, confs, named)
    assert all(c.kwargs["config"].tile_n % 16 == 0 for c in surv), [
        c.kwargs["config"].tile_n for c in surv
    ]
    assert any(c.kwargs["config"].tile_n == 208 for c in surv)
    # 8-bit gated postact needs 16 B TMA rows (tile_N % 32 == 0), so tile_N=208 is pruned.
    fp8_postact = torch.empty((384, 512), device="cuda", dtype=torch.float8_e4m3fn)
    surv_fp8 = epi_autotune._prune_for_mod(
        rstd_swiglu_epi, None, confs, named | dict(postact=fp8_postact)
    )
    assert all(c.kwargs["config"].tile_n % 32 == 0 for c in surv_fp8), [
        c.kwargs["config"].tile_n for c in surv_fp8
    ]
    # sink-buffer capacity rule: a buffer sized for tile_N=256 (4 tiles) drops
    # the 128/192-tile configs.
    small_buf = torch.empty((384, 4), device="cuda", dtype=torch.float32)
    surv2 = epi_autotune._prune_for_mod(rms_fused, None, confs, named | dict(sqsum=small_buf))
    assert {c.kwargs["config"].tile_n for c in surv2} == {256}


def test_mod_digest_in_disk_key(small_space):
    """The disk-cache directory hash includes the mod digest via key=; two
    mods with different fn bodies must not share tuning files."""
    t1 = epi_autotune._get_tuner(rms_fused, ("weight",), torch.device("cuda"))
    t2 = epi_autotune._get_tuner(rstd_swiglu_epi, ("rstd",), torch.device("cuda"))
    assert rms_fused.semantic_digest != rstd_swiglu_epi.semantic_digest
    assert t1.fn.__name__ != t2.fn.__name__
    assert "mod_digest" in t1.keys


@gemm_epilogue()
def _tuner_ident_epi(acc):
    return {"D": acc}


@pytest.mark.parametrize("kind", ["plain", "mod", "bucket"])
def test_tuning_oom_reuses_local_plan(kind, small_space, monkeypatch, tmp_path):
    """Eager and bucketed calls both reuse the heuristic without publishing it."""
    import quack.autotuner as at
    import quack.gemm_interface as gi
    import quack.gemm_runtime.torch_op as top

    monkeypatch.setattr(gi.linear, "_call_cache", {})
    monkeypatch.setattr(_tuner_ident_epi, "_call_cache", {})
    monkeypatch.setattr(top, "_COMPILE_TUNE_CACHE", {})
    monkeypatch.setattr(at, "pick_l2_rotate_count", lambda *a, **kw: 1)
    attempts = []

    def oom(*args, **kwargs):
        attempts.append(1)
        raise torch.OutOfMemoryError("private inputs")

    monkeypatch.setattr(at, "clone_l2_rotate_inputs", oom)
    a = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    b = torch.randn(256, 384, device="cuda", dtype=torch.bfloat16) * 0.1
    ref = a.float() @ b.float()

    def check():
        if kind == "mod":
            out = _tuner_ident_epi(a, b, tuned=True)["D"]
        else:
            out = gi.gemm(a, b, tuned=True, m_bins=(128, 256) if kind == "bucket" else None)
        torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.01)

    with pytest.warns(RuntimeWarning, match="autotuning fell back"):
        check()
    if kind == "bucket":
        assert top._COMPILE_TUNE_CACHE
    else:
        mod = _tuner_ident_epi if kind == "mod" else gi.linear
        assert mod._call_cache
    a.mul_(2)
    ref = a.float() @ b.float()
    check()
    assert attempts == [1] and not list(tmp_path.rglob("*.autotune.json"))


@a_transform(vec_size=2)
def _tuner_halve_a(x):
    return x * 0.5


def test_tuned_value_transform(small_space):
    """A value transform tunes through the generic path: the transform digest
    keys the tuner and the winner computes (0.5 * A) @ B^T."""
    if _cap() != 9:
        pytest.skip("A transforms are SM90 RS-mainloop only")
    device = "cuda"
    torch.random.manual_seed(42)
    m, n, k = 256, 512, 256
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16)
    D = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    tuned_mod_gemm(_tuner_ident_epi, A, B.mT, D, epi_args={}, transform_a=_tuner_halve_a)
    ref = (0.5 * A.float()) @ B.float().t()
    assert (D.float() - ref).abs().max().item() < 2e-2 * ref.abs().max().item()
    key = next(iter(epi_autotune._MOD_TUNERS))
    assert _tuner_halve_a.semantic_digest in key


def test_tuned_w4_transform(small_space, clone_oom):
    """A layout-owning transform tunes: config_ok prunes pingpong, the blob
    crosses as B, and the winner matches the dequant reference."""
    if _cap() not in (9, 12):
        pytest.skip("W4 transforms require SM90 or SM120")
    from quack.operand_transform.formats import W4_FORMATS

    device = "cuda"
    torch.random.manual_seed(43)
    fmt = W4_FORMATS["int4"]
    # At K=4096 the W4 heuristic suggests split-K, but this mod tuner only
    # launches unsplit plans. Its cached config must describe the real plan.
    n, k, m = 128, 4096, 16
    w = torch.randn(n, k, device=device, dtype=torch.float32) * 0.05
    q, sf = fmt.quantize_reference(w)
    blob, sfb = fmt.prepare(q, sf)
    wd = fmt.dequant_reference(q, sf)
    act = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    D = torch.empty(m, n, device=device, dtype=torch.bfloat16)
    with _expect_fallback(clone_oom):
        res = tuned_mod_gemm(
            _tuner_ident_epi, act, blob, D, epi_args={}, transform_a="int4", transform_sf=sfb
        )
    (choice,) = next(iter(epi_autotune._MOD_TUNERS.values())).cache.values()
    assert choice.kwargs["config"] == res.config
    assert res.config.split_k == res.plan.split_k == 1
    assert not res.config.pingpong  # config_ok pruned the pingpong candidate
    ref = act.float() @ wd.float().t()
    assert (D.float() - ref).abs().max().item() < 2e-2 * ref.abs().max().item()


def test_tuned_mod_tma_gather_space_and_prune():
    """SM100/SM110 mod autotuning keeps use_tma_gather=True iff gather_A is active."""
    cap = _cap()
    if cap not in (10, 11):
        pytest.skip("TMA gather4 is SM100/SM110 only")
    mod = linear_act_mod("swiglu", gated=True)
    space = epi_autotune._config_space(mod, torch.device("cuda"))
    assert any(c.use_tma_gather for c in space)
    assert any(not c.use_tma_gather for c in space)

    confs = [AutotuneConfig(config=c) for c in space]
    A = torch.empty((128, 256), device="cuda", dtype=torch.bfloat16)
    B = torch.empty((2, 256, 512), device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 128, 256], device="cuda", dtype=torch.int32)
    A_idx = torch.arange(256, device="cuda", dtype=torch.int32) % 128

    surv_no_gather = epi_autotune._prune_for_mod(
        mod, None, confs, dict(A=A, B=B, cu_seqlens_m=cu, A_idx=None)
    )
    assert surv_no_gather
    assert all(not c.kwargs["config"].use_tma_gather for c in surv_no_gather)

    surv_gather = epi_autotune._prune_for_mod(
        mod, None, confs, dict(A=A, B=B, cu_seqlens_m=cu, A_idx=A_idx)
    )
    assert any(c.kwargs["config"].use_tma_gather for c in surv_gather)
    assert any(not c.kwargs["config"].use_tma_gather for c in surv_gather)


def test_tuned_mod_forwards_use_tma_gather(monkeypatch, tmp_path):
    """tuned_mod_gemm forwards use_tma_gather=True to mod._gemm and matches fp32 SwiGLU ref."""
    cap = _cap()
    if cap not in (10, 11):
        pytest.skip("TMA gather4 is SM100/SM110 only")
    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    tma_cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=True,
        device_capacity=cap,
        use_tma_gather=True,
    )
    monkeypatch.setattr(
        epi_autotune, "_config_space", lambda mod, device, transform_a=None: [tma_cfg]
    )
    monkeypatch.setattr(epi_autotune, "_MOD_TUNERS", {})

    mod = linear_act_mod("swiglu", gated=True)
    seen_tma_gather = []
    orig_gemm = mod._gemm

    def _spy_gemm(*args, **kwargs):
        seen_tma_gather.append(kwargs["config"].use_tma_gather)
        return orig_gemm(*args, **kwargs)

    monkeypatch.setattr(mod, "_gemm", _spy_gemm)

    device = "cuda"
    torch.random.manual_seed(44)
    lens = [150, 70]
    total_m, n, k = sum(lens), 256, 256
    cu = torch.tensor([0, lens[0], total_m], device=device, dtype=torch.int32)
    A_src = torch.randn((total_m + 1, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    A_src[0] = float("nan")  # poison ungathered row 0 to verify OOB ragged handling
    A_idx = torch.arange(1, total_m + 1, device=device, dtype=torch.int32)
    B = (torch.randn((len(lens), 2 * n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)).mT
    postact = torch.empty((total_m, n), device=device, dtype=torch.bfloat16)

    res = tuned_mod_gemm(
        mod,
        A_src,
        B,
        None,
        epi_args=dict(mAuxOut=postact),
        cu_seqlens_m=cu,
        A_idx=A_idx,
    )
    assert res.config.use_tma_gather is True
    assert seen_tma_gather and all(v is True for v in seen_tma_gather)

    refs = []
    for i in range(len(lens)):
        s, e = cu[i].item(), cu[i + 1].item()
        h = A_src[A_idx[s:e]].float() @ B[i].float()
        refs.append(F.silu(h[:, 0::2]) * h[:, 1::2])
    ref = torch.cat(refs, dim=0)
    torch.testing.assert_close(postact.float(), ref, atol=2e-2, rtol=2e-2)
