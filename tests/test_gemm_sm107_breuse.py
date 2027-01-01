# Copyright (c) 2026, QuACK team.
"""Rubin B-collector keep/reuse (breuse): config contracts anywhere,
numerics on Rubin hardware.

Breuse doubles tile_m (256 1CTA / 512 2CTA, per-CTA M=256) and feeds each
B slab to a collector::b FILL->LASTUSE pair over two accumulator M-halves.
"""

import math

import pytest
import torch

import cutlass

from quack.blockscaled.utils import (
    blockscaled_gemm_reference,
    create_blockscaled_operand_tensor,
    create_blockscaled_scale_tensor,
)
from quack.epilogue.library import linear
from quack.gemm_config import (
    GemmConfig,
    blockscaled_config_ok,
    config_supports,
    cta_tile_shape_m,
    symmetric_config_valid,
)
from quack.gemm_kernel.sm100 import GemmSm100

requires_rubin = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="Rubin (sm_107) B-collector keep/reuse",
)


def _cfg(**kw):
    return GemmConfig(device_capacity=10, breuse=True, **kw)


def test_breuse_config_supports():
    ok = _cfg(tile_m=512, tile_n=256, cluster_m=2, cluster_n=1)
    assert config_supports(ok, device_capacity=10, device_minor=7)
    # Rubin-only: same config on B200/B300/Thor is rejected, never degraded.
    assert not config_supports(ok, device_capacity=10, device_minor=0)
    assert not config_supports(ok, device_capacity=10, device_minor=3)
    assert not config_supports(ok, device_capacity=11, device_minor=0)
    # 1CTA breuse tile256 allows odd and even cluster_m.
    assert config_supports(
        _cfg(tile_m=256, tile_n=128, cluster_m=1, cluster_n=1),
        device_capacity=10,
        device_minor=7,
    )
    assert config_supports(
        _cfg(tile_m=256, tile_n=128, cluster_m=2, cluster_n=2),
        device_capacity=10,
        device_minor=7,
    )
    # Rejected shapes/features.
    for bad in [
        _cfg(tile_m=512, tile_n=256, cluster_m=1, cluster_n=1),  # 2CTA needs even
        _cfg(tile_m=512, tile_n=512, cluster_m=2, cluster_n=1),  # tiler_N == inst_N
        _cfg(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1),
        _cfg(tile_m=512, tile_n=256, cluster_m=2, cluster_n=1, swap_ab=True),
        _cfg(tile_m=512, tile_n=256, cluster_m=2, cluster_n=1, split_k=2),
    ]:
        assert not config_supports(bad, device_capacity=10, device_minor=7)
    assert not config_supports(ok, device_capacity=10, device_minor=7, gather_A=True)
    assert not config_supports(ok, device_capacity=10, device_minor=7, varlen_m=True)
    assert not symmetric_config_valid(
        _cfg(tile_m=512, tile_n=256, cluster_m=2, cluster_n=2),
        device_capacity=10,
        device_minor=7,
    )


def test_breuse_blockscaled_config_ok():
    assert blockscaled_config_ok(
        _cfg(tile_m=512, tile_n=128, cluster_m=2, cluster_n=1), device_capacity=10, device_minor=7
    )
    assert blockscaled_config_ok(
        _cfg(tile_m=256, tile_n=64, cluster_m=1, cluster_n=4), device_capacity=10, device_minor=7
    )
    assert not blockscaled_config_ok(
        _cfg(tile_m=512, tile_n=128, cluster_m=2, cluster_n=1), device_capacity=10, device_minor=0
    )
    assert not blockscaled_config_ok(
        _cfg(tile_m=512, tile_n=128, cluster_m=8, cluster_n=1), device_capacity=10, device_minor=7
    )


def test_breuse_cta_tile_shape_m():
    # Per-CTA M is 256 for both breuse forms; tile256 breuse is 1CTA even
    # with even cluster_m (unlike the non-breuse tile256 2CTA default).
    assert cta_tile_shape_m(512, 2, 10, breuse=True) == 256
    assert cta_tile_shape_m(256, 2, 10, breuse=True) == 256
    assert cta_tile_shape_m(256, 2, 10) == 128


def test_breuse_host_gates_and_static_epi(monkeypatch):
    from types import SimpleNamespace

    from quack.epilogue import frontend
    from quack.gemm import GemmDefaultSm100
    from quack.gemm_runtime.host import _validate_rubin_flags

    for bad in ({"swap_ab": True}, {"has_ag": True}, {"split_k": 2}, {"transform_a": object()}):
        with pytest.raises(AssertionError, match="breuse"):
            _validate_rubin_flags((10, 7), breuse=True, **bad)
    quant_cls = SimpleNamespace(_epi_ops=(SimpleNamespace(name="mSFD", quant_output="D"),))
    with pytest.raises(AssertionError, match="breuse"):
        _validate_rubin_flags(
            (10, 7), GemmCls=quant_cls, epi_values={"mSFD": object()}, breuse=True
        )

    seen = {}
    monkeypatch.setattr(frontend, "get_device_capacity", lambda device: (10, 7))
    monkeypatch.setattr(
        frontend,
        "build_gemm_epi_plan",
        lambda *a, **kw: seen.update(kw) or SimpleNamespace(scheduler_uses_semaphore=False),
    )
    A = B = D = torch.empty(128, 128)
    epi = frontend.epilogue_from_class(GemmDefaultSm100)
    epi.plan(A, B, D, epi_args={}, config=_cfg(tile_m=512, tile_n=256, cluster_m=2, cluster_n=1))
    assert seen["breuse"]
    # Swapped and split-K tiles are rejected.
    for bad in ({"swap_ab": True}, {"split_k": 2}):
        with pytest.raises(ValueError, match="StaticEpi"):
            epi.plan(A, B, D, epi_args={}, config=GemmConfig(device_capacity=10, **bad))


def test_breuse_kernel_ctor_rejects():
    with pytest.raises(AssertionError, match="tile_m"):
        GemmSm100(cutlass.Float32, cutlass.Float8E4M3FN, (128, 128), (1, 1, 1), breuse=True)
    with pytest.raises(AssertionError, match="cluster_m must be even"):
        GemmSm100(cutlass.Float32, cutlass.Float8E4M3FN, (512, 128), (1, 1, 1), breuse=True)
    op = GemmSm100(cutlass.Float32, cutlass.Float8E4M3FN, (256, 128), (2, 2, 1), breuse=True)
    assert not op.use_2cta_instrs
    op = GemmSm100(cutlass.Float32, cutlass.Float8E4M3FN, (512, 128), (2, 1, 1), breuse=True)
    assert op.use_2cta_instrs


def test_breuse_autotune_menu_pruning_and_tuned_fn(monkeypatch):
    from quack.epilogue import frontend
    from quack.gemm_config import get_all_configs
    from quack.gemm_runtime import autotune as at

    breuse_cfgs = [c for c in get_all_configs() if c.breuse]
    assert breuse_cfgs, "SM100 config menu must include Rubin breuse candidates"
    assert any(c.tile_m == 512 and c.is_dynamic_persistent for c in breuse_cfgs)
    assert any(c.tile_m == 256 and c.cluster_m == 1 for c in breuse_cfgs)

    cfg = _cfg(tile_m=512, tile_n=256, cluster_m=2, cluster_n=1)
    # Pruned on non-Rubin devices.
    assert not at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=0,
        a_dtype=torch.float8_e4m3fn,
        b_dtype=torch.float8_e4m3fn,
    )
    assert not at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=3,
        a_dtype=torch.float8_e4m3fn,
        b_dtype=torch.float8_e4m3fn,
    )
    # Pruned on non-wide dtypes, mixed unpack, varlen_k, concat_layout, and ragged blockscaled K.
    assert at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=7,
        a_dtype=torch.float8_e4m3fn,
        b_dtype=torch.float8_e4m3fn,
    )
    assert not at.config_valid(
        cfg, device_capacity=10, device_minor=7, a_dtype=torch.bfloat16, b_dtype=torch.bfloat16
    )
    assert not at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=7,
        a_dtype=torch.float8_e4m3fn,
        b_dtype=torch.float8_e4m3fn,
        varlen_k=True,
    )
    assert not at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=7,
        a_dtype=torch.float8_e4m3fn,
        b_dtype=torch.float8_e4m3fn,
        concat_layout=True,
    )
    assert at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=7,
        blockscaled=True,
        a_dtype=torch.float8_e4m3fn,
        b_dtype=torch.float8_e4m3fn,
        k=512,
    )
    assert not at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=7,
        blockscaled=True,
        a_dtype=torch.float8_e4m3fn,
        b_dtype=torch.float8_e4m3fn,
        k=288,
    )
    assert at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=7,
        blockscaled=True,
        a_dtype=torch.float4_e2m1fn_x2,
        b_dtype=torch.float4_e2m1fn_x2,
        k=384,
    )
    assert not at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=7,
        blockscaled=True,
        a_dtype=torch.float4_e2m1fn_x2,
        b_dtype=torch.float4_e2m1fn_x2,
        k=320,
    )
    assert not at.config_valid(
        cfg,
        device_capacity=10,
        device_minor=7,
        blockscaled=True,
        a_dtype=torch.float8_e4m3fn,
        b_dtype=torch.float4_e2m1fn_x2,
        k=512,
    )

    # _make_tuned_fn must carry breuse from config to the kernel plan.
    class Planned(Exception):
        pass

    seen = {}

    def capture_plan(*args, **kwargs):
        seen.update(kwargs)
        raise Planned

    monkeypatch.setattr(frontend, "get_device_capacity", lambda dev: (10, 7))
    monkeypatch.setattr(frontend, "build_gemm_epi_plan", capture_plan)
    tuned_fn = at._make_tuned_fn(linear, ())
    A = torch.empty(128, 128, dtype=torch.float8_e4m3fn)
    B = torch.empty(128, 128, dtype=torch.float8_e4m3fn)
    D = torch.empty(128, 128, dtype=torch.bfloat16)
    cfg_flags = GemmConfig(
        tile_m=512,
        tile_n=256,
        cluster_m=2,
        cluster_n=1,
        device_capacity=10,
        breuse=True,
    )
    with pytest.raises(Planned):
        tuned_fn(A=A, B=B, D=D, config=cfg_flags)
    assert seen["breuse"] is True

    # select_valid_config must never fall back to a breuse config when dtypes are unknown.
    monkeypatch.setattr(at, "_get_device_capacity_const", lambda dev: (10, 7))
    monkeypatch.setattr(
        at,
        "_default_config_const",
        lambda dev: _cfg(tile_m=512, tile_n=256, cluster_m=2, cluster_n=1),
    )
    picked = at.select_valid_config(None, torch.device("cpu"), 256, 256)
    assert not picked.breuse


@requires_rubin
@pytest.mark.parametrize("tile,cluster", [((512, 192), (2, 1)), ((256, 128), (1, 1))])
def test_fp8_dense_breuse_mn_major(tile, cluster):
    torch.manual_seed(0)
    m, n, k = 768, 400, 640
    A = (torch.randn(k, m, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn).mT
    B = (torch.randn(k, n, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn).mT
    D = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    linear(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=tile[0],
            tile_n=tile[1],
            cluster_m=cluster[0],
            cluster_n=cluster[1],
            pingpong=False,
            is_dynamic_persistent=False,
            breuse=True,
        ),
    )
    torch.cuda.synchronize()
    ref = A.float() @ B.float().mT
    torch.testing.assert_close(D.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
@pytest.mark.parametrize(
    "tile,cluster,m,n,k",
    [
        # Exceed 212 SMs (106 2-CTA clusters) with ragged wave tails + CLC steals.
        ((512, 256), (2, 2), 6912, 4352, 512),  # 14x17=238 2CTA tiles (>2 waves, ragged)
        ((512, 128), (4, 2), 5376, 3200, 640),  # 11x25=275 2CTA tiles (>3 waves, ragged + fallback)
        ((256, 128), (2, 2), 4352, 2816, 512),  # 17x22=374 1CTA tiles (>2 waves, ragged + fallback)
    ],
)
def test_fp8_breuse_multiwave_clc_steals_and_tails(tile, cluster, m, n, k):
    torch.manual_seed(1)
    A = (torch.randn(m, k, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    B = (torch.randn(n, k, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    D = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    linear(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=tile[0],
            tile_n=tile[1],
            cluster_m=cluster[0],
            cluster_n=cluster[1],
            pingpong=False,
            is_dynamic_persistent=True,
            breuse=True,
        ),
    )
    torch.cuda.synchronize()
    ref = A.float() @ B.float().mT
    torch.testing.assert_close(D.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "nvfp4"])
def test_blockscaled_breuse_multiwave_clc_tails(fmt):
    formats = {
        "mxfp8_e4m3": (cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
        "nvfp4": (cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16),
    }
    ab_dtype, sf_dtype, sf_vec_size = formats[fmt]
    m, n, k, l = 5376, 3328, 512, 1  # ragged 11x13=143 2CTA tiles (>1.5 waves at c4x2)
    torch.manual_seed(2)
    a_ref, mA = create_blockscaled_operand_tensor(l, m, k, False, ab_dtype)
    b_ref, mB = create_blockscaled_operand_tensor(l, n, k, False, ab_dtype)
    _, mD = create_blockscaled_operand_tensor(l, m, n, False, cutlass.BFloat16, init="empty")
    sfa_ref, mSFA = create_blockscaled_scale_tensor(l, m, k, sf_vec_size, sf_dtype)
    sfb_ref, mSFB = create_blockscaled_scale_tensor(l, n, k, sf_vec_size, sf_dtype)
    linear(
        mA.permute(2, 0, 1),
        mB.permute(2, 0, 1).mT,
        out={"D": mD.permute(2, 0, 1)},
        config=GemmConfig(
            tile_m=512,
            tile_n=256,
            cluster_m=4,
            cluster_n=2,
            pingpong=False,
            is_dynamic_persistent=True,
            breuse=True,
        ),
        SFA=mSFA,
        SFB=mSFB,
        bs_format_a=fmt,
        bs_format_b=fmt,
    )
    torch.cuda.synchronize()
    ref = blockscaled_gemm_reference(a_ref, b_ref, sfa_ref, sfb_ref)
    torch.testing.assert_close(mD.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
@pytest.mark.parametrize(
    "cfg",
    [
        _cfg(tile_m=512, tile_n=256, cluster_m=2, cluster_n=1),
        _cfg(tile_m=256, tile_n=128, cluster_m=1, cluster_n=1),
    ],
)
def test_breuse_public_entrypoints_and_epilogues(cfg):
    import quack.gemm_interface as gi
    from quack.epilogue.library import dgelu_dbias_mod, dswiglu_mod, rms_fused

    torch.manual_seed(0)
    m, n, k = 768, 416, 640  # ragged vs tiles; n/2=208 is 16B-aligned for fp8 gated postact
    A = (torch.randn(m, k, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    B = (torch.randn(k, n, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    C = torch.randn(m, n, dtype=torch.bfloat16, device="cuda") * 0.1
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1
    ref_mm = A.float() @ B.float()
    tol = lambda r: dict(atol=r.abs().max().item() * 2**-6 + 1e-2, rtol=2e-2)

    out_b = gi.gemm(A, B, bias=bias, config=cfg)
    ref_b = ref_mm + bias.float()
    torch.testing.assert_close(out_b.float(), ref_b, **tol(ref_b))

    out_add = gi.gemm_add(A, B, C, alpha=1.5, beta=0.5, config=cfg)
    ref_add = 1.5 * ref_mm + 0.5 * C.float()
    torch.testing.assert_close(out_add.float(), ref_add, **tol(ref_add))

    pre, post = gi.gemm_act(A, B, bias=bias, activation="gelu_tanh_approx", config=cfg)
    ref_post = torch.nn.functional.gelu(ref_b, approximate="tanh")
    torch.testing.assert_close(pre.float(), ref_b, **tol(ref_b))
    torch.testing.assert_close(post.float(), ref_post, **tol(ref_post))

    pre_g, post_g = gi.gemm_gated(A, B, activation="swiglu", config=cfg)
    ref_g = torch.nn.functional.silu(ref_mm[:, 0::2]) * ref_mm[:, 1::2]
    torch.testing.assert_close(pre_g.float(), ref_mm, **tol(ref_mm))
    torch.testing.assert_close(post_g.float(), ref_g, **tol(ref_g))

    # Reduce sinks (RowVecReduce, ColVecReduce) and packed_cd under EPI_M=2 vs non-breuse.
    cfg_plain = GemmConfig(tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, device_capacity=10)
    res_db = dgelu_dbias_mod(A, B, preact=C, config=cfg)
    ref_db = dgelu_dbias_mod(A, B, preact=C, config=cfg_plain)
    for key in ref_db:
        torch.testing.assert_close(res_db[key].float(), ref_db[key].float(), atol=1e-4, rtol=1e-4)

    w = torch.randn(1, n, dtype=torch.bfloat16, device="cuda") * 0.5
    res_rms = rms_fused(A.unsqueeze(0), B.unsqueeze(0), config=cfg, weight=w)
    ref_rms = rms_fused(A.unsqueeze(0), B.unsqueeze(0), config=cfg_plain, weight=w)
    for key in ref_rms:
        torch.testing.assert_close(res_rms[key].float(), ref_rms[key].float(), atol=1e-4, rtol=1e-4)

    C_pk = torch.randn(m, 2 * n, dtype=torch.bfloat16, device="cuda") * 0.5
    res_ds = dswiglu_mod(A, B, preact=C_pk, config=cfg)
    ref_ds = dswiglu_mod(A, B, preact=C_pk, config=cfg_plain)
    for key in ref_ds:
        torch.testing.assert_close(res_ds[key].float(), ref_ds[key].float(), atol=1e-4, rtol=1e-4)


@requires_rubin
def test_breuse_tuned_sweep_and_mod_tuned(monkeypatch, tmp_path):
    """Real Autotuner sweep with breuse configs through both gemm_interface.gemm
    and an EpiMod with a reduce sink, verifying numerical accuracy."""
    import quack.gemm_interface as gi
    from quack.epilogue.library import dgelu_dbias_mod
    from quack.gemm_runtime import autotune as at

    monkeypatch.setenv("QUACK_AUTOTUNE_CACHE_DIR", str(tmp_path))
    sub_cfgs = [
        GemmConfig(tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, device_capacity=10),
        _cfg(tile_m=512, tile_n=256, cluster_m=2, cluster_n=1),
        _cfg(tile_m=256, tile_n=128, cluster_m=1, cluster_n=1),
    ]
    monkeypatch.setattr(at, "_config_space", lambda mod, dev, transform_a=None: list(sub_cfgs))
    monkeypatch.setattr(at, "_MOD_TUNERS", {})

    torch.manual_seed(0)
    m, n, k = 1024, 512, 512
    A = (torch.randn(m, k, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    B = (torch.randn(k, n, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    C = torch.randn(m, n, dtype=torch.bfloat16, device="cuda") * 0.5
    ref_mm = A.float() @ B.float()

    out = gi.gemm(A, B, tuned=True)
    torch.testing.assert_close(
        out.float(), ref_mm, atol=ref_mm.abs().max().item() * 2**-6 + 1e-2, rtol=2e-2
    )

    # Also exercise EpiMod tuned=True (_make_tuned_fn) with breuse configs + RowVecReduce sink.
    res_tuned = dgelu_dbias_mod(A, B, preact=C, tuned=True)
    ref_plain = dgelu_dbias_mod(A, B, preact=C, config=sub_cfgs[0])
    for key in ref_plain:
        torch.testing.assert_close(
            res_tuned[key].float(), ref_plain[key].float(), atol=1e-4, rtol=1e-4
        )


@requires_rubin
@pytest.mark.parametrize(
    "tile,cluster,m,n,k",
    [
        ((512, 256), (2, 1), 1024, 512, 1024),
        ((512, 128), (2, 1), 1024, 512, 1024),  # acc_stage=2 shape
        ((256, 128), (1, 1), 512, 384, 1024),
        ((256, 256), (2, 2), 512, 512, 512),
        ((512, 192), (4, 2), 768, 400, 640),  # ragged M/N/K + fallback cluster
        ((512, 256), (2, 1), 300, 200, 288),  # ragged, ends mid wide inst
    ],
)
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_fp8_dense_breuse(dtype, tile, cluster, m, n, k):
    torch.manual_seed(0)
    A = (torch.randn(m, k, device="cuda") / math.sqrt(k)).to(dtype)
    B = (torch.randn(n, k, device="cuda") / math.sqrt(k)).to(dtype)
    D = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    linear(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=tile[0],
            tile_n=tile[1],
            cluster_m=cluster[0],
            cluster_n=cluster[1],
            pingpong=False,
            is_dynamic_persistent=False,
            breuse=True,
        ),
    )
    torch.cuda.synchronize()
    ref = A.float() @ B.float().mT
    torch.testing.assert_close(D.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
@pytest.mark.parametrize(
    "fmt,tile,cluster,k",
    [
        ("mxfp8_e4m3", (512, 128), (2, 1), 512),
        ("mxfp8_e4m3", (512, 256), (2, 1), 320),  # one skipped all-pad pair in the last k-tile
        ("mxfp4", (256, 64), (1, 1), 512),
        ("nvfp4", (512, 256), (2, 1), 640),
        ("nvfp4", (512, 128), (4, 2), 512),
    ],
)
def test_blockscaled_breuse(fmt, tile, cluster, k):
    formats = {
        "mxfp8_e4m3": (cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
        "mxfp4": (cutlass.Float4E2M1FN, cutlass.Float8E8M0FNU, 32),
        "nvfp4": (cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16),
    }
    ab_dtype, sf_dtype, sf_vec_size = formats[fmt]
    m, n, l = 1024, 512, 1
    torch.manual_seed(0)
    a_ref, mA = create_blockscaled_operand_tensor(l, m, k, False, ab_dtype)
    b_ref, mB = create_blockscaled_operand_tensor(l, n, k, False, ab_dtype)
    _, mD = create_blockscaled_operand_tensor(l, m, n, False, cutlass.BFloat16, init="empty")
    sfa_ref, mSFA = create_blockscaled_scale_tensor(l, m, k, sf_vec_size, sf_dtype)
    sfb_ref, mSFB = create_blockscaled_scale_tensor(l, n, k, sf_vec_size, sf_dtype)
    linear(
        mA.permute(2, 0, 1),
        mB.permute(2, 0, 1).mT,
        out={"D": mD.permute(2, 0, 1)},
        config=GemmConfig(
            tile_m=tile[0],
            tile_n=tile[1],
            cluster_m=cluster[0],
            cluster_n=cluster[1],
            pingpong=False,
            is_dynamic_persistent=True,
            breuse=True,
        ),
        SFA=mSFA,
        SFB=mSFB,
        bs_format_a=fmt,
        bs_format_b=fmt,
    )
    torch.cuda.synchronize()
    ref = blockscaled_gemm_reference(a_ref, b_ref, sfa_ref, sfb_ref)
    torch.testing.assert_close(mD.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


def test_breuse_validation_gates_dtypes_shapes_and_sfd(monkeypatch):
    """Host/config gates reject invalid breuse dtypes, ragged/SymInt K, bad
    tile_n/tile_k, SFD quantized output, and concat_layout before compile."""
    from quack.epilogue.library import linear_act_mod
    from quack.gemm_config import GemmConfig, config_supports
    from quack.gemm_runtime import autotune as at_mod
    from quack.gemm_runtime import host as host_mod

    # tile_n must be 32..256 (step 32) and tile_k % 64 == 0
    bad_n16 = GemmConfig(tile_m=512, tile_n=16, cluster_m=2, cluster_n=1, breuse=True)
    bad_n48 = GemmConfig(tile_m=512, tile_n=48, cluster_m=2, cluster_n=1, breuse=True)
    bad_tk = GemmConfig(tile_m=256, tile_n=128, tile_k=96, cluster_m=1, cluster_n=1, breuse=True)
    good = GemmConfig(tile_m=256, tile_n=128, cluster_m=1, cluster_n=1, breuse=True)
    assert not config_supports(bad_n16, device_capacity=10, device_minor=7)
    assert not config_supports(bad_n48, device_capacity=10, device_minor=7)
    assert not config_supports(bad_tk, device_capacity=10, device_minor=7)
    assert config_supports(good, device_capacity=10, device_minor=7)

    # sfd_config_valid explicitly rejects breuse
    assert not at_mod.sfd_config_valid(good, device_capacity=10)
    assert not at_mod.sfd_config_valid(good, device_capacity=10, blockscaled=True)

    # _validate_rubin_flags rejects bf16 dense and mixed/unpack blockscaled breuse
    A_bf16 = torch.empty((256, 128), dtype=torch.bfloat16)
    B_bf16 = torch.empty((256, 128), dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="breuse dense requires fp8"):
        host_mod._validate_rubin_flags(
            (10, 7), A=A_bf16, B=B_bf16, tile_M=256, tile_N=128, breuse=True
        )
    A_fp8 = torch.empty((256, 128), dtype=torch.float8_e4m3fn)
    B_u8 = torch.empty((256, 128), dtype=torch.uint8)
    with pytest.raises(AssertionError, match="breuse blockscaled requires wide-K"):
        host_mod._validate_rubin_flags(
            (10, 7),
            A=A_fp8,
            B=B_u8,
            tile_M=256,
            tile_N=128,
            blockscaled=True,
            a_mma_dtype=cutlass.Float8E4M3FN,
            b_mma_dtype=cutlass.Float6E2M3FN,
            breuse=True,
        )

    # The planner passes dtypes and concat_layout to config_valid -> ValueError
    monkeypatch.setattr(at_mod, "get_device_capacity", lambda dev=None: (10, 7))
    mod = linear_act_mod("silu")

    def resolve(A, B, concat_layout=None):
        return at_mod.resolve_mod_config(
            mod,
            good,
            A,
            B,
            None,
            {},
            (),
            transform_a=None,
            transform_operands=None,
            split_k=None,
            concat_layout=concat_layout,
            add_to_output=False,
        )

    assert resolve(A_fp8, A_fp8.mT) is good
    with pytest.raises(ValueError, match="Invalid GemmConfig"):
        resolve(A_bf16, B_bf16.mT)
    with pytest.raises(ValueError, match="Invalid GemmConfig"):
        resolve(A_fp8, A_fp8.mT, concat_layout=("A",))

    # SymInt k must fail blockscaled breuse config_valid (cannot verify k % wide_inst_k == 0)
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    se = ShapeEnv()
    sym_k = se.create_unbacked_symint()
    assert not at_mod.config_valid(
        good,
        device_capacity=10,
        device_minor=7,
        k=sym_k,
        blockscaled=True,
        a_dtype=torch.float8_e4m3fn,
        b_dtype=torch.float8_e4m3fn,
    )


@requires_rubin
def test_breuse_batched_and_torch_compile():
    """Batched (L>1) dense breuse and torch.compile with breuse RowVecReduce sink."""
    from quack.epilogue.library import dgelu_dbias_mod
    from quack.gemm_config import GemmConfig

    torch.manual_seed(0)
    L, M, N, K = 3, 512, 256, 512
    A = (torch.randn(L, M, K, device="cuda") / math.sqrt(K)).to(torch.float8_e4m3fn)
    B = (torch.randn(L, N, K, device="cuda") / math.sqrt(K)).to(torch.float8_e4m3fn)
    D = torch.empty(L, M, N, dtype=torch.bfloat16, device="cuda")
    linear(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=512,
            tile_n=256,
            cluster_m=2,
            cluster_n=1,
            pingpong=False,
            is_dynamic_persistent=False,
            breuse=True,
        ),
    )
    torch.cuda.synchronize()
    ref = torch.bmm(A.float(), B.float().transpose(1, 2))
    torch.testing.assert_close(D.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)

    # torch.compile with explicit 1-CTA breuse (256, 128, (2, 1)) + RowVecReduce sink
    cfg = GemmConfig(
        tile_m=256,
        tile_n=128,
        cluster_m=2,
        cluster_n=1,
        device_capacity=10,
        is_dynamic_persistent=True,
        breuse=True,
    )
    A2 = (torch.randn(512, 512, device="cuda") / math.sqrt(512)).to(torch.float8_e4m3fn)
    B2 = (torch.randn(512, 256, device="cuda") / math.sqrt(512)).to(torch.float8_e4m3fn)
    C2 = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")

    def fn(a, b, c):
        r = dgelu_dbias_mod(a, b, preact=c, config=cfg)
        return r["D"], r["dbias"]

    eager_d, eager_db = fn(A2, B2, C2)
    comp_d, comp_db = torch.compile(fn, fullgraph=True, dynamic=False)(A2, B2, C2)
    torch.testing.assert_close(comp_d.float(), eager_d.float(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(comp_db.float(), eager_db.float(), atol=1e-3, rtol=1e-3)
