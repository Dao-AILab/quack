# Copyright (c) 2026, QuACK team.
"""Rubin early-A smem release: unconditional on Rubin TMA mainloops.

Shared combined full barrier with a separate A-empty mbarrier array whose
commit is tcgen05.commit...sync_restrict::shared::read::mma::a. Enabled
automatically inside GemmSm100 whenever compiling for Rubin (sm_107) on
non-gather mainloops (no public flag).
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
from quack.gemm_config import GemmConfig
from quack.gemm_kernel.sm100 import GemmSm100

requires_rubin = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="Rubin (sm_107) early-A release",
)


def test_use_early_a_derivation(monkeypatch):
    """Early-A is derived internally inside GemmSm100 (no public flag): on for
    Rubin TMA mainloops, off on non-Rubin or gather_A."""
    assert not hasattr(GemmConfig, "early_a")
    monkeypatch.setattr(GemmSm100, "capacity_arch", (10, 7))
    op_plain = GemmSm100(cutlass.Float32, cutlass.BFloat16, (256, 256), (2, 1, 1))
    assert op_plain.use_early_a and op_plain.threads_per_cta == 256
    op_breuse = GemmSm100(cutlass.Float32, cutlass.Float8E4M3FN, (512, 256), (2, 1, 1), breuse=True)
    assert op_breuse.use_early_a
    op_splitk = GemmSm100(cutlass.Float32, cutlass.BFloat16, (256, 128), (2, 1, 1), split_k=2)
    assert op_splitk.use_early_a
    op_gather = GemmSm100(cutlass.Float32, cutlass.BFloat16, (256, 256), (2, 1, 1), gather_A=True)
    assert not op_gather.use_early_a

    for minor in (0, 3):
        monkeypatch.setattr(GemmSm100, "capacity_arch", (10, minor))
        op_sm100 = GemmSm100(cutlass.Float32, cutlass.BFloat16, (256, 256), (2, 1, 1))
        assert not op_sm100.use_early_a


@requires_rubin
def test_early_a_emits_sync_restrict_ptx(tmp_path):
    """Compiling a Rubin dense GEMM unconditionally emits the
    sync_restrict::shared::read::mma::a commit in PTX."""
    from quack.gemm import GemmDefaultSm100
    from quack.gemm_runtime.host import _compile_gemm_epi

    dsl = cutlass.base_dsl.BaseDSL._get_dsl()
    orig_keep, orig_dir = dsl.envar.keep_ptx, dsl.envar.dump_dir
    dsl.envar.keep_ptx = True
    dsl.envar.dump_dir = str(tmp_path)
    try:
        _compile_gemm_epi.__wrapped__(
            GemmDefaultSm100,
            device_capacity=(10, 7),
            a_dtype=cutlass.BFloat16,
            b_dtype=cutlass.BFloat16,
            d_dtype=cutlass.BFloat16,
            a_major="k",
            b_major="k",
            d_major="n",
            tile_shape_mn=(256, 128),
            cluster_shape_mnk=(2, 1, 1),
            pingpong=False,
            persistent=True,
            is_dynamic_persistent=True,
            varlen_m=False,
            gather_A=False,
            batched=False,
            b_kn=False,
            epi_keys=(),
        )
    finally:
        dsl.envar.keep_ptx = orig_keep
        dsl.envar.dump_dir = orig_dir
    ptx_files = list(tmp_path.glob("*.ptx"))
    assert ptx_files, "expected dumped PTX file"
    ptx = "\n".join(p.read_text() for p in ptx_files)
    assert "sync_restrict::shared::read::mma::a" in ptx


@requires_rubin
@pytest.mark.parametrize(
    "dtype,tile,cluster,m,n,k",
    [
        (torch.bfloat16, (256, 256), (2, 1), 1024, 512, 2048),
        (torch.bfloat16, (128, 64), (1, 2), 512, 384, 1024),
        (torch.float8_e4m3fn, (256, 128), (2, 2), 768, 400, 640),
        (torch.float16, (128, 128), (1, 1), 300, 200, 288),
    ],
)
def test_dense_early_a_numerics(dtype, tile, cluster, m, n, k):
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
        ),
    )
    torch.cuda.synchronize()
    ref = A.float() @ B.float().mT
    torch.testing.assert_close(D.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
@pytest.mark.parametrize(
    "fmt,tile,cluster,k",
    [("mxfp8_e4m3", (256, 256), (2, 1), 1024), ("nvfp4", (256, 128), (2, 2), 640)],
)
def test_blockscaled_early_a(fmt, tile, cluster, k):
    formats = {
        "mxfp8_e4m3": (cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
        "nvfp4": (cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16),
    }
    ab_dtype, sf_dtype, sf_vec_size = formats[fmt]
    m, n, l = 512, 384, 1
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
def test_early_a_small_tile_smem_budget():
    """Small tile with high ab_stage (50+) must account for a_empty reserved
    mbarriers without overflowing Rubin's 334848 B smem capacity."""
    torch.manual_seed(0)
    m, n, k = 256, 128, 512
    A = (torch.randn(m, k, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    B = (torch.randn(n, k, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    D = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    linear(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=64,
            tile_n=32,
            cluster_m=1,
            cluster_n=1,
            tile_k=64,
            pingpong=False,
            is_dynamic_persistent=True,
        ),
    )
    torch.cuda.synchronize()
    ref = A.float() @ B.float().mT
    torch.testing.assert_close(D.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
@pytest.mark.parametrize(
    "tile,cluster,m,n,k",
    [
        # Multi-wave persistent + ragged wave tails + CLC steals/fallback,
        # stressing all-CTA all-stage A-empty producer_tail across waves.
        ((256, 128), (2, 2), 4352, 2816, 512),
        ((256, 256), (4, 2), 5376, 4352, 640),
        ((256, 128), (2, 1), 512, 256, 0),  # K=0 empty mainloop tail
    ],
)
def test_early_a_multiwave_clc_tails_and_k0(tile, cluster, m, n, k):
    torch.manual_seed(3)
    if k == 0:
        A = torch.empty((m, 16), device="cuda", dtype=torch.float8_e4m3fn)[:, :0]
        B = torch.empty((n, 16), device="cuda", dtype=torch.float8_e4m3fn)[:, :0]
    else:
        scale = 1.0 / math.sqrt(k)
        A = (torch.randn(m, k, device="cuda") * scale).to(torch.float8_e4m3fn)
        B = (torch.randn(n, k, device="cuda") * scale).to(torch.float8_e4m3fn)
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
        ),
    )
    torch.cuda.synchronize()
    ref = A.float() @ B.float().mT
    if k == 0:
        assert (D == 0).all()
    else:
        torch.testing.assert_close(D.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@requires_rubin
def test_early_a_public_entrypoints_and_variants():
    import quack.gemm_interface as gi

    torch.manual_seed(0)
    m, n, k = 768, 400, 640
    A = (torch.randn(m, k, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    B = (torch.randn(k, n, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    C = torch.randn(m, n, dtype=torch.bfloat16, device="cuda") * 0.1
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1
    cfg = GemmConfig(tile_m=256, tile_n=128, cluster_m=2, cluster_n=2, device_capacity=10)
    ref_mm = A.float() @ B.float()
    tol = lambda r: dict(atol=r.abs().max().item() * 2**-6 + 1e-2, rtol=2e-2)

    out = gi.gemm(A, B, bias=bias, config=cfg)
    ref_b = ref_mm + bias.float()
    torch.testing.assert_close(out.float(), ref_b, **tol(ref_b))

    out_add = gi.gemm_add(A, B, C, alpha=1.25, beta=0.75, config=cfg)
    ref_add = 1.25 * ref_mm + 0.75 * C.float()
    torch.testing.assert_close(out_add.float(), ref_add, **tol(ref_add))

    pre, post = gi.gemm_act(A, B, bias=bias, activation="gelu_tanh_approx", config=cfg)
    ref_post = torch.nn.functional.gelu(ref_b, approximate="tanh")
    torch.testing.assert_close(pre.float(), ref_b, **tol(ref_b))
    torch.testing.assert_close(post.float(), ref_post, **tol(ref_post))

    # Exercise TMA mainloop variants: swap_ab, split_k, non-gather varlen_m, and varlen_k.
    cfg_swap = GemmConfig(
        tile_m=256, tile_n=128, cluster_m=2, cluster_n=1, device_capacity=10, swap_ab=True
    )
    out_swap = gi.gemm(A, B, config=cfg_swap)
    torch.testing.assert_close(out_swap.float(), ref_mm, **tol(ref_mm))

    cfg_sk = GemmConfig(
        tile_m=256, tile_n=128, cluster_m=2, cluster_n=1, device_capacity=10, split_k=2
    )
    out_sk = gi.gemm(A, B, config=cfg_sk)
    torch.testing.assert_close(out_sk.float(), ref_mm, **tol(ref_mm))

    cu_m = torch.tensor([0, 300, m], dtype=torch.int32, device="cuda")
    B_vm = (torch.randn(2, k, n, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    out_vm = gi.gemm(A, B_vm, cu_seqlens_m=cu_m, config=cfg)
    ref_vm = torch.cat(
        [A[:300].float() @ B_vm[0].float(), A[300:].float() @ B_vm[1].float()], dim=0
    )
    torch.testing.assert_close(out_vm.float(), ref_vm, **tol(ref_vm))

    cu_k = torch.tensor([0, 256, k], dtype=torch.int32, device="cuda")
    A_vk = (torch.randn(k, m, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn).mT
    B_vk = (torch.randn(k, n, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    out_vk = gi.gemm(A_vk, B_vk, cu_seqlens_k=cu_k, config=cfg)
    ref_vk = torch.stack(
        [
            A_vk[:, :256].float() @ B_vk[:256, :].float(),
            A_vk[:, 256:].float() @ B_vk[256:, :].float(),
        ],
        dim=0,
    )
    torch.testing.assert_close(out_vk.float(), ref_vk, **tol(ref_vk))
