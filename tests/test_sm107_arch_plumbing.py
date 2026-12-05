# Copyright (c) 2026, QuACK team.
"""Minor-arch (Rubin sm_107) capacity plumbing: runs on any host.

Pins the host-side capacity, stage-budget, autotune-key, and cluster-cap
contracts that SM100-family GEMMs rely on.
"""

import pytest

from quack.cute_dsl_utils import (
    max_cluster_size,
    max_full_gpu_cluster_size,
    round_tmem_alloc_cols,
    smem_capacity_bytes,
    tmem_alloc_cols,
)
from quack.gemm_config import GemmConfig, blockscaled_config_ok, config_supports
from quack.gemm_sm100 import GemmSm100


@pytest.mark.parametrize(
    "capacity,smem_490,smem_491,tmem",
    [
        ((10, 0), 232448, 232448, 512),  # B200
        ((10, 3), 232448, 232448, 512),  # B300
        ((10, 7), 261120, 334848, 576),  # Rubin (capped at 256 KiB physical on DSL < 4.9.1)
        ((11, 0), 232448, 232448, 512),  # Thor (DSL may not chart sm_110 TMEM)
    ],
)
def test_capacities_are_minor_aware(monkeypatch, capacity, smem_490, smem_491, tmem):
    import cutlass

    monkeypatch.setattr(cutlass, "__version__", "4.9.0")
    assert smem_capacity_bytes(capacity) == smem_490
    assert tmem_alloc_cols(capacity) == tmem

    monkeypatch.setattr(cutlass, "__version__", "4.9.1")
    assert smem_capacity_bytes(capacity) == smem_491
    assert tmem_alloc_cols(capacity) == tmem


def test_smem_capacity_cutlass_3986_version_gate(monkeypatch):
    """Rubin SMEM is capped at 256 KiB physical (261120 B usable) on CuTeDSL < 4.9.1
    and unlocks 334848 B on >= 4.9.1 (NVIDIA/cutlass#3986)."""
    import cutlass

    for ver in ("4.8.1", "4.9.0", "4.9.0.dev3"):
        monkeypatch.setattr(cutlass, "__version__", ver)
        assert smem_capacity_bytes((10, 7)) == 256 * 1024 - 1024
        assert smem_capacity_bytes((10, 0)) == 232448
    for ver in ("4.9.1", "4.9.1.dev0", "4.9.2", "4.10.0", "5.0.0"):
        monkeypatch.setattr(cutlass, "__version__", ver)
        assert smem_capacity_bytes((10, 7)) == 334848
        assert smem_capacity_bytes((10, 0)) == 232448


def test_cluster_cap_stays_16_on_rubin_until_32b_masks():
    # Rubin hardware launches 32-CTA clusters, but multicast masks are
    # 16-bit; the cap must not lift ahead of .multicast::cluster::32b.
    assert max_cluster_size(10, 7) == 16
    assert max_cluster_size(10, 0) == 16
    assert max_cluster_size(11, 0) == 8
    assert max_cluster_size(12, 0) == 8
    assert max_cluster_size(9, 0) == 16
    assert max_cluster_size(8, 0) == 1
    assert max_full_gpu_cluster_size(10, 7) == 16
    assert max_full_gpu_cluster_size(11, 0) == 4


def test_config_supports_rejects_cluster_32_on_rubin():
    cfg = GemmConfig(tile_m=256, tile_n=256, cluster_m=8, cluster_n=4, device_capacity=10)
    assert not config_supports(cfg, device_capacity=10, device_minor=7)
    ok = GemmConfig(tile_m=256, tile_n=256, cluster_m=4, cluster_n=4, device_capacity=10)
    assert config_supports(ok, device_capacity=10, device_minor=7)
    assert blockscaled_config_ok(
        GemmConfig(tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, device_capacity=10),
        device_capacity=10,
        device_minor=7,
    )


@pytest.mark.parametrize(
    "legacy,acc_cols,sf_cols,tmem_cols,expected",
    [
        (1, 256, 16, 512, 1),  # SM100 blockscaled 256: overlap ping-pong
        (1, 256, 16, 576, 2),  # Rubin: true 2-stage acc + SF fits
        (1, 256, 64, 576, 2),  # boundary: exactly 576
        (1, 256, 65, 576, 1),  # SF too wide: stay 1
        (1, 512, 0, 576, 1),  # dense tile_n=512: 1024 > 576
        (2, 128, 16, 576, 2),  # already 2: unchanged
        (2, 192, 16, 512, 2),  # legacy 2 never downgraded
    ],
)
def test_num_acc_stage_upgrade(legacy, acc_cols, sf_cols, tmem_cols, expected):
    assert GemmSm100._num_acc_stage(legacy, acc_cols, sf_cols, tmem_cols) == expected


def test_reserved_mbar_bytes_bumps_above_1kb_only_when_needed():
    # Normal SM100/Rubin stage counts stay inside the legacy 1 KB reserved budget.
    assert GemmSm100._reserved_mbar_bytes(6, 2, 4, None) == 1024
    assert GemmSm100._reserved_mbar_bytes(9, 2, 4, None, early_a=True) == 1024
    # Large ab_stage on Rubin 334848 B smem (small tiles or early_a a_empty array)
    # pushes RESERVED past 1 KB and reserves a second 1 KB quantum.
    assert GemmSm100._reserved_mbar_bytes(52, 2, 4, None) == 2048
    assert GemmSm100._reserved_mbar_bytes(52, 2, 0, None, early_a=True) == 2048


def test_compute_stages_accounts_for_blockscaled_sf_alignment_padding(monkeypatch):
    """sSFA and sSFB are each 1024-aligned in SharedStorage; an odd ab_stage
    with 512 B SF stages incurs 1024 B of alignment padding (512 B between
    sSFA and sSFB + 512 B struct tail). When slack < 1024 B, ab_stage must step
    down from 9 to 8 instead of overflowing smem."""
    import cutlass
    import cutlass.cute as cute
    import quack.gemm_sm100 as sm100_mod
    from quack.gemm_base import EpiSmemBytes

    monkeypatch.setattr(sm100_mod.sm100_utils, "make_smem_layout_a", lambda *a, **kw: 16384)
    monkeypatch.setattr(sm100_mod.sm100_utils, "make_smem_layout_b", lambda *a, **kw: 16384)
    monkeypatch.setattr(sm100_mod.blockscaled_utils, "make_smem_layout_sfa", lambda *a, **kw: 512)
    monkeypatch.setattr(sm100_mod.blockscaled_utils, "make_smem_layout_sfb", lambda *a, **kw: 512)
    monkeypatch.setattr(cute, "size", lambda x: x)
    monkeypatch.setattr(cute, "size_in_bytes", lambda dtype, layout: layout)

    def _run(unstaged: int) -> int:
        monkeypatch.setattr(
            GemmSm100,
            "epi_smem_bytes",
            classmethod(lambda cls, *a, **kw: EpiSmemBytes(unstaged=unstaged)),
        )
        _, ab_stage, _, _ = GemmSm100._compute_stages(
            tiled_mma=None,
            mma_tiler_mnk=(128, 128, 128),
            cta_tile_shape_mnk=(128, 128, 128),
            epi_tile=(128, 32),
            a_dtype=cutlass.Float8E4M3FN,
            b_dtype=cutlass.Float8E4M3FN,
            sf_dtype=cutlass.Float8E8M0FNU,
            sf_vec_size=32,
            d_dtype=None,
            c_dtype=None,
            d_layout=None,
            c_layout=None,
            epilogue_args=None,
            prefetch_A_idx=None,
            smem_capacity=334848,
            occupancy=1,
            tmem_cols=576,
        )
        return ab_stage

    # 128x128x128 MXFP8: 16384 + 16384 + 512 + 512 = 33792 B/stage.
    # Rubin 334848 - 1024 (mbar) - 29696 (unstaged) = 304128 = 9 * 33792 (0 slack):
    # 9 stages need +1024 B alignment pad -> steps down to 8.
    assert _run(29696) == 8
    # With >= 1024 B slack (unstaged=28672), all 9 stages + 1024 B SF pad fit.
    assert _run(28672) == 9


def test_compute_stages_accounts_for_epi_alignment_padding(monkeypatch):
    """Odd epi_stage counts of 512 B staged epilogue buffers need 512 B of
    1024 B SharedStorage alignment padding and must not overshoot SMEM."""
    import cutlass
    import cutlass.cute as cute
    import quack.gemm_sm100 as sm100_mod
    from quack.epilogue.ops import EpiSmemBytes

    monkeypatch.setattr(sm100_mod.sm100_utils, "make_smem_layout_a", lambda *a, **kw: 16384)
    monkeypatch.setattr(sm100_mod.sm100_utils, "make_smem_layout_b", lambda *a, **kw: 16384)
    monkeypatch.setattr(cute, "size", lambda x: x)
    monkeypatch.setattr(cute, "size_in_bytes", lambda dtype, layout: layout)
    monkeypatch.setattr(
        GemmSm100,
        "epi_smem_bytes",
        classmethod(lambda cls, *a, **kw: EpiSmemBytes(d_stage=512)),
    )

    # Budget: 334848 - 1024 (mbar) = 333824 B.
    # 10 AB stages * 32768 = 327680 B, leaving 6144 B for staged epi (6 * 1024).
    # Initial epi_stage=4 (2048 B) -> remaining 331776 -> ab_stage=10, slack=4096 B.
    # Adding 8 more 512 B stages reaches 12 * 512 = 6144 B (0 pad); a 13th would
    # require 6656 + 512 pad = 7168 B > 6144 B and must not be added.
    _, ab_stage, epi_stage, _ = GemmSm100._compute_stages(
        tiled_mma=None,
        mma_tiler_mnk=(128, 128, 128),
        cta_tile_shape_mnk=(64, 128, 128),
        epi_tile=(64, 16),
        a_dtype=cutlass.Float8E4M3FN,
        b_dtype=cutlass.Float8E4M3FN,
        sf_dtype=None,
        sf_vec_size=None,
        d_dtype=None,
        c_dtype=None,
        d_layout=None,
        c_layout=None,
        epilogue_args=None,
        prefetch_A_idx=None,
        smem_capacity=334848,
        occupancy=1,
        tmem_cols=576,
    )
    assert ab_stage == 10
    assert epi_stage == 12

    # Shrink budget by 512 B (5632 B left for epi): 11 stages need 5632 + 512 pad = 6144 B
    # (> 5632 B), so refinement must stop at 10 stages (5120 B, 0 pad), not 11.
    _, ab_stage2, epi_stage2, _ = GemmSm100._compute_stages(
        tiled_mma=None,
        mma_tiler_mnk=(128, 128, 128),
        cta_tile_shape_mnk=(64, 128, 128),
        epi_tile=(64, 16),
        a_dtype=cutlass.Float8E4M3FN,
        b_dtype=cutlass.Float8E4M3FN,
        sf_dtype=None,
        sf_vec_size=None,
        d_dtype=None,
        c_dtype=None,
        d_layout=None,
        c_layout=None,
        epilogue_args=None,
        prefetch_A_idx=None,
        smem_capacity=334848 - 512,
        occupancy=1,
        tmem_cols=576,
    )
    assert ab_stage2 == 10
    assert epi_stage2 == 10


def test_round_tmem_alloc_cols_and_tmem_struct_rubin_exclusive(monkeypatch):
    """Above 512 cols on Rubin (10, 7), tcgen05.alloc.exclusive allows 32-col
    multiples (544, 576) rather than doubling 512 -> 1024."""
    import cutlass
    from types import SimpleNamespace
    from quack.spec.tmem import TmemStruct

    assert round_tmem_alloc_cols(1, (10, 0)) == 32
    assert round_tmem_alloc_cols(256, (10, 0)) == 256
    assert round_tmem_alloc_cols(288, (10, 0)) == 512
    assert round_tmem_alloc_cols(512, (10, 7)) == 512
    assert round_tmem_alloc_cols(513, (10, 7)) == 544
    assert round_tmem_alloc_cols(544, (10, 7)) == 544
    assert round_tmem_alloc_cols(545, (10, 7)) == 576
    assert round_tmem_alloc_cols(576, (10, 7)) == 576
    with pytest.raises(AssertionError, match="exceeds 512-col capacity"):
        round_tmem_alloc_cols(544, (10, 0))
    with pytest.raises(AssertionError, match="exceeds 576-col capacity"):
        round_tmem_alloc_cols(577, (10, 7))

    class _FakeField:
        def __init__(self, cols):
            self._cols = cols

        def num_cols(self):
            return self._cols

    dsl = cutlass.base_dsl.BaseDSL._get_dsl()
    monkeypatch.setattr(dsl, "get_arch_enum", lambda: SimpleNamespace(major=10, minor=7))
    plan_544 = TmemStruct(acc=_FakeField(512), sf=_FakeField(32))
    assert plan_544.num_cols == 544
    plan_576 = TmemStruct(acc=_FakeField(512), sf=_FakeField(64))
    assert plan_576.num_cols == 576


def test_autotune_arch_key_separates_overridden_compile_target(monkeypatch):
    """Native runs keep plain (major, minor); a proxy run (e.g. QUACK_ARCH=100
    on Rubin) appends the compile target so it cannot poison B200's cache."""
    import quack.cute_dsl_utils as utils

    monkeypatch.setattr(utils, "get_device_capacity", lambda device=None: (10, 0))
    monkeypatch.setattr(utils, "get_compile_target_capacity", lambda: (10, 0))
    assert utils.autotune_arch_key() == (10, 0)

    monkeypatch.setattr(utils, "get_compile_target_capacity", lambda: (10, 7))
    proxy_key = utils.autotune_arch_key()
    assert proxy_key == ((10, 0), (10, 7))
    assert proxy_key != (10, 0)

    monkeypatch.setattr(utils, "get_device_capacity", lambda device=None: (10, 7))
    assert utils.autotune_arch_key() == (10, 7)


def test_gemm_sm100_rejects_cluster_over_16():
    import cutlass

    with pytest.raises(AssertionError, match="32b multicast"):
        GemmSm100(cutlass.Float32, cutlass.BFloat16, (256, 256), (8, 4, 1))


def test_cluster_32_rejected_at_every_cap():
    # DSL 4.9.0 masks are 16-bit (create_tma_multicast_mask raises above 16;
    # TMA/commit truncate), so no cap lifts ahead of 32b masks. All
    # enforcement points must agree.
    for cluster in [(8, 4), (4, 8), (32, 1), (1, 32), (8, 2)]:
        cfg = GemmConfig(
            tile_m=256,
            tile_n=256,
            cluster_m=cluster[0],
            cluster_n=cluster[1],
            device_capacity=10,
        )
        assert config_supports(cfg, device_capacity=10, device_minor=7) is (
            cluster[0] * cluster[1] <= 16
        )
        assert GemmSm100.is_valid_mma_tiler_and_cluster_shape(
            (256, 256), cluster, blockscaled=False
        ) is (cluster[0] * cluster[1] <= 16)
    # Blockscaled SF multicast <=4/dim makes cluster-32 unreachable there
    # even with 32b masks (dense-only feature).
    assert not GemmSm100.is_valid_mma_tiler_and_cluster_shape((256, 256), (8, 2), blockscaled=True)
    assert GemmSm100.is_valid_mma_tiler_and_cluster_shape((256, 256), (4, 4), blockscaled=True)
    # Autotune menu stays within the cap.
    from quack.gemm_config import get_all_configs

    assert all(c.cluster_m * c.cluster_n <= 16 for c in get_all_configs())


def test_dense_576_col_tmem_on_rubin():
    """Dense tile_n=288 upgrades num_acc_stage 1->2 on Rubin (576 TMEM cols,
    exclusive allocation) instead of rounding 576 -> 1024 and failing."""
    import math
    import torch
    from quack.gemm import gemm

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("Rubin (sm_107) hardware only")
    torch.manual_seed(0)
    A = (torch.randn(256, 256, device="cuda") / math.sqrt(256)).bfloat16()
    B = (torch.randn(576, 256, device="cuda") / math.sqrt(256)).bfloat16()
    D = torch.empty(256, 576, dtype=torch.bfloat16, device="cuda")
    gemm(A, B, D, None, None, 128, 288, 1, 1)
    torch.cuda.synchronize()
    ref = A.float() @ B.float().mT
    torch.testing.assert_close(
        D.float(), ref, atol=ref.abs().max().item() * 2**-6 + 1e-2, rtol=2e-2
    )


def test_asymmetric_tile_high_stage_smem_correctness():
    """Regression for NVIDIA/cutlass#3986: asymmetric tiles (256x64, cluster 2x1)
    with long K=4096 cycle every pipeline stage multiple times and push sB to the
    top of SharedStorage. Uncapped 328 KiB SMEM on CuTeDSL 4.9.0 puts sB at
    >= 256 KiB where narrow-K blockscaled MMA atoms (MmaMXF8F6F4Op) truncate the
    14-bit descriptor start_address, shifting sB down by 256 KiB and producing
    rel_err > 1.0 / NaN."""
    import math
    import torch
    import cutlass
    from quack.blockscaled.operand import MXFP4, MXFP8_E4M3
    from quack.blockscaled.utils import (
        blockscaled_gemm_reference,
        create_blockscaled_operand_tensor,
        create_blockscaled_scale_tensor,
    )
    from quack.gemm import gemm

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 11):
        pytest.skip("SM100-family (tcgen05) hardware only")

    torch.manual_seed(42)
    M, N, K = 512, 256, 4096

    # 1. Mixed narrow-K blockscaled (MmaMXF8F6F4Op): both C=None (BF16 D) and C=F32 (F32 D).
    for fmt_a, dt_a, fmt_b, dt_b, use_c in [
        (MXFP8_E4M3.name, cutlass.Float8E4M3FN, MXFP4.name, cutlass.Float4E2M1FN, False),
        (MXFP8_E4M3.name, cutlass.Float8E4M3FN, MXFP4.name, cutlass.Float4E2M1FN, True),
        (MXFP4.name, cutlass.Float4E2M1FN, MXFP8_E4M3.name, cutlass.Float8E4M3FN, True),
    ]:
        A_ref, A = create_blockscaled_operand_tensor(1, M, K, False, dt_a)
        B_ref, B = create_blockscaled_operand_tensor(1, N, K, False, dt_b)
        sfa_ref, sfa = create_blockscaled_scale_tensor(1, M, K, 32, cutlass.Float8E8M0FNU)
        sfb_ref, sfb = create_blockscaled_scale_tensor(1, N, K, 32, cutlass.Float8E8M0FNU)
        ref = blockscaled_gemm_reference(A_ref, B_ref, sfa_ref, sfb_ref)
        if use_c:
            C_ref, C = create_blockscaled_operand_tensor(1, M, N, False, cutlass.Float32)
            ref = ref + C_ref.float()
            d_dt = cutlass.Float32
        else:
            C = None
            d_dt = cutlass.BFloat16
        _, D = create_blockscaled_operand_tensor(1, M, N, False, d_dt, init="empty")
        gemm(
            A.permute(2, 0, 1),
            B.permute(2, 0, 1),
            D.permute(2, 0, 1),
            C.permute(2, 0, 1) if C is not None else None,
            None,
            tile_M=256,
            tile_N=64,
            cluster_M=2,
            cluster_N=1,
            SFA=sfa,
            SFB=sfb,
            bs_format_a=fmt_a,
            bs_format_b=fmt_b,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(D.float()).all(), (
            f"non-finite output for {fmt_a}x{fmt_b} use_c={use_c}"
        )
        atol = ref.abs().max().item() * (2**-6 if d_dt == cutlass.BFloat16 else 1e-4) + 1e-3
        torch.testing.assert_close(D.float(), ref, atol=atol, rtol=2e-2)

    # 2. Dense BF16 & FP8 with C=F32 + D=F32 across full K=4096 multi-wrap loop.
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        A = (torch.randn(M, K, device="cuda") / math.sqrt(K)).to(dtype)
        B = (torch.randn(N, K, device="cuda") / math.sqrt(K)).to(dtype)
        C = torch.randn(M, N, dtype=torch.float32, device="cuda")
        D = torch.empty(M, N, dtype=torch.float32, device="cuda")
        gemm(A, B, D, C, None, 256, 64, 2, 1)
        torch.cuda.synchronize()
        ref = A.float() @ B.float().mT + C.float()
        torch.testing.assert_close(D, ref, atol=1e-3, rtol=1e-3)
