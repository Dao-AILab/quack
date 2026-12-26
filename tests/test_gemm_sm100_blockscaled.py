import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from quack.blockscaled.layout import blocked_sf_view
from quack.epilogue.library import linear
from quack.gemm_config import GemmConfig
from quack.blockscaled.utils import (
    blockscaled_gemm_reference,
    create_blockscaled_operand_quantized,
    create_blockscaled_operand_tensor,
    create_blockscaled_scale_tensor,
    scale_blocked_for_cublas,
    scale_view_for_kernel,
)
from quack.blockscaled.operand import (
    BlockScaledFormat,
    MXFP4,
    MXFP6_E2M3_PACKED,
    MXFP8_E4M3,
    NVFP4,
)
from quack.cute_dsl_utils import get_compile_target_capacity, get_device_capacity
from quack.gemm import GemmDefaultSm100
from quack.sm100_utils import MmaKind
from quack.blockscaled.quantize import to_blocked


_SM100_FAMILY = (10, 11)
_PHYSICAL_ARCH = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
# SM100-family kernel configs (2-CTA tiles, tile_n 64/192). QUACK_ARCH can select a
# dispatch arch but cannot give a proxy GPU tcgen05 instructions.
requires_sm100 = pytest.mark.skipif(
    _PHYSICAL_ARCH not in _SM100_FAMILY
    or get_compile_target_capacity()[0] not in _SM100_FAMILY
    or get_device_capacity()[0] not in _SM100_FAMILY,
    reason="SM100/SM110 tcgen05 kernel configs",
)


def _run_gemm(mA, mB, mD, mSFA, mSFB, fmt, mma_tiler_mn, cluster_shape_mn, *, use_clc=True):
    """linear on batch-last (mn, k, l) operands with an explicit tile and cluster."""
    linear(
        mA.permute(2, 0, 1),
        mB.permute(2, 0, 1).mT,
        out={"D": mD.permute(2, 0, 1)},
        config=GemmConfig(
            tile_m=mma_tiler_mn[0],
            tile_n=mma_tiler_mn[1],
            cluster_m=cluster_shape_mn[0],
            cluster_n=cluster_shape_mn[1],
            pingpong=False,
            is_dynamic_persistent=use_clc,
        ),
        SFA=mSFA,
        SFB=mSFB,
        bs_format_a=fmt,
        bs_format_b=fmt,
    )


def test_blockscaled_validation():
    assert GemmDefaultSm100.can_implement(
        MXFP8_E4M3,
        MXFP8_E4M3,
        cutlass.Float32,
        cutlass.BFloat16,
        (128, 64),
        (1, 1),
        256,
        64,
        256,
        1,
        "k",
        "k",
        "n",
    )
    assert GemmDefaultSm100.can_implement(
        MXFP8_E4M3,
        MXFP8_E4M3,
        cutlass.Float32,
        cutlass.BFloat16,
        (128, 192),
        (1, 1),
        256,
        192,
        256,
        1,
        "k",
        "k",
        "n",
    )
    assert GemmDefaultSm100.can_implement(
        MXFP8_E4M3,
        MXFP8_E4M3,
        cutlass.Float32,
        cutlass.BFloat16,
        (128, 128),
        (1, 1),
        256,
        256,
        256,
        1,
        "k",
        "k",
        "n",
    )
    assert GemmDefaultSm100.can_implement(
        MXFP4,
        MXFP4,
        cutlass.Float32,
        cutlass.Float32,
        (128, 128),
        (1, 1),
        256,
        256,
        256,
        1,
        "k",
        "k",
        "n",
    )
    assert GemmDefaultSm100.can_implement(
        NVFP4,
        NVFP4,
        cutlass.Float32,
        cutlass.Float32,
        (128, 192),
        (1, 1),
        256,
        192,
        256,
        1,
        "k",
        "k",
        "n",
    )
    assert not GemmDefaultSm100.can_implement(
        MXFP8_E4M3,
        MXFP8_E4M3,
        cutlass.Float32,
        cutlass.BFloat16,
        (256, 384),
        (2, 1),
        256,
        512,
        256,
        1,
        "k",
        "k",
        "n",
    )
    assert not GemmDefaultSm100.can_implement(
        MXFP8_E4M3,
        MXFP8_E4M3,
        cutlass.Float32,
        cutlass.Float32,
        (256, 224),
        (2, 1),
        256,
        448,
        256,
        1,
        "k",
        "k",
        "n",
    )
    assert not GemmDefaultSm100.can_implement(
        MXFP4,
        MXFP4,
        cutlass.Float32,
        cutlass.Float32,
        (256, 384),
        (2, 1),
        256,
        512,
        256,
        1,
        "k",
        "k",
        "n",
    )
    assert not GemmDefaultSm100.can_implement(
        MXFP8_E4M3,
        MXFP8_E4M3,
        cutlass.Float32,
        cutlass.BFloat16,
        (64, 128),
        (1, 1),
        256,
        256,
        256,
        1,
        "k",
        "k",
        "n",
    )
    # fp4 with e4m3 scales at vec 32 is an illegal scale config that no
    # registry format descriptor can express; check the dtype gate directly.
    assert not GemmDefaultSm100.is_valid_dtypes_and_scale_factor_vec_size(
        cutlass.Float4E2M1FN,
        cutlass.Float4E2M1FN,
        cutlass.Float8E4M3FN,
        32,
        cutlass.Float32,
    )
    assert not GemmDefaultSm100.can_implement(
        MXFP8_E4M3,
        MXFP8_E4M3,
        cutlass.Float32,
        cutlass.BFloat16,
        (256, 128),
        (1, 1),
        512,
        256,
        256,
        1,
        "k",
        "k",
        "n",
    )

    # Operand layouts. can_implement is not on the gemm() dispatch path (benchmarks filter
    # configs with it), so the kernel tests can't catch a wrong layout rule here.
    def layout_ok(fmt_a, fmt_b, a_major, b_major):
        return GemmDefaultSm100.can_implement(
            fmt_a,
            fmt_b,
            cutlass.Float32,
            cutlass.BFloat16,
            (128, 128),
            (1, 1),
            256,
            256,
            256,
            1,
            a_major,
            b_major,
            "n",
        )

    # fp8 may be M-major A / N-major B; the scale tensor stays K-major.
    for a_major, b_major in [("k", "k"), ("m", "k"), ("k", "n"), ("m", "n")]:
        assert layout_ok(MXFP8_E4M3, MXFP8_E4M3, a_major, b_major), (a_major, b_major)
    # Packed sub-byte operands pack along K, so they must be K-major. Each pair is
    # accepted K-major first, so a rejection below is the layout rule's.
    for fmt_a, fmt_b in [(MXFP4, MXFP4), (MXFP6_E2M3_PACKED, MXFP8_E4M3), (MXFP8_E4M3, MXFP4)]:
        assert layout_ok(fmt_a, fmt_b, "k", "k"), (fmt_a.name, fmt_b.name)
        if fmt_a is not MXFP8_E4M3:
            assert not layout_ok(fmt_a, fmt_b, "m", "k"), (fmt_a.name, "m-major A")
        if fmt_b is not MXFP8_E4M3:
            assert not layout_ok(fmt_a, fmt_b, "k", "n"), (fmt_b.name, "n-major B")


def test_can_implement_operand_kind_polymorphism():
    """One preflight entry point for both kernels: plain cutlass dtypes select
    the dense checks, BlockScaledFormat descriptors the blockscaled checks, and
    one operand of each kind is rejected."""
    common = ((128, 128), (1, 1), 256, 256, 256, 1, "k", "k", "n")
    assert GemmDefaultSm100.can_implement(
        cutlass.BFloat16, cutlass.BFloat16, cutlass.Float32, cutlass.BFloat16, *common
    )
    assert not GemmDefaultSm100.can_implement(
        MXFP8_E4M3, cutlass.Float8E4M3FN, cutlass.Float32, cutlass.BFloat16, *common
    )
    assert not GemmDefaultSm100.can_implement(
        cutlass.Float8E4M3FN, MXFP8_E4M3, cutlass.Float32, cutlass.BFloat16, *common
    )


@pytest.mark.parametrize("fmt_a", [MXFP4, MXFP6_E2M3_PACKED])
def test_mixed_unpack_explicit_tile_k_validation(fmt_a):
    common = ((1, 1), 256, 256, 512, 1, "k", "k", "n")
    for tile_k in (32, 64, 96, 160):
        assert not GemmDefaultSm100.can_implement(
            fmt_a,
            MXFP8_E4M3,
            cutlass.Float32,
            cutlass.BFloat16,
            (128, 128, tile_k),
            *common,
        )
    for tile_k in (128, 256):
        assert GemmDefaultSm100.can_implement(
            fmt_a,
            MXFP8_E4M3,
            cutlass.Float32,
            cutlass.BFloat16,
            (128, 128, tile_k),
            *common,
        )
    # NVFP4 uses vec-16 scales, so its complete SF chunk is 64 K elements.
    assert GemmDefaultSm100.can_implement(
        NVFP4,
        NVFP4,
        cutlass.Float32,
        cutlass.BFloat16,
        (128, 128, 64),
        *common,
    )


def test_direct_quantized_generator_rejects_packed_fp6():
    """The raw-tensor generator has no separate uint8-storage/FP6-MMA dtype."""
    with pytest.raises(ValueError, match="init=quant does not support"):
        create_blockscaled_operand_quantized(
            1,
            128,
            256,
            False,
            32,
            cutlass.Float6E2M3FN,
            cutlass.Float8E8M0FNU,
        )


@requires_sm100
@pytest.mark.parametrize(
    "ab_dtype,sf_dtype,sf_vec_size,d_dtype,mma_tiler_mn,cluster_shape_mn,m,n,k,l",
    [
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (128, 64),
            (1, 1),
            256,
            64,
            256,
            1,
        ),
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (128, 192),
            (1, 1),
            256,
            192,
            256,
            1,
        ),
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (128, 128),
            (1, 1),
            256,
            256,
            256,
            1,
        ),
        (
            cutlass.Float8E5M2,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (256, 64),
            (2, 1),
            512,
            64,
            256,
            1,
        ),
        (
            cutlass.Float8E5M2,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (256, 192),
            (2, 1),
            512,
            192,
            256,
            1,
        ),
        (
            cutlass.Float8E5M2,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (256, 128),
            (2, 1),
            512,
            256,
            256,
            1,
        ),
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.Float32,
            (256, 192),
            (2, 1),
            256,
            192,
            256,
            1,
        ),
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.Float32,
            (128, 128),
            (1, 1),
            256,
            256,
            256,
            1,
        ),
        # batched packed fp4: pins the generator's K-majorness for l > 1
        # (a (mn, k/2, l) contiguous alloc would put stride 1 on L, not K)
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.Float32,
            (128, 128),
            (1, 1),
            256,
            256,
            256,
            2,
        ),
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.Float32,
            (256, 192),
            (2, 1),
            256,
            192,
            256,
            1,
        ),
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.Float32,
            (128, 192),
            (1, 1),
            256,
            192,
            256,
            1,
        ),
        # tile_n=192 with N=448: the last N-tile's SF window (atoms 3,4)
        # straddles past the last allocated SF atom (ceil(448/128)=4).
        # Regression: the old overlapped-window TMA remap presented atoms in
        # groups of 4 and zero-filled past the presented extent, silently
        # zeroing the last 64 output columns; domain_offset on the logical
        # (N, K, L) SF layout keeps the true allocated atom-n extent and
        # hardware-zero-fills only the truly out-of-range atom.
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (128, 192),
            (1, 1),
            256,
            448,
            256,
            1,
        ),
        # tile_n=64 with multiple N-tiles + M-multicast: exercises shared SF
        # atoms and odd-tile TMEM +2 col offset across >1 N-tiles.
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (128, 64),
            (2, 1),
            256,
            320,
            256,
            1,
        ),
        # tile_n=192 with 4-way cluster-M SFB multicast across 2-CTA pairs and
        # straddling tail atom.
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (256, 192),
            (4, 1),
            512,
            448,
            256,
            1,
        ),
        # tile_n=192 with N=64 (RN=1 < 2-atom SFB TMA window).
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (128, 192),
            (1, 1),
            256,
            64,
            256,
            1,
        ),
        # tile_n=192 with multiple N-tiles: exercises mid-atom SF window starts
        # for e4m3 scale factors (regression: the old remap was gated on e8m0
        # only, loading wrong SFB atoms for N-tile index >= 1)
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.Float32,
            (128, 192),
            (1, 1),
            256,
            384,
            256,
            1,
        ),
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.Float32,
            (256, 192),
            (2, 1),
            256,
            576,
            256,
            1,
        ),
        # Problem smaller than a CTA-pair/cluster tile or a single scale-factor block:
        # 2-CTA pair's second half (rows 128..255) is entirely past M (rm=1).
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (256, 256),
            (2, 1),
            64,
            512,
            1280,
            1,
        ),
        # cluster_n peer's N tile is entirely past N (rn=1).
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.Float32,
            (128, 256),
            (1, 2),
            128,
            64,
            512,
            1,
        ),
        # K is a single scale block (K=32 < tile_K, rk=1).
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.Float32,
            (128, 128),
            (1, 1),
            128,
            576,
            32,
            1,
        ),
    ],
)
def test_blockscaled_correctness(
    ab_dtype, sf_dtype, sf_vec_size, d_dtype, mma_tiler_mn, cluster_shape_mn, m, n, k, l
):
    fmt = BlockScaledFormat.from_cutlass_dtypes(ab_dtype, sf_dtype, sf_vec_size).name
    a_ref, mA = create_blockscaled_operand_tensor(l, m, k, False, ab_dtype)
    b_ref, mB = create_blockscaled_operand_tensor(l, n, k, False, ab_dtype)
    _, mD = create_blockscaled_operand_tensor(l, m, n, False, d_dtype, init="empty")
    sfa_ref, mSFA = create_blockscaled_scale_tensor(l, m, k, sf_vec_size, sf_dtype)
    sfb_ref, mSFB = create_blockscaled_scale_tensor(l, n, k, sf_vec_size, sf_dtype)
    _run_gemm(mA, mB, mD, mSFA, mSFB, fmt, mma_tiler_mn, cluster_shape_mn)

    ref = blockscaled_gemm_reference(a_ref, b_ref, sfa_ref, sfb_ref)
    err = (mD.float() - ref).abs().max().item()
    tol = 5e-3 if d_dtype != cutlass.Float32 else 5e-4
    assert err < tol, f"max_err={err}"


# ---------------------------------------------------------------------------
# Scale layout invariants
# ---------------------------------------------------------------------------
def test_blocked_sf_view_consumer_atom():
    """SM103 splits the 32-row mode into (8, 4) without changing the stored bytes."""

    @cute.kernel
    def read_sf(sf: cute.Tensor, out: cute.Tensor):
        m, _, _ = cute.arch.thread_idx()
        k, batch, _ = cute.arch.block_idx()
        # Index the consumer's actual nested modes, not a flattened byte address.
        row = ((m % 8, m // 8 % 4, m // 32 % 4), m // 128)
        col = ((k % 16, k // 16 % 4), k // 64)
        out[m, k, batch] = sf[row, col, batch]

    @cute.jit
    def run(sf: cute.Tensor, out: cute.Tensor):
        atom = cute.make_layout(((8, 4, 4), (16, 4)), stride=((16, 128, 4), (0, 1)))
        view = blocked_sf_view(sf, out, atom)
        read_sf(view, out).launch(grid=(192, 2, 1), block=(256, 1, 1))

    # Pitched rk: neither the row-block nor batch stride is tightly packed.
    sf = torch.randint(0, 256, (2, 2, 5, 32, 4, 4), device="cuda", dtype=torch.uint8)[:, :, :3]
    out = sf.new_empty(256, 192, 2)
    run(from_dlpack(sf), from_dlpack(out))
    ref = sf.permute(0, 1, 4, 3, 2, 5).reshape(2, 256, 12).repeat_interleave(16, dim=-1)
    torch.testing.assert_close(out.permute(2, 0, 1), ref)


@pytest.mark.parametrize("mn,sf_k,l", [(128, 4, 1), (256, 16, 1), (384, 12, 2), (512, 8, 1)])
def test_scale_layout_matches_cublas(mn, sf_k, l):
    """The quack kernel scale-view and cuBLAS's to_blocked must share the
    same underlying byte layout (they both represent the PTX
    tcgen05 scale-factor atom, tiled in the same outer order)."""
    torch.manual_seed(0)
    # a 2D uint8 scale slice per batch
    scale_2d = torch.randint(0, 255, (l, mn, sf_k), device="cuda", dtype=torch.uint8)

    # Build our contiguous scale storage via create_blockscaled_operand_quantized's
    # rearrangement logic: pad + (l, rm, 128, rk, 4) -> (l, rm, rk, 32, 4, 4)
    rm = (mn + 127) // 128
    rk = (sf_k + 3) // 4
    mn_pad = rm * 128
    sf_k_pad = rk * 4
    padded = torch.zeros(l, mn_pad, sf_k_pad, device="cuda", dtype=torch.uint8)
    padded[:, :mn, :sf_k] = scale_2d
    blocks = padded.view(l, rm, 128, rk, 4).permute(0, 1, 3, 2, 4)
    blocks = blocks.reshape(l, rm, rk, 4, 32, 4).transpose(3, 4).contiguous()
    scale_contig = blocks  # (l, rm, rk, 32, 4, 4)

    # kernel view indexing: byte offset within tile = (m%32)*16 + ((m//32)%4)*4 + (k%4)
    kv = (
        scale_view_for_kernel(scale_contig.view(torch.float8_e8m0fnu), mn, sf_k, l)
        .view(torch.uint8)
        .flatten(-3)
    )
    m_positions = sorted({0, 1, 17, 31, 33, 127, min(128, mn - 1), mn - 1} & set(range(mn)))
    k_positions = sorted({0, 1, 3, 4, 7, sf_k - 1} & set(range(sf_k)))
    for li in range(l):
        for mi in m_positions:
            for ki in k_positions:
                byte_off = (mi % 32) * 16 + ((mi // 32) % 4) * 4 + (ki % 4)
                assert kv[li, mi // 128, ki // 4, byte_off].item() == scale_2d[li, mi, ki].item(), (
                    f"mismatch at l={li} m={mi} k={ki}"
                )

    # cuBLAS slice must equal to_blocked(scale_2d[l])
    for li in range(l):
        ours = scale_blocked_for_cublas(scale_contig.view(torch.float8_e8m0fnu), mn, sf_k, li).view(
            torch.uint8
        )
        ref = to_blocked(scale_2d[li])
        assert torch.equal(ours, ref), f"to_blocked mismatch at l={li}"


# ---------------------------------------------------------------------------
# End-to-end: quantized MXFP8 inputs through quack kernel vs cuBLAS vs dequant ref
# ---------------------------------------------------------------------------
@requires_sm100
@pytest.mark.parametrize(
    "mma_tiler_mn,cluster_shape_mn,m,n,k",
    [
        # All supported blockscaled tile_n values (64, 128, 192, 256).
        ((128, 64), (1, 1), 256, 64, 512),
        ((128, 128), (1, 1), 256, 256, 256),
        ((128, 128), (1, 1), 512, 512, 512),
        ((128, 192), (1, 1), 256, 192, 256),
        ((128, 256), (1, 1), 256, 256, 256),
        ((256, 128), (2, 1), 512, 256, 512),
        ((256, 192), (2, 1), 256, 192, 256),
        ((256, 192), (2, 1), 256, 384, 256),
        ((256, 192), (2, 1), 512, 192, 512),
        ((256, 256), (2, 1), 512, 256, 512),
        # Size-8 preferred shapes: test their multicast partitions without CLC stealing.
        ((256, 256), (4, 2), 1024, 512, 512),
        ((256, 128), (4, 2), 1024, 256, 512),
        ((256, 256), (2, 4), 512, 1024, 512),
        ((256, 128), (2, 4), 512, 512, 512),
    ],
)
def test_blockscaled_mxfp8_quantized(mma_tiler_mn, cluster_shape_mn, m, n, k):
    l, sf_vec = 1, 32

    torch.manual_seed(0)
    a_ref, mA, a_sc = create_blockscaled_operand_quantized(l, m, k, False, sf_vec)
    b_ref, mB, b_sc = create_blockscaled_operand_quantized(l, n, k, False, sf_vec)
    _, mD = create_blockscaled_operand_tensor(l, m, n, False, cutlass.BFloat16, init="empty")

    mSFA = scale_view_for_kernel(a_sc, m, k // sf_vec, l)
    mSFB = scale_view_for_kernel(b_sc, n, k // sf_vec, l)

    _run_gemm(
        mA,
        mB,
        mD,
        mSFA,
        mSFB,
        "mxfp8_e4m3",
        mma_tiler_mn,
        cluster_shape_mn,
        use_clc=cluster_shape_mn not in ((4, 2), (2, 4)),
    )

    # Reference: dequant matmul (a_ref/b_ref are already dequantized)
    d_ref = torch.einsum("mkl,nkl->mnl", a_ref, b_ref)
    err = (mD.float() - d_ref).abs().max().item()
    assert err < 5e-3, f"quack vs dequant max_err={err}"

    # Compare cuBLAS on identical operand bits and scale bytes: bit-exact
    # (same tcgen05 accumulation), so assert exact equality, not 1-ulp.
    from torch.nn.functional import scaled_mm as F_scaled_mm, ScalingType, SwizzleType

    a_cub = mA[:, :, 0].contiguous()
    b_cub = mB[:, :, 0].contiguous()
    a_sc_cub = scale_blocked_for_cublas(a_sc, m, k // sf_vec, 0)
    b_sc_cub = scale_blocked_for_cublas(b_sc, n, k // sf_vec, 0)
    out_cublas = F_scaled_mm(
        a_cub,
        b_cub.t(),
        scale_a=a_sc_cub,
        scale_recipe_a=ScalingType.BlockWise1x32,
        scale_b=b_sc_cub,
        scale_recipe_b=ScalingType.BlockWise1x32,
        swizzle_a=SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(mD.squeeze(-1), out_cublas, rtol=0, atol=0)


@requires_sm100
@pytest.mark.parametrize(
    "mma_tiler_mn,cluster_shape_mn,n",
    [
        ((128, 192), (1, 1), 448),
        ((256, 192), (2, 1), 448),
        ((128, 64), (1, 1), 320),
    ],
)
def test_blockscaled_varlen_k_non128_tile_n_pitched_sfb(mma_tiler_mn, cluster_shape_mn, n):
    """varlen_k across multiple experts with tile_n in {64, 192}, odd N-tiles,
    and a pitched (non-packed) SFB buffer — exercises offset_batch_SFB +
    domain_offset on the outer 128-N atom mode + TMEM +2 col shift together."""
    from quack.blockscaled.utils import create_blockscaled_varlen_k_operands

    seqlens_k = [96, 160, 128]
    m, sf_vec = 256, 32
    torch.manual_seed(0)
    a_ref_list, b_ref_list, qa, qb, SFA, SFB, cu_seqlens_k = create_blockscaled_varlen_k_operands(
        len(seqlens_k),
        0,
        m,
        n,
        sf_vec,
        cutlass.Float8E4M3FN,
        seqlens_k=seqlens_k,
        sf_pad_byte=0xFF,
    )
    # Embed SFB in a larger buffer so both RN and RK strides are non-packed (512-B multiples).
    big_sfb = torch.zeros(
        (SFB.shape[0], SFB.shape[1] + 2, SFB.shape[2] + 3, 32, 4, 4),
        dtype=SFB.dtype,
        device=SFB.device,
    )
    big_sfb[:, : SFB.shape[1], : SFB.shape[2]] = SFB
    SFB_pitched = big_sfb[:, : SFB.shape[1], : SFB.shape[2]]

    out = torch.empty((len(seqlens_k), m, n), dtype=torch.bfloat16, device="cuda")
    linear(
        qa,
        qb.mT,
        out={"D": out},
        config=GemmConfig(
            tile_m=mma_tiler_mn[0],
            tile_n=mma_tiler_mn[1],
            cluster_m=cluster_shape_mn[0],
            cluster_n=cluster_shape_mn[1],
            pingpong=False,
            is_dynamic_persistent=True,
        ),
        cu_seqlens_k=cu_seqlens_k,
        SFA=SFA,
        SFB=SFB_pitched,
        bs_format_a="mxfp8_e4m3",
        bs_format_b="mxfp8_e4m3",
    )
    ref = torch.stack([a_ref_list[i] @ b_ref_list[i].T for i in range(len(seqlens_k))])
    err = (out.float() - ref.to(torch.bfloat16).float()).abs().max().item()
    assert err < 5e-3, f"max_err={err}"


@requires_sm100
@pytest.mark.parametrize(
    "ab_dtype,sf_dtype,sf_vec_size,d_dtype,mma_tiler_mn,cluster_shape_mn,k,is_dynamic_persistent",
    [
        # Static persistent launches cap the grid at SM count (<=148 CTAs / <=74 2-CTA clusters),
        # deterministically forcing every CTA/cluster through multiple even/odd/even waves.
        # 1-ktile cases stress immediate early acc_pipeline release; k=512 (>=2*tile_k) cycles
        # AB source stages while holding one SF TMEM destination stage per output tile.
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (128, 256),
            (1, 1),
            128,
            False,
        ),
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (256, 256),
            (2, 1),
            128,
            False,
        ),
        (
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            (256, 256),
            (2, 1),
            512,
            False,
        ),
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.BFloat16,
            (256, 256),
            (2, 1),
            256,
            False,
        ),
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.BFloat16,
            (256, 256),
            (2, 1),
            512,
            True,
        ),
        (
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            16,
            cutlass.Float32,
            (128, 256),
            (1, 1),
            256,
            True,
        ),
    ],
)
def test_blockscaled_overlap_accum_sf_multi_tile(
    ab_dtype,
    sf_dtype,
    sf_vec_size,
    d_dtype,
    mma_tiler_mn,
    cluster_shape_mn,
    k,
    is_dynamic_persistent,
):
    l, m, n = 4, 2048, 2048
    fmt = BlockScaledFormat.from_cutlass_dtypes(ab_dtype, sf_dtype, sf_vec_size).name
    a_ref, mA = create_blockscaled_operand_tensor(l, m, k, False, ab_dtype)
    b_ref, mB = create_blockscaled_operand_tensor(l, n, k, False, ab_dtype)
    _, mD = create_blockscaled_operand_tensor(l, m, n, False, d_dtype, init="empty")
    sfa_ref, mSFA = create_blockscaled_scale_tensor(l, m, k, sf_vec_size, sf_dtype)
    sfb_ref, mSFB = create_blockscaled_scale_tensor(l, n, k, sf_vec_size, sf_dtype)
    linear(
        mA.permute(2, 0, 1),
        mB.permute(2, 0, 1).mT,
        out={"D": mD.permute(2, 0, 1)},
        config=GemmConfig(
            tile_m=mma_tiler_mn[0],
            tile_n=mma_tiler_mn[1],
            cluster_m=cluster_shape_mn[0],
            cluster_n=cluster_shape_mn[1],
            pingpong=False,
            is_dynamic_persistent=is_dynamic_persistent,
        ),
        SFA=mSFA,
        SFB=mSFB,
        bs_format_a=fmt,
        bs_format_b=fmt,
    )

    ref = blockscaled_gemm_reference(a_ref, b_ref, sfa_ref, sfb_ref).to(mD.dtype).float()
    err = (mD.float() - ref).abs().max().item()
    assert err < 1e-3, f"max_err={err}"


def test_mma_kind_mirrors_kernel_kind():
    """The tcgen05 kind rules are encoded at two layers that key on different
    things: quack.blockscaled.operand.mma_kind_for_pair (format names, torch
    layer) and MmaKind.for_operands (storage cutlass dtypes, kernel layer). Pin
    the mirror so they cannot drift apart. Host-only, no GPU needed."""
    from quack.blockscaled.operand import BLOCKSCALED_FORMAT_REGISTRY, mma_kind_for_pair
    from quack.cute_dsl_utils import torch2cute_dtype_map

    fmts = list(BLOCKSCALED_FORMAT_REGISTRY.values())
    for fmt_a in fmts:
        for fmt_b in fmts:
            try:
                kind = mma_kind_for_pair(fmt_a, fmt_b)
            except ValueError:
                continue  # not hardware-representable; no instruction to agree on
            kernel_kind = MmaKind.for_operands(
                torch2cute_dtype_map[fmt_a.qdata_dtype],
                torch2cute_dtype_map[fmt_b.qdata_dtype],
                blockscaled=True,
            )
            # PTX spells the vec-32 instantiation of kind::mxf4nvf4 as kind::mxf4.
            assert kernel_kind.value == {"mxf4": "mxf4nvf4"}.get(kind, kind), (
                f"{fmt_a.name} x {fmt_b.name}: kind {kind}, kernel derives {kernel_kind}"
            )


def test_sm100_dtype_gate():
    """Kernel dtype support is a per-architecture gate
    (GemmSm100.is_valid_dtypes_and_scale_factor_vec_size), not a registry
    property. New world: fp6 MMA dtypes are accepted with a Uint8 copy dtype
    (packed fp6 crosses the FFI boundary as raw bytes and is TMA-unpacked
    in-kernel) and mixed fp4/fp8 pairs are accepted with packed-fp4 storage;
    byte-container (one code per uint8) sub-byte storage has no kernel path."""
    from quack.gemm_kernel.sm100 import GemmSm100

    ok = GemmSm100.is_valid_dtypes_and_scale_factor_vec_size
    e8m0, e4m3, bf16 = cutlass.Float8E8M0FNU, cutlass.Float8E4M3FN, cutlass.BFloat16
    f4, f6a, f6b, u8 = (
        cutlass.Float4E2M1FN,
        cutlass.Float6E2M3FN,
        cutlass.Float6E3M2FN,
        cutlass.Uint8,
    )
    # fp6 MMA dtypes with Uint8 copy dtype (packed 6-bit gmem, raw bytes at FFI)
    assert ok(f6a, e4m3, e8m0, 32, bf16, a_copy_dtype=u8)
    assert ok(e4m3, f6b, e8m0, 32, bf16, b_copy_dtype=u8)
    assert ok(f6a, f6b, e8m0, 32, bf16, a_copy_dtype=u8, b_copy_dtype=u8)
    # mixed packed fp4 x fp8 (TMA unpack under kind::mxf8f6f4) and pure packed fp4
    assert ok(f4, e4m3, e8m0, 32, bf16)
    assert ok(e4m3, f4, e8m0, 32, bf16)
    assert ok(f4, f4, e8m0, 32, bf16)
    assert ok(f4, f4, e4m3, 16, bf16)  # nvfp4
    # copy dtype must be the storage the kernel implements: byte-container fp4
    # (one code per uint8) and non-Uint8 fp6 copy dtypes have no kernel path
    assert not ok(f4, e4m3, e8m0, 32, bf16, a_copy_dtype=u8)
    assert not ok(f6a, e4m3, e8m0, 32, bf16, a_copy_dtype=e4m3)
    # vec-16 (nvfp4 scale config) requires fp4 on BOTH operands
    assert not ok(f4, e4m3, e4m3, 16, bf16)
    assert not ok(f6a, f6a, e4m3, 16, bf16, a_copy_dtype=u8, b_copy_dtype=u8)


def test_make_tiled_mma_rejects_mxfp4_vec32_non_e8m0():
    """The DSL's vec-32 fp4 op (MmaMXF4Op) hard-codes e8m0 scales and would
    silently accept e4m3; make_tiled_mma must reject non-e8m0 directly rather
    than relying on GemmSm100's outer assert."""
    from cutlass.cute.nvgpu import OperandMajorMode, tcgen05
    from quack.sm100_utils import make_tiled_mma

    with pytest.raises(ValueError, match="e8m0"):
        make_tiled_mma(
            MmaKind.MXF4NVF4,
            (128, 128, 64),
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            tcgen05.CtaGroup.ONE,
            sf_dtype=cutlass.Float8E4M3FN,
            sf_vec_size=32,
        )


def test_config_valid_blockscaled_swap_ab(monkeypatch):
    """Host-only legality gate for blockscaled swap_ab (also runs on H100 CI)."""
    from types import SimpleNamespace
    from quack.gemm_runtime.autotune import config_valid

    cfg = GemmConfig(
        tile_m=128,
        tile_n=64,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        swap_ab=True,
        device_capacity=10,
    )
    assert config_valid(cfg, device_capacity=10, blockscaled=True)
    assert config_valid(cfg, device_capacity=11, blockscaled=True)
    # SM120 accepts (128, 128) 1x1 blockscaled both with and without swap_ab.
    sm120_base = dict(
        tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, pingpong=True, device_capacity=12
    )
    assert config_valid(
        GemmConfig(swap_ab=False, **sm120_base), device_capacity=12, blockscaled=True
    )
    assert config_valid(
        GemmConfig(swap_ab=True, **sm120_base), device_capacity=12, blockscaled=True
    )
    # Custom tile_K multiples of 64 are accepted; non-multiples are rejected.
    assert config_valid(
        GemmConfig(tile_k=256, swap_ab=False, **sm120_base), device_capacity=12, blockscaled=True
    )
    assert not config_valid(
        GemmConfig(tile_k=96, swap_ab=False, **sm120_base), device_capacity=12, blockscaled=True
    )
    # varlen_k is symmetric in A/B and SFA/SFB so blockscaled swap_ab is allowed;
    # varlen_m, packed FP4 output, SFD, and non-element/sink epilogue mods stay excluded.
    assert config_valid(cfg, device_capacity=10, blockscaled=True, varlen_k=True)
    assert not config_valid(cfg, device_capacity=10, blockscaled=True, varlen_m=True)
    assert not config_valid(cfg, device_capacity=10, blockscaled=True, packed_out=True)
    assert not config_valid(cfg, device_capacity=10, blockscaled=False, packed_out=True)
    assert not config_valid(cfg, device_capacity=10, blockscaled=True, sfd=True)
    elem_mod = SimpleNamespace(swap_at_trace=True, mode="element", prepass=None)
    assert config_valid(cfg, device_capacity=10, blockscaled=True, mod=elem_mod)
    assert not config_valid(
        cfg, device_capacity=10, blockscaled=True, mod=elem_mod, active_sinks=("r",)
    )
    prepass_mod = SimpleNamespace(swap_at_trace=True, mode="element", prepass=lambda acc: {})
    assert not config_valid(cfg, device_capacity=10, blockscaled=True, mod=prepass_mod)
    assert not config_valid(cfg, device_capacity=10, blockscaled=False, mod=prepass_mod)
    pair_mod = SimpleNamespace(swap_at_trace=True, mode="acc_pair", prepass=None)
    assert not config_valid(cfg, device_capacity=10, blockscaled=True, mod=pair_mod)
    # Real prepass epilogue (head_rmsnorm_epi) must reject swap_ab in both prune and explicit config.
    from quack.epilogue.library import head_rmsnorm_epi

    assert not config_valid(cfg, device_capacity=10, blockscaled=True, mod=head_rmsnorm_epi)
    assert not config_valid(cfg, device_capacity=10, blockscaled=False, mod=head_rmsnorm_epi)
    # _prune_for_mod keeps blockscaled swap_ab for element-mode mods, and drops
    # swap_ab when an aux output (with D=None) is packed FP4 or mod has a prepass.
    import quack.gemm_runtime.autotune as rt_autotune
    from quack.autotuner import AutotuneConfig

    monkeypatch.setattr(rt_autotune, "get_device_capacity", lambda _dev: (10, 0))
    aux_mod = SimpleNamespace(
        swap_at_trace=True,
        mode="element",
        prepass=None,
        ops={},
        extra_ops=(),
        sinks={},
        outputs={"mAuxOut": None},
    )
    a = torch.empty((16, 128), device="meta", dtype=torch.bfloat16)
    b = torch.empty((128, 128), device="meta", dtype=torch.bfloat16)
    sf = torch.empty((1, 1, 32, 4, 4), device="meta", dtype=torch.float8_e8m0fnu)
    aux_bf16 = torch.empty((16, 128), device="meta", dtype=torch.bfloat16)
    aux_fp4 = torch.empty((16, 64), device="meta", dtype=torch.float4_e2m1fn_x2)
    cands = [
        AutotuneConfig(
            config=GemmConfig(
                tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, swap_ab=s, device_capacity=10
            )
        )
        for s in (False, True)
    ]
    kept_bs = rt_autotune._prune_for_mod(
        aux_mod,
        None,
        cands,
        {"A": a, "B": b, "D": None, "mAuxOut": aux_bf16, "SFA": sf, "SFB": sf},
    )
    assert [c.kwargs["config"].swap_ab for c in kept_bs] == [False, True]
    kept_prepass = rt_autotune._prune_for_mod(
        head_rmsnorm_epi,
        None,
        cands,
        {"A": a, "B": b, "D": aux_bf16, "qk": torch.empty((128,), device="meta")},
    )
    assert [c.kwargs["config"].swap_ab for c in kept_prepass] == [False]
    kept = rt_autotune._prune_for_mod(
        aux_mod, None, cands, {"A": a, "B": b, "D": None, "mAuxOut": aux_fp4}
    )
    assert [c.kwargs["config"].swap_ab for c in kept] == [False]
    # Low-level EpiMod._gemm rejects packed FP4 outputs and prepass mods under swap_ab=True,
    # and resolve_mod_config ignores an unused packed D when store_d=False.
    from quack.epilogue.library import linear_act_mod

    act_mod = linear_act_mod("silu", gated=False)
    with pytest.raises(ValueError, match="float4_e2m1fn_x2"):
        act_mod._gemm(
            a,
            b,
            None,
            config=GemmConfig(
                tile_m=128,
                tile_n=128,
                cluster_m=1,
                pingpong=False,
                is_dynamic_persistent=False,
                swap_ab=True,
            ),
            _launch=False,
            epi_args={"mAuxOut": aux_fp4},
        )
    with pytest.raises(ValueError, match="prepass-less"):
        head_rmsnorm_epi._gemm(
            a,
            b,
            aux_bf16,
            config=GemmConfig(
                tile_m=128,
                tile_n=128,
                cluster_m=1,
                pingpong=False,
                is_dynamic_persistent=False,
                swap_ab=True,
            ),
            _launch=False,
            epi_args={"qk": torch.empty((128,), device="meta")},
        )
    # Ignored packed D with store_d=False must not block explicit swap_ab config validation.
    import quack.epilogue.frontend as epi_frontend

    monkeypatch.setattr(epi_frontend, "get_device_capacity", lambda _dev: (10, 0))
    assert (
        rt_autotune.resolve_mod_config(
            act_mod,
            cfg,
            a,
            b,
            None,
            {"mAuxOut": aux_bf16},
            (),
            transform_a=None,
            SFA=sf,
        )
        == cfg
    )


@pytest.mark.parametrize(
    "m,n,l,blockscaled,expected",
    [
        # Narrowest token tile covering M; tiles >= 64 use 2-CTA MMA.
        (1, 28672, 1, False, (128, 16, 1)),
        (16, 28672, 1, False, (128, 16, 1)),
        (32, 8192, 1, False, (128, 32, 1)),
        (64, 8192, 1, False, (256, 64, 2)),
        (64, 14336, 1, False, (256, 64, 2)),
        (96, 10240, 1, False, (256, 128, 2)),
        (128, 28672, 1, False, (256, 128, 2)),
        # Split tokens into narrower tile_n when total CTAs fit within 3/4 of 148 SMs (<= 111).
        (32, 4096, 1, False, (128, 16, 1)),  # 32 * 2 = 64 <= 111
        (32, 6144, 1, False, (128, 16, 1)),  # 48 * 2 = 96 <= 111
        (32, 4096, 2, False, (128, 32, 1)),  # 64 * 2 = 128 > 111: no split
        (64, 1024, 1, False, (128, 16, 1)),  # 8 * 4 = 32 <= 111
        (64, 4096, 1, False, (128, 32, 1)),  # 32 * 4 = 128 > 111, 32 * 2 = 64 <= 111
        (64, 6144, 1, False, (128, 32, 1)),  # 48 * 4 = 192 > 111, 48 * 2 = 96 <= 111
        (48, 4096, 1, False, (128, 16, 1)),  # 32 * 3 = 96 <= 111
        (48, 6144, 1, False, (128, 32, 1)),  # 48 * 3 = 144 > 111, 48 * 2 = 96 <= 111
        (96, 4096, 1, False, (128, 32, 1)),  # 32 * 3 = 96 <= 111
        (128, 1024, 1, False, (128, 16, 1)),  # 8 * 8 = 64 <= 111
        (128, 4096, 1, False, (256, 64, 2)),  # 32 * 4 = 128 > 111, 32 * 2 = 64 <= 111
        (128, 6144, 1, False, (256, 64, 2)),  # 48 * 2 = 96 <= 111
        (128, 8192, 1, False, (256, 128, 2)),  # 64 * 2 = 128 > 111: no split
        # Blockscaled token tiles are 64-N granular: (64, 128).
        (1, 4096, 1, True, (256, 64, 2)),
        (64, 28672, 1, True, (256, 64, 2)),
        (96, 4096, 1, True, (256, 64, 2)),  # 32 * 2 = 64 <= 111: split to 64
        (128, 6144, 1, True, (256, 64, 2)),  # 48 * 2 = 96 <= 111: split to 64
        (128, 10240, 1, True, (256, 128, 2)),  # 80 * 2 = 160 > 111: no split
        # Empty / M > 128 keeps the un-swapped defaults.
        (0, 4096, 1, False, None),
        (16, 0, 1, False, None),
        (129, 4096, 1, False, None),
        (256, 4096, 1, True, None),
    ],
)
def test_small_m_swap_selection(m, n, l, blockscaled, expected):
    """Host-only decode-M swap selector check (also runs on H100 CI)."""
    from quack.gemm_config import blockscaled_config_ok, small_m_swap_config
    from quack.gemm_kernel.sm100 import GemmSm100

    c = small_m_swap_config(m, n, 148, 10, blockscaled=blockscaled, l=l)
    if expected is None:
        assert c is None
        return
    assert c.swap_ab and (c.tile_m, c.tile_n, c.cluster_m) == expected
    assert small_m_swap_config(m, n, 148, 11, blockscaled=blockscaled, l=l) == c
    # Public SM100 validity probe agrees with every selected swap config and rejects 2-CTA tile_n=16.
    assert GemmSm100.is_valid_mma_tiler_and_cluster_shape(
        (c.tile_m, c.tile_n, 128), (c.cluster_m, c.cluster_n), blockscaled=blockscaled
    )
    assert not GemmSm100.is_valid_mma_tiler_and_cluster_shape(
        (128, 16, 128), (2, 1), blockscaled=False
    )
    assert not GemmSm100.is_valid_mma_tiler_and_cluster_shape(
        (256, 16, 128), (2, 1), blockscaled=False
    )
    if blockscaled:
        assert blockscaled_config_ok(c)
    for other_cap in (8, 9):
        assert small_m_swap_config(m, n, 148, other_cap, blockscaled=blockscaled, l=l) is None
    assert small_m_swap_config(m, n, 148, 12, blockscaled=True, l=l) is None
    # Explicit split_k counts toward occupancy (32 * 2 * 2 = 128 > 111: no split).
    if (m, n, l, blockscaled) == (64, 4096, 1, False):
        c_sk = small_m_swap_config(m, n, 148, 10, blockscaled=False, l=1, split_k=2)
        assert c_sk.swap_ab and (c_sk.tile_m, c_sk.tile_n, c_sk.cluster_m) == (256, 64, 2)


@pytest.mark.parametrize(
    "m,n,l,split_k,sm_count,blockscaled,expected",
    [
        # M <= 32 always takes 128x32 pingpong without needing sm_count.
        (1, 4096, 1, 1, None, False, 32),
        (32, 14336, 1, 1, 36, False, 32),
        # 36 SMs (wave_budget = 27).
        (128, 512, 1, 1, 36, False, 32),
        (96, 1024, 1, 1, 36, False, 32),
        (128, 1024, 1, 1, 36, False, 64),
        (33, 4096, 1, 1, 36, False, 64),
        (96, 4096, 1, 1, 36, False, None),
        (64, 4096, 1, 1, None, False, 64),
        # 170 SMs (wave_budget = 127).
        (96, 4096, 1, 1, 170, False, 32),
        (128, 4096, 1, 1, 170, False, 64),
        # Batch and split_k count toward weight_tiles.
        (128, 512, 4, 1, 36, False, None),
        (64, 512, 2, 2, 36, False, 64),
        # Blockscaled, empty, and M > 128 return None.
        (16, 4096, 1, 1, 36, True, None),
        (0, 4096, 1, 1, 36, False, None),
        (16, 0, 1, 1, 36, False, None),
        (129, 4096, 1, 1, 36, False, None),
    ],
)
def test_small_m_swap_selection_sm120(m, n, l, split_k, sm_count, blockscaled, expected):
    """Host-only SM120 decode-M swap selector check."""
    from quack.gemm_config import small_m_swap_config

    c = small_m_swap_config(m, n, sm_count, 12, blockscaled=blockscaled, l=l, split_k=split_k)
    if expected is None:
        assert c is None, f"expected None, got {c}"
        return
    assert c is not None
    assert (
        c.swap_ab
        and c.pingpong
        and c.is_dynamic_persistent
        and c.device_capacity == 12
        and (c.tile_m, c.tile_n, c.cluster_m, c.cluster_n) == (128, expected, 1, 1)
    )


def test_get_device_multiprocessor_count_resolves_current_device(monkeypatch):
    """_cuda_device_query keys on resolved device index, not unresolved None / torch.device('cuda')."""
    from types import SimpleNamespace
    import quack.cute_dsl_utils as cdu

    cdu.get_device_multiprocessor_count.cache_clear()
    cdu._get_cuda_device_capacity.cache_clear()
    monkeypatch.delenv("QUACK_ARCH", raising=False)
    cur = {"idx": 0}
    counts = {0: 132, 1: 148}
    caps = {0: (9, 0), 1: (10, 0)}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: cur["idx"])
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(multi_processor_count=counts[idx]),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: caps[idx])
    try:
        assert cdu.get_device_multiprocessor_count(None) == 132
        assert cdu.get_device_multiprocessor_count("cuda") == 132
        assert cdu.get_device_multiprocessor_count(torch.device("cuda")) == 132
        assert cdu.get_device_capacity(None) == (9, 0)
        assert cdu.get_device_capacity("cuda") == (9, 0)
        assert cdu.get_device_capacity(torch.device("cuda")) == (9, 0)
        cur["idx"] = 1
        assert cdu.get_device_multiprocessor_count(None) == 148
        assert cdu.get_device_multiprocessor_count("cuda") == 148
        assert cdu.get_device_multiprocessor_count(torch.device("cuda")) == 148
        assert cdu.get_device_multiprocessor_count("cuda:0") == 132
        assert cdu.get_device_multiprocessor_count(torch.device("cuda:0")) == 132
        assert cdu.get_device_capacity(None) == (10, 0)
        assert cdu.get_device_capacity("cuda") == (10, 0)
        assert cdu.get_device_capacity(torch.device("cuda")) == (10, 0)
        assert cdu.get_device_capacity("cuda:0") == (9, 0)
        assert cdu.get_device_capacity(torch.device("cuda:0")) == (9, 0)
    finally:
        cdu.get_device_multiprocessor_count.cache_clear()
        cdu._get_cuda_device_capacity.cache_clear()


def test_epi_op_swap_ab_properties():
    """EpiOp swap_ab properties fail closed by default and expose duals cleanly."""
    from quack.epilogue.ops import ColVecLoad, RowVecLoad, Scalar, TileLoad, TileStore
    from quack.epilogue.quantize_out import BlockScaleFactorStore
    from quack.epilogue.rotary import rotary_cos_sin_load

    sc = Scalar("alpha")
    assert sc.supports_swap_ab and sc.swap_ab_invariant and sc.swapped_op() is sc
    rv = RowVecLoad("bias")
    cv = ColVecLoad("scale")
    assert rv.supports_swap_ab and not rv.swap_ab_invariant
    assert type(rv.swapped_op()) is ColVecLoad and rv.swapped_op().name == "bias"
    assert cv.supports_swap_ab and not cv.swap_ab_invariant
    assert type(cv.swapped_op()) is RowVecLoad and cv.swapped_op().name == "scale"
    tl = TileLoad("t")
    ts = TileStore("aux")
    assert tl.supports_swap_ab and not tl.swap_ab_invariant and tl.swapped_op() is tl
    assert ts.supports_swap_ab and not ts.swap_ab_invariant and ts.swapped_op() is ts
    # Subclasses and reshaped/gated/predicated/quantized ops fail closed.
    for bad in (
        TileLoad("t", epi_tile_fn=lambda _g, t: t),
        TileStore("aux", epi_tile_fn=lambda _g, t: t),
        TileStore("aux", elems_per_acc=0.5),
        TileStore("aux", elems_per_acc=2),
        TileLoad("t", elems_per_acc=2),
        TileStore("aux", store_pred_fn=lambda _g, _c: True),
        rotary_cos_sin_load("cs", tma=False),
        rotary_cos_sin_load("cs", tma=True),
        BlockScaleFactorStore("mSFD"),
    ):
        assert not bad.supports_swap_ab and not bad.swap_ab_invariant and bad.swapped_op() is None


def test_select_valid_config_small_m_swap(monkeypatch):
    """Unified select_valid_config handles lazy SM query, EpiMods, buckets, SymInts, and vetoes."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.library import head_rmsnorm_epi, linear_act_mod
    from quack.epilogue.ops import ColVecLoad, TileStore
    from quack.epilogue.rotary import rotary_cos_sin_load
    import quack.gemm_interface as gi
    import quack.gemm_runtime.autotune as rt_autotune

    sm_calls = []

    def fake_sm_count(dev):
        sm_calls.append(dev)
        return 148

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(rt_autotune, "get_device_multiprocessor_count", fake_sm_count)
    act_mod = linear_act_mod("silu", gated=False)
    gated_mod = linear_act_mod("swiglu", gated=True)
    reshaped_out_mod = gemm_epilogue(
        outputs=(TileStore("aux", epi_tile_fn=lambda _gemm, tile: tile),)
    )(lambda acc: {"D": acc, "aux": acc})
    rope_elem_mod = gemm_epilogue(ops={"cs": rotary_cos_sin_load("cs", tma=False)})(
        lambda acc, cs: {"D": acc + cs}
    )
    extra_colvec_mod = gemm_epilogue(extra_ops=(ColVecLoad("v"),))(lambda acc: {"D": acc})

    with FakeTensorMode():
        a_fp8 = torch.empty((64, 1024), device="cuda:0", dtype=torch.float8_e4m3fn)
        b_fp8 = torch.empty((1024, 6144), device="cuda:0", dtype=torch.float8_e4m3fn)
        a_bf16 = torch.empty((32, 1024), device="cuda:0", dtype=torch.bfloat16)
        b_bf16 = torch.empty((1024, 6144), device="cuda:0", dtype=torch.bfloat16)
        a_fp32 = torch.empty((16, 1024), device="cuda:0", dtype=torch.float32)
        b_fp32 = torch.empty((1024, 4096), device="cuda:0", dtype=torch.float32)

        # 1. Lazy SM-count guard: SM90, M>128, dense M<=16, blockscaled M<=64, float32, OOB ordinal skip query.
        sm_calls.clear()
        c_sm90 = rt_autotune.select_valid_config(
            None, a_fp8.device, 64, 6144, A=a_fp8, B=b_fp8, device_capacity=9
        )
        assert not c_sm90.swap_ab
        c_large_m = rt_autotune.select_valid_config(
            None, a_fp8.device, 192, 6144, A=a_fp8, B=b_fp8, device_capacity=10
        )
        assert not c_large_m.swap_ab
        c_m16 = rt_autotune.select_valid_config(
            None, a_fp8.device, 16, 6144, A=a_fp8, B=b_fp8, device_capacity=10
        )
        assert c_m16.swap_ab and (c_m16.tile_m, c_m16.tile_n, c_m16.cluster_m) == (128, 16, 1)
        c_bs = rt_autotune.select_valid_config(
            None, a_fp8.device, 64, 6144, A=a_fp8, B=b_fp8, blockscaled=True, device_capacity=10
        )
        assert c_bs.swap_ab and (c_bs.tile_m, c_bs.tile_n, c_bs.cluster_m) == (256, 64, 2)
        c_fp32 = rt_autotune.select_valid_config(
            None, a_fp32.device, 16, 4096, A=a_fp32, B=b_fp32, device_capacity=10
        )
        assert not c_fp32.swap_ab
        a_oob = torch.empty((64, 1024), device="cuda:7", dtype=torch.float8_e4m3fn)
        c_oob = rt_autotune.select_valid_config(
            None, a_oob.device, 64, 6144, A=a_oob, B=b_fp8, device_capacity=10
        )
        assert c_oob.swap_ab and (c_oob.tile_m, c_oob.tile_n, c_oob.cluster_m) == (256, 64, 2)
        assert sm_calls == [], f"unexpected SM count queries: {sm_calls}"

        # 2. Dense FP8/BF16 (M>16) and blockscaled (M>64) query SM count lazily and take the 3/4-wave split tile.
        c_fp8 = rt_autotune.select_valid_config(
            None, a_fp8.device, 64, 6144, A=a_fp8, B=b_fp8, device_capacity=10
        )
        assert c_fp8.swap_ab and (c_fp8.tile_m, c_fp8.tile_n, c_fp8.cluster_m) == (128, 32, 1)
        c_bf16 = rt_autotune.select_valid_config(
            None, a_bf16.device, 32, 6144, A=a_bf16, B=b_bf16, device_capacity=10
        )
        assert c_bf16.swap_ab and (c_bf16.tile_m, c_bf16.tile_n, c_bf16.cluster_m) == (128, 16, 1)
        c_bs128 = rt_autotune.select_valid_config(
            None, a_fp8.device, 128, 6144, A=a_fp8, B=b_fp8, blockscaled=True, device_capacity=10
        )
        assert c_bs128.swap_ab and (c_bs128.tile_m, c_bs128.tile_n, c_bs128.cluster_m) == (
            256,
            64,
            2,
        )
        c_bs128_wide = rt_autotune.select_valid_config(
            None, a_fp8.device, 128, 10240, A=a_fp8, B=b_fp8, blockscaled=True, device_capacity=10
        )
        assert c_bs128_wide.swap_ab and (
            c_bs128_wide.tile_m,
            c_bs128_wide.tile_n,
            c_bs128_wide.cluster_m,
        ) == (256, 128, 2)
        assert len(sm_calls) == 4

        # 3. Element-mode sink-less prepass-less EpiMod gets swap; gated/prepass/sinks/flags stay unswapped.
        c_act = rt_autotune.select_valid_config(
            act_mod, a_fp8.device, 64, 6144, A=a_fp8, B=b_fp8, device_capacity=10
        )
        assert c_act.swap_ab and (c_act.tile_m, c_act.tile_n, c_act.cluster_m) == (128, 32, 1)
        # Omitting optional SF stores is equivalent to an empty binding map,
        # but binding either the main or auxiliary store must still veto swap.
        assert rt_autotune.config_valid(c_act, device_capacity=10, mod=act_mod, operands={})
        sf = torch.empty((1, 1, 1, 32, 4, 4), dtype=torch.float8_e8m0fnu, device=a_fp8.device)
        for name in ("mSFD", "mSFDCol", "mAuxSFD", "mAuxSFDCol"):
            assert not rt_autotune.config_valid(
                c_act, device_capacity=10, mod=act_mod, operands={name: sf}
            )
        c_act_bs = rt_autotune.select_valid_config(
            act_mod, a_fp8.device, 16, 6144, A=a_fp8, B=b_fp8, blockscaled=True, device_capacity=10
        )
        assert c_act_bs.swap_ab and (c_act_bs.tile_m, c_act_bs.tile_n, c_act_bs.cluster_m) == (
            256,
            64,
            2,
        )
        for bad_kwargs in (
            dict(mod=gated_mod),
            dict(mod=head_rmsnorm_epi),
            dict(mod=reshaped_out_mod),
            dict(mod=rope_elem_mod),
            dict(mod=extra_colvec_mod),
            dict(mod=act_mod, split_k=2),
            dict(mod=act_mod, packed_out=True),
            dict(mod=None, sfd=True),
            dict(mod=None, varlen_m=True),
            dict(mod=None, gather_A=True),
            dict(mod=None, allow_small_m_swap=False),
        ):
            mod_arg = bad_kwargs.pop("mod")
            c_bad = rt_autotune.select_valid_config(
                mod_arg, a_fp8.device, 16, 4096, A=a_fp8, B=b_fp8, device_capacity=10, **bad_kwargs
            )
            assert not c_bad.swap_ab, f"expected unswapped for {bad_kwargs}, got {c_bad}"

        # linear allows split_k > 1 with swap_ab (trace-time swap).
        c_def_sk = rt_autotune.select_valid_config(
            gi.linear,
            a_fp8.device,
            64,
            4096,
            A=a_fp8,
            B=b_fp8,
            split_k=2,
            device_capacity=10,
        )
        assert c_def_sk.swap_ab and (c_def_sk.tile_m, c_def_sk.tile_n, c_def_sk.cluster_m) == (
            256,
            64,
            2,
        )

        # Bucketed blockscaled fallback (m_bins) also takes small-M swap when bucket <= 64.
        c_buck = rt_autotune.select_valid_config(
            gi.linear,
            a_fp8.device,
            16,
            4096,
            A=a_fp8,
            B=b_fp8,
            m_bins=(32, 128),
            blockscaled=True,
            device_capacity=10,
        )
        assert c_buck.swap_ab and (c_buck.tile_m, c_buck.tile_n, c_buck.cluster_m) == (256, 64, 2)

    # 4. Dynamic SymInt shapes without m_bins skip swap cleanly without specializing.
    from torch._dynamo.source import ConstantSource

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_symintnode(
            shape_env.create_symbol(16, source=ConstantSource("m")), hint=16
        )
        a_sym = torch.empty((sym_m, 1024), device="cuda:0", dtype=torch.float8_e4m3fn)
        b_sym = torch.empty((1024, 4096), device="cuda:0", dtype=torch.float8_e4m3fn)
        c_sym = rt_autotune.select_valid_config(
            gi.linear, a_sym.device, sym_m, 4096, A=a_sym, B=b_sym, device_capacity=10
        )
        assert not c_sym.swap_ab


def test_default_launch_config_small_m_fp8_swap(monkeypatch):
    """A compiled call without a config uses the SM100 small-M swap default (incl. bias,
    batch, meta)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    import quack.gemm_interface as gi
    import quack.gemm_runtime.autotune as rt_autotune

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(rt_autotune, "get_device_multiprocessor_count", lambda _dev: 148)
    with FakeTensorMode():
        A = torch.empty((64, 1024), device="cuda:0", dtype=torch.float8_e4m3fn)
        B = torch.empty((1024, 4096), device="cuda:0", dtype=torch.float8_e4m3fn)
        bias = torch.empty((4096,), device="cuda:0", dtype=torch.bfloat16)
        cfg = rt_autotune.select_valid_config(
            gi.linear,
            A.device,
            A.shape[-2],
            B.shape[-1],
            A=A,
            B=B,
            operands={"bias": bias},
            device_capacity=10,
        )
        assert cfg.swap_ab and (cfg.tile_m, cfg.tile_n, cfg.cluster_m) == (128, 32, 1)
        A3 = torch.empty((2, 64, 1024), device="cuda:0", dtype=torch.float8_e4m3fn)
        B3 = torch.empty((2, 1024, 4096), device="cuda:0", dtype=torch.float8_e4m3fn)
        cfg3 = rt_autotune.select_valid_config(
            gi.linear,
            A3.device,
            A3.shape[-2],
            B3.shape[-1],
            A=A3,
            B=B3,
            operands={},
            device_capacity=10,
        )
        assert cfg3.swap_ab and (cfg3.tile_m, cfg3.tile_n, cfg3.cluster_m) == (256, 64, 2)
    # Meta tensors degrade cleanly to non-split tile without a CUDA query.
    Am = torch.empty((64, 1024), device="meta", dtype=torch.float8_e4m3fn)
    Bm = torch.empty((1024, 4096), device="meta", dtype=torch.float8_e4m3fn)
    cfg_meta = rt_autotune.select_valid_config(
        gi.linear,
        Am.device,
        Am.shape[-2],
        Bm.shape[-1],
        A=Am,
        B=Bm,
        operands={},
        device_capacity=10,
    )
    assert cfg_meta.swap_ab and (cfg_meta.tile_m, cfg_meta.tile_n, cfg_meta.cluster_m) == (
        256,
        64,
        2,
    )


def test_select_valid_config_small_m_swap_sm120(monkeypatch):
    """SM120 select_valid_config checks lazy SM query, wave splits, vetoes, and blockscaled."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch._dynamo.source import ConstantSource
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from quack.epilogue.library import linear_act_mod
    import quack.gemm_interface as gi
    import quack.gemm_runtime.autotune as rt_autotune

    sm_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        rt_autotune, "get_device_multiprocessor_count", lambda dev: (sm_calls.append(dev), 36)[1]
    )
    sel = lambda mod, a, b, m, n, **kw: rt_autotune.select_valid_config(
        mod, a.device, m, n, A=a, B=b, device_capacity=12, **kw
    )

    with FakeTensorMode():
        a_bf16 = torch.empty((32, 1024), device="cuda:0", dtype=torch.bfloat16)
        b_bf16 = torch.empty((1024, 4096), device="cuda:0", dtype=torch.bfloat16)
        a_fp8 = torch.empty((64, 1024), device="cuda:0", dtype=torch.float8_e4m3fn)
        b_fp8 = torch.empty((1024, 4096), device="cuda:0", dtype=torch.float8_e4m3fn)
        a_fp32 = torch.empty((16, 1024), device="cuda:0", dtype=torch.float32)
        b_fp32 = torch.empty((1024, 4096), device="cuda:0", dtype=torch.float32)

        # Lazy SM-count guard: M <= 32, blockscaled, fp32, M > 128 skip SM query.
        c = sel(None, a_bf16, b_bf16, 32, 4096)
        assert c.swap_ab and c.pingpong and (c.tile_m, c.tile_n) == (128, 32)
        for args, kw in (
            ((None, a_fp8, b_fp8, 16, 4096), dict(blockscaled=True)),
            ((None, a_fp8, b_fp8, 64, 4096), dict(blockscaled=True)),
            ((None, a_fp32, b_fp32, 16, 4096), {}),
            ((None, a_bf16, b_bf16, 129, 4096), {}),
        ):
            assert not sel(*args, **kw).swap_ab
        assert sm_calls == []

        # M > 32 queries SM count lazily and applies 36-SM wave split.
        assert (sel(None, a_fp8, b_fp8, 96, 512).tile_n, len(sm_calls)) == (32, 1)
        assert (sel(None, a_fp8, b_fp8, 64, 4096).tile_n, len(sm_calls)) == (64, 2)
        assert not sel(None, a_fp8, b_fp8, 96, 4096).swap_ab and len(sm_calls) == 3

        # Epilogue, bias, split_k, batch, m_bins, and veto coverage.
        bias = torch.empty((4096,), device="cuda:0", dtype=torch.bfloat16)
        assert sel(linear_act_mod("silu", gated=False), a_fp8, b_fp8, 64, 4096).tile_n == 64
        assert sel(gi.linear, a_fp8, b_fp8, 32, 4096, operands={"bias": bias}).tile_n == 32
        assert sel(gi.linear, a_fp8, b_fp8, 64, 512, split_k=2).tile_n == 32
        a3 = torch.empty((4, 64, 1024), device="cuda:0", dtype=torch.bfloat16)
        b3 = torch.empty((4, 1024, 4096), device="cuda:0", dtype=torch.bfloat16)
        assert sel(gi.linear, a3, b3, 64, 4096).tile_n == 64
        assert sel(gi.linear, a_fp8, b_fp8, 16, 4096, m_bins=(32, 128)).tile_n == 32
        assert not sel(linear_act_mod("swiglu", gated=True), a_fp8, b_fp8, 16, 4096).swap_ab
        assert not sel(None, a_fp8, b_fp8, 16, 4096, allow_small_m_swap=False).swap_ab

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_symintnode(
            shape_env.create_symbol(16, source=ConstantSource("m_sm120")), hint=16
        )
        a_sym = torch.empty((sym_m, 1024), device="cuda:0", dtype=torch.bfloat16)
        b_sym = torch.empty((1024, 4096), device="cuda:0", dtype=torch.bfloat16)
        assert not sel(gi.linear, a_sym, b_sym, sym_m, 4096).swap_ab

    am = torch.empty((64, 1024), device="meta", dtype=torch.bfloat16)
    bm = torch.empty((1024, 4096), device="meta", dtype=torch.bfloat16)
    assert sel(gi.linear, am, bm, 64, 4096).tile_n == 64
    assert not sel(gi.linear, am, bm, 96, 4096).swap_ab
