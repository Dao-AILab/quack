# Copyright (c) 2025, Tri Dao.

from enum import Enum
from typing import Type, Union

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils_og
import cutlass.utils.rubin_helpers as rubin_helpers
from cutlass.cutlass_dsl import Numeric, dsl_user_op
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05


class MmaKind(Enum):
    """tcgen05 MMA kinds (PTX ``kind::<value>``)."""

    F16 = "f16"
    TF32 = "tf32"
    F8F6F4 = "f8f6f4"
    MXF8F6F4 = "mxf8f6f4"
    MXF4NVF4 = "mxf4nvf4"

    @property
    def k_element_bits(self) -> int:
        """Bits per K element as the instruction reads it; mxf8f6f4 reads fp4/fp6
        operands from byte containers."""
        return {
            MmaKind.F16: 16,
            MmaKind.TF32: 32,
            MmaKind.F8F6F4: 8,
            MmaKind.MXF8F6F4: 8,
            MmaKind.MXF4NVF4: 4,
        }[self]

    @staticmethod
    def for_operands(a_dtype, b_dtype, blockscaled: bool) -> "MmaKind":
        """kind::mxf4nvf4 is one atom for both-packed-fp4 pairs (vec 32 e8m0 = mxfp4,
        vec 16 = nvfp4); other blockscaled pairs (mixed, fp6) are kind::mxf8f6f4. Mirrors
        quack.blockscaled.operand.mma_kind_for_pair; test_mma_kind_mirrors_kernel_kind
        pins the correspondence."""
        if blockscaled:
            both_fp4 = a_dtype is cutlass.Float4E2M1FN and b_dtype is cutlass.Float4E2M1FN
            return MmaKind.MXF4NVF4 if both_fp4 else MmaKind.MXF8F6F4
        return {8: MmaKind.F8F6F4, 16: MmaKind.F16, 32: MmaKind.TF32}[a_dtype.width]


def make_tiled_mma(
    kind: MmaKind,
    inst_mnk,
    a_dtype,
    b_dtype,
    a_major,
    b_major,
    cta_group,
    acc_dtype=cutlass.Float32,
    sf_dtype=None,
    sf_vec_size=None,
    breuse=False,
) -> cute.TiledMma:
    """tcgen05 tiled MMA for one instruction shape (M, N, K). K, in operand bits, selects
    the form: 256 on SM10x, 512 for sm_107's fp8/fp4 forms.

    ``breuse`` (Rubin B-collector keep/reuse, tiler_M = 2*inst_M) returns
    the Rubin wrapper whose ``with_bkeep()``/``with_breuse()`` derive the
    FILL/LASTUSE pair. 2-CTA breuse needs the M permutation
    ``(inst_M//2, 2, 2):(1, inst_M, inst_M//2)`` (per-CTA rows, CTA index,
    REST_M half) so each CTA's two halves are one contiguous 256-row block
    instead of interleaved; 1-CTA is already contiguous (CUTLASS Rubin
    dense/blockscaled examples)."""
    k_bits = inst_mnk[2] * kind.k_element_bits
    if breuse:
        assert k_bits == 512, f"breuse requires the 512-bit wide-K form, got {k_bits}-bit"
    if k_bits == 512:
        permutation_mnk = None
        if breuse and cta_group is tcgen05.CtaGroup.TWO:
            inst_m, inst_n, inst_k = inst_mnk
            permutation_mnk = (
                cute.make_layout((inst_m // 2, 2, 2), stride=(1, inst_m, inst_m // 2)),
                inst_n,
                inst_k,
            )
        if kind is MmaKind.F8F6F4:
            fp8 = (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
            assert a_dtype in fp8 and b_dtype in fp8, (
                f"512-bit kind::f8f6f4 is fp8-only (int8/uint8 are kind::i8), "
                f"got {a_dtype} x {b_dtype}"
            )
            return rubin_helpers.make_trivial_tiled_mma(
                a_dtype,
                b_dtype,
                a_major,
                b_major,
                acc_dtype,
                cta_group,
                inst_mnk,
                permutation_mnk=permutation_mnk,
            )
        return rubin_helpers.make_blockscaled_trivial_tiled_mma(
            a_dtype,
            b_dtype,
            a_major,
            b_major,
            sf_dtype,
            sf_vec_size,
            cta_group,
            inst_mnk,
            permutation_mnk=permutation_mnk,
        )
    # 384-bit (K96 mxf4nvf4) exists in the DSL op but is deliberately not
    # selected anywhere; see GemmSm100._mma_inst_bits_k.
    assert k_bits == 256, f"no tcgen05 kind::{kind.value} form with {k_bits}-bit K"
    if kind is MmaKind.MXF4NVF4 and sf_vec_size == 32 and sf_dtype is not cutlass.Float8E8M0FNU:
        # The DSL's vec-32 op (MmaMXF4Op) hard-codes e8m0 scales and would silently use them.
        raise ValueError(f"kind::mxf4nvf4 with sf_vec_size 32 needs e8m0 scales, got {sf_dtype}")
    if kind in (MmaKind.MXF4NVF4, MmaKind.MXF8F6F4):
        # Both fp4 scale configs lower to kind::mxf4nvf4; the helper picks the op by vec size.
        return sm100_utils_og.make_blockscaled_trivial_tiled_mma(
            a_dtype, b_dtype, a_major, b_major, sf_dtype, sf_vec_size, cta_group, inst_mnk[:2]
        )
    return sm100_utils_og.make_trivial_tiled_mma(
        a_dtype, b_dtype, a_major, b_major, acc_dtype, cta_group, inst_mnk[:2]
    )


@dsl_user_op
def make_smem_layout_cpasync_a(
    tiled_mma: cute.TiledMma,
    mma_tiler_mnk: cute.Tile,
    a_dtype: Type[Numeric],
    num_stages: int,
    *,
    loc=None,
    ip=None,
) -> Union[cute.Layout, cute.ComposedLayout]:
    """
    :param tiled_mma: The tiled MMA used to partition tensor A
    :type tiled_mma: cute.TiledMma
    :param mma_tiler_mnk: The MMA tile shape
    :type mma_tiler_mnk: cute.cute.Tile
    :param a_dtype: The element type for tensor A
    :type a_dtype: Type[Numeric]
    :param num_stages: The number of pipeline stages for tensor A
    :type num_stages: int

    :return: SMEM layout for tensor A
    :rtype: Union[cute.Layout, cute.ComposedLayout]
    """

    is_k_major = tiled_mma.op.a_major_mode == OperandMajorMode.K
    a_smem_shape = tiled_mma.partition_shape_A(
        cute.dice(mma_tiler_mnk, (1, None, 1), loc=loc, ip=ip)
    )
    a_smem_shape_mn_k = (
        cute.size(a_smem_shape[0][0], loc=loc, ip=ip) * a_smem_shape[1],
        cute.size(a_smem_shape[0][1], loc=loc, ip=ip) * a_smem_shape[2],
    )
    a_smem_layout_atom = sm100_utils_og.make_smem_layout_atom(
        sm100_utils_og.get_smem_layout_atom_ab(
            tiled_mma.op.a_major_mode,
            a_dtype,
            a_smem_shape_mn_k,
            loc=loc,
            ip=ip,
        ),
        a_dtype,
        loc=loc,
        ip=ip,
    )
    a_smem_layout_staged = cute.tile_to_shape(
        a_smem_layout_atom,
        cute.append(a_smem_shape_mn_k, num_stages, loc=loc, ip=ip),
        order=((1, 0, 2) if not is_k_major else (0, 1, 2)),
        loc=loc,
        ip=ip,
    )
    return a_smem_layout_staged


@dsl_user_op
def make_smem_layout_atom_tma_gather_a(
    tiled_mma: cute.TiledMma,
    mma_tiler_mnk: cute.Tile,
    a_dtype: Type[Numeric],
    *,
    loc=None,
    ip=None,
) -> Union[cute.Layout, cute.ComposedLayout]:
    """SMEM load layout atom for A with TMA gather4."""
    is_k_major = tiled_mma.op.a_major_mode == OperandMajorMode.K
    a_smem_shape = tiled_mma.partition_shape_A(
        cute.dice(mma_tiler_mnk, (1, None, 1), loc=loc, ip=ip)
    )
    a_smem_shape_mn_k = (
        cute.size(a_smem_shape[0][0], loc=loc, ip=ip) * a_smem_shape[1],
        cute.size(a_smem_shape[0][1], loc=loc, ip=ip) * a_smem_shape[2],
    )
    # e,g., S<3, 4, 3> o  0 o (8, 64):(64, 1) for k_major
    # e,g., S<3, 4, 3> o  0 o (64, 8):(1, 64) for m_major
    a_smem_layout_atom = sm100_utils_og.make_smem_layout_atom(
        sm100_utils_og.get_smem_layout_atom_ab(
            tiled_mma.op.a_major_mode, a_dtype, a_smem_shape_mn_k, loc=loc, ip=ip
        ),
        a_dtype,
        loc=loc,
        ip=ip,
    )
    swizzle = a_smem_layout_atom.inner
    smem_layout = a_smem_layout_atom.outer
    if is_k_major:
        # Replace M-dim with 4 for gather4, keep original strides
        a_smem_layout_atom = cute.make_composed_layout(
            swizzle,
            0,
            cute.make_layout((4, smem_layout.shape[1]), stride=smem_layout.stride, loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    else:
        # Replace K-dim with 4 for gather4, keep original strides
        a_smem_layout_atom = cute.make_composed_layout(
            swizzle,
            0,
            cute.make_layout((smem_layout.shape[0], 4), stride=smem_layout.stride, loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    return a_smem_layout_atom


@dsl_user_op
def make_smem_layout_tma_gather_a(
    tiled_mma: cute.TiledMma,
    mma_tiler_mnk: cute.Tile,
    a_dtype: Type[Numeric],
    num_stages: int,
    *,
    loc=None,
    ip=None,
) -> Union[cute.Layout, cute.ComposedLayout]:
    """SMEM load layout for A with TMA gather4."""
    is_k_major = tiled_mma.op.a_major_mode == OperandMajorMode.K
    a_smem_shape = tiled_mma.partition_shape_A(
        cute.dice(mma_tiler_mnk, (1, None, 1), loc=loc, ip=ip)
    )
    a_smem_shape_mn_k = (
        cute.size(a_smem_shape[0][0], loc=loc, ip=ip) * a_smem_shape[1],
        cute.size(a_smem_shape[0][1], loc=loc, ip=ip) * a_smem_shape[2],
    )
    a_smem_layout_atom = make_smem_layout_atom_tma_gather_a(
        tiled_mma, mma_tiler_mnk, a_dtype, loc=loc, ip=ip
    )
    a_smem_layout_staged = cute.tile_to_shape(
        a_smem_layout_atom,
        cute.append(a_smem_shape_mn_k, num_stages, loc=loc, ip=ip),
        order=(1, 0, 2) if not is_k_major else (0, 1, 2),
        loc=loc,
        ip=ip,
    )
    return a_smem_layout_staged
