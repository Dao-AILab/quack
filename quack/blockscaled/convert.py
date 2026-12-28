# Copyright (c) 2026, Tri Dao.
"""Device-side register conversions and narrow-float / packed-bf16x2 helpers.

Includes:
- Blackwell sub-byte (FP6/FP4) -> FP8 register conversions (``ldsm.b4x16_p64`` /
  ``ldsm.b6x16_p32`` byte-unpacked lanes) and U4 nibble packing.
- Narrow-float & integer -> BF16 / FP8 register decoders (E2M1, INT4, INT8,
  E4M3, E8M0/E4M3 scale pairs) using ``cutlass.experimental.primitives`` / MLIR
  dialects where SASS is identical to inline PTX, with inline PTX retained only
  where the dialect lacks byte-lane unpack or optimization barriers.
- Packed ``bf16x2`` arithmetic (add/mul/fma with lane broadcast) and constant
  pinning helpers.
- Software FP32 <-> E8M0 and FP32 -> E2M1 (RN + satfinite) register converters
  for pre-SM100 targets (``sm_80``, ``sm_89``, ``sm_90a``), plus shared
  ``f16x2`` conversion/clamp primitives.
"""

from typing import Tuple, Type

import cutlass
import cutlass.cute as cute
from cutlass import Arch, BFloat16, Float16, Float32, Int8, Int16, Int32, Uint32, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op, target_version
from cutlass.experimental import primitives as prims
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith, llvm, math as mlir_math, nvvm, vector
from cutlass._mlir_helpers.vector import Vector

from quack.cute_dsl_utils import get_compile_target_capacity


__all__ = [
    "promoted_fp8_dtype",
    "cvt_e3m2x4_to_e5m2x4",
    "cvt_e2m3x4_to_e4m3x4",
    "cvt_e2m1x4_to_e5m2x4",
    "cvt_subbyte_x4_to_fp8x4",
    "pack_u4x8",
    "arch_has_bf16_narrow_cvt",
    "arch_has_e2m1_cvt",
    "use_s2f6_int_cvt",
    "asm_i32",
    "prmt",
    "i32_as_f32",
    "cvt_f32x2_f16x2_satfinite",
    "abs_f16x2",
    "min_f16x2",
    "max_f16x2",
    "cvt_f32x4_e2m1x4_rn_sw",
    "cvt_f32x8_e2m1x8_rn_sw",
    "cvt_f32_e8m0_rp_sw",
    "cvt_e8m0_f32_sw",
    "lop3_or_and",
    "lop3_and_imm_or",
    "imad_lo",
    "add_bf16x2",
    "mul_bf16x2",
    "mul_bf16x2_bcast",
    "add_bf16x2_bcast",
    "fma_bf16x2_bcast",
    "mov_b32_vreg",
    "pin_b32_vreg",
    "make_decode_luts",
    "decode_e2m1x8_to_bf16x8_cvt",
    "decode_e2m1x8_mul_e8m0pair_cvt",
    "decode_e2m1x8_to_bf16x8",
    "make_i4_decode_consts",
    "decode_u4x8_to_magicx8",
    "decode_u4b8x8_to_bf16x8_cvt",
    "decode_u4b8x8_to_bf16x8",
    "make_e4m3_luts",
    "decode_u4b8x8_to_e4m3x8_biased",
    "decode_i4smx8_to_e4m3x8",
    "e4m3x4_pack_f32",
    "build_i4sm_scaled_luts",
    "decode_i4smx8_scaled_e4m3x8",
    "decode_i8x4_to_bf16x4_dp4a",
    "decode_i8x4_to_bf16x4_cvt",
    "decode_i8x4_to_bf16x4",
    "e4m3x2_to_bf16x2",
    "decode_e4m3x4_to_bf16x4",
    "sf_e8m0_pair_to_bf16x2",
    "sf_pair_to_bf16x2",
]


# ---------------------------------------------------------------------------
# LUT tables & bit helpers
# ---------------------------------------------------------------------------

# bf16 bit patterns of the 8 e2m1 magnitudes, split into lo/hi bytes for prmt
# tables: [0, 0.5, 1, 1.5, 2, 3, 4, 6] -> 0x0000 3F00 3F80 3FC0 4000 4040 4080 40C0
_BF16_MAG_LO = [0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0]
_BF16_MAG_HI = [0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40]

# e4m3 byte patterns of integer magnitudes 0..7 for the sign-magnitude int4
# (W4A8) decode: [0, 1, 2, 3, 4, 5, 6, 7]
_E4M3_MAG = [0x00, 0x38, 0x40, 0x44, 0x48, 0x4A, 0x4C, 0x4E]


def _s32(v: int) -> int:
    """Wrap an unsigned 32-bit literal into Int32 range."""
    return v - (1 << 32) if v >= (1 << 31) else v


def _s16(v: int) -> int:
    """Wrap an unsigned 16-bit literal into Int16 range."""
    return v - (1 << 16) if v >= (1 << 15) else v


def _pack_table(bytes8):
    lo = 0
    for i, b in enumerate(bytes8[:4]):
        lo |= b << (8 * i)
    hi = 0
    for i, b in enumerate(bytes8[4:]):
        hi |= b << (8 * i)
    return _s32(lo), _s32(hi)


LUT_LO_A, LUT_LO_B = _pack_table(_BF16_MAG_LO)
LUT_HI_A, LUT_HI_B = _pack_table(_BF16_MAG_HI)
_SIGN_MASK = _s32(0x80808080)
E4M3_LUT_A, E4M3_LUT_B = _pack_table(_E4M3_MAG)


# ---------------------------------------------------------------------------
# Target capability predicates
# ---------------------------------------------------------------------------


def arch_has_bf16_narrow_cvt() -> bool:
    """True on Blackwell-family targets with an ``a``/``f`` suffix
    (sm_100/103/110/120/121 a/f; bare sm_100/sm_120 are rejected by ptxas): the
    PTX 9.2 direct fp4/fp8 -> bf16x2 converts (SASS F2FP.BF16.E2M1/E4M3,
    optional fused ue8m0 scale) are available. Measured on RTX 5090: the hw
    convert decodes e2m1 at 2.0x the prmt-LUT sequence's rate (2.45x with
    the fused scale) and e4m3 at 1.6x the f16-route — both are shorter AND
    faster, so the arch check is the only gate."""
    arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    return arch >= Arch.sm_100 and arch.suffix in ("a", "f")


def arch_has_e2m1_cvt() -> bool:
    """True iff the compile target has cvt.rn.satfinite.e2m1x2.f32, and the e8m0 cvts
    (cvt.rp.ue8m0x2.f32, cvt.rn.bf16x2.ue8m0x2), which exist on the same targets.

    Every arch/family-specific sm_100+ target at PTX ISA >= 9.0 (probed with
    ptxas 13.3/13.5: sm_100a/f, sm_103a, sm_110a, sm_120a/f, sm_121a assemble
    it, while generic sm_100/sm_120 without an a/f suffix are rejected). The
    pre-100 targets (sm_80..sm_90a) have no f32 -> e2m1 or e8m0 cvt at all.
    """
    arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    return arch >= Arch.sm_100 and arch.suffix in ("a", "f")


def use_s2f6_int_cvt() -> bool:
    """True when the int4/int8 -> bf16 integer decodes take the Blackwell
    scaled fixed-point converter (cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2
    .s2f6x2, one F2FP.BF16.S2_6 per pair). Two gates on top of the fp4/fp8
    family's arch check: the s2f6 source type needs PTX ISA 9.1 (CUDA 13.1),
    and the COMPILE-TARGET arch is what matters — under the QUACK_ARCH=120-on-H100
    proxy ptxas still targets the physical sm_90a, so this must stay off there.
    Single predicate shared by the device decode branch, make_i4_decode_consts,
    AND the host repack word order (repack_int4_weight(s2f6=...))."""
    return get_compile_target_capacity()[0] >= 10 and target_version(min_version="13.1")


# ---------------------------------------------------------------------------
# Low-level register ops & packed bf16x2 arithmetic
# ---------------------------------------------------------------------------


def asm_i32(operands, asm, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        T.i32(), operands, asm, constraints, has_side_effects=False, loc=loc, ip=ip
    )


@dsl_user_op
def prmt(a: Int32, b: Int32, sel: Int32, *, loc=None, ip=None) -> Int32:
    # Not cute.arch.prmt: that wrapper emits its asm with has_side_effects=True,
    # blocking LLVM CSE/hoisting. nvvm.prmt is Pure and keeps immediate selectors
    # as SASS immediates. prmt.b32 d, a, b, c reads {b:a} bytes selected by c.
    return prims.prmt(a, sel, prims.PermuteMode.DEFAULT, hi=b, loc=loc, ip=ip)


@dsl_user_op
def i32_as_f32(v: Int32, *, loc=None, ip=None):
    """Bitcast an Int32 register to Float32 (arith.bitcast, zero instructions)."""
    return Int32(v).bitcast(Float32, loc=loc, ip=ip)


@cute.jit
def lop3_or_and(a: Int32, b: Int32, mask: Int32) -> Int32:
    """a | (b & mask) in one LOP3. PTX immLut convention: a -> 0xF0,
    b -> 0xCC, c -> 0xAA, so f = a | (b & c) = 0xF0 | (0xCC & 0xAA)."""
    return cute.arch.lop3(a, b, mask, 0xF0 | (0xCC & 0xAA))


@cute.jit
def lop3_and_imm_or(a: Int32, mask: int, orval: Int32) -> Int32:
    """(a & mask) | orval in one LOP3; mask is a compile-time constant (ptxas
    folds it to the LOP3 immediate form), orval a register (pass a pinned
    vreg so ptxas cannot UR-remat it)."""
    return cute.arch.lop3(a, Int32(_s32(mask)), orval, (0xF0 & 0xCC) | 0xAA)


@dsl_user_op
def imad_lo(a: Int32, b: int, c: int, *, loc=None, ip=None) -> Int32:
    """a * b + c (b, c compile-time immediates) via mad.lo.s32: a single
    FMA-pipe IMAD, keeping shift+bias work off the (busier) ALU pipe."""
    res = asm_i32(
        [Int32(a).ir_value(loc=loc, ip=ip)],
        f"mad.lo.s32 $0, $1, {b}, {_s32(c)};",
        "=r,r",
        loc=loc,
        ip=ip,
    )
    return Int32(res)


def _i32_to_bf16x2_ir(x: Int32, *, loc=None, ip=None):
    return (
        Vector.from_elements([Int32(x)], Int32, loc=loc, ip=ip)
        .bitcast(BFloat16, loc=loc, ip=ip)
        .ir_value(loc=loc, ip=ip)
    )


def _bf16x2_ir_to_i32(v, *, loc=None, ip=None) -> Int32:
    return Int32(Vector[BFloat16, 2](v).bitcast(Int32, loc=loc, ip=ip)[0])


def _extract_i8x2_ir(x: Int32, byte_offset: int, *, loc=None, ip=None):
    v4 = Vector.from_elements([Int32(x)], Int32, loc=loc, ip=ip).bitcast(Int8, loc=loc, ip=ip)
    v4_ir = v4.ir_value(loc=loc, ip=ip)
    i8x2 = ir.VectorType.get([2], T.i8())
    return vector.extract_strided_slice(i8x2, v4_ir, [byte_offset], [2], [1], loc=loc, ip=ip)


@dsl_user_op
def add_bf16x2(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    va = _i32_to_bf16x2_ir(a, loc=loc, ip=ip)
    vb = _i32_to_bf16x2_ir(b, loc=loc, ip=ip)
    return _bf16x2_ir_to_i32(arith.addf(va, vb, loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def mul_bf16x2(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    va = _i32_to_bf16x2_ir(a, loc=loc, ip=ip)
    vb = _i32_to_bf16x2_ir(b, loc=loc, ip=ip)
    return _bf16x2_ir_to_i32(arith.mulf(va, vb, loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def mul_bf16x2_bcast(
    a: Int32, pair: Int32, hi: cutlass.Constexpr[bool], *, loc=None, ip=None
) -> Int32:
    """a (bf16x2) times a single bf16 lane of `pair` broadcast to both lanes.
    Lowers to a single HMUL2.BF16_V2 with .H0_H0 / .H1_H1 source swizzle."""
    va = _i32_to_bf16x2_ir(a, loc=loc, ip=ip)
    vp = _i32_to_bf16x2_ir(pair, loc=loc, ip=ip)
    idx = 1 if hi else 0
    vb = vector.shuffle(vp, vp, [idx, idx], loc=loc, ip=ip)
    return _bf16x2_ir_to_i32(arith.mulf(va, vb, loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def add_bf16x2_bcast(
    a: Int32, pair: Int32, hi: cutlass.Constexpr[bool], *, loc=None, ip=None
) -> Int32:
    """a (bf16x2) plus a single bf16 lane of `pair` broadcast to both lanes.
    Lowers to a single HADD2.BF16_V2 with .H0_H0 / .H1_H1 source swizzle."""
    va = _i32_to_bf16x2_ir(a, loc=loc, ip=ip)
    vp = _i32_to_bf16x2_ir(pair, loc=loc, ip=ip)
    idx = 1 if hi else 0
    vb = vector.shuffle(vp, vp, [idx, idx], loc=loc, ip=ip)
    return _bf16x2_ir_to_i32(arith.addf(va, vb, loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def fma_bf16x2_bcast(
    a: Int32, s_pair: Int32, b_pair: Int32, hi: cutlass.Constexpr[bool], *, loc=None, ip=None
) -> Int32:
    """a * s_lane + b_lane with one bf16 lane of each pair broadcast (single
    HFMA2.BF16_V2 with .H0_H0 / .H1_H1 source swizzles)."""
    va = _i32_to_bf16x2_ir(a, loc=loc, ip=ip)
    vs = _i32_to_bf16x2_ir(s_pair, loc=loc, ip=ip)
    vb = _i32_to_bf16x2_ir(b_pair, loc=loc, ip=ip)
    idx = 1 if hi else 0
    ss = vector.shuffle(vs, vs, [idx, idx], loc=loc, ip=ip)
    bb = vector.shuffle(vb, vb, [idx, idx], loc=loc, ip=ip)
    return _bf16x2_ir_to_i32(mlir_math.fma(va, ss, bb, loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def mov_b32_vreg(v: int, *, loc=None, ip=None) -> Int32:
    """Materialize a constant in a vector register via inline asm, so LLVM
    cannot fold it into consumers (observed: ~12 IMAD.U32 R,RZ,RZ,UR per
    k-tile without this). ptxas still sees a plain mov-immediate, so under
    register pressure it may STILL demote the value to a uniform register
    and remat it UR->R at each vector consumer — when that happens (dump the
    SASS), use pin_b32_vreg instead."""
    res = llvm.inline_asm(
        T.i32(),
        [],
        f"mov.b32 $0, {v & 0xFFFFFFFF:#x};",
        "=r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def pin_b32_vreg(v: int, *, loc=None, ip=None) -> Int32:
    """Materialize a constant in a vector register laundered through %tid.x
    ((tid & 0x80000000) | v in one LOP3 — tid bit 31 is always 0, so the
    value is exact). The formal tid dependence makes the value non-uniform
    and non-rematerializable to ptxas: unlike mov_b32_vreg it survives
    register pressure (observed: 4-6 IMAD.U32 UR->R remats per decode block
    of the e2m1 LUT A-halves at the (128, 16) occupancy-2 budget). Do NOT
    use for constants that can ride an instruction's immediate slot (e.g.
    the LUT B-halves): laundering forces them into a live register."""
    res = llvm.inline_asm(
        T.i32(),
        [],
        "{.reg .b32 t; mov.u32 t, %tid.x; "
        f"lop3.b32 $0, t, 0x80000000, {v & 0xFFFFFFFF:#x}, 0xEA;}}",
        "=r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


# ---------------------------------------------------------------------------
# Sub-byte (FP6/FP4) -> FP8 register promotion & U4 nibble packing (Blackwell)
# ---------------------------------------------------------------------------


def promoted_fp8_dtype(src_dtype: Type[cutlass.Numeric]) -> Type[cutlass.Numeric]:
    """Exact lossless FP8 target dtype for a sub-byte MX dtype (no scale change)."""
    if src_dtype is cutlass.Float6E2M3FN:
        return cutlass.Float8E4M3FN
    if src_dtype in (cutlass.Float6E3M2FN, cutlass.Float4E2M1FN):
        return cutlass.Float8E5M2
    raise TypeError(f"Unsupported sub-byte dtype for FP8 promotion: {src_dtype}")


@dsl_user_op
def _f6x4_to_f16x2_pair(
    x: Int32, src_dtype: Type[cutlass.Numeric], *, loc=None, ip=None
) -> Tuple[Vector, Vector]:
    """Unpack four zero-extended FP6 lanes in an Int32 into two Vector[Float16, 2].

    Calls nvvm.convert_f6x2_to_f16x2 directly: prims.convert's f6x2->f16x2 path
    validates bit-width equality on a 6-bit Vector rather than an 8-bit carrier,
    and prims.cvt_packfloat introduces extra SHFs (E2M1) or 16-32 B spills (E2M3)
    in the 240-reg pingpong mainloop.
    """
    b01 = _extract_i8x2_ir(x, 0, loc=loc, ip=ip)
    b23 = _extract_i8x2_ir(x, 2, loc=loc, ip=ip)
    f16x2 = ir.VectorType.get([2], T.f16())
    src_ty = ir.TypeAttr.get(src_dtype.mlir_type)
    return (
        Vector[Float16, 2](nvvm.convert_f6x2_to_f16x2(f16x2, b01, src_ty, loc=loc, ip=ip)),
        Vector[Float16, 2](nvvm.convert_f6x2_to_f16x2(f16x2, b23, src_ty, loc=loc, ip=ip)),
    )


@dsl_user_op
def _f16x2_pair_hi_bytes(h0: Vector, h1: Vector, *, loc=None, ip=None) -> Int32:
    """High bytes of four exact f16 values -> four E5M2 bytes (1 PRMT)."""
    return prims.prmt(
        h0.bitcast(Int32, loc=loc, ip=ip)[0],
        0x7531,
        prims.PermuteMode.DEFAULT,
        hi=h1.bitcast(Int32, loc=loc, ip=ip)[0],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cvt_e3m2x4_to_e5m2x4(x: Int32, *, loc=None, ip=None) -> Int32:
    """Four zero-extended E3M2 lanes -> exact E5M2 bytes (3 SASS: 2 F2FP + PRMT).

    Every E3M2 value (including +-0 and subnormals) is exact in f16 with its low
    byte 0x00 and its high byte bit-identical to E5M2 (same 5-bit exp, bias 15).
    """
    h0, h1 = _f6x4_to_f16x2_pair(x, cutlass.Float6E3M2FN, loc=loc, ip=ip)
    return _f16x2_pair_hi_bytes(h0, h1, loc=loc, ip=ip)


@dsl_user_op
def cvt_e2m3x4_to_e4m3x4(x: Int32, *, loc=None, ip=None) -> Int32:
    """Four zero-extended E2M3 lanes -> exact E4M3 bytes (4 SASS: 4 F2FP, 0 PRMT).

    ptxas lowers the two prims.convert f16x2->e4m3x2 ops + i16x2 pack into two
    F2FP.SATFINITE.E4M3.F16.UNPACK_B_MERGE_C instructions directly into $0.
    """
    h0, h1 = _f6x4_to_f16x2_pair(x, cutlass.Float6E2M3FN, loc=loc, ip=ip)
    r0 = prims.convert(
        h0,
        cutlass.Float8E4M3FN,
        rnd=prims.FPRoundingMode.RN,
        sat=prims.SaturationMode.SATFINITE,
        loc=loc,
        ip=ip,
    )
    r1 = prims.convert(
        h1,
        cutlass.Float8E4M3FN,
        rnd=prims.FPRoundingMode.RN,
        sat=prims.SaturationMode.SATFINITE,
        loc=loc,
        ip=ip,
    )
    return Int32(
        Vector.from_elements([r0, r1], Int16, loc=loc, ip=ip).bitcast(Int32, loc=loc, ip=ip)[0]
    )


@dsl_user_op
def cvt_e2m1x4_to_e5m2x4(x: Int32, *, loc=None, ip=None) -> Int32:
    """Four zero-extended E2M1 lanes -> exact E5M2 bytes (4 SASS: IMAD/SHF + 2 F2FP + PRMT).

    E2M1 and E2M3 share the same 2-bit exponent (bias 1), so E2M1 << 2 is exact
    E2M3 for all 16 codes (including +-0 and +-0.5). E2M1 has 1 mantissa bit, so
    its f16 high byte is exact E5M2 with low byte 0x00.
    """
    h0, h1 = _f6x4_to_f16x2_pair(Int32(x) << Int32(2), cutlass.Float6E2M3FN, loc=loc, ip=ip)
    return _f16x2_pair_hi_bytes(h0, h1, loc=loc, ip=ip)


def cvt_subbyte_x4_to_fp8x4(x: Int32, src_dtype: Type[cutlass.Numeric]) -> Int32:
    """Four zero-extended U4/U6 lanes -> exact FP8 bytes, no scale adjustment."""
    if src_dtype is cutlass.Float4E2M1FN:
        return cvt_e2m1x4_to_e5m2x4(x)
    if src_dtype is cutlass.Float6E2M3FN:
        return cvt_e2m3x4_to_e4m3x4(x)
    if src_dtype is cutlass.Float6E3M2FN:
        return cvt_e3m2x4_to_e5m2x4(x)
    raise TypeError(f"Unsupported sub-byte dtype for FP8 promotion: {src_dtype}")


def pack_u4x8(lo4: Int32, hi4: Int32, sel_e: Int32 = 0x6420, sel_o: Int32 = 0x7531) -> Int32:
    """Pack 8 zero-extended U4 bytes [lo4=(k0..k3), hi4=(k4..k7)] into 1 Int32
    of packed little-endian FP4 nibbles [k7k6 | k5k4 | k3k2 | k1k0] (3 SASS:
    2 PRMT + 1 IMAD). Pass flipped selectors (0x2064/0x3175) when lo4/hi4 are
    swapped for conflict-free XOR-K LDSM."""
    e = prims.prmt(lo4, sel_e, prims.PermuteMode.DEFAULT, hi=hi4)
    o = prims.prmt(lo4, sel_o, prims.PermuteMode.DEFAULT, hi=hi4)
    return o * 16 + e


# ---------------------------------------------------------------------------
# Packed FP4 / INT4 / INT8 / FP8 / scale -> BF16 & FP8 decoders
# ---------------------------------------------------------------------------


def make_decode_luts():
    """Loop-invariant vector-register LUTs for decode_e2m1x8_to_bf16x8.
    The A-halves are tid-pinned: each prmt has ONE immediate slot and ptxas
    reliably gives it to the B-half, so an unpinned A-half gets demoted to a
    uniform reg and remat-copied into the decode under tight budgets. The
    B-halves stay plain movs so ptxas CAN immediate-ize them.

    Blackwell (hw-cvt decode): no LUTs — None keeps the four constants out of
    the register budget."""
    if arch_has_bf16_narrow_cvt():
        return None
    return (
        pin_b32_vreg(LUT_LO_A),
        mov_b32_vreg(LUT_LO_B),
        pin_b32_vreg(LUT_HI_A),
        mov_b32_vreg(LUT_HI_B),
    )


@dsl_user_op
def decode_e2m1x8_to_bf16x8_cvt(x: Int32, *, loc=None, ip=None):
    """8 packed e2m1 nibbles -> 4 bf16x2 via the Blackwell hw converter:
    byte j -> R_j = (bf16(v_2j), bf16(v_{2j+1})). 4 SASS (F2FP.BF16.E2M1.UNPACK_B
    with .B0/.B1/.B2/.B3 folded directly; prims.cvt_packfloat only exposes
    extract_hi (.B0/.B2) and prims.cvt_e2m1x2_byte_to_bf16x2 emits extra SHF+LOP3)."""
    struct_ty = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    res = llvm.inline_asm(
        struct_ty,
        [Int32(x).ir_value(loc=loc, ip=ip)],
        "{.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, $4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 $0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 $1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 $2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 $3, b3;}",
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    i32 = T.i32()
    return (
        Int32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def decode_e2m1x8_mul_e8m0pair_cvt(
    x: Int32, sf_bytes: Int32, byte_idx: cutlass.Constexpr[int], *, loc=None, ip=None
):
    """8 packed e2m1 nibbles times the (row r, row r+8) ue8m0 scale bytes at
    (byte_idx, byte_idx+1) of sf_bytes -> 4 bf16x2 in fragment slot order
    (R0, R2 = row r; R1, R3 = row r+8), via the fused-scale hw converter
    (cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2). 5 SASS per 8 values (1 PRMT +
    4 F2FP); nvvm has no scaled e2m1->bf16 op."""
    i, j = byte_idx, byte_idx + 1
    sel = i * 0x11 + j * 0x1100  # prmt bytes [i, i, j, j]
    struct_ty = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    res = llvm.inline_asm(
        struct_ty,
        [Int32(x).ir_value(loc=loc, ip=ip), Int32(sf_bytes).ir_value(loc=loc, ip=ip)],
        "{.reg .b8 b0, b1, b2, b3; .reg .b32 t; .reg .b16 sr, sr8;\n\t"
        "mov.b32 {b0, b1, b2, b3}, $4;\n\t"
        f"prmt.b32 t, $5, 0, {sel:#x};\n\t"
        "mov.b32 {sr, sr8}, t;\n\t"
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 $0, b0, sr;\n\t"
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 $1, b1, sr8;\n\t"
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 $2, b2, sr;\n\t"
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 $3, b3, sr8;}",
        "=r,=r,=r,=r,r,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    i32 = T.i32()
    return (
        Int32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def decode_e2m1x8_to_bf16x8(x: Int32, luts) -> Tuple[Int32, Int32, Int32, Int32]:
    """Decode 8 packed e2m1 nibbles (v0 lowest) into 4 bf16x2 registers
    R_j = (bf16(v_{2j}), bf16(v_{2j+1})). luts from make_decode_luts().

    Blackwell targets take the hw converter (4 F2FP.BF16.E2M1, no LUTs —
    2.0x measured on RTX 5090); pre-Blackwell: 15 SASS ops per 8 values
    (10 PRMT + 3 LOP3 + SHF + IMAD.SHL)."""
    if const_expr(arch_has_bf16_narrow_cvt()):
        return decode_e2m1x8_to_bf16x8_cvt(x)
    lo_a, lo_b, hi_a, hi_b = luts
    xm = x & Int32(_s32(0x77777777))
    c_lo = xm
    c_hi = xm >> 16
    l03 = prmt(lo_a, lo_b, c_lo)
    h03 = prmt(hi_a, hi_b, c_lo)
    l47 = prmt(lo_a, lo_b, c_hi)
    h47 = prmt(hi_a, hi_b, c_hi)
    se = x << 4
    s03 = prmt(se, x, Int32(0x5140))
    s47 = prmt(se, x, Int32(0x7362))
    h03 = lop3_or_and(h03, s03, Int32(_SIGN_MASK))
    h47 = lop3_or_and(h47, s47, Int32(_SIGN_MASK))
    r0 = prmt(l03, h03, Int32(0x5140))
    r1 = prmt(l03, h03, Int32(0x7362))
    r2 = prmt(l47, h47, Int32(0x5140))
    r3 = prmt(l47, h47, Int32(0x7362))
    return r0, r1, r2, r3


def make_i4_decode_consts():
    """Loop-invariant vector-register constants for decode_u4b8x8_to_bf16x8:
    (0x43004300 = bf16x2 (128, 128) exponent magic, 0xC308C308 = bf16x2
    (-136, -136) bias). Blackwell (s2f6 hw-cvt decode): None."""
    if use_s2f6_int_cvt():
        return None
    return (pin_b32_vreg(0x43004300), pin_b32_vreg(0xC308C308))


@cute.jit
def decode_u4x8_to_magicx8(x: Int32, magic) -> Tuple[Int32, Int32, Int32, Int32]:
    """8 raw nibbles in repack_int4_weight order -> 4 bf16x2 registers in
    MAGIC form: (x >> 4j) & 0x000F000F | 0x43004300 puts pair j's nibbles in
    bf16 lanes as the exact integer 128 + nibble."""
    return (
        lop3_and_imm_or(x, 0x000F000F, magic),
        lop3_and_imm_or(x >> 4, 0x000F000F, magic),
        lop3_and_imm_or(x >> 8, 0x000F000F, magic),
        lop3_and_imm_or(x >> 12, 0x000F000F, magic),
    )


@dsl_user_op
def _s2f6x2_to_bf16x2(x: Int32, byte_offset: int, scale_u16: int, *, loc=None, ip=None) -> Int32:
    p = Vector[Int8, 2](_extract_i8x2_ir(x, byte_offset, loc=loc, ip=ip))
    r = prims.convert_s2f6x2_to_bf16x2(
        p,
        scale_factor=Int16(_s16(scale_u16)),
        sat=prims.SaturationMode.SATFINITE,
        loc=loc,
        ip=ip,
    )
    return Int32(r.bitcast(Int32, loc=loc, ip=ip)[0])


@dsl_user_op
def decode_u4b8x8_to_bf16x8_cvt(x: Int32, *, loc=None, ip=None):
    """8 raw uint4b8 nibbles (s2f6 word order — repack_int4_weight(s2f6=True))
    -> 4 bf16x2 via the Blackwell scaled fixed-point converter. nibble^8
    staged in a byte's high nibble reads as s2f6 (= q/4) and the fused ue8m0
    scale 0x81 (2^2) restores the exact integer q = nibble-8. 7 SASS per 8
    values: SHL + 2 LOP3 + 4 F2FP.BF16.S2_6."""
    mask = Int32(_s32(0xF0F0F0F0))
    sign = Int32(_s32(0x80808080))
    e = cute.arch.lop3(Int32(x) << Int32(4), mask, sign, 0x6A, loc=loc, ip=ip)
    o = cute.arch.lop3(Int32(x), mask, sign, 0x6A, loc=loc, ip=ip)
    return (
        _s2f6x2_to_bf16x2(e, 0, 0x8181, loc=loc, ip=ip),
        _s2f6x2_to_bf16x2(o, 0, 0x8181, loc=loc, ip=ip),
        _s2f6x2_to_bf16x2(e, 2, 0x8181, loc=loc, ip=ip),
        _s2f6x2_to_bf16x2(o, 2, 0x8181, loc=loc, ip=ip),
    )


@cute.jit
def decode_u4b8x8_to_bf16x8(x: Int32, consts) -> Tuple[Int32, Int32, Int32, Int32]:
    """8 raw uint4b8 nibbles in repack_int4_weight order -> 4 bf16x2 registers
    R_j = pair j, exact. Blackwell targets take the scaled s2f6 hw converter
    (7 SASS, no consts); pre-Blackwell: magic-mantissa 128 + nibble + HADD2 -136."""
    if const_expr(use_s2f6_int_cvt()):
        return decode_u4b8x8_to_bf16x8_cvt(x)
    magic, bias = consts
    t0, t1, t2, t3 = decode_u4x8_to_magicx8(x, magic)
    return (
        add_bf16x2(t0, bias),
        add_bf16x2(t1, bias),
        add_bf16x2(t2, bias),
        add_bf16x2(t3, bias),
    )


def make_e4m3_luts():
    return (mov_b32_vreg(E4M3_LUT_A), mov_b32_vreg(E4M3_LUT_B))


@cute.jit
def decode_u4b8x8_to_e4m3x8_biased(x: Int32) -> Tuple[Int32, Int32]:
    """8 offset-binary nibbles (code = q+8, w4a8 repack order) -> 8 e4m3
    bytes encoding (q+8) * 2^-9 EXACTLY (5 SASS per 8 values)."""
    lo = x & Int32(_s32(0x0F0F0F0F))
    hi = (x >> 4) & Int32(_s32(0x0F0F0F0F))
    return prmt(lo, hi, Int32(0x5140)), prmt(lo, hi, Int32(0x7362))


@cute.jit
def decode_i4smx8_to_e4m3x8(x: Int32, luts) -> Tuple[Int32, Int32]:
    """8 sign-magnitude int4 nibbles -> 8 e4m3 bytes (2 i32): magnitude via
    prmt LUT, sign planes exactly as in the e2m1 decode."""
    lut_a, lut_b = luts
    xm = x & Int32(_s32(0x77777777))
    lo = prmt(lut_a, lut_b, xm)
    hi = prmt(lut_a, lut_b, xm >> 16)
    se = x << 4
    s_lo = prmt(se, x, Int32(0x5140))
    s_hi = prmt(se, x, Int32(0x7362))
    return (
        lop3_or_and(lo, s_lo, Int32(_SIGN_MASK)),
        lop3_or_and(hi, s_hi, Int32(_SIGN_MASK)),
    )


@dsl_user_op
def e4m3x4_pack_f32(v0, v1, v2, v3, *, loc=None, ip=None) -> Int32:
    """Four f32 -> one i32 of e4m3 bytes [v0, v1, v2, v3] (v0 lowest), RN
    satfinite (2 SASS F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C, 0 PRMT)."""
    lo = prims.cvt_f32x2_to_f8x2(
        Float32(v1),
        Float32(v0),
        cutlass.Float8E4M3FN,
        rnd=prims.FPRoundingMode.RN,
        sat=prims.SaturationMode.SATFINITE,
        loc=loc,
        ip=ip,
    )
    hi = prims.cvt_f32x2_to_f8x2(
        Float32(v3),
        Float32(v2),
        cutlass.Float8E4M3FN,
        rnd=prims.FPRoundingMode.RN,
        sat=prims.SaturationMode.SATFINITE,
        loc=loc,
        ip=ip,
    )
    return Int32(
        Vector.from_elements([lo, hi], Int16, loc=loc, ip=ip).bitcast(Int32, loc=loc, ip=ip)[0]
    )


@cute.jit
def build_i4sm_scaled_luts(sf: "Float32"):
    """The row's scaled magnitude tables for the folded W4A8 decode:
    (bytes [e4m3(0), e4m3(sf), e4m3(2 sf), e4m3(3 sf)],
     bytes [e4m3(4 sf) .. e4m3(7 sf)])."""
    tbl_a = e4m3x4_pack_f32(Float32(0.0), sf, sf * 2.0, sf * 3.0)
    tbl_b = e4m3x4_pack_f32(sf * 4.0, sf * 5.0, sf * 6.0, sf * 7.0)
    return tbl_a, tbl_b


@cute.jit
def decode_i4smx8_scaled_e4m3x8(x: Int32, ta_r, tb_r, ta_r8, tb_r8) -> Tuple[Int32, Int32]:
    """decode_i4smx8_to_e4m3x8 with per-row SCALED tables (folded W4A8)."""
    xm = x & Int32(_s32(0x77777777))
    lo = prmt(ta_r, tb_r, xm)
    hi = prmt(ta_r8, tb_r8, xm >> 16)
    se = x << 4
    s_lo = prmt(se, x, Int32(0x5140))
    s_hi = prmt(se, x, Int32(0x7362))
    return (
        lop3_or_and(lo, s_lo, Int32(_SIGN_MASK)),
        lop3_or_and(hi, s_hi, Int32(_SIGN_MASK)),
    )


@dsl_user_op
def _dp4a_extract_f32(x: Int32, byte: int, *, loc=None, ip=None) -> Float32:
    """Sign-extended byte of x as f32 via dp4a (IMAD pipe) + I2F."""
    vx = Vector.from_elements([Int32(x)], Int32, loc=loc, ip=ip).bitcast(Int8, loc=loc, ip=ip)
    vm = Vector.from_elements([Int32(1 << (8 * byte))], Int32, loc=loc, ip=ip).bitcast(
        Int8, loc=loc, ip=ip
    )
    t = prims.dot_accumulate_4way(
        vx,
        prims.DotAccumulateType.SIGNED,
        vm,
        prims.DotAccumulateType.SIGNED,
        Int32(0),
        loc=loc,
        ip=ip,
    )
    return Float32(t)


@dsl_user_op
def _pack_bf16x2_f32(lo, hi, *, loc=None, ip=None) -> Int32:
    # prims.convert passes (src[0], src[1]) to nvvm.convert_f32x2_to_bf16x2 as
    # (src_hi, src_lo), so pass [hi, lo] to place lo in the low half.
    v = Vector.from_elements([Float32(hi), Float32(lo)], Float32, loc=loc, ip=ip)
    b = prims.convert(v, BFloat16, rnd=prims.FPRoundingMode.RN, loc=loc, ip=ip)
    return Int32(b.bitcast(Int32, loc=loc, ip=ip)[0])


@cute.jit
def decode_i8x4_to_bf16x4_dp4a(x: Int32) -> Tuple[Int32, Int32]:
    """dp4a byte-extract variant (CUTLASS/cute-dsl style): keeps the extract
    on the IMAD pipe instead of prmt, 6 instr / 4 values."""
    f0 = _dp4a_extract_f32(x, 0)
    f1 = _dp4a_extract_f32(x, 1)
    f2 = _dp4a_extract_f32(x, 2)
    f3 = _dp4a_extract_f32(x, 3)
    return _pack_bf16x2_f32(f0, f1), _pack_bf16x2_f32(f2, f3)


@dsl_user_op
def decode_i8x4_to_bf16x4_cvt(x: Int32, *, loc=None, ip=None):
    """4 int8 bytes -> 2 bf16x2 via the Blackwell scaled fixed-point
    converter: an int8 byte read as s2f6 is b/64 and the fused ue8m0 scale
    0x85 (2^6) restores it — exact, satfinite never binds. 2 SASS per 4 values."""
    return (
        _s2f6x2_to_bf16x2(x, 0, 0x8585, loc=loc, ip=ip),
        _s2f6x2_to_bf16x2(x, 2, 0x8585, loc=loc, ip=ip),
    )


@cute.jit
def decode_i8x4_to_bf16x4(x: Int32) -> Tuple[Int32, Int32]:
    """4 int8 bytes -> 2 bf16x2 registers (R0 = bytes 0,1; R1 = bytes 2,3).
    Blackwell targets take the scaled s2f6 hw converter (2 SASS);
    pre-Blackwell the dp4a extract route (6)."""
    if const_expr(use_s2f6_int_cvt()):
        return decode_i8x4_to_bf16x4_cvt(x)
    return decode_i8x4_to_bf16x4_dp4a(x)


@dsl_user_op
def e4m3x2_to_bf16x2(
    pair: Int32, hi: cutlass.Constexpr[bool] = False, *, loc=None, ip=None
) -> Int32:
    """(e4m3 b0, e4m3 b1) in the low (hi=False) or high (hi=True) 16 bits ->
    (bf16 b0, bf16 b1). Blackwell targets take the direct hw convert
    (F2FP.BF16.E4M3.UNPACK_B, 1 SASS — 1.6x measured); pre-Blackwell uses the
    sm_89+ hw cvt via f16/f32 (exact for all e4m3 incl. zero/denormals; 4 SASS).
    Either way the half select folds into the cvt's operand unpack (.H1)."""
    if arch_has_bf16_narrow_cvt():
        return prims.cvt_packfloat(
            pair,
            Int32(0),
            prims.CVTPackFloat.E4M3X2,
            prims.CVTPackFloat.BF16X2,
            rnd=prims.FPRoundingMode.RN,
            extract_hi=bool(hi),
            loc=loc,
            ip=ip,
        )
    b = _extract_i8x2_ir(pair, 2 if hi else 0, loc=loc, ip=ip)
    f16x2 = ir.VectorType.get([2], T.f16())
    src_ty = ir.TypeAttr.get(cutlass.Float8E4M3FN.mlir_type)
    h = nvvm.convert_f8x2_to_f16x2(f16x2, b, src_ty, loc=loc, ip=ip)
    f32x2 = ir.VectorType.get([2], T.f32())
    f = Vector[Float32, 2](arith.extf(f32x2, h, loc=loc, ip=ip))
    return _pack_bf16x2_f32(f[0], f[1], loc=loc, ip=ip)


@cute.jit
def decode_e4m3x4_to_bf16x4(x: Int32) -> Tuple[Int32, Int32]:
    """4 e4m3 bytes -> 2 bf16x2 registers (R0 = bytes 0,1; R1 = bytes 2,3)."""
    return e4m3x2_to_bf16x2(x), e4m3x2_to_bf16x2(x, hi=True)


@cute.jit
def sf_e8m0_pair_to_bf16x2(sf_bytes: Int32, byte_idx: cutlass.Constexpr[int]) -> Int32:
    """Two e8m0 scale bytes at (byte_idx, byte_idx+1) -> one bf16x2 register
    (sf_lo, sf_hi); pick lanes at the multiply with mul_bf16x2_bcast. e8m0 is
    a raw biased exponent, so bf16 bits = byte << 7 (exact; byte 0 maps to
    +0.0 instead of 2^-127, harmless for scales)."""
    sel = Int32(0x4040 + 0x0100 * (byte_idx + 1) + byte_idx)
    return prmt(sf_bytes, Int32(0), sel) << Int32(7)


@cute.jit
def sf_pair_to_bf16x2(sf_bytes: Int32, byte_idx: cutlass.Constexpr[int]) -> Int32:
    """Two e4m3 scale bytes at (byte_idx, byte_idx+1) of sf_bytes -> one
    bf16x2 register (sf_lo, sf_hi); pick lanes at the multiply with
    mul_bf16x2_bcast (a free HMUL2 source swizzle)."""
    if const_expr(byte_idx == 0 or byte_idx == 2):
        return e4m3x2_to_bf16x2(sf_bytes, hi=byte_idx == 2)
    sel = 0x4400 + 0x0010 * (byte_idx + 1) + byte_idx
    return e4m3x2_to_bf16x2(prmt(sf_bytes, Int32(0), Int32(sel)))


# ---------------------------------------------------------------------------
# Packed f16x2 helpers & software FP32 <-> E8M0 / FP32 -> E2M1 converters
# (sm_80, sm_89, sm_90a — bit-exact with sm_100+ hardware on all 2^32 f32s)
# ---------------------------------------------------------------------------


def _u32_to_f16x2(x: Uint32, *, loc=None, ip=None) -> Vector:
    return Vector.from_elements([Uint32(x)], Uint32, loc=loc, ip=ip).bitcast(
        Float16, loc=loc, ip=ip
    )


def _f16x2_ir_to_u32(v, *, loc=None, ip=None) -> Uint32:
    return Uint32(Vector[Float16, 2](v).bitcast(Uint32, loc=loc, ip=ip)[0])


@dsl_user_op
def cvt_f32x2_f16x2_satfinite(
    a: Float32,
    b: Float32,
    rnd: prims.FPRoundingMode = prims.FPRoundingMode.RN,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Pack cvt(a) into d[15:0], cvt(b) into d[31:16] with ``rnd`` + satfinite.

    Single F2FP.SATFINITE.F16.F32.PACK_AB(.RZ); NaN -> +0x7FFF (sign cleared),
    |x| > 65504 (incl Inf) -> sign|0x7BFF, -0.0 -> 0x8000.
    """
    # PTX: cvt.{rn,rz}.satfinite.f16x2.f32 d, b, a
    v = Vector.from_elements([Float32(b), Float32(a)], Float32, loc=loc, ip=ip)
    return Uint32(
        prims.convert(
            v,
            Float16,
            rnd=rnd,
            sat=prims.SaturationMode.SATFINITE,
            loc=loc,
            ip=ip,
        ).bitcast(Uint32)[0]
    )


@dsl_user_op
def abs_f16x2(a: Uint32, *, loc=None, ip=None) -> Uint32:
    """Packed f16x2 absolute value via ``prims.fabs`` (sm_80+): lowers to ``abs.f16x2``
    and folds into HMNMX2/VHMNMX ``|R|`` modifier (``cute.math.abs`` emits ``math.absf``,
    which scalarizes ``v2f16``)."""
    va = _u32_to_f16x2(a, loc=loc, ip=ip)
    return _f16x2_ir_to_u32(prims.fabs(va, loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def min_f16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    """Packed f16x2 minimum via ``llvm.intr_minnum``: one HMNMX2 (sm_80+; fuses into
    3-input VHMNMX on sm_90+), zero inline PTX. (``cute.math.min`` lowers through
    ``arith.minnumf`` which scalarizes ``v2f16``; ``prims.fmin``/``nvvm.fmin`` only
    accept scalar ``f32``.)

    Number-favoring NaN semantics (min(NaN, y) = y) — load-bearing for the
    e2m1 emulations' NaN -> +6.0 rule. Honors f16 subnormals (no .ftz).
    """
    va = _u32_to_f16x2(a, loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    vb = _u32_to_f16x2(b, loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    return _f16x2_ir_to_u32(llvm.intr_minnum(va, vb, loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def max_f16x2(a: Uint32, b: Uint32, *, loc=None, ip=None) -> Uint32:
    """Packed f16x2 maximum via ``llvm.intr_maxnum``: one HMNMX2 (sm_80+); see min_f16x2."""
    va = _u32_to_f16x2(a, loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    vb = _u32_to_f16x2(b, loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    return _f16x2_ir_to_u32(llvm.intr_maxnum(va, vb, loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def _e2m1x4_rn_sw_prepack(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None
) -> Uint32:
    """Core f32x4 -> e2m1x4 RN+satfinite returning pre-packed ``t = (nib << 12) + nib``.

    Byte 1 of ``t`` is ``(n1 << 4) | n0`` and byte 3 is ``(n3 << 4) | n2``, so
    a single PRMT extracts a u16 quad (0x4431) or combines two quads into a
    32-bit 8-nibble word (0x7531).

    The e2m1 magnitude code is the concave minimum of four linear functions of
    |x|, each rounded to integer with ties to even:
      - [0, 2]: round_even(2*|x|)       (exact: |x| * 2^-23 -> f16 subnormal)
      - [2, 4]: round_even(|x|) + 2     (exact: |x| * 2^-24 -> f16 subnormal + 2)
      - [4, 6]: round_even(0.5*|x|) + 4 (exact: |x| * 2^-25 -> f16 subnormal + 4)
      - [6, ∞): 7                       (and NaN loses number-favoring min -> 7)
    Scaling by 2^-23 / 2^-24 / 2^-25 is exact in f32 (pure exponent shift for
    every value near a midpoint), and cvt.rn.satfinite.f16x2.f32 rounds directly
    onto f16's 2^-24 subnormal integer grid with zero double rounding. Passing
    signed ``v * 2^-23`` to the first convert captures the exact hardware sign
    bit in bit 15 (-0.0 -> 1, +-NaN -> +0x7FFF so sign=0), while ``abs_f16x2``
    folds into VHMNMX's free ``|R|`` modifier.

    SM90 SASS (per 4 values in 8-wide): 12 FMUL + 4 HADD2 (16 FMA, 20.5 clk)
    and 6 F2FP + 2 HMNMX2 + 2 VHMNMX + 2.5 PRMT + 1 SHF + 1 LOP3 + 1 LEA
    (15.5 ALU, 31.0 clk) = 31.5 ops/quad, balanced on the mixed-stream dispatch
    ceiling (measured 3.01 Tevals/s / 44.4 clk/quad on H100 SXM vs 1.76 Tevals/s
    for a scalar f32 magic-add). Zero inline PTX; compiles cleanly on sm_80,
    sm_89, and sm_90a.
    """
    s1 = Float32(2.0**-23)
    s2 = Float32(2.0**-24)
    s3 = Float32(2.0**-25)
    c2 = Int32(0x00020002)
    c4 = Int32(0x00040004)
    c7 = Uint32(0x00070007)

    v0, v1, v2, v3 = Float32(v0), Float32(v1), Float32(v2), Float32(v3)
    a0, a1, a2, a3 = abs(v0), abs(v1), abs(v2), abs(v3)

    q1s_01 = cvt_f32x2_f16x2_satfinite(v0 * s1, v1 * s1, loc=loc, ip=ip)
    q1s_23 = cvt_f32x2_f16x2_satfinite(v2 * s1, v3 * s1, loc=loc, ip=ip)
    q2_01 = Uint32(
        cute.arch.add_packed_f16x2(
            Int32(cvt_f32x2_f16x2_satfinite(a0 * s2, a1 * s2, loc=loc, ip=ip)),
            c2,
            loc=loc,
            ip=ip,
        )
    )
    q2_23 = Uint32(
        cute.arch.add_packed_f16x2(
            Int32(cvt_f32x2_f16x2_satfinite(a2 * s2, a3 * s2, loc=loc, ip=ip)),
            c2,
            loc=loc,
            ip=ip,
        )
    )
    q3_01 = Uint32(
        cute.arch.add_packed_f16x2(
            Int32(cvt_f32x2_f16x2_satfinite(a0 * s3, a1 * s3, loc=loc, ip=ip)),
            c4,
            loc=loc,
            ip=ip,
        )
    )
    q3_23 = Uint32(
        cute.arch.add_packed_f16x2(
            Int32(cvt_f32x2_f16x2_satfinite(a2 * s3, a3 * s3, loc=loc, ip=ip)),
            c4,
            loc=loc,
            ip=ip,
        )
    )
    # On SM90 the outer min(min(|q1|, q2), min(q3, 7)) fuses into one HMNMX2 + one 3-input VHMNMX |R|.
    c01 = min_f16x2(
        min_f16x2(abs_f16x2(q1s_01, loc=loc, ip=ip), q2_01, loc=loc, ip=ip),
        min_f16x2(q3_01, c7, loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    c23 = min_f16x2(
        min_f16x2(abs_f16x2(q1s_23, loc=loc, ip=ip), q2_23, loc=loc, ip=ip),
        min_f16x2(q3_23, c7, loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    # Gather codes into bytes [c2, c3, c0, c1] and signs into bit 7 of matching bytes so
    # (nib << 12) + nib (a single LEA) packs (n1<<4|n0) into byte 1 and (n3<<4|n2) into byte 3.
    codes = Uint32(prims.prmt(c01, 0x4602, prims.PermuteMode.DEFAULT, hi=c23, loc=loc, ip=ip))
    signs = Uint32(prims.prmt(q1s_01, 0x5713, prims.PermuteMode.DEFAULT, hi=q1s_23, loc=loc, ip=ip))
    nib = codes | ((signs >> 4) & Uint32(0x08080808))
    return (nib << 12) + nib


@dsl_user_op
def cvt_f32x4_e2m1x4_rn_sw(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None
) -> cutlass.Uint16:
    """Two cvt.rn.satfinite.e2m1x2.f32 in software (sm_80+): v0 -> [3:0] .. v3 -> [15:12].

    Bit-identical to hardware on all 2^32 f32 inputs; see :func:`_e2m1x4_rn_sw_prepack`.
    """
    t = _e2m1x4_rn_sw_prepack(v0, v1, v2, v3, loc=loc, ip=ip)
    return cutlass.Uint16(
        Uint32(prims.prmt(t, 0x4431, prims.PermuteMode.DEFAULT, hi=0, loc=loc, ip=ip))
    )


@dsl_user_op
def cvt_f32x8_e2m1x8_rn_sw(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Four cvt.rn.satfinite.e2m1x2.f32 in software (sm_80+): v0 -> [3:0] .. v7 -> [31:28].

    Packs both quads into a single 32-bit word with one trailing PRMT instead of two
    per-quad PRMTs + merge. Bit-identical to hardware on all 2^32 f32 inputs.
    """
    t0 = _e2m1x4_rn_sw_prepack(v0, v1, v2, v3, loc=loc, ip=ip)
    t1 = _e2m1x4_rn_sw_prepack(v4, v5, v6, v7, loc=loc, ip=ip)
    return Int32(prims.prmt(t0, 0x7531, prims.PermuteMode.DEFAULT, hi=t1, loc=loc, ip=ip))


@dsl_user_op
def cvt_f32_e8m0_rp_sw(x: Float32, *, loc=None, ip=None) -> Uint32:
    """cvt.rp.ue8m0x2.f32 (what ``Float8E8M0FNU(x)`` emits) in software: the byte b with value
    2^(b-127), |x| rounded up. There is no .satfinite: above 2^127, inf and NaN all give 255.

    4 SASS ops on SM90 (FMNMX |x|,+INF; ISETP > 0x400000; @P VIADD +0x7FFFFF; SHF >> 23),
    zero inline PTX. ``fmin(|x|, +inf)`` clears the sign bit and clamps NaN to +inf
    (0x7F800000, whose +0x7FFFFF >> 23 is 255) in one op while preserving subnormals;
    for ``u <= 0x00400000`` (<= 2^-127), skipping the carry add leaves ``u >> 23 == 0``.
    """
    ax = cute.arch.fmin(abs(Float32(x)), Float32(float("inf")), loc=loc, ip=ip)
    u = ax.bitcast(Uint32, loc=loc, ip=ip)
    res = cutlass.select_(u > Uint32(0x00400000), u + Uint32(0x007FFFFF), u)
    return res >> 23


@dsl_user_op
def cvt_e8m0_f32_sw(b: Uint32, *, loc=None, ip=None) -> Float32:
    """e8m0 byte -> f32, bit-exact with hardware for all 256 bytes.

    0 is 2^-127 (0x00400000, an f32 subnormal), 1..254 is 2^(b-127) (b << 23), and 255 is
    the hardware's canonical NaN (0x7FFF0000). 4 SASS ops on SM90 (IMAD.SHL, FMNMX, ISETP,
    SEL), zero inline PTX.
    """
    b = Uint32(b)
    v = cute.arch.fmax(
        (b << 23).bitcast(Float32, loc=loc, ip=ip), Float32(2.0**-127), loc=loc, ip=ip
    )
    return cutlass.select_(b == Uint32(255), Uint32(0x7FFF0000).bitcast(Float32, loc=loc, ip=ip), v)
