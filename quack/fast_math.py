# Copyright (c) 2025, Tri Dao.

import cutlass
from cutlass import Int32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl.typing import Integer

from quack.cute_dsl_utils import MlirFieldsMixin


def ceil_log2(x: Integer) -> Int32:
    """ceil(log2(x)) for 1 <= x < 2^31, as 32 - ctlz(x - 1). The llvm.intr.ctlz
    lowers to lzcnt on the host (launch-prep path) and clz on device;
    is_zero_poison=False makes ctlz(0) == 32, so x == 1 correctly yields 0."""
    xm1 = (Int32(x) - 1).ir_value()
    return Int32(32) - Int32(llvm.intr_ctlz(xm1, False))


class FastDivmod(MlirFieldsMixin):
    """Magic-number unsigned divmod: q = (n * magic) >> shift (64-bit product), r = n + q * -d.

    Magic, shift and -d are computed on the host (kernel params), so a divmod on device is
    3 ops: IMAD.WIDE.U32, SHF.R.U64, IMAD. With c = ceil_log2(d), magic = ceil(2^(31+c) / d)
    and shift = 31 + c:

    - Exact for 0 <= n < 2^31: magic * d = 2^(31+c) + e with e < d <= 2^c, so n * e < 2^(31+c)
      and the rounding error never reaches the next multiple of 1/d.
    - magic < 2^32 for every d in [1, 2^31) (worst case d = 2^(c-1) + 1), including d == 1
      (magic = 2^31, shift = 31). The classic umulhi form needs 2^32 there, hence a compare and
      select on every divmod.

    Negative dividends are OUT of contract: they reinterpret through Uint32 to values >= 2^31
    and silently divide wrong. Use cute.FastDivmodDivisorV2 for signed or full-u32 dividends.

    Why not V2 everywhere: to be exact for all of u32 it lowers to the two-shift add-back form
    q = (hi + ((n - hi) >> s1)) >> s2, measured on sm_90a with DSL 4.6.1 as 7 SASS ops per
    divmod with a 5-op chain to the quotient, against 3 and 2 here. Tile schedulers chain
    divmods back to back when fetching the next tile, so we keep the < 2^31 contract.
    """

    _mlir_fields = ("_magic", "_shift", "divisor", "_neg_divisor")

    def __init__(self, divisor: Integer):
        if isinstance(divisor, int):
            assert 0 < divisor < 1 << 31
            divisor = Int32(divisor)  # constants fold through the arithmetic below
        self.divisor = divisor
        # Runs on the CPU at launch prep (host-side jit); the udiv is once per launch.
        self._shift = Uint32(31 + ceil_log2(divisor))
        d = Uint64(Uint32(divisor))
        self._magic = Uint32((((Uint64(1) << Uint64(self._shift)) + d - 1) // d) & 0xFFFFFFFF)
        # IMAD can't negate a multiplicand, so n - q * d would take an extra instruction.
        self._neg_divisor = -Int32(divisor)

    @staticmethod
    def select(cond, lhs: "FastDivmod", rhs: "FastDivmod") -> "FastDivmod":
        """lhs if cond else rhs, as register selects: one divmod instead of one per branch."""
        out = object.__new__(FastDivmod)
        for name in FastDivmod._mlir_fields:
            setattr(out, name, cutlass.select_(cond, getattr(lhs, name), getattr(rhs, name)))
        return out

    def __rdivmod__(self, dividend: Integer):
        # 32x32 -> 64 widening multiply + funnel shift: one instruction each, no 64-bit arithmetic.
        # Not mul_hi: that fixes the shift at >= 32, and d == 1 needs 31.
        product = Uint64(Uint32(dividend)) * Uint64(self._magic)
        q = Int32(Uint32((product >> Uint64(self._shift)) & 0xFFFFFFFF))
        r = Int32(dividend) + q * self._neg_divisor
        return q, r

    def __rfloordiv__(self, dividend: Integer) -> Int32:
        q, _ = self.__rdivmod__(dividend)
        return q

    def __rmod__(self, dividend: Integer) -> Int32:
        _, r = self.__rdivmod__(dividend)
        return r
