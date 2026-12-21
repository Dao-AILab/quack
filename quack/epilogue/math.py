# Copyright (c) 2026, Han Guo, Tri Dao.
"""Value vocabulary for epilogue fns: paired/packed lane types (:class:`Pair`,
:class:`F2`, :class:`F16Lanes`) and tuple-polymorphic scalar math functions
(:func:`exp`, :func:`exp2`, :func:`tanh`, ...) — raw ``cute.math`` fns are not F2-aware, so
mods needing them use these wrappers. Scalar-or-f32x2 contract as
``quack.activation``, whose functions compose directly with these types."""

import math
from typing import NamedTuple

import cutlass.cute as cute
from cutlass import Float32
from cutlass._mlir.dialects import llvm
from cutlass._mlir.extras import types as T
from cutlass._mlir_helpers import math as mlir_math

__all__ = [
    "F2",
    "F16Lanes",
    "Pair",
    "fma",
    "map_lanes",
    "pack",
    "absf",
    "copysign",
    "cos",
    "erf",
    "exp",
    "exp2",
    "log",
    "log2",
    "rcp",
    "rsqrt",
    "sin",
    "sincos",
    "sincos_2pi",
    "sqrt",
    "tanh",
    "unpack",
]


class Pair(NamedTuple):
    """A two-lanes-per-logical-element epilogue value.

    Used with ``unpack``/``pack`` in two situations:

    * ``mode="acc_pair"`` — the accumulator pairs over adjacent N columns:
      ``gate, up = unpack(acc)``. D and full-width ``TileStore`` (default
      ``elems_per_acc=1``) write both lanes back; half-width aux outputs
      declare ``TileStore(..., elems_per_acc=0.5)`` and take one scalar per pair.
    * ``elems_per_acc=2`` (in ``mode="element"``) — a ``TileLoad``,
      ``DStore``, or ``TileStore`` stores two adjacent elements per accumulator
      element (recast to double-width for TMA, e.g. dgated):
      ``x, y = unpack(preact)``, return ``"D": pack(dx, dy)``; tensors cross in
      their natural dtype at twice the contiguous extent.

    As a value it is a plain tuple of the two lanes with lane-wise ``+ - *``
    (scalars broadcast), so ``acc * rstd + bias`` works before unpacking."""

    a: object
    b: object

    @staticmethod
    def _lift(v):
        return v if isinstance(v, Pair) else (v, v)

    def __add__(self, other):
        o = Pair._lift(other)
        return Pair(self.a + o[0], self.b + o[1])

    __radd__ = __add__

    def __mul__(self, other):
        o = Pair._lift(other)
        return Pair(self.a * o[0], self.b * o[1])

    __rmul__ = __mul__

    def __sub__(self, other):
        o = Pair._lift(other)
        return Pair(self.a - o[0], self.b - o[1])

    def __rsub__(self, other):
        o = Pair._lift(other)
        return Pair(o[0] - self.a, o[1] - self.b)

    def __neg__(self):
        return Pair(-self.a, -self.b)


def unpack(value):
    """Split a paired epilogue value into its two lanes: ``x, y = unpack(c)``.
    Fails loudly at trace time if the tensors didn't imply pairing."""
    assert isinstance(value, Pair), (
        "unpack() got a non-paired value. Declare mode='acc_pair' to pair adjacent "
        "accumulator lanes or elems_per_acc=2 to unpack 2-element-per-acc tile lanes."
    )
    return value.a, value.b


pack = Pair  # returning {"D": pack(dx, dy)} packs both lanes back


def _pair(v):
    return v if isinstance(v, tuple) else (v, v)


def fma(a, b, c, *, loc=None, ip=None):
    """Scalar-or-packed fused multiply-add.

    This is deliberately a free function rather than an ``F2`` method: scalar
    ``Float32`` values do not have an ``fma`` method, while activation and
    epilogue formulas should be able to use the same source for both scalar and
    packed ``F2`` paths.
    """
    if isinstance(a, tuple) or isinstance(b, tuple) or isinstance(c, tuple):
        return F2(*cute.arch.fma_packed_f32x2(_pair(a), _pair(b), _pair(c)))
    return cute.math.fma(a, b, c, loc=loc, ip=ip)


def map_lanes(value, fn, *args, **kwargs):
    """Apply a scalar CuTe math function to either a scalar or both F2 lanes.

    ``fn`` is called at trace time, not from device code. Keeping the pair as an
    ``F2`` preserves packed arithmetic and packed epilogue stores.
    """
    if isinstance(value, tuple):
        value = F2(*value)
        return F2(
            fn(value.lo, *args, **kwargs),
            fn(value.hi, *args, **kwargs),
        )
    return fn(value, *args, **kwargs)


def tanh(value, *, fastmath=True, loc=None, ip=None):
    return map_lanes(value, cute.math.tanh, fastmath=fastmath, loc=loc, ip=ip)


def exp2(value, *, fastmath=True, loc=None, ip=None):
    return map_lanes(value, cute.math.exp2, fastmath=fastmath, loc=loc, ip=ip)


def exp(value, scale=1.0, *, fastmath=True, loc=None, ip=None):
    """Tuple-polymorphic exp with the packed exp2 lowering used on SM100.

    ``cute.math.exp`` is lane-polymorphic but does not expose a packed exp
    primitive.  For F2, scale both lanes with one FMUL2 and evaluate exp2
    lane-wise; this preserves the old optimized ``pexp`` SASS while keeping
    the public spelling mathematical.
    """
    if isinstance(value, tuple):
        value = F2(*value)
        log2_e = Float32(1.4426950408889634)
        value = value * (scale * log2_e)
        return F2(
            cute.math.exp2(value.lo, approx=True, ftz=True, loc=loc, ip=ip),
            cute.math.exp2(value.hi, approx=True, ftz=True, loc=loc, ip=ip),
        )
    return cute.math.exp(value * scale, fastmath=fastmath, loc=loc, ip=ip)


def erf(value, *, fastmath=True, loc=None, ip=None):
    return map_lanes(value, cute.math.erf, fastmath=fastmath, loc=loc, ip=ip)


def log(value, *, fastmath=True, loc=None, ip=None):
    """Natural log via lane-wise log2 followed by one packed ln(2) multiply."""
    value = map_lanes(value, cute.math.log2, fastmath=fastmath, loc=loc, ip=ip)
    return value * math.log(2.0)


def log2(value, *, fastmath=True, loc=None, ip=None):
    return map_lanes(value, cute.math.log2, fastmath=fastmath, loc=loc, ip=ip)


def rcp(value, *, approx=True, ftz=True, loc=None, ip=None):
    return map_lanes(
        value,
        mlir_math.rcp,
        approx=approx,
        ftz=ftz,
        loc=loc,
        ip=ip,
    )


def sqrt(value, *, fastmath=True, loc=None, ip=None):
    return map_lanes(value, cute.math.sqrt, fastmath=fastmath, loc=loc, ip=ip)


def rsqrt(value, *, fastmath=True, loc=None, ip=None):
    return map_lanes(value, cute.math.rsqrt, fastmath=fastmath, loc=loc, ip=ip)


def absf(value, *, loc=None, ip=None):
    return map_lanes(value, cute.math.absf, loc=loc, ip=ip)


def _copysign_f32(mag, sign, *, loc=None, ip=None):
    # Inline PTX copysign.f32 (-> one LOP3.LUT): cute.arch has no copysign
    # intrinsic, and cute.math.copysign (MLIR math.copysign -> llvm.copysign)
    # gets expanded by LLVM into SHF.R.U32.HI + 2x LOP3.LUT + FSEL whenever
    # `sign` comes from a bf16->f32 promote (+3 ALU ops/elem, +18% wall time
    # on GB300 dsituglu at K=512).
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(sign).ir_value(loc=loc, ip=ip), Float32(mag).ir_value(loc=loc, ip=ip)],
            "copysign.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


def copysign(mag, sign, *, loc=None, ip=None):
    if isinstance(mag, tuple) or isinstance(sign, tuple):
        m = _pair(mag)
        s = _pair(sign)
        return F2(
            _copysign_f32(m[0], s[0], loc=loc, ip=ip),
            _copysign_f32(m[1], s[1], loc=loc, ip=ip),
        )
    return _copysign_f32(mag, sign, loc=loc, ip=ip)


def sin(value, *, fastmath=True, loc=None, ip=None):
    return map_lanes(value, cute.math.sin, fastmath=fastmath, loc=loc, ip=ip)


def cos(value, *, fastmath=True, loc=None, ip=None):
    return map_lanes(value, cute.math.cos, fastmath=fastmath, loc=loc, ip=ip)


def sincos(value, *, fastmath=True, loc=None, ip=None):
    if isinstance(value, tuple):
        value = F2(*value)
        s0, c0 = cute.math.sincos(value.lo, fastmath=fastmath, loc=loc, ip=ip)
        s1, c1 = cute.math.sincos(value.hi, fastmath=fastmath, loc=loc, ip=ip)
        return F2(s0, s1), F2(c0, c1)
    return cute.math.sincos(value, fastmath=fastmath, loc=loc, ip=ip)


def _sincos_2pi_f32(value, *, loc=None, ip=None):
    # PTX ISA 9.5 (CUDA 13.5+): turns-domain sin/cos (1.0 = 2*pi rad) lowers
    # directly to MUFU.SIN / MUFU.COS with no r*2pi or ptxas-prepended FMUL.RZ.
    rv = Float32(value).ir_value(loc=loc, ip=ip)
    s = Float32(
        llvm.inline_asm(
            T.f32(),
            [rv],
            "sin.approx.2pi.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )
    c = Float32(
        llvm.inline_asm(
            T.f32(),
            [rv],
            "cos.approx.2pi.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )
    return s, c


def sincos_2pi(value, *, loc=None, ip=None):
    """Tuple-polymorphic turns-domain sincos via PTX 9.5 ``{sin,cos}.approx.2pi.ftz.f32``.

    Requires CUDA 13.5+ (``target_version(min_version="13.5")``).
    """
    if isinstance(value, tuple):
        value = F2(*value)
        s0, c0 = _sincos_2pi_f32(value.lo, loc=loc, ip=ip)
        s1, c1 = _sincos_2pi_f32(value.hi, loc=loc, ip=ip)
        return F2(s0, s1), F2(c0, c1)
    return _sincos_2pi_f32(value, loc=loc, ip=ip)


class F2(NamedTuple):
    """A packed f32x2 lane pair. IS a tuple, so ``quack.activation`` functions
    take it on their packed path; arithmetic lowers to packed intrinsics.
    Scalar operands broadcast: ``x * alpha`` and ``alpha * x`` both work."""

    lo: object
    hi: object

    @staticmethod
    def _pair(v):
        return v if isinstance(v, tuple) else (v, v)

    def __add__(self, other):
        if isinstance(other, Pair):
            return NotImplemented
        if isinstance(other, F16Lanes):
            return other.__radd__(self)
        return F2(*cute.arch.add_packed_f32x2(self, F2._pair(other)))

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, Pair):
            return NotImplemented
        return F2(*cute.arch.mul_packed_f32x2(self, F2._pair(other)))

    __rmul__ = __mul__

    def __sub__(self, other):
        if isinstance(other, Pair):
            return NotImplemented
        return F2(*cute.arch.sub_packed_f32x2(self, F2._pair(other)))

    def __rsub__(self, other):
        if isinstance(other, Pair):
            return NotImplemented
        return F2(*cute.arch.sub_packed_f32x2(F2._pair(other), self))

    def __neg__(self):
        return F2(-self.lo, -self.hi)

    def fma(self, mul, add):
        """self * mul + add as one packed FMA."""
        return F2(*cute.arch.fma_packed_f32x2(self, F2._pair(mul), F2._pair(add)))


class F16Lanes(F2):
    """An F2 whose lanes were promoted from a 16-bit float C fragment (fp16 OR
    bf16 — "f16" as in floating-point compute; the PTX forms below take both
    .atypes), remembering the raw 16-bit lanes. Semantically it IS the promoted F2 (activation fns,
    muls, packed intrinsics — every existing use behaves identically), but the
    operations with a mixed-precision ISA form pick the scalar lowering where
    the promote folds into the op, exactly:

    * ``x + c`` / ``c + x`` -> PTX ``add.rn.f32.{f16,bf16}`` -> SASS FHADD
    * ``c - x``             -> PTX ``sub.rn.f32.{f16,bf16}`` -> FHADD w/ neg
      (``x - c`` has no mixed form; it materializes like everything else)

    When only these consume the value, the eager promotes emitted here are
    dead code and NVVM removes them. Not yet exploited: ``fma.rn.f32.abtype``
    (BOTH multiplicands 16-bit -> FHFMA, always bitwise-safe because a 16-bit
    x 16-bit product is exact in f32) — needs a lazy-product value type and a
    consumer; no current epilogue fn multiplies two raw 16-bit operands."""

    def __new__(cls, a16, b16):
        self = super().__new__(cls, a16.to(Float32), b16.to(Float32))
        self._a16 = a16
        self._b16 = b16
        return self

    def __add__(self, other):
        if isinstance(other, Pair):
            return NotImplemented
        if isinstance(other, F16Lanes):
            # both sides 16-bit: promote one side, mixed-add the other
            other = other._f2()
        if isinstance(other, F2):
            return F2(other.lo + self._a16.to(Float32), other.hi + self._b16.to(Float32))
        return self._f2() + other

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, Pair):
            return NotImplemented
        if isinstance(other, F16Lanes):
            other = other._f2()
        if isinstance(other, F2):
            return F2(self._a16.to(Float32) - other.lo, self._b16.to(Float32) - other.hi)
        return self._f2() - other

    def _f2(self):
        return F2(self.lo, self.hi)
