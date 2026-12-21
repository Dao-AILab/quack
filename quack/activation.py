# Copyright (c) 2025, Tri Dao.

import functools
import math
from typing import Tuple

import cutlass.cute as cute
from cutlass import Float32, Boolean, const_expr
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import arith
from quack.epilogue.math import (
    F2,
    absf,
    copysign,
    erf,
    exp2,
    fma,
    map_lanes,
    rcp,
    tanh,
)


F32_or_F32x2 = Float32 | Tuple[Float32, Float32]


def _f2(value):
    """Wrap an existing pair without changing the scalar path."""
    return value if isinstance(value, F2) else F2(*value)


def _normalize(value):
    """Use native scalar arithmetic or the tuple-compatible packed wrapper."""
    return _f2(value) if isinstance(value, tuple) else value


@dsl_user_op
def dtanh(
    x: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> Tuple[F32_or_F32x2, F32_or_F32x2]:
    x = _normalize(x)
    dout = _normalize(dout)
    tanh_x = tanh(x, loc=loc, ip=ip)
    sech2_x = fma(tanh_x, -tanh_x, 1.0)
    dx = dout * sech2_x
    return dx, tanh_x


@dsl_user_op
def sigmoid_tanh(x: F32_or_F32x2, *, scale: float = 1.0, loc=None, ip=None) -> F32_or_F32x2:
    x = _normalize(x)
    x_half = x * (0.5 * scale)
    return fma(tanh(x_half, loc=loc, ip=ip), 0.5, 0.5)


@dsl_user_op
def tanh_exp(x: F32_or_F32x2, *, scale: float = 1.0, loc=None, ip=None) -> F32_or_F32x2:
    """Exact-range tanh via MUFU.EX2 + MUFU.RCP:
    tanh(scale * x) = 1 - 2 / (1 + exp(2 * scale * x)).
    Compiles to 2 MUFUs (EX2, RCP) + 3 FMA ops (FMUL, FADD, FFMA) with no overflow/NaN
    across [-inf, +inf].
    """
    two_scale_log2_e = 2.0 * scale * math.log2(math.e)
    scaled = _normalize(x) * two_scale_log2_e
    e = exp2(scaled, fastmath=True, loc=loc, ip=ip)
    denom = e + 1.0
    r = rcp(denom, approx=True, ftz=True, loc=loc, ip=ip)
    return fma(r, -2.0, 1.0)


@dsl_user_op
def sigmoid(x: F32_or_F32x2, *, scale: float = 1.0, loc=None, ip=None) -> F32_or_F32x2:
    neg_scale_log2_e = -scale * math.log2(math.e)
    neg_x = _normalize(x) * neg_scale_log2_e
    exp_neg_x = exp2(neg_x, fastmath=True, loc=loc, ip=ip)
    denom = exp_neg_x + 1.0
    return rcp(denom, approx=True, ftz=True, loc=loc, ip=ip)


@dsl_user_op
def dsigmoid_from_output(
    out: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> F32_or_F32x2:
    out = _normalize(out)
    dout = _normalize(dout)
    return dout * fma(out, -out, out)


def _relu_scalar(x: Float32, *, loc=None, ip=None) -> Float32:
    # arith.maxnumf (-> PTX max.f32, one FMNMX), NOT cutlass.max: the latter
    # lowers to setp+selp, which ptxas (CUDA 13.3, sm_100+) fuses into a
    # following cvt.rs stochastic-rounding convert as F2FP.RELU..RS while
    # REPLACING the live rbits operand with RZ — silently turning SR into
    # truncation, even through inline asm. maxnumf also saves an instruction.
    # NaN corner: maxnum returns the non-NaN operand, so relu(NaN) = 0 here
    # where selp gave NaN.
    return Float32(
        arith.maxnumf(
            Float32(x).ir_value(loc=loc, ip=ip),
            Float32(0.0).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def relu(x: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    return map_lanes(x, _relu_scalar, loc=loc, ip=ip)


@dsl_user_op
def drelu(
    x: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> Tuple[F32_or_F32x2, F32_or_F32x2]:
    x = _normalize(x)
    dout = _normalize(dout)
    return _where_gt(dout, x, 0.0, loc=loc, ip=ip), relu(x, loc=loc, ip=ip)


@dsl_user_op
def _mul_2(x: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    """Multiply by 2.0 without LLVM folding ``* 2.0`` into ``x + x``.

    On scalar ``Float32``, explicit ``rounding=NEAREST_EVEN`` emits PTX
    ``mul.rn.f32`` (via ``llvm.nvvm.mul.rn.f``), which survives LLVM
    InstCombine so ptxas fuses ``_mul_2(a * b)`` into a single ``FMUL.M2``.
    Packed ``F2`` lowers to ``FMUL2`` (no ``.M2`` modifier on SM100).
    """
    if const_expr(isinstance(x, tuple)):
        return _f2(x) * 2.0
    return cute.math.mul(
        Float32(x),
        Float32(2.0),
        rounding=cute.math.RoundingMode.NEAREST_EVEN,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def relu_sq(x: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    x = _normalize(x)
    relu_x = relu(x, loc=loc, ip=ip)
    return relu_x * x


@dsl_user_op
def drelu_sq(
    x: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> Tuple[F32_or_F32x2, F32_or_F32x2]:
    """
    ReLU squared backward pass: computes gradient w.r.t. x and recomputes forward
    Given: relu_sq_out = max(x, 0) * x, and dout = grad w.r.t. relu_sq_out
    Returns: (dx, relu_sq_out) where:
    - dx = dout * 2 * x if x > 0, else 0
    - relu_sq_out = max(x, 0) * x
    """
    x = _normalize(x)
    dout = _normalize(dout)
    relu_x = relu(x, loc=loc, ip=ip)
    relu_sq_out = relu_x * x
    dx = _mul_2(dout * relu_x, loc=loc, ip=ip)
    return dx, relu_sq_out


@dsl_user_op
def gelu_tanh_approx(x: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    """
    gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            = 0.5 * x * (1 + tanh(x * (0.797885 + 0.0356774 * x * x)))
    """
    sqrt_2_over_pi = math.sqrt(2 / math.pi)  # ~0.797885
    sqrt_2_over_pi_coeff = 0.044715 * sqrt_2_over_pi  # ~0.0356774
    x = _normalize(x)
    x_sq = x * x
    x_sq_scaled = fma(x_sq, sqrt_2_over_pi_coeff, sqrt_2_over_pi)
    z = x * x_sq_scaled
    tanh_z = tanh(z, loc=loc, ip=ip)
    return 0.5 * fma(tanh_z, x, x)


@dsl_user_op
def dgelu_tanh_approx(
    x: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> Tuple[F32_or_F32x2, F32_or_F32x2]:
    """
    GELU tanh approximation backward pass: computes gradient w.r.t. x and recomputes forward
    Given: gelu_out = 0.5 * x * (1 + tanh(x * (c1 + c2 * x^2))), and dout = grad w.r.t. gelu_out
    Returns: (dx, gelu_out)

    Derivative uses the chain rule:
    d/dx[gelu(x)] = 0.5 * (1 + tanh(z)) + 0.5 * x * sech^2(z) * dz/dx
    where z = x * (c1 + c2 * x^2), dz/dx = c1 + 3 * c2 * x^2
    and sech^2(z) = 1 - tanh^2(z)
    """
    sqrt_2_over_pi = math.sqrt(2 / math.pi)  # c1 ~0.797885
    sqrt_2_over_pi_coeff = 0.044715 * sqrt_2_over_pi  # c2 ~0.0356774
    sqrt_2_over_pi_coeff_3 = 3.0 * sqrt_2_over_pi_coeff  # c3 ~0.01070322

    x = _normalize(x)
    dout = _normalize(dout)
    # Compute z = x * (c1 + c2 * x^2).
    x_sq = x * x
    x_sq_scaled = fma(x_sq, sqrt_2_over_pi_coeff, sqrt_2_over_pi)
    z = x * x_sq_scaled
    tanh_z = tanh(z, loc=loc, ip=ip)
    half_tanh_z_plus_one = fma(tanh_z, 0.5, 0.5)
    gelu_out = x * half_tanh_z_plus_one

    # Compute gradient. Fold 0.5 into dz_dx and keep explicit FMAs for FFMA2.
    sech2_z = fma(tanh_z, -tanh_z, 1.0)
    half_dz_dx = fma(x_sq, 0.5 * sqrt_2_over_pi_coeff_3, 0.5 * sqrt_2_over_pi)
    dgelu = fma(x * sech2_z, half_dz_dx, half_tanh_z_plus_one)
    return dout * dgelu, gelu_out


@dsl_user_op
def gelu_erf(x: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    """Exact GELU (torch approximate='none', timm/torchvision ViT default):
    gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    """
    inv_sqrt_2 = 1.0 / math.sqrt(2.0)
    x = _normalize(x)
    u = erf(x * inv_sqrt_2, fastmath=True, loc=loc, ip=ip)
    return 0.5 * fma(u, x, x)


@dsl_user_op
def dgelu_erf(
    x: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> Tuple[F32_or_F32x2, F32_or_F32x2]:
    """Exact-GELU backward: computes gradient w.r.t. x and recomputes forward.
    d/dx[gelu(x)] = Phi(x) + x * phi(x), with Phi(x) = 0.5 * (1 + erf(x/sqrt(2)))
    (the standard normal CDF) and phi(x) = exp(-x^2/2) / sqrt(2*pi) (the PDF).
    Returns: (dx, gelu_out)
    """
    inv_sqrt_2 = 1.0 / math.sqrt(2.0)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    neg_half_log2_e = -0.5 * math.log2(math.e)  # exp(-x^2/2) = exp2(x^2 * this)
    x = _normalize(x)
    dout = _normalize(dout)
    u = erf(x * inv_sqrt_2, fastmath=True, loc=loc, ip=ip)
    cdf = fma(u, 0.5, 0.5)
    gelu_out = x * cdf
    x_sq_scaled = x * x * neg_half_log2_e
    pdf_exp = exp2(x_sq_scaled, fastmath=True, loc=loc, ip=ip)
    x_scaled = x * inv_sqrt_2pi
    dgelu = fma(x_scaled, pdf_exp, cdf)
    return dout * dgelu, gelu_out


@dsl_user_op
def quick_gelu(x: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    """QuickGELU (CLIP lineage): x * sigmoid(1.702 * x)."""
    alpha = 1.702
    x = _normalize(x)
    return x * sigmoid(x, scale=alpha, loc=loc, ip=ip)


@dsl_user_op
def dquick_gelu(
    x: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> Tuple[F32_or_F32x2, F32_or_F32x2]:
    """QuickGELU backward: computes gradient w.r.t. x and recomputes forward.
    With s = sigmoid(1.702 * x) and out = x * s:
    d/dx = s + 1.702 * x * s * (1 - s) = s + 1.702 * out * (1 - s)
    Returns: (dx, out)
    """
    alpha = 1.702
    x = _normalize(x)
    dout = _normalize(dout)
    s = sigmoid(x, scale=alpha, loc=loc, ip=ip)
    out = x * s
    dgelu = fma(fma(out, -s, out), alpha, s)
    return dout * dgelu, out


@dsl_user_op
@cute.jit
def _softplus_scalar(value: Float32, *, loc=None, ip=None) -> Float32:
    use_linear = Boolean(value > 20.0)
    return (
        cute.math.log(
            Float32(cute.math.exp(value, fastmath=True, loc=loc, ip=ip)) + 1.0,
            fastmath=True,
            loc=loc,
            ip=ip,
        )
        if not use_linear
        else value
    )


@dsl_user_op
@cute.jit
def softplus(x: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    return map_lanes(x, _softplus_scalar, loc=loc, ip=ip)


@dsl_user_op
@cute.jit
def dsoftplus_from_output(out: Float32, dout: Float32, *, loc=None, ip=None) -> Float32:
    use_linear = Boolean(out > 20.0)
    dx = fma(-dout, cute.math.exp(-out, fastmath=True, loc=loc, ip=ip), dout)
    return dx if not use_linear else dout


@dsl_user_op
def silu(x: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    """
    silu(x) = x * sigmoid(x) = x * rcp(1 + exp(-x)).
    """
    x = _normalize(x)
    return x * sigmoid(x, loc=loc, ip=ip)


@dsl_user_op
def silu_tanh(x: F32_or_F32x2, *, already_halved: bool = False, loc=None, ip=None) -> F32_or_F32x2:
    """
    silu(x) = x * sigmoid(x) = x * (1 + tanh(x / 2)) / 2 = (0.5 * x) * tanh(0.5 * x) + (0.5 * x)
    This compiles down to 3 SASS instructions: FMUL to get 0.5 * x, MUFU.TANH, and FFMA.
    """
    x = _normalize(x)
    x_half = 0.5 * x if const_expr(not already_halved) else x
    return fma(x_half, tanh(x_half, loc=loc, ip=ip), x_half)


@dsl_user_op
def dsilu(
    x: F32_or_F32x2,
    dout: F32_or_F32x2,
    *,
    loc=None,
    ip=None,
) -> Tuple[F32_or_F32x2, F32_or_F32x2]:
    """
    SiLU backward pass: computes d_silu(x) * dout and recomputes silu(x).

    d_silu(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x))).
    """
    x = _normalize(x)
    dout = _normalize(dout)
    sigmoid_x = sigmoid(x, loc=loc, ip=ip)
    silu_x = x * sigmoid_x
    # d_silu = silu * (1 - sigmoid) + sigmoid. Computing silu*(1 - sigmoid)
    # first avoids large-positive-x cancellation (where sigmoid == 1 and
    # -silu * 1 + 1 swallows the +1). Explicit fma keeps F2 on FFMA2.
    d_silu = fma(silu_x, -sigmoid_x, silu_x) + sigmoid_x
    return d_silu * dout, silu_x


@dsl_user_op
def dsilu_tanh(
    x: F32_or_F32x2,
    dout: F32_or_F32x2,
    *,
    already_halved: bool = False,
    loc=None,
    ip=None,
) -> Tuple[F32_or_F32x2, F32_or_F32x2]:
    """
    SiLU backward using sigmoid(x) = 0.5 * (1 + tanh(0.5 * x)).
    """
    x = _normalize(x)
    dout = _normalize(dout)
    x_half = 0.5 * x if const_expr(not already_halved) else x
    tanh_x_half = tanh(x_half, loc=loc, ip=ip)
    sigmoid_x = fma(tanh_x_half, 0.5, 0.5)
    silu_x = fma(x_half, tanh_x_half, x_half)
    d_silu = fma(silu_x, -sigmoid_x, silu_x) + sigmoid_x
    return d_silu * dout, silu_x


def _minimumf_scalar(x: Float32, c: float, *, loc=None, ip=None) -> Float32:
    # NaN-PROPAGATING arith.minimumf -> ONE FMNMX.NAN. NOT arith.minnumf: its
    # IEEE minNum semantics (NaN -> other operand) cost a 4-op
    # FSETP.NAN/FSETP/FSELx2 expansion in SASS, and would silently clamp NaN
    # preacts to the limit where torch.clamp propagates them.
    return Float32(
        arith.minimumf(
            Float32(x).ir_value(loc=loc, ip=ip),
            Float32(c).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _minimumf(x: F32_or_F32x2, c: float, *, loc=None, ip=None) -> F32_or_F32x2:
    return map_lanes(x, _minimumf_scalar, c, loc=loc, ip=ip)


def _maximumf_scalar(x: Float32, c: float, *, loc=None, ip=None) -> Float32:
    return Float32(
        arith.maximumf(
            Float32(x).ir_value(loc=loc, ip=ip),
            Float32(c).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _maximumf(x: F32_or_F32x2, c: float, *, loc=None, ip=None) -> F32_or_F32x2:
    return map_lanes(x, _maximumf_scalar, c, loc=loc, ip=ip)


@dsl_user_op
@cute.jit
def _where_gt(val: F32_or_F32x2, x: F32_or_F32x2, c: float, *, loc=None, ip=None) -> F32_or_F32x2:
    """val where x > c else 0, elementwise."""
    if const_expr(not isinstance(val, tuple)):
        return val if Boolean(x > c) else Float32(0.0)
    return F2(
        val[0] if Boolean(x[0] > c) else Float32(0.0),
        val[1] if Boolean(x[1] > c) else Float32(0.0),
    )


@dsl_user_op
@cute.jit
def _where_lt(val: F32_or_F32x2, x: F32_or_F32x2, c: float, *, loc=None, ip=None) -> F32_or_F32x2:
    """val where x < c else 0, elementwise — the clamp-saturation grad mask
    (zero at equality, matching scalar torch.clamp backward in PyTorch 2.14+)."""
    if const_expr(not isinstance(val, tuple)):
        return val if Boolean(x < c) else Float32(0.0)
    return F2(
        val[0] if Boolean(x[0] < c) else Float32(0.0),
        val[1] if Boolean(x[1] < c) else Float32(0.0),
    )


@dsl_user_op
@cute.jit
def _where_abs_lt(
    val: F32_or_F32x2, x: F32_or_F32x2, c: float, *, loc=None, ip=None
) -> F32_or_F32x2:
    """val where |x| < c else 0 — the two-sided clamp mask as ONE compare +
    one select: FSETP takes an |x| operand modifier, so this beats the naive
    (x < c) & (x > -c) spelling by a setp+sel pair per element. NaN corner:
    |NaN| < c is false, so val(NaN) masks to 0 either way."""
    if const_expr(not isinstance(val, tuple)):
        return val if Boolean(abs(x) < c) else Float32(0.0)
    return F2(
        val[0] if Boolean(abs(x[0]) < c) else Float32(0.0),
        val[1] if Boolean(abs(x[1]) < c) else Float32(0.0),
    )


@dsl_user_op
@cute.jit
def _where_neg(
    if_neg: F32_or_F32x2, if_nonneg: F32_or_F32x2, x: F32_or_F32x2, *, loc=None, ip=None
) -> F32_or_F32x2:
    """if_neg where x < 0 else if_nonneg, elementwise."""
    if const_expr(not isinstance(x, tuple)):
        return if_neg if Boolean(x < 0.0) else if_nonneg
    return F2(
        if_neg[0] if Boolean(x[0] < 0.0) else if_nonneg[0],
        if_neg[1] if Boolean(x[1] < 0.0) else if_nonneg[1],
    )


@dsl_user_op
def _rcp1p_cubic(e: F32_or_F32x2, *, scale: float = 1.0, loc=None, ip=None) -> F32_or_F32x2:
    """scale / (1 + e) on e in [0, 1] without MUFU.RCP via a deg-2 minimax guess
    plus 1 cubic refinement step (6 FFMAs total, max rel err (1/99)^3 = 1.03e-6).

    1. Initial guess: y0 = scale * (98 - 80e + 32e^2) / 99 (deg-2 polynomial).
       Its relative residual r = 1 - (1 + e)*y0/scale = -T_3(2e - 1) / 99 is the
       shifted deg-3 Chebyshev polynomial (equioscillating at +-1/99 on [0, 1]),
       so y0 is the exact deg-2 relative minimax polynomial for 1/(1 + e).
    2. Cubic refinement (deg-2 geometric/Taylor series of y0 / (1 - r)):
       1/(1 + e) = y0 / (1 - r) = y0 * (1 + r + r^2 + ...), truncated at deg 2:
       y1 = y0 * (1 + r + r^2), leaving residual r^3 <= 1.03e-6. Adding 1 FFMA
       over 1-step Newton y0*(1 + r) cuts error 100x (1.02e-4 -> 1.03e-6) and is
       8.6x tighter than direct deg-6 minimax at the same 6 FFMAs (fewer constants).
    3. Scale folding: scaling y0 by ``scale`` and computing d = (1 + e) / scale
       keeps r = 1 - d*y0 invariant and saves a final multiply.

    Callers factor out roots (e.g. t*(1 + t)^2) first so relative error stays
    bounded near zeros.
    """
    c2 = scale * (32.0 / 99.0)
    c1 = scale * (-80.0 / 99.0)
    c0 = scale * (98.0 / 99.0)
    inv_scale = 1.0 / scale
    e = _normalize(e)
    y0 = fma(fma(e, c2, c1), e, c0)
    d = e + 1.0 if const_expr(scale == 1.0) else fma(e, inv_scale, inv_scale)
    r = fma(-d, y0, 1.0)
    t = fma(r, r, r)
    return fma(y0, t, y0)


@dsl_user_op
def swiglu(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    limit: float = math.inf,
    *,
    loc=None,
    ip=None,
) -> F32_or_F32x2:
    """SwiGLU: silu(x) * y.
    A finite ``limit`` applies the DeepSeek-V4 preact clamp (their swiglu_limit=10.0):
    x <- min(x, limit) (above only), y <- clamp(y, -limit, limit). Default inf compiles
    the clamp out.
    """
    x = _normalize(x)
    y = _normalize(y)
    if const_expr(limit != math.inf):
        x = _minimumf(x, limit, loc=loc, ip=ip)
        y = _maximumf(_minimumf(y, limit, loc=loc, ip=ip), -limit, loc=loc, ip=ip)
    return silu(x, loc=loc, ip=ip) * y


@dsl_user_op
def swiglu_tanh(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    limit: float = math.inf,
    *,
    loc=None,
    ip=None,
) -> F32_or_F32x2:
    """Tanh-based SwiGLU with optional DeepSeek-V4 preact clamp."""
    x = _normalize(x)
    y = _normalize(y)
    if const_expr(limit != math.inf):
        x = _minimumf(x, limit, loc=loc, ip=ip)
        y = _maximumf(_minimumf(y, limit, loc=loc, ip=ip), -limit, loc=loc, ip=ip)
    return silu_tanh(x, loc=loc, ip=ip) * y


swiglu_dsv4 = functools.partial(swiglu, limit=10.0)
swiglu_dsv4_tanh = functools.partial(swiglu_tanh, limit=10.0)


@dsl_user_op
def dswiglu(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    dout: F32_or_F32x2,
    limit: float = math.inf,
    *,
    loc=None,
    ip=None,
) -> Tuple[F32_or_F32x2, F32_or_F32x2, F32_or_F32x2]:
    """
    SwiGLU backward pass: computes gradients w.r.t. x (gate) and y (up projection)
    Given: swiglu_out = silu(x) * y, and dout = grad w.r.t. swiglu_out
    Returns: (dx, dy, swiglu_out) where dx = dout * y * d_silu(x), dy = dout * silu(x)

    d_silu(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))

    A finite ``limit`` applies the DeepSeek-V4 preact clamp (see swiglu): math runs
    on the clamped preacts and grads are zeroed where the clamp saturates, including
    equality (dx where x >= limit; dy where |y| >= limit). Masking against the clamped
    x, y is mathematically identical to masking against the raw inputs (incl. NaN)
    and frees two live registers per element across the backward math.
    """
    x = _normalize(x)
    y = _normalize(y)
    dout = _normalize(dout)
    if const_expr(limit != math.inf):
        x = _minimumf(x, limit, loc=loc, ip=ip)
        y = _maximumf(_minimumf(y, limit, loc=loc, ip=ip), -limit, loc=loc, ip=ip)
    sigmoid_x = sigmoid(x, loc=loc, ip=ip)
    silu_x = x * sigmoid_x
    silu_x_dout = silu_x * dout
    # d_silu(x) * dout = sigmoid_x * dout + (silu_x * dout) * (1 - sigmoid_x).
    # Pairing -silu_x_dout * sigmoid_x + silu_x_dout first cancels the O(x)
    # terms cleanly to 0 at large positive x (same 2 FFMAs, zero cancellation).
    d_silu_x_dout = fma(sigmoid_x, dout, fma(-silu_x_dout, sigmoid_x, silu_x_dout))
    dx = d_silu_x_dout * y
    dy = silu_x_dout
    swiglu_out = silu_x * y
    if const_expr(limit != math.inf):
        dx = _where_lt(dx, x, limit, loc=loc, ip=ip)
        dy = _where_abs_lt(dy, y, limit, loc=loc, ip=ip)
    return dx, dy, swiglu_out


@dsl_user_op
def dswiglu_tanh(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    dout: F32_or_F32x2,
    limit: float = math.inf,
    *,
    already_halved: bool = False,
    loc=None,
    ip=None,
) -> Tuple[F32_or_F32x2, F32_or_F32x2, F32_or_F32x2]:
    """
    SwiGLU backward using sigmoid(x) = 0.5 * (1 + tanh(0.5 * x)), with optional
    DeepSeek-V4 preact clamp.
    """
    x = _normalize(x)
    y = _normalize(y)
    dout = _normalize(dout)
    if const_expr(limit != math.inf):
        assert not already_halved, "limit clamping requires unhalved x"
        x = _minimumf(x, limit, loc=loc, ip=ip)
        y = _maximumf(_minimumf(y, limit, loc=loc, ip=ip), -limit, loc=loc, ip=ip)
    if const_expr(not already_halved):
        sigmoid_x = sigmoid_tanh(x, loc=loc, ip=ip)
        silu_x = x * sigmoid_x
    else:
        tanh_x = tanh(x, loc=loc, ip=ip)
        sigmoid_x = fma(tanh_x, 0.5, 0.5)
        silu_x = fma(x, tanh_x, x)
    silu_x_dout = silu_x * dout
    d_silu_x_dout = fma(sigmoid_x, dout, fma(-silu_x_dout, sigmoid_x, silu_x_dout))
    dx = d_silu_x_dout * y
    dy = silu_x_dout
    swiglu_out = silu_x * y
    if const_expr(limit != math.inf):
        dx = _where_lt(dx, x, limit, loc=loc, ip=ip)
        dy = _where_abs_lt(dy, y, limit, loc=loc, ip=ip)
    return dx, dy, swiglu_out


dswiglu_dsv4 = functools.partial(dswiglu, limit=10.0)
dswiglu_dsv4_tanh = functools.partial(dswiglu_tanh, limit=10.0)


@dsl_user_op
def swiglu_oai(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    alpha: float = 1.702,
    limit: float = math.inf,
    *,
    loc=None,
    ip=None,
) -> F32_or_F32x2:
    """The swiglu variant used in gpt-oss, which has a scaling factor on x and bias of 1 to y.
    https://github.com/openai/gpt-oss/blob/7be9334950053a888e24887a57dac797a17d6e00/gpt_oss/torch/model.py#L249
    x * sigmoid(alpha * x) * (y + 1)
    A finite ``limit`` applies the gpt-oss preact clamp (their swiglu_limit=7.0):
    x <- min(x, limit) (above only), y <- clamp(y, -limit, limit). The default
    inf compiles the clamp out.
    """
    x = _normalize(x)
    y = _normalize(y)
    if const_expr(limit != math.inf):
        x = _minimumf(x, limit, loc=loc, ip=ip)
        y = _maximumf(_minimumf(y, limit, loc=loc, ip=ip), -limit, loc=loc, ip=ip)
    sigmoid_alpha_x = sigmoid(x, scale=alpha, loc=loc, ip=ip)
    silu_x = x * sigmoid_alpha_x
    return fma(silu_x, y, silu_x)


@dsl_user_op
def swiglu_oai_tanh(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    alpha: float = 1.702,
    limit: float = math.inf,
    *,
    loc=None,
    ip=None,
) -> F32_or_F32x2:
    """Tanh-based swiglu_oai kept for SASS/accuracy comparison."""
    x = _normalize(x)
    y = _normalize(y)
    if const_expr(limit != math.inf):
        x = _minimumf(x, limit, loc=loc, ip=ip)
        y = _maximumf(_minimumf(y, limit, loc=loc, ip=ip), -limit, loc=loc, ip=ip)
    half_alpha = 0.5 * alpha
    alpha_x_half = half_alpha * x
    tanh_alpha_x_half = tanh(alpha_x_half, loc=loc, ip=ip)
    x_half = 0.5 * x
    silu_x = fma(x_half, tanh_alpha_x_half, x_half)
    return fma(silu_x, y, silu_x)


@dsl_user_op
def dswiglu_oai(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    dout: F32_or_F32x2,
    alpha: float = 1.702,
    limit: float = math.inf,
    *,
    loc=None,
    ip=None,
) -> Tuple[F32_or_F32x2, F32_or_F32x2, F32_or_F32x2]:
    """
    Swiglu OAI backward pass: computes gradients w.r.t. x and y
    Given: swiglu_oai_out = x * sigmoid(alpha * x) * (y + 1), and dout = grad w.r.t. swiglu_oai_out
    Returns: (dx, dy, swiglu_oai_out)

    Derivative of x * sigmoid(alpha * x) w.r.t. x:
    d/dx[x * sigmoid(alpha * x)] = sigmoid(alpha * x) + alpha * x * sigmoid(alpha * x) * (1 - sigmoid(alpha * x))

    A finite ``limit`` applies the gpt-oss preact clamp (see swiglu_oai): the
    math runs on the clamped preacts and the grads are zeroed where the clamp
    saturates, including equality (dx where x >= limit; dy where |y| >= limit),
    like scalar torch.clamp backward in PyTorch 2.14+.
    """
    x = _normalize(x)
    y = _normalize(y)
    dout = _normalize(dout)
    if const_expr(limit != math.inf):
        x = _minimumf(x, limit, loc=loc, ip=ip)
        y = _maximumf(_minimumf(y, limit, loc=loc, ip=ip), -limit, loc=loc, ip=ip)
    sigmoid_alpha_x = sigmoid(x, scale=alpha, loc=loc, ip=ip)
    silu_x = x * sigmoid_alpha_x
    silu_x_dout = silu_x * dout
    silu_x_minus_product = fma(silu_x, -sigmoid_alpha_x, silu_x)
    sigmoid_plus_alpha_diff = fma(silu_x_minus_product, alpha, sigmoid_alpha_x)
    d_silu_x_dout = sigmoid_plus_alpha_diff * dout
    dx = fma(d_silu_x_dout, y, d_silu_x_dout)
    dy = silu_x_dout
    swiglu_out = fma(silu_x, y, silu_x)
    if const_expr(limit != math.inf):
        dx = _where_lt(dx, x, limit, loc=loc, ip=ip)
        dy = _where_abs_lt(dy, y, limit, loc=loc, ip=ip)
    return dx, dy, swiglu_out


@dsl_user_op
def dswiglu_oai_tanh(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    dout: F32_or_F32x2,
    alpha: float = 1.702,
    limit: float = math.inf,
    *,
    loc=None,
    ip=None,
) -> Tuple[F32_or_F32x2, F32_or_F32x2, F32_or_F32x2]:
    """Tanh-based dswiglu_oai kept for SASS/accuracy comparison."""
    x = _normalize(x)
    y = _normalize(y)
    dout = _normalize(dout)
    if const_expr(limit != math.inf):
        x = _minimumf(x, limit, loc=loc, ip=ip)
        y = _maximumf(_minimumf(y, limit, loc=loc, ip=ip), -limit, loc=loc, ip=ip)
    sigmoid_alpha_x = sigmoid_tanh(x, scale=alpha, loc=loc, ip=ip)
    silu_x = x * sigmoid_alpha_x
    silu_x_dout = silu_x * dout
    silu_x_minus_product = fma(silu_x, -sigmoid_alpha_x, silu_x)
    sigmoid_plus_alpha_diff = fma(silu_x_minus_product, alpha, sigmoid_alpha_x)
    d_silu_x_dout = sigmoid_plus_alpha_diff * dout
    dx = fma(d_silu_x_dout, y, d_silu_x_dout)
    dy = silu_x_dout
    swiglu_out = fma(silu_x, y, silu_x)
    if const_expr(limit != math.inf):
        dx = _where_lt(dx, x, limit, loc=loc, ip=ip)
        dy = _where_abs_lt(dy, y, limit, loc=loc, ip=ip)
    return dx, dy, swiglu_out


@dsl_user_op
def situglu(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    beta1: float = 4.0,
    beta2: float = 25.0,
    *,
    loc=None,
    ip=None,
) -> F32_or_F32x2:
    """Kimi K3 SiTU-GLU (Sigmoid Tanh Unit GLU) using MUFU.EX2 + MUFU.RCP:
    situglu(x, y) = [beta1 * tanh(x / beta1) * sigmoid(x)] * [beta2 * tanh(y / beta2)]
    (with default beta1=4.0, beta2=25.0; beta2=inf disables up-branch soft-capping).

    For the Kimi K3 default beta1=4.0, shares r = exp(-|x|/2) for both tanh(x/4) and
    sigmoid(x) and uses Montgomery batch inversion invD = rcp((1+r)*(1+r^2)*(1+ey))
    (D in [1, 8], never overflows/underflows), cutting MUFUs from 6 to 3 (2 EX2 + 1 RCP)
    with equal or better accuracy than 6 independent EX2+RCP ops.
    """
    log2_e = math.log2(math.e)
    x = _normalize(x)
    y = _normalize(y)
    if const_expr(beta1 == 4.0 and beta2 != math.inf):
        # At beta1=4, tanh(x/4) uses exp(-|x|/2) and sigmoid(x) uses exp(-|x|),
        # so one MUFU.EX2 computes r = exp(-|x|/2) and one FMUL gives r^2 = exp(-|x|):
        #   tanh(x/4)  = sign(x) * (1 - r) / (1 + r)
        #   sigmoid(x) = (1 if x >= 0 else r^2) / (1 + r^2)
        #   tanh(y/b2) = sign(y) * (1 - ey) / (1 + ey),  ey = exp(-2*|y|/beta2)
        # Using |x|, |y| (folded free into FMUL) bounds r, r^2, ey to [0, 1],
        # so the combined denominator D = (1 + r)*(1 + r^2)*(1 + ey) stays in
        # [1, 8] across [-inf, +inf] — avoiding early overflow (at x=-59 with
        # signed exp) and inf*0=NaN when batching all 3 reciprocals into 1 MUFU.RCP.
        # Net: 3 MUFUs (2 EX2 + 1 RCP) instead of 6 naive (3 EX2 + 3 RCP).
        neg_half_log2_e = -0.5 * log2_e
        neg_2invb2_log2_e = (-2.0 / beta2) * log2_e
        c_prod = beta1 * beta2
        r = exp2(
            absf(x, loc=loc, ip=ip) * neg_half_log2_e,
            fastmath=True,
            loc=loc,
            ip=ip,
        )
        ey = exp2(
            absf(y, loc=loc, ip=ip) * neg_2invb2_log2_e,
            fastmath=True,
            loc=loc,
            ip=ip,
        )
        r2 = r * r
        # Compute D = (r + 1)*(r^2 + 1)*(ey + 1) using v*(1 + u) = fma(v, u, v) (3 ops vs 5):
        #   a  = r + 1
        #   ab = a*r^2 + a   = (r + 1)*(r^2 + 1)
        #   D  = ab*ey + ab  = (r + 1)*(r^2 + 1)*(ey + 1)
        a = r + 1.0
        ab = fma(a, r2, a)
        invD = rcp(
            fma(ab, ey, ab),
            approx=True,
            ftz=True,
            loc=loc,
            ip=ip,
        )
        # Fuse (1 - r) * num_y into one FMA (saves 1 FADD/FADD2):
        #   p = fma(-r, num_y, num_y) = (1 - r) * num_y
        #   num = p if x >= 0 else -p * r^2
        num_y = copysign(fma(ey, -c_prod, c_prod), y, loc=loc, ip=ip)
        p = fma(-r, num_y, num_y)
        return _where_neg(-p * r2, p, x, loc=loc, ip=ip) * invD
    elif const_expr(beta1 == 4.0):
        # beta2 == math.inf: up branch unclamped, 2 MUFUs (1 EX2 + 1 RCP)
        neg_half_log2_e = -0.5 * log2_e
        r = exp2(
            absf(x, loc=loc, ip=ip) * neg_half_log2_e,
            fastmath=True,
            loc=loc,
            ip=ip,
        )
        r2 = r * r
        a = r + 1.0
        # fma(a, r2, a) = a*r^2 + a = (r + 1)*(r^2 + 1) (2 ops vs 3).
        invD = rcp(
            fma(a, r2, a),
            approx=True,
            ftz=True,
            loc=loc,
            ip=ip,
        )
        # Fuse (1 - r) * y into one FMA; final * beta1 (= 4.0) fuses into FMUL.M4 on scalar F32.
        p = fma(-r, y, y)
        return (_where_neg(-p * r2, p, x, loc=loc, ip=ip) * invD) * beta1
    else:
        t1 = tanh_exp(x, scale=1.0 / beta1, loc=loc, ip=ip)
        s = sigmoid(x, loc=loc, ip=ip)
        if const_expr(beta2 != math.inf):
            t2 = tanh_exp(y, scale=1.0 / beta2, loc=loc, ip=ip)
            c_prod = beta1 * beta2
            return t1 * t2 * (s * c_prod)
        return t1 * y * (s * beta1)


@dsl_user_op
def situglu_tanh(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    beta1: float = 4.0,
    beta2: float = 25.0,
    *,
    loc=None,
    ip=None,
) -> F32_or_F32x2:
    """Kimi K3 SiTU-GLU using MUFU.TANH approximation.

    For the Kimi K3 default beta1=4.0, computes sigmoid(x) from t1 = tanh(x/4) via
    the double-angle identity + _rcp1p_cubic(t1^2) instead of a third MUFU.TANH
    (both faster on the XU pipe and far more accurate for negative x).
    """
    inv_b1 = 1.0 / beta1
    c_half = 0.5 * beta1 * beta2 if const_expr(beta2 != math.inf) else 0.5 * beta1
    x = _normalize(x)
    y = _normalize(y)
    t1 = tanh(x * inv_b1, loc=loc, ip=ip)
    u_factor = tanh(y * (1.0 / beta2), loc=loc, ip=ip) if const_expr(beta2 != math.inf) else y
    if const_expr(beta1 == 4.0):
        # Step-by-step derivation for beta1 = 4 (with t1 = tanh(x/4), c_half = c/2):
        #   1. situglu(x, y) = c * t1 * u_factor * sigmoid(x)
        #   2. tanh(x/2) = 2*t1 / (1 + t1^2)                  [double-angle: x/2 = 2*(x/4)]
        #   3. sigmoid(x) = (1 + tanh(x/2)) / 2
        #                 = (1 + 2*t1/(1 + t1^2)) / 2
        #                 = (1 + 2*t1 + t1^2) / (2*(1 + t1^2))
        #                 = (1 + t1)^2 / (2*(1 + t1^2))
        #   4. situglu(x, y) = [t1 * u_factor * (1 + t1)^2] * [c_half / (1 + t1^2)]
        #   5. Replace MUFU.RCP(1 + t1^2) with _rcp1p_cubic(t1^2, scale=c_half)
        #      (e = t1^2 in [0, 1], 6 pure FFMAs, max rel err 1.03e-6).
        # Why _rcp1p_cubic instead of a third MUFU.TANH (tanh(0.5 * x)):
        # - SASS / pipes: trades +7 FMA ops/elem on H100 (+7 FMA2 per 2 elems = 3.5 FMA2
        #   per MUFU on SM100) to eliminate 1 MUFU.TANH (3 -> 2). Since XU runs at 1/8
        #   FMA rate (8 clk vs ~1 clk), the XU wall drops 1.5x (24 -> 16 clk/elem on
        #   H100, 48 -> 32 clk/pair on SM100) while FMA stays below XU (13.5 clk).
        # - Accuracy: MUFU.TANH(0.5*x) saturates early to -1, causing severe cancellation
        #   in 1 + tanh(0.5*x) (46.5% BF16 mismatch for x in [-15, -4]). Evaluating tanh
        #   at x/4 and squaring (1 + t1)^2 cuts max_rel ~234x (5.07e-2 -> 2.16e-4) and
        #   BF16 mismatches ~25x (17.1% -> 0.68%) over x in [-15, 15].
        pc = _rcp1p_cubic(t1 * t1, scale=c_half, loc=loc, ip=ip)
        # Applying v * (1 + t1) = fma(t1, v, v) twice takes 4 ops (t1*u, 2x fma, *pc)
        # vs 5 ops for a = t1 + 1, a*a, t1*u, *a2, *pc (all hidden under _rcp1p_cubic).
        v = t1 * u_factor
        v = fma(t1, v, v)
        v = fma(t1, v, v)
        return v * pc
    else:
        # sigmoid(x) = 0.5 * (1 + tanh(0.5 * x)), with c = beta1 * beta2 (or beta1)
        # folded in as c_half = 0.5 * c so cs = c * sigmoid(x) = fma(th, c_half, c_half).
        th = tanh(x * 0.5, loc=loc, ip=ip)
        cs = fma(th, c_half, c_half)
        return t1 * u_factor * cs


@dsl_user_op
def dsituglu(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    dout: F32_or_F32x2,
    beta1: float = 4.0,
    beta2: float = 25.0,
    *,
    loc=None,
    ip=None,
) -> Tuple[F32_or_F32x2, F32_or_F32x2, F32_or_F32x2]:
    """Kimi K3 SiTU-GLU backward pass using MUFU.EX2 + MUFU.RCP.
    Returns: (dx, dy, situglu_out) where:
      g = beta1 * t1 * s,  u = beta2 * t2  (or y if beta2 == inf)
      out = g * u
      dy = dout * g * (1 - t2^2)           (or dout * g if beta2 == inf)
      dx = dout * u * (s * (1 - t1^2) + beta1 * t1 * s * (1 - s))

    For beta1=4.0, uses shared r = exp(-|x|/2) + 2-way batch inversion rcp((1+r)*(1+r^2))
    (4 MUFUs: 2 EX2 + 2 RCP vs 6 naive, balanced with FMA on SM90/SM100) and computes
    s*(1-s) = inv_b * s_neg with zero cancellation at large |x|.
    """
    log2_e = math.log2(math.e)
    x = _normalize(x)
    y = _normalize(y)
    dout = _normalize(dout)
    if const_expr(beta1 == 4.0):
        neg_half_log2_e = -0.5 * log2_e
        r = exp2(
            absf(x, loc=loc, ip=ip) * neg_half_log2_e,
            fastmath=True,
            loc=loc,
            ip=ip,
        )
        r2 = r * r
        # Batch invert a = (r + 1) and b = (r^2 + 1) without materializing b (4 ops vs 5):
        #   ab    = fma(a, r2, a)         = (r + 1)*(r^2 + 1)
        #   inv_a = fma(r2, inv_ab, inv_ab) = (r^2 + 1) / ab = 1 / (r + 1)
        a = r + 1.0
        inv_ab = rcp(fma(a, r2, a), approx=True, ftz=True, loc=loc, ip=ip)
        inv_a = fma(r2, inv_ab, inv_ab)
        inv_b = a * inv_ab
        t1_abs = fma(inv_a, 2.0, -1.0)
        c1 = copysign(t1_abs * beta1, x, loc=loc, ip=ip)
        s_neg = r2 * inv_b
        s = _where_neg(s_neg, inv_b, x, loc=loc, ip=ip)
        g = c1 * s
        s_1ms = inv_b * s_neg
        dg = fma(s, fma(t1_abs, -t1_abs, 1.0), c1 * s_1ms)
    else:
        t1 = tanh_exp(x, scale=1.0 / beta1, loc=loc, ip=ip)
        s = sigmoid(x, loc=loc, ip=ip)
        g = (t1 * s) * beta1
        dg = fma(s, fma(t1, -t1, 1.0), fma(-g, s, g))
    if const_expr(beta2 != math.inf):
        t2 = tanh_exp(y, scale=1.0 / beta2, loc=loc, ip=ip)
        u = t2 * beta2
        out = g * u
        dy = (g * dout) * fma(t2, -t2, 1.0)
        dx = (u * dout) * dg
    else:
        out = g * y
        dy = g * dout
        dx = (y * dout) * dg
    return dx, dy, out


@dsl_user_op
def dsituglu_tanh(
    x: F32_or_F32x2,
    y: F32_or_F32x2,
    dout: F32_or_F32x2,
    beta1: float = 4.0,
    beta2: float = 25.0,
    *,
    loc=None,
    ip=None,
) -> Tuple[F32_or_F32x2, F32_or_F32x2, F32_or_F32x2]:
    """Kimi K3 SiTU-GLU backward pass using MUFU.TANH approximation.

    For the Kimi K3 default beta1=4.0, reuses t1 = tanh(x/4) with the double-angle
    identity + _rcp1p_cubic(t1^2, scale=2.0) (2 MUFU.TANH instead of 3), matching
    forward situglu_tanh and cutting BF16 mismatch from 17.5% to <1% (46.6% -> 1.6%
    in the negative tail) while remaining ~20% faster than dsituglu on SM100.
    """
    inv_b1 = 1.0 / beta1
    x = _normalize(x)
    y = _normalize(y)
    dout = _normalize(dout)
    t1 = tanh(x * inv_b1, loc=loc, ip=ip)
    if const_expr(beta1 == 4.0):
        # Double-angle identities with t1 = tanh(x/4), p2 = 2 / (1 + t1^2) via _rcp1p_cubic:
        #   s4  = 4 * sigmoid(x) = 2*(1 + t1)^2 / (1 + t1^2) = (1 + t1)^2 * p2
        #   g   = 4 * t1 * sigmoid(x) = t1 * s4
        #   q   = 1 - t1^2
        #   h4  = q * p2 = 2*(1 - t1^2) / (1 + t1^2) = 2 * sech(x/2)
        #       => h4^2 = 4 * sech^2(x/2) = 16 * s * (1 - s)  (zero cancellation)
        #   dg4 = 4 * dg = s4 * q + t1 * h4^2
        # Folding * 4 into p2 (scale=2.0 vs 0.5) avoids two separate * 4.0 FMUL2s
        # on SM100 (for g and t1*h^2) at the cost of a single * 0.25 on dx below.
        p2 = _rcp1p_cubic(t1 * t1, scale=2.0, loc=loc, ip=ip)
        v = fma(t1, p2, p2)
        s4 = fma(t1, v, v)
        g = t1 * s4
        q = fma(t1, -t1, 1.0)
        h4 = q * p2
        dg_scaled = fma(s4, q, t1 * (h4 * h4))
    else:
        s = sigmoid_tanh(x, loc=loc, ip=ip)
        g = (t1 * s) * beta1
        dg_scaled = fma(s, fma(t1, -t1, 1.0), fma(-g, s, g))
    if const_expr(beta2 != math.inf):
        t2 = tanh(y * (1.0 / beta2), loc=loc, ip=ip)
        u = t2 * beta2
        out = g * u
        dy = (g * dout) * fma(t2, -t2, 1.0)
        dx = (u * dout) * dg_scaled
    else:
        out = g * y
        dy = g * dout
        dx = (y * dout) * dg_scaled
    if const_expr(beta1 == 4.0):
        # Undo the 4x scale carried on dg_scaled = 4*dg above; keeping * 0.25
        # after the final multiply lets scalar F32 (SM90) fuse it into FMUL.D4
        # (0 extra ops on SM90, -1 FMUL2 on SM100 vs unscaled scale=0.5).
        dx = dx * 0.25
    return dx, dy, out


@dsl_user_op
def glu(x: F32_or_F32x2, y: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    """GLU: Gated Linear Unit
    glu(x, y) = sigmoid(x) * y
    """
    x = _normalize(x)
    y = _normalize(y)
    return sigmoid(x, loc=loc, ip=ip) * y


@dsl_user_op
def dglu(
    x: F32_or_F32x2, y: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> Tuple[F32_or_F32x2, F32_or_F32x2, F32_or_F32x2]:
    """
    GLU backward pass: computes gradients w.r.t. x (gate) and y (up projection)
    Given: glu_out = sigmoid(x) * y, and dout = grad w.r.t. glu_out
    Returns: (dx, dy, glu_out) where:
    - dx = dout * y * sigmoid(x) * (1 - sigmoid(x))
    - dy = dout * sigmoid(x)
    - glu_out = sigmoid(x) * y
    """
    x = _normalize(x)
    y = _normalize(y)
    dout = _normalize(dout)
    sigmoid_x = sigmoid(x, loc=loc, ip=ip)
    sigmoid_x_dout = sigmoid_x * dout
    glu_out = sigmoid_x * y
    # dx = (y - glu_out) * sigmoid_x_dout.
    return (y - glu_out) * sigmoid_x_dout, sigmoid_x_dout, glu_out


@dsl_user_op
def reglu(x: F32_or_F32x2, y: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    """ReGLU: ReLU Gated Linear Unit
    reglu(x, y) = relu(x) * y = max(x, 0) * y
    """
    x = _normalize(x)
    y = _normalize(y)
    return relu(x, loc=loc, ip=ip) * y


@dsl_user_op
def dreglu(
    x: F32_or_F32x2, y: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> Tuple[F32_or_F32x2, F32_or_F32x2, F32_or_F32x2]:
    """
    ReGLU backward pass: computes gradients w.r.t. x (gate) and y (up projection)
    Given: reglu_out = relu(x) * y, and dout = grad w.r.t. reglu_out
    Returns: (dx, dy, reglu_out) where:
    - dx = dout * y if x > 0, else 0
    - dy = dout * relu(x)
    - reglu_out = relu(x) * y
    """
    x = _normalize(x)
    y = _normalize(y)
    dout = _normalize(dout)
    dx, relu_x = drelu(x, dout * y, loc=loc, ip=ip)
    return dx, dout * relu_x, relu_x * y


@dsl_user_op
def geglu(x: F32_or_F32x2, y: F32_or_F32x2, *, loc=None, ip=None) -> F32_or_F32x2:
    """GeGLU: GELU Gated Linear Unit
    geglu(x, y) = gelu(x) * y
    Uses the tanh approximation of GELU
    """
    x = _normalize(x)
    y = _normalize(y)
    return gelu_tanh_approx(x, loc=loc, ip=ip) * y


@dsl_user_op
def dgeglu(
    x: F32_or_F32x2, y: F32_or_F32x2, dout: F32_or_F32x2, *, loc=None, ip=None
) -> Tuple[F32_or_F32x2, F32_or_F32x2, F32_or_F32x2]:
    """
    GeGLU backward pass: computes gradients w.r.t. x (gate) and y (up projection)
    Given: geglu_out = gelu(x) * y, and dout = grad w.r.t. geglu_out
    Returns: (dx, dy, geglu_out) where:
    - dx = dout * y * d_gelu(x)
    - dy = dout * gelu(x)
    - geglu_out = gelu(x) * y
    """
    x = _normalize(x)
    y = _normalize(y)
    dout = _normalize(dout)
    # Reuse dgelu_tanh_approx to compute d_gelu(x) * dout and gelu(x).
    dgelu_x_dout, gelu_x = dgelu_tanh_approx(x, dout, loc=loc, ip=ip)
    return dgelu_x_dout * y, gelu_x * dout, gelu_x * y


# ============================================================================
# Activation name -> function maps
# ============================================================================

act_fn_map = {
    None: None,
    "silu": silu,
    "silu-tanh": silu_tanh,
    "relu": relu,
    "relu_sq": relu_sq,
    "gelu_tanh_approx": gelu_tanh_approx,
    "gelu_erf": gelu_erf,
    "quick_gelu": quick_gelu,
    "tanh": tanh,
}

dact_fn_map = {
    None: None,
    "silu": dsilu,
    "silu-tanh": dsilu_tanh,
    "relu": drelu,
    "relu_sq": drelu_sq,
    "gelu_tanh_approx": dgelu_tanh_approx,
    "gelu_erf": dgelu_erf,
    "quick_gelu": dquick_gelu,
    "tanh": dtanh,
}

gate_fn_map = {
    "swiglu": swiglu,
    "swiglu-tanh": swiglu_tanh,
    "swiglu_dsv4": swiglu_dsv4,
    "swiglu_dsv4-tanh": swiglu_dsv4_tanh,
    "swiglu_oai": swiglu_oai,
    "swiglu_oai-tanh": swiglu_oai_tanh,
    "situglu": situglu,
    "situglu-tanh": situglu_tanh,
    "reglu": reglu,
    "geglu": geglu,
    "glu": glu,
}

dgate_fn_map = {
    "swiglu": dswiglu,
    "swiglu-tanh": dswiglu_tanh,
    "swiglu_dsv4": dswiglu_dsv4,
    "swiglu_dsv4-tanh": dswiglu_dsv4_tanh,
    "swiglu_oai": dswiglu_oai,
    "swiglu_oai-tanh": dswiglu_oai_tanh,
    "situglu": dsituglu,
    "situglu-tanh": dsituglu_tanh,
    "reglu": dreglu,
    "geglu": dgeglu,
    "glu": dglu,
}
