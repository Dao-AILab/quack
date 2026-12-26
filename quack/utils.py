# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.

import math
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute

from cutlass import Boolean, Float32, Int32, const_expr
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.base_dsl.typing import Vector
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def elem_pointer(x: cute.Tensor, coord: cute.Coord, *, loc=None, ip=None) -> cute.Pointer:
    return x.iterator + cute.crd2idx(coord, x.layout, loc=loc, ip=ip)


@cute.jit
def load_scalar_or_pointer(x, dtype=Float32):
    if const_expr(isinstance(x, cute.Pointer)):
        return dtype(cute.make_tensor(x, cute.make_layout(1))[0])
    else:
        return x


@dsl_user_op
def store_shared_remote(
    val,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: cute.typing.Int,
    *,
    loc=None,
    ip=None,
) -> None:
    """Async store 4, 8, or 16 bytes to a peer CTA's shared memory via st.async.shared::cluster.

    Accepts a single numeric scalar (e.g. Float32, Int32, Int64, Float64) or a tuple/list of
    values whose total width is 32, 64, or 128 bits, bitcasting internally to 1, 2, or 4 Int32s.
    """
    vals = val if isinstance(val, (tuple, list)) else (val,)
    vals = tuple(
        Float32(v) if isinstance(v, float) else Int32(v) if isinstance(v, int) else v for v in vals
    )
    if const_expr(len({type(v) for v in vals}) == 1):
        elem_ty = type(vals[0])
        if const_expr(elem_ty is Int32):
            i32s = vals
        else:
            i32s = tuple(
                Vector.from_elements(vals, elem_ty, loc=loc, ip=ip)
                .bitcast(Int32, loc=loc, ip=ip)
                .to_elements(loc=loc, ip=ip)
            )
    else:
        i32s = []
        for v in vals:
            elem_ty = type(v)
            if const_expr(elem_ty is Int32):
                i32s.append(v)
            elif const_expr(elem_ty.width == 32):
                i32s.append(v.bitcast(Int32, loc=loc, ip=ip))
            else:
                i32s.extend(
                    Vector.from_elements((v,), elem_ty, loc=loc, ip=ip)
                    .bitcast(Int32, loc=loc, ip=ip)
                    .to_elements(loc=loc, ip=ip)
                )
        i32s = tuple(i32s)
    assert len(i32s) in (1, 2, 4), (
        f"store_shared_remote expects 4, 8, or 16 bytes total, got {4 * len(i32s)}"
    )
    packed = i32s[0] if const_expr(len(i32s) == 1) else i32s
    cute.arch.store_async_dsmem(
        smem_ptr, packed, mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    )


@cute.jit
def fill_oob(tXsX: cute.Tensor, tXpX: Optional[cute.Tensor], fill_value: cute.Numeric) -> None:
    """Fill out-of-bounds values in shared memory tensor.

    Args:
        tXsX: Shared memory tensor to fill
        tXpX: Predicate tensor indicating valid elements
        fill_value: Value to fill OOB locations with
    """
    tXrX_fill = cute.make_rmem_tensor_like(tXsX[(None, 0), None, 0])
    tXrX_fill.fill(fill_value)
    for rest_v in cutlass.range_constexpr(tXsX.shape[0][1]):
        for rest_k in cutlass.range_constexpr(tXsX.shape[2]):
            if const_expr(tXpX is not None):
                if not tXpX[rest_v, 0, rest_k]:
                    cute.autovec_copy(tXrX_fill, tXsX[(None, rest_v), None, rest_k])
            else:
                cute.autovec_copy(tXrX_fill, tXsX[(None, rest_v), None, rest_k])


# ---------------------------------------------------------------------------
# General-purpose DSL store / vector helpers
# ---------------------------------------------------------------------------


@dsl_user_op
def make_vector(elem_type, *values, loc=None, ip=None):
    """Build an MLIR vector <N x elem_type> from N scalar DSL values.

    Example: make_vector(cutlass.Uint32, v0, v1) -> <2 x i32> MLIR vector
    """
    scalars = tuple(elem_type(v) for v in values)
    return Vector.from_elements(scalars, elem_type, loc=loc, ip=ip).ir_value()


@dsl_user_op
def f32x2_to_i64(a: Float32, b: Float32, *, loc=None, ip=None) -> cutlass.Int64:
    vec = Vector.from_elements((Float32(a), Float32(b)), Float32, loc=loc, ip=ip)
    return vec.bitcast(cutlass.Int64, loc=loc, ip=ip).to_elements(loc=loc, ip=ip)[0]


@dsl_user_op
def i64_to_f32x2(c: cutlass.Int64, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    vec = Vector.from_elements((cutlass.Int64(c),), cutlass.Int64, loc=loc, ip=ip)
    res0, res1 = vec.bitcast(Float32, loc=loc, ip=ip).to_elements(loc=loc, ip=ip)
    return res0, res1


@dsl_user_op
def add_if(pred: Boolean, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    """a + b if pred else a, as one predicated instruction: ``@P0 IADD a, a, b``.

    Inline PTX because LLVM turns ``if pred: a += b`` and the like into SEL + IADD.
    """
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip), pred.ir_value()],
            "@$3 add.s32 $0, $0, $2;",
            "=r,0,r,b",  # the output shares a's register
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shuffle_up(val: Int32, offset: int, *, loc=None, ip=None) -> Tuple[Int32, Boolean]:
    """(val from ``offset`` lanes below, whether there is such a lane). The lowest ``offset`` lanes
    get their own val back. SHFL sets the predicate for free; cute.arch.shuffle_sync_up drops it."""
    res = nvvm.shfl_sync(
        Int32(-1).ir_value(loc=loc, ip=ip),
        val.ir_value(loc=loc, ip=ip),
        Int32(offset).ir_value(loc=loc, ip=ip),
        Int32(0).ir_value(loc=loc, ip=ip),  # mask_and_clamp must be 0: don't wrap or segment
        nvvm.ShflKind.up,
        return_value_and_is_valid=True,
        results=[ir.Type.parse("!llvm.struct<(i32, i1)>")],
        loc=loc,
        ip=ip,
    )
    shuffled = Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip))
    in_range = Boolean(llvm.extractvalue(T.bool(), res, [1], loc=loc, ip=ip))
    return shuffled, in_range


@cute.jit
def warp_prefix_sum(val: Int32) -> Int32:
    """Inclusive prefix sum over the lanes of a full warp, by recursive doubling.

    Before step i, a lane holds the sum of the 2^i lanes ending at itself (fewer near lane 0). The
    lane 2^i below holds the sum of the 2^i lanes before those, so adding it doubles the window.
    Without a lane 2^i below, the sum is complete, and the shuffle returned it unchanged.
    """
    for i in cutlass.range_constexpr(int(math.log2(cute.arch.WARP_SIZE))):
        shuffled, in_range = shuffle_up(val, 1 << i)
        val = add_if(in_range, shuffled, val)
    return val


@dsl_user_op
def domain_offset_aligned(
    coord: cute.Coord, tensor: cute.Tensor, *, loc=None, ip=None
) -> cute.Tensor:
    assert isinstance(tensor.iterator, cute.Pointer)
    # We assume that applying the offset does not change the pointer alignment
    new_ptr = cute.make_ptr(
        tensor.element_type,
        elem_pointer(tensor, coord).toint(),
        tensor.memspace,
        assumed_align=tensor.iterator.alignment,
    )
    return cute.make_tensor(new_ptr, tensor.layout)
