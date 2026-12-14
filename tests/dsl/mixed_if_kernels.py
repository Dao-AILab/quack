# Copyright (c) 2026, QuACK team.
"""CuTe kernels loaded under different module names by test_mixed_constexpr_if."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr


@cute.kernel
def kernel_and(out: cute.Tensor, d: Int32, flag: cutlass.Constexpr[bool]):
    val = Int32(2)
    if const_expr(flag) and d == 1:
        val = Int32(1)
    else:
        val = Int32(3)
    out[0] = val


@cute.kernel
def kernel_or(out: cute.Tensor, d: Int32, flag: cutlass.Constexpr[bool]):
    val = Int32(2)
    if const_expr(flag) or d == 1:
        val = Int32(1)
    else:
        val = Int32(3)
    out[0] = val


@cute.kernel
def kernel_elif(out: cute.Tensor, d: Int32, flag: cutlass.Constexpr[bool]):
    val = Int32(0)
    if d == 0:
        val = Int32(1)
    elif const_expr(flag) and d == 1:
        val = Int32(2)
    else:
        val = Int32(3)
    out[0] = val


@cute.kernel
def kv_loader(
    out: cute.Tensor, kv_left: Int32, kv_right: Int32, MAY_BE_EMPTY: cutlass.Constexpr[bool]
):
    # Shape of cuDNN frontend's SM100 FP8 attention loader from #217.  Stock DSL
    # keeps kv_row_base branch-local; the rewrite made the loop carry it, None on
    # one path -> TYPE_UNSTABLE_JOIN.
    if const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
        pass
    else:
        kv_row_base = kv_left * 4
        out[0] = kv_row_base
    if const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
        pass
    else:
        for kv_loop in cutlass.range(kv_left, kv_right, 1):
            kv_row_base = kv_loop * 4
            out[1] = kv_row_base


@cute.jit
def launch_kv_loader(
    out: cute.Tensor, kv_left: Int32, kv_right: Int32, MAY_BE_EMPTY: cutlass.Constexpr[bool]
):
    kv_loader(out, kv_left, kv_right, MAY_BE_EMPTY).launch(grid=(1, 1, 1), block=(1, 1, 1))
