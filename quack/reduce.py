# Copyright (c) 2025, Tri Dao.

import math
import operator
from typing import Callable, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Arch, Int32, Int64, Float32, Boolean, const_expr
from cutlass.experimental import primitives as prims

import quack.utils as utils
from quack.sync import mbarrier_arrive_and_expect_tx_cluster, mbarrier_wait_cluster

_BUILTIN_MAX = max
_BUILTIN_MIN = min


@cute.jit
def warp_reduce(
    val: cute.Numeric,
    op: Callable,
    threads_in_group: cutlass.Constexpr[int] = cute.arch.WARP_SIZE,
    dtype: cutlass.Constexpr = None,
    abs: cutlass.Constexpr[bool] = False,
    nan: cutlass.Constexpr[bool] = False,
) -> cute.Numeric:
    """Reduce across the aligned ``threads_in_group``-lane subgroup this thread
    belongs to (all lanes receive the result).

    For full-warp reductions (``threads_in_group == 32``), lowers to one
    hardware ``redux.sync`` where supported:
      * ``Int32`` add/min/max on SM80+;
      * ``Float32`` min/max (incl. ``abs`` / ``nan``) natively on the SM100
        family (``CREDUX`` — fp32 redux does not exist on SM80/90/110/120);
      * ``Float32`` ``abs=True`` max on SM80/90/110/120 via ``absf`` +
        ``Int32`` bitcast + ``REDUX.MAX.S32`` (with a reserved ``-1`` key for
        NaNs when ``nan=False`` so mixed NaNs are ignored and all-NaN returns
        NaN);
      * ``Float32`` signed min/max (``abs=False``) on SM80/90/110/120 via the
        self-inverse IEEE-754 monotonic int encoding
        ``b ^ ((b >> 31) & 0x7fffffff)`` + ``REDUX.{MAX,MIN}.S32``, remapping
        the out-of-order NaN sign to a reserved NaN key outside ``[-inf, +inf]``
        so both ``nan=False`` (ignore mixed NaNs, all-NaN -> NaN) and
        ``nan=True`` (propagate any NaN) match ``fmax``/``fmin``.

    Half-warp native reductions (``threads_in_group == 16`` for ``Int32``
    add/min/max on SM80+ and ``Float32`` min/max on SM100f) use two full-warp
    ``REDUX``/``CREDUX`` ops, masking the opposite half with the op's identity
    element (avoiding per-subgroup ``WARPSYNC.EXCLUSIVE``). Smaller sub-warp
    groups (and pre-SM100 bitcast fp32 at ``G == 16``, where encode/decode
    makes 2x ``REDUX`` slower than butterfly on H100) use a butterfly shuffle
    tree; per-subgroup masks serialize all ``32 / G`` subgroups via
    ``WARPSYNC.EXCLUSIVE`` (1.4x-137x slower than butterfly on H100 & B200,
    and subject to a ptxas dynamic-mask miscompilation hazard).

    ``abs``: reduce |val| (fp32 min/max only). Folded into ``CREDUX.MAXABS`` on
    SM100f, ``absf`` + ``REDUX.MAX.S32`` on SM80/90/110/120 for full-warp max,
    and an explicit ``absf`` on the butterfly fallback.
    ``nan``: propagate NaN (any NaN input poisons the result — the CUTLASS
    amax semantics). Honored uniformly across SM100f ``CREDUX``, SM80/90/110/120
    integer ``REDUX``, and the fp32 butterfly fallback (which normalizes
    ``max``/``min`` aliases to ``cute.arch.fmax``/``fmin``).
    """
    arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    val_dtype = dtype if const_expr(dtype is not None) else getattr(val, "dtype", None)
    is_max = const_expr(op is _BUILTIN_MAX or op is cutlass.max)
    is_min = const_expr(op is _BUILTIN_MIN or op is cutlass.min)
    is_fmax = const_expr(is_max or op is cute.arch.fmax)
    is_fmin = const_expr(is_min or op is cute.arch.fmin)
    full_warp = const_expr(threads_in_group == cute.arch.WARP_SIZE)
    half_warp = const_expr(threads_in_group == cute.arch.WARP_SIZE // 2)

    if const_expr(full_warp or half_warp):
        kind = None
        bitcast_mode = None  # "amax" or "signed" (full-warp only; slower at half-warp on H100)
        if const_expr(val_dtype == Int32):
            if const_expr(op is operator.add):
                kind = "add"
            elif const_expr(is_max):
                kind = "max"
            elif const_expr(is_min):
                kind = "min"
        elif const_expr(val_dtype == Float32 and arch.is_family_of(Arch.sm_100f)):
            if const_expr(is_fmax):
                kind = "fmax"
            elif const_expr(is_fmin):
                kind = "fmin"
        elif const_expr(full_warp and val_dtype == Float32):
            if const_expr(abs and is_fmax):
                # Non-negative IEEE-754 f32 (sign bit 0) is strictly
                # order-preserving as Int32: [0 (+0.0), 0x7F800000 (+inf)],
                # with NaNs in [0x7F800001, 0x7FFFFFFF].
                kind = "max"
                bitcast_mode = "amax"
            elif const_expr(not abs and (is_fmax or is_fmin)):
                # Self-inverse monotonic int encoding over [-inf, +inf]:
                #   +inf -> +0x7F800000, -inf -> -0x7F800001 (0x807FFFFF),
                #   +NaN > +inf, -NaN < -inf.
                kind = "max" if is_fmax else "min"
                bitcast_mode = "signed"

        if const_expr(kind is not None):
            mask = 0xFFFFFFFF
            redux_kind = {
                "add": prims.ReductionKind.ADD,
                "max": prims.ReductionKind.MAX,
                "min": prims.ReductionKind.MIN,
                "fmax": prims.ReductionKind.FMAX,
                "fmin": prims.ReductionKind.FMIN,
            }[kind]
            pos_inf_bits = Int32(0x7F800000)
            neg_inf_key = Int32(-0x7F800001)  # 0x807FFFFF = encoded(-inf)
            pos_nan_key = Int32(0x7FC00000)  # > +inf, decodes to +qNaN
            neg_nan_key = Int32(-0x7FC00001)  # 0x803FFFFF < -inf, decodes to -qNaN
            if const_expr(bitcast_mode == "amax"):
                # mov_b32 bitcasts are free; H100 SASS is FADD |x|,-RZ + REDUX.MAX.S32
                # (2 ops, plus ISETP.GT + SEL -1 when nan=False to ignore mixed NaNs).
                bits = prims.mov_b32(Float32(cute.math.absf(val)), target_type=Int32)
                if const_expr(not nan):
                    # Map NaNs to -1 (< +0.0) so mixed NaNs lose to any
                    # non-NaN value, while all-NaN returns -1 (0xFFFFFFFF, qNaN).
                    bits = cutlass.select_(bits > pos_inf_bits, Int32(-1), bits)
                res_bits = prims.redux_sync(bits, redux_kind, mask)
                return prims.mov_b32(Int32(res_bits), target_type=Float32)
            if const_expr(bitcast_mode == "signed"):
                # H100 SASS (mov_b32 bitcasts are free):
                #   encode:    SHF.R.S32.HI (b>>31) + LOP3.LUT (b ^ (s & 0x7fffffff))
                #   NaN remap: ISETP + SEL (moves out-of-order NaN sign outside [-inf, +inf])
                #   reduce:    REDUX.{MAX,MIN}.S32 UR, R
                #   decode:    SHF.R.S32.HI + LOP3.LUT (self-inverse)
                b = prims.mov_b32(Float32(val), target_type=Int32)
                key = b ^ ((b >> Int32(31)) & Int32(0x7FFFFFFF))
                #   (max, nan=False) or (min, nan=True): put all NaNs below -inf
                #   (min, nan=False) or (max, nan=True): put all NaNs above +inf
                if const_expr(is_fmax != nan):
                    key = cutlass.select_(key > pos_inf_bits, neg_nan_key, key)
                else:
                    key = cutlass.select_(key < neg_inf_key, pos_nan_key, key)
                res_key = prims.redux_sync(key, redux_kind, mask)
                res_bits = res_key ^ ((res_key >> Int32(31)) & Int32(0x7FFFFFFF))
                return prims.mov_b32(Int32(res_bits), target_type=Float32)
            # Only forward the qualifiers when set: the dsl_user_op wrapper
            # rejects explicit None keyword values.
            kwargs = {}
            if const_expr(abs):
                kwargs["abs"] = True
            if const_expr(nan):
                kwargs["nan"] = True
            # prims.redux_sync models Float32 fmin/fmax (incl. .abs/.NaN) as the
            # Pure nvvm.redux_sync dialect op; on cutlass-dsl 4.8.1,
            # cute.arch.warp_redux_sync routes f32 through effectful inline asm.
            # Clean up once QuACK requires >= 4.9.0, where warp_redux_sync emits
            # the same pure nvvm.redux.sync op for Float32.
            if const_expr(full_warp):
                return prims.redux_sync(val, redux_kind, mask, **kwargs)
            # Half-warp via two full-warp REDUX/CREDUX: masking the opposite half
            # with the op's identity avoids per-subgroup WARPSYNC.EXCLUSIVE.
            if const_expr(val_dtype == Int32):
                ident = {
                    "add": Int32(0),
                    "max": Int32(-0x80000000),
                    "min": Int32(0x7FFFFFFF),
                }[kind]
            elif const_expr(not nan):
                # For IEEE minNum/maxNum (nan=False), qNaN is the exact identity:
                # returns any non-NaN lane, and NaN when all 16 lanes are NaN.
                ident = prims.mov_b32(pos_nan_key, target_type=Float32)
            elif const_expr(is_fmax and abs):
                ident = Float32(0.0)
            elif const_expr(is_fmax):
                ident = Float32(-math.inf)
            else:
                ident = Float32(math.inf)
            first_half = cute.arch.lane_idx() < 16
            x = Int32(val) if const_expr(val_dtype == Int32) else Float32(val)
            v0 = prims.redux_sync(cutlass.select_(first_half, x, ident), redux_kind, mask, **kwargs)
            v1 = prims.redux_sync(cutlass.select_(first_half, ident, x), redux_kind, mask, **kwargs)
            return cutlass.select_(first_half, v0, v1)

    if const_expr(abs):
        val = cute.math.absf(val)
    if const_expr(val_dtype == Float32 and (is_fmax or is_fmin)):
        fop = cute.arch.fmax if const_expr(is_fmax) else cute.arch.fmin
        reduce_op = (lambda a, b: fop(a, b, nan=True)) if const_expr(nan) else fop
    else:
        reduce_op = op
    return cute.arch.warp_reduction(val, reduce_op, threads_in_group=threads_in_group)


@cute.jit
def block_reduce(
    val: cute.Numeric,
    op: Callable,
    reduction_buffer: cute.Tensor,
    init_val: cute.Numeric = 0.0,
    dtype: cutlass.Constexpr = None,
) -> cute.Numeric:
    """reduction_buffer has shape (num_warps / warp_per_row, warps_per_row)"""
    lane_idx, warp_idx = cute.arch.lane_idx(), cute.arch.warp_idx()
    warps_per_row = cute.size(reduction_buffer.shape[1])
    row_idx, col_idx = warp_idx // warps_per_row, warp_idx % warps_per_row
    if lane_idx == 0:
        reduction_buffer[row_idx, col_idx] = val
    cute.arch.barrier()
    block_reduce_val = init_val
    if lane_idx < warps_per_row:
        block_reduce_val = reduction_buffer[row_idx, lane_idx]
    return warp_reduce(block_reduce_val, op, dtype=dtype)


@cute.jit
def _cluster_exchange(
    vals: tuple,
    bufs: tuple,
    mbar_ptr: cute.Pointer,
    row_idx: Int32,
    col_idx: Int32,
    phase: Optional[Int32] = None,
) -> None:
    """Broadcast each warp's partial(s) to every CTA in the cluster via STAS and wait.

    Each buffer has shape (rows_per_block, (warps_per_row, cluster_n)). Each entry in
    ``vals`` is either a scalar or a tuple/list of scalars packed into the corresponding
    buffer's element width (e.g. ``(max_x, sum_exp_x)`` into an ``Int64`` slot). Arms
    mbar_ptr once with the combined byte count, writes every value to every peer CTA's
    buffer via st.async.shared::cluster.mbarrier::complete_tx::bytes, and waits with
    cluster-scope shared-memory acquire semantics to pair with the peers' cluster-scope
    complete-tx.
    """
    cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
    lane_idx, warp_idx = cute.arch.lane_idx(), cute.arch.warp_idx()
    rows_per_block, (warps_per_row, cluster_n) = bufs[0].shape
    if warp_idx == 0:
        with cute.arch.elect_one():
            num_warps = rows_per_block * warps_per_row
            tx_bytes = sum(num_warps * cluster_n * buf.element_type.width // 8 for buf in bufs)
            mbarrier_arrive_and_expect_tx_cluster(mbar_ptr, tx_bytes)
    if lane_idx < cluster_n:
        for buf, v in zip(bufs, vals):
            items = v if const_expr(isinstance(v, (tuple, list))) else (v,)
            v_bits = sum(
                32
                if const_expr(isinstance(item, (int, float)))
                else (item.width if hasattr(item, "width") else item.type.width)
                for item in items
            )
            assert v_bits == buf.element_type.width, (
                f"STAS payload width ({v_bits}b) != buffer element width ({buf.element_type.width}b)"
            )
            utils.store_shared_remote(
                v,
                utils.elem_pointer(buf, (row_idx, (col_idx, cta_rank_in_cluster))),
                mbar_ptr,
                peer_cta_rank_in_cluster=lane_idx,
            )
    mbarrier_wait_cluster(mbar_ptr, phase if phase is not None else 0)


@cute.jit
def cluster_reduce(
    val: cute.Numeric | tuple,
    op: Callable,
    reduction_buffer: cute.Tensor | tuple,
    mbar_ptr: cute.Pointer,
    init_val: cute.Numeric = 0.0,
    phase: Optional[Int32] = None,
    dtype: cutlass.Constexpr = None,
) -> cute.Numeric | tuple:
    """Each reduction buffer has shape (num_warps / warps_per_row, (warps_per_row, cluster_n)).

    A tuple of values (with a matching tuple of buffers) reduces through a SINGLE
    transaction barrier: it is armed once with the combined byte count, every STAS
    credits it, and one wait covers all buffers — one cluster round trip instead of
    one per value. Sync slots are therefore decoupled from buffer slots.
    """
    is_multi = const_expr(isinstance(val, tuple))
    vals = val if const_expr(is_multi) else (val,)
    bufs = reduction_buffer if const_expr(is_multi) else (reduction_buffer,)
    assert len(vals) == len(bufs), "one reduction buffer per value"
    lane_idx, warp_idx = cute.arch.lane_idx(), cute.arch.warp_idx()
    rows_per_block, (warps_per_row, cluster_n) = bufs[0].shape
    row_idx, col_idx = warp_idx // warps_per_row, warp_idx % warps_per_row
    _cluster_exchange(vals, bufs, mbar_ptr, row_idx, col_idx, phase=phase)
    results = []
    num_iter = cute.ceil_div(warps_per_row * cluster_n, cute.arch.WARP_SIZE)
    for buf in bufs:
        block_reduce_val = init_val
        for i in cutlass.range_constexpr(num_iter):
            idx = lane_idx + i * cute.arch.WARP_SIZE
            if idx < cute.size(buf, mode=[1]):
                block_reduce_val = op(block_reduce_val, buf[row_idx, idx])
        results.append(warp_reduce(block_reduce_val, op, dtype=dtype))
    return tuple(results) if const_expr(is_multi) else results[0]


@cute.jit
def block_or_cluster_reduce(
    val: cute.Numeric | tuple,
    op: Callable,
    reduction_buffer: cute.Tensor | tuple,
    mbar_ptr: Optional[cute.Pointer],
    phase: Optional[Int32] = None,
    init_val: cute.Numeric = 0.0,
    dtype: cutlass.Constexpr = None,
) -> cute.Numeric | tuple:
    """Perform either block or cluster reduction based on whether mbar_ptr is provided."""
    if const_expr(mbar_ptr is None):
        # No cross-CTA sync to share: reduce each value through its own buffer.
        if const_expr(isinstance(val, tuple)):
            return tuple(
                block_reduce(v, op, buf, init_val=init_val, dtype=dtype)
                for v, buf in zip(val, reduction_buffer)
            )
        return block_reduce(
            val,
            op,
            reduction_buffer,
            init_val=init_val,
            dtype=dtype,
        )
    else:
        return cluster_reduce(
            val,
            op,
            reduction_buffer,
            mbar_ptr,
            phase=phase,
            init_val=init_val,
            dtype=dtype,
        )


@cute.jit
def row_reduce(
    x: cute.TensorSSA | cute.Numeric | tuple,
    op: cute.ReductionOp,
    threads_per_row: cutlass.Constexpr[int],
    reduction_buffer: Optional[cute.Tensor | tuple] = None,
    mbar_ptr: Optional[cute.Pointer] = None,
    phase: Optional[Int32] = None,
    init_val: cute.Numeric = 0.0,
    hook_fn: Optional[Callable] = None,
) -> cute.Numeric | tuple:
    """Each reduction buffer must have shape (num_warps / warps_per_row, (warps_per_row, cluster_n)).

    A tuple x (with a matching tuple of reduction buffers) reduces every value with
    the same op through a single mbarrier / cluster round trip (see cluster_reduce)
    and returns a tuple.
    """
    is_multi = const_expr(isinstance(x, tuple))
    xs = x if const_expr(is_multi) else (x,)
    vals = []
    for xi in xs:
        if const_expr(isinstance(xi, cute.TensorSSA)):
            val = xi.reduce(op, init_val=init_val, reduction_profile=0)
        else:
            val = xi
        # Scalar inputs (e.g. an ArithValue from a prior TensorSSA.reduce) carry no
        # .dtype; None makes warp_reduce fall back to its generic reduction.
        val_dtype = xi.dtype if const_expr(isinstance(xi, cute.TensorSSA)) else None
        warp_op = {
            cute.ReductionOp.ADD: operator.add,
            cute.ReductionOp.MAX: cute.arch.fmax if const_expr(val_dtype == Float32) else max,
            cute.ReductionOp.MIN: cute.arch.fmin if const_expr(val_dtype == Float32) else min,
            cute.ReductionOp.MUL: operator.mul,
        }[op]
        val = warp_reduce(
            val,
            warp_op,
            threads_in_group=min(threads_per_row, cute.arch.WARP_SIZE),
            dtype=val_dtype,
        )
        vals.append(val)
        buf_stage_dtype = val_dtype
    if const_expr(hook_fn is not None):
        hook_fn()
    if const_expr(reduction_buffer is not None):
        bufs = reduction_buffer if const_expr(is_multi) else (reduction_buffer,)
        warps_per_row, cluster_n = bufs[0].shape[1]
        assert cluster_n == 1 or mbar_ptr is not None, (
            "mbar_ptr must be provided for cluster reduction"
        )
        if const_expr(warps_per_row > 1 or cluster_n > 1):
            # The combine reads the (single-dtype) buffers, so one op suffices; for
            # multi that dtype is the buffers', for single keep the value's dtype
            # (preserves the exact redux selection of the scalar path).
            if const_expr(is_multi):
                buf_stage_dtype = bufs[0].element_type
            reduced = block_or_cluster_reduce(
                tuple(vals) if const_expr(is_multi) else vals[0],
                warp_op,
                reduction_buffer,
                mbar_ptr,
                phase=phase,
                init_val=init_val,
                dtype=buf_stage_dtype,
            )
            vals = list(reduced) if const_expr(is_multi) else [reduced]
    return tuple(vals) if const_expr(is_multi) else vals[0]


@cute.jit
def _sum_packed_f32x2(v: cute.TensorSSA) -> Float32:
    """Pairwise packed FADD2 sum reduction (4-way ILP) for SM100/SM110."""
    n = const_expr(cute.size(v.shape))
    acc0 = (v[0], v[1])
    acc1 = (v[2], v[3])
    for i in cutlass.range_constexpr(4, n, 4):
        acc0 = cute.arch.add_packed_f32x2(acc0, (v[i], v[i + 1]))
        acc1 = cute.arch.add_packed_f32x2(acc1, (v[i + 2], v[i + 3]))
    acc0 = cute.arch.add_packed_f32x2(acc0, acc1)
    return acc0[0] + acc0[1]


@cute.jit
def online_softmax_reduce(
    x: cute.TensorSSA,
    threads_per_row: cutlass.Constexpr[int],
    reduction_buffer: Optional[cute.Tensor] = None,
    mbar_ptr: Optional[cute.Pointer] = None,
    hook_fn: Optional[Callable] = None,
    phase: Optional[Int32] = None,
    return_exp_x: bool = False,
) -> [Float32, Float32, Optional[cute.TensorSSA]]:
    """Online softmax reduction across warp, block, and optional cluster.

    reduction_buffer must have shape (num_warps / warps_per_row, (warps_per_row, cluster_n))
    and dtype Int64 (each slot packs a (max_x, sum_exp_x) Float32 pair).
    """
    assert x.dtype == Float32, "x must be of type Float32"
    max_x = warp_reduce(
        x.reduce(cute.ReductionOp.MAX, init_val=-Float32.inf, reduction_profile=0),
        cute.arch.fmax,
        threads_in_group=min(threads_per_row, cute.arch.WARP_SIZE),
        dtype=Float32,
    )
    log2_e = math.log2(math.e)
    # Guard all-masked / empty-CTA warps where max_x == -inf: subtracting -inf
    # from -inf would produce NaN and poison the block/cluster reduction.
    # Subtract before scaling: the FFMA form x * log2_e - max_x * log2_e rounds
    # max_x * log2_e, an error that grows with |max_x| (up to 2^9 for a -1e10 mask
    # fill), so exp2 of a masked warp overflows to inf and inf * 0 = NaN.
    max_x_safe = Float32(0.0) if max_x == -Float32.inf else max_x
    arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    use_f32x2 = const_expr(arch.major in (10, 11))
    n = const_expr(cute.size(x.shape))
    if const_expr(not return_exp_x and n >= 4 and n % 4 == 0):
        # Fuse (x - max) * log2_e -> exp2 -> 4-way ILP accumulation (packed FADD2/FMUL2
        # on SM100/SM110) so loss-only CE breaks the serial FADD chain and keeps regs low.
        exp_x = None
        if const_expr(use_f32x2):
            neg_max = -max_x_safe
            for i in cutlass.range_constexpr(0, n, 4):
                d0 = cute.arch.add_packed_f32x2((x[i], x[i + 1]), (neg_max, neg_max))
                d1 = cute.arch.add_packed_f32x2((x[i + 2], x[i + 3]), (neg_max, neg_max))
                s0 = cute.arch.mul_packed_f32x2(d0, (log2_e, log2_e))
                s1 = cute.arch.mul_packed_f32x2(d1, (log2_e, log2_e))
                e0 = (cute.math.exp2(s0[0], fastmath=True), cute.math.exp2(s0[1], fastmath=True))
                e1 = (cute.math.exp2(s1[0], fastmath=True), cute.math.exp2(s1[1], fastmath=True))
                if const_expr(i == 0):
                    acc0, acc1 = e0, e1
                else:
                    acc0 = cute.arch.add_packed_f32x2(acc0, e0)
                    acc1 = cute.arch.add_packed_f32x2(acc1, e1)
            acc0 = cute.arch.add_packed_f32x2(acc0, acc1)
            local_sum = acc0[0] + acc0[1]
        else:
            for i in cutlass.range_constexpr(0, n, 4):
                e0 = cute.math.exp2((x[i] - max_x_safe) * log2_e, fastmath=True)
                e1 = cute.math.exp2((x[i + 1] - max_x_safe) * log2_e, fastmath=True)
                e2 = cute.math.exp2((x[i + 2] - max_x_safe) * log2_e, fastmath=True)
                e3 = cute.math.exp2((x[i + 3] - max_x_safe) * log2_e, fastmath=True)
                if const_expr(i == 0):
                    a0, a1, a2, a3 = e0, e1, e2, e3
                else:
                    a0 = a0 + e0
                    a1 = a1 + e1
                    a2 = a2 + e2
                    a3 = a3 + e3
            local_sum = (a0 + a1) + (a2 + a3)
    else:
        exp_x = cute.math.exp2((x - max_x_safe) * log2_e, fastmath=True)
        if const_expr(use_f32x2 and n >= 4 and n % 4 == 0):
            local_sum = _sum_packed_f32x2(exp_x)
        else:
            local_sum = exp_x.reduce(cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0)
    sum_exp_x = cute.arch.warp_reduction(
        local_sum,
        operator.add,
        threads_in_group=min(threads_per_row, cute.arch.WARP_SIZE),
    )
    if const_expr(hook_fn is not None):
        hook_fn()
    if const_expr(reduction_buffer is not None):
        rows_per_block, (warps_per_row, cluster_n) = reduction_buffer.shape
        assert cluster_n == 1 or mbar_ptr is not None, (
            "mbar_ptr must be provided for cluster reduction"
        )
        if const_expr(warps_per_row > 1 or cluster_n > 1):
            assert reduction_buffer.element_type == Int64, (
                "reduction_buffer must be of type cute.Int64"
            )
            lane_idx, warp_idx = cute.arch.lane_idx(), cute.arch.warp_idx()
            row_idx, col_idx = warp_idx // warps_per_row, warp_idx % warps_per_row
            if const_expr(mbar_ptr is None):
                if lane_idx == 0:
                    reduction_buffer[row_idx, col_idx] = utils.f32x2_to_i64(max_x, sum_exp_x)
                cute.arch.barrier()
                max_x_single_warp = -Float32.inf
                sum_exp_x = 0.0
                if lane_idx < warps_per_row:
                    max_x_single_warp, sum_exp_x = utils.i64_to_f32x2(
                        reduction_buffer[row_idx, lane_idx]
                    )
                max_x_final = warp_reduce(max_x_single_warp, cute.arch.fmax, dtype=Float32)
                max_x_final_safe = Float32(0.0) if max_x_final == -Float32.inf else max_x_final
                sum_exp_x *= cute.math.exp(max_x_single_warp - max_x_final_safe, fastmath=True)
                sum_exp_x = cute.arch.warp_reduction(sum_exp_x, operator.add)
                if const_expr(return_exp_x):
                    exp_x *= cute.math.exp(max_x - max_x_final_safe, fastmath=True)
                max_x = max_x_final
            else:
                _cluster_exchange(
                    ((max_x, sum_exp_x),),
                    (reduction_buffer,),
                    mbar_ptr,
                    row_idx,
                    col_idx,
                    phase=phase,
                )
                num_iter = cute.ceil_div(warps_per_row * cluster_n, cute.arch.WARP_SIZE)
                max_x_single_warp = cute.make_rmem_tensor(num_iter, Float32)
                max_x_single_warp.fill(-Float32.inf)
                sum_exp_x_single_warp = cute.make_rmem_tensor(num_iter, Float32)
                sum_exp_x_single_warp.fill(0.0)
                for i in cutlass.range_constexpr(num_iter):
                    idx = lane_idx + i * cute.arch.WARP_SIZE
                    if idx < cute.size(reduction_buffer, mode=[1]):
                        max_x_single_warp[i], sum_exp_x_single_warp[i] = utils.i64_to_f32x2(
                            reduction_buffer[row_idx, idx]
                        )
                max_x_final = max_x_single_warp.load().reduce(
                    cute.ReductionOp.MAX, init_val=-Float32.inf, reduction_profile=0
                )
                max_x_final = warp_reduce(max_x_final, cute.arch.fmax, dtype=Float32)
                max_x_final_safe = Float32(0.0) if max_x_final == -Float32.inf else max_x_final
                sum_exp_x = 0.0
                for i in cutlass.range_constexpr(num_iter):
                    sum_exp_x += sum_exp_x_single_warp[i] * cute.math.exp(
                        max_x_single_warp[i] - max_x_final_safe, fastmath=True
                    )
                sum_exp_x = cute.arch.warp_reduction(sum_exp_x, operator.add)
                if const_expr(return_exp_x):
                    exp_x *= cute.math.exp(max_x - max_x_final_safe, fastmath=True)
                max_x = max_x_final
    return max_x, sum_exp_x, (exp_x if const_expr(return_exp_x) else None)


@cute.jit
def swap_shuffle_reduce(
    frags,
    merge,
    num_lanes: int,
    lane_stride: int = 1,
    slice_elems: int = 1,
):
    """Distributed intra-warp reduction (CUTLASS EVT's "swap shuffle").

    Reduces every element of ``frags`` across the group of ``num_lanes``
    lanes spaced ``lane_stride`` apart, leaving the results DISTRIBUTED
    instead of replicated: viewing each fragment as ``num_slices =
    size // slice_elems`` contiguous slices, the lane with group index
    ``g = (lane_idx // lane_stride) % num_lanes`` ends OWNING slice
    ``g % num_slices`` — its fully-reduced values sit in flat slots
    ``[0, slice_elems)`` of the (mutated) fragments. Lanes with
    ``g >= num_slices`` hold duplicates of slice ``g % num_slices``;
    gate writers on ``g < num_slices``.

    Vs the plain butterfly (every lane redundantly ends with every value):
    ~``size`` shuffles+merges total instead of ``size * log2(num_lanes)``,
    and the distributed ownership spreads subsequent smem/gmem stores
    across all lanes instead of serializing them on group leaders.

    The normal way to do reduction among threads is to use shuffle to let
    the first half of threads have the whole data from the second half.
    After each step, half the threads have no further work — efficiency
    decays 1/2, 1/4, ..., 1/32. Swap+shuffle instead lets each half of
    threads take responsibility for half of the DATA: swap so both halves
    hold the half they will own, one xor-shuffle, one merge, then recurse
    on independent sub-problems until each lane owns one slice.

    :param frags: tuple of same-layout rmem fragments ("planes"), merged in
        lockstep — e.g. OnlineLSE's coupled (max, sum). Mutated in place.
    :param merge: fn(vals: tuple, others: tuple) -> tuple of the same arity;
        associative + commutative, applied elementwise across planes.
    :param slice_elems: elements that travel together as one slice (a lane's
        owned unit); num_slices must be a power of 2 and <= num_lanes.
    :return: (num_slices, slice_elems) as trace-time ints.
    """
    num_planes = const_expr(len(frags))
    size = const_expr(cute.size(frags[0]))
    assert (
        lane_stride >= 1 and lane_stride <= 32 and lane_stride == 1 << int(math.log2(lane_stride))
    )
    assert (
        num_lanes >= 1
        and num_lanes * lane_stride <= 32
        and num_lanes == 1 << int(math.log2(num_lanes))
    )
    assert size % slice_elems == 0
    num_slices = size // slice_elems
    assert num_slices == 1 << int(math.log2(num_slices)), "num_slices must be a power of 2"
    assert num_slices <= num_lanes
    group_idx = cute.arch.lane_idx() // lane_stride
    # More lanes than slices: fold the far lanes with a plain butterfly
    # first (their partners are beyond the swap recursion's span).
    for i in cutlass.range_constexpr(int(math.log2(num_slices)), int(math.log2(num_lanes))):
        for v in cutlass.range_constexpr(size):
            others = tuple(
                cute.arch.shuffle_sync_bfly(f[v], offset=(1 << i) * lane_stride) for f in frags
            )
            merged = merge(tuple(f[v] for f in frags), others)
            for k in cutlass.range_constexpr(num_planes):
                frags[k][v] = merged[k]
    for logm in cutlass.range_constexpr(int(math.log2(num_slices)) - 1, -1, -1):
        m = 1 << logm
        for r in cutlass.range_constexpr(m):
            # First half of threads swap fragments from the first half of
            # data to the second (flat slice r = slots [r*slice_elems, ...)).
            should_swap = not Boolean(group_idx & m)
            for j in cutlass.range_constexpr(slice_elems):
                a, b = r * slice_elems + j, (r + m) * slice_elems + j
                # Step 1: swap
                for k in cutlass.range_constexpr(num_planes):
                    lower, upper = frags[k][a], frags[k][b]
                    frags[k][a] = upper if should_swap else lower
                    frags[k][b] = lower if should_swap else upper
                # Step 2: shuffle — each half of threads gets a half of
                # data from the other half of threads
                others = tuple(
                    cute.arch.shuffle_sync_bfly(f[a], offset=m * lane_stride) for f in frags
                )
                # Step 3: reduction
                merged = merge(tuple(f[b] for f in frags), others)
                for k in cutlass.range_constexpr(num_planes):
                    frags[k][a] = merged[k]
    return num_slices, slice_elems


@cute.jit
def sum_swap_shuffle(
    X: cute.Tensor, elem_per_lane: int = 1, subwarp_size: int = 1, warp_size: int = 32
) -> cute.Tensor:
    """Sum-reduce X across the warp with swap shuffle (see
    ``swap_shuffle_reduce`` for the algorithm and ownership contract).
    Kept interface: X viewed as (elem_per_lane, M); lane group index g
    (groups of ``subwarp_size`` lanes) ends owning the (elem_per_lane,)
    slice ``g % M``, returned as a view."""
    assert warp_size <= 32 and warp_size % subwarp_size == 0
    X_div = cute.logical_divide(X, cute.make_layout(elem_per_lane))  # (elem_per_lane, M)
    assert cute.size(X_div, mode=[1]) <= 32 // subwarp_size
    swap_shuffle_reduce(
        (X,),
        lambda vals, others: (vals[0] + others[0],),
        num_lanes=warp_size // subwarp_size,
        lane_stride=subwarp_size,
        slice_elems=elem_per_lane,
    )
    return X_div[None, 0]
