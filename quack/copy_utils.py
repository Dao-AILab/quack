# Copyright (c) 2025-2026, QuACK team.

import math
from typing import Any, Optional, Type, Tuple, Callable, Sequence

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils

from cutlass import Arch, Int32, Uint32, Boolean, const_expr
from cutlass.cute.nvgpu import LoadCacheMode, StoreCacheMode, cpasync, tcgen05, warp
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.tensor_utils import LayoutEnum
import cutlass.pipeline
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import cute_nvgpu as _cute_nvgpu_ir
from cutlass.experimental import primitives as prims

from quack.utils import make_vector


_TCGEN05_TMEM_OPS = (
    tcgen05.Ld16x128bOp,
    tcgen05.Ld16x256bOp,
    tcgen05.Ld16x32bx2Op,
    tcgen05.Ld16x64bOp,
    tcgen05.Ld32x32bOp,
    tcgen05.LdRed16x32bx2Op,
    tcgen05.LdRed32x32bOp,
    tcgen05.St16x128bOp,
    tcgen05.St16x256bOp,
    tcgen05.St16x32bx2Op,
    tcgen05.St16x64bOp,
    tcgen05.St32x32bOp,
)
_TCGEN05_TMEM_STORE_OPS = (
    tcgen05.St16x128bOp,
    tcgen05.St16x256bOp,
    tcgen05.St16x32bx2Op,
    tcgen05.St16x64bOp,
    tcgen05.St32x32bOp,
)


def tmem_store_atom_from_load_atom(
    copy_atom_t2r: Any,
    src_dtype: Type[cutlass.Numeric],
    dst_dtype: Type[cutlass.Numeric],
) -> cute.CopyAtom:
    """Return the matching tcgen05 R2T store atom for a selected T2R load atom.

    `src_dtype` is the register fragment dtype loaded by T2R; `dst_dtype` is
    the TMEM element dtype to store. Ratio 1 uses CUTLASS's operation-family
    mapping directly. Ratio 2 is intentionally narrow: we allow the current
    Ld32x32b path by halving repeat, and the widest 16dp path by halving the
    vector width. Narrower 16dp cross-family mappings are not mirrored by
    CUTLASS's same-family helper, so they assert until validated.

    C++ CuTe's operation-family mapping is `cute::TMEM::tmem_load_to_store`:
    https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/copy_traits_sm100.hpp#L3274
    """
    load_op = copy_atom_t2r.op if const_expr(hasattr(copy_atom_t2r, "op")) else copy_atom_t2r
    if const_expr(hasattr(load_op, "op")):
        load_op = load_op.op
    assert src_dtype.width >= dst_dtype.width, "TMEM R2T helper only supports narrowing stores"
    assert src_dtype.width % dst_dtype.width == 0, "TMEM source/destination widths must divide"
    ratio = src_dtype.width // dst_dtype.width
    assert ratio in (1, 2), "TMEM R2T helper only supports src/dst width ratio 1 or 2"
    repeat = load_op.repeat
    unpack = tcgen05.Unpack.NONE
    if const_expr(getattr(load_op, "pack", None) == tcgen05.Pack.PACK_16b_IN_32b):
        unpack = tcgen05.Unpack.UNPACK_32b_IN_16b
    if const_expr(isinstance(load_op, tcgen05.Ld16x64bOp)):
        assert ratio == 1, "No validated ratio-2 store mapping for Ld16x64bOp"
        store_op = tcgen05.St16x64bOp(repeat, unpack)
    elif const_expr(isinstance(load_op, tcgen05.Ld16x128bOp)):
        assert ratio == 1, "No validated ratio-2 store mapping for Ld16x128bOp"
        store_op = tcgen05.St16x128bOp(repeat, unpack)
    elif const_expr(isinstance(load_op, tcgen05.Ld16x256bOp)):
        store_op = (
            tcgen05.St16x256bOp(repeat, unpack)
            if const_expr(ratio == 1)
            else tcgen05.St16x128bOp(repeat, unpack)
        )
    elif const_expr(isinstance(load_op, tcgen05.Ld16x32bx2Op)):
        assert ratio == 1, "No validated ratio-2 store mapping for Ld16x32bx2Op"
        store_op = tcgen05.St16x32bx2Op(repeat, unpack)
    elif const_expr(isinstance(load_op, tcgen05.Ld32x32bOp)):
        if const_expr(ratio == 2):
            assert repeat.value % 2 == 0, "Ld32x32b ratio-2 store needs even repeat"
            repeat = tcgen05.Repetition(repeat.value // 2)
        store_op = tcgen05.St32x32bOp(repeat, unpack)
    else:
        raise TypeError(f"Unsupported TMEM load op for store conversion: {type(load_op)}")
    return cute.make_copy_atom(store_op, dst_dtype)


def _tmem_copy_reg_tv_layout(tiled_copy: cute.TiledCopy):
    """Return the register-side TV layout for a tcgen05 tmem copy."""
    op = tiled_copy.op
    if const_expr(hasattr(op, "op")):
        op = op.op
    if const_expr(isinstance(op, _TCGEN05_TMEM_OPS)):
        # TMEM stores read from registers; all other TMEM copy ops here write
        # registers, including LdRed* reductions that upstream is_tmem_load
        # intentionally does not classify as plain loads.
        return (
            tiled_copy.layout_src_tv_tiled
            if const_expr(isinstance(op, _TCGEN05_TMEM_STORE_OPS))
            else tiled_copy.layout_dst_tv_tiled
        )
    raise TypeError(f"Cannot infer tmem copy direction from tiled_copy.op={op}")


@dsl_user_op
def cvt_copy(
    tiled_copy: cute.TiledCopy,
    src: cute.Tensor,
    dst: cute.Tensor,
    *,
    pred: Optional[cute.Tensor] = None,
    retile: bool = False,
    loc=None,
    ip=None,
    **kwargs,
) -> None:
    assert isinstance(src.iterator, cute.Pointer) and src.memspace == cutlass.AddressSpace.rmem
    if const_expr(src.element_type != dst.element_type):
        src = src.to(dst.element_type, loc=loc, ip=ip)
    if const_expr(retile):
        src = tiled_copy.retile(src)
    cute.copy(tiled_copy, src, dst, pred=pred, loc=loc, ip=ip, **kwargs)


def _pair_leaf_slices(layout):
    """Slice coords for the two slots of the contiguous (shape 2, stride 1) leaf.

    Also asserts the pair is the fastest nontrivial mode (all earlier modes
    size 1), so the flat colex value order is (slot, rest...).

    Why not flat_divide by 2 like the acc_pair idiom in epilogue/visit.py:
    that works there because compact rmem fragments have the stride-1 pair as
    mode 0 by construction. Here the split also applies to the smem-side
    partition, whose flattened layout carries degenerate leading modes from
    the copy-atom nesting (e.g. (1,2,2,2,1,2):(0,1,256,8,0,16)) — dividing
    mode 0 would fail on the 1:0, and coalescing first can restructure the
    compact src differently from the strided dst, breaking the mode-for-mode
    slot correspondence the caller's select relies on. This helper is the
    same divide with its preconditions made explicit and checked."""
    pair_mode = None
    for i in range(cute.rank(layout)):
        if const_expr(layout[i].shape == 2 and layout[i].stride == 1):
            pair_mode = i
            break
    assert pair_mode is not None, "no contiguous pair leaf; use a plain copy instead"
    assert all(layout[i].shape == 1 for i in range(pair_mode)), (
        "pair leaf must be the fastest nontrivial mode"
    )
    coord0 = tuple(0 if i == pair_mode else None for i in range(cute.rank(layout)))
    coord1 = tuple(1 if i == pair_mode else None for i in range(cute.rank(layout)))
    return coord0, coord1


@dsl_user_op
def cvt_copy_pair_xor_sts32(
    src: cute.Tensor,
    dst: cute.Tensor,
    tidx: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Store 32-bit acc fragments as two conflict-free full-warp STS.32.

    The acc layout gives lane L the contiguous column pair (2q, 2q+1),
    q = L%4, of row L>>2. Under every TMA-legal swizzle the pair's bank is
    4*((q>>1)^r) + 2*(q&1) + slot: the vectorized STS.64 spends the slot bit
    on vector width, leaving 16 reachable banks per half-warp (uniformly
    2-way conflicted, 4 wavefronts/instr measured). Two STS.32 that store
    the pair in per-lane order slot = h, 1-h with h = (L>>1)&1 make the bank
    a bijection on all 32 lanes: 2x1 conflict-free wavefronts instead. Each
    thread still writes only its own two values to the same cells, so the
    smem image (and TMA) is unchanged; the reorder costs one select per
    stored word on the otherwise-idle ALU pipe.

    Costs a handful of extra registers (w fragments + second address base);
    only use in epilogues with register headroom — gemm_add's fp32-C
    epilogue sits exactly at the setmaxnreg cap and spills.
    """
    from cutlass.cute.tensor import TensorSSA

    assert isinstance(src.iterator, cute.Pointer) and src.memspace == cutlass.AddressSpace.rmem
    if const_expr(src.element_type != dst.element_type):
        src = src.to(dst.element_type, loc=loc, ip=ip)
    assert const_expr(dst.element_type.width == 32)
    src_flat = cute.make_tensor(src.iterator, cute.flatten(src.layout))
    dst_flat = cute.make_tensor(dst.iterator, cute.flatten(dst.layout))
    assert const_expr(src_flat.layout.shape == dst_flat.layout.shape)
    coord0, coord1 = _pair_leaf_slices(dst_flat.layout)
    v0, v1 = src_flat[coord0].load(), src_flat[coord1].load()
    h = (tidx >> 1) & 1
    hb = h != 0
    w0 = cute.make_rmem_tensor(v0.shape, dst.element_type)
    w1 = cute.make_rmem_tensor(v1.shape, dst.element_type)
    w0.store(TensorSSA(cutlass.select_(hb, v1, v0), v0.shape, dst.element_type))  # slot h
    w1.store(TensorSSA(cutlass.select_(hb, v0, v1), v1.shape, dst.element_type))  # slot 1 - h
    dst0 = dst_flat[coord0]
    # dst leaves are stride >= 2 after slicing off the pair, so these can
    # never re-vectorize into a 64-bit store
    cute.autovec_copy(w0, cute.make_tensor(dst0.iterator + h, dst0.layout))
    cute.autovec_copy(w1, cute.make_tensor(dst0.iterator + (1 - h), dst0.layout))


@dsl_user_op
def sr_cvt_copy(
    tiled_copy: cute.TiledCopy,
    src: cute.Tensor,
    dst: cute.Tensor,
    seed: Int32,
    offset: Int32,
    *,
    retile: bool = False,
    loc=None,
    ip=None,
) -> None:
    """Like cvt_copy, with stochastic rounding for FP32 -> BF16/FP16.

    ``offset`` selects a stream within ``seed`` and must be in [0, 2**28).
    """
    assert isinstance(src.iterator, cute.Pointer) and src.memspace == cutlass.AddressSpace.rmem
    from quack.rounding import convert_f32_to_bf16_sr, convert_f32_to_f16_sr
    from cutlass.cute.tensor import TensorSSA

    assert const_expr(dst.element_type in (cutlass.BFloat16, cutlass.Float16)), (
        "stochastic rounding supports BF16/FP16 output only"
    )
    convert_sr = (
        convert_f32_to_bf16_sr
        if const_expr(dst.element_type == cutlass.BFloat16)
        else convert_f32_to_f16_sr
    )
    src_cvt = cute.make_rmem_tensor_like(src, dst.element_type)
    src_vec = src.load()
    raw_vec = convert_sr(src_vec, seed, offset, loc=loc, ip=ip)
    src_cvt.store(TensorSSA(raw_vec, src_vec.shape, dst.element_type))
    src = src_cvt
    if const_expr(retile):
        src = tiled_copy.retile(src)
    cute.copy(tiled_copy, src, dst, loc=loc, ip=ip)


@dsl_user_op
def load_s2r(src: cute.Tensor, *, loc=None, ip=None) -> cute.Tensor:
    dst = cute.make_rmem_tensor_like(src, src.element_type, loc=loc, ip=ip)
    cute.autovec_copy(src, dst, loc=loc, ip=ip)
    return dst


@dsl_user_op
def contiguous(src: cute.Tensor, *, loc=None, ip=None) -> cute.Tensor:
    dst = cute.make_rmem_tensor(src.shape, src.element_type, loc=loc, ip=ip)
    cute.autovec_copy(src, dst, loc=loc, ip=ip)
    return dst


@dsl_user_op
def load_s2r_retile(
    tiled_copy: cute.TiledCopy,
    src: cute.Tensor,
    dst_shape: cute.Tensor | cute.Shape,
    *,
    loc=None,
    ip=None,
) -> cute.Tensor:
    # Will also accept dst_shape being a tensor, in which case we write into that tensor
    if const_expr(not isinstance(dst_shape, cute.Tensor)):
        dst = cute.make_rmem_tensor(dst_shape, src.element_type, loc=loc, ip=ip)
    else:
        dst = dst_shape
    cute.copy(tiled_copy, src, tiled_copy.retile(dst), loc=loc, ip=ip)
    return dst


@dsl_user_op
def load_t2r(
    tiled_copy: cute.TiledCopy,
    src: cute.Tensor,
    *,
    fence: bool = False,
    loc=None,
    ip=None,
) -> cute.Tensor:
    """Load one tmem tile partition into rmem, deriving the rmem shape from `src`.

    `src` should already be indexed to the tile being copied, with any
    stage/subtile modes removed.
    """
    dst = tmem_reg_frag(tiled_copy, src, loc=loc, ip=ip)
    cute.copy(tiled_copy, src, dst, loc=loc, ip=ip)
    if const_expr(fence):
        cute.arch.fence_view_async_tmem_load()
    return dst


@dsl_user_op
def get_copy_atom(
    dtype: Type[cutlass.Numeric],
    num_copy_elems: int,
    is_async: bool = False,
    *,
    max_copy_bits: int = 128,
    cache_mode: LoadCacheMode | StoreCacheMode | None = None,
    loc=None,
    ip=None,
) -> cute.CopyAtom:
    """Use the widest atom that divides the per-thread vector.

    Opt into 256 bits only for 32-byte-aligned global loads/stores on SM100+
    (including SM120). Earlier targets and cp.async top out at 128 bits.
    LoadCacheMode selects global -> register, StoreCacheMode register -> global.
    Leave cache_mode unset for universal copies and cp.async.
    """
    if max_copy_bits < dtype.width or max_copy_bits & (max_copy_bits - 1):
        raise ValueError("max_copy_bits must be a power of two at least as wide as dtype")
    if max_copy_bits > 128:
        arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
        max_copy_bits = 128 if is_async or arch.major < 10 else 256
    num_copy_bits = math.gcd(max_copy_bits, num_copy_elems * dtype.width)
    if is_async and num_copy_bits < 32:
        raise ValueError("cp.async requires a 32-, 64-, or 128-bit copy")
    if cache_mode is None:
        op = cpasync.CopyG2SOp() if is_async else cute.nvgpu.CopyUniversalOp()
        attrs = {}
    elif is_async:
        raise ValueError("cache_mode is only supported for synchronous global loads and stores")
    elif isinstance(cache_mode, LoadCacheMode):
        op, attrs = cute.nvgpu.CopyG2ROp(), {"load_cache_mode": cache_mode}
    elif isinstance(cache_mode, StoreCacheMode):
        op, attrs = cute.nvgpu.CopyR2GOp(), {"store_cache_mode": cache_mode}
    else:
        raise TypeError("cache_mode must be a LoadCacheMode or StoreCacheMode")
    return cute.make_copy_atom(op, dtype, num_bits_per_copy=num_copy_bits, loc=loc, ip=ip, **attrs)


@dsl_user_op
def copy(
    src: cute.Tensor,
    dst: cute.Tensor,
    *,
    pred: Optional[cute.Tensor] = None,
    is_async: bool = False,
    max_copy_bits: int = 128,
    cache_mode: LoadCacheMode | StoreCacheMode | None = None,
    loc=None,
    ip=None,
    **kwargs,
) -> None:
    # A tiled partition starts with (atom, rest_v); a flat vector has just the extent.
    vec = src.shape[0]
    num_copy_elems = vec[0] if isinstance(vec, tuple) else vec
    if max_copy_bits > 128 and cutlass.AddressSpace.smem in (src.memspace, dst.memspace):
        max_copy_bits = 128
    copy_atom = get_copy_atom(
        src.element_type,
        num_copy_elems,
        is_async,
        max_copy_bits=max_copy_bits,
        cache_mode=cache_mode,
        loc=loc,
        ip=ip,
    )
    # CuTe iterates over RestV, not AtomV. A narrower atom (e.g. cp.async
    # on a 256-bit partition) must move the extra chunks into RestV.
    atom_elems = cute.size(copy_atom.layout_src_tv)
    if atom_elems < num_copy_elems:
        src = cute.logical_divide(src, (atom_elems,), loc=loc, ip=ip)
        dst = cute.logical_divide(dst, (atom_elems,), loc=loc, ip=ip)
        if pred is not None:
            repeats = num_copy_elems // atom_elems
            pred = cute.make_tensor(
                pred.iterator,
                cute.make_layout(
                    ((repeats, pred.shape[0]), *pred.shape[1:]),
                    stride=((0, pred.stride[0]), *pred.stride[1:]),
                ),
            )
    cute.copy(copy_atom, src, dst, pred=pred, loc=loc, ip=ip, **kwargs)


def tiled_copy_1d(
    dtype: Type[cutlass.Numeric],
    num_threads: int,
    num_copy_elems: int = 1,
    is_async: bool = False,
    *,
    max_copy_bits: int = 128,
    cache_mode: LoadCacheMode | StoreCacheMode | None = None,
) -> cute.TiledCopy:
    copy_atom = get_copy_atom(
        dtype, num_copy_elems, is_async, max_copy_bits=max_copy_bits, cache_mode=cache_mode
    )
    thr_layout = cute.make_layout(num_threads)
    val_layout = cute.make_layout(num_copy_elems)
    return cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)


def vectorized_thread_partition(
    tensor: cute.Tensor,
    tidx: Int32,
    num_threads: int,
    num_copy_elems: int = 1,
    *,
    is_source: bool,
    max_copy_bits: int = 128,
    cache_mode: LoadCacheMode | StoreCacheMode | None = None,
) -> Tuple[cute.ThrCopy, cute.Tensor]:
    """Partition a flat tensor into adjacent per-thread vectors.

    At a fixed vector iteration, thread ``t`` owns
    ``[t * num_copy_elems, (t + 1) * num_copy_elems)``. Returns the thread
    copy together with its source or destination partition of ``tensor``.
    """
    thr_copy = tiled_copy_1d(
        tensor.element_type,
        num_threads,
        num_copy_elems,
        max_copy_bits=max_copy_bits,
        cache_mode=cache_mode,
    ).get_slice(tidx)
    partition = (
        thr_copy.partition_S(tensor) if const_expr(is_source) else thr_copy.partition_D(tensor)
    )
    return thr_copy, partition


def tiled_copy_2d(
    dtype: Type[cutlass.Numeric],
    threads_per_row: int,
    num_threads: int,
    num_copy_elems: int = 1,
    is_async: bool = False,
    *,
    max_copy_bits: int = 128,
    cache_mode: LoadCacheMode | StoreCacheMode | None = None,
) -> cute.TiledCopy:
    copy_atom = get_copy_atom(
        dtype, num_copy_elems, is_async, max_copy_bits=max_copy_bits, cache_mode=cache_mode
    )
    assert num_threads % threads_per_row == 0
    thr_layout = cute.make_ordered_layout(
        (num_threads // threads_per_row, threads_per_row),
        order=(1, 0),
    )
    val_layout = cute.make_layout((1, num_copy_elems))
    return cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)


@cute.jit
def predicate_k(tAcA: cute.Tensor, limit: Int32) -> cute.Tensor:
    # Only compute predicates for the "k" dimension. For the mn dimension, we will use "if"
    tApA = cute.make_rmem_tensor(
        cute.make_layout(
            (cute.size(tAcA, mode=[0, 1]), cute.size(tAcA, mode=[1]), cute.size(tAcA, mode=[2])),
            stride=(cute.size(tAcA, mode=[2]), 0, 1),
        ),
        Boolean,
    )
    for rest_v in cutlass.range_constexpr(tApA.shape[0]):
        for rest_k in cutlass.range_constexpr(tApA.shape[2]):
            tApA[rest_v, 0, rest_k] = cute.elem_less(tAcA[(0, rest_v), 0, rest_k][1], limit)
    return tApA


# def tiled_copy_2d(
#     dtype: Type[cutlass.Numeric], major_mode_size: int, num_threads: int, is_async: bool = False
# ) -> cute.TiledCopy:
#     num_copy_bits = math.gcd(major_mode_size, 128 // dtype.width) * dtype.width
#     copy_elems = num_copy_bits // dtype.width
#     copy_op = cpasync.CopyG2SOp() if is_async else cute.nvgpu.CopyUniversalOp()
#     copy_atom = cute.make_copy_atom(copy_op, dtype, num_bits_per_copy=num_copy_bits)
#     gmem_threads_per_row = major_mode_size // copy_elems
#     assert num_threads % gmem_threads_per_row == 0
#     thr_layout = cute.make_ordered_layout(
#         (num_threads // gmem_threads_per_row, gmem_threads_per_row),
#         order=(1, 0),
#     )
#     val_layout = cute.make_layout((1, copy_elems))
#     return cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)


# Ragged tensor trick for TMA (adapted from Triton's python/triton/tools/ragged_tma.py).
#
# Why:
#   Packed variable-length tensors concatenate sequences back-to-back along `ragged_dim`
#   (delimited by `cu_seqlens`), whereas a static TMA descriptor has only one fixed upper bound
#   `R = globalDim[ragged_dim]`. A plain `domain_offset` lets sequence `b`'s last tile overhang
#   into sequence `b + 1` instead of zero-filling (loads) or masking (stores). Mutating TMA
#   descriptors per batch in-kernel (`tensormap.replace` + proxy fences) adds scratch and overhead.
#
# Core idea:
#   Replace `ragged_dim`'s extent with a single fixed cliff `R` and slide every sequence
#   `(offset, length)` flush against that cliff:
#     - Valid rows `r in [0, length)` get ragged coord `R - length + r < R` (in-bounds).
#     - Past-end rows `r >= length` hit `>= R` (hardware OOB: zero-filled on load, dropped on store).
#   Because starting at `R - length` shifts the address by `+(R - length) * s_r`, we cancel `+R * s_r`
#   and add `+(offset + length) * s_r` so row `r` resolves to `base + (offset + r) * s_r`.
#   Requires `ragged_dim` not to be the contiguous dim (`s_r * elem_bytes` must be 16B-aligned).
#
# Two ways to cancel `+R * s_r`:
#
# 1. ptr_shift=True (1 extra dim, supports up to 4D input, TMA store / reduce-add ONLY):
#    Let R = max(total, 1), where total = T.shape[ragged_dim].
#      Shape:  (*before, R, *after, total + 1)
#      Stride: (*original_strides, s_r)
#      Base:   base - R * s_r
#      Coords: ragged = R - length, extra = offset + length
#      Addr:   (base - R * s_r) + (R - length + r) * s_r + (offset + length) * s_r
#            = base + (offset + r) * s_r
#    Store-only: TMA loads touch `globalAddress` on fully-OOB boxes (Hopper & Blackwell) and on
#    partially-OOB boxes in Blackwell LARGE mode (bit 85 = 1), faulting if `base - R * s_r` is
#    unmapped. TMA stores mask OOB elements without probing `globalAddress`.
#
# 2. ptr_shift=False (2 extra dims, supports up to 3D input, safe for all TMA loads & stores):
#    Keep `globalAddress = base` unshifted and cancel `+R * s_r` via 64-bit address wraparound
#    using two extra dims with strides `(W, s_r)`, where `W = BIG_INT_INV - s_r`:
#      Shape:  (*before, BIG_INT, *after, BIG_INT + 1, total + 1)
#      Stride: (*before_s, s_r, *after_s, BIG_INT_INV - s_r, s_r)
#      Coords: ragged = BIG_INT - length, extra0 = BIG_INT, extra1 = offset + length
#      Addr:   base + (BIG_INT - length + r) * s_r + BIG_INT * (BIG_INT_INV - s_r)
#                   + (offset + length) * s_r
#            = base + BIG_INT * BIG_INT_INV + (offset + r) * s_r
#            ≡ base + (offset + r) * s_r  (mod 2^64)
#
#    Why BIG_INT = 15 * 2^27 and BIG_INT_INV = 2^37 (2^39 for sub-byte TMA):
#      - Wraparound requires `BIG_INT * inv * (elem_bits / 8) ≡ 0 (mod 2^64)` in BYTES.
#      - TMA byte strides must be `< 2^40`, so `inv * elem_bytes <= 2^40`. For CUDA's
#        widest 8B TMA types (fp64/int64/uint64), the max power-of-2 is `BIG_INT_INV = 2^37`,
#        forcing `2^27 | BIG_INT`.
#      - TMA coordinates/extents are signed 32-bit (`BIG_INT + 1 <= 2^31 - 1`). The largest
#        multiple of `2^27` below `2^31 - 1` is `15 * 2^27 = 0x78000000` (~2.01B rows).
#      - Sub-byte TMA types (4-bit fp4 = 1/2 B, 6-bit fp6 = 3/4 B) divide the byte product by
#        up to 4, so `create_ragged_tensor_for_tma` scales `inv = BIG_INT_INV * 4 = 2^39` when
#        `elem_bits < 8` (`2^39 * 0.75 B = 3*2^37 < 2^40`, and `15*2^27 * 2^39 * (bits/8)` is
#        `30*2^64` for fp4 / `45*2^64` for fp6 — both ≡ 0 mod 2^64) while keeping the full
#        2.01B-row cliff across all dtypes.
#
#    Why extra-dim extents must be tight `(BIG_INT + 1, total + 1)` on Blackwell (#243):
#      Descriptor bit 85 (`q1` bit 21) selects Blackwell's LARGE (>= 128 KiB) vs SMALL (< 128 KiB)
#      TMA allocation class. In LARGE mode, partially-OOB loads may speculatively read inside
#      `[base, base + 128 KiB)`, faulting (Xid 31) if `< 128 KiB` is mapped from `base`. Both
#      `cuTensorMapEncodeTiled` and CuTe-DSL set bit 85 from the tensor's byte span computed in
#      wrapping 64-bit arithmetic. With tight extents `(BIG_INT + 1, total + 1)`, the extra dims
#      cancel mod 2^64 inside that span sum too:
#        (BIG_INT - 1) * s_r + BIG_INT * (inv - s_r) + total * s_r ≡ (total - 1) * s_r
#      so the span collapses to the real tensor size and `< 128 KiB` tensors get bit 85 = 0.
#      (Note: relies on wrapping 64-bit span math in the descriptor encoder; an overflow-checked
#      future encoder would require explicit SMALL allocation class / clearing bit 85.)
BIG_INT = 15 * 2**27  # 2^31 - 2^27 = 0x78000000 (~2.01B rows; max multiple of 2^27 < INT32_MAX)
BIG_INT_INV = 2**37  # BIG_INT * BIG_INT_INV = 15 * 2^64 ≡ 0 (mod 2^64); 2^37 * 8B = 2^40 (TMA max)


@dsl_user_op
def create_ragged_tensor_for_tma(
    T: cute.Tensor,
    ragged_dim: int = 0,
    ptr_shift: bool = False,
    *,
    loc=None,
    ip=None,
) -> cute.Tensor:
    rank = cute.rank(T)
    if ragged_dim < 0:
        ragged_dim += rank
    if ptr_shift:
        assert rank <= 4, "ptr_shift ragged tensor only supports up to 4 dimensions"
        # TMA descriptors encode each globalDim as (dim - 1) in uint32, so dim == 0
        # underflows to 0xFFFFFFFF (illegal descriptor). Clamp empty tensors to 1.
        ragged_size = cutlass.max(T.shape[ragged_dim], 1)
        new_shape = (
            T.shape[:ragged_dim]
            + (ragged_size,)
            + T.shape[ragged_dim + 1 :]
            + (T.shape[ragged_dim] + 1,)
        )
        new_stride = T.stride + (T.stride[ragged_dim],)
        ptr_offset = (None,) * ragged_dim + (-ragged_size,) + (None,) * (rank - ragged_dim - 1)
        new_ptr = cute.domain_offset(ptr_offset, T).iterator
        return cute.make_tensor(new_ptr, cute.make_layout(new_shape, stride=new_stride))
    else:
        assert rank <= 3, "non-ptr_shift ragged tensor only supports up to 3 dimensions"
        stride_r = T.stride[ragged_dim]
        # Tight extents (BIG_INT + 1, total + 1) keep the 64-bit-wrapped span equal to T's real
        # size so Blackwell clears descriptor bit 85 (SMALL mode) for < 128 KiB tensors (#243).
        # Keep extra dim 1 dynamic (Int32) so static-shape inputs don't overflow MemRefType's
        # static element-count product (BIG_INT * (BIG_INT + 1) > 2^62).
        new_shape = (
            T.shape[:ragged_dim]
            + (BIG_INT,)
            + T.shape[ragged_dim + 1 :]
            + (BIG_INT + 1, Int32(T.shape[ragged_dim] + 1))
        )
        wrap_inv = BIG_INT_INV * 4 if const_expr(T.element_type.width < 8) else BIG_INT_INV
        new_stride = (
            T.stride[:ragged_dim]
            + (stride_r,)
            + T.stride[ragged_dim + 1 :]
            # Cast to Int64: wrap_inv exceeds MLIR's static 32-bit stride range when
            # T has a static layout, so the wrap stride must be a 64-bit dynamic value.
            + (cutlass.Int64(wrap_inv) - stride_r, stride_r)
        )
        return cute.make_tensor(T.iterator, cute.make_layout(new_shape, stride=new_stride))


@dsl_user_op
def offset_ragged_tensor(
    T: cute.Tensor,
    offset: Int32,
    length: Int32,
    ragged_dim: int = 0,
    ptr_shift: bool = False,
    *,
    loc=None,
    ip=None,
) -> cute.Tensor:
    rank = cute.rank(T)
    extra_dims = 1 if ptr_shift else 2
    orig_rank = rank - extra_dims
    assert orig_rank >= 1, (
        f"ragged TMA tensor rank {rank} too small for ptr_shift={ptr_shift} "
        f"(needs at least {extra_dims + 1} dims)"
    )
    if ragged_dim < 0:
        ragged_dim += orig_rank
    assert 0 <= ragged_dim < orig_rank, (
        f"ragged_dim={ragged_dim} out of range for logical rank {orig_rank} "
        f"(TMA rank={rank}, ptr_shift={ptr_shift})"
    )
    big_int = cute.size(T, mode=[ragged_dim])
    if const_expr(not ptr_shift):
        # Catch host/device mode drift (e.g. a ptr_shift tensor passed with ptr_shift=False):
        # when static extents survive TMA construction, wrap mode must match BIG_INT / BIG_INT + 1.
        if const_expr(isinstance(big_int, int)):
            assert big_int == BIG_INT, (
                f"expected static ragged extent BIG_INT={BIG_INT} for ptr_shift=False, got {big_int}"
            )
        extra0 = cute.size(T, mode=[rank - 2])
        if const_expr(isinstance(extra0, int)):
            assert extra0 == BIG_INT + 1, (
                f"expected static extra0 extent BIG_INT+1={BIG_INT + 1} for ptr_shift=False, "
                f"got {extra0}"
            )
    offset_val = big_int - length
    offset_tuple = (None,) * ragged_dim + (offset_val,) + (None,) * (orig_rank - ragged_dim - 1)
    if ptr_shift:
        index_tuple = (None,) * (rank - 1) + (offset + length,)
    else:
        index_tuple = (None,) * (rank - 2) + (big_int, offset + length)
    return cute.domain_offset(offset_tuple, T[index_tuple])


def swizzle_int(ptr_int: Int32, b: int, m: int, s: int) -> Int32:
    bit_msk = (1 << b) - 1
    yyy_msk = bit_msk << (m + s)
    return ptr_int ^ ((ptr_int & yyy_msk) >> s)


def swizzle_ptr(ptr: cute.Pointer):
    swz = ptr.type.swizzle_type
    ptr_int = swizzle_int(ptr.toint(), swz.num_bits, swz.num_base, swz.num_shift)
    return cute.make_ptr(ptr.dtype, ptr_int, ptr.memspace, assumed_align=ptr.alignment)


def as_position_independent_swizzle_tensor(tensor: cute.Tensor) -> cute.Tensor:
    outer = tensor.layout
    width = tensor.element_type.width
    swizzle_type = tensor.iterator.type.swizzle_type
    inner = cute.make_swizzle(swizzle_type.num_bits, swizzle_type.num_base, swizzle_type.num_shift)
    # Need to recast the swizzle from byte (e.g. <3, 4, 3> to element units (e.g. <3, 3, 3> for
    # for 16 bits and <3, 2, 3> for 32 bits)
    new_layout = cute.recast_layout(
        width, 8, cute.make_composed_layout(inner, 0, cute.recast_layout(8, width, outer))
    )
    # recast_ptr to remove the pointer swizzle
    return cute.make_tensor(cute.recast_ptr(tensor.iterator, dtype=tensor.element_type), new_layout)


def partition_D_position_independent(thr_copy: cute.ThrCopy, tensor: cute.Tensor) -> cute.Tensor:
    return cute.make_tensor(
        swizzle_ptr(thr_copy.partition_D(tensor).iterator),
        thr_copy.partition_D(as_position_independent_swizzle_tensor(tensor)).layout,
    )


def partition_S_position_independent(thr_copy: cute.ThrCopy, tensor: cute.Tensor) -> cute.Tensor:
    return cute.make_tensor(
        swizzle_ptr(thr_copy.partition_S(tensor).iterator),
        thr_copy.partition_S(as_position_independent_swizzle_tensor(tensor)).layout,
    )


@dsl_user_op
def sm90_get_smem_load_op(
    layout_c: LayoutEnum,
    elem_ty_c: Type[cutlass.Numeric],
    *,
    loc=None,
    ip=None,
) -> cute.CopyAtom:
    """
    Selects the largest vectorized smem load atom available subject to constraint of gmem layout.

    Parameters:
    -----------
    layout_c : LayoutEnum
        The layout enum of the output tensor D.

    elem_ty_c : Type[Numeric]
        The element type for output tensor D.

    Returns:
    --------
    Either SmemLoadMatrix or SimtSyncCopy, based on the input parameters.
    """

    if not isinstance(elem_ty_c, cutlass.cutlass_dsl.NumericMeta):
        raise TypeError(f"elem_ty_c must be a Numeric, but got {elem_ty_c}")
    is_m_major = layout_c.is_m_major_c()
    if elem_ty_c.width == 16:
        return cute.make_copy_atom(warp.LdMatrix8x8x16bOp(is_m_major, 4), elem_ty_c, loc=loc, ip=ip)
    else:
        return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), elem_ty_c, loc=loc, ip=ip)


def get_smem_store_atom(
    element_type: Type[cute.Numeric],
    transpose: bool = False,
    major_mode_size: Optional[int] = None,
) -> cute.CopyAtom:
    arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    if const_expr(arch < Arch.sm_90 or element_type.width != 16):
        return cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            element_type,
            num_bits_per_copy=(2 if not transpose else 1) * element_type.width,
        )
    else:
        num_matrices = (
            4
            if major_mode_size is None or major_mode_size % 16 == 0
            else (2 if major_mode_size % 8 == 0 else 1)
        )
        return cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose=transpose, num_matrices=num_matrices),
            element_type,
        )


def get_smem_load_atom(
    element_type: Type[cute.Numeric],
    transpose: bool = False,
    major_mode_size: Optional[int] = None,
) -> cute.CopyAtom:
    arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    if const_expr(arch < Arch.sm_90 or element_type.width != 16):
        return cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            element_type,
            num_bits_per_copy=(2 if not transpose else 1) * element_type.width,
        )
    else:
        num_matrices = (
            4
            if major_mode_size is None or major_mode_size % 16 == 0
            else (2 if major_mode_size % 8 == 0 else 1)
        )
        return cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=transpose, num_matrices=num_matrices),
            element_type,
        )


def get_smem_store_C(
    tiled_mma: cute.TiledMma | cute.TiledCopy,
    sC: cute.Tensor,
    tidx: Int32,
    transpose: bool = False,
    position_independent=False,
    major_mode_size: Optional[int] = None,
) -> Tuple[Callable, cute.TiledCopy, cute.Tensor]:
    dtype = sC.element_type
    if const_expr(isinstance(tiled_mma, cute.TiledCopy)):
        tiled_copy_t2r = tiled_mma
        layout = LayoutEnum.COL_MAJOR if const_expr(transpose) else LayoutEnum.ROW_MAJOR
        copy_atom = sm100_utils.get_smem_store_op(
            layout, dtype, tiled_copy_t2r.value_type, tiled_copy_t2r
        )
        tiled_copy = cute.make_tiled_copy_D(copy_atom, tiled_copy_t2r)
    else:
        copy_atom = get_smem_store_atom(dtype, transpose, major_mode_size=major_mode_size)
        tiled_copy = cute.make_tiled_copy_C(copy_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(tidx)
    if const_expr(not position_independent):
        tRS_sC = thr_copy.partition_D(sC)
    else:
        tRS_sC = partition_D_position_independent(thr_copy, sC)

    def copy_fn(src: cute.Tensor, dst_idx: Optional[Int32] = None, fence=False, **new_kwargs):
        dst_tensor = tRS_sC if const_expr(dst_idx is None) else tRS_sC[..., dst_idx]
        cvt_copy(tiled_copy, src, dst_tensor, retile=True, **new_kwargs)
        if const_expr(fence):
            cute.arch.fence_view_async_shared()

    return copy_fn, thr_copy, tRS_sC


def get_smem_load_C(
    tiled_mma: cute.TiledMma,
    sC: cute.Tensor,
    tidx: Int32,
    transpose: bool = False,
    position_independent=False,
) -> Tuple[Callable, cute.TiledCopy, cute.Tensor]:
    dtype = sC.element_type
    copy_atom = get_smem_load_atom(dtype, transpose)
    tiled_copy = cute.make_tiled_copy_C(copy_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(tidx)
    if const_expr(not position_independent):
        tSR_sC = thr_copy.partition_S(sC)
    else:
        tSR_sC = partition_S_position_independent(thr_copy, sC)
    copy_atom_RS = get_smem_store_atom(dtype, transpose)
    thr_copy_RS = cute.make_tiled_copy_C(copy_atom_RS, tiled_mma).get_slice(tidx)
    tRS_shape = thr_copy_RS.partition_S(cute.make_identity_tensor(sC.shape[:2])).shape

    def copy_fn(src_idx: Optional[Int32] = None, **new_kwargs):
        src_tensor = tSR_sC if const_expr(src_idx is None) else tSR_sC[None, None, None, src_idx]
        return load_s2r_retile(tiled_copy, src_tensor, dst_shape=tRS_shape, **new_kwargs)

    return copy_fn, thr_copy, tSR_sC


def epilog_smem_copy_atom(
    tiled_mma: cute.TiledMma, epi_tile: cute.Shape, transpose: bool = False
) -> cute.TiledCopy:
    arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
    if const_expr(arch < Arch.sm_90):
        copy_atom_C = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float16,  # this is just to get the right source layout
            num_bits_per_copy=(2 if not transpose else 1) * cutlass.Float16.width,
        )
    else:
        copy_atom_C = cute.make_copy_atom(
            warp.StMatrix8x8x16bOp(transpose, num_matrices=4 if epi_tile[1] % 16 == 0 else 2),
            cutlass.Float16,  # this is just to get the right source layout
        )
    tiled_copy_C_atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
    return tiled_copy_C_atom


def get_smem_store_epi(
    tiled_mma: cute.TiledMma,
    epi_tile: cute.Shape,
    sC: Optional[cute.Tensor],
    tidx: Int32,
    transpose: bool = False,
    position_independent=False,
) -> Tuple[Callable, cute.TiledCopy, cute.Tensor, cute.Tensor]:
    dtype = sC.element_type if const_expr(sC is not None) else cutlass.Float16
    copy_atom = get_smem_store_atom(dtype, transpose)
    tiled_copy_C_atom = epilog_smem_copy_atom(tiled_mma, epi_tile)
    tiled_copy = cute.make_tiled_copy_S(copy_atom, tiled_copy_C_atom)
    thr_copy = tiled_copy.get_slice(tidx)
    tRS_sC = None
    if const_expr(sC is not None):
        if const_expr(not position_independent):
            tRS_sC = thr_copy.partition_D(sC)
        else:
            tRS_sC = partition_D_position_independent(thr_copy, sC)
    sC_shape = sC.shape[:2] if sC is not None else epi_tile
    # (R2S, R2S_M, R2S_N, PIPE_C)
    tRS_rC_shape = thr_copy.partition_S(cute.make_identity_tensor(sC_shape)).shape
    tRS_rC = cute.make_rmem_tensor(tRS_rC_shape, tiled_mma.op.acc_dtype)

    def copy_fn(src: cute.Tensor, dst_idx: Int32, **new_kwargs):
        cvt_copy(tiled_copy, src, tRS_sC[None, None, None, dst_idx], **new_kwargs)

    return copy_fn if const_expr(sC is not None) else None, thr_copy, tRS_sC, tRS_rC


def get_smem_store_A(
    tiled_mma: cute.TiledMma, sA: cute.Tensor, tidx: Int32, position_independent=False
) -> Tuple[Callable, cute.TiledCopy, cute.Tensor]:
    dtype = sA.element_type
    transpose = tiled_mma.op.a_major_mode == cute.nvgpu.OperandMajorMode.MN
    copy_atom = get_smem_store_atom(dtype, transpose)
    tiled_copy = cute.make_tiled_copy_A(copy_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(tidx)
    if const_expr(not position_independent):
        tRS_sA = thr_copy.partition_D(sA)
    else:
        tRS_sA = partition_D_position_independent(thr_copy, sA)

    def copy_fn(src: cute.Tensor, dst_idx: Int32, **new_kwargs):
        cvt_copy(tiled_copy, src, tRS_sA[None, None, None, dst_idx], retile=True, **new_kwargs)

    return copy_fn, thr_copy, tRS_sA


def get_smem_load_A(
    tiled_mma: cute.TiledMma,
    sA: cute.Tensor,
    tidx: Int32,
    with_dst_tensor: bool = False,
    position_independent=False,
) -> Tuple[Callable, cute.TiledCopy, cute.Tensor]:
    dtype = sA.element_type
    transpose = tiled_mma.op.a_major_mode == cute.nvgpu.OperandMajorMode.MN
    copy_atom = get_smem_load_atom(dtype, transpose)
    tiled_copy = cute.make_tiled_copy_A(copy_atom, tiled_mma)
    thr_copy = tiled_copy.get_slice(tidx)
    if const_expr(not position_independent):
        tSR_sA = thr_copy.partition_S(sA)
    else:
        tSR_sA = partition_S_position_independent(thr_copy, sA)
    tRS_shape = tiled_mma.partition_shape_A(sA.shape[:2])

    def copy_fn(src_idx: Int32, **new_kwargs):
        return load_s2r_retile(
            tiled_copy, tSR_sA[None, None, None, src_idx], dst_shape=tRS_shape, **new_kwargs
        )

    def copy_fn_w_dst_tensor(src_idx: Int32, dst: cute.Tensor, **new_kwargs):
        return load_s2r_retile(tiled_copy, tSR_sA[None, None, None, src_idx], dst, **new_kwargs)

    return copy_fn if not with_dst_tensor else copy_fn_w_dst_tensor, thr_copy, tSR_sA


def _cpasync_reduction_kind_name(reduction_kind: Any) -> str:
    name = (
        reduction_kind.lower() if isinstance(reduction_kind, str) else reduction_kind.name.lower()
    )
    assert name in {"add", "min", "max", "inc", "dec", "and", "or", "xor"}, (
        f"Unsupported cp.reduce.async.bulk reduction kind: {reduction_kind}"
    )
    return name


def _cpasync_bulk_reduce_args(
    reduction_kind: Any,
    dtype: Type[cutlass.Numeric],
) -> Tuple[prims.CpReduceOp, prims.CpReduceType, bool]:
    """Map (kind, dtype) to cp.reduce.async.bulk (op, type, noftz), enforcing the
    PTX-ISA legality rules (fp is add-only except f16/bf16 min/max; bitwise ops
    take b32/b64; inc/dec are u32-only)."""
    op = _cpasync_reduction_kind_name(reduction_kind)
    if dtype in (cutlass.Float16, cutlass.BFloat16):
        assert op in {"add", "min", "max"}, f"{op} is not supported for f16/bf16 bulk reduce"
        reduce_type = (
            prims.CpReduceType.F16 if dtype is cutlass.Float16 else prims.CpReduceType.BF16
        )
        return prims.CpReduceOp(op), reduce_type, op == "add"
    if dtype is cutlass.Float32:
        assert op == "add", f"{op} is not supported for f32 bulk reduce"
        return prims.CpReduceOp.ADD, prims.CpReduceType.F32, False
    if dtype is cutlass.Float64:
        assert op == "add", f"{op} is not supported for f64 bulk reduce"
        return prims.CpReduceOp.ADD, prims.CpReduceType.F64, False

    signed = getattr(dtype, "signed", None)
    width = getattr(dtype, "width", None)
    if signed is not None:
        assert width in (32, 64), f"Unsupported integer bulk-reduce width: {width}"
        if op in {"and", "or", "xor"}:
            return prims.CpReduceOp(op), prims.CpReduceType(f"b{width}"), False
        if op in {"min", "max", "add"}:
            return (
                prims.CpReduceOp(op),
                prims.CpReduceType(f"{'s' if signed else 'u'}{width}"),
                False,
            )
        assert op in {"inc", "dec"} and dtype is cutlass.Uint32, (
            f"{op} bulk reduce is only supported for u32"
        )
        return prims.CpReduceOp(op), prims.CpReduceType.U32, False

    raise TypeError(f"Unsupported cp.reduce.async.bulk dtype: {dtype}")


@dsl_user_op
def cpasync_bulk_s2g(
    smem_ptr: cute.Pointer,
    gmem_ptr: cute.Pointer,
    store_bytes: int | Int32,
    *,
    reduction_kind: Optional[Any] = None,
    dtype: Optional[Type[cutlass.Numeric]] = None,
    loc=None,
    ip=None,
):
    # The NVVM ops want a global-space dst; quack gmem pointers are generic-addressed.
    gmem_global_ptr = llvm.addrspacecast(
        llvm.PointerType.get(cutlass.AddressSpace.gmem.value),
        gmem_ptr.to_llvm_ptr(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    smem_llvm_ptr = smem_ptr.to_llvm_ptr(loc=loc, ip=ip)
    if reduction_kind is None:
        prims.cp_async_bulk_global_shared_cta(
            gmem_global_ptr, smem_llvm_ptr, store_bytes, loc=loc, ip=ip
        )
    else:
        assert dtype is not None, "dtype is required for cp.reduce.async.bulk"
        op, reduce_type, noftz = _cpasync_bulk_reduce_args(reduction_kind, dtype)
        prims.cp_reduce_async_bulk_global_shared_cta(
            gmem_global_ptr,
            smem_llvm_ptr,
            store_bytes,
            op=op,
            type=reduce_type,
            noftz=noftz,
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def cpasync_reduce_bulk_add_f32(
    smem_ptr: cute.Pointer,
    gmem_ptr: cute.Pointer,
    store_bytes: int | Int32,
    *,
    loc=None,
    ip=None,
):
    cpasync_bulk_s2g(
        smem_ptr,
        gmem_ptr,
        store_bytes,
        reduction_kind=cpasync.ReductionOp.ADD,
        dtype=cutlass.Float32,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def get_tma_desc_addr(tma_atom: cute.CopyAtom, *, loc=None, ip=None) -> cute.Pointer:
    """
    Get the address of the TMA descriptor embedded in a TMA Copy Atom.

    Extracts the constant memory address of the TMA descriptor for use with
    custom PTX instructions.

    :param tma_atom: TMA Copy Atom from make_tiled_tma_atom
    :return: Pointer to TMA descriptor in constant memory

    Example:
        >>> desc_ptr = get_tma_desc_addr(tma_atom)
    """
    exec_atom = _cute_nvgpu_ir.atom_make_exec_tma(tma_atom._trait.value, loc=loc, ip=ip)
    tma_desc_ptr_type = ir.Type.parse(
        "!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<128>>"
    )
    return _cute_nvgpu_ir.get_tma_desc_addr(tma_desc_ptr_type, exec_atom, loc=loc, ip=ip)


def cpasync_bulk_get_copy_fn(
    src_tensor: cute.Tensor,
    dst_tensor: cute.Tensor,
    single_stage: bool = False,
    reduction_kind: Optional[cute.nvgpu.cpasync.ReductionKind] = None,
    **kwargs,
) -> Callable:
    src_is_smem = const_expr(
        isinstance(src_tensor.iterator, cute.Pointer)
        and src_tensor.memspace == cutlass.AddressSpace.smem
    )
    dst_is_smem = const_expr(
        isinstance(dst_tensor.iterator, cute.Pointer)
        and dst_tensor.memspace == cutlass.AddressSpace.smem
    )
    if const_expr(reduction_kind is not None):
        assert src_is_smem and not dst_is_smem, "cp.reduce.async.bulk only supports SMEM -> GMEM"
    group_rank_src = const_expr(cute.rank(src_tensor) - (1 if not single_stage else 0))
    group_rank_dst = const_expr(cute.rank(dst_tensor) - (1 if not single_stage else 0))
    # ((atom_v, rest_v), STAGE), ((atom_v, rest_v), RestK)
    src = cute.group_modes(src_tensor, 0, group_rank_src)
    dst = cute.group_modes(dst_tensor, 0, group_rank_dst)

    if const_expr(src_is_smem and not dst_is_smem):

        def copy_bulk_s2g(src_idx, dst_idx, **new_kwargs):
            store_bytes = const_expr(cute.size(src.shape[:-1]) * src.element_type.width // 8)
            with cute.arch.elect_one():
                cpasync_bulk_s2g(
                    src[None, src_idx].iterator,
                    dst[None, dst_idx].iterator,
                    store_bytes,
                    reduction_kind=reduction_kind,
                    dtype=src.element_type,
                    **new_kwargs,
                    **kwargs,
                )

        def copy_bulk_s2g_single_stage(**new_kwargs):
            store_bytes = const_expr(cute.size(src.shape) * src.element_type.width // 8)
            with cute.arch.elect_one():
                cpasync_bulk_s2g(
                    src.iterator,
                    dst.iterator,
                    store_bytes,
                    reduction_kind=reduction_kind,
                    dtype=src.element_type,
                    **new_kwargs,
                    **kwargs,
                )

        return copy_bulk_s2g if const_expr(not single_stage) else copy_bulk_s2g_single_stage

    def copy_bulk(src_idx, dst_idx, tma_bar_ptr: cute.Pointer, **new_kwargs):
        assert dst_is_smem and not src_is_smem, "cp.async.bulk G2S expects GMEM -> SMEM"
        atom = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), src.element_type)
        with cute.arch.elect_one():
            cute.copy(
                atom,
                src[None, src_idx],
                dst[None, dst_idx],
                mbar_ptr=tma_bar_ptr,
                **new_kwargs,
                **kwargs,
            )

    def copy_bulk_single_stage(tma_bar_ptr: cute.Pointer, **new_kwargs):
        assert dst_is_smem and not src_is_smem, "cp.async.bulk G2S expects GMEM -> SMEM"
        atom = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), src.element_type)
        with cute.arch.elect_one():
            cute.copy(atom, src, dst, mbar_ptr=tma_bar_ptr, **new_kwargs, **kwargs)

    return copy_bulk if const_expr(not single_stage) else copy_bulk_single_stage


def cpasync_bulk_get_store_or_add_fn(
    src_tensor: cute.Tensor,
    dst_tensor: cute.Tensor,
    store_first_contribution: bool,
    single_stage: bool = False,
    **kwargs,
) -> Callable:
    assert not single_stage, "store-or-add helper only supports staged SMEM -> GMEM tensors"
    src_is_smem = const_expr(
        isinstance(src_tensor.iterator, cute.Pointer)
        and src_tensor.memspace == cutlass.AddressSpace.smem
    )
    dst_is_smem = const_expr(
        isinstance(dst_tensor.iterator, cute.Pointer)
        and dst_tensor.memspace == cutlass.AddressSpace.smem
    )
    assert src_is_smem and not dst_is_smem, "store-or-add helper only supports SMEM -> GMEM"
    group_rank_src = const_expr(cute.rank(src_tensor))
    group_rank_dst = const_expr(cute.rank(dst_tensor))
    src = cute.group_modes(src_tensor, 0, group_rank_src - 1)
    dst = cute.group_modes(dst_tensor, 0, group_rank_dst - 1)

    @cute.jit
    def copy_bulk_s2g_store_or_add(src_idx, dst_idx, idx, **new_kwargs):
        store_bytes = const_expr(cute.size(src.shape[:-1]) * src.element_type.width // 8)
        src_ptr = src[None, src_idx].iterator
        dst_ptr = dst[None, dst_idx].iterator
        with cute.arch.elect_one():
            if const_expr(store_first_contribution):
                if idx == 0:
                    cpasync_bulk_s2g(
                        src_ptr,
                        dst_ptr,
                        store_bytes,
                        reduction_kind=None,
                        **new_kwargs,
                        **kwargs,
                    )
                else:
                    cpasync_bulk_s2g(
                        src_ptr,
                        dst_ptr,
                        store_bytes,
                        reduction_kind=cpasync.ReductionOp.ADD,
                        dtype=src.element_type,
                        **new_kwargs,
                        **kwargs,
                    )
            else:
                cpasync_bulk_s2g(
                    src_ptr,
                    dst_ptr,
                    store_bytes,
                    reduction_kind=cpasync.ReductionOp.ADD,
                    dtype=src.element_type,
                    **new_kwargs,
                    **kwargs,
                )

    return copy_bulk_s2g_store_or_add


@dsl_user_op
def tma_get_copy_fn(
    atom: cute.CopyAtom,
    cta_coord: cute.Coord,
    cta_layout: cute.Layout,
    src_tensor: cute.Tensor,
    dst_tensor: cute.Tensor,
    filter_zeros: bool = False,
    single_stage: bool = False,
    *,
    loc=None,
    ip=None,
    **kwargs,
) -> Callable:
    src_is_smem = const_expr(
        isinstance(src_tensor.iterator, cute.Pointer)
        and src_tensor.memspace == cutlass.AddressSpace.smem
    )
    smem_tensor, gmem_tensor = (src_tensor, dst_tensor) if src_is_smem else (dst_tensor, src_tensor)
    group_rank_smem = const_expr(cute.rank(smem_tensor) - (1 if not single_stage else 0))
    group_rank_gmem = const_expr(cute.rank(gmem_tensor) - (1 if not single_stage else 0))
    # ((atom_v, rest_v), STAGE), ((atom_v, rest_v), RestK)
    s, g = cpasync.tma_partition(
        atom,
        cta_coord,
        cta_layout,
        cute.group_modes(smem_tensor, 0, group_rank_smem),
        cute.group_modes(gmem_tensor, 0, group_rank_gmem),
        loc=loc,
        ip=ip,
    )
    if const_expr(filter_zeros):
        s = cute.filter_zeros(s)
        g = cute.filter_zeros(g)
    src, dst = (s, g) if src_is_smem else (g, s)

    @dsl_user_op
    def copy_tma(src_idx, dst_idx, *, loc=None, ip=None, **new_kwargs):
        cute.copy(
            atom, src[None, src_idx], dst[None, dst_idx], **new_kwargs, **kwargs, loc=loc, ip=ip
        )

    @dsl_user_op
    def copy_tma_single_stage(*, loc=None, ip=None, **new_kwargs):
        cute.copy(atom, src, dst, **new_kwargs, **kwargs, loc=loc, ip=ip)

    return (copy_tma if const_expr(not single_stage) else copy_tma_single_stage), s, g


def s2t_get_copy_fn(
    src_tensor: cute.Tensor,
    dst_tensor: cute.Tensor,
    cta_group: tcgen05.CtaGroup,
) -> Callable:
    """
    Make tiledCopy for smem to tmem load, then return a copy function over stages.

    :param src_tensor: The source tensor in smem, shape (MMA, MMA_MN, MMA_K, SRC_STAGE)
    :param dst_tensor: The destination tensor in tmem, shape (MMA, MMA_MN, MMA_K, DST_STAGE)
    """
    assert src_tensor.element_type == dst_tensor.element_type
    # (MMA, MMA_MN, MMA_K, SRC_STAGE)
    src_compact = cute.filter_zeros(src_tensor)
    # (MMA, MMA_MN, MMA_K, DST_STAGE)
    dst_compact = cute.filter_zeros(dst_tensor)
    assert const_expr(cute.rank(dst_compact) == 4)
    # Make S2T CopyAtom and tiledCopy.
    copy_atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(cta_group), dst_tensor.element_type)
    tiled_copy = tcgen05.make_s2t_copy(copy_atom, dst_compact[None, None, None, 0])
    thr_copy = tiled_copy.get_slice(0)
    # Make the copy's SMEM->TMEM replication explicit in the source layout.
    src_compact = tcgen05.append_s2t_broadcast_mode(copy_atom.op, src_compact)
    # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, SRC_STAGE)
    src_partition = tcgen05.get_s2t_smem_desc_tensor(tiled_copy, thr_copy.partition_S(src_compact))
    # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, DST_STAGE)
    dst_partition = thr_copy.partition_D(dst_compact)

    @dsl_user_op
    def copy_s2t(src_stage_idx, dst_stage_idx, *, loc=None, ip=None, **new_kwargs):
        cute.copy(
            tiled_copy,
            src_partition[None, None, None, None, src_stage_idx],
            dst_partition[None, None, None, None, dst_stage_idx],
            loc=loc,
            ip=ip,
            **new_kwargs,
        )

    return copy_s2t


# tcgen05 TMEM <-> RMEM helpers (t2r loads / r2t stores).
#
# The register-side fragment of a tmem copy is derivable by layout algebra,
# with no reference to the original (pre-partition) tile tensor:
# - the per-thread register VALUE shape is mode 1 of the tiled copy's
#   register-side TV layout (`layout_dst_tv_tiled` for loads,
#   `layout_src_tv_tiled` for stores). The tmem-side partition can't supply
#   it: tmem partitioning is warp-collective, so its value mode counts tmem
#   cells across the whole warp, not per-thread register elements.
# - the tile-iteration modes are shared between partition_S and partition_D
#   (same tiler over the same tile extent), so they can be read off whichever
#   side was already partitioned.
# This kills the make-a-fake/identity-tensor-and-partition_D dance previously
# needed at every t2r site.


def tmem_reg_frag(
    tiled_copy: cute.TiledCopy,
    partitioned: cute.Tensor,
    num_extra_modes: int = 0,
    dtype: Optional[Type[cutlass.Numeric]] = None,
    *,
    loc=None,
    ip=None,
) -> cute.Tensor:
    """Allocate the per-thread register fragment for ONE tile of a tcgen05
    tmem copy, given any partitioned view of it (tmem or otherwise).

    `partitioned` is (V, iter..., extra...) as produced by partition_S/_D;
    the trailing `num_extra_modes` modes (stage, epi-subtile, ...) are
    excluded from the fragment and indexed at copy time instead. `dtype`
    defaults to `partitioned.element_type`.
    The register side is inferred from the tcgen05 load/store op: destination
    for t2r loads, source for r2t stores."""
    tv = _tmem_copy_reg_tv_layout(tiled_copy)
    val_shape = tv.shape[1]
    rank = cute.rank(partitioned.shape)
    iters = tuple(partitioned.shape[i] for i in range(1, rank - num_extra_modes))
    frag_dtype = partitioned.element_type if const_expr(dtype is None) else dtype
    return cute.make_rmem_tensor((val_shape, *iters), frag_dtype, loc=loc, ip=ip)


def coord_frag(tiled_copy: cute.TiledCopy, tidx: Int32, shape) -> cute.Tensor:
    """Per-thread (row, col) coordinates aligned with a tiled copy's register
    fragments (`tmem_reg_frag` / `load_t2r`): the register-side partition of
    an identity tensor over `shape`. Deliberately partition_D — partition_S of
    a TMEM tiled copy keeps whole warp-addressed atom tiles instead of
    distributing elements over lanes."""
    return tiled_copy.get_slice(tidx).partition_D(cute.make_identity_tensor(shape))


def r2s_partition_from_t2r(
    tiled_copy_t2r: cute.TiledCopy,
    s: cute.Tensor,
    tidx: Int32,
    transpose: bool = False,
    position_independent=False,
) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
    """SMEM-store (r2s) side chained off a tmem-load tiled copy: the r2s copy
    inherits the t2r copy's per-thread value ownership via make_tiled_copy_D,
    so the loaded fragment can be stored (post-conversion) without a shuffle.
    By default the store atom is selected like SM100 GEMM epilogues:
    `get_smem_store_op(layout, dst_dtype, tiled_copy_t2r.value_type, tiled_copy_t2r)`,
    so the stmatrix shape follows the tmem-load atom. `transpose=True` maps to
    COL_MAJOR, otherwise ROW_MAJOR.

    `s` is the staged SMEM tile; its trailing stage mode is excluded from the
    register fragment. `position_independent=True` partitions through a
    position-independent swizzle view, matching `get_smem_store_C`.
    Returns `(tiled_copy, tRS_r, tRS_s)`; store via
    `cute.copy(tiled_copy, tRS_r, tRS_s[..., idx])`."""
    dtype = s.element_type
    layout = LayoutEnum.COL_MAJOR if const_expr(transpose) else LayoutEnum.ROW_MAJOR
    copy_atom = sm100_utils.get_smem_store_op(
        layout, dtype, tiled_copy_t2r.value_type, tiled_copy_t2r
    )
    tiled_copy = cute.make_tiled_copy_D(copy_atom, tiled_copy_t2r)
    thr_copy = tiled_copy.get_slice(tidx)
    if const_expr(not position_independent):
        tRS_s = thr_copy.partition_D(s)
    else:
        tRS_s = partition_D_position_independent(thr_copy, s)
    rank = cute.rank(tRS_s.shape)
    frag_shape = tuple(tRS_s.shape[i] for i in range(rank - 1))
    tRS_r = cute.make_rmem_tensor(frag_shape, dtype)
    return tiled_copy, tRS_r, tRS_s


def s2r_partition_from_t2r(
    tiled_copy_t2r: cute.TiledCopy,
    s: cute.Tensor,
    tidx: Int32,
    r_layout: cute.Layout,
    copy_atom: Optional[cute.CopyAtom] = None,
    transpose: bool = False,
    position_independent=False,
) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor, cute.Tensor]:
    """SMEM-load (s2r) counterpart of `r2s_partition_from_t2r` (ldmatrix vs
    stmatrix), for reading an epilogue input that was TMA-staged into an
    epi-tile SMEM buffer (e.g. C in gemm, z in ssd) into registers
    element-aligned with the t2r fragments. The register fragment is
    allocated with `r_layout` (pass the r2s fragment's layout) so its linear
    element order matches the t2r/r2s fragments; `tSR_r` is its retiled view
    for the collective copy. Per-warp SMEM footprints of this load and the
    chained r2s store coincide, so reusing one buffer for input then output
    is warp-local (no inter-warp hazard).

    `position_independent=True` partitions through a position-independent
    swizzle view, matching `get_smem_load_C`.

    Returns `(tiled_copy, tRS_r, tSR_r, tSR_s)`; load via
    `cute.copy(tiled_copy, tSR_s[..., idx], tSR_r)` then read `tRS_r`."""
    dtype = s.element_type
    if const_expr(copy_atom is None):
        copy_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=transpose, num_matrices=4), dtype
        )
    tiled_copy = cute.make_tiled_copy_D(copy_atom, tiled_copy_t2r)
    thr_copy = tiled_copy.get_slice(tidx)
    if const_expr(not position_independent):
        tSR_s = thr_copy.partition_S(s)
    else:
        tSR_s = partition_S_position_independent(thr_copy, s)
    tRS_r = cute.make_rmem_tensor(r_layout, dtype)
    tSR_r = tiled_copy.retile(tRS_r)
    return tiled_copy, tRS_r, tSR_r, tSR_s


def tma_producer_copy_fn(copy: Callable, pipeline: cutlass.pipeline.PipelineAsync):
    def copy_fn(src_idx, producer_state: cutlass.pipeline.PipelineState, **new_kwargs):
        copy(
            src_idx=src_idx,
            dst_idx=producer_state.index,
            tma_bar_ptr=pipeline.producer_get_barrier(producer_state),
            **new_kwargs,
        )

    return copy_fn


def chain_tma_producer_copy_fns(copy_fns: Sequence[Optional[Callable]]):
    if not any(fn is not None for fn in copy_fns):
        return None

    def copy_fn(src_idx, producer_state: cutlass.pipeline.PipelineState, **new_kwargs):
        for fn in copy_fns:
            if const_expr(fn is not None):
                fn(src_idx=src_idx, producer_state=producer_state, **new_kwargs)

    return copy_fn


@cute.jit
def gather_m_get_copy_fn(
    thr_copy_A: cute.ThrCopy,
    mA: cute.Tensor,  # (whatever, K)
    sA: cute.Tensor,  # (tile_M, tile_K, STAGE)
    gsAIdx: cute.Tensor,  # (tile_M), either gmem or smem
    limit_m: Int32,
    limit_k: Int32,
) -> Callable:
    tile_M, tile_K = cute.size(sA, mode=[0]), cute.size(sA, mode=[1])
    tAsA = partition_D_position_independent(thr_copy_A, sA)
    # k-major
    assert tAsA.shape[2] == 1
    tAsA = cute.group_modes(cute.slice_(tAsA, (None, None, 0, None)), 0, 2)

    is_even_m_smem = tile_M % thr_copy_A.tiler_mn[0].shape == 0
    if const_expr(not is_even_m_smem):
        limit_m = min(limit_m, tile_M)
    elems_per_load = cute.size(tAsA.shape[0][0])
    cA = cute.make_identity_tensor((tile_M, tile_K))
    tAcA = thr_copy_A.partition_S(cA)
    t0AcA = thr_copy_A.get_slice(0).partition_S(cA)
    # Instead of comparing tAcA to limit_m, we instead compare t0AcA to limit_m - tAcA[0][0]
    # since we know that tAcA[m][0] = t0AcA[m][0] + tAcA[0][0].
    # This is so that when we do the comparison, t0AcA is known at compile time.
    is_full_tile_m = limit_m >= tile_M
    limit_m = limit_m - tAcA[0][0]
    limit_k = limit_k - tAcA[0][1]
    # Read and cache indices for A
    rows_per_thread = const_expr(cute.size(tAcA.shape, mode=[1]))
    cols_per_thread = const_expr(cute.size(tAcA.shape, mode=[2]))
    tApA_m = cute.make_rmem_tensor(rows_per_thread, Boolean)
    tApA_tile_m = cute.make_rmem_tensor(rows_per_thread, Boolean)
    for m in cutlass.range(rows_per_thread, unroll_full=True):
        tApA_m[m] = t0AcA[0, m, 0][0] < limit_m
        tApA_tile_m[m] = t0AcA[0, m, 0][0] < tile_M - tAcA[0][0]
    m_idx = cute.make_rmem_tensor(rows_per_thread, Int32)
    for m in cutlass.range(rows_per_thread, unroll_full=True):
        row_idx = tAcA[0, m, 0][0]
        if tApA_m[m]:
            m_idx[m] = gsAIdx[row_idx]
        else:
            # Safe address for the predicated-off copy below (cp.async
            # zero-fills); the row itself is never loaded.
            m_idx[m] = 0

    mA_k = cute.logical_divide(mA, (None, tile_K))

    def copy_fn(src_idx, dst_idx, pred: cutlass.Constexpr[bool] = False):
        tApA_k = None
        if const_expr(pred):
            tApA_k = cute.make_rmem_tensor(cols_per_thread, Boolean)
            limit_k_cur = limit_k - src_idx * tile_K
            for k in cutlass.range(cols_per_thread, unroll_full=True):
                tApA_k[k] = t0AcA[0, 0, k][1] < limit_k_cur
        mA_cur = mA_k[None, (None, src_idx)]
        # There's only 1 load per row
        assert cute.size(tAcA.shape, mode=[2]) == 1
        ki = tAcA[0, 0, 0][1] // elems_per_load
        # Full tiles keep the unpredicated copy (predicated cp.async costs
        # ~1% on SM120 gather); ragged tiles predicate on row validity so
        # cp.async zero-fills OOB rows (the M-fold sink contract) instead of
        # loading row 0 or leaving stale smem. Partition rows past tile_M
        # (uneven tiler) are skipped — their smem slice may alias a valid row.
        pred_k = tApA_k[0] if const_expr(pred) else Boolean(True)
        if is_full_tile_m:
            for m in cutlass.range_constexpr(tAcA.shape[1]):
                mA_row = cute.tiled_divide(
                    cute.append_ones(mA_cur[m_idx[m], None], up_to_rank=2), (elems_per_load, 1)
                )[None, None, 0]
                if const_expr(is_even_m_smem) or tApA_tile_m[m]:
                    cute.copy(thr_copy_A, mA_row[None, ki], tAsA[(None, m), dst_idx], pred=tApA_k)
        else:
            for m in cutlass.range_constexpr(tAcA.shape[1]):
                mA_row = cute.tiled_divide(
                    cute.append_ones(mA_cur[m_idx[m], None], up_to_rank=2), (elems_per_load, 1)
                )[None, None, 0]
                if const_expr(is_even_m_smem) or tApA_tile_m[m]:
                    pred_mk = cute.make_rmem_tensor(cols_per_thread, Boolean)
                    for k in cutlass.range(cols_per_thread, unroll_full=True):
                        pred_mk[k] = tApA_m[m] & pred_k
                    cute.copy(thr_copy_A, mA_row[None, ki], tAsA[(None, m), dst_idx], pred=pred_mk)

    return copy_fn


@cute.jit
def gather_k_get_copy_fn(
    thr_copy_A: cute.ThrCopy,
    mA: cute.Tensor,  # (tile_M, whatever)
    sA: cute.Tensor,  # (tile_M, tile_K, STAGE)
    gsAIdx: cute.Tensor,  # (tile_K, RestK), either gmem or smem
    limit_m: Int32,
    limit_k: Int32,
) -> Callable:
    gAIdx, sAIdx = None, None
    if const_expr(gsAIdx.memspace == cutlass.AddressSpace.gmem):
        gAIdx = gsAIdx
    else:
        assert gsAIdx.memspace == cutlass.AddressSpace.smem
        sAIdx = gsAIdx
    tile_shape_mk = (cute.size(sA, mode=[0]), cute.size(sA, mode=[1]))
    # (atom_v, CPY_M, 1, STAGE)
    tAsA = thr_copy_A.partition_D(sA)
    # m-major
    tAsA = cute.group_modes(tAsA, 0, 3)

    is_even_m_smem = tile_shape_mk[0] % thr_copy_A.tiler_mn[0].shape == 0
    if const_expr(not is_even_m_smem):
        limit_m = min(limit_m, tile_shape_mk[0])
    elems_per_load = cute.size(tAsA.shape[0][0])
    cA = cute.make_identity_tensor(tile_shape_mk)
    tAcA = thr_copy_A.partition_S(cA)
    t0AcA = thr_copy_A.get_slice(0).partition_S(cA)
    # Instead of comparing tAcA to limit_m, we instead compare t0AcA to limit_m - tAcA[0][0]
    # since we know that tAcA[m][0] = t0AcA[m][0] + tAcA[0][0].
    # This is so that when we do the comparison, t0AcA is known at compile time.
    is_full_tile_m = limit_m >= tile_shape_mk[0]
    limit_m = limit_m - tAcA[0][0]
    limit_k = limit_k - tAcA[0][1]
    # Read and cache indices for A
    rows_per_thread = const_expr(cute.size(tAcA.shape, mode=[1]))
    cols_per_thread = const_expr(cute.size(tAcA.shape, mode=[2]))
    tApA_m = cute.make_rmem_tensor(rows_per_thread, Boolean)
    tApA_tile_m = cute.make_rmem_tensor(rows_per_thread, Boolean)
    for m in cutlass.range(rows_per_thread, unroll_full=True):
        tApA_m[m] = t0AcA[0, m, 0][0] < limit_m
        tApA_tile_m[m] = t0AcA[0, m, 0][0] < tile_shape_mk[0] - tAcA[0][0]
    threads_per_col = const_expr(thr_copy_A.tiler_mn[0].shape // elems_per_load)
    # This is very convoluted but idk a better way
    # for tile_M=128, flat_divide gives (8, 16, K),
    # then logical_divide gives ((8, 1), (8, 2), K).
    tidx = thr_copy_A.thr_idx
    tAmA = cute.logical_divide(
        cute.flat_divide(mA, (elems_per_load,)), (elems_per_load, threads_per_col)
    )[None, (Int32(Uint32(tidx) % threads_per_col), None), None]  # ((8, 1), 2, K)

    def prefetch_from_gmem_fn(src_idx, pred: bool = False) -> Tuple[cute.Tensor, cute.Tensor]:
        # Prefetch mAIdx early, even before smem is free
        tApA_k = None
        if const_expr(pred):
            tApA_k = cute.make_rmem_tensor(cols_per_thread, Boolean)
            limit_k_cur = limit_k - src_idx * tile_shape_mk[1]
            for k in cutlass.range(cols_per_thread, unroll_full=True):
                tApA_k[k] = t0AcA[0, 0, k][1] < limit_k_cur
        gAIdx_cur = gAIdx[None, src_idx]
        k_idx = cute.make_rmem_tensor(cols_per_thread, Int32)
        for k in cutlass.range(cols_per_thread):
            col_idx = tAcA[0, 0, k][1]
            if const_expr(not pred):
                k_idx[k] = gAIdx_cur[col_idx]
            else:
                if tApA_k[k]:
                    k_idx[k] = gAIdx_cur[col_idx]
                else:
                    k_idx[k] = -1
        return k_idx, tApA_k

    def prefetch_from_smem_fn(
        a_prefetch_pipeline, src_idx, dst_idx, a_prefetch_consumer_state, pred: bool = False
    ) -> Tuple[cute.Tensor, cute.Tensor]:
        tApA_k = None
        if const_expr(pred):
            tApA_k = cute.make_rmem_tensor(cols_per_thread, Boolean)
            limit_k_cur = limit_k - src_idx * tile_shape_mk[1]
            for k in cutlass.range(cols_per_thread, unroll_full=True):
                tApA_k[k] = t0AcA[0, 0, k][1] < limit_k_cur
        a_prefetch_pipeline.consumer_wait(a_prefetch_consumer_state)
        sAIdx_cur = sAIdx[None, dst_idx]
        k_idx = cute.make_rmem_tensor(cols_per_thread, Int32)
        for k in cutlass.range(cols_per_thread):
            col_idx = tAcA[0, 0, k][1]
            k_idx[k] = sAIdx_cur[col_idx]
        a_prefetch_pipeline.consumer_release(a_prefetch_consumer_state)
        return k_idx, tApA_k

    def copy_fn(
        src_idx, dst_idx, k_idx_tApA_k: Tuple[cute.Tensor, cute.Tensor], pred: bool = False
    ):
        k_idx, tApA_k = k_idx_tApA_k
        tApA_k_pred = (
            cute.prepend_ones(tApA_k, up_to_rank=2) if const_expr(pred) else None
        )  # (1, cols_per_thread)
        # Full tiles keep the base copy (k-predicate only); ragged tiles
        # also predicate on M validity so cp.async zero-fills fully-OOB M
        # chunks instead of leaving stale smem (see gather_m_get_copy_fn).
        # Partition rows past tile_M are skipped (smem may alias).
        pred_ks = [
            tApA_k[k] if const_expr(pred) else Boolean(True)
            for k in range(const_expr(cute.size(tAcA.shape, mode=[2])))
        ]
        pred_full_ks = [
            tApA_k_pred[None, k] if const_expr(pred) else None
            for k in range(const_expr(cute.size(tAcA.shape, mode=[2])))
        ]
        if is_full_tile_m:
            for k in cutlass.range_constexpr(tAcA.shape[2]):
                for m in cutlass.range_constexpr(tAcA.shape[1]):
                    if const_expr(is_even_m_smem) or tApA_tile_m[m]:
                        cute.copy(
                            thr_copy_A,
                            tAmA[None, m, k_idx[k]],
                            tAsA[(None, m, k), dst_idx],
                            pred=pred_full_ks[k],
                        )
        else:
            for k in cutlass.range_constexpr(tAcA.shape[2]):
                for m in cutlass.range_constexpr(tAcA.shape[1]):
                    if const_expr(is_even_m_smem) or tApA_tile_m[m]:
                        pred_mk = cute.make_rmem_tensor(1, Boolean)
                        pred_mk[0] = tApA_m[m] & pred_ks[k]
                        cute.copy(
                            thr_copy_A,
                            tAmA[None, m, k_idx[k]],
                            tAsA[(None, m, k), dst_idx],
                            pred=cute.prepend_ones(pred_mk, up_to_rank=2),
                        )

    return copy_fn, prefetch_from_gmem_fn if const_expr(
        gAIdx is not None
    ) else prefetch_from_smem_fn


@cute.jit
def gather_m_get_tma_copy_fn(
    tma_atom: cute.CopyAtom,
    mA: cute.Tensor,  # TMA coord tensor (total_m, K)
    sA: cute.Tensor,  # ((4, tile_M/4), (atom_K, k_atoms), STAGE) — pointer-swizzled
    sAIdx: cute.Tensor,  # (tile_M,) — OOB rows pre-filled with -1 by prefetch warp
    warp_idx: Int32,
    num_warps: int,
) -> Callable:
    tile_M = cute.size(sAIdx, mode=[0])
    tile_K = cute.size(sA[None, None, 0]) // tile_M
    atom_K = (
        cute.size(sA.shape[1][0])
        if const_expr(isinstance(sA.shape[1], tuple))
        else cute.size(sA.shape[1])
    )
    k_atoms = tile_K // atom_K
    assert tile_M % 4 == 0 and tile_K % atom_K == 0

    copy_AIdx_s2r = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128),
        cute.make_layout(num_warps),  # thr_layout
        cute.make_layout(4),  # val_layout
    )
    warp_idx = cute.arch.make_warp_uniform(warp_idx)
    warp_copy_AIdx_s2r = copy_AIdx_s2r.get_slice(warp_idx)
    tSR_sAIdx = warp_copy_AIdx_s2r.partition_S(sAIdx)
    tSR_rAIdx = load_s2r(tSR_sAIdx)  # ((4, 1), m_per_warp), compact stride ((1, 4), 4)
    m_per_warp = cute.size(tSR_rAIdx, mode=[1])

    # Partition sA into single-instruction (4, atom_K) sub-tiles and pair with
    # the warp's RMEM index broadcast view via CopyBulkTensor2DGather4G2SOp.
    sA_4 = cute.group_modes(cute.zipped_divide(sA, (4, atom_K, 1))[(None, None, 0), None], 0, 2)
    gA_4 = cute.zipped_divide(mA, (4, atom_K))
    rI_4 = cute.make_tensor(
        tSR_rAIdx.iterator,
        cute.make_layout(((4, atom_K), m_per_warp), stride=((1, 0), 4)),
    )
    tAsA, tAgA, tArI = cpasync.tma_partition(tma_atom, 0, cute.make_layout(1), sA_4, [gA_4, rI_4])

    def copy_fn(src_idx, dst_idx, tma_bar_ptr: cute.Pointer):
        for m in cutlass.range(m_per_warp, unroll_full=True):
            smem_m = warp_idx + m * num_warps
            for k_a in cutlass.range(k_atoms, unroll_full=True):
                cute.copy(
                    tma_atom,
                    [tAgA[None, (0, src_idx * k_atoms + k_a)], tArI[None, m]],
                    tAsA[None, (smem_m, k_a, dst_idx)],
                    tma_bar_ptr=tma_bar_ptr,
                )

    return copy_fn


@cute.jit
def gather_k_get_tma_copy_fn(
    tma_atom: cute.CopyAtom,
    mA: cute.Tensor,  # TMA coord tensor sliced to (tile_M, total_k)
    sA: cute.Tensor,  # ((atom_M, m_atoms), (4, tile_K/4), STAGE) — pointer-swizzled
    sAIdx: cute.Tensor,  # (tile_K, a_prefetch_stage) — K indices in smem
    warp_idx: Int32,
    num_warps: int,
    limit_k: Int32,
) -> Tuple[Callable, Callable]:
    """Build a copy function for TMA gather4 in K dimension (M-major A).

    Each gather4 instruction loads 4 K-columns × atom_M contiguous M-elements.
    K indices come from sAIdx (prefetched to smem by the prefetch warp).
    """
    tile_K = cute.size(sAIdx, mode=[0])
    tile_M = cute.size(sA, mode=[0])
    atom_M = (
        cute.size(sA.shape[0][0])
        if const_expr(isinstance(sA.shape[0], tuple))
        else cute.size(sA.shape[0])
    )
    m_atoms = tile_M // atom_M
    assert tile_K % 4 == 0 and tile_M % atom_M == 0

    # Tiled copy for loading K indices from smem to registers (4 per vector, across warps)
    copy_AIdx_s2r = cute.make_tiled_copy_tv(
        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128),
        cute.make_layout(num_warps),  # thr_layout
        cute.make_layout(4),  # val_layout — 4 K indices per gather4
    )
    warp_idx = cute.arch.make_warp_uniform(warp_idx)
    warp_copy_AIdx_s2r = copy_AIdx_s2r.get_slice(warp_idx)
    tSR_sAIdx = warp_copy_AIdx_s2r.partition_S(sAIdx)
    tSR_cAIdx = warp_copy_AIdx_s2r.partition_S(cute.make_identity_tensor(tile_K))
    sA_4 = cute.group_modes(cute.zipped_divide(sA, (atom_M, 4, 1))[(None, None, 0), None], 0, 2)
    gA_4 = cute.zipped_divide(mA, (atom_M, 4))

    def prefetch_from_smem_fn(
        a_prefetch_pipeline,
        src_idx,
        dst_idx,
        a_prefetch_consumer_state,
    ) -> cute.Tensor:
        a_prefetch_pipeline.consumer_wait(a_prefetch_consumer_state)
        tSR_rAIdx = load_s2r(tSR_sAIdx[None, None, dst_idx])
        a_prefetch_pipeline.consumer_release(a_prefetch_consumer_state)
        # OOB K columns (past limit_k on the ragged last k-tile) must read as zero,
        # not col 0 of A (the prefetched index there is zero-filled by cp.async, so
        # NaN/Inf in A[:, 0] would poison 0 * Inf); clamp to -1 (hardware zero-fill).
        k_limit_cur = limit_k - src_idx * tile_K
        if k_limit_cur < tile_K:
            k_per_warp = cute.size(tSR_rAIdx, mode=[1])
            for k in cutlass.range(k_per_warp, unroll_full=True):
                for v in range(4):
                    tSR_rAIdx[v, k] = Int32(
                        cutlass.select_(tSR_cAIdx[v, k] < k_limit_cur, tSR_rAIdx[v, k], Int32(-1))
                    )
        return tSR_rAIdx

    def copy_fn(src_idx, dst_idx, tSR_rAIdx, tma_bar_ptr: cute.Pointer):
        k_per_warp = cute.size(tSR_rAIdx, mode=[1])
        rI_4 = cute.make_tensor(
            tSR_rAIdx.iterator,
            cute.make_layout(((atom_M, 4), k_per_warp), stride=((0, 1), 4)),
        )
        tAsA, tAgA, tArI = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1), sA_4, [gA_4, rI_4]
        )
        for k in cutlass.range(k_per_warp, unroll_full=True):
            smem_k = warp_idx + k * num_warps
            for m in cutlass.range(m_atoms, unroll_full=True):
                cute.copy(
                    tma_atom,
                    [tAgA[None, (m, 0)], tArI[None, k]],
                    tAsA[None, (m, smem_k, dst_idx)],
                    tma_bar_ptr=tma_bar_ptr,
                )

    return copy_fn, prefetch_from_smem_fn


# ---------------------------------------------------------------------------
# Store helpers
# ---------------------------------------------------------------------------


@dsl_user_op
@cute.jit
def store(
    ptr: cute.Pointer,
    val,
    pred: Optional[Boolean] = None,
    cop: cutlass.Constexpr = None,
    *,
    loc=None,
    ip=None,
):
    """Store a scalar value via cute.arch.store.

    ptr:  cute.Pointer (any address space).
    val:  DSL Numeric value.
    pred: None → unconditional.  DSL Boolean → skipped when pred == 0.
    cop:  Cache operator — "wb" (default), "cg", "cs" (streaming), "wt".
    """
    if const_expr(pred is None):
        cute.arch.store(ptr.llvm_ptr, type(val)(val), cop=cop, loc=loc, ip=ip)
    else:
        if pred:
            cute.arch.store(ptr.llvm_ptr, type(val)(val), cop=cop, loc=loc, ip=ip)


@dsl_user_op
@cute.jit
def store_v2(
    ptr: cute.Pointer,
    v0,
    v1,
    pred: Optional[Boolean] = None,
    cop: cutlass.Constexpr = None,
    *,
    loc=None,
    ip=None,
):
    """Vectorized store of 2 elements via cute.arch.store.

    Packs v0, v1 into an MLIR <2 x T> vector.
    ptr:  cute.Pointer (any address space, must be aligned for vector width).
    cop:  Cache operator — "wb" (default), "cg", "cs" (streaming), "wt".
    """
    vec = make_vector(type(v0), v0, v1, loc=loc, ip=ip)
    if const_expr(pred is None):
        cute.arch.store(ptr.llvm_ptr, vec, cop=cop, loc=loc, ip=ip)
    else:
        if pred:
            cute.arch.store(ptr.llvm_ptr, vec, cop=cop, loc=loc, ip=ip)


@dsl_user_op
@cute.jit
def store_v4(
    ptr: cute.Pointer,
    v0,
    v1,
    v2,
    v3,
    pred: Optional[Boolean] = None,
    cop: cutlass.Constexpr = None,
    *,
    loc=None,
    ip=None,
):
    """Vectorized store of 4 elements via cute.arch.store.

    Packs v0–v3 into an MLIR <4 x T> vector.
    ptr:  cute.Pointer (any address space, must be aligned for vector width).
    cop:  Cache operator — "wb" (default), "cg", "cs" (streaming), "wt".
    """
    vec = make_vector(type(v0), v0, v1, v2, v3, loc=loc, ip=ip)
    if const_expr(pred is None):
        cute.arch.store(ptr.llvm_ptr, vec, cop=cop, loc=loc, ip=ip)
    else:
        if pred:
            cute.arch.store(ptr.llvm_ptr, vec, cop=cop, loc=loc, ip=ip)
