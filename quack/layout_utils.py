# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.


import cutlass
import cutlass.cute as cute

from cutlass import Int32, const_expr


def transpose_view(a: cute.Tensor) -> cute.Tensor:
    """Transpose the first two dimensions of a tensor on smem."""
    shape = (a.shape[1], a.shape[0], *a.shape[2:])
    order = (1, 0, *range(2, cute.rank(a)))
    return cute.composition(a, cute.make_ordered_layout(shape, order=order))


def select(a: cute.Tensor, mode: list[int]) -> cute.Tensor:
    return cute.make_tensor(a.iterator, cute.select(a.layout, mode))


def concat_to_interleave(a: cute.Tensor, dim: int) -> cute.Tensor:
    """Reshape a concat [first_half; second_half] layout to interleaved along `dim`.

    Splits dimension `dim` (size 2N) into hierarchical (2, N) so that elements
    from the first half and second half alternate: [first_0, second_0, first_1, ...].
    Used to convert gated MLP weight layout from concat [gate; up] to interleaved.
    """
    half = cute.size(a, mode=[dim]) // 2
    shape = (*a.shape[:dim], (2, half), *a.shape[dim + 1 :])
    stride = (*a.stride[:dim], (half * a.stride[dim], a.stride[dim]), *a.stride[dim + 1 :])
    return cute.make_tensor(a.iterator, cute.make_layout(shape, stride=stride))


def expand(a: cute.Tensor, dim: int, size: Int32 | int) -> cute.Tensor:
    shape = (*a.shape[:dim], size, *a.shape[dim:])
    stride = (*a.layout.stride[:dim], 0, *a.layout.stride[dim:])
    return cute.make_tensor(a.iterator, cute.make_layout(shape, stride=stride))


@cute.jit
def permute_gated_Cregs(t: cute.Tensor) -> None:
    """Swap ``(q0 <-> n1)`` within each quad via ``SHFL.BFLY(1)`` so every lane
    holds two N-adjacent elements per row (matching :func:`make_gated_r2s_tiled_copy`).

    - 16-bit (``bf16``/``fp16``): 1 ``SHFL.BFLY(1)`` + 2 ``PRMT`` per 4 elements (``STS.32``).
    - 8-bit (``fp8``): all 4 bytes fit in one 32-bit word -> 1 ``SHFL.BFLY(1)`` + 1 ``PRMT``
      and 0 ``SEL`` per 4 elements (``STS.16``).
    - 32-bit (pre-convert ``f32`` for sub-byte ``fp4``): 2 ``SHFL.BFLY(1)`` per 4 elements.
    """
    width = const_expr(t.element_type.width)
    assert width in (8, 16, 32), f"Expected 8-, 16-, or 32-bit tensor, got {t.element_type}"
    assert cute.size(t.shape) % 4 == 0, "Tensor size must be a multiple of 4"
    odd = (cute.arch.lane_idx() & 1) != 0

    if const_expr(width == 16):
        t_u32 = cute.recast_tensor(t, Int32)
        sel0 = Int32(0x1054) if odd else Int32(0x5410)
        sel1 = Int32(0x3276) if odd else Int32(0x7632)
        for i in cutlass.range(cute.size(t_u32.shape) // 2, unroll_full=True):
            upper, lower = t_u32[i * 2 + 0], t_u32[i * 2 + 1]
            send = upper if odd else lower
            keep = lower if odd else upper
            recv = cute.arch.shuffle_sync_bfly(send, offset=1)
            t_u32[i * 2 + 0] = cute.arch.prmt(keep, recv, sel0)
            t_u32[i * 2 + 1] = cute.arch.prmt(keep, recv, sel1)
    elif const_expr(width == 8):
        t_u32 = cute.recast_tensor(t, Int32)
        sel = Int32(0x3726) if odd else Int32(0x5140)
        for i in cutlass.range(cute.size(t_u32.shape), unroll_full=True):
            w = t_u32[i]
            other = cute.arch.shuffle_sync_bfly(w, offset=1)
            t_u32[i] = cute.arch.prmt(w, other, sel)
    else:
        for i in cutlass.range(cute.size(t.shape) // 4, unroll_full=True):
            v0, v1, v2, v3 = t[i * 4 + 0], t[i * 4 + 1], t[i * 4 + 2], t[i * 4 + 3]
            send0 = v0 if odd else v2
            keep0 = v2 if odd else v0
            send1 = v1 if odd else v3
            keep1 = v3 if odd else v1
            recv0 = cute.arch.shuffle_sync_bfly(send0, offset=1)
            recv1 = cute.arch.shuffle_sync_bfly(send1, offset=1)
            t[i * 4 + 0] = recv0 if odd else keep0
            t[i * 4 + 1] = keep0 if odd else recv0
            t[i * 4 + 2] = recv1 if odd else keep1
            t[i * 4 + 3] = keep1 if odd else recv1


def make_gated_r2s_tiled_copy(tiled_copy_r2s: cute.TiledCopy, dtype) -> cute.TiledCopy:
    """Build the N-halved, post-shuffle ``CopyUniversalOp`` ``TiledCopy`` for
    SM90/SM120 gated auxiliary stores directly from D's ``tiled_copy_r2s``.

    Drops the innermost ``2:1`` acc-pair mode from ``tiler_n`` (halving the
    remaining strides) and swaps ``q0`` (lane bit 0) with ``n1`` (second 4-col
    half) in the TV layout to match :func:`permute_gated_Cregs`. Preserves any
    non-contiguous warp-N stride in ``tiler_n`` (e.g. SM120 ``mma_n_warp_run=32``
    or SM90 split-N warpgroups) and issues ``STS.32`` / ``STS.16`` / ``STS.8``
    for 16-/8-/4-bit N-major outputs.
    """
    tiler_m, tiler_n = tiled_copy_r2s.tiler_mn
    src_tv = tiled_copy_r2s.layout_src_tv_tiled

    flat_n = cute.flatten(tiler_n)
    shapes_n, strides_n = [], []
    dropped = False
    for i in range(cute.rank(flat_n)):
        sh, st = flat_n[i].shape, flat_n[i].stride
        if not dropped and sh == 2 and st == 1:
            dropped = True
            continue
        assert st % 2 == 0, f"expected even stride in tiler_n, got {tiler_n}"
        shapes_n.append(sh)
        strides_n.append(st // 2)
    assert dropped, f"expected 2:1 pair mode in tiler_n, got {tiler_n}"
    tiler_mn_half = (tiler_m, cute.make_layout(tuple(shapes_n), stride=tuple(strides_n)))

    M = cute.size(tiler_m)
    flat_t = cute.flatten(src_tv[0])
    assert flat_t[0].shape == 4 and flat_t[0].stride == M, f"unexpected src_tv T: {src_tv[0]}"
    assert flat_t[1].shape == M // 2 and flat_t[1].stride == 1, f"unexpected src_tv T: {src_tv[0]}"
    atom_n = 1
    extra_t_shapes, extra_t_strides = [], []
    for i in range(2, cute.rank(flat_t)):
        atom_n *= flat_t[i].shape
        extra_t_shapes.append(flat_t[i].shape)
        extra_t_strides.append(flat_t[i].stride)

    flat_v = cute.flatten(src_tv[1])
    v_nontrivial = [
        (flat_v[i].shape, flat_v[i].stride)
        for i in range(cute.rank(flat_v))
        if flat_v[i].shape != 1
    ]
    assert v_nontrivial == [(2, 4 * atom_n * M), (2, M // 2), (2, 8 * atom_n * M)], (
        f"unexpected src_tv V for gated 1-shuffle store: {src_tv[1]}"
    )

    t_shape = (2, 2, M // 2, *extra_t_shapes)
    t_stride = (4 * atom_n * M, 2 * M, 1, *extra_t_strides)
    v_shape = (2, 2)
    v_stride = (M, M // 2)
    tv_r2s = cute.make_layout((t_shape, v_shape), stride=(t_stride, v_stride))
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=2 * dtype.width
    )
    return cute.make_tiled_copy(atom, tv_r2s, tiler_mn_half)


@cute.jit
def permute_Cregs_b32_for_stsm(t: cute.Tensor) -> None:
    """Permute and shuffle within 4 threads to change the layout from
     T0 | T1  | T2  | T3
    a b | c d | e f | g h
    to
    T0 | T1 | T2 | T3 | T0 | T1 | T2 | T3
    a  | b  | c  | d  | e  | f  | g  | h
    This is so that we can use STSM (instead of STS.64) to store C registers without bank conflict.
    """

    assert t.element_type.width == 32
    assert cute.size(t.shape) % 4 == 0, "Tensor size must be a multiple of 4 for b32 permutation"

    quad_idx = cute.arch.lane_idx() % 4
    # left_map = [0, 2, 1, 3]
    # right_map = [2, 0, 3, 1]
    # indexing isn't supported so we have to do arithmetic
    left_idx = quad_idx // 2 if quad_idx % 2 == 0 else 2 + quad_idx // 2
    right_idx = left_idx ^ 0b10

    # 1 -> 0b11111, 2 -> 0b11110, 4 -> 0b11100, 8 -> 0b11000, 16 -> 0b10000, 32 -> 0b00000
    width = 4
    mask = cute.arch.WARP_SIZE - width
    clamp = cute.arch.WARP_SIZE - 1
    mask_and_clamp = mask << 8 | clamp

    for i in cutlass.range(cute.size(t.shape) // 4, unroll_full=True):
        for r in cutlass.range(2, unroll_full=True):
            left, right = t[i * 4 + r * 2 + 0], t[i * 4 + r * 2 + 1]
            # a b | c d | e f | g h -> a b | c d | f e | h g
            left0 = left if quad_idx < 2 else right
            right0 = right if quad_idx < 2 else left
            # a b | c d | f e | h g -> a b | f d | c e | h g
            left0 = cute.arch.shuffle_sync(left0, offset=left_idx, mask_and_clamp=mask_and_clamp)
            # a b | f d | c e | h g -> a e | f b | c g | h d
            right0 = cute.arch.shuffle_sync(right0, offset=right_idx, mask_and_clamp=mask_and_clamp)
            # a e | f b | c g | h d -> a e | b f | c g | d h
            t[i * 4 + r * 2 + 0] = left0 if quad_idx % 2 == 0 else right0
            t[i * 4 + r * 2 + 1] = right0 if quad_idx % 2 == 0 else left0
        t[i * 4 + 1], t[i * 4 + 2] = t[i * 4 + 2], t[i * 4 + 1]


@cute.jit
def permute_Cregs_b32_for_ldsm(t: cute.Tensor) -> None:
    """Permute and shuffle within 4 threads to change the layout from
    T0 | T1 | T2 | T3 | T0 | T1 | T2 | T3
    a  | b  | c  | d  | e  | f  | g  | h
    to
     T0 | T1  | T2  | T3
    a b | c d | e f | g h
    This is so that we can use LDSM (instead of LDS.64) to store C registers without bank conflict.
    """

    assert t.element_type.width == 32
    assert cute.size(t.shape) % 4 == 0, "Tensor size must be a multiple of 4 for b32 permutation"

    quad_idx = cute.arch.lane_idx() % 4
    # left_map = [0, 2, 1, 3]
    # right_map = [1, 3, 0, 2]
    # indexing isn't supported so we have to do arithmetic
    left_idx = quad_idx // 2 if quad_idx % 2 == 0 else 2 + quad_idx // 2
    right_idx = left_idx ^ 0b01

    # 1 -> 0b11111, 2 -> 0b11110, 4 -> 0b11100, 8 -> 0b11000, 16 -> 0b10000, 32 -> 0b00000
    width = 4
    mask = cute.arch.WARP_SIZE - width
    clamp = cute.arch.WARP_SIZE - 1
    mask_and_clamp = mask << 8 | clamp

    # This is just the inverse of permute_Cregs_b32_for_stsm
    for i in cutlass.range(cute.size(t.shape) // 4, unroll_full=True):
        t[i * 4 + 1], t[i * 4 + 2] = t[i * 4 + 2], t[i * 4 + 1]
        for r in cutlass.range(2, unroll_full=True):
            left, right = t[i * 4 + r * 2 + 0], t[i * 4 + r * 2 + 1]
            # a e | b f | c g | d h -> a e | f b | c g | h d
            left0 = left if quad_idx % 2 == 0 else right
            right0 = right if quad_idx % 2 == 0 else left
            # a e | f b | c g | h d -> a b | f d | c e | h g
            right0 = cute.arch.shuffle_sync(right0, offset=right_idx, mask_and_clamp=mask_and_clamp)
            # a b | f d | c e | h g -> a b | c d | f e | h g
            left0 = cute.arch.shuffle_sync(left0, offset=left_idx, mask_and_clamp=mask_and_clamp)
            # a b | c d | f e | h g -> a b | c d | e f | g h
            t[i * 4 + r * 2 + 0] = left0 if quad_idx < 2 else right0
            t[i * 4 + r * 2 + 1] = right0 if quad_idx < 2 else left0


@cute.jit
def concat_layout(*layouts: cute.Layout) -> cute.Layout:
    return cute.make_layout(
        tuple(l.shape for l in layouts),
        stride=tuple(l.stride for l in layouts),
    )


def convert_layout_acc_mn(acc_layout: cute.Layout, transpose: bool = False) -> cute.Layout:
    """
    For Sm80, convert ((2, 2), MMA_M, MMA_N, ...) to ((2, MMA_M), (2, MMA_N), ...).
    For Sm90, convert ((2, 2, V), MMA_M, MMA_N, ...) to ((2, MMA_M), (2, V, MMA_N), ...).
    """
    acc_layout_col_major = cute.make_layout(acc_layout.shape)
    shape = (
        (acc_layout_col_major.shape[0][1], acc_layout_col_major.shape[1]),  # MMA_M
        (
            acc_layout_col_major.shape[0][0],
            *acc_layout_col_major.shape[0][2:],
            acc_layout_col_major.shape[2],
        ),  # MMA_N
        *acc_layout_col_major.shape[3:],
    )
    stride = (
        (acc_layout_col_major.stride[0][1], acc_layout_col_major.stride[1]),  # MMA_M
        (
            acc_layout_col_major.stride[0][0],
            *acc_layout_col_major.stride[0][2:],
            acc_layout_col_major.stride[2],
        ),  # MMA_N
        *acc_layout_col_major.stride[3:],
    )
    if const_expr(transpose):
        shape = (shape[1], shape[0], *shape[2:])
        stride = (stride[1], stride[0], *stride[2:])
    acc_layout_mn = cute.make_layout(shape, stride=stride)
    return cute.composition(acc_layout, acc_layout_mn)


def make_acc_tensor_mn_view(acc: cute.Tensor, transpose: bool = False) -> cute.Tensor:
    return cute.make_tensor(acc.iterator, convert_layout_acc_mn(acc.layout, transpose=transpose))


def reshape_acc_to_mn(acc: cute.Tensor, transpose: bool = False) -> cute.Tensor:
    return cute.make_tensor(acc.iterator, convert_layout_acc_mn(acc.layout, transpose=transpose))


@cute.jit
def convert_layout_acc_frgA(acc_layout: cute.Layout) -> cute.Layout:
    # For back to back gemm, convert layout of acc0 to gemm 1 accept layout.
    # For Sm80, as the mma instruction shape is 16x8x16, we need to convert from (4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
    # For Sm90, FP16/BF16, convert acc_layout from ((2, 2, N / 8), MMA_M, MMA_N) to ((2, 2, 2), MMA_M, (N / 16, MMA_N))
    # If N / 8 is odd, we'll convert to ((2, 2, 1), MMA_M, N / 8, MMA_N).
    # TODO: Sm90 FP8
    if const_expr(cute.rank(acc_layout.shape[0]) == 3):  # Sm90
        div = 2 if const_expr(acc_layout.shape[0][2] % 2 == 0) else 1
        l = cute.logical_divide(
            acc_layout, ((None, None, div), None, None)
        )  # ((2, 2, (2, N / 16)), MMA_M, MMA_N)
        rA_mma_view = cute.make_layout(
            (
                (l.shape[0][0], l.shape[0][1], l.shape[0][2][0]),
                l.shape[1],
                (l.shape[0][2][1], l.shape[2]),
            ),
            stride=(
                (l.stride[0][0], l.stride[0][1], l.stride[0][2][0]),
                l.stride[1],
                (l.stride[0][2][1], l.stride[2]),
            ),
        )
    else:  # Sm80
        # (4, MMA_M, MMA_N) -> (4, MMA_M, (2, MMA_N / 2))
        assert acc_layout.shape[2] % 2 == 0
        l = cute.logical_divide(acc_layout, (None, None, 2))
        rA_mma_view = cute.make_layout(
            (
                (l.shape[0][0], l.shape[0][1], l.shape[2][0]),
                l.shape[1],
                l.shape[2][1],
            ),
            stride=(
                (l.stride[0][0], l.stride[0][1], l.stride[2][0]),
                l.stride[1],
                l.stride[2][1],
            ),
        )
    return rA_mma_view


def reshape_acc_to_frgA(acc: cute.Tensor) -> cute.Tensor:
    return cute.make_tensor(acc.iterator, convert_layout_acc_frgA(acc.layout))


def convert_layout_zero_stride(
    input: cute.Tensor | cute.Layout, ref_layout: cute.Layout
) -> cute.Tensor | cute.Layout:
    """Split ``input`` into rank-2 ``(kept, folded)`` modes using ``ref_layout``'s zero strides.

    Unlike ``cute.filter_zeros(ref_layout)`` — which drops zero-stride modes from ``ref_layout``
    itself (e.g. ``(((2,2,8),1),1,1):(((0,8,0),0),0,0)`` -> ``(((1,2,1),1),1,1):(((0,8,0),0),0,0)``
    with only the 2 distinct kept slots) — this keeps both halves as a 2-D view over ``input``:
    mode 0 indexes the non-zero-stride (kept) slots, and mode 1 indexes the zero-stride (folded)
    elements belonging to each slot. Callers fold across mode 1 (``out[m, n]``) or take the
    distinct kept slots via ``out[None, 0]``.

    Example (SM100 1-CTA ``tile_m=64``, 16dp TMEM load — 2 rows x 16 cols per thread):
      * ``ref_layout = (((2, 2, 8), 1), 1, 1) : (((0, 8, 0), 0), 0, 0)``
        (middle ``2:8`` is the 2 rows; outer ``2:0`` and ``8:0`` are the 16 cols per row)
      * ``id_flat    = (2, 2, 8, 1, 1, 1) : (1, 2, 4, 0, 0, 0)``  (ref's flat-index space)
      * ``nz_idx     = (2) : (2)``  ->  ``complement(nz_idx, 32) = (2, 8) : (1, 4)``
      * For ``tRS_rD``-shaped ``input = ((8, 4), 1, 1) : ((1, 8), 0, 0)`` (same flat order):
        ``logical_divide(input, nz_idx)`` -> ``((2), (2, 8)) : ((2), (1, 4))``
        (row 0 reads flat offsets ``0,1,4,5,8,9,...``; row 1 reads ``2,3,6,7,10,11,...``)
      * For ``tDrReduce`` itself (``input = ref_layout``):
        ``logical_divide(input, nz_idx)`` -> ``((2), (2, 8)) : ((8), (0, 0))``
        (``out[None, 0]`` has layout ``((2)):((8))``, the 2 distinct row accumulators)
      * For SM100 32dp all-zero ``ref_layout = ((32, 1), 1, 1) : ((0, 0), 0, 0)``:
        ``nz_idx = 1:0``  ->  ``(1, 32) : (0, 1)`` (1 row x 32 cols).
    """
    layout = input.layout if const_expr(isinstance(input, cute.Tensor)) else input
    ref_flat = cute.flatten(ref_layout)
    assert cute.size(layout) == cute.size(ref_layout)
    assert const_expr(
        cute.flatten(layout).shape == ref_flat.shape or cute.rank(cute.coalesce(layout)) == 1
    ), "mismatched shapes require a 1D-coalesceable (compact) input layout"
    id_flat = cute.flatten(cute.make_layout(ref_layout.shape))
    nonzero = [
        i for i in range(cute.rank(ref_flat)) if ref_flat[i].stride != 0 and ref_flat[i].shape != 1
    ]
    nz_idx = (
        cute.select(id_flat, nonzero)
        if const_expr(len(nonzero) > 0)
        else cute.make_layout(1, stride=0)
    )
    return cute.logical_divide(input, nz_idx)


def mma_partition_C_vec(
    sVec: cute.Tensor, thr_mma: cute.ThrMma, expand_shape: int, is_colvec: bool
) -> cute.Tensor:
    assert cute.rank(sVec) == 2
    assert sVec.stride[0] == 1
    sVec_mma = expand(sVec, 1 if const_expr(is_colvec) else 0, expand_shape)
    tC_sVec = reshape_acc_to_mn(thr_mma.partition_C(sVec_mma))
    return tC_sVec[None, 0, None] if const_expr(is_colvec) else tC_sVec[0, None, None]


def mma_partition_A_vec(
    sVec: cute.Tensor, thr_mma: cute.ThrMma, expand_shape: int, is_colvec: bool
) -> cute.Tensor:
    assert cute.rank(sVec) == 2
    assert sVec.stride[0] == 1
    sVec_mma = expand(sVec, 1 if const_expr(is_colvec) else 0, expand_shape)
    tC_sVec = reshape_acc_to_mn(thr_mma.partition_A(sVec_mma))
    return tC_sVec[None, 0, None] if const_expr(is_colvec) else tC_sVec[0, None, None]


def copy_partition_S_vec(
    sVec: cute.Tensor, thr_copy: cute.ThrCopy, expand_shape: int, is_colvec: bool
) -> cute.Tensor:
    assert cute.rank(sVec) == 2
    assert sVec.stride[0] == 1
    sVec_thr = expand(sVec, 1 if const_expr(is_colvec) else 0, expand_shape)
    tC_sVec = reshape_acc_to_mn(thr_copy.partition_S(sVec_thr))
    return tC_sVec[None, 0, None] if const_expr(is_colvec) else tC_sVec[0, None, None]


def copy_partition_D_vec(
    sVec: cute.Tensor, thr_copy: cute.ThrCopy, expand_shape: int, is_colvec: bool
) -> cute.Tensor:
    assert cute.rank(sVec) == 2
    assert sVec.stride[0] == 1
    sVec_thr = expand(sVec, 1 if const_expr(is_colvec) else 0, expand_shape)
    tC_sVec = reshape_acc_to_mn(thr_copy.partition_D(sVec_thr))
    return tC_sVec[None, 0, None] if const_expr(is_colvec) else tC_sVec[0, None, None]


def tile_atom_to_shape_SF_strided(
    shape: cute.Shape,
    atom: cute.Layout,
    sf_strides,
) -> cute.Layout:
    """Tile the consumer's SF atom using the scale buffer's actual outer strides.

    The same 512 bytes can have different mode hierarchies for different MMA
    instructions. Preserve the chosen atom; blocked_product scales the outer
    strides by its cosize, so supply them in units of atoms, not elements.

    Args:
        shape: Logical matrix shape `(mn, k[, l])` including any ragged padding.
        atom: Two-mode scale layout, including the stride-zero vector broadcast.
        sf_strides: Strides of the `(L, rmn, rk, 32, 4, 4)` scale tensor.
            Only `sf_strides[0..2]` are used: `sf_strides[1]` as the rmn
            stride, `sf_strides[2]` as the rk stride, and `sf_strides[0]` as
            the L stride (only for rank-3 `shape`).
    """
    rmn = cute.ceil_div(shape[0], cute.size(atom, mode=[0]))
    rk = cute.ceil_div(shape[1], cute.size(atom, mode=[1]))
    size = cute.cosize(atom)
    outer = cute.make_layout((rmn, rk), stride=(sf_strides[1] // size, sf_strides[2] // size))
    sf_layout = cute.blocked_product(atom, outer)
    if const_expr(len(shape) == 3):
        sf_layout = cute.append(sf_layout, cute.make_layout(shape[2], stride=sf_strides[0]))
    return sf_layout
