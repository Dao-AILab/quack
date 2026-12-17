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
    """Permute post-gate register fragments so every lane holds contiguous N
    columns per row (matching :func:`make_gated_r2s_tiled_copy`).

    - 16-bit (``bf16``/``fp16``): 1-round ``(q0 <-> n1)`` swap via 1 ``SHFL.BFLY(1)`` +
      2 ``PRMT`` per 4 elements (2 contiguous cols/lane -> conflict-free ``STS.32``).
    - 8-bit (``fp8``), even ``n_rep``: 2-round butterfly over 2 N-reps (8 elements = 2 u32)
      via ``SHFL.BFLY(2)`` then ``SHFL.BFLY(1)`` + 2 ``SEL`` + 4 ``PRMT`` (4 contiguous
      cols/lane -> conflict-free ``STS.32``, down from 10 ALU ops via hoisted ``PRMT``
      selectors and ``offset=2`` first on whole u32 words).
    - 8-bit (``fp8``), odd ``n_rep``: 1-round ``SHFL.BFLY(1)`` + 1 ``PRMT`` per 4 bytes
      (2 contiguous cols/lane -> ``STS.16``).
    - 32-bit (pre-convert ``f32`` for sub-byte ``fp4``): 2 ``SHFL.BFLY(1)`` per 4 elements.
    """
    width = const_expr(t.element_type.width)
    assert width in (8, 16, 32), f"Expected 8-, 16-, or 32-bit tensor, got {t.element_type}"
    assert cute.size(t.shape) % 4 == 0, "Tensor size must be a multiple of 4"
    lane = cute.arch.lane_idx()
    odd = (lane & 1) != 0

    # Within each 4-lane quad (lane = 4*r + q, q in 0..3), one post-gate 16x8 block
    # holds 4 elements per lane in flat order [(r, q), (r+8, q), (r, q+4), (r+8, q+4)]:
    #   q=0: {c0, c4}   q=1: {c1, c5}   q=2: {c2, c6}   q=3: {c3, c7}
    # No two columns in a lane are adjacent (stride 4 in N).
    if const_expr(width == 16):
        # Pack two rows of one col per u32: upper=[(r,q),(r+8,q)], lower=[(r,q+4),(r+8,q+4)].
        # Swap q0 <-> n1 via SHFL.BFLY(1) (q=0<->1, q=2<->3), then PRMT rows apart:
        #   q=0: keep=c0, recv=c1 -> [(r,c0),(r,c1)], [(r+8,c0),(r+8,c1)]  (0x5410 / 0x7632)
        #   q=1: keep=c5, recv=c4 -> [(r,c4),(r,c5)], [(r+8,c4),(r+8,c5)]  (0x1054 / 0x3276)
        #   q=2: (c2, c3),  q=3: (c6, c7).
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
    elif const_expr(
        width == 8
        and cute.rank(t.shape) == 3
        and cute.size(t.shape[0]) == 4
        and cute.size(t.shape[2]) % 2 == 0
    ):
        # 2-round butterfly over two N-reps (8 fp8 bytes = 2 u32 words per lane).
        # Let pk = [(r, c_k), (r+8, c_k)] (16-bit pair keeping both rows together so
        # each 32-bit SHFL transfers 2 cols x 2 rows = 4 useful bytes).
        # Input per lane (denoting cols of N-rep 0 as 0..7 and N-rep 1 as 8..15;
        # on SM120 run=16 N-rep 1 is +16 instead of +8, same byte moves):
        #   u0 = (p0, p1) = [q, q+4],   u1 = (p2, p3) = [q+8, q+12]
        # Notice m_rep is inner to n_rep in t, so t_u32 is indexed 2D as (m_rep, n_rep).
        m_rep = const_expr(cute.size(t.shape[1]))
        n_rep = const_expr(cute.size(t.shape[2]))
        t_u32 = cute.make_tensor(
            cute.recast_ptr(t.iterator, dtype=Int32), cute.make_layout((m_rep, n_rep))
        )
        q1 = (lane & 2) != 0
        # Round 1 (SHFL.BFLY(2), q=0<->2 and q=1<->3) swaps whole u32 words (u0 <-> u1)
        # using 2 SEL (0 PRMT): q=0,1 keep N-rep 0; q=2,3 keep N-rep 1:
        #   q=0: keep1=[0,4]  recv1=[2,6]     q=1: keep1=[1,5]  recv1=[3,7]
        #   q=2: keep1=[10,14] recv1=[8,12]   q=3: keep1=[11,15] recv1=[9,13]
        # Round 2 prep (2 PRMT with hoisted selectors) splits each 8-col group into
        # low-4 vs high-4 pairs:
        #   q=0: keep2=[0,2]   send2=[4,6]    (0x5410 / 0x7632)
        #   q=1: keep2=[5,7]   send2=[1,3]    (0x7632 / 0x5410)
        #   q=2: keep2=[8,10]  send2=[12,14]  (0x1054 / 0x3276)
        #   q=3: keep2=[13,15] send2=[9,11]   (0x3276 / 0x1054)
        sel_a = Int32(0x1054) if q1 else Int32(0x5410)
        sel_b = Int32(0x3276) if q1 else Int32(0x7632)
        sel_k2 = sel_b if odd else sel_a
        sel_s2 = sel_a if odd else sel_b
        # Round 2 (SHFL.BFLY(1), q=0<->1 and q=2<->3) completes the 4 consecutive cols:
        #   q=0: keep2=[0,2]  recv2=[1,3]  -> row r:[0,1,2,3]=0x6240, row r+8:0x7351
        #   q=1: keep2=[5,7]  recv2=[4,6]  -> row r:[4,5,6,7]=0x2604, row r+8:0x3715
        #   q=2: [8..11] (same as q=0),  q=3: [12..15] (same as q=1).
        sel_r0 = Int32(0x2604) if odd else Int32(0x6240)
        sel_r8 = Int32(0x3715) if odd else Int32(0x7351)
        for m in cutlass.range_constexpr(m_rep):
            for n in cutlass.range_constexpr(n_rep // 2):
                u0, u1 = t_u32[m, n * 2 + 0], t_u32[m, n * 2 + 1]
                keep1 = u1 if q1 else u0
                send1 = u0 if q1 else u1
                recv1 = cute.arch.shuffle_sync_bfly(send1, offset=2)
                keep2 = cute.arch.prmt(keep1, recv1, sel_k2)
                send2 = cute.arch.prmt(keep1, recv1, sel_s2)
                recv2 = cute.arch.shuffle_sync_bfly(send2, offset=1)
                t_u32[m, n * 2 + 0] = cute.arch.prmt(keep2, recv2, sel_r0)
                t_u32[m, n * 2 + 1] = cute.arch.prmt(keep2, recv2, sel_r8)
    elif const_expr(width == 8):
        # Fallback for odd n_rep: all 4 fp8 bytes fit in one u32 word
        # w = [(r,q), (r+8,q), (r,q+4), (r+8,q+4)]. One SHFL.BFLY(1) + one PRMT
        # gives [(r,2k), (r,2k+1), (r+8,2k), (r+8,2k+1)] (0x5140 even, 0x3726 odd).
        t_u32 = cute.recast_tensor(t, Int32)
        sel = Int32(0x3726) if odd else Int32(0x5140)
        for i in cutlass.range(cute.size(t_u32.shape), unroll_full=True):
            w = t_u32[i]
            other = cute.arch.shuffle_sync_bfly(w, offset=1)
            t_u32[i] = cute.arch.prmt(w, other, sel)
    else:
        # 32-bit pre-convert path for sub-byte fp4: same (q0 <-> n1) swap as width==16,
        # one SHFL.BFLY(1) per row (r and r+8) so cvt.e2m1x2 sees adjacent cols in-lane.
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


def make_halved_tv_layout(tiled_copy_r2s: cute.TiledCopy):
    """Express gating ``(2j, 2j+1) -> j`` as a CuTe layout composition on ``tiled_copy_r2s``.

    Drops the innermost adjacent-N pair ``v0`` from both ``tiler_n`` (via
    ``recast_layout(2, 1, tiler_n)``, halving all remaining N strides while
    preserving any non-contiguous warp-N stride such as SM120 ``run=32``) and
    ``layout_src_tv_tiled``:

    1. ``gate_tv = (num_t:1, (num_v//2):2)`` slices ``v0 = 0`` out of ``V``.
    2. ``mn_full_to_half = (s_v0, 2, mn_size // (2 * s_v0)) : (1, 0, s_v0)``
       compresses ``v0``'s size-2 mode (at linear stride ``s_v0``) out of the
       ``(tiler_m, tiler_n)`` codomain, halving strides above ``s_v0``.

    Returns ``(tv_half, (tiler_m, tiler_n_half))``, the exact unpermuted
    post-gate TV layout and halved tiler.
    """
    tiler_m, tiler_n = tiled_copy_r2s.tiler_mn
    src_tv = tiled_copy_r2s.layout_src_tv_tiled
    num_t, num_v = cute.size(src_tv[0]), cute.size(src_tv[1])
    assert num_v % 2 == 0, f"expected even V size for gated halving, got {src_tv[1]}"

    tiler_n_half = cute.coalesce(cute.recast_layout(2, 1, tiler_n))
    s_v0 = cute.coalesce(src_tv[1])[0].stride
    mn_size = cute.size(tiler_m) * cute.size(tiler_n)
    assert mn_size % (2 * s_v0) == 0, (
        f"unexpected v0 stride {s_v0} for tile size {mn_size} in {src_tv}"
    )

    gate_tv = (cute.make_layout(num_t, stride=1), cute.make_layout(num_v // 2, stride=2))
    mn_full_to_half = cute.make_layout((s_v0, 2, mn_size // (2 * s_v0)), stride=(1, 0, s_v0))
    tv_half = cute.composition(mn_full_to_half, cute.composition(src_tv, gate_tv))
    return tv_half, (tiler_m, tiler_n_half)


def make_gated_r2s_tiled_copy(
    tiled_copy_r2s: cute.TiledCopy, dtype, epi_aux_n: int | None = None
) -> cute.TiledCopy:
    """Build the N-halved, post-shuffle ``CopyUniversalOp`` ``TiledCopy`` for
    SM90/SM120 gated auxiliary stores by composing gating and :func:`permute_gated_Cregs`
    onto ``tiled_copy_r2s``.

    Both the 1-round (``k = 1``, ``g = 2`` cols/lane: 16-/4-bit and odd-``n_rep`` fp8) and
    2-round (``k = 2``, ``g = 4`` cols/lane: even-``n_rep`` fp8 into conflict-free ``STS.32``)
    cases share one formula: optionally bundle ``k`` N-reps (stride from
    ``complement(tiler_n_half, epi_aux_n)``) into ``V``, compose with
    ``perm_tv = ((g, num_t // g), (g, 2)) : ((2 * num_t, g), (1, num_t))``, and emit
    ``CopyUniversalOp`` with ``num_bits_per_copy = g * dtype.width``.

    Worked example (``k = 1``) — SM120 coop ``atom=(4,2,1)``, ``mma_n_warp_run=16``
    (``M=64, N=32, num_t=256``):

    - Original ``tiled_copy_r2s``:
      ``tiler_m = (8,4,2):(1,16,8)``, ``tiler_n = (4,2,2,2):(2,16,1,8)``
      ``src_tv  = ((4,32,2), ((2,2,2),1)) : ((64,1,256), ((512,32,1024),0))``
      where ``T = (q=4, (r,warp_m)=32, warp_n=2)`` and ``V = (v0=2, m1=2, n1=2)``.
    - Gating (:func:`make_halved_tv_layout`):
      ``tiler_n_half = (4,2,2):(1,8,4)`` (``q=4:1, warp_n=2:8, n1=2:4``).
      ``s_v0 = 512``, ``mn_full_to_half = (512,2,2):(1,0,512)`` halves ``n1``'s stride
      ``1024 -> 512``: ``tv_half = ((4,32,2), (2,2)) : ((64,1,256), (32,512))``.
      Lane ``(r, q)`` holds ``(r + 8*m1, q + 4*n1)`` (columns ``q`` and ``q+4``).
    - 1-round shuffle (``k=1, g=2``):
      In ``tv_half``'s flat ``(T, V)`` domain (``tv = t + 256*v``), ``q0`` is ``2:1``,
      ``rest_t`` is ``128:2``, ``m1`` is ``2:256``, and ``n1`` is ``2:512``. Swapping
      ``q0 <-> n1`` and repacking ``V`` to ``(v_col=2, m1=2)`` is
      ``perm_tv = ((2,128), (2,2)) : ((512,2), (1,256))``.
      ``tv_r2s = composition(tv_half, perm_tv) = ((2,2,32,2), (2,2)) : ((512,128,1,256), (64,32))``,
      vectorized as ``STS.32`` (16-bit) / ``STS.16`` (odd-``n_rep`` fp8) / ``STS.8`` (fp4).

    Worked example (``k = 2``) — SM120 ``mxfp8`` ``atom=(4,2,1)``, ``mma_n_warp_run=32``,
    ``epi_aux_n=32`` (``M=64, N_half=16, n_rep=2, num_t=256``):

    - Gating gives ``tiler_n_half = (4,2,2):(1,16,4)`` (warp 0 owns ``0..7``, warp 1 owns
      ``16..23``) and ``tv_half = ((4,32,2), (2,2)) : ((64,1,256), (32,512))``.
    - Pairing ``k = 2`` N-reps: ``complement(tiler_n_half, 32) = 2:8`` gives ``n_rep_stride = 8``
      (for ``run=16``, ``complement((4,2,2):(1,8,4), 32) = 2:16`` gives ``16`` automatically).
      ``tiler_n_out = ((4,2,2), 2) : ((1,16,4), 8)`` (warp 0 now covers ``0..15``, warp 1
      covers ``16..31``) and ``tv_in`` extends ``V`` by ``k = 2`` at stride ``64 * 16 = 1024``:
      ``tv_in = ((4,32,2), ((2,2),2)) : ((64,1,256), ((32,512),1024))``.
    - 2-round butterfly (``k=2, g=4``): in ``tv_in``'s flat ``(T, V)`` domain, ``q`` is ``4:1``,
      ``rest_t`` is ``64:4``, ``m1`` is ``2:256``, and ``(n1, n_rep)`` is ``4:512``. Swapping
      ``q <-> (n1, n_rep)`` and repacking ``V`` to ``(v_col=4, m1=2)`` is
      ``perm_tv = ((4,64), (4,2)) : ((512,4), (1,256))``.
      ``tv_r2s = composition(tv_in, perm_tv) = ((2,2,32,2), (4,2)) : ((512,1024,1,256), (64,32))``:
      lane ``q`` writes 4 contiguous fp8 bytes ``4*q..4*q+3`` on rows ``r`` and ``r+8``
      via conflict-free ``STS.32`` (``num_bits = 4 * 8 = 32``).
    """
    tv_half, (tiler_m, tiler_n_half) = make_halved_tv_layout(tiled_copy_r2s)
    num_t, num_v = cute.size(tv_half[0]), cute.size(tv_half[1])
    assert num_t % 4 == 0 and num_v == 4, (
        f"expected (4-divisible T, V=4) post-gate TV layout, got {tv_half}"
    )

    n_half_size = cute.size(tiler_n_half)
    k = (
        2
        if (dtype.width == 8 and epi_aux_n is not None and (epi_aux_n // n_half_size) % 2 == 0)
        else 1
    )
    if k > 1:
        n_rep_stride = cute.flatten(cute.complement(tiler_n_half, epi_aux_n))[0].stride
        tiler_n_out = cute.coalesce(
            cute.make_layout((tiler_n_half.shape, k), stride=(tiler_n_half.stride, n_rep_stride))
        )
        tv_in = cute.make_layout(
            (tv_half[0].shape, (tv_half[1].shape, k)),
            stride=(tv_half[0].stride, (tv_half[1].stride, cute.size(tiler_m) * n_half_size)),
        )
    else:
        tiler_n_out = tiler_n_half
        tv_in = tv_half

    g = 2 * k
    perm_tv = cute.make_layout(((g, num_t // g), (g, 2)), stride=((2 * num_t, g), (1, num_t)))
    tv_r2s = cute.composition(tv_in, perm_tv)
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=g * dtype.width
    )
    return cute.make_tiled_copy(atom, tv_r2s, (tiler_m, tiler_n_out))


def retile_gated_r2s(tiled_copy: cute.TiledCopy, frag: cute.Tensor) -> cute.Tensor:
    """View a post-shuffle gated register fragment ``(v_src, m_rep, n_rep)`` to match
    ``tiled_copy``'s ``(v_dst, m_rep, n_rep // k)`` partitioning (``k = v_dst // v_src``).

    When ``k == 1`` (1-round b16/fp4/odd-``n_rep`` fp8), delegates to
    ``tiled_copy.retile(frag).contiguous()``. When ``k > 1`` (e.g. ``k = 2`` for 2-round
    fp8 ``STS.32``), ``m_rep`` sits inner to ``n_rep`` in ``frag`` (compact stride
    ``(1, v_src, v_src * m_rep)``), so ``tiled_copy.retile`` cannot merge adjacent N-reps
    linearly; instead we regroup mode 2's inner ``k`` into mode 0:
    e.g. SM120 pingpong ``m_rep=2, n_rep=2, v_src=4, k=2`` maps ``(4, 2, 2):(1, 4, 8)`` to
    ``((4, 2), 2, 1):((1, 8), 4, 16)`` so each 4-byte ``v_src`` chunk stays contiguous.
    """
    v_dst = const_expr(cute.size(tiled_copy.layout_src_tv_tiled[1]))
    v_src = const_expr(cute.size(frag.shape[0]))
    if const_expr(v_dst == v_src):
        return tiled_copy.retile(frag).contiguous()
    k = const_expr(v_dst // v_src)
    m_rep = const_expr(cute.size(frag.shape[1]))
    n_rep = const_expr(cute.size(frag.shape[2]))
    assert v_dst == k * v_src and n_rep % k == 0, (
        f"cannot retile gated fragment {frag.shape} for tiled_copy V={v_dst}"
    )
    lay = cute.make_layout(
        ((v_src, k), m_rep, n_rep // k),
        stride=((1, v_src * m_rep), v_src, k * v_src * m_rep),
    )
    return cute.make_tensor(frag.iterator, lay)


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
