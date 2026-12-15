# Copyright (c) 2026, Tri Dao.
"""A-operand transforms for the register-sourced GEMM mainloops: SM90 RS
(WGMMA) and SM120 (warp MMA).

Both mainloops (``GemmSm90.mma_rs_interleaved``, CUTLASS rs_warpspecialized
scheme; ``GemmSm120.mma``, whose warp-level MMA always consumes A from
registers) produce the A fragment one k16 block at a time through an
abstract seam: ``copy_block(stage_idx, b, k_tile)``. The default produce is
the canonical ldmatrix s2r load (``gemm.canonical_a_load``); a transform
substitutes its own — a dequant of packed weights, or a value fn applied on
the way — while the mainloop keeps owning the MMA issue, the commit-group
discipline (SM90) and the pipeline waits. The A fragment atom is
``((2, 2, 2), MMA_M, MMA_K)`` with identical slot semantics on both archs (a
WGMMA m64 block is four warps' m16n8k16 fragments stacked in M), so the
per-block transform bodies are arch-independent; only the m64-block/thread
slot mapping of layout-owning decodes branches on ``gemm.arch``.

The kernel is agnostic to what the transform computes. It only consumes the
declarative contract below: A's storage layout (possibly transform-owned),
the required tile_K, and the in-kernel ``make_copy_block`` hook.

Ported from the transformA branch, restructured for the interleaved mainloop
(the branch's whole-tile ``make_mma_fn`` / double-buffered fragment scheme is
gone — main has a single tile-wide fragment and per-block produce). Runtime
operands of value fns are a KIND taxonomy over the transform's (M, K) index
space (see quack.operand_transform.kinds.ARG_KINDS), delivered via the aux
A-side TMA slot bundled into the mA argument
(:class:`TransformAOperand`), not extra kernel parameters. Shipped: the
strip family at 2-D (gran_m, gran_k) granularity — ``colvec_ktile`` /
``colvec_k64/k32/k16`` (per-(row, k-group), e.g. the linear-CE dx pow2
rescale) and ``kvec_m64`` (per-(m64 block, k-element), the LCE dw strip);
plus dropout (:class:`TransformADropout` — seed rides the bundle RAW via
``aux_raw``, per-tile coordinates via the ``on_work_tile`` hook and the
seam's global ``k_tile``). There is deliberately no k-invariant colvec kind
(per-row scales commute to the epilogue). NOT ported yet: the fp8 m-major
layout transform.
"""

from typing import NamedTuple, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr

from quack.cute_dsl_utils import mlir_namedtuple
from quack.operand_transform.kinds import ARG_KINDS


@mlir_namedtuple
class TransformAOperand(NamedTuple):
    """The A operand of a layout-owning transform, crossing the kernel
    boundary as ONE bundled argument in the mA slot — the mainloop analogue
    of EpilogueArguments: the host layer never learns the bundle's anatomy,
    and the GEMM signature arity stays fixed for plain GEMMs. ``blob`` is
    the repacked storage; ``sf`` the optional aux strip (TMA'd per k-tile
    alongside A under the same mbarrier — see AuxOperandA). Future transform
    runtime operands (colvec scales, dropout seeds) become new optional
    fields here, not new kernel parameters."""

    blob: cute.Tensor
    sf: Optional[cute.Tensor] = None


class AuxOperandA:
    """An extra A-side operand riding the AB pipeline: one TMA box per k-tile
    into its own per-stage smem buffer, arriving under the same mbarrier as A
    and B. GemmSm90 consumes this protocol (duck-typed); anything — a
    transform, or a future standalone feature — can install one.

    Contract:
      - ``dtype``: cutlass numeric type of the smem buffer.
      - ``bytes_per_stage()``: smem bytes per pipeline stage (stage-count
        heuristic input; must match the staged layout below).
      - ``make_smem_layout_staged(ab_stage)``: the (…, ab_stage) smem layout.
      - ``make_tma(mAux)``: TMA atom + tma tensor for the gmem operand. The
        atom's multicast config is baked in, so it must match ``multicast``
        below: ``_make_tma_atoms_and_tensors`` with ``mcast_dim=cluster_N``
        when multicasting, ``mcast_dim=1`` (non-multicast atom) otherwise.
      - ``gmem_slice(mAux, tile_coord_mnkl, batch_idx)``: the per-CTA-tile
        gmem view whose last mode walks k-tiles (source for the TMA copy).
      - ``multicast`` (optional, default True): False opts out of the A-side
        cluster multicast — small boxes (e.g. 128 B scale strips) load a full
        copy per CTA instead of splitting the box.
    """

    dtype = cutlass.Uint8


class TransformA:
    """A-operand transform: produce the WGMMA A fragment from smem in
    registers each k16 block, instead of the canonical ldmatrix s2r load.

    The contract with GemmSm90 is declarative — the kernel never learns what
    the transform computes, only:
      - The MMA compute dtype is the GEMM's own ``mma_a_dtype`` (its a_dtype
        constructor arg) — a transform never changes it, it must PRODUCE
        fragments in it (validate support in ``__init__``). ``a_major_mode``:
        the fragment major declared by layout-owning transforms (a storage
        blob has no natural major; must be canonical in K — B stays SS behind
        a canonical descriptor, so no K reorder is absorbable). ``tile_k``:
        required tile_K, or None.
      - ``owns_a_layout``: mA is not an (M, K) operand (e.g. a repacked blob);
        the transform then owns A's smem layout (``make_a_smem_layout_staged``,
        ``a_bytes_per_stage``), TMA (``make_a_tma``) and gmem slicing
        (``a_gmem_slice``), and the kernel skips (M, K)-based checks, batch
        rotation and length derivation (M comes from D).
      - ``aux``: optional :class:`AuxOperandA` installed by this transform;
        its smem arrives in ``make_copy_block`` as ``sAux``. The aux facility
        is transform-agnostic (per-row scales for a plain bf16 GEMM could
        ride it without any transform); a transform merely *installs* one
        (W4's scale-factor strip).
      - ``__init__(gemm)`` validates the config and may adjust register
        budgets / occupancy (runs after the gemm's defaults, before
        _setup_attributes).
      - ``make_copy_block(tiled_mma, sA, tCrA, tidx, warp_group_idx, sAux,
        mAux)``: called in-kernel by each MMA warpgroup; returns
        ``copy_block(stage_idx, b, k_tile)`` which produces k16 block ``b``
        (a static Python int: register indexing) of pipeline stage
        ``stage_idx`` into the fragment ``tCrA``; ``k_tile`` is the GLOBAL
        k-tile index the block belongs to (split-k correct — needed only by
        coordinate-dependent transforms like dropout). The mainloop calls it
        under the rs_warpspecialized schedule (produce of block b+1 between
        WGMMA(b) and WGMMA(b+1), slot-0 preload of the next k-tile during
        the last block) — per-block work only; the schedule is never the
        transform's.
      - ``aux_raw``: the bundle's ``sf`` tensor is NOT an AuxOperandA TMA
        operand but a small raw gmem tensor (e.g. a dropout seed) handed to
        ``make_copy_block`` as ``mAux`` untouched — no smem, no pipeline.
        Because ``make_copy_block`` runs in the math/MMA warps before any
        ``ab_pipeline`` wait, transforms that read ``mAux`` eagerly must gate
        that read with ``cute.arch.griddepcontrol_wait()`` when ``gemm.use_pdl``.
      - ``uses_work_tile``: the mainloop calls ``on_work_tile(tile_coord_mnkl)``
        at each work-tile start (MMA warps, before the k-tile loop) so the
        transform can refresh per-tile register state (e.g. per-row RNG
        coordinates). ``mma_rs_interleaved`` runs once per work tile, so all
        ``copy_block`` calls between two hooks — including the next-k-tile
        slot-0 preload — belong to the hooked tile.
      - ``promote``: slow-accum transform (W4A8): the mainloop zero-inits the
        WGMMA accumulator at each k-tile's block 0, drains (wait_group(0))
        after its last block, and calls ``promote_acc(acc_slow, acc_wave,
        zero_init)`` — the transform's fp32 fold of the k-tile's wave into
        the persistent accumulator (e.g. ``acc += scale_row * wave``). The
        drain kills cross-tile WGMMA overlap by design: with 2 cooperative
        warpgroups the other WG's WGMMAs fill the tensor pipe during a WG's
        drain+promote, and single-fresh-buffer drain-promote measured ahead
        of every double-buffered variant on SM90 (see memory: kscale).
    """

    a_major_mode = cute.nvgpu.OperandMajorMode.K
    tile_k = None  # None -> kernel default
    owns_a_layout = False
    aux = None
    aux_raw = False
    uses_work_tile = False
    promote = False


class AuxKTileStrip(AuxOperandA):
    """Byte-granular per-(row-block, k-tile) aux strip: ``sf_bytes`` per m64
    block per k-tile, plain (sfb, tm64, stage) smem, one (sfb, tm64) box per
    k-tile arriving with A under the AB mbarrier. Semantically this carries
    a colvec-per-k-chunk operand in a PACKED encoding — W4's SF words are
    such an instance (repack-ordered per m64 atom for the pair_slot LDS,
    consumed inside decode_k16). The dense canonical form of the same
    concept is :class:`_StripAux` (element-typed boxes, no m64 structure
    needed)."""

    def __init__(self, gemm, sf_bytes):
        self.gemm = gemm
        self.sf_bytes = sf_bytes

    def _tm64(self):
        return self.gemm.cta_tile_shape_mnk[0] // 64

    def bytes_per_stage(self):
        return self.sf_bytes * self._tm64()

    def make_smem_layout_staged(self, ab_stage):
        return cute.make_ordered_layout((self.sf_bytes, self._tm64(), ab_stage), order=(0, 1, 2))

    def make_tma(self, mAux):
        gemm = self.gemm
        tm64 = self._tm64()
        if const_expr(not (cute.rank(mAux) == 5 and mAux.leading_dim == 0)):
            elem_bytes = mAux.element_type.width // 8
            g, kt = mAux.shape[0], mAux.shape[1]
            gt = g // tm64
            g_stride = mAux.stride[0] * elem_bytes
            kt_stride = mAux.stride[1] * elem_bytes
            mAux = cute.make_tensor(
                cute.recast_ptr(mAux.iterator, dtype=cutlass.Uint8),
                cute.make_layout(
                    (self.sf_bytes, tm64, gt, kt, 1),
                    stride=(1, g_stride, tm64 * g_stride, kt_stride, gt * tm64 * g_stride),
                ),
            )
        sf_smem_layout = cute.make_ordered_layout((self.sf_bytes, tm64), order=(0, 1))
        return gemm._make_tma_atoms_and_tensors(
            mAux, sf_smem_layout, (self.sf_bytes, tm64), gemm.cluster_shape_mnk[1]
        )

    def gmem_slice(self, mAux, tile_coord_mnkl, batch_idx):
        # (sfb, tm64, Gt, RestK, L) -> (sfb, tm64, RestK)
        return mAux[None, None, tile_coord_mnkl[0], None, batch_idx]


class TransformAW4(TransformA):
    """Packed 4-bit / 8-bit weights as operand A, decoded to bf16 in
    registers and fed to RS WGMMA (W4A16; Hopper has no fp4 tensor cores).

    mA is the offline-repacked blob (see blockscaled/nvfp4_utils.repack_*):
    per (m64, k-tile) block each thread's 16 B (32 B for 8-bit weights or
    tile_k=128 formats) LDS lands values directly in WGMMA A-fragment order,
    so the decode is shuffle-free. ``copy_block(stage, 0)`` LDSes the k-tile's
    raw words and decodes block 0; blocks 1.. decode from the same registers
    (a tile's raw words are dead before the next tile's slot-0 produce, so a
    single register set suffices).

    Scale factors ride the aux-operand slot (a per-stage strip TMA'd next to
    A under the same mbarrier). Formats: nvfp4 (e2m1 + e4m3 SF per 16, scale
    folded in the decode — exact), int4 (u4b8 + bf16 group scale), int4awq
    (scale + zero, one HFMA2), mxfp4/mxfp8 (e8m0 per 32), int8/fp8 (no strip;
    per-channel scale left to the epilogue), qtip* (no strip; per-tensor
    scale rides alpha).

    This transform is requested explicitly rather than layout-detected: mA's
    shape alone does not identify the format. D is typically written
    (N_w, M_act) m-major (out = act @ W^T row-major).
    """

    owns_a_layout = True

    def __init__(self, gemm, w4_format):
        # Lazy: this module is imported by GemmSm90 — resolving the format
        # here keeps the W4 registry (and qtip) out of the kernel import path.
        from quack.operand_transform.formats import decode_format

        self.fmt = decode_format(w4_format)
        assert gemm.mma_a_dtype == self.fmt.mma_dtype, (
            f"w4 format {self.fmt.name!r} decodes to {self.fmt.mma_dtype}, "
            f"but the GEMM was built for {gemm.mma_a_dtype}"
        )
        self.promote = self.fmt.promote
        self.gemm = gemm
        self.w4_format = self.fmt.name
        self.tile_k = self.fmt.tile_k
        # raw i32 words per thread per m64 block per stage
        self._nw = (8 if self.fmt.w8 else 4) * (self.tile_k // 64)
        # split_k measured working + winning on grid-starved decode shapes
        # (N/tile_m CTAs < machine): serial split-k 1.2-1.5x there.
        assert not gemm.gather_A
        assert not gemm.pingpong, "w4 only supports cooperative for now"
        assert gemm.cta_tile_shape_mnk[0] % 64 == 0, "w4 requires tile_M % 64 == 0"
        assert gemm.cluster_shape_mnk[0] == 1 and gemm.cluster_shape_mnk[2] == 1, (
            "w4 supports (1, cluster_N, 1) clusters"
        )
        if gemm.arch == 120:
            # Warp-MMA mainloop, atom_n == 1 (the gemm ctor picks (4,1,1) or
            # (8,1,1) for layout-owning transforms): an MMA_M step covers
            # atom_m * 16 rows = atom_m/4 m64 blocks, one per 4-warp group —
            # the same m64-block/warp-group split as a WGMMA warpgroup stack,
            # so the mapping below mirrors SM90's (m64 = m * groups + wg).
            assert gemm.atom_layout_mnk[0] in (4, 8), "w4 on SM120 needs 4- or 8-warp MMA_M steps"
            assert gemm.atom_layout_mnk[1] == 1, "w4 requires atom_layout_n == 1"
            assert not self.promote, (
                "W4A8 promote (int4sm) needs the per-k-tile promote seam; SM120's mma() "
                "does not implement it yet — use int4smf (folded, fast-accum) instead"
            )
        else:
            assert gemm.atom_layout_mnk[1] == 1, "w4 requires atom_layout_n == 1"
        if self.fmt.sf_words > 0:
            # the format's SF words: a compressed colvec-per-k-group instance
            # of the k-tile strip geometry, consumed inside decode_k16
            self.aux = AuxKTileStrip(gemm, self.fmt.sf_bytes)
        occ = self.fmt.target_occupancy(
            gemm.arch // 10, gemm.cta_tile_shape_mnk[0], gemm.cta_tile_shape_mnk[1]
        )
        if const_expr(occ > 1):
            # Small-N (decode) shapes are latency-bound on both SM90 and SM120
            # (RTX 5090 measured: ~500 GB/s at (64, 32) vs ~1.5 TB/s peak; H100:
            # 128x16/32 and 64x16/32 both win at occ=2 across int4/qtip2s/nvfp4).
            # Consumers need few regs (small acc + A frag), so shrink budgets to
            # fit 2 CTAs/SM and double the warps hiding LDS/decode latency.
            # Budget: with min_blocks_per_mp=2 ptxas caps launch regs at
            # floor(65536 / (2*threads) / 8) * 8, and setmaxnreg deadlocks if
            # the inc demand exceeds what the producer's dec released, so
            # keep 128*load + 256*mma (2 WG) within threads*launch_regs.
            assert gemm.mma_warp_groups in (1, 2), (
                f"occupancy-2 register budget requires 1 or 2 MMA warp groups, "
                f"got {gemm.mma_warp_groups}"
            )
            gemm.occupancy = occ
            if gemm.mma_warp_groups == 2:
                gemm.num_regs_load, gemm.num_regs_mma = 32, 104  # 384thr @ 80
            else:
                # 2 WGs @ 256 threads, launch cap 128: math can take up to
                # (256*128 - 128*40)/128 = 216; give it slack so ptxas
                # keeps decode LUT constants resident instead of UR->R
                # rematerializing them in the mainloop.
                gemm.num_regs_load, gemm.num_regs_mma = 40, 152
        elif self.promote:
            # Slow accum doubles the accumulator (persistent + per-tile
            # wave); redo the ctor's heavy-pressure rule with the doubled
            # acc + the (8-bit) A fragment.
            tile_m, tile_n = gemm.cta_tile_shape_mnk[:2]
            acc_regs = tile_m * tile_n // (gemm.atom_layout_mnk[0] * 128)
            frag_regs = (tile_m // gemm.atom_layout_mnk[0]) * self.tile_k // (128 * 4)
            if 2 * acc_regs + frag_regs >= 208:
                gemm.num_regs_load, gemm.num_regs_mma = 24, 240

    # ---- A layout ownership -------------------------------------------------

    def a_bytes_per_stage(self):
        gemm = self.gemm
        tm64 = gemm.cta_tile_shape_mnk[0] // 64
        return 256 * (2 * self._nw) * tm64

    def make_a_smem_layout_staged(self, ab_stage):
        """A smem holds the repacked blob, 4 * nw B per thread slot per m64
        block, no swizzle; TMA-facing shape has a 256 B inner run."""
        gemm = self.gemm
        tm64 = gemm.cta_tile_shape_mnk[0] // 64
        return cute.make_ordered_layout(
            (256, 2 * self._nw, tm64, ab_stage),
            order=(0, 1, 2, 3),
        )

    def make_a_tma(self, mA):
        """mA is the repacked blob — either raw (g, kt, ...) or pre-viewed
        (256, 2*nw, tm64, Gt, Kt, L); one (256, 2*nw, tm64) box per k-tile."""
        gemm = self.gemm
        tm64 = gemm.cta_tile_shape_mnk[0] // 64
        wpt = 2 * self._nw
        if const_expr(not (cute.rank(mA) == 6 and mA.leading_dim == 0)):
            elem_bytes = mA.element_type.width // 8
            g, kt = mA.shape[0], mA.shape[1]
            gt = g // tm64
            g_stride = mA.stride[0] * elem_bytes
            kt_stride = mA.stride[1] * elem_bytes
            mA = cute.make_tensor(
                cute.recast_ptr(mA.iterator, dtype=cutlass.Uint8),
                cute.make_layout(
                    (256, wpt, tm64, gt, kt, 1),
                    stride=(1, 256, g_stride, tm64 * g_stride, kt_stride, gt * tm64 * g_stride),
                ),
            )
        araw_smem_layout = cute.slice_(gemm.a_smem_layout_staged, (None, None, None, 0))
        return gemm._make_tma_atoms_and_tensors(
            mA,
            araw_smem_layout,
            (256, wpt, tm64),
            gemm.cluster_shape_mnk[1],
        )

    def a_gmem_slice(self, mA, tile_coord_mnkl, batch_idx):
        # (256, 8|16, tm64, Gt, RestK, L) -> (256, 8|16, tm64, RestK)
        return mA[None, None, None, tile_coord_mnkl[0], None, batch_idx]

    # ---- the per-block produce ----------------------------------------------

    @cute.jit
    def _decode_block(self, xw, sfw, frag_i32, b, mma_m, consts):
        """Decode k16 block b (all MMA_M atoms) from preloaded raw words: the
        format's decode_k16 produces the 4 packed bf16x2 registers per m-atom
        in fragment slot order; the slot assignment here is format-agnostic."""
        for m in cutlass.range_constexpr(mma_m):
            r0, r1, r2, r3 = self.fmt.decode_k16(xw[None, m], sfw[None, m], b, consts)
            frag_i32[(0, 0, 0), m, b] = r0
            frag_i32[(0, 1, 0), m, b] = r1
            frag_i32[(0, 0, 1), m, b] = r2
            frag_i32[(0, 1, 1), m, b] = r3

    @cute.jit
    def make_copy_block(self, tiled_mma, sA, tCrA, tidx, warp_group_idx, sAux=None, mAux=None):
        gemm = self.gemm
        tm64 = gemm.cta_tile_shape_mnk[0] // 64
        nw = self._nw
        sA_i32 = cute.make_tensor(
            cute.recast_ptr(sA.iterator, dtype=Int32),
            cute.make_ordered_layout((nw, 128, tm64, gemm.ab_stage), order=(0, 1, 2, 3)),
        )
        sAux_i32 = cute.recast_tensor(sAux, Int32) if const_expr(sAux is not None) else None
        if const_expr(gemm.arch == 120):
            # Warp-MMA fragment ownership (atom_n == 1): an MMA_M step covers
            # atom_m/4 m64 blocks, one per 4-warp group — warp w covers rows
            # 16*(w%4)..+15 of its group's block, the same (warp, lane) ->
            # fragment-row map as a WGMMA warpgroup, so the repacked blob's
            # thread slots carry over with t128 = (w%4) * 32 + lane and
            # m64 = m * groups + warp_group_idx (groups = atom_m/4; the
            # (4,1,1) decode layout has one group, so wg is always 0 there).
            t128 = ((tidx // 32) % 4) * 32 + tidx % 32
            atom_m, wg = gemm.atom_layout_mnk[0] // 4, warp_group_idx
        else:
            t128 = tidx % 128
            atom_m, wg = gemm.atom_layout_mnk[0], warp_group_idx
        # this thread's SF word slot within the m64 block's 32 fragment rows:
        # (warp, quad) -> row pair (matches repack_*_sf's word order)
        pair_slot = (t128 // 32) * 8 + (t128 % 32) // 4
        consts = self.fmt.make_consts()
        frag_i32 = cute.recast_tensor(tCrA, Int32)
        mma_m = const_expr(cute.size(tCrA.shape[1]))
        sf_words = self.fmt.sf_words
        ts_words = const_expr(self.fmt.tile_state_words)
        xw = cute.make_rmem_tensor((nw, mma_m), Int32)
        sfw = cute.make_rmem_tensor((2, mma_m), Int32)
        tstate = None
        if const_expr(ts_words > 0):
            # per-tile register state derived from the strip words at each
            # tile's block-0 produce (e.g. folded-W4A8 scaled LUTs); decode
            # reads it in place of the raw strip words
            tstate = cute.make_rmem_tensor((ts_words, mma_m), Int32)
        if const_expr(self.promote):
            # promote reads the k-tile's scale words AFTER the next tile's
            # slot-0 preload has overwritten sfw (the preload is issued
            # before this tile's drain); move them to a second buffer at
            # b == 1 — by then this tile's words are in sfw (loaded at its
            # own b == 0, i.e. during the previous tile), and b == 1 always
            # precedes the preload.
            self._sfc = cute.make_rmem_tensor((sf_words, mma_m), Int32)

        def copy_block(stage_idx, b, k_tile=None):
            if const_expr(b == 0):
                for m in cutlass.range_constexpr(mma_m):
                    m64 = m * atom_m + wg
                    cute.autovec_copy(sA_i32[None, t128, m64, stage_idx], xw[None, m])
                    for w in cutlass.range_constexpr(sf_words):
                        sfw[w, m] = sAux_i32[sf_words * pair_slot + w, m64, stage_idx]
                    if const_expr(ts_words > 0):
                        self.fmt.build_tile_state(sfw[None, m], consts, tstate[None, m])
            if const_expr(self.promote and b == 1):
                for m in cutlass.range_constexpr(mma_m):
                    for w in cutlass.range_constexpr(sf_words):
                        self._sfc[w, m] = sfw[w, m]
            self._decode_block(
                xw, tstate if const_expr(ts_words > 0) else sfw, frag_i32, b, mma_m, consts
            )

        return copy_block

    @cute.jit
    def promote_acc(self, acc_slow, acc, zero_init: cutlass.Constexpr[bool] = False):
        """The k-tile's fp32 promotion: acc_slow (+)= scale_row * acc, the
        scale pair (row r, row r+8) from the strip word staged by
        copy_block. Called by the mainloop after the tile's WGMMA drain."""
        mma_m = const_expr(cute.size(acc.shape[1]))
        for m in cutlass.range_constexpr(mma_m):
            sf0, sf1 = self.fmt.promote_scale_pair(self._sfc[0, m])
            for r in cutlass.range_constexpr(2):
                acc_sl = acc_slow[(None, r, None), m, None]
                wave_sl = acc[(None, r, None), m, None]
                sf = sf0 if r == 0 else sf1
                if const_expr(zero_init):
                    acc_sl.store(wave_sl.load() * sf)
                else:
                    acc_sl.store(acc_sl.load() + wave_sl.load() * sf)


# Runtime operands of value-fn transforms are a KIND taxonomy over the
# transform's (M, K) index space — see quack.operand_transform.kinds
# (ARG_KINDS): each kind owns its geometry, device staging, and host
# view/fake in one object.


class TransformAValue(TransformA):
    """Value transform on an unpacked 16-bit A: the canonical ldmatrix s2r
    load, then the mod's fn applied in-place over the block's fragment
    elements in ``vec_size`` chunks (running in the WGMMA shadow under the
    interleaved schedule). The fn contract (see frontend.py): one lane's
    ``vec_size`` fragment elements as a TensorSSA vector in the MMA dtype,
    FRAGMENT-SLOT-ORDERED (2 adjacent k x 2 rows x 2 k-halves per block —
    not k-contiguous), same-length vector out; chunks are pair-aligned, so
    vec_size in {2, 4, 8}.

    ``mod.args`` ((param_name, kind) pairs): runtime operands — the fn's
    parameters between x and consts, each staged per element by its kind
    (see quack.operand_transform.kinds.ARG_KINDS). At
    most one aux-delivered operand for now (the bundle has a single aux
    slot); the host passes A as a ``TransformAOperand(A, view)`` bundle
    built by :func:`quack.operand_transform.host.transform_a_operand`."""

    def __init__(self, gemm, mod):
        self.gemm = gemm
        self.mod = mod
        assert gemm.mma_a_dtype.width == 16, (
            "value transforms ride the canonical ldmatrix s2r load (16-bit only)"
        )
        if getattr(mod, "regs", None) is not None:
            gemm.num_regs_load, gemm.num_regs_mma = mod.regs
        self._arg_impls = [
            ARG_KINDS[kind].device_arg(gemm) for _name, kind in getattr(mod, "args", ()) or ()
        ]
        aux_impls = [impl for impl in self._arg_impls if getattr(impl, "aux", None) is not None]
        assert len(aux_impls) <= 1, "one aux-delivered operand per transform (single aux slot)"
        if aux_impls:
            self.aux = aux_impls[0].aux

    @cute.jit
    def _apply_block(self, buf, b, mma_m, consts):
        """Apply the fn to k16 block b, vec_size at a time. The scalar
        staging copies are register moves that fold away in SSA; element
        order i0-fastest keeps chunks pair-aligned."""
        vec = self.mod.vec_size
        s0 = buf.shape[0]  # ((2, 2, 2)) fragment slot mode
        coords = [
            (i2, i1, i0)
            for i0 in range(cute.size(s0[2]))
            for i1 in range(cute.size(s0[1]))
            for i2 in range(cute.size(s0[0]))
        ]
        for m in cutlass.range_constexpr(mma_m):
            for c in cutlass.range_constexpr(len(coords) // vec):
                tmp = cute.make_rmem_tensor((vec,), buf.element_type)
                for i in cutlass.range_constexpr(vec):
                    tmp[i] = buf[coords[c * vec + i], m, b]
                args = [tmp.load()]
                for impl in self._arg_impls:
                    # per-element operand values, staged from the kind's
                    # register cache (folds to selects; fragment dtype so
                    # the fn math stays packed)
                    sv = cute.make_rmem_tensor((vec,), buf.element_type)
                    for i in cutlass.range_constexpr(vec):
                        sv[i] = impl.element(coords[c * vec + i], m, b)
                    args.append(sv.load())
                if const_expr(self.mod.consts is not None):
                    args.append(consts)
                y = self.mod.fn(*args)
                if const_expr(y.dtype != buf.element_type):
                    # fn math may promote (e.g. TensorSSA * python float ->
                    # f32); convert back to the MMA dtype — packed cvt.rn,
                    # free (see memory: dsl-to-packed-cvt).
                    y = y.to(buf.element_type)
                tmp.store(y)
                for i in cutlass.range_constexpr(vec):
                    buf[coords[c * vec + i], m, b] = tmp[i]

    @cute.jit
    def make_copy_block(self, tiled_mma, sA, tCrA, tidx, warp_group_idx, sAux=None, mAux=None):
        consts = None
        if const_expr(self.mod.consts is not None):
            consts = self.mod.consts()  # hoisted: once per kernel
        # the gemm owns the canonical produce (WGMMA RS ldmatrix on SM90,
        # warp-MMA ldmatrix on SM120 — same fragment atoms either way)
        load_block = self.gemm.canonical_a_load(tiled_mma, sA, tidx, tCrA)
        mma_m = const_expr(cute.size(tCrA.shape[1]))
        for impl in self._arg_impls:
            impl.setup(tiled_mma, tidx, mma_m, sAux)

        def copy_block(stage_idx, b, k_tile=None):
            for impl in self._arg_impls:
                impl.on_block(stage_idx, b, mma_m)
            load_block(stage_idx, b)
            self._apply_block(tCrA, b, mma_m, consts)

        return copy_block


class TransformADropout(TransformA):
    """Dropout: a philox-derived keep-mask ANDed onto the fragment. MASK-ONLY
    — no 1/(1-p) multiply in the mainloop; fold the scale into the epilogue
    (an alpha, or an epi-mod multiply).

    Scheme (see quack/operand_transform/rng.py): the mask of element (m, k)
    is a pure function of (m, k, seed, offset). The quantized drop probability
    ``threshold / 256`` reduces to lowest dyadic terms ``m / 2^b`` (``b = 0``
    for ``p = 0`` -> passthrough, ``1 <= b <= 8`` otherwise). Each 32-bit
    word supplies one bit-plane across 32 elements of a canonical 64-k span
    (1 Philox call covers 4x64-k for b=1, 2x64-k for b=2, 1x64-k for b=3..4,
    2 calls per 64-k for b=5..8), combined into a 32-bit keep-bitmask via
    ``ceil((b - 1) / 2)`` 3-input LOP3s. Per b16x2 register, SASS PRMT
    sign-bit replication (``0x9988`` / ``0xBBAA``) expands 2 mask bits into
    ``0xFFFF/0x0000`` lanes in one PRMT + one AND (no HSET2).

    Delivery: the (2,) int64 [seed, offset] tensor rides the
    :class:`TransformAOperand` bundle's sf slot RAW (``aux_raw`` — no
    TMA/smem); per-row coordinates and block cache reset at each work tile via
    ``on_work_tile``; the mask is split-k invariant because ``k_tile`` is
    global (k_tile_start included)."""

    aux_raw = True
    uses_work_tile = True

    def __init__(self, gemm, mod):
        self.gemm = gemm
        self.mod = mod
        assert gemm.mma_a_dtype in (cutlass.BFloat16, cutlass.Float16), (
            "dropout masks 16-bit A fragments"
        )
        # tile_K may be unresolved (0) at ctor time for (M, N) ctor tile
        # shapes; geometry checks live in make_copy_block (lazy, like strips)

    @cute.jit
    def on_work_tile(self, tile_coord_mnkl):
        if const_expr(self._b_planes > 0):
            m_base = tile_coord_mnkl[0] * self.gemm.cta_tile_shape_mnk[0]
            for ma in cutlass.range_constexpr(self._mma_m):
                r0 = m_base + self._row0[ma]
                self._gm[ma] = (r0 // 16) * 8 + r0 % 8
            if const_expr(self._uses_cache):
                self._cached_blk[0] = Int32(-1)

    @cute.jit
    def make_copy_block(self, tiled_mma, sA, tCrA, tidx, warp_group_idx, sAux=None, mAux=None):
        from cutlass import Int64, Uint32, Uint64
        from quack.blockscaled.nvfp4_utils import prmt
        from quack.operand_transform import rng

        gemm = self.gemm
        tile_m, tile_k = gemm.cta_tile_shape_mnk[0], gemm.cta_tile_shape_mnk[2]
        assert tile_k % 32 == 0, "dropout groups span >= 32 k"
        assert mAux is not None, "dropout needs the (2,) int64 [seed, offset] via mA.sf"
        load_block = gemm.canonical_a_load(tiled_mma, sA, tidx, tCrA)
        b_planes, k_bits = rng.bitplane_params(self.mod.threshold)
        self._b_planes = b_planes
        if const_expr(b_planes == 0):
            # p == 0.0: exact bitwise passthrough (no seed loads, no rmem setup)
            self._uses_cache = False
            return load_block
        rounds = self.mod.rounds
        tile_k_mult64 = const_expr(tile_k % 64 == 0)
        # Number of canonical 64-k keep-mask words produced per cache block:
        #   b=1 -> 4 words (1 Philox / 4x64-k), b=2 -> 2 words.
        #   b>=3 -> 2 words on SM90 cooperative (2-tile batching: 2x Philox ILP
        #   under the async WGMMA queue + zero-RNG odd spans, 0 spills), 1 word
        #   on SM90 pingpong (register-tight single MMA WG) and SM120 (sync warp-MMA).
        batch2 = const_expr(b_planes >= 3 and gemm.arch == 90 and not gemm.pingpong)
        blk_shift = const_expr(2 if b_planes == 1 else (1 if (b_planes == 2 or batch2) else 0))
        words_per_blk = const_expr(1 << blk_shift)
        uses_cache = const_expr(words_per_blk > 1 or not tile_k_mult64)
        self._uses_cache = uses_cache

        cA = cute.make_identity_tensor((tile_m, tile_k))
        tCcA = tiled_mma.get_slice(tidx).partition_A(cA)
        mma_m = const_expr(cute.size(tCcA.shape[1]))
        self._mma_m = mma_m
        self._row0 = [tCcA[(0, 0, 0), ma, 0][0] for ma in range(mma_m)]
        q_val = (tCcA[(0, 0, 0), 0, 0][1] % 8) // 2
        self._gm = cute.make_rmem_tensor((mma_m,), Int32)
        self._cached_blk = cute.make_rmem_tensor((1,), Int32)
        gm = self._gm
        cached_blk = self._cached_blk
        if const_expr(gemm.use_pdl):
            # PDL: make_copy_block runs before ab_pipeline.consumer_wait; wait for
            # any predecessor kernel updating [seed, offset] on this stream.
            cute.arch.griddepcontrol_wait()
        seed, offset = Int64(mAux[0]), Int64(mAux[1])
        # offset stream folded into the key (counter words carry coordinates)
        key_val = (seed + offset * Int64(rng.PHILOX_OFFSET_MIX)).to(Uint64)
        xw = cute.make_rmem_tensor((words_per_blk, mma_m), Uint32)
        cur_w = cute.make_rmem_tensor((mma_m,), Uint32)
        frag_i32 = cute.recast_tensor(tCrA, Int32)
        zero_i32 = Int32(0)
        spans32 = const_expr(tile_k // 32)
        spans64 = const_expr(tile_k // 64)

        def copy_block(stage_idx, b, k_tile):
            load_block(stage_idx, b, k_tile)
            # Canonical 64-k word index; refresh at each 64-k boundary (or
            # every 32-k span boundary when tile_k % 64 != 0).
            if const_expr(tile_k_mult64):
                need_gen = const_expr(b % 4 == 0)
                k64 = k_tile * spans64 + const_expr(b // 4)
            else:
                need_gen = const_expr(b % 2 == 0)
                k64 = (k_tile * spans32 + const_expr(b // 2)) >> 1

            if const_expr(need_gen):
                blk = (k64 >> blk_shift) if const_expr(blk_shift > 0) else k64
                if const_expr(uses_cache):
                    prev_blk = cached_blk[0]
                    for ma in cutlass.range_constexpr(mma_m):
                        if const_expr(words_per_blk == 4):
                            w0, w1, w2, w3 = xw[0, ma], xw[1, ma], xw[2, ma], xw[3, ma]
                            if blk != prev_blk:
                                w0, w1, w2, w3 = rng.gen_mask_words(
                                    blk, gm[ma], q_val, key_val, b_planes, k_bits, rounds
                                )
                            xw[0, ma], xw[1, ma], xw[2, ma], xw[3, ma] = w0, w1, w2, w3
                            s0 = (k64 & 1) != 0
                            w01 = w1 if s0 else w0
                            w23 = w3 if s0 else w2
                            cur_w[ma] = w23 if (k64 & 2) != 0 else w01
                        elif const_expr(words_per_blk == 2):
                            w0, w1 = xw[0, ma], xw[1, ma]
                            if blk != prev_blk:
                                w0, w1 = rng.gen_mask_words(
                                    blk, gm[ma], q_val, key_val, b_planes, k_bits, rounds, batch2
                                )
                            xw[0, ma], xw[1, ma] = w0, w1
                            cur_w[ma] = w1 if (k64 & 1) != 0 else w0
                        else:
                            w0 = xw[0, ma]
                            if blk != prev_blk:
                                (w0,) = rng.gen_mask_words(
                                    blk, gm[ma], q_val, key_val, b_planes, k_bits, rounds
                                )
                            xw[0, ma] = w0
                            cur_w[ma] = w0
                    cached_blk[0] = blk
                else:
                    for ma in cutlass.range_constexpr(mma_m):
                        cur_w[ma] = rng.gen_mask_words(
                            blk, gm[ma], q_val, key_val, b_planes, k_bits, rounds
                        )[0]

            # Unpack 8 bits of cur_w[ma] (2 bits per (v1, h) pair) via PRMT sign-bit
            # replication: 0x9988 expands bits {7, 15}; 0xBBAA expands bits {23, 31}.
            b_local = const_expr((b % 4) if tile_k_mult64 else (b & 1))
            for ma in cutlass.range_constexpr(mma_m):
                w = cur_w[ma]
                if const_expr(not tile_k_mult64):
                    half64 = (k_tile * spans32 + const_expr(b // 2)) & 1
                    w = (w << Uint32(4)) if half64 != 0 else w
                for v1 in cutlass.range_constexpr(2):
                    sh = const_expr(2 * b_local + v1)
                    ws = Int32(w << Uint32(sh)) if const_expr(sh > 0) else Int32(w)
                    m0 = prmt(ws, zero_i32, Int32(rng.PRMT_MASK_H0))
                    m1 = prmt(ws, zero_i32, Int32(rng.PRMT_MASK_H1))
                    frag_i32[(0, v1, 0), ma, b] = frag_i32[(0, v1, 0), ma, b] & m0
                    frag_i32[(0, v1, 1), ma, b] = frag_i32[(0, v1, 1), ma, b] & m1

        return copy_block
