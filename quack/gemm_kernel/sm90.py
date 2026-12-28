# Copyright (c) 2025-2026, QuACK team.

# Based on the cute-dsl example:
# https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/hopper/dense_gemm.py

import math
from functools import partial
from typing import Callable, Optional, Tuple, Type

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import Boolean, Float16, Float32, Int32, const_expr
from cutlass.cute.nvgpu import warpgroup

import quack.sm90_utils as quack_sm90_utils
from quack.gemm_config import SplitKMode
from quack.gemm_kernel.reg_acc import GemmRegAccTmaBase


class GemmSm90(GemmRegAccTmaBase):
    """Hopper WGMMA with descriptor-sourced B and either SMEM or register A."""

    arch = 90
    epi_c_stage_base = 4
    drain_all_load_warps = False

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        a_dtype: Type[cutlass.Numeric],
        tile_shape_mnk: Tuple[int, int] | Tuple[int, int, int],
        cluster_shape_mnk: Tuple[int, int, int],
        pingpong: bool = False,
        is_persistent: bool = True,
        fp8_fast_accum: bool = False,
        gather_A: bool = False,
        use_clc_persistence: bool = False,
        concat_layout: tuple | None = None,
        use_pdl: bool = True,
        split_k: int = 1,
        split_k_mode: int = SplitKMode.SERIAL,
        mma_is_rs: bool = False,
        transform_a: Optional[Callable] = None,
    ):
        assert not use_clc_persistence, "SM90 does not support CLC"
        super().__init__(
            acc_dtype,
            a_dtype,
            tile_shape_mnk,
            cluster_shape_mnk,
            pingpong=pingpong,
            is_persistent=is_persistent,
            gather_A=gather_A,
            use_clc_persistence=use_clc_persistence,
            concat_layout=concat_layout,
            use_pdl=use_pdl,
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
        # A transforms supply registers to WGMMA, never an SMEM descriptor.
        self.mma_is_rs = mma_is_rs or transform_a is not None
        # Transforms own their accumulation policy: an 8-bit-MMA transform
        # (w4a8) does its own scaled per-k-tile promotion (transform.promote),
        # not the plain fp8 slow-accum path.
        self.fp8_slow_accum = not fp8_fast_accum and a_dtype.width == 8 and transform_a is None
        # RS mainloop: A comes from registers (canonical ldmatrix s2r load from smem) instead
        # of the SS descriptor, CUTLASS rs_warpspecialized style — one tile-wide fragment, s2r
        # load of k16 block b+1 interleaved between WGMMA(b) and WGMMA(b+1), one commit group per
        # block, wait_group(mma_k - 2).
        if self.mma_is_rs:
            assert not self.fp8_slow_accum, "mma_is_rs requires 16-bit A for now"

        tile_M, tile_N = self.cta_tile_shape_mnk[:2]
        if not self.pingpong:
            if tile_M not in [64, 128, 192, 256, 320]:
                raise ValueError("CTA tile shape M must be 64/128/192/256/320")
            if tile_M in [192, 320]:  # special case
                tile_N_max = 256 if tile_M == 192 else 160
                if not (tile_N % 32 == 0 and tile_N <= tile_N_max):
                    raise ValueError(
                        f"If tile_m == {tile_M}, CTA tile shape N must be divisible by 32 and <= {tile_N_max}"
                    )
            else:
                if not (
                    (tile_N % 16 == 0 and tile_N <= 256) or (tile_N % 32 == 0 and tile_N <= 512)
                ):
                    raise ValueError(
                        "CTA tile shape N must be divisible by 16 and <= 256, or divisible by 32 and <= 512"
                    )
        else:
            if tile_M not in [64, 128, 192]:
                raise ValueError("CTA tile shape M must be 64/128/192 if pingpong")
            tile_N_max = 256 if tile_M == 64 else (208 if tile_M == 128 else 128)
            if not (tile_N % 16 == 0 and tile_N <= tile_N_max):
                raise ValueError(f"CTA tile shape N must be divisible by 16 and <= {tile_N_max}")

        if self.pingpong:
            self.atom_layout_mnk = (1, 1, 1)
        elif tile_M == 320 or (tile_M == 192 and tile_N > 128):
            # Split N instead of M for wide 192-row tiles and all 320-row tiles.
            self.atom_layout_mnk = (1, 2, 1)
        else:
            self.atom_layout_mnk = (tile_M // 64 if tile_M < 256 else 2, 1, 1)

        groups_per_tile = math.prod(self.atom_layout_mnk)
        self.mma_warp_groups = 2 if self.pingpong else groups_per_tile
        self.acc_regs = tile_M * tile_N // (groups_per_tile * self.num_threads_per_warp_group)
        regs_per_thread = self.acc_regs
        if self.fp8_slow_accum:
            regs_per_thread *= 2
        if self.mma_is_rs:
            # A fragment registers: per-warpgroup M extent x tile_K 16-bit
            # elements across 128 threads. tile_K may still be 0 here
            # (defaulted in _setup_tiled_mma); estimate with 64.
            tile_k_est = self.cta_tile_shape_mnk[2] or 64
            regs_per_thread += (
                (self.cta_tile_shape_mnk[0] // self.atom_layout_mnk[0])
                * tile_k_est
                * 2
                // (self.num_threads_per_warp_group * 4)
            )
        if self.mma_warp_groups == 3:
            self.num_regs_load, self.num_regs_mma = (56, 152) if self.gather_A else (32, 160)
        elif self.gather_A:
            self.num_regs_load, self.num_regs_mma = 56, 224
        else:
            self.num_regs_load, self.num_regs_mma = (
                (24, 240) if regs_per_thread >= 208 else (40, 232)
            )

        self._finish_reg_acc_init(transform_a)

    def _max_ab_stage(self) -> Optional[int]:
        # Without a cluster, pingpong runs slower with the deepest AB pipeline that
        # fits: on H100, bf16 4096x8192xK at K 1024-8192, 4 AB stages vs the 6 that
        # fit is 8-13% faster for 128x128 and 128x160 tiles and 2-8% for 192x128, and
        # neutral for 128x192 (5 fit). Clusters with multicast keep the full depth (4
        # stages is 3-5% slower there), and so do tiles with M or N below 128.
        m, n = self.cta_tile_shape_mnk[:2]
        if self.pingpong and self.cluster_shape_mnk[:2] == (1, 1) and m >= 128 and n >= 128:
            return 4
        return None

    def epi_smem_warp_shape_mnk(self):
        atom_m, atom_n, atom_k = self.atom_layout_mnk
        return (atom_m * 4, atom_n, atom_k)

    def _setup_tiled_mma(self):
        """Select the Hopper SS or RS instruction and resolve the K tile."""
        if (
            self.mma_is_rs
            and self.a_dtype.width != 16
            and not (self.transform_a is not None and self.transform_a.owns_a_layout)
        ):
            raise TypeError("mma_is_rs requires a 16-bit A dtype")
        # The MMA computes A in the constructor-declared a_dtype (self.
        # mma_a_dtype) — a transform never changes that; a layout-owning
        # transform only decouples it from A's STORAGE dtype (self.a_dtype,
        # from the tensor), producing mma_a_dtype fragments from whatever mA
        # holds. The fragment major likewise comes from the tensor layout,
        # except for layout-owning transforms (a blob has no natural major;
        # the transform declares the fragment's).
        a_major_mode = self.a_layout.sm90_mma_major_mode()
        if self.transform_a is not None and self.transform_a.owns_a_layout:
            a_major_mode = self.transform_a.a_major_mode
        self.tiled_mma = sm90_utils.make_trivial_tiled_mma(
            self.mma_a_dtype,
            self.b_dtype,
            a_major_mode,
            self.b_layout.sm90_mma_major_mode(),
            self.acc_dtype,
            self.atom_layout_mnk,
            tiler_mn=(64, self.cta_tile_shape_mnk[1] // self.atom_layout_mnk[1]),
            a_source=(
                warpgroup.OperandSource.RMEM if self.mma_is_rs else warpgroup.OperandSource.SMEM
            ),
        )
        if const_expr(self.atom_layout_mnk[1] > 1):
            # If N dimension is split among 2 WGs, we need to permute the N dimension so
            # that in the epilogue, WG0 and WG1 can write to epi smem of size e.g. (64, 32)
            # containing accumulators that are next to each other in the N dimension.
            # Without permutation WG0 would write to epi smem of size (64, 16) and
            # WG1 would write to a separate epi smem of size (64, 16) that's far away.
            atom_n = self.atom_layout_mnk[1]
            permutation_n = cute.make_ordered_layout(
                (8, self.cta_tile_shape_mnk[1] // atom_n // 8, atom_n), order=(0, 2, 1)
            )
            self.tiled_mma = cute.make_tiled_mma(
                cute.make_mma_atom(self.tiled_mma.op),
                self.atom_layout_mnk,
                permutation_mnk=(None, permutation_n, None),
            )
        mma_inst_shape_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        tile_k = (
            self.cta_tile_shape_mnk[2] if self.cta_tile_shape_mnk[2] > 0 else mma_inst_shape_k * 4
        )
        assert tile_k > 0, "CTA tile K must be positive"
        assert tile_k % mma_inst_shape_k == 0, (
            f"CTA tile K ({tile_k}) must be divisible by MMA instruction K ({mma_inst_shape_k})"
        )
        if self.transform_a is not None and self.transform_a.tile_k is not None:
            assert tile_k == self.transform_a.tile_k, (
                f"transform_a requires tile_K == {self.transform_a.tile_k}, got {tile_k}"
            )
        if self.mma_is_rs:
            # Slot 0 is reloaded while later blocks' WGMMAs are in flight;
            # wait_group(mma_k - 2) guarantees its reader retired only with
            # >= 4 blocks per tile (same floor as CUTLASS rs mixed-input).
            assert tile_k // mma_inst_shape_k >= 4, (
                f"mma_is_rs needs >= 4 k16 blocks per tile, got tile_k={tile_k}"
            )
        self.cta_tile_shape_mnk = (*self.cta_tile_shape_mnk[:2], tile_k)

    def _init_mma_state(
        self, tiled_mma, sA, sB, sAuxA, mAuxA_mkl, sSFA, sSFB, tidx, warp_group_idx
    ):
        warp_group_thread_layout = cute.make_layout(
            self.mma_warp_groups if const_expr(not self.pingpong) else 1,
            stride=self.num_threads_per_warp_group,
        )
        thr_mma = tiled_mma.get_slice(
            warp_group_thread_layout(warp_group_idx if not self.pingpong else 0)
        )

        # Make fragments
        acc, tCrA, tCrB = quack_sm90_utils.partition_fragment_ABC(
            thr_mma, self.cta_tile_shape_mnk, sA, sB
        )
        transform_promote = const_expr(self.transform_a is not None and self.transform_a.promote)
        acc_slow = None
        if const_expr(self.fp8_slow_accum or transform_promote):
            acc_slow = cute.make_rmem_tensor(acc.shape, self.acc_dtype)
        mma_fn = copy_block = promote_fn = None
        if const_expr(not self.mma_is_rs):
            mma_fn = partial(quack_sm90_utils.gemm_w_idx, tiled_mma, acc, tCrA, tCrB)
        else:
            # tCrA is the (unstaged, tile-wide) RS fragment; copy_block is
            # the mainloop's produce seam — canonical ldmatrix s2r load, or
            # a transform's own produce (e.g. blob LDS + dequant)
            if const_expr(self.transform_a is not None):
                copy_block = self.transform_a.make_copy_block(
                    tiled_mma,
                    sA,
                    tCrA,
                    tidx,
                    warp_group_idx,
                    sAux=sAuxA,
                    mAux=mAuxA_mkl if const_expr(self.transform_a.aux_raw) else None,
                )
                if const_expr(transform_promote):
                    # slow-accum transform: WGMMAs write acc as the
                    # per-k-tile wave; the transform folds it into
                    # acc_slow at each tile's drain
                    promote_fn = partial(self.transform_a.promote_acc, acc_slow, acc)
            else:
                copy_block = self.canonical_a_load(tiled_mma, sA, tidx, tCrA)
        return acc, (tCrA, tCrB, acc_slow, mma_fn, copy_block, promote_fn)

    @cute.jit
    def _mma_tile(
        self,
        ab_pipeline,
        ab_read_state,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        mma_ctx: tuple,
        k_tile_start: Int32,
        k_tile_cnt: Int32,
        len_k: Int32,
        k_tile_total: Int32,
        warp_group_idx: Int32,
    ):
        from cutlass.cute.experimental import iket

        tCrA, tCrB, acc_slow, mma_fn, copy_block, promote_fn = mma_ctx
        if const_expr(self.pingpong):
            self.pingpong_barrier_sync(warp_group_idx, stage="mma")
        iket.range_push("mma")
        if const_expr(not self.mma_is_rs):
            ab_read_state = self.mma(
                ab_pipeline,
                ab_read_state,
                mma_fn,
                acc,
                acc_slow,
                k_tile_cnt,
                warp_group_idx,
            )
        else:
            ab_read_state = self.mma_rs_interleaved(
                ab_pipeline,
                ab_read_state,
                tiled_mma,
                acc,
                k_tile_cnt,
                warp_group_idx,
                copy_block,
                tCrA,
                tCrB,
                k_tile_start=k_tile_start,
                promote_fn=promote_fn,
            )
            if const_expr(promote_fn is not None):
                # the epilogue reads acc (mirrors fp8_slow_accum)
                if k_tile_cnt > 0:
                    acc.store(acc_slow.load())
        if const_expr(self.varlen_k or self.split_k > 1 or self._k_zero):
            if k_tile_cnt == 0:
                acc.fill(0.0)
        iket.range_pop()
        return ab_read_state

    def canonical_a_load(self, tiled_mma, sA, tidx, tCrA):
        """Canonical ldmatrix load for register-sourced A."""
        return quack_sm90_utils.canonical_a_load_s2r(
            tiled_mma, sA, tidx, tCrA, position_independent=True
        )

    @cute.jit
    def mma(
        self,
        ab_pipeline: cutlass.pipeline.PipelineAsync,
        ab_read_state: cutlass.pipeline.PipelineState,
        mma_fn: Callable,
        acc: cute.Tensor,
        acc_slow: Optional[cute.Tensor],
        k_tile_cnt: Int32,
        warp_group_idx: Int32,
    ) -> cutlass.pipeline.PipelineState:
        # Prologue MMAs
        k_pipe_mmas = 1
        ab_release_state = ab_read_state.clone()
        num_prologue_mma = min(k_pipe_mmas, k_tile_cnt)
        peek_ab_full_status = Boolean(True)
        if 0 < k_tile_cnt:
            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
        zero_init = Boolean(True)
        for k_tile in cutlass.range(num_prologue_mma):
            # Wait for A/B buffer to be ready
            ab_pipeline.consumer_wait(ab_read_state, peek_ab_full_status)
            if const_expr(self.gather_A):
                # Bridge cp.async (generic proxy) writes to SS wgmma (async proxy)
                # per PTX memory model (NVIDIA/cutlass#3799/#3948).
                cute.arch.fence_view_async_shared()
            mma_fn(A_idx=ab_read_state.index, B_idx=ab_read_state.index, zero_init=zero_init)
            zero_init = Boolean(False)
            ab_read_state.advance()
            peek_ab_full_status = Boolean(True)
            if k_tile + 1 < k_tile_cnt:
                peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
        # If k_tile_cnt == 0, this is not correct. But we will set acc to 0 in the mainloop
        # in that case.
        if const_expr(self.fp8_slow_accum):
            warpgroup.wait_group(0)
            acc_slow.store(acc.load())

        # MAINLOOP
        for k_tile in cutlass.range(num_prologue_mma, k_tile_cnt, unroll=1):
            # Wait for TMA copies to complete
            ab_pipeline.consumer_wait(ab_read_state, peek_ab_full_status)
            if const_expr(self.gather_A):
                cute.arch.fence_view_async_shared()
            if const_expr(self.fp8_slow_accum):
                zero_init = Boolean(True)
            mma_fn(A_idx=ab_read_state.index, B_idx=ab_read_state.index, zero_init=zero_init)
            zero_init = Boolean(False)
            # Wait on the wgmma barrier for previous k_pipe_mmas wgmmas to complete
            if const_expr(not self.fp8_slow_accum):
                warpgroup.wait_group(k_pipe_mmas)
            else:
                warpgroup.wait_group(0)
                acc_slow.store(acc_slow.load() + acc.load())
            ab_pipeline.consumer_release(ab_release_state)
            ab_read_state.advance()
            ab_release_state.advance()
            peek_ab_full_status = Boolean(True)
            if k_tile + 1 < k_tile_cnt:
                peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
        if const_expr(self.pingpong):
            # Cue for next WG's MMA to start
            self.pingpong_barrier_arrive(1 - warp_group_idx, stage="mma")
        if const_expr(not self.fp8_slow_accum):
            # fp8_slow_accum would already called wait_group(0) inside the loop
            warpgroup.wait_group(0)
        for k_tile in cutlass.range(num_prologue_mma, unroll=1):
            ab_pipeline.consumer_release(ab_release_state)
            ab_release_state.advance()
        if const_expr(self.fp8_slow_accum):
            acc.store(acc_slow.load())
        return ab_read_state

    @cute.jit
    def _rs_wgmma_block(
        self,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        stage_idx: Int32,
        b: cutlass.Constexpr[int],
        zero_init: cutlass.Constexpr[bool] = False,
    ):
        """One k16 block's WGMMAs as their own commit group (b is a static
        Python int: register indexing)."""
        warpgroup.fence()
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        mma_atom.set(warpgroup.Field.ACCUMULATE, not zero_init)
        cute.gemm(mma_atom, acc, tCrA[None, None, b], tCrB[None, None, b, stage_idx], acc)
        warpgroup.commit_group()

    @cute.jit
    def mma_rs_interleaved(
        self,
        ab_pipeline: cutlass.pipeline.PipelineAsync,
        ab_read_state: cutlass.pipeline.PipelineState,
        tiled_mma: cute.TiledMma,
        acc: cute.Tensor,
        k_tile_cnt: Int32,
        warp_group_idx: Int32,
        copy_block: Callable,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        k_tile_start: Int32 = 0,
        promote_fn: Optional[Callable] = None,
    ) -> cutlass.pipeline.PipelineState:
        """RS mainloop, CUTLASS sm90 rs_warpspecialized scheme: one tile-wide
        fragment, produce of block k+1 (``copy_block(stage, k, k_tile)`` — the
        canonical ldmatrix s2r load, or a transform's decode; ``k_tile`` the
        GLOBAL k-tile index of the produced block, split-k correct via
        ``k_tile_start``) issued between
        WGMMA(k) and WGMMA(k+1), one commit group per k16 block,
        wait_group(mma_k - 2) after each — the deepest safe wait: producing a
        slot overwrites registers whose previous reader is mma_k - 2 commit
        groups back. The produce is the caller's; the WGMMA issue and
        commit-group discipline stay here — the wait/reload safety argument
        counts THESE groups. Slot 0 is reloaded from the NEXT stage during
        the current tile's last block under the same bound. A stage is
        released at block mma_k - 3 of the following tile, the first point
        where the wait guarantees all of its WGMMAs retired (mma_k >= 4
        asserted at setup; for the canonical 4-block tile this is CUTLASS's
        wait<2> / release-at-block-1).

        ``promote_fn`` (slow-accum transforms, e.g. w4a8): acc becomes the
        per-k-tile WAVE accumulator — zero-init at every tile's block 0,
        wait_group(0) after its last block, then ``promote_fn(zero_init=
        first_tile)`` folds it into the transform's persistent accumulator.
        The drain is issued AFTER the next tile's slot-0 preload, so the
        preload's LDS + decode run under the draining WGMMAs; the caller
        copies the persistent accumulator back into acc afterwards. Per-tile
        drains only strengthen the wait/release bounds above, so the block
        schedule is unchanged."""
        mma_k = const_expr(cute.size(tCrA.shape[2]))
        promote = const_expr(promote_fn is not None)
        wgmma_block = partial(self._rs_wgmma_block, tiled_mma, acc, tCrA, tCrB)
        ab_release_state = ab_read_state.clone()
        peek = Boolean(True)
        kt = Int32(k_tile_start)  # global k-tile index of the tile being produced
        # ---- first k-tile: the produces run ahead of the WGMMAs, no reload
        # hazard, so no waits inside the block loop ----
        if 0 < k_tile_cnt:
            ab_pipeline.consumer_wait(ab_read_state, ab_pipeline.consumer_try_wait(ab_read_state))
            stage = ab_read_state.index
            ab_read_state.advance()
            if 1 < k_tile_cnt:
                peek = ab_pipeline.consumer_try_wait(ab_read_state)
            copy_block(stage, 0, kt)
            for k in cutlass.range_constexpr(mma_k - 1):
                copy_block(stage, k + 1, kt)
                wgmma_block(stage, k, zero_init=k == 0)
            wgmma_block(stage, mma_k - 1, zero_init=False)
        # Preload slot 0 of the second tile: wait(mma_k - 1) retires exactly its reader (this
        # tile's block-0 group); the steady loop's first produce additionally needs block 1's
        # group retired, hence the post-copy wait(mma_k - 2)
        if 1 < k_tile_cnt:
            ab_pipeline.consumer_wait(ab_read_state, peek)
            warpgroup.wait_group(mma_k - 1)
            copy_block(ab_read_state.index, 0, kt + 1)
            if const_expr(not promote):
                warpgroup.wait_group(mma_k - 2)
        if const_expr(promote):
            if 0 < k_tile_cnt:
                warpgroup.wait_group(0)
                promote_fn(zero_init=True)
        # ---- steady tiles (all but the first and last) ----
        for _ in cutlass.range(max(k_tile_cnt - 2, 0), unroll=1):
            kt += 1
            stage = ab_read_state.index
            ab_read_state.advance()
            for k in cutlass.range_constexpr(mma_k):
                if const_expr(k == 0):
                    peek = ab_pipeline.consumer_try_wait(ab_read_state)
                if const_expr(k == mma_k - 1):
                    # ab_read_state advanced at tile start: its index is the
                    # NEXT tile's stage, used only for this slot-0 preload
                    ab_pipeline.consumer_wait(ab_read_state, peek)
                    copy_block(ab_read_state.index, 0, kt + 1)
                else:
                    copy_block(stage, k + 1, kt)
                wgmma_block(stage, k, zero_init=const_expr(promote) and k == 0)
                # In promote mode the previous tile is fully drained, so
                # produces of slots 1.. have no pending reader; the only
                # required intra-tile wait is the one before the slot-0
                # preload (retire this tile's block-0 group) — the rest are
                # pure DEPBAR overhead.
                if const_expr(not promote or k == mma_k - 2):
                    warpgroup.wait_group(mma_k - 2)
                if const_expr(k == mma_k - 3):
                    # earliest block whose wait leaves only THIS tile's groups pending. Eg for
                    # mma_k = 4, at k == 1, we have called wait_group(2), so the only
                    # outstanding MMAs are the current k_tile with k=0, 1, which means that the
                    # previous k_tile has retired and its stage can be released.
                    # (Promote mode: the previous tile retired at its drain.)
                    ab_pipeline.consumer_release(ab_release_state)
                    ab_release_state.advance()
            if const_expr(promote):
                warpgroup.wait_group(0)
                promote_fn()
        # ---- last tile (slot 0 already loaded; nothing to prefetch) ----
        if 1 < k_tile_cnt:
            kt += 1
            stage = ab_read_state.index
            ab_read_state.advance()
            for k in cutlass.range_constexpr(mma_k - 1):
                copy_block(stage, k + 1, kt)
                wgmma_block(stage, k, zero_init=const_expr(promote) and k == 0)
                if const_expr(not promote):
                    warpgroup.wait_group(mma_k - 2)
                if const_expr(k == mma_k - 3):
                    ab_pipeline.consumer_release(ab_release_state)
                    ab_release_state.advance()
            wgmma_block(stage, mma_k - 1, zero_init=False)
        if const_expr(self.pingpong):
            # Cue for next WG's MMA to start
            self.pingpong_barrier_arrive(1 - warp_group_idx, stage="mma")
        # Drain all WGMMAs and release the final stage
        warpgroup.wait_group(0)
        if const_expr(promote):
            if 1 < k_tile_cnt:
                promote_fn()
        if 0 < k_tile_cnt:
            ab_pipeline.consumer_release(ab_release_state)
            ab_release_state.advance()
        return ab_read_state

    @staticmethod
    def _compute_tile_shape_or_override(
        cta_tile_shape_mnk: Tuple[int, int, int],
        atom_layout_mnk: Tuple[int, int, int],
        element_type: Optional[Type[cutlass.Numeric]] = None,
        epi_tile_override: Tuple[int, int] | None = None,
    ) -> Tuple[int, int]:
        """Compute the epilogue tile shape or use override if provided.

        :param cta_tile_shape_mnk: CTA tile shape (M,N,K)
        :type cta_tile_shape_mnk: Tuple[int, int, int]
        :param element_type: Data type of elements
        :type element_type: type[cutlass.Numeric]
        :param is_cooperative: Whether to use cooperative approach
        :type is_cooperative: bool
        :param epi_tile_override: Optional override for epilogue tile shape
        :type epi_tile_override: Tuple[int, int] or None

        :return: Computed epilogue tile shape
        :rtype: Tuple[int, int]
        """
        if epi_tile_override is not None:
            return epi_tile_override
        if cta_tile_shape_mnk[0] % 128 == 0 and atom_layout_mnk[0] > 1:
            tile_m = math.gcd(128, cute.size(cta_tile_shape_mnk, mode=[0]))
            tile_n = math.gcd(32, cute.size(cta_tile_shape_mnk, mode=[1]))
        elif cta_tile_shape_mnk[0] % 192 == 0 and atom_layout_mnk[0] > 1:
            tile_m = math.gcd(192, cute.size(cta_tile_shape_mnk, mode=[0]))
            tile_n = math.gcd(32, cute.size(cta_tile_shape_mnk, mode=[1]))
        else:
            # In the case of tile shape 128 x N but atom_layout 1 x 2, we need to set
            # epi_tile_m = 64. If epi_tile_m = 128, the epilogue would iterate along the
            # M dimension first, then move to the N dimension. But the accumulator in registers
            # iterate along the N dimension first, then move to the M dimension.
            # We could change the epilogue to accommodate this,
            # but it's easier to just set epi_tile_m = 64.
            n_perf = 64 if element_type is not None and element_type.width == 8 else 32
            tile_m = math.gcd(64, cute.size(cta_tile_shape_mnk, mode=[0]))
            tile_n = math.gcd(n_perf, cute.size(cta_tile_shape_mnk, mode=[1]))
        return (tile_m, tile_n)

    @staticmethod
    def is_valid_dtypes(
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        acc_dtype: Type[cutlass.Numeric],
        d_dtype: Optional[Type[cutlass.Numeric]],
        a_major: str,
        b_major: str,
    ) -> bool:
        """
        Check if the dtypes are valid

        :param a_dtype: The data type of tensor A
        :type a_dtype: Type[cutlass.Numeric]
        :param b_dtype: The data type of tensor B
        :type b_dtype: Type[cutlass.Numeric]
        :param acc_dtype: The data type of the accumulator
        :type acc_dtype: Type[cutlass.Numeric]
        :param d_dtype: The data type of the output tensor
        :type d_dtype: Type[cutlass.Numeric]
        :param a_major: major mode of tensor A
        :type a_major: str
        :param b_major: major mode of tensor B
        :type b_major: str

        :return: True if the dtypes are valid, False otherwise
        :rtype: bool
        """
        is_valid = True
        if a_dtype not in {Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}:
            is_valid = False
        # tested b_dtype
        if b_dtype not in {Float16, cutlass.BFloat16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}:
            is_valid = False
        if acc_dtype not in {Float32, Float16}:
            is_valid = False
        # tested d_dtype
        if d_dtype not in {
            None,
            Float32,
            Float16,
            cutlass.BFloat16,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
        }:
            is_valid = False
        # make sure a_dtype == b_dtype for Float16
        if a_dtype.width == 16 and a_dtype != b_dtype:
            is_valid = False
        # make sure a_dtype.width == b_dtype.width (i.e, Float8E4M3FN or Float8E5M2)
        if a_dtype.width != b_dtype.width:
            is_valid = False

        # for Float8 types, this implementation only supports k-major layout
        if (a_dtype.width == 8 and a_major != "k") or (b_dtype.width == 8 and b_major != "k"):
            is_valid = False
        return is_valid
