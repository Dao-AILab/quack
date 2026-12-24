# Copyright (c) 2026, QuACK team.

import math
from typing import Callable, Literal, Optional, Sequence, Tuple, Type

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Boolean, Int32, const_expr
from cutlass.cute.nvgpu import cpasync
from cutlass.tensor_utils import LayoutEnum

from quack import copy_utils, pipeline_checks
from quack.gemm_kernel.base import GemmBase
from quack.pipeline import PipelineAsync, PipelineClusterAsync, PipelineTmaAsync


class GemmTmaBase(GemmBase):
    """Common TMA descriptor and pipeline helpers for SM90+ GEMM paths."""

    @cute.jit
    def load_tma(
        self,
        pipeline: cutlass.pipeline.PipelineAsync,
        producer_state: cutlass.pipeline.PipelineState,
        copy_fns: Sequence[Optional[Callable]],
        k_tile_cnt: Int32,
        k_tile_start: Int32 | int = 0,
    ) -> cutlass.pipeline.PipelineState:
        # Peek (try_wait) AB buffer empty for k_block = prefetch_k_tile_cnt.
        peek_empty_status = Boolean(True)
        if 0 < k_tile_cnt:
            peek_empty_status = pipeline.producer_try_acquire(producer_state)
        # TMA load
        for k_tile in cutlass.range(k_tile_cnt, unroll=1):
            # Wait for A/B buffers to be empty before loading into them.
            # Also sets the transaction barrier for the A/B buffers.
            pipeline.producer_acquire(producer_state, peek_empty_status)
            tma_bar_ptr = pipeline.producer_get_barrier(producer_state)
            smem_idx = producer_state.index
            for copy_fn in copy_fns:
                if const_expr(copy_fn is not None):
                    copy_fn(k_tile_start + k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr)
            # Mainloop pipeline's producer commit is a NOP for TMA pipelines.
            pipeline.producer_commit(producer_state)
            producer_state.advance()
            peek_empty_status = Boolean(True)
            if k_tile + 1 < k_tile_cnt:
                peek_empty_status = pipeline.producer_try_acquire(producer_state)
        return producer_state

    def _make_gmem_tiled_copy_A(self, dtype, major_mode, num_threads, copy_bits=128):
        atom_async_copy = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            dtype,
            num_bits_per_copy=copy_bits,
        )
        copy_elems = copy_bits // dtype.width
        loads_per_cache_line = 128 * 8 // copy_bits  # 128 bytes per cache line
        shape_dim_1 = cute.size(self.cta_tile_shape_mnk[2]) // copy_elems
        if shape_dim_1 > loads_per_cache_line:
            shape_dim_1 = math.gcd(shape_dim_1, loads_per_cache_line)
        # thread layout for copy
        thread_layout = cute.make_layout(
            (num_threads // shape_dim_1, shape_dim_1), stride=(shape_dim_1, 1)
        )
        if major_mode != LayoutEnum.ROW_MAJOR:
            shape_dim_0 = cute.size(self.cta_tile_shape_mnk[0]) // copy_elems
            if shape_dim_0 > loads_per_cache_line:
                shape_dim_0 = math.gcd(shape_dim_0, loads_per_cache_line)
            thread_layout = cute.make_layout(
                (shape_dim_0, num_threads // shape_dim_0), stride=(1, shape_dim_0)
            )
        # Value layout for copy
        value_layout = (
            cute.make_layout((1, copy_elems))
            if major_mode == LayoutEnum.ROW_MAJOR
            else cute.make_layout((copy_elems, 1))
        )
        return cute.make_tiled_copy_tv(atom_async_copy, thread_layout, value_layout)

    def _varlen_m_zero_fill_a(self, epilogue_args) -> bool:
        """Whether packed A needs ragged TMA OOB zero-fill under varlen_m.

        Generated @gemm_epilogue kernels (_epi_ops_complete=True) are row-wise unless an
        active op sets folds_m=True; hand-written epilogue classes keep zero-fill enabled
        by default unless they opt in with _epi_ops_complete=True.
        """
        if not getattr(type(self), "_epi_ops_complete", False):
            return True
        return any(
            getattr(op, "folds_m", False) and getattr(epilogue_args, op.name, None) is not None
            for op in getattr(type(self), "_epi_ops", ())
        )

    def _tma_view(
        self,
        tensor: cute.Tensor,
        axes: Literal["mk", "nk", "mn"],
        *,
        zero_fill: bool = True,
    ):
        """Bound packed matrices at the sequence end when zero-fill or store masking is needed.

        Apply after any storage recast, just before building the descriptor.
        Gather indexes the original A directly; it doesn't use this view.
        """
        if self.varlen_m and axes in ("mk", "mn") and zero_fill:
            return copy_utils.create_ragged_tensor_for_tma(tensor, ragged_dim=0)
        if self.varlen_k and axes in ("mk", "nk"):
            return copy_utils.create_ragged_tensor_for_tma(tensor, ragged_dim=1)
        return tensor

    def make_tma_epilogue_atoms_and_tensors(
        self,
        mD: Optional[cute.Tensor],
        epilogue_args,
    ):
        if const_expr(self.split_k > 1):
            assert mD is not None, "split_k requires an output tensor D"
        add_to_output = const_expr(
            self.add_to_output
            or (hasattr(epilogue_args, "add_to_output") and epilogue_args.add_to_output)
        )
        # Split-K needs no special D atom: only the finalizing entity stores D (a plain
        # store, or the reduce-add atom with add_to_output, exactly like the non-split
        # kernel); partials travel through the f32 workspace, not through D.
        tma_atom_d, tma_tensor_d = None, None
        if const_expr(mD is not None):
            tma_atom_d, tma_tensor_d = self._make_tma_epi_atoms_and_tensors(
                mD,
                self.epi_smem_layout_staged,
                self.epi_tile,
                op_type="store" if not add_to_output else "add",
            )
        return (tma_atom_d, tma_tensor_d)

    def epilog_gmem_copy_and_partition(
        self,
        atom: cute.CopyAtom | cute.TiledCopy,
        mD_mn: cute.Tensor,
        tile_shape_mn: cute.Tile,
        epi_tile: cute.Tile,
        sD: cute.Tensor,
        tile_coord_mnkl: cute.Coord,
    ) -> Tuple[cute.Tensor, cute.Tensor]:
        gD = cute.local_tile(mD_mn, tile_shape_mn, tile_coord_mnkl[:2])  # (bM, bN)
        tDgD_for_tma_partition = cute.zipped_divide(gD, epi_tile)
        is_s2g = isinstance(
            atom.op, (cpasync.CopyBulkTensorTileS2GOp, cpasync.CopyReduceBulkTensorTileS2GOp)
        )
        src_tensor, dst_tensor = (
            (sD, tDgD_for_tma_partition) if is_s2g else (tDgD_for_tma_partition, sD)
        )
        # NOTE(l2-hints, tried July 2026): a cache_policy kwarg (PTX
        # createpolicy Int64) flows through tma_get_copy_fn -> cute.copy if
        # ever needed — we wired D stores as evict_first here and
        # B loads as evict_last in the mainloop and measured a net REGRESSION
        # (-0.9% plain / -3.5% AG at TP4 16384x4096x8192 settled). Don't
        # retry without profiling data showing D/B L2 residency is the
        # binding constraint (see SM100 load-warp note for details).
        return copy_utils.tma_get_copy_fn(
            atom,
            cta_coord=0,
            cta_layout=cute.make_layout(1),
            src_tensor=src_tensor,
            dst_tensor=dst_tensor,
        )

    def _compute_epi_load_bytes(self, epilogue_args):
        return self.epi_smem_bytes(
            epilogue_args,
            self.cta_tile_shape_mnk,
            self.epi_tile,
            self.epi_smem_warp_shape_mnk(),
        ).c_stage

    def _sched_consumer_arrive_cnt(
        self, warps_per_cta: int, cluster_size: int, per_warp: bool
    ) -> int:
        consumer_arrive_cnt = warps_per_cta * cluster_size
        pipeline_checks.check_arrive_count(
            f"sm{self.arch} sched_pipeline.consumer",
            consumer_arrive_cnt,
            pipeline_checks.async_thread_arrives(
                warps_per_cta, per_warp=per_warp, ctas_routed=cluster_size
            ),
            warps_per_cta=warps_per_cta,
            cluster_size=cluster_size,
        )
        return consumer_arrive_cnt

    def _make_sched_pipeline(self, cluster_size, consumer_arrive_cnt, elect_one_release):
        sched_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        sched_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, consumer_arrive_cnt
        )
        # Plain PipelineAsync on purpose (vs the DSL example's PipelineClcFetchAsync):
        # expect_tx is per-phase mbarrier state, so each mode's producer arms the full
        # barrier as a transaction barrier itself — CLC's multicast try_cancel or
        # STATIC/DYNAMIC's STAS st.async, both arrive_and_expect_tx(16) per CTA — and
        # only the consumer protocol (wait full, elect-one arrive at CTA 0's empty
        # barrier) is shared across modes. A CLC-specific pipeline would hardwire the
        # producer and still need this one for STATIC/DYNAMIC.
        if const_expr(cluster_size == 1):
            return PipelineAsync.create(
                num_stages=self.sched_stage,
                producer_group=sched_pipeline_producer_group,
                consumer_group=sched_pipeline_consumer_group,
                consumer_mask=None,
                defer_sync=True,
                # One arrive per consumer warp (consumer_arrive_cnt counts warps): syncwarp
                # so every lane's slot read is complete, then one elected lane signals.
                elect_one_release=elect_one_release,
            )
        return PipelineClusterAsync.create(
            num_stages=self.sched_stage,
            producer_group=sched_pipeline_producer_group,
            consumer_group=sched_pipeline_consumer_group,
            # Consumers across the cluster arrive at CTA 0's empty barrier.
            consumer_mask=0,
            defer_sync=True,
            elect_one_release=elect_one_release,
            proxy="async" if const_expr(self.use_clc_persistence) else "generic",
        )

    def make_epi_pipeline(
        self,
        tx_count: int,
    ):
        epi_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        # Each warp will contribute 1 to the arrive count
        consumer_arrive_cnt = self.num_epi_warps
        # One arrive per epilogue warp (elected lane), CTA-local barrier; per_warp bound
        # to the elect_one_release flag passed to create below.
        elect_one_release = True
        pipeline_checks.check_arrive_count(
            "epi_pipeline.consumer",
            consumer_arrive_cnt,
            pipeline_checks.async_thread_arrives(self.num_epi_warps, per_warp=elect_one_release),
            num_epi_warps=self.num_epi_warps,
        )
        epi_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, consumer_arrive_cnt
        )
        return PipelineTmaAsync.create(
            num_stages=self.epi_c_stage,
            producer_group=epi_pipeline_producer_group,
            consumer_group=epi_pipeline_consumer_group,
            tx_count=tx_count,
            defer_sync=True,
            elect_one_release=elect_one_release,
            syncwarp_before_release=True,
        )

    def make_epi_store_pipeline(self):
        num_epi_threads = self.num_epi_warps * cute.arch.WARP_SIZE
        epi_store_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_epi_threads)
        return pipeline.PipelineTmaStore.create(
            num_stages=self.epi_stage, producer_group=epi_store_producer_group
        )

    def _make_tma_epi_atoms_and_tensors(
        self,
        tensor_d: cute.Tensor,
        epi_smem_layout_staged: cute.ComposedLayout,
        epi_tile: Tuple[int, int],
        op_type: Literal["store", "load", "add"],
    ) -> Tuple[cute.CopyAtom, cute.Tensor]:
        """Build a descriptor for D or a TileStore/TileLoad."""
        assert op_type in ["load", "store", "add"]
        tensor_d = self._tma_view(tensor_d, "mn")
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        d_cta_v_layout = cute.composition(cute.make_identity_layout(tensor_d.shape), epi_tile)
        op = {
            "load": cpasync.CopyBulkTensorTileG2SOp(),
            "store": cpasync.CopyBulkTensorTileS2GOp(),
            "add": cpasync.CopyReduceBulkTensorTileS2GOp(cpasync.ReductionOp.ADD),
        }[op_type]
        tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
            op, tensor_d, epi_smem_layout, d_cta_v_layout
        )
        return tma_atom_d, tma_tensor_d

    @staticmethod
    def _make_tma_atoms_and_tensors(
        tensor: cute.Tensor,
        smem_layout: cute.ComposedLayout,
        smem_tile: Tuple[int, int],
        mcast_dim: int,
        internal_type: Optional[Type[cutlass.Numeric]] = None,
    ) -> Tuple[cute.CopyAtom, cute.Tensor]:
        """Create TMA atoms and tensors for input tensors.

        ``mcast_dim`` is the size of the operand's multicast group (cluster_N
        for A-side operands, cluster_M for B-side; 1 = no multicast): the
        multicast op variant and the box split (``num_multicast``) are baked
        into the atom, and the copy site must partition over a CTA layout of
        the same size with the matching mask (see ``tma_get_copy_fn``).

        ``internal_type=Int8`` with a packed-fp4 gmem tensor selects the
        16U4_ALIGN8B tensormap (SM120 mixed fp4 x fp8): each 16-element group
        lands as 8 packed-nibble bytes + 8 pad bytes of smem footprint, ready
        for the ldsm.b4x16_p64 unpacking ldmatrix."""
        assert mcast_dim >= 1, f"mcast_dim must be >= 1, got {mcast_dim}"
        op = (
            cpasync.CopyBulkTensorTileG2SOp()
            if mcast_dim == 1
            else cpasync.CopyBulkTensorTileG2SMulticastOp()
        )
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            op,
            tensor,
            smem_layout,
            smem_tile,
            num_multicast=mcast_dim,
            internal_type=internal_type,
        )
        return tma_atom, tma_tensor
