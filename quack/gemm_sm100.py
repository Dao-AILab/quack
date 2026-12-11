# Copyright (c) 2025-2026, QuACK team.
# Based on the cute-dsl example:
# https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py

from typing import Optional, Type, Tuple, Union, Callable, Literal
from dataclasses import dataclass
from functools import partial

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
from quack.umma_dynamic import (
    instr_desc_f16,
    instr_desc_mxf4nvf4,
    instr_desc_mxf8f6f4,
    tcgen05_fence_after_thread_sync,
    umma_f16_2sm,
    umma_mxf4nvf4_2sm,
    umma_mxf8f6f4_2sm,
)
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu.warp import (
    LdMatrix8x8x16bOp,
    LdMatrix16x16x8bOp,
    StMatrix8x8x16bOp,
    StMatrix16x8x8bOp,
)
from cutlass import Int32, Uint32, Float32, Boolean, const_expr
from cutlass.cutlass_dsl import if_generate, select_
from cutlass.tensor_utils import LayoutEnum
from cutlass.cute.experimental import iket, is_preferred_cluster


from quack.pipeline import (
    PipelineAsync as QuackPipelineAsync,
    PipelineClusterAsync,
    PipelineCpAsync,
    PipelineTmaUmma,
    PipelineTmaCpAsyncUmma,
    PipelineUmmaAsync,
)
from quack.sync import mbarrier_arrive_release_cluster, mbarrier_wait_cluster
from quack.dsl.smem_struct import Reserved, partitioned_struct
from quack.tile_scheduler import TileSchedulerOptions
from quack.varlen_utils import VarlenArguments, VarlenManager
from quack.cute_dsl_utils import per_cta_smem_capacity
from quack.gemm_base import DistOp, DistOpCtx, GemmTmaBase, NamedBarrierGemm
from quack.gemm_config import SplitKMode, is_2cta_sm100
from quack import layout_utils
from quack import pipeline_checks
import quack.copy_utils as copy_utils
import quack.sm100_utils as quack_sm100_utils
from quack.sm100_utils import MmaKind
from quack.epilogue.quantize_out import active_row_sfd_reqs
from quack.layout_utils import tile_atom_to_shape_SF_strided


# TOMBSTONE — AllGather+GEMM arrival-gate placement experiment (2026-07-15,
# MEASURED NEGATIVE, code removed; do not retry). Tried: the SCHEDULER warp
# spins on the shard flag after decoding each CLC work tile (before its next
# query) INSTEAD of the AB-load warp gating before a tile's first TMA (the
# shipped design). It is structurally NOT a gate: under CLC persistence the
# multicast response lands in every CTA's smem directly from hardware (no
# STAS publish step by the sched warp), so there is no pre-commit window and
# the sched warp's spin cannot order any load warp's TMA behind flag
# arrival — the load warps free-run on already-multicast (and initial
# blockIdx-derived) tiles. Measured on B300 TP2 (tests) + TP4 ce_push
# (bench: 100 warmup + 500 timed, one event pair, cross-rank max, randn/8
# bf16, tile 128x256 cluster (2,1)):
#   - correctness: EVERY AG case fails (err ~5-12 vs tol ~0.016, delayed AND
#     non-delayed copies; gathered_err=0 — the transport delivered, the GEMM
#     consumed early).
#   - (8192,2048,8192) gating-bound corner: 258.6us vs 284.8/285.4us
#     (roof ~200) — the racy free-run recovers ~26us of the gate cost, an
#     UPPER BOUND for any scheme that moves gating off the load warp's
#     critical path (a correct one must add sync this version doesn't pay).
#   - (16384,4096,8192): 962.0 vs 961.1/964.7us; (32768,2048,8192): 993.7 vs
#     997.0/995.3us — parity within A/B/A drift, so the load-warp gate costs
#     ~nothing where NVLink delivery fits the GEMM window (matches the
#     overhead model in quack/distributed/all_gather.py's docstring).

"""
A high-performance persistent batched dense GEMM example for the NVIDIA Blackwell SM100 architecture
using CUTE DSL.
- Matrix A is MxKxL, L is batch dimension, A can be row-major("K") or column-major("M")
- Matrix B is NxKxL, L is batch dimension, B can be row-major("N") or column-major("K")
- Matrix C is MxNxL, L is batch dimension, C can be row-major("N") or column-major("M")

This GEMM kernel supports the following features:
    - Utilizes Tensor Memory Access (TMA) for efficient memory operations
    - Utilizes Blackwell's tcgen05.mma for matrix multiply-accumulate (MMA) operations (including 2cta mma instructions)
    - Implements TMA multicast with cluster to reduce L2 memory traffic
    - Support persistent tile scheduling to better overlap memory load/store with mma between tiles
    - Support warp specialization to avoid explicit pipelining between mainloop load and mma
    - Mixed preferred/fallback cluster launches under CLC persistence: when the driver cannot
      co-schedule a full preferred cluster it launches fallback-shaped clusters ((2, 1) for 2-CTA
      MMA, (1, 1) otherwise) instead of serializing; one kernel body selects the shape-specific
      load TMA atoms, multicast masks and barrier arrive counts at runtime

This GEMM works as follows:
1. DMA warp: Load A and B matrices from global memory (GMEM) to shared memory (SMEM) using TMA operations.
2. MMA warp: Perform matrix multiply-accumulate (MMA) operations using tcgen05.mma instruction.
3. EPILOGUE warp:
    - Load completed accumulator from tensor memory (TMEM) to registers (RMEM) using tcgen05.ld.
    - Type convert C matrix to output type.
    - Optionally store C matrix from registers (RMEM) to shared memory (SMEM) to global memory (GMEM) with TMA operations,
      or directly store C matrix from registers (RMEM) to global memory (GMEM) without TMA operations.

SM100 tcgen05.mma instructions operate as follows:
- Read matrix A from SMEM
- Read matrix B from SMEM
- Write accumulator to TMEM
The accumulator in TMEM must then be loaded to registers before writing back to GMEM.

Constraints:
* Supported input data types: fp16, bf16, tf32, int8, uint8, fp8 (e4m3fn, e5m2),
  see detailed valid dtype combinations in below GemmSm100 class documentation
* A/B tensor must have the same data type
* Mma tiler M must be 64/128 (use_2cta_instrs=False) or 128/256 (use_2cta_instrs=True)
* Mma tiler N must be 32-256, step 32
* Cluster shape M/N must be positive and power of 2, total cluster size <= 16
* The contiguous dimension of A/B/C tensors must be at least 16 bytes aligned,
  i.e, number of elements is a multiple of 4, 8, and 16 for TFloat32,
  Float16/BFloat16, and Int8/Uint8/Float8, respectively.
"""


# canonical home moved to gemm_base (shared with the SM120 blockscaled path)
from quack.gemm_base import reinterpret_packed_fp6 as _reinterpret_packed_fp6  # noqa: E402


_UNSET = object()


@dataclass(frozen=True)
class _LoadMcastGeometry:
    """TMA load geometry of ONE cluster shape: this CTA's coordinate in the cluster
    layout, the CTA layouts the loads partition over, and the multicast masks."""

    coord_vmnk: tuple
    a_cta_layout: cute.Layout
    b_cta_layout: cute.Layout
    a_mcast_mask: Optional[cutlass.Int16]
    b_mcast_mask: Optional[cutlass.Int16]
    sfb_mcast_mask: Optional[cutlass.Int16]
    sfb_coord_vmnk: Optional[tuple]
    sfb_cta_layout: Optional[cute.Layout]


def _select_copy_fn(
    is_pref: Boolean, copy_pref: Optional[Callable], copy_fallback: Optional[Callable]
):
    """Copy fn that issues the preferred or the fallback atom's copy per the runtime
    cluster shape. None fallback = the atoms are equivalent, use the preferred one."""
    if copy_fallback is None:
        return copy_pref

    def copy_selected(*args, **kwargs):
        if_generate(
            is_pref,
            lambda: copy_pref(*args, **kwargs),
            lambda: copy_fallback(*args, **kwargs),
        )

    return copy_selected


def _select_i32(pred: Boolean, if_value: int, else_value: int) -> Int32:
    return Int32(select_(pred, Int32(if_value), Int32(else_value)))


class GemmSm100(GemmTmaBase):
    """This class implements batched matrix multiplication (C = A x B) with support for various data types
    and architectural features specific to Blackwell GPUs with persistent tile scheduling and warp specialization.

    Warp roles and pipeline schedule (arrive counts validated by quack.pipeline_checks
    at construction; per-role acquire/work/commit timelines, one line per pipeline stage):

    Roles per CTA: epilogue warps (num_epi_warps, ids 0..n-1) | MMA warp | AB-load warp(s)
    (1, or 4 cp.async warps when gather_A) | C-load warp (when C) | scheduler warp |
    A-prefetch warp (gather_A only).

    Pipelines (producer role -> consumer role):
      ab       TmaUmma:  AB-load -> MMA.       full: TMA tx bytes (+cp.async lane arrives
               when gather_A); empty: 1 hw tcgen05.commit per A/B-mcast peer CTA.
      acc      UmmaAsync: MMA -> epilogue.     full: 1 hw commit; empty: 1 arrive per epi
               warp (elected lane), x2 CTAs routed to leader when 2-CTA MMA.
      sched    Async:    scheduler -> all warps. full: armed as tx barrier by the producer
               (CLC multicast try_cancel or STAS); empty: 1 arrive per consumer warp,
               every CTA routed to CTA 0.
      epi (C)  TmaAsync: C-load -> epilogue.   full: TMA tx; empty: 1 arrive per epi warp.
      a_pref   Async/CpAsync: A-prefetch -> AB-load (gather_A only). full: 1 elect_one
               arrive (varlen_m + TMA gather, STS -1 for OOB) or 32 cp.async lane arrives;
               empty: 1 arrive per AB-load warp.
      epi_store TmaStore: epilogue TMA-store completion pacing (bulk-group, no mbarrier).

    Per-role timeline (steady state, per scheduled tile / k-stage):
      scheduler: [per tile]  sched.acquire -> CLC try_cancel (arms tx) -> (hw completes)
      AB-load:   [per tile]  sched slot read -> sched.release
                 [per k]     ab.acquire (wait empty + arm tx) -> TMA A,B[,SFA,SFB]
      MMA:       [per tile]  acc.acquire (once, before k loop)
                 [per k]     ab full wait -> tcgen05.mma (k-blocks) -> commit -> ab.release
                 [tile end]  acc.commit (via tcgen05.commit)
      epilogue:  [per tile]  acc.wait -> per epi subtile: tmem load -> epi_store.acquire
                 -> smem -> TMA store -> acc.release (elected, after last read)
      C-load:    [per tile]  per epi subtile: epi.acquire (arm tx) -> TMA load C

    :param acc_dtype: Data type for accumulation during computation
    :type acc_dtype: type[cutlass.Numeric]
    :param mma_tiler_mnk: Shape of the MMA tile. Pass (M, N) to default K to
        4 MMA instructions, or (M, N, K) to set the K tile size explicitly.
    :type mma_tiler_mnk: Union[Tuple[int, int], Tuple[int, int, int]]
    :param cluster_shape_mn: Cluster dimensions (M,N) for parallel processing
    :type cluster_shape_mn: Tuple[int, int]

    :note: In current version, A and B tensor must have the same data type
        - i.e., Float8E4M3FN for A and Float8E5M2 for B is not supported

    :note: Supported A/B data types:
        - TFloat32
        - Float16/BFloat16
        - Int8/Uint8
        - Float8E4M3FN/Float8E5M2

    :note: Supported accumulator data types:
        - Float32 (for all floating point A/B data types)
        - Float16 (only for fp16 and fp8 A/B data types)
        - Int32 (only for uint8/int8 A/B data types)

    :note: Supported C data types:
        - Float32 (for float32 and int32 accumulator data types)
        - Int32 (for float32 and int32 accumulator data types)
        - Float16/BFloat16 (for fp16 and fp8 accumulator data types)
        - Int8/Uint8 (for uint8/int8 accumulator data types)
        - Float8E4M3FN/Float8E5M2 (for float32 accumulator data types)

    :note: Constraints:
        - MMA tiler M must be 64/128 (use_2cta_instrs=False) or 128/256 (use_2cta_instrs=True)
        - MMA tiler N must be 32-256, step 32
        - Cluster shape M must be multiple of 2 if use_2cta_instrs=True
        - Cluster shape M/N must be positive and power of 2, total cluster size <= 16

    Example:
        >>> gemm = GemmSm100(
        ...     acc_dtype=Float32,
        ...     mma_tiler_mnk=(128, 128),
        ...     cluster_shape_mn=(2, 2)
        ... )
        >>> gemm(mA, mB, mD, max_active_clusters, stream)
    """

    arch = 100
    max_comm_warps = 4  # a distributed operator's comm warps: one more warp group

    EpilogueArguments = GemmTmaBase.EpilogueArguments
    EpilogueParams = GemmTmaBase.EpilogueParams

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        a_dtype: Type[cutlass.Numeric],  # ignored for now
        mma_tiler_mnk: Union[Tuple[int, int], Tuple[int, int, int]],
        cluster_shape_mnk: Tuple[int, int, int],
        sf_vec_size: Optional[int] = None,
        gather_A: bool = False,
        use_tma_gather: bool = False,
        use_clc_persistence: bool = True,
        concat_layout: tuple | None = None,
        use_pdl: bool = True,
        split_k: int = 1,
        split_k_mode: int = SplitKMode.SERIAL,
        # MMA element types when they differ from the tensor (storage/copy) dtypes:
        # packed fp6 crosses the FFI boundary as raw uint8 bytes (torch has no fp6
        # dtype) and is reinterpreted in-kernel to the fp6 MMA type. None: same as
        # the tensor dtype.
        a_mma_dtype: Optional[Type[cutlass.Numeric]] = None,
        b_mma_dtype: Optional[Type[cutlass.Numeric]] = None,
        # The distributed operator (a DistOp): its comm warps come after every GEMM role and run
        # dist_op.comm_warps(); it may take smem and add code at the per-tile gate / publish points.
        dist_op: Optional["DistOp"] = None,
    ):
        """Initializes the configuration for a Blackwell dense GEMM kernel.

        This configuration includes several key aspects:

        1.  MMA Instruction Settings (tcgen05):
            - acc_dtype: Data types for MMA accumulator.
            - mma_tiler_mnk: The (M, N) or (M, N, K) shape of the MMA instruction tiler.
            - use_2cta_instrs: Boolean indicating if the tcgen05 MMA variant
              with cta_group=2 should be used.

        2.  Cluster Shape:
            - cluster_shape_mnk: The (ClusterM, ClusterN) shape of the CTA cluster.

        :param acc_dtype: Data type of the accumulator.
        :type acc_dtype: type[cutlass.Numeric]
        :param mma_tiler_mnk: (M, N) or (M, N, K) shape of the MMA tile.
            If only (M, N) is given, K defaults to 4 * instruction K.
        :type mma_tiler_mnk: Union[Tuple[int, int], Tuple[int, int, int]]
        :param cluster_shape_mnk: Tuple (ClusterM, ClusterN) shape of the cluster.
        :type cluster_shape_mnk: Tuple[int, int]
        """

        self.acc_dtype: Type[cutlass.Numeric] = acc_dtype
        self.a_mma_dtype = a_mma_dtype
        self.b_mma_dtype = b_mma_dtype
        self.sf_vec_size = sf_vec_size
        self.blockscaled = sf_vec_size is not None
        assert len(mma_tiler_mnk) in [2, 3], "MMA tiler must be (M, N) or (M, N, K)"
        self.use_2cta_instrs = is_2cta_sm100(
            mma_tiler_mnk[0], cluster_shape_mnk[0], self.blockscaled
        )
        self.cluster_shape_mnk = cluster_shape_mnk
        assert cluster_shape_mnk[2] == 1, "Cluster shape K must be 1"
        # K dimension: if user provides 3 values, use their K; otherwise default in _setup_attributes
        if len(mma_tiler_mnk) == 3:
            self.mma_tiler = tuple(mma_tiler_mnk)
        else:
            self.mma_tiler = (*mma_tiler_mnk, 0)
        self.is_persistent = True
        self.use_clc_persistence = use_clc_persistence
        self._clc_throttle_barrier_override = _UNSET
        # Tests can request a plain launch of the mixed kernel at the fallback shape.
        self._force_fallback_branch = False
        # Host-specialized dense K=0 (build_gemm_epi_plan sets this via
        # post_init_attrs when the contraction dim is statically 0): the
        # epilogue zeroes the accumulator instead of loading stale TMEM.
        # A runtime k_len==0 branch there costs ~0.5% on small dense GEMMs
        # (branch + fill materialization in every epi subtile), so dense
        # K>0 cubins stay identical to the pre-fix ones.
        self._k_zero = False
        self.epi_m_major = True
        self.gather_A = gather_A
        self.concat_layout = concat_layout or ()
        self.use_tma_gather = use_tma_gather
        self.use_pdl = use_pdl
        if gather_A:
            assert cluster_shape_mnk[1] == 1, "Cluster shape N must be 1 for gather A "
        if use_tma_gather:
            assert gather_A, "TMA gather requires gather_A=True"
        self._init_split_k(split_k, split_k_mode)
        if split_k > 1 and self.blockscaled:
            # Block-scaled composes with the finalizer-only split-K device path as-is:
            # the SF (scale-factor) TMA loads ride the same k_tile_start-offset copy_fn
            # list as A/B, and the accumulator is already descaled f32 before the
            # epilogue, so summing raw f32 partials over disjoint K-ranges is exact.
            # SEPARATE additionally needs a block-scaled-reachable reduction kernel, which
            # the block-scaled host does not yet wire.
            assert self.split_k_mode != SplitKMode.SEPARATE, (
                "block-scaled split_k does not support SEPARATE yet; use SERIAL or PARALLEL"
            )

        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE

        self.num_ab_load_warps = 1 if not self.gather_A else 4
        self.occupancy = 1
        # Set specialized warp ids
        self.epi_warps_per_accumulator = 4
        num_epi_warps = self.epi_warps_per_accumulator
        self.epilog_warp_id = tuple(range(num_epi_warps))
        self.mma_warp_id = len(self.epilog_warp_id)
        self.ab_load_warp_id = self.mma_warp_id + 1
        self.epi_load_warp_id = self.ab_load_warp_id + self.num_ab_load_warps
        self.scheduler_warp_id = self.epi_load_warp_id + 1
        # For gather_A: separate A-index prefetch warp (was the empty warp)
        self.a_prefetch_warp_id = self.scheduler_warp_id + 1 if self.gather_A else None
        # Comm warps: a new group after every other role (they join no GEMM pipeline)
        first_comm = (self.a_prefetch_warp_id if self.gather_A else self.scheduler_warp_id) + 1
        num_comm_warps = 0
        if dist_op is not None:
            cta_tile_m = self.mma_tiler[0] // (2 if self.use_2cta_instrs else 1)
            num_comm_warps = dist_op.pick_num_comm_warps(
                (cta_tile_m, *self.mma_tiler[1:]), self.max_comm_warps
            )
        comm_warp_ids = range(first_comm, first_comm + num_comm_warps)
        self.dist_op_setup(dist_op, comm_warp_ids, static_schedule=not use_clc_persistence)
        self.num_epi_warps = len(self.epilog_warp_id)
        self.epilogue_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierGemm.Epilogue),
            num_threads=self.num_epi_warps * cute.arch.WARP_SIZE,
        )
        # Register reallocation for gather_A (3 warp groups, 504 regs total, 168 per WG default).
        # Heavy epilogues (e.g. colvec_reduce in DGated) override these to avoid register spilling.
        # Without gather_A there are only 2 WGs (512 total, 256 per WG = max), no reallocation needed.
        self.num_regs_other = 120
        self.num_regs_epi = 256
        self.num_regs_comm = 0
        # dist_op.regs = (epilogue, other, comm) reallocates for the comm group the way gather_A does for
        # its third group; None = the compiler's even split
        self.realloc_regs = self.gather_A or self.dist_op.regs is not None
        if self.dist_op.regs is not None:
            self.num_regs_epi, self.num_regs_other, self.num_regs_comm = self.dist_op.regs
        extra_warp_ids = (self.a_prefetch_warp_id,) if self.gather_A else ()
        self.threads_per_cta = cute.arch.WARP_SIZE * (
            self.num_ab_load_warps
            + len(
                (
                    self.mma_warp_id,
                    self.epi_load_warp_id,
                    self.scheduler_warp_id,
                    *self.epilog_warp_id,
                    *extra_warp_ids,
                    *self.comm_warp_ids,
                )
            )
        )
        # Multiple of 4 warps to increase/decrease number of registers (no reallocation: any warp count,
        # e.g. an operator's 2 comm warps on a short stripe)
        assert self.threads_per_cta % 128 == 0 or not self.realloc_regs
        # the epilogue's increase is served only by what this CTA's other warps release
        if self.realloc_regs:
            cap = 65536 // self.threads_per_cta // 8 * 8
            num_other_warps = (
                self.threads_per_cta // cute.arch.WARP_SIZE - self.num_epi_warps - num_comm_warps
            )
            assert self.num_epi_warps * (self.num_regs_epi - cap) <= num_other_warps * (
                cap - self.num_regs_other
            ) + num_comm_warps * (cap - self.num_regs_comm), (
                "register split exceeds what the other warps release"
            )

    # CLC-derived state is computed from the CURRENT persistence settings
    # (is_persistent and use_clc_persistence) on every access, never frozen in
    # __init__: the public post_init_attrs hook setattr's knobs on the
    # constructed gemm object pre-trace, and the scheduler mode resolves from
    # the final values (gemm_base.get_scheduler_arguments -> PersistenceMode.NONE
    # when not is_persistent, CLC only when is_persistent and use_clc_persistence)
    # — a frozen fallback/throttle would desync from it (non-CLC scheduler +
    # fallback launch duplicates tiles and signals nonexistent peer ranks; CLC
    # without the throttle over-cancels).

    @property
    def fallback_cluster_shape_mnk(self) -> Optional[Tuple[int, int, int]]:
        # If a full cluster doesn't fit, CLC may launch the smallest cluster
        # that keeps the MMA intact. It divides the preferred shape along
        # each axis.
        fallback_mnk = (2 if self.use_2cta_instrs else 1, 1, 1)
        if (
            self.is_persistent
            and self.use_clc_persistence
            and tuple(self.cluster_shape_mnk) != fallback_mnk
        ):
            return fallback_mnk
        return None

    @property
    def clc_throttle_barrier(self) -> Optional[pipeline.NamedBarrier]:
        # CLC throttle: paces query issue to tile consumption so the
        # multi-stage lookahead can't over-cancel the pending pool. Producer
        # = CTA0 load warp (arrive per tile started), consumer = CTA0
        # scheduler warp (sync per query); 2 warps => 64 threads. Lives here
        # (not the scheduler) because a NamedBarrier id is a whole-CTA
        # resource coordinated by NamedBarrierGemm, and the
        # participating-thread count is arch-specific (warp layout). A
        # single barrier suffices: the dependency chain commit(k+1) <-
        # fetch(k+1) <- query(k+1) <- sync(k) forces strict
        # producer/consumer alternation, so <= 1 credit is ever outstanding;
        # bar.sync also gives a hardware wakeup vs an mbarrier pipeline's
        # PHASECHK + NANOSLEEP polling.
        if self._clc_throttle_barrier_override is not _UNSET:
            return self._clc_throttle_barrier_override
        if not (self.is_persistent and self.use_clc_persistence):
            return None
        return pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierGemm.ClcThrottle), num_threads=2 * cute.arch.WARP_SIZE
        )

    @clc_throttle_barrier.setter
    def clc_throttle_barrier(self, value: Optional[pipeline.NamedBarrier]) -> None:
        self._clc_throttle_barrier_override = value

    def _mma_inst_bits_k(self, kind: MmaKind) -> int:
        """Operand bits per tcgen05 instruction along K: 256 on SM10x. sm_107 adds 512-bit
        forms of the fp8/fp4 kinds at twice the rate, legal at 128 rows per CTA."""
        arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
        wide = (
            (arch.major, arch.minor) == (10, 7)
            and kind in (MmaKind.F8F6F4, MmaKind.MXF8F6F4, MmaKind.MXF4NVF4)
            # varlen_k groups may end mid wide instruction, whose pad scale is arbitrary.
            and not (kind is MmaKind.MXF8F6F4 and self.varlen_k)
            # varlen_n's runtime-N instructions (umma_dynamic) are the 256-bit forms.
            and not self.varlen_n
            # TMA-unpacked fp4/fp6 operands give wrong results with the 512-bit forms.
            and not (self.a_unpack or self.b_unpack)
            and self.mma_tiler[0] == (256 if self.use_2cta_instrs else 128)
            and self.mma_tiler[2] % (512 // kind.k_element_bits) == 0
        )
        return 512 if wide else 256

    def epi_warp_shape_mnk(self):
        # Mirrors cutlass.utils.blackwell_helpers.compute_epilogue_tile_shape:
        # the epilogue tmem layout uses two M warps and two N warps when the
        # per-CTA M tile is 64 and the kernel uses 2-CTA instructions.
        warp_m, warp_n = (
            (2, 2) if self.cta_tile_shape_mnk[0] == 64 and self.use_2cta_instrs else (4, 1)
        )
        return (warp_m, warp_n, 1)

    def _setup_attributes(self, epilogue_args: EpilogueArguments, varlen_args: VarlenArguments):
        """Set up configurations that are dependent on GEMM inputs

        This method configures various attributes based on the input tensor properties
        (data types, leading dimensions) and kernel settings:
        - Configuring tiled MMA
        - Computing MMA/cluster/tile shapes
        - Computing cluster layout
        - Computing multicast CTAs for A/B
        - Computing epilogue subtile
        - Setting up A/B/C stage counts in shared memory
        - Computing A/B/C shared memory layout
        - Computing tensor memory allocation columns
        """
        self.epi_m_major = self.resolve_epi_m_major(epilogue_args)

        # Compute mma instruction shapes
        # (MMA_Tile_Shape_M, MMA_Tile_Shape_N, MMA_Inst_Shape_K)
        mma_inst_shape_n = self.mma_tiler[1] if self.mma_tiler[1] <= 256 else self.mma_tiler[1] // 2
        self.mma_inst_bits_k = self._mma_inst_bits_k(self.mma_kind)
        self.mma_inst_shape_mnk = (
            self.mma_tiler[0],
            mma_inst_shape_n,
            self.mma_inst_bits_k // self.mma_kind.k_element_bits,
        )
        # varlen_n: each tile's MMAs carry a runtime instruction descriptor with N = its block's
        # rows rounded to 16 (quack.umma_dynamic); the compiled tiled_mma only sizes smem / tmem.
        self.varlen_n_granule = 16
        if const_expr(varlen_args.mCuSeqlensN is not None):
            assert self.mma_tiler[1] <= 256 and self.cluster_shape_mnk[1] == 1, (
                "varlen_n needs tile_n <= 256 (one MMA instruction) and cluster_n == 1"
            )
            if self.blockscaled:
                # B's scale factors live in per-block atoms (VarlenManager.offset_block_SFB): every
                # tile's SF window starts at an atom boundary, so no misaligned-start correction.
                self.sfb_n_atom_misaligned = False
            mxfp8 = (
                self.blockscaled
                and self.a_dtype == self.b_dtype == cutlass.Float8E4M3FN
                and self.sf_dtype == cutlass.Float8E8M0FNU
                and self.sf_vec_size == 32
            )
            nvfp4 = (
                self.blockscaled
                and self.a_dtype is cutlass.Float4E2M1FN
                and self.b_dtype is cutlass.Float4E2M1FN
                and self.sf_dtype == cutlass.Float8E4M3FN
                and self.sf_vec_size == 16
            )
            assert (
                (
                    mxfp8
                    or nvfp4
                    or (
                        self.a_dtype in (cutlass.BFloat16, cutlass.Float16)
                        and self.b_dtype in (cutlass.BFloat16, cutlass.Float16)
                    )
                )
                and self.acc_dtype == cutlass.Float32
                and self.use_2cta_instrs
                and self.a_major_mode == cute.nvgpu.OperandMajorMode.K
                and self.b_major_mode == cute.nvgpu.OperandMajorMode.K
            ), (
                "varlen_n: bf16/f16, mxfp8 (e4m3, ue8m0 per 32) or nvfp4 (e2m1, ue4m3 per 16) "
                "K-major operands, f32 accumulator, 2-CTA MMA"
            )
        if const_expr(self.blockscaled):
            # Per-architecture support gate: each GemmSmXXX owns the asserts for
            # the (A, B, SF, D) dtype combinations it implements.
            assert GemmSm100.is_valid_dtypes_and_scale_factor_vec_size(
                self.a_mma_dtype,
                self.b_mma_dtype,
                self.sf_dtype,
                self.sf_vec_size,
                self.d_dtype,
                a_copy_dtype=self.a_dtype,
                b_copy_dtype=self.b_dtype,
            ), (
                f"GemmSm100 blockscaled does not support A={self.a_mma_dtype} "
                f"(storage {self.a_dtype}), B={self.b_mma_dtype} (storage {self.b_dtype}), "
                f"SF={self.sf_dtype}, sf_vec_size={self.sf_vec_size}, D={self.d_dtype}"
            )
        self.tiled_mma = quack_sm100_utils.make_tiled_mma(
            self.mma_kind,
            self.mma_inst_shape_mnk,
            self.a_mma_dtype,
            self.b_mma_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.cta_group,
            acc_dtype=self.acc_dtype,
            sf_dtype=self.sf_dtype,
            sf_vec_size=self.sf_vec_size,
        )

        # Compute mma/cluster/tile shapes
        if self.mma_tiler[2] > 0:
            if const_expr(self.blockscaled):
                sf_chunk_k = self.sf_vec_size * 4
                assert self.mma_tiler[2] % sf_chunk_k == 0, (
                    f"Blockscaled MMA tiler K ({self.mma_tiler[2]}) must be divisible by "
                    f"the scale-factor chunk K ({sf_chunk_k})"
                )
            assert self.mma_tiler[2] % self.mma_inst_shape_mnk[2] == 0, (
                f"MMA tiler K ({self.mma_tiler[2]}) must be divisible by "
                f"MMA instruction K ({self.mma_inst_shape_mnk[2]})"
            )
            mma_inst_tile_k = self.mma_tiler[2] // self.mma_inst_shape_mnk[2]
        else:
            # Default k-tile: 128 bytes of K per operand row.
            mma_inst_tile_k = 128 * 8 // self.mma_inst_bits_k
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            self.mma_inst_shape_mnk[2] * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(self.tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        if const_expr(self.blockscaled):
            # BlockScaledBasicChunk is 128-N wide (4 TMEM cols per atom, 32-N per
            # col), so tile_n = 64 (0.5 atoms) and 192 (1.5 atoms) don't align with
            # 128-N atom boundaries. Two tricks handle all tile_n in {64,128,192,256}
            # uniformly without mutating mSFB's logical (N, K, L) layout:
            #   1. TMA whole-atom offset (AB-load warp): shift mSFB's outer 128-N
            #      atom mode to first_atom = (pid_n * tile_n) // 128 via
            #      domain_offset, then local_tile a round_up(tile_n, 128) window
            #      at coord 0. Keeps the true RN extent in the TMA desc (tail OOB
            #      zero-fill works for e.g. tile_n=192, N=448).
            #   2. TMEM half-atom shift (MMA warp): each 16B atom row packs all
            #      4 x 32-N groups and tcgen05.cp.32x128b.warpx4 copies whole
            #      atoms (4 TMEM cols), so TMA stages whole atoms (multicast may
            #      slice them) and tcgen05.cp copies intact atoms into TMEM. For
            #      odd N-tiles of tile_n=64/192 (which start 64-N into their first
            #      atom), domain_offset shifts tCtSFB by +2 TMEM cols once per
            #      tile — skipping the first 64-N and reading contiguously across
            #      the atom boundary (for tile_n=192, cols 2..7 across [a, a+1]).
            # tile_n must be a multiple of 64: tcgen05.mma's [scale-B-tmem] is
            # 2-TMEM-col (64-N) aligned (odd col offsets +1/+3 trap with
            # CUDA_ERROR_MISALIGNED_ADDRESS), so odd multiples of 32 (32 for N>32,
            # 96, 160, 224) are hardware-blocked without repacking SFB in SMEM.
            # varlen_n: every block's SFB window starts on an atom and the MMA N is dynamic
            # (16-granular), so the tile only bounds the window: any multiple of 16.
            n_granule = 16 if varlen_args.mCuSeqlensN is not None else 64
            assert (
                self.cta_tile_shape_mnk[1] % n_granule == 0
                and 64 <= self.cta_tile_shape_mnk[1] <= 256
            ), (
                f"blockscaled tile_n must be a multiple of {n_granule} in [64, 256], "
                f"got {self.cta_tile_shape_mnk[1]}"
            )
            if const_expr(varlen_args.mCuSeqlensN is None):
                self.sfb_n_atom_misaligned = (self.cta_tile_shape_mnk[1] // 64) % 2 == 1

        # Compute cluster layout
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (self.tiled_mma.thr_id.shape,),
        )
        self.fallback_cluster_layout_vmnk = None
        if const_expr(self.fallback_cluster_shape_mnk is not None):
            self.fallback_cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout(self.fallback_cluster_shape_mnk),
                (self.tiled_mma.thr_id.shape,),
            )

        # Compute number of multicast CTAs for A/B
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        if self.gather_A:
            assert self.num_mcast_ctas_a == 1
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        # Compute epilogue subtile
        tile_load_layout = None
        tile_load_dtype = None
        # If TileLoad exists without C, use the first non-None tile-load tensor as
        # the C-like input for SM100's epilogue tile shape. Multiple TileLoads
        # share the same epi_tile shape.
        for op in getattr(self, "_epi_ops", ()):
            if op.is_tile_load():
                tile_load_tensor = getattr(epilogue_args, op.name, None)
                if tile_load_tensor is not None:
                    tile_load_layout = LayoutEnum.from_tensor(tile_load_tensor)
                    tile_load_dtype = tile_load_tensor.element_type
                    break
        # No D: the epi tile, the accumulator load and the r2s fragment follow the aux store's layout
        self.epi_d_layout = self.d_layout
        if self.epi_d_layout is None:
            for op in getattr(self, "_epi_ops", ()):
                if op.is_tile_store() and getattr(epilogue_args, op.name, None) is not None:
                    self.epi_d_layout = LayoutEnum.from_tensor(getattr(epilogue_args, op.name))
                    break
        if self.epi_d_layout is None:
            self.epi_d_layout = LayoutEnum.ROW_MAJOR
        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            self.epi_d_layout,
            self.d_stage_dtype if self.d_stage_dtype is not None else cutlass.BFloat16,
            layout_c=self.c_layout if self.c_layout is not None else tile_load_layout,
            elem_ty_c=self.c_dtype if self.c_dtype is not None else tile_load_dtype,
        )
        # Quantized-output SF vectors must be produced within one epi subtile.
        # Widen the epi tile N when an active BlockScaleFactorStore needs a
        # larger run (e.g. fp4 D with a small tile may default to epi N below
        # the SF vector); column-direction vectors run along M and put no
        # requirement on the epi tile N. The stage computation below
        # re-budgets smem. Shared scan with GemmSm120._setup_attributes.
        _, sfd_min_n = active_row_sfd_reqs(getattr(self, "_epi_ops", ()), epilogue_args)
        if sfd_min_n:
            epi_tile_n = self.epi_tile[1]
            # Only widen a contiguous N tile: with 2x2 epilogue warps (CTA M 64 with
            # 2-CTA instructions) a partial N tile is a strided (n/2, 2) layout.
            if (
                epi_tile_n.stride == 1
                and cute.size(epi_tile_n) < sfd_min_n
                and self.cta_tile_shape_mnk[1] % sfd_min_n == 0
            ):
                self.epi_tile = (self.epi_tile[0], cute.make_layout(sfd_min_n))

        # Setup A/B/C stage count in shared memory and ACC stage count in tensor memory
        prefetch_A_idx = (
            None
            if not self.gather_A
            else ("varlen_m" if varlen_args.mCuSeqlensM is not None else "varlen_k")
        )
        (
            self.num_acc_stage,
            self.ab_stage,
            self.epi_stage,
            self.epi_c_stage,
        ) = self._compute_stages(
            self.tiled_mma,
            self.mma_tiler,
            self.cta_tile_shape_mnk,
            self.epi_tile,
            self.a_smem_dtype,
            self.b_smem_dtype,
            self.sf_dtype,
            self.sf_vec_size,
            self.d_stage_dtype,
            self.c_dtype,
            self.d_layout,
            self.c_layout,
            epilogue_args,
            prefetch_A_idx,
            cutlass.memory.get_smem_capacity_in_bytes(f"sm_{self.arch}")
            - self.dist_op.smem_bytes(self),  # smem_capacity
            self.occupancy,
            self.epi_smem_warp_shape_mnk(),
            epi_smem_tile=self.epi_smem_tile(),
        )
        # With CLC the try_cancel response lands directly in the consumer slot, so
        # the next query can only be issued once all consumers (cluster-wide)
        # release that slot. >=2 stages keep a query in flight while the previous
        # tile's info is still being read (cutlass's SchedulerPipelineStageCount
        # >= 2); the 3rd stage buys response slack for epilogue-bound tiles (e.g.
        # symmetric's double store, ~3% at M=8192 K=512) and costs only 12 smem
        # ints + one mbarrier pair.
        self.sched_stage = 3 if self.use_clc_persistence else 1
        self.a_prefetch_stage = (
            0
            if not self.gather_A
            else (2 if varlen_args.mCuSeqlensM is not None else self.ab_stage)
        )

        # Compute A/B/SFA/SFB/C shared memory layout
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, self.a_smem_dtype, self.ab_stage
        )
        self.a_smem_load_layout_staged = self.a_smem_layout_staged
        if const_expr(self.gather_A):
            if const_expr(self.use_tma_gather):
                self.a_smem_load_layout_staged = quack_sm100_utils.make_smem_layout_tma_gather_a(
                    self.tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage
                )
            else:
                self.a_smem_load_layout_staged = quack_sm100_utils.make_smem_layout_cpasync_a(
                    self.tiled_mma, self.mma_tiler, self.a_dtype, self.ab_stage
                )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, self.b_smem_dtype, self.ab_stage
        )
        self.epi_smem_layout_staged = None
        if const_expr(self.d_stage_dtype is not None):
            self.epi_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                self.d_stage_dtype, self.d_layout, self.epi_tile, self.epi_stage
            )
        self.epi_c_smem_layout_staged = None
        if const_expr(self.c_dtype is not None):
            self.epi_c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, self.epi_c_stage
            )
        if const_expr(self.blockscaled):
            self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
                self.tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                self.ab_stage,
            )
            self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
                self.tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                self.ab_stage,
            )
            # 2-D (N, K, STAGE) view of the same SFB smem bytes for TMA loads
            # (make_smem_layout_sfb starts from this exact tile_to_shape before
            # reshaping into MMA-partitioned modes for S2T/TMEM).
            self.sfb_tma_smem_layout_staged = blockscaled_utils.make_smem_layout_sf(
                (cute.round_up(self.mma_tiler[1], 128), self.mma_tiler[2]),
                self.sf_vec_size,
                self.ab_stage,
            )
        else:
            self.sfa_smem_layout_staged = None
            self.sfb_smem_layout_staged = None
            self.sfb_tma_smem_layout_staged = None

        # Compute the number of tensor memory allocation columns
        if const_expr(not self.blockscaled):
            self.num_tmem_alloc_cols = self._compute_num_tmem_alloc_cols(
                self.tiled_mma, self.mma_tiler, self.num_acc_stage
            )
        else:
            self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")

        # Overlapping accumulator and scaling factor in TMEM (tile_n == 256):
        # TMEM has 512 cols = two 256-col halves. Acc and SF ping-pong across
        # opposite halves: on even tiles Acc is in [0, 256) and SF in [256, 256+SF);
        # on odd tiles Acc is in [256, 512) and SF in [0, SF).
        # acc_pipeline stays 1-stage (producer cannot start tile t+1 until epilogue
        # finishes reading the first SF cols of tile t and releases early), while
        # TMEM holds 2 physical Acc stages and 2 physical SF stages.
        # (Alternative in CUTLASS's example: keep SF fixed at [512-SF, 512) and
        # overlap the two Acc stages at [0, 256) and [256-SF, 512-SF), alternating
        # epilogue tile direction; ping-pong halves perform the same while keeping
        # forward epilogue order for composable epilogues and the C-load warp.)
        self.overlap_accum_sf = self.blockscaled and self.num_acc_stage == 1
        self.num_acc_tmem_stage = 2 if self.overlap_accum_sf else self.num_acc_stage
        epi_tile_num = cute.size(
            cute.zipped_divide(cute.make_layout(self.cta_tile_shape_mnk[:2]), self.epi_tile),
            mode=[1],
        )
        if const_expr(self.overlap_accum_sf):
            # Early release assumes one full-M subtile sweeping contiguous N columns left-to-right.
            assert cute.size(self.epi_tile[0]) == self.cta_tile_shape_mnk[0]
            assert self.epi_tile[1].stride == 1
            tmem_null = cute.make_ptr(self.sf_dtype, 0, cutlass.AddressSpace.tmem)
            sfa_tmem_layout, sfb_tmem_layout = self._make_sf_tmem_layouts(
                self.tiled_mma, self.sfa_smem_layout_staged, self.sfb_smem_layout_staged
            )
            num_sf_tmem_cols = tcgen05.find_tmem_tensor_col_offset(
                cute.make_tensor(tmem_null, sfa_tmem_layout)
            ) + tcgen05.find_tmem_tensor_col_offset(cute.make_tensor(tmem_null, sfb_tmem_layout))
            # Release acc_pipeline once the epilogue has read past the SF columns.
            self.acc_release_epi_idx = (
                cute.ceil_div(num_sf_tmem_cols, cute.size(self.epi_tile[1])) - 1
            )
            assert 0 <= self.acc_release_epi_idx < epi_tile_num
        else:
            self.acc_release_epi_idx = epi_tile_num - 1

    def _make_sf_tmem_layouts(
        self,
        tiled_mma: cute.TiledMma,
        sfa_smem_layout: cute.Layout,
        sfb_smem_layout: cute.Layout,
    ) -> Tuple[cute.Layout, cute.Layout]:
        sfa_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfa_smem_layout, (None, None, None, 0)),
        )
        sfb_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfb_smem_layout, (None, None, None, 0)),
        )
        return sfa_layout, sfb_layout

    def _make_load_tma_atoms_and_tensors(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mSFA: Optional[cute.Tensor],
        mSFB: Optional[cute.Tensor],
        a_smem_layout,
        b_smem_layout,
        sfb_smem_layout,
        epilogue_args,
        varlen_args,
        varlen_m: bool,
        varlen_k: bool,
        cluster_shape_mnk,
        cluster_layout_vmnk,
        *,
        fallback=False,
    ):
        """One set of G2S TMA atoms + coordinate tensors for A/B (and SFA/SFB
        when blockscaled), built for ONE cluster shape: the multicast op choice
        and the box split (num_multicast) are baked into each atom, so a mixed
        preferred/fallback launch needs one set per shape (the kernel picks per
        copy at runtime where they differ)."""
        # A/SFA multicast along N; B/SFB along M. Don't pass or prefetch a
        # second descriptor when its multicast peers are unchanged. The MMA
        # group size is the same in both shapes, including for the SFB pair.
        need_a = not fallback or cluster_shape_mnk[1] != self.cluster_shape_mnk[1]
        need_b = not fallback or cluster_shape_mnk[0] != self.cluster_shape_mnk[0]
        tma_atom_a, tma_tensor_a = None, mA if not fallback else None
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(cluster_shape_mnk, self.tiled_mma.thr_id)
        if const_expr(need_a and not self.gather_A):
            # varlen_m + an active M-fold reduce sink: rag A (2-extra-dim
            # wraparound; loads can't ptr_shift) so rows past the sequence end
            # zero-fill instead of reading the next sequence — restores the
            # "OOB accumulator lanes are zero" invariant that the unpredicated
            # M-fold relies on. Without such a sink, garbage rows are masked at
            # every store, so plain domain_offset keeps the descriptor 2-D.
            if const_expr(varlen_m and self.epilogue_zero_fill_varlen_m(epilogue_args)):
                mA_tma = copy_utils.create_ragged_tensor_for_tma(mA, ragged_dim=0, ptr_shift=False)
            elif const_expr(varlen_k):
                mA_tma = copy_utils.create_ragged_tensor_for_tma(mA, ragged_dim=1, ptr_shift=False)
            else:
                mA_tma = mA
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                mA_tma,
                a_smem_layout,
                self.mma_tiler,
                self.tiled_mma,
                cluster_layout_vmnk.shape,
                # Uint8 internal type + sub-byte gmem element selects the
                # U4/U6_UNPACK_U8 tensormap (packed gmem -> byte-container smem).
                internal_type=(
                    cutlass.Uint8
                    if const_expr(self.a_unpack)
                    else (cutlass.TFloat32 if mA.element_type is Float32 else None)
                ),
            )
        elif const_expr(need_a and self.use_tma_gather):
            # Single-instruction gather4 TMA atom (4 gathered rows x contiguous atom).
            # varlen_m (K-major): (4, atom_K), gather M rows with stride (1, 0)
            # varlen_k (M-major): (atom_M, 4), gather K cols with stride (0, 1)
            # No multicast variant: gather_A pins cluster_N=1, so A never
            # multicasts and both cluster shapes share this atom form.
            tma_smem_layout = quack_sm100_utils.make_smem_layout_atom_tma_gather_a(
                self.tiled_mma, self.mma_tiler, self.a_dtype
            )
            a_gather_op = cpasync.CopyBulkTensor2DGather4G2SOp(self.cta_group)
            gI_layout = (
                cute.make_layout(
                    (varlen_args.mAIdx.shape[0], cute.size(mA, mode=[1])), stride=(1, 0)
                )
                if const_expr(varlen_m)
                else cute.make_layout(
                    (cute.size(mA, mode=[0]), varlen_args.mAIdx.shape[0]), stride=(0, 1)
                )
            )
            gI = cute.make_tensor(varlen_args.mAIdx.iterator, gI_layout)
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                a_gather_op,
                mA,
                tma_smem_layout,
                tma_smem_layout.shape,
                gmem_coord_tensor=gI,
                internal_type=(cutlass.TFloat32 if mA.element_type is Float32 else None),
            )
        tma_atom_b, tma_tensor_b = None, None
        if const_expr(need_b):
            b_op = sm100_utils.cluster_shape_to_tma_atom_B(cluster_shape_mnk, self.tiled_mma.thr_id)
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op,
                copy_utils.create_ragged_tensor_for_tma(mB, ragged_dim=1) if varlen_k else mB,
                b_smem_layout,
                self.mma_tiler,
                self.tiled_mma,
                cluster_layout_vmnk.shape,
                internal_type=(
                    cutlass.Uint8
                    if const_expr(self.b_unpack)
                    else (cutlass.TFloat32 if mB.element_type is Float32 else None)
                ),
            )

        tma_atom_sfa, tma_tensor_sfa = None, None
        tma_atom_sfb, tma_tensor_sfb = None, None
        if const_expr(need_a and self.blockscaled):
            # Setup TMA load for SFA (same M-semantics as A: mcast across N)
            sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
            tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                mSFA,
                sfa_smem_layout,
                self.mma_tiler,
                self.tiled_mma,
                cluster_layout_vmnk.shape,
                internal_type=cutlass.Int16,
            )
        if const_expr(need_b and self.blockscaled):
            # Setup TMA load for SFB.
            # Built directly on the logical (N, K, L) SF layout with a 2-D
            # (round_up(tile_n, 128), tile_k) CTA tiler — no dummy TiledMMA_SF
            # and no Int16 chunk recast. In the kernel, each tile places its
            # window at atom coordinate j*tile_n//128 via domain_offset on the
            # outer 128-N atom mode, so tile_n=64/128/192/256 share one path
            # and the TMA descriptor's N-atom extent stays the true allocated
            # atom count (e.g. tile_n=192, N=448 hardware-zero-fills only the
            # truly OOB atom). SFB is duplicated (not V-split like B) across
            # the 2-CTA MMA pair, so its multicast group spans every
            # cluster-M CTA including the pair peer: num_multicast =
            # cluster_m, and the box splits across that group. The op
            # carries cta_group so 2-CTA kernels aggregate transaction bytes
            # at the pair leader's barrier as num_tma_load_bytes expects.
            sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(
                cluster_shape_mnk, self.tiled_mma.thr_id
            )
            sfb_tile_nk = (cute.round_up(self.mma_tiler[1], 128), self.mma_tiler[2])
            tma_atom_sfb, tma_tensor_sfb = cpasync.make_tiled_tma_atom(
                sfb_op,
                mSFB,
                self.sfb_tma_smem_layout_staged,
                sfb_tile_nk,
                num_multicast=cluster_shape_mnk[0],
                internal_type=cutlass.Int16,
            )
        return (
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
        )

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mD: Optional[cute.Tensor],
        mC: Optional[cute.Tensor],
        epilogue_args: tuple,
        scheduler_args: TileSchedulerOptions,
        varlen_args: Optional[VarlenArguments],
        stream: cuda.CUstream,
        mSFA: Optional[cute.Tensor] = None,
        mSFB: Optional[cute.Tensor] = None,
        dist_op_args=None,  # the operator's bundle, opaque to the GEMM: handed to its hooks as is
    ):
        """Execute the GEMM operation in steps:
        - Setup static attributes before smem/grid/tma computation
        - Setup TMA load/store atoms and tensors
        - Compute grid size with regard to hardware constraints
        - Define shared storage for kernel
        - Launch the kernel synchronously

        :param mA: Input tensor A
        :type mA: cute.Tensor
        :param mB: Input tensor B
        :type mB: cute.Tensor
        :param mD: Output tensor D
        :type mD: cute.Tensor
        :param max_active_clusters: Maximum number of active clusters
        :type max_active_clusters: cutlass.Constexpr
        :param stream: CUDA stream for asynchronous execution
        :type stream: cuda.CUstream
        :raises TypeError: If input data types are incompatible with the MMA instruction.
        :raises AssertionError: If OOB (Out-Of-Bounds) tiles are present when TMA store is disabled.
        """
        if const_expr(self.blockscaled):
            assert mSFA is not None and mSFB is not None
            # Dense unbatched (rank-5) SFs: prepend the trivial batch mode so the
            # rest of the kernel sees the usual (l, rm/rn, rk, 32, 4, 4) shape.
            if const_expr(cute.rank(mSFA) == 5):
                mSFA = layout_utils.expand(mSFA, 0, 1)
            if const_expr(cute.rank(mSFB) == 5):
                mSFB = layout_utils.expand(mSFB, 0, 1)
        # the comm warps run the epilogue and read C themselves (per subtile, from gmem): the GEMM stages no C
        mC_comm, mD_comm = None, None
        if const_expr(self.dist_op.runs_evt):
            # ... and commit D themselves; the GEMM stages the operator's partial in D's place
            mC_comm, mC = mC, None
            mD_comm, mD = mD, self.dist_op.partial_tensor(dist_op_args)
        # Tensors arrive batch-first: rotate (l, x, y) -> (x, y, l) at trace time.
        # Dense rank-2 operands get a trivial batch mode appended instead.
        mA, mB, mD, mC, epilogue_args = self.rotate_batch_last(
            mA, mB, mD, mC, epilogue_args, append_batch_if_2d=const_expr(varlen_args is None)
        )
        # Packed 6-bit operands cross the FFI boundary as raw bytes (torch has
        # no fp6 dtype): reinterpret (mn, 3k/4[, l]) Uint8 as (mn, k[, l]) fp6.
        # The fp6-typed gmem tensor is what selects the U6_UNPACK_U8 unpack
        # tensormap in the TMA atom builder.
        if const_expr(self.a_mma_dtype is not None and self.a_mma_dtype.width == 6):
            mA = _reinterpret_packed_fp6(mA, self.a_mma_dtype)
        if const_expr(self.b_mma_dtype is not None and self.b_mma_dtype.width == 6):
            mB = _reinterpret_packed_fp6(mB, self.b_mma_dtype)
        # Setup static attributes before smem/grid/tma computation
        self.a_dtype = mA.element_type  # storage/copy dtype (smem layouts, TMA, sizes)
        self.b_dtype = mB.element_type
        # MMA element types default to the storage dtypes (identical except for
        # packed fp6, whose FFI-boundary dtype was Uint8 before the reinterpret
        # above - post-reinterpret they coincide too).
        self.a_mma_dtype = self.a_mma_dtype if self.a_mma_dtype is not None else self.a_dtype
        self.b_mma_dtype = self.b_mma_dtype if self.b_mma_dtype is not None else self.b_dtype
        # TMA-unpack operands: a packed sub-byte gmem operand under tcgen05
        # kind::mxf8f6f4 (any blockscaled pair other than both-packed-fp4,
        # which runs the denser kind::mxf4nvf4). TMA expands the packed
        # stream to one byte of smem footprint per element (TmaDataFormat
        # U4_UNPACK_U8/U6_UNPACK_U8 via internal_type=Uint8), so ALL smem-side
        # accounting - layout atom selection, storage, capacity - is byte-domain
        # (Uint8), mirroring CUTLASS C++ SmemAllocType. The sub-byte identity
        # survives only in (1) the gmem tensor's element type (which selects the
        # tensormap format) and (2) the MMA instruction descriptor via
        # a/b_mma_dtype. The Uint8-typed smem tensor feeds make_fragment_A/B
        # directly: the smem descriptor is built from width x stride products,
        # and the byte layout is the convention kind::mxf8f6f4 expects.
        self.mma_kind = MmaKind.for_operands(self.a_dtype, self.b_dtype, self.blockscaled)
        self.a_unpack = self.mma_kind is MmaKind.MXF8F6F4 and self.a_dtype.width < 8
        self.b_unpack = self.mma_kind is MmaKind.MXF8F6F4 and self.b_dtype.width < 8
        self.a_smem_dtype = cutlass.Uint8 if self.a_unpack else self.a_dtype
        self.b_smem_dtype = cutlass.Uint8 if self.b_unpack else self.b_dtype
        self.d_stage_dtype = (
            mD.element_type if mD is not None else None
        )  # what the epilogue warps stage
        self.d_dtype = (
            mD_comm.element_type if mD_comm is not None else self.d_stage_dtype
        )  # the output
        self.c_dtype = mC.element_type if mC is not None else None
        self.sf_dtype: Optional[Type[cutlass.Numeric]] = (
            mSFA.element_type if mSFA is not None else None
        )
        self.a_layout = LayoutEnum.from_tensor(mA)
        self.b_layout = LayoutEnum.from_tensor(mB)
        self.d_layout = LayoutEnum.from_tensor(mD) if mD is not None else None
        self.c_layout = LayoutEnum.from_tensor(mC) if mC is not None else None
        self.a_major_mode = LayoutEnum.from_tensor(mA).mma_major_mode()
        self.b_major_mode = LayoutEnum.from_tensor(mB).mma_major_mode()

        # Check if input data types are compatible with MMA instruction.
        # Blockscaled tcgen05 kind::mxf8f6f4 supports mixed A/B element types;
        # the supported combinations are asserted in _setup_attributes.
        if const_expr(not self.blockscaled and self.a_dtype != self.b_dtype):
            raise TypeError(f"Type must match: {self.a_dtype} != {self.b_dtype}")

        if const_expr(varlen_args is None):
            varlen_args = VarlenArguments()
        assert (varlen_args.mAIdx is not None) == self.gather_A
        varlen_m = varlen_args.mCuSeqlensM is not None
        varlen_k = varlen_args.mCuSeqlensK is not None
        varlen_n = varlen_args.mCuSeqlensN is not None
        # Stash for epilogue ops (epi_to_underlying_arguments runs later and
        # SFD needs the varlen mode to shape its logical scale layout).
        self.varlen_m = varlen_m
        self.varlen_k = varlen_k
        self.varlen_n = varlen_n
        if const_expr(varlen_n):
            assert not self.gather_A, "varlen_n does not support gather_A"
            assert not any(
                getattr(epilogue_args, op.name, None) is not None
                and not op.is_tile_store()
                and getattr(op, "fn_port", None)
                != "scalar"  # a scalar reads no row / block coordinate
                and getattr(op, "quant_output", "D")
                == "D"  # an aux's quantize codec offsets by block itself
                # row vectors and row-vector sinks fold the block's column origin themselves
                and not (
                    getattr(op, "dim", None) == 1
                    and getattr(op, "fn_port", None) in ("row", "sink")
                )
                # column vectors index M (the weight's rows, per sequence), which is not ragged
                and not (getattr(op, "dim", None) == 0 and getattr(op, "fn_port", None) == "col")
                for op in getattr(type(self), "_epi_ops", ())
            ), (
                "varlen_n supports tile-store ops, scalars, their quantize codecs, row and column vectors"
            )

        # Setup attributes that dependent on gemm inputs
        self._setup_attributes(epilogue_args, varlen_args)

        if const_expr(self.blockscaled):
            # Rebuild the SFA layout from mSFA's actual strides so non-packed
            # buffers work (e.g. a slice of a larger scale tensor).
            # Only the innermost 512-B tile must be contiguous.
            # For varlen_m, mSFA is sized for per-expert 128-row-padded storage
            # (tile-aligned per-batch padding), so use its own M dim (= total_padded_rm * 128)
            # instead of mA.shape[0] (= total_m, unpadded).
            if const_expr(cute.rank(mA) == 3):
                sfa_shape = mA.shape
            elif const_expr(varlen_m):
                sfa_shape = (mSFA.shape[1] * 128, mA.shape[1])
            else:  # varlen_k
                sfa_shape = (mA.shape[0], mSFA.shape[2] * 128)
            sfa_layout = tile_atom_to_shape_SF_strided(sfa_shape, self.sf_vec_size, mSFA.stride)
            mSFA = cute.make_tensor(mSFA.iterator, sfa_layout)
            if const_expr(cute.rank(mB) == 3):
                sfb_shape = mB.shape
            elif const_expr(varlen_n):  # mB is (total_n, k); SFB is the per-block atoms
                sfb_shape = (mSFB.shape[1] * 128, mB.shape[1])
            else:  # varlen_k: mB is (n, total_k)
                sfb_shape = (mB.shape[0], mSFB.shape[2] * (self.sf_vec_size * 4))
            sfb_layout = tile_atom_to_shape_SF_strided(sfb_shape, self.sf_vec_size, mSFB.stride)
            mSFB = cute.make_tensor(mSFB.iterator, sfb_layout)

        atom_thr_size = cute.size(self.tiled_mma.thr_id.shape)

        # Setup TMA load for A & B
        # Drop the stage mode with select, not slice_: CuTeDSL's slice_ of a swizzled staged layout
        # aborts the process for some row counts (NVIDIA/cutlass#3454, #3784), e.g. K-major bf16 B
        # with 24 columns per CTA or tf32 with 80. Stage 0 has offset 0, so the two are equal.
        a_smem_layout = cute.select(self.a_smem_layout_staged, mode=[0, 1, 2])
        b_smem_layout = cute.select(self.b_smem_layout_staged, mode=[0, 1, 2])
        sfa_smem_layout, sfb_smem_layout = None, None
        if const_expr(self.blockscaled):
            sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
            sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        # One set of load atoms per cluster shape under a mixed launch (see
        # _make_load_tma_atoms_and_tensors); mirrors CUTLASS C++ tma_load_a /
        # tma_load_a_fallback.
        make_load_tma = partial(
            self._make_load_tma_atoms_and_tensors,
            mA,
            mB,
            mSFA,
            mSFB,
            a_smem_layout,
            b_smem_layout,
            sfb_smem_layout,
            epilogue_args,
            varlen_args,
            varlen_m,
            varlen_k,
        )
        load_tma = make_load_tma(self.cluster_shape_mnk, self.cluster_layout_vmnk)
        fallback_load_tma = None
        if const_expr(self.fallback_cluster_shape_mnk is not None):
            fallback_load_tma = make_load_tma(
                self.fallback_cluster_shape_mnk, self.fallback_cluster_layout_vmnk, fallback=True
            )
        # Transaction bytes are counted with the GMEM dtype: for unpack operands
        # the layout is byte-domain (cosize == smem footprint bytes) but TMA
        # reports only the packed data bytes it copies (elements x 4 or 6 bits;
        # the intra-16B gaps are not written), matching CUTLASS C++
        # (sizeof_bits<ElementA> x cosize of the uint8-alloc smem layout).
        self.num_tma_load_bytes = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        if const_expr(not self.gather_A or self.use_tma_gather):
            self.num_tma_load_bytes += cute.size_in_bytes(self.a_dtype, a_smem_layout)
        if const_expr(self.blockscaled):
            sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
            sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
            self.num_tma_load_bytes += sfa_copy_size + sfb_copy_size
        self.num_tma_load_bytes *= atom_thr_size

        # Setup TMA store for D and TMA load for C.
        if const_expr(self.split_k > 1):
            assert mD is not None, "split_k requires an output tensor D"
        (
            tma_atom_d,
            tma_tensor_d,
            tma_atom_c,
            tma_tensor_c,
        ) = self.make_tma_epilogue_atoms_and_tensors(mD, mC, epilogue_args, varlen_m, varlen_n)
        if const_expr(self.dist_op.runs_evt):
            assert not any(op.is_tile_load() for op in getattr(self, "_epi_ops", ())), (
                "runs_evt: TileLoad epilogue inputs are not staged for the comm warps"
            )

        epilogue_params = self.epi_to_underlying_arguments(epilogue_args)
        varlen_params = VarlenManager.to_underlying_arguments(varlen_args)

        self.epi_load_bytes_per_stage = self.epi_smem_bytes(
            epilogue_args,
            self.cta_tile_shape_mnk,
            self.epi_smem_tile(),
            self.epi_smem_warp_shape_mnk(),
        ).c_stage
        if const_expr(mC is not None):
            c_smem_layout = cute.slice_(self.epi_c_smem_layout_staged, (None, None, 0))
            self.epi_load_bytes_per_stage += cute.size_in_bytes(self.c_dtype, c_smem_layout)

        TileSchedulerCls = self.get_scheduler_class(varlen_m=varlen_m, varlen_n=varlen_n)
        tile_sched_args = self.get_scheduler_arguments(
            mA, mB, mD, scheduler_args, varlen_args, epilogue_args
        )
        tile_sched_params = TileSchedulerCls.to_underlying_arguments(tile_sched_args)
        assert self.occupancy == 1, (
            "GemmSm100 requires occupancy == 1 "
            "(TMEM allocation and setmaxnreg budgets assume 1 CTA/SM)"
        )
        grid = TileSchedulerCls.get_grid_shape(
            tile_sched_params, scheduler_args.max_active_clusters
        )

        self.buffer_align_bytes = 1024

        epi_smem_size = cute.cosize(self.epi_smem_layout_staged) if mD is not None else 0
        epi_c_smem_size = cute.cosize(self.epi_c_smem_layout_staged) if mC is not None else 0
        sf_dtype = self.sf_dtype if const_expr(self.blockscaled) else cutlass.Float8E8M0FNU
        sfa_smem_size = (
            cute.cosize(self.sfa_smem_layout_staged) if const_expr(self.blockscaled) else 0
        )
        sfb_smem_size = (
            cute.cosize(self.sfb_smem_layout_staged) if const_expr(self.blockscaled) else 0
        )
        a_idx_smem_size = 0
        if const_expr(self.gather_A):
            a_idx_smem_size = self.a_prefetch_stage * (
                self.cta_tile_shape_mnk[0] if varlen_m else self.cta_tile_shape_mnk[2]
            )

        # Define shared storage for kernel. sched_data lives in the RESERVED
        # smem partition (with the pipeline mbarriers / TMEM holding buf): a
        # small buffer before the 1024-byte aligned epilogue tensors would add
        # a 1 KiB pad; CLC responses use i128 copies, so it stays 16-byte
        # aligned.
        # 4 Int32 per stage, shared by the two (mode-exclusive) users: STATIC/DYNAMIC
        # store the STAS-broadcast (pid_m, pid_n, batch_idx, is_valid); CLC stores the
        # 16-byte try_cancel response (16B-aligned since each stage slot is 16 bytes).
        # +6 Int32 after the ring: the retirement drain's private response
        # slot (16 B) + mbarrier (8 B); see TileScheduler.cancel_pending_tail.
        sched_smem_size = 4 * self.sched_stage + 6 if self.is_persistent else 0

        @partitioned_struct
        class SharedStorage:
            sched_data: Reserved[
                cute.struct.Align[cute.struct.MemRange[Int32, sched_smem_size], 16]
            ]
            sAIdx: cute.struct.Align[cute.struct.MemRange[Int32, a_idx_smem_size], 16]
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sD: cute.struct.Align[
                cute.struct.MemRange[
                    self.d_stage_dtype if self.d_stage_dtype is not None else Int32, epi_smem_size
                ],
                self.buffer_align_bytes,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype if self.c_dtype is not None else Int32, epi_c_smem_size
                ],
                self.buffer_align_bytes,
            ]
            epi: self.epi_get_smem_struct(epilogue_params)
            dist_op: self.dist_op.smem_struct(self)
            # (MMA, MMA_M, MMA_K, STAGE)
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_smem_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_smem_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sSFA: cute.struct.Align[
                cute.struct.MemRange[sf_dtype, sfa_smem_size],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sSFB: cute.struct.Align[
                cute.struct.MemRange[sf_dtype, sfb_smem_size],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        # Launch the kernel synchronously. Mixed preferred/fallback launch: the
        # DSL lowers cluster= to CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
        # and fallback_cluster= to the plain cluster dimension when both are set.
        launch_cluster = self.cluster_shape_mnk
        fallback_cluster = self.fallback_cluster_shape_mnk
        if const_expr(self._force_fallback_branch):
            assert fallback_cluster is not None
            launch_cluster, fallback_cluster = fallback_cluster, None
        self.kernel(
            self.tiled_mma,
            *load_tma,
            tma_atom_d,
            tma_tensor_d,
            tma_atom_c,
            tma_tensor_c,
            epilogue_params,
            varlen_params,
            self.cluster_layout_vmnk,
            self.fallback_cluster_layout_vmnk,
            fallback_load_tma,
            self.a_smem_layout_staged,
            self.a_smem_load_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.sfb_tma_smem_layout_staged,
            self.epi_smem_layout_staged,
            self.epi_c_smem_layout_staged,
            self.epi_tile,
            tile_sched_params,
            TileSchedulerCls,
            dist_op_args,
            mC_comm,
            mD_comm,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=launch_cluster,
            fallback_cluster=fallback_cluster,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )
        return

    # GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: Optional[cute.CopyAtom],
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: Optional[cute.CopyAtom],
        mSFA_mkl: Optional[cute.Tensor],
        tma_atom_sfb: Optional[cute.CopyAtom],
        mSFB_nkl: Optional[cute.Tensor],
        tma_atom_d: Optional[cute.CopyAtom],
        mD_mnl: Optional[cute.Tensor],
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: Optional[cute.Tensor],
        epilogue_params,
        varlen_params: VarlenManager.Params,
        cluster_layout_vmnk: cute.Layout,
        fallback_cluster_layout_vmnk: Optional[cute.Layout],
        fallback_load_tma: Optional[tuple],
        a_smem_layout: cute.ComposedLayout,
        a_smem_load_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        sfa_smem_layout: Optional[cute.Layout],
        sfb_smem_layout: Optional[cute.Layout],
        sfb_tma_smem_layout: Optional[cute.Layout],
        epi_smem_layout: Union[cute.Layout, cute.ComposedLayout, None],
        epi_c_smem_layout: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params,
        TileSchedulerCls: cutlass.Constexpr[Callable],
        dist_op_args,
        mC_comm: Optional[cute.Tensor],
        mD_comm: Optional[cute.Tensor],
    ):
        """
        GPU device kernel performing the Persistent batched GEMM computation.

        Mixed preferred/fallback cluster launches (CLC persistence): ONE kernel
        body serves both cluster shapes, as CUTLASS C++ does with tma_load_a /
        tma_load_a_fallback. cluster_layout_vmnk (the preferred shape) drives
        everything static — pipeline construction, this CTA's coordinate, init
        barriers, elections — which agrees with the fallback shape for the ranks
        a fallback cluster actually has (the fallback divides the preferred shape
        along its leading modes). When fallback_load_tma is given,
        is_preferred_cluster() (runtime cluster_nctaid) selects per cluster: the
        load TMA atoms whose multicast op / box split differ between the shapes,
        the AB / sched pipeline consumer arrive counts and the tcgen05.commit
        release mask, and whether the CLC drain runs.
        """
        mixed = const_expr(fallback_load_tma is not None)
        is_pref = None
        fb_tma_atom_a, fb_mA_mkl, fb_tma_atom_b, fb_mB_nkl = None, None, None, None
        fb_tma_atom_sfa, fb_mSFA_mkl, fb_tma_atom_sfb, fb_mSFB_nkl = None, None, None, None
        if const_expr(mixed):
            is_pref = is_preferred_cluster(self.cluster_shape_mnk)
            (
                fb_tma_atom_a,
                fb_mA_mkl,
                fb_tma_atom_b,
                fb_mB_nkl,
                fb_tma_atom_sfa,
                fb_mSFA_mkl,
                fb_tma_atom_sfb,
                fb_mSFB_nkl,
            ) = fallback_load_tma

        varlen_m = const_expr(varlen_params.cu_seqlens_m is not None)
        varlen_k = const_expr(varlen_params.cu_seqlens_k is not None)
        assert not (varlen_m and varlen_k)
        assert not (varlen_params.cu_seqlens_n is not None and (varlen_m or varlen_k))
        if const_expr(self.gather_A):
            assert varlen_m or varlen_k
        has_D = const_expr(mD_mnl is not None)
        has_C = const_expr(mC_mnl is not None)
        has_epi_load = const_expr(self.epi_c_stage > 0)

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        # Prefetch Tma desc (both load-atom sets under a mixed launch)
        if warp_idx == self.ab_load_warp_id:
            for tma_atom in (
                tma_atom_a,
                tma_atom_b,
                tma_atom_sfa,
                tma_atom_sfb,
                tma_atom_d,
                tma_atom_c,
                fb_tma_atom_a,
                fb_tma_atom_b,
                fb_tma_atom_sfa,
                fb_tma_atom_sfb,
            ):
                if const_expr(tma_atom is not None):
                    cpasync.prefetch_descriptor(tma_atom)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        # Setup cta/thread coordinates
        # Coords inside cluster
        bidx, _, _ = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        smem = cutlass.memory.SmemAllocator()
        storage = self.shared_storage.allocate(smem)

        # Initialize pipelines and states
        ab_pipeline = self.make_ab_pipeline(
            tiled_mma=tiled_mma,
            cluster_layout_vmnk=cluster_layout_vmnk,
            is_leader_cta=is_leader_cta,
            fallback_cluster_layout_vmnk=fallback_cluster_layout_vmnk,
            is_pref=is_pref,
        )
        epi_pipeline = None
        if const_expr(has_epi_load):
            epi_pipeline = self.make_epi_pipeline(tx_count=self.epi_load_bytes_per_stage)
        acc_pipeline = self.make_acc_pipeline(cluster_layout_vmnk=cluster_layout_vmnk)
        sched_pipeline = None
        sched_data = None
        if const_expr(self.is_persistent):
            sched_pipeline = self.make_sched_pipeline(
                cluster_layout_vmnk,
                has_C=has_epi_load,
                fallback_cluster_layout_vmnk=fallback_cluster_layout_vmnk,
                is_pref=is_pref,
            )
            sched_data = storage.sched_data.get_tensor(cute.make_layout((4, self.sched_stage)))
        a_prefetch_pipeline = None
        if const_expr(self.gather_A):
            a_prefetch_pipeline = self.make_a_prefetch_pipeline(varlen_m)

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierGemm.TmemPtr),
            num_threads=cute.arch.WARP_SIZE * len((self.mma_warp_id, *self.epilog_warp_id)),
        )
        # Tensor memory dealloc barrier init
        tmem = cutlass.memory.TmemAllocator(
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
        )

        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        # Setup smem tensor A/B/D
        # (MMA, MMA_M, MMA_K, STAGE)
        sA_mma = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sA = storage.sA.get_tensor(a_smem_load_layout.outer, swizzle=a_smem_load_layout.inner)
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        sAIdx = None
        if const_expr(self.gather_A):
            a_idx_smem_dim = self.cta_tile_shape_mnk[0] if varlen_m else self.cta_tile_shape_mnk[2]
            a_idx_smem_layout = cute.make_layout((a_idx_smem_dim, self.a_prefetch_stage))
            sAIdx = storage.sAIdx.get_tensor(a_idx_smem_layout)
        sSFA, sSFB, sSFB_tma = None, None, None
        if const_expr(self.blockscaled):
            # (MMA, MMA_M, MMA_K, STAGE)
            sSFA = storage.sSFA.get_tensor(sfa_smem_layout)
            # (MMA, MMA_N, MMA_K, STAGE) for S2T/TMEM, and (bN_sf, bK, STAGE) for TMA
            sSFB = storage.sSFB.get_tensor(sfb_smem_layout)
            sSFB_tma = storage.sSFB.get_tensor(sfb_tma_smem_layout)
        sD = None
        if const_expr(has_D):
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sD = storage.sD.get_tensor(epi_smem_layout.outer, swizzle=epi_smem_layout.inner)
        sC = None
        if const_expr(has_C):
            sC = storage.sC.get_tensor(epi_c_smem_layout.outer, swizzle=epi_c_smem_layout.inner)
        epi_smem_tensors = self.epi_get_smem_tensors(epilogue_params, storage)

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)

        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        # (MMA, MMA_M, MMA_N, STAGE)
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_tmem_stage))

        varlen_manager = VarlenManager.create(
            varlen_params,
            # Only used if not varlen_m
            len_m_static=Int32(
                cute.size(mA_mkl, mode=[0])
                if varlen_k or varlen_params.mAIdx is None
                else varlen_params.mAIdx.shape[0]
            ),
            len_k_static=Int32(cute.size(mA_mkl, mode=[1])),
            len_n_static=Int32(cute.size(mB_nkl, mode=[0])),
        )

        TileSchedulerCls = partial(
            TileSchedulerCls.create,
            tile_sched_params,
            sched_data,
            sched_pipeline,
            throttle_barrier=self.clc_throttle_barrier,
        )

        epi_load_barrier = None
        if const_expr(has_epi_load):
            epi_load_barrier = pipeline.NamedBarrier(
                barrier_id=int(NamedBarrierGemm.EpilogueLoad),
                num_threads=(self.num_ab_load_warps + 1) * cute.arch.WARP_SIZE,
            )
        # what the operator's hooks see of this kernel, the same object at every call point
        ctx = DistOpCtx(
            dist_op_args,
            storage.dist_op,
            tile_sched_params,
            TileSchedulerCls,
            epilogue_params,
            epi_smem_tensors,
            varlen_manager,
            mC_comm,
            mD_comm,
        )

        # Cluster wait before tensor memory alloc
        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        # Comm warps: their own iteration (schedule or otherwise), no GEMM pipeline, exit from the hook
        if const_expr(self.num_comm_warps > 0):
            if warp_idx >= self.comm_warp_ids[0]:
                # PDL: the prior launch's flags stay live until it completes (early comm warps double-consume)
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                if const_expr(self.realloc_regs):
                    cute.arch.setmaxregister_decrease(self.num_regs_comm)
                self.dist_op.comm_warps(self, ctx, warp_idx, tidx)

        # Specialized AB load warps
        if (
            warp_idx >= self.ab_load_warp_id
            and warp_idx < self.ab_load_warp_id + self.num_ab_load_warps
        ):
            # PDL: wait for prior kernel before any TMA loads (matches cutlass C++ main_load)
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if const_expr(self.realloc_regs):
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            # Multicast masks + partition coords/layouts for the A/B(/SFA/SFB)
            # TMA loads, per load-atom set. Under a mixed launch the fallback set
            # differs from the preferred one only where the multicast extent
            # differs (op variant + box split): A/SFA on cluster N, B on cluster
            # M per MMA atom, SFB on cluster M. Only those operands get a second
            # partition and a runtime pick per copy; the rest reuse the preferred
            # copy fn (equivalent atom, same multicast rank set).
            geo = self._load_mcast_geometry(
                cluster_layout_vmnk, self.cluster_shape_mnk, cta_rank_in_cluster
            )
            fb_geo = None
            if const_expr(mixed):
                fb_geo = self._load_mcast_geometry(
                    fallback_cluster_layout_vmnk,
                    self.fallback_cluster_shape_mnk,
                    cta_rank_in_cluster,
                )
            # Persistent tile scheduling loop
            tile_scheduler = TileSchedulerCls()
            work_tile = tile_scheduler.initial_work_tile_info()
            gate = Int32(-1)  # the operator's wait_tile state (AllGather: its satisfied-gate cache)
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.ab_stage
            )
            a_prefetch_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.a_prefetch_stage
            )
            do_epi_load_barrier_arrive = Boolean(True)
            # CLC throttle producer: only the first load warp of CTA 0 in the
            # cluster signals; commit once per work tile started, or the scheduler
            # warp starves of credits.
            is_throttle_producer = Boolean(warp_idx == self.ab_load_warp_id)
            if const_expr(cute.size(cluster_layout_vmnk) > 1):
                is_throttle_producer = is_throttle_producer & Boolean(
                    cute.arch.block_idx_in_cluster() == 0
                )
            while work_tile.is_valid_tile:
                tile_scheduler.throttle_producer_commit(is_throttle_producer)
                # (pid_m, pid_n, split_idx | None, batch_idx), decoded by the scheduler
                tile_coord_mnkl = work_tile.tile_idx
                batch_idx, split_idx = tile_coord_mnkl[3], tile_coord_mnkl[2]
                # the operator's gate before the tile's first TMA: only the load warp gates, the MMA/epilogue
                # warps are downstream of the AB pipeline
                gate = self.dist_op.wait_tile(self, ctx, tile_coord_mnkl, gate)
                # Local_tile partition global tensors
                mma_tile_coord_mnl = (
                    tile_coord_mnkl[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_coord_mnkl[1],
                    tile_coord_mnkl[3],
                )
                len_k = varlen_manager.len_k(batch_idx)
                # TMA partition + copy fns for the PREFERRED atom set (A comes
                # from _make_gather_A_copy under gather_A).
                copy_A, copy_B, copy_SFA, copy_SFB = self._make_tma_load_copies(
                    (tma_atom_a, mA_mkl, tma_atom_b, mB_nkl),
                    (tma_atom_sfa, mSFA_mkl, tma_atom_sfb, mSFB_nkl),
                    geo,
                    varlen_manager,
                    batch_idx,
                    mma_tile_coord_mnl,
                    thr_mma,
                    (sA, sB, sSFA, sSFB_tma),
                )
                prefetch_A = None
                if const_expr(self.gather_A):
                    # For varlen_m paths (TMA or cp.async): consume indices from
                    # a_prefetch_pipeline once per work tile.
                    sAIdx_stage = sAIdx
                    if const_expr(varlen_m):
                        a_prefetch_pipeline.consumer_wait(a_prefetch_consumer_state)
                        sAIdx_stage = sAIdx[None, a_prefetch_consumer_state.index]
                    copy_A, prefetch_A = self._make_gather_A_copy(
                        mA_mkl,
                        sA,
                        sAIdx_stage,
                        tma_atom_a,
                        varlen_manager,
                        tile_coord_mnkl,
                        batch_idx,
                        warp_idx,
                    )
                    if const_expr(varlen_m):
                        a_prefetch_pipeline.consumer_release(a_prefetch_consumer_state)
                        a_prefetch_consumer_state.advance()
                    if const_expr(prefetch_A is not None):
                        prefetch_A = partial(prefetch_A, a_prefetch_pipeline)
                if const_expr(mixed):
                    fb_copy_A, fb_copy_B, fb_copy_SFA, fb_copy_SFB = self._make_tma_load_copies(
                        (fb_tma_atom_a, fb_mA_mkl, fb_tma_atom_b, fb_mB_nkl),
                        (fb_tma_atom_sfa, fb_mSFA_mkl, fb_tma_atom_sfb, fb_mSFB_nkl),
                        fb_geo,
                        varlen_manager,
                        batch_idx,
                        mma_tile_coord_mnl,
                        thr_mma,
                        (sA, sB, sSFA, sSFB_tma),
                    )
                    copy_A = _select_copy_fn(is_pref, copy_A, fb_copy_A)
                    copy_B = _select_copy_fn(is_pref, copy_B, fb_copy_B)
                    copy_SFA = _select_copy_fn(is_pref, copy_SFA, fb_copy_SFA)
                    copy_SFB = _select_copy_fn(is_pref, copy_SFB, fb_copy_SFB)
                k_tile_total = cute.ceil_div(len_k, self.cta_tile_shape_mnk[2])
                k_tile_start, k_tile_cnt = tile_scheduler.get_split_k_tile_range(
                    k_tile_total, split_idx
                )
                iket.range_push("tma_load")
                if const_expr(not self.gather_A):
                    ab_producer_state = self.load_tma(
                        ab_pipeline,
                        ab_producer_state,
                        [copy_A, copy_B, copy_SFA, copy_SFB],
                        k_tile_cnt,
                        k_tile_start=k_tile_start,
                    )
                elif const_expr(self.use_tma_gather):
                    ab_producer_state, a_prefetch_consumer_state = self.load_AB_tma_gather(
                        ab_pipeline,
                        ab_producer_state,
                        a_prefetch_consumer_state,
                        copy_A,
                        prefetch_A,
                        copy_B,
                        k_tile_cnt,
                    )
                else:
                    ab_producer_state, a_prefetch_consumer_state = self.load_AB_gather_A(
                        ab_pipeline,
                        ab_producer_state,
                        a_prefetch_consumer_state,
                        copy_A,
                        prefetch_A,
                        copy_B,
                        k_tile_cnt,
                    )
                iket.range_pop()
                if const_expr(epi_load_barrier is not None):
                    # In the first work tile, the epi load warp will wait for the signal
                    # from the mainloop load warp to start loading C, to avoid interfering
                    # with loading A and B.
                    if do_epi_load_barrier_arrive:
                        epi_load_barrier.arrive()
                        do_epi_load_barrier_arrive = Boolean(False)
                # Advance to next tile
                iket.range_push("sched_fetch")
                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()
                iket.range_pop()
            # Wait A/B buffer empty
            if warp_idx == self.ab_load_warp_id:
                ab_pipeline.producer_tail(ab_producer_state)

        # Specialized scheduler warp
        if const_expr(self.is_persistent or self.gather_A):
            if warp_idx == self.scheduler_warp_id:
                # PDL: wait for prior kernel before reading CLC state (matches cutlass C++ sched)
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                if const_expr(self.realloc_regs):
                    cute.arch.setmaxregister_decrease(self.num_regs_other)
                is_scheduler_warp = True
                if const_expr(cute.size(cluster_layout_vmnk) > 1):
                    is_scheduler_warp = cute.arch.block_idx_in_cluster() == 0
                # Persistent tile scheduling loop
                tile_scheduler = TileSchedulerCls(is_scheduler_warp=is_scheduler_warp)
                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    # Advance to next tile
                    iket.range_push("clc_produce")
                    tile_scheduler.advance_to_next_work(is_scheduler_warp=is_scheduler_warp)
                    iket.range_pop()
                    iket.range_push("clc_consume")
                    work_tile = tile_scheduler.get_current_work()
                    iket.range_pop()
                    # End of persistent scheduler loop
                if is_scheduler_warp:
                    tile_scheduler.producer_tail()
                    # Drain the pending padding tail with SERIAL-OBSERVED
                    # cancels (issue -> wait -> decode, one at a time), gated
                    # on a decoded-phantom retirement. The old fire-and-forget
                    # burst spray caused the July 2026 varlen corruption; see
                    # cancel_pending_tail and
                    # AI/clc_spurious_invalid_investigation.md.
                    # PREFERRED clusters only: the phantom gate rests on grant
                    # monotonicity in the work id, which holds when the cluster
                    # grid is one row (pure launches, and preferred clusters of
                    # a mixed launch) but NOT for fallback-shaped clusters
                    # (pn/fn rows; ids regress at row crossings) — a fallback
                    # drain could cancel REAL pending clusters. Fallback
                    # retirees skip the drain; excess phantoms just launch as
                    # cheap empty waves.
                    if const_expr(not mixed):
                        tile_scheduler.cancel_pending_tail()
                    else:
                        if is_pref:
                            tile_scheduler.cancel_pending_tail()

        # Specialized A-index prefetch warp (gather_A only)
        if const_expr(self.gather_A):
            if warp_idx == self.a_prefetch_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_other)
                tile_M = self.cta_tile_shape_mnk[0]
                tile_K = self.cta_tile_shape_mnk[2]
                prefetch_dim = tile_M if const_expr(varlen_m) else tile_K
                is_even_prefetch = const_expr(prefetch_dim % 32 == 0)
                # varlen_m + TMA gather pre-fills OOB entries with -1 via LDG -> STS
                # so gather_m_get_tma_copy_fn needs no per-element clamping in the
                # AB-load warps (keeping all 32 row indices in UR registers across K).
                # varlen_k and cp.async paths keep PipelineCpAsync so multiple K-tiles
                # of A_idx stay asynchronously in flight.
                prefetch_neg1 = const_expr(varlen_m and self.use_tma_gather)
                tiled_copy_AIdx = copy_utils.tiled_copy_1d(
                    Int32, num_threads=32, is_async=not prefetch_neg1
                )
                thr_copy_AIdx = tiled_copy_AIdx.get_slice(cute.arch.lane_idx())
                tAsAIdx = thr_copy_AIdx.partition_D(sAIdx)
                tAcAIdx = thr_copy_AIdx.partition_S(cute.make_identity_tensor(prefetch_dim))
                rAIdx = (
                    cute.make_rmem_tensor(tAsAIdx[None, None, 0].shape, Int32)
                    if const_expr(prefetch_neg1)
                    else None
                )
                tApAIdx_tile = None
                if const_expr(not is_even_prefetch):
                    tApAIdx_tile = cute.make_rmem_tensor((1, tAsAIdx.shape[1]), Boolean)
                    for m in cutlass.range(tAsAIdx.shape[1], unroll_full=True):
                        tApAIdx_tile[0, m] = tAcAIdx[0, m] < prefetch_dim
                # PDL: initial_work_tile_info (varlen scan) and the A_idx
                # prefetch read gmem the predecessor may still be writing.
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                # Persistent tile scheduling loop
                tile_scheduler = TileSchedulerCls()
                work_tile = tile_scheduler.initial_work_tile_info()
                a_prefetch_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.a_prefetch_stage
                )
                while work_tile.is_valid_tile:
                    tile_coord_mnkl = work_tile.tile_idx
                    batch_idx = tile_coord_mnkl[3]
                    mAIdx_mk = varlen_manager.offset_batch_AIdx(batch_idx)
                    if const_expr(varlen_m):
                        # (tile_M,)
                        gAIdx = cute.local_tile(mAIdx_mk, (tile_M,), (tile_coord_mnkl[0],))
                        tAgAIdx = thr_copy_AIdx.partition_S(gAIdx)
                        len_m = varlen_manager.len_m(batch_idx)
                        m_limit = len_m - tile_coord_mnkl[0] * tile_M
                        if const_expr(not is_even_prefetch):
                            m_limit = min(m_limit, prefetch_dim)
                        tApAIdx_m = cute.make_rmem_tensor((1, tAsAIdx.shape[1]), Boolean)
                        for m in cutlass.range(tAsAIdx.shape[1], unroll_full=True):
                            tApAIdx_m[0, m] = tAcAIdx[0, m] < m_limit
                        if const_expr(prefetch_neg1):
                            rAIdx.fill(Int32(-1))
                            cute.copy(thr_copy_AIdx, tAgAIdx, rAIdx, pred=tApAIdx_m)
                            a_prefetch_pipeline.producer_acquire(a_prefetch_producer_state)
                            cute.copy(
                                thr_copy_AIdx,
                                rAIdx,
                                tAsAIdx[None, None, a_prefetch_producer_state.index],
                                pred=tApAIdx_tile,
                            )
                        else:
                            a_prefetch_pipeline.producer_acquire(a_prefetch_producer_state)
                            stage_idx = a_prefetch_producer_state.index
                            if const_expr(is_even_prefetch):
                                cute.copy(
                                    thr_copy_AIdx,
                                    tAgAIdx,
                                    tAsAIdx[None, None, stage_idx],
                                    pred=tApAIdx_m,
                                )
                            else:
                                # cp.async with pred=False still zero-fills dst smem; skip
                                # excess lanes so they never write past this stage.
                                for m in cutlass.range(tAsAIdx.shape[1], unroll_full=True):
                                    if tAcAIdx[0, m] < prefetch_dim:
                                        cute.copy(
                                            thr_copy_AIdx,
                                            tAgAIdx[None, m],
                                            tAsAIdx[None, m, stage_idx],
                                            pred=tApAIdx_m[None, m],
                                        )
                        a_prefetch_pipeline.producer_commit(a_prefetch_producer_state)
                        a_prefetch_producer_state.advance()
                    else:
                        # (tile_K, RestK)
                        gAIdx = cute.flat_divide(mAIdx_mk, (tile_K,))
                        tAgAIdx = thr_copy_AIdx.partition_S(gAIdx)
                        len_k = varlen_manager.len_k(batch_idx)
                        k_tile_cnt = cute.ceil_div(len_k, tile_K)
                        for k_tile in cutlass.range(k_tile_cnt - 1, unroll=1):
                            a_prefetch_pipeline.producer_acquire(a_prefetch_producer_state)
                            stage_idx = a_prefetch_producer_state.index
                            if const_expr(is_even_prefetch):
                                cute.copy(
                                    thr_copy_AIdx,
                                    tAgAIdx[None, None, k_tile],
                                    tAsAIdx[None, None, stage_idx],
                                )
                            else:
                                for m in cutlass.range(tAsAIdx.shape[1], unroll_full=True):
                                    if tAcAIdx[0, m] < prefetch_dim:
                                        cute.copy(
                                            thr_copy_AIdx,
                                            tAgAIdx[None, m, k_tile],
                                            tAsAIdx[None, m, stage_idx],
                                        )
                            a_prefetch_pipeline.producer_commit(a_prefetch_producer_state)
                            a_prefetch_producer_state.advance()
                        if 0 < k_tile_cnt:
                            k_tile = k_tile_cnt - 1
                            k_limit = len_k - k_tile * tile_K
                            if const_expr(not is_even_prefetch):
                                k_limit = min(k_limit, prefetch_dim)
                            tApAIdx_k = cute.make_rmem_tensor((1, tAsAIdx.shape[1]), Boolean)
                            for m in cutlass.range(tAsAIdx.shape[1], unroll_full=True):
                                tApAIdx_k[0, m] = tAcAIdx[0, m] < k_limit
                            a_prefetch_pipeline.producer_acquire(a_prefetch_producer_state)
                            stage_idx = a_prefetch_producer_state.index
                            if const_expr(is_even_prefetch):
                                cute.copy(
                                    thr_copy_AIdx,
                                    tAgAIdx[None, None, k_tile],
                                    tAsAIdx[None, None, stage_idx],
                                    pred=tApAIdx_k,
                                )
                            else:
                                for m in cutlass.range(tAsAIdx.shape[1], unroll_full=True):
                                    if tAcAIdx[0, m] < prefetch_dim:
                                        cute.copy(
                                            thr_copy_AIdx,
                                            tAgAIdx[None, m, k_tile],
                                            tAsAIdx[None, m, stage_idx],
                                            pred=tApAIdx_k[None, m],
                                        )
                            a_prefetch_pipeline.producer_commit(a_prefetch_producer_state)
                            a_prefetch_producer_state.advance()
                    # Advance to next tile
                    tile_scheduler.advance_to_next_work()
                    work_tile = tile_scheduler.get_current_work()

        # Specialized TMA epi load warp
        if warp_idx == self.epi_load_warp_id:
            if const_expr(self.realloc_regs):
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            # PDL: wait for prior kernel before any C TMA loads (matches cutlass C++ epi_load)
            if const_expr(self.use_pdl and has_epi_load):
                cute.arch.griddepcontrol_wait()
            if const_expr(has_epi_load):
                epi_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.epi_c_stage
                )
                do_epi_load_barrier_wait = Boolean(True)
                # Persistent tile scheduling loop
                tile_scheduler = TileSchedulerCls()
                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    # Get tile coord from tile scheduler
                    # (pid_m, pid_n, split_idx | None, batch_idx), decoded by the scheduler
                    tile_coord_mnkl = work_tile.tile_idx
                    batch_idx, split_idx = tile_coord_mnkl[3], tile_coord_mnkl[2]
                    copy_C = None
                    if const_expr(has_C):
                        if const_expr(varlen_manager.varlen_n):
                            # C ragged to the block's columns (as the D store); the n coordinate is folded in
                            mC_blk = varlen_manager.offset_block_epi(
                                mC_mnl,
                                batch_idx,
                                tile_coord_mnkl[1],
                                self.cta_tile_shape_mnk[1],
                                self.varlen_n_granule,
                            )
                            coord_C = (tile_coord_mnkl[0], Int32(0), *tile_coord_mnkl[2:])
                        else:
                            mC_blk = varlen_manager.offset_batch_epi(mC_mnl, batch_idx)
                            coord_C = tile_coord_mnkl
                        copy_C_fn, _, _ = self.epilog_gmem_copy_and_partition(
                            tma_atom_c,
                            mC_blk,
                            self.cta_tile_shape_mnk[:2],
                            epi_tile,
                            sC,
                            coord_C,
                        )
                        copy_C = copy_utils.tma_producer_copy_fn(copy_C_fn, epi_pipeline)
                    tile_load_copy_fns = self.epi_tile_load_g2s_copy_fns(
                        epilogue_params,
                        epi_smem_tensors,
                        tile_coord_mnkl,
                        varlen_manager,
                        epi_pipeline,
                    )
                    copy_epi_load = copy_utils.chain_tma_producer_copy_fns(
                        (copy_C, *tile_load_copy_fns)
                    )
                    if do_epi_load_barrier_wait:
                        epi_load_barrier.arrive_and_wait()
                        do_epi_load_barrier_wait = Boolean(False)
                    epi_tile_shape = cute.zipped_divide(
                        cute.make_layout(self.cta_tile_shape_mnk[:2]), epi_tile
                    ).shape[1]
                    epi_tile_num = const_expr(cute.size(epi_tile_shape))
                    # Hier subtile coords, ordered exactly as the epilogue store
                    # loop consumes stages (gemm_base.epilogue): every copy fn
                    # receives a subscriptable (epi_m, epi_n) coordinate — flat
                    # indices only match consumption order for m-major epilogues.
                    epi_load_layout = cute.make_ordered_layout(
                        epi_tile_shape, order=(0, 1) if const_expr(self.epi_m_major) else (1, 0)
                    )
                    # Split-K (serial/parallel): only the finalizing split runs the
                    # epilogue, so only its tiles consume C — skip the loads (and the
                    # pipeline slots) for non-finalizing splits, symmetric with the
                    # epilogue warps' skip in epilogue_split_k. The const_expr prefix
                    # folds at trace time (quack.dsl.mixed_constexpr_if), so
                    # split_k == 1 codegen has no dynamic if at all.
                    if (
                        const_expr(self.split_k == 1 or self.split_k_mode == SplitKMode.SEPARATE)
                        or split_idx == self.split_k - 1
                    ):
                        for epi_idx in cutlass.range(epi_tile_num, unroll=1):
                            epi_pipeline.producer_acquire(epi_producer_state)
                            copy_epi_load(
                                src_idx=epi_load_layout.get_hier_coord(epi_idx),
                                producer_state=epi_producer_state,
                            )
                            # Epi pipeline's producer commit is a NOP
                            epi_pipeline.producer_commit(epi_producer_state)
                            epi_producer_state.advance()
                    # Advance to next tile
                    tile_scheduler.advance_to_next_work()
                    work_tile = tile_scheduler.get_current_work()
                    # End of persistent scheduler loop
                epi_pipeline.producer_tail(epi_producer_state)

        # Specialized MMA warp
        if warp_idx == self.mma_warp_id:
            if const_expr(self.realloc_regs):
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            # Retrieving tensor memory ptr and make accumulator tensor
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # Partition shared/tensor memory tensor for TiledMMA_A/B/D
            # (MMA, MMA_M, MMA_K, STAGE)
            tCrA = tiled_mma.make_fragment_A(sA_mma)
            # (MMA, MMA_N, MMA_K, STAGE)
            tCrB = tiled_mma.make_fragment_B(sB)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            tCtSFA_base, tCtSFB_base = None, None
            copy_s2t_sfa_base, copy_s2t_sfb_base = None, None
            if const_expr(self.blockscaled):
                # (MMA, MMA_M/N, MMA_K)
                tCtSFA_layout, tCtSFB_layout = self._make_sf_tmem_layouts(
                    tiled_mma, sfa_smem_layout, sfb_smem_layout
                )
                if const_expr(self.overlap_accum_sf):
                    # Stage 0 at col 0 (half 0), stage 1 at col 256 (half 1); stride in sf elements.
                    acc_stage_cols = const_expr(
                        tcgen05.find_tmem_tensor_col_offset(tCtAcc_base[None, None, None, 0])
                    )
                    sfa_col_offset = 0
                    sf_stage_layout = cute.make_layout(
                        2, stride=acc_stage_cols * (32 // self.sf_dtype.width)
                    )
                else:
                    # Single fixed stage placed immediately after all Acc stages.
                    sfa_col_offset = const_expr(tcgen05.find_tmem_tensor_col_offset(tCtAcc_base))
                    sf_stage_layout = cute.make_layout(1, stride=0)
                sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + sfa_col_offset, dtype=self.sf_dtype)
                sfa_tmem_cols = const_expr(
                    tcgen05.find_tmem_tensor_col_offset(
                        cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
                    )
                )
                sfb_tmem_ptr = cute.recast_ptr(
                    acc_tmem_ptr + sfa_col_offset + sfa_tmem_cols, dtype=self.sf_dtype
                )
                # (MMA, MMA_M/N, MMA_K, SF_STAGE)
                tCtSFA_base = cute.make_tensor(
                    sfa_tmem_ptr, cute.append(tCtSFA_layout, sf_stage_layout)
                )
                tCtSFB_base = cute.make_tensor(
                    sfb_tmem_ptr, cute.append(tCtSFB_layout, sf_stage_layout)
                )
                copy_s2t_sfa_base = copy_utils.s2t_get_copy_fn(sSFA, tCtSFA_base, self.cta_group)
                copy_s2t_sfb_base = copy_utils.s2t_get_copy_fn(sSFB, tCtSFB_base, self.cta_group)

            # PDL: the varlen initial-work scan reads cu_seqlens from gmem
            # the predecessor may still be writing; decoding (and caching) a
            # stale partition desyncs this warp from the load warp's tiles.
            # Varlen only: dense decode reads no gmem, and the extra wait
            # costs ~1% on small dense PDL chains.
            if const_expr(self.use_pdl and (varlen_m or varlen_k or self.varlen_n)):
                cute.arch.griddepcontrol_wait()
            # Persistent tile scheduling loop
            tile_scheduler = TileSchedulerCls()
            work_tile = tile_scheduler.initial_work_tile_info()
            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                # (pid_m, pid_n, split_idx | None, batch_idx), decoded by the scheduler
                tile_coord_mnkl = work_tile.tile_idx
                batch_idx, split_idx = tile_coord_mnkl[3], tile_coord_mnkl[2]
                k_len = varlen_manager.len_k(batch_idx)
                k_tile_total = cute.ceil_div(k_len, self.mma_tiler[2])
                k_tile_start, k_tile_cnt = tile_scheduler.get_split_k_tile_range(
                    k_tile_total, split_idx
                )
                # Set tensor memory buffer for current tile
                # (MMA, MMA_M, MMA_N)
                if const_expr(self.overlap_accum_sf):
                    # 1-stage pipeline (producer starts at phase=1): Acc and SF occupy opposite TMEM halves.
                    acc_stage_idx = acc_producer_state.phase ^ 1
                    sf_stage_idx = acc_producer_state.phase
                else:
                    acc_stage_idx = acc_producer_state.index
                    sf_stage_idx = 0
                tCtAcc = tCtAcc_base[None, None, None, acc_stage_idx]
                tCtSFA, tCtSFB_mma = None, None
                copy_s2t_sfa, copy_s2t_sfb = None, None
                sf_valid_insts = None
                if const_expr(self.blockscaled):
                    tCtSFA = tCtSFA_base[None, None, None, sf_stage_idx]
                    tCtSFB_mma = tCtSFB_base[None, None, None, sf_stage_idx]
                    if const_expr(self.sfb_n_atom_misaligned):
                        # Trick 2 (TMEM half-atom shift): odd N-tiles of tile_n=64/192
                        # start 64-N into their first atom; shift the 32-N-group mode
                        # by +2 (= 64 N-cols = 2 TMEM cols, 2-col aligned for MMA).
                        tCtSFB_mma = cute.domain_offset(
                            ((((None, (tile_coord_mnkl[1] & 1) * 2), None), None), None, None),
                            tCtSFB_mma,
                        )
                    copy_s2t_sfa = partial(copy_s2t_sfa_base, dst_stage_idx=sf_stage_idx)
                    copy_s2t_sfb = partial(copy_s2t_sfb_base, dst_stage_idx=sf_stage_idx)
                    # Valid instructions in a ragged-K last tile; the mma loop skips the
                    # all-pad rest (see self.mma). % maps a full tile to 0 (nothing to skip).
                    num_insts = self.mma_tiler[2] // self.mma_inst_shape_mnk[2]
                    sf_valid_insts = Int32(
                        cute.ceil_div(
                            Int32(Uint32(k_len) % self.mma_tiler[2]),
                            self.mma_inst_shape_mnk[2],
                        )
                        % num_insts
                    )
                    # Only the split holding the global last k-tile is ragged.
                    if k_tile_start + k_tile_cnt != k_tile_total:
                        sf_valid_insts = Int32(0)
                iket.range_push("mma")
                n_inst = None
                if const_expr(varlen_manager.varlen_n):
                    # varlen_n: the tile's MMAs at the block's rows rounded to 16, a runtime N
                    n_valid = varlen_manager.block_n_valid(
                        batch_idx,
                        tile_coord_mnkl[1],
                        self.cta_tile_shape_mnk[1],
                        self.varlen_n_granule,
                    )
                    n_inst = self.varlen_n_inst(n_valid)
                ab_consumer_state, acc_producer_state, tiled_mma = self.mma(
                    ab_pipeline,
                    acc_pipeline,
                    ab_consumer_state,
                    acc_producer_state,
                    tiled_mma,
                    tCrA,
                    tCrB,
                    tCtAcc,
                    k_tile_cnt,
                    is_leader_cta,
                    cta_rank_in_cluster,
                    tCtSFA,
                    tCtSFB_mma,
                    copy_s2t_sfa,
                    copy_s2t_sfb,
                    sf_valid_insts,
                    n_inst,
                )
                iket.range_pop()
                # Advance to next tile
                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()

            # PDL: hint the next kernel to launch early now that all MMAs are issued
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            tmem_alloc_barrier.arrive()
            # Wait for accumulator buffer empty
            acc_pipeline.producer_tail(acc_producer_state)

        #
        # Specialized epilogue warps
        #
        if warp_idx < self.mma_warp_id:
            if const_expr(self.realloc_regs):
                cute.arch.setmaxregister_increase(self.num_regs_epi)
            # Alloc tensor memory buffer
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()

            is_tma_warp = Boolean(warp_idx == self.epilog_warp_id[0])

            # Retrieving tensor memory ptr and make accumulator tensor
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            # Partition for epilogue
            epi_tidx = tidx
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, epi_tile, use_2cta_instrs
            )

            tTR_rD = cute.make_rmem_tensor(tTR_rAcc.shape, self.acc_dtype)
            tiled_copy_r2s, tRS_rD, tRS_sD = self.epilog_smem_store_and_partition(
                tiled_copy_t2r, self.epi_d_layout, self.d_stage_dtype, tTR_rD, sD, epi_tidx
            )
            tRS_rC, tSR_rC, tSR_sC = None, None, None
            tiled_copy_s2r = None
            if const_expr(mC_mnl is not None):
                tiled_copy_s2r, tRS_rC, tSR_rC, tSR_sC = self.epilog_smem_load_and_partition(
                    tiled_copy_t2r, self.c_layout, self.c_dtype, sC, tRS_rD.layout, epi_tidx
                )

            # PDL: see the MMA warp — the varlen initial-work scan must not
            # read cu_seqlens before the predecessor's writes are visible.
            if const_expr(self.use_pdl and (varlen_m or varlen_k or self.varlen_n)):
                cute.arch.griddepcontrol_wait()
            # Persistent tile scheduling loop
            tile_scheduler = TileSchedulerCls()
            work_tile = tile_scheduler.initial_work_tile_info()
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            epi_store_pipeline = self.make_epi_store_pipeline()
            epi_read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.epi_c_stage
            )
            while work_tile.is_valid_tile:
                # Prefetch the next work tile before the epilogue: the response is
                # already in smem (3-stage sched pipeline), and consuming it here
                # hides the ~300ns decode (swizzle + async fence) behind this tile's
                # epilogue — the pacing chain for small-K / double-store epilogues.
                # advance_to_next_work stays after the body: num_tiles_executed must
                # count completed tiles during the body (sD stage cycling).
                next_work_tile = tile_scheduler.get_current_work()
                # Get tile coord from tile scheduler
                # (pid_m, pid_n, split_idx | None, batch_idx), decoded by the scheduler
                tile_coord_mnkl = work_tile.tile_idx
                batch_idx, split_idx = tile_coord_mnkl[3], tile_coord_mnkl[2]
                # Set tensor memory buffer for current tile
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_M)
                epi_acc_stage = (
                    acc_consumer_state.phase
                    if const_expr(self.overlap_accum_sf)
                    else acc_consumer_state.index
                )
                tTR_tAcc = tTR_tAcc_base[None, None, None, None, None, epi_acc_stage]
                # Wait for accumulator buffer full
                acc_pipeline.consumer_wait(acc_consumer_state)

                # the tile's store: the TMA store at a D tile coordinate, or the operator's own copy
                coord_D, copy_D = self.dist_op.store_tile(
                    self, ctx, sD, epi_tile, epi_tidx, tile_coord_mnkl, batch_idx, varlen_manager
                )
                store_pipeline = epi_store_pipeline if const_expr(copy_D is None) else None
                if const_expr(has_D and copy_D is None):
                    # Staged split-K: D is the f32 partials workspace, whose batch mode is the
                    # combined (l * split_k + split) index from the scheduler.
                    d_batch_idx = batch_idx
                    if const_expr(self.split_k > 1 and self.split_k_mode == SplitKMode.SEPARATE):
                        d_batch_idx = tile_scheduler.get_combined_batch_idx(batch_idx, split_idx)
                    if const_expr(varlen_manager.varlen_n):
                        # D ragged to the block's columns; the n coordinate is folded in
                        mD_blk = varlen_manager.offset_block_epi(
                            mD_mnl,
                            d_batch_idx,
                            coord_D[1],
                            self.cta_tile_shape_mnk[1],
                            self.varlen_n_granule,
                        )
                        coord_D = (coord_D[0], Int32(0), *coord_D[2:])
                    else:
                        mD_blk = varlen_manager.offset_batch_epi(mD_mnl, d_batch_idx)
                    copy_D, _, _ = self.epilog_gmem_copy_and_partition(
                        tma_atom_d,
                        mD_blk,
                        self.cta_tile_shape_mnk[:2],
                        epi_tile,
                        sD,
                        coord_D,
                    )

                copy_C = None  # We're using a separate warp to load C

                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                k_len = varlen_manager.len_k(batch_idx)
                # Zero K (host-specialized dense K=0, or an empty varlen_k
                # group): the MMA loop runs no iterations and never writes
                # TMEM, so the epilogue must not load the accumulator (stale
                # TMEM from a previous kernel/tile).
                clear_acc = True if const_expr(self._k_zero) else (varlen_k and k_len == 0)
                if const_expr(self.split_k > 1):
                    # An empty split (split_k > total k-tiles) still runs the epilogue with a
                    # zero contribution so the serial-semaphore turnstile advances.
                    k_tile_total = cute.ceil_div(k_len, self.cta_tile_shape_mnk[2])
                    _, k_tile_cnt_split = tile_scheduler.get_split_k_tile_range(
                        k_tile_total, split_idx
                    )
                    clear_acc = k_tile_cnt_split == 0
                load_acc_subtile = partial(
                    self.epi_load_acc_subtile,
                    tiled_copy_t2r,
                    tiled_copy_r2s,
                    tTR_tAcc,
                    tTR_rAcc,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                    clear_acc=clear_acc,
                )

                # Split-K (serial/parallel): non-finalizing splits commit raw f32 partials
                # to the tile's workspace and skip the epilogue; the last split waits for
                # the tile's completion flag and runs the full epilogue on the summed
                # accumulator (CUTLASS-3.x stream-K fixup semantics).
                iket.range_push("epilogue")
                epi_fn = partial(
                    self.epilogue,
                    epilogue_params,
                    epi_smem_tensors,
                    epi_pipeline,
                    store_pipeline,
                    epi_read_state,
                    None,  # epi_producer_state
                    epi_tile,
                    # load_acc_subtile is the one argument left unbound
                    tRS_rD=tRS_rD,
                    tRS_rC=tRS_rC,
                    tiled_copy_t2r=tiled_copy_t2r,
                    tiled_copy_r2s=tiled_copy_r2s,
                    tRS_sD=tRS_sD,
                    tiled_copy_s2r=tiled_copy_s2r,
                    tSR_rC=tSR_rC,
                    tSR_sC=tSR_sC,
                    copy_D=copy_D,
                    copy_C=copy_C,
                    tile_coord_mnkl=tile_coord_mnkl,
                    varlen_manager=varlen_manager,
                    epilogue_barrier=self.epilogue_barrier,
                    tile_scheduler=tile_scheduler,
                    tidx=epi_tidx,
                    is_tma_warp=is_tma_warp,
                )
                epi_read_state, _ = self.epilogue_split_k(
                    epilogue_params,
                    epi_fn,
                    load_acc_subtile,
                    tRS_rD,
                    epi_tile,
                    epi_read_state,
                    None,  # epi_producer_state
                    store_pipeline,
                    tile_coord_mnkl,
                    self.epilogue_barrier,
                    epi_tidx,
                    is_tma_warp,
                    varlen_manager=varlen_manager,
                )
                # acc_pipeline.consumer_release was already called in self.epi_load_acc_subtile
                acc_consumer_state.advance()
                iket.range_pop()
                # the tile's epilogue is issued: the operator publishes it
                self.dist_op.signal_tile(
                    self, ctx, tile_coord_mnkl, store_pipeline, is_tma_warp, epi_tidx
                )

                # Advance to next tile
                tile_scheduler.advance_to_next_work()
                work_tile = next_work_tile

            # Wait for D store complete
            if is_tma_warp:
                epi_store_pipeline.producer_tail()

            # Dealloc the tensor memory buffer
            tmem.relinquish_alloc_permit()
            tmem_alloc_barrier.arrive_and_wait()
            tmem.free(acc_tmem_ptr)

    def _load_mcast_geometry(
        self,
        cluster_layout_vmnk: cute.Layout,
        cluster_shape_mnk: Tuple[int, int, int],
        cta_rank_in_cluster: Int32,
    ) -> _LoadMcastGeometry:
        """Multicast masks + partition coords/layouts for the A/B(/SFA/SFB) TMA loads
        of ONE cluster shape: A/SFA are same-M across N peers, B same-N across M
        peers, and SFB spans every cluster-M CTA including the 2-CTA MMA pair peer
        (duplicated, not V-split — halves SFB gmem traffic within a pair)."""
        num_mcast_ctas_a = cute.size(cluster_layout_vmnk.shape[2])
        num_mcast_ctas_b = cute.size(cluster_layout_vmnk.shape[1])
        coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        cluster_layout_sfb_vmnk, sfb_coord_vmnk, sfb_cta_layout = None, None, None
        if const_expr(self.blockscaled):
            cluster_layout_sfb_vmnk = cute.tiled_divide(
                cute.make_layout(cluster_shape_mnk), ((1,),)
            )
            sfb_coord_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank_in_cluster)
            # SFB multicast: same-N across all cluster-M CTAs (the atom's
            # num_multicast = cluster_m splits the SF tile across the group).
            sfb_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
            )
        a_mcast_mask, b_mcast_mask, sfb_mcast_mask = None, None, None
        if const_expr(num_mcast_ctas_a > 1 or num_mcast_ctas_b > 1 or self.use_2cta_instrs):
            a_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, coord_vmnk, mcast_mode=2
            )
            b_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, coord_vmnk, mcast_mode=1
            )
            if const_expr(self.blockscaled):
                sfb_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_sfb_vmnk, sfb_coord_vmnk, mcast_mode=1
                )
        return _LoadMcastGeometry(
            coord_vmnk=coord_vmnk,
            a_cta_layout=cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape),
            b_cta_layout=cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape),
            a_mcast_mask=a_mcast_mask,
            b_mcast_mask=b_mcast_mask,
            sfb_mcast_mask=sfb_mcast_mask,
            sfb_coord_vmnk=sfb_coord_vmnk,
            sfb_cta_layout=sfb_cta_layout,
        )

    def _make_tma_load_copies(
        self,
        ab_atoms_tensors: tuple,
        sf_atoms_tensors: tuple,
        geo: _LoadMcastGeometry,
        varlen_manager: VarlenManager,
        batch_idx: Int32,
        mma_tile_coord_mnl: tuple,
        thr_mma,
        smem_tensors: tuple,
    ):
        """Per-work-tile gmem tiling, TMA partition and copy fns for ONE load-atom set
        (preferred or fallback). An absent fallback atom reuses the preferred copy."""
        tma_atom_a, mA_mkl, tma_atom_b, mB_nkl = ab_atoms_tensors
        tma_atom_sfa, mSFA_mkl, tma_atom_sfb, mSFB_nkl = sf_atoms_tensors
        sA, sB, sSFA, sSFB_tma = smem_tensors
        copy_A, copy_B, copy_SFA, copy_SFB = None, None, None, None
        if const_expr(tma_atom_a is not None and not self.gather_A):
            # (bM, bK, RestK)
            gA_mk = cute.local_tile(
                varlen_manager.offset_batch_A(mA_mkl, batch_idx),
                cute.select(self.mma_tiler, [0, 2]),
                (mma_tile_coord_mnl[0], None),
            )
            # (MMA, MMA_M, MMA_K, RestK)
            copy_A, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_a,
                cta_coord=geo.coord_vmnk[2],
                cta_layout=geo.a_cta_layout,
                src_tensor=thr_mma.partition_A(gA_mk),
                dst_tensor=sA,
                mcast_mask=geo.a_mcast_mask,
            )
        if const_expr(tma_atom_b is not None):
            # (bN, bK, RestK)
            if const_expr(varlen_manager.varlen_n):
                # Even split: the tile starts at its block's first row (see VarlenManager).
                # A 2-CTA MMA of N rows takes B rows [0, N/2) from CTA 0 and [N/2, N) from
                # CTA 1, but partition_B slices the pair at tile_n/2: shift CTA 1's origin
                # back so the MMA's second half is the block's rows [N/2, N).
                n_valid = varlen_manager.block_n_valid(
                    batch_idx,
                    mma_tile_coord_mnl[1],
                    self.cta_tile_shape_mnk[1],
                    self.varlen_n_granule,
                )
                row_shift = Int32(0)
                if const_expr(self.use_2cta_instrs):
                    row_shift = (
                        geo.coord_vmnk[0]
                        * (self.varlen_n_inst(n_valid) - self.cta_tile_shape_mnk[1])
                        // 2
                    )
                gB_nk = cute.local_tile(
                    varlen_manager.offset_block_B(
                        mB_nkl,
                        batch_idx,
                        mma_tile_coord_mnl[1],
                        self.cta_tile_shape_mnk[1],
                        self.varlen_n_granule,
                        row_shift,
                    ),
                    cute.select(self.mma_tiler, [1, 2]),
                    (0, None),
                )
            else:
                gB_nk = cute.local_tile(
                    varlen_manager.offset_batch_B(mB_nkl, batch_idx),
                    cute.select(self.mma_tiler, [1, 2]),
                    (mma_tile_coord_mnl[1], None),
                )
            # (MMA, MMA_N, MMA_K, RestK)
            copy_B, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_b,
                cta_coord=geo.coord_vmnk[1],
                cta_layout=geo.b_cta_layout,
                src_tensor=thr_mma.partition_B(gB_nk),
                dst_tensor=sB,
                mcast_mask=geo.b_mcast_mask,
            )
        if const_expr(tma_atom_sfa is not None):
            # (bM, bK): SFA uses the tile-aligned per-batch offset (padded SF
            # layout), not the A-data offset — allows varlen_m seqlens that
            # aren't multiples of 128.
            gSFA_mkl = cute.local_tile(
                varlen_manager.offset_batch_SFA(mSFA_mkl, batch_idx),
                cute.select(self.mma_tiler, [0, 2]),
                (mma_tile_coord_mnl[0], None),
            )
            copy_SFA, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_sfa,
                cta_coord=geo.coord_vmnk[2],
                cta_layout=geo.a_cta_layout,
                src_tensor=thr_mma.partition_A(gSFA_mkl),
                dst_tensor=sSFA,
                filter_zeros=True,
                mcast_mask=geo.a_mcast_mask,
            )
        if const_expr(tma_atom_sfb is not None):
            # (bN_sf, bK, RestK)
            # Trick 1 (TMA whole-atom offset): shift mSFB's outer 128-N
            # atom mode to pid_n*tile_n//128, then tile a round_up(tile_n, 128)
            # window at coord 0 (handles tile_n=64/128/192/256 uniformly).
            sfb_window_n = cute.round_up(self.mma_tiler[1], 128)
            if const_expr(varlen_manager.varlen_n):
                # Per-block SF atoms: the block's window starts at its own atoms.
                gSFB_atoms = varlen_manager.offset_block_SFB(
                    mSFB_nkl, batch_idx, mma_tile_coord_mnl[1], self.cta_tile_shape_mnk[1]
                )
            else:
                sfb_first_atom = (mma_tile_coord_mnl[1] * (self.cta_tile_shape_mnk[1] // 64)) >> 1
                gSFB_atoms = cute.domain_offset(
                    ((None, sfb_first_atom), None),
                    varlen_manager.offset_batch_SFB(mSFB_nkl, batch_idx),
                )
            gSFB_nk = cute.local_tile(gSFB_atoms, (sfb_window_n, self.mma_tiler[2]), (0, None))
            copy_SFB, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_sfb,
                cta_coord=geo.sfb_coord_vmnk[1],
                cta_layout=geo.sfb_cta_layout,
                src_tensor=gSFB_nk,
                dst_tensor=sSFB_tma,
                filter_zeros=True,
                mcast_mask=geo.sfb_mcast_mask,
            )
        return copy_A, copy_B, copy_SFA, copy_SFB

    @cute.jit
    def _make_gather_A_copy(
        self,
        mA_mkl: cute.Tensor,
        sA: cute.Tensor,
        sAIdx: cute.Tensor,  # if varlen, this is already sliced into the current prefetch stage
        tma_atom_a: Optional[cute.CopyAtom],
        varlen_manager: VarlenManager,
        tile_coord_mnkl,
        batch_idx: Int32,
        warp_idx: Int32,
    ):
        """Create copy_A and prefetch_A for gather_A (cp.async and TMA gather paths).
        sAIdx: sAIdx sliced to the current prefetch stage (for varlen_m paths).
        For varlen_k TMA gather, sAIdx (full) is used instead.
        """
        varlen_m = varlen_manager.varlen_m
        varlen_k = varlen_manager.varlen_k
        if const_expr(varlen_m):
            mA_mk = mA_mkl
        else:
            mA_mk = cute.local_tile(
                mA_mkl, (self.cta_tile_shape_mnk[0],), (tile_coord_mnkl[0], None)
            )
        len_m = varlen_manager.len_m(batch_idx)
        len_k = varlen_manager.len_k(batch_idx)
        dma_warp_idx = warp_idx - self.ab_load_warp_id
        dma_tidx = cute.arch.thread_idx()[0] - self.ab_load_warp_id * 32
        copy_A, prefetch_A = None, None
        if const_expr(self.use_tma_gather):
            if const_expr(varlen_m):
                copy_A = copy_utils.gather_m_get_tma_copy_fn(
                    tma_atom_a,
                    mA_mk,
                    sA,
                    sAIdx,
                    dma_warp_idx,
                    num_warps=self.num_ab_load_warps,
                )
            elif const_expr(varlen_k):
                copy_A, prefetch_A = copy_utils.gather_k_get_tma_copy_fn(
                    tma_atom_a,
                    mA_mk,
                    sA,
                    sAIdx,
                    dma_warp_idx,
                    num_warps=self.num_ab_load_warps,
                    limit_k=len_k,
                )
        else:
            # cp.async path
            tiled_copy_A = self._make_gmem_tiled_copy_A(
                self.a_dtype, self.a_layout, self.num_ab_load_warps * 32
            )
            thr_copy_A = tiled_copy_A.get_slice(dma_tidx)
            if const_expr(varlen_m):
                copy_A = copy_utils.gather_m_get_copy_fn(
                    thr_copy_A,
                    mA_mk,
                    sA,
                    sAIdx,
                    limit_m=len_m - tile_coord_mnkl[0] * self.cta_tile_shape_mnk[0],
                    limit_k=len_k,
                )
            else:
                copy_A, prefetch_A = copy_utils.gather_k_get_copy_fn(
                    thr_copy_A,
                    mA_mk,
                    sA,
                    sAIdx,
                    limit_m=len_m - tile_coord_mnkl[0] * self.cta_tile_shape_mnk[0],
                    limit_k=len_k,
                )
        return copy_A, prefetch_A

    @cute.jit
    def load_AB_gather_A(
        self,
        ab_pipeline: cutlass.pipeline.PipelineAsync,
        ab_producer_state: cutlass.pipeline.PipelineState,
        a_prefetch_consumer_state: Optional[cutlass.pipeline.PipelineState],
        copy_A: Callable,
        prefetch_A: Optional[Callable],
        copy_B: Callable,
        k_tile_cnt: Int32,
        varlen_m: bool = True,
    ) -> Tuple[cutlass.pipeline.PipelineState, Optional[cutlass.pipeline.PipelineState]]:
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # Peek (try_wait) AB buffer empty for k_block = prefetch_k_tile_cnt
        peek_ab_empty_status = Boolean(True)
        if 0 < k_tile_cnt:
            peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
        # TMA load on B and cp.async on A
        for k_tile in cutlass.range(k_tile_cnt - 1, unroll=2 if const_expr(varlen_m) else 1):
            smem_idx = ab_producer_state.index
            prefetch_out = ()
            if const_expr(prefetch_A is not None):  # Prefetch early, even before smem is free
                prefetch_out = (prefetch_A(k_tile, smem_idx, a_prefetch_consumer_state),)
                a_prefetch_consumer_state.advance()
            # Wait for A/B buffers to be empty before loading into them
            # Also sets the transaction barrier for the A/B buffers
            # A tiny bit faster to rotate the warp that does TMA
            is_tma_warp = warp_idx == self.ab_load_warp_id + (k_tile % self.num_ab_load_warps)
            ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status, is_tma_warp)
            # A bit faster to load B first while we calculate the indices for A
            tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
            if is_tma_warp:
                copy_B(k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr)
            copy_A(k_tile, smem_idx, *prefetch_out)
            # This tells mbarrier to track the completion of cp.async
            ab_pipeline.producer_cpasync_commit(ab_producer_state)
            ab_producer_state.advance()
            peek_ab_empty_status = Boolean(True)
            if k_tile + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
        # bound checking in the K dimension on the last k_tile
        if 0 < k_tile_cnt:
            k_tile = k_tile_cnt - 1
            smem_idx = ab_producer_state.index
            prefetch_out = ()
            if const_expr(prefetch_A is not None):  # Prefetch early, even before smem is free
                prefetch_out = (prefetch_A(k_tile, smem_idx, a_prefetch_consumer_state, pred=True),)
                a_prefetch_consumer_state.advance()
            is_tma_warp = warp_idx == self.ab_load_warp_id + k_tile % self.num_ab_load_warps
            ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status, is_tma_warp)
            tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
            if is_tma_warp:
                copy_B(k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr)
            copy_A(k_tile, smem_idx, *prefetch_out, pred=True)
            ab_pipeline.producer_cpasync_commit(ab_producer_state)
            ab_producer_state.advance()
        return ab_producer_state, a_prefetch_consumer_state

    @cute.jit
    def load_AB_tma_gather(
        self,
        ab_pipeline: cutlass.pipeline.PipelineAsync,
        ab_producer_state: cutlass.pipeline.PipelineState,
        a_prefetch_consumer_state: Optional[cutlass.pipeline.PipelineState],
        copy_A: Callable,
        prefetch_A: Optional[Callable],
        copy_B: Callable,
        k_tile_cnt: Int32,
    ) -> Tuple[cutlass.pipeline.PipelineState, Optional[cutlass.pipeline.PipelineState]]:
        """Unified TMA gather loading loop for both varlen_m and varlen_k.

        For varlen_m: a_prefetch_pipeline is None, copy_A receives k_tile as src_idx.
        For varlen_k: a_prefetch_pipeline is set, copy_A receives the prefetch stage index,
          and indices are consumed/released per K-tile.
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        peek_ab_empty_status = Boolean(True)
        if 0 < k_tile_cnt:
            peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
        for k_tile in cutlass.range(k_tile_cnt, unroll=1):
            smem_idx = ab_producer_state.index
            prefetch_out = ()
            if const_expr(prefetch_A is not None):  # Prefetch early, even before smem is free
                prefetch_out = (prefetch_A(k_tile, smem_idx, a_prefetch_consumer_state),)
                a_prefetch_consumer_state.advance()
            is_tma_warp = warp_idx == self.ab_load_warp_id + (k_tile % self.num_ab_load_warps)
            ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status, is_tma_warp)
            tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
            if is_tma_warp:
                copy_B(k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr)
            copy_A(k_tile, smem_idx, *prefetch_out, tma_bar_ptr=tma_bar_ptr)
            ab_pipeline.producer_commit(ab_producer_state)
            ab_producer_state.advance()
            peek_ab_empty_status = Boolean(True)
            if k_tile + 1 < k_tile_cnt:
                peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
        return ab_producer_state, a_prefetch_consumer_state

    @cute.jit
    def varlen_n_inst(self, n_valid: Int32) -> Int32:
        """varlen_n: the MMA-N a block of n_valid rows runs at, the rows rounded to 16. The B
        load's CTA split and the MMA both use it."""
        return cutlass.max(cute.ceil_div(n_valid, 16) * 16, Int32(16))

    @cute.jit
    def umma_dynamic_n(
        self,
        acc: cute.Tensor,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        n_inst: Int32,
        accumulate: Int32,
        tCtSFA: Optional[cute.Tensor] = None,
        tCtSFB: Optional[cute.Tensor] = None,
    ):
        """cute.gemm(tiled_mma, acc, tCrA, tCrB, acc) at a runtime N: the same operands (the
        k-block's smem descriptors, the accumulator, its SF tmem when blockscaled), issued as
        tcgen05.mma.cta_group::2 with an instruction descriptor of N = n_inst (the pair's MMA
        reads each CTA's first n_inst / 2 B rows)."""
        tmem_addr = acc.iterator.toint()
        a_desc = tcgen05.smem_descriptor_to_int(tCrA.iterator)
        b_desc = tcgen05.smem_descriptor_to_int(tCrB.iterator)
        with cute.arch.elect_one():
            if const_expr(self.blockscaled):
                sfa_addr = tCtSFA.iterator.toint()
                sfb_addr = tCtSFB.iterator.toint()
                if const_expr(self.a_dtype is cutlass.Float4E2M1FN):
                    idesc = instr_desc_mxf4nvf4(n_inst, self.mma_tiler[0])
                    umma_mxf4nvf4_2sm(
                        tmem_addr, a_desc, b_desc, idesc, sfa_addr, sfb_addr, accumulate
                    )
                else:
                    idesc = instr_desc_mxf8f6f4(n_inst, self.mma_tiler[0])
                    umma_mxf8f6f4_2sm(
                        tmem_addr, a_desc, b_desc, idesc, sfa_addr, sfb_addr, accumulate
                    )
            else:
                idesc = instr_desc_f16(
                    n_inst,
                    self.mma_tiler[0],
                    self.a_dtype == cutlass.BFloat16,
                    self.b_dtype == cutlass.BFloat16,
                )
                umma_f16_2sm(tmem_addr, a_desc, b_desc, idesc, accumulate)

    @cute.jit
    def mma(
        self,
        ab_pipeline: cutlass.pipeline.PipelineAsync,
        acc_pipeline: cutlass.pipeline.PipelineAsync,
        ab_consumer_state: cutlass.pipeline.PipelineState,
        acc_producer_state: cutlass.pipeline.PipelineState,
        tiled_mma: cute.TiledMma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        acc: cute.Tensor,
        k_tile_cnt: Int32,
        is_leader_cta: Boolean,
        cta_rank_in_cluster: Int32,
        tCtSFA: Optional[cute.Tensor] = None,
        tCtSFB: Optional[cute.Tensor] = None,
        copy_s2t_sfa: Optional[Callable] = None,
        copy_s2t_sfb: Optional[Callable] = None,
        sf_valid_insts_last_tile: Optional[Int32] = None,
        # varlen_n: the tile's MMA N (varlen_n_inst); None = the compiled tiled_mma's N.
        n_inst: Optional[Int32] = None,
    ) -> Tuple[cutlass.pipeline.PipelineState, cutlass.pipeline.PipelineState, cute.TiledMma]:
        blockscaled = const_expr(copy_s2t_sfa is not None)
        dynamic_n = const_expr(n_inst is not None)
        if const_expr(blockscaled):
            assert all(x is not None for x in (tCtSFA, tCtSFB))
            assert copy_s2t_sfb is not None
        skip_sf_pad_insts = const_expr(sf_valid_insts_last_tile is not None)
        # If gather_A and use_2cta_instrs, the cp.async for the non-leader CTA will
        # arrive at an mbarrier on the non-leader CTA side, then the mma warp of the non-leader
        # CTA will wait for that then arrive at the mbarrier on the leader CTA.
        need_nonleader_cta = const_expr(
            self.gather_A and self.use_2cta_instrs and not self.use_tma_gather
        )
        # Peek (try_wait) AB buffer full for k_tile = 0
        peek_ab_full_status = Boolean(True)
        if 0 < k_tile_cnt and (is_leader_cta or need_nonleader_cta):
            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)
        # Wait for accumulator buffer empty
        if is_leader_cta:
            acc_pipeline.producer_acquire(acc_producer_state)
        # Reset the ACCUMULATE field for each tile
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        # Mma mainloop
        num_k_blocks = cute.size(tCrA, mode=[2])
        for k_tile in cutlass.range(k_tile_cnt, unroll=1):
            if const_expr(need_nonleader_cta):
                if not is_leader_cta:
                    ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)
                    with cute.arch.elect_one():
                        # The odd CTA signals the even CTA. The arrive must release this
                        # CTA's cp.async smem writes (generic proxy) at cluster scope for
                        # the leader's 2-CTA tcgen05.mma (async proxy) reading our smem
                        # over DSMEM (https://github.com/Dao-AILab/quack/issues/63).
                        mbarrier_arrive_release_cluster(
                            ab_pipeline.sync_object_full.get_barrier(ab_consumer_state.index),
                            cta_rank_in_cluster & 0xFE,
                            proxy="async",
                        )
            if is_leader_cta:
                # Conditionally wait for AB buffer full (preserves CTA-scope acquire
                # semantics for the leader's own cp.async.mbarrier.arrive per PTX §9.7.15.16.19).
                ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)
                if const_expr(self.gather_A and not self.use_tma_gather):
                    # Bridge the leader's own cp.async (generic proxy) writes to
                    # tcgen05.mma (async proxy) per PTX memory model (NVIDIA/cutlass#3799/#3948).
                    cute.arch.fence_view_async_shared()
                if const_expr(need_nonleader_cta):
                    # consumer_wait acquires at cta scope only; pair the non-leader's
                    # cluster-scope proxy release with a cluster-scope proxy acquire of
                    # the (already completed) phase before the 2-CTA MMA reads peer smem.
                    mbarrier_wait_cluster(
                        ab_pipeline.sync_object_full.get_barrier(ab_consumer_state.index),
                        ab_consumer_state.phase,
                        proxy="async",
                    )
                if const_expr(dynamic_n):
                    tcgen05_fence_after_thread_sync()
                #  Copy SFA/SFB from smem to tmem
                if const_expr(blockscaled):
                    copy_s2t_sfa(ab_consumer_state.index)
                    copy_s2t_sfb(ab_consumer_state.index)
                # Ragged K: the last k-tile's SF atom holds pad bytes beyond the
                # valid scale blocks. We exploit the fact that for mxfp8 the MMA
                # instruction K size equals the SF vec size (both 32), i.e. each
                # instruction consumes exactly one SF block: skipping the
                # instructions for pad blocks — whose A/B values are
                # TMA-zero-filled and contribute nothing — means the pad scales
                # are never consumed and the gmem pad may be arbitrary (e8m0 0xFF
                # = NaN would otherwise poison the accumulator via 0-value x
                # NaN-scale products). Instruction issue is a leader-only
                # decision, so this covers 2-CTA MMA too. fp4 has inst_k 64 (2
                # SF blocks for mxfp4, 4 for nvfp4), but we don't do varlen_k
                # for those formats. Wide forms skip only all-pad instructions; a dense K ending
                # mid-instruction reads one pad scale block, which must be finite.
                # (The set/gemm sequence is duplicated below because the DSL
                # rejects closures capturing staged values inside a dynamic if.)
                if const_expr(skip_sf_pad_insts):
                    num_mma_insts = Int32(num_k_blocks)
                    if sf_valid_insts_last_tile > 0 and k_tile == k_tile_cnt - 1:
                        num_mma_insts = sf_valid_insts_last_tile
                for k_blk_idx in cutlass.range(num_k_blocks, unroll_full=True):
                    k_blk_coord = (None, None, k_blk_idx, ab_consumer_state.index)
                    if const_expr(dynamic_n):
                        # varlen_n: the same MMA at a runtime N; the tile's first one overwrites
                        issue = Boolean(True)
                        if const_expr(skip_sf_pad_insts):
                            issue = k_blk_idx < num_mma_insts
                        if issue:
                            sfa, sfb = None, None
                            if const_expr(blockscaled):
                                sfa = tCtSFA[(None, None, k_blk_idx)]
                                sfb = tCtSFB[(None, None, k_blk_idx)]
                            self.umma_dynamic_n(
                                acc,
                                tCrA[k_blk_coord],
                                tCrB[k_blk_coord],
                                n_inst,
                                cutlass.min(k_tile + k_blk_idx, Int32(1)),
                                sfa,
                                sfb,
                            )
                    elif const_expr(blockscaled):
                        # Set SFA/SFB tensor to tiled_mma
                        sf_kblock_coord = (None, None, k_blk_idx)
                        if const_expr(skip_sf_pad_insts):
                            if k_blk_idx < num_mma_insts:
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kblock_coord].iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[sf_kblock_coord].iterator)
                                cute.gemm(tiled_mma, acc, tCrA[k_blk_coord], tCrB[k_blk_coord], acc)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        else:
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kblock_coord].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[sf_kblock_coord].iterator)
                            cute.gemm(tiled_mma, acc, tCrA[k_blk_coord], tCrB[k_blk_coord], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    else:
                        cute.gemm(tiled_mma, acc, tCrA[k_blk_coord], tCrB[k_blk_coord], acc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                # Async arrive AB buffer empty
                ab_pipeline.consumer_release(ab_consumer_state)
            ab_consumer_state.advance()
            # Peek (try_wait) AB buffer full for k_tile = k_tile + 1
            peek_ab_full_status = Boolean(True)
            if k_tile + 1 < k_tile_cnt and (is_leader_cta or need_nonleader_cta):
                peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)
        # Async arrive accumulator buffer full
        if is_leader_cta:
            acc_pipeline.producer_commit(acc_producer_state)
        acc_producer_state.advance()
        # If we don't return the tiled_mma, we get compiler error
        # "operand #0 does not dominate this use"
        return ab_consumer_state, acc_producer_state, tiled_mma

    @cute.jit
    def epi_load_acc_subtile(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tiled_copy_r2s: cute.TiledCopy,
        tTR_tAcc: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        tRS_rD: cute.Tensor,
        epi_coord: [int, int],
        acc_pipeline: pipeline.PipelineAsync,
        acc_consumer_state: pipeline.PipelineState,
        clear_acc: Boolean = False,
        no_release: cutlass.Constexpr[bool] = False,
    ):
        if not clear_acc:
            # Load accumulator from tensor memory buffer to register
            cute.copy(tiled_copy_t2r, tTR_tAcc[None, None, None, epi_coord], tTR_rAcc)
            tRS_rAcc = tiled_copy_r2s.retile(tTR_rAcc)
            tRS_rD.store(tRS_rAcc.load())
        else:
            tRS_rD.fill(0.0)
        assert epi_coord[0] == 0  # For Sm100, we assume epi_M = 1
        # no_release: the epilogue prepass (epi_needs_acc_prepass) re-reads the
        # accumulator in the store pass, so it must stay valid.
        if const_expr(not no_release):
            if epi_coord[1] == self.acc_release_epi_idx:
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)

    def epilog_tmem_copy_and_partition(
        self,
        tidx: Int32,
        tAcc: cute.Tensor,
        epi_tile: cute.Tile,
        use_2cta_instrs: Union[Boolean, bool],
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for tensor memory load, then use it to partition tensor memory (source) and register array (destination).

        :param tidx: The thread index in epilogue warp groups
        :type tidx: Int32
        :param tAcc: The accumulator tensor to be copied and partitioned
        :type tAcc: cute.Tensor
        :param epi_tile: The epilogue tiler
        :type epi_tile: cute.Tile
        :param use_2cta_instrs: Whether use_2cta_instrs is enabled
        :type use_2cta_instrs: bool

        :return: A tuple containing (tiled_copy_t2r, tTR_tAcc, tTR_rAcc) where:
            - tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
            - tTR_tAcc: The partitioned accumulator tensor
            - tTR_rAcc: The accumulated tensor in register used to hold t2r results
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        # Make tiledCopy for tensor memory load
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.epi_d_layout,
            self.d_stage_dtype if self.d_stage_dtype is not None else cutlass.BFloat16,
            self.acc_dtype,
            epi_tile,
            use_2cta_instrs,
        )
        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, STAGE)
        tAcc_epi = cute.flat_divide(tAcc[((None, None), 0, 0, None)], epi_tile)
        # (EPI_TILE_M, EPI_TILE_N)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])

        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_M, STAGE)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)

        cAcc = cute.make_identity_tensor((self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1]))
        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N)
        cAcc_epi = cute.flat_divide(cAcc, epi_tile)
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N)
        tTR_cAcc = thr_copy_t2r.partition_D(cAcc_epi)
        # (T2R, T2R_M, T2R_N)
        tTR_rAcc = cute.make_rmem_tensor(tTR_cAcc[None, None, None, 0, 0].shape, self.acc_dtype)
        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc

    def epilog_smem_store_and_partition(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        d_layout: Optional[LayoutEnum],
        dtype: Optional[Type[cutlass.Numeric]],
        tTR_rD: cute.Tensor,
        sD: cute.Tensor,
        tidx: Int32,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for shared memory store, then use it to partition register array (source) and shared memory (destination).

        :param tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
        :type tiled_copy_t2r: cute.TiledCopy
        :param tTR_rD: The partitioned accumulator tensor
        :type tTR_rD: cute.Tensor
        :param tidx: The thread index in epilogue warp groups
        :type tidx: Int32
        :param sD: The shared memory tensor to be copied and partitioned
        :type sD: cute.Tensor
        :type sepi: cute.Tensor

        :return: A tuple containing (tiled_copy_r2s, tRS_rD, tRS_sD) where:
            - tiled_copy_r2s: The tiled copy operation for register to smem copy(r2s)
            - tRS_rD: The partitioned tensor C (register source)
            - tRS_sD: The partitioned tensor C (smem destination)
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        copy_atom_r2s = sm100_utils.get_smem_store_op(
            d_layout if d_layout is not None else LayoutEnum.ROW_MAJOR,
            dtype if dtype is not None else cutlass.BFloat16,
            self.acc_dtype,
            tiled_copy_t2r,
        )
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        # (R2S, R2S_M, R2S_N, PIPE_D)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sD = thr_copy_r2s.partition_D(sD) if sD is not None else None
        # (R2S, R2S_M, R2S_N)
        tRS_rD = tiled_copy_r2s.retile(tTR_rD)
        return tiled_copy_r2s, tRS_rD, tRS_sD

    def epilog_smem_load_and_partition(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        c_layout: LayoutEnum,
        dtype: Type[cutlass.Numeric],
        # tTR_rC: cute.Tensor,
        sC: cute.Tensor,
        tRS_rD_layout: cutlass.Layout,
        tidx: Int32,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        copy_atom_r2s = sm100_utils.get_smem_store_op(
            c_layout, dtype, self.acc_dtype, tiled_copy_t2r
        )
        store_op = copy_atom_r2s.op
        # m8n8 16-bit path
        if isinstance(store_op, StMatrix8x8x16bOp):
            op = LdMatrix8x8x16bOp(num_matrices=store_op.num_matrices, transpose=store_op.transpose)
        # m16n8 8-bit store -> m16n16 8-bit load
        elif isinstance(store_op, StMatrix16x8x8bOp) and store_op.num_matrices in [2, 4]:
            # transpose=True is enforced by the class
            op = LdMatrix16x16x8bOp(num_matrices=store_op.num_matrices // 2)
        else:
            op = cute.nvgpu.CopyUniversalOp()
        copy_atom_s2r = cute.make_copy_atom(op, dtype)
        tiled_copy_s2r = cute.make_tiled_copy_D(copy_atom_s2r, tiled_copy_t2r)
        thr_copy_s2r = tiled_copy_s2r.get_slice(tidx)
        # (R2S, R2S_M, R2S_N, PIPE_D)
        tSR_sC = thr_copy_s2r.partition_S(sC)
        tRS_rC = cute.make_rmem_tensor(tRS_rD_layout, dtype)
        # (R2S, R2S_M, R2S_N)
        tSR_rC = tiled_copy_s2r.retile(tRS_rC)
        return tiled_copy_s2r, tRS_rC, tSR_rC, tSR_sC

    @cute.jit
    def make_ab_pipeline(
        self,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        *,
        fallback_cluster_layout_vmnk: Optional[cute.Layout] = None,
        is_pref: Optional[Boolean] = None,
        is_leader_cta: Boolean,
    ) -> pipeline.PipelineAsync:
        # If gather_A and use_2cta_instrs, the cp.async for the non-leader CTA will
        # arrive at an mbarrier on the non-leader CTA side, then the mma warp of the non-leader
        # CTA will wait for that then arrive at the mbarrier on the leader CTA.
        # The producer count for the leader CTA is 1 (TMA) + num_cpasync_threads
        # + 1 (from non-leader CTA).
        # The producer count for the non-leader CTA is num_cpasync_threads
        # (TMA doesn't arrive there).
        if const_expr(not self.gather_A or self.use_tma_gather):
            producer_cnt = 1
        else:
            producer_cnt = self.num_ab_load_warps * cute.arch.WARP_SIZE
            if const_expr(not self.use_2cta_instrs):
                producer_cnt += 1
            else:
                producer_cnt += Int32(2) if is_leader_cta else Int32(0)
        # gather_A + 2cta leaves producer_cnt leader-dependent (Int32) — check skips there.
        pipeline_checks.check_arrive_count(
            "sm100 ab_pipeline.producer",
            producer_cnt,
            pipeline_checks.tma_producer_arrives(
                num_tma_warps=1,
                cpasync_warps=0
                if const_expr(not self.gather_A or self.use_tma_gather)
                else self.num_ab_load_warps,
            ),
            gather_A=self.gather_A,
            num_ab_load_warps=self.num_ab_load_warps,
        )
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, producer_cnt)
        # Each warp will contribute to the arrive count with the number of mcast size:
        # the CTAs whose tcgen05.commit lands on this CTA's empty barrier. Static for
        # the preferred shape; under a mixed launch the fallback shape's (smaller)
        # multicast group is selected at runtime.
        consumer_arrive_cnt = self._ab_consumer_arrive_cnt(cluster_layout_vmnk)
        if const_expr(fallback_cluster_layout_vmnk is not None):
            fb_consumer_arrive_cnt = self._ab_consumer_arrive_cnt(fallback_cluster_layout_vmnk)
            if const_expr(fb_consumer_arrive_cnt != consumer_arrive_cnt):
                consumer_arrive_cnt = _select_i32(
                    is_pref, consumer_arrive_cnt, fb_consumer_arrive_cnt
                )
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, consumer_arrive_cnt
        )
        if const_expr(not self.gather_A or self.use_tma_gather):
            pipeline_ab = PipelineTmaUmma.create(
                num_stages=self.ab_stage,
                producer_group=ab_pipeline_producer_group,
                consumer_group=ab_pipeline_consumer_group,
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
        else:
            pipeline_ab = PipelineTmaCpAsyncUmma.create(
                num_stages=self.ab_stage,
                producer_group=ab_pipeline_producer_group,
                consumer_group=ab_pipeline_consumer_group,
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
        if const_expr(fallback_cluster_layout_vmnk is not None):
            # The consumer's tcgen05.commit multicasts to the CTAs of its A/B
            # multicast groups (+ the 2-CTA peer); create() derived that mask from
            # the preferred layout. A fallback-shaped cluster needs the mask of ITS
            # layout: self only (bit 0) for a 1-CTA fallback, else its own groups.
            assert pipeline_ab.consumer_mask is not None, (
                "mixed launch implies a multi-CTA preferred"
            )
            if const_expr(cute.size(fallback_cluster_layout_vmnk) == 1):
                fb_mask = cutlass.Int16(1)
            else:
                fb_mask = pipeline.PipelineTmaUmma._compute_mcast_arrival_mask(
                    fallback_cluster_layout_vmnk, (1, 1)
                )
            # Both are Int16 (create_tma_multicast_mask); tcgen05.commit takes the mask
            # as-is. Only the consumer side is shape-dependent: the TMA producer's
            # full-barrier arrive is always local (expect_tx on its own barrier).
            mask = cutlass.Int16(
                select_(is_pref, cutlass.Int16(pipeline_ab.consumer_mask), cutlass.Int16(fb_mask))
            )
            object.__setattr__(pipeline_ab, "consumer_mask", mask)
        return pipeline_ab

    def _ab_consumer_arrive_cnt(self, cluster_layout_vmnk: cute.Layout) -> int:
        """Empty-barrier arrive count for one cluster shape: the CTAs in this CTA's
        A and B multicast groups (self counted once), one tcgen05.commit each."""
        num_mcast_ctas_a = cute.size(cluster_layout_vmnk.shape[2])
        num_mcast_ctas_b = cute.size(cluster_layout_vmnk.shape[1])
        consumer_arrive_cnt = num_mcast_ctas_a + num_mcast_ctas_b - 1
        pipeline_checks.check_arrive_count(
            "sm100 ab_pipeline.consumer",
            consumer_arrive_cnt,
            pipeline_checks.mcast_peer_ctas(
                num_mcast_ctas_a=num_mcast_ctas_a,
                num_mcast_ctas_b=num_mcast_ctas_b,
            ),
            num_mcast_ctas_a=num_mcast_ctas_a,
            num_mcast_ctas_b=num_mcast_ctas_b,
        )
        return consumer_arrive_cnt

    def make_acc_pipeline(self, cluster_layout_vmnk: cute.Layout) -> pipeline.PipelineAsync:
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = self.num_epi_warps * (2 if self.use_2cta_instrs else 1)
        # One arrive per epi warp (elected lane); with 2-CTA MMA both CTAs' epi warps
        # route their arrives to the leader CTA's barrier. per_warp is bound to the
        # elect_one_release flag passed to create below so flipping one trips the check.
        elect_one_release = True
        pipeline_checks.check_arrive_count(
            "sm100 acc_pipeline.consumer",
            num_acc_consumer_threads,
            pipeline_checks.async_thread_arrives(
                self.num_epi_warps,
                per_warp=elect_one_release,
                ctas_routed=2 if self.use_2cta_instrs else 1,
            ),
            num_epi_warps=self.num_epi_warps,
            use_2cta_instrs=self.use_2cta_instrs,
        )
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        return PipelineUmmaAsync.create(
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
            elect_one_release=elect_one_release,
            # TMEM load consumers are already ordered by fence_view_async_tmem_load()
            syncwarp_before_release=False,
        )

    def make_sched_pipeline(
        self,
        cluster_layout_vmnk: cute.Layout,
        has_C: bool = False,
        *,
        fallback_cluster_layout_vmnk: Optional[cute.Layout] = None,
        is_pref: Optional[Boolean] = None,
    ) -> pipeline.PipelineAsync:
        # Threads/warps participating in this pipeline
        sched_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        cluster_size = cute.size(cluster_layout_vmnk)
        # Each warp will contribute 1 to the arrive count
        extra_warp_ids = (self.a_prefetch_warp_id,) if self.gather_A else ()
        warps_per_cta = self.num_ab_load_warps + len(
            (self.mma_warp_id, *self.epilog_warp_id, self.scheduler_warp_id, *extra_warp_ids)
        )
        if has_C:
            warps_per_cta += 1
        # One arrive per consumer warp (elected lane) from every CTA of the cluster;
        # consumer_mask=0 routes every CTA to CTA 0's barrier. Under a mixed launch a
        # fallback-shaped cluster has fewer CTAs: select its count at runtime (mask 0
        # stays right — a 1-CTA cluster's rank 0 is itself). per_warp is bound to
        # elect_one_release below.
        elect_one_release = True
        consumer_arrive_cnt = self._sched_consumer_arrive_cnt(
            warps_per_cta, cluster_size, elect_one_release
        )
        if const_expr(fallback_cluster_layout_vmnk is not None):
            fb_consumer_arrive_cnt = self._sched_consumer_arrive_cnt(
                warps_per_cta, cute.size(fallback_cluster_layout_vmnk), elect_one_release
            )
            consumer_arrive_cnt = _select_i32(is_pref, consumer_arrive_cnt, fb_consumer_arrive_cnt)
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
            return QuackPipelineAsync.create(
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

    def _sched_consumer_arrive_cnt(
        self, warps_per_cta: int, cluster_size: int, per_warp: bool
    ) -> int:
        consumer_arrive_cnt = warps_per_cta * cluster_size
        pipeline_checks.check_arrive_count(
            "sm100 sched_pipeline.consumer",
            consumer_arrive_cnt,
            pipeline_checks.async_thread_arrives(
                warps_per_cta, per_warp=per_warp, ctas_routed=cluster_size
            ),
            warps_per_cta=warps_per_cta,
            cluster_size=cluster_size,
        )
        return consumer_arrive_cnt

    @cute.jit
    def make_a_prefetch_pipeline(self, varlen_m: bool) -> pipeline.PipelineAsync:
        prefetch_neg1 = const_expr(varlen_m and self.use_tma_gather)
        producer_cnt = 1 if const_expr(prefetch_neg1) else 32
        pipeline_checks.check_arrive_count(
            "sm100 a_prefetch_pipeline.producer",
            producer_cnt,
            pipeline_checks.async_thread_arrives(1, per_warp=prefetch_neg1),
            num_prefetch_warps=1,
        )
        a_prefetch_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, producer_cnt)
        consumer_arrive_cnt = self.num_ab_load_warps
        # One arrive per AB-load consumer warp; per_warp bound to elect_one_release below.
        elect_one_release = True
        pipeline_checks.check_arrive_count(
            "sm100 a_prefetch_pipeline.consumer",
            consumer_arrive_cnt,
            pipeline_checks.async_thread_arrives(
                self.num_ab_load_warps, per_warp=elect_one_release
            ),
            num_ab_load_warps=self.num_ab_load_warps,
        )
        a_prefetch_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, consumer_arrive_cnt
        )
        if const_expr(prefetch_neg1):
            # One prefetch warp writing sAIdx via generic STS; elect_one_commit issues
            # sync_warp + single mbarrier.arrive.release.cta after all 32 lanes store.
            return QuackPipelineAsync.create(
                num_stages=self.a_prefetch_stage,
                producer_group=a_prefetch_producer_group,
                consumer_group=a_prefetch_consumer_group,
                defer_sync=True,
                elect_one_commit=True,
                syncwarp_before_commit=True,
                elect_one_release=elect_one_release,
                syncwarp_before_release=True,
            )
        return PipelineCpAsync.create(
            num_stages=self.a_prefetch_stage,
            producer_group=a_prefetch_producer_group,
            consumer_group=a_prefetch_consumer_group,
            defer_sync=True,
            elect_one_release=elect_one_release,
            syncwarp_before_release=True,
        )

    @classmethod
    def _compute_stages(
        cls,
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: Tuple[int, int, int],
        cta_tile_shape_mnk: Tuple[int, int, int],
        epi_tile: cute.Tile,
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        sf_dtype: Optional[Type[cutlass.Numeric]],
        sf_vec_size: Optional[int],
        d_dtype: Optional[Type[cutlass.Numeric]],
        c_dtype: Optional[Type[cutlass.Numeric]],
        d_layout: Optional[LayoutEnum],
        c_layout: Optional[LayoutEnum],
        epilogue_args: EpilogueArguments,
        prefetch_A_idx: Literal[None, "varlen_m", "varlen_k"],
        smem_capacity: int,
        occupancy: int,
        warp_shape_mnk: Tuple[int, int, int] | None = None,
        epi_smem_tile=None,  # the aux outputs' subtile when not epi_tile (an operator's comm warps)
    ) -> Tuple[int, int, int]:
        """Computes the number of stages for A/B/C operands based on heuristics.

        :param tiled_mma: The tiled MMA object defining the core computation.
        :type tiled_mma: cute.TiledMma
        :param mma_tiler_mnk: The shape (M, N, K) of the MMA tiler.
        :type mma_tiler_mnk: tuple[int, int, int]
        :param a_dtype: Data type of operand A.
        :type a_dtype: type[cutlass.Numeric]
        :param b_dtype: Data type of operand B.
        :type b_dtype: type[cutlass.Numeric]
        :param epi_tile: The epilogue tile shape.
        :type epi_tile: cute.Tile
        :param d_dtype: Data type of operand C (output).
        :type d_dtype: type[cutlass.Numeric]
        :param d_layout: Layout enum of operand D.
        :type d_layout: LayoutEnum
        :param smem_capacity: Total available shared memory capacity in bytes.
        :type smem_capacity: int
        :param occupancy: Target number of CTAs per SM (occupancy).
        :type occupancy: int

        :return: A tuple containing the computed number of stages for:
                 (ACC stages, A/B operand stages, C stages)
        :rtype: tuple[int, int, int]
        """
        blockscaled = sf_dtype is not None
        # Default ACC stages
        if const_expr(not blockscaled):
            num_acc_stage = 1 if mma_tiler_mnk[1] > 256 else 2
        else:
            num_acc_stage = 1 if mma_tiler_mnk[1] >= 256 else 2

        # Default D stages
        epi_stage = 4 if cute.size(epi_tile[1]) <= 16 else 2
        epi_smem_bytes = cls.epi_smem_bytes(
            epilogue_args,
            cta_tile_shape_mnk,
            epi_smem_tile if epi_smem_tile is not None else epi_tile,
            warp_shape_mnk,
        )
        has_tile_load = epi_smem_bytes.c_stage > 0
        epi_c_stage = (
            0
            if c_dtype is None and not has_tile_load
            else (4 if cute.size(epi_tile[1]) <= 16 else 2)
        )

        # Calculate smem layout and size for one stage of A, B, and C
        a_smem_layout_staged_one = sm100_utils.make_smem_layout_a(
            tiled_mma,
            mma_tiler_mnk,
            a_dtype,
            1,  # a tmp 1 stage is provided
        )
        b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(
            tiled_mma,
            mma_tiler_mnk,
            b_dtype,
            1,  # a tmp 1 stage is provided
        )
        d_smem_layout_staged_one = (
            sm100_utils.make_smem_layout_epi(d_dtype, d_layout, epi_tile, 1)
            if d_dtype is not None
            else None
        )
        c_smem_layout_staged_one = (
            sm100_utils.make_smem_layout_epi(c_dtype, c_layout, epi_tile, 1)
            if c_dtype is not None
            else None
        )
        if const_expr(blockscaled):
            sfa_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma,
                mma_tiler_mnk,
                sf_vec_size,
                1,  # a tmp 1 stage is provided
            )
            sfb_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma,
                mma_tiler_mnk,
                sf_vec_size,
                1,  # a tmp 1 stage is provided
            )

        ab_bytes_per_stage = cute.size_in_bytes(
            a_dtype, a_smem_layout_staged_one
        ) + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
        if const_expr(prefetch_A_idx == "varlen_k"):  # Need smem to prefetch A indices
            ab_bytes_per_stage += Int32.width // 8 * cta_tile_shape_mnk[2]
        if const_expr(blockscaled):
            ab_bytes_per_stage += cute.size_in_bytes(
                sf_dtype, sfa_smem_layout_staged_one
            ) + cute.size_in_bytes(sf_dtype, sfb_smem_layout_staged_one)
        mbar_helpers_bytes = 1024
        if const_expr(prefetch_A_idx == "varlen_m"):
            mbar_helpers_bytes += Int32.width // 8 * cta_tile_shape_mnk[0] * 2
        d_bytes_per_stage = (
            cute.size_in_bytes(d_dtype, d_smem_layout_staged_one) if d_dtype is not None else 0
        )
        epi_bytes_per_stage = d_bytes_per_stage + epi_smem_bytes.d_stage
        epi_bytes = epi_smem_bytes.unstaged + epi_bytes_per_stage * epi_stage
        if const_expr(c_dtype is not None):
            c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout_staged_one)
            epi_bytes += c_bytes_per_stage * epi_c_stage
        if const_expr(has_tile_load):
            epi_bytes += epi_smem_bytes.c_stage * epi_c_stage

        # SharedStorage aligns sD/sC/epi/sA/sB to 1024 B. Two 16B-aligned members can
        # introduce up to 1024 B of alignment padding each: sAIdx (for gather_A) before
        # sD, and unstaged epi op smem (e.g. RowVecLoad) inside epi before TileStore/sA.
        # Reserve one quantum for each when it can be non-1024-aligned (matching
        # GemmSm90._compute_stages; zero for plain kernels so their stage picks stay identical).
        align_pad_bytes = (1024 if epi_smem_bytes.unstaged % 1024 else 0) + (
            1024
            if (
                (prefetch_A_idx == "varlen_k" and (Int32.width // 8 * cta_tile_shape_mnk[2]) % 1024)
                or (
                    prefetch_A_idx == "varlen_m"
                    and (Int32.width // 8 * cta_tile_shape_mnk[0] * 2) % 1024
                )
            )
            else 0
        )

        # Calculate A/B/SFA/SFB stages:
        # Start with usable per-CTA smem ((physical // occupancy) - 1 KB)
        # Subtract reserved bytes, alignment pads, and initial C stages bytes
        # Divide remaining by bytes needed per A/B/SFA/SFB stage
        per_cta_smem = per_cta_smem_capacity(smem_capacity, occupancy)
        remaining_bytes = per_cta_smem - mbar_helpers_bytes - align_pad_bytes - epi_bytes
        ab_stage = remaining_bytes // ab_bytes_per_stage
        while ab_stage < 1 and epi_stage > 1 and epi_bytes_per_stage > 0:
            epi_stage -= 1
            remaining_bytes += epi_bytes_per_stage
            ab_stage = remaining_bytes // ab_bytes_per_stage
        if ab_stage < 1:
            raise ValueError(
                f"SMEM budget ({per_cta_smem} B at occupancy={occupancy}) cannot fit 1 AB stage "
                f"({ab_bytes_per_stage} B) + epilogue/helpers"
            )

        # Refine epilogue stages:
        # Calculate remaining smem after allocating for A/B stages and reserved bytes
        # Add remaining unused smem to epilogue
        if epi_bytes_per_stage > 0:
            epi_stage += (remaining_bytes - ab_bytes_per_stage * ab_stage) // epi_bytes_per_stage
        return num_acc_stage, ab_stage, epi_stage, epi_c_stage

    @staticmethod
    def _compute_num_tmem_alloc_cols(
        tiled_mma: cute.TiledMma,
        mma_tiler: Tuple[int, int, int],
        num_acc_stage: int,
    ) -> int:
        """
        Compute the number of tensor memory allocation columns.

        :param tiled_mma: The tiled MMA object defining the core computation.
        :type tiled_mma: cute.TiledMma
        :param mma_tiler: The shape (M, N, K) of the MMA tile.
        :type mma_tiler: tuple[int, int, int]
        :param num_acc_stage: The stage of the accumulator tensor.
        :type num_acc_stage: int

        :return: The number of tensor memory allocation columns.
        :rtype: int
        """
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, num_acc_stage))
        num_tmem_alloc_cols = cutlass.memory.get_num_tmem_alloc_cols(tCtAcc_fake)
        return num_tmem_alloc_cols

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

        :param ab_dtype: The data type of the A and B operands
        :type ab_dtype: Type[cutlass.Numeric]
        :param acc_dtype: The data type of the accumulator
        :type acc_dtype: Type[cutlass.Numeric]
        :param d_dtype: The data type of the output tensor
        :type d_dtype: Type[cutlass.Numeric]

        :return: True if the dtypes are valid, False otherwise
        :rtype: bool
        """
        is_valid = True
        if b_dtype != a_dtype:
            is_valid = False
        ab_dtype = a_dtype
        if ab_dtype not in {
            cutlass.Float16,
            cutlass.BFloat16,
            cutlass.TFloat32,
            cutlass.Uint8,
            cutlass.Int8,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
        }:
            is_valid = False
        if (
            acc_dtype not in {Float32, cutlass.Float16, Int32}
            or acc_dtype == cutlass.Float16
            and ab_dtype not in {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2}
            or acc_dtype == Int32
            and ab_dtype not in {cutlass.Uint8, cutlass.Int8}
        ):
            is_valid = False
        if d_dtype is not None and (
            acc_dtype == Float32
            and d_dtype
            not in {
                Float32,
                cutlass.Float16,
                cutlass.BFloat16,
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
                cutlass.Float4E2M1FN,
                Int32,
                cutlass.Int8,
                cutlass.Uint8,
            }
            or acc_dtype == cutlass.Float16
            and d_dtype
            not in {
                cutlass.BFloat16,
                cutlass.Float16,
            }
            or acc_dtype == Int32
            and d_dtype
            not in {
                cutlass.BFloat16,
                cutlass.Float16,
                Float32,
                Int32,
                cutlass.Int8,
                cutlass.Uint8,
            }
        ):
            is_valid = False
        if ab_dtype is cutlass.Float4E2M1FN and not (a_major == "k" and b_major == "k"):
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_dtypes_and_scale_factor_vec_size(
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        d_dtype: Optional[Type[cutlass.Numeric]],
        a_copy_dtype: Optional[Type[cutlass.Numeric]] = None,
        b_copy_dtype: Optional[Type[cutlass.Numeric]] = None,
    ) -> bool:
        """
        The per-architecture support gate: which (A, B, SF, D) dtype combinations
        THIS kernel implements. ``a_dtype``/``b_dtype`` are the MMA element types;
        ``a/b_copy_dtype`` the storage dtypes as seen at the FFI boundary (None:
        same; packed fp6 arrives as raw Uint8 bytes). (Hardware pair legality is
        a separate, wider set - see quack.blockscaled.operand.mma_kind_for_pair;
        this kernel's subset must stay consistent with those kind rules.)

        :param a_dtype: The data type of the A operand
        :type a_dtype: Type[cutlass.Numeric]
        :param b_dtype: The data type of the B operand
        :type b_dtype: Type[cutlass.Numeric]
        :param sf_dtype: The data type of the scale factors
        :type sf_dtype: Type[cutlass.Numeric]
        :param sf_vec_size: The vector size of the scale factor
        :type sf_vec_size: int
        :param d_dtype: The data type of the output tensor (None: no D store)
        :type d_dtype: Optional[Type[cutlass.Numeric]]

        :return: True if the dtypes and sf_vec_size are valid, False otherwise
        :rtype: bool
        """
        is_valid = True
        a_copy_dtype = a_dtype if a_copy_dtype is None else a_copy_dtype
        b_copy_dtype = b_dtype if b_copy_dtype is None else b_copy_dtype

        # Per-operand MMA element types this kernel implements. Mixed A/B pairs
        # (and any sub-byte operand outside both-packed-fp4) run tcgen05
        # kind::mxf8f6f4: the packed sub-byte gmem operand is expanded by TMA
        # into 8-bit smem containers (CU_TENSOR_MAP_DATA_TYPE_16U4/16U6_ALIGN16B,
        # selected via internal_type=Uint8). Both-packed-fp4 runs the denser
        # kind::mxf4nvf4 (one atom, scale config from the format). Storage must
        # be the packed sub-byte dtype itself;
        # byte-container (Uint8-per-element) storage has no kernel path.
        fp8 = {cutlass.Float8E5M2, cutlass.Float8E4M3FN}
        sub_byte = {cutlass.Float4E2M1FN, cutlass.Float6E2M3FN, cutlass.Float6E3M2FN}
        supported = fp8 | sub_byte
        if a_dtype not in supported or b_dtype not in supported:
            is_valid = False
        # Copy dtype: the packed sub-byte dtype itself, except packed fp6 which
        # crosses the FFI boundary as raw bytes and is reinterpreted in-kernel.
        for mma_dt, copy_dt in ((a_dtype, a_copy_dtype), (b_dtype, b_copy_dtype)):
            if copy_dt is not mma_dt and not (mma_dt.width == 6 and copy_dt is cutlass.Uint8):
                is_valid = False

        # Check valid sf_vec_size
        if sf_vec_size not in {16, 32}:
            is_valid = False

        # Check valid sf_dtype
        if sf_dtype not in {cutlass.Float8E8M0FNU, cutlass.Float8E4M3FN}:
            is_valid = False

        # Check valid sf_dtype and sf_vec_size combinations
        if sf_dtype == cutlass.Float8E4M3FN and sf_vec_size == 32:
            is_valid = False
        # vec 16 (nvfp4) requires fp4 on BOTH operands (kind::mxf4nvf4)
        if sf_vec_size == 16 and (
            a_dtype is not cutlass.Float4E2M1FN or b_dtype is not cutlass.Float4E2M1FN
        ):
            is_valid = False

        # Check valid d_dtype (None: gemm_act with no preact store)
        if d_dtype is not None and d_dtype not in {
            Float32,
            cutlass.Float16,
            cutlass.BFloat16,
            cutlass.Float8E5M2,
            cutlass.Float8E4M3FN,
            cutlass.Float4E2M1FN,
        }:
            is_valid = False

        return is_valid

    @staticmethod
    def is_valid_mma_tiler_and_cluster_shape(
        mma_tiler_mnk: Union[Tuple[int, int], Tuple[int, int, int]],
        cluster_shape_mn: Tuple[int, int],
        blockscaled: bool,
    ) -> bool:
        """
        Check if the mma tiler and cluster shape are valid

        :param mma_tiler_mnk: The (M, N) or (M, N, K) shape of the MMA instruction tiler
        :type mma_tiler_mnk: Union[Tuple[int, int], Tuple[int, int, int]]
        :param cluster_shape_mn: The (ClusterM, ClusterN) shape of the CTA cluster
        :type cluster_shape_mn: Tuple[int, int]

        :return: True if the mma tiler and cluster shape are valid, False otherwise
        :rtype: bool
        """
        is_valid = True
        # Skip invalid mma tile shape
        if not blockscaled:
            if mma_tiler_mnk[0] not in [64, 128, 256]:
                is_valid = False
        else:
            if mma_tiler_mnk[0] not in [128, 256]:
                is_valid = False
        mma_inst_n = mma_tiler_mnk[1] if mma_tiler_mnk[1] <= 256 else mma_tiler_mnk[1] // 2
        use_2cta = is_2cta_sm100(mma_tiler_mnk[0], cluster_shape_mn[0], blockscaled)
        if not blockscaled:
            # 2-CTA with tile_m=128 splits per-CTA M to 64 (2x2 epi warps), requiring
            # tile_n >= 32 for N-major 8-bit outputs; restrict tile_n=16 to 1-CTA.
            if mma_inst_n == 16:
                if use_2cta:
                    is_valid = False
            elif mma_inst_n not in range(32, 257, 32):
                is_valid = False
        else:
            # Blockscaled supports tile_n multiples of 64: the SF tmem datapath
            # (tcgen05.cp write and MMA read) is 64-N granular, so odd
            # multiples of 32 (96, 160, 224) are unreachable.
            if mma_tiler_mnk[1] % 64 != 0 or not (64 <= mma_tiler_mnk[1] <= 256):
                is_valid = False
        if cluster_shape_mn[0] % (2 if mma_tiler_mnk[0] == 256 else 1) != 0:
            is_valid = False
        # Skip invalid cluster shape
        is_power_of_2 = lambda x: x > 0 and (x & (x - 1)) == 0
        if (
            cluster_shape_mn[0] * cluster_shape_mn[1] > 16
            or cluster_shape_mn[0] <= 0
            or cluster_shape_mn[1] <= 0
            or not is_power_of_2(cluster_shape_mn[0])
            or not is_power_of_2(cluster_shape_mn[1])
        ):
            is_valid = False
        if blockscaled:
            # Special cluster shape check for scale factor multicasts.
            # Due to limited size of scale factors, we can't multicast among more than 4 CTAs.
            if cluster_shape_mn[0] > 4 or cluster_shape_mn[1] > 4:
                is_valid = False
        return is_valid

    @staticmethod
    def is_valid_tensor_alignment(
        m: int,
        n: int,
        k: int,
        l: int,
        ab_dtype: Type[cutlass.Numeric],
        d_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        d_major: str,
        b_dtype: Optional[Type[cutlass.Numeric]] = None,  # defaults to ab_dtype (equal A/B)
    ) -> bool:
        """
        Check if the tensor alignment is valid

        :param m: The number of rows in the A tensor
        :type m: int
        :param n: The number of columns in the B tensor
        :type n: int
        :param k: The number of columns in the A tensor
        :type k: int
        :param l: The number of columns in the C tensor
        :type l: int
        :param ab_dtype: The data type of the A and B operands
        :type ab_dtype: Type[cutlass.Numeric]
        :param d_dtype: The data type of the output tensor
        :type d_dtype: Type[cutlass.Numeric]
        :param a_major: The major axis of the A tensor
        :type a_major: str
        :param b_major: The major axis of the B tensor
        :type b_major: str
        :param d_major: The major axis of the C tensor
        :type d_major: str

        :return: True if the problem shape is valid, False otherwise
        :rtype: bool
        """
        is_valid = True

        def check_contigous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            # fp6 has no 16-byte packing quantum (16 * 8 / 6 is fractional); its
            # ALIGN16B unpack tensormap instead requires 128-element granularity.
            num_contiguous_elements = 128 if dtype.width == 6 else 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0

        b_dtype = ab_dtype if b_dtype is None else b_dtype
        if (
            not check_contigous_16B_alignment(ab_dtype, a_major == "m", (m, k, l))
            or not check_contigous_16B_alignment(b_dtype, b_major == "n", (n, k, l))
            or not check_contigous_16B_alignment(d_dtype, d_major == "m", (m, n, l))
        ):
            is_valid = False
        return is_valid

    @staticmethod
    def can_implement(
        a_dtype,
        b_dtype,
        acc_dtype: Type[cutlass.Numeric],
        d_dtype: Type[cutlass.Numeric],
        mma_tiler_mnk: Union[Tuple[int, int], Tuple[int, int, int]],
        cluster_shape_mn: Tuple[int, int],
        m: int,
        n: int,
        k: int,
        l: int,
        a_major: str,
        b_major: str,
        d_major: str,
    ) -> bool:
        """
        Check if the gemm can be implemented

        Polymorphic over the operand kind: ``a_dtype`` / ``b_dtype`` are either
        both plain cutlass dtypes, selecting the dense kernel checks, or both
        :class:`quack.blockscaled.operand.BlockScaledFormat` descriptors,
        selecting the blockscaled checks with all format properties (scale
        config, storage dtype, packing) read from the descriptors. One of each
        is rejected.

        :param a_dtype: The data type of the A operand, or its blockscaled format
        :type a_dtype: Union[Type[cutlass.Numeric], BlockScaledFormat]
        :param b_dtype: The data type of the B operand, or its blockscaled format
        :type b_dtype: Union[Type[cutlass.Numeric], BlockScaledFormat]
        :param acc_dtype: The data type of the accumulator
        :type acc_dtype: Type[cutlass.Numeric]
        :param d_dtype: The data type of the output tensor
        :type d_dtype: Type[cutlass.Numeric]
        :param mma_tiler_mnk: The (M, N) or (M, N, K) shape of the MMA instruction tiler
        :type mma_tiler_mnk: Union[Tuple[int, int], Tuple[int, int, int]]
        :param cluster_shape_mn: The (ClusterM, ClusterN) shape of the CTA cluster
        :type cluster_shape_mn: Tuple[int, int]
        :param m: The number of rows in the A tensor
        :type m: int
        :param n: The number of columns in the B tensor
        :type n: int
        :param k: The number of columns in the A tensor
        :type k: int
        :param l: The number of columns in the C tensor
        :type l: int
        :param a_major: The major axis of the A tensor
        :type a_major: str
        :param b_major: The major axis of the B tensor
        :type b_major: str
        :param d_major: The major axis of the C tensor
        :type d_major: str

        :return: True if the gemm can be implemented, False otherwise
        :rtype: bool
        """
        # Lazy import: blockscaled/__init__ pulls blockscaled/utils, which
        # imports the kernel layer - a top-level import here would be circular.
        from quack.blockscaled.operand import BlockScaledFormat
        from quack.cute_dsl_utils import torch2cute_dtype_map

        a_is_blockscaled = isinstance(a_dtype, BlockScaledFormat)
        b_is_blockscaled = isinstance(b_dtype, BlockScaledFormat)
        if a_is_blockscaled != b_is_blockscaled:
            return False
        if not a_is_blockscaled:
            # Dense kernel: A and B must share one dtype.
            if a_dtype is not b_dtype:
                return False
            ab_dtype = a_dtype
            can_implement = True
            # Skip unsupported types
            if not GemmSm100.is_valid_dtypes(
                ab_dtype, ab_dtype, acc_dtype, d_dtype, a_major, b_major
            ):
                can_implement = False
            # Skip invalid mma tile shape and cluster shape
            if not GemmSm100.is_valid_mma_tiler_and_cluster_shape(
                mma_tiler_mnk, cluster_shape_mn, blockscaled=False
            ):
                can_implement = False
            # Skip illegal problem shape for load/store alignment
            if not GemmSm100.is_valid_tensor_alignment(
                m, n, k, l, ab_dtype, d_dtype, a_major, b_major, d_major
            ):
                can_implement = False
            return can_implement
        # Blockscaled: everything derives from the format descriptors.
        fmt_a, fmt_b = a_dtype, b_dtype
        # Deprecated byte-container sub-byte formats are host-side migration
        # inputs only; actual dispatch rejects them before kernel selection.
        if fmt_a.is_byte_container or fmt_b.is_byte_container:
            return False
        # tcgen05 blockscaled MMA accumulates in f32 only.
        if acc_dtype is not Float32:
            return False
        # The scale config is instruction-wide: both operands must share the
        # scale dtype and vec size (this also rejects nvfp4 mixed with anything
        # else).
        if fmt_a.scale_dtype != fmt_b.scale_dtype or fmt_a.sf_vec_size != fmt_b.sf_vec_size:
            return False
        a_mma_dtype = fmt_a.to_cutlass_dtype()
        b_mma_dtype = fmt_b.to_cutlass_dtype()
        a_copy_dtype = torch2cute_dtype_map[fmt_a.qdata_dtype]
        b_copy_dtype = torch2cute_dtype_map[fmt_b.qdata_dtype]
        sf_dtype = torch2cute_dtype_map[fmt_a.scale_dtype]
        sf_vec_size = fmt_a.sf_vec_size
        can_implement = True
        if (
            len(mma_tiler_mnk) == 3
            and mma_tiler_mnk[2] > 0
            and mma_tiler_mnk[2] % (sf_vec_size * 4) != 0
        ):
            can_implement = False
        if not GemmSm100.is_valid_dtypes_and_scale_factor_vec_size(
            a_mma_dtype,
            b_mma_dtype,
            sf_dtype,
            sf_vec_size,
            d_dtype,
            a_copy_dtype=a_copy_dtype,
            b_copy_dtype=b_copy_dtype,
        ):
            can_implement = False
        sub_byte = {cutlass.Float4E2M1FN, cutlass.Float6E2M3FN, cutlass.Float6E3M2FN}
        if (a_mma_dtype in sub_byte and a_major != "k") or (
            b_mma_dtype in sub_byte and b_major != "k"
        ):
            can_implement = False
        # TMA-unpack operands (sub-byte under kind::mxf8f6f4, i.e. any pair other
        # than both-packed-fp4) use the ALIGN16B tensormap formats, which require
        # the contiguous gmem extent to be a multiple of 128 elements.
        both_fp4 = a_mma_dtype is cutlass.Float4E2M1FN and b_mma_dtype is cutlass.Float4E2M1FN
        if (a_mma_dtype in sub_byte or b_mma_dtype in sub_byte) and not both_fp4 and k % 128 != 0:
            can_implement = False
        if not GemmSm100.is_valid_mma_tiler_and_cluster_shape(
            mma_tiler_mnk, cluster_shape_mn, blockscaled=True
        ):
            can_implement = False
        if not GemmSm100.is_valid_tensor_alignment(
            m,
            n,
            k,
            l,
            a_copy_dtype,
            d_dtype,
            a_major,
            b_major,
            d_major,
            b_dtype=b_copy_dtype,
        ):
            can_implement = False
        return can_implement
