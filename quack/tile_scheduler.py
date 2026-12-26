# Copyright (c) 2025, Tri Dao.

import math
from contextlib import nullcontext
from typing import NamedTuple, Tuple, Optional
from dataclasses import dataclass, replace
from enum import IntEnum

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Int128, Uint32, Uint64, Boolean, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.experimental import iket
from cutlass.experimental import primitives as prims

import quack.utils as utils
from quack.fast_math import FastDivmod
from quack.cute_dsl_utils import mlir_namedtuple
from quack.sync import mbarrier_arrive_and_expect_tx_cluster


class RasterOrderOption(IntEnum):
    AlongM = 0
    AlongN = 1
    Heuristic = 2  # Pick AlongM if tiles_n > tiles_m, else AlongN


class RasterOrder(IntEnum):
    AlongM = 0
    AlongN = 1


@dsl_user_op
def _load_clc_response_i128(result_addr: cute.Pointer, *, loc=None, ip=None) -> Int128:
    with ip if ip is not None else nullcontext():
        clc_ptr_i128 = cute.recast_ptr(result_addr, dtype=Int128, loc=loc)
        clc_tensor = cute.make_tensor(clc_ptr_i128, cute.make_layout(1, loc=loc), loc=loc)
        return clc_tensor[0]


@dsl_user_op
def _clc_is_canceled(result_addr: cute.Pointer, *, loc=None, ip=None) -> Boolean:
    """Query only clusterlaunchcontrol.query_cancel.is_canceled (no get_first_ctaid)."""
    with ip if ip is not None else nullcontext():
        resp = _load_clc_response_i128(result_addr, loc=loc)
        return prims.clusterlaunchcontrol_query_cancel(
            prims.ClusterLaunchControlQueryType.IS_CANCELED, resp, loc=loc
        )


@dsl_user_op
def _clc_response(
    result_addr: cute.Pointer, *, loc=None, ip=None
) -> Tuple[Int32, Int32, Int32, Int32]:
    """Decode a 16-byte CLC response with predicated get_first_ctaid (PTX §9.7.15.19).

    PTX §9.7.15.19 marks clusterlaunchcontrol.query_cancel.get_first_ctaid undefined
    when is_canceled is false. Stock cute.arch.clc_response executes it unconditionally,
    and LLVM speculates separate nvvm.clusterlaunchcontrol.query_cancel intrinsics out
    of an scf.if guard; predicating inside one inline PTX block keeps get_first_ctaid
    strictly behind @p while emitting a single .v4 query. The coordinates are garbage
    when the returned flag is 0; callers may compute on them but must not use the result.
    """
    with ip if ip is not None else nullcontext():
        clc_ptr_i64 = cute.recast_ptr(result_addr, dtype=Int64, loc=loc)
        clc_vec = cute.make_tensor(clc_ptr_i64, cute.make_layout(2, loc=loc), loc=loc).load(loc=loc)
        lo = Int64(clc_vec[0]).ir_value(loc=loc)
        hi = Int64(clc_vec[1]).ir_value(loc=loc)
        struct_ty = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
        res = llvm.inline_asm(
            struct_ty,
            [lo, hi],
            "{\n\t"
            ".reg .pred p;\n\t"
            ".reg .b128 handle;\n\t"
            ".reg .b32 unused;\n\t"
            "mov.b128 handle, {$4, $5};\n\t"
            "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, handle;\n\t"
            "selp.u32 $3, 1, 0, p;\n\t"
            "@p clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 "
            "{$0, $1, $2, unused}, handle;\n\t"
            "}",
            "=r,=r,=r,=r,l,l",
            has_side_effects=False,
            loc=loc,
        )
        i32 = T.i32()
        return (
            Int32(llvm.extractvalue(i32, res, [0], loc=loc)),
            Int32(llvm.extractvalue(i32, res, [1], loc=loc)),
            Int32(llvm.extractvalue(i32, res, [2], loc=loc)),
            Int32(llvm.extractvalue(i32, res, [3], loc=loc)),
        )


class PersistenceMode(IntEnum):
    """How a cluster gets its work indices."""

    NONE = 0  # One work index per cluster, from its grid x. The batch is in z.
    STATIC = 1  # A persistent cluster per grid z, striding through the work indices.
    DYNAMIC = 2  # Same grid, with an atomic counter handing out the work indices.
    # Same grid as NONE, but running clusters steal pending ones through cluster launch
    # control. The hardware multicasts the try_cancel response into every CTA's smem, and
    # each consumer warp decodes + swizzles it locally.
    CLC = 3


# Bytes per sched_smem stage slot: 4 Int32 — either the STAS-broadcast
# (pid_m, pid_n, batch_idx, is_valid) or the CLC try_cancel response. Also the
# expect_tx count both producers arm on the full barrier.
SCHED_SLOT_BYTES = 16

# Cap on serial observed cancels a retiring cluster issues in cancel_pending_tail.
# The drain already stops at the first failed cancel; this only bounds the retiring
# cluster's SM-slot stall (~cap x ~1us CLC round trip) when the pending tail is
# huge. Phantoms past the cap just launch as cheap empty-cluster waves.
CLC_DRAIN_MAX_CANCELS = 256


@cute.jit
def cluster_idx_from_block_idx(
    cluster_shape_mnk: cutlass.Constexpr[cute.Shape], *, loc=None, ip=None
) -> Tuple[Int32, Int32, Int32]:
    """blockIdx // cluster_shape with the cluster shape as a compile-time constant.
    cute.arch.cluster_idx() divides by the *runtime* cluster dims from special
    registers, which lowers to an I2F/FMUL/F2I float-reciprocal chain per component;
    the constexpr division here is a shift (or compile-time magic) instead."""
    bidx = cute.arch.block_idx()
    return tuple(
        Int32(b) if const_expr(s == 1) else Int32(Uint32(b) // s)
        for b, s in zip(bidx, cluster_shape_mnk)
    )


def flat_cluster_shape(cluster_shape_mnk: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """The shape CLC kernels launch a logical (m, n, k) cluster with: one row of m * n CTAs, m
    fastest. Rank r is still CTA (r % m, r // m), so multicast layouts and masks, which are
    built from ranks, don't change."""
    m, n, k = cluster_shape_mnk
    return (m * n, 1, k)


@cute.jit
def decode_flat_x(
    x: Int32, cluster_shape_mnk: cutlass.Constexpr[cute.Shape], *, loc=None, ip=None
) -> Tuple[Int32, Tuple[Int32, Int32]]:
    """Grid x of a CTA in a CLC launch -> (work index, (m, n) tile offset).

    The grid is one row of preferred blocks, m * n CTAs each. One preferred cluster runs a
    block, or several fallback clusters do, each a part. The mapping depends on x and the
    preferred shape alone, never on the shape that launched. This relies on:

    - The fallback cluster is flat too and its size divides the preferred one's. Clusters start
      at multiples of their own size, so none straddles two blocks.
    - With 2-CTA MMA the fallback is one MMA pair. A pair is two consecutive ranks, so it is
      tile offsets (0, n) and (1, n) of its block.
    - A CTA's x is its cluster's first x plus its rank. A cluster stolen through CLC has the
      thief's size, so a thief adds its own rank to the first x it was granted.
    - Every x is either launched or stolen, exactly once.

    The parts of a block are neighbors in the grid, so fallback clusters visit the tiles in
    about the same order as preferred ones. With (m, n) clusters on an n-row grid they would
    run all of row 0 first and then sweep the whole problem again.
    """
    m, n, _ = cluster_shape_mnk
    offset = Int32(Uint32(x) % (m * n))
    return Int32(Uint32(x) // (m * n)), (Int32(Uint32(offset) % m), Int32(Uint32(offset) // m))


def cta_grid_shape(
    params, num_clusters: Int32, num_batch: Int32, max_active_clusters: Int32
) -> Tuple[Int32, Int32, Int32]:
    """Host: the CTA grid for num_batch problems of num_clusters clusters each."""
    m, n, k = params.cluster_shape_mnk
    if const_expr(params.persistence_mode == PersistenceMode.CLC):
        m, n, k = flat_cluster_shape(params.cluster_shape_mnk)
    if const_expr(params.persistence_mode in [PersistenceMode.NONE, PersistenceMode.CLC]):
        return (m * num_clusters, n, k * num_batch)
    return (m, n, k * cutlass.min(max_active_clusters, num_clusters * num_batch))


@cute.jit
def get_raster_order_from_option(
    raster_order_option: RasterOrderOption, problem_shape_ncluster_mn: cute.Shape, group_size: Int32
) -> RasterOrder:
    raster_order = (
        RasterOrder.AlongM
        if raster_order_option == RasterOrderOption.AlongM
        else RasterOrder.AlongN
    )
    if raster_order_option == RasterOrderOption.Heuristic:
        rounded_m = cute.round_up(problem_shape_ncluster_mn[0], group_size)
        rounded_n = cute.round_up(problem_shape_ncluster_mn[1], group_size)
        raster_order = RasterOrder.AlongM if rounded_n > rounded_m else RasterOrder.AlongN
    return raster_order


class WorkTileInfo:
    """Work tile: tile_idx is (pid_m, pid_n, split_idx, batch_idx), with split_idx a
    dynamic value only when num_split_k > 1 (a static None otherwise).

    Stateless: __new_from_mlir_values__ re-derives the tile_idx value count from the
    template, so any instance can rebuild. cutlass.utils' WorkTileInfo (>= 4.8.1) emits
    identical code but records the count in __extract_mlir_values__ (a rebuild needs
    that call on the same object first), and lives in a module the wheel marks for
    removal.
    """

    def __init__(self, tile_idx: cute.Coord, is_valid_tile: Boolean):
        self._tile_idx = tile_idx
        self._is_valid_tile = Boolean(is_valid_tile)

    @property
    def tile_idx(self) -> cute.Coord:
        return self._tile_idx

    @property
    def is_valid_tile(self) -> Boolean:
        return self._is_valid_tile

    def __extract_mlir_values__(self):
        values = cutlass.extract_mlir_values(self._tile_idx)
        values.extend(cutlass.extract_mlir_values(self._is_valid_tile))
        return values

    def __new_from_mlir_values__(self, values):
        num_tile_idx_values = len(cutlass.extract_mlir_values(self._tile_idx))
        return WorkTileInfo(
            cutlass.new_from_mlir_values(self._tile_idx, values[:num_tile_idx_values]),
            cutlass.new_from_mlir_values(self._is_valid_tile, values[num_tile_idx_values:]),
        )


@cute.jit
def ag_wait_m_tile(
    params, pid_m: Int32, cluster_shape_m: cutlass.Constexpr[int], last_gate: Int32
) -> Int32:
    """AllGather+GEMM arrival gate — the pipeline's consumer_wait on the
    fine-grained FULL flags (see quack/distributed/all_gather_gemm.py module
    docstring for the full/empty mapping): spin until the M-chunk owning CTA
    tile pid_m has been delivered into local HBM
    (flags[shard * num_chunks + chunk] >= *epoch, modular).
    num_chunks == 1 degenerates to shard-granular gating.

    1-entry satisfied-gate cache: flags are monotonic within a launch, so a
    gate that passed once stays passed; consecutive tiles overwhelmingly map
    to the same (shard, chunk) (the schedule sweeps N fastest within a cid_m
    group), so remembering the LAST passed gate index skips the sys-scope
    flag load for most tiles. The gate index is recomputed per tile from its
    coordinates; the cache update is the RETURN VALUE, which callers thread
    back in as last_gate (init -1). Only worth anything at comm-bound
    corners — the check already rides in producer_acquire slack when
    compute-bound.

    Called from the AB-load warp before the tile's first TMA issue. flags
    are plain local gmem, remote-written by the owning rank's transport (a
    4-byte CE copy of the device epoch after each chunk's data send); the
    values are monotonically increasing per-call epochs, so there is no
    reset (and no reset barrier).

    RELAXED loads, deliberately: acquire-sys lowers to LDG.STRONG.SYS +
    CCTL.IVALL — a full L1 invalidate on the issuing SM per tile, even when
    the flag is long set. The ordering it would buy is unnecessary for this
    consumer: the gated data is read by TMA, which fetches at the L2
    coherence point where the CE writes already landed (they are
    stream-ordered before the flag memset, and the memset itself is
    L2-visible when this load observes it). L1 staleness cannot reach a TMA
    read. NCCL's CE-collective flag waits use the same relaxed/volatile
    pattern. If a SIMT (L1-cached) consumer of the gated bytes is ever added,
    this needs an acquire (or proxy fence) on the spun path.
    """
    cid_m = pid_m // cluster_shape_m
    shard = cid_m // params.ag.nclusters_m_per_shard
    chunk = (cid_m - shard * params.ag.nclusters_m_per_shard) // params.ag.nclusters_m_per_chunk
    gate = shard * params.ag.num_chunks + chunk
    if gate != last_gate:
        # The epoch is DEVICE-resident (a 1-element tensor the host bumps
        # with a captured kernel) so the whole call is CUDA-graph-capturable
        # — nothing host-baked. One L2-hot load per gate miss.
        epoch = cute.arch.load(params.ag.epoch.iterator.llvm_ptr, Int32, sem="relaxed", scope="gpu")
        ptr = params.ag.flags.iterator + gate
        val = cute.arch.load(ptr.llvm_ptr, Int32, sem="relaxed", scope="sys")
        # Modular GEQ (TE's CHECK_IDS trick): satisfied iff (val - epoch) has
        # the sign bit clear under wrapping int32 arithmetic — flags may run
        # up to 2^31 ahead across wraps, so there is NO wraparound resync.
        while (val - epoch) < 0:
            val = cute.arch.load(ptr.llvm_ptr, Int32, sem="relaxed", scope="sys")
    return gate


@mlir_namedtuple
class AgSchedulerArguments(NamedTuple):
    """AllGather+GEMM scheduler arguments — the kernel-side twin of
    quack.gemm.AllGatherArguments, same field names (see
    quack/distributed/all_gather_gemm.py). A's M dim is sharded across
    num_shards ranks and delivered into local HBM by a transport that
    publishes per-shard arrival flags. The scheduler decodes work ids
    shard-major (ring-rotated by first_shard so the local shard's tiles are
    issued first) with the usual L2 swizzle *inside* each shard, and the
    load warp spins until flags[shard] >= *epoch before touching A."""

    # (num_shards * num_chunks,) Int32, monotonic epoch values; chunk-major
    # within a shard (flag idx = shard * num_chunks + chunk).
    flags: cute.Tensor
    epoch: cute.Tensor  # (1,) Int32, device-resident, read through the pointer
    num_shards: Int32
    first_shard: Int32
    # Sub-shard arrival granularity: shards are delivered (and flagged) in
    # num_chunks equal M-slices, so a tile's gate releases when its CHUNK has
    # landed rather than the whole shard. 1 = shard-granular (mirrors the
    # host twin's default).
    num_chunks: Int32 = Int32(1)


@mlir_namedtuple
class AgParams(NamedTuple):
    """Decode-ready AllGather scheduler params: AgSchedulerArguments' gate
    fields plus the derived per-shard/per-chunk cluster geometry. Work ids
    decode shard-major with the L2 swizzle confined to one shard's
    (nclusters_m_per_shard, ncluster_n) sub-problem — the group/serpentine
    divmods in TileScheduler.Params are built on the SUB-shape when this is
    set; problem_shape_ncluster_mnl stays the full problem (grid sizing and
    validity)."""

    flags: cute.Tensor
    epoch: cute.Tensor
    num_shards: Int32
    first_shard: Int32
    num_chunks: Int32
    clusters_per_shard_fdd: FastDivmod
    nclusters_m_per_shard: Int32
    nclusters_m_per_chunk: Int32


@mlir_namedtuple
class FoldParams(NamedTuple):
    """How TriangularTileScheduler folds its triangle into a rectangle (see there)."""

    slope: cutlass.Constexpr[Tuple[int, int]]  # of the diagonal: n / m clusters, reduced
    pair_sum: Int32  # row numbers of a pair add up to this
    # The leftover clusters: how many per slope[1] short rows, and in which of them, 4 bits each.
    # None if there can't be any.
    leftover_fdd: Optional[FastDivmod] = None
    leftover_rows: Optional[Uint64] = None


# Grouping arguments together that should be passed to __call__
@mlir_namedtuple
class TileSchedulerOptions(NamedTuple):
    max_active_clusters: Int32
    raster_order: cutlass.Constexpr[RasterOrderOption] = RasterOrderOption.Heuristic
    max_swizzle_size: Int32 = Int32(8)
    tile_count_semaphore: Optional[cute.Pointer] = None
    batch_idx_permute: Optional[cute.Tensor] = None
    ag: Optional[AgSchedulerArguments] = None


@dataclass
class TileSchedulerArguments:
    problem_shape_ntile_mnl: cute.Shape
    raster_order: cutlass.Constexpr[RasterOrderOption]
    group_size: Int32
    # The *preferred* (m, n, k) cluster. All scheduling is in its units: a work index is one
    # cluster's worth of tiles, and "ncluster" and "group" count preferred clusters. A CLC
    # launch may also contain smaller fallback clusters. They don't change which tiles exist or
    # their order: each does part of a work index (see decode_flat_x).
    cluster_shape_mnk: cutlass.Constexpr[cute.Shape]
    tile_count_semaphore: Optional[cute.Pointer] = None
    batch_idx_permute: Optional[cute.Tensor] = None
    persistence_mode: cutlass.Constexpr[PersistenceMode] = PersistenceMode.NONE
    # Split-K: the L (z) dimension of the work-id space is multiplied by num_split_k, with the
    # split index as the fastest-varying component. problem_shape_ntile_mnl[2] stays the true L.
    num_split_k: cutlass.Constexpr[int] = 1
    ag: Optional[AgSchedulerArguments] = None
    # Per-CTA (M, N) tile. Only TriangularTileScheduler needs it, for the slope of the diagonal.
    cta_tile_shape_mn: cutlass.Constexpr[Optional[Tuple[int, int]]] = None


class TileScheduler:
    # Whether the launched grid can exceed the real work (padding work indices
    # exist). Only the varlen scheduler over-provisions and overrides this;
    # for exact-grid schedulers the retirement drain is dead code.
    grid_may_exceed_work: bool = False

    @dataclass
    class Params:
        problem_shape_ncluster_mnl: cute.Shape
        raster_order: RasterOrder
        num_clusters_per_problem_fdd: FastDivmod
        num_groups_regular: Int32
        group_size_fdd: FastDivmod
        group_size_tail_fdd: FastDivmod
        num_clusters_in_group_fdd: FastDivmod
        ncluster_slow_minus_1: Int32  # serpentine reflection, per shard under AllGather
        tile_count_semaphore: Optional[cute.Pointer]
        batch_idx_permute: Optional[cute.Tensor]
        cluster_shape_mnk: cutlass.Constexpr[cute.Shape]
        persistence_mode: cutlass.Constexpr[PersistenceMode]
        num_split_k: cutlass.Constexpr[int] = 1
        ag: Optional[AgParams] = None
        fold: Optional[FoldParams] = None  # TriangularTileScheduler only

        @staticmethod
        @cute.jit
        def create(args: TileSchedulerArguments, *, loc=None, ip=None) -> "TileScheduler.Params":
            problem_shape_ntile_mn = cute.select(args.problem_shape_ntile_mnl, mode=[0, 1])
            problem_shape_ncluster_mn = (
                cute.ceil_div(problem_shape_ntile_mn[0], args.cluster_shape_mnk[0]),
                cute.ceil_div(problem_shape_ntile_mn[1], args.cluster_shape_mnk[1]),
            )
            problem_shape_ncluster_mnl = problem_shape_ncluster_mn + (
                args.problem_shape_ntile_mnl[2],
            )
            num_clusters_per_problem = cute.size(problem_shape_ncluster_mn)
            # AllGather: raster/group/serpentine operate on one shard's sub-problem.
            ag_params = None
            problem_shape_ncluster_mn_swz = problem_shape_ncluster_mn
            if const_expr(args.ag is not None):
                ag_nclusters_m_per_shard = problem_shape_ncluster_mn[0] // args.ag.num_shards
                ag_params = AgParams(
                    flags=args.ag.flags,
                    epoch=args.ag.epoch,
                    num_shards=args.ag.num_shards,
                    first_shard=args.ag.first_shard,
                    num_chunks=args.ag.num_chunks,
                    clusters_per_shard_fdd=FastDivmod(
                        ag_nclusters_m_per_shard * problem_shape_ncluster_mn[1]
                    ),
                    nclusters_m_per_shard=ag_nclusters_m_per_shard,
                    nclusters_m_per_chunk=ag_nclusters_m_per_shard // args.ag.num_chunks,
                )
                problem_shape_ncluster_mn_swz = (
                    ag_nclusters_m_per_shard,
                    problem_shape_ncluster_mn[1],
                )
            # NOTE(ag raster, tried July 2026 — negative result): resolving the
            # raster heuristic from the GLOBAL shape instead of the per-shard
            # sub-problem (the orders differ: 8x16 shard -> AlongM vs 64x16
            # global -> AlongN at ws=8 16384x4096) did NOT change the rotated
            # schedule's DRAM read amplification (~84MB/shard pass; NCU
            # 1452 -> 1444MB) — the re-reads come from per-shard A-residency
            # thrash under the combined B/D streams, not the sweep order, and
            # they mostly hide in DRAM slack anyway (wall cost ~1-2% at TP8).
            raster_order = get_raster_order_from_option(
                args.raster_order, problem_shape_ncluster_mn_swz, args.group_size
            )
            ncluster_fast = (
                problem_shape_ncluster_mn_swz[0]
                if raster_order == RasterOrder.AlongM
                else problem_shape_ncluster_mn_swz[1]
            )
            ncluster_slow = (
                problem_shape_ncluster_mn_swz[1]
                if raster_order == RasterOrder.AlongM
                else problem_shape_ncluster_mn_swz[0]
            )
            group_size = min(args.group_size, ncluster_fast)
            num_groups_regular = ncluster_fast // group_size
            group_size_tail = ncluster_fast - num_groups_regular * group_size
            num_clusters_in_group = group_size * ncluster_slow
            if const_expr(args.persistence_mode == PersistenceMode.DYNAMIC):
                assert args.tile_count_semaphore is not None
            return TileScheduler.Params(
                problem_shape_ncluster_mnl,
                raster_order,
                FastDivmod(num_clusters_per_problem),
                num_groups_regular,
                FastDivmod(group_size),
                # Don't divide by 0
                FastDivmod(group_size_tail if group_size_tail > 0 else 1),
                FastDivmod(num_clusters_in_group),
                ncluster_slow - 1,
                args.tile_count_semaphore
                if const_expr(args.persistence_mode == PersistenceMode.DYNAMIC)
                else None,
                args.batch_idx_permute,
                args.cluster_shape_mnk,
                args.persistence_mode,
                args.num_split_k,
                ag_params,
            )

    def __init__(
        self,
        current_work_idx: Int32,
        num_tiles_executed: Int32,
        current_batch_idx: Int32,
        num_work_idx_before_cur_batch: Int32,
        cur_batch_num_clusters: Int32,
        cur_num_clusters_m: Int32,
        cur_group_inv: Uint32,
        phantom_retire: Int32,
        sched_smem: Optional[cute.Tensor],
        scheduler_pipeline: Optional[cutlass.pipeline.PipelineAsync],
        pipeline_state: cutlass.pipeline.PipelineState,
        throttle_barrier: Optional[cutlass.pipeline.NamedBarrier],
        params: Params,
        *,
        loc=None,
        ip=None,
    ):
        self._current_work_idx = current_work_idx
        self.num_tiles_executed = num_tiles_executed
        self._current_batch_idx = current_batch_idx
        self._num_work_idx_before_cur_batch = num_work_idx_before_cur_batch
        # Varlen fast-path cache for the batch resolved by the previous delinearize: its cluster
        # count, M-cluster count, and the reciprocal of its raster group size. A steal landing
        # in the same batch skips the warp-cooperative cu_seqlens window scan and the division
        # entirely. Unused (constant 0) for dense schedulers.
        self._cur_batch_num_clusters = cur_batch_num_clusters
        self._cur_num_clusters_m = cur_num_clusters_m
        self._cur_group_inv = cur_group_inv
        self._phantom_retire = phantom_retire
        self._sched_smem = sched_smem
        self._scheduler_pipeline = scheduler_pipeline
        self._pipeline_state = pipeline_state
        self._throttle_barrier = throttle_barrier
        self.params = params
        self._loc = loc
        self._ip = ip

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "work_decode_reads_gmem" not in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must explicitly define work_decode_reads_gmem(cls, params)"
            )

    @classmethod
    def work_decode_reads_gmem(cls, params: Params) -> bool:
        """Constexpr: whether work-tile decoding (initial_work_tile_info /
        get_current_work) reads global memory. Downstream warps that rely on
        transitive PDL ordering must wait directly whenever this is True."""
        return const_expr(params.batch_idx_permute is not None)

    @classmethod
    def to_underlying_arguments(cls, args, *, loc=None, ip=None) -> Params:
        return cls.Params.create(args, loc=loc, ip=ip)

    def _producer_state(self) -> cutlass.pipeline.PipelineState:
        """Producer-side view of this warp's consumer pipeline state: same stage
        index/count, phase flipped — the producer's phase is always the consumer's
        phase ^ 1, since each slot is filled exactly once per consume cycle."""
        return cutlass.pipeline.PipelineState(
            self._pipeline_state.stages,
            self._pipeline_state.count,
            self._pipeline_state.index,
            self._pipeline_state.phase ^ 1,
        )

    @classmethod
    @cute.jit
    def create(
        cls,
        params: Params,
        sched_smem: Optional[cute.Tensor] = None,
        scheduler_pipeline: Optional[cutlass.pipeline.PipelineAsync] = None,
        is_scheduler_warp: bool | Boolean = False,
        throttle_barrier: Optional[cutlass.pipeline.NamedBarrier] = None,
        *,
        loc=None,
        ip=None,
    ) -> "TileScheduler":
        """Shared by all scheduler subclasses. is_scheduler_warp should only be true for one
        warp in the whole cluster."""
        if const_expr(params.persistence_mode == PersistenceMode.CLC):
            current_work_idx, _ = decode_flat_x(cute.arch.block_idx()[0], params.cluster_shape_mnk)
        else:
            axis = 0 if const_expr(params.persistence_mode == PersistenceMode.NONE) else 2
            current_work_idx = cluster_idx_from_block_idx(params.cluster_shape_mnk)[axis]
        stages = 0
        if const_expr(params.persistence_mode != PersistenceMode.NONE):
            assert sched_smem is not None
            assert scheduler_pipeline is not None
            stages = const_expr(cute.size(sched_smem, mode=[1]))
        return cls(
            current_work_idx,
            Int32(0),  # num_tiles_executed
            Int32(0),  # current_batch_idx
            Int32(0),  # num_work_idx_before_cur_batch
            Int32(0),  # cur_batch_num_clusters (empty window: first delinearize scans)
            Int32(0),  # cur_num_clusters_m
            Uint32(0),  # cur_group_inv
            Int32(0),  # phantom_retire (set on a decoded-phantom steal)
            sched_smem,
            scheduler_pipeline,
            cutlass.pipeline.PipelineState(stages, Int32(0), Int32(0), Int32(0)),
            throttle_barrier,
            params,
            loc=loc,
            ip=ip,
        )

    # called by host
    @staticmethod
    def get_grid_shape(
        params: Params,
        max_active_clusters: Int32,
        *,
        loc=None,
        ip=None,
    ) -> Tuple[Int32, Int32, Int32]:
        return cta_grid_shape(
            params,
            params.num_clusters_per_problem_fdd.divisor,
            params.problem_shape_ncluster_mnl[2] * params.num_split_k,
            max_active_clusters,
        )

    @cute.jit
    def _swizzle_cta(
        self, cluster_id_in_problem: Int32, *, loc=None, ip=None
    ) -> Tuple[Int32, Int32]:
        """CTA swizzle to promote L2 data reuse. Straight-line: this runs per tile in every
        consumer warp, also on the garbage work index of an invalid CLC response."""
        params = self.params
        group_id, id_in_group = divmod(cluster_id_in_problem, params.num_clusters_in_group_fdd)
        width_fdd = FastDivmod.select(  # the last group may be narrower
            group_id < params.num_groups_regular, params.group_size_fdd, params.group_size_tail_fdd
        )
        cid_slow, cid_fast_in_group = divmod(id_in_group, width_fdd)
        cid_slow = cutlass.select_(  # serpentine order
            (group_id & 1) == 1, params.ncluster_slow_minus_1 - cid_slow, cid_slow
        )
        cid_fast = group_id * params.group_size_fdd.divisor + cid_fast_in_group
        along_m = params.raster_order == RasterOrder.AlongM
        cid_m = cutlass.select_(along_m, cid_fast, cid_slow)
        cid_n = cutlass.select_(along_m, cid_slow, cid_fast)
        return cid_m, cid_n

    @cute.jit
    def _cluster_id_to_cluster_coord(
        self, cluster_id_in_problem: Int32, *, loc=None, ip=None
    ) -> Tuple[Int32, Int32]:
        """Swizzled (m, n) cluster coordinate of a linear cluster id.

        AllGather decodes shard-major: the id splits into (shard, id-in-shard) and the swizzle
        runs on the shard's sub-problem. The shard is ring-rotated, so shard 0 of the *schedule*
        is the local one (already resident), and shard j arrives from peer
        (rank + j) % num_shards while shards < j compute.

        NOTE(ag L2 traversal, tried July 2026): the shard-major decode costs ~13-20us at TP4
        16384x4096 vs the plain raster (-3.6pp L2 hit) because every shard re-sweeps all of N
        (B re-read once per shard, +192MB DRAM/iter — intrinsic to arrival-ordered
        consumption). Fixes tried and REJECTED by measurement: cross-shard serpentine parity
        continuation (no effect), max_swizzle_size retuning (8 already optimal), B evict_last
        TMA cache hints (-3.5%, see GemmSm100 load-warp note), and TMA prefetch of B was ruled
        out by NCU PM-sampling: the long-scoreboard stall timeline is FLAT through the mainloop
        with no bursts at shard/panel transitions (829 samples @0.7us), i.e. the misses are
        uniformly spread and already pipeline-hidden — prefetch has nothing to smooth. This
        cost is fundamental to consuming shards in arrival order; spend effort elsewhere.
        """
        ag = self.params.ag
        if const_expr(ag is None):
            return self._swizzle_cta(cluster_id_in_problem, loc=loc, ip=ip)
        shard, cluster_id_in_shard = divmod(cluster_id_in_problem, ag.clusters_per_shard_fdd)
        shard = shard + ag.first_shard
        shard = cutlass.select_(shard >= ag.num_shards, shard - ag.num_shards, shard)
        cid_m, cid_n = self._swizzle_cta(cluster_id_in_shard, loc=loc, ip=ip)
        return cid_m + shard * ag.nclusters_m_per_shard, cid_n

    @cute.jit
    def _cluster_id_to_cta_id(
        self,
        cid_m: Int32,
        cid_n: Int32,
        offset_mn: Optional[Tuple[Int32, Int32]] = None,
        *,
        block_zero_only: bool = False,
        loc=None,
        ip=None,
    ) -> Tuple[Int32, Int32]:
        """Cluster coordinate -> this CTA's tile. offset_mn is the CTA's offset in its preferred
        block. By default it comes from the CTA's grid position; a stolen cluster passes it."""
        shape = self.params.cluster_shape_mnk
        if const_expr(block_zero_only or cute.size(shape, loc=loc, ip=ip) == 1):
            offset_mn = (Int32(0), Int32(0))
        elif const_expr(offset_mn is None):
            block_idx = cute.arch.block_idx()
            if const_expr(self.params.persistence_mode == PersistenceMode.CLC):
                _, offset_mn = decode_flat_x(block_idx[0], shape, loc=loc, ip=ip)
            else:
                # Not cute.arch.block_in_cluster_idx(), which divides by the runtime dims.
                offset_mn = tuple(Int32(Uint32(b) % s) for b, s in zip(block_idx[:2], shape[:2]))
        return cid_m * shape[0] + offset_mn[0], cid_n * shape[1] + offset_mn[1]

    @cute.jit
    def _unpack_split(self, packed: Int32) -> Tuple[Int32, Optional[Int32]]:
        """packed = i * num_split_k + split -> (i, split), or (packed, None) without split-K."""
        num_split_k = self.params.num_split_k
        if const_expr(num_split_k == 1):
            return packed, None
        i = Int32(Uint32(packed) // num_split_k)
        return i, packed - i * num_split_k

    @cute.jit
    def _delinearize_work_idx(
        self,
        work_idx: Int32,
        bidz: Optional[Int32] = None,
        is_valid: Optional[Boolean] = None,
        offset_mn: Optional[Tuple[Int32, Int32]] = None,
        *,
        block_zero_only: bool = False,
        is_dynamic_fetch: cutlass.Constexpr[bool] = False,
        loc=None,
        ip=None,
    ) -> WorkTileInfo:
        """Work index -> this CTA's tile. A stolen cluster passes its own grid z (bidz), validity
        and offset_mn. By default they come from this CTA's grid position. block_zero_only gives
        the tile of the cluster's CTA 0 instead."""
        params = self.params
        num_clusters_per_problem = params.num_clusters_per_problem_fdd.divisor
        if const_expr(is_valid is None):
            if const_expr(params.persistence_mode == PersistenceMode.NONE):
                is_valid = self.num_tiles_executed == 0
            elif const_expr(params.persistence_mode == PersistenceMode.CLC):
                is_valid = work_idx < num_clusters_per_problem
            else:
                num_batch = params.problem_shape_ncluster_mnl[2]
                is_valid = work_idx < num_clusters_per_problem * num_batch * params.num_split_k
        # Decode invalid work indices too: nobody uses the coordinates of an invalid tile, so
        # arithmetic needs no branch.
        # The batch l and the split arrive packed as l * num_split_k + split in the grid's z
        # (NONE/CLC), or with the cluster id in one linear counter (STATIC/DYNAMIC). There the
        # split varies fastest, so the splits of a tile are adjacent in time (L2 reuse, short
        # semaphore waits).
        batch_in_grid_z = params.persistence_mode in [PersistenceMode.NONE, PersistenceMode.CLC]
        packed = work_idx
        if const_expr(batch_in_grid_z):
            packed = (
                bidz
                if const_expr(bidz is not None)
                else cluster_idx_from_block_idx(params.cluster_shape_mnk, loc=loc, ip=ip)[2]
            )
        unsplit, split_idx = self._unpack_split(packed)
        if const_expr(batch_in_grid_z):
            batch_idx, cluster_id_in_problem = unsplit, work_idx
        else:
            batch_idx, cluster_id_in_problem = divmod(unsplit, params.num_clusters_per_problem_fdd)
        cid_m, cid_n = self._cluster_id_to_cluster_coord(cluster_id_in_problem, loc=loc, ip=ip)
        pid_m, pid_n = self._cluster_id_to_cta_id(
            cid_m, cid_n, offset_mn, block_zero_only=block_zero_only, loc=loc, ip=ip
        )
        if const_expr(params.batch_idx_permute is not None):
            # The one gmem access: an invalid index could be out of bounds.
            batch_idx = params.batch_idx_permute[batch_idx] if is_valid else Int32(0)
        tile_coord_mnkl = (pid_m, pid_n, split_idx, batch_idx)
        return WorkTileInfo(tile_coord_mnkl, is_valid)

    @cute.jit
    def get_split_k_tile_range(
        self, k_tile_total: Int32, split_idx: Optional[Int32], *, loc=None, ip=None
    ) -> Tuple[Int32, Int32]:
        """K-tile subrange [start, start + cnt) owned by split_idx.

        The scheduler is the sole owner of the K-dim work decomposition: every warp
        (load, MMA, epilogue, pingpong bookkeeping) must derive its k-tile count from
        this one method, or the AB pipeline producer/consumer counts desync and hang.
        The first (k_tile_total % num_split_k) splits get one extra k-tile (balanced,
        same as the CUTLASS 3.x scheduler). Splits beyond k_tile_total get an empty
        range; they still run the epilogue (zero contribution) so the serial-mode
        semaphore turnstile advances.
        """
        num_split_k = self.params.num_split_k
        if const_expr(num_split_k == 1):
            return 0, k_tile_total
        k_tiles_per_split = k_tile_total // num_split_k
        remainder = k_tile_total - k_tiles_per_split * num_split_k
        k_tile_start = split_idx * k_tiles_per_split + cutlass.min(split_idx, remainder)
        k_tile_cnt = k_tiles_per_split + Int32(split_idx < remainder)
        return k_tile_start, k_tile_cnt

    @cute.jit
    def get_combined_batch_idx(
        self, batch_idx: Int32, split_idx: Optional[Int32], *, loc=None, ip=None
    ) -> Int32:
        """Inverse of _unpack_split: the combined l * num_split_k + split index. Staged split-K
        uses it as the partials-workspace batch coordinate."""
        if const_expr(self.params.num_split_k == 1):
            return batch_idx
        return batch_idx * self.params.num_split_k + split_idx

    @cute.jit
    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        params = self.params
        if const_expr(params.persistence_mode == PersistenceMode.CLC):
            return self._get_current_work_clc(loc=loc, ip=ip)
        pid_m, pid_n, batch_idx, is_valid = Int32(0), Int32(0), Int32(0), Boolean(False)
        if const_expr(params.persistence_mode == PersistenceMode.NONE):
            pass
        else:
            iket.range_push("fetch_wait")
            self._scheduler_pipeline.consumer_wait(self._pipeline_state)
            iket.range_pop()
            iket.range_push("fetch_decode")
            pid_m, pid_n, batch_idx, is_valid_i32 = [
                self._sched_smem[i, self._pipeline_state.index] for i in range(4)
            ]
            # For cluster_size > 1, _scheduler_pipeline (PipelineClusterAsync, proxy="generic")
            # emits the cluster-scope shared release fence inside consumer_release before signaling CTA 0.
            self._scheduler_pipeline.consumer_release(self._pipeline_state)
            self._pipeline_state.advance()
            is_valid = Boolean(is_valid_i32)
            iket.range_pop()
        # The 4-int smem record carries the combined (l, split) index in the batch slot.
        batch_idx, split_idx = self._unpack_split(batch_idx)
        tile_coord_mnkl = (pid_m, pid_n, split_idx, batch_idx)
        return WorkTileInfo(tile_coord_mnkl, Boolean(is_valid))

    @cute.jit
    def _get_current_work_clc(self, *, loc=None, ip=None) -> WorkTileInfo:
        """Consumer side of the multicast CLC pipeline, called by every consumer warp
        in every CTA of the cluster. The hardware has multicast the 16-byte CLC response
        into this CTA's smem slot (completing the local full barrier), so each warp
        decodes the response and computes the swizzle itself instead of reading
        coordinates decoded once by the scheduler warp."""
        iket.range_push("fetch_wait")
        self._scheduler_pipeline.consumer_wait(self._pipeline_state)
        iket.range_pop()
        iket.range_push("fetch_decode")
        clc_response_ptr = self._sched_smem[None, self._pipeline_state.index].iterator
        bidx, _, bidz, valid = _clc_response(clc_response_ptr, loc=loc, ip=ip)
        # The CLC response is written by the async proxy; order our generic-proxy read
        # before the producer's next CLC query overwrites the slot. For cluster_size > 1,
        # _scheduler_pipeline (PipelineClusterAsync, proxy="async") emits the directed
        # async::generic proxy release/acquire pair on the empty barrier; for 1-CTA clusters,
        # keep the CTA-local bidirectional async-shared fence here.
        if const_expr(cute.size(self.params.cluster_shape_mnk) == 1):
            cute.arch.fence_view_async_shared()
        self._scheduler_pipeline.consumer_release(self._pipeline_state)
        self._pipeline_state.advance()
        # Deliberately decode/swizzle AFTER the release: only the b128 response load
        # needs the slot; freeing it here lets the scheduler warp recycle the stage
        # for the next query while this warp runs the (possibly expensive, e.g.
        # varlen scan) delinearization.
        ret = self._decode_clc_grant(bidx, bidz, valid, loc=loc, ip=ip)
        iket.range_pop()
        return ret

    @cute.jit
    def _decode_clc_grant(self, bidx, bidz, valid, *, loc=None, ip=None) -> WorkTileInfo:
        params = self.params
        x = Int32(bidx)  # of the first CTA of the stolen cluster
        if const_expr(cute.size(params.cluster_shape_mnk) > 1):
            x = x + cute.arch.block_idx_in_cluster()
        work_idx, offset_mn = decode_flat_x(x, params.cluster_shape_mnk, loc=loc, ip=ip)
        bidz = Int32(Uint32(bidz) // params.cluster_shape_mnk[2])
        ret = self._delinearize_work_idx(work_idx, bidz, Boolean(valid), offset_mn, loc=loc, ip=ip)
        if Boolean(valid):
            # Track the last GRANTED work index only (bidx of an invalid
            # response is garbage; trusting it fed the drain a bogus
            # baseline/budget — the July 2026 real-tile-cancel bug). At a
            # phantom retirement this is the first phantom this cluster saw.
            self._current_work_idx = work_idx
            if not ret.is_valid_tile:
                # A DECODED phantom: a real grant whose work idx is padding.
                # Only this retirement type may drain the tail: no whole block
                # of real work is pending then (see cancel_pending_tail). An
                # INVALID response does NOT say so: try_cancel fails spuriously
                # under contention long before the pool is empty.
                self._phantom_retire = Int32(1)
        return ret

    @cute.jit
    def _issue_clc_query_multicast(self, *, loc=None, ip=None) -> None:
        """Producer side of the multicast CLC pipeline; called only by the scheduler
        warp of CTA 0 in the cluster. Waits for all consumers (cluster-wide) to have
        released the slot, arms every CTA's full barrier with a 16-byte transaction,
        then issues one multicast CLC query. No STAS re-broadcast: the response lands
        in all CTAs' smem directly from the hardware."""
        params = self.params
        pipeline_state_producer = self._producer_state()
        self._scheduler_pipeline.producer_acquire(pipeline_state_producer)
        mbar_ptr = self._scheduler_pipeline.producer_get_barrier(pipeline_state_producer)
        lane_idx = cute.arch.lane_idx()
        # Arm one full barrier per CTA of the ACTUAL cluster. Under a mixed
        # preferred/fallback launch this cluster may be fallback-shaped, and
        # params.cluster_shape_mnk is the (larger) preferred shape — arming a
        # rank beyond the actual cluster is a mapa to a nonexistent CTA (UB).
        if const_expr(cute.size(params.cluster_shape_mnk) == 1):
            num_cluster_ctas = Int32(1)
        else:
            num_cluster_ctas = cute.arch.cluster_size()
        if lane_idx < num_cluster_ctas:
            # Arm each CTA's full barrier: fused arrive (count 1, matching the
            # producer group) + expect_tx(16) for the multicast response.
            if const_expr(cute.size(params.cluster_shape_mnk) == 1):
                cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, SCHED_SLOT_BYTES)
            else:
                mbarrier_arrive_and_expect_tx_cluster(mbar_ptr, SCHED_SLOT_BYTES, lane_idx)
        clc_response_ptr = self._sched_smem[None, self._pipeline_state.index].iterator
        with cute.arch.elect_one():
            cute.arch.issue_clc_query(mbar_ptr, clc_response_ptr, multicast=True, loc=loc, ip=ip)

    @cute.jit
    def throttle_producer_commit(
        self, is_producer_warp: bool | Boolean = True, *, loc=None, ip=None
    ) -> None:
        """Called once per work tile by the main load warp (CTA 0 of the cluster only),
        before it starts issuing the tile's loads. Signals the scheduler warp that one
        more multicast CLC query may be issued."""
        if const_expr(self._throttle_barrier is not None):
            if is_producer_warp:
                self._throttle_barrier.arrive()

    @cute.jit
    def cancel_pending_tail(self, *, loc=None, ip=None) -> None:
        """Drain the pending padding tail at retirement — gated and observed.

        Three invariants, each of which the original spray-and-pray drain
        (afe2ef3) violated and each of which was implicated in the July 2026
        silent-corruption / Xid hunt:

        1. PHANTOM GATE (the correctness linchpin). Drain ONLY when this
           cluster retired on a DECODED phantom — a *valid* CLC grant whose
           work index delinearized to padding. Whole preferred blocks are
           granted in order (see GRANT ORDER), so a decoded phantom proves
           every whole block of real work has left the pool. An INVALID
           response proves nothing: clusterlaunchcontrol.try_cancel fails
           SPURIOUSLY under GPU contention long before the pool is empty
           (standalone repro: microbenchmarks/clc_try_cancel.py --contend), and the
           original drain — triggered on such retirements, with a
           budget/baseline read from the invalid response's garbage bidx —
           canceled hundreds of REAL pending clusters (whole trailing
           batches of output silently never computed).
        2. SERIAL-OBSERVED. Each cancel is issued alone, its response waited
           and decoded before the next issue or exit: no CLC state is ever
           in flight at CTA exit (in-flight-at-exit fail-stops with Xid 43),
           and the drain stops at the first failed cancel instead of
           overspraying an empty pool.
        3. PRIVATE MAILBOX. Responses land in a dedicated slot + mbarrier
           right after the response ring (sched_smem_size in GemmSm100), so
           live ring slots and their barriers are never touched.

        GRANT ORDER is not documented; this is what sampling shows. Without
        fallback clusters, grants are monotone (B300, 576M cancels). With
        them, real work CAN still be pending after a phantom: a fallback
        cluster takes part of a block, and the rest stays behind while
        preferred clusters move on to padding (5% of launches on GB300 and
        66% on B200 with 8-CTA clusters). The drain is still safe because it
        cannot reach those leftovers: a preferred cluster was only ever
        granted whole blocks, even when it kept asking while nothing but
        leftovers was pending. In 3M mixed launches (GB300 and B200, idle
        and with a co-tenant process, December 2026) no drain canceled real
        work. Repeat this on a new architecture or driver: microbenchmarks/clc_try_cancel.py
        for the hardware, microbenchmarks/clc_varlen_drain_stress.py for the GEMM.

        WHY SERIAL, NOT A WAITED BURST (B300, 2026-07-09). BF16 benchmarks
        used tile=(128,256), cluster=(2,1), a quiet GPU, fresh compilation,
        and 500-sample medians. Times below are microseconds; ``unsafe`` is
        the original unconditional fire-and-forget spray from afe2ef3:

          varlen shape (L, per-group M, N, K)    unsafe   this serial
          (256, 128, 2048,  512), 49.8% pad      123.75      122.59
          (256, 128, 1024, 1024), gather-A       123.13      120.30
          (256, 256, 1024, 1024), 33.2% pad      146.34      143.31
          (256, 128, 1024, 8192), compute-heavy  769.37      770.45
          (  5,8192, 2048, 8192),  1.2% pad      738.34      740.40

        No drain took 239.9 us on the first shape: the drain is essential.
        Waited fixed-width bursts on that shape took 221.7/203.2/167.0/
        122.2 us for widths 4/8/16/32. Width 32 finally drains fast enough,
        but was 1-1.5% slower than serial on several other tail-heavy shapes.
        The reason is concurrency: many retiring clusters already issue serial
        cancels in parallel, while each serial drainer stops after its first
        failed cancel. A blind burst instead oversprays an empty pool and adds
        CLC async-proxy queue pressure. Do not replace this with a burst based
        only on single-issuer CLC latency.

        Only ``valid`` is decoded from each response. An earlier version also
        decoded the granted coordinate and flagged grants below the
        first-phantom baseline as a monotonicity anomaly (printf + abort the
        drain); dropping that check measured 120.79/119.87/142.27 us on the
        first three shapes, 2.4-2.9% faster than the unsafe spray, and is
        sound iff whole blocks are granted in order. If that is ever in
        doubt, restore that diagnostic first (git history of this function).

        Reproduce with ``python benchmarks/benchmark_clc_varlen_drain.py
        --warmup 50 --rep 500``. See AI/clc_spurious_invalid_investigation.md
        for the correctness investigation."""
        if const_expr(
            self.params.persistence_mode == PersistenceMode.CLC and self.grid_may_exceed_work
        ):
            params = self.params
            cluster_size = params.cluster_shape_mnk[0] * params.cluster_shape_mnk[1]
            grid_total = Int32(Uint32(cute.arch.grid_dim()[0]) // cluster_size)
            # Budget is in PREFERRED-cluster work-id units. Only preferred-shaped
            # clusters drain: GemmSm100 compiles this call out of the fallback
            # branch. Fallback clusters are the ones that can be granted leftover
            # parts of REAL blocks (see GRANT ORDER), and the preferred ones clear
            # the tail anyway.
            # Remaining tail <= total work indices - the phantom index we drew.
            # Zero budget unless this cluster retired on a DECODED phantom:
            # retiring on an invalid response says NOTHING about the pool
            # (try_cancel fails spuriously under contention), and draining then
            # cancels REAL pending clusters — the actual July 2026 corruption.
            budget = cutlass.min(Int32(CLC_DRAIN_MAX_CANCELS), grid_total - self._current_work_idx)
            if self._phantom_retire == 0:
                budget = Int32(0)
            # Private drain slot + mbarrier, laid out right after the response
            # ring in the same reserved allocation (base is 16B-aligned; the
            # ring is 16B/stage, so the slot is 16B-aligned, mbarrier 8B).
            stages = const_expr(cute.size(self._sched_smem, mode=[1]))
            slot_i32s = SCHED_SLOT_BYTES // 4  # sched_smem is an Int32 tensor
            resp_ptr = self._sched_smem[None, 0].iterator + slot_i32s * stages
            mbar_ptr = resp_ptr + slot_i32s
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(mbar_ptr, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()
            phase = Int32(0)
            k = Int32(0)
            while k < budget:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbar_ptr, SCHED_SLOT_BYTES, loc=loc, ip=ip
                    )
                    cute.arch.issue_clc_query(mbar_ptr, resp_ptr, multicast=False, loc=loc, ip=ip)
                cute.arch.sync_warp()
                cute.arch.mbarrier_wait(mbar_ptr, phase, loc=loc, ip=ip)
                phase = phase ^ 1
                valid = _clc_is_canceled(resp_ptr, loc=loc, ip=ip)
                cute.arch.fence_view_async_shared()
                # Order all lanes' reads and async-view fences before the elected lane
                # loops around and overwrites resp_ptr with the next issue_clc_query.
                cute.arch.sync_warp()
                if valid:
                    k = k + 1
                else:
                    k = budget  # pool empty: done

    def initial_work_tile_info(self, *, loc=None, ip=None) -> WorkTileInfo:
        return self._delinearize_work_idx(self._current_work_idx, loc=loc, ip=ip)

    @cute.jit
    def _fetch_next_work_idx(self, *, loc=None, ip=None) -> Int32:
        """should only be called by the scheduler warp"""
        params = self.params
        num_persistent_clusters = Int32(
            Uint32(cute.arch.grid_dim()[2]) // params.cluster_shape_mnk[2]
        )
        if const_expr(params.persistence_mode == PersistenceMode.STATIC):
            return self._current_work_idx + num_persistent_clusters
        elif const_expr(params.persistence_mode == PersistenceMode.DYNAMIC):
            next_work_linear_idx = Int32(0)
            if cute.arch.lane_idx() == 0:
                # If varlen_m, problem_shape_ncluster_mnl[0] is None (exact tile count W is
                # unknown on host), so use atomic_add(1) here; the unique W-th (final)
                # fetcher resets tile_count_semaphore back to 0 in
                # VarlenMTileScheduler._delinearize_work_idx once it learns W.
                if const_expr(params.problem_shape_ncluster_mnl[0] is not None):
                    next_work_linear_idx = num_persistent_clusters + prims.atomicrmw(
                        prims.AtomicOp.INC,
                        params.tile_count_semaphore.llvm_ptr,
                        Int32(
                            params.num_clusters_per_problem_fdd.divisor
                            * params.problem_shape_ncluster_mnl[2]
                            * params.num_split_k
                            - 1
                        ),
                        loc=loc,
                        ip=ip,
                    )
                else:  # varlen_m
                    next_work_linear_idx = num_persistent_clusters + cute.arch.atomic_add(
                        params.tile_count_semaphore,
                        Int32(1),
                        sem="relaxed",
                        scope="gpu",
                        loc=loc,
                        ip=ip,
                    )
            return cute.arch.shuffle_sync(next_work_linear_idx, 0)

    @cute.jit
    def write_work_tile_to_smem(self, work_tile_info: WorkTileInfo, *, loc=None, ip=None):
        params = self.params
        if const_expr(self._sched_smem is not None):
            pipeline_state_producer = self._producer_state()
            self._scheduler_pipeline.producer_acquire(pipeline_state_producer)
            pid_m, pid_n, split_idx, batch_idx = work_tile_info.tile_idx
            sched_data = [
                pid_m,
                pid_n,
                self.get_combined_batch_idx(batch_idx, split_idx),  # get_current_work unpacks
                Int32(work_tile_info.is_valid_tile),
            ]
            lane_idx = cute.arch.lane_idx()
            if lane_idx < cute.size(params.cluster_shape_mnk):
                pipeline_idx = self._pipeline_state.index
                if const_expr(cute.size(params.cluster_shape_mnk) == 1):
                    for i in cutlass.range_constexpr(4):
                        self._sched_smem[i, pipeline_idx] = sched_data[i]
                    self._scheduler_pipeline.producer_commit(self._pipeline_state)
                else:
                    peer_cta_rank_in_cluster = lane_idx
                    # Here we assume that the block idx in cluster is linearized such that
                    # x is the fastest moving direction, followed by y, then z.
                    bidx_in_cluster = peer_cta_rank_in_cluster % params.cluster_shape_mnk[0]
                    bidy_in_cluster = (
                        peer_cta_rank_in_cluster // params.cluster_shape_mnk[0]
                    ) % params.cluster_shape_mnk[1]
                    mbar_ptr = self._scheduler_pipeline.producer_get_barrier(self._pipeline_state)
                    mbarrier_arrive_and_expect_tx_cluster(
                        mbar_ptr, SCHED_SLOT_BYTES, peer_cta_rank_in_cluster
                    )
                    utils.store_shared_remote(
                        (
                            sched_data[0] + bidx_in_cluster,
                            sched_data[1] + bidy_in_cluster,
                            sched_data[2],
                            sched_data[3],
                        ),
                        smem_ptr=self._sched_smem[None, pipeline_idx].iterator,
                        mbar_ptr=mbar_ptr,
                        peer_cta_rank_in_cluster=peer_cta_rank_in_cluster,
                    )

    @cute.jit
    def advance_to_next_work(
        self,
        is_scheduler_warp: bool | Boolean = False,
        *,
        advance_count: int = 1,
        loc=None,
        ip=None,
    ):
        """Called by every consumer warp; only the producer work (fetch/query) is
        gated on is_scheduler_warp, which must be true for exactly one warp in the
        whole cluster (CTA 0's scheduler warp). If calling with
        is_scheduler_warp=True, advance_count must be 1."""
        params = self.params
        self.num_tiles_executed += Int32(advance_count)
        if const_expr(self._pipeline_state is not None and advance_count > 1):
            self._pipeline_state.advance(advance_count - 1)
        if const_expr(params.persistence_mode in [PersistenceMode.STATIC, PersistenceMode.DYNAMIC]):
            # We assume here that advance_count is 1 for scheduler_warp
            if is_scheduler_warp:
                self._current_work_idx = self._fetch_next_work_idx(loc=loc, ip=ip)
                work_tile_info = self._delinearize_work_idx(
                    self._current_work_idx,
                    block_zero_only=True,
                    is_dynamic_fetch=const_expr(params.persistence_mode == PersistenceMode.DYNAMIC),
                    loc=loc,
                    ip=ip,
                )
                self.write_work_tile_to_smem(work_tile_info, loc=loc, ip=ip)
        elif const_expr(params.persistence_mode == PersistenceMode.CLC):
            # We assume here that advance_count is 1 for scheduler_warp
            if is_scheduler_warp:
                if const_expr(self._throttle_barrier is not None):
                    # Throttle: pace queries to tiles actually started by the load warp.
                    # Without this, the multi-stage lookahead lets a cluster issue queries
                    # at CLC-round-trip cadence (~1us) instead of tile cadence,
                    # over-canceling pending clusters and starving other persistent
                    # workers of steals (cutlass's CLCThrottlePipeline serves this purpose
                    # with an mbarrier pipeline). A single named barrier suffices: the
                    # dependency chain (commit k+1 needs fetch k+1 needs query k+1 needs
                    # this sync k) guarantees producer/consumer arrivals strictly
                    # alternate, so at most one credit is ever outstanding. bar.sync also
                    # gives a hardware-scheduled wakeup instead of mbarrier
                    # PHASECHK+NANOSLEEP polling.
                    self._throttle_barrier.arrive_and_wait()
                self._issue_clc_query_multicast(loc=loc, ip=ip)

    def producer_tail(self):
        if const_expr(self._scheduler_pipeline is not None):
            self._scheduler_pipeline.producer_tail(self._producer_state())

    def _fields(self) -> list:
        """The constructor's positional arguments."""
        return [
            self._current_work_idx,
            self.num_tiles_executed,
            self._current_batch_idx,
            self._num_work_idx_before_cur_batch,
            self._cur_batch_num_clusters,
            self._cur_num_clusters_m,
            self._cur_group_inv,
            self._phantom_retire,
            self._sched_smem,
            self._scheduler_pipeline,
            self._pipeline_state,
            self._throttle_barrier,
            self.params,
        ]

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in self._fields():
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        obj_list = []
        for obj, n_items in zip(self._fields(), self._values_pos):
            obj_list.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return self.__class__(*obj_list, loc=self._loc)


class TriangularTileScheduler(TileScheduler):
    """The lower triangle of a square problem, diagonal included, for clusters of FM x FN elements.

    M cluster rows of 1, 2, ..., M clusters (FM == FN, e.g. 128 x 256 per CTA with cluster 2 x 1)
    fold into a dense rectangle: each of the longer rows is completed by a shorter one, rotated
    by 180 degrees. That is (M + 1) // 2 rows of M | 1 clusters, for odd and even M. So
    everything but the unfolding is the dense scheduler.

    In general, row r = 1, 2, ..., M has L(r) = ceil(r * FM / FN) clusters, and some straddle the
    diagonal: the epilogue must drop some of their stores (see gemm_symmetric.py). With
    S = M | 1, rows S - m and m are a pair. Rounding their lengths up separately instead of
    rounding up their sum costs at most one cluster: L(S - m) + L(m) is W = L(S) or W + 1.

    Example: 128 x 192 per CTA, cluster 2 x 1, so FM / FN = 256 / 192 = 4/3. With M = S = 5,
    W = ceil(5 * 4/3) = 7. Letters label cluster rows, digits label columns:

        Lower triangle          Folded rectangle       Leftovers
        A0 A1                   C0 C1 C2 C3 B2 B1 B0   A1
        B0 B1 B2                D0 D1 D2 D3 D4 D5 A0
        C0 C1 C2 C3             E0 E1 E2 E3 E4 E5 E6
        D0 D1 D2 D3 D4 D5
        E0 E1 E2 E3 E4 E5 E6

    D and A need 6 + 2 = 8 slots, so the last cluster of the short row (A1) goes after the
    rectangle. This keeps work IDs dense without padding every pair to W + 1. (If the last
    row is partial, its last cluster or two can lie entirely past the last column.)

    L2 reuse: a strip has one break, where its long rows end at the diagonal and its short rows
    start. Tiles only share data along a row (A) or a column (B), so relabeling the short rows to
    bring other tiles together there doesn't help. The rotation keeps the columns of a strip
    aligned; starting the short rows at column 0 would shift each row by one.

    In an LRU model of L2 (256 x 256 clusters, K = 4096), visiting the short triangle, the square
    below it and the last triangle one after the other loads 12-27% fewer panels for M = 6144 to
    16384. We don't: it needs a decode with three regions, and symmetric GEMMs are compute-bound.
    The fold ran as fast as an order that loads about 20% fewer panels than it (GB300, B200)."""

    @classmethod
    def work_decode_reads_gmem(cls, params: TileScheduler.Params) -> bool:
        return False

    @classmethod
    def to_underlying_arguments(
        cls, args: TileSchedulerArguments, *, loc=None, ip=None
    ) -> TileScheduler.Params:
        assert args.num_split_k == 1, "split_k is not supported by TriangularTileScheduler"
        cluster_m, cluster_n, _ = args.cluster_shape_mnk
        ntile_m, _, num_batch = args.problem_shape_ntile_mnl
        footprint_m = args.cta_tile_shape_mn[0] * cluster_m
        footprint_n = args.cta_tile_shape_mn[1] * cluster_n
        gcd = math.gcd(footprint_m, footprint_n)
        slope = p, q = footprint_m // gcd, footprint_n // gcd
        ncluster_m = Int32(cute.ceil_div(ntile_m, cluster_m))
        # Rows are numbered 1..M, with a fictitious empty row 0 (L(0) = 0).
        # S = M | 1 is M rounded up to odd. Pair rows m and S - m:
        #   M = 5, S = 5: (0, 5), (1, 4), (2, 3)
        #   M = 6, S = 7: (1, 6), (2, 5), (3, 4)
        # _swizzle_cta converts back to 0-based cluster rows only at the end.
        pair_sum = ncluster_m | 1
        num_rows, num_cols = (ncluster_m + 1) // 2, cls._row_len(pair_sum, slope)
        folded = (num_rows * cluster_m, num_cols * cluster_n, num_batch)
        args = replace(args, problem_shape_ntile_mnl=folded, batch_idx_permute=None)
        params = TileScheduler.Params.create(args, loc=loc, ip=ip)
        # For q = 1 both lengths are integral. For q = 2, S is odd, so one of m and S - m
        # is even and its length is integral. Either way, rounding separately gives exactly W,
        # so no leftovers.
        if const_expr(q <= 2):
            return replace(params, fold=FoldParams(slope, pair_sum))

        # Let a = m*p % q and b = S*p % q. The two unrounded row lengths have fractional
        # parts a/q and ((b - a) % q)/q. Rounding separately costs one extra cluster iff both
        # are nonzero and sum to <= 1: 0 < a < b, or any a > 0 if b == 0 (sum exactly 1).
        # Thus 1 <= a <= (S*p - 1) % q. Since p and q are coprime, each a occurs once per
        # q short rows, so the upper bound also counts the leftovers per period.
        leftover_per_period = Int32(Uint32(pair_sum * p - 1) % q)

        # Count complete periods now and the tail while packing one period below.
        # Example: p/q = 8/5, S = 13. Only the first offset repeats in the tail:
        #   short row     1  2  3  4  5 | 6
        #   m*p % q       3  1  4  2  0 | 3
        #   leftover      Y  Y  -  Y  - | Y    (3 per period + 1 in the tail = 4)
        num_short_rows = pair_sum // 2
        full_periods, tail = num_short_rows // q, Int32(Uint32(num_short_rows) % q)
        num_leftover = full_periods * leftover_per_period

        # Offset 0 never qualifies (integral length). The remaining offsets 1..q-1 fit in
        # 4 bits each in a uint64 if q = FN / gcd(FM, FN) <= 16, with no limit on p.
        # Insert largest first so the GPU reads offsets [1, 2, 4] from 0x421 low bits first.
        assert q <= 16, "leftover_rows holds a period of at most 16 rows"
        leftover_rows = Uint64(0)
        for m in range(q - 1, 0, -1):
            has_leftover = m * p % q <= leftover_per_period
            packed = (leftover_rows << Uint64(4)) | Uint64(m)
            leftover_rows = cutlass.select_(has_leftover, packed, leftover_rows)
            # Only offsets 1..tail occur in the final partial period.
            num_leftover += Int32(has_leftover & (m <= tail))
        return replace(
            params,
            num_clusters_per_problem_fdd=FastDivmod(num_rows * num_cols + num_leftover),
            fold=FoldParams(
                slope,
                pair_sum,
                FastDivmod(cutlass.max(leftover_per_period, Int32(1))),  # don't divide by 0
                leftover_rows,
            ),
        )

    @staticmethod
    def _row_len(r: Int32, slope: Tuple[int, int]) -> Int32:
        """L(r): number of clusters in row r of the triangle, counting from 1."""
        return Int32(Uint32(r * slope[0] + slope[1] - 1) // slope[1])

    @cute.jit
    def _swizzle_cta(
        self, cluster_id_in_problem: Int32, *, loc=None, ip=None
    ) -> Tuple[Int32, Int32]:
        fold = self.params.fold
        slope = const_expr(fold.slope)
        num_rows, num_cols, _ = self.params.problem_shape_ncluster_mnl
        row, col = TileScheduler._swizzle_cta(self, cluster_id_in_problem, loc=loc, ip=ip)
        r = row + fold.pair_sum // 2 + 1  # the longer row of the pair
        if const_expr(fold.leftover_rows is not None):
            leftover_id = cluster_id_in_problem - num_rows * num_cols
            is_leftover = leftover_id >= 0
            # Divide by leftovers per period, then look up the i-th offset within that period.
            # In the 0x421 example, leftover ID 3 gives (period, i) = (1, 0): row 1*5 + 1 = 6.
            period, i = divmod(leftover_id, fold.leftover_fdd)
            # & 15: i is garbage if this isn't a leftover cluster
            m = Int32((fold.leftover_rows >> Uint64(4 * (i & 15))) & 15)
            r = cutlass.select_(is_leftover, period * slope[1] + m, r)
        row_len = self._row_len(r, slope)
        if const_expr(fold.leftover_rows is not None):
            # A leftover is always the last cluster of its short row, so it never rotates.
            col = cutlass.select_(is_leftover, row_len - 1, col)
        rotated = col >= row_len  # past the diagonal: part of the shorter row
        return (
            cutlass.select_(rotated, fold.pair_sum - r, r) - 1,
            cutlass.select_(rotated, num_cols - 1 - col, col),
        )


@dataclass
class VarlenMTileSchedulerArguments:
    problem_shape_ntile_mnl: cute.Shape
    total_m: Int32
    cu_seqlens_m: cute.Tensor
    raster_order: cutlass.Constexpr[RasterOrderOption]
    group_size: Int32
    tile_shape_mn: cutlass.Constexpr[cute.Shape]
    cluster_shape_mnk: cutlass.Constexpr[cute.Shape]
    tile_count_semaphore: Optional[cute.Pointer] = None
    batch_idx_permute: Optional[cute.Tensor] = None
    persistence_mode: cutlass.Constexpr[PersistenceMode] = PersistenceMode.NONE
    num_split_k: cutlass.Constexpr[int] = 1


class VarlenMTileScheduler(TileScheduler):
    grid_may_exceed_work: bool = True

    @dataclass
    class Params:
        problem_shape_ncluster_mnl: cute.Shape
        total_m: Int32
        cu_seqlens_m: cute.Tensor
        raster_order: cutlass.Constexpr[RasterOrder]
        group_size: Int32
        group_size_fdd: Optional[FastDivmod]
        group_size_tail_fdd: Optional[FastDivmod]
        num_groups_regular: Optional[Int32]  # None if the fast dimension is M (per batch)
        num_clusters_in_group_fdd: Optional[FastDivmod]  # None if the slow dimension is M
        tile_shape_mn: cutlass.Constexpr[cute.Shape]
        tile_count_semaphore: Optional[cute.Pointer]
        batch_idx_permute: Optional[cute.Tensor]
        cluster_shape_mnk: cutlass.Constexpr[cute.Shape]
        persistence_mode: cutlass.Constexpr[PersistenceMode]
        num_split_k: cutlass.Constexpr[int] = 1

        @staticmethod
        @cute.jit
        def create(
            args: "VarlenMTileSchedulerArguments", *, loc=None, ip=None
        ) -> "VarlenMTileScheduler.Params":
            # problem_shape_ntile_mnl[0] will be None for VarlenM
            problem_shape_ntile_mn = cute.select(args.problem_shape_ntile_mnl, mode=[0, 1])
            problem_shape_ncluster_mn = (
                None,
                cute.ceil_div(problem_shape_ntile_mn[1], args.cluster_shape_mnk[1]),
            )
            problem_shape_ncluster_mnl = problem_shape_ncluster_mn + (
                args.problem_shape_ntile_mnl[2],
            )
            # Keep raster_order compile-time Constexpr so FastDivmod fields specialize cleanly:
            # Heuristic picks AlongN because ncluster_n is statically host-known.
            raster_order = const_expr(
                RasterOrder.AlongM
                if args.raster_order == RasterOrderOption.AlongM
                else RasterOrder.AlongN
            )
            ncluster_fast = problem_shape_ncluster_mn[
                0 if raster_order == RasterOrder.AlongM else 1
            ]
            ncluster_slow = problem_shape_ncluster_mn[
                1 if raster_order == RasterOrder.AlongM else 0
            ]
            if const_expr(ncluster_fast is not None):
                group_size = min(args.group_size, ncluster_fast)
                group_size_tail = ncluster_fast % group_size
            else:
                group_size, group_size_tail = args.group_size, None
            num_clusters_in_group = None
            if const_expr(ncluster_slow is not None):
                num_clusters_in_group = group_size * ncluster_slow
            if const_expr(args.persistence_mode == PersistenceMode.DYNAMIC):
                assert args.tile_count_semaphore is not None
            return VarlenMTileScheduler.Params(
                problem_shape_ncluster_mnl,
                args.total_m,
                args.cu_seqlens_m,
                raster_order,
                group_size,
                FastDivmod(group_size) if ncluster_fast is not None else None,
                # Don't divide by 0
                FastDivmod(group_size_tail if group_size_tail > 0 else 1)
                if group_size_tail is not None
                else None,
                ncluster_fast // group_size if ncluster_fast is not None else None,
                FastDivmod(num_clusters_in_group) if num_clusters_in_group is not None else None,
                args.tile_shape_mn,
                args.tile_count_semaphore
                if const_expr(args.persistence_mode == PersistenceMode.DYNAMIC)
                else None,
                args.batch_idx_permute,
                args.cluster_shape_mnk,
                args.persistence_mode,
                args.num_split_k,
            )

    @classmethod
    def work_decode_reads_gmem(cls, params: Params) -> bool:
        # Always scans cu_seqlens_m from global memory.
        return True

    # called by host
    @staticmethod
    def get_grid_shape(
        params: Params,
        max_active_clusters: Int32,
        *,
        loc=None,
        ip=None,
    ) -> Tuple[Int32, Int32, Int32]:
        cluster_rows = params.tile_shape_mn[0] * params.cluster_shape_mnk[0]
        num_batch = params.problem_shape_ncluster_mnl[2]
        # Tight upper bound on sum(ceil(len_i / cluster_rows)) given only (total_m, L):
        # achieved by adversarial lengths ≡ 1 (mod cluster_rows), so no smaller grid is safe
        # without per-batch seqlens (a too-small grid = tiles with no work index =
        # wrong results under CLC). cancel_pending_tail makes the padding slots cheap.
        # 64-bit numerator: at cluster_rows=512 (cluster_M=4, cta tile_m=128),
        # 2^22 one-row sequences give total_m + L*(cluster_rows-1) = 2^31, which wraps
        # Int32 negative even though the true cluster count (2^22) fits easily.
        total_clusters_m_max = (
            Int64(params.total_m) + Int64(num_batch) * (cluster_rows - 1)
        ) // cluster_rows
        total_clusters_max = Int32(
            total_clusters_m_max
            * Int64(params.problem_shape_ncluster_mnl[1])
            * Int64(params.num_split_k)
        )
        return cta_grid_shape(params, total_clusters_max, 1, max_active_clusters)

    @cute.jit
    def _swizzle_cta(
        self,
        cluster_id_in_problem: Int32,
        num_clusters_m: Int32,
        group_inv: Uint32,
        *,
        loc=None,
        ip=None,
    ) -> Tuple[Int32, Int32]:
        """CTA swizzle to promote L2 data reuse. AlongN (the default) is straight-line."""
        params = self.params
        if const_expr(params.raster_order == RasterOrder.AlongN):
            # The divisor depends on the batch, so the scan caches its reciprocal
            # inv = floor((2^32 - 1) / d). mulhi(n, inv) is q or q - 1 for any n < 2^32.
            num_clusters_in_group = params.group_size * num_clusters_m
            group_id = Int32(cute.arch.mul_hi(Uint32(cluster_id_in_problem), group_inv))
            id_in_group = cluster_id_in_problem - group_id * num_clusters_in_group
            low = id_in_group >= num_clusters_in_group
            group_id = utils.add_if(low, group_id, 1)
            id_in_group = utils.add_if(low, id_in_group, -num_clusters_in_group)
            width_fdd = FastDivmod.select(  # the last group may be narrower
                group_id < params.num_groups_regular,
                params.group_size_fdd,
                params.group_size_tail_fdd,
            )
            cid_slow, cid_fast_in_group = divmod(id_in_group, width_fdd)
            ncluster_slow = num_clusters_m
        else:
            group_id, id_in_group = divmod(cluster_id_in_problem, params.num_clusters_in_group_fdd)
            width = cutlass.min(params.group_size, num_clusters_m - group_id * params.group_size)
            cid_slow = Int32(Uint32(id_in_group) // Uint32(width))
            cid_fast_in_group = id_in_group - cid_slow * width
            ncluster_slow = params.problem_shape_ncluster_mnl[1]
        cid_slow = cutlass.select_(  # serpentine order
            (group_id & 1) == 1, ncluster_slow - 1 - cid_slow, cid_slow
        )
        cid_fast = group_id * params.group_size + cid_fast_in_group
        if const_expr(params.raster_order == RasterOrder.AlongN):
            return cid_slow, cid_fast
        return cid_fast, cid_slow

    @cute.jit
    def _get_num_clusters_m(
        self, lane: Int32, batch_start: Int32, cluster_rows: cutlass.Constexpr[int]
    ) -> Int32:
        """Each lane's number of M clusters, for the batches from batch_start on."""
        num_batch = self.params.problem_shape_ncluster_mnl[2]
        if const_expr(self.params.batch_idx_permute is None):
            # Lanes past the end clamp to the last offset, and the last lane shuffles from
            # itself, so both see seqlen == 0 without any predicate.
            batch_idx = cutlass.min(lane + batch_start, num_batch)
            cur_cu_seqlen = self.params.cu_seqlens_m[batch_idx]
            seqlen = cute.arch.shuffle_sync_down(cur_cu_seqlen, offset=1) - cur_cu_seqlen
        else:
            step_idx = lane + batch_start
            seqlen = Int32(0)
            if step_idx < num_batch:
                b = self.params.batch_idx_permute[step_idx]
                seqlen = self.params.cu_seqlens_m[b + 1] - self.params.cu_seqlens_m[b]
        return Int32((Uint32(seqlen) + (cluster_rows - 1)) // cluster_rows)  # unsigned: a shift

    @cute.jit
    def _delinearize_work_idx(
        self,
        work_idx: Int32,
        bidz: Optional[Int32] = None,  # unused: the batch comes from the cu_seqlens scan
        is_valid: Optional[Boolean] = None,
        offset_mn: Optional[Tuple[Int32, Int32]] = None,
        *,
        block_zero_only: bool = False,
        is_dynamic_fetch: cutlass.Constexpr[bool] = False,
        loc=None,
        ip=None,
    ) -> WorkTileInfo:
        params = self.params
        lane_idx = cute.arch.lane_idx()
        num_batch = params.problem_shape_ncluster_mnl[2]
        cluster_rows = params.tile_shape_mn[0] * params.cluster_shape_mnk[0]
        batch_idx = self._current_batch_idx
        # The split varies fastest, so sibling splits of an output tile are adjacent.
        next_tile_idx, split_idx = self._unpack_split(work_idx)
        problems_end_tile = self._num_work_idx_before_cur_batch
        # Pre-init: assigned under a dynamic `if` below, but read outside it (DSL
        # scoping requires the outer definition).
        num_work_idx_before_cur_batch = self._num_work_idx_before_cur_batch
        cur_batch_num_clusters = self._cur_batch_num_clusters
        num_clusters_m = self._cur_num_clusters_m
        group_inv = self._cur_group_inv
        num_clusters_cumulative, clusters_in_problems = Int32(0), Int32(0)
        num_clusters_before = Int32(0)
        if const_expr(is_valid is None):
            is_valid = True  # so far: the scan finds out
        # Fast path: the work index lands in the batch resolved by the previous call
        # (cached window), so skip the warp-cooperative cu_seqlens window scan below.
        # The scan is a long serial dependence chain — gmem cu_seqlens load, warp
        # prefix-sum, ballot, shuffles — and without the cache it re-ran on EVERY
        # fetch (the loop condition seeds from the batch START, which is always
        # <= next_tile_idx). This exists for CLC: under the static scheduler,
        # work_idx is a register recurrence (idx += stride) known a full tile in
        # advance, so the SASS scheduler overlaps the chain with the loop body's
        # stalls (~140 cy/tile exposed, measured); a CLC steal doesn't exist until
        # the response mbarrier is consumed + fence.proxy.async, so nothing can be
        # hoisted and every warp ate the chain at its fetch site (~800-1100
        # cy/steal), a per-tile bubble in the tcgen05 issue stream that cost ~3-9%
        # e2e on mainloop-bound varlen shapes. With the cache, a steal within the
        # current batch decodes as cheaply as the dense scheduler; the scan only
        # runs when the batch actually changes.
        # One unsigned compare: an index before the batch wraps to a huge offset.
        need_scan = Uint32(next_tile_idx - num_work_idx_before_cur_batch) >= Uint32(
            cur_batch_num_clusters
        )
        if is_valid:
            if need_scan:
                # CLC does not document its grant order, so a work id can go backwards.
                # Don't resume a forward-only batch scan past it.
                if next_tile_idx < problems_end_tile:
                    batch_idx = Int32(0)
                    problems_end_tile = Int32(0)
                while problems_end_tile <= next_tile_idx:
                    num_clusters_m = self._get_num_clusters_m(
                        lane_idx, batch_start=batch_idx, cluster_rows=cluster_rows
                    )
                    num_clusters = num_clusters_m * params.problem_shape_ncluster_mnl[1]
                    num_clusters_cumulative = utils.warp_prefix_sum(num_clusters)
                    num_clusters_before = num_clusters_cumulative - num_clusters
                    # Total number of clusters for the next 31 problems, same for all lanes
                    clusters_in_problems = cute.arch.shuffle_sync(
                        num_clusters_cumulative, cute.arch.WARP_SIZE - 1
                    )
                    problems_end_tile += clusters_in_problems
                    step_stride = const_expr(
                        cute.arch.WARP_SIZE - 1
                        if params.batch_idx_permute is None
                        else cute.arch.WARP_SIZE
                    )
                    if problems_end_tile <= next_tile_idx:
                        batch_idx += step_stride
                    if batch_idx >= num_batch:
                        if const_expr(is_dynamic_fetch):
                            # problems_end_tile is the exact total cluster count T across all
                            # num_batch groups, so total_work == W. Across the whole grid,
                            # exactly W dynamic fetches happen (max(W - P, 0) valid +
                            # min(W, P) terminating), so the unique cluster receiving
                            # work_idx == W + P - 1 is strictly the final atomic_add(sem, 1).
                            total_work = problems_end_tile * params.num_split_k
                            num_persistent_clusters = Int32(
                                Uint32(cute.arch.grid_dim()[2]) // params.cluster_shape_mnk[2]
                            )
                            if (
                                work_idx == total_work + num_persistent_clusters - 1
                                and lane_idx == 0
                            ):
                                cute.arch.atomic_exch(
                                    params.tile_count_semaphore,
                                    Int32(0),
                                    sem="relaxed",
                                    scope="gpu",
                                    loc=loc,
                                    ip=ip,
                                )
                        batch_idx = Int32(num_batch)
                        problems_end_tile = next_tile_idx + 1
                if batch_idx < num_batch:
                    problems_start_tile = problems_end_tile - clusters_in_problems
                    # The next problem to process is the first one that does not have
                    # ending tile position that is greater than or equal to tile index.
                    batch_idx_in_problems = cute.arch.popc(
                        cute.arch.vote_ballot_sync(
                            problems_start_tile + num_clusters_cumulative <= next_tile_idx
                        )
                    )
                    batch_idx += batch_idx_in_problems
                    num_clusters_m = cute.arch.shuffle_sync(num_clusters_m, batch_idx_in_problems)
                    num_work_idx_before_cur_batch = problems_start_tile + cute.arch.shuffle_sync(
                        num_clusters_before, batch_idx_in_problems
                    )
                    cur_batch_num_clusters = num_clusters_m * params.problem_shape_ncluster_mnl[1]
                    if const_expr(params.raster_order == RasterOrder.AlongN):
                        group_inv = Uint32(0xFFFFFFFF) // Uint32(params.group_size * num_clusters_m)
        else:
            batch_idx = Int32(num_batch)

        is_valid = batch_idx < num_batch
        if const_expr(params.persistence_mode == PersistenceMode.NONE):
            is_valid &= self.num_tiles_executed == 0
        cid_m, cid_n = Int32(0), Int32(0)
        # Nobody uses the coordinates of an invalid tile, so pure arithmetic needs no branch.
        # AlongM divides by a batch-dependent width, undefined for an invalid index.
        if is_valid or const_expr(params.raster_order == RasterOrder.AlongN):
            cluster_id_in_problem = next_tile_idx - num_work_idx_before_cur_batch
            cid_m, cid_n = self._swizzle_cta(
                cluster_id_in_problem, num_clusters_m, group_inv, loc=loc, ip=ip
            )
        pid_m, pid_n = self._cluster_id_to_cta_id(
            cid_m, cid_n, offset_mn, block_zero_only=block_zero_only, loc=loc, ip=ip
        )
        out_batch_idx = batch_idx
        if const_expr(params.batch_idx_permute is not None):
            out_batch_idx = params.batch_idx_permute[batch_idx] if is_valid else Int32(num_batch)
        tile_coord_mnkl = (pid_m, pid_n, split_idx, out_batch_idx)
        self._current_batch_idx = batch_idx
        self._num_work_idx_before_cur_batch = num_work_idx_before_cur_batch
        self._cur_batch_num_clusters = cur_batch_num_clusters
        self._cur_num_clusters_m = num_clusters_m
        self._cur_group_inv = group_inv
        return WorkTileInfo(tile_coord_mnkl, is_valid)
