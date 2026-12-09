# Copyright (c) 2026, QuACK team.
"""What DispatchRunner.prepare launches (DispatchPrepare): the routing and the pull list, built on the device from the
top-k in one launch. In order: this rank's top-k into every rank's gathered buffer, the per-launch resets (the
flags), an NVLink barrier that also orders the token rows published before it, the
routing (cu, s_scatter, s_reverse: rows packed per local expert in (source rank, token, k) order) and the pull list,
as phases over co-resident CTAs separated by grid syncs. The pull list is
the rows the pull moves, in the GEMM's block order. A block is the gated unit of the ragged dim: the swap-AB
GEMM's even-split N block of one expert (quack varlen_n_block_rows; block_rows = its tile N) or the grouped-M
GEMM's fixed tile_M block (ragged_dim "m"). Blocks come in the GEMM's plain expert-grouped order
(VarlenMTileScheduler over a one-tile fixed dim). A row is owned by its token's local reader with the smallest row
(the token's first use in pull order), found from s_scatter (row -> global slot) and s_reverse (slot -> row) over
the token's K slots. Count: owned rows and readers per block (counts2[0 | 1, e * ncols + block]);
scatter: each block's entries at the earlier blocks' counts, as PullListArguments."""

from typing import NamedTuple, Optional

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64
from quack.cute_dsl_utils import mlir_namedtuple
from quack.distributed.ptx import red_add_release_sys_s32_at, st_weak_global_4xu32_at
from quack.distributed.utils import fake_sym_tensor
from quack.gemm_tvm_ffi_utils import varlen_n_block_atoms
from quack.tile_scheduler import (
    PersistenceMode,
    RasterOrderOption,
    VarlenMTileScheduler,
    VarlenMTileSchedulerArguments,
)
from quack.utils import warp_prefix_sum
from quack.varlen_utils import VARLEN_N_GRANULE, varlen_n_block_rows

GROUP_THREADS = 128  # threads per CTA = tokens per routing group
NUM_WARPS = GROUP_THREADS // 32


@mlir_namedtuple
class PullListArguments(NamedTuple):
    """The pull list as one kernel argument: what pull_rows reads (the GEMM's transfer warps)."""

    # (n_entries,) int64 absolute address of each entry's row in its source rank's x buffer
    src_address: cute.Tensor
    gate_ptr: cute.Tensor  # (n_entries + 1,) int32 CSR into gates / dst_row
    # (n_readers,) int32 each reader's gate: its block's flat flags[e, block] offset, bumped once the row has landed
    gates: cute.Tensor
    num_entries: cute.Tensor  # (1,) int32 the list's length (the arrays are sized to their bounds)
    # (n_readers,) int32 each reader's expert-packed row of the token operand (the store target)
    dst_row: cute.Tensor
    # (n_entries,) int64 the entry's scale row (block-scaled rows)
    src_sf_address: Optional[cute.Tensor] = None
    # (n_readers,) int32 each reader's SF row (block slot * atom rows + row)
    dst_sf_row: Optional[cute.Tensor] = None


@mlir_namedtuple
class ExchangeArguments(NamedTuple):
    """The symmetric buffers: this rank's view, and as `_base` (world_size,) int64 the buffer's address on every
    rank."""

    topk_g: cute.Tensor  # (world_size * T * K,) int32 every rank's top-k, rank-major
    topk_g_base: cute.Tensor
    signal: cute.Tensor  # (1,) int32 the barrier's arrivals, monotonic
    signal_base: cute.Tensor
    peer_base: cute.Tensor  # the token rows x
    peer_sf_base: Optional[cute.Tensor] = None  # the scale rows x_sf (block-scaled rows)


@mlir_namedtuple
class RoutingArguments(NamedTuple):
    """The routing (cu, s_scatter: what the GEMM and combine read) and the launch's working buffers."""

    cu: cute.Tensor  # (E + 1,) int32 the local experts' row offsets
    # (max_rows,) int32 row -> global slot ((source rank, token, k) flattened)
    s_scatter: cute.Tensor
    s_reverse: cute.Tensor  # (world_size * T * K,) int32 slot -> row
    counts: cute.Tensor  # (E, groups) int32 each routing group's slots per local expert
    counts2: cute.Tensor  # (2, E * ncols) int32 each block's owned rows / readers
    grid_counter: cute.Tensor  # (1,) int32 the grid syncs' arrivals, monotonic
    launches: cute.Tensor  # (1,) int32 launches so far, this one included


def fake_pull_list_arguments(sf=False):
    """PullListArguments of fake tensors for cute.compile (the arrays' lengths vary per routing)."""
    return PullListArguments(
        src_address=fake_sym_tensor(Int64),
        gate_ptr=fake_sym_tensor(Int32),
        gates=fake_sym_tensor(Int32),
        num_entries=fake_sym_tensor(Int32),
        dst_row=fake_sym_tensor(Int32),
        src_sf_address=fake_sym_tensor(Int64) if sf else None,
        dst_sf_row=fake_sym_tensor(Int32) if sf else None,
    )


class BlockDecoder(VarlenMTileScheduler):
    """Work index -> (expert, block), decoded by the calling CTA (persistence NONE: no scheduler warp)."""

    @cute.jit
    def block_at(self, work_idx: Int32):
        return self._delinearize_work_idx(work_idx)

    @property
    def num_blocks(self):
        """Blocks of the expert last decoded."""
        return self._cur_num_clusters_m


# --- CTA and grid primitives -----------------------------------------------------------------------------------------


def thread_coords():
    """(cta, num_ctas, tid, warp, lane) of the calling thread; num_ctas = the count the grid syncs on."""
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    num_ctas, _, _ = cute.arch.grid_dim()
    return cta, num_ctas, tid, tid // 32, tid % 32


@cute.jit
def cta_sum(
    val: Int32, scratch: cute.Tensor, warp: Int32, lane: Int32, num_warps: cutlass.Constexpr[int]
) -> Int32:
    """Sum of val over the CTA, returned to every thread; scratch = (num_warps,) int32 smem."""
    for i in cutlass.range_constexpr(5):
        val = val + cute.arch.shuffle_sync_bfly(val, offset=1 << i)
    if lane == Int32(0):
        scratch[warp] = val
    cute.arch.sync_threads()
    total = Int32(0)
    for w in cutlass.range_constexpr(num_warps):
        total = total + scratch[w]
    cute.arch.sync_threads()
    return total


@cute.jit
def cta_exclusive_scan(
    val: Int32, scratch: cute.Tensor, warp: Int32, lane: Int32, num_warps: cutlass.Constexpr[int]
) -> Int32:
    """Exclusive prefix sum of val over the CTA in thread order."""
    inclusive = warp_prefix_sum(val, lane)
    if lane == Int32(31):
        scratch[warp] = inclusive
    cute.arch.sync_threads()
    before = Int32(0)
    for w in cutlass.range_constexpr(num_warps):
        if Int32(w) < warp:
            before = before + scratch[w]
    cute.arch.sync_threads()
    return before + inclusive - val


@cute.jit
def grid_sync(counter: cute.Tensor):
    """Every CTA past this point only once every CTA has arrived (the grid is co-resident). The counter is
    monotonic, one arrive per CTA per sync, so the target is its next multiple of num_ctas: no reset."""
    _, num_ctas, tid, _, _ = thread_coords()
    cute.arch.sync_threads()
    if tid == Int32(0):
        cute.arch.fence_acq_rel_gpu()
        old = cute.arch.atomic_add(counter.iterator, Int32(1), sem="acq_rel", scope="gpu")
        target = (old // num_ctas + Int32(1)) * num_ctas
        while cute.arch.load(counter.iterator, Int32, sem="acquire", scope="gpu") < target:
            pass
    cute.arch.sync_threads()


@cute.jit
def slot_rank(masks: cute.Tensor, e: Int32, lane: Int32, warp: Int32) -> Int32:
    """Rank of this lane's token among the group's tokens of expert e (group_slot_masks' masks)."""
    r = cute.arch.popc(masks[e * Int32(NUM_WARPS) + warp] & ((Int32(1) << lane) - Int32(1)))
    for w in cutlass.range_constexpr(NUM_WARPS):
        if Int32(w) < warp:
            r = r + cute.arch.popc(masks[e * Int32(NUM_WARPS) + Int32(w)])
    return r


@cute.jit
def block_rows_of(
    cu: cute.Tensor,
    expert: Int32,
    block_rows: cutlass.Constexpr[int],
    ragged_dim: cutlass.Constexpr[str],
) -> Int32:
    """Rows of one of the expert's gated blocks: ragged_dim "n" = the swap-AB GEMM's even-split N block (quack
    varlen_n_block_rows; block_rows = its tile N), "m" = the grouped-M GEMM's fixed tile_M."""
    b = Int32(block_rows)
    if cutlass.const_expr(ragged_dim == "n"):
        b = varlen_n_block_rows(cu[expert + 1] - cu[expert], block_rows, VARLEN_N_GRANULE)
    return b


def block_scheduler_args(s_scatter, cu, block_rows):
    """The GEMM's block order over a one-tile fixed dim, decoded by the scatter CTAs (BlockDecoder): the plain
    expert-grouped order over the even-split N blocks (varlen_dim 1); s_scatter's length bounds the rows."""
    return BlockDecoder.to_underlying_arguments(
        VarlenMTileSchedulerArguments(
            problem_shape_ntile_mnl=(1, None, cute.size(cu) - 1),
            total_m=cute.size(s_scatter),
            cu_seqlens_m=cu,
            raster_order=RasterOrderOption.AlongN,
            group_size=1,
            tile_shape_mn=(1, block_rows),
            cluster_shape_mnk=(1, 1, 1),
            persistence_mode=PersistenceMode.NONE,
            varlen_dim=1,
        )
    )


# --- the launch: the exchange and the resets, then the phases in kernel()'s order ------------------------------------


class DispatchPrepare:
    """The one launch: num_ctas CTAs of GROUP_THREADS threads, all co-resident (the grid syncs); the phases are
    grid-stride sweeps, so the count is a throughput choice (the SM count: the kernel runs alone on the stream).
    row_bytes / sf_row_bytes = one token row's bytes and its scale row's (block-scaled rows; 0: no scales);
    block_rows, ragged_dim = the GEMM's gated blocks (block_rows_of)."""

    def __init__(
        self,
        rank,
        world_size,
        topk_k,
        num_experts,
        block_rows,
        num_ctas,
        row_bytes,
        sf_row_bytes=0,
        ragged_dim="n",
    ):
        self.rank, self.world_size = rank, world_size
        self.topk_k, self.num_experts = topk_k, num_experts
        self.block_rows, self.ragged_dim, self.num_ctas = block_rows, ragged_dim, num_ctas
        self.row_bytes, self.sf_row_bytes = row_bytes, sf_row_bytes
        # SF rows one block slot owns: the GEMM's SF window in whole 128-row atoms (0: no scales)
        self.sf_atom_rows = varlen_n_block_atoms(block_rows) * 128 if sf_row_bytes else 0
        self.smem_bytes = 4 * (NUM_WARPS + num_experts * NUM_WARPS + 2 * (num_experts + 1)) + 256

    @cute.jit
    def __call__(
        self,
        topk: cute.Tensor,
        exchange: ExchangeArguments,
        routing: RoutingArguments,
        flags: cute.Tensor,
        pull_list: PullListArguments,
        stream,
    ):
        sched = block_scheduler_args(routing.s_scatter, routing.cu, self.block_rows)
        self.kernel(sched, topk, exchange, routing, flags, pull_list).launch(
            grid=[self.num_ctas, 1, 1],
            block=[GROUP_THREADS, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        sched_params,
        topk: cute.Tensor,
        exchange: ExchangeArguments,
        routing: RoutingArguments,
        flags: cute.Tensor,
        pull_list: PullListArguments,
    ):
        E = self.num_experts
        smem = cutlass.memory.SmemAllocator()
        scratch = smem.allocate_tensor(Int32, cute.make_layout(NUM_WARPS), byte_alignment=16)
        masks = smem.allocate_tensor(Int32, cute.make_layout(E * NUM_WARPS), byte_alignment=16)
        cu_s = smem.allocate_tensor(Int32, cute.make_layout(E + 1), byte_alignment=16)
        before_s = smem.allocate_tensor(Int32, cute.make_layout(E + 1), byte_alignment=16)
        self.publish_topk(topk, exchange.topk_g_base)
        self.reset(routing, flags)
        grid_sync(routing.grid_counter)  # every CTA's stores issued
        self.barrier(exchange, routing.launches)
        self.count(exchange.topk_g, routing.counts, masks)
        grid_sync(routing.grid_counter)
        self.expert_offsets(routing, cu_s)
        self.emit(exchange.topk_g, routing, masks, cu_s, before_s)
        grid_sync(routing.grid_counter)
        self.scatter(sched_params, exchange, routing, flags, pull_list, scratch)

    @cute.jit
    def publish_topk(self, topk: cute.Tensor, topk_g_base: cute.Tensor):
        """This rank's (T * K,) top-k into every rank's gathered buffer at this rank's T * K slots (its own
        included), 4 per store."""
        cta, num_ctas, tid, _, _ = thread_coords()
        rank, world_size = self.rank, self.world_size
        n = Int32(cute.size(topk))
        i = (cta * Int32(GROUP_THREADS) + tid) * Int32(4)
        while i < n:
            for w in cutlass.range_constexpr(world_size):
                st_weak_global_4xu32_at(
                    topk_g_base[w] + Int64(rank * n + i) * Int64(4),
                    topk[i],
                    topk[i + 1],
                    topk[i + 2],
                    topk[i + 3],
                )
            i = i + num_ctas * Int32(GROUP_THREADS * 4)

    @cute.jit
    def reset(self, routing: RoutingArguments, flags: cute.Tensor):
        """The per-launch resets: the dispatch flags and the pull list's block counts (counts2, one column per
        flag); CTA 0 also counts the launch for the barrier."""
        cta, num_ctas, tid, _, _ = thread_coords()
        counts2, launches = routing.counts2, routing.launches
        ncols = Int32(cute.size(flags, mode=[1]))
        n = Int32(cute.size(flags))
        i = cta * Int32(GROUP_THREADS) + tid
        while i < n:
            flags[(i // ncols, i % ncols)] = Int32(0)
            counts2[0, i] = Int32(0)
            counts2[1, i] = Int32(0)
            i = i + num_ctas * Int32(GROUP_THREADS)
        if (cta == Int32(0)) & (tid == Int32(0)):
            launches[0] = launches[0] + Int32(1)

    @cute.jit
    def barrier(self, exchange: ExchangeArguments, launches: cute.Tensor):
        """The NVLink barrier, after the launch's first grid sync, on warp 0 of every CTA: CTA 0 arrives on every
        rank's word (release, system scope), every CTA waits on its own rank's word (acquire). The word is
        monotonic, world_size arrivals per launch, so the target is world_size x the launches so far (reset)."""
        cta, _, _, warp, lane = thread_coords()
        world_size = self.world_size
        signal, signal_base = exchange.signal, exchange.signal_base
        if warp == Int32(0):
            cute.arch.fence_acq_rel_sys()
            target = Int32(world_size) * cute.arch.load(
                launches.iterator, Int32, sem="relaxed", scope="gpu"
            )
            if (cta == Int32(0)) & (lane < Int32(world_size)):
                red_add_release_sys_s32_at(signal_base[lane], Int32(1))
            cute.arch.sync_warp()
            if lane == Int32(0):
                while cute.arch.load(signal.iterator, Int32, sem="acquire", scope="sys") < target:
                    pass
            cute.arch.sync_warp()
        cute.arch.sync_threads()

    # --- the routing: groups of GROUP_THREADS tokens, one token (K slots) per thread ---------------------------------

    @cute.jit
    def group_slot_masks(
        self, topk_g: cute.Tensor, group: Int32, masks: cute.Tensor, local: cute.Tensor
    ) -> Int32:
        """Thread tid's token (group * GROUP_THREADS + tid): local[k] = its slot k's local expert, returned = the
        bitmask of the slots destined to this rank; masks[(e, warp)] (smem, E * NUM_WARPS words) = the group's
        tokens of expert e, one bit per lane, so a slot's rank among the group's slots of its expert (f order) is
        a popcount."""
        _, _, tid, warp, lane = thread_coords()
        K, E, rank = self.topk_k, self.num_experts, self.rank
        token = group * Int32(GROUP_THREADS) + tid
        valid = token < Int32(cute.size(topk_g)) // Int32(K)
        tc = token
        if not valid:
            tc = Int32(0)  # clamped, unconditional loads
        i = tid
        while i < Int32(E * NUM_WARPS):
            masks[i] = Int32(0)
            i = i + Int32(GROUP_THREADS)
        cute.arch.sync_threads()
        mask = Int32(0)
        for k in cutlass.range_constexpr(K):
            e = topk_g[tc * Int32(K) + Int32(k)] - Int32(rank * E)
            local[k] = e
            if valid & (e >= Int32(0)) & (e < Int32(E)):
                mask = mask | Int32(1 << k)
                cute.arch.atomic_or(
                    masks.iterator + e * Int32(NUM_WARPS) + warp,
                    Int32(1) << lane,
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.sync_threads()
        return mask

    @cute.jit
    def count(self, topk_g: cute.Tensor, counts: cute.Tensor, masks: cute.Tensor):
        """counts[e, group] = the group's slots of local expert e destined to this rank."""
        cta, num_ctas, tid, _, _ = thread_coords()
        K, E = self.topk_k, self.num_experts
        local = cute.make_rmem_tensor(cute.make_layout(K), Int32)
        n_groups = Int32(cute.size(counts, mode=[1]))
        group = cta
        while group < n_groups:
            self.group_slot_masks(topk_g, group, masks, local)
            e = tid
            while e < Int32(E):
                total = Int32(0)
                for w in cutlass.range_constexpr(NUM_WARPS):
                    total = total + cute.arch.popc(masks[e * Int32(NUM_WARPS) + Int32(w)])
                counts[e, group] = total
                e = e + Int32(GROUP_THREADS)
            cute.arch.sync_threads()
            group = group + num_ctas

    @cute.jit
    def expert_group_sums(self, counts: cute.Tensor, upto: Int32, out_s: cute.Tensor):
        """out_s[e] = sum of counts[e, j] over groups j < upto: warp w takes experts w, w + NUM_WARPS, ..., lanes
        over groups; per 32-group pass every expert's load is issued before any is consumed (one round trip)."""
        _, _, _, warp, lane = thread_coords()
        E = self.num_experts
        EPW = (E + NUM_WARPS - 1) // NUM_WARPS
        acc = cute.make_rmem_tensor(cute.make_layout(EPW), Int32)
        for i in cutlass.range_constexpr(EPW):
            acc[i] = Int32(0)
        for p in cutlass.range((upto + Int32(31)) // Int32(32), unroll=1):
            j = p * Int32(32) + lane
            v = cute.make_rmem_tensor(cute.make_layout(EPW), Int32)
            for i in cutlass.range_constexpr(EPW):
                e = Int32(i * NUM_WARPS) + warp
                jc, ec = j, e
                if (j >= upto) | (e >= Int32(E)):
                    jc = Int32(0)
                if e >= Int32(E):
                    ec = Int32(0)
                v[i] = counts[ec, jc]  # clamped, unconditional: the loads overlap
            for i in cutlass.range_constexpr(EPW):
                e = Int32(i * NUM_WARPS) + warp
                if (j < upto) & (e < Int32(E)):
                    acc[i] = acc[i] + v[i]
        for i in cutlass.range_constexpr(EPW):
            e = Int32(i * NUM_WARPS) + warp
            total = acc[i]
            for s in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
            if (lane == Int32(0)) & (e < Int32(E)):
                out_s[e] = total

    @cute.jit
    def expert_offsets(self, routing: RoutingArguments, cu_s: cute.Tensor):
        """cu_s (E + 1,) smem in every CTA = the local experts' row offsets (cu_s[E] = total rows); CTA 0 writes
        them out as cu."""
        cta, _, tid, warp, lane = thread_coords()
        E = self.num_experts
        counts, cu = routing.counts, routing.cu
        n_groups = Int32(cute.size(counts, mode=[1]))
        self.expert_group_sums(counts, n_groups, cu_s)  # per-expert totals
        cute.arch.sync_threads()
        if warp == Int32(0):  # exclusive prefix over experts: warp scan, lanes over experts
            carry = Int32(0)
            for p in cutlass.range_constexpr((E + 1 + 31) // 32):
                e = Int32(p * 32) + lane
                v = Int32(0)
                if e < Int32(E):
                    v = cu_s[e]
                inclusive = warp_prefix_sum(v, lane)
                if e <= Int32(E):
                    cu_s[e] = carry + inclusive - v
                carry = carry + cute.arch.shuffle_sync(inclusive, 31)
        cute.arch.sync_threads()
        if cta == Int32(0):
            e = tid
            while e <= Int32(E):
                cu[e] = cu_s[e]
                e = e + Int32(GROUP_THREADS)

    @cute.jit
    def emit(
        self,
        topk_g: cute.Tensor,
        routing: RoutingArguments,
        masks: cute.Tensor,
        cu_s: cute.Tensor,
        before_s: cute.Tensor,
    ):
        """The routing per group (s_reverse / s_scatter), plus the pull list's per-block counts from the token side: a
        present token's owner row is its lowest local expert's row (owner_test's rule, rows being expert-major),
        so counts2[0, e * ncols + block] += 1 and counts2[1, ...] += its readers for the owner row's block.
        before_s = (E + 1,) smem: the group's per-expert prefixes."""
        cta, num_ctas, tid, warp, lane = thread_coords()
        K, E = self.topk_k, self.num_experts
        block_rows, ragged_dim = self.block_rows, self.ragged_dim
        counts, counts2 = routing.counts, routing.counts2
        s_reverse, s_scatter = routing.s_reverse, routing.s_scatter
        local = cute.make_rmem_tensor(cute.make_layout(K), Int32)
        n_groups = Int32(cute.size(counts, mode=[1]))
        n2 = Int32(cute.size(counts2, mode=[1]))
        ncols = n2 // Int32(E)
        group = cta
        while group < n_groups:
            self.expert_group_sums(
                counts, group, before_s
            )  # prefixes over the groups before this one
            mask = self.group_slot_masks(topk_g, group, masks, local)
            token = group * Int32(GROUP_THREADS) + tid
            e_min, row_min = Int32(0x7FFFFFFF), Int32(0)
            for k in cutlass.range_constexpr(K):
                if ((mask >> k) & Int32(1)) == Int32(1):
                    e_k = local[k]
                    f = token * Int32(K) + Int32(k)
                    row = cu_s[e_k] + before_s[e_k] + slot_rank(masks, e_k, lane, warp)
                    s_reverse[f] = row
                    s_scatter[row] = f
                    if e_k < e_min:
                        e_min, row_min = e_k, row
            # the owner row's block gets this token's owned row and its readers
            if mask != Int32(0):
                b = block_rows_of(cu_s, e_min, block_rows, ragged_dim)
                flag = e_min * ncols + (row_min - cu_s[e_min]) // b
                cute.arch.atomic_add(counts2.iterator + flag, Int32(1), sem="relaxed", scope="gpu")
                cute.arch.atomic_add(
                    counts2.iterator + n2 + flag, cute.arch.popc(mask), sem="relaxed", scope="gpu"
                )
            cute.arch.sync_threads()
            group = group + num_ctas

    # --- the pull list -----------------------------------------------------------------------------------------------

    @cute.jit
    def owner_test(
        self,
        topk_g: cute.Tensor,
        routing: RoutingArguments,
        flags: cute.Tensor,
        expert: Int32,
        block: Int32,
        r: Int32,
        reader_gates: cute.Tensor,
        reader_rows: cute.Tensor,
        reader_sf_rows: Optional[cute.Tensor],
    ):
        """Row r of block (expert, block): (owner, readers, token) = whether it owns its token's pull (it is the
        smallest of the token's local readers' rows), a bitmask over its token's K slots of the local readers, and
        the token's global index (source rank * tokens per rank + token). Out, each (K,) int32 per slot: the
        reader's gate (its block's flat flags[e, block] offset) in reader_gates, its expert-major row in reader_rows
        and (block-scaled rows) its SF row in reader_sf_rows: its block slot (VarlenManager.block_slot_n) *
        sf_atom_rows + its row in the block. Every load unconditional on clamped indices, so two rows' chains issue together."""
        K, E, rank = self.topk_k, self.num_experts, self.rank
        block_rows, ragged_dim, sf_atom_rows = self.block_rows, self.ragged_dim, self.sf_atom_rows
        cu = routing.cu
        s_scatter, s_reverse = routing.s_scatter, routing.s_reverse
        e_start, e_end = cu[expert], cu[expert + 1]
        b = block_rows_of(cu, expert, block_rows, ragged_dim)
        start = e_start + block * b
        row = start + r
        in_block = row < cutlass.min(start + b, e_end)
        row_c = row
        if not in_block:
            row_c = start  # a scheduled block has a first row
        token = s_scatter[row_c] // K
        slot0 = token * K
        first_reader, readers = Int32(0x7FFFFFFF), Int32(0)
        for k in cutlass.range_constexpr(K):
            e = topk_g[slot0 + k] - Int32(rank * E)
            reader_row = s_reverse[slot0 + k]
            mine = (e >= Int32(0)) & (e < Int32(E))
            ec = e
            if not mine:
                ec = Int32(0)
            rb = block_rows_of(cu, ec, block_rows, ragged_dim)
            reader_block = (reader_row - cu[ec]) // rb
            gate = Int32(cute.crd2idx((ec, reader_block), flags.layout))
            reader_gates[k], reader_rows[k] = Int32(0), Int32(0)
            if cutlass.const_expr(sf_atom_rows > 0):
                reader_sf_rows[k] = Int32(0)
            if mine:
                first_reader = cutlass.min(first_reader, reader_row)
                readers = readers | Int32(1 << k)
                reader_gates[k], reader_rows[k] = gate, reader_row
                if cutlass.const_expr(sf_atom_rows > 0):
                    slot = cu[ec] // Int32(block_rows) + ec + reader_block
                    reader_sf_rows[k] = slot * Int32(sf_atom_rows) + (reader_row - cu[ec]) % rb
        owner = in_block & (first_reader == row)
        if not in_block:
            readers, token = Int32(0), Int32(0)
        return owner, readers, token

    @cute.jit
    def scatter(
        self,
        sched_params,
        exchange: ExchangeArguments,
        routing: RoutingArguments,
        flags: cute.Tensor,
        pull_list: PullListArguments,
        scratch: cute.Tensor,
    ):
        """The pull_list:each block's owned rows at (earlier blocks' owned rows + rank among its owners), in row
        order, from counts2; CTA 0 also writes the totals (num_entries, gate_ptr[num_entries] = all readers = the
        GEMM's rows). Block-scaled rows: also each entry's scale-row address and each reader's SF row."""
        cta, num_ctas, tid, warp, lane = thread_coords()
        K, E, sf_atom_rows = self.topk_k, self.num_experts, self.sf_atom_rows
        row_bytes, sf_row_bytes = self.row_bytes, self.sf_row_bytes
        topk_g, peer_base, peer_sf_base = exchange.topk_g, exchange.peer_base, exchange.peer_sf_base
        cu, counts2 = routing.cu, routing.counts2
        tokens_per_rank = Int32(cute.size(topk_g)) // Int32(K * self.world_size)
        PASSES = (self.block_rows + GROUP_THREADS - 1) // GROUP_THREADS
        reader_gates = [cute.make_rmem_tensor(cute.make_layout(K), Int32) for _ in range(PASSES)]
        reader_rows = [cute.make_rmem_tensor(cute.make_layout(K), Int32) for _ in range(PASSES)]
        reader_sf_rows = [None] * PASSES
        if cutlass.const_expr(sf_atom_rows > 0):
            reader_sf_rows = [
                cute.make_rmem_tensor(cute.make_layout(K), Int32) for _ in range(PASSES)
            ]
        n2 = Int32(cute.size(counts2, mode=[1]))
        ncols = n2 // Int32(E)
        if cta == Int32(0):
            owned = Int32(0)
            i = tid
            while i < n2:
                owned = owned + counts2[0, i]
                i = i + Int32(GROUP_THREADS)
            owned = cta_sum(owned, scratch, warp, lane, NUM_WARPS)
            if tid == Int32(0):
                pull_list.num_entries[0] = owned
                pull_list.gate_ptr[owned] = cu[E]
        sched = BlockDecoder.create(sched_params)
        q = cta
        work = sched.block_at(q)
        while work.is_valid_tile:
            expert, block = work.tile_idx[3], work.tile_idx[1]
            # earlier blocks: every block of the earlier experts (unused columns hold 0) + this expert's
            # blocks before this one (the plain expert-grouped order)
            num_blocks = sched.num_blocks
            entry_offset, reader_offset = Int32(0), Int32(0)
            i = tid
            while i < expert * ncols:
                entry_offset = entry_offset + counts2[0, i]
                reader_offset = reader_offset + counts2[1, i]
                i = i + Int32(GROUP_THREADS)
            c = tid
            while c < num_blocks:
                if c < block:
                    entry_offset = entry_offset + counts2[0, expert * ncols + c]
                    reader_offset = reader_offset + counts2[1, expert * ncols + c]
                c = c + Int32(GROUP_THREADS)
            entry_offset = cta_sum(entry_offset, scratch, warp, lane, NUM_WARPS)
            reader_offset = cta_sum(reader_offset, scratch, warp, lane, NUM_WARPS)
            # every pass's owner_test first (static passes, load chains overlapping), then the scans
            tests = []
            for p in cutlass.range_constexpr(PASSES):
                tests.append(
                    self.owner_test(
                        topk_g,
                        routing,
                        flags,
                        expert,
                        block,
                        Int32(p * GROUP_THREADS) + tid,
                        reader_gates[p],
                        reader_rows[p],
                        reader_sf_rows[p],
                    )
                )
            for p in cutlass.range_constexpr(PASSES):
                owner, readers, token = tests[p]
                owned, num_readers = Int32(0), Int32(0)
                if owner:
                    owned, num_readers = Int32(1), cute.arch.popc(readers)
                entry = entry_offset + cta_exclusive_scan(owned, scratch, warp, lane, NUM_WARPS)
                reader = reader_offset + cta_exclusive_scan(
                    num_readers, scratch, warp, lane, NUM_WARPS
                )
                if owner:
                    pull_list.src_address[entry] = peer_base[token // tokens_per_rank] + Int64(
                        token % tokens_per_rank
                    ) * Int64(row_bytes)
                    if cutlass.const_expr(sf_atom_rows > 0):
                        pull_list.src_sf_address[entry] = peer_sf_base[
                            token // tokens_per_rank
                        ] + Int64(token % tokens_per_rank) * Int64(sf_row_bytes)
                    pull_list.gate_ptr[entry] = reader
                    for k in cutlass.range_constexpr(K):
                        if ((readers >> k) & Int32(1)) == Int32(1):
                            pull_list.gates[reader] = reader_gates[p][k]
                            pull_list.dst_row[reader] = reader_rows[p][k]
                            if cutlass.const_expr(sf_atom_rows > 0):
                                pull_list.dst_sf_row[reader] = reader_sf_rows[p][k]
                            reader = reader + Int32(1)
                entry_offset = entry_offset + cta_sum(owned, scratch, warp, lane, NUM_WARPS)
                reader_offset = reader_offset + cta_sum(num_readers, scratch, warp, lane, NUM_WARPS)
            q = q + num_ctas
            work = sched.block_at(q)


def compile_dispatch_prepare(kernel: DispatchPrepare):
    """The launch on the caller's current stream: fn(topk, exchange, routing, flags, pull_list)."""
    sf = kernel.sf_row_bytes > 0
    exchange = ExchangeArguments(
        topk_g=fake_sym_tensor(Int32),
        topk_g_base=fake_sym_tensor(Int64),
        signal=fake_sym_tensor(Int32),
        signal_base=fake_sym_tensor(Int64),
        peer_base=fake_sym_tensor(Int64),
        peer_sf_base=fake_sym_tensor(Int64) if sf else None,
    )
    routing = RoutingArguments(
        cu=fake_sym_tensor(Int32),
        s_scatter=fake_sym_tensor(Int32),
        s_reverse=fake_sym_tensor(Int32),
        counts=fake_sym_tensor(Int32, 2),
        counts2=fake_sym_tensor(Int32, 2),
        grid_counter=fake_sym_tensor(Int32),
        launches=fake_sym_tensor(Int32),
    )
    return cute.compile(
        kernel,
        fake_sym_tensor(Int32),  # topk
        exchange,
        routing,
        fake_sym_tensor(Int32, 2),  # flags
        fake_pull_list_arguments(sf),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
