# Copyright (c) 2026, QuACK team.
"""MoE dispatch as the GEMM's distributed operator (gemm_base.DistOp) on a grouped GEMM whose token operand is packed
per expert along the ragged dim: swap-AB (varlen_n: tokens are the B rows in even-split N blocks) or varlen_m
(tokens are the A rows in fixed tile_M blocks). DispatchPull: transfer warps per CTA run pull_rows
over the pull list (dispatch_prepare.py), landing each pulled row in every reader expert's row of the token operand
and bumping flags[expert, block]; wait_tile spins until flags[expert, block] reaches the block's row count before
the tile's loads. The GEMM reads the operand as a plain contiguous tensor: no index, every GEMM feature composes.
The scheduler is the
GEMM's expert-grouped order on the operator's tile counter (make_scheduler_args: the dynamic scheduler over the
resident grid, CLC off). DispatchRunner owns the symmetric token rows and the routing's buffers; its prepare is
the one launch that exchanges the top-k, routes and builds the pull list (flags and counter reset with it); the GEMM's
D is the caller's output.

pull_rows is a deterministic transfer-warp loop, rows moved as bytes (any dtype; block-scaled
formats also scatter each row's scales): a row is pulled from its peer's x buffer into a per-warp smem stage with
cp.async.bulk and stored to each reader's row; once its bytes have landed, each reader's gate (its block's flag)
gets a release add of 1. The pull list is a list of entries (the rows to pull) in pull order plus a CSR of (gate,
destination row) per reader, in the GEMM's block order; each entry carries its source row's absolute address, so
the pull reads no routing metadata. A row's gates fire together, a lane each, in one instruction."""

from typing import NamedTuple, Optional

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
from cutlass import Int32, Int64, const_expr
from cutlass.cute.typing import AddressSpace
from quack.blockscaled.operand import BlockScaledFormat
from quack.compile_utils import make_fake_tensor
from quack.cute_dsl_utils import get_device_capacity, mlir_namedtuple
from quack.distributed.dispatch_prepare import (
    GROUP_THREADS,
    DispatchPrepare,
    ExchangeArguments,
    RoutingArguments,
    PullListArguments,
    block_rows_of,
    compile_dispatch_prepare,
    fake_pull_list_arguments,
)
from quack.distributed.ptx import cp_async_bulk_s2g, red_add_release_gpu_s32, tma_load_1d
from quack.distributed.utils import fake_sym_tensor, peer_bases, symm_alloc
from quack.gemm_base import DistOp, grouped_ragged_dim
from quack.gemm_tvm_ffi_utils import varlen_n_block_atoms, varlen_n_num_slots


def pull_chunk_bytes(row_bytes, max_bytes=4096):
    """One transfer warp's stage: the row halved until <= max_bytes (3584 B at H 7168)."""
    chunk = row_bytes
    while chunk > max_bytes:
        assert chunk % 2 == 0
        chunk //= 2
    return chunk


@cute.jit
def pull_rows(
    rows_base: Int64,  # address of the token operand's row 0; rows are row_bytes apart
    row_bytes: Int32,
    pull_list: PullListArguments,
    flags: cute.Tensor,  # the flags the pull list's gates index, zeroed by the prepare launch
    stage: cute.Tensor,  # this warp's smem stage: the row, or a chunk of it
    mbarrier: cute.Pointer,  # this warp's smem mbarrier, initialized with arrive count 1
    global_warp_idx: Int32,
    global_warp_count: Int32,
    lane_idx: Int32,
    # block-scaled rows: the token's 1-byte scales (sf_words x 4, K-major) land in each reader block's SF atoms
    # (the GEMM's per-block SFB: VarlenManager.offset_block_SFB) at row pull_list.dst_sf_row, i.e. byte
    # ((row // 128) * sf_words + word) * 512 + (row % 32) * 16 + ((row // 32) % 4) * 4; sf_words = 0: no scales
    sf_words: cutlass.Constexpr[int] = 0,
    sf_pool_base: Int64 = Int64(0),  # the SF atoms' address
):
    """One transfer warp's share of the pull list (entries global_warp_idx, += global_warp_count): the pull
    loop; the scale row (sf_words > 0) goes out as plain 4-byte stores by the lanes before the row's gates fire."""
    chunk_bytes = Int32(cute.cosize(stage) * int(stage.element_type.width) // 8)
    num_entries = pull_list.num_entries[0]
    pull_count = Int32(0)
    if global_warp_idx < num_entries:
        pull_count = (
            num_entries - global_warp_idx + global_warp_count - Int32(1)
        ) // global_warp_count
    pull_phase = Int32(0)
    for pull_round in cutlass.range(pull_count, unroll=1):
        entry = global_warp_idx + Int32(pull_round) * global_warp_count
        src_address = pull_list.src_address[entry]

        gate_begin = pull_list.gate_ptr[entry]
        gate_count = pull_list.gate_ptr[entry + Int32(1)] - gate_begin
        # the row moves through the stage in chunks of the stage's size (one chunk = the whole row)
        for chunk in cutlass.range(row_bytes // chunk_bytes, unroll=1):
            chunk_offset = Int64(chunk) * Int64(chunk_bytes)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mbarrier, chunk_bytes)
                tma_load_1d(
                    stage.iterator,
                    Int64(src_address) + chunk_offset,
                    mbarrier,
                    chunk_bytes,
                )
            cute.arch.sync_warp()
            cute.arch.mbarrier_wait(mbarrier, pull_phase)
            pull_phase = pull_phase ^ Int32(1)
            # one bulk store per reader's row, all in one bulk group
            for j in cutlass.range(gate_count, unroll=1):
                dst_row = pull_list.dst_row[gate_begin + j]
                dst = cute.make_ptr(
                    stage.element_type,
                    rows_base + Int64(dst_row) * Int64(row_bytes) + chunk_offset,
                    AddressSpace.gmem,
                    assumed_align=16,
                )
                with cute.arch.elect_one():
                    cp_async_bulk_s2g(dst, stage.iterator, chunk_bytes)
                cute.arch.sync_warp()
            cute.arch.cp_async_bulk_commit_group()
            # stage free for the next chunk; landing is waited before the gates
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
        # the scale row: one 4-byte word per lane per round, into each reader's atoms
        if cutlass.const_expr(sf_words > 0):
            src_sf = cute.make_tensor(
                cute.make_ptr(
                    Int32, pull_list.src_sf_address[entry], AddressSpace.gmem, assumed_align=4
                ),
                cute.make_layout(sf_words),
            )
            for w in cutlass.range_constexpr((sf_words + 31) // 32):
                word = Int32(w * 32) + lane_idx
                if word < Int32(sf_words):
                    val = src_sf[word]
                    for j in cutlass.range(gate_count, unroll=1):
                        sf_row = pull_list.dst_sf_row[gate_begin + j]
                        offset = (
                            ((sf_row // 128) * Int32(sf_words) + word) * Int32(512)
                            + (sf_row % 32) * Int32(16)
                            + ((sf_row // 32) % 4) * Int32(4)
                        )
                        dst_sf = cute.make_tensor(
                            cute.make_ptr(
                                Int32,
                                sf_pool_base + Int64(offset),
                                AddressSpace.gmem,
                                assumed_align=4,
                            ),
                            cute.make_layout(1),
                        )
                        dst_sf[0] = val
            cute.arch.sync_warp()  # the lanes' scale stores precede the release adds
        # Gates fire per row, a lane each. Firing them per 8 rows was slower: fused dispatch + FC1 742 vs 719 us
        # (4 ranks, 1024 tokens per rank, ~6 rows per warp, so a batch of 8 fired only after the warp's last row).
        cute.arch.cp_async_bulk_wait_group(0, read=False)  # the row's bytes have landed
        if lane_idx < gate_count:
            red_add_release_gpu_s32(
                flags.iterator + pull_list.gates[gate_begin + lane_idx], Int32(1)
            )
        cute.arch.sync_warp()


# --- the operators ---------------------------------------------------------------------------------------------------


@mlir_namedtuple
class DispatchArguments(NamedTuple):
    """The transfer warps' bundle (the GEMM's dist_op_args)."""

    pull_list: PullListArguments  # DispatchPrepare's output
    rows: cute.Tensor  # the token operand as bytes: every reader expert's row of each pulled token
    # (E_local, max blocks) int32, +1 per landed row: published here, gated on by wait_tile
    flags: cute.Tensor
    # (1,) int32 the GEMM's tile counter (make_scheduler_args); the scheduler zeroes it at its last fetch
    sem: cute.Tensor
    # block-scaled: the SF atoms the pulled scales land in (the GEMM's SFB)
    sf_pool: Optional[cute.Tensor] = None


class DispatchPull(DistOp):
    """The dispatch pull as the GEMM's comm warps, gated per tile on the landed row counts. row_bytes = one row's
    bytes; sf_words = 4-byte scale words per row for block-scaled rows (K / (4 sf_vec_size)), 0 = none; ragged_dim =
    the ragged dim the pull list is built for, which the call must match: "n" = swap-AB, tokens are the B rows in
    even-split N blocks (cu_seqlens_n); "m" = varlen_m, tokens are the A rows in fixed tile_M blocks (cu_seqlens_m)."""

    num_warps = 4
    # 4 warp groups share 512: epilogue 232, the GEMM's others 120 each, the transfer loop 40
    regs = (232, 120, 40)

    def __init__(self, row_bytes: int, sf_words: int = 0, ragged_dim: str = "n"):
        assert ragged_dim in ("m", "n")
        assert sf_words == 0 or ragged_dim == "n", (
            "block-scaled dispatch scatters scales per even-split block"
        )
        self.ragged_dim = ragged_dim
        self.row_bytes = row_bytes
        self.pull_chunk = pull_chunk_bytes(row_bytes)  # a chunk of the row per stage
        self.sf_words = sf_words

    def fake_args(self, d_dtype):
        sf = self.sf_words > 0
        return DispatchArguments(
            pull_list=fake_pull_list_arguments(sf),
            rows=fake_sym_tensor(cutlass.Uint8, 2, divisibility=16),
            flags=fake_sym_tensor(Int32, 2),
            sem=make_fake_tensor(Int32, (1,), leading_dim=0, divisibility=1),
            sf_pool=fake_sym_tensor(cutlass.Uint8, divisibility=16) if sf else None,
        )

    def make_scheduler_args(self, dist_op_args):
        """The tile counter: CLC's arrival order over the resident grid, which CLC's oversized grid would cancel
        the transfer warps of (static loses the arrival order's L2 reuse)."""
        return {"tile_count_semaphore": dist_op_args.sem}

    @cute.jit
    def wait_tile(self, gemm, ctx, tile_coord_mnkl, gate: Int32) -> Int32:
        """Before a tile's loads: spin until its block has all its rows (flags[expert, block])."""
        expert = tile_coord_mnkl[3]
        cu = ctx.sched_params.cu_seqlens_m  # the ragged dim's cu_seqlens
        dim = "mn".index(self.ragged_dim)  # the tile's ragged dim
        block = tile_coord_mnkl[dim]
        block_rows = block_rows_of(cu, expert, gemm.cta_tile_shape_mnk[dim], self.ragged_dim)
        num_rows = cutlass.min(cu[expert + 1] - cu[expert] - block * block_rows, block_rows)
        flags = ctx.args.flags
        ptr = flags.iterator + cute.crd2idx((expert, block), flags.layout)
        # relaxed sys loads, as the AG gate: the gated rows are read by TMA at L2, never through L1
        val = cute.arch.load(ptr.llvm_ptr, Int32, sem="relaxed", scope="sys")
        while val < num_rows:
            val = cute.arch.load(ptr.llvm_ptr, Int32, sem="relaxed", scope="sys")
        return gate

    def smem_bytes(self, gemm):
        # stages + mbarriers + alignment slack
        return gemm.num_comm_warps * (self.pull_chunk + 8) + 256

    def smem_struct(self, gemm):
        class PullStorage:
            stage: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, gemm.num_comm_warps * self.pull_chunk], 128
            ]
            mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, gemm.num_comm_warps], 8]

        return cute.struct(PullStorage)

    @cute.jit
    def comm_warps(self, gemm, ctx, warp_idx: Int32, tidx: Int32):
        """The transfer warps: this CTA's share of the pull list, rows into the token operand, flags bumped as rows
        land."""
        chunk = self.pull_chunk
        num_warps = (
            gemm.num_comm_warps
        )  # the warps this arch gave: the pull list is split over them
        dist_op_args, smem = ctx.args, ctx.smem
        stage = smem.stage.get_tensor(cute.make_layout((num_warps, chunk), stride=(chunk, 1)))
        transfer_warp = warp_idx - gemm.comm_warp_ids[0]
        mbar = smem.mbar.data_ptr() + transfer_warp
        if tidx % 32 == Int32(0):
            cute.arch.mbarrier_init(mbar, 1)
        cute.arch.sync_warp()
        bid, gd = cute.arch.block_idx(), cute.arch.grid_dim()
        cta = bid[0] + gd[0] * (bid[1] + gd[1] * bid[2])
        num_ctas = gd[0] * gd[1] * gd[2]
        sf_pool_base = Int64(0)
        if const_expr(self.sf_words > 0):
            sf_pool_base = dist_op_args.sf_pool.iterator.toint()
        pull_rows(
            dist_op_args.rows.iterator.toint(),
            Int32(self.row_bytes),
            dist_op_args.pull_list,
            dist_op_args.flags,
            stage[transfer_warp, None],
            mbar,
            cta * Int32(num_warps) + transfer_warp,
            num_ctas * Int32(num_warps),
            tidx % 32,
            self.sf_words,
            sf_pool_base,
        )


# --- host ------------------------------------------------------------------------------------------------------------


class DispatchRunner:
    """GEMM1 + dispatch pull of tokens_local tokens x k experts x hidden. `x` = this rank's (tokens_local, hidden)
    token rows in symmetric memory, the buffer every rank's pulls read; `rows` = the token operand the pull fills,
    (max_rows, hidden) packed per local expert: the GEMM's B with cu_seqlens_n=cu under "n" (swap-AB), its A with
    cu_seqlens_m=cu under "m" (varlen_m); `cu` (num_local_experts + 1) and `s_scatter` (max_rows; each row's
    global slot = (source rank, token, k) flattened, combine's row_key) = the routing; `op` = DispatchPull.
    block_rows = the GEMM's tile along the ragged dim, the gated unit (tile N under "n", the per-CTA tile_M under
    "m"); max_rows bounds the rows this rank receives (world_size x tokens_local x k is sure); ragged_dim = the GEMM
    call's ragged dim, None = this arch's default (gemm_base.grouped_ragged_dim). dtype = the rows' torch dtype, or
    a block-scaled format name: x holds the format's qdata, `x_sf` (tokens_local, hidden / sf_vec_size) its 1-byte
    scale rows and `sf_pool` the GEMM's per-block SF atoms (its SFB). prepare(x, topk_idx[, x_sf]) publishes this
    rank's rows and routes the call in one launch (the top-k exchange, an NVLink barrier that also orders the
    rows for the peers' pulls, the routing, the pull list, the flag and counter resets): every rank calls it; it
    returns the GEMM's dist_op_args. The next prepare may start only once every rank's pulls of this call are done
    (a forward's combine barrier)."""

    def __init__(
        self,
        tokens_local,
        k,
        hidden,
        dtype,
        max_rows,
        block_rows,
        num_local_experts,
        ragged_dim=None,
        group=None,  # the ranks: None = the world group
    ):
        group = dist.group.WORLD if group is None else group
        dev = torch.device(torch.cuda.current_device())
        rank, world_size = dist.get_rank(group), dist.get_world_size(group)
        if ragged_dim is None:
            ragged_dim = grouped_ragged_dim(get_device_capacity(dev)[0])
        fmt = BlockScaledFormat.from_name(dtype) if isinstance(dtype, str) else None
        cols = hidden
        if fmt is not None:
            assert fmt.scale_dtype.itemsize == 1 and hidden % (4 * fmt.sf_vec_size) == 0, (
                f"{fmt.name}: the scale lane moves 1-byte scales in whole 4-scale words"
            )
            dtype, cols = fmt.qdata_dtype, fmt.storage_k(hidden)
        assert tokens_local * k % 4 == 0, "the top-k is published 4 slots per store"
        assert k <= 32, "a row's gates fire a lane each"
        self._handles = []  # the symmetric mappings live as long as the runner

        def symm(shape, dtype):
            buf, hdl = symm_alloc(shape, dtype, group)
            self._handles.append(hdl)
            return buf, peer_bases(hdl)

        i32 = lambda *shape: torch.empty(*shape, dtype=torch.int32, device=dev)
        i64 = lambda *shape: torch.empty(*shape, dtype=torch.int64, device=dev)
        counter = lambda: torch.zeros(1, dtype=torch.int32, device=dev)
        n_tokens = world_size * tokens_local
        self.x, peer_base = symm((tokens_local, cols), dtype)
        topk_g, topk_g_base = symm((n_tokens * k,), torch.int32)
        signal, signal_base = symm((1,), torch.int32)
        signal.zero_()
        self._handles[-1].barrier()  # every rank's word is zero before any arrive
        # an expert reads each token at most once: its blocks <= the tokens'
        ncols = -(-n_tokens // block_rows)
        sf = fmt is not None
        pull_list = PullListArguments(
            src_address=i64(n_tokens),
            gate_ptr=i32(n_tokens + 1),
            gates=i32(max_rows),
            num_entries=i32(1),
            dst_row=i32(max_rows),
            src_sf_address=i64(n_tokens) if sf else None,
            dst_sf_row=i32(max_rows) if sf else None,
        )
        flags = i32(num_local_experts, ncols)
        self.sem = counter()  # the GEMM's tile counter
        self.rows = torch.empty(max_rows, cols, dtype=dtype, device=dev)
        self.cu, self.s_scatter = i32(num_local_experts + 1), i32(max_rows)
        sf_words, sf_pool_bytes, peer_sf_base, sf_row_bytes = 0, None, None, 0
        if sf:
            vec = fmt.sf_vec_size
            self.x_sf, peer_sf_base = symm((tokens_local, hidden // vec), fmt.scale_dtype)
            num_slots = varlen_n_num_slots(max_rows, num_local_experts, block_rows)
            self.sf_pool = torch.zeros(
                1,
                num_slots * varlen_n_block_atoms(block_rows),
                hidden // (4 * vec),
                32,
                4,
                4,
                dtype=fmt.scale_dtype,
                device=dev,
            )
            sf_words, sf_row_bytes = hidden // (4 * vec), hidden // vec
            sf_pool_bytes = self.sf_pool.view(torch.uint8).view(-1)  # the pull addresses bytes
        row_bytes = cols * self.x.element_size()
        self.op = DispatchPull(row_bytes, sf_words, ragged_dim)
        self.args = DispatchArguments(
            pull_list, self.rows.view(torch.uint8), flags, self.sem, sf_pool_bytes
        )
        self.tokens_local, self.k = tokens_local, k

        exchange = ExchangeArguments(
            topk_g=topk_g,
            topk_g_base=topk_g_base,
            signal=signal,
            signal_base=signal_base,
            peer_base=peer_base,
            peer_sf_base=peer_sf_base,
        )
        routing = RoutingArguments(
            cu=self.cu,
            s_scatter=self.s_scatter,
            s_reverse=i32(n_tokens * k),
            counts=i32(num_local_experts, -(-n_tokens // GROUP_THREADS)),
            counts2=i32(2, num_local_experts * ncols),
            grid_counter=counter(),
            launches=counter(),
        )
        fn = compile_dispatch_prepare(
            DispatchPrepare(
                rank,
                world_size,
                k,
                num_local_experts,
                block_rows,
                torch.cuda.get_device_properties(dev).multi_processor_count,
                row_bytes,
                sf_row_bytes,
                ragged_dim,
            )
        )
        self._prepare = lambda topk: fn(topk, exchange, routing, flags, pull_list)

    def prepare(self, x, topk_idx, x_sf=None):
        assert topk_idx.shape == (self.tokens_local, self.k) and topk_idx.dtype == torch.int32
        self.x.copy_(x)  # the publish: the launch's barrier orders it for the peers' pulls
        if x_sf is not None:
            self.x_sf.copy_(x_sf)
        self._prepare(topk_idx.contiguous().view(-1))
        return self.args
