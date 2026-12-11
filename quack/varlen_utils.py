# Copyright (c) 2025, Tri Dao.

from typing import Optional, NamedTuple
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr

from quack import copy_utils
from quack.cute_dsl_utils import mlir_namedtuple


# Grouping arguments together that should be passed to __call__
@mlir_namedtuple
class VarlenArguments(NamedTuple):
    mCuSeqlensM: Optional[cute.Tensor] = None
    mCuSeqlensK: Optional[cute.Tensor] = None
    # Variable-length N (swap-AB grouped GEMM: the ragged token dim rides B and D's N).
    mCuSeqlensN: Optional[cute.Tensor] = None
    mAIdx: Optional[cute.Tensor] = None


VARLEN_N_GRANULE = 16  # the varlen_n even-split row granule (gemm_sm100.varlen_n_granule); runtime N is 16-granular


@cute.jit
def varlen_n_block_rows(
    n: Int32, tile_n: cutlass.Constexpr[int], granule: cutlass.Constexpr[int]
) -> Int32:
    """varlen_n even split: n rows cut into ceil(n / tile_n) blocks of ceil(n / blocks) rows rounded up to
    `granule`, so no block is a thin tail. Shared by the kernel, the tile scheduler's gates and the walks."""
    num_blocks = cute.ceil_div(n, tile_n)
    return cute.ceil_div(cute.ceil_div(n, num_blocks), granule) * granule


class VarlenManager:
    @dataclass
    class Params:
        cu_seqlens_m: Optional[cute.Tensor] = None
        cu_seqlens_k: Optional[cute.Tensor] = None
        cu_seqlens_n: Optional[cute.Tensor] = None
        mAIdx: Optional[cute.Tensor] = None

        @staticmethod
        @cute.jit
        def create(args: VarlenArguments, *, loc=None, ip=None) -> "VarlenManager.Params":
            return VarlenManager.Params(
                cu_seqlens_m=args.mCuSeqlensM,
                cu_seqlens_k=args.mCuSeqlensK,
                cu_seqlens_n=args.mCuSeqlensN,
                mAIdx=args.mAIdx,
            )

    def __init__(
        self,
        params: Params,
        len_m_static: Int32,
        len_k_static: Int32,
        len_n_static: Int32,
        *,
        loc=None,
        ip=None,
    ):
        self.params = params
        self._len_m_static = len_m_static
        self._len_k_static = len_k_static
        self._len_n_static = len_n_static
        self.varlen_m = const_expr(params.cu_seqlens_m is not None)
        self.varlen_k = const_expr(params.cu_seqlens_k is not None)
        self.varlen_n = const_expr(params.cu_seqlens_n is not None)
        self.gather_A = const_expr(params.mAIdx is not None)
        self._loc = loc
        self._ip = ip

    @staticmethod
    def to_underlying_arguments(args: VarlenArguments, *, loc=None, ip=None) -> Params:
        num_varlen = sum(
            t is not None for t in (args.mCuSeqlensM, args.mCuSeqlensK, args.mCuSeqlensN)
        )
        assert num_varlen <= 1, "Only support one of varlen_m, varlen_k, varlen_n"
        assert not (args.mCuSeqlensN is not None and args.mAIdx is not None), (
            "varlen_n does not support gather_A"
        )
        return VarlenManager.Params.create(args, loc=loc, ip=ip)

    @staticmethod
    @cute.jit
    def create(
        params: Params,
        len_m_static: Int32,
        len_k_static: Int32,
        len_n_static: Int32,
        *,
        loc=None,
        ip=None,
    ) -> "VarlenManager":
        return VarlenManager(
            params,
            len_m_static=len_m_static,
            len_k_static=len_k_static,
            len_n_static=len_n_static,
        )

    def len_m(self, batch_idx: Int32) -> Int32:
        if const_expr(self.varlen_m):
            return self.params.cu_seqlens_m[batch_idx + 1] - self.params.cu_seqlens_m[batch_idx]
        else:
            return self._len_m_static

    def len_k(self, batch_idx: Int32) -> Int32:
        if const_expr(self.varlen_k):
            return self.params.cu_seqlens_k[batch_idx + 1] - self.params.cu_seqlens_k[batch_idx]
        else:
            return self._len_k_static

    def len_n(self, batch_idx: Optional[Int32] = None) -> Int32:
        if const_expr(self.varlen_n):
            assert batch_idx is not None, "varlen_n: len_n needs the batch index"
            return self.params.cu_seqlens_n[batch_idx + 1] - self.params.cu_seqlens_n[batch_idx]
        else:
            return self._len_n_static

    # varlen_n even split (varlen_n_block_rows): block j covers rows [j * b, min((j + 1) * b, n)).
    def block_n_rows(self, batch_idx: Int32, tile_n: int, granule: int) -> Int32:
        return varlen_n_block_rows(self.len_n(batch_idx), tile_n, granule)

    def block_n_valid(self, batch_idx: Int32, pid_n: Int32, tile_n: int, granule: int) -> Int32:
        """Rows of block pid_n (the last block may be shorter)."""
        b = self.block_n_rows(batch_idx, tile_n, granule)
        return cutlass.min(b, self.len_n(batch_idx) - pid_n * b)

    def offset_block_B(
        self,
        mB_nkl: cute.Tensor,
        batch_idx: Int32,
        pid_n: Int32,
        tile_n: int,
        granule: int,
        row_shift: Int32 = Int32(0),
    ) -> cute.Tensor:
        """B at block pid_n's first row (+ row_shift; rows past the block are the next
        block's, masked at the stores)."""
        b = self.block_n_rows(batch_idx, tile_n, granule)
        offset = self.params.cu_seqlens_n[batch_idx] + pid_n * b + row_shift
        return cute.domain_offset((offset, None), mB_nkl)

    def offset_block_epi(
        self, mD_mnl: cute.Tensor, batch_idx: Int32, pid_n: Int32, tile_n: int, granule: int
    ) -> cute.Tensor:
        """D ragged to block pid_n: the TMA store clips columns past the block's rows."""
        b = self.block_n_rows(batch_idx, tile_n, granule)
        offset = self.params.cu_seqlens_n[batch_idx] + pid_n * b
        length = cutlass.min(b, self.len_n(batch_idx) - pid_n * b)
        ragged_rank = const_expr(cute.rank(mD_mnl))
        assert ragged_rank > 2, "varlen_n D must be a ragged TMA tensor"
        return copy_utils.offset_ragged_tensor(
            mD_mnl, offset, length, ragged_dim=1, ptr_shift=const_expr(ragged_rank == 3)
        )

    def tile_m_offset(self, batch_idx: Int32, tile_m: cutlass.Constexpr[int]) -> Int32:
        """This sequence's first row in a per-M-tile buffer:
        ``floor(cu_seqlens_m[b] / tile_m) + b``.

        Strictly disjoint across sequences (``start[b] + ceil(len_b / tile_m) <=
        start[b + 1]``) and bounded by ``total_m // tile_m + num_seqs``, without
        a host-computed prefix tensor.
        """
        return self.params.cu_seqlens_m[batch_idx] // tile_m + batch_idx

    def len_m_tiles(self, batch_idx: Int32, tile_m: cutlass.Constexpr[int]) -> Int32:
        """Number of M tiles this sequence owns: ``ceil(len_m(b) / tile_m)``."""
        return (self.len_m(batch_idx) + tile_m - 1) // tile_m

    def _offset_varlen_2d(
        self,
        mT: cute.Tensor,
        cu_seqlens: cute.Tensor,
        batch_idx: Int32,
        ragged_dim: int,
    ) -> cute.Tensor:
        """Slice a 2D-logical varlen operand (plain rank 2 or wrap-ragged rank 4)."""
        offset = cu_seqlens[batch_idx]
        extra_dims = const_expr(cute.rank(mT) - 2)
        if const_expr(extra_dims == 0):
            # Plain 2D tensor (e.g. gather_A or non-ragged load): avoid loading cu_seqlens[b + 1].
            offset_tuple = (offset, None) if const_expr(ragged_dim == 0) else (None, offset)
            return cute.domain_offset(offset_tuple, mT)
        assert const_expr(extra_dims == 2), (
            f"varlen GEMM operands have logical rank 2; expected TMA rank 2 or 4 (ptr_shift=False), "
            f"got {cute.rank(mT)}"
        )
        length = cu_seqlens[batch_idx + 1] - offset
        return copy_utils.offset_ragged_tensor(
            mT, offset, length, ragged_dim=ragged_dim, ptr_shift=False
        )

    def offset_batch_A(self, mA_mkl: cute.Tensor, batch_idx: Int32) -> cute.Tensor:
        params = self.params
        if const_expr(self.varlen_m):
            return self._offset_varlen_2d(mA_mkl, params.cu_seqlens_m, batch_idx, ragged_dim=0)
        elif const_expr(self.varlen_k):
            return self._offset_varlen_2d(mA_mkl, params.cu_seqlens_k, batch_idx, ragged_dim=1)
        else:
            return mA_mkl[None, None, batch_idx]

    def offset_batch_AIdx(self, batch_idx: Int32) -> cute.Tensor:
        params = self.params
        if const_expr(self.varlen_m):
            mAIdx_mk = cute.domain_offset((params.cu_seqlens_m[batch_idx],), params.mAIdx)
        elif const_expr(self.varlen_k):
            mAIdx_mk = cute.domain_offset((params.cu_seqlens_k[batch_idx],), params.mAIdx)
        else:
            mAIdx_mk = params.mAIdx[None, batch_idx]
        return mAIdx_mk

    def offset_batch_SFA(self, mSFA_mkl: cute.Tensor, batch_idx: Int32) -> cute.Tensor:
        """Offset SFA to this batch's tile-aligned region of the padded SF buffer.

        The padded offset, in tile units (128 source-M or source-K per tile),
        is simply `cu_seqlens[b] // 128 + b`. (Algebraically identical to
        `(cu_seqlens[b] + b*128) // 128 * 128` / 128.) We pass it as a
        compound coord `(0, offset_tile)` to `domain_offset` so the outer
        rm/rk mode is shifted in tile units — no `* 128` needed, and the
        compiler sees the tile alignment natively.
        """
        params = self.params
        tile = 128
        if const_expr(self.varlen_m):
            offset_tile = params.cu_seqlens_m[batch_idx] // tile + batch_idx
            return cute.domain_offset(((None, offset_tile), None), mSFA_mkl)
        elif const_expr(self.varlen_k):
            offset_tile = params.cu_seqlens_k[batch_idx] // tile + batch_idx
            return cute.domain_offset((None, (None, offset_tile)), mSFA_mkl)
        else:
            return mSFA_mkl[None, None, batch_idx]

    def offset_batch_SFB(self, mSFB_nkl: cute.Tensor, batch_idx: Int32) -> cute.Tensor:
        """Offset SFB by padded per-expert K offset (varlen_k only)."""
        params = self.params
        tile = 128
        if const_expr(self.varlen_k):
            offset_tile = params.cu_seqlens_k[batch_idx] // tile + batch_idx
            return cute.domain_offset((None, (None, offset_tile)), mSFB_nkl)
        else:
            return mSFB_nkl[None, None, batch_idx]

    def offset_block_SFB(
        self, mSFB_nk: cute.Tensor, batch_idx: Int32, pid_n: Int32, tile_n: int
    ) -> cute.Tensor:
        """varlen_n: the logical (N, K) SFB at block pid_n's atoms. Every even-split block owns
        ceil(tile_n / 128) 128-row SF atoms (the MMA's SF window) at its block slot, so a tile's window
        always starts at an atom boundary whatever the block's row offset."""
        slot = self.block_slot_n(batch_idx, pid_n, tile_n)
        return cute.domain_offset(((None, slot * const_expr(-(-tile_n // 128))), None), mSFB_nk)

    def block_slot_n(self, batch_idx: Int32, pid_n: Int32, tile_n: int) -> Int32:
        """varlen_n: block pid_n's slot, ``floor(cu_seqlens_n[b] / tile_n) + b + pid_n``. Disjoint across
        sequences (a sequence has ceil(len / tile_n) blocks) and below ``total_n // tile_n + num_seqs``,
        like tile_m_offset."""
        return self.params.cu_seqlens_n[batch_idx] // tile_n + batch_idx + pid_n

    def offset_batch_B(self, mB_nkl: cute.Tensor, batch_idx: Int32) -> cute.Tensor:
        params = self.params
        if const_expr(self.varlen_k):
            return self._offset_varlen_2d(mB_nkl, params.cu_seqlens_k, batch_idx, ragged_dim=1)
        else:
            return mB_nkl[None, None, batch_idx]

    def offset_batch_epi(self, mD_mnl: cute.Tensor, batch_idx: Int32) -> cute.Tensor:
        params = self.params
        if const_expr(self.varlen_m):
            return self._offset_varlen_2d(mD_mnl, params.cu_seqlens_m, batch_idx, ragged_dim=0)
        else:
            return mD_mnl[None, None, batch_idx]

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in [
            self.params,
            self._len_m_static,
            self._len_k_static,
            self._len_n_static,
        ]:
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        obj_list = []
        for obj, n_items in zip(
            [
                self.params,
                self._len_m_static,
                self._len_k_static,
                self._len_n_static,
            ],
            self._values_pos,
        ):
            obj_list.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return self.__class__(*(tuple(obj_list)), loc=self._loc)
