# Copyright (c) 2025, Tri Dao.

from typing import Optional, NamedTuple
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr

from quack import copy_utils
from quack.cute_dsl_utils import ParamsBase, mlir_namedtuple


# Grouping arguments together that should be passed to __call__
@mlir_namedtuple
class VarlenArguments(NamedTuple):
    mCuSeqlensM: Optional[cute.Tensor] = None
    mCuSeqlensK: Optional[cute.Tensor] = None
    mAIdx: Optional[cute.Tensor] = None


@dataclass
class VarlenManager(ParamsBase):
    @dataclass
    class Params:
        cu_seqlens_m: Optional[cute.Tensor] = None
        cu_seqlens_k: Optional[cute.Tensor] = None
        mAIdx: Optional[cute.Tensor] = None

        @staticmethod
        @cute.jit
        def create(args: VarlenArguments, *, loc=None, ip=None) -> "VarlenManager.Params":
            return VarlenManager.Params(
                cu_seqlens_m=args.mCuSeqlensM,
                cu_seqlens_k=args.mCuSeqlensK,
                mAIdx=args.mAIdx,
            )

    params: Params
    dense_len_m: Int32  # M and K where they aren't variable-length
    dense_len_k: Int32
    len_n: Int32  # never variable-length

    @property
    def varlen_m(self) -> bool:
        return self.params.cu_seqlens_m is not None

    @property
    def varlen_k(self) -> bool:
        return self.params.cu_seqlens_k is not None

    @staticmethod
    def to_underlying_arguments(args: VarlenArguments, *, loc=None, ip=None) -> Params:
        assert not (args.mCuSeqlensM is not None and args.mCuSeqlensK is not None), (
            "Only support either varlen_m or varlen_k"
        )
        return VarlenManager.Params.create(args, loc=loc, ip=ip)

    def len_m(self, batch_idx: Int32) -> Int32:
        if const_expr(self.varlen_m):
            return self.params.cu_seqlens_m[batch_idx + 1] - self.params.cu_seqlens_m[batch_idx]
        else:
            return self.dense_len_m

    @property
    def len_k_reads_gmem(self) -> bool:
        """Constexpr: whether len_k(batch_idx) reads cu_seqlens_k from global memory."""
        return const_expr(self.varlen_k)

    def len_k(self, batch_idx: Int32) -> Int32:
        if const_expr(self.varlen_k):
            return self.params.cu_seqlens_k[batch_idx + 1] - self.params.cu_seqlens_k[batch_idx]
        else:
            return self.dense_len_k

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
        """Select a sequence from a plain 2D (ragged_dim=0) or ragged 4D TMA matrix."""
        offset = cu_seqlens[batch_idx]
        if const_expr(cute.rank(mT) == 2 and ragged_dim == 0):
            return cute.domain_offset((offset, None), mT)
        assert const_expr(cute.rank(mT) == 4), "expected a ragged TMA matrix"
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
