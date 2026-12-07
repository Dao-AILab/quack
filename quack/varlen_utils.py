# Copyright (c) 2025, Tri Dao.

from typing import Optional, NamedTuple
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Boolean, const_expr

from quack import copy_utils
from quack.cute_dsl_utils import mlir_namedtuple


# Grouping arguments together that should be passed to __call__
@mlir_namedtuple
class VarlenArguments(NamedTuple):
    mCuSeqlensM: Optional[cute.Tensor] = None
    mCuSeqlensK: Optional[cute.Tensor] = None
    mAIdx: Optional[cute.Tensor] = None
    # Per-sequence M-tile prefix (num_seqs + 1,): cumsum of
    # ceil(seqlen / cta_tile_M). Host-computed (device tensor) and only passed
    # when an epilogue op needs per-sequence tile indexing (M-fold reduce
    # sinks); the tile scheduler's m index is sequence-local, so a batchless
    # per-M-tile buffer needs this offset to keep sequences' rows disjoint.
    mCuTilesM: Optional[cute.Tensor] = None


class VarlenManager:
    @dataclass
    class Params:
        cu_seqlens_m: Optional[cute.Tensor] = None
        cu_seqlens_k: Optional[cute.Tensor] = None
        mAIdx: Optional[cute.Tensor] = None
        cu_tiles_m: Optional[cute.Tensor] = None

        @staticmethod
        @cute.jit
        def create(args: VarlenArguments, *, loc=None, ip=None) -> "VarlenManager.Params":
            return VarlenManager.Params(
                cu_seqlens_m=args.mCuSeqlensM,
                cu_seqlens_k=args.mCuSeqlensK,
                mAIdx=args.mAIdx,
                cu_tiles_m=args.mCuTilesM,
            )

    def __init__(
        self,
        params: Params,
        len_m_static: Int32,
        len_k_static: Int32,
        len_n_static: Int32,
        last_batch_idx: Int32 = Int32(-1),
        is_group_changed: Boolean = Boolean(True),
        *,
        loc=None,
        ip=None,
    ):
        self.params = params
        self._len_m_static = len_m_static
        self._len_k_static = len_k_static
        self._len_n_static = len_n_static
        self._last_batch_idx = last_batch_idx
        self._is_group_changed = is_group_changed
        self.varlen_m = const_expr(params.cu_seqlens_m is not None)
        self.varlen_k = const_expr(params.cu_seqlens_k is not None)
        self.gather_A = const_expr(params.mAIdx is not None)
        self._loc = loc
        self._ip = ip

    @staticmethod
    def to_underlying_arguments(args: VarlenArguments, *, loc=None, ip=None) -> Params:
        assert not (args.mCuSeqlensM is not None and args.mCuSeqlensK is not None), (
            "Only support either varlen_m or varlen_k"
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

    @property
    def len_k_reads_gmem(self) -> bool:
        """Constexpr: whether len_k(batch_idx) reads cu_seqlens_k from global memory."""
        return const_expr(self.varlen_k)

    def len_k(self, batch_idx: Int32) -> Int32:
        if const_expr(self.varlen_k):
            return self.params.cu_seqlens_k[batch_idx + 1] - self.params.cu_seqlens_k[batch_idx]
        else:
            return self._len_k_static

    def len_n(self) -> Int32:
        # N is never variable-length (no varlen_n), so this is always the
        # static problem N (from mB) the kernel passed at construction.
        return self._len_n_static

    def tile_m_offset(self, batch_idx: Int32) -> Int32:
        """This sequence's first row in a per-M-tile buffer (cu_tiles_m prefix)."""
        return self.params.cu_tiles_m[batch_idx]

    def len_m_tiles(self, batch_idx: Int32) -> Int32:
        """Number of M tiles this sequence owns (from the cu_tiles_m prefix)."""
        return self.params.cu_tiles_m[batch_idx + 1] - self.params.cu_tiles_m[batch_idx]

    def _offset_varlen_2d(
        self,
        mT: cute.Tensor,
        cu_seqlens: cute.Tensor,
        batch_idx: Int32,
        ragged_dim: int,
        allow_ptr_shift: bool,
    ) -> cute.Tensor:
        """Slice a 2D-logical varlen operand (plain rank 2, ptr_shift rank 3, or wrap rank 4)."""
        offset = cu_seqlens[batch_idx]
        extra_dims = const_expr(cute.rank(mT) - 2)
        if const_expr(extra_dims == 0):
            # Plain 2D tensor (e.g. gather_A or non-ragged load): avoid loading cu_seqlens[b + 1].
            offset_tuple = (offset, None) if const_expr(ragged_dim == 0) else (None, offset)
            return cute.domain_offset(offset_tuple, mT)
        assert const_expr(extra_dims in (1, 2)), (
            f"varlen GEMM operands have logical rank 2; expected TMA rank 2/3/4, got {cute.rank(mT)}"
        )
        ptr_shift = const_expr(extra_dims == 1)
        assert const_expr(allow_ptr_shift or not ptr_shift), (
            "ptr_shift=True (rank 3) ragged TMA is store-only and must not be used for loads"
        )
        length = cu_seqlens[batch_idx + 1] - offset
        return copy_utils.offset_ragged_tensor(
            mT, offset, length, ragged_dim=ragged_dim, ptr_shift=ptr_shift
        )

    def offset_batch_A(self, mA_mkl: cute.Tensor, batch_idx: Int32) -> cute.Tensor:
        params = self.params
        if const_expr(self.varlen_m):
            return self._offset_varlen_2d(
                mA_mkl, params.cu_seqlens_m, batch_idx, ragged_dim=0, allow_ptr_shift=False
            )
        elif const_expr(self.varlen_k):
            return self._offset_varlen_2d(
                mA_mkl, params.cu_seqlens_k, batch_idx, ragged_dim=1, allow_ptr_shift=False
            )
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
            return self._offset_varlen_2d(
                mB_nkl, params.cu_seqlens_k, batch_idx, ragged_dim=1, allow_ptr_shift=False
            )
        else:
            return mB_nkl[None, None, batch_idx]

    def offset_batch_epi(self, mD_mnl: cute.Tensor, batch_idx: Int32) -> cute.Tensor:
        params = self.params
        if const_expr(self.varlen_m):
            return self._offset_varlen_2d(
                mD_mnl, params.cu_seqlens_m, batch_idx, ragged_dim=0, allow_ptr_shift=True
            )
        else:
            return mD_mnl[None, None, batch_idx]

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in [
            self.params,
            self._len_m_static,
            self._len_k_static,
            self._len_n_static,
            self._last_batch_idx,
            self._is_group_changed,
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
                self._last_batch_idx,
                self._is_group_changed,
            ],
            self._values_pos,
        ):
            obj_list.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return self.__class__(*(tuple(obj_list)), loc=self._loc)
