# Copyright (c) 2026, Tri Dao.

import math
from functools import partial
from typing import Optional

import torch
from torch import Tensor

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, const_expr

from quack import copy_utils
from quack.cache import jit_cache
from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.cute_dsl_utils import torch2cute_dtype_map
from quack.dsl import cute_op


def _ensure_last_dim_contiguous(t: Tensor) -> Tensor:
    """Ensure last-dim stride is 1 while avoiding copies for strided-but-row-contiguous inputs."""
    if torch.compiler.is_compiling():
        return t.contiguous()
    return t if t.stride(-1) == 1 else t.contiguous()


def _copy_vecsize_for_rows(
    element_width: int,
    logical_dim: int,
    tile_dim: int,
    rows: int,
    num_threads: int,
) -> int:
    vecsize = math.gcd(128 // element_width, logical_dim)
    while vecsize > 1:
        vecs_per_row = tile_dim // vecsize
        threads_per_row = math.gcd(32, vecs_per_row)
        rows_per_copy = num_threads // threads_per_row
        if rows % rows_per_copy == 0:
            return vecsize
        vecsize //= 2
    return 1


class RotaryKernel:
    def __init__(
        self,
        dtype: type[cutlass.Numeric],
        dim: int,
        headdim: int,
        interleaved: bool = False,
        conjugate: bool = False,
        copy_tail: bool = False,
    ):
        self.dtype = dtype
        self.dim = dim
        self.headdim = headdim
        self.interleaved = interleaved
        self.conjugate = conjugate
        self.copy_tail = copy_tail
        self.num_threads = 128
        self.tile_h = 2 if self.dim <= 96 else 1
        multiple = 32 if dim <= 128 else 64
        self.tile_d = (dim + multiple - 1) // multiple * multiple

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mCos: cute.Tensor,
        mSin: cute.Tensor,
        mSeqlenOffsets: Optional[cute.Tensor],
        mCuSeqlens: Optional[cute.Tensor],
        mO: cute.Tensor,
        max_seqlen: Int32,
        stream: cuda.CUstream,
    ):
        assert mX.element_type == self.dtype
        assert mO.element_type == self.dtype
        assert mCos.element_type == mSin.element_type
        assert mCos.shape[1] == mSin.shape[1]
        assert mCos.shape[1] * 2 == self.dim
        assert self.dim <= self.headdim

        self.is_varlen = const_expr(mCuSeqlens is not None)

        # If not self.interleaved, we use cp.async for copying X from gmem -> smem, sync, then
        # smem -> rmem with a different thread layout.
        # If self.interleaved, then we directly copy X from gmem -> rmem, so the layout for X
        # has to be compatible w the layout for cos/sin.
        vecsize = math.gcd(128 // mX.element_type.width, self.dim)
        if const_expr(not self.interleaved):
            vecsize_cs = math.gcd(128 // mCos.element_type.width, self.dim // 2)
        else:
            vecsize_cs = vecsize // 2
            assert (128 // mCos.element_type.width) % vecsize_cs == 0
        vecs_per_row = self.tile_d // vecsize
        vecs_per_row_cs = self.tile_d // 2 // vecsize_cs
        threads_per_row = math.gcd(32, vecs_per_row)
        threads_per_row_cs = math.gcd(32, vecs_per_row_cs)
        if const_expr(not self.interleaved):
            # Multiply so that all threads can fetch 1 cos and 1 sin.
            multiple = max(mX.element_type.width * 2 // mCos.element_type.width, 1)
        else:
            multiple = 1
        tiler_mn = (self.num_threads // threads_per_row * multiple, self.tile_d)
        tiled_copy = copy_utils.tiled_copy_2d(
            mX.element_type, threads_per_row, self.num_threads, vecsize
        )
        tiled_copy_cs = copy_utils.tiled_copy_2d(
            mCos.element_type, threads_per_row_cs, self.num_threads, vecsize_cs
        )
        assert tiler_mn[0] % (self.num_threads // threads_per_row_cs) == 0
        tail_tiler_mn = tiler_mn
        tiled_copy_tail = tiled_copy
        if const_expr(self.copy_tail):
            tail_dim = self.headdim - self.dim
            tail_multiple = 32 if tail_dim <= 128 else 64
            tail_tile_d = (tail_dim + tail_multiple - 1) // tail_multiple * tail_multiple
            tail_vecsize = _copy_vecsize_for_rows(
                mX.element_type.width,
                tail_dim,
                tail_tile_d,
                tiler_mn[0],
                self.num_threads,
            )
            tail_vecs_per_row = tail_tile_d // tail_vecsize
            tail_threads_per_row = math.gcd(32, tail_vecs_per_row)
            tail_tiler_mn = (tiler_mn[0], tail_tile_d)
            tiled_copy_tail = copy_utils.tiled_copy_2d(
                mX.element_type, tail_threads_per_row, self.num_threads, tail_vecsize
            )
            assert tiler_mn[0] % (self.num_threads // tail_threads_per_row) == 0

        # (b, s, h, d) -> (s, d, h, b); (s, h, d) -> (s, d, h)
        x_layout_transpose = [0, 2, 1] if const_expr(self.is_varlen) else [1, 3, 2, 0]
        mX, mO = [
            cute.make_tensor(t.iterator, cute.select(t.layout, mode=x_layout_transpose))
            for t in (mX, mO)
        ]
        assert cute.rank(mX) == (3 if const_expr(self.is_varlen) else 4)
        if const_expr(self.is_varlen):
            batch = mCuSeqlens.shape[0] - 1
            seqlen = max_seqlen
            nheads = mX.shape[2]
        else:
            batch = mX.shape[3]
            seqlen = mX.shape[0]
            nheads = mX.shape[2]
        self.kernel(
            mX,
            mCos,
            mSin,
            mSeqlenOffsets,
            mCuSeqlens,
            mO,
            max_seqlen,
            tiler_mn,
            tail_tiler_mn,
            tiled_copy,
            tiled_copy_cs,
            tiled_copy_tail,
        ).launch(
            grid=[
                cute.ceil_div(nheads, self.tile_h),
                cute.ceil_div(seqlen, tiler_mn[0]),
                batch,
            ],
            block=[self.num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mCos: cute.Tensor,
        mSin: cute.Tensor,
        mSeqlenOffsets: Optional[cute.Tensor],
        mCuSeqlens: Optional[cute.Tensor],
        mO: cute.Tensor,
        max_seqlen: Int32,
        tiler_mn: cute.Shape,
        tail_tiler_mn: cute.Shape,
        tiled_copy: cute.TiledCopy,
        tiled_copy_cs: cute.TiledCopy,
        tiled_copy_tail: cute.TiledCopy,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        head_idx, m_idx, batch_idx = cute.arch.block_idx()

        tiler_mnh = (tiler_mn[0], tiler_mn[1], self.tile_h)
        tiler_cossin = (tiler_mn[0], tiler_mn[1] // 2)

        smem = cutlass.memory.SmemAllocator()
        sX = None
        if const_expr(not self.interleaved):
            sX = smem.allocate_tensor(
                mX.element_type,
                cute.make_ordered_layout(tiler_mnh, order=(1, 0, 2)),
                byte_alignment=16,
            )

        offset = Int32(0)
        if const_expr(mSeqlenOffsets is not None):
            offset = Int32(mSeqlenOffsets[batch_idx])

        cX_cols = const_expr(max(self.dim, tiler_mn[1]))
        if const_expr(self.is_varlen):
            seq_start = Int32(mCuSeqlens[batch_idx])
            seq_len = Int32(mCuSeqlens[batch_idx + 1]) - seq_start
            nheads = mX.shape[2]
            cX_shape = (max_seqlen, cX_cols)
            max_seqlen_or_x = max_seqlen
        else:
            seq_len = mX.shape[0]
            nheads = mX.shape[2]
            cX_shape = (mX.shape[0], cX_cols)
            max_seqlen_or_x = mX.shape[0]

        if const_expr(self.is_varlen):
            mX_batch = cute.domain_offset((seq_start, None, None), mX)
            mO_batch = cute.domain_offset((seq_start, None, None), mO)
        else:
            mX_batch = mX[None, None, None, batch_idx]
            mO_batch = mO[None, None, None, batch_idx]
        gX = cute.local_tile(mX_batch, tiler_mnh, (m_idx, 0, head_idx))
        gO = cute.local_tile(mO_batch, tiler_mnh, (m_idx, 0, head_idx))
        gCos = cute.local_tile(cute.domain_offset((offset, None), mCos), tiler_cossin, (m_idx, 0))
        gSin = cute.local_tile(cute.domain_offset((offset, None), mSin), tiler_cossin, (m_idx, 0))
        cX = cute.local_tile(cute.make_identity_tensor(cX_shape), tiler_mn, (m_idx, 0))
        cCosSin = cute.local_tile(
            cute.make_identity_tensor((max_seqlen_or_x, mCos.shape[1])),
            tiler_cossin,
            (m_idx, 0),
        )

        thr_copy = tiled_copy.get_slice(tidx)
        tXcX_full = thr_copy.partition_S(cX)
        thr_copy_cs = tiled_copy_cs.get_slice(tidx)
        tScCosSin_full = thr_copy_cs.partition_S(cCosSin)
        tXcX = tXcX_full[(0, None), None, None]
        tXgX = thr_copy.partition_S(gX)
        tXsX = thr_copy.partition_D(sX) if const_expr(sX is not None) else None
        tXgO = thr_copy.partition_D(gO)
        tCSgCos = thr_copy_cs.partition_S(gCos)
        tCSgSin = thr_copy_cs.partition_S(gSin)
        tCSrCos = cute.make_rmem_tensor_like(tCSgCos)
        tCSrSin = cute.make_rmem_tensor_like(tCSgSin)
        tXrX_g2r = cute.make_rmem_tensor_like(tXgX)

        is_even_dim = const_expr(tiler_mn[1] == self.dim)
        pred, pred_cs = None, None
        if const_expr(not is_even_dim):
            pred = copy_utils.predicate_k(tXcX_full, limit=self.dim)
            pred_cs = copy_utils.predicate_k(tScCosSin_full, limit=self.dim // 2)
        copy = partial(copy_utils.copy, pred=pred[None, 0, None] if not is_even_dim else None)
        copy_cs = partial(copy_utils.copy, pred=pred_cs[None, 0, None] if not is_even_dim else None)

        tScCosSin = tScCosSin_full[(0, None), None, None]
        for m in cutlass.range(cute.size(tCSgCos, mode=[1]), unroll_full=True):
            row_cs = tScCosSin[0, m, 0][0]
            sincos_is_valid = row_cs < seq_len
            if const_expr(mSeqlenOffsets is not None):
                sincos_is_valid = sincos_is_valid and row_cs + offset < mCos.shape[0]
            if sincos_is_valid:
                copy_cs(tCSgCos[None, m, None], tCSrCos[None, m, None])
                copy_cs(tCSgSin[None, m, None], tCSrSin[None, m, None])

        for h in cutlass.range_constexpr(self.tile_h):
            if self.tile_h == 1 or h < nheads - head_idx * self.tile_h:
                for m in cutlass.range(cute.size(tXgX, mode=[1]), unroll_full=True):
                    if tXcX[0, m, 0][0] < seq_len:
                        if const_expr(not self.interleaved):
                            copy(tXgX[None, m, None, h], tXsX[None, m, None, h], is_async=True)
                        else:
                            copy(tXgX[None, m, None, h], tXrX_g2r[None, m, None, h])
            if const_expr(not self.interleaved):
                cute.arch.cp_async_commit_group()

        cos_vals = tCSrCos.load().to(Float32)
        sin_vals = tCSrSin.load().to(Float32)
        if const_expr(self.conjugate):
            sin_vals = -sin_vals
        rCos = cute.make_rmem_tensor(tCSrCos.shape, Float32)
        rCos.store(cos_vals)
        rSin = cute.make_rmem_tensor(tCSrSin.shape, Float32)
        rSin.store(sin_vals)
        if const_expr(not self.interleaved):
            sX0 = cute.composition(sX, (tiler_mn[0], tiler_mn[1] // 2, self.tile_h))
            sX1 = cute.domain_offset((None, self.dim // 2, None), sX0)
            tCsX0 = thr_copy_cs.partition_D(sX0)
            tCsX1 = thr_copy_cs.partition_D(sX1)
            for h in cutlass.range_constexpr(self.tile_h):
                cute.arch.cp_async_wait_group(self.tile_h - h - 1)
                cute.arch.sync_threads()
                tCrX0 = copy_utils.load_s2r(tCsX0[None, None, None, h])
                tCrX1 = copy_utils.load_s2r(tCsX1[None, None, None, h])
                x0_vals = tCrX0.load().to(Float32)
                x1_vals = tCrX1.load().to(Float32)
                tCrX0.store((x0_vals * cos_vals - x1_vals * sin_vals).to(tCrX0.element_type))
                tCrX1.store((x0_vals * sin_vals + x1_vals * cos_vals).to(tCrX1.element_type))
                if const_expr(is_even_dim):
                    cute.autovec_copy(tCrX0, tCsX0[None, None, None, h])
                else:
                    for k in cutlass.range(cute.size(tCrX0, mode=[2]), unroll_full=True):
                        if pred_cs[0, 0, k]:  # Need predication to avoid overwriting tCsX1
                            cute.autovec_copy(tCrX0[None, None, k], tCsX0[None, None, k, h])
                cute.autovec_copy(tCrX1, tCsX1[None, None, None, h])
            cute.arch.sync_threads()
        else:
            for h in cutlass.range_constexpr(self.tile_h):
                tCrX_f32 = tXrX_g2r[None, None, None, h].to(Float32)
                assert cute.size(tCrX_f32.shape) == cute.size(rCos) * 2
                for i in cutlass.range(cute.size(tCrX_f32.shape) // 2, unroll_full=True):
                    x0, x1 = tCrX_f32[2 * i], tCrX_f32[2 * i + 1]
                    tCrX_f32[2 * i] = x0 * rCos[i] - x1 * rSin[i]
                    tCrX_f32[2 * i + 1] = x0 * rSin[i] + x1 * rCos[i]
                tXrX_g2r[None, None, None, h].store(tCrX_f32.load().to(tXrX_g2r.element_type))

        for h in cutlass.range_constexpr(self.tile_h):
            if const_expr(not self.interleaved):
                tXrX = copy_utils.load_s2r(tXsX[None, None, None, h])
            else:
                tXrX = tXrX_g2r[None, None, None, h]
            if self.tile_h == 1 or h < nheads - head_idx * self.tile_h:
                for m in cutlass.range(cute.size(tXgO, mode=[1]), unroll_full=True):
                    if tXcX[0, m, 0][0] < seq_len:
                        copy(tXrX[None, m, None], tXgO[None, m, None, h])

        if const_expr(self.copy_tail):
            tail_dim = const_expr(self.headdim - self.dim)
            tail_tiler_mnh = (tail_tiler_mn[0], tail_tiler_mn[1], self.tile_h)
            if const_expr(self.is_varlen):
                cTail_shape = (max_seqlen, tail_tiler_mn[1])
            else:
                cTail_shape = (mX.shape[0], tail_tiler_mn[1])
            mX_tail = cute.domain_offset((None, self.dim, None), mX_batch)
            mO_tail = cute.domain_offset((None, self.dim, None), mO_batch)
            gTailX = cute.local_tile(mX_tail, tail_tiler_mnh, (m_idx, 0, head_idx))
            gTailO = cute.local_tile(mO_tail, tail_tiler_mnh, (m_idx, 0, head_idx))
            cTail = cute.local_tile(
                cute.make_identity_tensor(cTail_shape), tail_tiler_mn, (m_idx, 0)
            )
            thr_copy_tail = tiled_copy_tail.get_slice(tidx)
            tTailcTail_full = thr_copy_tail.partition_S(cTail)
            tTailcTail = tTailcTail_full[(0, None), None, None]
            tTailgX = thr_copy_tail.partition_S(gTailX)
            tTailgO = thr_copy_tail.partition_D(gTailO)
            is_even_tail_dim = const_expr(tail_tiler_mn[1] == tail_dim)
            pred_tail = None
            if const_expr(not is_even_tail_dim):
                pred_tail = copy_utils.predicate_k(tTailcTail_full, limit=tail_dim)
            copy_tail = partial(
                copy_utils.copy,
                pred=pred_tail[None, 0, None] if not is_even_tail_dim else None,
            )
            for h in cutlass.range_constexpr(self.tile_h):
                if self.tile_h == 1 or h < nheads - head_idx * self.tile_h:
                    for m in cutlass.range(cute.size(tTailgX, mode=[1]), unroll_full=True):
                        if tTailcTail[0, m, 0][0] < seq_len:
                            tTailrX = cute.make_rmem_tensor_like(tTailgX[None, m, None, h])
                            copy_tail(tTailgX[None, m, None, h], tTailrX)
                            copy_tail(tTailrX, tTailgO[None, m, None, h])

    @staticmethod
    @jit_cache
    def compile(
        dtype,
        cossin_dtype,
        seqlen_offsets_dtype,
        cu_seqlens_dtype,
        dim,
        headdim,
        interleaved,
        conjugate,
        copy_tail,
    ):
        is_varlen = cu_seqlens_dtype is not None
        has_seqlen_offsets = seqlen_offsets_dtype is not None
        batch_sym = cute.sym_int()
        batch_p1_sym = cute.sym_int()
        seqlen_sym = cute.sym_int()
        total_seqlen_sym = cute.sym_int()
        nheads_sym = cute.sym_int()
        x_dim_sym = headdim if copy_tail else cute.sym_int()
        seqlen_ro_sym = cute.sym_int()
        x_shape = (
            (total_seqlen_sym, nheads_sym, x_dim_sym)
            if is_varlen
            else (batch_sym, seqlen_sym, nheads_sym, x_dim_sym)
        )
        x_divby = math.gcd(128 // dtype.width, dim)
        cossin_divby = math.gcd(128 // cossin_dtype.width, dim // 2)
        x_cute = fake_tensor(dtype, x_shape, x_divby)
        out_cute = fake_tensor(dtype, x_shape, x_divby)
        cos_cute = fake_tensor(cossin_dtype, (seqlen_ro_sym, dim // 2), cossin_divby)
        sin_cute = fake_tensor(cossin_dtype, (seqlen_ro_sym, dim // 2), cossin_divby)
        seqlen_offsets_cute = (
            cute.runtime.make_fake_tensor(
                seqlen_offsets_dtype, (batch_sym,), stride=(cute.sym_int64(divisibility=1),)
            )
            if has_seqlen_offsets
            else None
        )
        cu_seqlens_cute = fake_tensor(cu_seqlens_dtype, (batch_p1_sym,)) if is_varlen else None
        return cute.compile(
            RotaryKernel(
                dtype,
                dim,
                headdim,
                interleaved=interleaved,
                conjugate=conjugate,
                copy_tail=copy_tail,
            ),
            x_cute,
            cos_cute,
            sin_cute,
            seqlen_offsets_cute,
            cu_seqlens_cute,
            out_cute,
            Int32(0),  # max_seqlen, just for compilation
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def _launch_rotary(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: Optional[Tensor],
    cu_seqlens: Optional[Tensor],
    out: Tensor,
    max_seqlen: int,
    interleaved: bool,
    conjugate: bool,
) -> None:
    assert x.stride(-1) == 1 and out.stride(-1) == 1, (
        "Rotary vectorized path requires last-dim stride 1"
    )
    assert cos.dtype == sin.dtype and cos.shape == sin.shape
    if x.numel() == 0:
        return
    dtype = torch2cute_dtype_map[x.dtype]
    cossin_dtype = torch2cute_dtype_map[cos.dtype]
    headdim = x.size(-1)
    dim_half = cos.size(1)
    dim = dim_half * 2
    copy_tail = out is not x and dim < headdim
    compile_headdim = headdim if copy_tail else dim
    seqlen_offsets_dtype = (
        torch2cute_dtype_map[seqlen_offsets.dtype] if seqlen_offsets is not None else None
    )
    cu_seqlens_dtype = Int32 if cu_seqlens is not None else None
    RotaryKernel.compile(
        dtype,
        cossin_dtype,
        seqlen_offsets_dtype,
        cu_seqlens_dtype,
        dim,
        compile_headdim,
        interleaved,
        conjugate,
        copy_tail,
    )(x, cos, sin, seqlen_offsets, cu_seqlens, out, max_seqlen)


@cute_op(
    "quack::_rotary_fwd_out",
    mutates_args=("out",),
    device_types="cuda",
    schema="(Tensor x, Tensor cos, Tensor sin, Tensor? seqlen_offsets, Tensor? cu_seqlens, Tensor(a!) out, int max_seqlen, bool interleaved, bool conjugate) -> ()",
)
def _rotary_fwd_out(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: Optional[Tensor],
    cu_seqlens: Optional[Tensor],
    out: Tensor,
    max_seqlen: int,
    interleaved: bool,
    conjugate: bool,
) -> None:
    _launch_rotary(x, cos, sin, seqlen_offsets, cu_seqlens, out, max_seqlen, interleaved, conjugate)


@cute_op(
    "quack::_rotary_fwd_inplace",
    mutates_args=("x",),
    device_types="cuda",
    schema="(Tensor(a!) x, Tensor cos, Tensor sin, Tensor? seqlen_offsets, Tensor? cu_seqlens, int max_seqlen, bool interleaved, bool conjugate) -> ()",
)
def _rotary_fwd_inplace(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: Optional[Tensor],
    cu_seqlens: Optional[Tensor],
    max_seqlen: int,
    interleaved: bool,
    conjugate: bool,
) -> None:
    _launch_rotary(x, cos, sin, seqlen_offsets, cu_seqlens, x, max_seqlen, interleaved, conjugate)


# CustomOpDef.register_effect() is only public in PyTorch 2.10+ (pytorch#163284).
# On 2.8 / 2.9 fall back to the private torch._higher_order_ops.effects API,
# which takes the underlying OpOverload. Collapse this once 2.10 is the floor.
def _register_ordered_effect(op) -> None:
    try:
        from torch._library.custom_ops import EffectType

        op.register_effect(EffectType.ORDERED)
    except ImportError:
        from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

        _register_effectful_op(op._opoverload, _EffectType.ORDERED)


@cute_op(
    "quack::_rotary_inplace_bwd",
    mutates_args=("dout",),
    device_types="cuda",
    schema="(Tensor(a!) dout, Tensor cos, Tensor sin, Tensor? seqlen_offsets, Tensor? cu_seqlens, int? max_seqlen, bool interleaved) -> ()",
)
def _rotary_inplace_bwd(
    dout: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: Optional[Tensor],
    cu_seqlens: Optional[Tensor],
    max_seqlen: Optional[int],
    interleaved: bool,
) -> None:
    # In-place forward can invert the rotation by mutating grad_output directly.
    # Declaring this as a normal mutating op makes AOTAutograd clone grad_output
    # first, so we register it as an ordered effect to keep Dynamo to one kernel.
    max_seqlen = dout.shape[1] if cu_seqlens is None else max_seqlen
    assert max_seqlen is not None
    _launch_rotary(
        dout,
        cos,
        sin,
        seqlen_offsets,
        cu_seqlens,
        dout,
        max_seqlen,
        interleaved,
        conjugate=True,
    )


# mutation declared in the schema (see _rotary_qkv_inplace_bwd note)


def apply_rotary(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: Optional[Tensor] = None,
    cu_seqlens: Optional[Tensor] = None,
    max_seqlen: Optional[int] = None,
    interleaved: bool = False,
    inplace: bool = False,
    conjugate: bool = False,
) -> Tensor:
    """
    Apply rotary embedding to the first rotary_dim dimensions of x.

    x is (batch, seqlen, nheads, headdim) when cu_seqlens is None, otherwise
    (total_seqlen, nheads, headdim). cos/sin are (seqlen_ro, rotary_dim / 2).
    """
    supported_types = {torch.float16, torch.bfloat16, torch.float32}
    assert x.dtype in supported_types, "Unsupported x dtype"
    assert cos.dtype == sin.dtype, "cos and sin must have the same dtype"
    assert cos.dtype in supported_types and sin.dtype in supported_types, (
        "Unsupported cos/sin dtype"
    )
    is_varlen = cu_seqlens is not None
    if not is_varlen:
        _batch, seqlen, _nheads, headdim = x.shape
        launch_max_seqlen = seqlen
    else:
        assert max_seqlen is not None, "If cu_seqlens is passed, max_seqlen must be passed"
        assert cu_seqlens.dtype == torch.int32, "cu_seqlens must have dtype torch.int32"
        total_seqlen, _nheads, headdim = x.shape
        seqlen = max_seqlen
        launch_max_seqlen = int(max_seqlen)
    seqlen_ro, rotary_dim_half = cos.shape
    rotary_dim = rotary_dim_half * 2
    assert rotary_dim <= headdim, "rotary_dim must be <= headdim"
    assert headdim <= 512, "Only support headdim <= 512"
    assert headdim % 8 == 0, "headdim must be divisible by 8"
    assert rotary_dim % 8 == 0, "rotary_dim must be divisible by 8"
    assert seqlen_ro >= seqlen, "seqlen_ro must be >= seqlen"

    cos, sin = _ensure_last_dim_contiguous(cos), _ensure_last_dim_contiguous(sin)
    out = x if inplace else torch.empty_like(x)
    if inplace:
        _rotary_fwd_inplace(
            x,
            cos,
            sin,
            seqlen_offsets,
            cu_seqlens,
            launch_max_seqlen,
            interleaved,
            conjugate,
        )
    else:
        _rotary_fwd_out(
            x,
            cos,
            sin,
            seqlen_offsets,
            cu_seqlens,
            out,
            launch_max_seqlen,
            interleaved,
            conjugate,
        )
    return out


class ApplyRotaryEmb(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        interleaved: bool = False,
        inplace: bool = False,
        seqlen_offsets: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
    ):
        out = apply_rotary(
            x,
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            interleaved=interleaved,
            inplace=inplace,
        )
        ctx.save_for_backward(cos, sin, cu_seqlens, seqlen_offsets)
        ctx.interleaved = interleaved
        ctx.inplace = inplace
        ctx.max_seqlen = max_seqlen
        return out if not inplace else x

    @staticmethod
    def backward(ctx, do):
        cos, sin, cu_seqlens, seqlen_offsets = ctx.saved_tensors
        if ctx.inplace:
            cos, sin = _ensure_last_dim_contiguous(cos), _ensure_last_dim_contiguous(sin)
            _rotary_inplace_bwd(
                do, cos, sin, seqlen_offsets, cu_seqlens, ctx.max_seqlen, ctx.interleaved
            )
            dx = do
        else:
            dx = apply_rotary(
                do,
                cos,
                sin,
                seqlen_offsets=seqlen_offsets,
                cu_seqlens=cu_seqlens,
                max_seqlen=ctx.max_seqlen,
                interleaved=ctx.interleaved,
                inplace=False,
                conjugate=True,
            )
        return dx, None, None, None, None, None, None, None


def apply_rotary_emb(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    interleaved: bool = False,
    inplace: bool = False,
    seqlen_offsets: Optional[Tensor] = None,
    cu_seqlens: Optional[Tensor] = None,
    max_seqlen: Optional[int] = None,
) -> Tensor:
    return ApplyRotaryEmb.apply(
        x, cos, sin, interleaved, inplace, seqlen_offsets, cu_seqlens, max_seqlen
    )


apply_rotary_emb_func = apply_rotary_emb


def _mark_dirty(ctx, tensor: Tensor) -> None:
    # This custom autograd Function returns the same storage it mutates, so
    # mark_dirty is the correct contract. Eager PyTorch rejects mark_dirty on a
    # leaf requiring grad ("a leaf Variable ... used in an in-place operation"),
    # but the public in-place rotary API has historically accepted that case.
    # Since torch 2.13, Dynamo replays mark_dirty through the real autograd
    # apply (AutogradFunctionApply.setup_context), which enforces the same
    # leaf check under compile, so the skip must apply there too; the input
    # mutation is still visible to the compiler via the mutates_args custom op.
    if not (tensor.requires_grad and tensor.is_leaf):
        ctx.mark_dirty(tensor)


def _apply_rotary_qkv_inplace(
    qkv: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: Optional[Tensor],
    num_heads_q: int,
    interleaved: bool,
    conjugate: bool,
    cu_seqlens: Optional[Tensor] = None,
    max_seqlen: Optional[int] = None,
    headdim: Optional[int] = None,
) -> None:
    if headdim is not None and qkv.shape[-1] != headdim:
        # flat packed layout (..., nheads * headdim): the head view happens
        # here, inside the custom op, so callers can pass the projection
        # output itself — mark_dirty on a non-view input keeps autograd's
        # rebase free (a dirtied *view* routes gradients through CopySlices:
        # clone + copy-back around every backward call)
        assert qkv.shape[-1] % headdim == 0
        qkv = qkv.view(*qkv.shape[:-1], qkv.shape[-1] // headdim, headdim)
    if cu_seqlens is not None and qkv.dim() == 4:
        # dense-shaped (batch, seqlen, nheads, headdim) with cu_seqlens:
        # varlen over the flattened batch (contiguous input, so a view)
        qkv = qkv.view(-1, qkv.shape[2], qkv.shape[3])
    if qkv.dim() == 3:
        # varlen: (total_seqlen, nheads, headdim) with per-sequence boundaries
        # from cu_seqlens (GQA packed layout, like the 4-dim path)
        assert cu_seqlens is not None, "3-dim qkv requires cu_seqlens (varlen)"
        num_heads_k = (qkv.shape[1] - num_heads_q) // 2
        assert qkv.shape[1] == num_heads_q + 2 * num_heads_k
        qk = qkv[:, : num_heads_q + num_heads_k]
        apply_rotary(
            qk,
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            interleaved=interleaved,
            inplace=True,
            conjugate=conjugate,
        )
    elif qkv.dim() == 5:
        batch, seqlen, three, nheads, headdim = qkv.shape
        assert three == 3
        if qkv.is_contiguous():
            qk = qkv[:, :, :2].reshape(batch, seqlen, 2 * nheads, headdim)
            apply_rotary(
                qk,
                cos,
                sin,
                seqlen_offsets=seqlen_offsets,
                interleaved=interleaved,
                inplace=True,
                conjugate=conjugate,
            )
        else:
            # The packed QK reshape is only a view for contiguous QKV. Keep
            # non-contiguous inputs correct by rotating Q and K separately.
            apply_rotary(
                qkv[:, :, 0],
                cos,
                sin,
                seqlen_offsets=seqlen_offsets,
                interleaved=interleaved,
                inplace=True,
                conjugate=conjugate,
            )
            apply_rotary(
                qkv[:, :, 1],
                cos,
                sin,
                seqlen_offsets=seqlen_offsets,
                interleaved=interleaved,
                inplace=True,
                conjugate=conjugate,
            )
    else:
        assert qkv.dim() == 4
        num_heads_k = (qkv.shape[2] - num_heads_q) // 2
        assert qkv.shape[2] == num_heads_q + 2 * num_heads_k
        qk = qkv[:, :, : num_heads_q + num_heads_k]
        apply_rotary(
            qk,
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            interleaved=interleaved,
            inplace=True,
            conjugate=conjugate,
        )


# Keep the QKV view/reshape work behind this mutating custom op. Dynamo's
# custom-autograd tracing still fails when the packed-QK GQA path is inlined.
@cute_op(
    "quack::_rotary_qkv_inplace",
    mutates_args=("qkv",),
    device_types="cuda",
    schema="(Tensor(a!) qkv, Tensor cos, Tensor sin, Tensor? seqlen_offsets, int num_heads_q, bool interleaved, bool conjugate, Tensor? cu_seqlens, int? max_seqlen, int? headdim) -> ()",
)
def _rotary_qkv_inplace(
    qkv: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: Optional[Tensor],
    num_heads_q: int,
    interleaved: bool,
    conjugate: bool,
    cu_seqlens: Optional[Tensor],
    max_seqlen: Optional[int],
    headdim: Optional[int],
) -> None:
    _apply_rotary_qkv_inplace(
        qkv,
        cos,
        sin,
        seqlen_offsets,
        num_heads_q,
        interleaved,
        conjugate,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        headdim=headdim,
    )


@cute_op(
    "quack::_rotary_qkv_inplace_bwd",
    mutates_args=("dqkv",),
    device_types="cuda",
    schema="(Tensor(a!) dqkv, Tensor cos, Tensor sin, Tensor? seqlen_offsets, int num_heads_q, bool interleaved, Tensor? cu_seqlens, int? max_seqlen, int? headdim) -> ()",
)
def _rotary_qkv_inplace_bwd(
    dqkv: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: Optional[Tensor],
    num_heads_q: int,
    interleaved: bool,
    cu_seqlens: Optional[Tensor],
    max_seqlen: Optional[int],
    headdim: Optional[int],
) -> None:
    _apply_rotary_qkv_inplace(
        dqkv,
        cos,
        sin,
        seqlen_offsets,
        num_heads_q,
        interleaved,
        conjugate=True,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        headdim=headdim,
    )


# The backward consumes and mutates grad_output in place, declared as a normal
# mutating custom op (Tensor(a!) + mutates_args) so functionalization gives it
# auto_functionalized_v2 form: downstream reads become getitem DATAFLOW edges.
# The earlier ordered-effect registration (chosen to dodge functionalization's
# clone) hid the mutation from graph transforms entirely — any pass that
# reorders by data deps (inductor's fx comm-overlap movers, the legacy comm
# scheduler passes) could hoist consumers of dqkv above the in-place rotation,
# silently corrupting the wqkv gradient chain (bisected at 180m/8xH100,
# 2026-07-27). The clone the effect route avoided is eliminated by inductor's
# reinplacing when the pre-rotation dqkv has no other readers — the normal
# case (attention-bwd output feeds only this op).


class ApplyRotaryEmbQKV_(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: Tensor,
        cos: Tensor,
        sin: Tensor,
        interleaved=False,
        seqlen_offsets=None,
        num_heads_q=0,
        cu_seqlens=None,
        max_seqlen=None,
        headdim=None,
    ):
        num_heads_q = int(num_heads_q)
        _rotary_qkv_inplace(
            qkv,
            cos,
            sin,
            seqlen_offsets,
            num_heads_q,
            interleaved,
            conjugate=False,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            headdim=headdim,
        )
        ctx.save_for_backward(cos, sin, seqlen_offsets, cu_seqlens)
        ctx.interleaved = interleaved
        ctx.num_heads_q = num_heads_q
        ctx.max_seqlen = max_seqlen
        ctx.headdim = headdim
        _mark_dirty(ctx, qkv)
        return qkv

    @staticmethod
    def backward(ctx, dqkv):
        cos, sin, seqlen_offsets, cu_seqlens = ctx.saved_tensors
        _rotary_qkv_inplace_bwd(
            dqkv,
            cos,
            sin,
            seqlen_offsets,
            ctx.num_heads_q,
            ctx.interleaved,
            cu_seqlens=cu_seqlens,
            max_seqlen=ctx.max_seqlen,
            headdim=ctx.headdim,
        )
        return dqkv, None, None, None, None, None, None, None, None


def apply_rotary_emb_qkv_(
    qkv: Tensor,
    cos: Tensor,
    sin: Tensor,
    interleaved: bool = False,
    seqlen_offsets: Optional[Tensor] = None,
    num_heads_q: Optional[int] = None,
    cu_seqlens: Optional[Tensor] = None,
    max_seqlen: Optional[int] = None,
    headdim: Optional[int] = None,
) -> Tensor:
    if not torch.is_grad_enabled():
        # No-grad fast path: skip the autograd.Function entirely — no ctx to
        # build (save_for_backward would pin cos/sin for nothing) and no
        # mark_dirty. The latter also matters under torch.compile: Dynamo's
        # no_grad trace inlines Function.forward without the apply machinery,
        # and ctx.mark_dirty there is an unrecoverable graph break — inside a
        # module loop it makes Dynamo skip the CALLING frame's code object
        # process-wide, so one eval pass permanently shatters the compiled
        # training graph too.
        _rotary_qkv_inplace(
            qkv,
            cos,
            sin,
            seqlen_offsets,
            int(num_heads_q or 0),
            interleaved,
            conjugate=False,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            headdim=headdim,
        )
        return qkv

    if headdim is not None:
        # flat packed layout: (batch, seqlen, nheads * headdim) or
        # (total_seqlen, nheads * headdim) — the head view (and, with
        # cu_seqlens, the batch flatten) happens inside the custom op, so the
        # projection output can be passed directly. mark_dirty then sees a
        # non-view input, keeping autograd's rebase free of the CopySlices
        # clone + copy-back that a dirtied view pays in backward.
        assert num_heads_q is not None
        assert qkv.shape[-1] % headdim == 0
        assert cu_seqlens is None or max_seqlen is not None
        return ApplyRotaryEmbQKV_.apply(
            qkv,
            cos,
            sin,
            interleaved,
            seqlen_offsets,
            int(num_heads_q),
            cu_seqlens,
            max_seqlen,
            headdim,
        )

    if qkv.dim() == 5:
        return ApplyRotaryEmbQKV_.apply(qkv, cos, sin, interleaved, seqlen_offsets, 0)

    if qkv.dim() == 3:
        # varlen: (total_seqlen, nheads, headdim) + cu_seqlens boundaries
        assert cu_seqlens is not None and max_seqlen is not None and num_heads_q is not None
        return ApplyRotaryEmbQKV_.apply(
            qkv, cos, sin, interleaved, seqlen_offsets, int(num_heads_q), cu_seqlens, max_seqlen
        )

    assert qkv.dim() == 4
    assert num_heads_q is not None
    num_heads_q = int(num_heads_q)
    return ApplyRotaryEmbQKV_.apply(
        qkv,
        cos,
        sin,
        interleaved,
        seqlen_offsets,
        num_heads_q,
    )


class ApplyRotaryEmbKV_(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        kv: Tensor,
        cos: Tensor,
        sin: Tensor,
        interleaved: bool = False,
        seqlen_offsets: Optional[Tensor] = None,
    ):
        batch, seqlen, two, nheads, headdim = kv.shape
        assert two == 2
        apply_rotary(
            kv[:, :, 0],
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            interleaved=interleaved,
            inplace=True,
        )
        ctx.save_for_backward(cos, sin, seqlen_offsets)
        ctx.interleaved = interleaved
        return kv

    @staticmethod
    def backward(ctx, dkv):
        cos, sin, seqlen_offsets = ctx.saved_tensors
        dk = apply_rotary(
            dkv[:, :, 0],
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            interleaved=ctx.interleaved,
            inplace=False,
            conjugate=True,
        )
        dkv = torch.stack([dk, dkv[:, :, 1]], dim=2)
        return dkv, None, None, None, None


def apply_rotary_emb_kv_(
    kv: Tensor,
    cos: Tensor,
    sin: Tensor,
    interleaved: bool = False,
    seqlen_offsets: Optional[Tensor] = None,
) -> Tensor:
    return ApplyRotaryEmbKV_.apply(kv, cos, sin, interleaved, seqlen_offsets)
