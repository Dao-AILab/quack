# Copyright (c) 2025-2026, Tri Dao.
# Given a 2D array of partial squared sums, compute rstd[m] = rsqrt(sum_n(x[m,n]) * scale + eps).
# This is the second kernel in a gemm_rms fused pipeline where the first GEMM kernel
# writes per-tile partial sums of squares.

import math
from typing import Optional, Type

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, const_expr

import torch
from torch import Tensor

import quack.copy_utils as copy_utils
from quack.compile_utils import (
    ensure_last_dim_contiguous,
    make_fake_tensor as fake_tensor,
    validate_writable_output,
)
from quack.reduce import row_reduce
from quack.reduction_base import ReductionBase
from quack.cache import jit_cache
from quack.cute_dsl_utils import torch2cute_dtype_map
from quack.dispatch import FREE, BODY, Dispatch, Launch, key_vecsize
from quack.dispatch import arg as op_arg, scalar as op_scalar
from quack.dsl import cute_op


class RmsFinalReduce(ReductionBase):
    """Reduce partial squared sums and compute rstd: rstd[m] = rsqrt(sum_n(x[m,n]) * scale + eps).

    Inherits from ReductionBase for tiled copy, reduction buffer, and cluster support.
    """

    def __init__(self, dtype: Type[cutlass.Numeric], N: int, vecsize: Optional[int] = None):
        super().__init__(dtype, N, stage=1)
        self.vecsize = math.gcd(N, 128 // dtype.width) if vecsize is None else vecsize

    def _threads_per_row(self):
        N = self.N
        for limit, threads in [(64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128)]:
            if N <= limit:
                return threads
        return 256

    def _set_cluster_n(self):
        self.cluster_n = 1

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mRstd: cute.Tensor,
        scale: Float32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        assert mX.element_type == self.dtype
        self._set_cluster_n()
        tiled_copy, tiler_mn, threads_per_row = self._get_tiled_copy(vecsize=self.vecsize)
        num_threads = tiled_copy.size
        self.kernel(mX, mRstd, scale, eps, tiler_mn, tiled_copy, threads_per_row).launch(
            grid=[cute.ceil_div(mX.shape[0], tiler_mn[0]), 1, 1],
            block=[num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mRstd: cute.Tensor,
        scale: Float32,
        eps: Float32,
        tiler_mn: cute.Shape,
        tiled_copy: cute.TiledCopy,
        threads_per_row: cutlass.Constexpr[int],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tv_layout = tiled_copy.layout_tv_tiled

        smem = cutlass.memory.SmemAllocator()
        reduction_buffer, mbar_ptr = self._allocate_reduction_buffer_and_mbar(smem, tv_layout)

        shape = mX.shape
        idX = cute.make_identity_tensor(shape)
        gX = cute.local_tile(mX, tiler_mn, (bidx, 0))
        cX = cute.local_tile(idX, tiler_mn, (bidx, 0))

        thr_copy = tiled_copy.get_slice(tidx)
        tXgX = thr_copy.partition_S(gX)
        tXcX = thr_copy.partition_S(cX)[(0, None), None, None]

        tXrX = cute.make_rmem_tensor_like(tXgX)
        cute.filter_zeros(tXrX).fill(0)

        is_even_N = const_expr(shape[1] == tiler_mn[1])
        tXpX = (
            copy_utils.predicate_k(thr_copy.partition_S(cX), limit=shape[1])
            if not is_even_N
            else None
        )

        row = tXcX[0][0]
        if row < shape[0]:
            copy_utils.copy(tXgX, tXrX, pred=tXpX)
        x = tXrX.load().to(Float32)

        sum_x = row_reduce(
            x,
            cute.ReductionOp.ADD,
            threads_per_row,
            reduction_buffer[None, None, 0],
            mbar_ptr,
            init_val=0.0,
        )
        rstd = cute.math.rsqrt(sum_x * scale + eps, fastmath=True)
        if tXcX[0][1] == 0 and row < shape[0]:
            mRstd[row] = rstd


@jit_cache
def _compile_rms_final_reduce(dtype, N, vecsize=None):
    batch_sym = cute.sym_int()
    div = math.gcd(128 // dtype.width, N) if vecsize is None else vecsize
    x_cute = fake_tensor(dtype, (batch_sym, N), div)
    rstd_cute = fake_tensor(Float32, (batch_sym,))
    return cute.compile(
        RmsFinalReduce(dtype, N, vecsize=div),
        x_cute,
        rstd_cute,
        Float32(0),  # scale
        Float32(0),  # eps
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _rms_final_reduce_resolve(k):
    """Kernel choice from the call's key alone; anything unusual takes the Python body."""
    x, rstd = k.x, k.rstd
    if x.dtype not in _SUPPORTED_DTYPES or x.ndim != 2 or x.empty:
        return BODY
    if rstd.ndim != 1 or rstd.dtype != torch.float32 or not rstd.same_size(0, x, 0):
        return BODY
    N = x.size(1)
    if not rstd.contiguous or not x.rows_contiguous():
        return BODY
    dtype = torch2cute_dtype_map[x.dtype]
    vecsize = key_vecsize(N, x)
    fn = (
        _compile_rms_final_reduce(dtype, N)
        if vecsize == math.gcd(128 // dtype.width, N)
        else _compile_rms_final_reduce(dtype, N, vecsize)
    )
    return Launch(fn, (op_arg("x"), op_arg("rstd"), op_scalar("scale"), op_scalar("eps")))


@cute_op(
    "quack::rms_final_reduce_out",
    mutates_args=("rstd",),
    device_types="cuda",
    dispatch=Dispatch(
        _rms_final_reduce_resolve,
        dims={"x": {0: FREE}, "rstd": {0: FREE}},
        pass_scalars=("scale", "eps"),
    ),
)
def _rms_final_reduce_out(
    x: Tensor,
    rstd: Tensor,
    scale: float,
    eps: float,
) -> None:
    """Compute rstd[m] = rsqrt(sum_n(x[m, n]) * scale + eps)."""
    if not x.is_cuda or rstd.device != x.device:
        raise ValueError(
            f"x and rstd must be on the same CUDA device, got {x.device} and {rstd.device}"
        )
    if x.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"rms_final_reduce supports {_SUPPORTED_DTYPES}, got {x.dtype}")
    if rstd.ndim != 1 or rstd.shape[0] != x.shape[0]:
        raise ValueError(
            f"rstd must be a 1D tensor of length {x.shape[0]}, got shape={tuple(rstd.shape)}"
        )
    if x.shape[0] == 0:
        validate_writable_output(rstd, "rstd")
        return
    N = x.shape[1]
    if N == 0:
        validate_writable_output(rstd, "rstd")
        fill_val = float("inf") if eps == 0.0 else (float("nan") if eps < 0.0 else eps**-0.5)
        rstd.fill_(fill_val)
        return
    validate_writable_output(rstd, "rstd")
    # What _rms_final_reduce_resolve could not launch for want of unit strides.
    _rms_final_reduce_out.launch(ensure_last_dim_contiguous(x), rstd, scale, eps)


def rms_final_reduce(
    x: Tensor,  # (M, N) partial squared sums
    scale: float,  # typically 1.0 / total_columns
    eps: float = 1e-6,
) -> Tensor:
    """Compute rstd[m] = rsqrt(sum_n(x[m, n]) * scale + eps)."""
    assert x.ndim == 2
    M = x.shape[0]
    rstd = torch.empty(M, dtype=torch.float32, device=x.device)
    _rms_final_reduce_out(x, rstd, scale, eps)
    return rstd
