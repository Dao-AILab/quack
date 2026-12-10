# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.

import math
from typing import Optional, Type
from functools import partial

import torch

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Int64, Float32, const_expr

import quack.utils as utils
import quack.copy_utils as copy_utils
from quack.compile_utils import (
    common_vecsize,
    default_vecsize,
    ensure_last_dim_contiguous,
    make_fake_tensor as fake_tensor,
    validate_writable_output,
)
from quack.dsl import Kernel, cute_op, is_static, to_static
from quack.reduce import row_reduce, online_softmax_reduce
from quack.reduction_base import ReductionBase
from quack.cache import jit_cache
from quack.cute_dsl_utils import max_cluster_size, torch2cute_dtype_map


def _align_up(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


class Softmax(ReductionBase):
    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        N: int,
        online_softmax: bool = True,
        vecsize: Optional[int] = None,
    ):
        # 2 stages: 1 for max, 1 for sum
        super().__init__(
            dtype,
            N,
            stage=2 if not online_softmax else 1,
            reduction_dtype=Float32 if not online_softmax else Int64,
        )
        self.online_softmax = online_softmax
        self._vecsize = vecsize

    @staticmethod
    def _threads_per_row_for(N: int) -> int:
        for limit, threads in [(64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128)]:
            if N <= limit:
                return threads
        return 256

    def _threads_per_row(self):
        return self._threads_per_row_for(self.N)

    @staticmethod
    def _compute_cluster_n(arch_major: int, dtype_width: int, N: int) -> int:
        # SM8x (Ampere/Ada) lacks cluster support
        if arch_major < 9:
            return 1
        max_cluster = max_cluster_size(arch_major)
        if arch_major == 12 and dtype_width >= 32:
            # SM12x 99 KB SMEM: fp32 needs tighter clustering (same limits as fp16)
            thresholds = [(16 * 1024, 1), (32 * 1024, 2), (64 * 1024, 4), (128 * 1024, 8)]
        elif dtype_width == 16:
            thresholds = [(16 * 1024, 1), (32 * 1024, 2), (64 * 1024, 4), (128 * 1024, 8)]
        else:
            thresholds = [(32 * 1024, 1), (64 * 1024, 2), (128 * 1024, 4), (256 * 1024, 8)]
        for limit, cluster in thresholds:
            if N <= limit:
                return cluster
        return max_cluster

    def _set_cluster_n(self):
        arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
        self.cluster_n = self._compute_cluster_n(arch.major, self.dtype.width, self.N)

    @classmethod
    def smem_bytes(
        cls,
        dtype_width: int,
        N: int,
        vecsize: int,
        arch_major: int,
        online_softmax: bool = True,
    ) -> int:
        """Exact per-CTA dynamic SMEM bytes allocated by ``Softmax.kernel``."""
        tpr = cls._threads_per_row_for(N)
        num_threads = 128 if N <= 16384 else 256
        cluster_n = cls._compute_cluster_n(arch_major, dtype_width, N)
        cluster_n = min(cluster_n, max(1, (N // vecsize) // tpr))
        num_blocks_N = (N // vecsize + tpr * cluster_n - 1) // (tpr * cluster_n)
        tiler_m = num_threads // tpr
        tiler_n = vecsize * num_blocks_N * tpr
        stage = 1 if online_softmax else 2
        red_bytes = 8 if online_softmax else 4
        smem = tiler_m * tiler_n * (dtype_width // 8)
        smem = _align_up(smem, 8) + (num_threads // 32) * cluster_n * stage * red_bytes
        if cluster_n > 1:
            smem = _align_up(smem, 8) + 8 * stage
        return smem

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mO: cute.Tensor,
        stream: cuda.CUstream,
    ):
        assert mX.element_type == self.dtype
        self._set_cluster_n()
        largest_dtype_width = const_expr(max(t.element_type.width for t in [mX, mO]))
        vecsize = const_expr(
            self._vecsize
            if self._vecsize is not None
            else math.gcd(self.N, 128 // largest_dtype_width)
        )
        self._cap_cluster_n(vecsize)
        tiled_copy, tiler_mn, threads_per_row = self._get_tiled_copy(vecsize=vecsize)
        num_threads = tiled_copy.size
        self.kernel(mX, mO, tiler_mn, tiled_copy, threads_per_row, vecsize).launch(
            grid=[cute.ceil_div(mX.shape[0], tiler_mn[0]), self.cluster_n, 1],
            block=[num_threads, 1, 1],
            cluster=[1, self.cluster_n, 1] if const_expr(self.cluster_n > 1) else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mO: cute.Tensor,
        tiler_mn: cute.Shape,
        tiled_copy: cute.TiledCopy,
        threads_per_row: cutlass.Constexpr[int],
        vecsize: cutlass.Constexpr[int],
    ):
        tv_layout = tiled_copy.layout_tv_tiled

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cluster_y = const_expr(0) if const_expr(self.cluster_n == 1) else cute.arch.block_idx()[1]

        shape = (cute.size(mX, mode=[0]), self.N)
        idX = cute.make_identity_tensor(shape)
        # slice for CTAs
        gX, gO, cX = [cute.local_tile(mT, tiler_mn, (bidx, cluster_y)) for mT in (mX, mO, idX)]

        smem = cutlass.memory.SmemAllocator()
        sX = smem.allocate_tensor(
            mX.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
        )
        reduction_buffer, mbar_ptr = self._allocate_reduction_buffer_and_mbar(smem, tv_layout)

        thr_copy_X = tiled_copy.get_slice(tidx)

        tXgX = thr_copy_X.partition_S(gX)
        tXsX = thr_copy_X.partition_D(sX)
        tXgO = thr_copy_X.partition_D(gO)
        tXcX = thr_copy_X.partition_S(cX)[(0, None), None, None]
        tXrX, tXrO = [cute.make_rmem_tensor_like(thr) for thr in (tXgX, tXgO)]

        is_even_N = const_expr(shape[1] == tiler_mn[1] * self.cluster_n)
        tXpX = (
            None
            if is_even_N
            else copy_utils.predicate_k(thr_copy_X.partition_S(cX), limit=shape[1])
        )
        # Each copy will use the same predicate
        copy = partial(copy_utils.copy, pred=tXpX)

        num_warps = cute.size(tiled_copy) // cute.arch.WARP_SIZE
        self._initialize_cluster(tidx, mbar_ptr, num_warps)

        # cp.async requires >= 4 bytes (32 bits) per copy transaction.
        use_async = const_expr(vecsize * mX.element_type.width >= 32)
        if tXcX[0][0] < shape[0]:
            copy(tXgX, tXsX, is_async=use_async)
        if const_expr(use_async):
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        # Fill OOB values with -inf
        if const_expr(not is_even_N):
            utils.fill_oob(tXsX, tXpX, -tXsX.element_type.inf)

        cute.autovec_copy(tXsX, tXrX)
        x = tXrX.load().to(cute.Float32)
        if const_expr(not self.online_softmax):
            max_x = row_reduce(
                x,
                cute.ReductionOp.MAX,
                threads_per_row,
                reduction_buffer[None, None, 0],
                mbar_ptr + 0 if const_expr(self.cluster_n > 1) else None,
                init_val=-Float32.inf,
                hook_fn=cute.arch.cluster_wait if const_expr(self.cluster_n > 1) else None,
            )
            log2_e = math.log2(math.e)
            max_x_safe = Float32(0.0) if max_x == -Float32.inf else max_x
            # Scale before subtracting so the per-element op compiles to a single FFMA.
            exp_x = cute.math.exp2(x * log2_e - (max_x_safe * log2_e), fastmath=True)
            denom = row_reduce(
                exp_x,
                cute.ReductionOp.ADD,
                threads_per_row,
                reduction_buffer[None, None, 1],
                mbar_ptr + 1 if const_expr(self.cluster_n > 1) else None,
                init_val=0.0,
            )
        else:
            max_x, denom, exp_x = online_softmax_reduce(
                x,
                threads_per_row,
                reduction_buffer[None, None, 0],
                mbar_ptr,
                hook_fn=cute.arch.cluster_wait if const_expr(self.cluster_n > 1) else None,
                return_exp_x=True,
            )
        # y = exp_x * (1.0 / denom)
        y = exp_x * cute.arch.rcp_approx(denom)
        tXrO.store(y.to(tXrO.element_type))
        if tXcX[0][0] < shape[0]:
            copy(tXrO, tXgO)

    @staticmethod
    @jit_cache
    def compile(dtype, out_dtype, N, vecsize=None):
        batch_sym = cute.sym_int()
        div = default_vecsize(N, dtype, out_dtype) if vecsize is None else vecsize
        x_cute, out_cute = [fake_tensor(dt, (batch_sym, N), div) for dt in [dtype, out_dtype]]
        return cute.compile(
            Softmax(dtype, N, vecsize=div),
            x_cute,
            out_cute,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


_SOFTMAX_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _softmax_fwd_cpp(x: torch.Tensor, out: torch.Tensor):
    if x.dim() != 2 or out.dim() != 2 or x.shape != out.shape:
        return None
    if (
        x.device.type != "cuda"
        or x.dtype not in _SOFTMAX_DTYPES
        or out.dtype not in _SOFTMAX_DTYPES
    ):
        return None
    N = x.size(1)
    if not is_static(N) or N <= 0:
        return None
    N = to_static(N)
    dt, odt = torch2cute_dtype_map[x.dtype], torch2cute_dtype_map[out.dtype]
    div = default_vecsize(N, dt, odt)
    from quack.torch_ffi import get_target_smem_info

    arch_major, _, smem_cap = get_target_smem_info(x.device.index or 0)
    if smem_cap <= 0 or Softmax.smem_bytes(dt.width, N, div, arch_major) > smem_cap:
        return None
    return Kernel(Softmax.compile, (dt, odt, N), (x, out), div=div)


@cute_op("quack::_softmax_fwd", mutates_args={"out"}, cpp=_softmax_fwd_cpp)
def _softmax_fwd(x: torch.Tensor, out: torch.Tensor) -> None:
    """Softmax forward pass.
    Args:
        x: Input tensor of shape (M, N)
    Returns:
        Softmax output tensor of same shape as x
    """
    assert x.dim() == 2, "Input must be 2D"
    assert x.dtype in [torch.float16, torch.bfloat16, torch.float32], "Unsupported dtype"
    if x.numel() == 0:
        assert out.dim() == 2 and out.shape == x.shape, "out must match x shape"
        return
    N = x.size(1)
    dtype, out_dtype = torch2cute_dtype_map[x.dtype], torch2cute_dtype_map[out.dtype]
    key = (dtype, out_dtype, N)
    if (compiled := Softmax.compile.cache.get(key)) is not None:
        try:
            compiled(x, out)
            return
        except ValueError:
            pass
    assert out.dim() == 2 and out.shape == x.shape, "out must match x shape"
    validate_writable_output(out, "out")
    x = ensure_last_dim_contiguous(x)
    vecsize = common_vecsize(N, x, out)
    max_vec = math.gcd(128 // max(dtype.width, out_dtype.width), N)
    (Softmax.compile(*key) if vecsize == max_vec else Softmax.compile(*key, vecsize))(x, out)


def softmax_fwd(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _softmax_fwd(x, out)
    return out


class SoftmaxBackward(ReductionBase):
    def __init__(self, dtype: Type[cutlass.Numeric], N: int, vecsize: Optional[int] = None):
        # 1 stage for computing dot product
        super().__init__(dtype, N, stage=1, reduction_dtype=Float32)
        self._vecsize = vecsize

    @staticmethod
    def _threads_per_row_for(N: int) -> int:
        for limit, threads in [(64, 8), (128, 16), (3072, 32), (6144, 64), (8192, 128)]:
            if N <= limit:
                return threads
        return 256

    def _threads_per_row(self):
        return self._threads_per_row_for(self.N)

    @staticmethod
    def _compute_cluster_n(arch_major: int, dtype_width: int, N: int) -> int:
        # SM8x (Ampere/Ada) lacks cluster support
        if arch_major < 9:
            return 1
        max_cluster = max_cluster_size(arch_major)
        if arch_major == 12 and dtype_width >= 32:
            # SM12x 99 KB SMEM: fp32 bwd has 2 SMEM tensors, needs tighter clustering
            thresholds = [(8 * 1024, 1), (16 * 1024, 2), (32 * 1024, 4), (64 * 1024, 8)]
        else:
            thresholds = [(16 * 1024, 1), (32 * 1024, 2), (64 * 1024, 4), (128 * 1024, 8)]
        for limit, cluster in thresholds:
            if N <= limit:
                return cluster
        return max_cluster

    def _set_cluster_n(self):
        arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
        self.cluster_n = self._compute_cluster_n(arch.major, self.dtype.width, self.N)

    @staticmethod
    def _num_threads_for(N: int) -> int:
        return 128 if N <= 8192 else 256

    def _num_threads(self):
        return self._num_threads_for(self.N)

    @classmethod
    def smem_bytes(
        cls,
        dy_width: int,
        y_width: int,
        N: int,
        vecsize: int,
        arch_major: int,
    ) -> int:
        """Exact per-CTA dynamic SMEM bytes allocated by ``SoftmaxBackward.kernel``."""
        tpr = cls._threads_per_row_for(N)
        num_threads = cls._num_threads_for(N)
        cluster_n = cls._compute_cluster_n(arch_major, dy_width, N)
        cluster_n = min(cluster_n, max(1, (N // vecsize) // tpr))
        num_blocks_N = (N // vecsize + tpr * cluster_n - 1) // (tpr * cluster_n)
        tiler_m = num_threads // tpr
        tiler_n = vecsize * num_blocks_N * tpr
        smem = tiler_m * tiler_n * (dy_width // 8)
        smem = _align_up(smem, 16) + tiler_m * tiler_n * (y_width // 8)
        smem = _align_up(smem, 8) + (num_threads // 32) * cluster_n * 4
        if cluster_n > 1:
            smem = _align_up(smem, 8) + 8
        return smem

    @cute.jit
    def __call__(
        self,
        mdY: cute.Tensor,
        mY: cute.Tensor,
        mdX: cute.Tensor,
        stream: cuda.CUstream,
    ):
        assert mdY.element_type == self.dtype
        self._set_cluster_n()
        largest_dtype_width = const_expr(max(t.element_type.width for t in [mdY, mY, mdX]))
        vecsize = const_expr(
            self._vecsize
            if self._vecsize is not None
            else math.gcd(self.N, 128 // largest_dtype_width)
        )
        self._cap_cluster_n(vecsize)
        tiled_copy, tiler_mn, threads_per_row = self._get_tiled_copy(vecsize=vecsize)
        num_threads = tiled_copy.size
        self.kernel(mdY, mY, mdX, tiler_mn, tiled_copy, threads_per_row, vecsize).launch(
            grid=[cute.ceil_div(mdY.shape[0], tiler_mn[0]), self.cluster_n, 1],
            block=[num_threads, 1, 1],
            cluster=[1, self.cluster_n, 1] if const_expr(self.cluster_n > 1) else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mdY: cute.Tensor,
        mY: cute.Tensor,
        mdX: cute.Tensor,
        tiler_mn: cute.Shape,
        tiled_copy: cute.TiledCopy,
        threads_per_row: cutlass.Constexpr[int],
        vecsize: cutlass.Constexpr[int],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cluster_y = const_expr(0) if const_expr(self.cluster_n == 1) else cute.arch.block_idx()[1]
        tv_layout = tiled_copy.layout_tv_tiled

        shape = (cute.size(mdY, mode=[0]), self.N)
        idX = cute.make_identity_tensor(shape)
        # slice for CTAs
        gdY, gY, gdX, cX = [
            cute.local_tile(mT, tiler_mn, (bidx, cluster_y)) for mT in (mdY, mY, mdX, idX)
        ]

        smem = cutlass.memory.SmemAllocator()
        sdY = smem.allocate_tensor(
            mdY.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
        )
        sY = smem.allocate_tensor(
            mY.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
        )
        reduction_buffer, mbar_ptr = self._allocate_reduction_buffer_and_mbar(smem, tv_layout)

        thr_copy = tiled_copy.get_slice(tidx)

        tdYgdY = thr_copy.partition_S(gdY)
        tdYsdY = thr_copy.partition_D(sdY)
        tYgY = thr_copy.partition_S(gY)
        tYsY = thr_copy.partition_D(sY)
        tdXgdX = thr_copy.partition_D(gdX)
        tXcX = thr_copy.partition_S(cX)[(0, None), None, None]
        tdYrdY, tYrY, tdXrdX = [cute.make_rmem_tensor_like(thr) for thr in (tdYgdY, tYgY, tdXgdX)]

        is_even_N = const_expr(shape[1] == tiler_mn[1] * self.cluster_n)
        tXpX = (
            None if is_even_N else copy_utils.predicate_k(thr_copy.partition_S(cX), limit=shape[1])
        )
        # Each copy will use the same predicate
        copy = partial(copy_utils.copy, pred=tXpX)

        num_warps = cute.size(tiled_copy) // cute.arch.WARP_SIZE
        self._initialize_cluster(tidx, mbar_ptr, num_warps)

        use_async_dy = const_expr(vecsize * mdY.element_type.width >= 32)
        use_async_y = const_expr(vecsize * mY.element_type.width >= 32)
        use_async = const_expr(use_async_dy or use_async_y)
        if tXcX[0][0] < shape[0]:
            copy(tdYgdY, tdYsdY, is_async=use_async_dy)
            copy(tYgY, tYsY, is_async=use_async_y)
        if const_expr(use_async):
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        # cp.async zero-fills OOB elements automatically; synchronous copies do not.
        if const_expr(not is_even_N):
            if const_expr(not use_async_dy):
                utils.fill_oob(tdYsdY, tXpX, mdY.element_type.zero)
            if const_expr(not use_async_y):
                utils.fill_oob(tYsY, tXpX, mY.element_type.zero)

        cute.autovec_copy(tdYsdY, tdYrdY)
        cute.autovec_copy(tYsY, tYrY)
        dy = tdYrdY.load().to(cute.Float32)
        y = tYrY.load().to(cute.Float32)

        # Compute dot product: dot = Σⱼ dy_j × y_j
        dot = row_reduce(
            dy * y,
            cute.ReductionOp.ADD,
            threads_per_row,
            reduction_buffer[None, None, 0],
            mbar_ptr if const_expr(self.cluster_n > 1) else None,
            init_val=0.0,
            hook_fn=cute.arch.cluster_wait if const_expr(self.cluster_n > 1) else None,
        )

        # Compute gradient: dx_i = y_i × (dy_i - dot)
        dx = y * (dy - dot)
        tdXrdX.store(dx.to(tdXrdX.element_type))
        if tXcX[0][0] < shape[0]:
            copy(tdXrdX, tdXgdX)

    @staticmethod
    @jit_cache
    def compile(dtype, y_dtype, dx_dtype, N, vecsize=None):
        batch_sym = cute.sym_int()
        div = default_vecsize(N, dtype, y_dtype, dx_dtype) if vecsize is None else vecsize
        dy_cute, y_cute, dx_cute = [
            fake_tensor(dt, (batch_sym, N), div) for dt in [dtype, y_dtype, dx_dtype]
        ]
        return cute.compile(
            SoftmaxBackward(dtype, N, vecsize=div),
            dy_cute,
            y_cute,
            dx_cute,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def _softmax_bwd_cpp(dy: torch.Tensor, y: torch.Tensor, dx: torch.Tensor):
    if (
        dy.dim() != 2
        or y.dim() != 2
        or dx.dim() != 2
        or dy.shape != y.shape
        or dy.shape != dx.shape
    ):
        return None
    if (
        dy.device.type != "cuda"
        or dy.dtype not in _SOFTMAX_DTYPES
        or y.dtype != dy.dtype
        or dx.dtype not in _SOFTMAX_DTYPES
    ):
        return None
    N = dy.size(1)
    if not is_static(N) or N <= 0:
        return None
    N = to_static(N)
    dt, ydt, dxdt = (
        torch2cute_dtype_map[dy.dtype],
        torch2cute_dtype_map[y.dtype],
        torch2cute_dtype_map[dx.dtype],
    )
    div = default_vecsize(N, dt, ydt, dxdt)
    from quack.torch_ffi import get_target_smem_info

    arch_major, _, smem_cap = get_target_smem_info(dy.device.index or 0)
    if (
        smem_cap <= 0
        or SoftmaxBackward.smem_bytes(dt.width, ydt.width, N, div, arch_major) > smem_cap
    ):
        return None
    return Kernel(
        SoftmaxBackward.compile,
        (dt, ydt, dxdt, N),
        (dy, y, dx),
        div=div,
    )


@cute_op("quack::_softmax_backward", mutates_args={"dx"}, cpp=_softmax_bwd_cpp)
def _softmax_backward(dy: torch.Tensor, y: torch.Tensor, dx: torch.Tensor) -> None:
    """Softmax backward pass.
    Args:
        dy: Upstream gradients tensor of shape (M, N)
        y: Softmax output tensor of shape (M, N)
    Returns:
        Input gradients tensor of same shape as dy and y
    """
    assert dy.dim() == 2, "dy must be 2D"
    assert y.dim() == 2, "y must be 2D"
    assert dy.shape == y.shape, "dy and y must have same shape"
    assert dy.dtype in [torch.float16, torch.bfloat16, torch.float32], "Unsupported dtype"
    assert y.dtype == dy.dtype, "dy and y must have same dtype"
    if dy.numel() == 0:
        assert dx.dim() == 2 and dx.shape == dy.shape, "dx must match dy shape"
        return
    N = dy.size(1)
    dtype = torch2cute_dtype_map[dy.dtype]
    y_dtype = torch2cute_dtype_map[y.dtype]
    dx_dtype = torch2cute_dtype_map[dx.dtype]
    key = (dtype, y_dtype, dx_dtype, N)
    if (compiled := SoftmaxBackward.compile.cache.get(key)) is not None:
        try:
            compiled(dy, y, dx)
            return
        except ValueError:
            pass
    assert dx.dim() == 2 and dx.shape == dy.shape, "dx must match dy shape"
    validate_writable_output(dx, "dx")
    dy = ensure_last_dim_contiguous(dy)
    y = ensure_last_dim_contiguous(y)
    vecsize = common_vecsize(N, dy, y, dx)
    max_vec = math.gcd(128 // max(dtype.width, y_dtype.width, dx_dtype.width), N)
    (
        SoftmaxBackward.compile(*key)
        if vecsize == max_vec
        else SoftmaxBackward.compile(*key, vecsize)
    )(dy, y, dx)


def softmax_bwd(dy: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    dx = torch.empty_like(dy, memory_format=torch.contiguous_format)
    _softmax_backward(dy, y, dx)
    return dx


class SoftmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = softmax_fwd(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, dy):
        (y,) = ctx.saved_tensors
        dx = softmax_bwd(dy, y)
        return dx


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Softmax forward pass with automatic differentiation support.

    Args:
        x: Input tensor of shape (M, N)

    Returns:
        Softmax output tensor of same shape as x
    """
    return SoftmaxFunction.apply(x)
