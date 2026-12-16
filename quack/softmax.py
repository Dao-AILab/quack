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
from quack.compile_utils import KernelSpec, Layout, compile_kernel, default_vecsize
from quack.dispatch import FREE, NOOP, Dispatch, Launch, key_vecsize
from quack.dispatch import arg as op_arg
from quack.dsl import cute_op
from quack.reduce import row_reduce, online_softmax_reduce
from quack.reduction_base import ReductionBase
from quack.cache import jit_cache
from quack.cute_dsl_utils import max_cluster_size, torch2cute_dtype_map


def _align_up(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


class Softmax(ReductionBase, KernelSpec):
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
        staging_bytes = cls._staging_smem_bytes(dtype_width, N, vecsize, arch_major, online_softmax)
        return cls._smem_bytes(num_threads, cluster_n, online_softmax, staging_bytes)

    @classmethod
    def _use_smem_staging(
        cls, dtype_width: int, N: int, arch_major: int, online_softmax: bool
    ) -> bool:
        return arch_major == 9 and dtype_width == 16 and N == 4096 and online_softmax

    @classmethod
    def _staging_smem_bytes(
        cls, dtype_width: int, N: int, vecsize: int, arch_major: int, online_softmax: bool
    ) -> int:
        if not cls._use_smem_staging(dtype_width, N, arch_major, online_softmax):
            return 0
        tpr = cls._threads_per_row_for(N)
        num_threads = 128 if N <= 16384 else 256
        cluster_n = cls._compute_cluster_n(arch_major, dtype_width, N)
        cluster_n = min(cluster_n, max(1, (N // vecsize) // tpr))
        num_blocks_n = (N // vecsize + tpr * cluster_n - 1) // (tpr * cluster_n)
        tiler_m = num_threads // tpr
        tiler_n = vecsize * num_blocks_n * tpr
        return tiler_m * tiler_n * (dtype_width // 8)

    @staticmethod
    def _smem_bytes(
        num_threads: int, cluster_n: int, online_softmax: bool, staging_bytes: int = 0
    ) -> int:
        stage = 1 if online_softmax else 2
        red_bytes = 8 if online_softmax else 4
        smem = _align_up(staging_bytes, 8) + (num_threads // 32) * cluster_n * stage * red_bytes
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
        arch_major = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum().major
        largest_dtype_width = const_expr(max(t.element_type.width for t in [mX, mO]))
        vecsize = const_expr(
            self._vecsize
            if self._vecsize is not None
            else math.gcd(self.N, 128 // largest_dtype_width)
        )
        self._cap_cluster_n(vecsize)
        tiled_copy, tiler_mn, threads_per_row = self._get_tiled_copy(vecsize=vecsize)
        use_staging = const_expr(
            self._use_smem_staging(self.dtype.width, self.N, arch_major, self.online_softmax)
        )
        staging_bytes = self._staging_smem_bytes(
            self.dtype.width, self.N, vecsize, arch_major, self.online_softmax
        )
        num_threads = tiled_copy.size
        launch_kwargs = dict(
            grid=[cute.ceil_div(mX.shape[0], tiler_mn[0]), self.cluster_n, 1],
            block=[num_threads, 1, 1],
            cluster=[1, self.cluster_n, 1] if const_expr(self.cluster_n > 1) else None,
            stream=stream,
        )
        # A 16-bit tile of at most 64 elements per thread fits in 80 registers, i.e.
        # 768 threads/SM (3 CTAs of 256 or 6 of 128). Left alone, ptxas can land just
        # above 80, which is allocated as 88 and costs a CTA/SM: on SM100 at 256 threads
        # (82 regs, ~22% slower at N >= 32K) and on SM90 at 128 threads (83-85 since the
        # subtract-before-scale exp2 of #258, up to ~10% slower at 1024 x 8192). So ask
        # for 768 threads/SM at 256 threads (on SM90/SM120 it also helps small M by 1-3%)
        # and on SM90 at 128 threads. Elsewhere at 128 threads it does not pay: SM100
        # stays at or below 80 and the hint costs 1-2%; SM120 lands at 81-82 but the
        # sixth CTA is 2-4% slower. fp32 tiles hold twice the data registers, and capping
        # them at 80 is up to ~4% slower on SM90.
        if const_expr(
            self.dtype.width == 16
            and not use_staging
            and self.online_softmax
            and tiler_mn[0] * tiler_mn[1] <= 64 * num_threads
            and (num_threads == 256 or arch_major == 9)
        ):
            occupancy = 768 // num_threads
            launch_kwargs["min_blocks_per_mp"] = occupancy
            # Match CuTe's automatic carveout without querying a live GPU in async
            # compile workers. CUDA reserves 1 KiB per CTA; capacity excludes one.
            smem_per_cta = (
                self._smem_bytes(num_threads, self.cluster_n, self.online_softmax, staging_bytes)
                + 1024
            )
            smem_per_sm = cutlass.memory.get_smem_capacity_in_bytes() + 1024
            launch_kwargs["preferred_smem_carveout"] = math.ceil(
                100 * occupancy * smem_per_cta / smem_per_sm
            )
        self.kernel(mX, mO, tiler_mn, tiled_copy, threads_per_row, vecsize, use_staging).launch(
            **launch_kwargs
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
        use_staging: cutlass.Constexpr[bool],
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
        if const_expr(use_staging):
            sX = smem.allocate_tensor(
                mX.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
            )
        reduction_buffer, mbar_ptr = self._allocate_reduction_buffer_and_mbar(smem, tv_layout)

        thr_copy_X = tiled_copy.get_slice(tidx)

        tXgX = thr_copy_X.partition_S(gX)
        if const_expr(use_staging):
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

        use_async = const_expr(use_staging and vecsize * mX.element_type.width >= 32)
        if tXcX[0][0] < shape[0]:
            if const_expr(use_staging):
                copy(tXgX, tXsX, is_async=use_async)
            else:
                copy(tXgX, tXrX)
        if const_expr(use_async):
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        # Fill OOB values with -inf
        if const_expr(not is_even_N):
            if const_expr(use_staging):
                utils.fill_oob(tXsX, tXpX, -tXsX.element_type.inf)
            else:
                utils.fill_oob(tXrX, tXpX, -tXrX.element_type.inf)
        if const_expr(use_staging):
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
            # Subtract before scaling (see online_softmax_reduce).
            exp_x = cute.math.exp2((x - max_x_safe) * log2_e, fastmath=True)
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
    def signature(dtype, out_dtype, N, vecsize):
        """(x, out): rows of N, read and written ``vecsize`` elements at a time."""
        row = Layout(div=vecsize)
        return row.of(dtype, ("M", N)), row.of(out_dtype, ("M", N))

    @staticmethod
    @jit_cache
    def compile(dtype, out_dtype, N, vecsize=None):
        vecsize = vecsize or default_vecsize(N, dtype, out_dtype)
        params = Softmax.signature(dtype, out_dtype, N, vecsize)
        return compile_kernel(Softmax(dtype, N, vecsize=vecsize), params)


_SOFTMAX_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _softmax_fwd_resolve(k):
    """Kernel choice for ``_softmax_fwd`` from the call's key alone (batch size is FREE)."""
    x, out = k.x, k.out
    assert x.ndim == 2, "Input must be 2D"
    assert x.dtype in _SOFTMAX_DTYPES, "Unsupported dtype"
    assert out.ndim == 2 and out.same_shape(x), "out must match x shape"
    if x.empty:
        return NOOP
    N = x.size(1)
    dtype, out_dtype = torch2cute_dtype_map[x.dtype], torch2cute_dtype_map[out.dtype]
    kernel = Softmax.handle(dtype, out_dtype, N, key_vecsize(N, x, out))
    return Launch(kernel, (op_arg("x"), op_arg("out")))


@cute_op(
    "quack::_softmax_fwd",
    mutates_args={"out"},
    dispatch=Dispatch(
        _softmax_fwd_resolve,
        dims={"x": {0: FREE}, "out": {0: FREE}},
    ),
)
def _softmax_fwd(x: torch.Tensor, out: torch.Tensor) -> None:
    """Write the row-wise softmax of ``x`` to ``out``, both shaped (M, N).

    The rows of ``out`` must not overlap. In-place use (``out`` is the same view
    as ``x``) is supported; any other overlap with ``x`` is unsupported and unchecked.
    """
    # Nothing of softmax's own to do: launch() copies an x the kernel cannot read in place.
    _softmax_fwd.launch(x, out)


def softmax_fwd(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    _softmax_fwd(x, out)
    return out


class SoftmaxBackward(ReductionBase, KernelSpec):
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
    def signature(dtype, y_dtype, dx_dtype, N, vecsize):
        """(dy, y, dx): rows of N, read and written ``vecsize`` elements at a time."""
        row = Layout(div=vecsize)
        return tuple(row.of(dt, ("M", N)) for dt in (dtype, y_dtype, dx_dtype))

    @staticmethod
    @jit_cache
    def compile(dtype, y_dtype, dx_dtype, N, vecsize=None):
        vecsize = vecsize or default_vecsize(N, dtype, y_dtype, dx_dtype)
        params = SoftmaxBackward.signature(dtype, y_dtype, dx_dtype, N, vecsize)
        return compile_kernel(SoftmaxBackward(dtype, N, vecsize=vecsize), params)


def _softmax_bwd_resolve(k):
    """Kernel choice for ``_softmax_backward`` from the call's key alone."""
    dy, y, dx = k.dy, k.y, k.dx
    assert dy.ndim == 2, "dy must be 2D"
    assert y.ndim == 2, "y must be 2D"
    assert dy.same_shape(y), "dy and y must have same shape"
    assert dy.dtype in _SOFTMAX_DTYPES, "Unsupported dtype"
    assert y.dtype == dy.dtype, "dy and y must have same dtype"
    assert dx.ndim == 2 and dx.same_shape(dy), "dx must match dy shape"
    if dy.empty:
        return NOOP
    N = dy.size(1)
    dtypes = [torch2cute_dtype_map[t.dtype] for t in (dy, y, dx)]
    kernel = SoftmaxBackward.handle(*dtypes, N, key_vecsize(N, dy, y, dx))
    return Launch(kernel, (op_arg("dy"), op_arg("y"), op_arg("dx")))


@cute_op(
    "quack::_softmax_backward",
    mutates_args={"dx"},
    dispatch=Dispatch(
        _softmax_bwd_resolve,
        dims={"dy": {0: FREE}, "y": {0: FREE}, "dx": {0: FREE}},
    ),
)
def _softmax_backward(dy: torch.Tensor, y: torch.Tensor, dx: torch.Tensor) -> None:
    """Write the input gradient to ``dx`` given upstream gradient ``dy`` and softmax
    output ``y``, all shaped (M, N).

    The rows of ``dx`` must not overlap. ``dx`` may be the same view as an input;
    any other overlap with ``dy`` or ``y`` is unsupported and unchecked.
    """
    # Nothing of its own to do: launch() copies a dy or y the kernel cannot read in place.
    _softmax_backward.launch(dy, y, dx)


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
