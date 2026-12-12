# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.


import math
from functools import partial
from typing import Optional, Type, Literal

import torch
from torch import Tensor

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32, Uint64, Float32, Boolean, const_expr

import quack.utils as utils
import quack.copy_utils as copy_utils
import quack.layout_utils as layout_utils
from quack.compile_utils import (
    ensure_last_dim_contiguous,
    make_fake_tensor as fake_tensor,
    validate_writable_output,
)
from quack.dispatch import FREE, NOOP, BODY, Dispatch, Launch, key_vecsize
from quack.dispatch import arg as op_arg, scalar as op_scalar
from quack.dsl import cute_op
from quack.reduce import row_reduce, online_softmax_reduce
from quack.reduction_base import ReductionBase
from quack.cache import jit_cache
from quack.cute_dsl_utils import max_cluster_size, torch2cute_dtype_map
from cutlass import Arch


def _encode_target(target_raw, elem_ty, ignore_index, limit) -> Int32:
    """Label state as one Int32: >= 0 a class in [0, limit), -1 ``ignore_index``, -2 any other
    label. Compares in the label's own width, so an int64 label is not truncated first."""
    u_ty = Uint64 if const_expr(elem_ty == Int64) else Uint32
    ignored = target_raw == elem_ty(ignore_index)
    # Explicit >= 0 guard: in CuTe-DSL, Uint32(Int32) < Uint32(sym_int) can reflect into
    # IntValue.__gt__ and emit signed sgt; LLVM folds this back to a single ult for static limits.
    in_range = (target_raw >= elem_ty(0)) & (u_ty(target_raw) < u_ty(limit))
    return cutlass.select_(
        ignored, Int32(-1), cutlass.select_(in_range, Int32(target_raw), Int32(-2))
    )


class CrossEntropy(ReductionBase):
    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        N: int,
        online_softmax: bool = True,
        vecsize: Optional[int] = None,
    ):
        self.online_softmax = online_softmax
        # 2 stages: 1 for max, 1 for sum
        super().__init__(
            dtype,
            N,
            stage=2 if not self.online_softmax else 1,
            reduction_dtype=Float32 if not self.online_softmax else Int64,
        )
        self.reload_from = None if N <= 16384 or self.online_softmax else "smem"
        self._vecsize = vecsize

    def _threads_per_row(self):
        N = self.N
        for limit, threads in [(64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128)]:
            if N <= limit:
                return threads
        return 256

    def _set_cluster_n(self):
        arch = cutlass.base_dsl.BaseDSL._get_dsl().get_arch_enum()
        # SM8x (Ampere/Ada) lacks cluster support
        if arch < Arch.sm_90:
            self.cluster_n = 1
            return
        max_cluster = max_cluster_size(arch.major)
        N = self.N
        if arch.major == 12 and const_expr(self.dtype.width >= 32):
            # SM12x 99 KB SMEM: fp32 needs tighter clustering (same limits as fp16)
            thresholds = [(16 * 1024, 1), (32 * 1024, 2), (64 * 1024, 4), (128 * 1024, 8)]
        elif const_expr(self.dtype.width == 16):
            thresholds = [(16 * 1024, 1), (32 * 1024, 2), (64 * 1024, 4), (128 * 1024, 8)]
        else:
            thresholds = [(16 * 1024, 1), (64 * 1024, 2), (128 * 1024, 4), (256 * 1024, 8)]
        for limit, cluster in thresholds:
            if N <= limit:
                self.cluster_n = cluster
                return
        self.cluster_n = max_cluster

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (M, N)
        mTarget: cute.Tensor,  # (M,)
        mTargetLogit: Optional[cute.Tensor],  # (M, K) or (M,). If None, we use mX
        mLoss: cute.Tensor,  # (M,)
        mLSE: Optional[cute.Tensor],  # (M,)
        mdX: Optional[cute.Tensor],  # (M, N) - if provided, compute gradient
        mWeight: Optional[cute.Tensor],
        ignore_index: Int32,  # Index to ignore in loss computation
        stream: cuda.CUstream,
    ):
        assert mX.element_type == self.dtype
        if const_expr(mdX is not None):
            assert mdX.element_type == self.dtype
        self._set_cluster_n()
        largest_dtype_width = const_expr(mX.element_type.width)
        if const_expr(mdX is not None):
            largest_dtype_width = const_expr(max(largest_dtype_width, mdX.element_type.width))
        vecsize = const_expr(
            self._vecsize
            if self._vecsize is not None
            else math.gcd(self.N, 128 // largest_dtype_width)
        )
        self._cap_cluster_n(vecsize)
        tiled_copy, tiler_mn, threads_per_row = self._get_tiled_copy(vecsize=vecsize)
        num_threads = tiled_copy.size
        self.kernel(
            mX,
            mTarget,
            mTargetLogit,
            mLoss,
            mLSE,
            mdX,
            mWeight,
            ignore_index,
            tiler_mn,
            tiled_copy,
            threads_per_row,
            vecsize,
        ).launch(
            grid=[cute.ceil_div(mX.shape[0], tiler_mn[0]), self.cluster_n, 1],
            block=[num_threads, 1, 1],
            cluster=[1, self.cluster_n, 1] if const_expr(self.cluster_n > 1) else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,  # (M, N)
        mTarget: cute.Tensor,  # (M,)
        mTargetLogit: Optional[cute.Tensor],  # (M, K) or (M,); None reads from sX
        mLoss: cute.Tensor,  # (M,)
        mLSE: Optional[cute.Tensor],  # (M,)
        mdX: Optional[cute.Tensor],  # (M, N) - if provided, compute gradient
        mWeight: Optional[cute.Tensor],
        ignore_index: Int32,  # Index to ignore in loss computation
        tiler_mn: cute.Shape,
        tiled_copy: cute.TiledCopy,
        threads_per_row: cutlass.Constexpr[int],
        vecsize: cutlass.Constexpr[int],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cluster_y = const_expr(0) if const_expr(self.cluster_n == 1) else cute.arch.block_idx()[1]
        tv_layout = tiled_copy.layout_tv_tiled

        shape = mX.shape
        idX = cute.make_identity_tensor(shape)
        # slice for CTAs
        gX, cX = [cute.local_tile(mT, tiler_mn, (bidx, cluster_y)) for mT in (mX, idX)]

        smem = cutlass.memory.SmemAllocator()
        sX = smem.allocate_tensor(
            mX.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
        )
        reduction_buffer, mbar_ptr = self._allocate_reduction_buffer_and_mbar(smem, tv_layout)

        thr_copy = tiled_copy.get_slice(tidx)

        tXgX = thr_copy.partition_S(gX)
        tXsX = thr_copy.partition_D(sX)
        tXcX = thr_copy.partition_S(cX)[(0, None), None, None]
        tXrX = cute.make_rmem_tensor_like(tXgX)

        is_even_N = const_expr(shape[1] == tiler_mn[1] * self.cluster_n)
        tXpX = (
            None if is_even_N else copy_utils.predicate_k(thr_copy.partition_S(cX), limit=shape[1])
        )
        copy = partial(copy_utils.copy, pred=tXpX)

        num_warps = cute.size(tiled_copy) // cute.arch.WARP_SIZE
        self._initialize_cluster(tidx, mbar_ptr, num_warps)

        target_limit = (
            shape[1]
            if const_expr(mTargetLogit is None)
            else mTargetLogit.shape[1]
            if const_expr(cute.rank(mTargetLogit.shape) == 2)
            else mWeight.shape[0]
            if const_expr(mWeight is not None)
            else shape[1]
            if const_expr(mdX is not None)
            else (1 << 31)
        )

        # Issue mTarget[row] and cp.async(mX -> sX) back-to-back under one row guard so cp.async
        # is never stalled on mTarget[row]'s load scoreboard before commit_group().
        use_async = const_expr(vecsize * mX.element_type.width >= 32)
        row = tXcX[0][0]
        target_raw = mTarget.element_type(ignore_index)
        if row < shape[0]:
            target_raw = mTarget[row]
            copy(tXgX, tXsX, is_async=use_async)
        if const_expr(use_async):
            cute.arch.cp_async_commit_group()

        # Encode label state in a single Int32 `target` (>= 0: valid in-range class, -1: ignored
        # or OOB row, -2: out-of-range non-ignored class -> NaN loss) while cp.async is in flight.
        target = Int32(-1)
        target_weight = Float32.zero
        if row < shape[0]:
            target = _encode_target(target_raw, mTarget.element_type, ignore_index, target_limit)
            if const_expr(mWeight is not None):
                if target >= Int32(0):
                    target_weight = Float32(mWeight[target])
            else:
                target_weight = 1.0

        target_logit = Float32.zero
        should_ignore = Boolean(target == Int32(-1))
        if const_expr(mTargetLogit is not None):
            if row < shape[0] and tXcX[0][1] == 0 and target >= Int32(0):
                # Only load target logit if valid and not ignoring this index
                if const_expr(cute.rank(mTargetLogit.shape) == 2):
                    target_logit = Float32(mTargetLogit[row, target])
                else:
                    assert cute.rank(mTargetLogit.shape) == 1
                    target_logit = Float32(mTargetLogit[row])

        if const_expr(use_async):
            cute.arch.cp_async_wait_group(0)
        # Fill OOB values with -inf
        if const_expr(not is_even_N):
            utils.fill_oob(tXsX, tXpX, -tXsX.element_type.inf)
        cute.autovec_copy(tXsX, tXrX)
        x = tXrX.load().to(Float32)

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
            if const_expr(self.reload_from == "smem"):
                cute.autovec_copy(tXsX, tXrX)
                x = tXrX.load().to(Float32)
            log2_e = math.log2(math.e)
            max_x_safe = Float32(0.0) if max_x == -Float32.inf else max_x
            # This uses FFMA instead of FADD then FMUL
            exp_x = cute.math.exp2(x * log2_e - (max_x_safe * log2_e), fastmath=False)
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
                return_exp_x=const_expr(mdX is not None),
            )

        # Write loss and lse to gmem. When mTargetLogit is None, the thread that populated
        # sX[local_row, local_col] reads its own sX cell and writes mLoss[row] (avoiding cross-CTA
        # global reads of mX that race with peer CTAs' in-place mdX stores); when mTargetLogit is
        # provided, mTargetLogit's width K may exceed mX's width N (partial-LSE mode), so global
        # col-0 thread (which loaded target_logit) owns the mLoss[row] write.
        if row < shape[0]:
            if tXcX[0][1] == 0:
                if const_expr(mLSE is not None):
                    mLSE[row] = max_x + cute.math.log(denom, fastmath=True)
                if target < Int32(0):
                    mLoss[row] = mLoss.element_type(
                        Float32.zero if should_ignore else Float32(math.nan)
                    )
            if target >= Int32(0):
                if const_expr(mTargetLogit is None):
                    tXsC = thr_copy.partition_D(cute.make_identity_tensor(tiler_mn))[
                        (0, None), None, None
                    ]
                    local_col = (
                        target
                        if const_expr(self.cluster_n == 1)
                        else target - cluster_y * tiler_mn[1]
                    )
                    ucol = Uint32(local_col)
                    owner_col = Int32(((ucol // vecsize) % threads_per_row) * vecsize)
                    is_owner = Boolean(ucol < Uint32(tiler_mn[1]) and tXsC[0][1] == owner_col)
                else:
                    is_owner = Boolean(tXcX[0][1] == 0)
                if is_owner:
                    if const_expr(mTargetLogit is None):
                        target_logit = Float32(sX[tXsC[0][0], local_col])
                    lse = max_x + cute.math.log(denom, fastmath=True)
                    mLoss[row] = mLoss.element_type(target_weight * (lse - target_logit))

        # Compute gradient if mdX is provided
        if const_expr(mdX is not None):
            # Compute probabilities: exp(x) / sum(exp(x))
            # Ignored rows get zero grad; out-of-range non-ignored rows get NaN grad.
            denom_inv = (
                Float32(math.nan)
                if target == Int32(-2)
                # 1.0 / denom
                else (
                    cute.arch.rcp_approx(denom)
                    if not (denom == 0.0 or denom != denom or should_ignore)
                    else Float32.zero
                )
            )
            probs = exp_x * denom_inv
            gdX = cute.local_tile(mdX, tiler_mn, (bidx, cluster_y))
            tXgdX = thr_copy.partition_D(gdX)
            tXcFull = thr_copy.partition_S(cX)
            # Compute gradient: probs for all classes, (probs - 1) for target class
            # If ignored, gradient is already zero; if invalid (-2), already NaN.
            tXrdX_f32 = cute.make_rmem_tensor_like(tXrX, Float32)
            tXrdX_f32.store(probs)
            if target >= Int32(0):
                for i in cutlass.range(cute.size(tXrX), unroll_full=True):
                    tXrdX_f32[i] = tXrdX_f32[i] if tXcFull[i][1] != target else tXrdX_f32[i] - 1.0
            if const_expr(mWeight is not None):
                tXrdX_f32.store(tXrdX_f32.load() * target_weight)
            tXrdX = tXrdX_f32.to(tXgdX.element_type)
            if row < shape[0]:
                copy(tXrdX, tXgdX)

    @staticmethod
    @jit_cache
    def compile(
        dtype,
        target_dtype,
        target_logit_dtype,
        N,
        has_lse,
        has_dx,
        weight_dtype,
        target_logit_ndim,
        vecsize=None,
    ):
        batch_sym = cute.sym_int()
        div = math.gcd(128 // dtype.width, N) if vecsize is None else vecsize
        x_cute = fake_tensor(dtype, (batch_sym, N), div)
        dx_cute = fake_tensor(dtype, (batch_sym, N), div) if has_dx else None
        target_cute = fake_tensor(target_dtype, (batch_sym,))
        if target_logit_dtype is not None:
            # target_logit is only scalar-indexed (mTargetLogit[row, target] or [row]),
            # so it needs no vector divisibility or stride-1 constraint.
            if target_logit_ndim == 2:
                target_logit_cute = fake_tensor(
                    target_logit_dtype,
                    (batch_sym, cute.sym_int()),
                    divisibility=1,
                    leading_dim=None,
                )
            else:
                target_logit_cute = fake_tensor(
                    target_logit_dtype, (batch_sym,), divisibility=1, leading_dim=None
                )
        else:
            target_logit_cute = None
        loss_cute = fake_tensor(Float32, (batch_sym,))
        lse_cute = fake_tensor(Float32, (batch_sym,)) if has_lse else None
        # weight is indexed by class target (which may span target_logit's width K != N
        # in partial-LSE mode), so its length is dynamic rather than tied to N.
        weight_cute = (
            fake_tensor(weight_dtype, (cute.sym_int(),)) if weight_dtype is not None else None
        )
        # If there's dx, it's faster to not use online softmax since we want the exp(x - max)
        return cute.compile(
            CrossEntropy(dtype, N, online_softmax=not has_dx, vecsize=div),
            x_cute,
            target_cute,
            target_logit_cute,
            loss_cute,
            lse_cute,
            dx_cute,
            weight_cute,
            Int32(0),  # ignore_index, just for compilation
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


_CE_FLOAT = (torch.float16, torch.bfloat16, torch.float32)
_CE_INT = (torch.int32, torch.int64)


def _cross_entropy_fwd_resolve(k):
    """Kernel choice for ``cross_entropy_fwd_out`` from the call's key alone (batch FREE).
    Anything the fast path does not cover takes the Python body."""
    x, target, tl, loss, lse, dx, weight = (
        k.x,
        k.target,
        k.target_logit,
        k.loss,
        k.lse,
        k.dx,
        k.weight,
    )
    if x.ndim != 2 or target.ndim != 1 or x.dtype not in _CE_FLOAT or target.dtype not in _CE_INT:
        return BODY
    if tl is not None and tl.alias == 0 and tl.same_view:
        tl = None  # ``target_logit is x``
    N = x.size(1)
    if N == 0:
        return BODY
    if x.empty:
        return NOOP  # M == 0
    batch = lambda t: t.same_size(0, x, 0)
    if not (batch(target) and target.fits()):
        return BODY
    if tl is not None and (tl.dtype not in _CE_FLOAT or tl.ndim not in (1, 2) or not batch(tl)):
        return BODY
    for t in (loss, lse):
        if t is not None and not (
            t.ndim == 1 and t.dtype == torch.float32 and batch(t) and t.contiguous
        ):
            return BODY
    if dx is not None and not (dx.dtype == x.dtype and dx.same_shape(x)):
        return BODY
    if weight is not None:
        if weight.ndim != 1 or weight.dtype not in _CE_FLOAT or not weight.fits():
            return BODY
        want = N if tl is None else (tl.size(1) if tl.ndim == 2 else weight.size(0))
        if weight.size(0) != want:
            return BODY
    if not all(t.rows_contiguous() for t in (x, dx) if t is not None):
        return BODY
    dtype = torch2cute_dtype_map[x.dtype]
    key = (
        dtype,
        torch2cute_dtype_map[target.dtype],
        torch2cute_dtype_map[tl.dtype] if tl is not None else None,
        N,
        lse is not None,
        dx is not None,
        torch2cute_dtype_map[weight.dtype] if weight is not None else None,
        tl.ndim if tl is not None else None,
    )
    vecsize = key_vecsize(N, x, dx)
    fn = (
        CrossEntropy.compile(*key)
        if vecsize == math.gcd(128 // dtype.width, N)
        else CrossEntropy.compile(*key, vecsize)
    )
    return Launch(
        fn,
        (
            op_arg("x"),
            op_arg("target"),
            op_arg("target_logit") if tl is not None else None,
            op_arg("loss"),
            op_arg("lse"),
            op_arg("dx"),
            op_arg("weight"),
            op_scalar("ignore_index"),
        ),
    )


_CE_BATCH = {0: FREE}


@cute_op(
    "quack::cross_entropy_fwd_out",
    mutates_args={"loss", "lse", "dx"},
    dispatch=Dispatch(
        _cross_entropy_fwd_resolve,
        dims={n: _CE_BATCH for n in ("x", "target", "target_logit", "loss", "lse", "dx")},
        pass_scalars=("ignore_index",),
    ),
)
def cross_entropy_fwd_out(
    x: Tensor,
    target: Tensor,
    target_logit: Optional[Tensor],
    loss: Tensor,
    lse: Optional[Tensor],
    dx: Optional[Tensor],
    weight: Optional[Tensor],
    ignore_index: int = -100,
) -> None:
    """Cross entropy forward pass.

    Args:
        x: Input logits tensor of shape (M, N)
        target: Target class indices tensor of shape (M,)
        target_logit: (M, K) or (M,).
            If provided, the target logit will be read from this tensor instead of x.
        loss: Output loss tensor of shape (M,)
        lse: Optional output log-sum-exp tensor of shape (M,)
        dx: Optional output gradient tensor of shape (M, N)
        weight: Optional weight vector of shape (N,)
        ignore_index: Index to ignore in loss computation

    Warning:
        Aliasing / overlap with ``dx`` is only supported in the following cases:
        - ``dx`` is ``x`` (same ``(M, N)`` view with non-overlapping rows) and ``target_logit`` is
          ``None`` (or ``target_logit is x``), where target logits are read from shared memory
          before ``dx`` is written.
        - ``target_logit`` and ``dx`` share an underlying storage allocation but access strictly
          disjoint elements (e.g. ``dx = buf[0], target_logit = buf[1]`` or
          ``dx = buf[:, :N], target_logit = buf[:, N]``).
        Passing an explicit ``target_logit`` view (other than ``x`` itself) whose elements overlap
        ``dx`` in memory — or overlapping ``x`` and ``dx`` across rows / with shifted offsets — is
        not supported and can race across cluster CTAs.

    Returns:
        None (mutates loss, lse, and optionally dx in-place)
    """
    assert x.dim() == 2, "Input must be 2D"
    assert target.dim() == 1, "Target must be 1D"
    assert x.dtype in [torch.float16, torch.bfloat16, torch.float32], "Unsupported input dtype"
    assert target.dtype in [torch.int32, torch.int64], "Target must be int32 or int64"
    if target_logit is x:
        target_logit = None
    if target_logit is not None:
        assert target_logit.dtype in [torch.float16, torch.bfloat16, torch.float32]
    if x.size(0) == 0:
        return
    N = x.size(1)
    assert N > 0, "Input N must be positive"
    if weight is not None:
        assert weight.dim() == 1, "weight must be 1D"
        if target_logit is None:
            assert weight.size(0) == N, f"weight length {weight.size(0)} must match N={N}"
        elif target_logit.ndim == 2:
            assert weight.size(0) == target_logit.size(1), (
                f"weight length {weight.size(0)} must match "
                f"target_logit.size(1)={target_logit.size(1)}"
            )
    validate_writable_output(loss, "loss")
    if lse is not None:
        validate_writable_output(lse, "lse")
    if dx is not None:
        validate_writable_output(dx, "dx")
    # What _cross_entropy_fwd_resolve could not launch for want of unit strides.
    cross_entropy_fwd_out.launch(
        ensure_last_dim_contiguous(x),
        ensure_last_dim_contiguous(target),
        target_logit,
        loss,
        lse,
        dx,
        ensure_last_dim_contiguous(weight),
        ignore_index,
    )


def cross_entropy_fwd(
    x: torch.Tensor,
    target: torch.Tensor,
    target_logit: Optional[torch.Tensor] = None,
    weight: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    return_lse: bool = False,
    return_dx: bool = False,
    inplace_backward: bool = False,
) -> torch.Tensor | tuple[torch.Tensor]:
    """Cross entropy forward pass (allocates output tensors; see ``cross_entropy_fwd_out`` for
    in-place ``inplace_backward=True`` / ``target_logit`` aliasing constraints)."""
    M = x.size(0)
    device = x.device
    loss = torch.empty(M, device=device, dtype=torch.float32)
    lse = torch.empty(M, device=device, dtype=torch.float32) if return_lse else None
    dx = (
        (torch.empty_like(x, memory_format=torch.contiguous_format) if not inplace_backward else x)
        if return_dx
        else None
    )
    cross_entropy_fwd_out(x, target, target_logit, loss, lse, dx, weight, ignore_index)
    if return_lse and return_dx:
        return loss, lse, dx
    elif return_lse:
        return loss, lse
    elif return_dx:
        return loss, dx
    else:
        return loss


class CrossEntropyBackward:
    def __init__(self, dtype: Type[cutlass.Numeric], N: int, vecsize: Optional[int] = None):
        self.dtype = dtype
        self.N = N
        self._vecsize = vecsize

    def _threads_per_row(self):
        N = min(self.N, 16384)  # We split by blocks of 16k
        for limit, threads in [(64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128)]:
            if N <= limit:
                return threads
        return 256

    def _get_tiled_copy(self, vecsize: int):
        assert self.N % vecsize == 0, f"Input N {self.N} is not divisible by vector size {vecsize}"
        N = min(self.N, 16384)
        num_threads = 128 if N <= 16384 else 256
        threads_per_row = self._threads_per_row()
        cols_per_block = num_threads // threads_per_row
        num_blocks_N = cute.ceil_div(N // vecsize, threads_per_row)
        tiler_mn = (cols_per_block, vecsize * num_blocks_N * threads_per_row)
        tiled_copy = copy_utils.tiled_copy_2d(
            self.dtype, threads_per_row, num_threads, num_copy_elems=vecsize
        )
        return tiled_copy, tiler_mn, threads_per_row

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mTarget: cute.Tensor,
        mDLoss: cute.Tensor,
        mdX: cute.Tensor,
        mLSE: cute.Tensor,
        mWeight: Optional[cute.Tensor],
        ignore_index: Int32,  # Index to ignore in gradient computation
        stream: cuda.CUstream,
    ):
        assert mX.element_type == self.dtype
        assert mdX.element_type == self.dtype
        # e.g. if self.N isn't divisible by 8 for bf16, we might use 64 bits (4 elements) copy
        vecsize = const_expr(
            self._vecsize
            if self._vecsize is not None
            else math.gcd(self.N, 128 // self.dtype.width)
        )
        tiled_copy, tiler_mn, threads_per_row = self._get_tiled_copy(vecsize=vecsize)
        num_threads = tiled_copy.size
        # (M,) -> (M, N) with stride 0 in the N dimension
        mDLoss, mTarget, mLSE = [
            layout_utils.expand(X, dim=1, size=self.N) for X in (mDLoss, mTarget, mLSE)
        ]
        self.kernel(
            mX,
            mTarget,
            mDLoss,
            mdX,
            mLSE,
            mWeight,
            ignore_index,
            mX.shape,
            tiler_mn,
            tiled_copy,
            threads_per_row,
            vecsize,
        ).launch(
            grid=[
                cute.ceil_div(mX.shape[0], tiler_mn[0]),
                cute.ceil_div(mX.shape[1], tiler_mn[1]),
                1,
            ],
            block=[num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,  # (M, N)
        mTarget: cute.Tensor,  # (M,)
        mDLoss: cute.Tensor,  # (M,)
        mdX: cute.Tensor,  # (M, N)
        mLSE: cute.Tensor,  # (M,)
        mWeight: Optional[cute.Tensor],
        ignore_index: Int32,  # Index to ignore in gradient computation
        shape: cute.Shape,
        tiler_mn: cute.Shape,
        tiled_copy: cute.TiledCopy,
        threads_per_row: cutlass.Constexpr[int],
        vecsize: cutlass.Constexpr[int],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        smem = cutlass.memory.SmemAllocator()
        sX = smem.allocate_tensor(
            mX.element_type, cute.make_ordered_layout(tiler_mn, order=(1, 0)), byte_alignment=16
        )

        idX = cute.make_identity_tensor(shape)
        gX, gdX, cX = [cute.local_tile(mT, tiler_mn, (bidx, bidy)) for mT in (mX, mdX, idX)]

        thr_copy = tiled_copy.get_slice(tidx)

        tXgX = thr_copy.partition_S(gX)
        tXsX = thr_copy.partition_D(sX)
        tXcX = thr_copy.partition_S(cX)[(0, None), None, None]
        tXcFull = thr_copy.partition_S(cX)
        tXgdX = thr_copy.partition_D(gdX)
        tXrX, tXrdX = [cute.make_rmem_tensor_like(thr) for thr in (tXgX, tXgdX)]

        is_even_N = const_expr(shape[1] % tiler_mn[1] == 0)
        tXpX = (
            None if is_even_N else copy_utils.predicate_k(thr_copy.partition_S(cX), limit=shape[1])
        )
        copy = partial(copy_utils.copy, pred=tXpX)

        # The forward's label encoding (-1 / an OOB row: zero grad, -2: NaN grad, matching the
        # forward's NaN loss); mWeight is only read for a valid class.
        row = tXcX[0][0]
        target = Int32(-1)
        target_weight = Float32.zero
        if row < shape[0]:
            target = _encode_target(mTarget[row], mTarget.element_type, ignore_index, shape[1])
            if const_expr(mWeight is not None):
                if target >= Int32(0):
                    target_weight = Float32(mWeight[target])
            else:
                target_weight = 1.0

        use_async = const_expr(vecsize * mX.element_type.width >= 32)
        if row < shape[0]:
            copy(tXgX, tXsX, is_async=use_async)
        if const_expr(use_async):
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        if const_expr(not is_even_N):
            utils.fill_oob(tXsX, tXpX, -tXsX.element_type.inf)
        cute.autovec_copy(tXsX, tXrX)
        x = tXrX.load().to(Float32)

        dloss = Float32.zero
        lse = Float32.zero
        if row < shape[0]:
            # dloss stays 0 if this index should be ignored, and poisons the row if it is invalid
            if target >= Int32(0):
                dloss = Float32(mDLoss[row])
            elif target == Int32(-2):
                dloss = Float32(math.nan)
            lse = Float32(mLSE[row])

        log2_e = math.log2(math.e)
        probs = cute.math.exp2(x * log2_e - (lse * log2_e), fastmath=True)
        prob_shifted = probs - 1.0
        mask = cute.make_rmem_tensor_like(tXrX, Boolean)
        for i in cutlass.range(cute.size(tXcFull), unroll_full=True):
            mask[i] = tXcFull[i][1] == target
        grad = cute.where(mask.load(), prob_shifted, probs)
        grad = grad * dloss * target_weight

        tXrdX.store(grad.to(tXrdX.element_type))
        if row < shape[0]:
            copy(tXrdX, tXgdX)

    @staticmethod
    @jit_cache
    def compile(dtype, target_dtype, N, weight_dtype, vecsize=None):
        batch_sym = cute.sym_int()
        div = math.gcd(128 // dtype.width, N) if vecsize is None else vecsize
        x_cute = fake_tensor(dtype, (batch_sym, N), div)
        dx_cute = fake_tensor(dtype, (batch_sym, N), div)
        target_cute = fake_tensor(target_dtype, (batch_sym,))
        dloss_cute = cute.runtime.make_fake_tensor(
            Float32, (batch_sym,), stride=(cute.sym_int64(),)
        )
        lse_cute = fake_tensor(Float32, (batch_sym,))
        weight_cute = (
            fake_tensor(weight_dtype, (cute.sym_int(),)) if weight_dtype is not None else None
        )
        return cute.compile(
            CrossEntropyBackward(dtype, N, vecsize=div),
            x_cute,
            target_cute,
            dloss_cute,
            dx_cute,
            lse_cute,
            weight_cute,
            Int32(0),  # ignore_index, just for compilation
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def _cross_entropy_backward(
    x: torch.Tensor,
    target: torch.Tensor,
    dloss: torch.Tensor,
    lse: torch.Tensor,
    dx: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    ignore_index=-100,
) -> None:
    """Cross entropy backward pass.
    Args:
        x: Input logits tensor of shape (M, N)
        target: Target class indices tensor of shape (M,)
        dloss: Upstream gradients tensor of shape (M,)
        lse: Log-sum-exp values tensor of shape (M,)
        dx: Output gradient tensor of shape (M, N)
        weight: Optional per-class weight tensor of shape (N,)
        ignore_index: Index to ignore in gradient computation
    Returns:
        None (mutates dx in-place)
    """
    assert x.dim() == 2, "Input must be 2D"
    assert target.dim() == 1, "Target must be 1D"
    assert dloss.dim() == 1, "dloss must be 1D"
    assert lse.dim() == 1, "lse must be 1D"
    assert x.shape[0] == target.shape[0], "Batch dimensions must match"
    assert x.shape[0] == dloss.shape[0], "Batch dimensions must match"
    assert x.shape[0] == lse.shape[0], "Batch dimensions must match"
    assert x.dtype in [torch.float16, torch.bfloat16, torch.float32], "Unsupported input dtype"
    assert target.dtype in [torch.int32, torch.int64], "Target must be int32 or int64"
    if weight is not None:
        assert weight.is_cuda, "weight must be on CUDA device"
        assert weight.is_floating_point(), "weight must be a floating-point tensor"
    if x.size(0) == 0:
        return
    N = x.size(1)
    assert N > 0, "Input N must be positive"
    if weight is not None:
        assert weight.dim() == 1, "weight must be 1D"
        assert weight.size(0) == N, f"weight length {weight.size(0)} must match N={N}"
    validate_writable_output(dx, "dx")
    # What _cross_entropy_bwd_resolve could not launch for want of unit strides.
    cross_entropy_bwd_out.launch(
        ensure_last_dim_contiguous(x),
        ensure_last_dim_contiguous(target),
        dloss,
        ensure_last_dim_contiguous(lse),
        dx,
        ensure_last_dim_contiguous(weight),
        ignore_index,
    )


def _cross_entropy_bwd_resolve(k):
    """Kernel choice for ``cross_entropy_bwd_out`` from the call's key alone (batch FREE)."""
    x, target, dloss, lse, dx, weight = k.x, k.target, k.dloss, k.lse, k.dx, k.weight
    if x.ndim != 2 or x.dtype not in _CE_FLOAT or target.dtype not in _CE_INT:
        return BODY
    N = x.size(1)
    if N == 0:
        return BODY
    batch = lambda t: t.ndim == 1 and t.same_size(0, x, 0)
    if not (batch(target) and batch(dloss) and batch(lse)):
        return BODY
    if x.empty:
        return NOOP  # M == 0
    if dloss.dtype != torch.float32 or lse.dtype != torch.float32:
        return BODY
    if not (target.fits() and lse.fits() and dx.dtype == x.dtype and dx.same_shape(x)):
        return BODY
    if weight is not None and not (
        weight.ndim == 1 and weight.dtype in _CE_FLOAT and weight.size(0) == N and weight.fits()
    ):
        return BODY
    if not (x.rows_contiguous() and dx.rows_contiguous()):
        return BODY
    dtype = torch2cute_dtype_map[x.dtype]
    key = (
        dtype,
        torch2cute_dtype_map[target.dtype],
        N,
        torch2cute_dtype_map[weight.dtype] if weight is not None else None,
    )
    vecsize = key_vecsize(N, x, dx)
    fn = (
        CrossEntropyBackward.compile(*key)
        if vecsize == math.gcd(128 // dtype.width, N)
        else CrossEntropyBackward.compile(*key, vecsize)
    )
    return Launch(
        fn,
        (
            op_arg("x"),
            op_arg("target"),
            op_arg("dloss"),
            op_arg("dx"),
            op_arg("lse"),
            op_arg("weight"),
            op_scalar("ignore_index"),
        ),
    )


@cute_op(
    "quack::cross_entropy_bwd_out",
    mutates_args={"dx"},
    dispatch=Dispatch(
        _cross_entropy_bwd_resolve,
        dims={n: _CE_BATCH for n in ("x", "target", "dloss", "lse", "dx")},
        pass_scalars=("ignore_index",),
    ),
)
def cross_entropy_bwd_out(
    x: torch.Tensor,
    target: torch.Tensor,
    dloss: torch.Tensor,
    lse: torch.Tensor,
    dx: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
) -> None:
    _cross_entropy_backward(x, target, dloss, lse, dx, weight, ignore_index)


def cross_entropy_bwd(
    x: torch.Tensor,
    target: torch.Tensor,
    dloss: torch.Tensor,
    lse: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    inplace_backward: bool = False,
) -> None:
    dx = (
        x
        if inplace_backward and not torch.compiler.is_compiling()
        else torch.empty_like(x, memory_format=torch.contiguous_format)
    )
    cross_entropy_bwd_out(x, target, dloss, lse, dx, weight, ignore_index)
    return dx


class CrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        target,
        lse_partial=None,
        weight=None,
        ignore_index=-100,
        inplace_backward=False,
    ):
        if lse_partial is None:
            loss, lse = cross_entropy_fwd(
                x,
                target,
                weight=weight,
                ignore_index=ignore_index,
                return_lse=True,
            )
        else:
            # if we already compute partial lse, then to compute the final lse we treat
            # @lse_partial as @x and @x as @target_logit
            loss, lse = cross_entropy_fwd(
                lse_partial,
                target,
                target_logit=x,
                weight=weight,
                ignore_index=ignore_index,
                return_lse=True,
            )
        ctx.save_for_backward(x, target, lse, weight)
        ctx.ignore_index = ignore_index
        ctx.inplace_backward = inplace_backward
        return loss

    @staticmethod
    def backward(ctx, dloss):
        x, target, lse, weight = ctx.saved_tensors
        dx = cross_entropy_bwd(
            x,
            target,
            dloss,
            lse,
            weight=weight,
            ignore_index=ctx.ignore_index,
            inplace_backward=ctx.inplace_backward,
        )
        return dx, None, None, None, None, None


def cross_entropy(
    x: torch.Tensor,
    target: torch.Tensor,
    lse_partial: Optional[torch.Tensor] = None,
    weight: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    reduction: Literal["none", "mean", "sum"] = "mean",
    inplace_backward: bool = False,
) -> torch.Tensor:
    """Cross entropy loss with automatic differentiation support.

    Args:
        x: Input logits tensor of shape (M, N)
        target: Target class indices tensor of shape (M,)
        lse_partial: Optional precomputed log-sum-exp partial results
        weight: Optional per-class weight tensor of shape (N,)
        ignore_index: Index to ignore in loss computation (loss will be 0 for these indices)
        reduction: Specifies the reduction to apply to the output:
            'none': no reduction will be applied (default)
            'mean': the sum of the output will be divided by the number of elements
            'sum': the output will be summed
        inplace_backward: Whether to perform backward pass in-place

    Returns:
        Cross entropy loss tensor:
            - If reduction='none': tensor of shape (M,) with per-example losses
            - If reduction='mean': scalar tensor with mean loss
            - If reduction='sum': scalar tensor with sum of losses
    """
    loss = CrossEntropyFunction.apply(
        x,
        target,
        lse_partial,
        weight,
        ignore_index,
        inplace_backward,
    )
    if reduction == "mean":
        if weight is not None:
            valid = (target != ignore_index) & (target >= 0) & (target < weight.shape[0])
            denom = (weight[target.clamp(0, max(weight.shape[0] - 1, 0))] * valid).sum()
            return loss.sum() / denom
        return loss.sum() / (target != ignore_index).sum().float()
    elif reduction == "sum":
        return loss.sum()
    elif reduction == "none":
        return loss
    else:
        raise ValueError(
            f"Invalid reduction mode: {reduction}. Expected one of 'none', 'mean', or 'sum'"
        )
