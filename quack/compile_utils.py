# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.

import math
from typing import Optional

import cutlass.cute as cute


def tensor_align_elems(t, leading_dim: int = -1, max_bytes: int = 16) -> int:
    """Element divisibility (up to ``max_bytes // elem_bytes``) guaranteed by both
    ``t.data_ptr()`` and every non-leading stride of ``t``.

    Exact for power-of-2 element sizes dividing ``max_bytes`` (all standard CUDA
    dtypes) and conservatively safe (never overclaims) otherwise. Matches the
    TVM-FFI contract enforced by :func:`make_fake_tensor`.
    """
    elem_bytes = t.element_size()
    if elem_bytes < 1 or elem_bytes > max_bytes:
        return 1
    ptr = t.data_ptr()
    if ptr % elem_bytes != 0:
        return 1
    strides = t.stride()
    ndim = len(strides)
    if leading_dim == -1 or leading_dim == ndim - 1:
        return math.gcd(max_bytes // elem_bytes, ptr // elem_bytes, *strides[:-1])
    ld = leading_dim + ndim if leading_dim < 0 else leading_dim
    return math.gcd(max_bytes // elem_bytes, ptr // elem_bytes, *strides[:ld], *strides[ld + 1 :])


def validate_writable_output(t, name: str, leading_dim: int = -1) -> None:
    """Validate that a writable output tensor has stride 1 on its non-singleton
    ``leading_dim`` (the static stride-1 contract enforced by TVM-FFI)."""
    # Checked in order of cost on the hot path: a stride-1 output returns after one call.
    if t.stride(leading_dim) == 1 or t.numel() == 0:
        return
    if t.shape[leading_dim] > 1:
        raise ValueError(
            f"{name} must be contiguous along dim {leading_dim}, "
            f"got shape={tuple(t.shape)} stride={t.stride()}"
        )


def ensure_last_dim_contiguous(t):
    """Materialize a contiguous copy only when a non-None tensor has non-unit last-dim stride."""
    if t is None or t.stride(-1) == 1 or t.shape[-1] <= 1:
        return t
    return t.contiguous()


def common_vecsize(
    N: int,
    *tensors,
    leading_dim: int = -1,
    max_vec: Optional[int] = None,
    max_bytes: int = 16,
) -> int:
    """Largest vector width dividing ``N``, optional ``max_vec``, and every
    non-None tensor's pointer and non-leading stride alignment (in elements).
    """
    g = N if max_vec is None else math.gcd(N, max_vec)
    for t in tensors:
        if t is None:
            continue
        if leading_dim != -1:
            g = math.gcd(g, tensor_align_elems(t, leading_dim, max_bytes))
            continue
        # tensor_align_elems(t) inlined for the common leading_dim=-1 case: this runs on
        # every eager call of the reduction kernels, and the call overhead dominates.
        elem_bytes = t.element_size()
        if elem_bytes < 1 or elem_bytes > max_bytes:
            return 1
        ptr = t.data_ptr()
        if ptr % elem_bytes != 0:
            return 1
        g = math.gcd(g, max_bytes // elem_bytes, ptr // elem_bytes, *t.stride()[:-1])
    return g


# fast_path_note: the eager entry points of rmsnorm / layernorm, softmax, cross_entropy and
# rms_final_reduce skip validate_writable_output, ensure_last_dim_contiguous and
# common_vecsize when every input and every vectorized output is contiguous and every
# vectorized operand has a 16-byte aligned data_ptr. Then the first two are no-ops, and
# common_vecsize is gcd(N, 16 // widest element size), because the non-leading strides of a
# contiguous tensor are multiples of N.
# - Size-1 dims: is_contiguous() ignores their stride and common_vecsize does not. The kernels
#   never step along a size-1 dim and TVM-FFI does not check its stride, so the wider vector
#   is safe there (it is what these ops used before 6503f0b).
# - Non-vectorized outputs (rstd, mean, loss, lse, dw / db partials) are not checked: TVM-FFI
#   rejects a non-unit stride on them, as validate_writable_output does on the general path.
# - TVM-FFI still checks every operand's shape, dtype, device, alignment and strides against
#   the compiled signature.
# The check is written out per op: a helper call costs about as much as the check itself, and
# it runs on every eager call.


def make_fake_tensor(dtype, shape, divisibility=1, leading_dim=-1) -> Optional[cute.Tensor]:
    """Build a fake CuTe tensor with dynamic (sym) strides for tensor-free compilation.

    ``leading_dim`` selects the dim whose stride is statically 1 (matching
    ``from_dlpack(...).mark_layout_dynamic(leading_dim=...)``). Pass
    ``leading_dim=None`` for a fully-dynamic layout with no static stride-1 dim
    (matching ``mark_layout_dynamic()`` on a tensor without a contiguous dim).

    ``divisibility`` is in elements; ``assumed_align`` (bytes) is
    ``divisibility * dtype.width // 8``, floored to at least 1 so sub-byte
    dtypes (bool width=1, int4/fp4 width=4) never claim more alignment than
    ``divisibility`` elements guarantee. Callers pick ``divisibility`` for wide
    dtypes' vectorization, so bool tensors flowing through generic paths only
    get the always-safe 1-byte claim; floor (not ceil) keeps non-divisible
    sub-byte cases from over-claiming.
    """
    if dtype is None:
        return None
    if leading_dim is not None and leading_dim < 0:
        leading_dim = len(shape) + leading_dim
    stride = tuple(
        cute.sym_int64(divisibility=divisibility) if i != leading_dim else 1
        for i in range(len(shape))
    )
    assumed_align = max(divisibility * dtype.width // 8, 1)
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=assumed_align)


def div_for_dtype(dtype):
    """16-byte alignment: divisibility in elements = 128 // dtype_width_bits."""
    return 128 // dtype.width


def fake_batched(dtype, x, y, l, leading_dim, divisibility):  # noqa: E741
    """Batch-first (l, x, y) fake tensor; ``leading_dim`` indexes into (x, y).

    Batched tensors cross the FFI boundary in the caller's natural torch order
    (l, x, y) and the kernel rotates them to (x, y, l) at trace time
    (GemmBase.rotate_batch_last), so the batch dim always prepends — hence the
    ``+ 1``. Pass ``l=None`` for a varlen-flattened 2D (x, y) tensor.
    """
    if l is None:
        return make_fake_tensor(dtype, (x, y), leading_dim=leading_dim, divisibility=divisibility)
    return make_fake_tensor(
        dtype, (l, x, y), leading_dim=leading_dim + 1, divisibility=divisibility
    )


def make_fake_stream():
    """Fake CUDA stream for tensor-free compilation (real stream comes from the TVM FFI env)."""
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
