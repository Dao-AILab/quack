# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.

import math
from typing import Any, Callable, NamedTuple, Optional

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


def default_vecsize(N: int, *dtypes) -> int:
    """Default 16-byte vector width (in elements) for ``N`` and non-None CuTe dtypes."""
    return math.gcd(N, 128 // max(dt.width for dt in dtypes if dt is not None))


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
        if t is not None:
            g = math.gcd(g, tensor_align_elems(t, leading_dim=leading_dim, max_bytes=max_bytes))
    return g


def make_fake_tensor(
    dtype, shape, divisibility=1, leading_dim=-1, stride_div=None
) -> Optional[cute.Tensor]:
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
    sub-byte cases from over-claiming. ``stride_div`` relaxes the strides alone.
    """
    if dtype is None:
        return None
    if leading_dim is not None and leading_dim < 0:
        leading_dim = len(shape) + leading_dim
    stride_div = divisibility if stride_div is None else stride_div
    stride = tuple(
        cute.sym_int64(divisibility=stride_div) if i != leading_dim else 1
        for i in range(len(shape))
    )
    assumed_align = max(divisibility * dtype.width // 8, 1)
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=assumed_align)


class Layout(NamedTuple):
    """How a kernel addresses one tensor parameter, stated once: it is what
    :func:`make_fake_tensor` promises the compiler, and so what a caller's tensor has to
    meet. ``leading_dim`` has unit stride (None: no dim does, the kernel reads element by
    element); every other stride and the base pointer are multiples of ``div`` elements."""

    div: int = 1
    leading_dim: Optional[int] = -1

    def of(self, dtype, shape) -> Optional["Param"]:
        """A parameter with this layout, or None for an optional tensor the kernel is
        built without (``dtype`` None). A str in ``shape`` names a run-time size; the same
        name in two parameters says the sizes are equal."""
        return None if dtype is None else Param(dtype, tuple(shape), self)

    def admits(self, key) -> bool:
        """Does a tensor with this :class:`quack.dispatch.TensorKey` meet the layout? Rows
        that are one row (a stride of 0) do: these kernels address memory themselves, and
        an output that overlaps itself is the caller's to avoid, as any overlap is."""
        return key.fits(self.div, self.leading_dim, broadcast=True)

    def requirement(self) -> str:
        """The layout in words, for an error about a tensor that does not meet it."""
        parts = []
        if self.leading_dim is not None:
            parts.append(f"contiguous along dim {self.leading_dim}")
        if self.div > 1:
            parts.append(f"aligned to {self.div} elements (its pointer and other strides)")
        return " and ".join(parts) or "a strided tensor"


class Param(NamedTuple):
    """One tensor parameter of a kernel: see :meth:`Layout.of`."""

    dtype: Any
    shape: tuple
    layout: Layout


def compile_kernel(kernel_obj, params):
    """``cute.compile`` a kernel whose parameters, before the stream, are ``params``: a
    :class:`Param` per tensor, None for an optional tensor it is built without, and
    anything else as the compile-time stand-in it is (``Int32(0)`` for a scalar)."""
    sizes: dict = {}
    size = lambda d: sizes.setdefault(d, cute.sym_int()) if isinstance(d, str) else d
    fake = lambda p: make_fake_tensor(
        p.dtype, tuple(map(size, p.shape)), p.layout.div, p.layout.leading_dim
    )
    fakes = [fake(p) if isinstance(p, Param) else p for p in params]
    return cute.compile(kernel_obj, *fakes, make_fake_stream(), options="--enable-tvm-ffi")


class KernelHandle:
    """A kernel that is named but not built yet: ``fn`` compiles it (or loads it from the
    jit cache) on first use, and ``params`` describes its parameters in order, a
    :class:`Param` for each tensor. The dispatch runtime reads them to decide whether a
    call's tensors can be handed to the kernel as they are, before paying for ``fn``."""

    __slots__ = ("_compile", "_args", "params")

    def __init__(self, compile: Callable, args: tuple, params: tuple):
        self._compile, self._args, self.params = compile, args, params

    @property
    def fn(self):
        return self._compile(*self._args)


class KernelSpec:
    """Mixin for a kernel class that states its parameters in ``signature(*args)`` and
    builds itself from the same arguments in a jit-cached ``compile(*args)``."""

    @classmethod
    def handle(cls, *args) -> KernelHandle:
        return KernelHandle(cls.compile, args, tuple(cls.signature(*args)))


def div_for_dtype(dtype):
    """16-byte alignment: divisibility in elements = 128 // dtype_width_bits."""
    return 128 // dtype.width


def fake_batched(dtype, x, y, l, leading_dim, divisibility, stride_div=None):  # noqa: E741
    """Batch-first (l, x, y) fake tensor; ``leading_dim`` indexes into (x, y).

    Batched tensors cross the FFI boundary in the caller's natural torch order
    (l, x, y) and the kernel rotates them to (x, y, l) at trace time
    (GemmBase.rotate_batch_last), so the batch dim always prepends — hence the
    ``+ 1``. Pass ``l=None`` for a varlen-flattened 2D (x, y) tensor.
    """
    if l is None:
        return make_fake_tensor(dtype, (x, y), divisibility, leading_dim, stride_div)
    return make_fake_tensor(dtype, (l, x, y), divisibility, leading_dim + 1, stride_div)


def make_fake_stream():
    """Fake CUDA stream for tensor-free compilation (real stream comes from the TVM FFI env)."""
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
