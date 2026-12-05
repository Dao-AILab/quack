# Copyright (c) 2025, Tri Dao.

from typing import Tuple, get_origin, get_type_hints
from functools import lru_cache, wraps
from dataclasses import dataclass, fields

import copy
import os
import re

import torch

import cutlass
from cutlass import Int32, Int64, Float16, BFloat16, Float32
from cutlass.base_dsl.typing import get_c_pointers, get_mlir_types


torch2cute_dtype_map = {
    torch.uint8: cutlass.Uint8,
    torch.int8: cutlass.Int8,
    torch.uint16: cutlass.Uint16,
    torch.int16: cutlass.Int16,
    torch.uint32: cutlass.Uint32,
    # Packed fp4: dlpack presents the logical (doubled) K extent to the DSL.
    torch.float4_e2m1fn_x2: cutlass.Float4E2M1FN,
    torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    torch.float8_e5m2: cutlass.Float8E5M2,
    torch.float8_e8m0fnu: cutlass.Float8E8M0FNU,
    torch.float16: Float16,
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
    torch.int32: Int32,
    torch.int64: Int64,
}


def _resolve_cuda_device_index(device: int | str | torch.device | torch.Tensor | None) -> int:
    if isinstance(device, torch.Tensor):
        device = device.device
    if isinstance(device, str):
        device = torch.device(device)
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"Expected a cuda device, but got: {device}")
        return torch.cuda.current_device() if device.index is None else device.index
    return int(device)


def _cuda_device_query(fn=None, *, default_device=None):
    """Cache a per-CUDA-device query keyed by resolved device ordinal.

    Accepts ``int``, ``torch.device``, ``torch.Tensor``, or ``None`` (resolved
    via ``torch.cuda.current_device()`` before caching so tensors never leak
    into the cache key and device switches on heterogeneous/MIG hosts do not
    serve stale entries). Bypasses ``lru_cache`` under ``torch.compile`` so
    Dynamo does not emit ``lru_cache`` warnings.
    """

    def decorate(f):
        cached = lru_cache(maxsize=None)(f)

        @wraps(f)
        def wrapper(device: int | str | torch.device | torch.Tensor | None = default_device):
            idx = _resolve_cuda_device_index(device)
            if torch.compiler.is_compiling():
                return f(idx)
            return cached(idx)

        wrapper.cache_clear = cached.cache_clear
        return wrapper

    return decorate if fn is None else decorate(fn)


@_cuda_device_query(default_device=0)
def get_device_multiprocessor_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@lru_cache
def get_max_active_clusters(
    cluster_size: int,
    device_capacity: Tuple[int, int] | None = None,
    device_id: int = 0,
) -> int:
    if device_capacity is None:
        device_capacity = get_device_capacity()
    if device_capacity[0] < 9:
        if cluster_size != 1:
            raise ValueError("SM8x kernels do not support CTA clusters; cluster_size must be 1")
        return get_device_multiprocessor_count(device_id)
    return cutlass.utils.HardwareInfo(device_id).get_max_active_clusters(cluster_size=cluster_size)


def max_cluster_size(arch_major: int, arch_minor: int = 0) -> int:
    """Largest CTA cluster (in CTAs) that GPUs of this arch can launch *and*
    that QuACK's multicast plumbing can address.

    SM90 and SM10x (H100, B200/B300) launch up to 16 CTAs with the non-portable
    cluster opt-in. Thor (SM110) and SM12x stop at the portable 8: a 16-CTA
    launch fails with cudaErrorInvalidClusterSize even with
    cudaFuncAttributeNonPortableClusterSizeAllowed. SM8x has no clusters.

    Rubin (sm_107) hardware launches 32-CTA clusters and PTX 9.4+ has
    ``.multicast::cluster::32b`` (sm_107f) on TMA/mbarrier/tcgen05.commit,
    but DSL 4.9.0 cannot emit it: ``create_tma_multicast_mask`` raises
    ``ValueError: the mask may not fit into a 16-bit integer`` for a
    32-CTA layout, TMA copy issuance truncates ``Int16(mcast_mask)``
    (cpasync/copy.py), and tcgen05 commit truncates ``Int16(mask)``
    (tcgen05/helpers.py). Ranks 16-31 are unaddressable, so the 16-CTA
    multicast-mask cap stays 16 for (10, 7) — in all three places that enforce
    it (here, ``gemm_config.config_supports``, and ``GemmSm100`` ctor +
    ``is_valid_mma_tiler_and_cluster_shape``; Thor's 8-CTA launch limit is
    enforced by ``max_cluster_size`` / ``config_supports``) — until the DSL
    lands 32b masks. Inline PTX was rejected for now: it means bypassing cute.copy
    atom lowering (box-split partitioning included) for every multicast
    TMA load plus the commit, for an unmeasured gain. The scheduler
    already scales to 32 (lane arming is ``lane_idx < cluster_size`` over
    one warp); blockscaled stays <=4/dim (SF multicast), so cluster-32
    would be dense-only.
    """
    if arch_major < 9:
        return 1
    return 16 if arch_major in (9, 10) else 8


def max_full_gpu_cluster_size(arch_major: int, arch_minor: int = 0) -> int:
    """Largest cluster size whose clusters still spread over (nearly) every SM.

    All CTAs of a cluster run in one GPC. Thor (SM110) has a single GPC with 8
    SMs, so 8-CTA clusters only ever run on 8 of its 20 SMs, while 4-CTA
    clusters reach all of them (measured with %smid). Elsewhere this is
    max_cluster_size.
    """
    return 4 if arch_major == 11 else max_cluster_size(arch_major, arch_minor)


# Known-hardware capacities, keyed by (major, minor). The DSL queries are the
# primary source when they know the arch; these constants are the cross-check
# (a DSL that answers differently for a charted arch is a bug worth failing
# loudly on, not silently sizing stages against) and the fallback for archs
# the installed DSL does not chart yet (e.g. sm_110 TMEM in DSL 4.9).
_SMEM_CAPACITY_BYTES = {
    (10, 0): 232448,  # B200
    (10, 3): 232448,  # B300 / GB300
    (10, 7): 334848,  # Rubin
    (11, 0): 232448,  # Thor
}
_TMEM_ALLOC_COLS = {
    (10, 0): 512,
    (10, 3): 512,
    (10, 7): 576,  # Rubin
    (11, 0): 512,  # Thor runs the SM100 kernel; DSL 4.9 does not chart sm_110
}


# TODO(NVIDIA/cutlass#3986): Remove this 256 KiB cap once CuTeDSL >= 4.9.1 is
# required. Through CuTeDSL 4.9.0, tcgen05 shared-memory descriptors for
# SM100-typed narrow-K blockscaled MMA atoms (MmaMXF8Op, MmaMXF8F6F4Op,
# MmaMXF4Op, MmaMXF4NVF4Op) mask start_address to 14 bits (0x3FC0), shifting
# any operand/stage starting at >= 256 KiB down by 256 KiB and silently reading
# wrong SMEM. 256 KiB physical minus the 1 KiB CUDA driver reserve (matching
# get_smem_capacity_in_bytes's physical - 1024 contract) keeps all SharedStorage
# buffers strictly below 256 KiB until 4.9.1+ lands.
_SMEM_CAP_CUTLASS_3986 = 256 * 1024 - 1024  # 261120 B usable (256 KiB physical)


def _cutlass_version() -> Tuple[int, int, int]:
    """Parse ``cutlass.__version__`` into ``(major, minor, patch)``."""
    parts = [
        int(m.group(0)) for p in cutlass.__version__.split(".")[:3] if (m := re.match(r"\d+", p))
    ]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def smem_capacity_bytes(capacity: Tuple[int, int]) -> int:
    """Usable shared-memory bytes per CTA for a (major, minor) arch.

    Minor-aware: Rubin (10, 7) has 334848 B where the rest of SM10x has
    232448 B. Asserts against the charted constant when the DSL knows the
    arch; falls back to the constant when it does not. Capped at 256 KiB
    physical (261120 B usable) on CuTeDSL < 4.9.1 for NVIDIA/cutlass#3986.
    """
    major, minor = capacity
    known = _SMEM_CAPACITY_BYTES.get((major, minor))
    try:
        queried = cutlass.memory.get_smem_capacity_in_bytes(f"sm_{major}{minor}")
    except Exception:
        assert known is not None, f"no smem capacity for sm_{major}{minor} (DSL query failed)"
        cap = known
    else:
        assert known is None or queried == known, (
            f"DSL smem capacity for sm_{major}{minor} is {queried}, charted {known}"
        )
        cap = queried
    if cap > _SMEM_CAP_CUTLASS_3986 and _cutlass_version() < (4, 9, 1):
        return _SMEM_CAP_CUTLASS_3986
    return cap


def tmem_alloc_cols(capacity: Tuple[int, int]) -> int:
    """Tensor-memory allocation columns for a (major, minor) arch.

    Minor-aware: Rubin (10, 7) has 576 cols where the rest of SM10x has 512.
    Same query/assert/fallback contract as ``smem_capacity_bytes``.
    """
    import cutlass.cute as cute

    major, minor = capacity
    known = _TMEM_ALLOC_COLS.get((major, minor))
    try:
        queried = cute.arch.get_max_tmem_alloc_cols(f"sm_{major}{minor}")
    except Exception:
        assert known is not None, f"no TMEM capacity for sm_{major}{minor} (DSL query failed)"
        return known
    assert known is None or queried == known, (
        f"DSL TMEM cols for sm_{major}{minor} is {queried}, charted {known}"
    )
    return queried


def round_tmem_alloc_cols(cols: int, capacity: Tuple[int, int]) -> int:
    """Round a TMEM column count to the smallest legal allocation width.

    Non-exclusive allocations (<= 512 cols) must be a power of two in [32, 512].
    Exclusive allocations above 512 cols (Rubin sm_107, up to 576 cols) may be
    any multiple of 32 in (512, max_cols] (PTX ISA tcgen05.alloc.exclusive).
    """
    max_cols = tmem_alloc_cols(capacity)
    if cols <= 512:
        num_cols = 32
        while num_cols < cols:
            num_cols *= 2
    else:
        num_cols = ((cols + 31) // 32) * 32
    assert num_cols <= max_cols, (
        f"TMEM allocation needs {cols} cols (rounded to {num_cols}), "
        f"exceeds {max_cols}-col capacity for sm_{capacity[0]}{capacity[1]}"
    )
    return num_cols


def per_cta_smem_capacity(smem_capacity: int, occupancy: int) -> int:
    """Usable per-CTA SMEM budget for ``occupancy`` resident CTAs/SM.

    ``cutlass.memory.get_smem_capacity_in_bytes`` returns ``physical - 1024``
    (subtracting the 1 KB CUDA driver reserve for 1 CTA). With ``occupancy > 1``
    each resident CTA pays its own 1 KB reserve, so the usable per-CTA budget is
    ``(physical // occupancy) - 1024``.
    """
    return (smem_capacity + 1024) // occupancy - 1024


def _parse_arch_str(arch_str: str) -> Tuple[int, int]:
    """Parse arch string (e.g. 'sm_90', 'sm90', '90', 'sm_100a') to (major, minor) tuple."""
    match = re.match(r"^(?:sm_?)?(\d+)(\d)([af]?)$", arch_str.strip(), re.IGNORECASE)
    if not match:
        raise ValueError(f"Invalid QUACK_ARCH format: {arch_str!r} (expected e.g. '90', 'sm_90')")
    major, minor, _ = match.groups()
    return int(major), int(minor)


@_cuda_device_query
def _get_cuda_device_capacity(device_index: int) -> Tuple[int, int]:
    return torch.cuda.get_device_capability(device_index)


def get_device_capacity(
    device: int | str | torch.device | torch.Tensor | None = None,
) -> Tuple[int, int]:
    """Return (major, minor) device capability.

    Override with QUACK_ARCH (e.g. 'sm_90' or '90') for CPU-only compilation
    without a GPU present.
    """
    arch_override = os.environ.get("QUACK_ARCH")
    if arch_override is not None:
        return _parse_arch_str(arch_override)
    return _get_cuda_device_capacity(device)


@lru_cache
def get_compile_target_capacity() -> Tuple[int, int]:
    """Return (major, minor) of the ptxas COMPILE TARGET, not the dispatch arch.

    ``get_device_capacity`` answers "which kernel class / configs get traced"
    and honors ``QUACK_ARCH``. This helper answers "which instructions may the
    traced code emit" — a property of the actual compile target, and the two
    diverge on the CI proxy legs (``QUACK_ARCH=120`` on an H100 still compiles
    the SM120-dispatched code for sm_90a). Host packing and worker decode must
    agree even if the environment changes after the DSL latches its target.
    """
    from quack.cache.jit import _compile_target

    return _parse_arch_str(_compile_target())


def autotune_arch_key(device: int | str | torch.device | torch.Tensor | None = None):
    """Arch key for autotune caches (in-memory and disk).

    Returns the plain ``(major, minor)`` dispatch arch on native runs where
    compile target and dispatch arch agree; returns ``(dispatch, target)``
    when an env override separates them (e.g. ``QUACK_ARCH=100`` on Rubin)
    so a proxy run whose stage fitting used Rubin's SMEM/TMEM capacities cannot
    poison a B200 autotune cache.
    """
    cap = get_device_capacity(device)
    target = get_compile_target_capacity()
    return cap if target == cap else (cap, target)


class MlirFieldsMixin:
    """Carry a Python object through kernel and control-flow regions.

    ``_mlir_fields`` names the attributes that hold runtime values: a CuTe value, a tuple,
    or another object the DSL can carry. None and plain numbers take no MLIR value and stay
    as they are, also inside a tuple; a dtype must not be listed. A rebuilt object is a
    shallow copy with those attributes replaced, so every other attribute is a compile-time
    constant shared with the original.
    """

    _mlir_fields: Tuple[str, ...] = ()

    def __extract_mlir_values__(self):
        values = [cutlass.extract_mlir_values(getattr(self, name)) for name in self._mlir_fields]
        self._mlir_counts = [len(v) for v in values]
        return [v for field_values in values for v in field_values]

    def __new_from_mlir_values__(self, values):
        # The DSL extracts before it rebuilds. Reuse those counts: extracting again can emit
        # IR, e.g. a constant for an Int32 that holds a Python number.
        if not hasattr(self, "_mlir_counts"):
            self.__extract_mlir_values__()
        assert len(values) == sum(self._mlir_counts), "fields changed since extraction"
        new = copy.copy(self)
        for name, n in zip(self._mlir_fields, self._mlir_counts):
            setattr(new, name, cutlass.new_from_mlir_values(getattr(self, name), values[:n]))
            values = values[n:]
        return new


@dataclass
class ParamsBase(MlirFieldsMixin):
    """MlirFieldsMixin for a dataclass, without the list: every field that isn't a dtype (or
    another class) is in ``_mlir_fields``, where plain numbers stay compile-time. Annotate
    those ``cutlass.Constexpr[...]`` for the reader; the value decides.

    Prefer it to CuTe-DSL's own support for dataclasses, which makes every plain number a
    runtime value, including the ints inside a tuple, unless the field is annotated
    ``cutlass.Constexpr[...]``."""

    @property
    def _mlir_fields(self) -> Tuple[str, ...]:
        return tuple(f.name for f in fields(self) if not isinstance(getattr(self, f.name), type))


def mlir_namedtuple(cls):
    """Decorator that makes a NamedTuple usable as a launch argument of a CuTe kernel.

    CuTe already carries a NamedTuple field by field, but it warns about one whose fields are
    all None (e.g. a plain GEMM's EpilogueArguments) unless the class has these methods.
    They do what CuTe does for a plain tuple.

    Every field is passed at run time (or None), so ``Constexpr`` fields are rejected: CuTe's
    TVM-FFI converter would pass one to a kernel compiled without it. For a struct that is
    not a launch argument use a :class:`ParamsBase` dataclass, where they work. A
    compile-time choice of the caller belongs on the kernel object.
    """
    for name, annotation in get_type_hints(cls).items():
        if annotation is cutlass.Constexpr or get_origin(annotation) is cutlass.Constexpr:
            raise TypeError(
                f"{cls.__name__}.{name}: a NamedTuple is a launch argument, so its fields cannot "
                "be Constexpr. If it is only built inside @cute.jit code, make it a ParamsBase "
                "dataclass; otherwise set the value on the kernel object."
            )
    cls.__c_pointers__ = lambda self: get_c_pointers(tuple(self))
    cls.__get_mlir_types__ = lambda self: get_mlir_types(tuple(self))
    cls.__extract_mlir_values__ = lambda self: cutlass.extract_mlir_values(tuple(self))
    cls.__new_from_mlir_values__ = lambda self, values: type(self)(
        *cutlass.new_from_mlir_values(tuple(self), values)
    )
    return cls
