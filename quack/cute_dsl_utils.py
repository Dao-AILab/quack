# Copyright (c) 2025, Tri Dao.

from typing import Optional, Tuple, get_origin
from functools import lru_cache
from dataclasses import dataclass, fields

import os
import re

import torch

import cutlass
from cutlass import Int32, Int64, Float16, BFloat16, Float32
from cutlass.base_dsl.tvm_ffi_builder import spec
from cutlass.cutlass_dsl import NumericMeta


StaticTypes = (cutlass.Constexpr, NumericMeta, int, bool, str, float, type(None))


# Patch the TVM-FFI converter for NamedTuple arguments. It honors Constexpr only on dataclass
# fields (as a literal, checked against the value passed at call time). Here:
# - A NamedTuple field annotated cutlass.Constexpr[T] is emitted as ConstNone, not as a runtime
#   arg: the compile-time value is baked in, and the caller passes None for it.
# - A NamedTuple passed to a parameter annotated `tuple` (a kernel's EpilogueArguments class is
#   minted per epilogue) is converted with its own field annotations, not as a plain tuple.
# The converter recurses through this module global, so the patch also sees nested fields.
# Keyword-only arguments (is_constexpr, adapted, ...) are the converter's own: forward them.
import cutlass.cute._tvm_ffi_args_spec_converter as _converter_module  # noqa

_original_convert_single_arg = _converter_module._convert_single_arg


def _patched_convert_single_arg(arg, arg_name, arg_type, ctx, **kwargs):
    # is_constexpr=True: the converter already treats this as a constexpr (a dataclass field,
    # whose value is passed at call time and checked against the baked one).
    if (
        not kwargs.get("is_constexpr")
        and arg_type is not None
        and get_origin(arg_type) is cutlass.Constexpr
    ):
        return spec.ConstNone(arg_name)
    if (
        isinstance(arg, tuple)
        and hasattr(type(arg), "_fields")
        and (arg_type is None or not hasattr(arg_type, "_fields"))
    ):
        arg_type = type(arg)
    return _original_convert_single_arg(arg, arg_name, arg_type, ctx, **kwargs)


_converter_module._convert_single_arg = _patched_convert_single_arg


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


@lru_cache
def get_device_multiprocessor_count(device_id: int = 0) -> int:
    return cutlass.utils.HardwareInfo(device_id).get_device_multiprocessor_count()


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


def pin_cpu_only_dsl_arch(*, clear_fp_cache: bool = True) -> Optional[str]:
    """On a GPU-less host with QUACK_ARCH set and CUTE_DSL_ARCH unset, latch
    CuTeDSL's ptxas target to QUACK_ARCH so synchronous compiles, fingerprints,
    and async workers agree instead of defaulting to sm_100a."""
    if os.environ.get("CUTE_DSL_ARCH") is not None:
        return None
    quack_arch = os.environ.get("QUACK_ARCH")
    if not quack_arch:
        return None
    try:
        import torch

        if torch.cuda.is_available():
            return None
    except Exception:
        pass
    major, minor = _parse_arch_str(quack_arch)
    cc = f"{major}{minor}"
    target = f"sm_{cc}a" if major >= 9 else f"sm_{cc}"
    try:
        from cutlass.cutlass_dsl import CuTeDSL

        envar = CuTeDSL._get_dsl().envar
        if envar.arch != target:
            envar.arch = target
            if clear_fp_cache:
                import sys

                jit_mod = sys.modules.get("quack.cache.jit")
                if jit_mod is not None:
                    jit_mod._compute_source_fingerprint.cache_clear()
    except Exception:
        pass
    return target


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


def _get_device_capacity(device: torch.device | None) -> Tuple[int, int]:
    arch_override = os.environ.get("QUACK_ARCH")
    if arch_override is not None:
        return _parse_arch_str(arch_override)
    return torch.cuda.get_device_capability(device)


_get_device_capacity_cached = lru_cache(_get_device_capacity)


def get_device_capacity(
    device: torch.device | torch.Tensor | None = None,
) -> Tuple[int, int]:
    """Return (major, minor) device capability.

    Override with QUACK_ARCH (e.g. 'sm_90' or '90') for CPU-only compilation
    without a GPU present.

    Accepts either a ``torch.device`` or a tensor and canonicalizes to the
    underlying device before consulting the cached helper. This avoids leaking
    tensors through the LRU cache key.
    """
    if isinstance(device, torch.Tensor):
        device = device.device
    # Dynamo skips lru_cache wrappers and warns; trace the uncached helper directly.
    if torch.compiler.is_compiling():
        return _get_device_capacity(device)
    return _get_device_capacity_cached(device)


@lru_cache
def get_compile_target_capacity() -> Tuple[int, int]:
    """Return (major, minor) of the ptxas COMPILE TARGET, not the dispatch arch.

    ``get_device_capacity`` answers "which kernel class / configs get traced"
    and honors ``QUACK_ARCH``. This helper answers "which instructions may the
    traced code emit" — a property of the actual compile target, and the two
    diverge on the CI proxy legs (``QUACK_ARCH=120`` on an H100 still compiles
    the SM120-dispatched code for sm_90a). Same derivation order as the
    async-compile pool's ``_detect_arch_env``: ``CUTE_DSL_ARCH`` if set (pool
    workers are GPU-blind and get it pinned), else the physical GPU, else
    ``QUACK_ARCH`` (CPU-only cross-compile box, where dispatch arch is the
    only target there is).
    """
    cute_arch = os.environ.get("CUTE_DSL_ARCH")
    if cute_arch is not None:
        return _parse_arch_str(cute_arch)
    if torch.cuda.is_available():
        return torch.cuda.get_device_capability()
    arch_override = os.environ.get("QUACK_ARCH")
    if arch_override is not None:
        return _parse_arch_str(arch_override)
    raise RuntimeError(
        "Cannot determine compile target: no GPU present and neither "
        "CUTE_DSL_ARCH nor QUACK_ARCH is set"
    )


def autotune_arch_key(device: torch.device | torch.Tensor | None = None):
    """Arch key for autotune caches (in-memory and disk).

    Returns the plain ``(major, minor)`` dispatch arch on native runs where
    compile target and dispatch arch agree; returns ``(dispatch, target)``
    when an env override separates them (e.g. ``QUACK_ARCH=100`` on Rubin)
    so a proxy run whose stage fitting used Rubin's SMEM/TMEM capacities cannot
    poison a B200 autotune cache.
    """
    cap = get_device_capacity(device)
    try:
        target = get_compile_target_capacity()
    except RuntimeError:
        target = cap
    return cap if target == cap else (cap, target)


def _partition_fields(obj):
    """Split dataclass fields into (constexpr_dict, non_constexpr_dict) by type."""
    all_fields = {field.name: getattr(obj, field.name) for field in fields(obj)}
    constexpr = {n: f for n, f in all_fields.items() if isinstance(f, StaticTypes)}
    non_constexpr = {n: f for n, f in all_fields.items() if not isinstance(f, StaticTypes)}
    return constexpr, non_constexpr


def _new_from_mlir_values(self, values):
    constexpr_fields, non_constexpr_fields = _partition_fields(self)
    for (name, field), n_items in zip(non_constexpr_fields.items(), self._values_pos):
        non_constexpr_fields[name] = cutlass.new_from_mlir_values(field, values[:n_items])
        values = values[n_items:]
    return self.__class__(**non_constexpr_fields, **constexpr_fields)


def _namedtuple_new_from_mlir_values(self, values):
    """Generic __new_from_mlir_values__ for NamedTuples.

    Applied to NamedTuple classes via the ``@mlir_namedtuple`` decorator.

    Fields that are None or Constexpr (StaticTypes) are preserved from ``self`` (the compile-time
    template). Only non-static fields consume MLIR values. Multi-value fields (e.g. cute.Tensor)
    consume the correct number of values via ``cutlass.new_from_mlir_values``.

    Constexpr fields (annotated ``cutlass.Constexpr[T]``) are baked into the compiled kernel via
    a converter patch (see above). At call time, pass None for these fields.
    """
    from cutlass.base_dsl.typing import get_mlir_types

    values = list(values)
    new_fields = []
    for field_val in self:
        if field_val is None or isinstance(field_val, StaticTypes):
            new_fields.append(field_val)
        else:
            n_items = len(get_mlir_types(field_val))
            new_fields.append(cutlass.new_from_mlir_values(field_val, values[:n_items]))
            values = values[n_items:]
    return self.__class__(*new_fields)


def _namedtuple_dynamic_fields(self):
    """Yield fields that are represented by MLIR/runtime values.

    Keep this in sync with ``_namedtuple_new_from_mlir_values``: fields that
    are ``None`` or plain Python compile-time constants are preserved from the
    compile-time template and do not consume MLIR block arguments.
    """
    for field_val in self:
        if field_val is None or isinstance(field_val, StaticTypes):
            continue
        yield field_val


def _namedtuple_extract_mlir_values(self):
    """Generic ``__extract_mlir_values__`` for ``@mlir_namedtuple`` classes.

    Must agree with ``__get_mlir_types__`` field-for-field: without this, the
    DSL's default tuple walk emits values for static fields (e.g. a plain int
    width) that the declared types skipped — an off-by-N operand arity at the
    generated call site (llvm.call verification failure)."""
    values = []
    for field_val in _namedtuple_dynamic_fields(self):
        values.extend(cutlass.extract_mlir_values(field_val))
    return values


def _namedtuple_c_pointers(self):
    """Generic ``JitArgument.__c_pointers__`` for ``@mlir_namedtuple`` classes."""
    from cutlass.base_dsl.typing import get_c_pointers

    ptrs = []
    for field_val in _namedtuple_dynamic_fields(self):
        ptrs.extend(get_c_pointers(field_val))
    return ptrs


def _namedtuple_get_mlir_types(self):
    """Generic ``JitArgument.__get_mlir_types__`` for ``@mlir_namedtuple`` classes."""
    from cutlass.base_dsl.typing import get_mlir_types

    types = []
    for field_val in _namedtuple_dynamic_fields(self):
        types.extend(get_mlir_types(field_val))
    return types


def mlir_namedtuple(cls):
    """Decorator that makes a NamedTuple usable as a CuTe JIT argument.

    Adds the full ``JitArgument`` protocol.  This matters even when a concrete
    instance has no dynamic fields: newer CuTe DSL versions warn for non-
    constexpr compile-only arguments that flatten to zero MLIR values unless
    they explicitly implement the protocol.

    Usage::

        @mlir_namedtuple
        class MyArgs(NamedTuple):
            tensor_arg: cute.Tensor
            const_arg: cutlass.Constexpr[int] = 0
    """
    cls.__c_pointers__ = _namedtuple_c_pointers
    cls.__get_mlir_types__ = _namedtuple_get_mlir_types
    cls.__extract_mlir_values__ = _namedtuple_extract_mlir_values
    cls.__new_from_mlir_values__ = _namedtuple_new_from_mlir_values
    return cls


@dataclass
class ParamsBase:
    def __extract_mlir_values__(self):
        _, non_constexpr_fields = _partition_fields(self)
        values, self._values_pos = [], []
        for obj in non_constexpr_fields.values():
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    __new_from_mlir_values__ = _new_from_mlir_values
