# Copyright (c) 2025, Tri Dao.

from typing import Tuple, get_origin
from functools import lru_cache, wraps
from dataclasses import dataclass, fields

import copy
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


def max_cluster_size(arch_major: int) -> int:
    """Largest CTA cluster (in CTAs) that GPUs of this major arch can launch.

    SM90 and SM10x (H100, B200/B300) launch up to 16 CTAs with the non-portable
    cluster opt-in. Thor (SM110) and SM12x stop at the portable 8: a 16-CTA
    launch fails with cudaErrorInvalidClusterSize even with
    cudaFuncAttributeNonPortableClusterSizeAllowed. SM8x has no clusters.
    """
    if arch_major < 9:
        return 1
    return 16 if arch_major in (9, 10) else 8


def max_full_gpu_cluster_size(arch_major: int) -> int:
    """Largest cluster size whose clusters still spread over (nearly) every SM.

    All CTAs of a cluster run in one GPC. Thor (SM110) has a single GPC with 8
    SMs, so 8-CTA clusters only ever run on 8 of its 20 SMs, while 4-CTA
    clusters reach all of them (measured with %smid). Elsewhere this is
    max_cluster_size.
    """
    return 4 if arch_major == 11 else max_cluster_size(arch_major)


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
