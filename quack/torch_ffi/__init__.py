# Copyright (c) 2026, QuACK team.
"""Generic C++ TORCH_LIBRARY -> Apache TVM-FFI dispatch bridge.

Framework-agnostic: contains zero kernel-specific code. Ops opt in by attaching
a lightweight metadata-only ``cpp=plan_fn`` returning :class:`Kernel` to
``@cute_op(...)``, or calling :func:`try_launch` directly.

Public launch surface:
  * :class:`Kernel` — ``(compile_fn, key, args, div=1)``
  * :func:`arg` — per-tensor element divisibility override (e.g. ``arg(rstd, div=1)``)
  * :func:`is_static` — Dynamo-safe concrete-value check before ``math.gcd`` / keys
  * :func:`try_launch` — ``try_launch(compile_fn, key, args, *, outs, div=1) -> bool``

Controlled via ``QUACK_TORCH_FFI``:
  * ``"auto"`` (default): lazily compile/load once; fall back cleanly if no C++
    toolchain is present.
  * ``"1"``: require the C++ bridge (raise on every call if loading failed).
  * ``"0"``: disable and stay on the Python ``@cute_op`` path.
"""

from __future__ import annotations

import atexit
import hashlib
import os
from pathlib import Path
import struct
import threading
from typing import Any, Callable, NamedTuple, Optional, Sequence
import warnings

import torch
import tvm_ffi
from torch.fx.experimental.symbolic_shapes import has_static_value as _has_static_value
from torch.utils._python_dispatch import _disable_current_modes

# ArgKind constants mirroring _torch_ffi.cpp
ARG_NONE = 0
ARG_TENSOR_IN = 1
ARG_TENSOR_OUT = 2
ARG_FLOAT_SCALAR = 3
ARG_INT_SCALAR = 4
ARG_CONST_FLOAT = 5
ARG_CONST_INT = 6
ARG_STATIC_TUPLE = 7

# DtypeOverride constants mirroring _torch_ffi.cpp
DTYPE_OVERRIDE_NONE = 0
DTYPE_OVERRIDE_E8M0 = 1
DTYPE_OVERRIDE_FP4X2 = 2

# ConstElemKind constants mirroring _torch_ffi.cpp
ELEM_NONE = 0
ELEM_INT = 1
ELEM_FLOAT = 2
ELEM_BOOL = 3

_LOCK = threading.Lock()
_EXT: Any = None
_LOAD_ATTEMPTED: bool = False
_LOAD_ERROR: Optional[Exception] = None
_FAKES_REGISTERED: bool = False
_PLAN_CACHE: dict[Any, tuple[int, int]] = {}
# Guard against mixed-architecture GPUs in one process (quack.cache.jit keys by fn args).
_FIRST_DEVICE_CAP: Optional[tuple[int, int]] = None
# Keep Python refs to CuTe-DSL compiled functions alive while C++ holds TVMFFIObjectHandle.
_KEEPALIVE: list[Any] = []
_TMP_COUNTER: int = 0

_VALID_ALIGNMENTS = (0, 1, 2, 4, 8, 16, 32, 64, 128)


def _float_to_i64_bits(val: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(val)))[0]


def _encode_const_elem(val: Any) -> tuple[int, int]:
    if val is None:
        return ELEM_NONE, 0
    if isinstance(val, bool):
        return ELEM_BOOL, 1 if val else 0
    if isinstance(val, int):
        return ELEM_INT, int(val)
    if isinstance(val, float):
        return ELEM_FLOAT, _float_to_i64_bits(val)
    inner = getattr(val, "value", None)
    if inner is not None and inner is not val:
        return _encode_const_elem(inner)
    raise TypeError(f"Unsupported static tuple element for quack C++ bridge: {val!r} ({type(val)})")


def _pack_tensor_aux(dtype_override: int, req_align: int) -> int:
    if req_align not in _VALID_ALIGNMENTS:
        raise ValueError(f"Unsupported req_align={req_align}; expected one of {_VALID_ALIGNMENTS}")
    if dtype_override not in (DTYPE_OVERRIDE_NONE, DTYPE_OVERRIDE_E8M0, DTYPE_OVERRIDE_FP4X2):
        raise ValueError(f"Unknown dtype_override={dtype_override}")
    return (dtype_override & 0xFF) | ((req_align & 0xFF) << 8)


class ArgSpec(NamedTuple):
    kind: int
    idx: int = 0
    aux: int = 0
    const_bits: int = 0
    static_tuple: Optional[tuple[tuple[int, int], ...]] = None

    @staticmethod
    def none() -> "ArgSpec":
        return ArgSpec(ARG_NONE)

    @staticmethod
    def tensor_in(
        idx: int, dtype_override: int = DTYPE_OVERRIDE_NONE, req_align: int = 0
    ) -> "ArgSpec":
        return ArgSpec(ARG_TENSOR_IN, idx=idx, aux=_pack_tensor_aux(dtype_override, req_align))

    @staticmethod
    def tensor_out(
        idx: int, dtype_override: int = DTYPE_OVERRIDE_NONE, req_align: int = 0
    ) -> "ArgSpec":
        return ArgSpec(ARG_TENSOR_OUT, idx=idx, aux=_pack_tensor_aux(dtype_override, req_align))

    @staticmethod
    def float_scalar(idx: int) -> "ArgSpec":
        return ArgSpec(ARG_FLOAT_SCALAR, idx=idx)

    @staticmethod
    def int_scalar(idx: int) -> "ArgSpec":
        return ArgSpec(ARG_INT_SCALAR, idx=idx)

    @staticmethod
    def const_float(val: float) -> "ArgSpec":
        return ArgSpec(ARG_CONST_FLOAT, const_bits=_float_to_i64_bits(val))

    @staticmethod
    def const_int(val: int) -> "ArgSpec":
        return ArgSpec(ARG_CONST_INT, const_bits=int(val))

    @staticmethod
    def tuple_const(elems: Sequence[Any]) -> "ArgSpec":
        return ArgSpec(ARG_STATIC_TUPLE, static_tuple=tuple(_encode_const_elem(e) for e in elems))


class Kernel(NamedTuple):
    """Metadata-only C++ lowering plan returned by a ``@cute_op(..., cpp=...)`` callback.

    ``div`` is the default vectorization divisibility (in elements, matching
    ``make_fake_tensor(dtype, shape, div)``) derived from static shape/dtype metadata
    without runtime ``data_ptr()``:
      * **Trace time:** ``try_launch`` enforces ``stride(-1) == 1`` and all outer
        strides ``% div == 0`` on FakeTensors (non-conforming strides fall back to
        the Python ``@cute_op``, which narrows ``vecsize`` at runtime).
      * **C++ runtime:** PyTorch CUDA allocations are 256B-aligned (zero-copy fast
        path); rare misaligned read slices (e.g. ``buf[1:].view(M, N)``) are copied
        to a fresh 256B-aligned buffer preserving strides instead of compiling a
        ``vecsize=1`` kernel, while misaligned writable outputs raise.
    """

    compile_fn: Callable[..., Any]
    key: tuple[Any, ...]
    args: tuple[Any, ...]
    div: int = 1


class _ArgOverride(NamedTuple):
    tensor: torch.Tensor
    div: int


def arg(t: Optional[torch.Tensor], div: int = 1) -> Any:
    """Per-tensor element divisibility override for :attr:`Kernel.args`."""
    return None if t is None else _ArgOverride(t, int(div))


def _typed_cache_key(val: Any) -> Any:
    """Type- and signbit-preserving cache key so (True,), (1,), (1.0,), (+0.0,), (-0.0,) never collide."""
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        return ("int", val)
    if isinstance(val, float):
        return ("float", _float_to_i64_bits(val))
    if isinstance(val, tuple):
        return tuple(_typed_cache_key(x) for x in val)
    return (type(val), val)


def is_static(*vals: Any) -> bool:
    """Dynamo-safe check that every value is a concrete (non-symbolic) constant."""
    for v in vals:
        if isinstance(v, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return False
        if isinstance(v, (bool, int, float)):
            if not _has_static_value(v):
                return False
        elif isinstance(v, tuple):
            if not is_static(*v):
                return False
    return True


def _register_fakes() -> None:
    global _FAKES_REGISTERED
    if _FAKES_REGISTERED:
        return

    @torch.library.register_fake("quack_c::run_tvm_ffi_flat")
    def _fake_run_tvm_ffi_flat(plan_id, nonce, i0, i1, i2, i3, o0, o1, o2, o3, f0, f1, s0, s1):
        return None

    @torch.library.register_fake("quack_c::run_tvm_ffi")
    def _fake_run_tvm_ffi(plan_id, nonce, ins, outs, f_scalars, i_scalars):
        return None

    _FAKES_REGISTERED = True


def _env_mode() -> str:
    return os.environ.get("QUACK_TORCH_FFI", "auto").strip().lower()


def is_enabled() -> bool:
    return _env_mode() not in ("0", "false", "no", "off")


def _cleanup_bridge() -> None:
    if _EXT is not None:
        try:
            _EXT._shutdown_plans_at_exit()
        except Exception:
            pass
    _PLAN_CACHE.clear()
    _KEEPALIVE.clear()


def load_bridge() -> Any:
    """Lazily compile/load the C++ TVM-FFI bridge extension."""
    global _EXT, _LOAD_ATTEMPTED, _LOAD_ERROR
    if not is_enabled():
        return None
    if _EXT is not None:
        return _EXT
    strict = _env_mode() in ("1", "true", "yes", "on")
    with _LOCK:
        if _EXT is not None:
            return _EXT
        if _LOAD_ATTEMPTED:
            if strict and _LOAD_ERROR is not None:
                raise RuntimeError(
                    f"QUACK_TORCH_FFI=1 failed to build/load C++ bridge: {_LOAD_ERROR}"
                ) from _LOAD_ERROR
            return None
        _LOAD_ATTEMPTED = True
        try:
            from torch.utils.cpp_extension import load

            src_path = Path(__file__).with_name("_torch_ffi.cpp")
            src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:12]
            inc_dir = tvm_ffi.libinfo.find_include_path()
            lib_dir = os.path.dirname(tvm_ffi.libinfo.find_libtvm_ffi())
            mod = load(
                name=f"quack_torch_ffi_{src_hash}",
                sources=[str(src_path)],
                extra_include_paths=[inc_dir],
                extra_cflags=["-O3"],
                extra_ldflags=[f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-ltvm_ffi"],
                with_cuda=True,
                verbose=False,
            )
            _register_fakes()
            atexit.register(_cleanup_bridge)
            _EXT = mod
            return _EXT
        except Exception as exc:
            _LOAD_ERROR = exc
            if strict:
                raise RuntimeError(
                    f"QUACK_TORCH_FFI=1 failed to build/load C++ bridge: {exc}"
                ) from exc
            warnings.warn(
                f"quack: C++ TVM-FFI bridge unavailable ({exc}); falling back to Python custom_op",
                RuntimeWarning,
                stacklevel=2,
            )
            return None


@torch._dynamo.assume_constant_result
def is_available() -> bool:
    # Opt out while pytest --async-compile pool is active (avoids CompilePending in Dynamo).
    from quack.cache.async_compile import get_active_pool

    if get_active_pool() is not None:
        return False
    return load_bridge() is not None


def get_process_nonce() -> int:
    ext = load_bridge()
    if ext is None:
        raise RuntimeError("quack C++ bridge is not available")
    return int(ext.get_process_nonce())


def register_plan(
    compiled_fn: Any,
    recipe: Sequence[ArgSpec],
    *,
    cache_key: Optional[Any] = None,
) -> tuple[int, int]:
    """Register a compiled TVM-FFI kernel with ``quack_c`` -> ``(plan_id, nonce)``."""
    ext = load_bridge()
    if ext is None:
        raise RuntimeError("quack C++ bridge is not available")

    with _LOCK:
        if cache_key is not None and cache_key in _PLAN_CACHE:
            return _PLAN_CACHE[cache_key]

        raw_fn = getattr(compiled_fn, "_tvm_ffi_function", compiled_fn)
        if not isinstance(raw_fn, tvm_ffi.Function):
            raise TypeError(
                f"Expected a TVM-FFI compiled function (got {type(compiled_fn).__name__}, "
                f"raw={type(raw_fn).__name__})"
            )

        kinds: list[int] = []
        idxs: list[int] = []
        auxs: list[int] = []
        const_bits: list[int] = []
        tuple_elem_kinds: list[list[int]] = []
        tuple_elem_bits: list[list[int]] = []

        for spec in recipe:
            if spec.kind == ARG_STATIC_TUPLE:
                assert spec.static_tuple is not None
                t_idx = len(tuple_elem_kinds)
                tuple_elem_kinds.append([k for k, _ in spec.static_tuple])
                tuple_elem_bits.append([b for _, b in spec.static_tuple])
                kinds.append(ARG_STATIC_TUPLE)
                idxs.append(t_idx)
                auxs.append(0)
                const_bits.append(0)
            else:
                kinds.append(spec.kind)
                idxs.append(spec.idx)
                auxs.append(spec.aux)
                const_bits.append(spec.const_bits)

        global _TMP_COUNTER
        _TMP_COUNTER += 1
        tmp_name = f"quack._torch_ffi_tmp_{os.getpid()}_{_TMP_COUNTER}"
        tvm_ffi.register_global_func(tmp_name, raw_fn, override=True)
        try:
            plan_id = int(
                ext.register_plan_from_global(
                    tmp_name,
                    kinds,
                    idxs,
                    auxs,
                    const_bits,
                    tuple_elem_kinds,
                    tuple_elem_bits,
                )
            )
        finally:
            tvm_ffi.remove_global_func(tmp_name)

        _KEEPALIVE.append(compiled_fn)
        res = (plan_id, int(ext.get_process_nonce()))
        if cache_key is not None:
            _PLAN_CACHE[cache_key] = res
        return res


def _tensor_div_ok(t: torch.Tensor, div: int) -> bool:
    """Enforce the ``make_fake_tensor(dtype, shape, div)`` layout contract:
    CUDA device, concrete last stride == 1, and every outer stride positive
    (declines stride-0 broadcast views cleanly) and divisible by ``div``."""
    if t.device.type != "cuda":
        return False
    if t.ndim >= 1:
        s_last = t.stride(-1)
        if not is_static(s_last) or s_last != 1:
            return False
    for dim in range(t.ndim - 1):
        s = t.stride(dim)
        if not is_static(s) or s <= 0 or (div > 1 and s % div != 0):
            return False
    return True


@torch._dynamo.assume_constant_result
def _resolve_generic_plan(
    compile_fn: Callable[..., Any],
    key: tuple[Any, ...],
    dev_idx: int,
    recipe: tuple[ArgSpec, ...],
) -> tuple[int, int]:
    global _FIRST_DEVICE_CAP
    from quack.cute_dsl_utils import get_device_capacity

    dev = torch.device("cuda", int(dev_idx))
    cap = get_device_capacity(dev)
    if _FIRST_DEVICE_CAP is None:
        _FIRST_DEVICE_CAP = cap
    elif _FIRST_DEVICE_CAP != cap:
        return (-1, 0)
    cache_key = (compile_fn, _typed_cache_key(key), int(dev_idx), cap, recipe)
    if cache_key in _PLAN_CACHE:
        return _PLAN_CACHE[cache_key]
    with _disable_current_modes(), torch.cuda.device(dev):
        compiled = compile_fn(*key)
    return register_plan(compiled, recipe, cache_key=cache_key)


def try_launch(
    compile_fn: Callable[..., Any],
    key: tuple[Any, ...],
    args: tuple[Any, ...],
    *,
    outs: Sequence[Optional[torch.Tensor]],
    div: int = 1,
) -> bool:
    """Compile & emit a C++ ``quack_c`` TVM-FFI op if all contracts are satisfied.

    Returns ``False`` (with nothing emitted) if not under ``torch.compile``, under
    ``torch.export``, bridge unavailable / async-compile active, any ``key`` entry
    is symbolic, or any tensor violates its ``div`` layout contract.

    ``outs`` lists the mutated tensor objects (matched by ``is`` against ``args``).
    Exact input/output aliases are deduplicated into one mutable slot. Raises
    ``ValueError`` if a declared non-None output is missing from ``args``.
    """
    if not torch.compiler.is_compiling() or torch.compiler.is_exporting() or not is_available():
        return False
    if not is_static(*key) or not is_static(div) or div < 1:
        return False

    # Collect unique non-None declared mutated outputs by object identity (`is` is Dynamo-safe)
    raw_outs: list[torch.Tensor] = []
    out_tensors: list[torch.Tensor] = []
    out_dt_ov: list[int] = []
    for o in outs:
        if o is None:
            continue
        if any(o is existing for existing in raw_outs):
            continue
        dt_ov = DTYPE_OVERRIDE_NONE
        t_pass = o
        if o.dtype == torch.float8_e8m0fnu:
            t_pass = o.view(torch.uint8)
            dt_ov = DTYPE_OVERRIDE_E8M0
        raw_outs.append(o)
        out_tensors.append(t_pass)
        out_dt_ov.append(dt_ov)

    seen_out = [False] * len(raw_outs)
    ins: list[torch.Tensor] = []
    f_scalars: list[float] = []
    i_scalars: list[int] = []
    recipe: list[ArgSpec] = []
    dev_idx: Optional[int] = None

    for item in args:
        if item is None:
            recipe.append(ArgSpec.none())
            continue
        t_div = div
        val = item
        if isinstance(item, _ArgOverride):
            val, t_div = item.tensor, item.div
            if not is_static(t_div) or t_div < 1:
                return False

        if isinstance(val, torch.Tensor):
            if not _tensor_div_ok(val, t_div):
                return False
            align_bytes = t_div * val.element_size() if t_div > 1 else 0
            if align_bytes not in _VALID_ALIGNMENTS:
                return False
            cur_dev = val.device.index or 0
            if dev_idx is None:
                dev_idx = cur_dev
            elif dev_idx != cur_dev:
                return False

            out_idx = None
            for j, ro in enumerate(raw_outs):
                if val is ro:
                    out_idx = j
                    break

            if out_idx is not None:
                seen_out[out_idx] = True
                recipe.append(
                    ArgSpec.tensor_out(
                        out_idx, dtype_override=out_dt_ov[out_idx], req_align=align_bytes
                    )
                )
            else:
                dt_ov = DTYPE_OVERRIDE_NONE
                t_pass = val
                if val.dtype == torch.float8_e8m0fnu:
                    t_pass = val.view(torch.uint8)
                    dt_ov = DTYPE_OVERRIDE_E8M0
                recipe.append(
                    ArgSpec.tensor_in(len(ins), dtype_override=dt_ov, req_align=align_bytes)
                )
                ins.append(t_pass)
        elif isinstance(val, bool):
            if not is_static(val):
                return False
            recipe.append(ArgSpec.const_int(1 if val else 0))
        elif isinstance(val, int):
            recipe.append(ArgSpec.int_scalar(len(i_scalars)))
            i_scalars.append(val)
        elif isinstance(val, float):
            recipe.append(ArgSpec.float_scalar(len(f_scalars)))
            f_scalars.append(val)
        elif isinstance(val, tuple):
            if not is_static(*val):
                return False
            recipe.append(ArgSpec.tuple_const(val))
        else:
            raise TypeError(f"Unsupported argument type for try_launch: {type(val).__name__}")

    if not all(seen_out):
        raise ValueError("try_launch: declared mutated output tensor missing from Kernel.args")
    if dev_idx is None:
        return False

    plan_id, nonce = _resolve_generic_plan(compile_fn, key, dev_idx, tuple(recipe))
    if plan_id < 0:
        return False

    if len(ins) <= 4 and len(out_tensors) <= 4 and len(f_scalars) <= 2 and len(i_scalars) <= 2:
        ins_pad = (*ins, *(None,) * (4 - len(ins)))
        outs_pad = (*out_tensors, *(None,) * (4 - len(out_tensors)))
        f_pad = (*f_scalars, *(0.0,) * (2 - len(f_scalars)))
        i_pad = (*i_scalars, *(0,) * (2 - len(i_scalars)))
        torch.ops.quack_c.run_tvm_ffi_flat(plan_id, nonce, *ins_pad, *outs_pad, *f_pad, *i_pad)
    else:
        torch.ops.quack_c.run_tvm_ffi(plan_id, nonce, ins, out_tensors, f_scalars, i_scalars)
    return True


__all__ = [
    "Kernel",
    "arg",
    "is_static",
    "try_launch",
    # Low-level primitives for custom integrations / tests
    "ArgSpec",
    "DTYPE_OVERRIDE_NONE",
    "DTYPE_OVERRIDE_E8M0",
    "DTYPE_OVERRIDE_FP4X2",
    "get_process_nonce",
    "is_available",
    "is_enabled",
    "load_bridge",
    "register_plan",
]
