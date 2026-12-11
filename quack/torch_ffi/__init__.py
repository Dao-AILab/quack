# Copyright (c) 2026, QuACK team.
"""Generic C++ TORCH_LIBRARY -> Apache TVM-FFI dispatch bridge.

Framework-agnostic: contains zero kernel-specific code. Ops opt in by attaching
a lightweight metadata-only ``cpp=plan_fn`` returning :class:`Kernel` to
``@cute_op(...)``, or calling :func:`try_launch` directly.

Controlled via ``QUACK_TORCH_FFI``:
  * ``"auto"`` (default): lazily compile/load once; warn & fall back cleanly on error.
  * ``"1"``: require the C++ bridge (raise on load or plan-resolution errors).
  * ``"0"``: disable and stay on the Python ``@cute_op`` / ``quack::gemm_epi`` path.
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
from torch.utils._python_dispatch import _disable_current_modes

from quack.dsl.cpp_spec import Kernel, _ArgOverride, arg, is_static, to_static

# ArgKind constants mirroring _torch_ffi.cpp
ARG_NONE = 0
ARG_TENSOR_IN = 1
ARG_TENSOR_OUT = 2
ARG_FLOAT_SCALAR = 3
ARG_INT_SCALAR = 4
ARG_CONST_FLOAT = 5
ARG_CONST_INT = 6
ARG_CONST_BOOL = 7
ARG_TUPLE = 8

_LOCK = threading.Lock()
_EXT: Any = None
_LOAD_ATTEMPTED: bool = False
_LOAD_ERROR: Optional[Exception] = None
_PLAN_CACHE: dict[Any, tuple[int, int]] = {}
# Guard against mixed-architecture GPUs in one process (quack.cache.jit keys by fn args).
_FIRST_DEVICE_CAP: Optional[tuple[int, int]] = None
# Keep Python refs to CuTe-DSL compiled functions alive while C++ holds a Function ref.
_KEEPALIVE: list[Any] = []
_WARNED_PLAN_ERRORS: set[str] = set()

_VALID_ALIGNMENTS = (0, 1, 2, 4, 8, 16, 32, 64, 128)


def _float_to_i64_bits(val: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(val)))[0]


def _const_elem_to_spec(val: Any) -> "ArgSpec":
    if val is None:
        return ArgSpec.none()
    if isinstance(val, bool):
        return ArgSpec.const_bool(val)
    if isinstance(val, int):
        return ArgSpec.const_int(val)
    if isinstance(val, float):
        return ArgSpec.const_float(val)
    inner = getattr(val, "value", None)
    if inner is not None and inner is not val:
        return _const_elem_to_spec(inner)
    raise TypeError(f"Unsupported constant tuple element for quack C++ bridge: {val!r}")


class ArgSpec(NamedTuple):
    kind: int
    idx: int = 0
    aux: int = 0
    const_bits: int = 0
    children: Optional[tuple["ArgSpec", ...]] = None

    @staticmethod
    def none() -> "ArgSpec":
        return ArgSpec(ARG_NONE)

    @staticmethod
    def tensor_in(idx: int, req_align: int = 0) -> "ArgSpec":
        if req_align not in _VALID_ALIGNMENTS:
            raise ValueError(f"Unsupported req_align={req_align}; expected {_VALID_ALIGNMENTS}")
        return ArgSpec(ARG_TENSOR_IN, idx=idx, aux=req_align)

    @staticmethod
    def tensor_out(idx: int, req_align: int = 0) -> "ArgSpec":
        if req_align not in _VALID_ALIGNMENTS:
            raise ValueError(f"Unsupported req_align={req_align}; expected {_VALID_ALIGNMENTS}")
        return ArgSpec(ARG_TENSOR_OUT, idx=idx, aux=req_align)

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
    def const_bool(val: bool) -> "ArgSpec":
        return ArgSpec(ARG_CONST_BOOL, const_bits=1 if val else 0)

    @staticmethod
    def tuple(children: Sequence["ArgSpec"]) -> "ArgSpec":
        return ArgSpec(ARG_TUPLE, children=tuple(children))

    @staticmethod
    def tuple_const(elems: Sequence[Any]) -> "ArgSpec":
        return ArgSpec.tuple(tuple(_const_elem_to_spec(e) for e in elems))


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


def _env_mode() -> str:
    return os.environ.get("QUACK_TORCH_FFI", "auto").strip().lower()


def is_strict() -> bool:
    return _env_mode() in ("1", "true", "yes", "on")


def is_enabled() -> bool:
    return _env_mode() not in ("0", "false", "no", "off")


def warn_plan_fallback(tag: str, exc: Exception) -> None:
    """Consistent error policy: raise in strict mode (QUACK_TORCH_FFI=1), warn once in auto."""
    if is_strict():
        raise exc
    key = f"{tag}:{type(exc).__name__}:{exc}"
    if key not in _WARNED_PLAN_ERRORS:
        _WARNED_PLAN_ERRORS.add(key)
        warnings.warn(
            f"quack: C++ bridge plan resolution declined ({tag}: {exc}); falling back to Python op",
            RuntimeWarning,
            stacklevel=3,
        )


def _cleanup_bridge() -> None:
    if _EXT is not None:
        try:
            _EXT._shutdown_plans_at_exit()
        except Exception:
            pass
    _PLAN_CACHE.clear()
    _KEEPALIVE.clear()


def _register_fakes() -> None:
    @torch.library.register_fake("quack_c::run_tvm_ffi_flat")
    def _fake_run_tvm_ffi_flat(plan_id, nonce, i0, i1, i2, i3, o0, o1, o2, o3, f0, f1, s0, s1):
        return None

    @torch.library.register_fake("quack_c::run_tvm_ffi")
    def _fake_run_tvm_ffi(plan_id, nonce, ins, outs, f_scalars, i_scalars):
        return None


def load_bridge() -> Any:
    """Lazily compile/load the C++ TVM-FFI bridge extension."""
    global _EXT, _LOAD_ATTEMPTED, _LOAD_ERROR
    if not is_enabled():
        return None
    if _EXT is not None:
        return _EXT
    strict = is_strict()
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
    return load_bridge() is not None


@torch._dynamo.assume_constant_result
def _in_strict_bwd_ctx() -> bool:
    """Detect upstream PyTorch Dynamo bug in ``AutogradFunctionApplyVariable.trace_backward_graph``.

    During the first speculative backward trace, Dynamo enables ``strict_translation_mode``
    where inspecting ``.stride()`` on a backward tensor raises
    ``UnknownPropertiesDuringBackwardTrace``. Catching that exception retries backward
    with ``autograd_function_backward_rewritten`` WITHOUT unwinding still-armed
    ``ContextWrappingVariable`` cleanup hooks (e.g. ``torch.amp.autocast``) registered on
    ``tx.output.cleanup_hooks`` during the aborted attempt, flipping global autocast state
    at graph-compile time and tripping ``GlobalStateGuard``. Declining the C++ bridge only
    during the restricted first backward attempt when a context cleanup hook is still armed
    avoids triggering the retry while keeping full C++ dispatch after exited contexts and
    on context-free backwards.
    """
    try:
        from torch._dynamo import config as dynamo_config
        from torch._dynamo.symbolic_convert import InstructionTranslator

        if "stride" not in dynamo_config._autograd_backward_strict_mode_conditional_banned_ops:
            return False
        root_tx = InstructionTranslator.current_tx()
        if root_tx is None:
            return False
        output = getattr(root_tx, "output", None)
        tx = getattr(output, "current_tx", root_tx)
        if getattr(tx, "strict_checks_fn", None) is None:
            return False
        hooks = getattr(output, "cleanup_hooks", None) or ()
        return any(
            getattr(getattr(h, "__self__", None), "cleanup_fn", None) is not None for h in hooks
        )
    except Exception:
        return False


def can_launch() -> bool:
    """Single trace-time gate for C++ bridge dispatch."""
    return (
        torch.compiler.is_compiling()
        and not torch.compiler.is_exporting()
        and is_available()
        and not _in_strict_bwd_ctx()
    )


@torch._dynamo.assume_constant_result
def get_target_smem_info(dev_idx: int) -> tuple[int, int, int]:
    """Return ``(arch_major, arch_minor, usable_smem_bytes)`` for the active compile target.

    Reads the actual CuTe-DSL target from ``BaseDSL._get_dsl().get_arch_enum()`` (matching
    what kernels inspect and ptxas compiles for, even when ``CUTE_DSL_ARCH`` or
    ``envar.arch`` differs from the live env), and bounds usable SMEM by
    ``min(target_cap, physical_optin)`` on ``dev_idx`` so compatible cross-targets (e.g.
    ``sm_80`` cubins launched on SM86) cannot exceed the runtime device's opt-in SMEM.
    Returns ``usable_smem_bytes == 0`` when a non-native target's SMEM capacity is unknown
    so callers can fail closed. Compile targets are assumed immutable per process
    (matching ``_PLAN_CACHE`` and ``jit_cache``).
    """
    from cutlass.base_dsl import BaseDSL
    from cutlass.memory import SmemAllocator

    props = torch.cuda.get_device_properties(int(dev_idx))
    phys_cap = int(props.shared_memory_per_block_optin)
    arch = BaseDSL._get_dsl().get_arch_enum()
    major, minor = int(arch.major), int(arch.minor)
    try:
        target_cap = int(SmemAllocator.capacity_in_bytes(f"sm_{major}{minor}"))
    except ValueError:
        target_cap = phys_cap if (major, minor) == (int(props.major), int(props.minor)) else 0
    cap = min(target_cap, phys_cap) if target_cap > 0 else 0
    return (major, minor, cap)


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

        nodes: list[tuple[int, int, int, int]] = []
        children: list[tuple[int, int, int, int]] = []
        for spec in recipe:
            if spec.kind == ARG_TUPLE:
                assert spec.children is not None
                c_start = len(children)
                for cs in spec.children:
                    if cs.kind == ARG_TUPLE:
                        raise ValueError("Nested tuples are not supported in C++ bridge recipes")
                    children.append((cs.kind, cs.idx, cs.aux, cs.const_bits))
                nodes.append((ARG_TUPLE, c_start, len(spec.children), 0))
            else:
                nodes.append((spec.kind, spec.idx, spec.aux, spec.const_bits))

        plan_id = int(ext.register_plan_from_handle(int(raw_fn.__chandle__()), nodes, children))
        _KEEPALIVE.append(compiled_fn)
        res = (plan_id, int(ext.get_process_nonce()))
        if cache_key is not None:
            _PLAN_CACHE[cache_key] = res
        return res


def _tensor_div_ok(t: torch.Tensor, div: int, leading_dim: Optional[int] = -1) -> bool:
    """Enforce the ``make_fake_tensor(dtype, shape, div, leading_dim)`` layout contract:
    CUDA device, concrete stride == 1 on ``leading_dim``, and every non-leading
    non-singleton stride positive (declines stride-0 broadcast views) and divisible
    by ``div``. Pass ``leading_dim=None`` for custom packed layouts."""
    if t.device.type != "cuda":
        return False
    if leading_dim is None or t.ndim == 0:
        return True
    ld = leading_dim + t.ndim if leading_dim < 0 else leading_dim
    if ld < 0 or ld >= t.ndim:
        return False
    # For contiguous tensors with leading_dim == -1, every outer stride is a positive
    # multiple of t.size(-1). Checking t.size(-1) avoids calling t.stride(dim), which hits
    # an upstream PyTorch Dynamo bug (TensorVariable.extract_props omits the int() cast on
    # props["stride"] for singleton-refined SymInts, crashing ConstantVariable.create).
    if ld == t.ndim - 1 and t.is_contiguous():
        if t.ndim == 1 or div == 1:
            return True
        last = t.size(-1)
        if is_static(last) and to_static(last) > 0 and to_static(last) % div == 0:
            return True
    s_ld = t.stride(ld)
    if not is_static(s_ld) or to_static(s_ld) != 1:
        return False
    for dim in range(t.ndim):
        if dim == ld:
            continue
        sz = t.size(dim)
        if is_static(sz) and to_static(sz) <= 1:
            continue
        s = t.stride(dim)
        if not is_static(s):
            return False
        s_i = to_static(s)
        if s_i <= 0 or (div > 1 and s_i % div != 0):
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
    cache_key = (compile_fn, _typed_cache_key(key), int(dev_idx), recipe)
    if cache_key in _PLAN_CACHE:
        return _PLAN_CACHE[cache_key]
    try:
        with _disable_current_modes(), torch.cuda.device(dev):
            compiled = compile_fn(*key)
        return register_plan(compiled, recipe, cache_key=cache_key)
    except Exception as exc:
        warn_plan_fallback(getattr(compile_fn, "__qualname__", str(compile_fn)), exc)
        return (-1, 0)


def try_launch(
    compile_fn: Callable[..., Any] | Kernel,
    key: Optional[tuple[Any, ...]] = None,
    args: Optional[tuple[Any, ...]] = None,
    *,
    outs: Sequence[Optional[torch.Tensor]],
    div: int = 1,
) -> bool:
    """Compile & emit a C++ ``quack_c`` TVM-FFI op if all contracts are satisfied.

    Accepts either ``try_launch(kernel, outs=...)`` or
    ``try_launch(compile_fn, key, args, outs=..., div=1)``.
    Returns ``False`` (with nothing emitted) if not under ``torch.compile``, under
    ``torch.export``, bridge unavailable, any ``key`` entry is symbolic, or any
    tensor violates its ``div`` layout contract.
    """
    if isinstance(compile_fn, Kernel):
        compile_fn, key, args, div = (
            compile_fn.compile_fn,
            compile_fn.key,
            compile_fn.args,
            compile_fn.div,
        )
    assert key is not None and args is not None
    if not can_launch():
        return False
    if not is_static(*key) or not is_static(div):
        return False
    key = to_static(key)
    div = to_static(div)
    if div < 1:
        return False

    # Collect unique non-None declared mutated outputs by object identity (`is` is Dynamo-safe)
    raw_outs: list[torch.Tensor] = []
    for o in outs:
        if o is not None and not any(o is existing for existing in raw_outs):
            raw_outs.append(o)

    seen_out = [False] * len(raw_outs)
    ins: list[torch.Tensor] = []
    f_scalars: list[float] = []
    i_scalars: list[int] = []
    recipe: list[ArgSpec] = []
    dev_idx: Optional[int] = None

    def _encode_item(item: Any, allow_tuple: bool) -> Optional[ArgSpec]:
        nonlocal dev_idx
        if item is None:
            return ArgSpec.none()
        t_div = div
        t_ld: Optional[int] = -1
        val = item
        if isinstance(item, _ArgOverride):
            val, t_div, t_ld = item.tensor, item.div, item.leading_dim
            if not is_static(t_div) or (t_ld is not None and not is_static(t_ld)):
                return None
            t_div = to_static(t_div)
            if t_ld is not None:
                t_ld = to_static(t_ld)
            if t_div < 1:
                return None

        if isinstance(val, torch.Tensor):
            if not _tensor_div_ok(val, t_div, t_ld):
                return None
            align_bytes = t_div * val.element_size() if t_div > 1 else 0
            if align_bytes not in _VALID_ALIGNMENTS:
                return None
            cur_dev = val.device.index or 0
            if dev_idx is None:
                dev_idx = cur_dev
            elif dev_idx != cur_dev:
                return None
            for j, ro in enumerate(raw_outs):
                if val is ro:
                    seen_out[j] = True
                    return ArgSpec.tensor_out(j, req_align=align_bytes)
            in_idx = len(ins)
            ins.append(val)
            return ArgSpec.tensor_in(in_idx, req_align=align_bytes)
        if isinstance(val, (bool, torch.SymBool)):
            if not is_static(val):
                return None
            return ArgSpec.const_bool(bool(to_static(val)))
        if isinstance(val, (int, torch.SymInt)):
            if not allow_tuple and is_static(val):
                return ArgSpec.const_int(int(to_static(val)))
            i_idx = len(i_scalars)
            i_scalars.append(val)
            return ArgSpec.int_scalar(i_idx)
        if isinstance(val, (float, torch.SymFloat)):
            if not allow_tuple and is_static(val):
                return ArgSpec.const_float(float(to_static(val)))
            f_idx = len(f_scalars)
            f_scalars.append(val)
            return ArgSpec.float_scalar(f_idx)
        if isinstance(val, tuple):
            if not allow_tuple:
                return None
            children: list[ArgSpec] = []
            for elem in val:
                cs = _encode_item(elem, allow_tuple=False)
                if cs is None:
                    return None
                children.append(cs)
            return ArgSpec.tuple(children)
        raise TypeError(f"Unsupported argument type for try_launch: {type(val).__name__}")

    for item in args:
        spec = _encode_item(item, allow_tuple=True)
        if spec is None:
            return False
        recipe.append(spec)

    if not all(seen_out):
        raise ValueError("try_launch: declared mutated output tensor missing from Kernel.args")
    if dev_idx is None:
        return False

    plan_id, nonce = _resolve_generic_plan(compile_fn, key, dev_idx, tuple(recipe))
    if plan_id < 0:
        return False

    if len(ins) <= 4 and len(raw_outs) <= 4 and len(f_scalars) <= 2 and len(i_scalars) <= 2:
        ins_pad = (*ins, *(None,) * (4 - len(ins)))
        outs_pad = (*raw_outs, *(None,) * (4 - len(raw_outs)))
        f_pad = (*f_scalars, *(0.0,) * (2 - len(f_scalars)))
        i_pad = (*i_scalars, *(0,) * (2 - len(i_scalars)))
        torch.ops.quack_c.run_tvm_ffi_flat(plan_id, nonce, *ins_pad, *outs_pad, *f_pad, *i_pad)
    else:
        torch.ops.quack_c.run_tvm_ffi(plan_id, nonce, ins, raw_outs, f_scalars, i_scalars)
    return True


__all__ = [
    "Kernel",
    "arg",
    "is_static",
    "to_static",
    "try_launch",
    # Low-level primitives for custom integrations / tests
    "ArgSpec",
    "can_launch",
    "get_process_nonce",
    "get_target_smem_info",
    "is_available",
    "is_enabled",
    "is_strict",
    "load_bridge",
    "register_plan",
    "warn_plan_fallback",
]
