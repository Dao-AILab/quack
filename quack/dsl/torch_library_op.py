# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.
"""``cute_op``: ``torch.library.custom_op`` for CuTe DSL kernels.

Same trick as ``torch.library.triton_op`` (register the impl as the fake/meta
kernel too), specialized for our setup: the fake is a pure no-op. Our ops
only mutate their inputs, so Dynamo / AOT autograd need no shape effect from
the fake, and kernel compilation is owned entirely by ``jit_cache`` (plus
the async compile pool) at real execution time.

Optionally pass ``cpp=plan_fn`` (same parameter signature as the wrapped op,
returning :class:`quack.torch_ffi.Kernel` or ``None``) to lower warm
``torch.compile`` calls directly through the zero-Python C++ TVM-FFI bridge
while keeping eager execution and ``torch.export`` / fallback paths untouched.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Iterable, Optional, Union

import torch

__all__ = ["cute_op"]


def cute_op(
    name: str,
    *,
    mutates_args: Union[str, Iterable[str]],
    schema: Optional[str] = None,
    device_types: Optional[Union[str, Iterable[str]]] = None,
    cpp: Optional[Callable[..., Any]] = None,
) -> Callable:
    """Like ``torch.library.triton_op``, but for CuTe DSL kernels.

    Args:
        name: ``"namespace::op_name"``.
        mutates_args: Names of mutated tensor args.
        schema: Optional explicit schema. Required when mutating an
            ``Optional[Tensor]`` arg (PyTorch can't infer those).
        device_types: Optional device-type restriction.
        cpp: Optional metadata-only plan callback matching the op's signature,
            returning :class:`quack.torch_ffi.Kernel` or ``None`` to fall back
            to the Python custom op. Never called in eager mode.
    """
    mut_names = (mutates_args,) if isinstance(mutates_args, str) else tuple(mutates_args)

    def dec(fn: Callable) -> Any:
        # Infer schema against fn (not _op_fn) so postponed annotations under
        # `from __future__ import annotations` resolve in fn.__globals__.
        eff_schema = (
            schema if schema is not None else torch.library.infer_schema(fn, mutates_args=mut_names)
        )
        kwargs: dict[str, Any] = {"mutates_args": mutates_args, "schema": eff_schema}
        if device_types is not None:
            kwargs["device_types"] = device_types

        @functools.wraps(fn)
        def _op_fn(*args, **kw):
            # Submit-and-wait inside opaque custom_op bodies so C++ dispatch shims
            # (e.g. cpp_wrapper's aoti_torch_call_dispatcher) never turn
            # CompilePending(BaseException) into RuntimeError. Eager calls bypass
            # _op_fn via _EagerBypassOp and keep normal CompilePending deferrals.
            from quack.cache.async_compile import wait_pool

            with wait_pool():
                return fn(*args, **kw)

        op = torch.library.custom_op(name, _op_fn, **kwargs)

        @op.register_fake
        def _fake(*args, **kw):
            # Pure no-op: our ops only mutate their input tensors, so under
            # torch.compile / AOT autograd tracing there is no fake output to
            # produce, and running the body would pay compile latency at
            # dynamo trace time (or crash for shape/dtype combos the kernel
            # intentionally rejects). Kernel compilation is handled by
            # jit_cache + the async compile pool at real execution time.
            return

        mut_specs: tuple[tuple[int, str, Any], ...] = ()
        if cpp is not None:
            fn_params = list(inspect.signature(fn).parameters.values())
            cpp_params = list(inspect.signature(cpp).parameters.values())
            fn_sig = [(p.name, p.kind, p.default) for p in fn_params]
            cpp_sig = [(p.name, p.kind, p.default) for p in cpp_params]
            if fn_sig != cpp_sig:
                raise ValueError(
                    f"cute_op({name!r}): cpp plan signature {cpp_sig} "
                    f"must match op signature {fn_sig}"
                )
            by_name = {
                p.name: (idx, p.name, None if p.default is inspect.Parameter.empty else p.default)
                for idx, p in enumerate(fn_params)
            }
            missing = [m for m in mut_names if m not in by_name]
            if missing:
                raise ValueError(f"cute_op({name!r}): mutates_args {missing} not in signature")
            mut_specs = tuple(by_name[m] for m in mut_names)

        return _EagerBypassOp(op, fn, cpp=cpp, mut_specs=mut_specs)

    return dec


class _EagerBypassOp:
    """Callable returned by :func:`cute_op`.

    Eager fast path: the torch.library dispatch + functionalization boundary
    costs ~60us/call (measured on rmsnorm_fwd, H100) — for these small
    memory-bound kernels that is often larger than the kernel itself (e.g.
    rmsnorm 1024x4096: ~10us kernel vs ~125us through the boundary). In eager we
    call the raw body directly to skip it; under ``torch.compile`` we route to
    ``quack_c`` (zero Python / zero GIL) when ``cpp`` returns a :class:`Kernel`,
    or otherwise emit ``self._custom_op`` (with the no-op fake).
    ``torch.compiler.is_compiling()`` is constant-folded to True by Dynamo at
    trace time (torch/_dynamo/variables/torch.py), so the gate is correct under
    both compile and export. Same trick as ``_launch()`` in gemm_interface.py.

    Attribute access falls through to the underlying ``CustomOpDef`` so
    post-registration hooks keep working (e.g. ``register_effect``,
    ``register_autograd``, ``_opoverload``).
    """

    def __init__(
        self,
        op,
        fn,
        *,
        cpp: Optional[Callable[..., Any]] = None,
        mut_specs: tuple[tuple[int, str, Any], ...] = (),
    ):
        self._custom_op = op
        self._init_fn = fn
        self._cpp = cpp
        self._mut_specs = mut_specs
        functools.update_wrapper(self, fn)

    def __call__(self, *args, **kwargs):
        if not torch.compiler.is_compiling():
            return self._init_fn(*args, **kwargs)
        if self._cpp is not None:
            from quack.torch_ffi import can_launch, try_launch

            if can_launch():
                plan = self._cpp(*args, **kwargs)
                if plan is not None:
                    outs = []
                    for pos, name, default in self._mut_specs:
                        if pos < len(args):
                            val = args[pos]
                        elif name in kwargs:
                            val = kwargs[name]
                        else:
                            val = default
                        if val is not None:
                            outs.append(val)
                    if try_launch(plan, outs=outs):
                        return None
        return self._custom_op(*args, **kwargs)

    def __getattr__(self, name):
        # Only reached for attrs not set on the instance -> forward to the op.
        return getattr(self.__dict__["_custom_op"], name)
