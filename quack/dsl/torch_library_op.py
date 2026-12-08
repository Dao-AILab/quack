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
        kwargs: dict[str, Any] = {"mutates_args": mutates_args}
        if schema is not None:
            kwargs["schema"] = schema
        if device_types is not None:
            kwargs["device_types"] = device_types
        op = torch.library.custom_op(name, fn, **kwargs)

        @op.register_fake
        def _fake(*args, **kw):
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

    Eager fast path skips ``torch.library`` boxing overhead (~60 us/call).
    Under ``torch.compile`` (non-export), if ``cpp`` is provided and returns a
    :class:`~quack.torch_ffi.Kernel`, routes through ``quack_c`` (zero Python /
    zero GIL); otherwise emits ``self._custom_op``.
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
        if self._cpp is not None and not torch.compiler.is_exporting():
            from quack.torch_ffi import is_available, try_launch

            if is_available():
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
                    if try_launch(plan.compile_fn, plan.key, plan.args, outs=outs, div=plan.div):
                        return None
        return self._custom_op(*args, **kwargs)

    def __getattr__(self, name):
        # Only reached for attrs not set on the instance -> forward to the op.
        return getattr(self.__dict__["_custom_op"], name)
