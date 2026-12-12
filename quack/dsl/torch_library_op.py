# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.
"""``cute_op``: ``torch.library.custom_op`` for CuTe DSL kernels.

Same trick as ``torch.library.triton_op`` (register the impl as the fake/meta
kernel too), specialized for our setup: the fake is a pure no-op. Our ops
only mutate their inputs, so Dynamo / AOT autograd need no shape effect from
the fake, and kernel compilation is owned entirely by ``jit_cache`` (plus
the async compile pool) at real execution time.

Pass ``dispatch=Dispatch(...)`` (see :mod:`quack.dispatch` and
``docs/dispatch_design.md``) and the op is served, in eager and under
``torch.compile`` alike, by the dispatch runtime: the kernel is chosen from the
call's key and launched natively, and the decorated function is the body that
runs for the keys that need more than a launch. Without it the op is a plain
Python custom op.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Iterable, Optional, Union

import torch

__all__ = ["cute_op", "functional_op"]


def _wait_for_compiles(fn):
    # CompilePending cannot cross a C++ dispatcher shim (e.g. cpp_wrapper).
    # Eager calls through _EagerBypassOp still use the original function.
    @functools.wraps(fn)
    def _op_fn(*args, **kw):
        from quack.cache.async_compile import wait_pool

        with wait_pool():
            return fn(*args, **kw)

    return _op_fn


def cute_op(
    name: str,
    *,
    mutates_args: Union[str, Iterable[str]],
    schema: Optional[str] = None,
    device_types: Optional[Union[str, Iterable[str]]] = None,
    dispatch: Optional[Any] = None,
) -> Callable:
    """Like ``torch.library.triton_op``, but for CuTe DSL kernels.

    Args:
        name: ``"namespace::op_name"``.
        mutates_args: Names of mutated tensor args.
        schema: Optional explicit schema. Required when mutating an
            ``Optional[Tensor]`` arg (PyTorch can't infer those).
        device_types: Optional device-type restriction.
        dispatch: Optional :class:`quack.dispatch.Dispatch` (key + ``resolve``): the op
            is served by the dispatch runtime.
    """
    mut_names = (mutates_args,) if isinstance(mutates_args, str) else tuple(mutates_args)

    def dec(fn: Callable) -> Any:
        # Infer schema against fn (not _op_fn) so postponed annotations under
        # `from __future__ import annotations` resolve in fn.__globals__.
        eff_schema = (
            schema if schema is not None else torch.library.infer_schema(fn, mutates_args=mut_names)
        )
        if dispatch is not None:
            from quack.dispatch.runtime import DispatchOp

            if schema is not None:
                # Like custom_op, reject inconsistent mutation metadata before registration.
                args = torch._C.parse_schema(name + schema).arguments
                writes = {a.name for a in args if a.alias_info and a.alias_info.is_write}
                if writes != set(mut_names):
                    raise ValueError(
                        f"{name}: schema writes {writes}, but mutates_args={mut_names}"
                    )
            return functools.update_wrapper(DispatchOp(name, eff_schema, dispatch, fn), fn)
        kwargs: dict[str, Any] = {"mutates_args": mutates_args, "schema": eff_schema}
        if device_types is not None:
            kwargs["device_types"] = device_types

        op = torch.library.custom_op(name, _wait_for_compiles(fn), **kwargs)

        @op.register_fake
        def _fake(*args, **kw):
            # Pure no-op: our ops only mutate their input tensors, so under
            # torch.compile / AOT autograd tracing there is no fake output to
            # produce, and running the body would pay compile latency at
            # dynamo trace time (or crash for shape/dtype combos the kernel
            # intentionally rejects). Kernel compilation is handled by
            # jit_cache + the async compile pool at real execution time.
            return

        return _EagerBypassOp(op, fn)

    return dec


def functional_op(
    name: str,
    *,
    fake: Callable,
    device_types: Optional[Union[str, Iterable[str]]] = "cuda",
    dispatch: Optional[Any] = None,
) -> Callable:
    """A functional (graph-insertable) op: allocates and returns its outputs.

    With ``dispatch=Dispatch(...)`` it is served by the dispatch runtime: the recipe from
    ``resolve`` declares the outputs (:class:`quack.dispatch.Out`) and the decorated
    function is the body, for the keys it resolves to ``BODY``. Without it, it is a
    ``torch.library.custom_op`` whose body is the decorated function and whose fake is
    ``fake``.
    """

    def dec(fn: Callable) -> Any:
        schema = torch.library.infer_schema(fn, mutates_args=())
        if dispatch is not None:
            from quack.dispatch.runtime import DispatchOp

            return functools.update_wrapper(DispatchOp(name, schema, dispatch, fn, fake=fake), fn)
        op = torch.library.custom_op(
            name, _wait_for_compiles(fn), mutates_args=(), device_types=device_types, schema=schema
        )
        op.register_fake(fake)
        return op

    return dec


class _EagerBypassOp:
    """Callable returned by :func:`cute_op` for an op the dispatch runtime does not serve.

    Eager fast path: the torch.library dispatch + functionalization boundary
    costs ~60us/call (measured on rmsnorm_fwd, H100) — for these small
    memory-bound kernels that is often larger than the kernel itself (e.g.
    rmsnorm 1024x4096: ~10us kernel vs ~125us through the boundary). In eager we
    call the raw body directly to skip it; under ``torch.compile`` we emit
    ``self._custom_op`` (with the no-op fake).
    ``torch.compiler.is_compiling()`` is constant-folded to True by Dynamo at
    trace time (torch/_dynamo/variables/torch.py), so the gate is correct under
    both compile and export. Same trick as ``_launch()`` in gemm_interface.py.

    Attribute access falls through to the underlying ``CustomOpDef`` so
    post-registration hooks keep working (e.g. ``register_effect``,
    ``register_autograd``, ``_opoverload``).
    """

    def __init__(self, op, fn):
        self._custom_op = op
        self._init_fn = fn
        functools.update_wrapper(self, fn)

    def __call__(self, *args, **kwargs):
        if not torch.compiler.is_compiling():
            return self._init_fn(*args, **kwargs)
        return self._custom_op(*args, **kwargs)

    def __getattr__(self, name):
        # Only reached for attrs not set on the instance -> forward to the op.
        return getattr(self.__dict__["_custom_op"], name)
