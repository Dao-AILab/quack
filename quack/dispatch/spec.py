# Copyright (c) 2026, QuACK team.
"""What an op declares to be served by the dispatch runtime.

An op that opts in declares, once, for eager, ``torch.compile`` and ``cpp_wrapper`` alike:

* its **key**: which call metadata selects the kernel (:class:`Dispatch` ``dims`` /
  ``pass_scalars``). Everything is in the key unless declared otherwise.
* ``resolve(key)``: receives **only** the decoded key (:class:`quack.dispatch.key.KeyView`)
  and returns :class:`Launch`, :data:`NOOP` or :data:`BODY`. It cannot read what the key
  leaves out, so every call with an equal key gets the same decision by construction.
* the **body**: the decorated Python function. It runs, with the real tensors, for the
  keys resolved to :data:`BODY`: whatever takes more than launching one kernel (a copy,
  a zero-fill, an error message).

Kept free of ``tvm_ffi`` / ``torch._dynamo`` imports so kernel modules can import it.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional, Sequence

import torch

from quack.dispatch.key import DynamicDim, KeyView, Sentinel, TensorKey, _Dim, parse_policies

__all__ = [
    "FREE",
    "NOOP",
    "BODY",
    "Dispatch",
    "Launch",
    "Out",
    "arg",
    "bins",
    "functional_launch",
    "out",
    "policy_str",
    "scalar",
]

FREE: tuple = ()  # dim policy: resolve() cannot see this size, only what it equals


def bins(*edges: int) -> tuple:
    """Dim policy: resolve() sees which bucket ``(prev_edge, edge]`` the size falls in."""
    if not edges or any(type(e) is not int or e <= prev for prev, e in zip((0, *edges), edges)):
        raise ValueError(f"bins must be strictly increasing positive ints, got {edges!r}")
    return edges


def policy_str(*records: tuple) -> str:
    """``(slot_mask, dim, bins)`` records -> the string a ``policy_arg`` carries (for ops
    whose tensors arrive in lists; bit s of slot_mask selects flat tensor slot s)."""
    flat = [v for m, d, b in records for v in (m, d, len(b), *b)]
    parse_policies(flat)  # the limits both runtimes enforce
    return ",".join(map(str, flat))


NOOP = Sentinel("NOOP")  # nothing to launch for this key (e.g. empty batch)
BODY = Sentinel("BODY")  # this key is for the op's Python body, not for a recorded launch


class arg(NamedTuple):
    """Kernel argument: the op's tensor argument ``name`` (or element ``index`` of a tensor
    list). An optional tensor that is absent from the call becomes ``None``.
    ``view_dtype`` restores a one-byte format carried as uint8 through Inductor."""

    name: str
    index: Optional[int] = None
    view_dtype: Optional[torch.dtype] = None


class scalar(NamedTuple):
    """Kernel argument: the op's scalar argument ``name`` (or element ``index`` of a
    scalar list) forwarded at launch time, converted to ``cast`` (``float`` or ``int``)
    when the kernel's parameter type differs from the op's."""

    name: str
    index: Optional[int] = None
    cast: Optional[type] = None


class out(NamedTuple):
    """Kernel argument: the functional op's ``index``-th freshly allocated output."""

    index: int


class Out(NamedTuple):
    """A functional op's output, allocated on every call: a contiguous tensor shaped like
    the input ``like``, or with explicit ``shape`` (ints only); ``dtype`` defaults to
    ``like``'s."""

    like: Optional[str] = None
    shape: Optional[tuple] = None
    dtype: Optional[torch.dtype] = None


class Launch(NamedTuple):
    """Launch recipe: ``fn(*args)`` where each arg is :class:`arg`, :class:`scalar`,
    :class:`out`, a constant (None / bool / int / float / CuTe numeric), or a flat tuple
    of those. A functional op also lists its outputs (``outs``), in return order."""

    fn: Any
    args: tuple
    outs: tuple = ()


class Dispatch(NamedTuple):
    resolve: Callable[[KeyView], Any]
    # tensor arg name -> {dim: FREE | bins(...)}; dims not listed are exact.
    dims: dict = {}
    # scalar arg names forwarded to the kernel without entering the key.
    pass_scalars: tuple = ()
    # Name of a ``str`` op argument carrying dim policies for this call, for ops whose
    # tensors arrive in lists (build it with :func:`policy_str`).
    policy_arg: Optional[str] = None


def _fresh_key(spec: Out, key: KeyView) -> TensorKey:
    """The key of an output that will be allocated per ``spec``."""
    if spec.like is not None:
        src = key[spec.like]
        return TensorKey.fresh(src._dims, spec.dtype or src.dtype, src.device, src.empty)
    dims = tuple(_Dim(int(n), None, None, None, None, 1) for n in spec.shape)
    device = next(KeyView.tensors(key)).device
    return TensorKey.fresh(dims, spec.dtype, device, any(d.size == 0 for d in dims))


def functional_launch(
    key: KeyView,
    inner_resolve: Callable[[KeyView], Any],
    inner_names: Sequence[str],
    outs: dict,
    consts: Optional[dict] = None,
) -> Any:
    """Resolve a functional op by delegating to the mutating op it wraps.

    ``outs`` maps the mutating op's output argument names to :class:`Out` specs, in the
    functional op's return order; ``consts`` gives the mutating op's remaining arguments
    that the functional op does not take. Every other argument is passed through by name.
    """
    consts = consts or {}
    try:
        fresh = {name: _fresh_key(spec, key) for name, spec in outs.items()}
    except DynamicDim:
        return BODY
    values = [
        fresh[n] if n in fresh else (consts[n] if n in consts else key[n]) for n in inner_names
    ]
    res = inner_resolve(KeyView(inner_names, values))
    if not isinstance(res, Launch):
        return BODY  # NOOP included: the outputs must still be allocated
    index = {name: j for j, name in enumerate(outs)}

    def bind(b):
        if isinstance(b, (arg, scalar)):
            if isinstance(b, arg) and b.name in index:
                return out(index[b.name])
            if b.name not in consts:
                return b
            value = consts[b.name]
            if b.index is not None:
                value = value[b.index]
            return b.cast(value) if isinstance(b, scalar) and b.cast is not None else value
        if isinstance(b, tuple) and not isinstance(b, out):
            return tuple(bind(c) for c in b)
        return b

    return Launch(res.fn, tuple(bind(b) for b in res.args), tuple(outs.values()))
