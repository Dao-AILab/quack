# Copyright (c) 2026, QuACK team.
"""Dependency-free metadata descriptors for ``@cute_op(..., cpp=...)`` plans.

Kept separate from :mod:`quack.torch_ffi` so kernel modules that import
``Kernel``, ``arg``, and ``is_static`` at module import time do not pull in
``torch._dynamo``, ``sympy``, or ``tvm_ffi``.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional

import torch

__all__ = ["Kernel", "_ArgOverride", "arg", "is_static"]


class Kernel(NamedTuple):
    """Metadata-only C++ lowering plan returned by a ``@cute_op(..., cpp=...)`` callback.

    ``div`` is the default vectorization divisibility (in elements, matching
    ``make_fake_tensor(dtype, shape, div)``) derived from static shape/dtype metadata
    without runtime ``data_ptr()``.
    """

    compile_fn: Callable[..., Any]
    key: tuple[Any, ...]
    args: tuple[Any, ...]
    div: int = 1


class _ArgOverride(NamedTuple):
    tensor: torch.Tensor
    div: int
    leading_dim: Optional[int] = -1


def arg(t: Optional[torch.Tensor], div: int = 1, leading_dim: Optional[int] = -1) -> Any:
    """Per-tensor element divisibility & leading-dim override for :attr:`Kernel.args`.

    Pass ``leading_dim=-2`` for column-major matrices, or ``leading_dim=None`` for
    specialized packed layouts.
    """
    return None if t is None else _ArgOverride(t, int(div), leading_dim)


def is_static(*vals: Any) -> bool:
    """Dynamo-safe check that every value is a concrete (non-symbolic) constant."""
    for v in vals:
        if isinstance(v, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return False
        if isinstance(v, tuple):
            if not is_static(*v):
                return False
        elif torch.compiler.is_compiling() and isinstance(v, (bool, int, float)):
            from torch.fx.experimental.symbolic_shapes import has_static_value

            if not has_static_value(v):
                return False
    return True
