# Copyright (c) 2026, QuACK team.
"""Is a value concrete while a function is being traced?

Under ``torch.compile`` a size or scalar may be symbolic. Trace-time code that has to
branch on one asks here first. Free of ``torch._dynamo`` imports, so any module can
import it.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import torch

__all__ = ["is_static", "to_static"]


def is_static(*vals: Any) -> bool:
    """Dynamo-safe check that every value is a concrete (non-symbolic) constant."""
    for v in vals:
        if isinstance(v, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return False
        if isinstance(v, tuple):
            if not is_static(*v):
                return False
        elif (
            torch.compiler.is_compiling()
            and isinstance(v, (bool, int, float))
            and not isinstance(v, Enum)
        ):
            from torch.fx.experimental.symbolic_shapes import has_static_value

            if not has_static_value(v):
                return False
    return True


def to_static(val: Any) -> Any:
    """Materialize a static value (already verified by :func:`is_static`) into a plain
    Python / Dynamo ``ConstantVariable``.

    Under ``torch.compile``, a symbolic scalar whose bounds were narrowed to a
    singleton (e.g. via ``if weight_offset != 0.0:``) satisfies
    ``has_static_value(v) == True`` while remaining a ``SymNodeVariable`` that fails
    ``as_python_constant()`` when passed to ``@torch._dynamo.assume_constant_result``.
    Calling ``guard_scalar`` on an already-static scalar converts it to a
    ``ConstantVariable`` without introducing new specialization guards.
    """
    if isinstance(val, tuple):
        return tuple(to_static(v) for v in val)
    if (
        torch.compiler.is_compiling()
        and isinstance(val, (bool, int, float))
        and not isinstance(val, Enum)
    ):
        from torch.fx.experimental.symbolic_shapes import guard_scalar

        return guard_scalar(val)
    return val
