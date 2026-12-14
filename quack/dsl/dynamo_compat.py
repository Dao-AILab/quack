# Copyright (c) 2026, QuACK team.
"""What trace-time code has to step around in Dynamo.

Imports ``torch._dynamo``: import this module lazily, from code that is being traced.
"""

from __future__ import annotations

import torch

__all__ = ["in_strict_backward_trace"]


@torch._dynamo.assume_constant_result
def in_strict_backward_trace() -> bool:
    """Detect upstream PyTorch Dynamo bug in ``AutogradFunctionApplyVariable.trace_backward_graph``.

    During the first speculative backward trace, Dynamo enables ``strict_translation_mode``
    where inspecting ``.stride()`` on a backward tensor raises
    ``UnknownPropertiesDuringBackwardTrace``. Catching that exception retries backward
    with ``autograd_function_backward_rewritten`` WITHOUT unwinding still-armed
    ``ContextWrappingVariable`` cleanup hooks (e.g. ``torch.amp.autocast``) registered on
    ``tx.output.cleanup_hooks`` during the aborted attempt, flipping global autocast state
    at graph-compile time and tripping ``GlobalStateGuard``. Trace-time code that would
    read a stride asks this first and takes a path that does not, only during that
    restricted first attempt and only while a context cleanup hook is still armed.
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
