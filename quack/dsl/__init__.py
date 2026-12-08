# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.

"""CuTe DSL helpers and integration hooks."""

import quack.dsl.cute_tensor_indexing  # noqa: F401
import quack.dsl.cute_tensor  # noqa: F401
import quack.dsl.mixed_constexpr_if  # noqa: F401
from quack.dsl.torch_library_op import cute_op

__all__ = ["Kernel", "arg", "cute_op", "is_static"]

_TORCH_FFI_EXPORTS = frozenset(("Kernel", "arg", "is_static"))


def __getattr__(name: str):
    if name in _TORCH_FFI_EXPORTS:
        import quack.torch_ffi as _tf

        val = getattr(_tf, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
