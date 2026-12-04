__version__ = "0.6.5"

import importlib
import os
import sys
import types
from typing import TYPE_CHECKING

import quack.dsl as _quack_dsl  # noqa: F401

if os.environ.get("CUTE_DSL_PTXAS_PATH", None) is not None:
    from quack.dsl import cute_dsl_ptxas as _cute_dsl_ptxas

    # Patch before importing any modules that instantiate CuTeDSL. The patch
    # forces PTX dumping so the CUDA library loader can replace CUTLASS DSL's
    # embedded ptxas-library cubin with one assembled by system ptxas.
    _cute_dsl_ptxas.patch()

# Pythonic CuTe tensor indexing (`:` / `...` sugar) is installed as a side effect
# of importing `quack.dsl`, which imports `quack.dsl.cute_tensor_indexing` and
# monkey-patches CuTe's tensor classes process-wide.

# The public kernels are imported on first access (PEP 562), so `import quack` alone
# does not pay for the autotuner and torch._dynamo (~1 s). Processes that import only
# `quack.cache` or the pytest plugin (xdist controller, compile-pool sidecar, nested
# pytest sessions) never need them. The torch ops defined in those modules register
# when the module loads, not at `import quack`.
if TYPE_CHECKING:
    from quack.cross_entropy import cross_entropy
    from quack.rmsnorm import rmsnorm
    from quack.rounding import RoundingMode
    from quack.softmax import softmax

_LAZY_EXPORTS = {
    "rmsnorm": "quack.rmsnorm",
    "softmax": "quack.softmax",
    "cross_entropy": "quack.cross_entropy",
    "RoundingMode": "quack.rounding",
}


def __getattr__(name):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(globals().keys() | _LAZY_EXPORTS.keys())


class _QuackPackage(types.ModuleType):
    def __setattr__(self, name, value):
        # Importing submodule quack.rmsnorm binds it as attribute `rmsnorm` of this
        # package (after the submodule ran), over the function of the same name:
        # keep exporting the function, as the eager import did.
        if isinstance(value, types.ModuleType) and _LAZY_EXPORTS.get(name) == value.__name__:
            value = getattr(value, name)
        super().__setattr__(name, value)

    def __reduce__(self):
        # cloudpickle pickles a plain module by reference but cannot pickle this
        # subclass: a function shipped by value (a custom epilogue sent to an
        # async-compile worker) that spells `quack.X` captures the package.
        return importlib.import_module, (self.__name__,)


sys.modules[__name__].__class__ = _QuackPackage


__all__ = [
    "rmsnorm",
    "softmax",
    "cross_entropy",
    "RoundingMode",
]
