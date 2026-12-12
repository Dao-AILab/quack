# Copyright (c) 2026, QuACK team.
"""Native dispatch for quack ops: a per-op key, a pure ``resolve(key)``, and one generic
runtime that caches launch decisions.

* :mod:`quack.dispatch.spec` - what an op declares (re-exported here).
* :mod:`quack.dispatch.key` - the key: its encoding and the view ``resolve`` receives.
* :mod:`quack.dispatch.runtime` - ``DispatchOp``: registration, misses, the Python runtime.
* :mod:`quack.dispatch.native` - the native runtime (``_dispatch.cpp``) and its wire format.

Only the declarations are imported here; the runtime (which pulls in ``tvm_ffi`` and
builds the extension) is imported when an op is registered.
"""

from quack.dispatch.key import DynamicDim, KeyView, TensorKey, key_vecsize
from quack.dispatch.spec import (
    FREE,
    NOOP,
    BODY,
    Dispatch,
    Launch,
    Out,
    arg,
    bins,
    functional_launch,
    out,
    policy_str,
    scalar,
)

__all__ = [
    "FREE",
    "NOOP",
    "BODY",
    "Dispatch",
    "DynamicDim",
    "KeyView",
    "Launch",
    "Out",
    "TensorKey",
    "arg",
    "bins",
    "functional_launch",
    "key_vecsize",
    "out",
    "policy_str",
    "scalar",
]
