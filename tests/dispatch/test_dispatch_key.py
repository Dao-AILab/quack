# Copyright (c) 2026, QuACK team.
"""The dispatch key: what it encodes, what resolve() may read from it, and that the
native and Python encoders agree token for token."""

from __future__ import annotations

import warnings

import pytest
import torch
from quack.dispatch.runtime import OPS
from quack.rmsnorm import (
    rmsnorm_fwd,
    rmsnorm_ref,
)

from dispatch_utils import (
    DTYPES,
    _fwd_op,
    _layouts,
    _keys_op,
    _key_args,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_native_key_matches_python_key():
    """The C++ key and its Python mirror agree token for token."""
    op = _fwd_op()
    if not op.native:
        pytest.skip("native extension not loaded")
    for dtype in DTYPES:
        for name, (x, out) in _layouts(dtype).items():
            out = torch.empty_like(x, memory_format=torch.contiguous_format) if out is None else out
            assert op.native_key(x, out) == op.py_key(x, out), name
    for M, N in [(0, 16), (1, 1), (3, 5)]:
        x = torch.randn(M, N, device="cuda")
        assert op.native_key(x, torch.empty_like(x)) == op.py_key(x, torch.empty_like(x))


def test_repeated_tensor_bindings_and_forwarded_bool():
    import tvm_ffi
    from quack.dispatch import Dispatch, Launch, Out, arg, out, scalar
    from quack.dispatch.key import PASSED
    from quack.dsl import functional_op

    @tvm_ffi.convert_func
    def kernel(negate, copies, pair):
        # Tuple elements are owning TVM-FFI tensors that can be exported to DLPack.
        # A top-level tensor would be a borrowed DLTensor view, not an owner.
        x, result = map(torch.from_dlpack, pair)
        total = torch.stack([torch.from_dlpack(t) for t in copies]).sum(0)
        result.copy_(x - total if negate else x + total)

    def resolve(k):
        assert k.negate is PASSED
        # 34 tensor bindings, but only two inputs and one fresh output.
        args = (scalar("negate"), (arg("y"),) * 32, (arg("x"), out(0)))
        return Launch(kernel, args, outs=(Out(like="x"),))

    @functional_op(
        "quack_test::repeat_bindings",
        fake=lambda x, negate, y: torch.empty_like(x),
        dispatch=Dispatch(resolve, pass_scalars=("negate",)),
    )
    def op(x: torch.Tensor, negate: bool, y: torch.Tensor) -> torch.Tensor:
        raise AssertionError("expected a cached launch")

    x, y = torch.randn(2, 4, 64, device="cuda").unbind()
    assert op.layout.fingerprint((x, True, y)) == op.layout.fingerprint((x, False, y))
    assert op.py_key(x, True, y) == op.py_key(x, False, y)
    torch.testing.assert_close(op(x, False, y), x + 32 * y)
    torch.testing.assert_close(op(x, True, y), x - 32 * y)
    assert op.stats()["misses"] == 1 and op.stats()["hits"] == 1


def test_key_decodes_to_what_resolve_may_see():
    from quack.dispatch.key import PASSED, DynamicDim

    op = _keys_op()
    k = op.layout.decode(op.py_key(*_key_args()))
    A, B, bias = k.ins
    (D,) = k.outs
    assert (k.s, k.ints, k.flag, k.opt) == ("digest-0123456789abcdef-meta", (3,), True, None)
    assert k.fs == (PASSED, PASSED) and k.eps is PASSED  # forwarded, never readable
    assert A.dtype == torch.bfloat16 and D.dtype == torch.float32 and A.ndim == 2
    assert A.size(-1) == 32 and B.size(0) == 32 and B.size(1) == 96 and bias.size(0) == 96
    assert A.is_dynamic(0) and D.is_dynamic(0) and A.same_size(0, D, 0)
    assert A.bucket(0) == (8, 64) and A.rep(0) == 64
    with pytest.raises(DynamicDim):
        A.size(0)
    assert A.stride1(-1) and A.stride_div(0) == 32 and A.align >= 16 and not A.empty


class _Odd(torch.Tensor):
    """A tensor subclass that answers a metadata question its own way."""

    def is_contiguous(self, *a, **k):
        return False


def test_key_is_stable_within_a_class_and_changes_across_classes():
    op = _keys_op()
    base = op.py_key(*_key_args(M=48))
    same = [
        _key_args(M=9),  # same bucket (8, 64]
        _key_args(M=64),
        _key_args(M=48, fs=[7.0, -1.0], eps=0.1),  # pass-through scalars
    ]
    for a in same:
        assert op.py_key(*a) == base
    g = lambda *s: torch.randn(*s, device="cuda", dtype=torch.bfloat16)
    buf = g(48 * 32 + 1)
    differ = {
        "bucket": _key_args(M=65),
        "exact dim": _key_args(N=104),
        "int scalar": _key_args(ints=[4]),
        "string": _key_args(s="digest-0123456789abcdef-METa"),
        "flag": _key_args(flag=False),
        "optional present": _key_args(opt=g(4)),
        "policy": _key_args(dyn="9,-2,0"),
        "dtype": _key_args(outs=[torch.empty(48, 96, device="cuda", dtype=torch.bfloat16)]),
        "alignment": _key_args(ins=[buf[1:].view(48, 32), g(32, 96), g(96)]),
        "stride class": _key_args(ins=[g(48, 35)[:, :32], g(32, 96), g(96)]),
        "layout": _key_args(ins=[g(32, 48).t(), g(32, 96), g(96)]),
        "list length": _key_args(ins=[g(48, 32), g(32, 96)]),
    }
    keys = {n: op.py_key(*a) for n, a in differ.items()}
    for n, key in keys.items():
        assert key != base, n
    # M mismatch between the two dynamic dims is visible as different equality classes
    a = list(_key_args(M=48))
    a[2] = [torch.empty(50, 96, device="cuda", dtype=torch.float32)]
    assert op.py_key(*a) != base
    # Keep the bucket fixed so only the empty flag distinguishes these calls.
    assert op.py_key(*_key_args(M=0)) != op.py_key(*_key_args(M=1))
    # Same dtype, shape, strides and 256-byte alignment; only the alias relation changes.
    storage = torch.empty(50, 96, device="cuda", dtype=torch.float32)
    x = storage[:48]
    aliases = [
        _key_args(ins=[g(48, 32), g(32, 96), v], outs=[x])
        for v in (torch.empty_like(x), x, storage[2:])
    ]
    assert len({op.py_key(*c) for c in aliases}) == 3

    # The Python runtime memoizes by fingerprint, so equal fingerprints must mean equal
    # keys, over everything above and over what only a fingerprint could confuse.
    fingerprint = op.layout.fingerprint
    calls = [_key_args(M=48), _key_args(M=0), *same, *differ.values(), tuple(a), *aliases]
    calls += [_key_args(flag=1), _key_args(eps=1), _key_args(ints=[True])]
    seen = {}
    for c in calls + calls:
        fp = fingerprint(c)
        assert fp is not None
        assert seen.setdefault(fp, op.py_key(*c)) == op.py_key(*c)
    assert fingerprint(_key_args(M=48)) == fingerprint(_key_args(M=48, fs=[7.0, -1.0], eps=0.1))
    # No fingerprint where metadata does not determine the key: other tensor types, and a
    # tensor standing for a number (it is read by value). Parameters are plain tensors.
    assert fingerprint(_key_args(ins=[g(48, 32).to_sparse(), g(32, 96), g(96)])) is None
    assert fingerprint(_key_args(ins=[g(48, 32).as_subclass(_Odd), g(32, 96), g(96)])) is None
    assert fingerprint(_key_args(eps=torch.tensor(0.5, device="cuda"))) is None
    # A strided nested tensor is a plain torch.Tensor with layout torch.strided that raises on
    # .shape/.stride() (no shape to ask); a jagged one is a subclass and would not test this.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The PyTorch API of nested tensors", UserWarning)
        nested = torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)])
    assert fingerprint(_key_args(opt=nested)) is None and op.py_key(*_key_args(opt=nested)) is None
    assert fingerprint(_key_args(ins=[torch.nn.Parameter(g(48, 32)), g(32, 96), g(96)]))
    # Exact values: True is not 1, -0.0 is not 0.0, and nan is itself.
    assert fingerprint(_key_args(ints=[1])) != fingerprint(_key_args(ints=[True]))
    fo = OPS["quack::_rmsnorm_fwd"].layout.fingerprint
    xw = (g(4, 64), g(64), g(4, 64), None, None, None, None, None, 1e-6, False)
    assert fo((*xw, 0.0)) != fo((*xw, -0.0)) and fo((*xw, 0)) == fo((*xw, 0.0))
    assert fo((*xw, float("nan"))) == fo((*xw, float("nan")))
    assert fo((*xw, torch.tensor(0.0, device="cuda"))) is None


def test_native_key_matches_python_key_for_list_schemas():
    op = _keys_op()
    if not op.native:
        pytest.skip("native extension not loaded")
    g = lambda *s: torch.randn(*s, device="cuda", dtype=torch.bfloat16)
    buf = g(48 * 32 + 1)
    x = torch.empty(48, 96, device="cuda", dtype=torch.float32)
    cases = [
        _key_args(),
        _key_args(M=0),
        _key_args(M=5000),
        _key_args(dyn=""),
        _key_args(dyn="9,-2,0"),
        _key_args(dyn="9,-2,2,8,4"),  # non-increasing bins: no key in either runtime
        _key_args(fs=[], ints=[]),
        _key_args(opt=g(3, 5, 7).permute(2, 0, 1)),
        _key_args(ins=[buf[1:].view(48, 32), g(32, 99)[:, :96], g(96 * 2)[::2]]),
        _key_args(ins=[g(48, 32), g(32, 96), x.view(96, 48)], outs=[x]),
        _key_args(ins=[g(48, 32), g(32, 96), x], outs=[x]),
        _key_args(outs=[torch.empty(48, 96, device="cuda", dtype=torch.int32)], s="é" * 9),
        _key_args(fs=[0.5] * 64, ints=[3] * 64),  # the most scalars a call's lists may hold
        _key_args(fs=[0.5] * 65),  # one more: no key in either runtime
        _key_args(ints=[3] * 65),
    ]
    for a in cases:
        assert op.native_key(*a) == op.py_key(*a)
    assert op.py_key(*cases[-3]) is not None
    assert op.py_key(*cases[-2]) is None and op.py_key(*cases[-1]) is None


def test_wire_format_constants_match_the_native_kernel():
    """The enums in _dispatch.cpp and their Python mirrors must not drift apart."""
    import re
    from pathlib import Path

    import quack.dispatch.key as key
    import quack.dispatch.native as wire

    src = (Path(wire.__file__).parent / "_dispatch.cpp").read_text()

    def enum(name):
        body = re.search(rf"enum {name} : \w+ \{{(.*?)\}};", src, re.S).group(1)
        body = re.sub(r"//[^\n]*", "", body)
        return {k: int(v) for k, v in re.findall(r"(\w+)\s*=\s*(-?\d+)", body)}

    names = {
        "float": "aFloat",
        "int": "aInt",
        "bool": "aBool",
        "str": "aStr",
        "Tensor": "aTensor",
        "Optional[Tensor]": "aOptTensor",
        "List[Tensor]": "aTensorList",
        "List[float]": "aFloatList",
        "List[int]": "aIntList",
        "Optional[int]": "aOptInt",
        "Optional[float]": "aOptFloat",
    }
    assert enum("ArgKind") == {names[t]: code for t, code in wire.ARG_KINDS.items()}
    node = enum("Kind")
    assert (node["kNone"], node["kTensor"], node["kScalar"], node["kOutTensor"]) == (
        wire.N_NONE,
        wire.N_TENSOR,
        wire.N_SCALAR,
        wire.N_OUT,
    )
    assert (node["kConstFloat"], node["kConstInt"], node["kConstBool"], node["kTuple"]) == (
        wire.N_FLOAT,
        wire.N_INT,
        wire.N_BOOL,
        wire.N_TUPLE,
    )
    assert enum("Action") == {"kBody": wire.A_BODY, "kNoop": wire.A_NOOP, "kLaunch": wire.A_LAUNCH}
    assert enum("DimKind") == {"dConst": wire.D_CONST, "dLike": wire.D_LIKE}
    assert enum("ScalarCast") == {"sAsIs": wire.S_AS_IS, "sFloat": wire.S_FLOAT, "sInt": wire.S_INT}
    limit = lambda name: int(re.search(rf"{name} = (\d+)", src).group(1))
    assert limit("kMaxArgs") == wire.MAX_KERNEL_ARGS
    assert limit("kMaxBins") == key.MAX_BINS
    assert (limit("kMaxPolicies"), limit("kMaxPolicyInts")) == (
        key.MAX_POLICIES,
        key.MAX_POLICY_INTS,
    )
    assert (limit("kMaxSlots"), limit("kMaxDyn")) == (key.MAX_SLOTS, key.MAX_DYN)
    assert (limit("kMaxRank"), limit("kMaxPool")) == (key.MAX_RANK, key.MAX_POOL)
    tags = enum("Tag")
    assert tags == {
        "tNoneTensor": key.T_NONE_TENSOR,
        "tFloat": key.T_FLOAT,
        "tInt": key.T_INT,
        "tBool": key.T_BOOL,
        "tStr": key.T_STR,
        "tTensorList": key.T_TENSOR_LIST,
        "tFloatList": key.T_FLOAT_LIST,
        "tIntList": key.T_INT_LIST,
        "tEmptyList": key.T_EMPTY_LIST,
        "tNone": key.T_NONE,
    }
    assert int(re.search(r"kMaxKey = (\d+)", src).group(1)) == key.MAX_KEY


def test_a_tensor_passed_for_a_number_is_read_every_call():
    """``weight_offset`` is a float in the key. A 0-dim tensor passed for it has the same
    metadata whatever it holds, so nothing may be remembered about the call by metadata."""
    N = 256
    x = torch.randn(8, N, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    offset = torch.tensor(0.0, device="cuda")
    for value in (0.0, 1.0, 0.0, 0.5):
        offset.fill_(value)
        for _ in range(2):
            out, _, _ = rmsnorm_fwd(x, w, weight_offset=offset)
            ref = rmsnorm_ref(x, w, weight_offset=value).float()
            torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)
