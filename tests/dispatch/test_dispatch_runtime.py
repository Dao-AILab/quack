# Copyright (c) 2026, QuACK team.
"""The dispatch runtime: the cache of decisions, body calls, lazy binding of the native
kernel, per-thread call state, lifetimes, devices.

QUACK_DISPATCH is read when an op's module is imported, so each runtime needs its own
process::

    pytest tests/dispatch                           # auto: native if it can be built
    QUACK_DISPATCH=native pytest tests/dispatch     # native, required
    QUACK_DISPATCH=python pytest tests/dispatch     # Python runtime, no compiler
"""

from __future__ import annotations

import pytest
import torch
from quack.dispatch import FREE, Dispatch
from quack.dispatch.runtime import OPS, mode
from quack.dsl import cute_op
from quack.softmax import _softmax_fwd, _softmax_fwd_resolve, softmax
from quack.gemm_interface import gemm
from quack.rmsnorm import (
    rmsnorm,
    rmsnorm_ref,
)

from dispatch_utils import (
    _fwd_op,
    _delta,
    _ref,
    _check_fwd,
    BF,
    _g,
    _close,
    _mm,
    _keys_op,
    _key_args,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_batch_size_is_free():
    """One recipe serves every batch size; a new N or dtype is a new key."""
    op = _fwd_op()
    _check_fwd(torch.randn(2, 384, device="cuda", dtype=torch.bfloat16))
    s0 = op.stats()
    for M in (1, 2, 9, 100, 1000, 4097):
        _check_fwd(torch.randn(M, 384, device="cuda", dtype=torch.bfloat16))
    d = _delta(op, s0)
    assert d.get("misses", 0) == 0 and d["hits"] == 6, d
    op.clear()  # exact counts must not depend on earlier tests or a deferred first attempt
    _check_fwd(torch.randn(4, 384, device="cuda", dtype=torch.bfloat16))
    s0 = op.stats()
    _check_fwd(torch.randn(4, 392, device="cuda", dtype=torch.bfloat16))
    _check_fwd(torch.randn(4, 384, device="cuda", dtype=torch.float32))
    assert _delta(op, s0)["misses"] == 2


def test_empty_batch_and_body_calls_are_keys_too():
    op = _fwd_op()
    s0 = op.stats()
    for M in (0, 0):
        x = torch.randn(M, 128, device="cuda", dtype=torch.float32)
        out = torch.empty_like(x)
        _softmax_fwd(x, out)
    d = _delta(op, s0)
    assert d.get("hits", 0) == 0 and d.get("body", 0) == 0, d  # resolved to NOOP
    s0 = op.stats()
    for _ in range(3):
        _check_fwd(torch.randn(128, 6, device="cuda", dtype=torch.float32).t())
    assert _delta(op, s0)["body"] == 3  # non-contiguous: the body copies, then launches


def test_kernel_layouts_decide_what_is_copied():
    """A kernel states its layouts once (KernelHandle.params). The runtime checks a call's
    tensors against them: an input that does not fit is copied and launched as a call of
    its own, an output that does not fit is an error, and neither builds a kernel."""
    from quack.compile_utils import KernelHandle, Layout
    from quack.dispatch import Launch, arg
    from quack.dispatch.runtime import Recipe, Repair
    from quack.softmax import _softmax_backward, softmax_bwd

    op = _fwd_op()
    x = torch.randn(6, 128, device="cuda")
    wide, tall = torch.randn(6, 256, device="cuda")[:, ::2], torch.randn(128, 6, device="cuda").t()
    row = Layout(div=4)

    def never_built(*_):
        raise AssertionError("a kernel was built for a call that does not fit it")

    handle = KernelHandle(never_built, (), (row.of(torch.float32, ("M", 128)),) * 2)
    launch = Launch(handle, (arg("x"), arg("out")))
    view = lambda a, o: op.layout.decode(op.py_key(a, o))
    for strided in (wide, tall):
        assert op._compile(launch, view(strided, torch.empty_like(x))) == Repair(((0, None),))
        out = torch.empty(strided.t().shape, device="cuda").t()  # tall: unit stride on dim 0
        with pytest.raises(ValueError, match="out must be contiguous along dim -1 and aligned"):
            op._compile(launch, view(x, out))
    # An aligned call gets the handle's kernel; one whose pointer is off by an element fits
    # a narrower layout, which is resolve's choice of vector width, not a copy.
    offset = torch.randn(6 * 128 + 1, device="cuda")[1:].view(6, 128)
    assert not row.admits(view(offset, torch.empty_like(x)).x)
    assert Layout(div=1).admits(view(offset, torch.empty_like(x)).x)
    fits = Launch(KernelHandle(lambda: torch.add, (), handle.params), launch.args)
    assert isinstance(op._compile(fits, view(x, torch.empty_like(x))), Recipe)

    # End to end, forward and backward: copies are body calls and match the reference.
    s0 = op.stats()
    for strided in (wide, tall, offset):
        _check_fwd(strided)
    assert _delta(op, s0).get("body", 0) == 2
    bwd = OPS["quack::_softmax_backward"]
    y = torch.softmax(x, -1)
    dy = torch.randn(6, 256, device="cuda")[:, ::2]
    y_strided = torch.stack((y, y), -1).flatten(-2)[:, ::2]
    ref = y * (dy - (dy * y).sum(-1, keepdim=True))
    s0 = bwd.stats()
    torch.testing.assert_close(softmax_bwd(dy, y_strided), ref, atol=1e-5, rtol=1e-4)
    assert _delta(bwd, s0).get("body", 0) == 1
    with pytest.raises(ValueError, match="dx must be contiguous along dim -1"):
        _softmax_backward(dy, y, torch.empty(128, 6, device="cuda").t())


# Softmax's kernel behind a body that must not run. (Defined once: a test may be retried.)
@cute_op(
    "quack_test::softmax_with_a_loud_body",
    mutates_args={"out"},
    dispatch=Dispatch(_softmax_fwd_resolve, dims={"x": {0: FREE}, "out": {0: FREE}}),
)
def _loud_body(x: torch.Tensor, out: torch.Tensor) -> None:
    raise AssertionError("the body was entered")


def test_a_repair_does_not_enter_the_body():
    """Copying an input that does not fit its kernel is the runtime's work, in either
    runtime: the op's body is for what only the op can say, and is not run for it."""
    base = torch.randn(6, 256, device="cuda")
    wide = lambda base, out: _loud_body(base[:, ::2], out)  # strided inside the graph too
    s0 = _loud_body.stats()
    for fn in (wide, torch.compile(wide, fullgraph=True)):
        out = torch.empty(6, 128, device="cuda")
        fn(base, out)
        torch.testing.assert_close(out, _ref(base[:, ::2]), atol=1e-5, rtol=1e-5)
    assert _delta(_loud_body, s0).get("body") == 2  # body calls: they left the fast path
    with pytest.raises(AssertionError, match="the body was entered"):
        _loud_body(base.cpu(), torch.empty(6, 256))  # what a body is for: a call with no key


def test_layouts_admit_what_the_kernels_can_address():
    """Rows that are one row (a stride of 0) are read where they are, as are a one-row
    view's odd strides on its only dim; but a real row pitch must divide as the kernel
    needs even for one row, since a kernel may hand it to the hardware as it is."""
    from quack.compile_utils import Layout

    op = _fwd_op()
    view = lambda a, o: op.layout.decode(op.py_key(a, o))
    out = torch.empty(5, 128, device="cuda")

    row = torch.randn(1, 128, device="cuda")
    s0 = op.stats()
    _check_fwd(row.expand(5, 128), out)  # stride (0, 1): no copy
    one = torch.empty(128, device="cuda").as_strided((1, 128), (0, 1))
    _check_fwd(row, one)  # an output whose only row has stride 0
    assert _delta(op, s0).get("body", 0) == 0

    # One row, contiguous to torch, 257 elements from a next row that is not there.
    odd = torch.empty(257, device="cuda", dtype=BF).as_strided((1, 256), (257, 1))
    key = view(odd, torch.empty(1, 256, device="cuda", dtype=BF)).x
    assert key.contiguous and Layout(div=1).admits(key) and not Layout(div=8).admits(key)
    assert not key.fits(8, -1) and key.fits(1, -1)
    # The stride of 0 is refused only where a caller asks, as GEMM does of its operands.
    rows = view(row.expand(5, 128), out).x
    assert Layout(div=4).admits(rows) and not rows.fits(4, -1) and rows.fits(4, -1, broadcast=True)


def test_resolve_errors_propagate_and_are_not_cached():
    x = torch.randn(4, 64, device="cuda", dtype=torch.float32)
    for _ in range(2):
        with pytest.raises(AssertionError, match="out must match x shape"):
            _softmax_fwd(x, torch.empty(4, 32, device="cuda", dtype=torch.float32))
        with pytest.raises(AssertionError, match="out must match x shape"):
            _softmax_fwd(
                x, torch.empty(5, 64, device="cuda", dtype=torch.float32)
            )  # FREE dims differ
        with pytest.raises(AssertionError, match="Unsupported dtype"):
            _softmax_fwd(x.double(), torch.empty(4, 64, device="cuda", dtype=torch.float64))
    with pytest.raises(ValueError, match="contiguous along dim -1"):
        _softmax_fwd(x, torch.empty(64, 4, device="cuda", dtype=torch.float32).t())


def test_mutation_bumps_version():
    x = torch.randn(4, 64, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    c = torch.compile(lambda a, o: _softmax_fwd(a, o), fullgraph=True)
    v0 = out._version
    c(x, out)
    assert out._version > v0
    torch.testing.assert_close(out, _ref(x), atol=1e-5, rtol=1e-5)


def test_body_launch_cache_respects_bound():
    op = _fwd_op()
    x = torch.randn(128, 6, device="cuda").t()
    _check_fwd(x)
    assert op._cache
    try:
        op.set_max_entries(0)
        _check_fwd(x)
        assert not op._cache
        with pytest.raises(ValueError, match="nonnegative"):
            op.set_max_entries(-1)
    finally:
        op.set_max_entries(4096)


def test_raw_jit_clear_invalidates_recipes():
    from quack.rmsnorm import _compile_rmsnorm_bwd_kernel, rmsnorm_bwd

    x = torch.randn(64, 128, device="cuda", requires_grad=True)
    w = torch.randn(128, device="cuda", requires_grad=True)
    dout = torch.randn_like(x)
    rstd = torch.rsqrt(x.detach().square().mean(-1) + 1e-6)
    ref = torch.autograd.grad(rmsnorm_ref(x, w), (x, w), dout)
    op = OPS["quack::rmsnorm_bwd_f"]
    for _ in range(2):
        _compile_rmsnorm_bwd_kernel.cache.clear()  # as in through_pool
        before = op.stats()
        dx, dw, *_ = rmsnorm_bwd(x.detach(), w.detach(), dout, rstd)
        torch.testing.assert_close((dx, dw), ref, atol=1e-5, rtol=1e-4)
        assert _delta(op, before).get("misses") == 1
        assert _compile_rmsnorm_bwd_kernel.cache


def test_cache_is_bounded_and_evicts_least_recently_used():
    op = _fwd_op()
    op.clear()
    op.set_max_entries(8)
    try:
        xs = [torch.randn(2, 8 * (i + 1), device="cuda", dtype=torch.float32) for i in range(12)]
        for x in xs[:8]:
            _check_fwd(x)
        assert op.stats()["entries"] == 8
        _check_fwd(xs[0])  # touch the oldest key so it survives the eviction below
        s0 = op.stats()
        for x in xs[8:]:
            _check_fwd(x)  # 4 new keys: the first overflows and evicts a quarter
        assert op.stats()["entries"] <= 8
        _check_fwd(xs[0])
        d = _delta(op, s0)
        assert d["misses"] == 4 and d["hits"] == 1, d  # xs[0] was kept
    finally:
        op.set_max_entries(4096)
        op.clear()


_FRESH_PROCESS = """
import sys, warnings, torch
import quack.softmax, quack.topk
from quack.dispatch import runtime as rt
from quack.softmax import _softmax_fwd

assert "torch._dynamo" not in sys.modules, "importing an op module pulled in torch._dynamo"
assert rt._NATIVE is None and not rt._NATIVE_TRIED, "importing an op module loaded the kernel"
op = rt.OPS["quack::_softmax_fwd"]
x = torch.randn(4, 256, device="cuda")


def f(x):
    out = torch.empty_like(x)
    _softmax_fwd(x, out)
    return out


opts = {"cpp_wrapper": True} if COMPILED == "cpp_wrapper" else {}
run = torch.compile(f, fullgraph=True, options=opts) if COMPILED else f
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    for _ in range(3):
        y = run(x)
torch.testing.assert_close(y, torch.softmax(x, -1), atol=1e-5, rtol=1e-5)
s = op.stats()
assert s["body"] == 0 and s["hits"] + s["misses"] == 3, s
fell_back = any("using the Python runtime" in str(w.message) for w in caught)
print("RESULT", "native" if op._id is not None else "python", "warned" if fell_back else "quiet")
"""


def _fresh_process(compiled, tmp_path, **env):
    import os
    import subprocess
    import sys

    code = f"COMPILED = {compiled!r}\n" + _FRESH_PROCESS
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, **env}
    )
    return r, (r.stdout.strip().splitlines() or [""])[-1]


@pytest.mark.parametrize("compiled", [False, True, "cpp_wrapper"])
def test_first_use_binds_the_native_kernel(compiled, tmp_path):
    """Importing loads nothing; the first call -- eager, or the first execution of a
    compiled graph, which arrives at the Python kernel -- hands the op to the native one."""
    import sys

    r, last = _fresh_process(compiled, tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    native = _fwd_op().native
    warned = not native and mode() == "auto" and sys.platform != "win32"
    expected = f"RESULT {'native' if native else 'python'} {'warned' if warned else 'quiet'}"
    assert last == expected, (last, r.stderr)


@pytest.mark.parametrize("compiled", [False, True])
def test_native_fails_where_auto_falls_back(compiled, tmp_path):
    """Without a compiler QUACK_DISPATCH=auto warns and uses the Python runtime; native
    raises on the first use instead."""
    no_cxx = dict(CXX="/nonexistent/c++", QUACK_DISPATCH_BUILD_DIR=str(tmp_path))
    import sys

    r, last = _fresh_process(compiled, tmp_path, QUACK_DISPATCH="auto", **no_cxx)
    quiet = sys.platform == "win32"  # where there is no extension to fail to build
    expect = f"RESULT python {'quiet' if quiet else 'warned'}"
    assert r.returncode == 0 and last == expect, (last, r.stderr[-2000:])
    r, last = _fresh_process(compiled, tmp_path, QUACK_DISPATCH="native", **no_cxx)
    assert r.returncode != 0 and "QUACK_DISPATCH=native requires" in r.stderr, r.stderr[-2000:]


def _fake_linker(binary, on_link=lambda n: None):
    """In place of the compiler: copy a built extension to the requested output."""
    import shutil
    import subprocess
    from pathlib import Path

    outputs = []

    def link(cmd, **kwargs):
        output = Path(cmd[cmd.index("-o") + 1])
        outputs.append(output)
        on_link(len(outputs))  # may link again, as another builder
        shutil.copyfile(binary, output)
        return subprocess.CompletedProcess(cmd, 0)

    return link, outputs


@pytest.mark.long_running
def test_native_rebuilds_unloadable_cache_entry(tmp_path, monkeypatch):
    """A cached extension that does not load is replaced, not reported. Builders that
    cannot lock each other out (here: no lock at all) still never share a linker output."""
    import subprocess
    from contextlib import nullcontext
    from quack.dispatch import native

    if not _fwd_op().native:
        pytest.skip("requires the native extension")
    binary = native.build()
    bad = tmp_path / binary.name
    bad.write_bytes(b"incomplete")
    unusable = native._identity(bad)

    def peer(n):  # another builder gets there while this one is linking
        if n == 1:
            native.build(unusable=unusable)

    link, outputs = _fake_linker(binary, peer)
    with monkeypatch.context() as mp:
        mp.chdir(tmp_path)
        mp.setenv("QUACK_DISPATCH_BUILD_DIR", ".")
        mp.setattr(subprocess, "run", link)
        mp.setattr(native, "_build_lock", lambda so: nullcontext())
        native.load()
    assert len(set(outputs)) == 2 and not any(p.exists() for p in outputs)
    # A fresh interpreter can load the published file and launch a checked softmax.
    r, last = _fresh_process(
        False,
        tmp_path,
        QUACK_DISPATCH="native",
        QUACK_DISPATCH_BUILD_DIR=str(tmp_path),
        CXX="/missing",
    )
    assert r.returncode == 0 and last == "RESULT native quiet", r.stderr[-2000:]


def test_native_extension_has_one_builder(tmp_path, monkeypatch):
    """Processes that start together build the extension once: the others wait on the
    kernel cache's file lock and load what the first one published."""
    import ctypes
    import subprocess
    import threading
    from quack.dispatch import native

    if not _fwd_op().native:
        pytest.skip("requires the native extension")
    linking, finish = threading.Event(), threading.Event()

    def hold(n):
        linking.set()
        assert finish.wait(60)

    link, outputs = _fake_linker(native.build(), hold)
    monkeypatch.setenv("QUACK_DISPATCH_BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", link)
    built = []
    builders = [threading.Thread(target=lambda: built.append(native.build())) for _ in range(3)]
    builders[0].start()
    assert linking.wait(60)
    for t in builders[1:]:
        t.start()
    builders[1].join(0.5)
    assert all(t.is_alive() for t in builders) and len(outputs) == 1  # waiting, not building
    finish.set()
    for t in builders:
        t.join(60)
    assert len(outputs) == 1 and len(built) == 3 and len(set(built)) == 1
    assert built[0].parent == tmp_path and ctypes.CDLL(str(built[0]))
    assert native.build() == built[0] and len(outputs) == 1  # and it stays built


def test_sm80_gemm_dispatch_uses_body(monkeypatch):
    """Exercise the SM80 dispatch decision without requiring an SM80 GEMM kernel."""
    from quack.cute_dsl_utils import get_device_capacity
    from quack.gemm_runtime import torch_op

    op = OPS["quack::gemm_epi_n"]
    a, b = _g(128, 256), _g(256, 384)
    # Emulate SM80 dispatch on newer GPUs; the body still uses the real GEMM backend.
    monkeypatch.setattr(torch_op, "get_device_capacity", lambda device: (8, 0))
    op.clear()
    try:
        fn = torch.compile(lambda a, b: gemm(a, b, tuned=False), fullgraph=True)
        before = op.stats()
        if get_device_capacity(a.device)[0] < 9:
            with pytest.raises((NotImplementedError, RuntimeError), match="Gemm Sm80"):
                fn(a, b)
        else:
            _close(fn(a, b), _mm(a, b))
        assert _delta(op, before).get("body") == 1
    finally:
        op.clear()


def test_cpu_tensors_reach_the_python_body():
    """The native runtime is CUDA's. Tensors elsewhere go to the Python kernel, whose key
    cannot describe them, so the op's body deals with them as it does without dispatch."""
    x = torch.randn(4, 64)
    v0 = x._version
    for _ in range(2):
        with pytest.raises(ValueError, match=r"no kernel for x: float32\[4, 64\] on cpu"):
            _softmax_fwd(x, torch.empty_like(x))
    assert x._version == v0


def test_fake_trace_functional_backward():
    from torch.fx.experimental.proxy_tensor import make_fx
    from quack.rmsnorm import _rmsnorm_bwd_f

    x = torch.randn(8, 128, device="cuda", requires_grad=True)
    w = torch.randn(128, device="cuda", requires_grad=True)
    dout = torch.randn_like(x)
    rstd = torch.rsqrt(x.detach().square().mean(-1) + 1e-6)
    args = (x.detach(), w.detach(), dout, rstd)
    graph = make_fx(lambda *a: _rmsnorm_bwd_f(*a, sm_count=8), tracing_mode="fake")(*args)
    dx, dw = graph(*args)
    dx_ref, dw_ref = torch.autograd.grad(rmsnorm_ref(x, w), (x, w), dout)
    torch.testing.assert_close(dx, dx_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(dw.sum(0), dw_ref, atol=1e-5, rtol=1e-4)


def test_call_state_is_per_thread():
    """What crosses the native boundary belongs to the call: another thread's eager call
    neither lends this thread its "an eager caller can retry" status nor its exception."""
    import threading

    from quack.dispatch import runtime as rt

    op = _fwd_op()
    inside, go, seen, errors = threading.Event(), threading.Event(), {}, []
    resolve = op._resolve

    def held_resolve(key):
        seen["depth"] = rt._TLS.eager_depth
        inside.set()
        go.wait(30)
        return resolve(key)

    def worker():
        x = torch.randn(3, 648, device="cuda")  # a key nothing else has resolved
        try:
            _softmax_fwd(x, torch.empty(3, 640, device="cuda"))
        except AssertionError as e:
            errors.append(e)

    op._resolve = held_resolve
    t = threading.Thread(target=worker)
    t.start()
    try:
        assert inside.wait(60)
        assert seen["depth"] == 1 and rt._TLS.eager_depth == 0
        seq, stash = rt._TLS.stash_seq, rt._TLS.stash
    finally:
        go.set()
        t.join()
        del op._resolve
    assert len(errors) == 1 and "out must match x shape" in str(errors[0])
    assert rt._TLS.stash_seq == seq and rt._TLS.stash is stash


def test_native_exception_round_trip(monkeypatch):
    from cutlass import Float32
    from quack.dispatch import Launch, arg
    from quack.softmax import Softmax

    op = _fwd_op()
    if not op.native:
        pytest.skip("requires the native exception boundary")
    x = torch.randn(4, 128, device="cuda")
    message = "a" + "€" * 1600  # byte 4000 lands inside a character

    def resolve(k):
        if k.x.dtype == torch.float64:
            raise ValueError(message)
        with pytest.raises(ValueError) as caught:
            op(x.double(), torch.empty_like(x))
        assert str(caught.value) == message
        # A separate native error from the outer launch: the kernel expects N=64.
        return Launch(Softmax.compile(Float32, Float32, 64), (arg("x"), arg("out")))

    op.clear()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(op, "dispatch", op.dispatch._replace(resolve=resolve))
            with pytest.raises(RuntimeError, match="kernel rejected a call"):
                op(x, torch.empty_like(x))
    finally:
        op.clear()
    _check_fwd(x)


def test_explicit_schema_must_match_mutates_args():
    from quack.dispatch import Dispatch, NOOP
    from quack.dsl import cute_op

    for schema in ("(Tensor x, Tensor out) -> ()", "(Tensor(a!) x, Tensor out) -> ()"):
        with pytest.raises(ValueError, match="mutates_args"):
            cute_op(
                "quack_test::bad_writes",
                mutates_args=("out",),
                schema=schema,
                dispatch=Dispatch(lambda k: NOOP),
            )(lambda x, out: None)


def test_bad_calls_and_recipes_are_rejected():
    from quack.dispatch import Dispatch, Launch, arg, bins, out, scalar
    from quack.dispatch.key import MAX_BINS, parse_policies
    from quack.dispatch.runtime import DispatchOp
    from quack.dispatch.spec import policy_str

    x = torch.randn(4, 64, device="cuda")
    o = torch.empty_like(x)
    for fn in (_softmax_fwd, _softmax_fwd.launch):
        with pytest.raises(TypeError, match="missing"):
            fn(x)
        with pytest.raises(TypeError, match="unexpected"):
            fn(x, o, bogus=1)
        with pytest.raises(TypeError, match="unexpected"):
            fn(x, o, x=x)
    with pytest.raises(ValueError, match="keyword-only"):
        DispatchOp(
            "quack::bad_kw",
            "(Tensor x, *, float s=1.) -> ()",
            Dispatch(None),
            lambda x, *, s=1: None,
        )
    _softmax_fwd(x, out=o)
    torch.testing.assert_close(o, _ref(x), atol=1e-5, rtol=1e-5)

    op = _keys_op()
    view = op.layout.decode(op.py_key(*_key_args()))
    bad = [
        (arg("ins", 0), out(0)),  # the op returns nothing
        (scalar("fs", 7),),  # past the end of the list
        (scalar("fs"),),  # a list needs an element
        (scalar("eps", 0),),  # and a plain scalar has none
        (tuple(1.0 for _ in range(40)),),  # more than the kernel's argument buffer
        (1 << 64,),  # a literal the wire format would truncate
    ]
    for args in bad:
        with pytest.raises(ValueError):
            op._compile(Launch(None, args), view)

    for d in (-3, 2):
        with pytest.raises(IndexError):
            view.ins[0].size(d)
        with pytest.raises(IndexError):
            view.ins[0].fits(leading_dim=d)

    for edges in ((0,), (-1,), (2, 1), (2, 2), (0.5, 1.1, 1.9)):
        with pytest.raises(ValueError):
            bins(*edges)
        with pytest.raises(ValueError):
            policy_str((1, 0, edges))
    with pytest.raises(ValueError):
        parse_policies("1,0,2,8,-2")

    with pytest.raises(ValueError, match="bins"):
        policy_str((1, -2, tuple(range(1, MAX_BINS + 2))))
    with pytest.raises(ValueError, match="numbers"):
        policy_str((1, -2, tuple(range(1, 127))))  # 129 numbers in all
    # What the native parser declines, Python declines: counts, ranges, grammar.
    malformed = ([1, 0, -3], [1, 0, 2, 5], [1, 0], [1, 9, 0], [-1, 0, 0], [1 << 32, 0, 0])
    for flat in (*malformed, [1, 0, 0] * 17, [1], "1", "1,0,0,", "1,,0", " 1,0,0", "1,0,-"):
        with pytest.raises(ValueError):
            parse_policies(flat)
    assert parse_policies(policy_str((3, -2, (8, 64)), (4, -1, ()))) == [
        (3, -2, (8, 64)),
        (4, -1, ()),
    ]


def test_functional_scalar_constants_and_key_names():
    from quack.dispatch import KeyView, Launch, Out, arg, functional_launch, scalar

    op = _fwd_op()
    x = torch.randn(4, 64, device="cuda")
    key = op.layout.decode(op.py_key(x, torch.empty_like(x)))
    view = KeyView(("tensors", "slots"), ((key.x,), key.out))
    assert tuple(KeyView.tensors(view)) == (*view.tensors, view.slots)
    assert KeyView.slots(view, (False, True)) == {(0, 0): 0, (1, None): 1}

    def inner(k):
        return Launch(torch.add, (arg("x"), scalar("scales", 1, cast=float)))

    launch = functional_launch(
        key, inner, ("x", "scales", "result"), {"result": Out(like="x")}, {"scales": [1, 2]}
    )
    assert type(launch.args[1]) is float
    torch.testing.assert_close(launch.fn(x, launch.args[1]), x + 2.0)


def test_dropped_entries_release_their_compiled_functions():
    """A cached recipe keeps its compiled function alive only as long as the entry (or a
    call still using it) lives: clearing an op's entries lets go of its functions."""
    from quack.dispatch import runtime as rt

    op = _fwd_op()
    if not op.native:
        pytest.skip("native extension not loaded")
    op.clear()
    before = set(rt._KEEPALIVE)
    for N in (344, 352):
        for M in (2, 5):
            _check_fwd(torch.randn(M, N, device="cuda"))
    held = set(rt._KEEPALIVE) - before
    assert len(held) == 2 and all(rt._KEEPALIVE[h][1] == 1 for h in held)
    op.set_max_entries(1)  # over the bound: everything goes
    assert not held & set(rt._KEEPALIVE)
    op.set_max_entries(4096)
    _check_fwd(torch.randn(3, 344, device="cuda"))  # resolved and launched again
    assert len(set(rt._KEEPALIVE) - before) == 1
    op.clear()
    assert set(rt._KEEPALIVE) == before


def test_sparse_cuda_tensor_is_not_handed_to_the_native_kernel():
    """A sparse tensor is "on CUDA" but dispatches to another backend, so it arrives at
    the Python kernel however often it is sent back: the body must get it, once."""
    x = torch.randn(4, 64, device="cuda")
    _check_fwd(x)  # the op is bound
    for _ in range(2):
        with pytest.raises(Exception) as got:
            _softmax_fwd(x.to_sparse(), torch.empty_like(x))
        assert not isinstance(got.value, RecursionError), got.value


def test_entries_share_a_compiled_function_and_a_clear_outruns_a_resolve():
    import threading

    from quack.dispatch import runtime as rt

    op = _fwd_op()
    op.clear()
    held0 = set(rt._KEEPALIVE)
    x = torch.randn(4, 360, device="cuda")
    _check_fwd(x)
    _check_fwd(x, x)  # in place: another key, the same kernel
    assert op.stats()["launch_entries"] == 2
    if op.native:
        (h,) = set(rt._KEEPALIVE) - held0
        assert rt._KEEPALIVE[h][1] == 2

    # A clear that lands while a new key is being resolved: that call still launches, and
    # its recipe is not filed into the cleared cache.
    inside, go = threading.Event(), threading.Event()
    resolve = op._resolve

    def held_resolve(key):
        inside.set()
        go.wait(30)
        return resolve(key)

    y = torch.randn(3, 368, device="cuda")
    done, failed = [], []

    def worker():
        from quack.cache.async_compile import wait_pool

        try:
            with wait_pool():  # no test runner on this thread to retry a cold compile
                done.append(_check_fwd(y))
        except BaseException as e:  # noqa: BLE001 - reported on the test's thread
            failed.append(e)

    op._resolve = held_resolve
    t = threading.Thread(target=worker)
    t.start()
    try:
        assert inside.wait(120)
        op.clear()
    finally:
        go.set()
        t.join()
        del op._resolve
    assert not failed, failed
    assert len(done) == 1 and op.stats()["entries"] == 0
    if op.native:
        assert set(rt._KEEPALIVE) == held0


@pytest.mark.parametrize("direct", [False, True])
def test_overwriting_a_saved_tensor_is_seen_by_autograd(direct):
    """The op's entry point bumps the version of what it mutates, so autograd refuses a
    backward through a tensor the op has since overwritten."""
    x = torch.randn(32, 256, device="cuda", requires_grad=True)
    y = x * x
    z = (y * y).sum()
    op = torch.ops.quack._softmax_fwd if direct else _softmax_fwd
    version = y._version
    with torch.no_grad():
        op(x.detach(), y)
    assert y._version == version + 1
    torch.testing.assert_close(y, _ref(x.detach()), atol=1e-5, rtol=1e-5)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        z.backward()


def test_inplace_cross_entropy_invalidates_saved_logits():
    from quack.cross_entropy import cross_entropy

    x = torch.randn(8, 128, device="cuda", requires_grad=True)
    logits = x.tanh()
    target = torch.arange(8, device="cuda")
    ref = torch.nn.functional.cross_entropy(logits.detach(), target)
    loss = cross_entropy(logits, target, inplace_backward=True)
    torch.testing.assert_close(loss, ref)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("how", ["eager", "compiled", "cpp_wrapper"])
def test_second_gpu(how):
    """The device is part of the key: the same call on cuda:1 is its own entry, launched
    on that device whatever the current device or stream is, and a call that mixes
    devices is the body's to reject."""
    opts = {"cpp_wrapper": True} if how == "cpp_wrapper" else {}
    wrap = (lambda f: f) if how == "eager" else (lambda f: torch.compile(f, options=opts))
    ops = [OPS[n] for n in ("quack::_softmax_fwd", "quack::_rmsnorm_fwd", "quack::gemm_epi_n")]
    for op in ops:
        op.clear()
    s0 = [op.stats() for op in ops]
    sm, rn = wrap(softmax), wrap(lambda x, w: rmsnorm(x, w))
    gm = wrap(lambda a, b, bi: gemm(a, b, bias=bi, tuned=False))
    for dev in ("cuda:1", "cuda:0", "cuda:1"):
        x, w = (torch.randn(*s, device=dev, dtype=BF) for s in ((48, 512), (512,)))
        A, B, bias = (_g(*s).to(dev) for s in ((96, 256), (256, 384), (384,)))
        got = sm(x)
        assert got.device == x.device
        _close(got, _ref(x))
        torch.testing.assert_close(
            rn(x, w).float(), rmsnorm_ref(x.float(), w.float()), atol=5e-2, rtol=5e-2
        )
        _close(gm(A, B, bias), _mm(A, B) + bias.float())
    for op, before in zip(ops, s0):
        d = _delta(op, before)
        used = how != "eager" or op.qualname != "quack::gemm_epi_n"  # eager GEMM has no op
        assert d.get("body", 0) == 0 and d.get("entries", 0) >= 2 * used, (op.qualname, d)

    with torch.cuda.device(1):  # another current device than the tensors'
        x = torch.randn(8, 256, device="cuda:0")
        torch.testing.assert_close(sm(x), _ref(x), atol=1e-5, rtol=1e-5)
    with torch.cuda.stream(torch.cuda.Stream(device="cuda:1")):
        x = torch.randn(8, 256, device="cuda:1")
        torch.testing.assert_close(sm(x), _ref(x), atol=1e-5, rtol=1e-5)
    if how == "eager":
        x = torch.randn(4, 64, device="cuda:0")
        with pytest.raises(ValueError, match="no kernel for x: .* on cuda:0, .* on cuda:1"):
            _softmax_fwd(x, torch.empty(4, 64, device="cuda:1"))


def test_an_unknown_mode_is_an_error(tmp_path):
    """QUACK_DISPATCH names a runtime; anything else (an earlier spelling) fails at import
    rather than quietly meaning the default."""
    for old in ("0", "1", "strict", "py"):
        r, _ = _fresh_process(False, tmp_path, QUACK_DISPATCH=old)
        assert r.returncode != 0 and "QUACK_DISPATCH must be" in r.stderr, r.stderr[-2000:]
