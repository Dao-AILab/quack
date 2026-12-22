"""Numeric tests for the @gemm_epilogue fn-authoring frontend.

Each minted epilogue is checked against a float32 torch reference, and the
norm_gelu case additionally against the hand-written GemmNormAct kernel — the
fn frontend must produce the same math the mixin produces.
"""

import contextlib
import dataclasses
import functools

import pytest
from functools import partial
from quack.epilogue.ops import (
    ColVecLoad,
    ColVecReduce,
    ColVecReduceExclude,
    DStore,
    OnlineLSEReduce,
    RowVecLoad,
    RowVecReduce,
    Scalar,
    ScalarReduce,
    TileLoad,
    TileStore,
)
from quack.epilogue.frontend import F2, gemm_epilogue, pack, unpack
from quack.gemm_config import GemmConfig, cta_tile_shape_m
import math
import torch
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from quack.epilogue.library import (
    dact_mod,
    dgated_mod,
    linear_act_mod,
    norm_act_mod,
    sq_reduce_mod,
)
from quack.epilogue.head_rmsnorm import HeadRstd  # noqa: F401
from quack.epilogue.scaled_exp import LOG2E, scaled_exp_epi
from quack.epilogue.rotary import (
    make_interleaved_inv_freq,
    make_mrope_inv_freq,
    make_xpos_log_scale,
    mrope_posfreq_epi,
    rope_posfreq_bias_epi,
    rope_posfreq_epi,
    rope_posfreq_scaled_epi,
    rope_table_epi,
    rope_table_ldg_epi,
    rotary_cos_sin_load,
    xpos_posfreq_epi,
)
from quack.activation import (
    dgelu_tanh_approx,
    dsituglu,
    dsituglu_tanh,
    dswiglu,
    dswiglu_dsv4_tanh,
    dswiglu_oai_tanh,
    gelu_tanh_approx,
    swiglu,
    swiglu_dsv4,
    swiglu_dsv4_tanh,
)
from quack.epilogue.library import (
    amax_epi,
    dgelu_dbias_mod,
    dgelu_mod,
    dswiglu_dpreact_mod,
    dswiglu_dsv4_moe_mod,
    dswiglu_mod,
    dswiglu_moe_mod,
    dswiglu_norm_mod,
    dswiglu_oai_moe_mod,
    make_dgated_moe_mod,
    linear,
    lse_partial_epi,
    norm_gelu,
    norm_swiglu_mod,
    head_rmsnorm_epi,
    qk_rope_epi,
    qk_rope_ldg_epi,
    qknorm_epi,
    relu_mod,
    relu_sq_mod,
    residual_epi,
    rms_bwd_apply_epi,
    rms_bwd_apply_last_epi,
    rms_bwd_entry_epi,
    rms_bwd_partial_epi,
    rms_fused,
    rms_partial_epi,
    rope_epi,
    rstd_swiglu_epi,
    scaled_mm,
    scaled_residual,
    swiglu_mod,
)

from quack.cute_dsl_utils import get_compile_target_capacity, get_device_capacity

# SM120 has no TMA multicast, so its GEMM takes only 1x1 clusters. QUACK_ARCH-aware: the
# H100 CI leg with QUACK_ARCH=120 builds the SM120 kernel too.
_SM120 = torch.cuda.is_available() and get_device_capacity(torch.device("cuda"))[0] == 12
_tile = partial(GemmConfig, cluster_m=1, pingpong=False, is_dynamic_persistent=False)
_CLUSTER_M = 1 if _SM120 else 2  # cluster_M for these tests: 2, or 1 on SM120
_needs_multicast = pytest.mark.skipif(_SM120, reason="SM120 has no TMA multicast (1x1 clusters)")


def _rel_check(out, ref, name, tol=2e-2):
    err = (out.float() - ref).abs().max().item()
    scale = ref.abs().max().item()
    assert err < tol * scale + 1e-2, f"{name}: err {err} vs scale {scale}"


def test_rowwise_fp8_scaled_mm():
    # M == N so the scale axes must come from the epilogue, not shape inference.
    m = n = 256
    k = 512
    torch.manual_seed(0)
    a = (torch.randn(m, k, device="cuda") / math.sqrt(k)).to(torch.float8_e4m3fn)
    w = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
    sa = torch.rand(m, device="cuda") + 0.5
    sb = torch.rand(n, device="cuda") + 0.5

    # Dequantize the actual FP8 operands before the reference matmul.
    ref = (a.float() * sa[:, None]) @ (w.float() * sb[:, None]).T
    for sa_arg, sb_arg in ((sa, sb), (sa[None, :], sb[None, :])):
        out = scaled_mm(a, w.T, sa=sa_arg, sb=sb_arg, out_dtype=torch.bfloat16, tuned=False)
        torch.testing.assert_close(out["D"], ref.bfloat16(), atol=1e-3, rtol=8e-3)
    out_c = torch.compile(
        lambda x, wt, s_a, s_b: scaled_mm(
            x, wt, sa=s_a, sb=s_b, out_dtype=torch.bfloat16, tuned=False
        )["D"],
        fullgraph=True,
    )(a, w.T, sa, sb)
    torch.testing.assert_close(out_c, ref.bfloat16(), atol=1e-3, rtol=8e-3)


def _cache_config_epi_fn(acc):
    return {"D": acc, "stat": acc}


_cache_add_mod = gemm_epilogue(reduces={"stat": ColVecReduce("stat")})(_cache_config_epi_fn)
_cache_max_mod = gemm_epilogue(reduces={"stat": ColVecReduce("stat", combine="max")})(
    _cache_config_epi_fn
)


def test_compile_calls_a_sink_mod_bound_in_the_callers_module():
    """``torch.compile`` of a function that lives in the module of the sink mod it calls
    (``_cache_add_mod`` here: bound under a name that is not its fn's, so the mod's import
    name is found by searching this module's globals). A sink fixes the config while the
    call is traced, which leaves one of Dynamo's trace constants in those same globals:
    the search must not run under the trace, where reading them back raised
    ``NameError: name 'default_config' is not defined``."""
    torch.manual_seed(0)
    m, n, k = 96, 256, 128
    a = (torch.randn(m, k, device="cuda") / math.sqrt(k)).bfloat16()
    b = torch.randn(k, n, device="cuda").bfloat16()
    fn = lambda x, y: tuple(_cache_add_mod(x, y, tuned=False)[key] for key in ("D", "stat"))  # noqa: E731
    assert _cache_add_mod._module_locator() == (__name__, "_cache_add_mod")
    d_c, stat_c = torch.compile(fn, fullgraph=True)(a, b)
    d_e, stat_e = fn(a, b)
    ref = a.float() @ b.float()
    assert torch.equal(d_c, d_e)
    torch.testing.assert_close(stat_c, stat_e, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(d_c.float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(stat_c, ref.sum(dim=-1), atol=5e-2, rtol=1e-2)


@cute.jit
def _trace_state_probe(x, doubled: bool):
    if cutlass.const_expr(doubled):
        x = x * 2
    return x


def test_semantic_key_is_independent_of_trace_state():
    """A function's fingerprint must not depend on whether this process has
    traced it yet. The DSL swaps a traced ``@cute.jit`` function for a
    rewritten one that starts at the ``def`` line, so ``inspect.getsource``
    stops returning the decorator lines: a mod built after the trace then had
    a different digest from one built before it. Seen as a kernel recompiled
    on the second run of a warm cache, and as a digest mismatch when an
    async-compile worker rebuilt a mod it had already traced a helper of."""
    import inspect

    from quack.gemm_runtime.identity import function_semantic_key
    from quack.testing.trace import run_traced

    first_line = lambda: inspect.unwrap(_trace_state_probe).__code__.co_firstlineno  # noqa: E731
    before, line_before = function_semantic_key(_trace_state_probe), first_line()
    run_traced(lambda: _trace_state_probe(Int32(3), True))
    if first_line() == line_before:
        pytest.skip("this DSL version does not swap in a rewritten function on trace")
    assert function_semantic_key(_trace_state_probe) == before


def _mul_by(k):
    def mul(x):
        return x * k

    return mul


def test_semantic_key_tells_sibling_closures_apart():
    """Two closures of one factory share a module and a qualname and differ
    in what they captured. A fn that uses two of them must change identity
    when either changes: the cycle guard used to go by name, so the second
    one was recorded as a back-reference and its capture never read."""
    from quack.gemm_runtime.identity import function_semantic_key

    def build(a, b):
        left, right = _mul_by(a), _mul_by(b)

        def epi(acc):
            return {"D": left(acc) + right(acc)}

        return epi

    assert function_semantic_key(build(2, 3)) != function_semantic_key(build(2, 5))
    assert function_semantic_key(build(2, 3)) == function_semantic_key(build(2, 3))


_TOOLCHAIN_DECORATOR_SRC = """
import functools, threading
_lock = threading.RLock()

def jit(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _lock:
            return fn(*args, **kwargs)
    return wrapper

def jit_default_lock(fn):
    @functools.wraps(fn)
    def wrapper(x, _lock=_lock, *, _kw_lock=_lock):
        with _lock:
            with _kw_lock:
                return fn(x)
    return wrapper

class JitCallable:
    def __init__(self, fn):
        self._lock = _lock
        functools.update_wrapper(self, fn)

    def __call__(self, *args, **kwargs):
        with self._lock:
            return self.__wrapped__(*args, **kwargs)

class JitNoUpdate:
    def __init__(self, fn):
        self._lock = _lock
        self.__wrapped__ = fn

    def __call__(self, *args, **kwargs):
        with self._lock:
            return self.__wrapped__(*args, **kwargs)
"""


def _scaled_by(k):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args):
            return fn(*args) * k

        return wrapper

    return decorate


class _ScaleInstance:
    def __init__(self, fn, k):
        self.k = k
        functools.update_wrapper(self, fn)

    def __call__(self, x):
        return self.__wrapped__(x) * self.k


def _plus_one(x):
    return x + 1


@dataclasses.dataclass
class _ScaleWhileCalled(contextlib.ContextDecorator):
    k: float

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _make_toolchain_decorators():
    ns = {"__name__": "cutlass._quack_semantic_key_probe"}
    exec(_TOOLCHAIN_DECORATOR_SRC, ns)
    return ns["jit"], ns["jit_default_lock"], ns["JitCallable"], ns["JitNoUpdate"]


def test_semantic_key_skips_toolchain_wrapper_state(tmp_path, monkeypatch):
    """Bare toolchain decorator wrappers (cute.jit, dsl_user_op, stacked
    toolchain wrappers, or callable toolchain wrapper classes) skip wrapper
    globals/closures/defaults (e.g. RLock) and hash only the unwrapped leaf's
    source. Sibling packages under symlinked nvidia_cutlass_dsl/dsl_packages/
    also match while prefix-colliding directories outside it fail closed."""
    import sys
    import types

    from quack.gemm_runtime.identity import function_semantic_key, semantic_value_key

    jit, jit_default_lock, JitCallable, JitNoUpdate = _make_toolchain_decorators()

    for deco in (jit, jit_default_lock, lambda f: jit(jit_default_lock(f))):
        assert function_semantic_key(deco(_plus_one))[0] == "function"
        assert function_semantic_key(deco(_plus_one)) == function_semantic_key(deco(_plus_one))
        assert deco(_plus_one)(1) == 2

    wrapped_callable = JitCallable(_plus_one)
    assert wrapped_callable(1) == 2
    assert semantic_value_key(wrapped_callable, set())[0] == "function"
    assert semantic_value_key(wrapped_callable, set()) == semantic_value_key(
        JitCallable(_plus_one), set()
    )

    ext_a, ext_b = {"__name__": "cutlass._probe_a"}, {"__name__": "cutlass._probe_b"}
    exec("def fn(x): return x", ext_a)
    exec("def fn(x): return x", ext_b)
    assert semantic_value_key(JitNoUpdate(ext_a["fn"]), set()) != semantic_value_key(
        JitNoUpdate(ext_b["fn"]), set()
    )

    # Sibling package under symlinked nvidia_cutlass_dsl/dsl_packages/ matches;
    # a prefix-similar sibling directory outside dsl_packages/ fails closed.
    real_root = tmp_path / "real" / "nvidia_cutlass_dsl" / "dsl_packages"
    fake_cutlass_init = real_root / "cutlass" / "__init__.py"
    fake_sibling_file = real_root / "future_dsl_pkg" / "deco.py"
    outside_file = tmp_path / "real" / "nvidia_cutlass_dsl" / "dsl_packages_other" / "deco.py"
    for path in (fake_cutlass_init, fake_sibling_file, outside_file):
        path.parent.mkdir(parents=True, exist_ok=True)
    fake_cutlass_init.write_text("")
    fake_sibling_file.write_text(_TOOLCHAIN_DECORATOR_SRC)
    outside_file.write_text(_TOOLCHAIN_DECORATOR_SRC)
    link_root = tmp_path / "link_dsl"
    link_root.symlink_to(tmp_path / "real" / "nvidia_cutlass_dsl")

    sibling_ns = {"__name__": "future_dsl_pkg.deco", "__file__": str(fake_sibling_file)}
    exec(compile(_TOOLCHAIN_DECORATOR_SRC, str(fake_sibling_file), "exec"), sibling_ns)
    outside_ns = {"__name__": "outside_pkg.deco", "__file__": str(outside_file)}
    exec(compile(_TOOLCHAIN_DECORATOR_SRC, str(outside_file), "exec"), outside_ns)

    fake_cutlass_mod = types.ModuleType("cutlass")
    fake_cutlass_mod.__file__ = str(link_root / "dsl_packages" / "cutlass" / "__init__.py")
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "cutlass", fake_cutlass_mod)
        assert function_semantic_key(sibling_ns["jit"](_plus_one))[0] == "function"
        with pytest.raises(TypeError, match="no fail-closed semantic key"):
            function_semantic_key(outside_ns["jit"](_plus_one))


def test_semantic_key_rejects_custom_wrappers_and_keys_receivers():
    """Custom decorator wrappers (@functools.wraps, ContextDecorator,
    @lru_cache, non-toolchain callable instances), wrapped bound methods, and
    malformed __wrapped__ cycles fail closed, while plain bound methods with
    keyable receivers and C-builtin bound methods preserve receiver identity."""
    from cutlass.cute.runtime import from_dlpack

    from quack.gemm_runtime.identity import function_semantic_key, semantic_value_key

    jit, _, JitCallable, _ = _make_toolchain_decorators()

    @dataclasses.dataclass
    class _DataclassWrap:
        k: float

        def __call__(self, x):
            return self.__wrapped__(x) * self.k

    @functools.lru_cache(maxsize=None)
    def _cached(x):
        return x + 1

    # Custom decorators (including above or below @cute.jit, above externs),
    # non-DSL library decorators (torch.no_grad/enable_grad), ContextDecorator,
    # @lru_cache, and non-toolchain callable wrappers all fail closed.
    for bad in (
        _scaled_by(2.0)(_plus_one),
        _scaled_by(2.0)(jit(_plus_one)),
        jit(_scaled_by(2.0)(_plus_one)),
        _scaled_by(2.0)(from_dlpack),
        torch.no_grad()(_plus_one),
        torch.enable_grad()(_plus_one),
        _ScaleWhileCalled(2.0)(_plus_one),
        _ScaleWhileCalled(2.0)(jit(_plus_one)),
        _ScaleInstance(_plus_one, 2.0),
        functools.update_wrapper(_DataclassWrap(2.0), _plus_one),
        _cached,
    ):
        with pytest.raises(TypeError, match="no fail-closed semantic key"):
            semantic_value_key(bad, set())

    # Stateful callable instances in extern packages (e.g. torch.nn.Module)
    # fail closed both directly and as leaves under a DSL wrapper.
    for bad_callable in (torch.nn.LeakyReLU(0.1), JitCallable(torch.nn.LeakyReLU(0.1))):
        with pytest.raises(TypeError, match="cannot fingerprint epilogue callable"):
            function_semantic_key(bad_callable)

    # Open PEP 420 namespaces like `nvidia` are not blanket-extern.
    nv_factory = {"__name__": "nvidia.downstream_probe"}
    exec("def make(k):\n    def f(x): return x * k\n    return f\n", nv_factory)
    assert function_semantic_key(nv_factory["make"](2.0)) != function_semantic_key(
        nv_factory["make"](3.0)
    )

    # Malformed __wrapped__ cycles fail closed.
    def _cyc_a(x):
        return x

    def _cyc_b(x):
        return x

    _cyc_a.__wrapped__ = _cyc_b
    _cyc_b.__wrapped__ = _cyc_a
    with pytest.raises(TypeError, match="cyclic __wrapped__"):
        function_semantic_key(_cyc_a)

    # Plain bound methods key their receiver fail-closed; wrapped bound methods
    # (both wrap-after-bind and bind-after-decoration) fail closed; C-builtin
    # bound methods distinguish receivers; a stray __self__ on a plain function
    # does not recurse infinitely.
    @dataclasses.dataclass
    class _Op:
        k: float

        def f(self, x):
            return self.k * x

        @jit
        def jit_f(self, x):
            return self.k * x

    class _UnkeyableOp:
        def __init__(self, k):
            self.k = k

        def f(self, x):
            return self.k * x

    assert function_semantic_key(_Op(2.0).f) != function_semantic_key(_Op(3.0).f)
    assert function_semantic_key(_Op(2.0).f) == function_semantic_key(_Op(2.0).f)
    assert semantic_value_key(_Op(2.0).f, set()) != semantic_value_key(_Op(3.0).f, set())
    with pytest.raises(TypeError, match="no fail-closed semantic key"):
        function_semantic_key(_UnkeyableOp(2.0).f)

    for bad_wrapped in (
        _Op(2.0).jit_f,
        jit(_Op(2.0).f),
        JitCallable(_Op(2.0).f),
        jit((2).__mul__),
        JitCallable((2).__mul__),
        JitCallable({1: 2}.get),
    ):
        with pytest.raises(TypeError, match="no fail-closed semantic key"):
            semantic_value_key(bad_wrapped, set())
        with pytest.raises(TypeError, match="no fail-closed semantic key"):
            function_semantic_key(bad_wrapped)

    # A plain function carrying a non-module __self__ attribute fails closed
    # instead of silently ignoring __self__ or recursing infinitely.
    def _make_stray_self(k):
        def f(x):
            return x * f.__self__

        f.__self__ = k
        return f

    assert _make_stray_self(2)(4) == 8 and _make_stray_self(3)(4) == 12
    with pytest.raises(TypeError, match="no fail-closed semantic key"):
        function_semantic_key(_make_stray_self(2))
    with pytest.raises(TypeError, match="no fail-closed semantic key"):
        semantic_value_key(_make_stray_self(2), set())

    assert semantic_value_key((2).__mul__, set()) != semantic_value_key((3).__mul__, set())
    assert semantic_value_key({1: 2}.get, set()) != semantic_value_key({1: 3}.get, set())


def test_semantic_key_graph_invariants():
    """Recursive helpers stay disambiguated and order-invariant, unscanned
    toolchain leaves do not suppress sibling scans, strong-ref memo prevents
    address reuse, bytecode fallback distinguishes calling conventions, and
    shared DAGs stay compact."""
    from quack.gemm_runtime.identity import function_semantic_key, semantic_value_key

    _, _, JitCallable, _ = _make_toolchain_decorators()

    # Unscanned leaf under a toolchain wrapper must not suppress sibling scans.
    def _make_shared_leaf(k):
        def b_plain(x):
            return x * k

        a_decorated = JitCallable(b_plain)

        def epilogue(x):
            return a_decorated(x) + b_plain(x)

        return epilogue

    assert function_semantic_key(_make_shared_leaf(2.0)) != function_semantic_key(
        _make_shared_leaf(3.0)
    )

    # Fallback bytecode fingerprint distinguishes calling conventions (*x vs x).
    ns1, ns2 = {}, {}
    exec("def f(x): return len(x)", ns1)
    exec("def f(*x): return len(x)", ns2)
    assert function_semantic_key(ns1["f"]) != function_semantic_key(ns2["f"])

    # Strong refs in _memo prevent address reuse on temporary closures.
    class _TempClosureFactor:
        def __init__(self, k):
            self.k = k

        def __quack_semantic_key__(self):
            k = self.k
            return lambda x: x * k

    assert semantic_value_key(
        (_TempClosureFactor(2), _TempClosureFactor(3)), set()
    ) != semantic_value_key((_TempClosureFactor(2), _TempClosureFactor(7)), set())

    # Recursive helpers (like exp2) work cleanly, mutually recursive dicts are
    # insertion-order invariant, and same-qualname recursive graphs don't alias.
    def _mut_f(x):
        return _mut_g(x)

    def _mut_g(x):
        return _mut_f(x)

    assert semantic_value_key({"f": _mut_f, "g": _mut_g}, set()) == semantic_value_key(
        {"g": _mut_g, "f": _mut_f}, set()
    )

    def _make_rec_node(k):
        succ = [None]

        def f(n):
            return k if n == 0 else succ[0](n - 1)

        return f, succ

    a1, sa1 = _make_rec_node(2)
    b1, sb1 = _make_rec_node(3)
    sa1[0], sb1[0] = b1, a1  # A -> B -> A

    a2, sa2 = _make_rec_node(2)
    b2, sb2 = _make_rec_node(3)
    sa2[0], sb2[0] = b2, b2  # A -> B -> B

    assert a1(2) == 2 and a2(2) == 3
    assert function_semantic_key(a1) != function_semantic_key(a2)

    @dataclasses.dataclass
    class _Node:
        left: object
        right: object

    cyc_node = _Node(None, None)
    cyc_node.left = cyc_node
    assert semantic_value_key(cyc_node, set())[0] == "dataclass"

    # Shared dependency DAGs (functions and dataclasses) stay fast and compact.
    def _build_diamond(k, depth=20):
        fn = lambda x: x * k  # noqa: E731
        for _ in range(depth):
            a = b = fn

            def layer(x, _a=a, _b=b):
                return _a(x) if x > 0 else _b(x)

            fn = layer
        return fn

    k2 = function_semantic_key(_build_diamond(2.0))
    k3 = function_semantic_key(_build_diamond(3.0))
    assert k2 != k3 and len(repr(k2)) < 512

    def _build_dc_diamond(val, depth=20):
        node = _Node(val, val)
        for _ in range(depth):
            node = _Node(node, node)
        return node

    dc2 = semantic_value_key(_build_dc_diamond(2), set())
    dc3 = semantic_value_key(_build_dc_diamond(3), set())
    assert dc2 != dc3 and len(repr(dc2)) < 512


def test_semantic_key_reads_installed_user_code(tmp_path, monkeypatch):
    """A downstream package installed in site-packages is user code: two
    closures of its epilogue factory are two epilogues. Installed code used
    to be fingerprinted by name alone, which is right only for the toolchain
    (cutlass, torch, ...) and the standard library."""
    import importlib
    import sys

    from cutlass.cute.runtime import from_dlpack

    from quack.gemm_runtime.identity import function_semantic_key

    pkg = tmp_path / "site-packages" / "quack_downstream_probe"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        "def make_scale(s):\n    def epi(acc):\n        return {'D': acc * s}\n    return epi\n"
    )
    monkeypatch.syspath_prepend(str(pkg.parent))
    probe = importlib.import_module("quack_downstream_probe")
    monkeypatch.setitem(sys.modules, "quack_downstream_probe", probe)  # removed again at teardown
    assert function_semantic_key(probe.make_scale(0.5)) != function_semantic_key(
        probe.make_scale(2.0)
    )
    assert function_semantic_key(from_dlpack)[0] == "extern_function"


def test_epi_mod_sink_order_is_identity():
    """Sinks are minted into the kernel's EpilogueArguments in declaration
    order, so two mods that differ only in that order are two kernels with
    different launch ABIs. The digest used to sort them."""

    def fn(acc):
        return {"D": acc, "lo": acc, "hi": acc}

    lo, hi = ColVecReduce("lo"), ColVecReduce("hi", combine="max")
    ab = gemm_epilogue(reduces={"lo": lo, "hi": hi})(fn)
    ba = gemm_epilogue(reduces={"hi": hi, "lo": lo})(fn)
    assert ab.semantic_digest != ba.semantic_digest
    assert ab.semantic_digest == gemm_epilogue(reduces={"lo": lo, "hi": hi})(fn).semantic_digest


def test_epi_mod_identity_is_its_content():
    """Static op config changes a mod's identity; a by-value copy keeps it.
    The jit cache's disk key sees the digest and not the object, so a copy
    in another process asks for, and mints, the same kernel."""
    import cloudpickle

    from quack.cache.jit import _key_to_hash
    from quack.rounding import RoundingMode

    assert _cache_add_mod.semantic_digest != _cache_max_mod.semantic_digest
    # trailing (): arg_forms; trailing False: add_to_output
    mint_key = ((), 10, False, (), RoundingMode.RN, (), False)
    copy = cloudpickle.loads(cloudpickle.dumps(_cache_add_mod))
    assert copy is not _cache_add_mod and copy.semantic_digest == _cache_add_mod.semantic_digest
    # equal by content, so the in-memory jit cache (keyed by the arguments)
    # holds one entry and one mod per digest however often a mod is rebuilt
    assert copy == _cache_add_mod != _cache_max_mod
    assert {(_cache_add_mod, mint_key): "kernel"}[(copy, mint_key)] == "kernel"

    def key(mod):  # shaped like _compile_gemm_epi's: (epi_mod, mint_key) first
        return _key_to_hash(("_compile_gemm_epi", (mod, mint_key), (128, 128)))

    assert key(copy) == key(_cache_add_mod) != key(_cache_max_mod)
    cls = copy._mint(*mint_key)
    assert cls._epi_mod_class_semantic_key == (_cache_add_mod.semantic_digest, mint_key)


def test_epi_mod_ships_by_value_after_eager_call():
    """An eager call leaves compiled launch plans in the mod's process-local
    caches. They hold tvm-ffi functions, which do not pickle, so the copy an
    async-compile worker receives must drop them: with one left in, the pool
    refused the mod's next cold kernel and it compiled in-process."""
    import cloudpickle

    def build():
        @gemm_epilogue()
        def local_scaled(acc, alpha):
            return {"D": acc * alpha}

        return local_scaled

    mod = build()
    torch.manual_seed(31)
    m, n, k = 256, 384, 512
    A = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) / math.sqrt(k) * 4
    # Populate this instance's caches. The digest-keyed autotuner can hold an
    # equal mod from an earlier async attempt and cache the plan on that one.
    out = mod(A, B, alpha=2.0, tuned=False)["D"]
    _rel_check(out, 2.0 * (A.float() @ B.float()), "eager")
    assert mod._plan_cache and mod._call_cache, "precondition: the eager call cached its plan"

    shipped = cloudpickle.loads(cloudpickle.dumps(mod))  # what the pool sends a worker
    assert shipped.semantic_digest == mod.semantic_digest
    assert not any(getattr(shipped, name) for name in mod._PROCESS_LOCAL_CACHES)
    assert mod._plan_cache and mod._call_cache, "the submitter keeps its own caches"


def test_epi_scalar_fixed_abi():
    f32 = Scalar("scale")
    assert f32.host_arg_key(1.5) == ("immediate", Float32)
    x = torch.ones(1, device="cuda", dtype=torch.float32)
    assert f32.host_arg_key(x) == ("pointer", Float32)
    with pytest.raises(TypeError, match="must have dtype"):
        f32.host_arg_key(x.half())
    with pytest.raises(ValueError, match="exactly one"):
        f32.host_arg_key(torch.ones(2, device="cuda", dtype=torch.float32))
    seed = Scalar("seed", dtype=Int32)
    assert seed.host_arg_key(torch.ones(1, device="cuda", dtype=torch.int32)) == (
        "pointer",
        Int32,
    )


def test_epi_mode_validates_shapes_without_inference():
    A = torch.empty((1, 8, 8), device="cuda", dtype=torch.bfloat16)
    B = torch.empty((1, 16, 8), device="cuda", dtype=torch.bfloat16)
    D = torch.empty((1, 8, 16), device="cuda", dtype=torch.bfloat16)
    half_aux = torch.empty((1, 8, 8), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must have shape"):
        relu_mod(A, B.mT, out={"D": D, "postact": half_aux}, config=_tile(tile_m=8, tile_n=8))

    B_odd = torch.empty((1, 15, 8), device="cuda", dtype=torch.bfloat16)
    odd_aux = torch.empty((1, 8, 7), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="even GEMM N"):
        swiglu_mod(
            A, B_odd.mT, out={"postact": odd_aux}, config=_tile(tile_m=8, tile_n=8), store_d=False
        )

    semaphore = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="requires is_dynamic_persistent"):
        relu_mod._gemm(
            A,
            B.mT,
            D,
            config=_tile(tile_m=8, tile_n=8),
            tile_count_semaphore=semaphore,
            epi_args={"postact": torch.empty_like(D)},
        )


@pytest.mark.parametrize("batched", [True, False])
def test_epi_mod_norm_gelu(batched):
    device = "cuda"
    torch.random.manual_seed(0)
    l, m, n, k = 2, 512, 1024, 736
    shape_a = (l, m, k) if batched else (m, k)
    shape_b = (l, n, k) if batched else (n, k)
    shape_d = (l, m, n) if batched else (m, n)
    A = torch.randn(shape_a, device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn(shape_b, device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty(shape_d, device=device, dtype=torch.bfloat16)
    postact = torch.empty(shape_d, device=device, dtype=torch.bfloat16)
    # Dense calls take (l, dim) broadcast vectors; l == 1 for the unbatched case.
    rstd = torch.rand((l if batched else 1, m), device=device, dtype=torch.float32) + 0.5
    weight = torch.randn((l if batched else 1, n), device=device, dtype=torch.float32)

    norm_gelu(
        A,
        B.mT,
        out={"D": D, "postact": postact},
        config=_tile(tile_m=128, tile_n=256, cluster_m=_CLUSTER_M),
        rstd=rstd,
        weight=weight,
    )

    x_ref = torch.einsum("...mk,...nk->...mn", A.float(), B.float())
    rstd_b = rstd.unsqueeze(-1) if batched else rstd[0].unsqueeze(-1)
    weight_b = weight.unsqueeze(-2) if batched else weight[0]
    x_ref = x_ref * rstd_b * weight_b
    _rel_check(D, x_ref, "D")
    _rel_check(postact, torch.nn.functional.gelu(x_ref, approximate="tanh"), "postact")

    # Cross-check against the hand-written GemmNormAct mixin: same math, same
    # config — outputs must agree to the same tolerance as vs the reference.
    if batched:
        D2 = torch.empty_like(D)
        postact2 = torch.empty_like(postact)
        norm_act_mod("gelu_tanh_approx", gated=False)(
            A,
            B.mT,
            out={"D": D2, "mAuxOut": postact2},
            config=_tile(tile_m=128, tile_n=256, cluster_m=_CLUSTER_M),
            mRowVecBroadcast=weight,
            mColVecBroadcast=rstd,
        )
        _rel_check(D, D2.float(), "D vs handwritten", tol=1e-3)
        _rel_check(postact, postact2.float(), "postact vs handwritten", tol=1e-3)


# Module-level probe used ONLY by test_epi_mod_async_compile: its digest (and
# so its jit-cache sha) must not collide with any other test's keys, so the
# test can assert its compiles went through the pool it is watching.
@gemm_epilogue()
def async_probe_epi(acc, alpha):
    return {"D": acc * alpha}


def test_epi_mod_compile_key_has_one_spelling(monkeypatch):
    """``rounding_mode`` reaches EpiMod._gemm as the enum from eager callers
    and as a plain int from the torch custom op: one kernel, so one disk key
    (the same check as test_gemm_compile_key_has_one_spelling, for the
    epilogue compile path)."""
    import quack.gemm_runtime.host as host
    from quack.cache.jit import _key_to_hash
    from quack.rounding import RoundingMode

    class _Seen(Exception):
        pass

    keys = []

    def spy(*args, **kwargs):
        keys.append(_key_to_hash(("_compile_gemm_epi", args, tuple(sorted(kwargs.items())))))
        raise _Seen  # the key is all we need: no compile, no launch

    monkeypatch.setattr(host, "_compile_gemm_epi", spy)
    A = torch.randn(1, 256, 256, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(1, 256, 256, device="cuda", dtype=torch.bfloat16)
    D = torch.empty(1, 256, 256, device="cuda", dtype=torch.bfloat16)
    for mode in (RoundingMode.RN, 0):
        monkeypatch.setattr(async_probe_epi, "_plan_cache", {})
        monkeypatch.setattr(async_probe_epi, "_call_cache", {})
        with pytest.raises(_Seen):
            async_probe_epi(
                A,
                B.mT,
                out={"D": D},
                config=_tile(tile_m=128, tile_n=128),
                rounding_mode=mode,
                alpha=2.0,
            )
    assert keys[0] == keys[1]


def test_epi_mod_async_compile(through_pool):
    """Async-compile pool end-to-end for minted epilogue kernels: a
    module-level mod and one made inside a function both reach the worker by
    value (cloudpickle). Fails if the pool was bypassed (no submission) or
    a kernel compiled in-process (see ``through_pool``)."""
    import cloudpickle  # noqa: F401

    device = "cuda"
    torch.random.manual_seed(25)

    def build(shift):
        @gemm_epilogue()
        def local_probe(acc, alpha):
            return {"D": acc * alpha + shift}

        return local_probe

    l, m, n, k = 1, 256, 384, 512
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    ref = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    cases = [
        ("module-level", async_probe_epi, dict(alpha=2.0), 2.0 * ref),
        ("function-local", build(0.25), dict(alpha=3.0), 3.0 * ref + 0.25),
    ]
    for label, mod, eargs, expected in cases:
        D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
        _, compiled = through_pool(
            lambda: mod(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=128), **eargs)
        )
        assert compiled == 1, f"{label}: the compile did not go through the pool"
        _rel_check(D, expected, label)


@pytest.mark.long_running  # ~5 s: starts a fresh interpreter
def test_library_mods_ship_to_a_fresh_process(tmp_path):
    """The epilogues of quack.epilogue.{library,rotary,scaled_exp}, a few
    factory products and four transforms survive the trip to an async-compile
    worker: pickled by value here, unpickled in a fresh process, and able to
    mint their classes there. It checks that a mod ships and mints, not that
    the worker traces the same math. A library mod that holds something
    unpicklable would otherwise show up only as an in-process compile, on
    the one arch whose tests use it."""
    import subprocess
    import sys
    import textwrap

    import cloudpickle

    from quack.epilogue import library, rotary, scaled_exp
    from quack.epilogue.frontend import EpiMod
    from quack.linear_cross_entropy import _lce_dw_scale, _lce_dx_scale
    from quack.operand_transform import dropout_a
    from quack.operand_transform.formats import W4_FORMATS
    from quack.rounding import RoundingMode

    epi_mods = {
        f"{module.__name__}.{name}": value
        for module in (library, rotary, scaled_exp)
        for name, value in vars(module).items()
        if isinstance(value, EpiMod)
    }
    epi_mods["linear_act_mod"] = library.linear_act_mod("gelu_tanh_approx", gated=False)
    epi_mods["dact_mod"] = library.dact_mod("relu", has_reduce=True)
    epi_mods["sq_reduce_mod"] = library.sq_reduce_mod(has_aux=True)
    epi_mods["gated_quant_mod"] = library.gated_quant_mod("geglu")
    transforms = [_lce_dx_scale, _lce_dw_scale, dropout_a(0.3), W4_FORMATS["qtip2s"]]

    mint_key = ((), 10, False, (), RoundingMode.RN, (), False)
    digests = [mod.semantic_digest for mod in (*epi_mods.values(), *transforms)]
    shipped = tmp_path / "shipped.pkl"
    # exactly how the pool serializes a compile request's arguments
    shipped.write_bytes(cloudpickle.dumps((epi_mods, transforms, mint_key, digests)))
    child = textwrap.dedent(
        """
        import pickle, sys

        epi_mods, transforms, mint_key, digests = pickle.load(open(sys.argv[1], "rb"))
        assert [m.semantic_digest for m in (*epi_mods.values(), *transforms)] == digests
        for name, mod in epi_mods.items():
            cls = mod._mint(*mint_key)  # what _compile_gemm_epi does with (epi_mod, mint_key)
            assert cls._epi_mod_class_semantic_key == (mod.semantic_digest, mint_key), name
        print("received", len(epi_mods), "epilogues", len(transforms), "transforms")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", child, str(shipped)], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"received {len(epi_mods)} epilogues {len(transforms)} transforms" in result.stdout


def test_epi_mod_factory_local():
    """An EpiMod never bound to a module global (factory-local, closure-
    carrying) must still plan/compile, and under --async-compile the pool
    ships it by value (cloudpickle)."""
    device = "cuda"
    torch.random.manual_seed(24)

    def build(beta):
        @gemm_epilogue()
        def scale_shift(acc, alpha):
            return {"D": acc * alpha + beta}

        return scale_shift

    l, m, n, k = 1, 384, 512, 512
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    build(1.5)(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=256), alpha=2.0)
    ref = 2.0 * torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + 1.5
    _rel_check(D, ref, "D")
    # Same factory, different closure value: distinct digest, distinct kernel.
    D2 = torch.empty_like(D)
    build(-4.0)(A, B.mT, out={"D": D2}, config=_tile(tile_m=128, tile_n=256), alpha=2.0)
    _rel_check(D2, ref - 5.5, "D (different closure)")


def test_epi_mod_add_to_output():
    """add_to_output mints the D TMA atom as reduce-add (cp.reduce.async.bulk):
    D += result with no C operand and no C load. For an f32 D the memory-side
    add and a host f32 add of the same two values are the same single RN add,
    so the check is bitwise. Also pins: warm-path replay keeps accumulating,
    the plain-store mint is a DIFFERENT kernel (flag in the mint key), and the
    C-operand contradiction is rejected."""
    device = "cuda"
    torch.random.manual_seed(7)
    m, n, k = 384, 512, 512

    @gemm_epilogue()
    def _ident_ao(acc):
        return {"D": acc}

    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    delta = torch.empty((m, n), device=device, dtype=torch.float32)
    _ident_ao(A, B.mT, out={"D": delta}, config=_tile(tile_m=128, tile_n=256))  # plain-store mint
    D0 = torch.randn((m, n), device=device, dtype=torch.float32)
    D = D0.clone()
    _ident_ao(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=256), add_to_output=True)
    assert torch.equal(D, D0 + delta), "reduce-add store not bitwise vs host f32 add"
    _ident_ao(
        A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=256), add_to_output=True
    )  # warm-path replay
    assert torch.equal(D, D0 + delta + delta), "warm add_to_output replay broke accumulation"
    C = torch.zeros((m, n), device=device, dtype=torch.float32)
    with pytest.raises(ValueError, match="no C operand"):
        _ident_ao(
            A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=256), add_to_output=True, c=C
        )
    # eager __call__ surface: accumulator must be caller-provided
    D2 = D0.clone()
    out = _ident_ao(A, B.mT, out={"D": D2}, add_to_output=True, tuned=False)
    assert torch.equal(out["D"], D0 + delta)
    with pytest.raises(ValueError, match="out="):
        _ident_ao(A, B.mT, add_to_output=True, tuned=False)


@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_epi_mod_scalar_and_c(alpha):
    device = "cuda"
    torch.random.manual_seed(1)
    l, m, n, k = 2, 512, 768, 512
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    C = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)

    scaled_residual(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=192), alpha=alpha, c=C)

    ref = alpha * torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + C.float()
    _rel_check(D, ref, "D")


def test_epi_mod_linear():
    """Default linear epilogue: alpha*acc + beta*C + rowvec + colvec."""
    device = "cuda"
    torch.random.manual_seed(2)
    l, m, n, k = 2, 384, 512, 736
    alpha, beta = 1.5, 0.5
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    C = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    bias_n = torch.randn((l, n), device=device, dtype=torch.float32)
    bias_m = torch.randn((l, m), device=device, dtype=torch.float32)

    linear(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=192),
        alpha=alpha,
        beta=beta,
        bias=bias_n,
        col_bias=bias_m,
        c=C,
    )

    ref = alpha * torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + beta * C.float()
    ref = ref + bias_n.unsqueeze(-2) + bias_m.unsqueeze(-1)
    _rel_check(D, ref, "D")


def test_epi_mod_act_factory():
    """Two mods minted from one factory body must not share cache identity."""
    device = "cuda"
    torch.random.manual_seed(3)
    l, m, n, k = 1, 512, 768, 512
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    assert relu_mod._ident != relu_sq_mod._ident, "closure salt failed: idents collide"
    ref = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    for mod, act_ref in ((relu_mod, torch.relu), (relu_sq_mod, lambda x: torch.relu(x) ** 2)):
        D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
        postact = torch.empty_like(D)
        mod(A, B.mT, out={"D": D, "postact": postact}, config=_tile(tile_m=128, tile_n=192))
        _rel_check(D, ref, "D")
        _rel_check(postact, act_ref(ref), "postact")


def test_epi_mod_dact():
    """GemmDAct as a mod, cross-checked against the hand-written kernel."""
    device = "cuda"
    torch.random.manual_seed(4)
    l, m, n, k = 2, 512, 1024, 736
    dout = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    W = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    preact = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)
    dx = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    postact = torch.empty_like(dx)

    dgelu_mod(
        dout,
        W.mT,
        out={"D": dx, "postact": postact},
        config=_tile(tile_m=128, tile_n=256, cluster_m=_CLUSTER_M),
        preact=preact,
    )

    x = preact.float()
    g = torch.einsum("lmk,lnk->lmn", dout.float(), W.float())
    tanh_out = torch.nn.functional.gelu(x, approximate="tanh")
    xg = x.detach().requires_grad_()
    torch.nn.functional.gelu(xg, approximate="tanh").backward(g)
    _rel_check(dx, xg.grad, "dx")
    _rel_check(postact, tanh_out, "postact")

    dx2 = torch.empty_like(dx)
    postact2 = torch.empty_like(postact)
    dact_mod("gelu_tanh_approx")(
        dout,
        W.mT,
        out={"D": dx2, "mAuxOut": postact2},
        config=_tile(tile_m=128, tile_n=256, cluster_m=_CLUSTER_M),
        preact=preact,
    )
    _rel_check(dx, dx2.float(), "dx vs handwritten", tol=1e-3)
    _rel_check(postact, postact2.float(), "postact vs handwritten", tol=1e-3)


@pytest.mark.parametrize("m", [416, 512])  # 416: ragged last M tile (OOB rows are zero)
def test_epi_mod_dgelu_dbias(m):
    """dact + fused bias grad: dbias rowvec partials = per-M-tile column sums of dx.
    cluster_M=2 on purpose: partial slots are PER-CTA M tiles (half the config
    tile under the SM100 2-CTA MMA), which this test would silently miss at
    cluster_M=1."""
    device = "cuda"
    torch.random.manual_seed(4)
    l, n, k = 2, 1024, 736
    tile_M, tile_N, cluster_M = 128, 256, _CLUSTER_M
    cta_tile_M = cta_tile_shape_m(tile_M, cluster_M, torch.cuda.get_device_capability()[0])
    dout = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    W = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    preact = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)
    dx = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    postact = torch.empty_like(dx)
    m_tiles = (m + cta_tile_M - 1) // cta_tile_M
    dbias = torch.empty((l, m_tiles, n), device=device, dtype=torch.float32)

    dgelu_dbias_mod(
        dout,
        W.mT,
        out={"D": dx, "postact": postact},
        config=_tile(tile_m=tile_M, tile_n=tile_N, cluster_m=cluster_M),
        dbias=dbias,
        preact=preact,
    )

    x = preact.float()
    g = torch.einsum("lmk,lnk->lmn", dout.float(), W.float())
    xg = x.detach().requires_grad_()
    torch.nn.functional.gelu(xg, approximate="tanh").backward(g)
    _rel_check(dx, xg.grad, "dx")
    _rel_check(postact, torch.nn.functional.gelu(x, approximate="tanh"), "postact")
    dx_ref = xg.grad
    pad = m_tiles * cta_tile_M - m
    if pad:
        dx_ref = torch.nn.functional.pad(dx_ref, (0, 0, 0, pad))
    _rel_check(dbias, dx_ref.unflatten(-2, (m_tiles, cta_tile_M)).sum(dim=-2), "dbias", tol=1e-3)


@pytest.mark.parametrize("tile_N", [192, 256])
def test_epi_mod_rms_fused(tile_N):
    """GemmSqReduce as a mod (reduce output + aux + rowvec), cross-checked
    against the hand-written kernel."""
    device = "cuda"
    torch.random.manual_seed(5)
    l, m, n, k = 2, 512, 1536, 736
    tile_M, cluster_M, cluster_N = 128, 1, 1
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    weight = torch.randn((l, n), device=device, dtype=torch.float32)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    premult = torch.empty_like(D)
    n_tiles = (n + tile_N - 1) // tile_N
    sqsum = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)

    rms_fused(
        A,
        B.mT,
        out={"D": D, "premult": premult},
        config=_tile(tile_m=tile_M, tile_n=tile_N, cluster_m=cluster_M, cluster_n=cluster_N),
        weight=weight,
        sqsum=sqsum,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    pad = n_tiles * tile_N - n
    sq = torch.nn.functional.pad(x**2, (0, pad)) if pad else x**2
    sq_ref = sq.unflatten(-1, (n_tiles, tile_N)).sum(dim=-1)
    _rel_check(D, x * weight.unsqueeze(-2), "D")
    _rel_check(premult, x, "premult")
    _rel_check(sqsum, sq_ref, "sqsum", tol=1e-3)

    D2 = torch.empty_like(D)
    premult2 = torch.empty_like(premult)
    sqsum2 = torch.empty_like(sqsum)
    sq_reduce_mod(has_aux=True)(
        A,
        B.mT,
        out={"D": D2, "mAuxOut": premult2},
        config=_tile(tile_m=tile_M, tile_n=tile_N, cluster_m=cluster_M, cluster_n=cluster_N),
        mColVecReduce=sqsum2,
        mRowVecBroadcast=weight,
    )
    _rel_check(D, D2.float(), "D vs handwritten", tol=1e-3)
    _rel_check(premult, premult2.float(), "premult vs handwritten", tol=1e-3)
    _rel_check(sqsum, sqsum2, "sqsum vs handwritten", tol=1e-4)


# cluster_M=2 with tile_M=128 gives cta_tile_m=64 + 2-CTA on SM100, i.e. the
# (2, 2) epilogue warp shape. The half-N gated aux store used to corrupt warp 1's
# smem there (~27% of postact wrong); see TileStore._make_tiled_copy_r2s.
@pytest.mark.parametrize("cluster_M", [1, pytest.param(2, marks=_needs_multicast)])
def test_epi_mod_gated_swiglu(cluster_M):
    """GemmGated as a mod, cross-checked against the hand-written kernel."""
    device = "cuda"
    torch.random.manual_seed(6)
    l, m, N, k = 2, 512, 2048, 736
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, N, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    postact = torch.empty((l, m, N // 2), device=device, dtype=torch.bfloat16)

    swiglu_mod(
        A,
        B.mT,
        out={"postact": postact},
        config=_tile(tile_m=128, tile_n=256, cluster_m=cluster_M),
        store_d=False,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    gate, up = x[..., 0::2], x[..., 1::2]
    ref = torch.nn.functional.silu(gate) * up
    _rel_check(postact, ref, "postact")

    postact2 = torch.empty_like(postact)
    linear_act_mod("swiglu", gated=True)(
        A,
        B.mT,
        out={"mAuxOut": postact2},
        config=_tile(tile_m=128, tile_n=256, cluster_m=cluster_M),
        store_d=False,
    )
    _rel_check(postact, postact2.float(), "postact vs handwritten", tol=1e-3)


@pytest.mark.parametrize("cluster_M", [1, pytest.param(2, marks=_needs_multicast)])
def test_epi_mod_gated_operands_and_d(cluster_M):
    """Gated mod with rowvec (per-lane tuple), colvec (scalar), and D writeback."""
    device = "cuda"
    torch.random.manual_seed(7)
    l, m, N, k = 2, 384, 1536, 512
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, N, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty((l, m, N), device=device, dtype=torch.bfloat16)
    postact = torch.empty((l, m, N // 2), device=device, dtype=torch.bfloat16)
    rstd = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5
    bias = torch.randn((l, N), device=device, dtype=torch.float32)  # interleaved gate/up

    norm_swiglu_mod(
        A,
        B.mT,
        out={"D": D, "postact": postact},
        config=_tile(tile_m=128, tile_n=256, cluster_m=cluster_M),
        rstd=rstd,
        bias=bias,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    x = x * rstd.unsqueeze(-1) + bias.unsqueeze(-2)
    gate, up = x[..., 0::2], x[..., 1::2]
    _rel_check(postact, torch.nn.functional.silu(gate) * up, "postact")
    _rel_check(D, x, "D writeback")


@pytest.mark.parametrize("cluster_M", [1, pytest.param(2, marks=_needs_multicast)])
def test_epi_mod_gated_full_width_output(cluster_M):
    """A paired store keeps both lanes; a plain TileStore takes one scalar per pair."""

    # Reverse the eager test's output order to catch stores grouped by width.
    @gemm_epilogue(
        outputs=(TileStore("preact"), TileStore("postact", elems_per_acc=0.5)), mode="acc_pair"
    )
    def swiglu_preact_mod(acc):
        gate, up = unpack(acc)
        return {"D": acc * 2.0, "postact": swiglu(gate, up), "preact": acc}

    torch.manual_seed(6)
    l, m, n, k = 2, 512, 2048, 736
    A = torch.randn(l, m, k, dtype=torch.bfloat16, device="cuda") / math.sqrt(k) * 4
    B = torch.randn(l, n, k, dtype=torch.bfloat16, device="cuda") / math.sqrt(k) * 4
    D = A.new_empty((l, m, n))
    postact = A.new_empty((l, m, n // 2))
    # Only the half-width postact requires N-major storage.
    preact = A.new_empty((l, n, m)).mT
    swiglu_preact_mod(
        A,
        B.mT,
        out={"D": D, "postact": postact, "preact": preact},
        config=_tile(tile_m=128, tile_n=256, cluster_m=cluster_M),
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    gate, up = x[..., 0::2], x[..., 1::2]
    ref = torch.nn.functional.silu(gate) * up
    # D is 2 * acc, so a preact store that reused D's registers would not match
    assert torch.equal(D, preact * 2)
    _rel_check(preact, x, "preact")
    _rel_check(postact, ref, "postact")

    postact2 = torch.empty_like(postact)
    swiglu_mod(
        A,
        B.mT,
        out={"postact": postact2},
        config=_tile(tile_m=128, tile_n=256, cluster_m=cluster_M),
        store_d=False,
    )
    assert torch.equal(postact, postact2)


def _dswiglu_torch_ref(x, y, dout):
    xg = x.detach().requires_grad_()
    yg = y.detach().requires_grad_()
    out = torch.nn.functional.silu(xg) * yg
    out.backward(dout)
    return xg.grad, yg.grad, (torch.nn.functional.silu(x) * y)


def test_epi_mod_dgated():
    """GemmDGated as a mod, cross-checked against the hand-written kernel."""
    device = "cuda"
    torch.random.manual_seed(8)
    l, m, n, k = 2, 512, 1024, 736  # n = pair count; PreAct/Out are (l, m, 2n)
    dout_in = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    W = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    preact = torch.randn((l, m, 2 * n), device=device, dtype=torch.bfloat16)
    out_mod = torch.empty_like(preact)
    postact = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)

    dswiglu_mod(
        dout_in,
        W.mT,
        out={"D": out_mod, "postact": postact},
        config=_tile(tile_m=128, tile_n=256),
        preact=preact,
    )

    dout = torch.einsum("lmk,lnk->lmn", dout_in.float(), W.float())
    x, y = preact.float()[..., 0::2], preact.float()[..., 1::2]
    dx_ref, dy_ref, out_ref = _dswiglu_torch_ref(x, y, dout)
    _rel_check(out_mod[..., 0::2], dx_ref, "dx")
    _rel_check(out_mod[..., 1::2], dy_ref, "dy")
    _rel_check(postact, out_ref, "postact")

    out_hand = torch.empty_like(preact)
    postact_hand = torch.empty_like(postact)
    dgated_mod("swiglu", has_reduce=False)(
        dout_in,
        W.mT,
        out={"D": out_hand, "mAuxOut": postact_hand},
        config=_tile(tile_m=128, tile_n=256),
        preact=preact,
    )
    _rel_check(out_mod.float(), out_hand.float(), "D vs handwritten", tol=1e-3)
    _rel_check(postact, postact_hand.float(), "postact vs handwritten", tol=1e-3)


@pytest.mark.parametrize("tile_N", [192, 256])
def test_epi_mod_dgated_norm_reduce(tile_N):
    """Full dgated (colvec scale + reduce), cross-checked against hand-written."""
    device = "cuda"
    torch.random.manual_seed(9)
    l, m, n, k = 2, 384, 1536, 512
    tile_M = 128
    dout_in = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    W = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    preact = torch.randn((l, m, 2 * n), device=device, dtype=torch.bfloat16)
    rstd = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5
    out_mod = torch.empty_like(preact)
    postact = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = (n + tile_N - 1) // tile_N
    dsum = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)

    dswiglu_norm_mod(
        dout_in,
        W.mT,
        out={"D": out_mod, "postact": postact},
        config=_tile(tile_m=tile_M, tile_n=tile_N),
        rstd=rstd,
        dsum=dsum,
        preact=preact,
    )

    dout = torch.einsum("lmk,lnk->lmn", dout_in.float(), W.float())
    x, y = preact.float()[..., 0::2], preact.float()[..., 1::2]
    dx_ref, dy_ref, out_pre = _dswiglu_torch_ref(x, y, dout * rstd.unsqueeze(-1))
    _rel_check(out_mod[..., 0::2], dx_ref, "dx")
    _rel_check(out_mod[..., 1::2], dy_ref, "dy")
    _rel_check(postact, out_pre * rstd.unsqueeze(-1), "postact")
    prod = out_pre * dout
    pad = n_tiles * tile_N - n
    if pad:
        prod = torch.nn.functional.pad(prod, (0, pad))
    _rel_check(dsum, prod.unflatten(-1, (n_tiles, tile_N)).sum(dim=-1), "dsum", tol=1e-3)

    out_hand = torch.empty_like(preact)
    postact_hand = torch.empty_like(postact)
    dsum_hand = torch.empty_like(dsum)
    dgated_mod("swiglu", has_reduce=True)(
        dout_in,
        W.mT,
        out={"D": out_hand, "mAuxOut": postact_hand},
        config=_tile(tile_m=tile_M, tile_n=tile_N),
        mColVecBroadcast=rstd,
        mColVecReduce=dsum_hand,
        preact=preact,
    )
    _rel_check(out_mod.float(), out_hand.float(), "D vs handwritten", tol=1e-3)
    _rel_check(postact, postact_hand.float(), "postact vs handwritten", tol=1e-3)
    _rel_check(dsum, dsum_hand, "dsum vs handwritten", tol=1e-4)


def _dgated_moe_torch_ref(x, y, dout_scaled, activation):
    """(dx, dy, unscaled postact) through autograd for the MoE mod's dgate."""
    xg = x.detach().requires_grad_()
    yg = y.detach().requires_grad_()
    if activation == "swiglu":
        out = torch.nn.functional.silu(xg) * yg
    elif activation in ("swiglu_dsv4", "swiglu_dsv4-tanh"):
        # DeepSeek-V4 (limit=10): gate clamped above, up two-sided, zero grad at equality.
        xc = torch.where(xg >= 10.0, 10.0, xg)
        yc = torch.where(yg <= -10.0, -10.0, torch.where(yg >= 10.0, 10.0, yg))
        out = torch.nn.functional.silu(xc) * yc
    elif activation in ("situglu", "situglu-tanh"):
        out = (4.0 * torch.tanh(xg / 4.0) * torch.sigmoid(xg)) * (25.0 * torch.tanh(yg / 25.0))
    else:  # swiglu_oai (gpt-oss, limit=7): gate clamped above, up two-sided
        # Zero gradient at equality, matching scalar clamp in PyTorch 2.14+.
        # Spell it explicitly so the reference also works on older PyTorch.
        xc = torch.where(xg >= 7.0, 7.0, xg)
        yc = torch.where(yg <= -7.0, -7.0, torch.where(yg >= 7.0, 7.0, yg))
        out = xc * torch.sigmoid(1.702 * xc) * (yc + 1)
    out.backward(dout_scaled)
    return xg.grad, yg.grad, out.detach()


# Clamped tanh-twin and situglu coverage: minted here, not in the library.
_dswiglu_oai_tanh_moe_mod = make_dgated_moe_mod(
    lambda x, y, dout: dswiglu_oai_tanh(x, y, dout, limit=7.0)
)
_dswiglu_dsv4_tanh_moe_mod = make_dgated_moe_mod(dswiglu_dsv4_tanh)
_dsituglu_moe_mod = make_dgated_moe_mod(dsituglu)
_dsituglu_tanh_moe_mod = make_dgated_moe_mod(dsituglu_tanh)


@gemm_epilogue(outputs=(TileStore("postact", elems_per_acc=0.5),), mode="acc_pair")
def _swiglu_dsv4_fwd_mod(acc):
    gate, up = unpack(acc)
    return {"postact": swiglu_dsv4(gate, up)}


@gemm_epilogue(outputs=(TileStore("postact", elems_per_acc=0.5),), mode="acc_pair")
def _swiglu_dsv4_tanh_fwd_mod(acc):
    gate, up = unpack(acc)
    return {"postact": swiglu_dsv4_tanh(gate, up)}


@pytest.mark.parametrize("activation", ["swiglu_dsv4", "swiglu_dsv4-tanh"])
def test_epi_mod_swiglu_dsv4_fwd(activation):
    """DeepSeek-V4 clamped SwiGLU forward epilogue (limit=10.0)."""
    mod = _swiglu_dsv4_fwd_mod if activation == "swiglu_dsv4" else _swiglu_dsv4_tanh_fwd_mod
    device = "cuda"
    torch.random.manual_seed(11)
    l, m, pairs, k = 2, 384, 512, 512
    n = 2 * pairs
    # Scale inputs so gate/up frequently exceed limit=10.0 (std ~12).
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16)
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 12.0
    postact = torch.empty((l, m, pairs), device=device, dtype=torch.bfloat16)
    mod(A, B.mT, out={"postact": postact}, config=_tile(tile_m=128, tile_n=256))
    acc = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    gate, up = acc[..., 0::2], acc[..., 1::2]
    assert (gate > 10.0).float().mean() > 0.05
    assert (up.abs() > 10.0).float().mean() > 0.05
    ref = torch.nn.functional.silu(gate.clamp(max=10.0)) * up.clamp(min=-10.0, max=10.0)
    _rel_check(postact, ref, f"{activation} postact")


@pytest.mark.parametrize(
    "activation",
    [
        "swiglu",
        "swiglu_dsv4",
        "swiglu_dsv4-tanh",
        "swiglu_oai",
        "swiglu_oai-tanh",
        "situglu",
        "situglu-tanh",
    ],
)
@pytest.mark.parametrize("tile_N", [192, 256])
def test_epi_mod_dgated_moe(tile_N, activation):
    """MoE-expert fc2-dgrad: score-folded dpreact + scaled postact + dscore
    colvec partials (router score grad) + the fc1 bias grad rowvec pair."""
    mod = {
        "swiglu": dswiglu_moe_mod,
        "swiglu_dsv4": dswiglu_dsv4_moe_mod,
        "swiglu_dsv4-tanh": _dswiglu_dsv4_tanh_moe_mod,
        "swiglu_oai": dswiglu_oai_moe_mod,
        "swiglu_oai-tanh": _dswiglu_oai_tanh_moe_mod,
        "situglu": _dsituglu_moe_mod,
        "situglu-tanh": _dsituglu_tanh_moe_mod,
    }[activation]
    device = "cuda"
    torch.random.manual_seed(9)
    l, m, n, k = 2, 384, 1536, 512
    tile_M = 128
    dout_in = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    W = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    # Larger preact scale for clamped/soft-capped cases so limits & tanh saturation trigger.
    is_clamped_oai = activation in ("swiglu_oai", "swiglu_oai-tanh")
    is_clamped_dsv4 = activation in ("swiglu_dsv4", "swiglu_dsv4-tanh")
    is_situ = activation in ("situglu", "situglu-tanh")
    preact_scale = 7.0 if is_clamped_dsv4 else (5.0 if (is_clamped_oai or is_situ) else 1.0)
    preact = torch.randn((l, m, 2 * n), device=device, dtype=torch.bfloat16) * preact_scale
    if is_clamped_oai or is_clamped_dsv4:
        lim = 10.0 if is_clamped_dsv4 else 7.0
        assert (preact.abs() > lim).float().mean() > 0.05
        # Exact clamp bounds and their adjacent BF16 values, with a nonzero
        # partner so both boundary gradients are exercised deterministically.
        step = 0.0625 if is_clamped_dsv4 else 0.03125
        bounds = torch.tensor(
            [-lim - step, -lim, -lim + step, lim - step, lim, lim + step],
            device=device,
            dtype=preact.dtype,
        )
        preact[..., :12:2], preact[..., 1:12:2] = bounds, 1.0
        preact[..., 12:24:2], preact[..., 13:24:2] = 1.0, bounds
    score = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5
    out_mod = torch.empty_like(preact)
    postact = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = (n + tile_N - 1) // tile_N
    m_tiles = (m + tile_M - 1) // tile_M
    dscore = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)
    dbias_g = torch.empty((l, m_tiles, n), device=device, dtype=torch.float32)
    dbias_u = torch.empty((l, m_tiles, n), device=device, dtype=torch.float32)

    mod(
        dout_in,
        W.mT,
        out={"D": out_mod, "postact": postact},
        config=_tile(tile_m=tile_M, tile_n=tile_N),
        score=score,
        dscore=dscore,
        dbias_g=dbias_g,
        dbias_u=dbias_u,
        preact=preact,
    )

    dout = torch.einsum("lmk,lnk->lmn", dout_in.float(), W.float())
    x, y = preact.float()[..., 0::2], preact.float()[..., 1::2]
    dx_ref, dy_ref, out_ref = _dgated_moe_torch_ref(x, y, dout * score.unsqueeze(-1), activation)
    _rel_check(out_mod[..., 0::2], dx_ref, "dx")
    _rel_check(out_mod[..., 1::2], dy_ref, "dy")
    _rel_check(postact, out_ref * score.unsqueeze(-1), "postact")
    # dscore folds the UNSCALED dout: <expert_out, d(final)> per token.
    prod = out_ref * dout
    pad = n_tiles * tile_N - n
    prod_n = torch.nn.functional.pad(prod, (0, pad)) if pad else prod
    _rel_check(dscore, prod_n.unflatten(-1, (n_tiles, tile_N)).sum(dim=-1), "dscore", tol=1e-3)
    _rel_check(dbias_g, dx_ref.unflatten(-2, (m_tiles, tile_M)).sum(dim=-2), "dbias_g", tol=1e-3)
    _rel_check(dbias_u, dy_ref.unflatten(-2, (m_tiles, tile_M)).sum(dim=-2), "dbias_u", tol=1e-3)
    # Host bias-grad recipe: finalize each rowvec and interleave to the 2N layout.
    db = torch.stack([dbias_g.sum(-2), dbias_u.sum(-2)], dim=-1).flatten(-2)
    db_ref = torch.stack([dx_ref.sum(-2), dy_ref.sum(-2)], dim=-1).flatten(-2)
    _rel_check(db, db_ref, "db interleaved", tol=1e-3)


def test_epi_mod_dswiglu_dpreact():
    """dgated + the rstd-correction stat: dsum colvec partials accumulate
    dpreact*preact over the full 2N preact dim (dx*x + dy*y per pair)."""
    device = "cuda"
    torch.random.manual_seed(9)
    l, m, n, k = 2, 384, 1536, 512
    tile_M, tile_N = 128, 256
    dout_in = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    W = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    preact = torch.randn((l, m, 2 * n), device=device, dtype=torch.bfloat16)
    out_mod = torch.empty_like(preact)
    postact = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = (n + tile_N - 1) // tile_N
    dsum = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)

    dswiglu_dpreact_mod(
        dout_in,
        W.mT,
        out={"D": out_mod, "postact": postact},
        config=_tile(tile_m=tile_M, tile_n=tile_N),
        dsum=dsum,
        preact=preact,
    )

    dout = torch.einsum("lmk,lnk->lmn", dout_in.float(), W.float())
    x, y = preact.float()[..., 0::2], preact.float()[..., 1::2]
    dx_ref, dy_ref, out_ref = _dswiglu_torch_ref(x, y, dout)
    _rel_check(out_mod[..., 0::2], dx_ref, "dx")
    _rel_check(out_mod[..., 1::2], dy_ref, "dy")
    _rel_check(postact, out_ref, "postact")
    prod = dx_ref * x + dy_ref * y
    _rel_check(dsum, prod.unflatten(-1, (n_tiles, tile_N)).sum(dim=-1), "dsum", tol=1e-3)


def test_epi_mod_residual_tileload():
    """Residual via the TileLoad epilogue-pipeline path (C absent)."""
    device = "cuda"
    torch.random.manual_seed(10)
    l, m, n, k = 2, 512, 768, 736
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    res = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)

    residual_epi(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=192), res=res)

    ref = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + res.float()
    _rel_check(D, ref, "D")


class _AssertLoopStore(TileStore):
    """TileStore that checks rolled-vs-static loop lowering at trace time
    (works both in-process and in --async-compile workers)."""

    def supports_runtime_epi_idx(self) -> bool:
        return True

    def begin_loop(self, gemm, state, epi_coord):
        assert cute.is_static(epi_coord[1]) != gemm.use_clc_persistence
        return state


class _CheckSubtileStore(_AssertLoopStore):
    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        subtiles = gemm.cta_tile_shape_mnk[1] // cute.size(ctx.epi_tile[1])
        assert 0 < gemm.epi_c_stage < subtiles and subtiles % gemm.epi_c_stage != 0
        return super().begin(gemm, param, smem_tensor, ctx)


@gemm_epilogue(outputs=(_CheckSubtileStore("preact"),))
def _wrapping_residual(acc, c):
    return {"D": acc + c, "preact": acc}


@gemm_epilogue(
    outputs=(_AssertLoopStore("postact"),),
    ops={
        "alpha": Scalar("alpha"),
        "c": TileLoad("c"),
        "row": RowVecLoad("row"),
        "col": ColVecLoad("col"),
    },
)
def _clc_combo_gelu(acc, alpha, c, row, col):
    x = acc * alpha + c + row + col
    return {"D": x, "postact": gelu_tanh_approx(x)}


@gemm_epilogue(
    outputs=(_AssertLoopStore("postact", elems_per_acc=0.5),),
    ops={"bias": RowVecLoad("bias")},
    mode="acc_pair",
)
def _clc_gated_d_swiglu(acc, bias):
    x = acc + bias
    g, u = unpack(x)
    return {"D": pack(g, u), "postact": swiglu(g, u)}


@gemm_epilogue(
    outputs=(_AssertLoopStore("postact"),),
    ops={"preact": TileLoad("preact")},
)
def _clc_dgelu_mod(acc, preact):
    dx, out = dgelu_tanh_approx(preact, acc)
    return {"D": dx, "postact": out}


@pytest.mark.parametrize(
    "case,tile_m,cluster_m",
    [
        ("combo_1cta", 128, 1),
        ("combo_2cta", 256, 2),
        ("gated_d", 128, 1),
        ("dgelu", 128, 1),
    ],
)
def test_epi_mod_clc_static_byte_identical(case, tile_m, cluster_m):
    """Rolled CLC epilogues match static (unrolled) outputs byte-for-byte across
    Scalar+C+RowVec+ColVec+D+aux (1-CTA & 2-CTA), gated SwiGLU+D, and dgelu."""
    if _quack_capability() not in (10, 11) or get_compile_target_capacity()[0] not in (10, 11):
        pytest.skip("SM100/SM110 CLC epilogue")
    device = "cuda"
    torch.manual_seed(110)
    l, m, n, k = 2, 640, 1536, 384
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4

    def run_pair(call_fn):
        out_static = call_fn(
            _tile(tile_m=tile_m, tile_n=256, cluster_m=cluster_m, is_dynamic_persistent=False)
        )
        out_clc = call_fn(
            _tile(tile_m=tile_m, tile_n=256, cluster_m=cluster_m, is_dynamic_persistent=True)
        )
        for name in out_static:
            assert not torch.isnan(out_static[name].float()).any(), name
            assert torch.equal(
                out_static[name].view(torch.uint8), out_clc[name].view(torch.uint8)
            ), f"{case}.{name}: CLC differs from static"
        return out_clc

    if case in ("combo_1cta", "combo_2cta"):
        C = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)
        row = torch.randn((l, n), device=device, dtype=torch.float32)
        col = torch.randn((l, m), device=device, dtype=torch.float32)
        alpha = 1.5

        def call(cfg):
            D = torch.full((l, m, n), float("nan"), device=device, dtype=torch.bfloat16)
            P = torch.full_like(D, float("nan"))
            _clc_combo_gelu(
                A, B.mT, out={"D": D, "postact": P}, config=cfg, alpha=alpha, c=C, row=row, col=col
            )
            return {"D": D, "postact": P}

        out = run_pair(call)
        x = alpha * torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + C.float()
        x = x + row.unsqueeze(-2) + col.unsqueeze(-1)
        _rel_check(out["D"], x, f"{case} D")
        _rel_check(
            out["postact"], torch.nn.functional.gelu(x, approximate="tanh"), f"{case} postact"
        )
    elif case == "gated_d":
        bias = torch.randn((l, n), device=device, dtype=torch.float32)

        def call(cfg):
            D = torch.full((l, m, n), float("nan"), device=device, dtype=torch.bfloat16)
            P = torch.full((l, m, n // 2), float("nan"), device=device, dtype=torch.bfloat16)
            _clc_gated_d_swiglu(A, B.mT, out={"D": D, "postact": P}, config=cfg, bias=bias)
            return {"D": D, "postact": P}

        out = run_pair(call)
        x = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + bias.unsqueeze(-2)
        _rel_check(out["D"], x, "gated_d D")
        _rel_check(
            out["postact"], torch.nn.functional.silu(x[..., 0::2]) * x[..., 1::2], "gated_d postact"
        )
    else:
        preact = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)

        def call(cfg):
            D = torch.full((l, m, n), float("nan"), device=device, dtype=torch.bfloat16)
            P = torch.full_like(D, float("nan"))
            _clc_dgelu_mod(A, B.mT, out={"D": D, "postact": P}, config=cfg, preact=preact)
            return {"D": D, "postact": P}

        out = run_pair(call)
        z = preact.float().requires_grad_()
        y = torch.nn.functional.gelu(z, approximate="tanh")
        y.backward(torch.einsum("lmk,lnk->lmn", A.float(), B.float()))
        _rel_check(out["D"], z.grad, "dgelu dx")
        _rel_check(out["postact"], y.detach(), "dgelu postact")


@pytest.mark.parametrize("clc", [False, True])
def test_epi_mod_clc_tileload_wraparound(clc):
    """Seven subtiles reuse two C stages and start the next tile on a different stage."""
    if _quack_capability() not in (10, 11) or get_compile_target_capacity()[0] not in (10, 11):
        pytest.skip("SM100/SM110 CLC epilogue")
    torch.manual_seed(10)
    m, n, k = 2051, 4112, 128
    # Both the dot products and residual sums are exactly representable in bf16.
    a = torch.randint(-1, 2, (m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randint(-1, 2, (n, k), device="cuda", dtype=torch.bfloat16)
    res = torch.randint(-8, 9, (m, n), device="cuda", dtype=torch.bfloat16)
    d = torch.full_like(res, float("nan"))
    preact = torch.full_like(res, float("nan"))
    cfg = _tile(tile_m=128, tile_n=224, is_dynamic_persistent=clc)
    _wrapping_residual(a, b.T, c=res, out={"D": d, "preact": preact}, config=cfg)
    ref = a.float() @ b.float().T
    torch.testing.assert_close(preact.float(), ref, rtol=0, atol=0)
    torch.testing.assert_close(d.float(), ref + res.float(), rtol=0, atol=0)


@gemm_epilogue(outputs=(TileStore("postact"),), ops={"scale": ColVecLoad("scale")})
def _clc_colvec_only_aux(acc, scale):
    y = acc * scale
    return {"D": y, "postact": y * 2.0}


def test_epi_mod_clc_rolled_vecload_sr_varlen():
    """Exercise rolled-loop branches that turn dynamic under CLC: ColVecLoad
    with epi_m_major=False (should_load = epi_coord[1] == 0), RowVecLoad +
    ColVecLoad with epi_m_major=True, stochastic rounding (RoundingMode.RS +
    sr_seed), and varlen_m + TileStore with an empty sequence."""
    if _quack_capability() not in (10, 11) or get_compile_target_capacity()[0] not in (10, 11):
        pytest.skip("SM100/SM110 CLC epilogue")
    from quack.rounding import RoundingMode

    device = "cuda"
    cfg = _tile(tile_m=128, tile_n=256, is_dynamic_persistent=True)
    unrolled = (("_runtime_epi_min_tiles", None),)

    # 1. ColVecLoad-only (epi_m_major=False): dynamic should_load retains tDrV_cvt across subtiles.
    torch.manual_seed(111)
    l, m, n, k = 2, 513, 1536, 256
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    scale = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5
    D_off, P_off = (
        torch.empty((l, m, n), device=device, dtype=torch.bfloat16),
        torch.empty((l, m, n), device=device, dtype=torch.bfloat16),
    )
    D_on, P_on = torch.empty_like(D_off), torch.empty_like(P_off)
    _clc_colvec_only_aux._gemm(
        A,
        B.mT,
        D_off,
        config=cfg,
        epi_args={"postact": P_off, "scale": scale},
        post_init_attrs=unrolled,
    )
    _clc_colvec_only_aux._gemm(
        A, B.mT, D_on, config=cfg, epi_args={"postact": P_on, "scale": scale}
    )
    ref = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) * scale.unsqueeze(-1)
    assert torch.equal(D_on, D_off) and torch.equal(P_on, P_off)
    _rel_check(D_on, ref, "colvec D")
    _rel_check(P_on, 2.0 * ref, "colvec postact")

    # 2. RowVecLoad + ColVecLoad (epi_m_major=True, norm_swiglu_mod).
    bias = torch.randn((l, n), device=device, dtype=torch.float32)
    P_off_h = torch.empty((l, m, n // 2), device=device, dtype=torch.bfloat16)
    P_on_h = torch.empty_like(P_off_h)
    norm_swiglu_mod._gemm(
        A,
        B.mT,
        D_off,
        config=cfg,
        epi_args={"postact": P_off_h, "rstd": scale, "bias": bias},
        post_init_attrs=unrolled,
    )
    norm_swiglu_mod._gemm(
        A, B.mT, D_on, config=cfg, epi_args={"postact": P_on_h, "rstd": scale, "bias": bias}
    )
    x = ref + bias.unsqueeze(-2)
    assert torch.equal(D_on, D_off) and torch.equal(P_on_h, P_off_h)
    _rel_check(D_on, x, "row+col D")
    _rel_check(P_on_h, torch.nn.functional.silu(x[..., 0::2]) * x[..., 1::2], "row+col postact")

    # 3. Stochastic rounding (RoundingMode.RS + sr_seed) on both D and aux TileStore.
    sr_mod = linear_act_mod("swiglu", gated=True, sr=True)
    A2, B2 = A[0], B[0]
    D_sr1 = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    P_sr1 = torch.empty((m, n // 2), device=device, dtype=torch.bfloat16)
    D_sr2, P_sr2 = torch.empty_like(D_sr1), torch.empty_like(P_sr1)
    sr_mod._gemm(
        A2,
        B2.mT,
        D_sr1,
        config=cfg,
        rounding_mode=RoundingMode.RS,
        epi_args={
            "mAuxOut": P_sr1,
            "sr_seed": torch.tensor(12345, device=device, dtype=torch.int32),
        },
    )
    sr_mod._gemm(
        A2,
        B2.mT,
        D_sr2,
        config=cfg,
        rounding_mode=RoundingMode.RS,
        epi_args={
            "mAuxOut": P_sr2,
            "sr_seed": torch.tensor(99999, device=device, dtype=torch.int32),
        },
    )
    x2 = A2.float() @ B2.float().T
    _rel_check(D_sr1, x2, "sr D", tol=3e-2)
    _rel_check(P_sr1, torch.nn.functional.silu(x2[:, 0::2]) * x2[:, 1::2], "sr postact", tol=3e-2)
    assert (P_sr1 != P_sr2).any(), "different sr_seed values should change stochastic rounding"

    # 4. varlen_m + TileStore with an empty sequence.
    seqlens = [260, 0, 315, 129]
    total_m = sum(seqlens)
    cu = torch.tensor(
        [0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))], device=device, dtype=torch.int32
    )
    Av = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    Bv = torch.randn((len(seqlens), n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    Pv_off = torch.full((total_m, n // 2), float("nan"), device=device, dtype=torch.bfloat16)
    Pv_on = torch.full_like(Pv_off, float("nan"))
    swiglu_mod._gemm(
        Av,
        Bv.mT,
        None,
        config=cfg,
        cu_seqlens_m=cu,
        epi_args={"postact": Pv_off},
        post_init_attrs=unrolled,
    )
    swiglu_mod._gemm(Av, Bv.mT, None, config=cfg, cu_seqlens_m=cu, epi_args={"postact": Pv_on})
    assert torch.equal(Pv_on, Pv_off)
    ref_v = torch.cat(
        [
            torch.nn.functional.silu((Av[s:e].float() @ Bv[i].float().T)[:, 0::2])
            * (Av[s:e].float() @ Bv[i].float().T)[:, 1::2]
            for i, (s, e) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist()))
            if e > s
        ]
    )
    _rel_check(Pv_on, ref_v, "varlen swiglu postact")


@pytest.mark.parametrize("has_c", [False, True])
def test_epi_mod_clc_rolled_symmetric(has_c):
    """GemmSymmetricSm100 under CLC exercises store_pred + mirrored TileStore (+ TileLoad C)."""
    if _quack_capability() not in (10, 11) or get_compile_target_capacity()[0] not in (10, 11):
        pytest.skip("SM100/SM110 CLC epilogue")
    import quack.gemm_symmetric as sym_mod

    device = "cuda"
    torch.manual_seed(112 + int(has_c))
    l, m, k = 2, 1024, 512
    A = torch.empty_strided((l, m, k), (m * k, 1, m), dtype=torch.bfloat16, device=device).uniform_(
        -2, 2
    )
    C = None
    if has_c:
        C = torch.randn(l, m, m, dtype=torch.bfloat16, device=device)
        for b in range(l):
            C[b] = (C[b] + C[b].T) / 2
    D_off = torch.full((l, m, m), float("nan"), dtype=torch.bfloat16, device=device)
    D_on = torch.full_like(D_off, float("nan"))
    epi_vals = {"alpha": 1.5, "beta": 0.5 if has_c else 1.0}
    if has_c:
        epi_vals["c"] = C
    for dst, attrs in ((D_off, (("_runtime_epi_min_tiles", None),)), (D_on, ())):
        plan = sym_mod.build_gemm_epi_plan(
            sym_mod.GemmSymmetricSm100,
            get_device_capacity(A.device),
            A,
            A,
            dst,
            epi_values=epi_vals,
            tile_M=128,
            tile_N=128,
            cluster_M=1,
            cluster_N=1,
            pingpong=False,
            persistent=True,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            b_kn=False,
            post_init_attrs=attrs,
        )
        sym_mod.run_gemm_epi_plan(plan, A, A, dst, epi_vals)
    assert torch.equal(D_on, D_off)
    torch.testing.assert_close(D_on, D_on.mT, rtol=0, atol=0)
    ref = torch.baddbmm(
        C.float() if has_c else torch.zeros(l, m, m, dtype=torch.float32, device=device),
        A.float(),
        A.float().transpose(-2, -1),
        beta=0.5 if has_c else 0.0,
        alpha=1.5,
    )
    pt = torch.baddbmm(
        C if has_c else torch.zeros(l, m, m, dtype=torch.bfloat16, device=device),
        A,
        A.transpose(-2, -1),
        beta=0.5 if has_c else 0.0,
        alpha=1.5,
    )
    assert (D_on.float() - ref).abs().max() < 2 * (pt.float() - ref).abs().max() + 1e-5


def test_epi_mod_rope():
    """RoPE: paired accumulator with no aux buffer (explicit paired=)."""
    device = "cuda"
    torch.random.manual_seed(11)
    l, m, n, k = 2, 512, 256, 736  # n = head_dim * heads-in-tile-N sense; pairs = n // 2
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    # Interleaved cos/sin table, congruent with the D tile: standard RoPE
    # angles theta_j = base^(-2j/d) rotated by position.
    pos = torch.arange(m, device=device, dtype=torch.float32)
    inv_freq = 10000.0 ** (-torch.arange(n // 2, device=device, dtype=torch.float32) / (n // 2))
    ang = pos[:, None] * inv_freq[None, :]  # (m, n/2)
    table = torch.empty((l, m, n), device=device, dtype=torch.float32)
    table[..., 0::2] = ang.cos()
    table[..., 1::2] = ang.sin()

    rope_epi(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=128), table=table)

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = ang.cos(), ang.sin()
    ref = torch.empty_like(x)
    ref[..., 0::2] = x1 * cos - x2 * sin
    ref[..., 1::2] = x1 * sin + x2 * cos
    _rel_check(D, ref, "D")


def test_epi_mod_lse_partials():
    """LSE via per-tile sum-of-exp partials, host-finalized."""
    device = "cuda"
    torch.random.manual_seed(12)
    l, m, n, k = 2, 512, 1536, 512
    tile_N = 256
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = (n + tile_N - 1) // tile_N
    sexp = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)
    scale = 8.0  # logits stay small enough for the no-online-max variant

    lse_partial_epi(
        A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=tile_N), scale=scale, sexp=sexp
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    lse_ref = torch.logsumexp(x * scale, dim=-1)
    lse = sexp.sum(dim=-1).log()
    _rel_check(D, x, "D")
    err = (lse - lse_ref).abs().max().item()
    assert err < 1e-2, f"lse err {err}"


@pytest.mark.parametrize("n,tile_N", [(1536, 256), (1024, 192)])
def test_epi_mod_amax_reduce(n, tile_N):
    device = "cuda"
    torch.random.manual_seed(13)
    l, m, k = 2, 512, 736
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = (n + tile_N - 1) // tile_N
    amax = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)

    amax_epi(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=tile_N), amax=amax)

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    pad = n_tiles * tile_N - n
    xa = torch.nn.functional.pad(x.abs(), (0, pad)) if pad else x.abs()
    ref = xa.unflatten(-1, (n_tiles, tile_N)).amax(dim=-1)
    _rel_check(D, x, "D")
    _rel_check(amax, ref, "amax", tol=1e-3)


_rawmax_row_mod = gemm_epilogue(reduces={"stat": RowVecReduce("stat", combine="max")})(
    _cache_config_epi_fn
)
_rawmax_col_nooob_mod = gemm_epilogue(
    reduces={"stat": ColVecReduce("stat", combine="max", check_oob=False)}
)(_cache_config_epi_fn)
_rawmax_row_nooob_mod = gemm_epilogue(
    reduces={"stat": RowVecReduce("stat", combine="max", check_oob=False)}
)(_cache_config_epi_fn)


_omit = ColVecLoad("omit")


@gemm_epilogue(
    reduces={
        "lo": ColVecReduceExclude("lo", idx_op=_omit, combine="min"),
        "hi": ColVecReduceExclude("hi", idx_op=_omit, combine="max"),
        "ss": ColVecReduceExclude("ss", idx_op=_omit, scaled=True),
    },
    extra_ops=(_omit,),
)
def _exclude_epi(acc):
    return {"D": acc, "lo": acc, "hi": acc, "ss": (acc, acc)}


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_epi_mod_colvec_exclude(dtype):
    # Exact negative integer logits: both extrema can change, and zero is not
    # a valid replacement for the excluded column in either min or max.
    m, n, k = 128, 240, 64
    a = torch.ones(m, k, device="cuda", dtype=torch.bfloat16) / k
    b = -torch.arange(1, n + 1, device="cuda", dtype=a.dtype)[:, None].expand(n, k).contiguous()
    idx = torch.arange(m, device="cuda", dtype=dtype)
    idx[:6] = torch.tensor([0, 127, 128, n - 1, n, -1], device=a.device, dtype=dtype)
    if dtype == torch.int64:
        idx[6] = 2**32 + 127  # low 32 bits alone would exclude the first tile's min
    d = torch.empty(m, n, device=a.device, dtype=a.dtype)
    out = {name: torch.empty(m, 2, device=a.device) for name in ("lo", "hi", "ss")}
    _exclude_epi(a, b.mT, out={"D": d}, config=_tile(tile_m=128, tile_n=128), omit=idx, **out)
    ref = a.float() @ b.float().T
    torch.testing.assert_close(d.float(), ref, atol=0, rtol=0)
    masked = idx[:, None] == torch.arange(n, device=a.device)[None, :]
    for name, identity, reduce in [
        ("lo", math.inf, torch.amin),
        ("hi", -math.inf, torch.amax),
        ("ss", 0.0, torch.sum),
    ]:
        vals = (ref.square() if name == "ss" else ref).masked_fill(masked, identity)
        expected = torch.stack([reduce(t, dim=1) for t in vals.split(128, dim=1)], dim=1)
        torch.testing.assert_close(out[name], expected, atol=0, rtol=0)


def test_epi_mod_max_reduce_ragged_oob():
    """Raw (signed) max reduces on ragged tiles: the OOB accumulator zeros
    (predicated loads) must be masked to the -inf fold identity — an
    all-negative product would silently clamp at 0 otherwise. Colvec masks
    ragged N, rowvec masks ragged M; check_oob=False compiles the mask out
    and the host must then reject ragged shapes."""
    device = "cuda"
    torch.random.manual_seed(13)
    l, k, tile_N = 2, 512, 128

    def make(m, n):
        # strictly negative product: positive A rows against negative B rows
        A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16).abs() / math.sqrt(k)
        B = -torch.randn((l, n, k), device=device, dtype=torch.bfloat16).abs() / math.sqrt(k)
        D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
        return A, B, D, torch.einsum("lmk,lnk->lmn", A.float(), B.float())

    # --- colvec (reduce along N), ragged last N tile ---
    m, n = 256, 1000
    A, B, D, x = make(m, n)
    n_tiles = (n + tile_N - 1) // tile_N
    s = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)
    _cache_max_mod(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=tile_N), stat=s)
    xp = torch.nn.functional.pad(x, (0, n_tiles * tile_N - n), value=-math.inf)
    ref = xp.unflatten(-1, (n_tiles, tile_N)).amax(dim=-1)
    assert (ref < 0).all()  # the mask, not the data, keeps the ragged partial negative
    _rel_check(D, x, "D")
    _rel_check(s, ref, "colvec ragged max", tol=1e-3)
    with pytest.raises(ValueError, match="check_oob"):
        _rawmax_col_nooob_mod._gemm(
            A, B.mT, D, config=_tile(tile_m=128, tile_n=tile_N), epi_args={"stat": s}
        )

    # --- rowvec (reduce along M), ragged last M tile ---
    m, n, tile_M = 456, 512, 128
    A, B, D, x = make(m, n)
    m_tiles = (m + tile_M - 1) // tile_M
    s = torch.empty((l, m_tiles, n), device=device, dtype=torch.float32)
    _rawmax_row_mod(A, B.mT, out={"D": D}, config=_tile(tile_m=tile_M, tile_n=tile_N), stat=s)
    xp = torch.nn.functional.pad(x, (0, 0, 0, m_tiles * tile_M - m), value=-math.inf)
    ref = xp.unflatten(1, (m_tiles, tile_M)).amax(dim=2)
    assert (ref < 0).all()
    _rel_check(D, x, "D")
    _rel_check(s, ref, "rowvec ragged max", tol=1e-3)
    with pytest.raises(ValueError, match="check_oob"):
        _rawmax_row_nooob_mod._gemm(
            A, B.mT, D, config=_tile(tile_m=tile_M, tile_n=tile_N), epi_args={"stat": s}
        )

    # check_oob=False on divisible shapes: mask compiled out, still exact
    m, n = 256, 1024
    A, B, D, x = make(m, n)
    s = torch.empty((l, m, n // tile_N), device=device, dtype=torch.float32)
    _rawmax_col_nooob_mod(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=tile_N), stat=s)
    ref = x.unflatten(-1, (n // tile_N, tile_N)).amax(dim=-1)
    _rel_check(s, ref, "colvec max no-oob", tol=1e-3)


class RopeOp(TileLoad):
    """User-defined apply-port op (defined here, not in quack — that's the
    point): loads an interleaved cos/sin table through TileLoad's staged
    pipeline and rotates adjacent-N pairs wherever the fn calls it."""

    fn_port = "apply"

    @cute.jit
    def fn_prepare(self, gemm, state, paired):
        assert paired, "RopeOp rotates adjacent-N pairs: use a paired-acc epilogue"
        t = state.to(gemm.acc_dtype)
        p = cute.flat_divide(t, cute.make_layout(2))
        return (p[0, ...], p[1, ...])

    @cute.jit
    def fn_apply(self, gemm, pstate, i, v):
        x1, x2 = unpack(v)
        if cutlass.const_expr(isinstance(x1, tuple)):
            cos = F2(pstate[0][2 * i], pstate[0][2 * i + 1])
            sin = F2(pstate[1][2 * i], pstate[1][2 * i + 1])
        else:
            cos, sin = pstate[0][i], pstate[1][i]
        return pack(x1 * cos - x2 * sin, x1 * sin + x2 * cos)


@gemm_epilogue(
    ops={"rope": RopeOp("rope")},
    reduces={"rowsum": ColVecReduce("rowsum")},
    mode="acc_pair",
)
def rope_rowsum_epi(acc, rope, alpha):
    """The composition ask: rope(acc) * alpha, then row sum — an apply-port op
    slotted into fn math, feeding an existing sink."""
    y = rope(acc) * alpha
    return {"D": y, "rowsum": y}


@gemm_epilogue(outs={"lse": OnlineLSEReduce("lse")})
def lse_epi(acc, scale):
    """Online LSE sink: the coupled (max, sum) accumulator combine= can't
    express. Stable at logit scales where naive sum-exp overflows f32."""
    return {"D": acc, "lse": acc * scale}


@gemm_epilogue(outs={"lse": OnlineLSEReduce("lse", check_oob=False)})
def lse_nocheck_epi(acc, scale):
    """check_oob=False variant: OOB predicate compiled out (CUTLASS
    VisitCheckOOB=false); the host rejects N not divisible by tile_N."""
    return {"D": acc, "lse": acc * scale}


def test_epi_mod_rope_apply_rowsum():
    device = "cuda"
    torch.random.manual_seed(14)
    l, m, n, k = 2, 512, 256, 736
    tile_N, alpha = 128, 1.7
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    pos = torch.arange(m, device=device, dtype=torch.float32)
    inv_freq = 10000.0 ** (-torch.arange(n // 2, device=device, dtype=torch.float32) / (n // 2))
    ang = pos[:, None] * inv_freq[None, :]
    table = torch.empty((l, m, n), device=device, dtype=torch.float32)
    table[..., 0::2] = ang.cos()
    table[..., 1::2] = ang.sin()
    n_tiles = n // tile_N
    rowsum = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)

    rope_rowsum_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=tile_N),
        rope=table,
        alpha=alpha,
        rowsum=rowsum,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    x1, x2 = x[..., 0::2], x[..., 1::2]
    y = torch.empty_like(x)
    y[..., 0::2] = x1 * ang.cos() - x2 * ang.sin()
    y[..., 1::2] = x1 * ang.sin() + x2 * ang.cos()
    y = y * alpha
    _rel_check(D, y, "D")
    _rel_check(rowsum, y.unflatten(-1, (n_tiles, tile_N)).sum(dim=-1), "rowsum", tol=1e-3)


# overflow: logits ~ +-1300, exp overflows f32 without the online max.
# ragged: last N tile is partial (1160 = 4*256 + 136; N stride must stay 8-divisible
# for TMA) with all logits pushed negative, so an unpredicated fold of the OOB
# accumulator zeros would dominate both the max (0 > all logits) and the sum.
# 1040 = 4*256 + 16: the boundary tile masks ENTIRE slots at init time on
# warp-split-N epi layouts (SM120: warp 1's first chunk starts at n=16), so
# the -inf fold identity meets itself — regression for the _guard_neg_inf
# subtrahend (unguarded, (-inf) - (-inf) = NaN poisons the row's sum).
@pytest.mark.parametrize(
    "n,regime,check_oob",
    [
        (1024, "overflow", True),
        (1160, "negative", True),
        (1160, "overflow", True),
        (1040, "negative", True),
        (1024, "overflow", False),  # divisible N: predicate compiled out, same math
    ],
)
def test_epi_mod_online_lse(n, regime, check_oob):
    """Logits far beyond f32 exp range: naive sum-exp is inf, online LSE exact.

    Ragged n exercises the OOB predication: the accumulator zeros in the last
    tile's OOB columns must not enter the (max, sum) fold. The negative regime
    is the sharp regression for that — with logits ~ -10, a single unpredicated
    zero shifts the tile LSE to ~log(#oob).
    """
    device = "cuda"
    torch.random.manual_seed(15)
    l, m, k = 2, 512, 512
    tile_N = 256
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    if regime == "overflow":
        scale = 64.0  # logits ~ +-1300
    else:
        # Anti-correlated signs: acc = -sum |a||b| ~ -10, strictly negative.
        A, B, scale = A.abs(), -B.abs(), 1.0
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = (n + tile_N - 1) // tile_N
    lse = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)

    mod = lse_epi if check_oob else lse_nocheck_epi
    mod(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=tile_N), scale=scale, lse=lse)

    logits = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) * scale
    if regime == "overflow":
        assert torch.isinf(logits.exp().sum(dim=-1)).any(), (
            "test regime should overflow naive sumexp"
        )
    else:
        assert logits.max().item() < 0, "test regime should make OOB zeros the (wrong) max"
    pad = n_tiles * tile_N - n
    logits_p = torch.nn.functional.pad(logits, (0, pad), value=-math.inf) if pad else logits
    ref_tiles = torch.logsumexp(logits_p.unflatten(-1, (n_tiles, tile_N)), dim=-1)
    err = (lse - ref_tiles).abs().max().item()
    assert err < 1e-2, f"per-tile lse err {err}"
    final = torch.logsumexp(lse, dim=-1)
    ref = torch.logsumexp(logits, dim=-1)
    assert (final - ref).abs().max().item() < 1e-2


@gemm_epilogue(ops={"sr_seed": Scalar("sr_seed", dtype=Int32)})
def sr_epi(acc, sr_seed):
    """Plain D store; the sr_seed scalar feeds the stochastic-rounding D
    conversion when the kernel is minted with rounding_mode=RS."""
    return {"D": acc}


def test_epi_mod_stochastic_rounding():
    """RS through the fn frontend: hw cvt.rs on SM100/SM103, sw emulation on
    SM90/SM120. Checks RS engages (differs from RN), stays within the usual
    SR error envelope, and is reproducible per seed."""
    from quack.rounding import RoundingMode

    device = "cuda"
    torch.random.manual_seed(19)
    l, m, n, k = 1, 512, 1024, 512
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    ref = torch.einsum("lmk,lnk->lmn", A.float(), B.float())

    def run(mode, seed):
        D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
        sr_epi(
            A,
            B.mT,
            out={"D": D},
            config=_tile(tile_m=128, tile_n=256),
            rounding_mode=mode,
            sr_seed=seed,
        )
        return D

    D_rn = run(RoundingMode.RN, 42)
    D_rs = run(RoundingMode.RS, 42)
    D_rs_same = run(RoundingMode.RS, 42)
    D_rs_other = run(RoundingMode.RS, 43)
    assert not torch.equal(D_rs, D_rn), "RS should differ from RN somewhere"
    assert torch.equal(D_rs, D_rs_same), "same seed must reproduce bitwise"
    assert not torch.equal(D_rs, D_rs_other), "different seeds should differ"
    err_rs = (D_rs.float() - ref).abs().max().item()
    err_rn = (D_rn.float() - ref).abs().max().item()
    assert err_rs < 3 * err_rn + 5e-3, f"RS err {err_rs} vs RN err {err_rn}"


@pytest.mark.parametrize("target_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [1024, 1160, 40960])
def test_epi_mod_lse_target(n, target_dtype):
    """CE-eval epilogue: online LSE partials + the target column's logit
    gathered to an (l, m) f32 colvec (ColVecSelect — a predicated scattered
    store from the one matching thread, no reduction). Targets pin the sharp
    coordinates: column 0, n-1, both sides of a tile boundary, and lane-group
    boundaries within a subtile; ignore rows (-100) must stay untouched.
    n=40960 exercises |idx_rel| > 32767 in the packed16 compare: low-tile
    targets seen from high-n_off CTAs (and vice versa) must saturate into
    the never-matching f16 NaN / -0 bit ranges, not alias.
    (An impl="onehot" R2P variant was tested here and removed — see the
    ColVecSelect tombstones for the measured ladder.)"""
    from quack.epilogue.library import lse_target_epi

    device = "cuda"
    torch.random.manual_seed(16)
    l, m, k = 2, 512, 512
    tile_N = 256
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = (n + tile_N - 1) // tile_N
    lse = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)
    target = torch.randint(0, n, (l, m), device=device, dtype=target_dtype)
    for i, col in enumerate([0, n - 1, tile_N - 1, tile_N, 7, 8, 15, 16]):
        target[:, i] = col
    ignore = torch.zeros((l, m), device=device, dtype=torch.bool)
    ignore[:, 8:16] = True
    ignore[:, -3:] = True
    target[ignore] = -100
    # Mix out-of-range labels into ignored rows (negative != -100, exact N, ragged
    # last-tile tail [N, ceil(N/tile_N)*tile_N), int32 min, and int64 values whose
    # low 32 bits alias valid classes): ColVecSelect must leave all of them untouched.
    oob_vals = [
        -100,
        -1,
        n,
        n + 10,
        -(1 << 31),
        (1 << 32) + 3 if target_dtype == torch.int64 else (1 << 31) - 1,
        (1 << 33) + n - 1 if target_dtype == torch.int64 else -100,
        -100,
    ]
    for offset, val in enumerate(oob_vals):
        target[:, 8 + offset] = val
    target[:, -2] = -1
    target[:, -1] = n
    sentinel = -12345.0
    target_logit = torch.full((l, m), sentinel, device=device, dtype=torch.float32)

    lse_target_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=tile_N),
        target=target,
        lse=lse,
        target_logit=target_logit,
    )

    logits = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    _rel_check(D, logits, "D")
    pad = n_tiles * tile_N - n
    logits_p = torch.nn.functional.pad(logits, (0, pad), value=-math.inf) if pad else logits
    ref_tiles = torch.logsumexp(logits_p.unflatten(-1, (n_tiles, tile_N)), dim=-1)
    assert (lse - ref_tiles).abs().max().item() < 1e-2
    ref_tl = logits.gather(-1, target.clamp(0, n - 1).long().unsqueeze(-1)).squeeze(-1)
    valid = ~ignore
    err = (target_logit[valid] - ref_tl[valid]).abs().max().item()
    assert err < 1e-2, f"target_logit err {err}"
    assert (target_logit[ignore] == sentinel).all(), "ignore rows must stay untouched"
    # CE loss end-to-end: logsumexp over partials minus the gathered logit.
    loss = torch.logsumexp(lse, dim=-1) - target_logit
    ref_loss = torch.logsumexp(logits, dim=-1) - ref_tl
    assert (loss[valid] - ref_loss[valid]).abs().max().item() < 2e-2


def test_epi_mod_online_lse_nocheck_rejects_ragged():
    """check_oob=False compiles the OOB predicate out, so the host must
    reject N not divisible by tile_N instead of silently corrupting the LSE."""
    device = "cuda"
    l, m, n, k, tile_N = 2, 512, 1160, 512, 256
    A = torch.empty((l, m, k), device=device, dtype=torch.bfloat16)
    B = torch.empty((l, n, k), device=device, dtype=torch.bfloat16)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    lse = torch.empty((l, m, (n + tile_N - 1) // tile_N), device=device, dtype=torch.float32)
    with pytest.raises(ValueError, match="check_oob=False"):
        lse_nocheck_epi._gemm(
            A, B.mT, D, config=_tile(tile_m=128, tile_n=tile_N), epi_args={"scale": 1.0, "lse": lse}
        )


@pytest.mark.parametrize("tma", [False, True])  # gmem->rmem op vs TMA-staged op
@pytest.mark.parametrize("tile_N", [64, 128, 256])  # < head_dim (slice path), ==, 2 heads/tile
def test_epi_mod_rope_table_op(tile_N, tma):
    device = "cuda"
    torch.random.manual_seed(16)
    l, m, k, head_dim, heads = 2, 384, 736, 128, 4  # m != n keeps bias inference unambiguous
    n = head_dim * heads
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    bias = torch.randn((l, n), device=device, dtype=torch.float32)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    pos = torch.arange(m, device=device, dtype=torch.float32)
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float32) / (head_dim // 2)
    )
    ang = pos[:, None] * inv_freq[None, :]  # (m, head_dim/2)
    table = torch.stack([ang.cos(), ang.sin()], dim=-1).reshape(m, head_dim).contiguous()

    mod = rope_table_epi if tma else rope_table_ldg_epi
    mod(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=tile_N), cs=table, bias=bias)

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + bias.unsqueeze(-2)
    xp = x.unflatten(-1, (heads, head_dim // 2, 2))
    c = ang.cos()[None, :, None, :]
    s = ang.sin()[None, :, None, :]
    ref = torch.empty_like(xp)
    ref[..., 0] = xp[..., 0] * c - xp[..., 1] * s
    ref[..., 1] = xp[..., 0] * s + xp[..., 1] * c
    _rel_check(D, ref.reshape(l, m, n), "D")


# 96 is deliberately NOT head_dim-aligned — the table ops forbid it, but the
# posfreq variant bakes the head wrap into the freq vector, so any tile_N works.
@pytest.mark.parametrize("tile_N", [96, 128, 256])
def test_epi_mod_rope_posfreq(tile_N):
    device = "cuda"
    torch.random.manual_seed(16)
    l, m, k, head_dim, heads = 2, 384, 736, 128, 6  # m != n keeps bias inference unambiguous
    n = head_dim * heads
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    bias = torch.randn((l, n), device=device, dtype=torch.float32)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    # Per-batch position offsets: expressible here (pos is (l, m)), not with
    # the shared (seqlen, head_dim) table. The 2^24 offset (the float32
    # position ceiling) encodes the accuracy contract vs the f64 reference:
    # the in-kernel float-float angle (Dekker product + freq_lo correction +
    # Cody-Waite mod 2pi) stays at ~1e-6 of scale there, where any plain-f32
    # angle path — raw or CW-reduced — is off by ~0.67 of scale and fails.
    pos = (
        torch.arange(m, device=device, dtype=torch.float32)[None, :]
        + torch.tensor([0.0, 2.0**24 - m], device=device)[:, None]
    )
    pos = pos.contiguous()
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float64) / (head_dim // 2)
    )
    freq = make_interleaved_inv_freq(inv_freq, n)

    rope_posfreq_bias_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=tile_N),
        pos=pos,
        freq=freq.expand(l, n),
        bias=bias,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + bias.unsqueeze(-2)
    xp = x.unflatten(-1, (heads, head_dim // 2, 2))
    ang = pos.double()[:, :, None] * inv_freq[None, None, :]  # (l, m, head_dim/2) f64
    c = ang.cos().float()[:, :, None, :]
    s = ang.sin().float()[:, :, None, :]
    ref = torch.empty_like(xp)
    ref[..., 0] = xp[..., 0] * c - xp[..., 1] * s
    ref[..., 1] = xp[..., 0] * s + xp[..., 1] * c
    _rel_check(D, ref.reshape(l, m, n), "D")


# Packed QKV projection: RoPE on the Q/K block only, V passes through. The
# behavior is pure data — zero-frequency columns rotate by angle 0, an exact
# identity — so the kernel is the ordinary rope_posfreq_epi. tile_N 96 and 256
# both put the rotary/non-rotary boundary (column 640) mid-tile.
@pytest.mark.parametrize("tile_N", [96, 256])
def test_epi_mod_rope_posfreq_packed_qkv(tile_N):
    device = "cuda"
    torch.random.manual_seed(16)
    l, m, k, head_dim = 2, 384, 736, 128
    q_heads, kv_heads = 4, 1  # MQA-shaped packed QKV: [Q x4 | K x1 | V x1]
    qk_dim = (q_heads + kv_heads) * head_dim
    v_dim = kv_heads * head_dim
    n = qk_dim + v_dim
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    bias = torch.randn((l, n), device=device, dtype=torch.float32)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    pos = (
        torch.arange(m, device=device, dtype=torch.float32)[None, :]
        + torch.tensor([0.0, 2.0**24 - m], device=device)[:, None]
    )
    pos = pos.contiguous()
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float64) / (head_dim // 2)
    )
    freq = make_interleaved_inv_freq(inv_freq, qk_dim, v_dim)

    rope_posfreq_bias_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=tile_N),
        pos=pos,
        freq=freq.expand(l, n),
        bias=bias,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + bias.unsqueeze(-2)
    xqk = x[..., :qk_dim].unflatten(-1, (q_heads + kv_heads, head_dim // 2, 2))
    ang = pos.double()[:, :, None] * inv_freq[None, None, :]  # (l, m, head_dim/2) f64
    c = ang.cos().float()[:, :, None, :]
    s = ang.sin().float()[:, :, None, :]
    ref_qk = torch.empty_like(xqk)
    ref_qk[..., 0] = xqk[..., 0] * c - xqk[..., 1] * s
    ref_qk[..., 1] = xqk[..., 0] * s + xqk[..., 1] * c
    _rel_check(D[..., :qk_dim], ref_qk.reshape(l, m, qk_dim), "QK")
    # V block: the angle-0 rotation is exact in-kernel (MUFU sincos(0) is
    # exactly (0, 1)), so this is plain GEMM + bias.
    _rel_check(D[..., qk_dim:], x[..., qk_dim:], "V")


# Partial rotary (GPT-J / Phi / GLM): only the first rotary_dim of each head
# rotates. Pure data — head_dim= pads each head's freq tail with zeros.
def test_epi_mod_rope_posfreq_partial():
    device = "cuda"
    torch.random.manual_seed(16)
    l, m, k, head_dim, rotary_dim, heads = 2, 384, 736, 128, 64, 6
    n = head_dim * heads
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    bias = torch.randn((l, n), device=device, dtype=torch.float32)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    pos = (
        torch.arange(m, device=device, dtype=torch.float32)[None, :]
        + torch.tensor([0.0, 2.0**24 - m], device=device)[:, None]
    ).contiguous()
    inv_freq = 10000.0 ** (
        -torch.arange(rotary_dim // 2, device=device, dtype=torch.float64) / (rotary_dim // 2)
    )
    freq = make_interleaved_inv_freq(inv_freq, n, head_dim=head_dim)

    rope_posfreq_bias_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=128),
        pos=pos,
        freq=freq.expand(l, n),
        bias=bias,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + bias.unsqueeze(-2)
    xh = x.unflatten(-1, (heads, head_dim))
    xp = xh[..., :rotary_dim].unflatten(-1, (rotary_dim // 2, 2))
    ang = pos.double()[:, :, None] * inv_freq[None, None, :]
    c = ang.cos().float()[:, :, None, :]
    s = ang.sin().float()[:, :, None, :]
    ref_rot = torch.empty_like(xp)
    ref_rot[..., 0] = xp[..., 0] * c - xp[..., 1] * s
    ref_rot[..., 1] = xp[..., 0] * s + xp[..., 1] * c
    ref = torch.cat([ref_rot.reshape(l, m, heads, rotary_dim), xh[..., rotary_dim:]], dim=-1)
    _rel_check(D, ref.reshape(l, m, n), "D")


# YaRN attention factor (DeepSeek-V2/V3, Qwen long-context): the mscale
# multiplies the rotated output — one Scalar operand in the fn.
def test_epi_mod_rope_posfreq_scaled():
    device = "cuda"
    torch.random.manual_seed(16)
    l, m, k, head_dim, heads = 2, 384, 736, 128, 6
    n = head_dim * heads
    mscale = 1.2345
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    bias = torch.randn((l, n), device=device, dtype=torch.float32)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    pos = torch.arange(m, device=device, dtype=torch.float32)[None].expand(l, m).contiguous()
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float64) / (head_dim // 2)
    )
    freq = make_interleaved_inv_freq(inv_freq, n)

    rope_posfreq_scaled_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=128),
        pos=pos,
        freq=freq.expand(l, n),
        bias=bias,
        scale=mscale,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + bias.unsqueeze(-2)
    xp = x.unflatten(-1, (heads, head_dim // 2, 2))
    ang = pos.double()[:, :, None] * inv_freq[None, None, :]
    c = ang.cos().float()[:, :, None, :]
    s = ang.sin().float()[:, :, None, :]
    ref = torch.empty_like(xp)
    ref[..., 0] = (xp[..., 0] * c - xp[..., 1] * s) * mscale
    ref[..., 1] = (xp[..., 0] * s + xp[..., 1] * c) * mscale
    _rel_check(D, ref.reshape(l, m, n), "D")


# xPos on a packed QKV projection: opposite decay signs for Q (+) and K (-)
# are per-column data in the logz table; the V block is neither rotated nor
# scaled (zero freq, zero logz — both exact identities).
def test_epi_mod_xpos_posfreq_packed_qkv():
    device = "cuda"
    torch.random.manual_seed(16)
    l, m, k, head_dim = 2, 384, 736, 128
    q_heads, kv_heads = 4, 1
    q_dim, k_dim, v_dim = q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim
    n = q_dim + k_dim + v_dim
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    bias = torch.randn((l, n), device=device, dtype=torch.float32)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    pos = (
        torch.arange(m, device=device, dtype=torch.float32)[None, :]
        + torch.tensor([0.0, 8192.0], device=device)[:, None]
    ).contiguous()
    dpos = ((pos - 4096.0) / 512.0).contiguous()  # offset/rescaled decay exponent
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float64) / (head_dim // 2)
    )
    freq = make_interleaved_inv_freq(inv_freq, q_dim + k_dim, v_dim)
    logz = make_xpos_log_scale(head_dim, q_dim, k_dim, v_dim, device=device)

    xpos_posfreq_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=128),
        pos=pos,
        dpos=dpos,
        freq=freq.expand(l, n),
        logz=logz.expand(l, n),
        bias=bias,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + bias.unsqueeze(-2)
    xqk = x[..., : q_dim + k_dim].unflatten(-1, (q_heads + kv_heads, head_dim // 2, 2))
    ang = pos.double()[:, :, None] * inv_freq[None, None, :]
    c = ang.cos().float()[:, :, None, :]
    s = ang.sin().float()[:, :, None, :]
    rot = torch.empty_like(xqk)
    rot[..., 0] = xqk[..., 0] * c - xqk[..., 1] * s
    rot[..., 1] = xqk[..., 0] * s + xqk[..., 1] * c
    j2 = torch.arange(0, head_dim, 2, dtype=torch.float64, device=device)
    zeta = (j2 + 0.4 * head_dim) / (1.4 * head_dim)  # (head_dim/2,)
    z = zeta[None, None, None, :, None] ** dpos.double()[:, :, None, None, None]
    sign = torch.where(
        torch.arange(q_heads + kv_heads, device=device) < q_heads, 1.0, -1.0
    ).double()[None, None, :, None, None]
    ref_qk = (rot.double() * z**sign).float()
    ref = torch.cat([ref_qk.reshape(l, m, q_dim + k_dim), x[..., q_dim + k_dim :]], dim=-1)
    _rel_check(D, ref.reshape(l, m, n), "D")


# mRoPE (Qwen2-VL): head-dim sections rotate by different position axes. The
# section select lives in the per-axis freq tables (zero outside the section),
# so the kernel is a three-term angle dot product — pure data.
def test_epi_mod_mrope_posfreq():
    device = "cuda"
    torch.random.manual_seed(16)
    l, m, k, head_dim, heads = 2, 384, 736, 128, 6
    sections = (16, 24, 24)  # pairs per axis, Qwen2-VL style
    n = head_dim * heads
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    bias = torch.randn((l, n), device=device, dtype=torch.float32)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    # three independent position streams (t large to stress the compensation)
    pos = {
        name: torch.randint(0, hi, (l, m), device=device).float().contiguous()
        for name, hi in [("pos_t", 2**24), ("pos_h", 1024), ("pos_w", 1024)]
    }
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float64) / (head_dim // 2)
    )
    freq_t, freq_h, freq_w = make_mrope_inv_freq(inv_freq, sections, n)

    mrope_posfreq_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=128),
        freq_t=freq_t.expand(l, n),
        freq_h=freq_h.expand(l, n),
        freq_w=freq_w.expand(l, n),
        bias=bias,
        **pos,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) + bias.unsqueeze(-2)
    xp = x.unflatten(-1, (heads, head_dim // 2, 2))
    # reference: pair j uses the position axis of its section
    sec_of_pair = torch.repeat_interleave(
        torch.arange(3, device=device), torch.tensor(sections, device=device)
    )  # (head_dim/2,)
    pos_stack = torch.stack(
        [pos["pos_t"], pos["pos_h"], pos["pos_w"]], dim=-1
    ).double()  # (l, m, 3)
    ang = pos_stack[:, :, sec_of_pair] * inv_freq[None, None, :]  # (l, m, head_dim/2)
    c = ang.cos().float()[:, :, None, :]
    s = ang.sin().float()[:, :, None, :]
    ref = torch.empty_like(xp)
    ref[..., 0] = xp[..., 0] * c - xp[..., 1] * s
    ref[..., 1] = xp[..., 0] * s + xp[..., 1] * c
    _rel_check(D, ref.reshape(l, m, n), "D")


def _qknorm_ref(x, w, eps):
    head_dim = w.shape[0]
    xh = x.unflatten(-1, (-1, head_dim))
    rstd = torch.rsqrt(xh.float().pow(2).mean(-1, keepdim=True) + eps)
    return (xh * rstd * w).reshape(x.shape)


def _quack_capability():
    # QUACK_ARCH-aware (CI runs e.g. SM120 dispatch on H100 runners); the
    # torch capability would report the physical GPU and mis-skip.
    from quack.cute_dsl_utils import get_device_capacity

    return get_device_capacity(torch.device("cuda"))[0]


def _skip_unless_acc_prepass():
    if _quack_capability() not in (9, 10, 11, 12):
        pytest.skip("acc prepass needs a re-readable accumulator (SM90/SM100/SM110/SM120)")


# (tile_N, head_dim): one head per tile, several heads per tile, and a
# head_dim below the SM90 epi-tile N extent — each exercises a different
# (row, head) smem indexing shape in HeadRstd. pingpong (SM90): the two
# warpgroups' epilogues are strictly exclusive (TMA drain before the epi
# barrier hand-off), so the temporally-shared stats smem must stay correct.
@pytest.mark.parametrize(
    "tile_N,head_dim,pingpong",
    [(128, 128, False), (256, 128, False), (128, 64, False), (128, 128, True), (128, 64, True)],
)
def test_epi_mod_qknorm_prepass(tile_N, head_dim, pingpong):
    _skip_unless_acc_prepass()
    if pingpong and _quack_capability() not in (9, 12):
        pytest.skip("pingpong is an SM90/SM120 schedule")
    device = "cuda"
    torch.random.manual_seed(17)
    l, m, k, heads = 2, 384, 736, 512 // head_dim
    n = head_dim * heads
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    w = torch.randn(head_dim, device=device, dtype=torch.float32).abs() + 0.5
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    rstd_out = torch.empty((l, m, heads), device=device, dtype=torch.float32)

    qknorm_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=tile_N, pingpong=pingpong),
        qk=w,
        w=w.repeat(heads),
        rstd_out=rstd_out,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    _rel_check(D, _qknorm_ref(x, w, 1e-6), "D")
    # the GroupedColStatsOut companion: finalized rstd per (row, head)
    rstd_ref = torch.rsqrt(x.unflatten(-1, (heads, head_dim)).pow(2).mean(-1) + 1e-6)
    _rel_check(rstd_out, rstd_ref, "rstd_out", tol=1e-3)

    if tile_N == 128 and head_dim == 128 and not pingpong:
        # The weightless primitive: acc * rstd alone. qk's host arg is only
        # the group width — the plain-int form.
        head_rmsnorm_epi(
            A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=tile_N), qk=head_dim
        )
        _rel_check(D, _qknorm_ref(x, torch.ones_like(w), 1e-6), "D (unweighted)")


@pytest.mark.parametrize(
    "n,tile_N,head_dim",
    [
        (192, 128, 128),  # GEMM N ends with a partial head
        (128, 96, 64),  # a CTA tile would split a head across tiles
    ],
)
def test_epi_mod_qknorm_rejects_partial_head_groups(n, tile_N, head_dim):
    """Grouped stats require complete heads even when rstd_out is absent."""
    _skip_unless_acc_prepass()
    device = "cuda"
    l, m, k = 1, 128, 64
    A = torch.empty((l, m, k), device=device, dtype=torch.bfloat16)
    B = torch.empty((l, n, k), device=device, dtype=torch.bfloat16)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    descriptor = torch.empty(head_dim, device=device, dtype=torch.float32)
    weight = torch.empty(n, device=device, dtype=torch.float32)

    with pytest.raises(ValueError, match="stats group width .* must divide"):
        qknorm_epi._gemm(
            A,
            B.mT,
            D,
            config=_tile(tile_m=128, tile_n=tile_N),
            epi_args={"qk": descriptor, "w": weight},
        )


def test_epi_mod_scaled_exp_prepass_stats_out():
    """The companion folds raw max planes and finalizes directly to gmem."""
    _skip_unless_acc_prepass()
    device = "cuda"
    torch.random.manual_seed(41)
    l, m, n, k, tile_N = 1, 128, 256, 64, 128
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16)
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    sum_exp = torch.empty((l, m, n // tile_N), device=device, dtype=torch.float32)
    max_log2_out = torch.empty_like(sum_exp)
    group_descriptor = torch.empty(tile_N, device=device, dtype=torch.float32)

    scaled_exp_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=tile_N),
        max_log2=group_descriptor,
        sum_exp=sum_exp,
        max_log2_out=max_log2_out,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float()).unflatten(-1, (-1, tile_N))
    max_log2_ref = torch.round(x.amax(-1) * LOG2E)
    e_ref = torch.exp2(x * LOG2E - max_log2_ref[..., None])
    assert torch.equal(max_log2_out, max_log2_ref)
    _rel_check(sum_exp, e_ref.sum(-1), "sum_exp", tol=2e-3)
    _rel_check(D.unflatten(-1, (-1, tile_N)), e_ref, "D")


@pytest.mark.parametrize("n", [512, 456])
def test_epi_mod_scaled_exp_target(n):
    """scaled_exp_target_epi: the two-phase stable-exp epilogue composed with
    the target-logit ColVecSelect — the raw f32 accumulator at each row's
    target column (the linear-CE glue's exact Zy, no per-row dot recompute)
    alongside E / sum_exp / max_log2_out."""
    from quack.epilogue.scaled_exp import scaled_exp_target_epi

    _skip_unless_acc_prepass()
    device = "cuda"
    torch.random.manual_seed(42)
    m, k, tile_N = 256, 96, 128
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16)
    if n % tile_N:
        # A zero-filled OOB logit must neither win the max nor enter the sum.
        A[:, 0], B[:, 0] = 1, -128
    D = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    n_tiles = -(-n // tile_N)
    sum_exp = torch.empty((m, n_tiles), device=device, dtype=torch.float32)
    max_log2_out = torch.empty_like(sum_exp)
    target = torch.randint(0, n, (m,), device=device, dtype=torch.int64)
    target[:4] = torch.tensor([0, n - 1, tile_N - 1, tile_N], device=device)
    target[4] = -100  # ignore row: buffer must stay untouched
    sentinel = -54321.0
    target_logit = torch.full((m,), sentinel, device=device, dtype=torch.float32)

    scaled_exp_target_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=tile_N),
        max_log2=tile_N,
        sum_exp=sum_exp,
        max_log2_out=max_log2_out,
        target=target,
        target_logit=target_logit,
    )

    x = torch.einsum("mk,nk->mn", A.float(), B.float())
    xt = torch.nn.functional.pad(x, (0, n_tiles * tile_N - n), value=-math.inf)
    xt = xt.unflatten(-1, (-1, tile_N))
    max_log2_ref = torch.round(xt.amax(-1) * LOG2E)
    e_ref = torch.exp2(xt * LOG2E - max_log2_ref[..., None])
    assert torch.equal(max_log2_out, max_log2_ref)
    _rel_check(sum_exp, e_ref.sum(-1), "sum_exp", tol=2e-3)
    _rel_check(D, e_ref.flatten(1)[:, :n], "D")
    zy_ref = x.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    valid = target >= 0
    err = (target_logit[valid] - zy_ref[valid]).abs().max().item()
    assert err < 1e-2, f"target_logit err {err}"
    assert target_logit[4] == sentinel, "ignore row must stay untouched"


@pytest.mark.parametrize("tma,save_preact", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("pingpong", [False, True])
def test_epi_mod_qknorm_rope_prepass(pingpong, tma, save_preact):
    _skip_unless_acc_prepass()
    if pingpong and _quack_capability() not in (9, 12):
        pytest.skip("pingpong is an SM90/SM120 schedule")
    device = "cuda"
    torch.random.manual_seed(18)
    l, m, k, head_dim, heads = 2, 384, 736, 128, 4
    n = head_dim * heads
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    w = torch.randn(head_dim, device=device, dtype=torch.float32).abs() + 0.5
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    pos = torch.arange(m, device=device, dtype=torch.float32)
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float32) / (head_dim // 2)
    )
    ang = pos[:, None] * inv_freq[None, :]
    table = torch.stack([ang.cos(), ang.sin()], dim=-1).reshape(m, head_dim).contiguous()

    mod = qk_rope_epi if tma else qk_rope_ldg_epi
    outputs = {"D": D}
    if save_preact:
        # A paired output can save both lanes at accumulator precision.
        outputs["preact"] = torch.empty_like(D, dtype=torch.float32)
    mod(
        A,
        B.mT,
        out=outputs,
        config=_tile(tile_m=128, tile_n=128, pingpong=pingpong),
        cs=table,
        qk=w,
        w=w.repeat(heads),
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    if save_preact:
        torch.testing.assert_close(outputs["preact"], x, atol=1e-5, rtol=1e-5)
    y = _qknorm_ref(x, w, 1e-6)
    yp = y.unflatten(-1, (heads, head_dim // 2, 2))
    c = ang.cos()[None, :, None, :]
    s = ang.sin()[None, :, None, :]
    ref = torch.empty_like(yp)
    ref[..., 0] = yp[..., 0] * c - yp[..., 1] * s
    ref[..., 1] = yp[..., 0] * s + yp[..., 1] * c
    _rel_check(D, ref.reshape(l, m, n), "D")


@pytest.mark.parametrize("split_k_mode", ["serial", "parallel"])
@pytest.mark.parametrize("split_k", [2, 5])
def test_epi_mod_split_k_norm_gelu(split_k, split_k_mode):
    """Plain (non-prepass) epi mod under fused split-K: row/col operands and an
    aux output must ride the finalizing split's epilogue only."""
    from quack.gemm_config import SplitKMode

    device = "cuda"
    torch.random.manual_seed(23)
    l, m, k, n = 2, 256, 4096, 512
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    postact = torch.empty_like(D)
    rstd = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5
    weight = torch.randn((l, n), device=device, dtype=torch.float32)

    norm_gelu(
        A,
        B.mT,
        out={"D": D, "postact": postact},
        config=_tile(tile_m=128, tile_n=256),
        split_k=split_k,
        split_k_mode=SplitKMode[split_k_mode.upper()],
        rstd=rstd,
        weight=weight,
    )

    x_ref = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    x_ref = x_ref * rstd.unsqueeze(-1) * weight.unsqueeze(-2)
    _rel_check(D, x_ref, "D")
    _rel_check(postact, torch.nn.functional.gelu(x_ref, approximate="tanh"), "postact")


@pytest.mark.parametrize("split_k_mode", ["serial", "parallel"])
@pytest.mark.parametrize("split_k", [2, 5])
def test_epi_mod_qknorm_prepass_split_k(split_k, split_k_mode):
    """Acc prepass under fused split-K: the finalizer's folding load_acc_subtile
    completes the accumulator BEFORE the prepass statistics sweep, so the
    per-head RMS stats must match the full-K reference (this is the lifted
    'acc prepass reads the raw accumulator' restriction)."""
    _skip_unless_acc_prepass()
    from quack.gemm_config import SplitKMode

    device = "cuda"
    torch.random.manual_seed(29)
    l, m, k, head_dim, heads = 2, 384, 4096, 128, 4
    n = head_dim * heads
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    w = torch.randn(head_dim, device=device, dtype=torch.float32).abs() + 0.5
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)

    def run():
        qknorm_epi(
            A,
            B.mT,
            out={"D": D},
            config=_tile(tile_m=128, tile_n=128),
            split_k=split_k,
            split_k_mode=SplitKMode[split_k_mode.upper()],
            qk=w,
            w=w.repeat(heads),
        )
        return D.clone()

    out = run()
    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    _rel_check(out, _qknorm_ref(x, w, 1e-6), "D")
    if split_k_mode == "serial":
        # Turnstile-ordered commits: bitwise run-to-run determinism.
        for _ in range(2):
            assert torch.equal(run(), out), "serial split-k must be deterministic"


def test_epi_mod_qknorm_rope_prepass_split_k():
    """Prepass + TMA-staged rope table + fused serial split-K in one kernel."""
    _skip_unless_acc_prepass()
    from quack.gemm_config import SplitKMode

    device = "cuda"
    torch.random.manual_seed(31)
    l, m, k, head_dim, heads = 2, 384, 4096, 128, 4
    n = head_dim * heads
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    w = torch.randn(head_dim, device=device, dtype=torch.float32).abs() + 0.5
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    pos = torch.arange(m, device=device, dtype=torch.float32)
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float32) / (head_dim // 2)
    )
    ang = pos[:, None] * inv_freq[None, :]
    table = torch.stack([ang.cos(), ang.sin()], dim=-1).reshape(m, head_dim).contiguous()

    qk_rope_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=128),
        split_k=4,
        split_k_mode=SplitKMode.SERIAL,
        cs=table,
        qk=w,
        w=w.repeat(heads),
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    y = _qknorm_ref(x, w, 1e-6)
    yp = y.unflatten(-1, (heads, head_dim // 2, 2))
    c = ang.cos()[None, :, None, :]
    s = ang.sin()[None, :, None, :]
    ref = torch.empty_like(yp)
    ref[..., 0] = yp[..., 0] * c - yp[..., 1] * s
    ref[..., 1] = yp[..., 0] * s + yp[..., 1] * c
    _rel_check(D, ref.reshape(l, m, n), "D")


def test_epi_mod_split_k_separate_rejected():
    from quack.gemm_config import SplitKMode

    device = "cuda"
    A = torch.empty((1, 128, 512), device=device, dtype=torch.bfloat16)
    B = torch.empty((1, 128, 512), device=device, dtype=torch.bfloat16)
    D = torch.empty((1, 128, 128), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="SEPARATE"):
        relu_mod(
            A,
            B.mT,
            out={"D": D, "postact": torch.empty_like(D)},
            config=_tile(tile_m=128, tile_n=128),
            split_k=2,
            split_k_mode=SplitKMode.SEPARATE,
        )


def test_epi_mod_rms_block_pipeline():
    """(1)+(2): GEMM+residual+partial-rms -> host rstd -> GEMM+rstd+swiglu,
    validated end-to-end against a torch reference of the whole block."""
    device = "cuda"
    torch.random.manual_seed(19)
    l, m, k1, n1, pairs = 2, 384, 736, 1024, 512
    tile_N1, eps = 256, 1e-6
    x = torch.randn((l, m, k1), device=device, dtype=torch.bfloat16) / math.sqrt(k1) * 4
    W1 = torch.randn((l, n1, k1), device=device, dtype=torch.bfloat16) / math.sqrt(k1) * 4
    resid = torch.randn((l, m, n1), device=device, dtype=torch.bfloat16)
    w = torch.randn((l, n1), device=device, dtype=torch.float32).abs() + 0.5
    W2 = torch.randn((l, 2 * pairs, n1), device=device, dtype=torch.bfloat16) / math.sqrt(n1)

    # GEMM1: P = (x@W1 + resid) * w, resid_out, sqsum partials
    P = torch.empty((l, m, n1), device=device, dtype=torch.bfloat16)
    resid_out = torch.empty_like(P)
    n_tiles = n1 // tile_N1
    sqsum = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)
    rms_partial_epi(
        x,
        W1.mT,
        out={"D": P, "resid_out": resid_out},
        config=_tile(tile_m=128, tile_n=tile_N1),
        weight=w,
        sqsum=sqsum,
        c=resid,
    )
    # host-side rstd finalize (stands in for rms_final_reduce)
    rstd = torch.rsqrt(sqsum.sum(-1) / n1 + eps)  # (l, m)

    # GEMM2: postact = swiglu((P @ W2^T) * rstd)
    postact = torch.empty((l, m, pairs), device=device, dtype=torch.bfloat16)
    rstd_swiglu_epi(
        P,
        W2.mT,
        out={"postact": postact},
        config=_tile(tile_m=128, tile_n=256),
        store_d=False,
        rstd=rstd,
    )

    # torch reference of the whole block
    y_ref = torch.einsum("lmk,lnk->lmn", x.float(), W1.float()) + resid.float()
    rstd_ref = torch.rsqrt(y_ref.pow(2).mean(-1) + eps)
    yhat = y_ref * rstd_ref.unsqueeze(-1) * w.unsqueeze(-2)
    h = torch.einsum("lmn,lpn->lmp", yhat, W2.float())
    ref = torch.nn.functional.silu(h[..., 0::2]) * h[..., 1::2]
    _rel_check(resid_out, y_ref, "resid_out")
    _rel_check(P, y_ref * w.unsqueeze(-2), "P (weighted, rstd deferred)")
    err = (rstd - rstd_ref).abs().max().item()
    assert err < 1e-3, f"rstd err {err}"
    # bf16 P + bf16 GEMM2 accumulate the block error; bound vs a bf16-P baseline
    h_bf = torch.einsum("lmn,lpn->lmp", (P.float() * rstd.unsqueeze(-1)), W2.float())
    ref_bf = torch.nn.functional.silu(h_bf[..., 0::2]) * h_bf[..., 1::2]
    _rel_check(postact, ref_bf, "postact vs bf16-chain ref")
    assert (ref_bf - ref).abs().max().item() < 0.3, "sanity: chain refs should be close"


def test_epi_mod_rms_bwd_link():
    """(3): the rmsnorm-backward link — dgrad GEMM + saved-prenorm TileLoad +
    rstd colvec + w rowvec + correction-dot partials; assembled dx checked
    against torch autograd of rmsnorm."""
    device = "cuda"
    torch.random.manual_seed(20)
    l, m, k, n = 2, 384, 512, 1024
    tile_N, eps = 256, 1e-6
    dz = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    W2t = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    y = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)  # saved pre-norm
    w = torch.randn((l, n), device=device, dtype=torch.float32).abs() + 0.5
    rstd = torch.rsqrt(y.float().pow(2).mean(-1) + eps)  # (l, m)

    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = n // tile_N
    dots = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)
    rms_bwd_partial_epi(
        dz,
        W2t.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=tile_N),
        y=y,
        rstd=rstd,
        w=w,
        dots=dots,
    )

    dyhat = torch.einsum("lmk,lnk->lmn", dz.float(), W2t.float())
    t = dyhat * w.unsqueeze(-2)
    xhat = y.float() * rstd.unsqueeze(-1)
    _rel_check(D, t * rstd.unsqueeze(-1), "D (= rstd*t)")
    _rel_check(dots, (t * xhat).unflatten(-1, (n_tiles, tile_N)).sum(-1), "dots", tol=1e-3)

    # Assemble the final dx from the kernel outputs and check vs autograd.
    dx = D.float() - xhat * rstd.unsqueeze(-1) * (dots.sum(-1) / n).unsqueeze(-1)
    yg = y.float().detach().requires_grad_()
    out = yg * torch.rsqrt(yg.pow(2).mean(-1, keepdim=True) + eps) * w.unsqueeze(-2)
    out.backward(dyhat)
    err = (dx - yg.grad).abs().max().item()
    scale = yg.grad.abs().max().item()
    assert err < 2e-2 * scale + 1e-2, f"assembled dx vs autograd: {err} (scale {scale})"


# ── Varlen through the fn frontend ───────────────────────────────────────────


def _varlen_setup(seqlens, k, n, device, seed):
    torch.random.manual_seed(seed)
    total_m = sum(seqlens)
    cu = torch.tensor(
        [0, *torch.tensor(seqlens).cumsum(0).tolist()], device=device, dtype=torch.int32
    )
    A = torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((len(seqlens), n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    return total_m, cu, A, B


def _varlen_ref_x(A, B, cu):
    xs = []
    for b in range(B.shape[0]):
        xs.append(torch.einsum("mk,nk->mn", A[cu[b] : cu[b + 1]].float(), B[b].float()))
    return torch.cat(xs, dim=0)


def test_epi_mod_varlen_norm_gelu():
    """Varlen: rank-1 colvec (total_m,), per-segment rowvec, aux TileStore."""
    device = "cuda"
    seqlens, k, n = [200, 184], 736, 1024
    total_m, cu, A, B = _varlen_setup(seqlens, k, n, device, 21)
    D = torch.empty((total_m, n), device=device, dtype=torch.bfloat16)
    postact = torch.empty_like(D)
    rstd = torch.rand(total_m, device=device, dtype=torch.float32) + 0.5  # rank-1 varlen colvec
    weight = torch.randn((len(seqlens), n), device=device, dtype=torch.float32)

    norm_gelu(
        A,
        B.mT,
        out={"D": D, "postact": postact},
        config=_tile(tile_m=128, tile_n=256),
        cu_seqlens_m=cu,
        rstd=rstd,
        weight=weight,
    )

    x = _varlen_ref_x(A, B, cu)
    wfull = torch.cat([weight[b].expand(seqlens[b], n) for b in range(len(seqlens))], dim=0)
    ref = x * rstd.unsqueeze(-1) * wfull
    _rel_check(D, ref, "D")
    _rel_check(postact, torch.nn.functional.gelu(ref, approximate="tanh"), "postact")


def test_epi_mod_varlen_rms_partial():
    """Varlen: C residual + aux + ColVecReduce partials, all (total_m, ...)."""
    device = "cuda"
    seqlens, k, n, tile_N = [200, 184], 512, 768, 192
    total_m, cu, A, B = _varlen_setup(seqlens, k, n, device, 22)
    resid = torch.randn((total_m, n), device=device, dtype=torch.bfloat16)
    w = torch.randn((len(seqlens), n), device=device, dtype=torch.float32)
    D = torch.empty((total_m, n), device=device, dtype=torch.bfloat16)
    resid_out = torch.empty_like(D)
    n_tiles = n // tile_N
    sqsum = torch.empty((total_m, n_tiles), device=device, dtype=torch.float32)

    rms_partial_epi(
        A,
        B.mT,
        out={"D": D, "resid_out": resid_out},
        config=_tile(tile_m=128, tile_n=tile_N),
        cu_seqlens_m=cu,
        weight=w,
        sqsum=sqsum,
        c=resid,
    )

    y = _varlen_ref_x(A, B, cu) + resid.float()
    wfull = torch.cat([w[b].expand(seqlens[b], n) for b in range(len(seqlens))], dim=0)
    _rel_check(resid_out, y, "resid_out")
    _rel_check(D, y * wfull, "D")
    _rel_check(sqsum, (y * y).unflatten(-1, (n_tiles, tile_N)).sum(-1), "sqsum", tol=1e-3)


@pytest.mark.parametrize("use_tma", [False, True])
def test_epi_mod_varlen_rope(use_tma):
    """Varlen RoPE — both LDG (rope_table_ldg_epi) and TMA (rope_table_epi) ops."""
    device = "cuda"
    seqlens, k, head_dim, heads = [200, 184], 736, 128, 4
    n = head_dim * heads
    total_m, cu, A, B = _varlen_setup(seqlens, k, n, device, 23)
    D = torch.empty((total_m, n), device=device, dtype=torch.bfloat16)
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float32) / (head_dim // 2)
    )
    # per-token position restarting each segment, gathered into the table
    pos = torch.cat([torch.arange(s, device=device, dtype=torch.float32) for s in seqlens])
    ang = pos[:, None] * inv_freq[None, :]  # (total_m, head_dim/2)
    table = torch.stack([ang.cos(), ang.sin()], dim=-1).reshape(total_m, head_dim).contiguous()

    mod = rope_table_epi if use_tma else rope_table_ldg_epi
    mod(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=128),
        cu_seqlens_m=cu,
        cs=table,
        bias=torch.zeros((len(seqlens), n), device=device, dtype=torch.float32),
    )

    x = _varlen_ref_x(A, B, cu)
    xp = x.unflatten(-1, (heads, head_dim // 2, 2))
    c = ang.cos()[:, None, :]
    s = ang.sin()[:, None, :]
    ref = torch.empty_like(xp)
    ref[..., 0] = xp[..., 0] * c - xp[..., 1] * s
    ref[..., 1] = xp[..., 0] * s + xp[..., 1] * c
    _rel_check(D, ref.reshape(total_m, n), "D")


def _rope_ldg_sink_fn(acc, cs):
    # Return cs itself in the sink so any stale non-zero OOB cos/sin from an
    # earlier epi_m subtile (buf0/buf1 reuse on SM90) immediately contaminates the sum.
    return {"D": acc * cs, "cs_sum": cs}


_rope_ldg_sink_mod = gemm_epilogue(
    ops={"cs": rotary_cos_sin_load("cs", tma=False)},
    reduces={"cs_sum": RowVecReduce("cs_sum")},
)(_rope_ldg_sink_fn)


def test_epi_mod_varlen_rope_ldg_rezero_oob():
    """Ragged varlen_m tile with 3 M subtiles on SM90 (tile_M=192, epi_M=64, limit_m=140):
    reused buf0 (epi_m=0 -> epi_m=2) must re-zero OOB rows instead of leaking epi_m=0's cos/sin."""
    from quack.gemm_config import GemmConfig

    device = "cuda"
    cap = _quack_capability()
    seqlens, k, head_dim, heads = [140, 80], 256, 128, 2
    n = head_dim * heads
    total_m, cu, A, B = _varlen_setup(seqlens, k, n, device, 24)
    # Non-zero cos/sin everywhere so any leaked OOB row changes the column sum unmistakably.
    table = torch.full((total_m, head_dim), 1.5, device=device, dtype=torch.float32)
    cfg = (
        GemmConfig(
            tile_m=192,
            tile_n=128,
            cluster_m=1,
            cluster_n=1,
            pingpong=True,
            is_dynamic_persistent=False,
            device_capacity=9,
        )
        if cap == 9
        else None
    )
    res = _rope_ldg_sink_mod(A, B.mT, cu_seqlens_m=cu, config=cfg, tuned=False, cs=table)
    torch.testing.assert_close(
        res["cs_sum"][0],
        torch.full((n,), 140 * 1.5, device=device, dtype=torch.float32),
        atol=1e-3,
        rtol=1e-3,
    )
    torch.testing.assert_close(
        res["cs_sum"][1],
        torch.full((n,), 80 * 1.5, device=device, dtype=torch.float32),
        atol=1e-3,
        rtol=1e-3,
    )


def test_epi_mod_varlen_k_rope_tma_and_plan_default():
    """RotaryCosSinTMALoad with varlen_k (shared rank-2 table) and EpiMod.plan(config=None)."""
    device = "cuda"
    torch.random.manual_seed(25)
    seqlens_k = [96, 160]
    L, m, head_dim, heads = len(seqlens_k), 128, 128, 2
    n = head_dim * heads
    total_k = sum(seqlens_k)
    cu_k = torch.tensor([0, 96, 256], dtype=torch.int32, device=device)
    A = (
        (torch.randn((m, total_k), device=device, dtype=torch.bfloat16) / math.sqrt(total_k))
        .T.contiguous()
        .T
    )
    B = torch.randn((total_k, n), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float32) / (head_dim // 2)
    )
    ang = torch.arange(m, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    table = torch.stack([ang.cos(), ang.sin()], dim=-1).reshape(m, head_dim).contiguous()
    bias = torch.zeros((L, n), device=device, dtype=torch.float32)
    out = torch.empty((L, m, n), device=device, dtype=torch.bfloat16)

    # plan(config=None) must use select_valid_config (respecting tile_n_valid on SM90)
    plan = rope_table_epi.plan(A, B, out={"D": out}, cu_seqlens_k=cu_k, cs=table, bias=bias)
    plan.run(A, B, out={"D": out}, cu_seqlens_k=cu_k, cs=table, bias=bias)

    x = torch.stack(
        [
            A[:, s:e].float() @ B[s:e, :].float()
            for s, e in zip(cu_k[:-1].tolist(), cu_k[1:].tolist())
        ]
    )
    xp = x.unflatten(-1, (heads, head_dim // 2, 2))
    c, s = ang.cos()[None, :, None, :], ang.sin()[None, :, None, :]
    ref = torch.empty_like(xp)
    ref[..., 0] = xp[..., 0] * c - xp[..., 1] * s
    ref[..., 1] = xp[..., 0] * s + xp[..., 1] * c
    _rel_check(out, ref.reshape(L, m, n), "D")


# ── Fail-closed semantic keying ──────────────────────────────────────────────


def test_semantic_key_fail_closed_and_protocol():
    """Unsupported captures are rejected loudly; __quack_semantic_key__ opts
    types in; partials/dataclasses key by content (the old best-effort walk
    keyed all partials identically — a silent-collision bug)."""
    import dataclasses
    from functools import partial

    def mint(captured):
        @gemm_epilogue()
        def epi(acc):
            _ = captured
            return {"D": acc}

        return epi

    # 1. Reject: a bare object has no stable semantic representation.
    with pytest.raises(TypeError, match="__quack_semantic_key__"):
        mint(object())

    # 2. Protocol: key changes with the returned value, not object identity.
    class TableCfg:
        def __init__(self, base):
            self.base = base

        def __quack_semantic_key__(self):
            return ("tablecfg", self.base)

    d1 = mint(TableCfg(10000.0)).semantic_digest
    d2 = mint(TableCfg(10000.0)).semantic_digest
    d3 = mint(TableCfg(500.0)).semantic_digest
    assert d1 == d2 and d1 != d3

    # 3. Partials key by (func, args, kwargs) — distinct funcs must differ.
    p_relu = mint(partial(torch.relu))
    p_tanh = mint(partial(torch.tanh))
    assert p_relu.semantic_digest != p_tanh.semantic_digest

    # 4. Dataclasses key by fields.
    @dataclasses.dataclass
    class Cfg:
        eps: float

    assert mint(Cfg(1e-6)).semantic_digest != mint(Cfg(1e-5)).semantic_digest

    # 5. EpiOps implement the protocol as their cache identity.
    op = ColVecReduce("s", combine="max")
    assert op.__quack_semantic_key__() == op.cache_key()


def test_semantic_digest_ignores_extern_library_state():
    """The digest must not depend on runtime-mutable state inside installed
    libraries. cutlass._mlir_helpers.op lazily materializes _DSL_PACKAGE_ROOT(S)
    on the first traced op, so a digest that recursed into cutlass function
    globals differed between "before any compile" and "after a compile" in the
    same process: async-compile workers (which typically compile other keys
    before their lazy first import of quack.epilogue.library) then rejected every
    module-global epilogue ref as "changed while resolving" and every one of
    those keys fell back to an in-process compile."""
    import cutlass._mlir_helpers.op as _op

    from quack.activation import gelu_tanh_approx

    def mint():
        @gemm_epilogue()
        def epi(acc):
            return {"D": gelu_tanh_approx(acc)}

        return epi

    saved = (_op._DSL_PACKAGE_ROOT, _op._DSL_PACKAGE_ROOTS)
    try:
        # State of a process that has never compiled anything.
        _op._DSL_PACKAGE_ROOT, _op._DSL_PACKAGE_ROOTS = "", None
        d_fresh = mint().semantic_digest
        # First framework-frame check (any traced op) populates the roots.
        _op._is_framework_frame.cache_clear()
        _op._is_framework_frame(__file__)
        assert _op._DSL_PACKAGE_ROOTS is not None
        d_after_compile = mint().semantic_digest
    finally:
        _op._DSL_PACKAGE_ROOT, _op._DSL_PACKAGE_ROOTS = saved
        _op._is_framework_frame.cache_clear()
    assert d_fresh == d_after_compile


def test_epi_mod_multi_output_mixed_dtype():
    """Tier-1 unlock: several TileStores from one epilogue, mixed dtypes —
    each op derives its own dtype/copy-atom (no singular aux_out_dtype)."""
    from quack.activation import gelu_tanh_approx, relu

    device = "cuda"
    torch.random.manual_seed(11)

    @gemm_epilogue(outputs=("y1", "y2"))
    def dual_out(acc):
        return {"D": acc, "y1": gelu_tanh_approx(acc), "y2": relu(acc)}

    l, m, n, k = 2, 512, 1024, 736
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    y1 = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    y2 = torch.empty((l, m, n), device=device, dtype=torch.float32)  # mixed dtype
    dual_out(
        A,
        B.mT,
        out={"D": D, "y1": y1, "y2": y2},
        config=_tile(tile_m=128, tile_n=256, cluster_m=_CLUSTER_M),
    )
    ref = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    _rel_check(D, ref, "D")
    _rel_check(y1, torch.nn.functional.gelu(ref, approximate="tanh"), "y1")
    _rel_check(y2, torch.relu(ref), "y2")


def _rowsum_epi_fn(acc, y):
    return {"D": acc, "colsum": (acc, y)}


_rowsum_mod = gemm_epilogue(reduces={"colsum": RowVecReduce("colsum", scaled=True)})(_rowsum_epi_fn)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    "m,tile_M,tile_N,pingpong,cluster_M",
    [
        (384, 128, 256, False, 1),
        (440, 128, 192, False, 1),  # ragged last M tile: OOB rows are add-identity zeros
        (384, 192, 128, True, 1),
        (384, 128, 128, True, 1),
        # SM100 2-CTA MMA: each CTA of the pair owns half of tile_M, and that
        # per-CTA tile is the unit the partial rows count in.
        pytest.param(440, 128, 256, False, 2, marks=_needs_multicast),
    ],
)
def test_epi_mod_rowvec_reduce(batched, m, tile_M, tile_N, pingpong, cluster_M):
    """First RowVecReduce consumer: per-column partials (l, m_tiles, n) of a
    scaled (acc, y) fold — the dgamma building block. Every partial row is
    checked against its own per-CTA M tile, and the buffer starts NaN, so a
    row the kernel never writes fails instead of reading stale memory."""
    if tile_M == 192 and _quack_capability() in (10, 11):
        pytest.skip("tile_M=192 has no SM100/SM110 tcgen05 MMA M-mode (64/128 only)")
    device = "cuda"
    torch.random.manual_seed(21)
    l, n, k = 2, 1024, 512
    shape3 = lambda *s: s if batched else s[1:]
    A = torch.randn(shape3(l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn(shape3(l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    y = torch.randn(shape3(l, m, n), device=device, dtype=torch.bfloat16)
    D = torch.empty(shape3(l, m, n), device=device, dtype=torch.bfloat16)
    cta_tile_M = cta_tile_shape_m(tile_M, cluster_M, _quack_capability())
    m_tiles = (m + cta_tile_M - 1) // cta_tile_M
    colsum = torch.full(shape3(l, m_tiles, n), float("nan"), device=device)

    _rowsum_mod(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=tile_M, tile_n=tile_N, cluster_m=cluster_M, pingpong=pingpong),
        y=y,
        colsum=colsum,
    )

    eq = "lmk,lnk->lmn" if batched else "mk,nk->mn"
    x = torch.einsum(eq, A.float(), B.float())
    prod = x * y.float()
    pad = m_tiles * cta_tile_M - m
    if pad:
        prod = torch.nn.functional.pad(prod, (0, 0, 0, pad))
    ref = prod.unflatten(-2, (m_tiles, cta_tile_M)).sum(-2)
    _rel_check(D, x, "D")
    _rel_check(colsum, ref, "colsum", tol=1e-3)


def _colsum_epi_fn(acc):
    return {"D": acc, "colsum": acc}


_colsum_mod = gemm_epilogue(reduces={"colsum": RowVecReduce("colsum")})(_colsum_epi_fn)


@_needs_multicast
@pytest.mark.parametrize("route", ["eager", "compile", "compile_out"])
def test_epi_mod_sink_alloc_ignores_config_device_capacity(route):
    """Sink partials the frontend allocates are counted in per-CTA M tiles,
    and those depend on the device. ``GemmConfig.device_capacity`` only says
    which arch a config was tuned for: it defaults to 9 and a caller's config
    is used as-is. Sizing from it on SM100 with cluster_M=2 allocated half the
    rows the kernel writes, and the call failed before launch with
    ``ValueError: colsum must have shape (8, 768), got (4, 768)``.

    The tag here is set to an arch whose per-CTA tile differs from the
    device's, so a site that reads it fails on SM90 and SM100 alike. Routes:
    eager (``EpiMod._alloc_sinks``), torch.compile with graph-owned partials
    (``_alloc_outs_from_meta``), and torch.compile with ``out=``, where
    ``compile_call`` allocates the partials itself."""
    cap = _quack_capability()
    tile_M, cluster_M = 128, 2
    tag = 9 if cap in (10, 11) else 10
    assert cta_tile_shape_m(tile_M, cluster_M, tag) != cta_tile_shape_m(tile_M, cluster_M, cap)
    cfg = GemmConfig(
        tile_m=tile_M,
        tile_n=256,
        pingpong=False,
        is_dynamic_persistent=False,
        cluster_m=cluster_M,
        device_capacity=tag,
    )
    torch.manual_seed(0)
    m, n, k = 391, 768, 256  # M ragged against both candidate per-CTA tiles
    A = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8
    B = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) / 8
    if route == "eager":
        colsum = _colsum_mod(A, B, config=cfg)["colsum"]
    elif route == "compile":
        fn = lambda a, b: _colsum_mod(a, b, config=cfg)["colsum"]  # noqa: E731
        colsum = torch.compile(fn, fullgraph=True)(A, B)
    else:
        fn = lambda a, b, d: _colsum_mod(a, b, config=cfg, out={"D": d})["colsum"]  # noqa: E731
        D = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        colsum = torch.compile(fn, fullgraph=True)(A, B, D)
    ref = (A.float() @ B.float()).sum(0)
    torch.testing.assert_close(colsum, ref, rtol=1e-3, atol=1e-1)


class _ButterflyRowVecReduce(RowVecReduce):
    # Current layouts all admit swap shuffles. The override travels with the
    # op to compile workers, and the subclass gives it a distinct cache key.
    def _swap_shuffle_stride(self, lane_layout_MN):
        assert cute.size(lane_layout_MN, mode=[0]) > 1, "need multiple M lanes for butterfly"
        return None


@pytest.mark.parametrize("combine", ["add", "max"])
def test_epi_mod_rowvec_reduce_butterfly_fallback(combine):
    @gemm_epilogue(reduces={"bfly": _ButterflyRowVecReduce("bfly", combine=combine)})
    def bfly_mod(acc):
        return {"D": acc, "bfly": acc}

    cfg = GemmConfig(
        tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=False, cluster_m=_CLUSTER_M
    )
    cta = cta_tile_shape_m(cfg.tile_m, cfg.cluster_m, _quack_capability())
    torch.manual_seed(0)
    m, n, k = 4 * cta + 13, 704, 256
    A = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 8
    B = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) / 8
    ref = A.float() @ B.float()
    out = bfly_mod(A, B, config=cfg)["bfly"]
    if combine == "add":
        torch.testing.assert_close(out, ref.sum(0), rtol=1e-3, atol=1e-1)
    else:
        torch.testing.assert_close(out, ref.amax(0), rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("last", [False, True])
def test_epi_mod_rms_bwd_apply(last):
    """Deferred-rstd norm-bwd apply (mid-stack / final boundary): closed-form
    D and dgamma partials; the full-chain semantics are pinned by the block
    pipeline test."""
    device = "cuda"
    torch.random.manual_seed(22)
    l, m, k, n = 2, 384, 512, 1024
    tile_M, tile_N = 128, 256
    dgu = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    Wt = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    y = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)  # saved residual h
    w = torch.randn((l, n), device=device, dtype=torch.float32)
    corr = torch.randn((l, m), device=device, dtype=torch.float32) * 0.1
    c = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)  # residual grad

    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    m_tiles = m // tile_M
    dw = torch.empty((l, m_tiles, n), device=device, dtype=torch.float32)
    mod = rms_bwd_apply_last_epi if last else rms_bwd_apply_epi
    epi_args = dict(y=y, w=w, corr=corr, dw=dw)
    if not last:
        epi_args["c"] = c
    mod(
        dgu,
        Wt.mT,
        out={"D": D},
        config=_tile(tile_m=tile_M, tile_n=tile_N),
        **epi_args,
    )

    da = torch.einsum("lmk,lnk->lmn", dgu.float(), Wt.float())
    ref = da * w.unsqueeze(-2) + y.float() * corr.unsqueeze(-1)
    if not last:
        ref = ref + c.float()
    _rel_check(D, ref, "D")
    dw_ref = (da * y.float()).unflatten(-2, (m_tiles, tile_M)).sum(-2)
    _rel_check(dw, dw_ref, "dw", tol=1e-3)


def test_epi_mod_rms_bwd_entry():
    """Entry-boundary norm bwd (conventional full rmsnorm in fwd): dual sink
    (dots ColVecReduce + dw RowVecReduce); assembled dh checked against torch
    autograd of rmsnorm, dgamma against autograd of the weight."""
    device = "cuda"
    torch.random.manual_seed(23)
    l, m, k, n = 2, 384, 512, 1024
    tile_M, tile_N, eps = 128, 256, 1e-6
    dqkv = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    Wt = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    y = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)  # h0 (embedding out)
    w = torch.randn((l, n), device=device, dtype=torch.float32).abs() + 0.5
    rstd = torch.rsqrt(y.float().pow(2).mean(-1) + eps)
    c = torch.randn((l, m, n), device=device, dtype=torch.bfloat16)  # residual grad

    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles, m_tiles = n // tile_N, m // tile_M
    dots = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)
    dw = torch.empty((l, m_tiles, n), device=device, dtype=torch.float32)
    rms_bwd_entry_epi(
        dqkv,
        Wt.mT,
        out={"D": D},
        config=_tile(tile_m=tile_M, tile_n=tile_N),
        y=y,
        rstd=rstd,
        w=w,
        dots=dots,
        dw=dw,
        c=c,
    )

    da = torch.einsum("lmk,lnk->lmn", dqkv.float(), Wt.float())
    t = da * w.unsqueeze(-2)
    xhat = y.float() * rstd.unsqueeze(-1)
    _rel_check(D, t * rstd.unsqueeze(-1) + c.float(), "D")
    _rel_check(dots, (t * xhat).unflatten(-1, (n_tiles, tile_N)).sum(-1), "dots", tol=1e-3)
    _rel_check(dw, (da * xhat).unflatten(-2, (m_tiles, tile_M)).sum(-2), "dw", tol=1e-3)

    # Terminal correction assembles dh; check vs autograd (+ the c passthrough).
    dh = D.float() - xhat * rstd.unsqueeze(-1) * (dots.sum(-1) / n).unsqueeze(-1)
    yg = y.float().detach().requires_grad_()
    wg = w.detach().requires_grad_()
    out = yg * torch.rsqrt(yg.pow(2).mean(-1, keepdim=True) + eps) * wg.unsqueeze(-2)
    out.backward(da)
    err = (dh - c.float() - yg.grad).abs().max().item()
    scale = yg.grad.abs().max().item()
    assert err < 2e-2 * scale + 1e-2, f"assembled dh: err {err} vs scale {scale}"
    _rel_check(dw.sum(1), wg.grad, "dgamma (finalized)", tol=1e-3)


@pytest.mark.parametrize("with_rstd", [False, True])
@pytest.mark.parametrize("tile_N", [128, 256])
def test_epi_mod_rstd_rope_posfreq(with_rstd, tile_N):
    """Block QKV epilogues: plain (entry boundary, bias-less) and deferred-rstd
    (mid-stack) rope over a packed QKV projection — Q/K rotated, V passthrough
    = exactly rstd*acc via zero-freq columns."""
    device = "cuda"
    torch.random.manual_seed(24)
    from quack.epilogue.rotary import rstd_rope_posfreq_epi

    l, m, k, head_dim = 2, 384, 512, 64
    q_heads, kv_heads = 4, 2
    qk_dim = (q_heads + kv_heads) * head_dim
    v_dim = kv_heads * head_dim
    n = qk_dim + v_dim
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    pos = (
        torch.arange(m, device=device, dtype=torch.float32)[None, :]
        + torch.tensor([0.0, 2.0**24 - m], device=device)[:, None]
    ).contiguous()
    inv_freq = 10000.0 ** (
        -torch.arange(head_dim // 2, device=device, dtype=torch.float64) / (head_dim // 2)
    )
    freq = make_interleaved_inv_freq(inv_freq, qk_dim, v_dim)
    rstd = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5

    epi_args = dict(pos=pos, freq=freq.expand(l, n))
    if with_rstd:
        epi_args["rstd"] = rstd
    mod = rstd_rope_posfreq_epi if with_rstd else rope_posfreq_epi
    mod(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=tile_N), **epi_args)

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    if with_rstd:
        x = x * rstd.unsqueeze(-1)
    xqk = x[..., :qk_dim].unflatten(-1, (q_heads + kv_heads, head_dim // 2, 2))
    ang = pos.double()[:, :, None] * inv_freq[None, None, :]
    c = ang.cos().float()[:, :, None, :]
    s = ang.sin().float()[:, :, None, :]
    ref_qk = torch.empty_like(xqk)
    ref_qk[..., 0] = xqk[..., 0] * c - xqk[..., 1] * s
    ref_qk[..., 1] = xqk[..., 0] * s + xqk[..., 1] * c
    _rel_check(D[..., :qk_dim], ref_qk.reshape(l, m, qk_dim), "QK")
    _rel_check(D[..., qk_dim:], x[..., qk_dim:], "V passthrough")


# torch references for the gated activations (gate_fn_map keys): gate(g) * u
_GATE_REFS = {
    "swiglu": lambda g, u: torch.nn.functional.silu(g) * u,
    "geglu": lambda g, u: torch.nn.functional.gelu(g, approximate="tanh") * u,
}


@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
def test_epi_mod_rstd_gated_preact(activation):
    """Training-mode gate_up epilogue (swiglu = llama, geglu = Gemma): D = raw
    unscaled preact pairs, postact = gate(rstd * pairs)."""
    device = "cuda"
    torch.random.manual_seed(25)
    from quack.epilogue.library import rstd_gated_preact_mod

    l, m, k, pairs = 2, 384, 512, 512
    n = 2 * pairs
    tile_N = 256
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    rstd = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    postact = torch.empty((l, m, pairs), device=device, dtype=torch.bfloat16)

    rstd_gated_preact_mod(activation)(
        A,
        B.mT,
        out={"D": D, "postact": postact},
        config=_tile(tile_m=128, tile_n=tile_N),
        rstd=rstd,
    )

    x = torch.einsum("lmk,lnk->lmn", A.float(), B.float())
    xs = x * rstd.unsqueeze(-1)
    g, u = xs[..., 0::2], xs[..., 1::2]
    _rel_check(D, x, "D (unscaled preact)")
    _rel_check(postact, _GATE_REFS[activation](g, u), "postact")


@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
@pytest.mark.parametrize("tile_N", [192, 256])
def test_epi_mod_dgated_rstd_preact(tile_N, activation):
    """Backward of s = gate(rstd*GU) (scale-before-activation; swiglu = llama,
    geglu = Gemma): D = dGU with rstd folded, postact = exact s recompute, dsum
    partials -> drstd. All three checked against torch autograd."""
    device = "cuda"
    torch.random.manual_seed(26)
    from quack.epilogue.library import dgated_rstd_preact_mod

    l, m, n, k = 2, 384, 1536, 512
    ds_in = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    W = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    preact = torch.randn((l, m, 2 * n), device=device, dtype=torch.bfloat16)
    rstd = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5
    dGU = torch.empty_like(preact)
    postact = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = (n + tile_N - 1) // tile_N
    dsum = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)

    dgated_rstd_preact_mod(activation)(
        ds_in,
        W.mT,
        out={"D": dGU, "postact": postact},
        config=_tile(tile_m=128, tile_n=tile_N),
        rstd=rstd,
        dsum=dsum,
        preact=preact,
    )

    ds = torch.einsum("lmk,lnk->lmn", ds_in.float(), W.float())
    GU = preact.float().detach().requires_grad_()
    rstd_g = rstd.detach().requires_grad_()
    g, u = GU[..., 0::2], GU[..., 1::2]
    gs, us = g * rstd_g.unsqueeze(-1), u * rstd_g.unsqueeze(-1)
    s = _GATE_REFS[activation](gs, us)
    s.backward(ds)
    _rel_check(dGU, GU.grad, "dGU")
    _rel_check(postact, s, "postact (recomputed s)")
    _rel_check(dsum.sum(-1), rstd_g.grad, "dsum -> drstd", tol=1e-3)


@pytest.mark.parametrize("regime", ["normal", "negative"])
def test_epi_mod_rstd_lse(regime):
    """LM-head epilogue: deferred-rstd scale + online LSE partials; CE-fwd loss
    assembled host-side matches F.cross_entropy. The negative regime is the
    sharp OOB-predication regression (see test_epi_mod_online_lse)."""
    device = "cuda"
    torch.random.manual_seed(27)
    from quack.epilogue.library import rstd_lse_epi

    l, m, n, k = 2, 384, 1160, 512  # ragged last N tile (1160 = 4*256 + 136)
    tile_N = 256
    A = torch.randn((l, m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((l, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    if regime == "negative":
        A, B = A.abs(), -B.abs()
    rstd = torch.rand((l, m), device=device, dtype=torch.float32) + 0.5
    D = torch.empty((l, m, n), device=device, dtype=torch.bfloat16)
    n_tiles = (n + tile_N - 1) // tile_N
    lse = torch.empty((l, m, n_tiles), device=device, dtype=torch.float32)

    rstd_lse_epi(A, B.mT, out={"D": D}, config=_tile(tile_m=128, tile_n=tile_N), rstd=rstd, lse=lse)

    logits = torch.einsum("lmk,lnk->lmn", A.float(), B.float()) * rstd.unsqueeze(-1)
    if regime == "negative":
        assert logits.max().item() < 0
    _rel_check(D, logits, "D (logits)")
    final = torch.logsumexp(lse, dim=-1)
    ref = torch.logsumexp(logits, dim=-1)
    assert (final - ref).abs().max().item() < 1e-2, "finalized lse"
    # CE forward as the harness assembles it: lse - logits[target].
    target = torch.randint(0, n, (l, m), device=device)
    loss = final - D.float().gather(-1, target.unsqueeze(-1)).squeeze(-1)
    ce_ref = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target.flatten(), reduction="none"
    ).unflatten(0, (l, m))
    # The gathered logit is bf16 (D's dtype): allow its quantization on top of
    # the f32 lse tolerance.
    tol = 1e-2 + 2.0**-8 * logits.abs().max().item()
    err = (loss - ce_ref).abs().max().item()
    assert err < tol, f"CE loss err {err} (tol {tol})"


# torch references for the ViT-family MLP activations (act_fn_map keys)
_VIT_ACT_REFS = {
    "gelu_tanh_approx": lambda z: torch.nn.functional.gelu(z, approximate="tanh"),
    "gelu_erf": lambda z: torch.nn.functional.gelu(z),
    "quick_gelu": lambda z: z * torch.sigmoid(1.702 * z),
}


@pytest.mark.parametrize("activation", [None, "gelu_tanh_approx", "gelu_erf", "quick_gelu"])
def test_epi_mod_ln_affine(activation):
    """Deferred-LayerNorm consuming affine (SigLIP/ViT qkv / fc1): D = s*acc -
    t*wg + wb (+ activation postact for fc1)."""
    device = "cuda"
    torch.random.manual_seed(28)
    from quack.epilogue.library import ln_affine_act_mod, ln_affine_epi

    m, n, k = 384, 1024, 512
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    s = torch.rand((1, m), device=device) + 0.5
    t = torch.randn((1, m), device=device) * 0.3
    wg = torch.randn((1, n), device=device)
    wb = torch.randn((1, n), device=device)
    D = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    if activation is not None:
        postact = torch.empty_like(D)
    mod = ln_affine_act_mod(activation) if activation is not None else ln_affine_epi
    mod(
        A,
        B.mT,
        out={"D": D, "postact": postact if activation is not None else None},
        config=_tile(tile_m=128, tile_n=256),
        s=s,
        t=t,
        wg=wg,
        wb=wb,
    )

    x = A.float() @ B.float().mT
    z = x * s[0][:, None] - t[0][:, None] * wg[0] + wb[0]
    _rel_check(D, z, "D (preact)" if activation is not None else "D")
    if activation is not None:
        _rel_check(postact, _VIT_ACT_REFS[activation](z), "postact")


def test_epi_mod_ln_partial():
    """Producing boundary GEMM (SigLIP out_proj/fc2): bias + residual + gamma
    apply + DUAL colvec stats (sum and sqsum partials -> mu/sig)."""
    device = "cuda"
    torch.random.manual_seed(29)
    from quack.epilogue.library import ln_partial_epi

    m, n, k = 384, 1024, 512
    tile_N = 256
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    C = torch.randn((m, n), device=device, dtype=torch.bfloat16)
    bias = torch.randn((1, n), device=device)
    weight = torch.randn((1, n), device=device)
    D = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    resid = torch.empty_like(D)
    n_tiles = n // tile_N
    hsum = torch.empty((m, n_tiles), device=device, dtype=torch.float32)
    sqsum = torch.empty_like(hsum)
    ln_partial_epi(
        A,
        B.mT,
        out={"D": D, "resid_out": resid},
        config=_tile(tile_m=128, tile_n=tile_N),
        bias=bias,
        weight=weight,
        hsum=hsum,
        sqsum=sqsum,
        c=C,
    )
    y = A.float() @ B.float().mT + bias[0] + C.float()
    _rel_check(resid, y, "resid_out")
    _rel_check(D, y * weight[0], "D")
    _rel_check(hsum.sum(-1), y.sum(-1), "hsum", tol=1e-3)
    _rel_check(sqsum.sum(-1), (y**2).sum(-1), "sqsum", tol=1e-3)


@pytest.mark.parametrize("sinks", ["full", "dwb", "r1"])
@pytest.mark.parametrize("activation", ["gelu_tanh_approx", "gelu_erf", "quick_gelu"])
def test_epi_mod_dact_ln_stats(activation, sinks):
    """SigLIP/ViT fc2-dgrad: dz through act', sig folded into D, plus the
    boundary-bwd stats. sinks="full" keeps all three in-kernel; the lean
    variants recover the dropped colsums host-side from the stored D
    (dwb = (1/s)^T @ D, dwg = mu^T @ D with mu = t/s) — checked here against
    the same references at bf16-recovery tolerance."""
    device = "cuda"
    torch.random.manual_seed(30)
    from quack.epilogue.library import dact_ln_stats_mod

    m, n, k = 384, 1024, 512
    tile_M, tile_N = 128, 256
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    z = torch.randn((m, n), device=device, dtype=torch.bfloat16)  # saved preact
    s = torch.rand((1, m), device=device) + 0.5
    t = torch.randn((1, m), device=device) * 0.3
    D = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    r1 = torch.empty((m, n // tile_N), device=device, dtype=torch.float32)
    args = dict(s=s, r1=r1)
    if sinks == "full":
        args["t"] = t
    if sinks in ("full", "dwb"):
        args["dwb"] = torch.empty((m // tile_M, n), device=device, dtype=torch.float32)
    if sinks == "full":
        args["dwg"] = torch.empty((m // tile_M, n), device=device, dtype=torch.float32)
    dact_ln_stats_mod(activation, sinks)(
        A, B.mT, out={"D": D}, config=_tile(tile_m=tile_M, tile_n=tile_N), preact=z, **args
    )
    dp = A.float() @ B.float().mT
    zf = z.float().detach().requires_grad_()
    _VIT_ACT_REFS[activation](zf).backward(dp)
    dz = zf.grad
    _rel_check(D, dz * s[0][:, None], "D (sig*dz)")
    _rel_check(r1.sum(-1), (dz * z.float()).sum(-1), "r1", tol=1e-3)
    # in-kernel sinks at f32-accumulator accuracy; host recovery off the
    # bf16-rounded D at bf16-chain accuracy
    if sinks in ("full", "dwb"):
        _rel_check(args["dwb"].sum(0), dz.sum(0), "dwb", tol=1e-3)
    else:
        dwb_rec = (1.0 / s[0]) @ D.float()
        _rel_check(dwb_rec, dz.sum(0), "dwb (recovered)", tol=3e-2)
    if sinks == "full":
        _rel_check(args["dwg"].sum(0), (dz * t[0][:, None]).sum(0), "dwg", tol=1e-3)
    else:
        dwg_rec = (t[0] / s[0]) @ D.float()
        _rel_check(dwg_rec, (dz * t[0][:, None]).sum(0), "dwg (recovered)", tol=3e-2)


@pytest.mark.parametrize("activation", ["gelu_tanh_approx", "gelu_erf", "quick_gelu"])
def test_epi_mod_dact_dbias(activation):
    """Standard-org fc2-dgrad: unscaled dz through act' + fc1-bias grad
    column-sums (contrast the deferred-org dact_ln_stats_mod)."""
    device = "cuda"
    torch.random.manual_seed(32)
    from quack.epilogue.library import dact_dbias_mod

    m, n, k = 384, 1024, 512
    tile_M, tile_N = 128, 256
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    z = torch.randn((m, n), device=device, dtype=torch.bfloat16)  # saved preact
    D = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    dwb = torch.empty((m // tile_M, n), device=device, dtype=torch.float32)
    dact_dbias_mod(activation)(
        A, B.mT, out={"D": D}, config=_tile(tile_m=tile_M, tile_n=tile_N), dwb=dwb, preact=z
    )
    dp = A.float() @ B.float().mT
    zf = z.float().detach().requires_grad_()
    _VIT_ACT_REFS[activation](zf).backward(dp)
    dz = zf.grad
    _rel_check(D, dz, "D (dz)")
    _rel_check(dwb.sum(0), dz.sum(0), "dwb", tol=1e-3)


@pytest.mark.parametrize("sinks", ["full", "dw"])
def test_epi_mod_ln_bwd_apply(sinks):
    """LN-bwd apply: two corr colvecs (mul and broadcast-add) + dual rowvec
    sinks incl. a computed-value sink (dbias = column-sums of the OUTPUT).
    The "dw" variant drops the dbias sink; dbias recovered as colsum of D."""
    device = "cuda"
    torch.random.manual_seed(31)
    from quack.epilogue.library import ln_bwd_apply_mod

    m, n, k = 384, 1024, 512
    tile_M, tile_N = 128, 256
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    C = torch.randn((m, n), device=device, dtype=torch.bfloat16)
    y = torch.randn((m, n), device=device, dtype=torch.bfloat16)
    w = torch.randn((1, n), device=device)
    cm = torch.randn((1, m), device=device) * 0.1
    ca = torch.randn((1, m), device=device) * 0.1
    D = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    dw = torch.empty((m // tile_M, n), device=device, dtype=torch.float32)
    args = dict(y=y, w=w, corr_mul=cm, corr_add=ca, dw=dw)
    if sinks == "full":
        args["dbias"] = torch.empty_like(dw)
    ln_bwd_apply_mod(sinks)(
        A, B.mT, out={"D": D}, config=_tile(tile_m=tile_M, tile_n=tile_N), c=C, **args
    )
    da = A.float() @ B.float().mT
    dh = da * w[0] + C.float() + y.float() * cm[0][:, None] + ca[0][:, None]
    _rel_check(D, dh, "D (dh)")
    _rel_check(dw.sum(0), (da * y.float()).sum(0), "dw", tol=1e-3)
    if sinks == "full":
        _rel_check(args["dbias"].sum(0), dh.sum(0), "dbias", tol=1e-3)
    else:
        _rel_check(D.float().sum(0), dh.sum(0), "dbias (recovered)", tol=3e-2)


def test_epi_mod_varlen_rowvec_sink():
    """varlen_m + M-fold (rowvec) sink: per-sequence tile-prefix partials via
    closed-form per-sequence row offsets, zero-filled ragged A/C loads (rows past a
    sequence end must not leak into the fold), per-sequence host finalize.
    Regression: this combination used to be silently accepted with
    sequence-local tile indices colliding in a global partial buffer."""
    device = "cuda"
    torch.random.manual_seed(33)
    from quack.cute_dsl_utils import get_device_capacity
    from quack.epilogue.library import dact_dbias_mod
    from quack.gemm_config import cta_tile_shape_m

    m, n, k = 384, 1024, 512
    tile_M, tile_N = 128, 256
    # seq lengths 200 + 184: both ragged against tile_M=128 (tests zero-fill)
    cu = torch.tensor([0, 200, 384], device=device, dtype=torch.int32)
    num_seqs = cu.shape[0] - 1
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((num_seqs, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    z = torch.randn((m, n), device=device, dtype=torch.bfloat16)  # saved preact
    D = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    mod = dact_dbias_mod("gelu_tanh_approx")
    op = mod.sinks["dwb"]
    cta_m = cta_tile_shape_m(tile_M, 1, get_device_capacity(torch.device(device))[0])
    dwb = torch.empty(
        op.sink_alloc_shape((m,), n, cta_m, tile_N, num_seqs=num_seqs),
        device=device,
        dtype=torch.float32,
    )
    assert dwb.shape == (m // cta_m + num_seqs, n)
    mod(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=tile_M, tile_n=tile_N),
        cu_seqlens_m=cu,
        dwb=dwb,
        preact=z,
    )
    dwb_seq = op.host_finalize_varlen(dwb, cu, cta_m)
    assert dwb_seq.shape == (num_seqs, n)

    zf = z.float().detach().requires_grad_()
    da = torch.empty((m, n), device=device, dtype=torch.float32)
    da[:200] = A[:200].float() @ B[0].float().mT
    da[200:] = A[200:].float() @ B[1].float().mT
    torch.nn.functional.gelu(zf, approximate="tanh").backward(da)
    dz = zf.grad
    _rel_check(D[:200], dz[:200], "D seq0")
    _rel_check(D[200:], dz[200:], "D seq1")
    _rel_check(dwb_seq[0], dz[:200].sum(0), "dwb seq0", tol=1e-3)
    _rel_check(dwb_seq[1], dz[200:].sum(0), "dwb seq1", tol=1e-3)

    # Verify zero_is_identity classification (signed max masks OOB explicitly; add/abs use 0).
    from quack.epilogue.library import identity_epi  # noqa: F401  (import check)
    from quack.epilogue.ops import RowVecReduce

    assert not RowVecReduce("x", combine="max").zero_is_identity()
    assert RowVecReduce("x", combine="max", transform="abs").zero_is_identity()


def _colsum_epi_fn(acc):
    return {"D": acc, "colsum": acc}


_colsum_mod = gemm_epilogue(reduces={"colsum": RowVecReduce("colsum")})(_colsum_epi_fn)


@pytest.mark.parametrize("cluster_M", [1, 2])
@pytest.mark.parametrize("use_tma_gather", [False, True])
def test_epi_mod_varlen_gather_rowvec_sink(use_tma_gather, cluster_M):
    """varlen_m + gather_A + M-fold sink: OOB rows of a ragged tile must read
    as zero, not A row 0 (cp.async loaded row 0 / TMA gather used the
    zero-filled index), or the unpredicated fold adds copies of A[0] @ B.
    Row 0 is poisoned with NaN and never gathered, and the last seq has len=4
    (< cta_m) right at the end of A_idx so 2-CTA CTA 1 sees m_limit < 0."""
    cap = get_device_capacity(torch.device("cuda"))[0]
    if use_tma_gather and cap not in (10, 11):
        pytest.skip("TMA gather is SM100/SM110 only")
    if cluster_M > 1 and cap not in (9, 10, 11):
        pytest.skip("cluster_M > 1 requires SM90/SM100/SM110")
    device = "cuda"
    torch.random.manual_seed(34)
    lens = [200, 184, 4]
    m, n, k = sum(lens), 1024, 512
    tile_M = 256 if (cluster_M == 2 and cap in (10, 11)) else 128
    tile_N = 256
    cu = torch.tensor([0, 200, 384, 388], device=device, dtype=torch.int32)
    A_src = torch.randn((m * 2, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    A_src[0] = float("nan")
    A_idx = torch.arange(1, m + 1, device=device, dtype=torch.int32)
    A = A_src[A_idx]
    B = torch.randn((len(lens), n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    D = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    op = _colsum_mod.sinks["colsum"]
    cta_m = cta_tile_shape_m(tile_M, cluster_M, cap)
    colsum = torch.empty(
        op.sink_alloc_shape((m,), n, cta_m, tile_N, num_seqs=len(lens)),
        device=device,
        dtype=torch.float32,
    )
    _colsum_mod(
        A_src,
        B.mT,
        out={"D": D},
        config=_tile(
            tile_m=tile_M, tile_n=tile_N, cluster_m=cluster_M, use_tma_gather=use_tma_gather
        ),
        cu_seqlens_m=cu,
        A_idx=A_idx,
        colsum=colsum,
    )
    seq = op.host_finalize_varlen(colsum, cu, cta_m)
    refD = torch.cat(
        [A[cu[i].item() : cu[i + 1].item()].float() @ B[i].float().mT for i in range(len(lens))]
    )
    _rel_check(D, refD, "D")
    for i in range(len(lens)):
        s, e = cu[i].item(), cu[i + 1].item()
        _rel_check(seq[i], refD[s:e].sum(0), f"colsum seq{i}", tol=1e-3)


def _varlen_tile_load_fn(acc, extra):
    y = acc + extra
    return {"D": y, "colsum": y}


_varlen_tile_load_mod = gemm_epilogue(
    ops={"extra": TileLoad("extra")},
    reduces={"colsum": RowVecReduce("colsum", optional=True)},
)(_varlen_tile_load_fn)


@pytest.mark.parametrize("with_sink", [False, True])
def test_epi_mod_varlen_m_tile_load(with_sink):
    """TileLoad uses a ragged TMA descriptor with or without an M-fold sink."""
    device = "cuda"
    seqlens, k, n = [200, 0, 184], 256, 512
    total_m, cu, A, B = _varlen_setup(seqlens, k, n, device, 35)
    extra = torch.randn((total_m, n), device=device, dtype=torch.bfloat16) * 0.5
    want_sinks = ("colsum",) if with_sink else ()
    res = _varlen_tile_load_mod(
        A, B.mT, cu_seqlens_m=cu, tuned=False, want_sinks=want_sinks, extra=extra
    )
    ref = _varlen_ref_x(A, B, cu) + extra.float()
    _rel_check(res["D"], ref, "D")
    if with_sink:
        _rel_check(res["colsum"][0], ref[:200].sum(0), "colsum seq0", tol=1e-3)
        assert torch.all(res["colsum"][1] == 0)
        _rel_check(res["colsum"][2], ref[200:].sum(0), "colsum seq2", tol=1e-3)


def test_epi_mod_varlen_m_acc_prepass():
    """acc_prepass (GroupedColStatsBase + GroupedColStatsOut) under varlen_m."""
    _skip_unless_acc_prepass()
    device = "cuda"
    seqlens, k, head_dim, heads = [200, 0, 184], 256, 128, 4
    n = head_dim * heads
    total_m, cu, A, B = _varlen_setup(seqlens, k, n, device, 36)
    w = torch.randn(head_dim, device=device, dtype=torch.float32).abs() + 0.5
    D = torch.empty((total_m, n), device=device, dtype=torch.bfloat16)
    rstd_out = torch.empty((total_m, heads), device=device, dtype=torch.float32)
    qknorm_epi(
        A,
        B.mT,
        out={"D": D},
        config=_tile(tile_m=128, tile_n=128),
        cu_seqlens_m=cu,
        qk=w,
        w=w.repeat(heads),
        rstd_out=rstd_out,
    )
    x = _varlen_ref_x(A, B, cu)
    _rel_check(D, _qknorm_ref(x, w, 1e-6), "D")
    rstd_ref = torch.rsqrt(x.unflatten(-1, (heads, head_dim)).pow(2).mean(-1) + 1e-6)
    _rel_check(rstd_out, rstd_ref, "rstd_out", tol=1e-3)


def _signed_max_min_varlen_fn(acc):
    return {
        "D": acc,
        "rmax": acc,
        "rmin": acc,
        "smax": acc,
        "smin": acc,
        "smax_at": acc,
    }


_signed_max_min_varlen_mod = gemm_epilogue(
    reduces={
        "rmax": RowVecReduce("rmax", combine="max"),
        "rmin": RowVecReduce("rmin", combine="min"),
        "smax": ScalarReduce("smax", combine="max"),
        "smin": ScalarReduce("smin", combine="min"),
        "smax_at": ScalarReduce("smax_at", combine="max", atomic=True),
    }
)(_signed_max_min_varlen_fn)


def test_epi_mod_varlen_m_signed_max_min_sinks():
    """Signed max/min RowVecReduce & ScalarReduce under varlen_m with ragged + empty sequences."""
    device = "cuda"
    torch.random.manual_seed(37)
    seqlens = [150, 0, 140]
    total_m, k, n = sum(seqlens), 128, 312
    cu = torch.tensor([0, 150, 150, 290], dtype=torch.int32, device=device)
    # seq 0: strictly negative outputs (catches 0-clamping on signed max)
    # seq 2: strictly positive outputs (catches 0-clamping on signed min)
    A = torch.empty((total_m, k), device=device, dtype=torch.bfloat16)
    A[:150] = -(torch.rand((150, k), device=device, dtype=torch.bfloat16) + 0.5) / math.sqrt(k)
    A[150:] = (torch.rand((140, k), device=device, dtype=torch.bfloat16) + 0.5) / math.sqrt(k)
    B = (torch.rand((3, n, k), device=device, dtype=torch.bfloat16) + 0.5) / math.sqrt(k)

    res = _signed_max_min_varlen_mod(A, B.mT, cu_seqlens_m=cu, tuned=False)
    ref = _varlen_ref_x(A, B, cu)
    _rel_check(res["D"], ref, "D")
    # seq 0 (negative)
    assert res["smax"][0].item() < 0 and res["smax_at"][0].item() < 0
    torch.testing.assert_close(res["rmax"][0], ref[:150].amax(0), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["rmin"][0], ref[:150].amin(0), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["smax"][0], ref[:150].amax(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["smax_at"][0], ref[:150].amax(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["smin"][0], ref[:150].amin(), atol=2e-2, rtol=2e-2)
    # seq 1 (empty)
    assert torch.all(res["rmax"][1] == float("-inf"))
    assert torch.all(res["rmin"][1] == float("inf"))
    assert res["smax"][1].item() == float("-inf")
    assert res["smax_at"][1].item() == float("-inf")
    assert res["smin"][1].item() == float("inf")
    # seq 2 (positive)
    assert res["smin"][2].item() > 0
    torch.testing.assert_close(res["rmax"][2], ref[150:].amax(0), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["rmin"][2], ref[150:].amin(0), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["smax"][2], ref[150:].amax(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["smax_at"][2], ref[150:].amax(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["smin"][2], ref[150:].amin(), atol=2e-2, rtol=2e-2)


def _stats_only_varlen_fn(acc):
    return {"sqsum": acc}


_stats_only_varlen_mod = gemm_epilogue(reduces={"sqsum": ScalarReduce("sqsum", transform="sq")})(
    _stats_only_varlen_fn
)


@pytest.mark.parametrize("gather_A", [False, True])
def test_epi_mod_varlen_m_stats_only_no_d(gather_A):
    """varlen_m with store_d=False and no aux tile outputs (stats-only GEMM)."""
    device = "cuda"
    torch.random.manual_seed(38)
    seqlens = [150, 0, 140]
    total_m, k, n = sum(seqlens), 128, 256
    cu = torch.tensor([0, 150, 150, 290], dtype=torch.int32, device=device)
    if gather_A:
        A_src = torch.randn((total_m * 2, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
        A_idx = torch.randperm(total_m * 2, device=device, dtype=torch.int32)[:total_m]
        A_eff = A_src[A_idx]
    else:
        A_src, A_idx = (
            torch.randn((total_m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k),
            None,
        )
        A_eff = A_src
    B = torch.randn((3, n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k)
    res = _stats_only_varlen_mod(
        A_src, B.mT, store_d=False, cu_seqlens_m=cu, A_idx=A_idx, tuned=False
    )
    assert "D" not in res
    ref = _varlen_ref_x(A_eff, B, cu)
    torch.testing.assert_close(res["sqsum"][0], ref[:150].pow(2).sum(), atol=2e-2, rtol=1e-2)
    assert res["sqsum"][1].item() == 0.0
    torch.testing.assert_close(res["sqsum"][2], ref[150:].pow(2).sum(), atol=2e-2, rtol=1e-2)


def test_epi_mod_varlen_m_blockscaled():
    """EpiMod with BlockScaledOperand (MXFP8) + varlen_m on SM100/SM120."""
    if _quack_capability() not in (10, 11, 12) or get_compile_target_capacity()[0] < 10:
        pytest.skip("Blockscaled GEMM requires an SM100/SM110/SM120 compile target")
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.blockscaled.utils import create_blockscaled_varlen_m_operands

    seqlens = [100, 200, 150]
    n, k = 512, 256
    torch.manual_seed(39)
    a_ref_dq, b_ref_dq, qa, qb, sfa, sfb, cu = create_blockscaled_varlen_m_operands(
        len(seqlens),
        0,
        n,
        k,
        32,
        cutlass.Float8E4M3FN,
        cutlass.Float8E8M0FNU,
        seqlens_m=seqlens,
        b_major="k",
    )
    B = qb.permute(2, 1, 0)  # (n, k, L) -> (L, k, n)
    A_op = BlockScaledOperand.from_parts(qa, sfa, "mxfp8_e4m3")
    B_op = BlockScaledOperand.from_parts(B, sfb, "mxfp8_e4m3", quant_dim=-2)
    mod = linear_act_mod("silu")
    res = mod(A_op, B_op, cu_seqlens_m=cu, store_d=False, tuned=False)
    ref = torch.cat(
        [
            torch.nn.functional.silu(a_ref_dq[s:e] @ b_ref_dq[i].mT)
            for i, (s, e) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist()))
        ]
    )
    _rel_check(res["mAuxOut"], ref, "postact", tol=2e-2)


def _varlen_k_stats_fn(acc, bias):
    y = acc + bias
    return {"D": y, "sqsum": y}


_varlen_k_stats_mod = gemm_epilogue(reduces={"sqsum": ScalarReduce("sqsum", transform="sq")})(
    _varlen_k_stats_fn
)


@pytest.mark.parametrize("gather_A", [False, True])
def test_epi_mod_varlen_k_and_plan(gather_A):
    """EpiMod.__call__ and EpiMod.plan/EpiPlan.run with cu_seqlens_k (including empty + ragged K)."""
    device = "cuda"
    torch.random.manual_seed(40)
    seqlens_k = [100, 0, 184]
    total_k, m, n = sum(seqlens_k), 256, 384
    L = len(seqlens_k)
    cu_k = torch.tensor([0, 100, 100, 284], dtype=torch.int32, device=device)
    if gather_A:
        cu_k = torch.stack((torch.zeros_like(cu_k), cu_k), dim=1)[:, 1]
        A_src = (
            (
                torch.randn((m, total_k * 2), device=device, dtype=torch.bfloat16)
                / math.sqrt(total_k)
            )
            .T.contiguous()
            .T
        )
        A_idx = torch.randperm(total_k * 2, device=device, dtype=torch.int32)[:total_k]
        A_eff = A_src[:, A_idx]
    else:
        A_src = (
            (torch.randn((m, total_k), device=device, dtype=torch.bfloat16) / math.sqrt(total_k))
            .T.contiguous()
            .T
        )
        A_idx = None
        A_eff = A_src
    B = torch.randn((total_k, n), device=device, dtype=torch.bfloat16) / math.sqrt(total_k)
    bias = torch.randn((L, n), device=device, dtype=torch.float32) * 0.25

    res = _varlen_k_stats_mod(A_src, B, cu_seqlens_k=cu_k, A_idx=A_idx, tuned=False, bias=bias)
    ref = torch.stack(
        [
            A_eff[:, s:e].float() @ B[s:e, :].float() + bias[i]
            for i, (s, e) in enumerate(zip(cu_k[:-1].tolist(), cu_k[1:].tolist()))
        ]
    )
    _rel_check(res["D"], ref, "D")
    torch.testing.assert_close(res["sqsum"], ref.pow(2).sum(dim=(-2, -1)), atol=2e-2, rtol=1e-2)

    # EpiMod.plan() + EpiPlan.run() with cu_seqlens_k (and swap_ab=True when non-gather)
    from quack.gemm_config import GemmConfig

    cap = _quack_capability()
    act_mod = linear_act_mod("silu")
    out_buf = torch.empty((L, m, n), device=device, dtype=torch.bfloat16)
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=(cap >= 10),
        swap_ab=(not gather_A),
        device_capacity=cap,
    )
    plan = act_mod.plan(
        A_src,
        B,
        out={"mAuxOut": out_buf},
        config=cfg,
        cu_seqlens_k=cu_k,
        A_idx=A_idx,
        mRowVecBroadcast=bias,
    )
    plan.run(
        A_src,
        B,
        out={"mAuxOut": out_buf},
        cu_seqlens_k=cu_k,
        A_idx=A_idx,
        mRowVecBroadcast=bias,
    )
    _rel_check(out_buf, torch.nn.functional.silu(ref), "plan postact")


def test_epi_mod_varlen_k_blockscaled():
    """EpiMod with BlockScaledOperand (MXFP8) + varlen_k on SM100/SM120."""
    if _quack_capability() not in (10, 11, 12) or get_compile_target_capacity()[0] < 10:
        pytest.skip("Blockscaled GEMM requires an SM100/SM110/SM120 compile target")
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.blockscaled.utils import create_blockscaled_varlen_k_operands

    seqlens_k = [96, 160, 65]
    m, n = 256, 256
    torch.manual_seed(41)
    a_ref_list, b_ref_list, qa, qb, sfa, sfb, cu_k = create_blockscaled_varlen_k_operands(
        len(seqlens_k),
        0,
        m,
        n,
        32,
        cutlass.Float8E4M3FN,
        cutlass.Float8E8M0FNU,
        seqlens_k=seqlens_k,
        sf_pad_byte=0xFF,
    )
    A_op = BlockScaledOperand.from_parts(qa, sfa, "mxfp8_e4m3")
    B_op = BlockScaledOperand.from_parts(qb.mT, sfb, "mxfp8_e4m3", quant_dim=-2)
    mod = linear_act_mod("silu")
    res = mod(A_op, B_op, cu_seqlens_k=cu_k, store_d=False, tuned=False)
    ref = torch.stack([torch.nn.functional.silu(a @ b.T) for a, b in zip(a_ref_list, b_ref_list)])
    _rel_check(res["mAuxOut"], ref, "postact", tol=2e-2)


def _bs_mfold_fn(acc):
    return {"D": acc, "rsum": acc, "sq": acc}


_bs_mfold_mod = gemm_epilogue(
    reduces={
        "rsum": RowVecReduce("rsum", combine="add"),
        "sq": ScalarReduce("sq", transform="sq"),
    }
)(_bs_mfold_fn)


def test_epi_mod_blockscaled_varlen_m_poisoned_sfa_mfold():
    """Blockscaled varlen_m + M-fold sinks with 0xFF-poisoned SFA padding must mask OOB lanes."""
    if _quack_capability() not in (10, 11, 12) or get_compile_target_capacity()[0] < 10:
        pytest.skip("Blockscaled GEMM requires an SM100/SM110/SM120 compile target")
    from quack.blockscaled.operand import BlockScaledOperand
    from quack.blockscaled.utils import create_blockscaled_varlen_m_operands

    seqlens = [100, 180]
    n, k = 256, 256
    torch.manual_seed(42)
    a_ref_dq, b_ref_dq, qa, qb, sfa, sfb, cu = create_blockscaled_varlen_m_operands(
        len(seqlens),
        0,
        n,
        k,
        32,
        cutlass.Float8E4M3FN,
        cutlass.Float8E8M0FNU,
        seqlens_m=seqlens,
        b_major="k",
    )
    # Poison unused SFA rows inside each expert's last 128-row atom with 0xFF (e8m0 NaN).
    sfa_u8 = sfa.view(torch.uint8)
    for b, (s, e) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        m_b = e - s
        rem = m_b % 128
        if rem > 0:
            last_tile = s // 128 + b + m_b // 128
            for r in range(rem, 128):
                sfa_u8[0, last_tile, :, r % 32, r // 32, :] = 0xFF
    B = qb.permute(2, 1, 0)
    A_op = BlockScaledOperand.from_parts(qa, sfa, "mxfp8_e4m3")
    B_op = BlockScaledOperand.from_parts(B, sfb, "mxfp8_e4m3", quant_dim=-2)
    res = _bs_mfold_mod(A_op, B_op, cu_seqlens_m=cu, tuned=False)
    assert torch.isfinite(res["rsum"]).all() and torch.isfinite(res["sq"]).all()
    for b, (s, e) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        ref_b = a_ref_dq[s:e] @ b_ref_dq[b].T
        torch.testing.assert_close(res["rsum"][b], ref_b.sum(0), atol=5e-2, rtol=2e-2)
        torch.testing.assert_close(res["sq"][b], ref_b.pow(2).sum(), atol=5e-2, rtol=2e-2)


def test_epi_mod_varlen_m_signed_rowvec_nan_propagation():
    """Valid NaN must propagate through signed RowVecReduce(max/min) under varlen_m."""
    device = "cuda"
    seqlens = [100, 140]
    total_m, k, n = sum(seqlens), 128, 256
    cu = torch.tensor([0, 100, 240], dtype=torch.int32, device=device)
    A = torch.ones((total_m, k), device=device, dtype=torch.bfloat16) * 0.1
    A[10, 0] = float("nan")
    B = torch.ones((2, n, k), device=device, dtype=torch.bfloat16) * 0.1
    res = _signed_max_min_varlen_mod(A, B.mT, cu_seqlens_m=cu, tuned=False)
    assert torch.isnan(res["rmax"][0]).all() and torch.isnan(res["rmin"][0]).all()
    assert torch.isfinite(res["rmax"][1]).all() and torch.isfinite(res["rmin"][1]).all()


def test_epi_mod_prepass_rejects_tile_load():
    """Prepass runs before epi_tile_load_s2r; TileLoad/C in prepass must fail loudly."""

    def _bad_prepass(acc, extra):
        return {"qk": (acc + extra) * (acc + extra)}

    bad_mod = gemm_epilogue(
        ops={"qk": HeadRstd("qk"), "extra": TileLoad("extra")},
        prepass=_bad_prepass,
        prepass_outs=("qk",),
    )(lambda acc, qk, extra: {"D": (acc + extra) * qk})

    device = "cuda"
    A = torch.randn((128, 128), device=device, dtype=torch.bfloat16)
    B = torch.randn((128, 128), device=device, dtype=torch.bfloat16)
    extra = torch.randn((128, 128), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="TileLoad / C inputs are not staged"):
        bad_mod(A, B, tuned=False, qk=128, extra=extra)


@gemm_epilogue(
    ops={"c": TileLoad("c", convert_dtype=False)},
    outputs=(DStore(convert_dtype=False), TileStore("aux", convert_dtype=False)),
)
def _raw_cd_aux_epi(acc, c):
    # Verify at trace time that c arrives in raw 16-bit (not promoted to Float32).
    if cutlass.const_expr(isinstance(c, tuple)):
        assert c[0].dtype.width == 16 and c[1].dtype.width == 16
        c_f32 = F2(c[0].to(cutlass.Float32), c[1].to(cutlass.Float32))
        d_f32 = acc + c_f32
        dst_dt = c[0].dtype
        return {
            "D": (d_f32[0].to(dst_dt), d_f32[1].to(dst_dt)),
            "aux": (c[0], c[1]),
        }
    assert c.dtype.width == 16
    dst_dt = c.dtype
    return {"D": (acc + c.to(cutlass.Float32)).to(dst_dt), "aux": c}


@gemm_epilogue(outputs=(DStore(convert_dtype=False),))
def _raw_c_passthrough_epi(acc, c=TileLoad(convert_dtype=False)):
    if cutlass.const_expr(isinstance(c, tuple)):
        assert c[0].dtype.width == 16
    else:
        assert c.dtype.width == 16
    return {"D": c}


@gemm_epilogue(
    ops={"preact": TileLoad("preact", elems_per_acc=2, convert_dtype=False)},
    outputs=(
        DStore(elems_per_acc=2, convert_dtype=False),
        TileStore("postact", convert_dtype=False),
    ),
)
def _raw_dswiglu_packed_epi(acc, preact):
    x, y = unpack(preact)
    if cutlass.const_expr(isinstance(x, tuple)):
        assert x[0].dtype.width == 16 and y[0].dtype.width == 16
        dst_dt = x[0].dtype
        x_f32 = F2(x[0].to(cutlass.Float32), x[1].to(cutlass.Float32))
        y_f32 = F2(y[0].to(cutlass.Float32), y[1].to(cutlass.Float32))
        dx, dy, out = dswiglu(x_f32, y_f32, acc)
        return {
            "D": pack((dx[0].to(dst_dt), dx[1].to(dst_dt)), (dy[0].to(dst_dt), dy[1].to(dst_dt))),
            "postact": (out[0].to(dst_dt), out[1].to(dst_dt)),
        }
    assert x.dtype.width == 16 and y.dtype.width == 16
    dst_dt = x.dtype
    dx, dy, out = dswiglu(x.to(cutlass.Float32), y.to(cutlass.Float32), acc)
    return {"D": pack(dx.to(dst_dt), dy.to(dst_dt)), "postact": out.to(dst_dt)}


@gemm_epilogue(outputs=(TileStore("pair_out", elems_per_acc=2),))
def _aux_double_elem_only_epi(acc):
    """Asymmetric elems_per_acc=2: 1x D plus 2-elem-per-acc aux TileStore with no packed input."""
    return {"D": acc, "pair_out": pack(acc + 1.0, acc - 1.0)}


@gemm_epilogue(ops={"preact": TileLoad("preact", elems_per_acc=2)})
def _in_double_elem_only_epi(acc, preact):
    """Asymmetric elems_per_acc=2: 2-elem-per-acc TileLoad with ordinary 1x D."""
    x, y = unpack(preact)
    return {"D": acc + x * y}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_epi_mod_convert_dtype_false_element(dtype):
    """TileLoad/TileStore/DStore with convert_dtype=False pass raw 16-bit lanes."""
    device = "cuda"
    torch.random.manual_seed(42)
    m, n, k = 256, 256, 128
    A = torch.randn((m, k), device=device, dtype=dtype) / math.sqrt(k)
    B = torch.randn((n, k), device=device, dtype=dtype) / math.sqrt(k)
    C = torch.randn((m, n), device=device, dtype=dtype)
    res = _raw_cd_aux_epi(A, B.mT, c=C, tuned=False)
    ref = (A.float() @ B.float().T + C.float()).to(dtype)
    torch.testing.assert_close(res["D"], ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["aux"], C, atol=0, rtol=0)

    # Zero-conversion 16-bit passthrough via default marker c=TileLoad(convert_dtype=False)
    res_pass = _raw_c_passthrough_epi(A, B.mT, c=C, tuned=False)
    torch.testing.assert_close(res_pass["D"], C, atol=0, rtol=0)


def test_epi_mod_convert_dtype_false_packed_cd():
    """elems_per_acc=2 with convert_dtype=False on preact, D, and postact."""
    device = "cuda"
    torch.random.manual_seed(43)
    m, n, k = 256, 256, 128
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    preact = torch.randn((m, 2 * n), device=device, dtype=torch.bfloat16)
    D = torch.empty_like(preact)
    postact = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    _raw_dswiglu_packed_epi(A, B.mT, preact=preact, out={"D": D, "postact": postact}, tuned=False)
    dout = A.float() @ B.float().T
    x, y = preact.float()[..., 0::2], preact.float()[..., 1::2]
    dx_ref, dy_ref, out_ref = _dswiglu_torch_ref(x, y, dout)
    _rel_check(D[..., 0::2], dx_ref, "raw packed dx")
    _rel_check(D[..., 1::2], dy_ref, "raw packed dy")
    _rel_check(postact, out_ref, "raw packed postact")
    with pytest.raises(TypeError, match="unexpected epilogue operand"):
        _raw_dswiglu_packed_epi(A, B.mT, c=preact, out={"D": D, "postact": postact}, tuned=False)


def test_epi_mod_asymmetric_elems_per_acc_2():
    """elems_per_acc=2 works independently on TileStore and TileLoad without packing D."""
    device = "cuda"
    torch.random.manual_seed(44)
    m, n, k = 256, 256, 128
    A = torch.randn((m, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    B = torch.randn((n, k), device=device, dtype=torch.bfloat16) / math.sqrt(k) * 4
    acc_ref = A.float() @ B.float().T

    res_out = _aux_double_elem_only_epi(A, B.mT, tuned=False)
    assert res_out["D"].shape == (m, n)
    assert res_out["pair_out"].shape == (m, 2 * n)
    _rel_check(res_out["D"], acc_ref, "1x D")
    _rel_check(res_out["pair_out"][..., 0::2], acc_ref + 1.0, "2x aux even")
    _rel_check(res_out["pair_out"][..., 1::2], acc_ref - 1.0, "2x aux odd")

    preact = torch.randn((m, 2 * n), device=device, dtype=torch.bfloat16)
    res_in = _in_double_elem_only_epi(A, B.mT, preact=preact, tuned=False)
    assert res_in["D"].shape == (m, n)
    in_ref = acc_ref + preact.float()[..., 0::2] * preact.float()[..., 1::2]
    _rel_check(res_in["D"], in_ref, "1x D from 2x TileLoad")


def test_epi_mod_convert_dtype_validation():
    """Invalid DStore / convert_dtype / elems_per_acc / c op combinations must fail."""
    from quack.epilogue.ops import DStore, RowVecLoad
    from quack.epilogue.quantize_out import BlockScaleFactorStore

    with pytest.raises(ValueError, match="duplicate DStore"):
        gemm_epilogue(outputs=(DStore(), DStore(convert_dtype=False)))(lambda acc: {"D": acc})
    with pytest.raises(ValueError, match="convert_dtype=False is incompatible with quant"):
        TileStore("aux", convert_dtype=False, quant=BlockScaleFactorStore("aux_sf", output="aux"))
    with pytest.raises(ValueError, match="elems_per_acc=2 is incompatible with quant"):
        TileStore("aux", elems_per_acc=2, quant=BlockScaleFactorStore("aux_sf", output="aux"))
    with pytest.raises(ValueError, match="DStore\\(convert_dtype=False\\) is incompatible"):
        gemm_epilogue(
            outputs=(DStore(convert_dtype=False),),
            extra_ops=(BlockScaleFactorStore("d_sf", output="D"),),
        )(lambda acc: {"D": acc})
    with pytest.raises(ValueError, match="DStore\\(elems_per_acc=2\\) is incompatible"):
        gemm_epilogue(
            outputs=(DStore(elems_per_acc=2),),
            extra_ops=(BlockScaleFactorStore("d_sf", output="D"),),
        )(lambda acc: {"D": acc})
    with pytest.raises(ValueError, match="elems_per_acc=0.5 requires mode='acc_pair'"):
        gemm_epilogue(outputs=(TileStore("aux", elems_per_acc=0.5),))(
            lambda acc: {"D": acc, "aux": acc}
        )
    with pytest.raises(ValueError, match=r"DStore\(elems_per_acc=2\) requires mode='element'"):
        gemm_epilogue(outputs=(DStore(elems_per_acc=2),), mode="acc_pair")(lambda acc: {"D": acc})
    with pytest.raises(ValueError, match="op for 'c' must be a TileLoad"):
        gemm_epilogue(ops={"c": RowVecLoad("c")})(lambda acc, c: {"D": acc + c})
