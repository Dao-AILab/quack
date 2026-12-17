# Copyright (c) 2026, QuACK team.
# Split-K GEMM: correctness vs fp32 reference, run-to-run bitwise determinism, exact
# equivalence of split_k=1 with the baseline kernel, and serial/staged agreement.

import pytest
import torch

from quack.epilogue.library import linear
from quack.gemm_config import GemmConfig
from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_interface import SplitKMode, gemm, gemm_add, gemm_add_inplace, gemm_ref

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_device_capacity(torch.device("cuda"))[0] not in (9, 10, 11, 12),
    reason="split_k requires SM90/SM100/SM120",
)

DETERMINISM_RUNS = 3


def _assert_close_double_baseline(out, out_ref, out_pt, mult=2, atol=1e-4):
    assert (out.float() - out_ref).abs().max().item() < mult * (
        out_pt.float() - out_ref
    ).abs().max().item() + atol


def _make_inputs(m, n, k, L, dtype, seed=0):
    torch.manual_seed(seed)
    shape_a = (m, k) if L is None else (L, m, k)
    shape_b = (k, n) if L is None else (L, k, n)
    A = torch.randn(shape_a, dtype=dtype, device="cuda") / 4
    B = torch.randn(shape_b, dtype=dtype, device="cuda") / 4
    return A, B


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
@pytest.mark.parametrize("split_k", [2, 5])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("L", [None, 3])
def test_gemm_split_k(L, out_dtype, split_k, split_k_mode):
    # Small M/N, large ragged K (65 k-tiles of 64 -> uneven splits for split_k=2 and 5)
    m, n, k = 192, 480, 4160
    A, B = _make_inputs(m, n, k, L, torch.bfloat16)
    out_ref = gemm_ref(A.float(), B.float())
    out_pt = (A.float() @ B.float()).to(out_dtype)
    out = gemm(A, B, out_dtype=out_dtype, tuned=False, split_k=split_k, split_k_mode=split_k_mode)
    # All modes accumulate raw partials in f32 and convert exactly once (the epilogue
    # runs only on the finalizing entity), so the baseline tolerance applies as-is.
    _assert_close_double_baseline(out, out_ref, out_pt, mult=2)
    if split_k_mode == SplitKMode.PARALLEL:
        return  # arrival-order reduction: not deterministic run to run by design
    # Run-to-run bitwise determinism with fresh output buffers
    runs = [
        gemm(A, B, out_dtype=out_dtype, tuned=False, split_k=split_k, split_k_mode=split_k_mode)
        for _ in range(DETERMINISM_RUNS)
    ]
    for r in runs:
        assert torch.equal(out, r), "split_k result is not bitwise deterministic"


@pytest.mark.parametrize(
    "persistent,dynamic_persistent", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
def test_gemm_split_k_schedulers(split_k_mode, persistent, dynamic_persistent):
    """Exercise NONE (non-persistent), STATIC, and CLC/DYNAMIC persistent schedulers."""
    device_capacity = get_device_capacity(torch.device("cuda"))[0]
    if not persistent and device_capacity in (10, 11):
        pytest.skip("SM100 GEMM is always persistent")
    m, n, k, L, split_k = 256, 512, 8192, 2, 4
    A, B = _make_inputs(m, n, k, L, torch.bfloat16)
    D = torch.empty((L, m, n), dtype=torch.bfloat16, device="cuda")

    def run(out):
        gemm(
            A,
            B,
            out=out,
            config=GemmConfig(
                tile_m=128,
                tile_n=128,
                cluster_m=1,
                pingpong=False,
                is_dynamic_persistent=dynamic_persistent,
                persistent=persistent,
            ),
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
        return out

    run(D)
    out_ref = gemm_ref(A.float(), B.float())
    out_pt = A @ B
    _assert_close_double_baseline(D, out_ref, out_pt, mult=2)
    if split_k_mode == SplitKMode.PARALLEL:
        return  # arrival-order reduction: not deterministic run to run by design
    for _ in range(DETERMINISM_RUNS):
        D2 = run(torch.empty_like(D))
        assert torch.equal(D, D2), "split_k result is not bitwise deterministic"


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
def test_gemm_split_k_bias_alpha(split_k_mode):
    """The full epilogue (alpha, bias) runs exactly once, on the finalizing entity
    (the last split in serial/parallel, the reduction kernel in staged)."""
    m, n, k, split_k = 192, 512, 6144, 4
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    bias = torch.randn(n, dtype=torch.float32, device="cuda")
    alpha = 0.5
    out_ref = alpha * (A.float() @ B.float()) + bias
    out_pt = (alpha * (A @ B).float() + bias).to(torch.bfloat16)
    out = gemm(
        A, B, bias=bias, alpha=alpha, tuned=False, split_k=split_k, split_k_mode=split_k_mode
    )
    _assert_close_double_baseline(out, out_ref, out_pt, mult=2)


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
def test_gemm_add_split_k(split_k_mode):
    """beta * C is applied exactly once, by the finalizing entity, on the full sum."""
    m, n, k, split_k = 192, 512, 6144, 4
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    C = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    alpha, beta = 1.0, 0.5
    out_ref = alpha * (A.float() @ B.float()) + beta * C.float()
    out_pt = alpha * (A @ B) + beta * C
    out = gemm_add(
        A, B, C, alpha=alpha, beta=beta, tuned=False, split_k=split_k, split_k_mode=split_k_mode
    )
    _assert_close_double_baseline(out, out_ref, out_pt, mult=2)


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
def test_gemm_add_inplace_split_k(split_k_mode):
    """add_to_output: the prior value of D is added exactly once — by the finalizer's
    TMA reduce-add store (serial/parallel, one extra D-dtype rounding) or in f32 by the
    reduction kernel (staged)."""
    m, n, k, split_k = 192, 512, 6144, 4
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    C0 = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    out_ref = C0.float() + A.float() @ B.float()
    out_pt = C0 + A @ B
    out = C0.clone()
    gemm_add_inplace(A, B, out, tuned=False, split_k=split_k, split_k_mode=split_k_mode)
    _assert_close_double_baseline(out, out_ref, out_pt, mult=3)
    if split_k_mode == SplitKMode.PARALLEL:
        return  # arrival-order reduction: not deterministic run to run by design
    out2 = C0.clone()
    gemm_add_inplace(A, B, out2, tuned=False, split_k=split_k, split_k_mode=split_k_mode)
    assert torch.equal(out, out2), "split_k result is not bitwise deterministic"


def test_gemm_split_k_staged_grid_not_inflated():
    """The scheduler must see the true L in staged mode (the workspace batch extent is
    L*split_k and the scheduler scales by split_k itself): the staged GEMM grid must
    equal the serial one (regression for split_k x phantom work units)."""
    m, n, k, L, split_k = 256, 512, 8192, 2, 4
    A, B = _make_inputs(m, n, k, L, torch.bfloat16)

    def max_kernel_grid_z(mode):
        return _max_gemm_grid_z(lambda: gemm(A, B, tuned=False, split_k=split_k, split_k_mode=mode))

    serial_z = max_kernel_grid_z(SplitKMode.SERIAL)
    staged_z = max_kernel_grid_z(SplitKMode.SEPARATE)
    if serial_z is None or staged_z is None:
        pytest.skip("profiler did not expose the QuACK GEMM grid")
    # The GEMM dominates grid z in both modes (the reduce kernel's z is just L)
    assert staged_z <= serial_z, f"staged GEMM grid z inflated: {staged_z} vs serial {serial_z}"


def _max_gemm_grid_z(fn):
    """Grid.z of the QuACK GEMM launched by fn().

    grid.z is NOT split_k directly: the default config runs a persistent (pingpong)
    scheduler, so grid.z == num_persistent_clusters == n_clusters * split_k when the
    problem fits in one wave. Callers must normalize by the split_k=1 launch to recover
    the split factor (z(split_k) / z(1) == split_k)."""
    import json
    import os
    import tempfile

    fn()  # warm compile
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        trace_path = f.name
    prof.export_chrome_trace(trace_path)
    try:
        with open(trace_path) as f:
            events = json.load(f)["traceEvents"]
    finally:
        os.unlink(trace_path)
    # Kineto can intermittently omit an individual CUDA launch under CI load. Do not
    # substitute an unrelated reference/assertion kernel's grid for the GEMM in that
    # case: report no observation and let the caller skip the profiler-only assertion.
    zs = [
        e["args"]["grid"][2]
        for e in events
        if e.get("cat") == "kernel"
        and "grid" in e.get("args", {})
        and "quack" in e.get("name", "").lower()
        and "gemm" in e.get("name", "").lower()
    ]
    return max(zs) if zs else None


def test_gemm_split_k_config_autotuner_surface(monkeypatch):
    """split_k is a GemmConfig field on the autotuner surface: split_k=None defers to
    config.split_k, an explicit split_k overrides the config, and the prune hook expands
    split-k variants for occupancy-starved shapes (and only when split_k is None)."""
    from dataclasses import replace

    from quack.autotuner import AutotuneConfig
    from quack.gemm_interface import default_config, linear
    from quack.gemm_runtime.autotune import _get_tuner, _prune_for_mod

    m, n, k = 256, 512, 16384
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    out_ref = gemm_ref(A.float(), B.float())
    cfg = replace(default_config(A.device), split_k=4)
    tuner = _get_tuner(linear, (), A.device)
    monkeypatch.setattr(tuner, "cache", {})
    monkeypatch.setattr(tuner, "configs", [AutotuneConfig(config=cfg)])

    def run(split_k):
        out = torch.full((m, n), 42.0, dtype=torch.bfloat16, device="cuda")
        # A trace-time caller only asks for the decision. It must agree with
        # the real launch below without writing the synthetic output.
        picked = linear._autotune_synthetic(A, B, out, epi_args={}, split_k=split_k)
        torch.testing.assert_close(out, torch.full_like(out, 42))
        plan = linear.plan(A, B, out={"D": out}, config=cfg, split_k=split_k)
        assert picked == (plan.config, plan.gemm_plan.split_k)
        plan.run(A, B, out={"D": out})
        _assert_close_double_baseline(out, out_ref, A @ B, mult=2)
        assert plan.config == cfg
        return plan.gemm_plan.split_k

    assert run(split_k=1) == 1
    assert run(split_k=None) == 4, "config.split_k not honored"
    assert run(split_k=2) == 2, "explicit split_k must override config"

    # Prune-hook expansion: split_k=None on a starved shape adds split-k variants...
    base = [AutotuneConfig(config=default_config(A.device))]
    expanded = _prune_for_mod(linear, None, base, {"A": A, "B": B, "D": out_ref, "split_k": None})
    assert any(c.kwargs["config"].split_k > 1 for c in expanded), "no split-k variants expanded"
    # The separate reducer can't store packed FP4. Automatic tuning must
    # retain the unsplit tile instead of launching an invalid trial.
    packed = torch.empty((m, n // 2), dtype=torch.float4_e2m1fn_x2, device=A.device)
    staged = _prune_for_mod(
        linear,
        None,
        base,
        {"A": A, "B": B, "D": packed, "split_k": None, "split_k_mode": SplitKMode.SEPARATE},
    )
    assert staged == base
    # ...but a forced factor (or an unexposed knob) expands nothing.
    forced = _prune_for_mod(linear, None, base, {"A": A, "B": B, "D": out_ref, "split_k": 2})
    assert all(c.kwargs["config"].split_k == 1 for c in forced)
    no_knob = _prune_for_mod(linear, None, base, {"A": A, "B": B, "D": out_ref})
    assert all(c.kwargs["config"].split_k == 1 for c in no_knob)


def test_gemm_split_k_one_matches_baseline():
    """split_k=1 must compile to the exact baseline kernel: bitwise-identical output."""
    m, n, k = 256, 512, 4096
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    out_base = gemm(A, B, tuned=False)
    for mode in SplitKMode:
        out1 = gemm(A, B, tuned=False, split_k=1, split_k_mode=mode)
        assert torch.equal(out_base, out1)


@pytest.mark.parametrize(
    "m, n, k, one_wave",
    [(192, 480, 8192, True), (2048, 2048, 4096, False)],
    ids=["sliced", "turnstile"],
)
def test_gemm_split_k_serial_staged_f32_bitwise_equal(m, n, k, one_wave, monkeypatch):
    """Both modes sum raw f32 partials in ascending split order (serial: per-split
    workspace slices summed by the finalizer when the grid is one wave, else
    turnstile-ordered red.add.f32 into one region, then the finalizer's register add;
    staged: the reduction kernel's register adds) and run the identical shared epilogue
    once, so f32 outputs must agree bitwise. (red.add.f32 flushes subnormals where FADD
    does not — randn inputs keep everything normal.) The two shapes cover both serial
    commit protocols."""
    import quack.gemm_runtime.host as host

    split_k = 4
    alloc, waves = host.alloc_split_k_kernel_buffers, []

    def spy(*args, **kwargs):
        sem, ws = alloc(*args, **kwargs)
        waves.append(sem.numel() * split_k <= kwargs["max_resident_ctas"])
        return sem, ws

    monkeypatch.setattr(host, "alloc_split_k_kernel_buffers", spy)
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    out_serial = gemm(
        A, B, out_dtype=torch.float32, tuned=False, split_k=split_k, split_k_mode=SplitKMode.SERIAL
    )
    assert waves == [one_wave]
    out_staged = gemm(
        A,
        B,
        out_dtype=torch.float32,
        tuned=False,
        split_k=split_k,
        split_k_mode=SplitKMode.SEPARATE,
    )
    assert torch.equal(out_serial, out_staged)


def test_gemm_split_k_cluster_rounded_tiles():
    """Tile count not divisible by the cluster shape: boundary clusters contain CTAs
    whose tile is fully out of bounds, but which still run the serial lock protocol.
    Lock indexing must use cluster-rounded tile counts or CTAs alias locks and deadlock
    (regression for the under-sized/mis-indexed semaphore array)."""
    # default SM100 config: mma tiler (256, 256), cluster (2, 1) -> CTA tile m = 128.
    # m = 320 gives 3 CTA tiles in M, rounded up to 4 by the cluster.
    m, n, k, split_k = 320, 512, 8192, 4
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    out_ref = gemm_ref(A.float(), B.float())
    out_pt = A @ B
    for mode in SplitKMode:
        out = gemm(A, B, tuned=False, split_k=split_k, split_k_mode=mode)
        _assert_close_double_baseline(out, out_ref, out_pt, mult=2)
        if mode != SplitKMode.PARALLEL:  # arrival-order reduction is not deterministic
            out2 = gemm(A, B, tuned=False, split_k=split_k, split_k_mode=mode)
            assert torch.equal(out, out2)


def test_gemm_split_k_ragged_n_strided_out():
    """N a multiple of 8 (the bf16 16-byte contract) but not of the tile width, with the
    output a slice of a larger buffer: boundary tiles/vectors must not clobber adjacent
    user data (regression for per-vector predication in split_k_reduce)."""
    m, n_alloc, n, k, split_k = 64, 128, 104, 2048, 2
    torch.manual_seed(0)
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") / 4
    # B's non-contiguous stride must satisfy the 16-byte contract: slice a padded buffer
    B = (torch.randn(k, n_alloc, dtype=torch.bfloat16, device="cuda") / 4)[:, :n]
    out_ref = gemm_ref(A.float(), B.float())
    for mode in SplitKMode:
        big = torch.full((m, n_alloc), 7.0, dtype=torch.bfloat16, device="cuda")
        out = big[:, :n]
        gemm(A, B, out=out, tuned=False, split_k=split_k, split_k_mode=mode)
        assert (big[:, n:] == 7.0).all(), f"{mode} split-K clobbered memory next to out"
        _assert_close_double_baseline(out, out_ref, A @ B, mult=2)


@pytest.mark.parametrize("dynamic", [False, True])
def test_pingpong_empty_split_with_c(dynamic):
    """The empty final split must hand off MMA and run the C epilogue exactly once."""
    if get_device_capacity(torch.device("cuda"))[0] not in (9, 12):
        pytest.skip("pingpong requires SM90/SM120")
    # More work tiles than resident CTAs, so both WGs have to advance over
    # peer tiles with different AB and C counts. Two K tiles, five splits.
    m, n, k = 9 * 128, 13 * 128, 128
    a, b = _make_inputs(m, n, k, None, torch.bfloat16)
    c = a.new_empty(m, n).normal_()
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        tile_k=64,
        cluster_m=1,
        pingpong=True,
        is_dynamic_persistent=dynamic,
        split_k=5,
    )
    out = gemm_add(a, b, c, beta=0.5, config=cfg)
    ref = a.float() @ b.float() + 0.5 * c.float()
    _assert_close_double_baseline(out, ref, a @ b + 0.5 * c)


def test_pingpong_fp8_empty_splits():
    """fp8 (slow accumulation) pingpong with one K tile and four splits: the three
    empty splits must contribute zeros, not the previous tile's accumulator."""
    if get_device_capacity(torch.device("cuda"))[0] != 9:
        pytest.skip("SM90 fp8 pingpong")
    m, n, k = 256, 6144, 128
    torch.manual_seed(0)
    A = (torch.randn(m, k, device="cuda") / 4).to(torch.float8_e4m3fn)
    B = (torch.randn(n, k, device="cuda") / 4).to(torch.float8_e4m3fn).mT
    cfg = GemmConfig(tile_m=128, tile_n=160, cluster_m=1, cluster_n=2, pingpong=True, split_k=4)
    out = gemm(A, B, out_dtype=torch.bfloat16, tuned=False, config=cfg)
    out_pt = gemm(A, B, out_dtype=torch.bfloat16, tuned=False)
    _assert_close_double_baseline(out, gemm_ref(A.float(), B.float()), out_pt, mult=2)


def test_gemm_split_k_larger_than_k_tiles():
    """split_k > number of k-tiles: trailing splits are empty but must still
    participate in the reduction protocol."""
    m, n, k, split_k = 192, 256, 128, 6  # at most 2 k-tiles
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    out_ref = gemm_ref(A.float(), B.float())
    out_pt = A @ B
    for mode in SplitKMode:
        out = gemm(A, B, tuned=False, split_k=split_k, split_k_mode=mode)
        _assert_close_double_baseline(out, out_ref, out_pt, mult=2)


def test_gemm_split_k_m_major_out():
    """m-major output exercises the transposed staged workspace path."""
    m, n, k, split_k = 192, 512, 6144, 4
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    out_ref = gemm_ref(A.float(), B.float())
    out_pt = A @ B
    for mode in SplitKMode:
        out = torch.empty((n, m), dtype=torch.bfloat16, device="cuda").mT
        gemm(A, B, out=out, tuned=False, split_k=split_k, split_k_mode=mode)
        _assert_close_double_baseline(out, out_ref, out_pt, mult=2)


@pytest.mark.parametrize("mode", [SplitKMode.SERIAL, SplitKMode.PARALLEL])
def test_fused_split_k(mode, monkeypatch):
    """The wrappers must forward the split, not merely compute a correct unsplit answer."""
    from quack.gemm_interface import gemm_act, gemm_dact, gemm_norm_act, gemm_rms
    from quack.gemm_runtime import host

    a, b = _make_inputs(128, 256, 1024, None, torch.bfloat16)
    c = torch.randn_like(a[:, :256])
    scale = torch.rand(a.shape[0], device=a.device)
    ref, pt = a.float() @ b.float(), a @ b
    calls = []
    launch = host.launch_gemm

    def record(plan, *args, **kwargs):
        calls.append((plan.split_k, plan.split_k_mode))
        return launch(plan, *args, **kwargs)

    monkeypatch.setattr(host, "launch_gemm", record)
    opts = dict(split_k=2, split_k_mode=mode, tuned=False)
    pre, post = gemm_act(a, b, C=c, activation="relu", **opts)
    _assert_close_double_baseline(pre, ref + c, pt + c)
    _assert_close_double_baseline(post, (ref + c).relu(), (pt + c).relu())

    pre, post = gemm_norm_act(a, b, rstd=scale, activation="relu", store_preact=True, **opts)
    norm = ref * scale[:, None]
    norm_pt = (pt * scale[:, None]).to(a.dtype)
    _assert_close_double_baseline(pre, norm, norm_pt)
    _assert_close_double_baseline(post, norm.relu(), norm_pt.relu())

    dx, post = gemm_dact(a, b, c, activation="relu", **opts)
    _assert_close_double_baseline(dx, ref * (c > 0), pt * (c > 0))
    torch.testing.assert_close(post, c.relu(), rtol=0, atol=0)

    out, rstd = gemm_rms(a, b, **opts)
    _assert_close_double_baseline(out, ref, pt)
    torch.testing.assert_close(
        rstd, torch.rsqrt(ref.square().mean(-1) + 1e-6), atol=1e-5, rtol=1e-4
    )
    assert calls == [(2, mode)] * 4


def test_compiled_gated_split_k():
    """The gate consumes pairs after reduction; backward stores two lanes per accumulator."""
    from quack.gemm_interface import gemm_act, gemm_dact

    a, b = _make_inputs(128, 256, 1024, None, torch.bfloat16)
    preact = torch.randn(128, 512, device=a.device, dtype=a.dtype)

    @torch.compile(fullgraph=True)
    def run(a, b, preact):
        pre, post = gemm_act(a, b, activation="reglu", split_k=2, tuned=False)
        dx, saved = gemm_dact(a, b, preact, activation="reglu", split_k=2, tuned=False)
        return pre, post, dx, saved

    pre, post, dx, saved = run(a, b, preact)
    ref, pt = a.float() @ b.float(), a @ b
    gate = lambda x: x[..., ::2].relu() * x[..., 1::2]
    _assert_close_double_baseline(pre, ref, pt)
    _assert_close_double_baseline(post, gate(ref), gate(pt))
    _assert_close_double_baseline(saved, gate(preact.float()), gate(preact))
    x, y = preact[..., ::2], preact[..., 1::2]
    grad = lambda g: torch.stack((g * y * (x > 0), g * x.relu()), -1).flatten(-2)
    _assert_close_double_baseline(dx, grad(ref), grad(pt))


def test_gemm_split_k_rejects_unsupported():
    m, n, k = 128, 256, 1024
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    cu_seqlens_m = torch.tensor([0, m], dtype=torch.int32, device="cuda")
    A_idx = torch.arange(m, dtype=torch.int32, device="cuda")
    with pytest.raises(Exception, match="split_k"):
        gemm(
            A,
            B.unsqueeze(0),
            cu_seqlens_m=cu_seqlens_m,
            tuned=False,
            split_k=2,
            split_k_mode=SplitKMode.SEPARATE,
        )
    with pytest.raises(Exception, match="split_k"):
        gemm(A, B.unsqueeze(0), cu_seqlens_m=cu_seqlens_m, A_idx=A_idx, tuned=False, split_k=2)
    with pytest.raises(Exception, match="split_k"):
        gemm(A, B, tuned=False, split_k=2, split_k_mode="bogus")
    from quack.gemm_interface import gemm_act, gemm_symmetric

    with pytest.raises(ValueError, match="split_k requires the D"):
        gemm_act(A, B, activation="relu", store_preact=False, split_k=2, tuned=False)
    with pytest.raises(NotImplementedError, match="split_k"):
        gemm_symmetric(A, A.mT.contiguous().mT, split_k=2)


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
def test_gemm_add_inplace_beta_split_k(split_k_mode):
    """C aliasing the output (gemm_add_inplace with beta != 1) is legal in every mode:
    only the finalizing entity reads C and D is written exactly once, after the full
    reduction (this was rejected for parallel mode under the old reduce-into-D design)."""
    m, n, k = 192, 512, 6144
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    C0 = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    out_ref = 0.5 * C0.float() + A.float() @ B.float()
    out_pt = 0.5 * C0 + A @ B
    out = C0.clone()
    gemm_add_inplace(A, B, out, beta=0.5, tuned=False, split_k=4, split_k_mode=split_k_mode)
    _assert_close_double_baseline(out, out_ref, out_pt, mult=2)


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
def test_gemm_split_k_full_linear_epilogue(split_k_mode):
    """alpha, beta*C, rowvec AND colvec bias together, applied once on the full sum —
    exercises every operand path of the staged reduction kernel's shared epilogue and
    of the serial/parallel finalizer."""
    m, n, k, L, split_k = 256, 512, 8192, 2, 4
    A, B = _make_inputs(m, n, k, L, torch.bfloat16)
    C = torch.randn(L, m, n, dtype=torch.bfloat16, device="cuda")
    rowvec = torch.randn(L, n, dtype=torch.float32, device="cuda")
    colvec = torch.randn(L, m, dtype=torch.float32, device="cuda")
    alpha, beta = 0.5, 2.0
    acc = gemm_ref(A.float(), B.float())
    out_ref = alpha * acc + beta * C.float() + rowvec[:, None, :] + colvec[:, :, None]
    D_base = torch.empty(L, m, n, dtype=torch.bfloat16, device="cuda")

    def run(out, **kw):
        linear(
            A,
            B,
            out={"D": out},
            config=GemmConfig(
                tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
            ),
            alpha=alpha,
            beta=beta,
            bias=rowvec,
            col_bias=colvec,
            c=C,
            **kw,
        )
        return out

    run(D_base)
    D = run(torch.empty_like(D_base), split_k=split_k, split_k_mode=split_k_mode)
    _assert_close_double_baseline(D, out_ref, D_base, mult=2)
    if split_k_mode != SplitKMode.PARALLEL:
        D2 = run(torch.empty_like(D_base), split_k=split_k, split_k_mode=split_k_mode)
        assert torch.equal(D, D2), "split_k result is not bitwise deterministic"


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
def test_gemm_split_k_mixed_c_majorness(split_k_mode):
    """C m-major with an n-major output: legal in the GEMM epilogue (c_major is tracked
    independently); the staged reduce kernel reads C with scalar loads
    (regression: the staged path used to raise a TVM-FFI stride mismatch)."""
    m, n, k = 192, 512, 6144
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    C = torch.randn(n, m, dtype=torch.bfloat16, device="cuda").mT  # m-major
    out_ref = A.float() @ B.float() + 0.5 * C.float()
    out_pt = A @ B + 0.5 * C
    out = gemm_add(A, B, C, beta=0.5, tuned=False, split_k=4, split_k_mode=split_k_mode)
    _assert_close_double_baseline(out, out_ref, out_pt, mult=2)


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
def test_gemm_split_k_m_major_out_with_epilogue(split_k_mode):
    """m-major output WITH rowvec+colvec+C: the staged host view transposes m/n and
    must SWAP the vector roles (a swapped-but-not-transposed bug passes the plain
    m-major test)."""
    m, n, k, L = 192, 512, 6144, 2
    A, B = _make_inputs(m, n, k, L, torch.bfloat16)
    C = torch.randn(L, m, n, dtype=torch.bfloat16, device="cuda")
    rowvec = torch.randn(L, n, dtype=torch.float32, device="cuda")
    colvec = torch.randn(L, m, dtype=torch.float32, device="cuda")
    acc = gemm_ref(A.float(), B.float())
    out_ref = 0.5 * acc + 2.0 * C.float() + rowvec[:, None, :] + colvec[:, :, None]
    base = torch.empty(L, n, m, dtype=torch.bfloat16, device="cuda").mT

    def run(out, **kw):
        linear(
            A,
            B,
            out={"D": out},
            config=GemmConfig(
                tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
            ),
            alpha=0.5,
            beta=2.0,
            bias=rowvec,
            col_bias=colvec,
            c=C,
            **kw,
        )
        return out

    run(base)
    out = run(
        torch.empty(L, n, m, dtype=torch.bfloat16, device="cuda").mT,
        split_k=4,
        split_k_mode=split_k_mode,
    )
    _assert_close_double_baseline(out, out_ref, base, mult=2)


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
def test_gemm_split_k_tensor_alpha_beta(split_k_mode):
    """Tensor-valued (pointer-mode) alpha/beta through both finalizers."""
    m, n, k = 192, 512, 6144
    A, B = _make_inputs(m, n, k, None, torch.bfloat16)
    C = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    alpha = torch.tensor(0.5, dtype=torch.float32, device="cuda")
    beta = torch.tensor(2.0, dtype=torch.float32, device="cuda")
    out_ref = 0.5 * (A.float() @ B.float()) + 2.0 * C.float()
    out_pt = 0.5 * (A @ B) + 2.0 * C
    out = gemm_add(
        A, B, C, alpha=alpha, beta=beta, tuned=False, split_k=4, split_k_mode=split_k_mode
    )
    _assert_close_double_baseline(out, out_ref, out_pt, mult=2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_device_capacity(torch.device("cuda"))[0] not in (10, 11),
    reason="tf32 (float32 inputs -> TFloat32 MMA) is SM100/SM110 only",
)
@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
@pytest.mark.parametrize("split_k", [2, 5])
def test_gemm_split_k_tf32(split_k, split_k_mode):
    """tf32 GEMM (float32 inputs, TFloat32 MMA): split-K must match the plain tf32 kernel
    at the baseline tolerance and stay deterministic for serial/staged. The partials
    workspace is f32 regardless of input dtype, so tf32 needs no special handling."""
    m, n, k, L = 256, 512, 8192, 2
    A, B = _make_inputs(m, n, k, L, torch.float32)
    out_ref = gemm_ref(A.float(), B.float())  # true f32 matmul
    # The plain (split_k=1) tf32 kernel is the same-precision baseline.
    out_pt = gemm(A, B, out_dtype=torch.float32, tuned=False)
    out = gemm(
        A, B, out_dtype=torch.float32, tuned=False, split_k=split_k, split_k_mode=split_k_mode
    )
    _assert_close_double_baseline(out, out_ref, out_pt, mult=2)
    if split_k_mode == SplitKMode.PARALLEL:
        return  # arrival-order reduction: not deterministic run to run by design
    for _ in range(DETERMINISM_RUNS):
        out2 = gemm(
            A, B, out_dtype=torch.float32, tuned=False, split_k=split_k, split_k_mode=split_k_mode
        )
        assert torch.equal(out, out2), "split_k tf32 result is not bitwise deterministic"


@pytest.mark.parametrize("split_k_mode", list(SplitKMode), ids=lambda m: m.name.lower())
@pytest.mark.parametrize("split_k", [2, 5])
@pytest.mark.parametrize(
    "in_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3fn", "e5m2"]
)
def test_gemm_split_k_fp8(in_dtype, split_k, split_k_mode):
    """fp8 (e4m3fn / e5m2) GEMM with bf16 output: split-K matches the plain fp8 kernel at
    the baseline tolerance and stays deterministic for serial/staged. fp8 needs k-major
    A and B; the f32 partials workspace makes the finalizer dtype-agnostic."""
    if get_device_capacity(torch.device("cuda"))[0] == 12:
        pytest.skip("SM120 GEMM is warp-level MmaF16BF16Op: no fp8 support (fp16/bf16 only)")
    m, n, k, L = 256, 512, 8192, 2
    torch.manual_seed(0)
    # fp8 requires k-major A (m, k) and B (k, n): k contiguous in both.
    A = (torch.randn(L, m, k, device="cuda") / 4).to(in_dtype)
    B = (torch.randn(L, n, k, device="cuda") / 4).to(in_dtype).mT  # (L, k, n), k-major
    out_ref = gemm_ref(A.float(), B.float())
    out_pt = gemm(A, B, out_dtype=torch.bfloat16, tuned=False)  # plain fp8 baseline
    out = gemm(
        A, B, out_dtype=torch.bfloat16, tuned=False, split_k=split_k, split_k_mode=split_k_mode
    )
    _assert_close_double_baseline(out, out_ref, out_pt, mult=2)
    if split_k_mode == SplitKMode.PARALLEL:
        return  # arrival-order reduction: not deterministic run to run by design
    for _ in range(DETERMINISM_RUNS):
        out2 = gemm(
            A, B, out_dtype=torch.bfloat16, tuned=False, split_k=split_k, split_k_mode=split_k_mode
        )
        assert torch.equal(out, out2), "split_k fp8 result is not bitwise deterministic"


def test_gemm_split_k_odd_epi_subtile_count():
    """A tile shape whose epi-subtile count is not a multiple of the epi smem stage
    count: skipped (non-finalizing) tiles jump the smem buffer rotation by a
    non-multiple of the stage count, so the finalizer must drain its TMA stores before
    the next tile reuses an arbitrary buffer (regression for the rotation/drain
    desync — silent D corruption without the producer_tail in epilogue_split_k)."""
    m, n, k, L, split_k = 512, 448, 8192, 2, 4
    A, B = _make_inputs(m, n, k, L, torch.bfloat16)
    out_ref = gemm_ref(A.float(), B.float())
    D_base = torch.empty(L, m, n, dtype=torch.bfloat16, device="cuda")

    def run(out, **kw):
        gemm(
            A,
            B,
            out=out,
            config=GemmConfig(
                tile_m=128, tile_n=224, cluster_m=1, pingpong=False, is_dynamic_persistent=False
            ),
            **kw,
        )
        return out

    run(D_base)
    for mode in (SplitKMode.SERIAL, SplitKMode.PARALLEL):
        D = run(torch.empty_like(D_base), split_k=split_k, split_k_mode=mode)
        _assert_close_double_baseline(D, out_ref, D_base, mult=2)
    D = run(torch.empty_like(D_base), split_k=split_k, split_k_mode=SplitKMode.SERIAL)
    for _ in range(DETERMINISM_RUNS):
        D2 = run(torch.empty_like(D_base), split_k=split_k, split_k_mode=SplitKMode.SERIAL)
        assert torch.equal(D, D2), "split_k result is not bitwise deterministic"


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "case",
    ["n_not_div4", "stride_only", "ptr_shifted", "m_major_c", "strided_rowvec_colvec", "empty"],
)
def test_split_k_reduce_strided_and_unaligned(out_dtype, case):
    """Direct split_k_reduce must derive alignment from actual ws/out/C/rowvec pointers
    and strides, handle M-major C without TVM-FFI stride errors, and handle empty tensors."""
    from quack.split_k_reduce import split_k_reduce

    device = "cuda"
    torch.manual_seed(0)
    L, split_k = 2, 3

    if case == "empty":
        ws = torch.empty(L * split_k, 0, 8, device=device, dtype=torch.float32)
        out = torch.empty(L, 0, 8, device=device, dtype=out_dtype)
        split_k_reduce(ws, out, split_k)
        assert out.numel() == 0
        return

    M = 17
    if case == "n_not_div4":
        N = 6
        ws = torch.randn(L * split_k, M, N, device=device, dtype=torch.float32)
        out = torch.randn(L, M, N, device=device, dtype=out_dtype)
        C = torch.randn(L, M, N, device=device, dtype=out_dtype)
        rv = torch.randn(L, N, device=device, dtype=torch.float32)
        cv = torch.randn(L, M, device=device, dtype=torch.float32)
    elif case == "stride_only":
        N = 4
        ws = torch.randn(L * split_k, M, 5, device=device, dtype=torch.float32)[:, :, :N]
        out = torch.randn(L, M, 5, device=device, dtype=out_dtype)[:, :, :N]
        C = torch.randn(L, M, 5, device=device, dtype=out_dtype)[:, :, :N]
        rv = torch.randn(L, 5, device=device, dtype=torch.float32)[:, :N]
        cv = torch.randn(L, M + 1, device=device, dtype=torch.float32)[:, :M]
        assert out.stride(-2) == 5 and out.data_ptr() % 16 == 0
    elif case == "ptr_shifted":
        N = 4
        ws = torch.randn(L * split_k, M, 8, device=device, dtype=torch.float32)[:, :, 1 : 1 + N]
        out = torch.randn(L, M, 8, device=device, dtype=out_dtype)[:, :, 1 : 1 + N]
        C = torch.randn(L, M, 8, device=device, dtype=out_dtype)[:, :, 1 : 1 + N]
        rv = torch.randn(L, 8, device=device, dtype=torch.float32)[:, 1 : 1 + N]
        cv = torch.randn(L, M, device=device, dtype=torch.float32)
        assert out.data_ptr() % 16 != 0
    elif case == "m_major_c":
        N = 12
        ws = torch.randn(L * split_k, M, N, device=device, dtype=torch.float32)
        out = torch.randn(L, M, N, device=device, dtype=out_dtype)
        C = torch.randn(L, N, M, device=device, dtype=out_dtype).mT
        assert C.stride(-1) != 1
        rv = torch.randn(L, N, device=device, dtype=torch.float32)
        cv = torch.randn(L, M, device=device, dtype=torch.float32)
    elif case == "strided_rowvec_colvec":
        N = 8
        ws = torch.randn(L * split_k, M, N, device=device, dtype=torch.float32)
        out = torch.randn(L, M, N, device=device, dtype=out_dtype)
        C = torch.randn(L, M, N, device=device, dtype=out_dtype)
        rv = torch.randn(L, N * 2, device=device, dtype=torch.float32)[:, ::2]
        cv = torch.randn(L, M * 2, device=device, dtype=torch.float32)[:, ::2]
        assert rv.stride(-1) == 2 and cv.stride(-1) == 2

    out_init = out.clone()
    alpha, beta = 0.5, 2.0
    split_k_reduce(
        ws,
        out,
        split_k,
        alpha=alpha,
        beta=beta,
        C=C,
        rowvec_bias=rv,
        colvec_bias=cv,
        add_to_output=True,
    )
    ws_sum = ws.view(L, split_k, M, N).sum(dim=1)
    ref = (
        alpha * ws_sum
        + beta * C.float()
        + rv[:, None, :].float()
        + cv[:, :, None].float()
        + out_init.float()
    ).to(out_dtype)
    atol = 1e-4 if out_dtype == torch.float32 else 2e-2
    rtol = 1e-4 if out_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


def test_split_k_reduce_singleton_and_noncontiguous_outputs():
    """Singleton N output view must work; non-unit last-dim output stride must be rejected."""
    from quack.split_k_reduce import split_k_reduce

    device = "cuda"
    L, M, split_k = 2, 7, 3
    torch.manual_seed(0)
    ws = torch.randn(L * split_k, M, 1, device=device, dtype=torch.float32)
    out_singleton = torch.empty(L, 1, M, device=device, dtype=torch.float32).transpose(1, 2)
    assert out_singleton.shape == (L, M, 1) and out_singleton.stride() == (M, 1, M)
    split_k_reduce(ws, out_singleton, split_k)
    torch.testing.assert_close(
        out_singleton, ws.view(L, split_k, M, 1).sum(dim=1), atol=1e-4, rtol=1e-4
    )

    bad_out = torch.empty(L, 4, M, device=device, dtype=torch.float32).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        split_k_reduce(
            torch.randn(L * split_k, M, 4, device=device, dtype=torch.float32),
            bad_out,
            split_k,
        )
