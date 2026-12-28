# Copyright (c) 2026, Tri Dao.
"""SM90 weight-only-quantized GEMM (W4A16) tests: scale-factor-strip formats
(nvfp4, int4, int4awq, mxfp4, mxfp8 — the strip rides the SFA aux operand),
the qtip trellis family, and fn-authored packed formats.

The roundtrip tests check each participating format's prepare and decode_k16
together: GEMM must match a matmul against the format's fp32 dequant reference.
Large QTIP cases start from random valid trellis streams instead of running the
Viterbi encoder. test_qtip_quantize_roundtrip covers the encoder end to end.
"""

import pytest
import torch

from quack.blockscaled import convert as C
from quack.operand_transform.formats import DecodeFormat, Qtip, Qtip2, W4_FORMATS
from quack.operand_transform.formats import qtip as Q
from quack.operand_transform.formats import repack as U
from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_w4 import gemm_w4a16
from quack.operand_transform import PackedInput, PackedWeight, a_transform

_ARCH = get_device_capacity(torch.device("cuda"))[0] if torch.cuda.is_available() else 0
pytestmark = pytest.mark.skipif(
    _ARCH not in (9, 12),
    reason="W4A16 (register-sourced transform mainloop) is SM90/SM120 only",
)
# int4sm (promote) needs the per-k-tile promote seam, which SM120's warp-MMA
# mainloop does not implement; int4smf (folded, fast-accum fp8) runs on both.
sm90_only = pytest.mark.skipif(_ARCH != 9, reason="W4A8 promote (int4sm) is SM90 only")

# Every registered 16-bit-MMA format, opt-out via DecodeFormat.roundtrip
# (int8/fp8: per-channel scale is an epilogue concern). fp8-MMA formats are
# W4A8 — e4m3 activations, own tests below.
_ROUNDTRIP = [n for n, f in W4_FORMATS.items() if f.roundtrip and f.mma_dtype.width == 16]


def _random_qtip_stream(fmt, n, k):
    # Any byte string is a valid tail-biting stream. GEMM tests need not run
    # the offline 2^16-state Viterbi encoder, especially on async-compile retries.
    shape = (n // 64, k // fmt.tile_k, 128, fmt.tile_k // 4)
    return torch.randint(0, 256, shape, device="cuda", dtype=torch.uint8)


def _check_format_gemm(fmt, act, q, sf, n):
    blob, sf_blob = fmt.prepare(q, sf)
    out = gemm_w4a16(act, blob, sf_blob, wformat=fmt.name)
    ref = act.float() @ fmt.dequant_reference(q, sf).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("fmtname", ["int4", "int4smf"])
def test_w4_wrapper_matches_public_mod(fmtname):
    """One-hot inputs isolate the decode and scales, including the padded N tail."""
    from quack.epilogue.library import linear, scaled_mm
    from quack.gemm_w4 import gemm_w4a8

    torch.manual_seed(27)
    n, k = 192, 128
    fmt = W4_FORMATS[fmtname]
    q, sf = fmt.quantize_reference(torch.randn(n, k, device="cuda"))
    weight = PackedWeight.from_quantized(q, sf, format=fmtname)
    assert (weight.logical_n, weight.padded_n, weight.k) == (n, 256, k)
    ref = fmt.dequant_reference(q, sf).T
    eye = torch.eye(k, device="cuda")
    if fmtname == "int4":
        act = eye.bfloat16()
        ref = ref * 0.5

        def wrapper(a):
            return gemm_w4a16(a, weight, tensor_scale=0.5)

        def direct(a):
            return linear(a, weight, alpha=0.5, tuned=False)["D"]

    else:
        act = eye.to(torch.float8_e4m3fn)
        sa = torch.ones(k, device="cuda")
        sb = sf[1]
        with pytest.raises(ValueError, match="chan_scale"):
            gemm_w4a8(act, weight, act_scale=sa, chan_scale=sb[:-1])

        def wrapper(a):
            return gemm_w4a8(a, weight, act_scale=sa, chan_scale=sb)

        def direct(a):
            return scaled_mm(
                a, weight, sa=sa[None], sb=sb[None], out_dtype=torch.bfloat16, tuned=False
            )["D"]

    compiled = torch.compile(wrapper, fullgraph=True)
    for a, expected in ((act, ref), (eye.flip(0).to(act.dtype), ref.flip(0))):
        actual = wrapper(a)
        torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)
        assert torch.equal(actual, direct(a))
        assert torch.equal(actual, compiled(a))


def test_w4a8_empty_contraction():
    """The packed layout has a compile-time K, so K=0 raises rather than leaving out unwritten."""
    from quack.gemm_w4 import gemm_w4a8

    m, n = 512, 128
    a = torch.empty(m, 0, device="cuda", dtype=torch.bfloat16)
    blob = torch.empty(2, 0, 128, 32, device=a.device, dtype=torch.uint8)
    weight = PackedWeight(blob, format="int4smf", n_out=n)
    with pytest.raises(ValueError, match="K > 0"):
        gemm_w4a8(a, weight, chan_scale=torch.ones(n, device=a.device), out=a.new_empty(m, n))


def test_w4_live_pointer_alignment():
    from quack.epilogue.library import linear

    torch.manual_seed(28)
    fmt = W4_FORMATS["int4"]
    q, sf = fmt.quantize_reference(torch.randn(128, 128, device="cuda"))
    weight = PackedWeight.from_quantized(q, sf, format="int4")
    a = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    c, d = torch.zeros_like(a), torch.empty_like(a)
    # Identical shape and stride to the aligned tensors, including on a cache hit.
    bad = a.new_empty(a.numel() + 1)[1:].view_as(a)
    with pytest.raises(ValueError, match="A data_ptr"):
        linear(bad, weight, c=c, out={"D": d}, tuned=False)
    # The base pointer can be aligned while subsequent TMA lines are not.
    bad_stride = a.new_empty(128, 129)[:, :128]
    for residual in (bad_stride, bad_stride.T):
        with pytest.raises(ValueError, match="C outer stride"):
            linear.plan(a, weight, c=residual, out={"D": d})
    linear(a, weight, c=c, out={"D": d}, tuned=False)
    ref = fmt.dequant_reference(q, sf).T.bfloat16()
    assert torch.equal(d, ref)
    with pytest.raises(ValueError, match="D data_ptr"):
        linear(a, weight, c=c, out={"D": bad}, tuned=False)
    plan = linear.plan(a, weight, c=c, out={"D": d})
    with pytest.raises(ValueError, match="C data_ptr"):
        plan.run(a, weight, c=bad, out={"D": d})
    plan.run(a.flip(0), weight, c=c, out={"D": d})
    assert torch.equal(d, ref.flip(0))
    linear(a, weight, c=a.T, out={"D": d}, tuned=False)
    assert torch.equal(d, ref + a.T)


@pytest.mark.parametrize("fmtname", _ROUNDTRIP)
@pytest.mark.parametrize("m,n,k", [(16, 1024, 2048), (300, 2112, 4096)])
def test_format_roundtrip(m, n, k, fmtname):
    fmt = W4_FORMATS[fmtname]
    torch.manual_seed(11)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    if isinstance(fmt, (Qtip, Qtip2)):
        q, sf = _random_qtip_stream(fmt, n, k), None
    else:
        w = torch.randn(n, k, device="cuda", dtype=torch.float32)
        q, sf = fmt.quantize_reference(w)
    _check_format_gemm(fmt, act, q, sf, n)


@pytest.mark.parametrize("fmtname", ["qtip", "qtip2", "qtip2s"])
def test_qtip_quantize_roundtrip(fmtname):
    fmt = W4_FORMATS[fmtname]
    torch.manual_seed(11)
    n, k = 64, 2 * fmt.tile_k  # odd N tile count exercises padding in prepare
    act = torch.randn(17, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    # Encode the same 256 sequences with an uneven last batch. Packing must
    # not depend on where the Viterbi batches split.
    if fmtname == "qtip":
        batched, _ = Q.quantize_qtip_reference(w, batch_size=100)
    else:
        values = Q.qtip2s_state_values(w.device) if fmtname == "qtip2s" else None
        batched, _ = Q.quantize_qtip2_reference(w, batch_size=100, tile_k=fmt.tile_k, values=values)
    assert torch.equal(q, batched)
    assert (fmt.dequant_reference(q, sf) - w).square().mean().item() < 0.01
    _check_format_gemm(fmt, act, q, sf, n)


@pytest.mark.parametrize("wformat", ["qtip", "qtip2s", "qtip2"])
def test_gemm_qtip_decode_exactness(wformat):
    """Trellis decodes must be bit-exact vs the host reference: with one-hot
    activations the kernel output IS the decoded weight matrix. This pins the
    window extraction (incl. the tail-biting wrap into xw[0]) and the hash
    math against formats/qtip.py. Random streams exercise every
    window/wrap path without a Viterbi run; tile_k=128 (qtip2) runs the
    8-block-per-tile mainloop."""
    torch.manual_seed(12)
    n, k = 128, 256
    blob = _random_qtip_stream(W4_FORMATS[wformat], n, k)
    act = torch.eye(k, device="cuda", dtype=torch.bfloat16)
    out = gemm_w4a16(act, blob, wformat=wformat)  # (K, N) = dequant(W)^T
    w_ref = W4_FORMATS[wformat].dequant_reference(blob, None).to(torch.bfloat16)
    assert torch.equal(out, w_ref.t().contiguous()), f"{wformat} decode must be bit-exact"


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 4096, 4096),  # single-token decode
        (16, 2048, 5120),
        (300, 2112, 4096),  # M not a tile multiple
        (2048, 4096, 2048),  # prefill
    ],
)
def test_gemm_w4a16_shapes(m, n, k):
    torch.manual_seed(3)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    fmt = W4_FORMATS["qtip2s"]
    q = _random_qtip_stream(fmt, n, k)
    blob, _ = fmt.prepare(q, None)
    out = gemm_w4a16(act, blob, wformat="qtip2s")
    ref = act.float() @ fmt.dequant_reference(q, None).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize(
    "tile_m,tile_n",
    [
        (64, 16),  # decode config, occupancy 2
        (128, 16),  # 2 math warpgroups + occupancy 2
        (128, 128),
        (256, 128),  # MMA_M = 2 per warpgroup
    ],
)
def test_gemm_w4a16_configs(tile_m, tile_n):
    torch.manual_seed(4)
    m, n, k = 512, 1536, 1152  # N divisible by 64 but ragged vs tiles; odd k-tiles
    if n % tile_m:
        pytest.skip("padded N not divisible by tile_m")
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    fmt = W4_FORMATS["qtip2s"]
    q = _random_qtip_stream(fmt, n, k)
    blob, _ = fmt.prepare(q, None)
    out = gemm_w4a16(act, blob, wformat="qtip2s", tile_m=tile_m, tile_n=tile_n)
    ref = act.float() @ fmt.dequant_reference(q, None).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)


def test_gemm_w4a16_tensor_scale():
    """Per-tensor weight scale rides the epilogue alpha."""
    torch.manual_seed(5)
    m, n, k = 64, 512, 768
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    fmt = W4_FORMATS["qtip2s"]
    q = _random_qtip_stream(fmt, n, k)
    blob, _ = fmt.prepare(q, None)
    out = gemm_w4a16(act, blob, tensor_scale=0.03125, wformat="qtip2s")
    ref = (act.float() @ fmt.dequant_reference(q, None).t()) * 0.03125
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("split_k", [2, 4])
def test_gemm_w4a16_split_k(split_k):
    """Serial split-k (the decode-shape grid-starvation fix) must stay
    bit-exact on the one-hot probe: each output row has a single nonzero
    contribution, so split accumulation introduces no rounding."""
    torch.manual_seed(14)
    n, k = 128, 512
    blob = _random_qtip_stream(W4_FORMATS["qtip2s"], n, k)
    act = torch.eye(k, device="cuda", dtype=torch.bfloat16)
    out = gemm_w4a16(act, blob, wformat="qtip2s", split_k=split_k)
    w_ref = W4_FORMATS["qtip2s"].dequant_reference(blob, None).to(torch.bfloat16)
    assert torch.equal(out, w_ref.t().contiguous())
    # repeat on the CACHED buffers: the kernel must leave the semaphore reset
    out2 = gemm_w4a16(act, blob, wformat="qtip2s", split_k=split_k)
    assert torch.equal(out2, w_ref.t().contiguous())


def test_gemm_w4a16_split_k_auto():
    """The auto heuristic picks split_k=2 for a starved grid (N=4096 -> 64
    CTAs) and must match the split_k=1 result within accumulation tolerance."""
    torch.manual_seed(15)
    n, k = 4096, 4096
    fmt = W4_FORMATS["qtip2s"]
    q = _random_qtip_stream(fmt, n, k)
    blob, _ = fmt.prepare(q, None)
    act = torch.randn(4, k, device="cuda", dtype=torch.bfloat16)
    out_auto = gemm_w4a16(act, blob, wformat="qtip2s")  # auto -> 2
    ref = act.float() @ fmt.dequant_reference(q, None).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out_auto[:, :n].float(), ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize(
    "fmtname", ["nvfp4", "mxfp4", "mxfp8", "int4", "int4_g64", "int4_g32", "int4awq"]
)
def test_gemm_sf_decode_exactness(fmtname):
    """Every strip decode is a single bf16 rounding away from the fp32-exact
    reference product, so with one-hot activations the kernel output must be
    BIT-exact vs the host dequant reference cast to bf16 — fp4: e2m1's 2
    significand bits x a 4-bit e4m3 / power-of-2 e8m0 scale fit bf16's 8
    (fully exact); mxfp8: e4m3 c bf16 (incl. denormals, HMUL2 honors them)
    x power-of-2 scale (exact); int4/int4awq: the integer q-8 / q-z is
    exact via HADD2 (awq: c = -(128+z) folded into the bias add), then ONE
    HMUL2 rounding = the reference's cast. This pins the whole SFA path —
    strip repack, TMA box, smem layout, pair_slot word indexing — not just
    'close enough'."""
    torch.manual_seed(12)
    n, k = 256, 512
    fmt = W4_FORMATS[fmtname]
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, sf_blob = fmt.prepare(q, sf)
    act = torch.eye(k, device="cuda", dtype=torch.bfloat16)
    out = gemm_w4a16(act, blob, sf_blob, wformat=fmtname)  # (K, N) = dequant(W)^T
    w_ref = fmt.dequant_reference(q, sf).to(torch.bfloat16)
    assert torch.equal(out[:, :n], w_ref.t().contiguous()), f"{fmtname} decode must be bit-exact"


@pytest.mark.parametrize("tile_m,tile_n", [(64, 16), (128, 128), (256, 128)])
def test_gemm_sf_configs(tile_m, tile_n):
    """SF strip across tile configs: tile_m=128/256 exercise the multi-m64
    strip slices (and MMA_M = 2 per warpgroup at 256); (64, 16) the
    occupancy-2 decode config."""
    torch.manual_seed(6)
    m, n, k = 256, 1536, 1024
    if n % tile_m:
        pytest.skip("padded N not divisible by tile_m")
    fmt = W4_FORMATS["int4"]
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, sf_blob = fmt.prepare(q, sf)
    out = gemm_w4a16(act, blob, sf_blob, wformat="int4", tile_m=tile_m, tile_n=tile_n)
    ref = act.float() @ fmt.dequant_reference(q, sf).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("split_k", [2, 4])
def test_gemm_sf_split_k(split_k):
    """SF strip + serial split-k, bit-exact on the one-hot probe (see
    test_gemm_w4a16_split_k; nvfp4's decode is exact, so splitting adds no
    rounding)."""
    torch.manual_seed(16)
    n, k = 128, 1024
    fmt = W4_FORMATS["nvfp4"]
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, sf_blob = fmt.prepare(q, sf)
    act = torch.eye(k, device="cuda", dtype=torch.bfloat16)
    out = gemm_w4a16(act, blob, sf_blob, wformat="nvfp4", split_k=split_k)
    w_ref = fmt.dequant_reference(q, sf).to(torch.bfloat16)
    assert torch.equal(out[:, :n], w_ref.t().contiguous())


def _gemm_launch_grid(fn, trace_path):
    """Launched CUDA grid (gx, gy, gz) of the single QuACK GEMM executed by fn().

    Retries once if Kineto omits the kernel event under heavy CI load; returns
    None if both captures miss so the caller can skip only the profiler check.
    """
    import json

    for _ in range(2):
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(trace_path))
        with open(trace_path) as f:
            events = json.load(f)["traceEvents"]
        grids = [
            tuple(e["args"]["grid"])
            for e in events
            if e.get("cat") == "kernel"
            and "grid" in e.get("args", {})
            and "quack" in e.get("name", "").lower()
            and "gemm" in e.get("name", "").lower()
        ]
        if grids:
            assert len(grids) == 1, f"expected a single QuACK GEMM launch, got {grids}"
            return grids[0]
    return None


@pytest.mark.parametrize(
    "case,m,tile_n,cluster_n",
    [
        ("occ2_between_caps", 16, 16, 1),
        ("occ2_capped", 16, 16, 1),
        ("occ1_control", 16, 64, 1),
        ("occ2_cluster_n2", 32, 16, 2),
    ],
)
def test_occupancy2_persistent_grid_scales(case, m, tile_n, cluster_n, tmp_path):
    """Occupancy-2 W4 decode kernels (tile_N <= 32, min_blocks_per_mp=2) must
    scale their persistent grid cap by occupancy so 2 CTAs/SM actually launch,
    while occupancy-1 kernels (tile_N > 32) remain capped at max_active_clusters."""
    from quack.cute_dsl_utils import get_max_active_clusters

    if cluster_n > 1 and _ARCH != 9:
        pytest.skip("CTA clusters > 1x1x1 are SM90-only")
    torch.empty(1, device="cuda")  # ensure live primary CUDA context before HardwareInfo query
    mac = get_max_active_clusters(cluster_n)
    if case == "occ2_between_caps":
        # Strictly between mac and 2*mac for any mac >= 2 (and == 2*mac for mac == 1)
        num_tiles_m = mac + max(1, mac // 2)
        expected_grid = (1, 1, num_tiles_m)
    elif case == "occ2_capped":
        num_tiles_m = 2 * mac + max(1, mac // 2)
        expected_grid = (1, 1, 2 * mac)
    elif case == "occ1_control":
        num_tiles_m = 2 * mac + max(1, mac // 2)
        expected_grid = (1, 1, mac)
    else:  # occ2_cluster_n2: m=32 -> 2 N-tiles = 1 cluster along N
        num_tiles_m = 2 * mac + max(1, mac // 2)
        expected_grid = (1, cluster_n, 2 * mac)

    fmt = W4_FORMATS["qtip2s"]
    k = 256
    n = num_tiles_m * 64
    torch.manual_seed(17)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    blob = torch.randint(0, 256, (num_tiles_m, k // 64, 128, 16), device="cuda", dtype=torch.uint8)
    call = lambda: gemm_w4a16(
        act,
        blob,
        wformat="qtip2s",
        tile_m=64,
        tile_n=tile_n,
        cluster_n=cluster_n,
        split_k=1,
    )
    out = call()
    ref = act.float() @ fmt.dequant_reference(blob, None).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)

    grid = _gemm_launch_grid(call, tmp_path / f"{case}.json")
    if grid is None:
        pytest.skip("profiler did not expose the QuACK GEMM grid")
    assert grid == expected_grid, f"{case}: expected grid {expected_grid}, got {grid}"


def test_occupancy2_split_k_one_wave_uses_sliced_workspace(monkeypatch):
    """Occupancy-2 W4 split-K with mac < ntiles * split_k <= 2 * mac fits in one
    resident wave and must allocate the sliced (split_k - 1) serial workspace."""
    import quack.gemm_runtime.host as host
    from quack.cute_dsl_utils import get_max_active_clusters

    torch.empty(1, device="cuda")
    mac = get_max_active_clusters(1)
    split_k = 4
    # Smallest tile count strictly above mac; fits in <= 2*mac whenever mac >= split_k.
    num_tiles_m = mac // split_k + 1
    if not (mac < num_tiles_m * split_k <= 2 * mac):
        pytest.skip(f"no integer tile count in (mac, 2*mac] for mac={mac}, split_k={split_k}")

    seen = []
    orig_alloc = host.alloc_split_k_kernel_buffers

    def spy(*args, **kwargs):
        sem, ws = orig_alloc(*args, **kwargs)
        seen.append((kwargs["max_resident_ctas"], ws.shape[0]))
        return sem, ws

    monkeypatch.setattr(host, "alloc_split_k_kernel_buffers", spy)
    fmt = W4_FORMATS["qtip2s"]
    m, k = 16, 512
    n = num_tiles_m * 64
    torch.manual_seed(18)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    blob = torch.randint(0, 256, (num_tiles_m, k // 64, 128, 16), device="cuda", dtype=torch.uint8)
    out = gemm_w4a16(act, blob, wformat="qtip2s", tile_m=64, tile_n=16, split_k=split_k)
    ref = act.float() @ fmt.dequant_reference(blob, None).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)

    assert len(seen) == 1
    max_resident_ctas, ws_elems = seen[0]
    assert max_resident_ctas == 2 * mac
    assert ws_elems == 64 * 16 * (split_k - 1)


@sm90_only
def test_w4_tile_m192_small_n_stays_occupancy1():
    """3-WG SM90 tile (192, 32) has 512 threads/CTA and must stay occupancy 1
    instead of entering the 1-WG occupancy-2 register budget (setmaxnreg deadlock)."""
    fmt = W4_FORMATS["qtip2s"]
    assert fmt.target_occupancy(9, 192, 32) == 1
    m, n, k = 32, 384, 256
    torch.manual_seed(19)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    blob = torch.randint(0, 256, (n // 64, k // 64, 128, 16), device="cuda", dtype=torch.uint8)
    out = gemm_w4a16(act, blob, wformat="qtip2s", tile_m=192, tile_n=32, split_k=1)
    ref = act.float() @ fmt.dequant_reference(blob, None).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)


# ── W4A8 (int4sm: promote / slow-accum format) ───────────────────────────────


def _w4a8_setup(m, n, k, seed=13):
    from quack.gemm_w4 import quantize_act_per_token_fp8

    fmt = W4_FORMATS["int4sm"]
    torch.manual_seed(seed)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32) * 2.0
    q, sf = fmt.quantize_reference(w)
    blob, sf_blob = fmt.prepare(q, sf)
    af, sfa = quantize_act_per_token_fp8(act)
    # both operands' quantization is in the reference: the kernel is exact up
    # to the fp8 WGMMA accumulator + one bf16 store rounding
    ref = (af.float() * sfa[:, None]) @ fmt.dequant_reference(q, sf).t()
    return af, sfa, blob, sf_blob, ref


@pytest.mark.parametrize("k", [128, 256, 384, 1024])
@sm90_only
def test_gemm_w4a8_decode_exactness(k):
    """One-hot e4m3 activations with unit token scales make the kernel output
    the dequantized weights EXACTLY (q and the promote are fp32-exact; one
    bf16 rounding at D — same as the reference cast): pins the fp8-fragment
    blob order, the strip slots, and the per-k-tile promote (k sweeps the
    first/preload/steady/last mainloop tile structures)."""
    from quack.gemm_w4 import gemm_w4a8

    fmt = W4_FORMATS["int4sm"]
    torch.manual_seed(14)
    n = 128
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, sf_blob = fmt.prepare(q, sf)
    af = torch.eye(k, device="cuda").to(torch.float8_e4m3fn)
    ones = torch.ones(k, device="cuda", dtype=torch.float32)
    out = gemm_w4a8(af, blob, sf_blob, act_scale=ones, tile_m=128, tile_n=64, split_k=1)
    w_ref = fmt.dequant_reference(q, sf).to(torch.bfloat16)
    assert torch.equal(out.t().contiguous(), w_ref), "w4a8 decode+promote must be bit-exact"


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 4096, 4096),  # single-token decode (small-N budgets + auto split-k)
        (16, 2048, 5120),
        (300, 2112, 4096),  # M not a tile multiple, N padded to 128
        (2048, 4096, 2048),  # prefill (tile_n capped at 192: slow accum)
    ],
)
@sm90_only
def test_gemm_w4a8_shapes(m, n, k):
    from quack.gemm_w4 import gemm_w4a8

    af, sfa, blob, sf_blob, ref = _w4a8_setup(m, n, k)
    out = gemm_w4a8(af, blob, sf_blob, act_scale=sfa)
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("tile_m,tile_n", [(64, 128), (128, 128), (128, 192)])
@sm90_only
def test_gemm_w4a8_configs(tile_m, tile_n):
    from quack.gemm_w4 import gemm_w4a8

    af, sfa, blob, sf_blob, ref = _w4a8_setup(128, 1024, 2048, seed=15)
    out = gemm_w4a8(af, blob, sf_blob, act_scale=sfa, tile_m=tile_m, tile_n=tile_n, split_k=1)
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out.float(), ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("split_k", [2, 4])
@sm90_only
def test_gemm_w4a8_split_k(split_k):
    from quack.gemm_w4 import gemm_w4a8

    af, sfa, blob, sf_blob, ref = _w4a8_setup(8, 1024, 8192, seed=16)
    out = gemm_w4a8(af, blob, sf_blob, act_scale=sfa, tile_m=128, tile_n=16, split_k=split_k)
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out.float(), ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("k", [128, 384, 1024])
def test_gemm_w4a8_folded_decode_exactness(k):
    """Folded W4A8 (int4smf): the scaled-LUT decode's e4m3 rounding must
    match the reference exactly — one-hot acts pin the per-(row, tile) table
    build (cvt.rn.satfinite) against dequant_int4smf_reference bitwise."""
    from quack.gemm_w4 import gemm_w4a8

    fmt = W4_FORMATS["int4smf"]
    torch.manual_seed(18)
    n = 128
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, strip = fmt.prepare(q, sf)
    af = torch.eye(k, device="cuda").to(torch.float8_e4m3fn)
    ones = torch.ones(k, device="cuda", dtype=torch.float32)
    out = gemm_w4a8(
        af,
        blob,
        strip,
        act_scale=ones,
        chan_scale=sf[1],
        tile_m=128,
        tile_n=64,
        split_k=1,
        wformat="int4smf",
    )
    w_ref = fmt.dequant_reference(q, sf).to(torch.bfloat16)
    assert torch.equal(out.t().contiguous(), w_ref)


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 4096, 4096),
        (300, 2112, 4096),  # ragged M/N (chan_scale padding path)
        (2048, 4096, 2048),  # prefill (no-drain fast-accum path, tile_n 256)
    ],
)
def test_gemm_w4a8_folded_shapes(m, n, k):
    from quack.gemm_w4 import gemm_w4a8, quantize_act_per_token_fp8

    fmt = W4_FORMATS["int4smf"]
    torch.manual_seed(19)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32) * 2.0
    q, sf = fmt.quantize_reference(w)
    blob, strip = fmt.prepare(q, sf)
    af, sfa = quantize_act_per_token_fp8(act)
    out = gemm_w4a8(af, blob, strip, act_scale=sfa, chan_scale=sf[1], wformat="int4smf")
    # the reference already carries the fold's e4m3 rounding; the remaining
    # error is the fast-accum fp8 chain + one bf16 store rounding
    ref = (af.float() * sfa[:, None]) @ fmt.dequant_reference(q, sf).t()
    atol = ref.abs().max().item() * 2**-6 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=2e-2)


@sm90_only
def test_gemm_w4a8_bf16_act_convenience():
    """bf16 acts quantize per-token internally; bitwise == the manual path."""
    from quack.gemm_w4 import gemm_w4a8, quantize_act_per_token_fp8

    torch.manual_seed(17)
    m, n, k = 32, 512, 1024
    fmt = W4_FORMATS["int4sm"]
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, sf_blob = fmt.prepare(q, sf)
    out = gemm_w4a8(act, blob, sf_blob, tile_m=128, tile_n=32, split_k=1)
    af, sfa = quantize_act_per_token_fp8(act)
    out2 = gemm_w4a8(af, blob, sf_blob, act_scale=sfa, tile_m=128, tile_n=32, split_k=1)
    assert torch.equal(out, out2)


def test_sf_blob_arg_mismatch():
    """Strip formats require the SF blob (and strip-free formats reject one)."""
    act = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
    blob = torch.zeros(2, 2, 128, 16, device="cuda", dtype=torch.uint8)
    with pytest.raises(AssertionError, match="repacked SF blob"):
        gemm_w4a16(act, blob, wformat="nvfp4")
    with pytest.raises(AssertionError, match="sf=None"):
        gemm_w4a16(act, blob, blob, wformat="qtip2s")


# ── "New format in how many lines?" demo: fn-authored packed decode ──────────
# int8 weights with a per-tensor bf16 scale folded into the decode (a format
# none of the registered ones cover without the epilogue-scale plumbing),
# composed entirely from existing building blocks. Everything below IS the
# full implementation: host references, repack reuse, and the decode fn. It
# plugs into the stock gemm_w4a16 wrapper unchanged.

_I8_SCALE = 0.03125  # power of 2: bf16-exact, so the roundtrip is exact


def _bf16x2_bits(x: float) -> int:
    b = torch.tensor(x, dtype=torch.bfloat16).view(torch.uint16).item()
    return b | (b << 16)


def _quantize_int8_ts(w):
    q = (w.float() / _I8_SCALE).round().clamp(-128, 127).to(torch.int8)
    return q, None


_int8_ts = PackedInput(
    name="int8_ts",
    w8=True,
    prepare=lambda q, sf: (U.repack_w8a16_weight(q), None),
    quantize_reference=_quantize_int8_ts,
    dequant_reference=lambda q, sf: q.float() * _I8_SCALE,
)


@a_transform(packed=_int8_ts)
def _int8_ts_fn(xw, sfw, b, consts):
    from cutlass import Int32

    ra, rb = C.decode_i8x4_to_bf16x4_dp4a(xw[2 * b])
    rc, rd = C.decode_i8x4_to_bf16x4_dp4a(xw[2 * b + 1])
    h = Int32(_bf16x2_bits(_I8_SCALE))
    return (
        C.mul_bf16x2_bcast(ra, h, False),
        C.mul_bf16x2_bcast(rb, h, True),
        C.mul_bf16x2_bcast(rc, h, False),
        C.mul_bf16x2_bcast(rd, h, True),
    )


@pytest.mark.parametrize("m,n,k", [(16, 1024, 2048), (300, 2112, 4096)])
def test_new_format_int8_ts_demo(m, n, k):
    fmt = _int8_ts_fn  # a packed fn transform IS a DecodeFormat
    torch.manual_seed(13)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, _ = fmt.prepare(q, sf)
    out = gemm_w4a16(act, blob, wformat=fmt)
    ref = act.float() @ fmt.dequant_reference(q, sf).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)


def test_packed_fn_transform_async_compile(through_pool):
    """A packed fn transform's kernel compiles in an async-compile worker. The
    DecodeFormat wrapping the fn has a ``@cute.jit`` decode, and the DSL needs
    its source: a format class defined inside a function reaches the worker
    by value, without source, and the kernel falls back to an in-process
    compile. (The weight geometry is static in the kernel and no other test
    uses this one, so the kernel is cold in this process too.)"""
    fmt = _int8_ts_fn  # a packed fn transform IS a DecodeFormat
    torch.manual_seed(17)
    m, n, k = 16, 768, 1024
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, _ = fmt.prepare(q, sf)
    out, compiled = through_pool(lambda: gemm_w4a16(act, blob, wformat=fmt))
    assert compiled == 1, "the compile did not go through the pool"
    ref = act.float() @ fmt.dequant_reference(q, sf).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)


def test_occupancy2_pool_object_matches_in_process(through_pool, tmp_path_factory, monkeypatch):
    """An occupancy-2 decode kernel (min_blocks_per_mp=2) must export the same
    .o from a GPU-blind pool worker as from an in-process compile. Regression
    (cutlass-dsl 4.9): the DSL derives the automatic smem carveout only when the
    CUDA device matches the target arch, so pool workers silently dropped the
    kernel's preferred-carveout attribute and every numerical test still passed."""
    from functools import wraps
    from pathlib import Path

    import quack.cache as cache_state
    from quack.cache import async_compile
    from quack.gemm_runtime import host

    compile_fn = host._compile_gemm_epi
    keys = []

    # Record the arguments without hiding the compiler's importable binding.
    @wraps(compile_fn)
    def recording_compile(*args, **kwargs):
        keys.append((args, kwargs))
        return compile_fn(*args, **kwargs)

    monkeypatch.setattr(host, "_compile_gemm_epi", recording_compile)
    torch.manual_seed(4)
    # weight geometry is static in the kernel: a shape no other test uses keeps
    # the key cold in the session pool, which dedupes requests by key
    m, n, k = 16, 640, 1280
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    fmt = W4_FORMATS["qtip2s"]
    q = _random_qtip_stream(fmt, n, k)
    blob, _ = fmt.prepare(q, None)
    out, compiled = through_pool(
        lambda: gemm_w4a16(act, blob, wformat="qtip2s", tile_m=64, tile_n=16), cold=[compile_fn]
    )
    assert compiled == 1, "the compile did not go through the pool"
    ref = act.float() @ fmt.dequant_reference(q, None).t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out[:, :n].float(), ref, atol=atol, rtol=1e-2)
    pool_dir = Path(cache_state.CACHE_DIR)

    # Same key, compiled in this (GPU-visible) process into a fresh cache dir.
    in_process_dir = tmp_path_factory.mktemp("in_process")
    monkeypatch.setattr(cache_state, "CACHE_DIR", str(in_process_dir))
    args, kwargs = keys[-1]
    saved = dict(compile_fn.cache)
    compile_fn.cache.clear()
    n_fallbacks = len(async_compile._fallbacks)
    try:
        with async_compile.suppress_pool():
            compile_fn(*args, **kwargs)
    finally:
        compile_fn.cache.clear()
        compile_fn.cache.update(saved)
        del async_compile._fallbacks[n_fallbacks:]  # deliberate, not a pool miss
    (in_process_obj,) = in_process_dir.rglob("*.o")
    (pool_obj,) = pool_dir.rglob(in_process_obj.name)
    assert pool_obj.read_bytes() == in_process_obj.read_bytes(), (
        "pool .o differs from the in-process compile of the same key"
    )
    # On cutlass-dsl >= 4.9, also assert the .o actually carries the explicit
    # preferred_smem_carveout=100 call inside __cute_internal_func_cuda_load
    # (not just that both sides dropped it).
    import platform
    import re
    import shutil
    import subprocess
    import cutlass

    ver = tuple(int(p) for p in cutlass.__version__.split(".")[:2] if p.isdigit())
    objdump = shutil.which("objdump")
    if ver >= (4, 9) and platform.machine() == "x86_64" and objdump:
        ver_out = subprocess.run([objdump, "--version"], capture_output=True, text=True).stdout
        if "GNU objdump" in ver_out:
            dis = subprocess.run(
                [objdump, "-dr", str(pool_obj)], capture_output=True, text=True, check=True
            ).stdout
            # Extract __cute_internal_func_cuda_load and check that attr=9 (0x9 -> %esi)
            # and value=100 (0x64 -> %edx) appear together right before a call.
            m_fn = re.search(
                r"<__cute_internal_func_cuda_load>:(.*?)(?:\n[0-9a-f]+ <|\Z)", dis, re.S
            )
            assert m_fn is not None, "__cute_internal_func_cuda_load not found in pool .o"
            body = m_fn.group(1)
            assert re.search(
                r"mov\s+\$0x9,%esi\b(?:(?!\bcall\b).){0,200}mov\s+\$0x64,%edx\b(?:(?!\bcall\b).){0,200}\bcall\b",
                body,
                re.S,
            ) or re.search(
                r"mov\s+\$0x64,%edx\b(?:(?!\bcall\b).){0,200}mov\s+\$0x9,%esi\b(?:(?!\bcall\b).){0,200}\bcall\b",
                body,
                re.S,
            ), "expected cudaFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT=9, 100) in pool .o"


def test_format_is_its_own_transform_handle(monkeypatch):
    """A decode format is the ``transform_a=`` mod itself, whether it is
    written as a class or as a packed fn, and a registry name is only a way
    to look one up: every spelling is one handle and one kernel."""
    from quack.operand_transform import FnFormat
    from quack.operand_transform.host import as_transform_mod
    from quack.operand_transform.mod import TransformModBase

    assert isinstance(_int8_ts_fn, FnFormat) and isinstance(_int8_ts_fn, TransformModBase)
    assert as_transform_mod(_int8_ts_fn) is _int8_ts_fn and _int8_ts_fn.owned_fmt is _int8_ts_fn
    monkeypatch.setitem(W4_FORMATS, "int8_ts_registered", _int8_ts_fn)
    assert as_transform_mod("int8_ts_registered") is _int8_ts_fn
    assert as_transform_mod("int4") is W4_FORMATS["int4"]
    with pytest.raises(KeyError, match="unknown W4 format"):
        as_transform_mod("no_such_format")


class _ScaledProbeFormat(DecodeFormat):
    """Two instances differ only in ``scale``, which make_consts would bake
    into the kernel. Never traced: the test below reads digests only."""

    name = "scaled_probe"

    def __init__(self, scale):
        self.scale = scale
        super().__init__()

    def make_consts(self):
        return self.scale

    def decode_k16(self, xw, sfw, b, consts):
        return xw[b], xw[b], xw[b], xw[b]


def test_format_digest_covers_the_instance():
    """A format's identity covers the INSTANCE the kernel is traced from, not
    only its class-level name and decode source: two configurations of one
    format class are two kernels, and two packed fns over one PackedInput
    are two kernels although they share FnFormat's decode method."""
    half, double = _ScaledProbeFormat(0.5), _ScaledProbeFormat(2.0)
    assert half.semantic_digest != double.semantic_digest
    assert half == _ScaledProbeFormat(0.5)
    assert W4_FORMATS["int4"].semantic_digest != W4_FORMATS["int4_g32"].semantic_digest

    @a_transform(packed=_int8_ts)
    def _other_fn(xw, sfw, b, consts):
        return xw[b], xw[b], xw[b], xw[b]

    assert _other_fn.name == _int8_ts_fn.name
    assert _other_fn.semantic_digest != _int8_ts_fn.semantic_digest


def test_w4_epi_mod_composition():
    """@gemm_epilogue fns compose with layout-owning transforms
    (mod(act, blob, transform_a=...)): everything is caller-oriented — out is
    (m, n_full); a per-out-channel vector infers as the kernel colvec, a
    per-token vector as the kernel rowvec (the swap_ab pin/inference flip)."""
    from quack.epilogue.frontend import gemm_epilogue

    @gemm_epilogue()
    def _bias_tscale(acc, bias, tscale):
        return {"D": (acc + bias) * tscale}

    torch.manual_seed(21)
    m, n, k = 64, 1024, 2048
    fmt = W4_FORMATS["int4"]
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, sf_blob = fmt.prepare(q, sf)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    bias = torch.randn(1, n, device="cuda", dtype=torch.float32)
    tscale = torch.randn(1, m, device="cuda", dtype=torch.float32)
    res = _bias_tscale(
        act, blob, transform_a="int4", transform_sf=sf_blob, bias=bias, tscale=tscale
    )
    out = res["D"]
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    ref = (act.float() @ fmt.dequant_reference(q, sf).t() + bias) * tscale.t()
    atol = ref.abs().max().item() * 2**-7 + 1e-5
    torch.testing.assert_close(out.float(), ref, atol=atol, rtol=1e-2)
    # warm replay rebinds the packed blob and strip to the cached plan
    out2 = _bias_tscale(
        act, blob, transform_a="int4", transform_sf=sf_blob, bias=bias, tscale=tscale
    )["D"]
    assert torch.equal(out2, out)


def test_w4_epi_mod_torch_compile():
    """Layout-owning transforms under torch.compile through the single
    quack::gemm_epi op: the format crosses by digest (the format itself —
    a bare string name has none and is rejected), the SF strip rides the op
    input list, and D's N comes from the blob rows (n_override) on the fake
    side. Compiled == eager bitwise."""
    import pytest

    from quack.epilogue.frontend import gemm_epilogue

    @gemm_epilogue()
    def _bias_w4c(acc, bias):
        return {"D": acc + bias}

    torch.manual_seed(23)
    m, n, k = 64, 1024, 2048
    fmt = W4_FORMATS["int4"]
    w = torch.randn(n, k, device="cuda", dtype=torch.float32)
    q, sf = fmt.quantize_reference(w)
    blob, sf_blob = fmt.prepare(q, sf)
    act = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    bias = torch.randn(1, n, device="cuda", dtype=torch.float32)
    handle = W4_FORMATS["int4"]

    def f(act, blob, sf_blob, bias):
        return _bias_w4c(act, blob, transform_a=handle, transform_sf=sf_blob, bias=bias)["D"]

    eager = f(act, blob, sf_blob, bias)
    cf = torch.compile(f, fullgraph=True, dynamic=False)
    comp = cf(act, blob, sf_blob, bias)
    assert torch.equal(comp, eager), "w4 transform under compile != eager"
    act2 = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    assert torch.equal(cf(act2, blob, sf_blob, bias), f(act2, blob, sf_blob, bias))

    def f_str(act, blob, sf_blob, bias):
        return _bias_w4c(act, blob, transform_a="int4", transform_sf=sf_blob, bias=bias)["D"]

    # Bare format name resolves to the module-level DecodeFormat mod before compile_call.
    comp_str = torch.compile(f_str, fullgraph=True, dynamic=False)(act, blob, sf_blob, bias)
    assert torch.equal(comp_str, eager), "w4 bare string format under compile != eager"

    def f_bad_str(act, blob, sf_blob, bias):
        return _bias_w4c(act, blob, transform_a="no_such_fmt", transform_sf=sf_blob, bias=bias)["D"]

    with pytest.raises(Exception, match="unknown W4 format"):
        torch.compile(f_bad_str, fullgraph=True, dynamic=False)(act, blob, sf_blob, bias)
