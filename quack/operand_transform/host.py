# Copyright (c) 2026, Tri Dao.
"""Host-side plumbing that makes A-operand transforms first-class in the
generic GEMM host layer (:mod:`quack.gemm_runtime.host`), mirroring what EpiOps'
host hooks do for epilogues:

* :func:`as_transform_mod` — normalize any handle to a TransformModBase
  mod (a :class:`~quack.gemm_runtime.identity.GemmMod`, like an EpiMod).
* the W4 blob/strip geometry — ONE implementation (over meta tensors)
  serves both the runtime torch views and the trace-time fake tensors, so
  the compiled layout and the launched layout cannot drift.

A transform handle is anything ``transform_a=`` accepts: a transform mod (a
DecodeFormat, an ``@a_transform`` mod, ``dropout_a(p)``) or the registry name
of a format. Value transforms have no host geometry — they only contribute
the ctor factory and their semantic digest to the compile key.
"""

import functools
from typing import NamedTuple, Optional

from torch import Tensor

import cutlass.cute as cute

from quack.operand_transform.formats import DecodeFormat, decode_format
from quack.operand_transform.kinds import ARG_KINDS
from quack.operand_transform.mod import w4_padded_n
from quack.operand_transform.transform import TransformAOperand

__all__ = [
    "PackedWeight",
    "TransformedOperand",
    "as_transform_mod",
    "pick_w4_cfg",
    "pick_w4a8_cfg",
    "transform_a_fake_operand",
    "transform_a_operand",
    "w4_fake_operands",
    "w4_operand_views",
    "w4_padded_n",
]


def as_transform_mod(handle):
    """Normalize a ``transform_a=`` handle to its mod: a W4 registry name is
    looked up, a mod is returned as it is."""
    if isinstance(handle, str):
        return decode_format(handle)
    if not hasattr(handle, "semantic_digest"):
        raise TypeError(f"not a transform handle: {handle!r}")
    return handle


class PackedWeight(NamedTuple):
    """Self-contained W4/W8 packed weight container for operand ``B`` in
    :class:`~quack.epilogue.EpiMod` and :mod:`quack.gemm_w4`."""

    blob: Tensor
    sf: Optional[Tensor] = None
    format: object = "qtip2s"  # DecodeFormat or W4_FORMATS registry name
    n_out: Optional[int] = None

    @property
    def mod(self):
        return as_transform_mod(self.format)

    @property
    def padded_n(self):
        return w4_padded_n(self.blob)

    @property
    def logical_n(self):
        n = self.padded_n
        if self.n_out is None:
            return n
        if not 0 <= self.n_out <= n:
            raise ValueError(f"PackedWeight n_out={self.n_out} must be in [0, {n}]")
        return self.n_out

    @property
    def k(self):
        return self.blob.shape[1] * self.mod.tile_k

    @classmethod
    def from_quantized(cls, q: Tensor, sf=None, format="qtip2s", n_out: Optional[int] = None):
        fmt = decode_format(format)
        resolved_n = fmt.logical_n(q) if n_out is None else int(n_out)
        blob, sf_blob = fmt.prepare(q, sf)
        weight = cls(blob, sf_blob, fmt, resolved_n)
        if weight.logical_n == 0:
            raise ValueError("PackedWeight.from_quantized requires positive n_out")
        return weight


class TransformedOperand:
    """Self-contained A-operand container pairing a dense ``(M, K)`` activation
    tensor with its value transform mod and optional runtime operand tensors."""

    __slots__ = ("data", "mod", "operands")

    def __init__(self, data: Tensor, mod, **operands):
        self.data = data
        self.mod = as_transform_mod(mod)
        self.operands = operands


# ---- measured W4 config rules (consumed by the mods' default_config and ----
# ---- quack.gemm_w4's explicit-tile surface) --------------------------------


def _pick_tile_n(m_act: int, tile_n_min: int = 16) -> int:
    for cand in (16, 32, 64, 128):
        if cand >= tile_n_min and m_act <= cand:
            return cand
    return 192


@functools.lru_cache
def _sms_or_default(device_index: int = 0, default: int = 170) -> int:
    """SM count of ``device_index``, or ``default`` when no device can answer.

    Resolved lazily and only on the SM120 prefill path: the callers that reach
    this rule also run GPU-blind — the CPU-only cross-compile workflow
    (``QUACK_ARCH`` + ``CUDA_VISIBLE_DEVICES=""``) and trace-time meta/fake
    tensors have no device, and querying eagerly raises
    ``CUDA_ERROR_NOT_INITIALIZED`` there. Same fallback convention as
    :func:`quack.gemm_heuristic._device_physics` (try, then a per-arch
    constant); 170 is the SM120 part this rule was measured on. A wrong guess
    only selects a different tile — never a wrong result — and a CPU-only
    precompile that guesses wrong just misses the ``.o`` cache and recompiles
    in-process. (The async-compile pool workers never get here: they compile
    from a pickled key whose config the parent already resolved.)"""
    try:
        from quack.cute_dsl_utils import get_device_multiprocessor_count

        return get_device_multiprocessor_count(device_index)
    except Exception:
        return default


def _wave_eff(ctas: int, sms: int) -> float:
    """Fraction of the machine busy averaged over the launch: a grid of 192
    CTAs on 170 SMs runs 1.13 waves, so the tail wave leaves 87% of the part
    idle and the launch costs two full waves."""
    return ctas / (-(-ctas // sms) * sms)


# Serial split-k costs an f32 partials round-trip per extra split, amortized
# over the k-tiles each split keeps -- measured as ~sk^2/k_tiles (8B gate,
# k_tiles=64: sk=2 costs 5%, sk=4 costs 20%; 8B down, k_tiles=224: sk=4 costs
# ~6%, which is why long-K shapes tolerate split-k that short-K ones don't).
_PREFILL_SK_PENALTY = 0.6
# Scores within this band are a tie; break toward fewer splits, then the wider
# tile (wave efficiency saturates past ~10 waves, and there the H100 wide-tile
# invariant takes over: 70B gate m=2048 (128,256,1) 8254us > (128,64,1) 8424).
_PREFILL_TIE = 0.02


def _pick_prefill_cfg(m_act: int, n128: int, k_tiles: int, sms: int, tile_n_min: int) -> tuple:
    """SM120 prefill (m > 256): maximize busy-machine fraction.

    RTX 5090-measured (int4, all 8 Llama-8B/70B layer shapes x m in
    {512, 1024, 2048}, AI/prefill_surface.log): the old fixed (128, 256, 1)
    ignored grid coverage and starved the 170-SM part whenever
    ``n_full/128 * ceil(m/256)`` landed near or below one wave -- 8B down
    m=512 is 64 CTAs, 2.12x off the best config. Score each candidate by
    wave efficiency x tile-fill efficiency, discounted by the split-k
    finalize penalty; this lands within 0.6% of the measured best on
    average (worst 2.8%) across those 24 cells."""
    cands = []
    for tn in (256, 192, 128, 64):
        if tn < tile_n_min:
            continue
        mt = -(-m_act // tn)
        for sk in (1, 2, 4):
            if sk > 1 and k_tiles // sk < 8:
                continue  # too few k-tiles left per split to amortize the finalize
            score = (
                _wave_eff(n128 * mt * sk, sms)
                * (m_act / (mt * tn))  # rows computed vs rows wanted
                / (1.0 + _PREFILL_SK_PENALTY * sk * sk / k_tiles)
            )
            cands.append((score, sk, tn))
    top = max(c[0] for c in cands)
    ties = [c for c in cands if c[0] >= top * (1.0 - _PREFILL_TIE)]
    _, sk, tn = min(ties, key=lambda c: (c[1], -c[2]))
    return 128, tn, sk


def pick_w4_cfg(
    m_act: int,
    n_full: int,
    k_tiles: int,
    tile_n_min: int = 16,
    sm120: bool = False,
    sms: Optional[int] = None,
    device=None,
) -> tuple:
    """(tile_m, tile_n, split_k). Measured invariant (H100, int4/qtip, incl.
    the machete faceoff): every winning config puts the grid at ~112-128 CTAs
    with the LARGEST tile that gets there — tile_m=128 beats 64 by 10-25% at
    equal CTA counts (2x TMA boxes, half the per-k-tile pipeline overhead per
    byte), tile_n is the largest with under half a tile of padding on m, and
    serial split-k makes up remaining grid coverage when each split keeps
    >= ~24 k-tiles (and tile_n <= 128: the f32 finalize round-trip scales
    with tile area). Prefill (m > 256): (128, 256, 1) on H100,
    coverage-scored on SM120 (see :func:`_pick_prefill_cfg`). ``tile_n_min``:
    the arch's tile_N floor. ``sm120``: RTX 5090-measured rules (see below).
    ``sms`` / ``device``: SM count for the SM120 prefill score — pass ``sms``
    to pin it, else it is resolved lazily from ``device`` (see
    :func:`_sms_or_default`) only when that branch is taken, so GPU-blind
    callers never trigger a driver query."""
    if n_full % 128 != 0:
        tn = _pick_tile_n(m_act, tile_n_min) if m_act <= 128 else 192
        mt = -(-m_act // tn)
        sk = 2 if (m_act <= 32 and (n_full // 64) * mt < 128 and k_tiles >= 32) else 1
        return 64, tn, sk
    if m_act > 256:
        # SM120: coverage-scored (the fixed tiles below starve the 170-SM
        # part on narrow-N / long-K shapes). H100 keeps the measured constant
        # — its prefill rule was tuned against the machete faceoff and there
        # is no Hopper part here to re-measure a replacement on.
        if sm120:
            if sms is None:
                sms = _sms_or_default(getattr(device, "index", None) or 0)
            return _pick_prefill_cfg(m_act, n_full // 128, k_tiles, sms, tile_n_min)
        return 128, 256, 1
    n128 = n_full // 128
    if sm120 and m_act <= 64:
        # RTX 5090 measured (qtip2s/int4, all four Llama-8B layers,
        # 2026-07-29): m <= 64 wants 128-row tiles unconditionally — (128,
        # tn, sk) beats every 64-row config (qkv m=1: 12.3us vs 17.3; down:
        # 20.9 vs 25.7 — 1.0-1.4 TB/s of weight BW vs the 64-row ~0.7-1.1;
        # gateup m=64: (128,64,2) 84.5us vs the H100 rule's 114) — with the
        # LARGEST serial split-k keeping >= 32 k-tiles per split, relaxed to
        # >= 16 only when the grid would stay under ~96 CTAs (o-proj: 128
        # CTAs at 16 k-tiles beats 64 CTAs at 32). The 170-SM part rewards
        # more CTAs well past the H100 112 target (gateup m=1: 448 > 224).
        tn = _pick_tile_n(m_act, tile_n_min)
        sk = 1
        for cand in (2, 4, 8):
            if k_tiles // cand >= 32 and n128 * cand <= 512:
                sk = cand
        if n128 * sk < 96:
            for cand in (2, 4, 8):
                if cand > sk and k_tiles // cand >= 16 and n128 * cand >= 96:
                    sk = cand
                    break
        return 128, tn, sk
    for tn in (256, 128, 64, 32, 16):
        if tn < tile_n_min:
            break
        if tn >= 2 * m_act and tn > 16:
            continue  # half the tile or more would be padding
        mt = -(-m_act // tn)
        for sk in (1, 2, 4):
            if sk > 1 and (tn > 128 or k_tiles // sk < 24):
                break
            if n128 * mt * sk >= 112:
                return 128, tn, sk
    # coverage unreachable under the tile_m=128 constraints (small N, short K):
    # fall back to 64-row tiles with the plain starvation rule
    tn = _pick_tile_n(m_act, tile_n_min)
    mt = -(-m_act // tn)
    sk = 2 if ((n_full // 64) * mt < 128 and k_tiles >= 32) else 1
    return 64, tn, sk


def pick_w4a8_cfg(m_act: int, n_full: int) -> tuple:
    """(tile_m, tile_n, split_k). Measured (H100, N=K=8192, AI/bench_w4a8.py):
    slow accum flips the W4A16 preferences. 64-row tiles win every decode
    shape through m=128 (the doubled accumulator makes 128-row consumers
    register-heavy; occupancy-2 64-row tiles hide the decode+promote latency
    better: m=1 21.0 vs 23.6us, m=64 22.1 vs 29.3), with tile_n covering m in
    one tile column. 128-row wins from m=256 (128x128 37.8 vs 64x128 44.5);
    prefill caps tile_n at 192 (2*96+16 regs — 256-wide tiles spill).
    split-k always loses here (the fp32 finalize round-trip stacks on the
    promote: m=1 sk2 24.9 vs sk1 21.0)."""
    if m_act <= 128:
        tm, tn = 64, _pick_tile_n(m_act)
    elif m_act <= 256:
        tm, tn = 128, 128
    else:
        tm, tn = 128, 192
    if n_full % tm != 0:
        tm = 64
    return tm, tn, 1


def transform_a_operand(mod, A, values: dict, tile_m: int, tile_k: int = 64) -> TransformAOperand:
    """The kernel's A operand for a value transform with runtime operands: a
    TransformAOperand bundle of the plain (M, K) A and the operand views the
    mod's ``args`` declare (kind-dispatched; one aux-delivered operand for
    now). ``values`` maps fn param name -> tensor; ``tile_m``/``tile_k`` must
    match the launched config."""
    args = getattr(mod, "args", ())
    assert args, f"{getattr(mod, 'name', mod)!r} declares no runtime operands (args=)"
    assert set(values) == {name for name, _ in args}, (
        f"operand values {set(values)} must match the declared args {[n for n, _ in args]}"
    )
    assert A.ndim == 2, "runtime operands support the plain dense path"
    views = [ARG_KINDS[kind].host_view(A, values[name], tile_m, tile_k) for name, kind in args]
    assert len(views) == 1, "one aux-delivered operand per transform (single aux slot)"
    return TransformAOperand(A, views[0])


def transform_a_fake_operand(mod, mA_fake, a_dtype, tile_m: int, tile_k: int) -> TransformAOperand:
    """Trace-time counterpart of :func:`transform_a_operand`."""
    args = getattr(mod, "args", ())
    fakes = [ARG_KINDS[kind].host_fake(a_dtype, tile_m, tile_k) for _name, kind in args]
    assert len(fakes) == 1, "one aux-delivered operand per transform (single aux slot)"
    return TransformAOperand(mA_fake, fakes[0])


# ---- W4 blob / strip geometry ----------------------------------------------


def check_w4_alignment(name, t):
    """Base alignment is a property of the live pointers, not the cached strides."""
    if t is not None and t.data_ptr() % 16:
        raise ValueError(f"PackedWeight: {name} data_ptr must be 16-byte aligned for TMA")


def check_w4_matrix(name, t, *, allow_col_major=False):
    """The dense sides of packed GEMM use 16-byte TMA lines. Only C can be transposed."""
    if t is None:
        return
    check_w4_alignment(name, t)
    outer = 1 if allow_col_major and t.ndim == 2 and t.stride(1) != 1 else 0
    if t.ndim != 2 or t.stride(1 - outer) != 1:
        layout = "row- or column-major" if allow_col_major else "row-major"
        raise ValueError(f"PackedWeight: {name} must be a {layout} matrix")
    if t.shape[outer] > 1 and t.stride(outer) * t.element_size() % 16:
        raise ValueError(f"PackedWeight: {name} outer stride must be 16-byte aligned for TMA")


def _cell_contiguous_and_elems(t) -> tuple[bool, int]:
    """Check contiguity and count elements of ``t[0, 0]`` from shape/stride
    metadata alone (zero PyTorch slice/view dispatches on the warm path)."""
    sh, st = t.shape, t.stride()
    elems = 1
    expected = 1
    for d in range(len(sh) - 1, 1, -1):
        s = sh[d]
        if s > 1 and st[d] != expected:
            return False, 0
        expected *= s
        elems *= s
    return True, elems


def w4_operand_views(fmt: DecodeFormat, blob, sf) -> TransformAOperand:
    """The kernel's A operand: a TransformAOperand bundle of validated raw
    ``blob`` + optional ``sf`` strip (0 host views; reshaped to 6D/5D TMA boxes
    at ``@cute.jit`` trace time inside ``TransformAW4`` / ``AuxKTileStrip``)."""
    assert (sf is not None) == (fmt.sf_words > 0), (
        f"format {fmt.name!r} takes {'a repacked SF blob' if fmt.sf_words else 'sf=None'}"
    )
    wpt = (16 if fmt.w8 else 8) * (fmt.tile_k // 64)  # 256 B runs per (m64, k-tile)
    cell_bytes = wpt * 256
    if blob.ndim < 3:
        raise ValueError(f"repacked blob must have >=3 dims: {blob.shape}")
    blob_contig, blob_elems = _cell_contiguous_and_elems(blob)
    if not blob_contig:
        raise ValueError(f"repacked blob must have contiguous (g, kt) cells: {blob.shape}")
    if blob_elems * blob.element_size() != cell_bytes:
        raise ValueError(
            f"format {fmt.name!r} expects {cell_bytes} B per (m64, k-tile) cell, "
            f"got {blob_elems * blob.element_size()} B"
        )
    if sf is not None:
        if sf.ndim < 3 or sf.shape[:2] != blob.shape[:2]:
            raise ValueError(
                f"repacked SF strip must match blob[:2]={blob.shape[:2]} with >=3 dims, "
                f"got {sf.shape}"
            )
        sf_contig, sf_elems = _cell_contiguous_and_elems(sf)
        if not sf_contig:
            raise ValueError(f"repacked SF strip must have contiguous cells: {sf.shape}")
        if sf_elems * sf.element_size() != fmt.sf_bytes:
            raise ValueError(
                f"format {fmt.name!r} expects {fmt.sf_bytes} SF bytes per cell, "
                f"got {sf_elems * sf.element_size()} B"
            )
    check_w4_alignment("blob", blob)
    check_w4_alignment("sf", sf)
    return TransformAOperand(blob, sf)


def w4_fake_operands(
    fmt: DecodeFormat,
    n_full: int,
    k: int,
    blob_spec,
    sf_spec,
) -> TransformAOperand:
    """Trace-time fake bundle matching the raw shapes/strides passed by
    :func:`w4_operand_views`."""
    tk = fmt.tile_k
    assert n_full % 64 == 0 and k % tk == 0
    b_dt, b_shape, b_stride = blob_spec
    mA_fake = cute.runtime.make_fake_tensor(b_dt, b_shape, stride=b_stride, assumed_align=16)
    mSF_fake = None
    if sf_spec is not None:
        s_dt, s_shape, s_stride = sf_spec
        mSF_fake = cute.runtime.make_fake_tensor(s_dt, s_shape, stride=s_stride, assumed_align=16)
    return TransformAOperand(mA_fake, mSF_fake)
