# Copyright (c) 2026, Tri Dao.
"""Generic autotuning for @gemm_epilogue mods.

``tuned_mod_gemm(mod, A, B, D, C, epi_args=...)`` sweeps the arch's GemmConfig
space directly through ``mod.gemm()`` with the existing Autotuner machinery
(CUDA-graph L2-cold bench, async-compile pool overlap, disk cache under
``$QUACK_AUTOTUNE_CACHE_DIR``, default ``$QUACK_CACHE_DIR``) — no per-variant
torch interface layer involved. Any mod
gets tuning for free; ``mod.gemm_tuned(...)`` is the method form.

Mechanics that make the generic path work with the Autotuner:

* One ``Autotuner`` per (mod semantic digest, epi-arg name set, has-C): the
  Autotuner derives its cache key and its L2-rotate clone sets from TOP-LEVEL
  named tensor kwargs, so ``epi_args`` is flattened into explicit kwargs and
  the wrapper carries a synthetic ``__signature__`` naming them (a dict value
  would neither key nor clone — every bench replay would share one buffer).
* ``mod_digest`` rides ``key=`` so editing the epilogue fn body invalidates
  in-memory AND disk tuning caches; the wrapper ``__name__`` embeds it so the
  ``<fn>.autotune.json`` files stay human-attributable.
* Reduce-sink buffers are tile-shaped ((l, m, n_tiles) / (l, m_tiles, n)):
  callers allocate them at the sweep's worst case (``sink_arg_shapes``) and
  the wrapper slices per config, so one buffer serves every tile size. The
  winning slice is returned in ``TunedModGemm.sinks``.
* mod.gemm validation errors (ValueError/TypeError) are rewrapped into
  RuntimeError: the bench loop only converts RuntimeError/MemoryError into an
  inf timing, and a config a prune rule missed must not abort the sweep.
* Scalar epi args do not enter the tuning key (only tensor metadata does):
  tile choice is insensitive to scalar VALUES, and mod.gemm re-plans per
  metadata on the real call anyway.

varlen_m/gather_A tune through this path (cu_seqlens_m/A_idx are top-level
tensor kwargs, so they key and clone like any operand); swap_ab rides
swap-at-trace for element-mode sink-less mods; ``dynamic_scheduler=True``
forces dynamic-persistent scheduling on every candidate (matching the old
per-variant tuned wrappers); blockscaled SFA/SFB sweeps the
_blockscaled_ok-pruned space; ``concat_layout`` enters the tuner key (the
old per-variant tuners aliased concat/non-concat winners); A-operand
transforms tune through it too (the handle's semantic digest keys the tuner,
``transform_a.config_ok`` + geometry validation prune the space, and
runtime-operand bundles are rebuilt per config so their strip views bake the
candidate tiles). Not supported (yet): split_k.
"""

from __future__ import annotations

from dataclasses import replace
import inspect
from functools import partial
from typing import NamedTuple, Optional

import torch

from quack.autotuner import AutotuneConfig, Autotuner
from quack.cute_dsl_utils import autotune_arch_key, get_device_capacity
from quack.gemm_config import (
    GemmConfig,
    blockscaled_config_ok,
    blockscaled_default_config,
    bucket_dim,
    config_capacity,
    config_supports,
    cta_tile_shape_m,
    default_config,
    get_all_configs,
)

__all__ = [
    "TunedModGemm",
    "config_valid",
    "expand_split_k_configs",
    "select_valid_config",
    "sfd_config_valid",
    "sink_arg_shapes",
    "symmetric_config_valid",
    "tuned_mod_gemm",
]

_default_config_const = torch._dynamo.assume_constant_result(default_config)
_bs_default_config_const = torch._dynamo.assume_constant_result(blockscaled_default_config)
_get_device_capacity_const = torch._dynamo.assume_constant_result(get_device_capacity)
_NK_BINS = (128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


class TunedModGemm(NamedTuple):
    plan: object  # GemmEpiPlan of the winning call (already executed)
    config: object  # winning GemmConfig
    sinks: dict  # name -> the winning config's slice of the caller's buffer


def _cdiv(a, b):
    return (a + b - 1) // b


def active_sfd_flags(mod, operands=None, mut_op_names=None) -> tuple[bool, bool, int]:
    """Return ``(sfd_row, sfd_col, min_tile_n)`` for active quantized-output SF ops.

    Shared by ``_prune_for_mod``, ``EpiMod`` explicit-config / fallback paths, and
    ``torch_op.resolve_bucketed_config`` so every site enforces the same tile_n
    alignment (e.g. ``vec_acc = vec * acc_mult = 64`` for gated MX aux SF stores
    on SM120, where ``tile_n=160`` fails the kernel's ``tile_n % vec_acc == 0`` check).
    """
    sfd = False
    sfd_col = False
    min_tile_n = 32
    ops = operands or {}
    mut_set = set(mut_op_names) if mut_op_names else None
    extra_ops = getattr(mod, "extra_ops", ()) if mod is not None else ()
    for op in extra_ops:
        if not getattr(op, "is_mutated", False):
            continue
        direction = getattr(op, "direction", None)
        if direction not in ("row", "col"):
            continue
        val = ops.get(op.name)
        active = (val is not None) or (mut_set is not None and op.name in mut_set)
        if not active:
            continue
        if direction == "col":
            sfd_col = True
        else:
            sfd = True
            vec = (
                16
                if (val is not None and getattr(val, "dtype", None) == torch.float8_e4m3fn)
                else 32
            )
            acc_mult = (
                2
                if getattr(mod, "mode", None) == "acc_pair"
                and getattr(op, "quant_output", "D") != "D"
                else 1
            )
            min_tile_n = max(min_tile_n, vec * acc_mult)
    if mut_set and not extra_ops:
        sfd = sfd or ("mSFD" in mut_set)
        sfd_col = sfd_col or ("mSFDCol" in mut_set)
    return sfd, sfd_col, min_tile_n


def effective_split_k(
    requested: Optional[int],
    config: GemmConfig,
    *,
    has_d: bool = True,
    varlen_m: bool = False,
    varlen_k: bool = False,
    gather_A: bool = False,
    rounding_mode: int = 0,
) -> int:
    """Resolve effective ``split_k`` when the caller leaves ``split_k=None``.

    Explicit integer requests pass through unchanged so invalid combinations
    fail loudly at kernel validation; automatic ``None`` inherits ``config.split_k``
    only when the call supports in-kernel split-K.
    """
    if requested is not None:
        return requested
    if (
        has_d
        and not varlen_m
        and not varlen_k
        and not gather_A
        and int(rounding_mode) == 0
        and not config.swap_ab
    ):
        return config.split_k
    return 1


def sfd_config_valid(
    c: GemmConfig,
    *,
    device_capacity: Optional[int] = None,
    col_only: bool = False,
    blockscaled: bool = False,
    min_tile_n: int = 32,
) -> bool:
    """Can ``c`` run the quantized-output (SFD / SFDCol) epilogue?"""
    if c.swap_ab or c.breuse:
        return False
    cap = c.device_capacity if device_capacity is None else device_capacity
    if cap in (10, 11):
        # tile_n % 64 keeps epi tile N at 32/64, covering whole SF vectors for
        # both vec sizes (32 for mx, 16 for nvfp4). Per-CTA tile M must be 128
        # (the (4,1) epilogue warp shape, one full epi row per thread): dense
        # (128, *, 2, *) selects 2-CTA MMA whose 64-row CTA tile uses the (2,2)
        # warp shape, splitting SF vectors across threads and producing a strided
        # (n/2, 2) epi N tile the SF atom layout cannot divide; blockscaled
        # (128, *, 2, *) stays 1-CTA MMA (CTA M = 128).
        return (
            c.tile_n % max(64, min_tile_n) == 0
            and cta_tile_shape_m(c.tile_m, c.cluster_m, cap, blockscaled, c.breuse) == 128
        )
    if cap == 12:
        if col_only:
            # Col vectors run along M: the 64-row epi tile covers whole 32-row
            # vectors and divides cleanly into epi subtiles for per-subtile flush.
            return c.tile_m % 64 == 0
        # SM90-style register epilogue: epi tile N must cover whole SF vectors
        # in accumulator columns (32 for dense D, 64 for gated MX aux outputs),
        # and epi tile M must divide the 128-row SF pad (excludes 192-multiple tile_m).
        return c.tile_n % max(32, min_tile_n) == 0 and c.tile_m % 64 == 0 and c.tile_m % 192 != 0
    return False


def symmetric_config_valid(
    c: GemmConfig,
    *,
    device_capacity: Optional[int] = None,
    device_minor: int = 0,
    blockscaled: bool = False,
) -> bool:
    """Can ``c`` run ``GemmSymmetricMixin`` (square cluster footprint, no swap/split-K)?"""
    if c.swap_ab or c.split_k not in (None, 1) or c.cluster_k != 1 or c.breuse:
        return False
    cap = c.device_capacity if device_capacity is None else device_capacity
    if not config_supports(c, device_capacity=cap, device_minor=device_minor):
        return False
    if blockscaled and not blockscaled_config_ok(c, device_capacity=cap, device_minor=device_minor):
        return False
    cta_tm = cta_tile_shape_m(c.tile_m, c.cluster_m, cap, blockscaled, c.breuse)
    return cta_tm * c.cluster_m == c.tile_n * c.cluster_n


def config_valid(
    c: GemmConfig,
    *,
    device_capacity: int,
    device_minor: int = 0,
    match_device_capacity: bool = False,
    mod=None,
    transform_a=None,
    n_full=None,
    m=None,
    n=None,
    k=None,
    lead=None,
    num_seqs: Optional[int] = None,
    gather_A: bool = False,
    varlen_m: bool = False,
    varlen_k: bool = False,
    blockscaled: bool = False,
    a_dtype=None,
    b_dtype=None,
    concat_layout: bool = False,
    b_kn: bool = True,
    sfd: bool = False,
    sfd_col: bool = False,
    sfd_min_tile_n: int = 32,
    symmetric: bool = False,
    allow_tma_gather: bool = False,
    active_sinks: tuple[str, ...] = (),
    caller_sinks: Optional[dict] = None,
    operands: Optional[dict] = None,
    exact_caller_sinks: bool = False,
) -> bool:
    """Single source of truth for ``GemmConfig`` validity across autotune
    pruning, ``EpiMod`` fallback selection, ``torch.compile`` fallback selection,
    and explicit ``config=`` validation. ``device_capacity`` is the major arch;
    callers that know the device also pass ``device_minor`` (7 = Rubin), or
    minor-only configs validate as the major's minor 0 and are rejected."""
    if match_device_capacity and config_capacity(c.device_capacity) != config_capacity(
        device_capacity
    ):
        return False
    if not config_supports(
        c,
        gather_A=gather_A,
        varlen_m=varlen_m,
        device_capacity=device_capacity,
        device_minor=device_minor,
    ):
        return False
    if c.use_tma_gather and not (allow_tma_gather and gather_A and device_capacity in (10, 11)):
        return False
    if c.breuse and (varlen_k or concat_layout):
        return False
    if c.breuse and a_dtype is not None and b_dtype is not None:
        both_fp8 = a_dtype in _FP8_DTYPES and b_dtype in _FP8_DTYPES
        both_fp4 = a_dtype == torch.float4_e2m1fn_x2 and b_dtype == torch.float4_e2m1fn_x2
        if blockscaled:
            if not (both_fp8 or both_fp4):
                return False
            wide_inst_k = 128 if both_fp4 else 64
            if c.tile_k is not None and c.tile_k % wide_inst_k != 0:
                return False
            if isinstance(k, torch.SymInt):
                return False
            if k is not None and k % wide_inst_k != 0:
                return False
        elif not both_fp8:
            return False
    if blockscaled:
        if gather_A or not blockscaled_config_ok(
            c, device_capacity=device_capacity, device_minor=device_minor
        ):
            return False
    if (sfd or sfd_col) and not sfd_config_valid(
        c,
        device_capacity=device_capacity,
        col_only=sfd_col and not sfd,
        blockscaled=blockscaled,
        min_tile_n=sfd_min_tile_n,
    ):
        return False
    if symmetric and not symmetric_config_valid(
        c, device_capacity=device_capacity, device_minor=device_minor, blockscaled=blockscaled
    ):
        return False
    if transform_a is not None:
        if device_capacity not in (9, 12):
            return False
        if not transform_a.config_ok(c, device_capacity=device_capacity):
            return False
        if n_full is not None and not isinstance(n_full, torch.SymInt) and n_full % c.tile_m != 0:
            return False  # blob tiles kernel-M in whole CTA tiles
    if mod is not None:
        if getattr(mod, "swap_at_trace", True) and c.swap_ab:
            if not b_kn or varlen_m or gather_A or mod.mode != "element" or bool(active_sinks):
                return False
        if mod.mode == "acc_pair":
            if c.tile_n % 2 != 0:
                return False
            if device_capacity == 9 and bool(mod.outputs) and c.tile_n % 32 != 0:
                return False
        if operands:
            all_ops = {**mod.ops, **{o.name: o for o in mod.extra_ops}}
            for name, op in all_ops.items():
                if name in operands and operands[name] is not None:
                    if not op.tile_n_valid(c.tile_n, operands[name]):
                        return False
        if active_sinks:
            cta_tile_m = cta_tile_shape_m(
                c.tile_m, c.cluster_m, device_capacity, blockscaled, c.breuse
            )
            for sname in active_sinks:
                op = mod.sinks[sname]
                if not getattr(op, "check_oob", True):
                    if getattr(op, "folds_n", False):
                        if n is not None and not isinstance(n, torch.SymInt) and n % c.tile_n != 0:
                            return False
                    if getattr(op, "folds_m", False):
                        if num_seqs is not None or (
                            m is not None
                            and not isinstance(m, torch.SymInt)
                            and m % cta_tile_m != 0
                        ):
                            return False
                if caller_sinks and sname in caller_sinks:
                    alloc = getattr(op, "sink_alloc_shape", None)
                    if alloc is not None and lead is not None and n is not None:
                        need = alloc(
                            lead,
                            n,
                            cta_tile_m,
                            c.tile_n,
                            num_seqs=num_seqs if getattr(op, "folds_m", False) else None,
                        )
                        buf = caller_sinks[sname]
                        if buf.ndim != len(need):
                            return False
                        for b_ext, req_ext in zip(buf.shape, need):
                            if isinstance(b_ext, torch.SymInt) or isinstance(req_ext, torch.SymInt):
                                continue
                            if exact_caller_sinks:
                                if b_ext != req_ext:
                                    return False
                            elif b_ext < req_ext:
                                return False  # caller's partial buffer too small for this tiling
    return True


def expand_split_k_configs(configs, A, B, device_capacity: int, blockscaled: bool = False):
    """Add ``split_k > 1`` variants of each surviving config for occupancy-starved shapes.

    Moved from ``gemm_interface.prune_invalid_gemm_configs`` so ``split_k=None``
    (autotuned split-K) expands candidates next to ``config_valid``. When total
    output tiles ``ntiles`` are fewer than ``sm_count``, emits ``split_k`` in
    ``(2, 4, 8, 16)`` up to ``4 * sm_count`` total CTAs while keeping at least
    two K-tiles per split (``2 * s <= k_tiles``).
    """
    if A.ndim == 3:
        L, M, K = A.shape
    else:
        (M, K), L = A.shape, 1
    N = B.shape[-1]
    sm_count = torch.cuda.get_device_properties(A.device).multi_processor_count
    expanded = list(configs)
    for conf in configs:
        c = conf.kwargs["config"]
        if c.breuse:
            continue
        cta_tile_m = cta_tile_shape_m(c.tile_m, c.cluster_m, device_capacity, blockscaled, c.breuse)
        tile_m, tile_n = (cta_tile_m, c.tile_n) if not c.swap_ab else (c.tile_n, cta_tile_m)
        ntiles = -(-M // tile_m) * -(-N // tile_n) * L
        k_tiles = -(-K // (c.tile_k or 64))
        for s in (2, 4, 8, 16):
            # Only split when output tiles underfill the GPU, cap oversubscription
            # at 4x SM count, and require >= 2 K-tiles per split so prologue/epilogue
            # overhead does not dominate.
            starved = ntiles < sm_count and ntiles * s <= 4 * sm_count
            if starved and 2 * s <= k_tiles:
                expanded.append(AutotuneConfig(config=replace(c, split_k=s)))
    return expanded


def _config_space_for(mod, device, transform_a=None):
    return (
        _config_space(mod, device)
        if transform_a is None
        else _config_space(mod, device, transform_a=transform_a)
    )


def _config_space(mod, device, transform_a=None):
    """Coarse per-arch config list for this mod (before per-call pruning)."""
    cap = _get_device_capacity_const(device)[0]
    cfg_cap = config_capacity(cap)
    hint = "gated" if mod is not None and mod.mode in ("acc_pair", "packed_cd_b16x2") else None
    swap_at_trace = getattr(mod, "swap_at_trace", True) if mod is not None else False
    cfgs = [
        c
        for c in get_all_configs(epilogue=hint)
        if config_capacity(c.device_capacity) == cfg_cap
        and not (
            swap_at_trace
            and c.swap_ab
            and (
                mod.mode != "element"
                or any(not getattr(op, "optional", False) for op in mod.sinks.values())
            )
        )
        and not c.use_tma_gather
        and (c.split_k is None or c.split_k == 1)
    ]
    if (
        cap == 9
        and mod is not None
        and any(
            not getattr(op, "check_oob", True) and getattr(op, "folds_n", False)
            for op in mod.sinks.values()
        )
    ):
        # SM90 dense sweeps start at tile_n=128; add tile_n=64 for N-fold no-OOB
        # sinks so N=64 works under both tuned=True and tuned=False.
        cfgs.append(
            GemmConfig(
                tile_m=128,
                tile_n=64,
                cluster_m=1,
                cluster_n=1,
                pingpong=True,
                is_dynamic_persistent=False,
                device_capacity=9,
            )
        )
    if (
        transform_a is not None
        and getattr(transform_a, "owned_fmt", None) is not None
        and cap in (9, 12)
    ):
        # W4 packed weights have 64-row mma blocks (n_full % 64 == 0) and require
        # pingpong=False; SM90 dense sweeps start at tile_m=128 and would prune empty at n_full=64.
        for tn in (64, 128, 192) if cap == 9 else (64, 128):
            c64 = GemmConfig(
                tile_m=64,
                tile_n=tn,
                tile_k=None,
                cluster_m=1,
                cluster_n=1,
                pingpong=False,
                is_dynamic_persistent=False,
                device_capacity=cfg_cap,
            )
            if transform_a.config_ok(c64) and c64 not in cfgs:
                cfgs.append(c64)
    if not cfgs:
        raise ValueError(f"no GemmConfigs for device capacity {cap}")
    return cfgs


def select_valid_config(
    mod,
    dev: torch.device,
    m_chk,
    n_chk,
    active_sinks: tuple[str, ...] = (),
    *,
    A=None,
    B=None,
    transform_a=None,
    m_bins=None,
    blockscaled: bool = False,
    gather_A: bool = False,
    varlen_m: bool = False,
    varlen_k: bool = False,
    sfd: bool = False,
    sfd_col: bool = False,
    sfd_min_tile_n: int = 32,
    lead=None,
    num_seqs: Optional[int] = None,
    caller_sinks: Optional[dict] = None,
    operands: Optional[dict] = None,
    allow_oversized_sinks: bool = False,
) -> GemmConfig:
    """Pick the default ``GemmConfig`` for ``(mod, dev, dims)``, falling back to
    the first candidate in ``_config_space`` that satisfies ``config_valid``."""
    cap, device_minor = _get_device_capacity_const(dev)
    if blockscaled:
        m_b = bucket_dim(m_chk, m_bins) if isinstance(m_chk, torch.SymInt) or m_bins else m_chk
        n_b = bucket_dim(n_chk, _NK_BINS) if isinstance(n_chk, torch.SymInt) or m_bins else n_chk
        cfg = _bs_default_config_const(m_b, n_b, device_capacity=cap)
    elif transform_a is not None and A is not None and B is not None:
        m_act = (
            bucket_dim(m_chk, m_bins)
            if (m_bins is not None or isinstance(m_chk, torch.SymInt))
            else m_chk
        )
        cfg = mod._default_config(A, B, transform_a, m_act=m_act)
    else:
        cfg = _default_config_const(dev)

    n_full = n_chk if (transform_a is not None and transform_a.owned_fmt is not None) else None

    def _ok(c: GemmConfig, exact_sinks: bool) -> bool:
        if c.swap_ab or c.breuse:
            return False
        return config_valid(
            c,
            device_capacity=cap,
            device_minor=device_minor,
            mod=mod,
            transform_a=transform_a,
            n_full=n_full,
            m=m_chk,
            n=n_chk,
            lead=lead,
            num_seqs=num_seqs,
            gather_A=gather_A,
            varlen_m=varlen_m,
            varlen_k=varlen_k,
            blockscaled=blockscaled,
            sfd=sfd,
            sfd_col=sfd_col,
            sfd_min_tile_n=sfd_min_tile_n,
            active_sinks=active_sinks,
            caller_sinks=caller_sinks,
            operands=operands,
            exact_caller_sinks=exact_sinks,
        )

    exact_modes = (
        (True, False) if (caller_sinks and allow_oversized_sinks) else (not allow_oversized_sinks,)
    )
    cands = None
    for exact_sinks in exact_modes:
        if _ok(cfg, exact_sinks):
            return cfg
        if cands is None:
            cands = list(_config_space_for(mod, dev, transform_a))
            if cap == 9:
                cands.append(
                    GemmConfig(
                        tile_m=128,
                        tile_n=64,
                        cluster_m=1,
                        cluster_n=1,
                        pingpong=True,
                        is_dynamic_persistent=False,
                        device_capacity=9,
                    )
                )
        for cand in cands:
            if _ok(cand, exact_sinks):
                return cand
    raise ValueError(f"No valid GemmConfig found for m={m_chk}, n={n_chk} on device capacity {cap}")


def _gemm_mn(A, B, b_kn):
    n = B.shape[-1] if b_kn else B.shape[-2]
    m = A.shape[-2] if A.ndim == 3 else A.shape[0]
    return m, n


def _lead(A, A_idx, m_gemm, cu_seqlens_k=None):
    """(batch?, m) lead shape matching EpiMod._lead_shape (m_gemm already
    accounts for gather)."""
    if cu_seqlens_k is not None:
        return (cu_seqlens_k.shape[0] - 1, m_gemm)
    return (A.shape[0], m_gemm) if A.ndim == 3 else (m_gemm,)


def _sink_slice(buf, shape):
    """The leading `shape` view of a worst-case sink buffer."""
    if tuple(buf.shape) == tuple(shape):
        return buf
    return buf[tuple(slice(0, s) for s in shape)]


def sink_arg_shapes(mod, m, n_gemm, l=None, device="cuda", num_seqs=None, transform_a=None):
    """Worst-case (over the tuning sweep) buffer shapes for the mod's reduce
    sinks, keyed by sink name. Allocate these f32 and pass them in epi_args;
    the tuner slices per config and TunedModGemm.sinks returns the live view.
    ``num_seqs`` (varlen_m): dim==1 sinks size per-sequence tile-prefix rows."""
    cfgs = _config_space_for(mod, torch.device(device), transform_a)
    min_tile_n = min(c.tile_n for c in cfgs)
    # blockscaled=False halves whenever the config could run 2-CTA — the
    # smallest possible per-CTA tile, so the buffer upper-bounds both modes.
    min_tile_m = min(
        cta_tile_shape_m(c.tile_m, c.cluster_m, c.device_capacity, breuse=c.breuse) for c in cfgs
    )
    lead = (m,) if l is None else (l, m)
    shapes = {}
    for name, op in mod.sinks.items():
        alloc = getattr(op, "sink_alloc_shape", None)
        if alloc is None:
            continue
        # cdiv is monotone in the tile size, so the min tiles give the sweep's
        # worst case (config-independent sinks ignore the tiles).
        shapes[name] = alloc(
            lead,
            n_gemm,
            min_tile_m,
            min_tile_n,
            num_seqs=num_seqs if getattr(op, "folds_m", False) else None,
        )
    return shapes


def _slice_sinks(mod, epi_args, config, lead, n_gemm, blockscaled=False, num_seqs=None):
    views = {}
    for name, op in mod.sinks.items():
        alloc = getattr(op, "sink_alloc_shape", None)
        if alloc is None or epi_args.get(name) is None:
            continue
        cta_tile_m = cta_tile_shape_m(
            config.tile_m, config.cluster_m, config.device_capacity, blockscaled, config.breuse
        )
        views[name] = _sink_slice(
            epi_args[name],
            alloc(
                lead,
                n_gemm,
                cta_tile_m,
                config.tile_n,
                num_seqs=num_seqs if getattr(op, "folds_m", False) else None,
            ),
        )
    return views


def _prune_for_mod(mod, transform_a, configs, named_args, **kwargs):
    kwargs = named_args | kwargs
    A, B = kwargs["A"], kwargs["B"]
    n_full = transform_a.padded_n(B) if transform_a is not None else None
    cap, device_minor = get_device_capacity(A.device)
    A_idx = kwargs.get("A_idx")
    cu_seqlens_m = kwargs.get("cu_seqlens_m")
    cu_seqlens_k = kwargs.get("cu_seqlens_k")
    varlen_m = cu_seqlens_m is not None
    varlen_k = cu_seqlens_k is not None
    m_gemm, n_gemm = _gemm_mn(A, B, kwargs.get("b_kn", False))
    if A_idx is not None and not varlen_k:
        m_gemm = A_idx.shape[0]
    num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
    lead = _lead(A, A_idx, m_gemm, cu_seqlens_k=cu_seqlens_k)
    active_sinks = tuple(
        name
        for name, op in mod.sinks.items()
        if not getattr(op, "optional", False) or kwargs.get(name) is not None
    )
    caller_sinks = {name: kwargs[name] for name in active_sinks if kwargs.get(name) is not None}
    b_kn_call = kwargs.get("b_kn", False)
    blockscaled = kwargs.get("SFA") is not None
    k_logical = A.shape[-1] * (2 if A.dtype == torch.float4_e2m1fn_x2 else 1)
    sfd, sfd_col, sfd_min_tile_n = active_sfd_flags(mod, kwargs)
    return [
        conf
        for conf in configs
        if config_valid(
            conf.kwargs["config"],
            device_capacity=cap,
            device_minor=device_minor,
            match_device_capacity=True,
            mod=mod,
            transform_a=transform_a,
            n_full=n_full,
            m=m_gemm,
            n=n_gemm,
            k=k_logical,
            lead=lead,
            num_seqs=num_seqs,
            gather_A=A_idx is not None,
            varlen_m=varlen_m,
            varlen_k=varlen_k,
            blockscaled=blockscaled,
            a_dtype=A.dtype,
            b_dtype=B.dtype,
            concat_layout=bool(kwargs.get("concat_layout")),
            b_kn=b_kn_call,
            sfd=sfd,
            sfd_col=sfd_col,
            sfd_min_tile_n=sfd_min_tile_n,
            active_sinks=active_sinks,
            caller_sinks=caller_sinks,
            operands=kwargs,
        )
    ]


def _make_tuned_fn(mod, epi_names, transform_a=None, ta_names=()):
    sink_allocs = {
        n: op.sink_alloc_shape for n, op in mod.sinks.items() if hasattr(op, "sink_alloc_shape")
    }

    def fn(
        A=None,
        B=None,
        D=None,
        C=None,
        mod_digest=None,
        b_kn=False,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        dynamic_scheduler=False,
        SFA=None,
        SFB=None,
        bs_format_a=None,
        bs_format_b=None,
        concat_layout=None,
        transform_digest=None,  # keyed; the mod itself is a closure capture
        transform_sf=None,
        epi_host_key=None,
        config=None,
        **epi_flat,  # epi args by name + transform operands as ta__<name>
    ):
        c = config
        m_gemm, n_gemm = _gemm_mn(A, B, b_kn)
        if transform_a is not None and transform_a.padded_n(B) is not None:
            n_gemm = transform_a.padded_n(B)  # B is the repacked blob
        if A_idx is not None and cu_seqlens_k is None:
            m_gemm = A_idx.shape[0]
        lead = _lead(A, A_idx, m_gemm, cu_seqlens_k=cu_seqlens_k)
        num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
        epi_args = {}
        for name in epi_names:
            v = epi_flat[name]
            alloc = sink_allocs.get(name)
            if alloc is not None and isinstance(v, torch.Tensor):
                folds_m = getattr(mod.sinks.get(name), "folds_m", False)
                cta_tile_m = cta_tile_shape_m(
                    c.tile_m, c.cluster_m, c.device_capacity, SFA is not None, c.breuse
                )
                v = _sink_slice(
                    v,
                    alloc(
                        lead,
                        n_gemm,
                        cta_tile_m,
                        c.tile_n,
                        num_seqs=num_seqs if folds_m else None,
                    ),
                )
            epi_args[name] = v
        dyn = c.is_dynamic_persistent or dynamic_scheduler
        # SM90 dynamic-persistent scheduling consumes a semaphore; a fresh
        # zeros(1) per call is the gemm_interface pattern (under the CUDA-graph
        # bench the captured memset re-zeros it on every replay).
        sem = None
        if dyn and get_device_capacity(A.device)[0] <= 9:
            sem = torch.zeros(1, dtype=torch.int32, device=A.device)
        B_pass, bkn_pass = B, b_kn
        if c.swap_ab and not b_kn:
            B_pass, bkn_pass = B.mT, True  # swap_ab requires B given (k, n)
        try:
            A_pass = A
            if transform_a is not None and transform_a.needs_operands:
                # per-config bundle: the strip views bake this config's tiles
                # (a geometry mismatch with the caller's strips raises here —
                # pre-compile — and benches as inf)
                A_pass = transform_a.bundle(
                    A, {n: epi_flat[f"ta__{n}"] for n in ta_names}, c.tile_m, c.tile_k
                )
            plan = mod.gemm(
                A_pass,
                B_pass,
                D,
                C,
                epi_args=epi_args,
                tile_M=c.tile_m,
                tile_N=c.tile_n,
                tile_K=None if SFA is not None else c.tile_k,
                cluster_M=c.cluster_m,
                cluster_N=c.cluster_n,
                pingpong=c.pingpong,
                is_dynamic_persistent=dyn,
                max_swizzle_size=c.max_swizzle_size,
                num_warps=c.num_warps,
                tile_count_semaphore=sem,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                SFA=SFA,
                SFB=SFB,
                bs_format_a=bs_format_a,
                bs_format_b=bs_format_b,
                concat_layout=concat_layout,
                b_kn=bkn_pass,
                swap_ab=c.swap_ab,
                breuse=c.breuse,
                transform_a=transform_a,
                transform_sf=transform_sf,
            )
            return plan, c
        except (ValueError, TypeError, AssertionError) as e:
            # The bench loop only maps RuntimeError/MemoryError to an inf
            # timing; a config the prune missed must not abort the sweep.
            raise RuntimeError(f"config {c} rejected: {e}") from e

    fn.__name__ = f"mod_{mod._ident}"
    kw = inspect.Parameter.KEYWORD_ONLY
    params = [
        inspect.Parameter(n, kw, default=None)
        for n in (
            "A",
            "B",
            "D",
            "C",
            "mod_digest",
            "cu_seqlens_m",
            "cu_seqlens_k",
            "A_idx",
            "SFA",
            "SFB",
            "bs_format_a",
            "bs_format_b",
            "config",
        )
    ]
    params.append(inspect.Parameter("b_kn", kw, default=False))
    params.append(inspect.Parameter("dynamic_scheduler", kw, default=False))
    params.append(inspect.Parameter("concat_layout", kw, default=None))
    params.append(inspect.Parameter("transform_digest", kw, default=None))
    params.append(inspect.Parameter("transform_sf", kw, default=None))
    params.append(inspect.Parameter("epi_host_key", kw, default=None))
    params.extend(inspect.Parameter(f"ta__{n}", kw, default=None) for n in ta_names)
    params.extend(inspect.Parameter(n, kw, default=None) for n in epi_names)
    fn.__signature__ = inspect.Signature(params)
    return fn


_MOD_TUNERS: dict = {}


def _get_tuner(mod, epi_names, has_c, device, transform_a=None, ta_names=(), non_tensor_epi_key=()):
    key = (
        mod.semantic_digest,
        epi_names,
        has_c,
        # Full (major, minor) dispatch + compile-target when overridden:
        # Rubin (10, 7) tunes a different config space / smem budget than
        # B200 (10, 0) despite sharing the SM100 kernel.
        autotune_arch_key(device),
        getattr(transform_a, "semantic_digest", None),
        ta_names,
        non_tensor_epi_key,
    )
    tuner = _MOD_TUNERS.get(key)
    if tuner is None:
        tuner = Autotuner(
            _make_tuned_fn(mod, epi_names, transform_a, ta_names),
            key=[
                "mod_digest",
                "b_kn",
                "dynamic_scheduler",
                "concat_layout",
                "bs_format_a",
                "bs_format_b",
                "transform_digest",
                "epi_host_key",
            ],
            configs=[AutotuneConfig(config=c) for c in _config_space_for(mod, device, transform_a)],
            prune_configs_by={"early_config_prune": partial(_prune_for_mod, mod, transform_a)},
            cache_results=True,
        )
        _MOD_TUNERS[key] = tuner
    return tuner


def tuned_mod_gemm(
    mod,
    A,
    B,
    D,
    C=None,
    *,
    epi_args,
    b_kn=False,
    cu_seqlens_m=None,
    cu_seqlens_k=None,
    A_idx=None,
    dynamic_scheduler=False,
    SFA=None,
    SFB=None,
    bs_format_a=None,
    bs_format_b=None,
    concat_layout=None,
    # A-operand transform: the handle keys the tuner (semantic digest);
    # layout-owning transforms pass B as the repacked blob (+ transform_sf),
    # runtime-operand transforms pass RAW operand tensors (bundles are built
    # per config inside the sweep — their strip views bake the tiles).
    transform_a=None,
    transform_sf=None,
    transform_operands=None,
):
    """Autotuned ``mod.gemm``: sweep the arch's config space on the first call
    per (mod, tensor metadata), then run the winner (warm calls replay through
    mod.gemm's own plan cache). Reduce-sink buffers in ``epi_args`` must be
    allocated at the sweep's worst case — see ``sink_arg_shapes``. Returns
    TunedModGemm(plan, config, sinks) with the winning config's sink views."""
    if transform_a is not None:
        from quack.operand_transform.host import as_transform_mod

        transform_a = as_transform_mod(transform_a)
    epi_names = tuple(sorted(epi_args))
    ta_names = tuple(sorted(transform_operands)) if transform_operands else ()
    assert not any(f"ta__{n}" in epi_args for n in ta_names)
    all_ops = {**mod.ops, **{o.name: o for o in mod.extra_ops}}
    non_tensor_epi_key = tuple(
        (k, all_ops[k].host_arg_key(epi_args[k]))
        for k in epi_names
        if k in all_ops and not isinstance(epi_args[k], torch.Tensor)
    )
    tuner = _get_tuner(
        mod, epi_names, C is not None, A.device, transform_a, ta_names, non_tensor_epi_key
    )
    plan, best = tuner(
        A=A,
        B=B,
        D=D,
        C=C,
        mod_digest=mod.semantic_digest,
        b_kn=b_kn,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        dynamic_scheduler=dynamic_scheduler,
        SFA=SFA,
        SFB=SFB,
        bs_format_a=bs_format_a,
        bs_format_b=bs_format_b,
        concat_layout=concat_layout,
        transform_digest=getattr(transform_a, "semantic_digest", None),
        transform_sf=transform_sf,
        epi_host_key=non_tensor_epi_key,
        **{f"ta__{k}": v for k, v in (transform_operands or {}).items()},
        **epi_args,
    )
    m_gemm, n_gemm = _gemm_mn(A, B, b_kn)
    if transform_a is not None and transform_a.padded_n(B) is not None:
        n_gemm = transform_a.padded_n(B)
    if A_idx is not None and cu_seqlens_k is None:
        m_gemm = A_idx.shape[0]
    return TunedModGemm(
        plan,
        best,
        _slice_sinks(
            mod,
            epi_args,
            best,
            _lead(A, A_idx, m_gemm, cu_seqlens_k=cu_seqlens_k),
            n_gemm,
            SFA is not None,
            num_seqs=None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1,
        ),
    )
