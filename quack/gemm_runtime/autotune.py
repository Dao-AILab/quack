# Copyright (c) 2026, Tri Dao.
"""Generic autotuning for @gemm_epilogue mods.

``tuned_mod_gemm(mod, A, B, D, epi_args=...)`` sweeps the arch's GemmConfig
space directly through ``mod._gemm()`` with the existing Autotuner machinery
(CUDA-graph L2-cold bench, async-compile pool overlap, disk cache under
``$QUACK_AUTOTUNE_CACHE_DIR``, default ``$QUACK_CACHE_DIR``) — no per-variant
torch interface layer involved. Plain GEMM is the library linear mod.

Mechanics that make the generic path work with the Autotuner:

* Flatten epi and transform operands into top-level keyword arguments so
  the tuner keys on each tensor's metadata. Host operands supply epi_host_key.
* ``mod_digest`` rides ``key=`` so editing the epilogue fn body invalidates
  in-memory AND disk tuning caches; the wrapper ``__name__`` embeds it so the
  ``<fn>.autotune.json`` files stay human-attributable.
* Reduce-sink buffers are tile-shaped ((l, m, n_tiles) / (l, m_tiles, n)):
  callers allocate them at the sweep's worst case (``sink_arg_shapes``) and
  the wrapper slices per config, so one buffer serves every tile size. The
  winning slice is returned in ``TunedModGemm.sinks``.
* Reject only known tile/operand mismatches. Other validation errors
  propagate instead of silently excluding a candidate.

Ragged offsets and gather indices are ordinary tensor arguments. The tuning
key also captures concat layout, scheduler policy and transform identity.
``config_valid`` filters by hardware, transform and epilogue constraints;
runtime-operand bundles are rebuilt per config so their strip views bake the
candidate tiles. Explicit split-K, rounding and reduce-add all key the
same tuner. Eligible dense linear calls expand the split factors when requested.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import NamedTuple, Optional

import torch

from quack.autotuner import AutotuneConfig, Autotuner, ConfigRejected
from quack.cute_dsl_utils import (
    autotune_arch_key,
    get_device_capacity,
    get_device_multiprocessor_count,
)
from quack.dsl.static import is_static, to_static
from quack.gemm_runtime.geometry import output_shape
from quack.gemm_config import (
    SplitKMode,
    GemmConfig,
    _default_config_for_cap,
    blockscaled_config_ok,
    blockscaled_default_config,
    bucket_dim,
    config_capacity,
    config_supports,
    cta_tile_shape_m,
    default_config,
    get_all_configs,
    small_m_swap_config,
)

__all__ = [
    "TunedModGemm",
    "config_valid",
    "dedup_scheduler_configs",
    "expand_split_k_configs",
    "select_valid_config",
    "sfd_config_valid",
    "sink_arg_shapes",
    "tuned_mod_gemm",
]

_default_config_const = torch._dynamo.assume_constant_result(default_config)
_default_config_for_cap_const = torch._dynamo.assume_constant_result(
    _default_config_for_cap.__wrapped__
)
_bs_default_config_const = torch._dynamo.assume_constant_result(blockscaled_default_config)
_get_device_capacity_const = torch._dynamo.assume_constant_result(get_device_capacity)
_SMALL_M_SWAP_DENSE_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.bfloat16,
    torch.float16,
)
_NK_BINS = (128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _sm_count_or_none(dev: torch.device) -> Optional[int]:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = dev.index
    if idx is not None and idx >= torch.cuda.device_count():
        return None
    return get_device_multiprocessor_count(dev)


_sm_count_or_none_const = torch._dynamo.assume_constant_result(_sm_count_or_none)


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
        if not op.is_mutated:
            continue
        direction = op.direction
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
            store = getattr(mod, "output_ops", {}).get(op.quant_output)
            acc_mult = 2 if store is not None and store.elems_per_acc == 0.5 else 1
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
    if has_d and not gather_A and int(rounding_mode) == 0:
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


def _mixin_hook(mod, name):
    """An optional static method of the mod's ``kernel_mixin`` (see quack.epilogue.frontend)."""
    return getattr(getattr(mod, "kernel_mixin", None), name, None)


def _mixin_config_error(
    mod, c, *, m, n, device_capacity, blockscaled, device_minor=0
) -> Optional[str]:
    """Why the mod's ``kernel_mixin`` can't run ``c``, or None."""
    check = _mixin_hook(mod, "config_error")
    if check is None:
        return None
    return check(
        c,
        m=m,
        n=n,
        device_capacity=device_capacity,
        device_minor=device_minor,
        blockscaled=blockscaled,
    )


def has_packed_fp4_out(tensors) -> bool:
    """True when any non-None output buffer is packed ``float4_e2m1fn_x2``."""
    return any(isinstance(t, torch.Tensor) and t.dtype == torch.float4_e2m1fn_x2 for t in tensors)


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
    packed_out: bool = False,
    sfd: bool = False,
    sfd_col: bool = False,
    sfd_min_tile_n: int = 32,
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
    if packed_out and c.swap_ab:
        # Sub-byte FP4 output is packed along caller N; swap_ab flips that axis to kernel M.
        return False
    if blockscaled and (
        gather_A
        or not blockscaled_config_ok(c, device_capacity=device_capacity, device_minor=device_minor)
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
    if _mixin_config_error(
        mod,
        c,
        m=m,
        n=n,
        device_capacity=device_capacity,
        device_minor=device_minor,
        blockscaled=blockscaled,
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
        if c.swap_ab:
            if (
                varlen_m
                or gather_A
                or mod.mode != "element"
                or getattr(mod, "has_double_elems", False)
                or bool(active_sinks)
                or getattr(mod, "prepass", None) is not None
            ):
                return False
            opt_ops = getattr(mod, "optional_operands", ())
            for name, op in getattr(mod, "ops", {}).items():
                if not op.supports_swap_ab:
                    active = (
                        not op.is_inactive_value(operands.get(name))
                        if operands is not None
                        else name not in opt_ops
                    )
                    if active:
                        return False
            for op in getattr(mod, "extra_ops", ()):
                if not op.swap_ab_invariant:
                    # Without bindings, only required extras veto the swap. An
                    # active scale store still vetoes it on any epilogue.
                    active = (
                        not op.is_inactive_value(operands.get(op.name))
                        if operands is not None
                        else not op.optional
                    )
                    if active:
                        return False
            for op in getattr(mod, "output_ops", {}).values():
                if not op.supports_swap_ab:
                    return False
        if mod.mode == "acc_pair":
            if c.tile_n % 2 != 0:
                return False
            if device_capacity == 9 and any(
                op.elems_per_acc == 0.5 for op in mod.output_ops.values()
            ):
                min_tile_n = 16
                if operands:
                    for name, op in mod.output_ops.items():
                        val = operands.get(name) if op.elems_per_acc == 0.5 else None
                        if val is not None:
                            min_tile_n = max(min_tile_n, op.sm90_half_n_min_tile_n(val))
                if c.tile_n % min_tile_n:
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
                if not op.check_oob:
                    if op.folds_n:
                        if n is not None and not isinstance(n, torch.SymInt) and n % c.tile_n != 0:
                            return False
                    if op.folds_m:
                        if num_seqs is not None or (
                            m is not None
                            and not isinstance(m, torch.SymInt)
                            and m % cta_tile_m != 0
                        ):
                            return False
                if caller_sinks and sname in caller_sinks:
                    alloc = op.sink_alloc_shape
                    if alloc is not None and lead is not None and n is not None:
                        need = alloc(
                            lead,
                            n,
                            cta_tile_m,
                            c.tile_n,
                            num_seqs=num_seqs if op.folds_m else None,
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


def dedup_scheduler_configs(configs, dynamic_scheduler):
    """Both GEMM launchers use dynamic_scheduler or config.is_dynamic_persistent.

    When the caller forces dynamic scheduling, drop a static candidate only
    if its exact dynamic twin survived pruning. Some tiles have no twin.
    """
    if not dynamic_scheduler:
        return configs
    tiles = {conf.kwargs["config"] for conf in configs}
    return [
        conf
        for conf in configs
        if (c := conf.kwargs["config"]).is_dynamic_persistent
        or replace(c, is_dynamic_persistent=True) not in tiles
    ]


def expand_split_k_configs(
    configs, A, B, device_capacity: int, *, blockscaled=False, bs_format_a=None, bs_format_b=None
):
    """Add ``split_k > 1`` variants of each surviving config for occupancy-starved shapes.

    With ``split_k=None`` the tuner expands candidates after config validation. When total
    output tiles ``ntiles`` are fewer than ``sm_count``, emits ``split_k`` in
    ``(2, 4, 8, 16)`` up to ``4 * sm_count`` total CTAs while keeping at least
    two K-tiles per split (``2 * s <= k_tiles``).
    """
    if A.ndim == 3:
        L, M, K = A.shape
    else:
        (M, K), L = A.shape, 1
    N = B.shape[-1]
    default_tile_k = 64
    if blockscaled:
        from quack.gemm_tvm_ffi_utils import resolve_blockscaled_formats

        fmt_a, fmt_b = resolve_blockscaled_formats(bs_format_a, bs_format_b)
        K = fmt_a.logical_k(K)
        # Four MMA instructions per tile, K=64 for FP4 pairs and 32 otherwise.
        default_tile_k = 256 if fmt_a.elem_bits == fmt_b.elem_bits == 4 else 128
    sm_count = torch.cuda.get_device_properties(A.device).multi_processor_count
    expanded = list(configs)
    for conf in configs:
        c = conf.kwargs["config"]
        if c.breuse:
            continue
        cta_tile_m = cta_tile_shape_m(c.tile_m, c.cluster_m, device_capacity, blockscaled, c.breuse)
        tile_m, tile_n = (cta_tile_m, c.tile_n) if not c.swap_ab else (c.tile_n, cta_tile_m)
        ntiles = -(-M // tile_m) * -(-N // tile_n) * L
        k_tiles = -(-K // (c.tile_k or default_tile_k))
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
    tuning_configs = _mixin_hook(mod, "tuning_configs")
    if tuning_configs is not None:
        return tuning_configs(cap)
    cfg_cap = config_capacity(cap)
    hint = (
        "gated"
        if mod is not None and (mod.mode == "acc_pair" or getattr(mod, "has_double_elems", False))
        else None
    )
    cfgs = [
        c
        for c in get_all_configs(epilogue=hint)
        if config_capacity(c.device_capacity) == cfg_cap
        and not (
            mod is not None
            and c.swap_ab
            and (
                mod.mode != "element"
                or getattr(mod, "has_double_elems", False)
                or getattr(mod, "prepass", None) is not None
                or any(not getattr(op, "optional", False) for op in mod.sinks.values())
            )
        )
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
    transform_operands=None,
    m_bins=None,
    blockscaled: bool = False,
    gather_A: bool = False,
    varlen_m: bool = False,
    varlen_k: bool = False,
    a_dtype=None,
    b_dtype=None,
    concat_layout: bool = False,
    packed_out: bool = False,
    sfd: bool = False,
    sfd_col: bool = False,
    sfd_min_tile_n: int = 32,
    lead=None,
    num_seqs: Optional[int] = None,
    caller_sinks: Optional[dict] = None,
    operands: Optional[dict] = None,
    allow_oversized_sinks: bool = False,
    split_k: int = 1,
    allow_small_m_swap: bool = True,
    pure_linear: bool = False,
    device_capacity: Optional[int] = None,
    device_minor: Optional[int] = None,
    k=None,
) -> GemmConfig:
    """Pick the default ``GemmConfig`` for ``(mod, dev, dims)``, falling back to
    the first candidate in ``_config_space`` that satisfies ``config_valid``."""
    # An explicit capacity never queries ``dev`` (it may be meta or fake).
    cap, minor = (
        _get_device_capacity_const(dev) if device_capacity is None else (device_capacity, 0)
    )
    minor = minor if device_minor is None else device_minor
    tuning_configs = _mixin_hook(mod, "tuning_configs")
    if tuning_configs is not None:
        cfg = tuning_configs(cap)[0]
        error = _mixin_config_error(
            mod,
            cfg,
            m=m_chk,
            n=n_chk,
            device_capacity=cap,
            device_minor=minor,
            blockscaled=blockscaled,
        )
        if error:
            raise ValueError(error)
        return cfg
    n_full = n_chk if (transform_a is not None and transform_a.owned_fmt is not None) else None

    def _ok(c: GemmConfig, exact_sinks: bool, *, allow_swap: bool = False) -> bool:
        if c.breuse or (c.swap_ab and not allow_swap):
            return False
        if transform_operands is not None:
            # A normal trial rejects incompatible strip views when it builds
            # the bundle. An OOM fallback must check before caching its tile.
            from quack.operand_transform.kinds import StripGeometryError

            try:
                transform_a.bundle(A, transform_operands, c.tile_m, c.tile_k)
            except StripGeometryError:
                return False
        return config_valid(
            c,
            device_capacity=cap,
            device_minor=minor,
            mod=mod,
            transform_a=transform_a,
            n_full=n_full,
            m=m_chk,
            n=n_chk,
            k=k,
            lead=lead,
            num_seqs=num_seqs,
            gather_A=gather_A,
            varlen_m=varlen_m,
            varlen_k=varlen_k,
            blockscaled=blockscaled,
            a_dtype=a_dtype,
            b_dtype=b_dtype,
            concat_layout=concat_layout,
            packed_out=packed_out,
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
    if (
        pure_linear
        and getattr(mod, "is_linear", False)
        and transform_a is None
        and not (blockscaled or varlen_m or varlen_k or gather_A or sfd or sfd_col or packed_out)
    ):
        try:
            from quack.nvmmh_heuristic import nvmmh_default_config

            candidate = nvmmh_default_config(A, B, cap)
        except (ImportError, OSError, RuntimeError):
            candidate = None
        if candidate is not None and _ok(candidate, True, allow_swap=True):
            return candidate
    if (
        allow_small_m_swap
        and transform_a is None
        and cap in (10, 11)
        and A is not None
        and not (varlen_m or varlen_k or gather_A or sfd or sfd_col or packed_out or active_sinks)
        and (split_k == 1 or mod is None or getattr(mod, "is_linear", False))
        and (blockscaled or A.dtype in _SMALL_M_SWAP_DENSE_DTYPES)
    ):
        m_sw = bucket_dim(m_chk, m_bins) if m_bins is not None else m_chk
        n_sw = bucket_dim(n_chk, _NK_BINS) if m_bins is not None else n_chk
        l_sw = A.shape[0] if A.ndim == 3 else 1
        if is_static(m_sw, n_sw, l_sw):
            m_i = int(to_static(m_sw))
            n_i = int(to_static(n_sw))
            l_i = int(to_static(l_sw))
            if 0 < m_i <= 128 and n_i > 0:
                min_tile_n = 64 if blockscaled else 16
                sm_count = _sm_count_or_none_const(dev) if m_i > min_tile_n else None
                swap_cfg = small_m_swap_config(
                    m_i,
                    n_i,
                    sm_count,
                    cap,
                    blockscaled=blockscaled,
                    l=l_i,
                    split_k=split_k,
                )
                if swap_cfg is not None and _ok(swap_cfg, exact_modes[0], allow_swap=True):
                    return swap_cfg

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
        cfg = (
            _default_config_for_cap_const(cap)
            if device_capacity is not None
            else _default_config_const(dev)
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


def slice_sinks(mod, buffers, lead, n, tile_m, tile_n, num_seqs):
    """Bind the tile-sized prefix of each caller or tuning buffer."""
    views = {}
    for name, op in mod.sinks.items():
        buf = buffers.get(name)
        if buf is None:
            continue
        alloc = getattr(op, "sink_alloc_shape", None)
        if alloc is not None:
            need = alloc(lead, n, tile_m, tile_n, num_seqs=num_seqs if op.folds_m else None)
            buf = _sink_slice(buf, need)
        views[name] = buf
    return views


def _mod_constraints(mod, transform_a, kwargs):
    """Use the same operand, sink and layout constraints for pruning and fallback."""
    A, B = kwargs["A"], kwargs["B"]
    cap, minor = get_device_capacity(A.device)
    A_idx = kwargs.get("A_idx")
    cu_seqlens_m = kwargs.get("cu_seqlens_m")
    cu_seqlens_k = kwargs.get("cu_seqlens_k")
    varlen_m = cu_seqlens_m is not None
    varlen_k = cu_seqlens_k is not None
    n_override = transform_a.padded_n(B) if transform_a is not None else None
    shape = output_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx, n_override=n_override)
    lead, n_gemm = shape[:-1], shape[-1]
    num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
    active_sinks = tuple(
        name
        for name, op in mod.sinks.items()
        if not getattr(op, "optional", False) or kwargs.get(name) is not None
    )
    caller_sinks = {name: kwargs[name] for name in active_sinks if kwargs.get(name) is not None}
    blockscaled = kwargs.get("SFA") is not None
    sfd, sfd_col, sfd_min_tile_n = active_sfd_flags(mod, kwargs)
    constraints = dict(
        device_capacity=cap,
        device_minor=minor,
        k=None if varlen_k else A.shape[-1] * (2 if A.dtype == torch.float4_e2m1fn_x2 else 1),
        lead=lead,
        num_seqs=num_seqs,
        gather_A=A_idx is not None,
        varlen_m=varlen_m,
        varlen_k=varlen_k,
        blockscaled=blockscaled,
        a_dtype=A.dtype,
        b_dtype=B.dtype,
        concat_layout=bool(kwargs.get("concat_layout")),
        packed_out=has_packed_fp4_out(kwargs.get(name) for name in ("D", *mod.outputs)),
        sfd=sfd,
        sfd_col=sfd_col,
        sfd_min_tile_n=sfd_min_tile_n,
        active_sinks=active_sinks,
        caller_sinks=caller_sinks,
        operands=kwargs,
    )
    return lead[-1], n_gemm, constraints


def resolve_mod_config(mod, config, A, B, D, epi_args, active_sinks, **kwargs):
    """Use the tuner's exact constraints for explicit tiles and heuristic selection."""
    transform_a = kwargs["transform_a"]
    m, n, constraints = _mod_constraints(mod, transform_a, dict(kwargs, A=A, B=B, D=D, **epi_args))
    # Auto-allocated optional sinks are not in epi_args until the tile is known.
    constraints["active_sinks"] = active_sinks
    if config is None:
        return select_valid_config(
            mod,
            A.device,
            m,
            n,
            A=A,
            B=B,
            transform_a=transform_a,
            transform_operands=kwargs["transform_operands"],
            split_k=kwargs["split_k"] or 1,
            allow_small_m_swap=not kwargs["concat_layout"],
            pure_linear=epi_args.get("c") is None
            and not kwargs["add_to_output"]
            and epi_args.get("bias") is None
            and epi_args.get("col_bias") is None,
            **constraints,
        )
    n_full = n if transform_a is not None and transform_a.owned_fmt is not None else None
    if config_valid(
        config,
        mod=mod,
        transform_a=transform_a,
        n_full=n_full,
        m=m,
        n=n,
        allow_tma_gather=True,
        exact_caller_sinks=True,
        **constraints,
    ):
        return config
    cap = constraints["device_capacity"]
    error = _mixin_config_error(
        mod,
        config,
        m=m,
        n=n,
        device_capacity=cap,
        device_minor=constraints["device_minor"],
        blockscaled=constraints["blockscaled"],
    )
    if error:
        raise ValueError(error)
    if config.swap_ab and (mod.mode != "element" or active_sinks or mod.prepass is not None):
        raise ValueError("swap_ab supports prepass-less element-mode sink-less epilogues only")
    if transform_a is not None and cap not in (9, 12):
        raise ValueError(f"transform_a requires SM90 or SM120 (got SM{cap * 10})")
    raise ValueError(f"Invalid GemmConfig for {mod.fn.__name__}: {config}")


def _prune_for_mod(mod, transform_a, configs, named_args, **kwargs):
    kwargs = named_args | kwargs
    m, n, constraints = _mod_constraints(mod, transform_a, kwargs)
    n_full = n if transform_a is not None and transform_a.owned_fmt is not None else None
    configs = [
        conf
        for conf in configs
        if config_valid(
            conf.kwargs["config"],
            match_device_capacity=True,
            mod=mod,
            transform_a=transform_a,
            n_full=n_full,
            m=m,
            n=n,
            allow_tma_gather=True,
            **constraints,
        )
    ]
    configs = dedup_scheduler_configs(configs, kwargs.get("dynamic_scheduler", False))
    if (
        kwargs.get("split_k", 1) is None
        and mod.is_linear
        and transform_a is None
        and kwargs.get("D") is not None
        and not kwargs.get("rounding_mode", 0)
        # The staged reducer only supports ordinary inputs and unpacked D.
        and not (
            kwargs.get("split_k_mode") == SplitKMode.SEPARATE
            and (constraints["blockscaled"] or constraints["packed_out"])
        )
        and not any(constraints[k] for k in ("varlen_m", "varlen_k", "gather_A", "sfd", "sfd_col"))
        and constraints["device_capacity"] >= 9
    ):
        B = kwargs["B"]
        configs = expand_split_k_configs(
            configs,
            kwargs["A"],
            B,
            constraints["device_capacity"],
            blockscaled=constraints["blockscaled"],
            bs_format_a=kwargs.get("bs_format_a"),
            bs_format_b=kwargs.get("bs_format_b"),
        )
    return configs


def _make_tuned_fn(mod, epi_names, transform_a=None, ta_names=()):
    def fn(
        A=None,
        B=None,
        D=None,
        mod_digest=None,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        batch_idx_permute=None,
        split_k=1,
        split_k_mode=SplitKMode.SERIAL,
        rounding_mode=0,
        add_to_output=False,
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
        cfg = config
        epi_args = {name: epi_flat[name] for name in epi_names}
        sinks = {}
        if mod.sinks:
            n_override = transform_a.padded_n(B) if transform_a is not None else None
            shape = output_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx, n_override=n_override)
            tile_m = cta_tile_shape_m(
                cfg.tile_m, cfg.cluster_m, cfg.device_capacity, SFA is not None, cfg.breuse
            )
            num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
            sinks = slice_sinks(mod, epi_args, shape[:-1], shape[-1], tile_m, cfg.tile_n, num_seqs)
            epi_args.update(sinks)
        from quack.operand_transform.kinds import StripGeometryError

        try:
            plan = mod._launch_config(
                cfg,
                A,
                B,
                D,
                epi_args=epi_args,
                dynamic_scheduler=dynamic_scheduler,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                batch_idx_permute=batch_idx_permute,
                split_k=split_k,
                split_k_mode=split_k_mode,
                rounding_mode=rounding_mode,
                add_to_output=add_to_output,
                SFA=SFA,
                SFB=SFB,
                bs_format_a=bs_format_a,
                bs_format_b=bs_format_b,
                concat_layout=concat_layout,
                transform_a=transform_a,
                transform_sf=transform_sf,
                transform_operands={n: epi_flat[f"ta__{n}"] for n in ta_names}
                if ta_names
                else None,
            )
        except StripGeometryError as exc:
            raise ConfigRejected(str(exc)) from exc
        return TunedModGemm(plan, cfg, sinks)

    fn.__name__ = f"mod_{mod._ident}"
    return fn


_MOD_TUNERS: dict = {}


def _mod_fallback(mod, transform_a, ta_names, /, **kwargs):
    m, n, constraints = _mod_constraints(mod, transform_a, kwargs)
    cfg = select_valid_config(
        mod,
        kwargs["A"].device,
        m,
        n,
        A=kwargs["A"],
        B=kwargs["B"],
        transform_a=transform_a,
        transform_operands={n: kwargs[f"ta__{n}"] for n in ta_names} if ta_names else None,
        allow_oversized_sinks=True,
        **constraints,
    )
    import warnings

    warnings.warn("quack: autotuning fell back to the default config", RuntimeWarning, stacklevel=2)
    # Search expansion is opt-in. The fallback always has an unsplit candidate.
    return AutotuneConfig(config=replace(cfg, split_k=1))


def _get_tuner(mod, epi_names, device, transform_a=None, ta_names=()):
    # Key only the generated trial function and candidate space. The tuner
    # itself keys epi tensor metadata and epi_host_key per call.
    key = (
        mod.semantic_digest,
        epi_names,
        # Rubin (10, 7) tunes a different config space and smem budget than
        # B200 (10, 0) despite sharing the SM100 kernel.
        autotune_arch_key(device),
        getattr(transform_a, "semantic_digest", None),
        ta_names,
    )
    tuner = _MOD_TUNERS.get(key)
    if tuner is None:
        tuner = Autotuner(
            _make_tuned_fn(mod, epi_names, transform_a, ta_names),
            key=[
                "mod_digest",
                "split_k",
                "split_k_mode",
                "rounding_mode",
                "add_to_output",
                "dynamic_scheduler",
                "concat_layout",
                "bs_format_a",
                "bs_format_b",
                "transform_digest",
                "epi_host_key",
            ],
            configs=[AutotuneConfig(config=c) for c in _config_space_for(mod, device, transform_a)],
            prune_configs_by={"early_config_prune": partial(_prune_for_mod, mod, transform_a)},
            fallback=partial(_mod_fallback, mod, transform_a, ta_names),
            cache_results=True,
        )
        _MOD_TUNERS[key] = tuner
    return tuner


def tuned_mod_gemm(
    mod,
    A,
    B,
    D,
    *,
    epi_args,
    cu_seqlens_m=None,
    cu_seqlens_k=None,
    A_idx=None,
    batch_idx_permute=None,
    split_k=1,
    split_k_mode=SplitKMode.SERIAL,
    rounding_mode=0,
    add_to_output=False,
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
    resolve_only=False,
):
    """Autotuned ``mod._gemm``: sweep the arch's config space on the first call
    per (mod, tensor metadata), then run the winner (warm calls replay through
    mod._gemm's own plan cache). Reduce-sink buffers in ``epi_args`` must be
    allocated at the sweep's worst case — see ``sink_arg_shapes``. Returns
    TunedModGemm(plan, config, sinks) with the winning config's sink views.
    Synthetic trace-time callers request only the config via resolve_only."""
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
    tuner = _get_tuner(mod, epi_names, A.device, transform_a, ta_names)
    kwargs = dict(
        A=A,
        B=B,
        D=D,
        mod_digest=mod.semantic_digest,
        cu_seqlens_m=cu_seqlens_m,
        cu_seqlens_k=cu_seqlens_k,
        A_idx=A_idx,
        batch_idx_permute=batch_idx_permute,
        split_k=split_k,
        split_k_mode=split_k_mode if split_k != 1 else SplitKMode.SERIAL,
        rounding_mode=rounding_mode,
        add_to_output=add_to_output,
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
    best = tuner.resolve((), kwargs).kwargs["config"]
    if resolve_only:
        return best
    return tuner.fn(**kwargs, config=best)
