# Copyright (c) 2026, Tri Dao.
"""The single torch custom op pair for all epilogue-GEMM objects.

* ``quack::gemm_epi(str digest, Tensor[] ins, Tensor(a!)[] outs, float[] float_scalars, int[] int_scalars, str meta)``
* ``quack::gemm_epi_f(str digest, Tensor[] ins, float[] float_scalars, int[] int_scalars, str meta) -> Tensor[]``

Key invariants:
1. ``_parse_meta(meta)`` is ``@functools.lru_cache``d (~0.03 us vs ~150 us uncached).
2. ``gemm_epi_f`` invokes ``_gemm_epi_impl`` directly (no boxed custom-op re-dispatch).
3. All writable tensors (caller ``D``, caller ``aux``, caller sink partials,
   mutated extra_ops like ``postact_sf`` / ``rstd_out``, and ``C is D`` aliases)
   ride ``outs`` (``mutates_args``); ``float8_e8m0fnu`` views as ``uint8`` on
   both ``ins`` and ``outs`` and restores on entry.
4. Runtime scalar immediates ride typed ``float_scalars`` / ``int_scalars`` lists
   so ``meta`` stays constant across scalar values and 64-bit integers preserve
   full precision. (Upstream PyTorch ATen ``custom_op`` unboxes Python ``SymFloat``
   to ``double`` at the C++ schema boundary; callers needing zero Dynamo guard
   recompiles across varying float scalars pass a 1-element CUDA ``Tensor``.)
5. With reduce sinks (or explicit ``m_bins`` + ``tuned=True``), ``compile_call``
   buckets dynamic ``M`` through configurable ``m_bins`` via guarded ``<=`` checks
   and resolves the ``GemmConfig`` through a positional-primitive
   ``@torch._dynamo.assume_constant_result`` helper so both static and
   ``dynamic=True`` shapes get fused TorchInductor finalizers.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import numbers
from typing import Optional

import torch
from cutlass import Int32
from torch.utils._python_dispatch import _disable_current_modes

from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_config import (
    GemmConfig,
    SplitKMode,
    _realize_int,
    bucket_dim,
    cta_tile_shape_m,
    default_config,
)
from quack.gemm_runtime.autotune import _sink_slice, select_valid_config
from quack.gemm_runtime.host import BoundedPlanCache
from quack.gemm_runtime.identity import MODS_BY_DIGEST
from quack.rounding import RoundingMode

# The compile-path body below runs under Dynamo, and default_config /
# get_device_capacity are host plumbing whose results are fixed once the input
# device is guarded: run them eagerly at trace time and bake the result instead
# of letting Dynamo trace through their lru_cache'd helpers.
default_config = torch._dynamo.assume_constant_result(default_config)
get_device_capacity = torch._dynamo.assume_constant_result(get_device_capacity)

_NK_BINS = (128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
_L_BINS = (1, 2, 3, 4, 8, 16, 32)
_DTYPE_TO_STR = {
    getattr(torch, name): name
    for name in (
        "float16",
        "bfloat16",
        "float32",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
        "uint8",
        "int8",
        "int32",
        "int64",
    )
    if hasattr(torch, name)
}

_CFG_FIELDS = tuple(f.name for f in dataclasses.fields(GemmConfig))
_COMPILE_TUNE_CACHE = BoundedPlanCache(maxsize=4096)


@functools.lru_cache(maxsize=512)
def _parse_meta(meta: str) -> dict:
    return ast.literal_eval(meta)


def _encode_tensors(tensors: list[torch.Tensor]) -> tuple[list[torch.Tensor], tuple[int, ...]]:
    """View float8_e8m0fnu tensors as uint8 across custom_op boundaries."""
    encoded = []
    e8m0_idxs = []
    for idx, t in enumerate(tensors):
        if t.dtype == torch.float8_e8m0fnu:
            encoded.append(t.view(torch.uint8))
            e8m0_idxs.append(idx)
        else:
            encoded.append(t)
    return encoded, tuple(e8m0_idxs)


def _decode_tensors(tensors: list[torch.Tensor], e8m0_idxs: tuple[int, ...]) -> list[torch.Tensor]:
    if not e8m0_idxs:
        return tensors
    out = list(tensors)
    for idx in e8m0_idxs:
        out[idx] = out[idx].view(torch.float8_e8m0fnu)
    return out


def _cfg_to_tuple(cfg: GemmConfig) -> tuple:
    return tuple(getattr(cfg, name) for name in _CFG_FIELDS)


def _tuple_to_cfg(t: tuple) -> GemmConfig:
    return GemmConfig(**dict(zip(_CFG_FIELDS, t)))


def _resolve(digest: str, locator, what="epilogue"):
    mod = MODS_BY_DIGEST.get(digest)
    if mod is None and locator:
        import importlib

        module = importlib.import_module(locator[0])
        mod = getattr(module, locator[1])
        if mod.semantic_digest != digest:
            raise RuntimeError(
                f"{what} {locator[0]}.{locator[1]} changed since this graph was compiled"
            )
        MODS_BY_DIGEST[digest] = mod
    if mod is None:
        raise RuntimeError(
            f"{what} digest not resolvable in this process; bind the object "
            "to a module-global name in an importable module"
        )
    return mod


@torch.compiler.disable
def _cold_resolve_config(
    digest: str,
    dev_idx: int,
    l_b: int,
    m_b: int,
    n_b: int,
    k_b: int,
    a_dt_s: str,
    b_dt_s: str,
    c_dt_s: str,
    d_dt_s: str,
    aux_dt_repr: str,
    active_out_repr: str,
    active_sink_repr: str,
    a_kmaj: bool,
    b_nmaj: bool,
    c_nmaj: bool,
    d_nmaj: bool,
    dyn_sched: bool,
    can_autotune: bool,
    op_spec_repr: str,
    concat_repr: str = "",
    add_to_out: bool = False,
    rounding_i: int = 0,
    split_k_req: int = 1,
    split_k_mode_i: int = 0,
) -> tuple[tuple, bool]:
    """Resolve (or L2-cold autotune on clean synthetic fixtures) a
    ``(GemmConfig, split_k)`` pair outside Dynamo / FakeTensorMode."""
    import warnings

    dev = torch.device("cuda", dev_idx)
    mod = MODS_BY_DIGEST.get(digest)
    active_outs = tuple(ast.literal_eval(active_out_repr)) if active_out_repr else ()
    active_sink_list = tuple(ast.literal_eval(active_sink_repr)) if active_sink_repr else ()
    sk_default = 1 if split_k_req <= 0 else split_k_req
    if mod is None:
        return (*_cfg_to_tuple(default_config(dev)), sk_default), False
    if not can_autotune:
        cfg_fb = select_valid_config(mod, dev, m_b, n_b, active_sink_list)
        return (*_cfg_to_tuple(cfg_fb), sk_default), True
    fork_devs = list({dev.index or 0, torch.cuda.current_device()})
    with torch.no_grad(), _disable_current_modes(), torch.random.fork_rng(devices=fork_devs):
        try:
            a_dt = getattr(torch, a_dt_s)
            b_dt = getattr(torch, b_dt_s)
            d_dt = getattr(torch, d_dt_s) if d_dt_s else a_dt
            aux_dts = dict(ast.literal_eval(aux_dt_repr)) if aux_dt_repr else {}
            concat_layout = tuple(ast.literal_eval(concat_repr)) if concat_repr else None
            lead = (l_b, m_b) if l_b > 0 else (m_b,)
            b_lead = (l_b,) if l_b > 0 else ()
            sm90_plus = get_device_capacity(dev)[0] >= 9

            def _mk(shape, dt, last_contig: bool):
                gen_dt = torch.float32 if dt.itemsize == 1 else dt
                if last_contig:
                    return (torch.randn(*shape, device=dev, dtype=gen_dt) * 0.1).to(dt)
                perm_shape = (*shape[:-2], shape[-1], shape[-2])
                return (torch.randn(*perm_shape, device=dev, dtype=gen_dt) * 0.1).to(dt).mT

            A_syn = _mk((*lead, k_b), a_dt, a_kmaj)
            B_syn = _mk((*b_lead, k_b, n_b), b_dt, b_nmaj)
            C_syn = None
            if c_dt_s and not add_to_out:
                c_dt = getattr(torch, c_dt_s)
                if mod.mode == "packed_cd_b16x2":
                    c_shape = (*lead, 2 * n_b) if c_nmaj else (*lead[:-1], 2 * m_b, n_b)
                    C_syn = _mk(c_shape, c_dt, c_nmaj)
                else:
                    C_syn = _mk((*lead, n_b), c_dt, c_nmaj)
            if d_dt_s:
                if mod.mode == "packed_cd_b16x2":
                    if C_syn is not None and d_nmaj == c_nmaj:
                        D_syn = torch.empty_like(C_syn, dtype=d_dt)
                    else:
                        d_shape = (*lead, 2 * n_b) if d_nmaj else (*lead[:-1], 2 * m_b, n_b)
                        D_syn = _mk(d_shape, d_dt, d_nmaj)
                else:
                    d_n = n_b // 2 if d_dt == torch.float4_e2m1fn_x2 else n_b
                    D_syn = _mk((*lead, d_n), d_dt, d_nmaj)
            else:
                D_syn = None
            epi_args = {}
            n_aux = n_b // 2 if mod.mode == "acc_pair" else n_b
            for out_name in active_outs:
                o_dt = getattr(torch, aux_dts[out_name]) if aux_dts.get(out_name) else d_dt
                o_n = n_aux // 2 if o_dt == torch.float4_e2m1fn_x2 else n_aux
                epi_args[out_name] = torch.empty((*lead, o_n), device=dev, dtype=o_dt)

            all_ops = {**mod.ops, **{o.name: o for o in mod.extra_ops}}
            op_specs = ast.literal_eval(op_spec_repr) if op_spec_repr else ()
            vec_l = l_b if l_b > 0 else 1
            for spec in op_specs:
                name, kind, dt_s, mode_s = spec[:4]
                ndim = spec[4] if len(spec) > 4 else 2
                if kind == "scalar":
                    op_def = all_ops.get(name)
                    if mode_s == "pointer":
                        epi_args[name] = torch.ones(1, device=dev, dtype=getattr(torch, dt_s))
                    elif mode_s == "immediate_int":
                        val_i = 1
                        if op_def is not None and op_def.is_inactive_value(val_i):
                            val_i = 2
                        epi_args[name] = val_i
                    else:
                        val_f = 2.0
                        if op_def is not None and op_def.is_inactive_value(val_f):
                            val_f = 3.0
                        epi_args[name] = val_f
                elif kind == "row":
                    r_shape = (n_b,) if ndim == 1 else (vec_l, n_b)
                    epi_args[name] = torch.randn(*r_shape, device=dev, dtype=getattr(torch, dt_s))
                elif kind == "col":
                    c_shape = (m_b,) if ndim == 1 else (vec_l, m_b)
                    epi_args[name] = torch.randn(*c_shape, device=dev, dtype=getattr(torch, dt_s))
                elif kind == "tile":
                    epi_args[name] = torch.randn(*lead, n_b, device=dev, dtype=getattr(torch, dt_s))

            b_kn = sm90_plus
            B_pass = B_syn if (b_kn or not getattr(mod, "swap_at_trace", True)) else B_syn.mT
            cfg_win, sk_win = mod._autotune_synthetic(
                A_syn,
                B_pass,
                D_syn,
                C_syn,
                epi_args=epi_args,
                b_kn=b_kn,
                dynamic_scheduler=dyn_sched,
                active_sinks=active_sink_list,
                l_b=l_b,
                m_b=m_b,
                n_b=n_b,
                concat_layout=concat_layout,
                add_to_output=add_to_out,
                rounding_mode=rounding_i,
                split_k=None if split_k_req <= 0 else split_k_req,
                split_k_mode=split_k_mode_i,
            )
            return (*_cfg_to_tuple(cfg_win), int(sk_win)), True
        except Exception as exc:
            warnings.warn(
                f"quack: trace-time autotuning fell back to default config ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            cfg_fb = select_valid_config(
                mod,
                dev,
                m_b,
                n_b,
                active_sink_list,
            )
            return (*_cfg_to_tuple(cfg_fb), sk_default), True


@torch._dynamo.assume_constant_result
def _resolve_config_flat(
    digest: str,
    dev_idx: int,
    l_b: int,
    m_b: int,
    n_b: int,
    k_b: int,
    a_dt_s: str,
    b_dt_s: str,
    c_dt_s: str,
    d_dt_s: str,
    aux_dt_repr: str,
    active_out_repr: str,
    active_sink_repr: str,
    a_kmaj: bool,
    b_nmaj: bool,
    c_nmaj: bool,
    d_nmaj: bool,
    dyn_sched: bool,
    can_autotune: bool,
    op_spec_repr: str,
    concat_repr: str = "",
    add_to_out: bool = False,
    rounding_i: int = 0,
    split_k_req: int = 1,
    split_k_mode_i: int = 0,
) -> tuple:
    key = (
        digest,
        dev_idx,
        l_b,
        m_b,
        n_b,
        k_b,
        a_dt_s,
        b_dt_s,
        c_dt_s,
        d_dt_s,
        aux_dt_repr,
        active_out_repr,
        active_sink_repr,
        a_kmaj,
        b_nmaj,
        c_nmaj,
        d_nmaj,
        dyn_sched,
        can_autotune,
        op_spec_repr,
        concat_repr,
        add_to_out,
        rounding_i,
        split_k_req,
        split_k_mode_i,
    )
    from quack.cute_dsl_utils import autotune_arch_key

    cache_key = (autotune_arch_key(torch.device("cuda", dev_idx)), *key)
    cached = _COMPILE_TUNE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    cfg_t, ok = _cold_resolve_config(*key)
    if ok:
        _COMPILE_TUNE_CACHE[cache_key] = cfg_t
    return cfg_t


@torch.compiler.disable
def _gemm_epi_impl(
    digest: str,
    ins: list[torch.Tensor],
    outs: list[torch.Tensor],
    float_scalars: list[float],
    int_scalars: list[int],
    meta: str,
    *,
    outs_decoded: bool = False,
) -> None:
    m = _parse_meta(meta)
    mod = _resolve(digest, m["locator"])
    ins_dec = _decode_tensors(ins, m["e8m0_ins"])
    outs_dec = outs if outs_decoded else _decode_tensors(outs, m["e8m0_outs"])
    named = dict(zip(m["ins_names"], ins_dec))
    operands = {k[4:]: v for k, v in named.items() if k.startswith("op__")}
    operands.update(m["const_ops"])
    for sname, sval in zip(m["float_names"], float_scalars):
        operands[sname] = sval
    for sname, sval in zip(m["int_names"], int_scalars):
        operands[sname] = sval

    i = 0
    out = {}
    if m["store_d"]:
        out["D"] = outs_dec[0]
        i = 1
    for name in m["out_names"]:
        out[name] = outs_dec[i]
        i += 1
    for name in m["sink_names"]:
        operands[name] = outs_dec[i]
        i += 1
    for name in m["mut_op_names"]:
        operands[name] = outs_dec[i]
        i += 1

    C = out["D"] if m["c_aliases_d"] else named.get("C")
    cfg = _tuple_to_cfg(m["config"]) if m["config"] is not None else None
    t = m.get("transform")
    transform_a = None
    transform_operands = None
    if t is not None:
        transform_a = _resolve(t["digest"], t["locator"], "transform")
        transform_operands = {k[4:]: v for k, v in named.items() if k.startswith("ta__")} or None
    extra_kw = {}
    if "cu_seqlens_k" in named:
        extra_kw["cu_seqlens_k"] = named["cu_seqlens_k"]
    if "batch_idx_permute" in named:
        extra_kw["batch_idx_permute"] = named["batch_idx_permute"]
    if "split_k" in m:
        extra_kw["split_k"] = m["split_k"]
    if "split_k_mode" in m:
        extra_kw["split_k_mode"] = m["split_k_mode"]
    mod(
        named["A"],
        named["B"],
        C,
        out=out,
        store_d=m["store_d"],
        config=cfg,
        tuned=m["tuned"],
        dynamic_scheduler=m.get("dynamic_scheduler", False),
        concat_layout=m.get("concat_layout"),
        cu_seqlens_m=named.get("cu_seqlens_m"),
        A_idx=named.get("A_idx"),
        SFA=named.get("SFA"),
        SFB=named.get("SFB"),
        bs_format_a=m.get("bs_format_a"),
        bs_format_b=m.get("bs_format_b"),
        rounding_mode=m["rounding_mode"],
        transform_a=transform_a,
        transform_sf=named.get("transform_sf"),
        transform_operands=transform_operands,
        add_to_output=m.get("add_to_output", False),
        **extra_kw,
        **operands,
    )


@torch.library.custom_op("quack::gemm_epi", mutates_args={"outs"}, device_types="cuda")
def _gemm_epi(
    digest: str,
    ins: list[torch.Tensor],
    outs: list[torch.Tensor],
    float_scalars: list[float],
    int_scalars: list[int],
    meta: str,
) -> None:
    _gemm_epi_impl(digest, ins, outs, float_scalars, int_scalars, meta)


@_gemm_epi.register_fake
def _gemm_epi_fake(digest, ins, outs, float_scalars, int_scalars, meta) -> None:
    # Pure no-op: the op only mutates ``outs``; compilation is owned by
    # jit_cache + the async pool at real execution time.
    return


def _alloc_outs_from_meta(digest: str, ins: list[torch.Tensor], meta: str) -> list[torch.Tensor]:
    """Allocate the graph-owned ``outs`` list (``[D?]`` + active aux outputs +
    reduce partials) from ``meta`` + ``ins`` alone. Shared by ``_gemm_epi_f``
    and its fake: under ``FakeTensorMode`` the same ``torch.empty`` calls yield
    fakes, so the two sides cannot drift."""
    m = _parse_meta(meta)
    mod = _resolve(digest, m["locator"])
    ins_dec = _decode_tensors(ins, m["e8m0_ins"])
    named = dict(zip(m["ins_names"], ins_dec))
    A, B, C = named["A"], named["B"], named.get("C")
    cu, cu_k, A_idx = named.get("cu_seqlens_m"), named.get("cu_seqlens_k"), named.get("A_idx")
    dt = getattr(torch, m["out_dtype"]) if m.get("out_dtype") else None
    t = m.get("transform")
    n_ov = None
    if t is not None and t["owned"]:
        n_ov = _resolve(t["digest"], t["locator"], "transform").padded_n(B)
    out = mod._alloc_outputs(
        None,
        A,
        B,
        C,
        m["store_d"],
        dt,
        cu,
        A_idx,
        n_override=n_ov,
        active_outputs=m["out_names"],
        cu_seqlens_k=cu_k,
    )
    outs = ([out["D"]] if m["store_d"] else []) + [out[name] for name in m["out_names"]]
    if m["sink_names"]:
        cfg = _tuple_to_cfg(m["config"])
        lead = mod._lead_shape(A, cu, A_idx, cu_seqlens_k=cu_k)
        n = B.shape[-1] if n_ov is None else n_ov
        cap = m.get("cap") or cfg.device_capacity
        cta_tile_m = cta_tile_shape_m(
            cfg.tile_m, cfg.cluster_m, cap, named.get("SFA") is not None, cfg.breuse
        )
        num_seqs = None if cu is None else cu.shape[0] - 1
        for name in m["sink_names"]:
            op = mod.sinks[name]
            shape = op.sink_alloc_shape(
                lead,
                n,
                cta_tile_m,
                cfg.tile_n,
                num_seqs=num_seqs if getattr(op, "folds_m", False) else None,
            )
            outs.append(op.sink_alloc_buffer(shape, A.device))
    return outs


@torch.library.custom_op("quack::gemm_epi_f", mutates_args=(), device_types="cuda")
def _gemm_epi_f(
    digest: str,
    ins: list[torch.Tensor],
    float_scalars: list[float],
    int_scalars: list[int],
    meta: str,
) -> list[torch.Tensor]:
    """Functional form of ``quack::gemm_epi``: outputs allocated inside, real
    fake — one graph-insertable node per GEMM call. Graph-owned buffers only;
    caller-provided ``out=`` / partial / mutated-operand buffers take the
    mutating ``quack::gemm_epi`` op."""
    outs = _alloc_outs_from_meta(digest, ins, meta)
    _gemm_epi_impl(digest, ins, outs, float_scalars, int_scalars, meta, outs_decoded=True)
    return outs


@_gemm_epi_f.register_fake
def _gemm_epi_f_fake(digest, ins, float_scalars, int_scalars, meta):
    return _alloc_outs_from_meta(digest, ins, meta)


def _classify_compile_operands(mod, operands, m_i, n_i, varlen_m):
    """Inspect active operands to check if synthetic bucket tuning is safe."""
    all_ops = {**mod.ops, **{o.name: o for o in mod.extra_ops}}
    specs = []
    for name, val in sorted(operands.items()):
        if val is None or name in mod.sinks:
            continue
        op = all_ops.get(name)
        if op is not None and op.is_inactive_value(val):
            continue
        if op is not None:
            port = op.fn_port
            if port not in ("row", "col", "tile", "scalar"):
                return False, ()
            kind = port
        else:
            from quack.epilogue.frontend import _infer_kind

            try:
                kind = _infer_kind(name, val, m_i, n_i, varlen_m)
            except Exception:
                return False, ()
        if isinstance(val, torch.Tensor):
            if kind != "scalar" and not val.is_floating_point():
                return False, ()
            dt_s = _DTYPE_TO_STR.get(val.dtype)
            if dt_s is None:
                return False, ()
            mode_s = "pointer" if kind == "scalar" else "tensor"
            ndim = _realize_int(val.ndim)
        elif (
            op is not None
            and getattr(op, "dtype", None) == Int32
            or (
                op is None
                and isinstance(val, (int, torch.SymInt))
                and not isinstance(val, (bool, torch.SymBool))
            )
        ):
            dt_s = "int32"
            mode_s = "immediate_int"
            ndim = 0
        else:
            dt_s = "float32"
            mode_s = "immediate"
            ndim = 0
        specs.append((name, kind, dt_s, mode_s, ndim))
    return True, tuple(specs)


def resolve_bucketed_config(
    mod,
    A,
    B,
    C,
    *,
    out=None,
    out_dtype=None,
    store_d: bool = True,
    tuned: bool = True,
    dynamic_scheduler: bool = False,
    concat_layout=None,
    cu_seqlens_m=None,
    cu_seqlens_k=None,
    A_idx=None,
    batch_idx_permute=None,
    SFA=None,
    rounding_mode=RoundingMode.RN,
    operands=None,
    transform_a=None,
    add_to_output: bool = False,
    m_bins=None,
    active_outputs=(),
    active_sinks=(),
    mut_op_names=(),
    caller_sink_map=None,
    split_k: Optional[int] = 1,
    split_k_mode: int = SplitKMode.SERIAL,
    bucket_nk: bool = True,
) -> tuple[GemmConfig, int]:
    """Unified bucketed ``(GemmConfig, split_k)`` resolver shared by eager
    ``m_bins`` calls and ``torch.compile`` trace-time config resolution."""
    operands = operands or {}
    n_override = transform_a.padded_n(B) if transform_a is not None else None
    lead = mod._lead_shape(A, cu_seqlens_m, A_idx, cu_seqlens_k=cu_seqlens_k)
    n_gemm = B.shape[-1] if n_override is None else n_override
    num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
    sk_resolved = 1 if split_k is None else _realize_int(split_k)
    if sk_resolved < 1:
        raise ValueError(f"split_k must be >= 1 or None, got {split_k!r}")

    def _fallback() -> tuple[GemmConfig, int]:
        from quack.gemm_runtime.autotune import active_sfd_flags, effective_split_k

        sfd_fb, sfd_col_fb, sfd_min_tile_n = active_sfd_flags(
            mod, operands, mut_op_names=mut_op_names
        )
        cfg_fb = select_valid_config(
            mod,
            A.device,
            lead[-1],
            n_gemm,
            active_sinks,
            A=A,
            B=B,
            transform_a=transform_a,
            m_bins=m_bins,
            blockscaled=SFA is not None,
            gather_A=A_idx is not None,
            varlen_m=cu_seqlens_m is not None,
            varlen_k=cu_seqlens_k is not None,
            sfd=sfd_fb,
            sfd_col=sfd_col_fb,
            sfd_min_tile_n=sfd_min_tile_n,
            lead=lead,
            num_seqs=num_seqs,
            caller_sinks=caller_sink_map,
            operands=operands,
            allow_oversized_sinks=True if tuned else False,
        )
        eff_sk = effective_split_k(
            None if split_k is None else sk_resolved,
            cfg_fb,
            has_d=store_d,
            varlen_m=cu_seqlens_m is not None,
            varlen_k=cu_seqlens_k is not None,
            gather_A=A_idx is not None,
            rounding_mode=rounding_mode,
        )
        return cfg_fb, eff_sk

    if SFA is not None or not tuned:
        return _fallback()

    is_fn_mod = getattr(mod, "swap_at_trace", True)
    pure_values = (
        cu_seqlens_m is None
        and cu_seqlens_k is None
        and A_idx is None
        and batch_idx_permute is None
        and transform_a is None
        and not mut_op_names
        and not caller_sink_map
        and all(getattr(mod.sinks[s], "check_oob", True) for s in active_sinks)
        and (
            not is_fn_mod
            or (
                int(rounding_mode) == int(RoundingMode.RN)
                and not add_to_output
                and (split_k is None or sk_resolved == 1)
            )
        )
    )
    ops_ok, op_specs = (
        _classify_compile_operands(mod, operands, lead[-1], n_gemm, False)
        if pure_values
        else (False, ())
    )
    a_dt_s = _DTYPE_TO_STR.get(A.dtype, "")
    b_dt_s = _DTYPE_TO_STR.get(B.dtype, "")
    if not (pure_values and ops_ok and a_dt_s and b_dt_s):
        return _fallback()

    m_b = bucket_dim(lead[-1], m_bins)
    n_b = bucket_dim(n_gemm, _NK_BINS) if bucket_nk else _realize_int(n_gemm)
    k_b = bucket_dim(A.shape[-1], _NK_BINS) if bucket_nk else _realize_int(A.shape[-1])
    l_b = (
        (bucket_dim(lead[0], _L_BINS) if bucket_nk else _realize_int(lead[0]))
        if len(lead) == 2
        else 0
    )
    c_dt_s = _DTYPE_TO_STR.get(C.dtype, "") if C is not None else ""
    c_nmaj = (True if C.stride(-1) == 1 else False) if C is not None else True
    eff_out_dt = out_dtype if out_dtype is not None else A.dtype
    if store_d:
        d_dt_val = (
            out["D"].dtype
            if (out and out.get("D") is not None)
            else (C.dtype if mod.mode == "packed_cd_b16x2" and C is not None else eff_out_dt)
        )
        d_dt_s = _DTYPE_TO_STR.get(d_dt_val, "")
        d_nmaj = (
            (True if out["D"].stride(-1) == 1 else False)
            if (out and out.get("D") is not None)
            else (c_nmaj if mod.mode == "packed_cd_b16x2" and C is not None else True)
        )
    else:
        d_dt_s = ""
        d_nmaj = True
    aux_dt_repr = repr(
        tuple(
            (
                n,
                _DTYPE_TO_STR.get(
                    out[n].dtype if (out and out.get(n) is not None) else eff_out_dt, ""
                ),
            )
            for n in active_outputs
        )
    )
    concat_repr = repr(tuple(concat_layout)) if concat_layout else ""
    sk_req = 0 if split_k is None else sk_resolved
    res_t = _resolve_config_flat(
        mod.semantic_digest,
        A.device.index or 0,
        l_b,
        m_b,
        n_b,
        k_b,
        a_dt_s,
        b_dt_s,
        c_dt_s,
        d_dt_s,
        aux_dt_repr,
        repr(tuple(active_outputs)),
        repr(tuple(active_sinks)),
        True if A.stride(-1) == 1 else False,
        True if B.stride(-1) == 1 else False,
        c_nmaj,
        d_nmaj,
        True if dynamic_scheduler else False,
        True,
        repr(op_specs),
        concat_repr,
        True if add_to_output else False,
        _realize_int(rounding_mode),
        sk_req,
        _realize_int(split_k_mode),
    )
    return _tuple_to_cfg(res_t[:-1]), int(res_t[-1])


def compile_call(
    mod,
    A,
    B,
    C,
    *,
    out,
    out_dtype,
    store_d,
    config,
    tuned,
    dynamic_scheduler=False,
    concat_layout=None,
    cu_seqlens_m=None,
    cu_seqlens_k=None,
    A_idx=None,
    batch_idx_permute=None,
    SFA=None,
    SFB=None,
    bs_format_a=None,
    bs_format_b=None,
    rounding_mode=RoundingMode.RN,
    operands,
    transform_a=None,
    transform_sf=None,
    transform_operands=None,
    add_to_output=False,
    m_bins=None,
    active_outputs=None,
    active_sinks=None,
    split_k: Optional[int] = 1,
    split_k_mode: int = SplitKMode.SERIAL,
):
    """Unified ``torch.compile`` path for all ``GemmMod`` objects: record one
    functional ``quack::gemm_epi_f`` call (allocation inside the op, so the
    graph gets a single node) and finalize reduces with traced ops. Caller-
    provided ``out=`` / partial / mutated-operand buffers cannot be graph-owned,
    so those take the mutating ``quack::gemm_epi`` form. Returns the same dict
    as eager.

    ``transform_a`` crosses by semantic digest (registry + optional import
    locator, like the epilogue itself); runtime operand tensors ride ``ins``
    under ``ta__<name>`` and the op body hands them back as
    ``transform_operands`` (rebuilding the bundle from the resolved config)."""
    if out_dtype is not None and out_dtype not in _DTYPE_TO_STR:
        raise TypeError(f"unsupported out_dtype under torch.compile: {out_dtype!r}")
    out_names = tuple(mod.outputs if active_outputs is None else active_outputs)
    all_active_sinks = tuple(mod.sinks if active_sinks is None else active_sinks)

    extra_by_name = {op.name: op for op in mod.extra_ops}
    all_ops_by_name = {**mod.ops, **extra_by_name}
    mut_op_names = tuple(
        k
        for k, v in operands.items()
        if isinstance(v, torch.Tensor)
        and k not in mod.sinks
        and getattr(all_ops_by_name.get(k), "is_mutated", False)
    )
    caller_sink_names = tuple(name for name in all_active_sinks if operands.get(name) is not None)
    scratch_sink_names = tuple(name for name in all_active_sinks if operands.get(name) is None)

    transform_meta = None
    n_override = None
    if transform_a is not None:
        n_override = transform_a.padded_n(B)  # None unless B is a repacked blob
        for k, v in (transform_operands or {}).items():
            assert isinstance(v, torch.Tensor), f"transform operand {k!r} must be a tensor"
        transform_meta = dict(
            digest=transform_a.semantic_digest,  # registered at construction
            locator=transform_a._module_locator(),
            owned=transform_a.owned_fmt is not None,
        )

    lead = mod._lead_shape(A, cu_seqlens_m, A_idx, cu_seqlens_k=cu_seqlens_k)
    n_gemm = B.shape[-1] if n_override is None else n_override
    cap = get_device_capacity(A.device)[0]
    num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
    caller_sink_map = {k: operands[k] for k in caller_sink_names}
    tuned_requested = bool(tuned)

    cfg: Optional[GemmConfig] = config
    if cfg is None and (all_active_sinks or (m_bins is not None and tuned)):
        # Partials are graph-allocated before the op runs (and m_bins pins
        # bucketed tuning at trace time), so fix the tiling here.
        cfg, split_k = resolve_bucketed_config(
            mod,
            A,
            B,
            C,
            out=out,
            out_dtype=out_dtype,
            store_d=store_d,
            tuned=tuned,
            dynamic_scheduler=dynamic_scheduler,
            concat_layout=concat_layout,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
            SFA=SFA,
            rounding_mode=rounding_mode,
            operands=operands,
            transform_a=transform_a,
            add_to_output=add_to_output,
            m_bins=m_bins,
            active_outputs=out_names,
            active_sinks=all_active_sinks,
            mut_op_names=mut_op_names,
            caller_sink_map=caller_sink_map,
            split_k=split_k,
            split_k_mode=split_k_mode,
            bucket_nk=True,
        )
        tuned = False

    if cfg is not None and all_active_sinks:
        cta_tm_chk = cta_tile_shape_m(cfg.tile_m, cfg.cluster_m, cap, SFA is not None, cfg.breuse)
        for sname in all_active_sinks:
            sop = mod.sinks[sname]
            if getattr(sop, "check_oob", True) is False:
                if getattr(sop, "folds_n", False):
                    torch._check(n_gemm % cfg.tile_n == 0)
                if getattr(sop, "folds_m", False):
                    torch._check(lead[-1] % cta_tm_chk == 0)

    caller_owned = bool(out) or bool(caller_sink_names) or bool(mut_op_names)
    c_aliases_d = bool(store_d and out and out.get("D") is not None and C is out.get("D"))

    raw_ins_names, raw_ins = [], []
    mut_set = set(mut_op_names) | set(caller_sink_names)
    for name, t in (
        ("A", A),
        ("B", B),
        ("C", None if c_aliases_d else C),
        ("cu_seqlens_m", cu_seqlens_m),
        ("cu_seqlens_k", cu_seqlens_k),
        ("A_idx", A_idx),
        ("batch_idx_permute", batch_idx_permute),
        ("SFA", SFA),
        ("SFB", SFB),
        ("transform_sf", transform_sf),
        *((f"ta__{k}", v) for k, v in (transform_operands or {}).items()),
        *(
            (f"op__{k}", v)
            for k, v in operands.items()
            if isinstance(v, torch.Tensor) and k not in mut_set
        ),
    ):
        if t is not None:
            raw_ins_names.append(name)
            raw_ins.append(t)
    ins_enc, e8m0_ins = _encode_tensors(raw_ins)

    const_ops = {}
    float_names = []
    float_scalars: list[float] = []
    int_names = []
    int_scalars: list[int] = []
    for k, v in operands.items():
        if isinstance(v, torch.Tensor) or k in mod.sinks:
            continue
        if isinstance(v, (bool, torch.SymBool)):
            const_ops[k] = True if v else False
            continue
        if isinstance(v, torch.SymInt):
            int_names.append(k)
            int_scalars.append(v)
            continue
        if isinstance(v, torch.SymFloat):
            float_names.append(k)
            float_scalars.append(v)
            continue
        op = all_ops_by_name.get(k)
        if v is None:
            const_ops[k] = None
        elif op is not None and op.is_inactive_value(v):
            const_ops[k] = getattr(op, "neutral", None)
        elif op is not None and op.host_arg_form(v) == "Const":
            const_ops[k] = _realize_int(v) if isinstance(v, numbers.Integral) else v
        elif isinstance(v, numbers.Integral) and (
            op is None or getattr(op, "dtype", None) == Int32
        ):
            int_names.append(k)
            int_scalars.append(v)
        elif isinstance(v, numbers.Real):
            float_names.append(k)
            float_scalars.append(float(v) if type(v) is int else v)
        else:
            const_ops[k] = v

    cta_tile_m = (
        cta_tile_shape_m(cfg.tile_m, cfg.cluster_m, cap, SFA is not None, cfg.breuse)
        if cfg is not None
        else None
    )

    split_k_meta = {}
    if getattr(mod, "supports_split_k", False):
        sk_meta_val = None if split_k is None else _realize_int(split_k)
        if sk_meta_val is not None and sk_meta_val < 1:
            raise ValueError(f"split_k must be >= 1 or None, got {split_k!r}")
        if (sk_meta_val is None or sk_meta_val > 1) and split_k_mode not in tuple(SplitKMode):
            raise ValueError(
                f"split_k_mode must be a SplitKMode (SERIAL, PARALLEL, or SEPARATE), "
                f"got {split_k_mode!r}"
            )
        split_k_meta = dict(
            split_k=sk_meta_val,
            split_k_mode=_realize_int(SplitKMode.SERIAL if sk_meta_val == 1 else split_k_mode),
        )

    def _make_meta(sink_names_t, mut_names_t, e8m0_outs_t, c_alias: bool) -> str:
        return repr(
            dict(
                ins_names=tuple(raw_ins_names),
                out_names=out_names,
                sink_names=sink_names_t,
                mut_op_names=mut_names_t,
                e8m0_ins=e8m0_ins,
                e8m0_outs=e8m0_outs_t,
                c_aliases_d=True if c_alias else False,
                store_d=True if store_d else False,
                tuned=True if tuned else False,
                dynamic_scheduler=True if dynamic_scheduler else False,
                concat_layout=None if concat_layout is None else tuple(concat_layout),
                config=None if cfg is None else _cfg_to_tuple(cfg),
                cap=_realize_int(cap),
                rounding_mode=_realize_int(rounding_mode),
                bs_format_a=bs_format_a,
                bs_format_b=bs_format_b,
                const_ops=const_ops,
                float_names=tuple(float_names),
                int_names=tuple(int_names),
                out_dtype=None if out_dtype is None else _DTYPE_TO_STR[out_dtype],
                locator=mod._module_locator(),
                transform=transform_meta,
                add_to_output=True if add_to_output else False,
                **split_k_meta,
            )
        )

    if caller_owned:
        out_dict = mod._alloc_outputs(
            out,
            A,
            B,
            C,
            store_d,
            out_dtype,
            cu_seqlens_m,
            A_idx,
            n_override=n_override,
            active_outputs=out_names,
            cu_seqlens_k=cu_seqlens_k,
        )
        partials = {}
        for name in scratch_sink_names:
            op = mod.sinks[name]
            shape = op.sink_alloc_shape(
                lead,
                n_gemm,
                cta_tile_m,
                cfg.tile_n,
                num_seqs=num_seqs if getattr(op, "folds_m", False) else None,
            )
            partials[name] = op.sink_alloc_buffer(shape, A.device)
        caller_sink_outs = {}
        for name in caller_sink_names:
            buf = operands[name]
            op = mod.sinks[name]
            alloc = getattr(op, "sink_alloc_shape", None)
            if tuned_requested and cfg is not None and alloc is not None:
                need = alloc(
                    lead,
                    n_gemm,
                    cta_tile_m,
                    cfg.tile_n,
                    num_seqs=num_seqs if getattr(op, "folds_m", False) else None,
                )
                buf = _sink_slice(buf, need)
            caller_sink_outs[name] = buf
        all_sink_order = scratch_sink_names + caller_sink_names
        raw_outs = []
        if store_d:
            raw_outs.append(out_dict["D"])
        raw_outs.extend(out_dict[name] for name in out_names)
        raw_outs.extend(
            partials[name] if name in partials else caller_sink_outs[name]
            for name in all_sink_order
        )
        raw_outs.extend(operands[name] for name in mut_op_names)
        outs_enc, e8m0_outs = _encode_tensors(raw_outs)
        meta = _make_meta(all_sink_order, mut_op_names, e8m0_outs, c_aliases_d)
        torch.ops.quack.gemm_epi(
            mod.semantic_digest, ins_enc, outs_enc, float_scalars, int_scalars, meta
        )
    else:
        meta = _make_meta(scratch_sink_names, (), (), False)
        outs_res = torch.ops.quack.gemm_epi_f(
            mod.semantic_digest, ins_enc, float_scalars, int_scalars, meta
        )
        i = 1 if store_d else 0
        out_dict = {"D": outs_res[0]} if store_d else {}
        for j, name in enumerate(out_names):
            out_dict[name] = outs_res[i + j]
        i += len(out_names)
        partials = {name: outs_res[i + j] for j, name in enumerate(scratch_sink_names)}

    result = dict(out_dict) if store_d else {k: v for k, v in out_dict.items() if k != "D"}
    for name, buf in partials.items():
        op = mod.sinks[name]
        finalize_varlen = getattr(op, "host_finalize_varlen", None)
        if cu_seqlens_m is not None and cta_tile_m is not None and finalize_varlen is not None:
            result[name] = finalize_varlen(buf, cu_seqlens_m, cta_tile_m)
        else:
            finalize = getattr(op, "host_finalize", None)
            result[name] = finalize(buf) if finalize is not None else buf
    return result
