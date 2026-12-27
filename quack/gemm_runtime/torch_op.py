# Copyright (c) 2026, Tri Dao.
"""The torch custom ops for all epilogue-GEMM objects.

* ``quack::gemm_epi(str digest, Tensor[] ins, Tensor(a!)[] outs, float[] float_scalars, int[] int_scalars, str meta)``
* ``quack::gemm_epi_f(str digest, Tensor[] ins, float[] float_scalars, int[] int_scalars, str meta) -> Tensor[]``
* ``quack::gemm_epi_n``: ``gemm_epi`` for plain calls, served by ``quack.dispatch`` (the
  kernel is chosen from the call's key at run time and launched natively; see
  ``_gemm_epi_n_resolve`` and ``docs/dispatch_design.md``).

Key invariants:
1. ``_parse_meta(meta)`` is ``@functools.lru_cache``d (~0.03 us vs ~150 us uncached).
2. ``gemm_epi_f`` invokes ``_gemm_epi_impl`` directly (no boxed custom-op re-dispatch).
3. All writable tensors (caller ``D``, caller ``aux``, caller sink partials,
   mutated extra_ops like ``postact_sf`` / ``rstd_out``, and ``C is D`` aliases)
   ride ``outs`` (``mutates_args``); E8M0 and packed FP4 travel as ``uint8`` on
   both ``ins`` and ``outs`` and restores on entry.
4. Runtime scalar immediates ride typed ``float_scalars`` / ``int_scalars`` lists
   so ``meta`` stays constant across scalar values and 64-bit integers preserve
   full precision. (Upstream PyTorch ATen ``custom_op`` unboxes Python ``SymFloat``
   to ``double`` at the C++ schema boundary; callers needing zero Dynamo guard
   recompiles across varying float scalars pass a 1-element CUDA ``Tensor``.)
5. With reduce sinks (their partials are graph-allocated and shaped by the config), and
   for calls ``quack::gemm_epi_n`` does not serve with explicit ``m_bins`` +
   ``tuned=True``, ``compile_call`` buckets dynamic ``M`` through configurable ``m_bins``
   via guarded ``<=`` checks and resolves the ``GemmConfig`` through a
   positional-primitive ``@torch._dynamo.assume_constant_result`` helper so both static
   and ``dynamic=True`` shapes get fused TorchInductor finalizers. A
   ``quack::gemm_epi_n`` call without sinks decides nothing at trace time: its M bucket
   is in the key and its config is resolved when the graph runs.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import numbers
from typing import Any, Optional

import torch
from cutlass import Int32
from torch.utils._python_dispatch import _disable_current_modes

from quack.autotuner import TuningUnavailable
from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_config import (
    GemmConfig,
    SplitKMode,
    _realize_int,
    bucket_dim,
    cta_tile_shape_m,
)
from quack.gemm_runtime.autotune import select_valid_config, slice_sinks
from quack.gemm_runtime.geometry import (
    alloc_outputs,
    alloc_sink,
    double_elem_ref_input,
    finalize_sink,
    output_shape,
)
from quack.gemm_runtime.host import BoundedPlanCache
from quack.dispatch.key import MAX_POLICY_INTS, MAX_SLOTS
from quack.dispatch.spec import policy_str
from quack.gemm_runtime.identity import MODS_BY_DIGEST
from quack.rounding import RoundingMode

# The traced graph already guards the device. Don't trace through the host query.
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


class _TunedConfigs(BoundedPlanCache):
    """Tuned configs, by call bucket. ``quack::gemm_epi_n`` caches launch decisions made
    from them, so forgetting these forgets those: a config is tuned again, not replayed."""

    def clear(self):
        super().clear()
        op = globals().get("_GEMM_EPI_N")
        if op is not None:
            op.clear()


_COMPILE_TUNE_CACHE = _TunedConfigs(maxsize=4096)
_GEMM_NATIVE_DTYPES = (torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)


def _synthetic_tensor(shape, dtype, device, last_contig=True):
    """A bucket changes extents, not the leading axis or 16-byte row alignment."""
    if not last_contig:
        shape = (*shape[:-2], shape[-1], shape[-2])
    width = shape[-1]
    align = 16 // dtype.itemsize
    pitch = -(-width // align) * align
    padded = (*shape[:-1], pitch)
    if dtype in (torch.float4_e2m1fn_x2, torch.uint8):
        # Every bit pattern is finite for packed FP4 and FP6.
        t = torch.randint(256, padded, device=device, dtype=torch.uint8).view(dtype)
    else:
        gen_dtype = torch.float32 if dtype.itemsize == 1 else dtype
        t = torch.randn(padded, device=device, dtype=gen_dtype).mul_(0.1).to(dtype)
    t = t[..., :width]
    return t if last_contig else t.mT


def _double_elem_shape(lead, m_syn, n_syn, n_major):
    return (*lead, 2 * n_syn) if n_major else (*lead[:-1], 2 * m_syn, n_syn)


def _build_synthetic_operands(
    mod,
    op_specs: tuple,
    m_syn: int,
    n_syn: int,
    vec_l: int,
    lead: tuple[int, ...],
    dev: torch.device,
) -> dict:
    """Materialize synthetic epilogue operands from ``op_specs`` (for bucketed
    trace-time autotuning)."""
    all_ops = {**mod.ops, **{o.name: o for o in mod.extra_ops}}
    epi_args: dict = {}

    for name, kind, dt_s, mode_s, ndim, ld in op_specs:
        if kind == "scalar":
            op_def = all_ops.get(name)
            if mode_s == "pointer":
                epi_args[name] = torch.ones(1, device=dev, dtype=getattr(torch, dt_s))
            elif mode_s == "immediate_int":
                val = 1
                if op_def is not None and op_def.is_inactive_value(val):
                    val = 2
                epi_args[name] = val
            else:
                val = 2.0
                if op_def is not None and op_def.is_inactive_value(val):
                    val = 3.0
                epi_args[name] = val
        elif kind == "row":
            shape = (n_syn,) if ndim == 1 else (vec_l, n_syn)
            epi_args[name] = _synthetic_tensor(shape, getattr(torch, dt_s), dev)
        elif kind == "col":
            shape = (m_syn,) if ndim == 1 else (vec_l, m_syn)
            epi_args[name] = _synthetic_tensor(shape, getattr(torch, dt_s), dev)
        elif kind == "tile":
            epi_args[name] = _synthetic_tensor((*lead, n_syn), getattr(torch, dt_s), dev, ld == -1)
        elif kind == "packed_tile":
            epi_args[name] = _synthetic_tensor(
                _double_elem_shape(lead, m_syn, n_syn, ld == -1),
                getattr(torch, dt_s),
                dev,
                ld == -1,
            )
    return epi_args


def _stated_layout(op, key):
    """The layout an epilogue op states for its tensor argument (``EpiOp.host_layout``),
    if the class that states it is the one that builds the fake tensor: a subclass that
    overrides either without the other has not said how its argument is laid out."""
    owner = lambda name: next(c for c in type(op).__mro__ if name in vars(c))
    return op.host_layout(key) if owner("host_layout") is owner("host_fake_arg") else None


def _gemm_launch_slots(plan) -> Optional[tuple]:
    """How a plan's epilogue and scheduler arguments are fed by a launcher that binds
    arguments without the Python host (``quack.dispatch``):
    ``(epi_slots, sched_static)``, or None for a plan such a launcher cannot serve.

    An epilogue slot is ``("const", value)``, ``("tensor", caller name, divisibility,
    leading dim)`` -- the layout the op states and the plan compiled that argument for
    -- or ``("float" | "int", caller name, default)``.
    """
    import cutlass
    from quack.epilogue.ops import Scalar
    from quack.gemm_runtime.host import _ops_by_name

    if (
        plan.alias_clone_pairs
        or plan.staged_split_k
        or plan.scheduler_uses_semaphore
        or plan.scheduler_static is None
        or plan.split_k != 1
        or plan.use_d_as_c
    ):
        return None

    def _to_plain_const(v: Any) -> Any:
        if v is None or isinstance(v, (bool, int, float)):
            return v
        inner = getattr(v, "value", None)
        return _to_plain_const(inner) if (inner is not None and inner is not v) else v

    ops_by_field = _ops_by_name(plan.gemm_cls)
    call_op_map = {name: (conv, key) for name, conv, key in plan.call_ops}
    epi_fields = plan.gemm_cls.EpilogueArguments._fields
    if plan.epi_static is not None:
        epi_slots = tuple(("const", _to_plain_const(v)) for v in plan.epi_static)
    else:
        slots = []
        for fname in epi_fields:
            if fname not in call_op_map:
                slots.append(("const", _to_plain_const(plan.arg_template[fname])))
                continue
            conv, op_key = call_op_map[fname]
            op_obj = ops_by_field.get(fname)
            if isinstance(op_obj, Scalar):
                # Only Scalar's built-in conversion is reproduced by a scalar slot.
                if type(op_obj).host_call_arg is not Scalar.host_call_arg:
                    return None
                mode, s_dt = op_obj._decode_host_key(op_key)
                if mode == "absent":
                    slots.append(("const", None))
                elif mode == "immediate":
                    is_int_dt = s_dt is not None and issubclass(s_dt, cutlass.Integer)
                    default_val = _to_plain_const(
                        getattr(op_obj, "neutral", 0 if is_int_dt else 0.0)
                    )
                    slots.append(("int" if is_int_dt else "float", fname, default_val))
                else:
                    return None
            elif conv is None and (layout := _stated_layout(op_obj, op_key)) is not None:
                slots.append(("tensor", fname, *layout))
            else:
                return None
        epi_slots = tuple(slots)

    sched_static = tuple(_to_plain_const(v) for v in plan.scheduler_static)
    if not all(v is None or isinstance(v, (bool, int, float)) for v in sched_static) or not all(
        s[0] != "const" or s[1] is None or isinstance(s[1], (bool, int, float)) for s in epi_slots
    ):
        return None
    return epi_slots, sched_static


@functools.lru_cache(maxsize=512)
def _parse_meta(meta: str) -> dict:
    return ast.literal_eval(meta)


def _encode_tensors(tensors):
    """Inductor's auto-functionalization does not handle these one-byte dtypes."""
    encoded, views = [], []
    for idx, t in enumerate(tensors):
        if t.dtype in (torch.float8_e8m0fnu, torch.float4_e2m1fn_x2):
            views.append((idx, _DTYPE_TO_STR[t.dtype]))
            t = t.view(torch.uint8)
        encoded.append(t)
    return encoded, tuple(views)


def _decode_tensors(tensors, views):
    if not views:
        return tensors
    out = list(tensors)
    for idx, dtype in views:
        out[idx] = out[idx].view(getattr(torch, dtype))
    return out


def _cfg_to_tuple(cfg: GemmConfig) -> tuple:
    # dynamic=True can symbolize even a closed-over config's integer fields.
    # They are static launch choices, and repr(meta) needs concrete Python values.
    fields = (getattr(cfg, name) for name in _CFG_FIELDS)
    return tuple(v if v is None or isinstance(v, bool) else _realize_int(v) for v in fields)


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
    aux_specs_repr: str,
    active_sink_repr: str,
    a_kmaj: bool,
    b_nmaj: bool,
    c_nmaj: bool,
    d_nmaj: bool,
    dyn_sched: bool,
    op_spec_repr: str,
    concat_repr: str = "",
    add_to_out: bool = False,
    rounding_i: int = 0,
    split_k_req: int = 1,
    split_k_mode_i: int = 0,
    bs_format_a=None,
    bs_format_b=None,
) -> Optional[tuple]:
    """Resolve (or L2-cold autotune on clean synthetic fixtures) a
    ``(GemmConfig, split_k)`` pair outside Dynamo / FakeTensorMode."""
    import warnings

    dev = torch.device("cuda", dev_idx)
    mod = MODS_BY_DIGEST.get(digest)
    active_sink_list = tuple(ast.literal_eval(active_sink_repr)) if active_sink_repr else ()
    if mod is None:
        return None
    fork_devs = list({dev.index or 0, torch.cuda.current_device()})
    with torch.no_grad(), _disable_current_modes(), torch.random.fork_rng(devices=fork_devs):
        try:
            a_dt = getattr(torch, a_dt_s)
            b_dt = getattr(torch, b_dt_s)
            d_dt = getattr(torch, d_dt_s) if d_dt_s else a_dt
            aux_specs = ast.literal_eval(aux_specs_repr)
            concat_layout = tuple(ast.literal_eval(concat_repr)) if concat_repr else None
            lead = (l_b, m_b) if l_b > 0 else (m_b,)
            b_lead = (l_b,) if l_b > 0 else ()

            def _mk(shape, dtype, last_contig):
                return _synthetic_tensor(shape, dtype, dev, last_contig)

            ka = kb = k_b
            sfa = sfb = None
            if bs_format_a is not None:
                from quack.gemm_runtime.geometry import scale_shape
                from quack.gemm_tvm_ffi_utils import resolve_blockscaled_formats

                fa, fb = resolve_blockscaled_formats(bs_format_a, bs_format_b)
                ka, kb = fa.storage_k(k_b), fb.storage_k(k_b)

                def unit_scales(rows):
                    shape = scale_shape((*b_lead, rows, k_b), fa.sf_vec_size, False)
                    one = 127 if fa.scale_dtype == torch.float8_e8m0fnu else 0x38
                    return torch.full(shape, one, device=dev, dtype=torch.uint8).view(
                        fa.scale_dtype
                    )

                sfa, sfb = unit_scales(m_b), unit_scales(n_b)
            A_syn = _mk((*lead, ka), a_dt, a_kmaj)
            B_syn = _mk((*b_lead, kb, n_b), b_dt, b_nmaj)
            C_syn = None
            if c_dt_s and not add_to_out:
                c_dt = getattr(torch, c_dt_s)
                c_shape = (
                    _double_elem_shape(lead, m_b, n_b, c_nmaj)
                    if getattr(mod.ops.get("c"), "elems_per_acc", 1) == 2
                    else (*lead, n_b)
                )
                C_syn = _mk(c_shape, c_dt, c_nmaj)
            if d_dt_s:
                d_shape = (
                    _double_elem_shape(lead, m_b, n_b, d_nmaj)
                    if mod.d_store_op.elems_per_acc == 2
                    else (*lead, n_b // 2 if d_dt == torch.float4_e2m1fn_x2 else n_b)
                )
                D_syn = _mk(d_shape, d_dt, d_nmaj)
            else:
                D_syn = None
            epi_args = {}
            for out_name, dtype_name, n_major in aux_specs:
                o_dt = getattr(torch, dtype_name)
                store = mod.output_ops[out_name]
                o_shape = (
                    _double_elem_shape(lead, m_b, n_b, n_major)
                    if store.elems_per_acc == 2
                    else (*lead, store.storage_n(n_b, o_dt))
                )
                epi_args[out_name] = _mk(o_shape, o_dt, n_major)

            op_specs = ast.literal_eval(op_spec_repr) if op_spec_repr else ()
            vec_l = l_b if l_b > 0 else 1
            epi_args.update(_build_synthetic_operands(mod, op_specs, m_b, n_b, vec_l, lead, dev))

            if C_syn is not None:
                epi_args["c"] = C_syn
            cfg_win, sk_win = mod._autotune_synthetic(
                A_syn,
                B_syn,
                D_syn,
                epi_args=epi_args,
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
                SFA=sfa,
                SFB=sfb,
                bs_format_a=bs_format_a,
                bs_format_b=bs_format_b,
            )
            return (*_cfg_to_tuple(cfg_win), int(sk_win))
        except (TuningUnavailable, torch.OutOfMemoryError, MemoryError) as exc:
            warnings.warn(
                f"quack: trace-time autotuning fell back to default config ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            # Only the caller has the real operand constraints for a fallback.
            return None


@torch._dynamo.assume_constant_result
def _resolve_config_flat(*key) -> Optional[tuple]:
    """The primitive arguments of a synthetic trial are its cache key."""
    cached = _COMPILE_TUNE_CACHE.get(key)
    if cached is not None:
        return cached
    cfg_t = _cold_resolve_config(*key)
    if cfg_t is not None:
        _COMPILE_TUNE_CACHE[key] = cfg_t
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
    m_bins: Optional[tuple] = None,
) -> None:
    m = _parse_meta(meta)
    mod = _resolve(digest, m["locator"])
    ins_dec = _decode_tensors(ins, m["in_views"])
    outs_dec = outs if outs_decoded else _decode_tensors(outs, m["out_views"])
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
    for name in m.get("op_aliases_d", ()):
        operands[name] = out["D"]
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
    from quack.cache.async_compile import wait_pool

    with wait_pool():
        if m_bins is not None and cfg is None and m["tuned"]:
            aux = {n: out[n] for n in m["out_names"]}
            cfg, extra_kw["split_k"] = _bucket_config(
                mod,
                m,
                named["A"],
                named["B"],
                C,
                out.get("D"),
                aux,
                operands,
                named.get("cu_seqlens_m"),
                m_bins,
            )
        if C is not None:
            operands["c"] = C
        mod(
            named["A"],
            named["B"],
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
    ins_dec = _decode_tensors(ins, m["in_views"])
    named = dict(zip(m["ins_names"], ins_dec))
    A, B, C = named["A"], named["B"], named.get("C")
    operands = {k[4:]: v for k, v in named.items() if k.startswith("op__")}
    if C is not None:
        operands["c"] = C
    cu, cu_k, A_idx = named.get("cu_seqlens_m"), named.get("cu_seqlens_k"), named.get("A_idx")
    dt = getattr(torch, m["out_dtype"]) if m.get("out_dtype") else None
    t = m.get("transform")
    n_ov = None
    if t is not None and t["owned"]:
        n_ov = _resolve(t["digest"], t["locator"], "transform").padded_n(B)
    shape = output_shape(A, B, cu, cu_k, A_idx, n_override=n_ov)
    out = alloc_outputs(mod, shape, A, None, m["store_d"], dt, m["out_names"], operands=operands)
    outs = ([out["D"]] if m["store_d"] else []) + [out[name] for name in m["out_names"]]
    if m["sink_names"]:
        cfg = _tuple_to_cfg(m["config"])
        lead, n = shape[:-1], shape[-1]
        cap = m.get("cap") or cfg.device_capacity
        cta_tile_m = cta_tile_shape_m(cfg.tile_m, cfg.cluster_m, cap, named.get("SFA") is not None)
        num_seqs = None if cu is None else cu.shape[0] - 1
        outs.extend(
            alloc_sink(mod.sinks[name], lead, n, cta_tile_m, cfg.tile_n, num_seqs, A.device)
            for name in m["sink_names"]
        )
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


def _classify_compile_operands(mod, operands, m_i, n_i):
    """Only reconstruct operands whose full geometry follows from their port."""
    from quack.epilogue.frontend import _KIND_TO_OP, _infer_kind
    from quack.epilogue.ops import TileLoad

    all_ops = {**mod.ops, **{o.name: o for o in mod.extra_ops}}
    specs = []
    for name, val in sorted(operands.items()):
        if val is None or name in mod.sinks:
            continue
        op = all_ops.get(name)
        if op is not None and op.is_inactive_value(val):
            continue
        if op is not None:
            # A custom load can have a tile port but a different physical
            # extent (e.g. a rotary table's width is head_dim, not N).
            if type(op) is not _KIND_TO_OP.get(op.fn_port):
                return False, ()
            kind = (
                "packed_tile" if isinstance(op, TileLoad) and op.elems_per_acc == 2 else op.fn_port
            )
        else:
            try:
                kind = _infer_kind(name, val, m_i, n_i)
            except ValueError:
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
        # TileLoad's leading dimension is part of both the tuning key and the
        # synthetic input. A column-major residual must not tune as row-major.
        ld = -2 if kind in ("tile", "packed_tile") and val.stride(-1) != 1 else -1
        specs.append((name, kind, dt_s, mode_s, ndim, ld))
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
    bs_format_a=None,
    bs_format_b=None,
    rounding_mode=RoundingMode.RN,
    operands=None,
    transform_a=None,
    transform_operands=None,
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
    shape = output_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx, n_override=n_override)
    lead, n_gemm = shape[:-1], shape[-1]
    num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
    sk_resolved = 1 if split_k is None else _realize_int(split_k)
    if sk_resolved < 1:
        raise ValueError(f"split_k must be >= 1 or None, got {split_k!r}")

    def _fallback() -> tuple[GemmConfig, int]:
        from quack.gemm_runtime.autotune import (
            active_sfd_flags,
            effective_split_k,
            has_packed_fp4_out,
        )

        sfd_fb, sfd_col_fb, sfd_min_tile_n = active_sfd_flags(
            mod, operands, mut_op_names=mut_op_names
        )
        packed_out_fb = out_dtype == torch.float4_e2m1fn_x2 or has_packed_fp4_out(
            (out or {}).values()
        )
        cap_fb = get_device_capacity(A.device)[0]
        cfg_fb = select_valid_config(
            mod,
            A.device,
            lead[-1],
            n_gemm,
            active_sinks,
            A=A,
            B=B,
            transform_a=transform_a,
            transform_operands=transform_operands,
            m_bins=m_bins,
            blockscaled=bs_format_a is not None,
            gather_A=A_idx is not None,
            varlen_m=cu_seqlens_m is not None,
            varlen_k=cu_seqlens_k is not None,
            packed_out=packed_out_fb,
            sfd=sfd_fb,
            sfd_col=sfd_col_fb,
            sfd_min_tile_n=sfd_min_tile_n,
            lead=lead,
            num_seqs=num_seqs,
            caller_sinks=caller_sink_map,
            operands=operands,
            allow_oversized_sinks=tuned,
            split_k=sk_resolved,
            allow_small_m_swap=not concat_layout,
            device_capacity=cap_fb,
        )
        eff_sk = effective_split_k(
            None if split_k is None else sk_resolved,
            cfg_fb,
            has_d=store_d,
            gather_A=A_idx is not None,
            rounding_mode=rounding_mode,
        )
        return cfg_fb, eff_sk

    if not tuned:
        return _fallback()
    from quack.dsl.dynamo_compat import in_strict_backward_trace

    if in_strict_backward_trace():
        return _fallback()

    pure_values = (
        cu_seqlens_m is None
        and cu_seqlens_k is None
        and A_idx is None
        and batch_idx_permute is None
        and transform_a is None
        and not mut_op_names
        and not caller_sink_map
        and all(getattr(mod.sinks[s], "check_oob", True) for s in active_sinks)
    )
    if not pure_values:
        return _fallback()
    ops_ok, op_specs = _classify_compile_operands(mod, operands, lead[-1], n_gemm)
    a_dt_s = _DTYPE_TO_STR.get(A.dtype, "")
    b_dt_s = _DTYPE_TO_STR.get(B.dtype, "")
    if not (ops_ok and a_dt_s and b_dt_s):
        return _fallback()

    m_b = bucket_dim(lead[-1], m_bins)
    n_b = bucket_dim(n_gemm, _NK_BINS) if bucket_nk else _realize_int(n_gemm)
    k = A.shape[-1]
    if bs_format_a is not None:
        from quack.blockscaled.operand import BlockScaledFormat

        # Bucket logical K before deriving the independent packed extents.
        k = BlockScaledFormat.from_name(bs_format_a).logical_k(k)
    k_b = bucket_dim(k, _NK_BINS) if bucket_nk else _realize_int(k)
    l_b = (
        (bucket_dim(lead[0], _L_BINS) if bucket_nk else _realize_int(lead[0]))
        if len(lead) == 2
        else 0
    )
    if concat_layout and m_b % 2:
        # An interleaved axis must have two equal halves. Don't change the
        # call's legality just because the user chose an odd bucket edge.
        return _fallback()
    # Synthetic extents must leave unpinned vector directions unambiguous.
    if (m_b == n_b or m_b == 1 or n_b == 1) and any(
        name not in mod.ops and kind in ("row", "col") for name, kind, *_ in op_specs
    ):
        return _fallback()
    c_dt_s = _DTYPE_TO_STR.get(C.dtype, "") if C is not None else ""
    c_nmaj = (True if C.stride(-1) == 1 else False) if C is not None else True
    d_double = getattr(getattr(mod, "d_store_op", None), "elems_per_acc", 1) == 2
    ref_in = (
        double_elem_ref_input(mod, {**operands, "c": C} if C is not None else operands)
        if d_double
        else None
    )
    ref_nmaj = (True if ref_in.stride(-1) == 1 else False) if ref_in is not None else True
    eff_out_dt = out_dtype if out_dtype is not None else A.dtype
    if store_d:
        d_dt_val = (
            out["D"].dtype
            if (out and out.get("D") is not None)
            else (ref_in.dtype if d_double and ref_in is not None else eff_out_dt)
        )
        d_dt_s = _DTYPE_TO_STR.get(d_dt_val, "")
        d_nmaj = (
            (True if out["D"].stride(-1) == 1 else False)
            if (out and out.get("D") is not None)
            else (ref_nmaj if d_double and ref_in is not None else True)
        )
    else:
        d_dt_s = ""
        d_nmaj = True
    aux_specs = []
    for name in active_outputs:
        buf = out.get(name) if out else None
        dtype_name = _DTYPE_TO_STR.get(buf.dtype if buf is not None else eff_out_dt)
        if dtype_name is None:
            return _fallback()
        n_major = True if buf is None or buf.stride(-1) == 1 else False
        aux_specs.append((name, dtype_name, n_major))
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
        repr(tuple(aux_specs)),
        repr(tuple(active_sinks)),
        True if A.stride(-1) == 1 else False,
        True if B.stride(-1) == 1 else False,
        c_nmaj,
        d_nmaj,
        True if dynamic_scheduler else False,
        repr(op_specs),
        concat_repr,
        True if add_to_output else False,
        _realize_int(rounding_mode),
        sk_req,
        _realize_int(split_k_mode),
        bs_format_a,
        bs_format_b,
    )
    if res_t is None:
        return _fallback()
    return _tuple_to_cfg(res_t[:-1]), int(res_t[-1])


# ---------------------------------------------------------------------------
# Native dispatch (quack.dispatch): the GEMM launch decision as a pure function of the
# call's key, evaluated at run time. ``compile_call`` only emits the op.
# ---------------------------------------------------------------------------


def _key_ld(t) -> Optional[int]:
    """Leading dim (-1 row-major, -2 col-major) of a ``TensorKey``, or None."""
    if t.ndim < 2:
        return -1 if (t.ndim == 0 or t.stride1(-1)) else None
    if t.stride1(-1):
        if not t.is_dynamic(-1) and t.size(-1) == 1 and t.stride1(-2):
            # (m, 1) with unit stride on dim -2: col-major iff m > 1.
            if t.is_dynamic(-2):
                return None
            return -2 if t.size(-2) > 1 else -1
        return -1
    return -2 if t.stride1(-2) else None


def _key_stand_in(t, m: int, dev: torch.device) -> torch.Tensor:
    """A tensor with a ``TensorKey``'s dtype and shape (every dynamic dim read as ``m``)
    whose strides are 1 exactly where the key's are and 0 elsewhere. Planning reads
    metadata only -- extents, and which dims have unit stride -- so it classifies the
    stand-in's layout as it would the real tensor's, at the cost of a line of memory."""
    shape = [m if t.is_dynamic(d) else t.size(d) for d in range(t.ndim)]
    strides = [int(t.stride1(d)) for d in range(t.ndim)]
    line = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    return torch.empty(line, device=dev, dtype=t.dtype).as_strided(shape, strides)


def _sink_m_dims(sop) -> Optional[tuple]:
    """The dims (negative indices) of a sink's buffer that are M itself, or None when the
    sink ties M down otherwise -- per-M-tile partials, ``check_oob=False`` over M, or a
    sink that does not say -- so that it can only be validated against an exact M."""
    if getattr(sop, "folds_m", False) and getattr(sop, "check_oob", True) is False:
        return None
    return sop.sink_m_dims()


def _dyn_m_bins(dyn: str) -> tuple:
    """M's bin edges from a call's dim policies: every record is M's, and no record (or a
    FREE one) means no bucketing."""
    from quack.dispatch.key import parse_policies

    recs = parse_policies(dyn)
    return recs[0][2] if recs else ()


def _bucket_config(mod, m, A, B, C, D, epi_out, operands, cu, m_bins) -> tuple:
    """``(config, split_k)`` of a tuned ``quack::gemm_epi_n`` call without a config: tuned
    once per M bucket (N and K exact). resolve() asks with stand-ins and the body with
    the real tensors; both get the same answer from the tuned-config cache."""
    return resolve_bucketed_config(
        mod,
        A,
        B,
        C,
        out=epi_out if D is None else {"D": D, **epi_out},
        store_d=m["store_d"],
        tuned=True,
        dynamic_scheduler=bool(m.get("dynamic_scheduler", False)),
        cu_seqlens_m=cu,
        operands=operands,
        m_bins=m.get("bs_bins", m_bins),
        bs_format_a=m["bs_format_a"],
        bs_format_b=m["bs_format_b"],
        active_outputs=tuple(m["out_names"]),
        split_k=m.get("split_k", 1),
        split_k_mode=m.get("split_k_mode", SplitKMode.SERIAL),
        bucket_nk=False,
    )


_NATIVE_INS = ("A", "B", "C", "cu_seqlens_m", "SFA", "SFB")  # besides the epilogue operands (op__*)


def _gemm_epi_n_resolve(k):
    """Launch recipe for a GEMM call from its key (see ``quack.dispatch``).

    The key is turned into stand-in tensors of the call's shape and layout and the mod's
    own planner runs on them, so the call is validated as eager validates it. Checked
    here is what planning cannot see: aliasing, the layout contract of every bound
    tensor, and that the only dynamic extent is M. Everything else is BODY: the
    ordinary Python GEMM (``_gemm_epi_impl``), which also reports errors.
    """
    from quack.dispatch import BODY, Launch, arg as op_arg, scalar as op_scalar

    m = _parse_meta(k.meta)
    mod = _resolve(k.digest, m["locator"])
    build_plan = getattr(mod, "plan", None)
    out_names, sink_names = tuple(m["out_names"]), tuple(m["sink_names"])
    outs_order = (*(("D",) if m["store_d"] else ()), *out_names, *sink_names)
    if (
        build_plan is None
        or mod.mode != "element"
        or getattr(mod, "has_double_elems", False)
        or len(k.outs) != len(outs_order)
        or any(n not in _NATIVE_INS and not n.startswith("op__") for n in m["ins_names"])
        or m["out_views"]
        or m["mut_op_names"]
        or m["c_aliases_d"]
        or m.get("op_aliases_d")
        or m["concat_layout"]
        or m["transform"]
        or m["add_to_output"]
        or m["rounding_mode"] != int(RoundingMode.RN)
    ):
        return BODY
    ins = dict(zip(m["ins_names"], k.ins))
    outs = dict(zip(outs_order, k.outs))
    ins_idx = {n: i for i, n in enumerate(ins)}
    A, B, C, cu, D = ins["A"], ins["B"], ins.get("C"), ins.get("cu_seqlens_m"), outs.get("D")
    blockscaled = "SFA" in ins
    views = {m["ins_names"][i]: getattr(torch, dt) for i, dt in m["in_views"]}
    if views and (not blockscaled or not views.keys() <= {"A", "B", "SFA", "SFB"}):
        return BODY
    operands = {n[4:]: t for n, t in ins.items() if n.startswith("op__")}
    epi_outs = {n: outs[n] for n in (*out_names, *sink_names)}
    tensors = (*k.ins, *k.outs)
    varlen, batched = cu is not None, A.ndim == 3
    lds = {id(t): _key_ld(t) for t in (A, B, C, D) if t is not None}

    # Layout and aliasing: an output may share storage with nothing, and each of A, B, C
    # and D is row- or column-major with 16-byte aligned lines (epilogue tensors are
    # checked against their slots below).
    core = [t for t in (A, B, C, D) if t is not None]
    if (
        any(t.empty for t in tensors)
        or any(t.alias is not None for t in k.outs)
        or any(
            lds[id(t)] is None or not t.fits(max(1, 16 // t.dtype.itemsize), lds[id(t)])
            for t in core
        )
        or (not blockscaled and (A.dtype not in _GEMM_NATIVE_DTYPES or B.dtype != A.dtype))
        or (C is not None and C.dtype not in _GEMM_NATIVE_DTYPES)
        or any(
            t.dtype not in _DTYPE_TO_STR or t.dtype == torch.float4_e2m1fn_x2
            for t in (*k.outs, *operands.values())
        )
    ):
        return BODY

    # Extents: only M -- A's row dim, and the dims equal to it -- may be dynamic.
    m_dyn = A.is_dynamic(-2)
    if any(
        t.is_dynamic(d) and not (m_dyn and t is not B and t is not cu and t.same_size(d, A, -2))
        for t in tensors
        for d in range(t.ndim)
    ) or any(A.is_dynamic(d) for d in range(A.ndim) if d != A.ndim - 2):
        return BODY
    if varlen:
        if (A.ndim, B.ndim, cu.ndim) != (2, 3, 1) or cu.dtype != torch.int32:
            return BODY
        if cu.size(0) != B.size(0) + 1 or not cu.fits(1, 0):
            return BODY  # the body rejects a wrong count (B is indexed by sequence) or stride
        if lds[id(A)] != -1 or (D is not None and lds[id(D)] != -1):
            return BODY
    elif A.ndim not in (2, 3) or B.ndim != A.ndim or (batched and A.size(0) != B.size(0)):
        return BODY
    if not blockscaled and not A.same_size(-1, B, -2):
        return BODY
    if any(
        t.ndim != A.ndim
        or not t.same_size(-2, A, -2)
        or not t.same_size(-1, B, -1)
        or (batched and not t.same_size(0, A, 0))
        for t in (C, D)
        if t is not None
    ):
        return BODY
    if m_dyn and any(_sink_m_dims(mod.sinks[n]) is None for n in sink_names):
        return BODY  # this sink's geometry is tied to M: only an exact M can be validated

    dev = torch.device("cuda", A.device)
    cap = get_device_capacity(dev)[0]
    cfg = _tuple_to_cfg(m["config"]) if m["config"] is not None else None
    if cap < 9 or (cfg is None and sink_names):  # partials are shaped by the config
        return BODY
    bs_args = {}
    if blockscaled:
        # The planner checks logical K, scale extents and batch counts. Only
        # the key can prove the live tensor addresses and strides. Contiguity
        # proves the fixed inner atom and 512-byte pitch; sliced SF uses BODY.
        if m_dyn or "SFB" not in ins or cap not in (10, 11, 12):
            return BODY
        from quack.gemm_tvm_ffi_utils import resolve_blockscaled_formats

        fa, fb = resolve_blockscaled_formats(m["bs_format_a"], m["bs_format_b"])
        both_fp4 = fa.elem_bits == fb.elem_bits == 4
        for name, fmt, ld in (("A", fa, -1), ("B", fb, -2)):
            q, sf = ins[name], ins["SF" + name]
            if (
                views.get(name, q.dtype) != fmt.qdata_dtype
                or views.get("SF" + name, sf.dtype) != fmt.scale_dtype
                or sf.ndim not in (5, 6)
                or not sf.contiguous
                or sf.align < 16
                or any(sf.is_dynamic(d) for d in range(sf.ndim))
            ):
                return BODY
            if fmt.is_packed and (lds[id(q)] != ld or not q.fits(16 if both_fp4 else 32, ld)):
                return BODY
        if (fa.is_packed or fb.is_packed) and fa.logical_k(A.size(-1)) % (32 if both_fp4 else 128):
            return BODY
        bs_args = dict(bs_format_a=fa.name, bs_format_b=fb.name)
    dyn_sched = bool(m.get("dynamic_scheduler", False))
    const_ops, float_names, int_names = m["const_ops"], m["float_names"], m["int_names"]
    all_ops = {**mod.ops, **{o.name: o for o in mod.extra_ops}}

    def stand_ins(m_syn: int):
        """The call with each tensor replaced by its stand-in (M read as ``m_syn``) and
        each launch-time scalar by a value that keeps its op active."""
        mk = lambda t: None if t is None else _key_stand_in(t, m_syn, dev)
        epi = {n: v for n, v in const_ops.items() if v is not None}
        epi.update({n: mk(t) for n, t in operands.items()})
        for names, v in ((float_names, 2.0), (int_names, 1)):
            for n in names:
                inactive = n in all_ops and all_ops[n].is_inactive_value(v)
                epi[n] = v + 1 if inactive else v
        cu_s = None
        if varlen:
            cu_s = torch.linspace(0, m_syn, cu.size(0), device=dev).to(torch.int32)
        a, b = mk(A), mk(B)
        if blockscaled:
            a, b = a.view(fa.qdata_dtype), b.view(fb.qdata_dtype)
        return a, b, mk(C), mk(D), cu_s, epi, {n: mk(t) for n, t in epi_outs.items()}

    with torch.no_grad(), _disable_current_modes(), torch.cuda.device(dev):
        if cfg is None:
            # Policy is a function of M's class: evaluate it at the class representative.
            A_s, B_s, C_s, D_s, cu_s, epi, epi_out = stand_ins(A.rep(-2))
            if m["tuned"]:
                cfg, eff_sk = _bucket_config(
                    mod, m, A_s, B_s, C_s, D_s, epi_out, epi, cu_s, _dyn_m_bins(k.dyn)
                )
                if eff_sk != 1:
                    return BODY
            else:
                lead = output_shape(A_s, B_s, cu_s)[:-1]
                cfg = select_valid_config(
                    mod,
                    dev,
                    lead[-1],
                    B_s.shape[-1],
                    A=A_s,
                    B=B_s,
                    varlen_m=varlen,
                    blockscaled=blockscaled,
                    lead=lead,
                    num_seqs=cu.size(0) - 1 if varlen else None,
                    operands=epi,
                    device_capacity=cap,
                    pure_linear=C_s is None
                    and epi.get("bias") is None
                    and epi.get("col_bias") is None,
                )
        split_k = m.get("split_k", 1)
        if (cfg.split_k if split_k is None else split_k) != 1 or (cfg.swap_ab and varlen):
            return BODY
        if cfg.dynamic(dyn_sched) and cap <= 9:
            return BODY

        # Plan the stand-in call. A dynamic M is planned at a size no exact extent of the
        # call equals, so that a dim which should have been M cannot pass for it.
        if m_dyn:
            m_plan = A.rep(-2) if m["config"] is None else max(256, cfg.tile_m * cfg.cluster_m)
            exact = {t.size(d) for t in tensors for d in range(t.ndim) if not t.is_dynamic(d)}
            while m_plan in exact:
                m_plan += 1
        else:
            m_plan = A.size(-2)
        A_s, B_s, C_s, D_s, cu_s, epi, epi_out = stand_ins(m_plan)
        try:
            tile_outs = {name: epi_out[name] for name in out_names}
            if D_s is not None:
                tile_outs["D"] = D_s
            if blockscaled:
                for name in ("SFA", "SFB"):
                    sf = ins[name]
                    # Planning reads only shape and the inner atom strides.
                    shape = tuple(sf.size(d) for d in range(sf.ndim))
                    atom = torch.empty((32, 4, 4), dtype=fa.scale_dtype, device=dev)
                    bs_args[name] = atom.expand(shape)
            if C_s is not None:
                epi["c"] = C_s
            plan = build_plan(
                A_s,
                B_s,
                out=tile_outs,
                config=cfg,
                split_k=1,
                cu_seqlens_m=cu_s,
                dynamic_scheduler=dyn_sched,
                **bs_args,
                **epi,
                **{name: epi_out[name] for name in sink_names},
            ).gemm_plan
        except ValueError:
            return BODY  # not a valid call: the body reports it, with the real tensors
    epi_keys = {**operands, **epi_outs}
    if C is not None:
        epi_keys["c"] = C
    slots = _gemm_launch_slots(plan)
    if slots is None:
        return BODY
    epi_slots, sched_static = slots

    bound = {n: op_arg("ins", ins_idx["op__" + n]) for n in operands}
    if C is not None:
        bound["c"] = op_arg("ins", ins_idx["C"])
    bound.update({n: op_arg("outs", j) for j, n in enumerate(outs_order) if n != "D"})
    epi_args = []
    for slot in epi_slots:
        kind, name = slot[0], slot[1]
        if kind == "const":
            epi_args.append(name)
        elif kind == "tensor":
            if name in bound and not epi_keys[name].fits(slot[2], slot[3]):
                return BODY
            epi_args.append(bound.get(name))
        else:
            # A launch-time scalar travels in the list its *value* chose; the kernel's
            # parameter type is the slot's.
            want = float if kind == "float" else int
            if name in float_names:
                cast = None if want is float else want
                epi_args.append(op_scalar("float_scalars", float_names.index(name), cast))
            elif name in int_names:
                cast = None if want is int else want
                epi_args.append(op_scalar("int_scalars", int_names.index(name), cast))
            elif const_ops.get(name) is not None:
                epi_args.append(want(const_ops[name]))
            elif slot[2] is not None:
                epi_args.append(want(slot[2]))
            else:
                return BODY

    def bind(name):
        return op_arg("ins", ins_idx[name], views.get(name)) if name in ins else None

    a_b, b_b = bind("A"), bind("B")
    return Launch(
        plan.compiled_fn,
        (
            b_b if cfg.swap_ab else a_b,
            a_b if cfg.swap_ab else b_b,
            op_arg("outs", 0) if D is not None else None,
            tuple(epi_args),
            tuple(sched_static),
            (op_arg("ins", ins_idx["cu_seqlens_m"]), None, None) if varlen else None,
            bind("SFB" if cfg.swap_ab else "SFA"),
            bind("SFA" if cfg.swap_ab else "SFB"),
        ),
    )


def _gemm_epi_n_body(digest, ins, outs, float_scalars, int_scalars, meta, dyn):
    """Body of ``quack::gemm_epi_n`` (``quack::gemm_epi`` plus per-call dim policies): the
    ordinary Python GEMM, which also reports unsupported layouts (e.g. a base pointer
    that is not 16-byte aligned) as eager does. A tuned call is tuned per M bucket here
    too, as in resolve(), not per exact shape."""
    _gemm_epi_impl(digest, ins, outs, float_scalars, int_scalars, meta, m_bins=_dyn_m_bins(dyn))


def _register_gemm_epi_n():
    from quack.dispatch import Dispatch
    from quack.dispatch.runtime import DispatchOp

    return DispatchOp(
        "quack::gemm_epi_n",
        "(str digest, Tensor[] ins, Tensor(a2!)[] outs, float[] float_scalars, "
        "SymInt[] int_scalars, str meta, str dyn) -> ()",
        Dispatch(
            _gemm_epi_n_resolve,
            pass_scalars=("float_scalars", "int_scalars"),
            policy_arg="dyn",
        ),
        _gemm_epi_n_body,
    )


_GEMM_EPI_N = _register_gemm_epi_n()


def _gemm_native_ports(
    mod,
    A,
    B,
    C,
    *,
    cu_seqlens_m,
    SFA,
    SFB,
    operands,
    all_ops_by_name,
    lead,
    n_gemm,
    split_k,
    dynamic_scheduler,
) -> Optional[dict]:
    """The port ("row" / "col" / "tile") of each tensor operand of a call that
    ``quack::gemm_epi_n`` serves, or None when it does not serve the call.

    Reads only static call structure (ranks, dtypes, which operands exist, what they
    mean) -- never strides or pointers, which the key captures at run time.
    """
    if getattr(mod, "plan", None) is None:
        return None
    varlen = cu_seqlens_m is not None
    if (
        mod.mode != "element"
        or getattr(mod, "has_double_elems", False)
        or (SFA is None and (A.dtype not in _GEMM_NATIVE_DTYPES or B.dtype != A.dtype))
    ):
        return None
    if (A.ndim, B.ndim) not in (((2, 3),) if varlen else ((2, 2), (3, 3))):
        return None
    if C is not None and C.ndim != A.ndim:
        return None
    # split_k=None defers to the config, which resolve() reads.
    if (split_k is not None and (type(split_k) is not int or split_k != 1)) or type(
        dynamic_scheduler
    ) is not bool:
        return None
    tensors = {k: v for k, v in operands.items() if isinstance(v, torch.Tensor)}
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (A, B, C, SFA, SFB, *tensors.values()) if t is not None
    ):
        return None  # keep the functional op's autograd error
    ports = {}
    for name, v in tensors.items():
        if name in mod.sinks:
            continue
        op_def = all_ops_by_name.get(name)
        if op_def is not None:
            port = op_def.fn_port
        else:
            from quack.epilogue.frontend import _infer_kind

            try:
                port = _infer_kind(name, v, lead[-1], n_gemm, varlen)
            except Exception:
                return None
        if port not in ("row", "col", "tile") or v.dtype not in _DTYPE_TO_STR:
            return None
        ports[name] = port
    return ports


def _gemm_dim_policies(mod, ports, ins_names, n_tile_outs, sink_names, m_policy):
    """The per-call dim policies of a natively served call (the op's ``dyn`` argument):
    ``m_policy`` on every dim that is M, across the tensor slots ``ins`` then ``outs``.
    Empty -- M stays exact -- for no policy, or when a sink or validator ties M down."""
    # A validator may depend on the actual M (M % 64, say), not just on which operands
    # share it: unless it says it only compares shapes (ops.shape_only), it is never run
    # at a stand-in M.
    for op in (*mod.ops.values(), *mod.extra_ops, *(mod.sinks[n] for n in sink_names)):
        validate = getattr(type(op), "host_validate", None)
        if validate is not None and not getattr(validate, "shape_only", False):
            return ""
    m_dims = []
    for n in ins_names:
        port = ports.get(n[4:]) if n.startswith("op__") else None
        m_dims.append((-2,) if n in ("A", "C") or port == "tile" else (-1,) * (port == "col"))
    m_dims += [(-2,)] * n_tile_outs  # D and the aux outputs are (..., M, n)
    m_dims += [_sink_m_dims(mod.sinks[n]) for n in sink_names]
    if m_policy is None or None in m_dims:
        return ""
    masks: dict = {}
    for slot, dims in enumerate(m_dims):
        for d in dims:
            masks[d] = masks.get(d, 0) | (1 << slot)
    return policy_str(*((mask, d, m_policy) for d, mask in sorted(masks.items())))


def _gemm_m_policy(config, m_bins) -> Optional[tuple]:
    """How M enters the key of a natively served GEMM call: FREE (``()``) when the config
    is given, since then no decision depends on M; otherwise bucketed by ``m_bins`` (the
    default bins when unset), or exact (``None``) for empty bins."""
    if config is not None:
        return ()
    from quack.gemm_config import _validate_m_bins, get_default_m_bins

    return (get_default_m_bins() if m_bins is None else _validate_m_bins(m_bins)) or None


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
            locator=transform_a._module_locator_const(),
            owned=transform_a.owned_fmt is not None,
        )

    shape = output_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx, n_override=n_override)
    lead, n_gemm = shape[:-1], shape[-1]
    cap = get_device_capacity(A.device)[0]
    num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
    caller_sink_map = {k: operands[k] for k in caller_sink_names}
    slice_caller_sinks = tuned and config is None

    d_buf = out.get("D") if (store_d and out) else None
    c_aliases_d = bool(d_buf is not None and C is d_buf)
    op_aliases_d = tuple(k for k, v in operands.items() if d_buf is not None and v is d_buf)
    # A plain call: what the launchers that bind arguments without the Python host serve.
    plain = (
        not concat_layout
        and transform_a is None
        and (SFA is None) == (SFB is None)
        and cu_seqlens_k is None
        and A_idx is None
        and batch_idx_permute is None
        and not add_to_output
        and not c_aliases_d
        and not op_aliases_d
        and not mut_op_names
        and int(rounding_mode) == int(RoundingMode.RN)
    )
    native_ports = (
        _gemm_native_ports(
            mod,
            A,
            B,
            C,
            cu_seqlens_m=cu_seqlens_m,
            SFA=SFA,
            SFB=SFB,
            operands=operands,
            all_ops_by_name=all_ops_by_name,
            lead=lead,
            n_gemm=n_gemm,
            split_k=split_k,
            dynamic_scheduler=dynamic_scheduler,
        )
        if plain
        else None
    )
    # M's policy is recorded once per dim that is M (at most two: -1 and -2).
    # Stay on the ordinary ops when the bins or slot masks cannot be encoded.
    m_policy = _gemm_m_policy(config, m_bins) or ()
    n_core = 2 + (C is not None) + (cu_seqlens_m is not None) + 2 * (SFA is not None)
    n_out = store_d + len(out_names) + len(all_active_sinks)
    # A synthetic M cannot stand in for the actual sequence lengths when tuning.
    # Without a graph-pinned config, let the ordinary op tune on the real inputs.
    tune_live = tuned and config is None and not all_active_sinks and m_bins is None
    native = (
        native_ports is not None
        and not (cu_seqlens_m is not None and tune_live)
        and n_core + len(native_ports) + n_out <= MAX_SLOTS
        and 2 * (3 + len(m_policy)) <= MAX_POLICY_INTS
        and (not m_policy or m_policy[-1] < 1 << 62)
    )

    cfg: Optional[GemmConfig] = config
    if cfg is None and (all_active_sinks or (not native and m_bins is not None and tuned)):
        # Partials are graph-allocated before the op runs (and, off the native path,
        # m_bins pins bucketed tuning at trace time), so fix the tiling here.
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
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
            rounding_mode=rounding_mode,
            operands=operands,
            transform_a=transform_a,
            transform_operands=transform_operands,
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
        cta_tm_chk = cta_tile_shape_m(cfg.tile_m, cfg.cluster_m, cap, SFA is not None)
        for sname in all_active_sinks:
            sop = mod.sinks[sname]
            if getattr(sop, "check_oob", True) is False:
                if getattr(sop, "folds_n", False):
                    torch._check(n_gemm % cfg.tile_n == 0)
                if getattr(sop, "folds_m", False):
                    torch._check(lead[-1] % cta_tm_chk == 0)

    caller_owned = bool(out) or bool(caller_sink_names) or bool(mut_op_names)
    cta_tile_m = (
        cta_tile_shape_m(cfg.tile_m, cfg.cluster_m, cap, SFA is not None)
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

    raw_ins_names, raw_ins = [], []
    mut_set = set(mut_op_names) | set(caller_sink_names) | set(op_aliases_d)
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
    ins_enc, in_views = _encode_tensors(raw_ins)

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
        elif op is not None and op.host_static_arg(v) is not None:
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

    def _make_meta(sink_names_t, mut_names_t, out_views_t, c_alias: bool) -> str:
        return repr(
            dict(
                ins_names=tuple(raw_ins_names),
                out_names=out_names,
                sink_names=sink_names_t,
                mut_op_names=mut_names_t,
                in_views=in_views,
                out_views=out_views_t,
                c_aliases_d=True if c_alias else False,
                **({"op_aliases_d": op_aliases_d} if op_aliases_d else {}),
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
                locator=mod._module_locator_const(),
                transform=transform_meta,
                add_to_output=True if add_to_output else False,
                **({"bs_bins": m_policy} if SFA is not None and native else {}),
                **split_k_meta,
            )
        )

    if caller_owned or native:
        alloc_ops = {**operands, "c": C} if C is not None else operands
        out_dict = alloc_outputs(
            mod, shape, A, out, store_d, out_dtype, out_names, operands=alloc_ops
        )
        partials = {
            name: alloc_sink(
                mod.sinks[name], lead, n_gemm, cta_tile_m, cfg.tile_n, num_seqs, A.device
            )
            for name in scratch_sink_names
        }
        caller_sink_outs = caller_sink_map
        if caller_sink_map and slice_caller_sinks:
            caller_sink_outs = slice_sinks(
                mod, caller_sink_map, lead, n_gemm, cta_tile_m, cfg.tile_n, num_seqs
            )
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
        outs_enc, out_views = _encode_tensors(raw_outs)
        meta = _make_meta(all_sink_order, mut_op_names, out_views, c_aliases_d)
        if native:
            dyn = _gemm_dim_policies(
                mod,
                native_ports,
                raw_ins_names,
                len(raw_outs) - len(all_sink_order),
                all_sink_order,
                # SFA has ceil(M / 128) rows: validate at exact M, tune by bucket.
                None if SFA is not None else _gemm_m_policy(cfg, m_bins),
            )
            _GEMM_EPI_N(
                mod.semantic_digest, ins_enc, outs_enc, float_scalars, int_scalars, meta, dyn
            )
        else:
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
        result[name] = finalize_sink(mod.sinks[name], buf, cu_seqlens_m, cta_tile_m)
    return result
