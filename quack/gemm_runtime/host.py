# Copyright (c) 2026, Han Guo, Tri Dao.
"""Generic host-side plan/compile/launch layer for GEMM variants.

See ``docs/gemm_interface_design.md`` for the end-to-end GEMM interface and
host runtime architecture.

The per-variant host plumbing (fake-tensor construction, jit_cache'd compile
wrapper, plan NamedTuple + cache key + build/run pair) used to be ~400
near-identical lines per variant file. This module replaces it with one
generic implementation driven by the variant's EpiOp schema:

* each EpiOp describes its own host argument via ``host_arg_key`` (torch value
  -> picklable descriptor), ``host_fake_arg`` (descriptor -> fake trace-time
  tensor/scalar), and ``host_call_arg`` (torch value -> runtime argument);
* the kernel class is a compile-function argument: a class written in a
  module as itself, a class an EpiMod minted as ``(epi_mod, mint_key)``,
  minted again wherever the compile runs (a dynamic class exists only in the
  process that made it). Mods are passed as themselves; the jit cache keys
  on their ``semantic_digest`` and ships them to async workers by value.
"""

from __future__ import annotations

import threading
from typing import NamedTuple, Optional

import torch
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32

from quack.cache import jit_cache
from quack.cache.jit import _check_device
from quack.compile_utils import div_for_dtype, make_fake_tensor
from quack.cute_dsl_utils import (
    get_compile_target_capacity,
    get_max_active_clusters,
    torch2cute_dtype_map,
)
from quack.gemm_config import SplitKMode, cta_tile_shape_m
from quack.epilogue.ops import EpiOp, TileLoad, TileStore, VecLoad
from quack.rounding import RoundingMode
from quack.split_k_reduce import split_k_reduce
from quack.gemm_tvm_ffi_utils import (
    compile_gemm_kernel,
    fake_batched,
    launch_gemm,
    make_fake_gemm_tensors,
    make_fake_scheduler_args,
    make_fake_sf_tensor,
    make_fake_varlen_args,
    make_scheduler_args,
    make_varlen_args,
    plan_scheduler_args,
)


class BoundedPlanCache(dict):
    """Fast plan cache: lock-free C-level ``dict.get`` on warm hits, locked FIFO
    eviction on cold inserts so dynamic/varlen shapes stay memory-bounded.

    Entries hold metadata only (no tensors or GPU resources, ~1–2 KB each,
    sharing ``compiled_fn`` with ``@jit_cache``), so ``maxsize=32768`` (matching
    cuBLASLt's heuristic cache capacity) caps worst-case host RAM at ~32–64 MB
    while giving ample headroom for MoE training and dynamic-batch serving.
    """

    def __init__(self, maxsize: int = 32768):
        super().__init__()
        self.maxsize = maxsize
        self._lock = threading.Lock()

    def __setitem__(self, key, value):
        with self._lock:
            if key not in self and len(self) >= self.maxsize:
                self.pop(next(iter(self)), None)
            super().__setitem__(key, value)


class FakeArgCtx(NamedTuple):
    """Shared symbolic dims + flags handed to EpiOp.host_fake_arg.

    ``swapped`` (swap-at-trace): m/n are KERNEL dims (m = caller n); tile-
    shaped args cross the boundary caller-oriented, i.e. (l, n, m) in kernel
    labels, and are transposed at trace time (GemmBase.cd_transposed)."""

    m: object
    n: object
    k: object
    l: object  # noqa: E741
    batched: bool
    varlen_m: bool
    swapped: bool = False


def _ops_by_name(GemmCls):
    return {op.name: op for op in GemmCls._epi_ops}


def _split_k_geometry(
    D,
    tile_M,
    tile_N,
    cluster_M,
    cluster_N,
    device_capacity_major,
    blockscaled,
    d_transposed,
    num_varlen_m_seqs,
):
    """The same logical tile domain must size and validate caller scratch."""
    num_l = D.shape[0] if D.ndim == 3 else 1
    # Logical (M, N) before any trace-time transpose: packed fp4 stores two
    # elements per byte along N, while the tile scheduler counts logical tiles.
    orig_m = D.shape[-2]
    orig_n = D.shape[-1] * (2 if D.dtype == torch.float4_e2m1fn_x2 else 1)
    len_m, len_n = (orig_n, orig_m) if d_transposed else (orig_m, orig_n)
    cta_tile_m = cta_tile_shape_m(tile_M, cluster_M, device_capacity_major, blockscaled)
    if num_varlen_m_seqs is not None:
        # Match GemmBase.epilogue_split_k's closed-form cluster-aligned per-sequence row offset:
        # (cu_seqlens_m[b] // (cta_tile_m * cluster_M) + b) * cluster_M + pid_m.
        block_m = cta_tile_m * cluster_M
        ntile_m = (len_m // block_m + num_varlen_m_seqs) * cluster_M
        num_l = 1
    else:
        ntile_m = (len_m + cta_tile_m - 1) // cta_tile_m
        ntile_m = (ntile_m + cluster_M - 1) // cluster_M * cluster_M
    ntile_n = (len_n + tile_N - 1) // tile_N
    ntile_n = (ntile_n + cluster_N - 1) // cluster_N * cluster_N
    return cta_tile_m * tile_N, ntile_m, ntile_n, num_l


def alloc_split_k_kernel_buffers(
    D: torch.Tensor,
    split_k: int,
    split_k_mode: int,
    tile_M: int,
    tile_N: int,
    cluster_M: int,
    cluster_N: int,
    device_capacity_major: int,
    blockscaled: bool = False,
    d_transposed: bool = False,
    max_resident_ctas: int = 0,
    num_varlen_m_seqs: Optional[int] = None,
):
    """Allocate (semaphore, workspace) directly in kernel stride order
    ((ntile_m, ntile_n, L) and (slices * tile_elems, ntile_m, ntile_n, L)) with zero
    host .permute() view dispatches.

    The workspace size selects the SERIAL commit protocol (the kernel reads it):
    when every split of every tile is resident at once (ntiles * split_k <=
    max_resident_ctas, one wave), each non-finalizing split gets its own slice
    (slices = split_k - 1) and commits concurrently; otherwise the splits share
    one slice through the turnstile (measured faster once CTAs process several
    tiles: the finalizer's fold of split_k - 1 slices then sits on every wave).
    PARALLEL always shares one zero-filled slice. A caller-provided
    ``split_k_buffers`` pair selects the protocol the same way."""
    tile_elems, ntile_m, ntile_n, num_l = _split_k_geometry(
        D,
        tile_M,
        tile_N,
        cluster_M,
        cluster_N,
        device_capacity_major,
        blockscaled,
        d_transposed,
        num_varlen_m_seqs,
    )
    one_wave = ntile_m * ntile_n * num_l * split_k <= max_resident_ctas
    slices = split_k - 1 if split_k_mode == SplitKMode.SERIAL and one_wave else 1
    tile_elems *= slices

    sem = torch.empty_strided(
        (ntile_m, ntile_n, num_l),
        (ntile_n, 1, ntile_m * ntile_n),
        dtype=torch.int32,
        device=D.device,
    )
    sem.zero_()
    ws = torch.empty_strided(
        (tile_elems, ntile_m, ntile_n, num_l),
        (1, tile_elems * ntile_n, tile_elems, tile_elems * ntile_m * ntile_n),
        dtype=torch.float32,
        device=D.device,
    )
    if split_k_mode != SplitKMode.SERIAL:
        # SERIAL: every slice is initialized by a plain store (its own split's, or
        #   split 0's in the turnstile).
        # PARALLEL: every split red.adds in arrival order; no initializing store.
        ws.zero_()
    return sem, ws


def _staged_split_k_workspace(D: torch.Tensor, split_k: int) -> torch.Tensor:
    """f32 partials workspace for SplitKMode.SEPARATE.

    The GEMM stores raw f32 partials into a workspace whose batch mode is the
    combined (l * split_k + split) index (majorness matches D, contiguous dim
    padded to 16 bytes for TMA); the separate reduction kernel sums the splits
    in fixed order and applies the epilogue — so all epi operands are routed
    there, not into the GEMM.
    """
    num_l, len_m, len_n = D.shape
    if _last_dim_contiguous(D):  # n-major
        n_pad = (len_n + 3) // 4 * 4
        return torch.empty((num_l * split_k, len_m, n_pad), dtype=torch.float32, device=D.device)[
            ..., :len_n
        ]
    else:  # m-major
        m_pad = (len_m + 3) // 4 * 4
        return torch.empty((num_l * split_k, len_n, m_pad), dtype=torch.float32, device=D.device)[
            ..., :len_m
        ].mT


def interleave_concat(t: torch.Tensor, *, is_vec: bool = False) -> torch.Tensor:
    """Interleave halves along the non-contiguous matrix axis or the vector axis."""
    dim = -1 if is_vec or t.stride(-1) != 1 else -2
    return t.unflatten(dim, (2, t.shape[dim] // 2)).transpose(dim - 1, dim).flatten(dim - 1, dim)


def _deinterleave_concat_epi(t: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if dim == -2:
        return torch.cat([t[..., ::2, :], t[..., 1::2, :]], dim=-2)
    return torch.cat([t[..., ::2], t[..., 1::2]], dim=-1)


def _reduce_staged_split_k(
    split_k_workspace,
    D,
    C,
    split_k,
    alpha,
    beta,
    rowvec_bias,
    colvec_bias,
    add_to_output,
    concat_layout=(),
):
    # The reduction kernel wants the contiguous dim last; transpose the views for
    # m-major outputs (the kernel is elementwise in (m, n), so this is free; the
    # row/col vector roles swap in the transposed space).
    ws_v, out_v, c_v = split_k_workspace, D, C
    rowvec_v, colvec_v = rowvec_bias, colvec_bias
    if concat_layout:
        out_concat = "out" in concat_layout
        d_nc_dim = -2 if D.stride(-1) == 1 else -1
        c_nc_dim = (-2 if c_v.stride(-1) == 1 else -1) if c_v is not None else d_nc_dim
        # 1. Convert concat-stored epilogue inputs to logical (interleaved) order,
        # skipping the round-trip when both C and out are [first; second] along the same axis.
        same_c_out = out_concat and "C" in concat_layout and c_nc_dim == d_nc_dim
        if "C" in concat_layout and c_v is not None and not same_c_out:
            c_v = interleave_concat(c_v, is_vec=False)
        if "bias" in concat_layout and rowvec_v is not None:
            rowvec_v = interleave_concat(rowvec_v, is_vec=True)
        if "col_bias" in concat_layout and colvec_v is not None:
            colvec_v = interleave_concat(colvec_v, is_vec=True)
        # 2. When "out" is in concat_layout, the GEMM wrote ws in [first; second]
        # order along d_nc_dim, so de-interleave epilogue inputs along d_nc_dim to match.
        if out_concat:
            if c_v is not None and not same_c_out:
                c_v = _deinterleave_concat_epi(c_v, dim=d_nc_dim)
            if d_nc_dim == -2 and colvec_v is not None:
                colvec_v = _deinterleave_concat_epi(colvec_v, dim=-1)
            elif d_nc_dim == -1 and rowvec_v is not None:
                rowvec_v = _deinterleave_concat_epi(rowvec_v, dim=-1)
    if rowvec_v is not None and rowvec_v.ndim == 1:
        rowvec_v = rowvec_v.unsqueeze(0).expand(D.shape[0], -1)
    if colvec_v is not None and colvec_v.ndim == 1:
        colvec_v = colvec_v.unsqueeze(0).expand(D.shape[0], -1)
    if not _last_dim_contiguous(D):
        ws_v, out_v = ws_v.transpose(1, 2), out_v.transpose(1, 2)
        c_v = c_v.transpose(1, 2) if c_v is not None else None
        rowvec_v, colvec_v = colvec_v, rowvec_v
    split_k_reduce(
        ws_v,
        out_v,
        split_k,
        alpha=alpha,
        beta=beta,
        C=c_v,
        rowvec_bias=rowvec_v,
        colvec_bias=colvec_v,
        add_to_output=add_to_output,
    )


@jit_cache
def _compile_gemm_epi(
    gemm_cls,  # a GEMM class, or (epi_mod, mint_key) for a class an EpiMod mints
    device_capacity,
    a_dtype,  # ctor a_dtype: MMA dtype (= A's dtype except for layout-owning transforms)
    b_dtype,
    d_dtype,
    a_major,
    b_major,
    d_major,
    tile_shape_mn,
    cluster_shape_mnk,
    pingpong,
    persistent,
    is_dynamic_persistent,
    varlen_m,
    gather_A,
    batched,
    b_kn,
    epi_keys,  # ((op_name, op.host_arg_key(value)), ...) — name-sorted
    swap_ab=False,
    use_tma_gather=False,
    concat_layout=(),
    sf_dtype=None,
    sf_vec_size=None,
    # Blockscaled MMA element types when they differ from the boundary dtypes
    # (packed fp6 crosses TVM-FFI as raw uint8); None: same as the tensor dtypes.
    a_mma_dtype=None,
    b_mma_dtype=None,
    post_init_attrs=(),  # ((attr, value), ...) setattr'd on the gemm object pre-trace
    has_ag=False,  # AllGather+GEMM: ag scheduler fields in the compiled signature
    split_k=1,  # K-dim split factor, constexpr kernel specialization
    split_k_mode=SplitKMode.SERIAL,  # SERIAL/PARALLEL in-kernel; SEPARATE uses f32 workspace
    # A-operand transform (SM90 RS / SM120 warp-MMA mainloop, quack.operand_transform):
    # layout-owning (packed W4) transforms replace standard fake operands — A is the
    # repacked blob (static geometry from transform_dims), optional SF strip rides a
    # trailing AuxA arg, and kernel-N (activation M) is the only symbolic dim.
    transform_a=None,
    transform_dims=None,
    varlen_k=False,
    has_batch_idx_permute=False,
    sfa_batched=None,
    sfb_batched=None,
    num_warps=None,
    breuse=False,  # Rubin B-collector keep/reuse (sm_107-only)
):
    """Compile one epilogue-GEMM variant against fake symbolic tensors.

    Every argument is a picklable primitive or a mod (an ``EpiMod`` inside
    ``gemm_cls``, ``transform_a``). ``jit_cache`` pickles the tuple for the
    disk key, a mod standing in as its ``semantic_digest``, and ships cold
    misses to async-compile workers by value."""
    GemmCls = gemm_cls if isinstance(gemm_cls, type) else gemm_cls[0]._mint(*gemm_cls[1])
    transform_mod = transform_a
    owned_fmt = None
    if transform_mod is not None:
        owned_fmt = transform_mod.owned_fmt
    if owned_fmt is not None:
        assert not (
            varlen_m or varlen_k or gather_A or batched or b_kn or swap_ab or concat_layout
        ), "layout-owning transforms support the plain dense path only"
        n_full, k_static = transform_dims[:2]
        mA = transform_mod.fake_operands(transform_dims, tile_shape_mn[0])
        n_sym = cute.sym_int()
        mB = make_fake_tensor(
            b_dtype, (n_sym, k_static), leading_dim=1, divisibility=div_for_dtype(b_dtype)
        )
        mD = make_fake_tensor(
            d_dtype, (n_sym, n_full), leading_dim=1, divisibility=div_for_dtype(d_dtype)
        )
        m, n, k, l = n_full, n_sym, k_static, 1
    else:
        d_elems_per_acc = getattr(getattr(GemmCls, "_epi_mod_d_store", None), "elems_per_acc", 1)
        mA, mB, mD, m, n, k, l = make_fake_gemm_tensors(
            a_dtype,
            b_dtype,
            d_dtype,
            a_major,
            b_major,
            d_major,
            varlen_m=varlen_m,
            varlen_k=varlen_k,
            gather_A=gather_A,
            batched=batched,
            b_kn=b_kn,
            swap_ab=swap_ab,
            d_elems_per_acc=d_elems_per_acc,
            a_mma_dtype=a_mma_dtype,
            b_mma_dtype=b_mma_dtype,
            k_zero=("_k_zero", True) in post_init_attrs,
        )
        if split_k > 1 and split_k_mode == SplitKMode.SEPARATE:
            # D is the f32 partials workspace; its batch extent is l * split_k,
            # not l, so it needs its own symbolic batch dim.
            mD = fake_batched(
                d_dtype,
                n if swap_ab else m,
                m if swap_ab else n,
                cute.sym_int(),
                int((d_major == "n") != swap_ab),
                128 // d_dtype.width,
            )
        if transform_mod is not None and transform_mod.needs_operands:
            assert not (varlen_m or varlen_k or gather_A or batched or swap_ab or concat_layout), (
                "transform runtime operands support the plain dense path only"
            )
            mA = transform_mod.fake_bundle(
                mA, a_dtype, tile_shape_mn[0], tile_shape_mn[2] if len(tile_shape_mn) == 3 else None
            )
    fctx = FakeArgCtx(m, n, k, l, batched, varlen_m, swap_ab or owned_fmt is not None)
    ops = _ops_by_name(GemmCls)
    fields = {}
    for name, key in epi_keys:
        fake = ops[name].host_fake_arg(key, fctx)
        if fake is not None:
            fields[name] = fake
    if split_k > 1 and split_k_mode != SplitKMode.SEPARATE:
        fields["split_k_semaphore"] = make_fake_tensor(
            Int32, (cute.sym_int(), cute.sym_int(), cute.sym_int()), leading_dim=1
        )
        fields["split_k_workspace"] = make_fake_tensor(
            Float32,
            (cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()),
            leading_dim=0,
            divisibility=4,
        )
    epi_args = GemmCls.EpilogueArguments(**fields)

    scheduler_args = make_fake_scheduler_args(
        (is_dynamic_persistent and device_capacity[0] <= 9),
        has_batch_idx_permute,
        l,
        has_ag=has_ag,
    )
    aidx_len = m if varlen_m else (k if varlen_k else None)
    varlen_args = make_fake_varlen_args(varlen_m, varlen_k, gather_A, aidx_len)
    if sf_dtype is not None:
        mSFA = make_fake_sf_tensor(
            sf_dtype, 1 if (varlen_m or varlen_k) else (l if sfa_batched else None)
        )
        mSFB = make_fake_sf_tensor(sf_dtype, 1 if varlen_k else (l if sfb_batched else None))
    else:
        mSFA, mSFB = None, None
    post_init = None
    if post_init_attrs:

        def post_init(gemm_obj):
            for attr, value in post_init_attrs:
                setattr(gemm_obj, attr, value)

    return compile_gemm_kernel(
        GemmCls,
        a_dtype,
        tile_shape_mn,
        cluster_shape_mnk,
        pingpong,
        persistent,
        gather_A,
        is_dynamic_persistent,
        device_capacity,
        mA,
        mB,
        mD,
        epi_args,
        scheduler_args,
        varlen_args,
        post_init=post_init,
        transform_a=transform_mod,
        mSFA=mSFA,
        mSFB=mSFB,
        use_tma_gather=use_tma_gather,
        concat_layout=concat_layout or None,
        num_warps=num_warps,
        sf_vec_size=sf_vec_size,
        a_mma_dtype=a_mma_dtype,
        b_mma_dtype=b_mma_dtype,
        b_transposed=b_kn,
        a_transposed=swap_ab,
        cd_transposed=swap_ab or owned_fmt is not None,
        split_k=split_k,
        split_k_mode=split_k_mode,
        breuse=breuse,
    )


class GemmEpiPlan(NamedTuple):
    """Launch plan derived purely from tensor metadata and config flags.

    Cached by the variant wrapper per metadata key, so warm calls skip
    validation, major/dtype derivation, and the compile-cache lookup.
    ``epi_arg_keys`` / ``call_ops`` replay each op's compile-time descriptor
    at launch (``host_call_arg`` needs e.g. the scalar mode); ``gemm_cls``
    carries the op schema and ``EpilogueArguments`` type into
    ``run_gemm_epi_plan``."""

    compiled_fn: object
    gemm_cls: type
    is_sm100_family: bool  # SM100/110 use 2-CTA MMA
    max_active_clusters: int
    max_swizzle_size: int
    scheduler_uses_semaphore: bool  # only SM8x/SM90 dynamic scheduler consumes the semaphore
    scheduler_static: Optional[object]  # TileSchedulerOptions when it has no per-call values
    has_ag: bool
    has_batch_idx_permute: bool
    epi_arg_keys: tuple  # ((op_name, key), ...) as compiled
    tile_M: int  # scheduler-cluster geometry, for launch-time AG validation
    cluster_M: int  # (see validate_ag_geometry in plan_scheduler_args)
    # Launch-overhead precomputation (host hot path): (name, converter, key)
    # triples — converter is the op's bound ``host_call_arg``, or None when the
    # op inherits the identity default — plus an all-None EpilogueArguments
    # field template in field order, so warm calls do dict.copy() + positional
    # ``_make`` instead of rebuilding dicts and parsing kwargs.
    call_ops: tuple = ()
    arg_template: Optional[dict] = None
    epi_static: Optional[object] = None
    # Split-K (SERIAL/PARALLEL): run allocates the per-call flag/workspace
    # buffers, sized from D and the tile/cluster geometry below.
    split_k: int = 1
    split_k_mode: object = SplitKMode.SERIAL
    tile_N: int = 0
    cluster_N: int = 1
    # D crosses caller-oriented and is transposed at trace (layout-owning
    # transforms): split-K buffer sizing must use kernel orientation (D.mT).
    d_transposed: bool = False
    device_capacity_major: int = 9
    blockscaled: bool = False
    breuse: bool = False
    staged_split_k: bool = False
    staged_add_to_output: bool = False
    staged_concat_layout: tuple = ()
    use_d_as_c: bool = False
    alias_clone_pairs: tuple = ()
    occupancy: int = 1

    def alloc_split_k_buffers(self, D, *, cu_seqlens_m=None):
        """Allocate scratch for this plan's kernel tile domain, including swapped tiles."""
        if self.split_k <= 1 or self.staged_split_k:
            raise ValueError("split_k_buffers require in-kernel split_k > 1")
        num_varlen_m_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
        return alloc_split_k_kernel_buffers(
            D,
            self.split_k,
            self.split_k_mode,
            self.tile_M,
            self.tile_N,
            self.cluster_M,
            self.cluster_N,
            self.device_capacity_major,
            blockscaled=self.blockscaled,
            d_transposed=self.d_transposed,
            max_resident_ctas=(
                self.max_active_clusters * self.cluster_M * self.cluster_N * self.occupancy
            ),
            num_varlen_m_seqs=num_varlen_m_seqs,
        )


def _last_dim_contiguous(t) -> bool:
    """Is dim -1 the true contiguous (leading) matrix dimension of ``t``?

    When ``shape[-1] == 1`` and ``shape[-2] > 1`` with ``stride(-2) == 1``,
    PyTorch assigns stride 1 to both dims, but dim -2 is the non-trivial
    contiguous dimension (treating dim -1 as leading would require dim -2's
    stride == 1 to satisfy 16-byte TMA divisibility).
    """
    if t.stride(-1) != 1:
        return False
    if t.shape[-1] == 1 and t.shape[-2] > 1 and t.stride(-2) == 1:
        return False
    return True


def _get_major(t, m_label, n_label):
    return n_label if _last_dim_contiguous(t) else m_label


def _resolve_concat_layout(
    concat_layout,
    *,
    A,
    B,
    D,
    epi_values,
    ops,
    a_major,
    b_major,
    d_major,
    varlen_m: bool,
    varlen_k: bool,
    blockscaled: bool = False,
    has_ag: bool = False,
    swap_ab: bool = False,
) -> tuple[tuple[str, int], ...]:
    """Validate ``concat_layout`` keys and resolve each active operand to its
    explicit kernel mode index ``(slot_name, mode)``.

    Single source of truth for per-operand concat legality: raises ``ValueError``
    for unknown keys, odd extents, contiguous explicit modes, ragged varlen
    dimensions, blockscaled A/B, quantized outputs, or AllGather-sharded A.
    Active keys whose tensor is ``None`` (e.g. ``"C"`` under ``add_to_output``)
    are omitted.
    """
    if not concat_layout:
        return ()
    main_slots = {
        "A": (A, 0 if a_major == "k" else 1),
        "B": (B, 0 if b_major == "k" else 1),
        "out": (D, 0 if d_major == "n" else 1),
    }
    vec_ops = {name: op for name, op in ops.items() if isinstance(op, VecLoad)}
    tile_ops = {name: op for name, op in ops.items() if isinstance(op, (TileLoad, TileStore))}
    quantized_outs = {
        op.quant_output
        for op in ops.values()
        if getattr(op, "quant_output", None) is not None
        and epi_values
        and epi_values.get(op.name) is not None
    }
    # "C" is accepted as the public alias for TileLoad("c") (and when C is absent /
    # inactive under add_to_output).
    valid_keys = set(main_slots) | set(vec_ops) | set(tile_ops) | {"C"}
    resolved = []
    seen = set()
    for item in concat_layout:
        if not isinstance(item, str):
            raise TypeError(f"concat_layout entries must be strings, got {item!r}")
        key = item
        if key not in valid_keys:
            raise ValueError(
                f"Unknown concat_layout key {key!r}; valid keys are {sorted(valid_keys)}"
            )
        if key == "C":
            key = "c"
        if key in seen:
            continue
        seen.add(key)
        if key in main_slots:
            tensor, mode = main_slots[key]
            if tensor is None:
                continue
            if blockscaled and key in ("A", "B"):
                raise ValueError(f"blockscaled GEMM does not support concat_layout on {key!r}")
            if key == "out" and "D" in quantized_outs:
                raise ValueError("quantized output does not support concat_layout on 'out'")
            if has_ag and key == "A" and mode == 0:
                raise ValueError(
                    "AllGather+GEMM does not support concat_layout on 'A' along the sharded M dim"
                )
            if varlen_m and key in ("A", "out") and mode == 0:
                raise ValueError(
                    f"concat_layout on {key!r} cannot interleave the ragged varlen_m dimension"
                )
            if varlen_k and key in ("A", "B") and mode == 1:
                raise ValueError(
                    f"concat_layout on {key!r} cannot interleave the ragged varlen_k dimension"
                )
            extent = tensor.shape[-2] if _last_dim_contiguous(tensor) else tensor.shape[-1]
            if extent % 2 != 0:
                raise ValueError(
                    f"concat_layout on {key!r} requires even extent along the interleaved "
                    f"dimension, got {extent}"
                )
            resolved.append((key, mode))
        elif key in vec_ops:
            tensor = epi_values.get(key) if epi_values else None
            if tensor is None:
                continue
            op = vec_ops[key]
            if varlen_m and getattr(op, "dim", None) == 0:
                raise ValueError(
                    f"concat_layout on {key!r} cannot interleave the ragged varlen_m dimension"
                )
            mode = 0 if tensor.ndim == 1 else 1
            extent = tensor.shape[-1]
            if extent % 2 != 0:
                raise ValueError(
                    f"concat_layout on {key!r} requires even vector length, got {extent}"
                )
            resolved.append((key, mode))
        else:
            tensor = epi_values.get(key) if epi_values else None
            if tensor is None:
                continue
            if key in quantized_outs:
                raise ValueError(
                    f"quantized epilogue output {key!r} does not support concat_layout"
                )
            t_major = (
                ("m" if _last_dim_contiguous(tensor) else "n")
                if swap_ab
                else _get_major(tensor, "m", "n")
            )
            mode = 0 if t_major == "n" else 1
            if varlen_m and mode == 0:
                raise ValueError(
                    f"concat_layout on {item!r} cannot interleave the ragged varlen_m dimension"
                )
            extent = tensor.shape[-2] if _last_dim_contiguous(tensor) else tensor.shape[-1]
            if extent % 2 != 0:
                raise ValueError(
                    f"concat_layout on {item!r} requires even extent along the interleaved "
                    f"dimension, got {extent}"
                )
            resolved.append((key, mode))
    return tuple(sorted(resolved))


def _validate_rubin_flags(
    device_capacity,
    *,
    GemmCls=None,
    A=None,
    B=None,
    epi_values=None,
    tile_M=0,
    tile_N=0,
    tile_K=None,
    cluster_M=1,
    blockscaled=False,
    a_mma_dtype=None,
    b_mma_dtype=None,
    varlen_m=False,
    varlen_k=False,
    gather_A=False,
    swap_ab=False,
    concat_layout=(),
    has_ag=False,
    split_k=1,
    transform_a=None,
    breuse=False,
):
    """Host contract for Rubin GEMM flags, shared by every plan builder.

    The kernel asserts what it can see at trace time; this covers the
    host-only context (swap, all-gather, transforms, quantized stores, dtypes,
    tile geometry) in the one plan path the low-level, epilogue-mod, and
    static-class frontends all reach.
    """
    if not breuse:
        return
    assert tuple(device_capacity) == (10, 7), "Rubin GEMM flags are sm_107-only"
    unsupported = (
        varlen_m or varlen_k or gather_A or swap_ab or concat_layout or has_ag or transform_a
    )
    quantized = any(
        getattr(op, "quant_output", None) is not None
        and (epi_values or {}).get(op.name) is not None
        for op in getattr(GemmCls, "_epi_ops", ())
    )
    assert not unsupported and split_k == 1 and not quantized, (
        "breuse is the plain path: no varlen/gather/swap/split_k/AG/"
        "transform/concat/quantized output"
    )
    if tile_M or tile_N:
        assert tile_M in (256, 512) and 32 <= tile_N <= 256 and tile_N % 32 == 0, (
            f"breuse requires tile_M in (256, 512) and 32 <= tile_N <= 256 (step 32), "
            f"got ({tile_M}, {tile_N})"
        )
        assert tile_M != 512 or cluster_M % 2 == 0, "breuse tile_M=512 requires even cluster_M"
    if A is not None and B is not None:
        fp8 = (torch.float8_e4m3fn, torch.float8_e5m2)
        both_fp8 = A.dtype in fp8 and B.dtype in fp8
        both_fp4 = A.dtype == torch.float4_e2m1fn_x2 and B.dtype == torch.float4_e2m1fn_x2
        if blockscaled:
            a_eff = a_mma_dtype if a_mma_dtype is not None else torch2cute_dtype_map[A.dtype]
            b_eff = b_mma_dtype if b_mma_dtype is not None else torch2cute_dtype_map[B.dtype]
            bs_fp8 = a_eff in (cutlass.Float8E4M3FN, cutlass.Float8E5M2) and b_eff in (
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
            )
            bs_fp4 = a_eff is cutlass.Float4E2M1FN and b_eff is cutlass.Float4E2M1FN and both_fp4
            assert bs_fp8 or bs_fp4, (
                f"breuse blockscaled requires wide-K fp8 or packed fp4, got {a_eff} x {b_eff}"
            )
            wide_inst_k = 128 if bs_fp4 else 64
            assert tile_K is None or tile_K % wide_inst_k == 0, (
                f"breuse requires tile_K % {wide_inst_k} == 0, got {tile_K}"
            )
        else:
            assert both_fp8, f"breuse dense requires fp8 A/B, got {A.dtype} x {B.dtype}"
            assert tile_K is None or tile_K % 64 == 0, (
                f"breuse requires tile_K % 64 == 0, got {tile_K}"
            )


def build_gemm_epi_plan(
    GemmCls,
    device_capacity,
    A,
    B,
    D,
    *,
    epi_values,
    epi_key_overrides=None,
    tile_M,
    tile_N,
    cluster_M,
    cluster_N,
    cluster_K=1,
    tile_K=None,
    num_warps=None,
    pingpong=False,
    persistent=True,
    is_dynamic_persistent=False,
    max_swizzle_size=8,
    varlen_m=False,
    varlen_k=False,
    gather_A=False,
    has_batch_idx_permute=False,
    b_kn=False,
    swap_ab=False,
    use_tma_gather=False,
    concat_layout=(),
    sf_dtype=None,
    sf_vec_size=None,
    sfa_batched=None,
    sfb_batched=None,
    a_mma_dtype=None,
    b_mma_dtype=None,
    post_init_attrs=(),
    minted_by=None,
    has_ag=False,
    split_k=1,
    split_k_mode=SplitKMode.SERIAL,
    transform_a=None,
    use_d_as_c=False,
    breuse=False,
) -> GemmEpiPlan:
    """Derive majors/dtypes/epi keys from tensor metadata and compile (or hit
    the jit cache). Variant wrappers call this after their validation asserts."""
    _validate_rubin_flags(
        device_capacity,
        GemmCls=GemmCls,
        A=A,
        B=B,
        epi_values=epi_values,
        tile_M=tile_M,
        tile_N=tile_N,
        tile_K=tile_K,
        cluster_M=cluster_M,
        blockscaled=sf_dtype is not None,
        a_mma_dtype=a_mma_dtype,
        b_mma_dtype=b_mma_dtype,
        varlen_m=varlen_m,
        varlen_k=varlen_k,
        gather_A=gather_A,
        swap_ab=swap_ab,
        concat_layout=concat_layout,
        has_ag=has_ag,
        split_k=split_k,
        transform_a=transform_a,
        breuse=breuse,
    )
    transform_mod, owned_fmt, transform_dims = None, None, None
    if transform_a is not None:
        from quack.operand_transform.host import as_transform_mod

        transform_mod = as_transform_mod(transform_a)
        owned_fmt = transform_mod.owned_fmt
        if owned_fmt is not None:
            # A is the TransformAOperand bundle; recover static problem + raw
            # layout dims for fake construction. Metadata derivation below reads
            # the blob; the bundle itself never crosses into picklable compile args.
            transform_dims = transform_mod.compile_dims(A)
            A = A.blob
        elif transform_mod.needs_operands:
            # Value transform with runtime operands: A arrives bundled with the
            # operand view (transform_a_operand); metadata derivation reads the
            # plain operand while the bundle itself crosses at launch.
            from quack.operand_transform.transform import TransformAOperand

            assert isinstance(A, TransformAOperand), (
                "a transform with runtime operands takes A as "
                "transform_a_operand(mod, A, values, tile_M)"
            )
            A = A.blob
    batched = False if owned_fmt is not None else (A.ndim == 3 or varlen_m or varlen_k)
    a_major = "m" if owned_fmt is not None else _get_major(A, "m", "k")
    b_major = _get_major(B, "n", "k")
    if b_kn:
        # Majors are logical (n, k) labels: with B stored (k, n), a contiguous
        # last dim means n-major.
        b_major = "n" if _last_dim_contiguous(B) else "k"
    d_major = _get_major(D, "m", "n") if D is not None else None
    if swap_ab:
        # Slot tensors: A-slot = caller B (k, n) native (a_transposed relabels
        # at trace) — kernel-A is (m_k, k) with m_k = caller n, so the label
        # flips vs the standard derivation. B-slot = caller A (m, k) is already
        # kernel-ordered (n_k, k). D crosses caller-oriented, so its kernel
        # label flips like A's.
        a_major = "m" if _last_dim_contiguous(A) else "k"
        d_major = ("m" if _last_dim_contiguous(D) else "n") if D is not None else None
    if owned_fmt is not None:
        # The ctor a_dtype is the MMA compute dtype the format decodes to,
        # decoupled from the blob's storage dtype.
        a_dtype = owned_fmt.mma_dtype
        batched = False
    else:
        a_dtype = torch2cute_dtype_map[A.dtype]
    b_dtype = torch2cute_dtype_map[B.dtype]
    d_dtype = torch2cute_dtype_map[D.dtype] if D is not None else None

    split_k_mode = SplitKMode.SERIAL if split_k == 1 else SplitKMode(split_k_mode)
    # B crosses as (k, n) under b_kn, and with K last otherwise (swap_ab puts caller A there).
    if device_capacity[0] >= 9 and B.shape[-2 if b_kn else -1] == 0:
        # K=0 gets its own build: it zeroes the accumulator, and takes the strides PyTorch
        # gives empty tensors. PDL ordering is handled in-kernel via len_k == 0.
        post_init_attrs = (*post_init_attrs, ("_k_zero", True))
        if varlen_k:
            # Strides of (1, 1) don't say which dim is contiguous; varlen_k needs this one.
            a_major, b_major = "m", "n"
    # GemmSm100.capacity_arch is the compile target, not the dispatch arch, so
    # proxy runs (e.g. QUACK_ARCH=100 on Rubin hardware) fall back too.
    if (
        device_capacity[0] in (10, 11)
        and get_compile_target_capacity() == (10, 7)
        and sf_dtype is not None
        and not varlen_k
        and not breuse
        and owned_fmt is None
    ):
        # Wide-K blockscaled consumes 512 bits/inst (K=64 fp8, K=128 fp4).
        # A ragged dense K ending mid wide instruction would read caller SF
        # pad bytes that narrow-K (K=32 fp8, K=64 fp4) skips whole — turning
        # uninitialized/0xFF (NaN) pad into NaN output. Fall back to narrow-K
        # there so Rubin matches SM100's pad-scale safety; aligned K stays wide.
        a_eff = a_mma_dtype if a_mma_dtype is not None else a_dtype
        b_eff = b_mma_dtype if b_mma_dtype is not None else b_dtype
        both_fp4 = a_eff is cutlass.Float4E2M1FN and b_eff is cutlass.Float4E2M1FN
        is_unpack = not both_fp4 and (a_eff.width < 8 or b_eff.width < 8)
        if not is_unpack:
            wide_inst_k = 128 if both_fp4 else 64
            k_logical = B.shape[-2 if b_kn else -1] * (2 if both_fp4 else 1)
            if k_logical % wide_inst_k != 0:
                post_init_attrs = (*post_init_attrs, ("_force_narrow_k", True))
    ops = _ops_by_name(GemmCls)
    if varlen_m and epi_values:
        for name, op in ops.items():
            if isinstance(op, TileLoad):
                t = epi_values.get(name)
                if t is not None and not _last_dim_contiguous(t):
                    raise ValueError(
                        f"varlen_m: {name} must be N-major for ragged TMA loads; use .contiguous()"
                    )
    resolved_concat = _resolve_concat_layout(
        concat_layout,
        A=A,
        B=B,
        D=D,
        epi_values=epi_values,
        ops=ops,
        a_major=a_major,
        b_major=b_major,
        d_major=d_major,
        varlen_m=varlen_m,
        varlen_k=varlen_k,
        blockscaled=sf_dtype is not None,
        has_ag=has_ag,
        swap_ab=swap_ab,
    )
    resolved_concat_map = dict(resolved_concat)
    tile_in_names = tuple(
        op.name
        for op in ops.values()
        if isinstance(op, TileLoad) and epi_values and epi_values.get(op.name) is not None
    )
    tile_out_names = (("out",) if D is not None else ()) + tuple(
        op.name
        for op in ops.values()
        if isinstance(op, TileStore) and epi_values and epi_values.get(op.name) is not None
    )
    alias_clone_pairs = tuple(
        (in_name, out_name)
        for in_name in tile_in_names
        for out_name in tile_out_names
        if resolved_concat_map.get(in_name) != resolved_concat_map.get(out_name)
    )
    staged_split_k = split_k > 1 and split_k_mode == SplitKMode.SEPARATE
    staged_add_to_output = False
    staged_concat_layout = ()
    if staged_split_k:
        assert D is not None and D.dtype != torch.float4_e2m1fn_x2
        assert getattr(getattr(GemmCls, "_epi_mod_d_store", None), "elems_per_acc", 1) == 1
        assert owned_fmt is None and minted_by is not None
        # SEPARATE split-K routes every epi operand (alpha, beta*C, bias,
        # add_to_output) to the reduce kernel; the GEMM itself writes raw f32
        # partials into a per-call workspace with D's majorness.
        staged_add_to_output = GemmCls.add_to_output
        mod, _ = minted_by
        mint_key = ((), device_capacity[0], False, (), RoundingMode.RN, (), False)
        GemmCls = mod._mint(*mint_key)
        minted_by = (mod, mint_key)
        d_dtype = Float32
        epi_keys = ()
        if resolved_concat:
            epi_concat_keys = {"c", "bias", "col_bias"}
            staged_concat_layout = tuple(
                ("C" if k == "c" else k)
                for k, _ in resolved_concat
                if k in epi_concat_keys or k == "out"
            )
            resolved_concat = tuple((k, m) for k, m in resolved_concat if k not in epi_concat_keys)
    else:
        overrides = epi_key_overrides or {}
        epi_keys = []
        for name, op in ops.items():
            if name not in GemmCls.EpilogueArguments._fields:
                continue  # a compile-time constant (host_static_arg), keyed by minted_by
            key = overrides[name] if name in overrides else op.host_arg_key(epi_values.get(name))
            if not op.is_absent_key(key):
                epi_keys.append((name, key))
        epi_keys = tuple(sorted(epi_keys, key=lambda nk: nk[0]))

    # Low-level eager callers need not have made A's device current.
    if A.is_cuda:
        _check_device(A.device)
    compiled_fn = _compile_gemm_epi(
        GemmCls if minted_by is None else minted_by,
        device_capacity,
        a_dtype,
        b_dtype,
        d_dtype,
        a_major,
        b_major,
        d_major,
        (tile_M, tile_N, tile_K) if tile_K is not None else (tile_M, tile_N),
        (cluster_M, cluster_N, cluster_K),
        pingpong,
        persistent,
        is_dynamic_persistent,
        varlen_m,
        gather_A,
        batched,
        b_kn,
        epi_keys,
        swap_ab=swap_ab,
        use_tma_gather=use_tma_gather,
        concat_layout=resolved_concat,
        sf_dtype=sf_dtype,
        sf_vec_size=sf_vec_size,
        a_mma_dtype=a_mma_dtype,
        b_mma_dtype=b_mma_dtype,
        post_init_attrs=post_init_attrs,
        has_ag=has_ag,
        split_k=split_k,
        split_k_mode=split_k_mode,
        transform_a=transform_mod,
        transform_dims=transform_dims,
        varlen_k=varlen_k,
        has_batch_idx_permute=has_batch_idx_permute,
        sfa_batched=sfa_batched,
        sfb_batched=sfb_batched,
        num_warps=num_warps,
        breuse=breuse,
    )

    cluster_size = cluster_M * cluster_N * cluster_K
    max_active_clusters = (
        get_max_active_clusters(cluster_size, device_capacity=device_capacity) if persistent else 0
    )
    # Must mirror make_fake_scheduler_args above: only the SM90 dynamic
    # scheduler consumes the semaphore, so it is the only non-static case.
    # AG plans get PER-CALL scheduler args (the flags epoch advances every
    # iteration), never the prebuilt static tuple.
    scheduler_uses_semaphore = is_dynamic_persistent and device_capacity[0] <= 9
    scheduler_static = (
        make_scheduler_args(max_active_clusters, max_swizzle_size, None)
        if not scheduler_uses_semaphore and not has_batch_idx_permute and not has_ag
        else None
    )
    plan_ops = _ops_by_name(GemmCls)
    call_ops = tuple(
        (
            name,
            None
            if type(plan_ops[name]).host_call_arg is EpiOp.host_call_arg
            else plan_ops[name].host_call_arg,
            key,
        )
        for name, key in epi_keys
    )
    arg_template = {name: None for name in GemmCls.EpilogueArguments._fields}
    epi_static = (
        GemmCls.EpilogueArguments._make(arg_template.values())
        if not call_ops and (split_k == 1 or staged_split_k)
        else None
    )
    occupancy = (
        transform_mod.target_occupancy(device_capacity[0], tile_M, tile_N)
        if transform_mod is not None
        else 1
    )
    for attr, val in post_init_attrs:
        if attr == "occupancy":
            occupancy = val
    return GemmEpiPlan(
        compiled_fn=compiled_fn,
        gemm_cls=GemmCls,
        call_ops=call_ops,
        arg_template=arg_template,
        epi_static=epi_static,
        is_sm100_family=device_capacity[0] in [10, 11],
        max_active_clusters=max_active_clusters,
        max_swizzle_size=max_swizzle_size,
        scheduler_uses_semaphore=scheduler_uses_semaphore,
        scheduler_static=scheduler_static,
        has_ag=has_ag,
        has_batch_idx_permute=has_batch_idx_permute,
        epi_arg_keys=epi_keys,
        tile_M=tile_M,
        cluster_M=cluster_M,
        split_k=split_k,
        split_k_mode=split_k_mode,
        tile_N=tile_N,
        cluster_N=cluster_N,
        d_transposed=swap_ab or owned_fmt is not None,
        device_capacity_major=device_capacity[0],
        blockscaled=sf_dtype is not None,
        breuse=breuse,
        staged_split_k=staged_split_k,
        staged_add_to_output=staged_add_to_output,
        staged_concat_layout=staged_concat_layout,
        use_d_as_c=use_d_as_c,
        alias_clone_pairs=alias_clone_pairs,
        occupancy=occupancy,
    )


def _validate_split_k_buffers(plan, D, sem, ws, num_varlen_m_seqs):
    if sem.device != D.device or ws.device != D.device:
        raise ValueError("split_k_buffers must be on D's device")
    if sem.dtype != torch.int32 or ws.dtype != torch.float32:
        raise ValueError("split_k_buffers require an int32 semaphore and fp32 workspace")
    tile_elems, m, n, l = _split_k_geometry(
        D,
        plan.tile_M,
        plan.tile_N,
        plan.cluster_M,
        plan.cluster_N,
        plan.device_capacity_major,
        plan.blockscaled,
        plan.d_transposed,
        num_varlen_m_seqs,
    )
    # GEMM interprets *any* extra rows as selecting the sliced SERIAL protocol.
    # A two-slice buffer is not safe for four splits. The tile strides must
    # cover the entire stripe, not merely be divisible by the copy width.
    if ws.ndim == 4 and plan.split_k_mode == SplitKMode.SERIAL and ws.shape[0] > tile_elems:
        tile_elems *= plan.split_k - 1
    for name, buf, need, order in (
        ("semaphore", sem, (m, n, l), (1, 0, 2)),
        ("workspace", ws, (tile_elems, m, n, l), (0, 2, 1, 3)),
    ):
        if buf.ndim != len(need) or any(x < y for x, y in zip(buf.shape, need)):
            raise ValueError(f"split_k_buffers {name} shape {tuple(buf.shape)} must cover {need}")
        if buf.stride(order[0]) != 1:
            raise ValueError(f"split_k_buffers {name} needs a unit inner stride")
        span = 1
        for dim in order:
            if need[dim] > 1:
                if buf.stride(dim) < span:
                    raise ValueError(f"split_k_buffers {name} has overlapping tiles")
                span += (need[dim] - 1) * buf.stride(dim)
    if ws.data_ptr() % 16 or any(s % 4 for s in ws.stride()[1:]):
        raise ValueError("split_k_buffers workspace must be 16-byte aligned")


def run_gemm_epi_plan(
    plan: GemmEpiPlan,
    A,
    B,
    D,
    epi_values,
    *,
    ag_args=None,
    tile_count_semaphore=None,
    cu_seqlens_m=None,
    cu_seqlens_k=None,
    A_idx=None,
    batch_idx_permute=None,
    SFA=None,
    SFB=None,
    split_k_buffers=None,
) -> None:
    """Launch a resolved plan: only per-call pointers and scalar values here.

    The tensors must match the metadata the plan was built from (the variant
    wrapper guarantees that via its plan-cache key). Compile-time arguments
    (``EpiOp.host_static_arg``) are baked into the compiled kernel."""
    if plan.use_d_as_c:
        epi_values = {**(epi_values or {}), "c": D}
    elif plan.alias_clone_pairs and not plan.staged_split_k:
        cloned_ev = None
        for in_name, out_name in plan.alias_clone_pairs:
            cur_ev = cloned_ev if cloned_ev is not None else epi_values
            t_in = cur_ev.get(in_name) if cur_ev else None
            t_out = D if out_name == "out" else (cur_ev.get(out_name) if cur_ev else None)
            if (
                t_in is not None
                and t_out is not None
                and t_in.untyped_storage().data_ptr() == t_out.untyped_storage().data_ptr()
            ):
                if cloned_ev is None:
                    cloned_ev = dict(epi_values)
                cloned_ev[in_name] = t_in.clone()
        if cloned_ev is not None:
            epi_values = cloned_ev
    D_gemm = D
    staged_ws = None
    staged_c = None
    if plan.staged_split_k:
        # Legacy explicit calls translate their ports before entering the
        # runtime. Never silently discard a bias on a raw plan replay.
        if epi_values and ("mRowVecBroadcast" in epi_values or "mColVecBroadcast" in epi_values):
            raise ValueError("use bias/col_bias with logical operands, or use linear.plan()")
        staged_c = epi_values.get("c") if epi_values else None
        if D.ndim == 2:
            D = D.unsqueeze(0)
            staged_c = staged_c.unsqueeze(0) if staged_c is not None else None
        staged_ws = _staged_split_k_workspace(D, plan.split_k)
        D_gemm = staged_ws

    if plan.epi_static is not None:
        epi_args = plan.epi_static
    else:
        # arg_template preserves EpilogueArguments field order, so values()
        # feeds _make positionally (no kwargs parsing on the hot path).
        fields = plan.arg_template.copy()
        for name, convert, key in plan.call_ops:
            value = epi_values.get(name) if epi_values else None
            if convert is not None:
                value = convert(value, key)
            if value is not None:
                fields[name] = value
        if plan.split_k > 1 and not plan.staged_split_k:
            num_varlen_m_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
            if split_k_buffers is None:
                sem, ws = plan.alloc_split_k_buffers(D, cu_seqlens_m=cu_seqlens_m)
            else:
                sem, ws = split_k_buffers
                _validate_split_k_buffers(plan, D, sem, ws, num_varlen_m_seqs)
            fields["split_k_semaphore"] = sem
            fields["split_k_workspace"] = ws
        epi_args = plan.gemm_cls.EpilogueArguments._make(fields.values())

    scheduler_args = (
        plan.scheduler_static
        if (plan.scheduler_static is not None and ag_args is None and batch_idx_permute is None)
        else plan_scheduler_args(
            plan, tile_count_semaphore, batch_idx_permute=batch_idx_permute, ag_args=ag_args, A=A
        )
    )
    varlen_args = make_varlen_args(cu_seqlens_m, cu_seqlens_k, A_idx)
    launch_gemm(plan, A, B, D_gemm, epi_args, scheduler_args, varlen_args, SFA, SFB)

    if staged_ws is not None:
        ev = epi_values or {}
        alpha_v = ev.get("alpha")
        beta_v = ev.get("beta")
        _reduce_staged_split_k(
            staged_ws,
            D,
            staged_c,
            plan.split_k,
            alpha=1.0 if alpha_v is None else alpha_v,
            beta=1.0 if beta_v is None else beta_v,
            rowvec_bias=ev.get("bias"),
            colvec_bias=ev.get("col_bias"),
            add_to_output=plan.staged_add_to_output,
            concat_layout=plan.staged_concat_layout,
        )
