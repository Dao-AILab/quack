# Copyright (c) 2025-2026, Han Guo, Tri Dao.
"""Composable epilogue operations (EpiOps) for GEMM kernels.

Each EpiOp encapsulates a single tensor kind's behavior across the epilogue lifecycle:
smem allocation, begin (one-time per-tile setup), begin_loop (per-subtile extraction),
end (cleanup).

The ops are composed via ComposableEpiMixin. Class-level `_epi_ops` is the
static schema; `_epi_ops_to_params_dict` (called from each subclass's
`epi_to_underlying_arguments`) shadows it with an instance-level tuple of only
the active ops (those whose arg tensor is non-None). All EpiOp hook methods
below therefore assume their `param` / `arg_tensor` is non-None — the
framework guarantees inactive ops are never iterated.
"""

import math
import operator
import hashlib
import inspect
from functools import partial
from typing import NamedTuple, Optional

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as blackwell_helpers
from cutlass import Boolean, Float32, Int32, Int64, Uint32, Uint64, const_expr
from cutlass.cute.nvgpu import warp
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.experimental import primitives as prims
from cutlass.tensor_utils import LayoutEnum

import torch

from quack.compile_utils import Layout, div_for_dtype, make_fake_tensor
from quack.cute_dsl_utils import torch2cute_dtype_map
import quack.sm90_utils as sm90_utils
from quack.rounding import (
    SR_STORE_DTYPES,
    RoundingMode,
    convert_f32_frag_sr,
    epilogue_aux_out_sr_seed,
    epilogue_sr_seed,
)
from quack.reduce import swap_shuffle_reduce, warp_reduce
from quack.sm90_utils import partition_for_epilogue
import quack.utils as utils
import quack.copy_utils as copy_utils
import quack.layout_utils as layout_utils


def shape_only(host_validate):
    """Mark a ``host_validate`` that reads only shapes and dtypes, and M only as a size
    to compare with. ``quack::gemm_epi_n`` validates a call whose M is not in its key at a
    stand-in M, which is sound for such a validator and for no other: one without the
    mark (a subclass's override, say) keeps M exact in the key."""
    host_validate.shape_only = True
    return host_validate


def assume_stride_divisibility(tensor):
    """Assume all strides are divisible by 32 bits (except static strides).

    Used for broadcast vectors and similar tensors where stride alignment is guaranteed.
    Returns a new tensor with the assumed strides.
    """
    if tensor is None:
        return None
    divby = 32 // tensor.element_type.width
    if divby <= 1:  # >= 32-bit elements: nothing to assume
        return tensor
    new_stride = tuple(
        cute.assume(s, divby=divby) if not cute.is_static(s) else s for s in tensor.stride
    )
    return cute.make_tensor(tensor.iterator, cute.make_layout(tensor.shape, stride=new_stride))


def setup_epi_tensor(
    gemm, tensor, epi_tile=None, op_type="store", stage=None, zero_fill: bool = False
):
    """Create copy metadata + smem layout for a supplemental epilogue tensor.

    Args:
        gemm: The GEMM object (provides arch, epi_stage, and epilogue layout helpers).
        tensor: The global memory tensor to set up for the epilogue.
        epi_tile: Epilogue tile shape. Defaults to gemm.epi_tile.
        op_type: "store" or "load".
        zero_fill: Under varlen_m loads, rag the TMA descriptor so OOB rows zero-fill.

    Returns:
        (copy_atom, tensor, smem_layout_staged, epi_tile). copy_atom is None for pre-TMA archs.
    """
    if epi_tile is None:
        epi_tile = gemm.epi_tile
    if stage is None:
        stage = gemm.epi_stage
    dtype = tensor.element_type
    layout = LayoutEnum.from_tensor(tensor)
    utils_cls = blackwell_helpers if gemm.arch >= 100 else sm90_utils
    smem_layout_staged = utils_cls.make_smem_layout_epi(dtype, layout, epi_tile, stage)
    # Ragging-for-TMA (2-extra-dim wraparound, ptr_shift=False): always for varlen_m
    # stores, and for varlen_m loads when an active M-fold sink needs OOB rows zero-filled.
    if getattr(gemm, "varlen_m", False) and (op_type != "load" or zero_fill):
        assert cute.rank(tensor) == 2, (
            f"varlen_m epilogue tensor expects rank-2 packed tensor, got rank {cute.rank(tensor)}"
        )
        tma_input = copy_utils.create_ragged_tensor_for_tma(tensor, ragged_dim=0, ptr_shift=False)
    else:
        tma_input = tensor
    tma_atom, tma_tensor = gemm._make_tma_epi_atoms_and_tensors(
        tma_input,
        smem_layout_staged,
        epi_tile,
        op_type=op_type,
    )
    return tma_atom, tma_tensor, smem_layout_staged, epi_tile


def _callable_config_key(fn):
    """Stable, picklable identity for a callable stored in an EpiOp config."""
    if fn is None:
        return None
    try:
        source = inspect.getsource(fn).encode()
    except (OSError, TypeError):
        code = getattr(fn, "__code__", None)
        source = code.co_code if code is not None else repr(fn).encode()
    return (
        getattr(fn, "__module__", ""),
        getattr(fn, "__qualname__", repr(fn)),
        hashlib.sha256(source).hexdigest(),
    )


class EpiContext:
    """Shared context passed to EpiOp.begin methods. Bundles common arguments.

    `tRS_rD_layout` is only populated by callers that need TileLoad — it's the
    register layout of the matmul output tile, which TileLoad uses to shape its
    own register tile so it lines up element-wise with tRS_rD in epi_visit_subtile.
    """

    __slots__ = (
        "epi_tile",
        "tiled_copy_t2r",
        "tiled_copy_r2s",
        "tile_coord_mnkl",
        "varlen_manager",
        "epilogue_barrier",
        "tidx",
        "tRS_rD_layout",
        "partition_for_epilogue_fn",
        "num_epi_threads",
        "batch_idx",
        "tile_M",
        "tile_N",
    )

    def __init__(
        self,
        gemm,
        epi_tile,
        tiled_copy_t2r,
        tiled_copy_r2s,
        tile_coord_mnkl,
        varlen_manager,
        epilogue_barrier,
        tidx,
        tRS_rD_layout=None,
        # The tile the epilogue is framed on (None: the CTA tile); callers may run the
        # epilogue on a sub-tile (split-rank reducer: a (cta_m / world, cta_n) stripe).
        tile_shape_mn=None,
    ):
        self.epi_tile = epi_tile
        self.tiled_copy_t2r = tiled_copy_t2r
        self.tiled_copy_r2s = tiled_copy_r2s
        self.tile_coord_mnkl = tile_coord_mnkl
        self.varlen_manager = varlen_manager
        self.epilogue_barrier = epilogue_barrier
        self.tidx = tidx
        self.tRS_rD_layout = tRS_rD_layout
        if tile_shape_mn is None:
            tile_shape_mn = gemm.cta_tile_shape_mnk[:2]
        self.tile_M = tile_shape_mn[0]
        self.tile_N = tile_shape_mn[1]
        self.batch_idx = tile_coord_mnkl[3]
        # the warps running the epilogue: an operator's frame under runs_evt, else this arch's
        self.num_epi_threads = math.prod(gemm.epi_smem_warp_shape_mnk()) * cute.arch.WARP_SIZE
        self.partition_for_epilogue_fn = partial(
            partition_for_epilogue,
            epi_tile=epi_tile,
            tiled_copy=tiled_copy_t2r if tiled_copy_t2r is not None else tiled_copy_r2s,
            tidx=tidx,
            reference_src=tiled_copy_t2r is None,
        )


def _get_lane_warp_layouts(tiled_copy, reference_src=True):
    """Derive lane and warp layouts along M and N from the epilogue tiled_copy.

    Follows the CUTLASS Sm90RowReduction / Sm90ColReduction pattern.
    Uses layout_src_tv_tiled (SM90, reference_src=True) or
    layout_dst_tv_tiled (SM100, reference_src=False), matching the C++ impl's
    get_layoutS_TV / get_layoutD_TV selection.

    Returns (lane_layout_MN, warp_layout_MN) where each is a 2D layout (M, N):
      lane_layout_MN[0] = lane_M: (lanes_in_M):(lane_stride_M) — e.g. 8:4
      lane_layout_MN[1] = lane_N: (lanes_in_N):(lane_stride_N) — e.g. 4:1
      warp_layout_MN[0] = warp_M: (warps_in_M):(warp_stride_M) — e.g. 4:1
      warp_layout_MN[1] = warp_N: (warps_in_N):(warp_stride_N) — e.g. 1:0

    For RowVecReduce (reduce along M): shuffle across lane_M, smem reduce across warp_M.
    For ColVecReduce (reduce along N): shuffle across lane_N, direct write (warps_in_N == 1).
    """
    # right_inverse of the TV layout gives tile_element_idx -> tv_idx.
    # SM90: use src (register) layout; SM100: use dst (smem) layout.
    layout_tv = tiled_copy.layout_src_tv_tiled if reference_src else tiled_copy.layout_dst_tv_tiled
    ref_layout = cute.right_inverse(layout_tv)
    tile_M_size, tile_N_size = cute.size(tiled_copy.tiler_mn[0]), cute.size(tiled_copy.tiler_mn[1])
    ref_layout_MN = cute.composition(
        ref_layout, cute.make_layout((tile_M_size, tile_N_size))
    )  # (tile_M, tile_N) -> tv_idx

    num_warps = cute.size(tiled_copy) // cute.arch.WARP_SIZE

    # tv2lane: tv_idx -> lane_idx  (lane = tv_idx % 32)
    tv2lane = cute.make_layout((cute.arch.WARP_SIZE, num_warps, 1), stride=(1, 0, 0))
    ref2lane = cute.composition(tv2lane, ref_layout_MN)  # (tile_M, tile_N) -> lane_idx
    # select mode [0] = M part, [1] = N part; filter removes stride-0
    lane_M = cute.filter(cute.select(ref2lane, [0]))  # lane_m -> lane_idx
    lane_N = cute.filter(cute.select(ref2lane, [1]))  # lane_n -> lane_idx
    lane_layout_MN = layout_utils.concat_layout(lane_M, lane_N)  # (lane_M, lane_N) -> lane_idx

    # tv2warp: tv_idx -> warp_idx  (warp = tv_idx / 32)
    tv2warp = cute.make_layout((cute.arch.WARP_SIZE, num_warps, 1), stride=(0, 1, 0))
    ref2warp = cute.composition(tv2warp, ref_layout_MN)  # (tile_M, tile_N) -> warp_idx
    warp_M = cute.filter(cute.select(ref2warp, [0]))  # warp_m -> warp_idx
    warp_N = cute.filter(cute.select(ref2warp, [1]))  # warp_n -> warp_idx
    warp_layout_MN = layout_utils.concat_layout(warp_M, warp_N)  # (warp_M, warp_N) -> warp_idx

    return lane_layout_MN, warp_layout_MN


def _mode_flat_stride(layout, mode):
    """Trace-time introspection: the constant stride ``s`` if ``layout``
    mode ``mode`` enumerates the flat arithmetic progression ``r -> r*s``
    (the lane geometry ``swap_shuffle_reduce`` needs), else None. A nested
    mode qualifies when its (shape, stride) pairs chain column-major
    (stride[i+1] == stride[i] * shape[i])."""

    def flat(x):
        return sum((flat(e) for e in x), []) if isinstance(x, (tuple, list)) else [x]

    try:
        shapes = [int(v) for v in flat(layout.shape[mode])]
        strides = [int(v) for v in flat(layout.stride[mode])]
    except (TypeError, ValueError):  # dynamic layout: no static answer
        return None
    base, expected = None, None
    for sh, st in zip(shapes, strides):
        if sh == 1:
            continue
        if base is None:
            base = st
        elif st != expected:
            return None
        expected = st * sh
    return base


@cute.jit
def _lane_warp_info_n(tiled_copy, reference_src, tidx):
    """(lanes_in_N, warps_in_N, warp_n_idx, is_lane_n_leader) for N-direction
    reduces and exchanges (ColVecReduce, OnlineLSEReduce, GroupedColStatsBase).
    Asserts the contiguous power-of-2 N-lane group the butterfly protocols
    assume."""
    lane_layout_MN, warp_layout_MN = _get_lane_warp_layouts(tiled_copy, reference_src)
    lanes_in_N = const_expr(cute.size(lane_layout_MN, mode=[1]))
    warps_in_N = const_expr(cute.size(warp_layout_MN, mode=[1]))
    assert lanes_in_N == 1 << int(math.log2(lanes_in_N)), (
        "lanes_in_N must be a power of 2 for butterfly reduction"
    )
    if const_expr(lanes_in_N > 1):
        assert lane_layout_MN.stride[1] == 1, (
            "N-direction reduce needs contiguous N lanes (lane_layout stride[1] == 1)"
        )
    warp_idx = cute.arch.make_warp_uniform(tidx // cute.arch.WARP_SIZE)
    warp_n_idx = warp_layout_MN.get_hier_coord(warp_idx)[1]
    is_lane_n_leader = cute.arch.lane_idx() % lanes_in_N == 0
    return lanes_in_N, warps_in_N, warp_n_idx, is_lane_n_leader


class EpiSmemBytes(NamedTuple):
    """Shared-memory accounting for one epilogue op.

    unstaged: allocated once per CTA tile.
    d_stage: allocated per D/store epilogue stage.
    c_stage: allocated per C/load epilogue stage.
    """

    unstaged: int = 0
    d_stage: int = 0
    c_stage: int = 0

    def __add__(self, other):
        return EpiSmemBytes(
            self.unstaged + other.unstaged,
            self.d_stage + other.d_stage,
            self.c_stage + other.c_stage,
        )

    def __radd__(self, other):
        if other == 0:
            return self
        return self.__add__(other)


class EpiOp:
    """Base class for composable epilogue operations.

    Tile frame rule: per-tile device hooks take the tile the epilogue is framed on from
    ``ctx.tile_M/tile_N`` (begin) or ``tile_shape_mn`` (end_loop/end/store_setup/
    load_g2s_copy_fn), never from ``gemm.cta_tile_shape_mnk``: callers may run the
    epilogue on a sub-tile. Host-side sizing (smem_bytes) stays on the CTA tile.
    """

    # --- Value-port protocol (quack.epilogue.frontend fn frontend). fn_port is
    # THE declaration of how an op joins the fn's per-element dataflow (the
    # frontend never isinstance-dispatches); the resource lifecycle below
    # (begin/begin_loop/end_loop/end) stays the smem/TMA/flush protocol.
    #   "row" / "col" / "tile" / "scalar": built-in fragment kinds — the fn
    #            receives op.name as a per-element value (or the scalar), with
    #            the frontend's standard shape checks and swap-relabeling.
    #   "value": custom value-source op: the fn receives op.name per element;
    #            begin_loop's fragment must be elementwise congruent with the
    #            accumulator tile and DENSE (fn_prepare may densify).
    #   "apply": the fn receives op.name as a CALLABLE — `y = rope(acc)` — so the
    #            op's math slots into the fn's dataflow at a user-chosen point.
    #            fn_apply runs inside the (possibly vectorized) loop: index only
    #            dense per-loop-index state prepared in fn_prepare, and speak the
    #            scalar/F2/Pair value vocabulary.
    #   "sink":  the fn returns op.name; the frontend collects the values into a
    #            dense fragment and hands it to fn_sink_flush once per subtile
    #            (fragment-level, so sinks can do numerically smart things like
    #            one rescale per subtile instead of per element).
    #   None: not usable from the fn frontend (hand-written mixins only).
    fn_port = None
    is_mutated = False
    optional = False
    # Which GEMM output axes a reduce sink folds across within a CTA tile:
    # ColVecReduce folds N, RowVecReduce folds M, ScalarReduce folds both.
    # Drives varlen_m zero-fill TMA ragging (folds_m) and check_oob=False
    # tile-divisibility checks (folds_m / folds_n).
    folds_m = False
    folds_n = False
    # Optional sink / quantized-output capability defaults (subclasses override).
    check_oob = True
    sink_alloc_shape = None
    direction = None
    quant_output = None
    # True only for orientation-independent ops (safe in extra_ops without relabeling).
    swap_ab_invariant = False

    def swapped_op(self):
        """Return the kernel-coordinate op under ``swap_ab`` (or ``None`` if unsupported).

        Orientation-invariant ops (``Scalar``) and ops that transpose via
        ``FakeArgCtx.swapped`` (plain ``TileLoad`` / ``TileStore``) return
        ``self``; ``RowVecLoad`` / ``ColVecLoad`` return their dual. All other
        ops (including subclasses) fail closed with ``None`` unless they opt in.
        """
        return None

    @property
    def supports_swap_ab(self) -> bool:
        """True when this op has a valid transpose contract under ``swap_ab``."""
        return self.swapped_op() is not None

    def fn_prepare(self, gemm, state, paired):
        """Per-subtile port state derived from this op's begin_loop result.
        ``paired``: the fn loop runs per adjacent-N pair (values are Pairs)."""
        return state

    def fn_apply(self, gemm, pstate, i, value):
        raise NotImplementedError

    def fn_sink_flush(self, gemm, state, frag):
        """Fold a fragment of fn-produced values into this op's accumulator.
        ``state`` is the begin_loop result; ``frag`` is elementwise-congruent
        with the accumulator tile fragment."""
        raise NotImplementedError

    def __init__(self, name=None):
        self.name = name

    def bind_name(self, name: str):
        """Bind an unnamed default-value port marker (e.g. ``bias=RowVec()``) to
        its parameter name on ``@gemm_epilogue`` initialization."""
        if self.name == name:
            return self
        if self.name is not None:
            raise ValueError(f"op {self!r} is already named {self.name!r}, cannot bind to {name!r}")
        import copy as _copy

        cloned = _copy.copy(self)
        cloned.name = name
        return cloned

    def is_inactive_value(self, value) -> bool:
        """True when ``value`` means this optional port should compile out."""
        return value is None

    def config_key(self):
        """Picklable static configuration that affects generated code.

        Stateless ops inherit the empty key. Stateful ops must opt in
        explicitly: silently omitting an instance attribute would alias two
        semantically different epilogues in the persistent JIT cache.
        """
        extra = tuple(sorted(set(vars(self)) - {"name"}))
        if extra:
            raise NotImplementedError(
                f"{type(self).__name__} has static configuration {extra}; implement config_key()"
            )
        return ()

    def cache_key(self):
        return (
            type(self).__module__,
            type(self).__qualname__,
            self.name,
            self.config_key(),
        )

    def __quack_semantic_key__(self):
        # Fail-closed semantic-key protocol (quack.epilogue.frontend): op instances
        # captured by epilogue fns fingerprint as their cache identity.
        return self.cache_key()

    # --- Host-side: torch-arg schema (drives the generic plan/compile layer in
    # quack.gemm_runtime.host). Each op describes its own argument in three steps:
    # host_arg_key extracts a small picklable descriptor from the caller's torch
    # value (part of the jit_cache disk key), host_fake_arg rebuilds the fake
    # trace-time argument from that descriptor alone, and host_call_arg converts
    # the per-call torch value into what the compiled signature expects. ---
    def host_arg_key(self, value):
        """Picklable compile-key descriptor of the caller's value; None = absent
        (the op is filtered out of the compiled epilogue)."""
        if value is None:
            return None

        return (torch2cute_dtype_map[value.dtype], value.ndim)

    def is_absent_key(self, key) -> bool:
        """True when ``host_arg_key``'s descriptor means the op is compiled out."""
        return key is None

    def tile_n_valid(self, tile_n: int, value) -> bool:
        """True when ``tile_n`` satisfies this op's per-argument geometry constraint."""
        return True

    def sink_alloc_buffer(self, shape, device):
        """Allocate a fresh f32 buffer for an auto-allocated sink."""
        return torch.empty(shape, dtype=torch.float32, device=device)

    def sink_m_dims(self) -> Optional[tuple]:
        """Which dims of ``sink_alloc_shape`` (negative indices) are M itself, when every
        other dim is independent of M; None when the shape depends on M any other way
        (the default: a sink that does not say is checked against an exact M). Lets a
        launcher that knows M only as "some size" still check the buffer's shape."""
        return None

    def host_fake_arg(self, key, fctx):
        """Fake trace-time argument reconstructed from ``host_arg_key``'s
        descriptor. ``fctx`` is a quack.gemm_runtime.host.FakeArgCtx with the shared
        (m, n, k, l) sym ints and the batched/varlen_m flags."""
        return None

    def host_layout(self, key) -> Optional[Layout]:
        """How the kernel addresses this op's tensor argument, from ``host_arg_key``'s
        descriptor: what ``host_fake_arg`` compiles it for, and so what a launcher that
        binds the caller's tensor without the Python host must check of it. None for an
        argument that is not a tensor. Define it next to ``host_fake_arg``: an op whose
        class overrides one without the other is not bound that way."""
        return None

    def host_call_arg(self, value, key):
        """Per-call runtime argument matching the compiled signature."""
        return value

    def arg_spec_type(self, const=False):
        """Type annotation for this op's EpilogueArguments field. ``const``
        reflects host_arg_form: a Constexpr[...] annotation makes the TVM-FFI
        converter emit NO runtime argument (value baked at trace, None at
        call — see the converter patch in quack.cute_dsl_utils)."""
        return Optional[cute.Tensor]

    def host_arg_form(self, value):
        """Mint-key suffix for per-call arg FORMS that change the compiled
        signature (e.g. constexpr vs tensor); "" when there is one form."""
        return ""

    # --- Host-side: args → params ---
    def param_fields(self):
        """Return [(field_name, type, default), ...] for auto-generating EpilogueParams.
        Must match the keys returned by to_params()."""
        return []

    def to_params(self, gemm, args):
        """Convert this op's arg field(s) to param dict entries.
        Returns dict of {param_name: value}. Like EVT's to_underlying_arguments."""
        return {}

    def epi_m_major_score(self, arg_tensor, gemm):
        """Preference for epilogue subtile order. Positive prefers M-major, negative N-major."""
        return 0

    # --- Host-side: smem allocation ---
    def smem_bytes(self, arg_tensor, cta_tile_shape_mnk, epi_tile, warp_shape_mnk=None):
        """Bytes of smem needed by unstaged / D-stage / C-stage storage."""
        return EpiSmemBytes()

    def smem_struct_field(self, gemm, params):
        """Return (field_name, field_type) for @cute.struct, or None if no smem needed.
        params is the full EpilogueParams object."""
        return None

    def get_smem_tensor(self, gemm, params, storage_epi):
        """Extract smem tensor from storage.epi. Returns tensor or None.
        params is the full EpilogueParams object."""
        return None

    def tma_atoms(self, gemm, params):
        """Return list of TMA atoms for this op."""
        return []

    def is_tile_load(self):
        """Whether this op is a tile-sized epilogue input loaded through the C pipeline."""
        return False

    def is_tile_store(self):
        """Whether this op is a tile-sized epilogue output on the aux store path."""
        return False

    def load_g2s_copy_fn(
        self,
        gemm,
        params,
        smem_tensor,
        tile_coord_mnkl,
        varlen_manager,
        epi_pipeline,
        tile_shape_mn=None,
    ):
        """Return a per-subtile gmem->smem copy function, or None."""
        return None

    # --- Device-side: kernel execution ---
    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        """One-time per-tile setup. Returns state for begin_loop."""
        return None

    def begin_loop(self, gemm, state, epi_coord):
        """Per-subtile extraction. Returns value for epi_visit_subtile."""
        return state

    @cute.jit
    def load_s2r(self, gemm, param, state, stage_idx):
        """Issue this op's tile-load smem->register copy for one epilogue stage."""
        pass

    def end_loop_stage(
        self,
        gemm,
        param,
        state,
        epi_coord,
        epi_tile,
        tiled_copy_t2r,
        tiled_copy_r2s,
        tidx,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        """Per-subtile flush, phase 1: intra-warp reduce + smem staging.

        Returns None when this op has nothing to flush at this epi_coord,
        else ``(needs_barrier, finish_state)``. The driver (epi_end_loop)
        issues ONE shared epilogue barrier per subtile covering every op
        that staged — a multi-sink epilogue syncs once per flush, not once
        per sink (each sink stages into its own disjoint smem) — then calls
        ``end_loop_finish(finish_state)``. ``tile_shape_mn`` is the epilogue's
        frame (None: the CTA tile)."""
        return None

    def end_loop_finish(
        self,
        gemm,
        param,
        staged,
        tile_coord_mnkl,
        varlen_manager,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        """Per-subtile flush, phase 2 (after the driver's shared barrier):
        merge the smem-staged partials + write gmem."""
        pass

    def needs_async_fence(self):
        """Whether this op issues async copies that need a fence."""
        return False

    def end(
        self,
        gemm,
        param,
        state,
        epi_tile,
        tiled_copy_t2r,
        tiled_copy_r2s,
        tile_coord_mnkl,
        varlen_manager,
        tidx,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        """Cleanup after all subtiles (reductions, direct writes)."""
        pass


class Scalar(EpiOp):
    """Immediate or device scalar, resolved before the persistent tile loop. No smem."""

    fn_port = "scalar"

    @property
    def swap_ab_invariant(self) -> bool:
        return type(self) is Scalar

    def swapped_op(self):
        return self if type(self) is Scalar else None

    def __init__(self, name=None, dtype=None, neutral=None):
        super().__init__(name)
        self.dtype = dtype
        self.neutral = neutral

    def config_key(self):
        return (self.dtype,) if self.neutral is None else (self.dtype, self.neutral)

    def is_inactive_value(self, value) -> bool:
        if value is None:
            return True
        if self.neutral is not None and not isinstance(
            value, (torch.Tensor, torch.SymInt, torch.SymFloat, torch.SymBool)
        ):
            return value == self.neutral
        return False

    def _target_dtype(self):
        return self.dtype if self.dtype is not None else Float32

    def arg_spec_type(self, const=False):
        return Optional[(self.dtype or Float32) | cute.Tensor]

    def _validate_pointer_value(self, value):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"scalar '{self.name}' pointer value must be a torch.Tensor")
        if value.numel() != 1:
            raise ValueError(f"scalar '{self.name}' tensor must contain exactly one element")
        if not value.is_cuda:
            raise ValueError(f"scalar '{self.name}' tensor must be on CUDA")
        actual = torch2cute_dtype_map.get(value.dtype)
        target = self._target_dtype()
        if actual != target:
            raise TypeError(
                f"scalar '{self.name}' tensor must have dtype {target}, got {value.dtype}"
            )

    def host_key_for_mode(self, mode):
        return (("absent", "immediate", "pointer")[mode], self._target_dtype())

    def _decode_host_key(self, key):
        # Integer keys are accepted for the existing hand-written wrappers;
        # new callers use the self-describing (mode, dtype) form.
        return self.host_key_for_mode(key) if isinstance(key, int) else key

    # Scalar keys are the compile-time *mode*: 0 = absent (op compiled out),
    # 1 = host constant, 2 = device pointer. Variants with a non-trivial
    # neutral-folding rule (e.g. alpha == 1.0 -> absent) pass the mode as an
    # epi_key_overrides entry instead of relying on this default.
    def host_arg_key(self, value):
        if self.is_inactive_value(value):
            return self.host_key_for_mode(0)
        if isinstance(value, torch.Tensor):
            self._validate_pointer_value(value)
            return self.host_key_for_mode(2)
        return self.host_key_for_mode(1)

    def is_absent_key(self, key) -> bool:
        return key is None or self._decode_host_key(key)[0] == "absent"

    def host_fake_arg(self, key, fctx):
        mode, dtype = self._decode_host_key(key)
        if mode == "absent":
            return None
        if mode == "immediate":
            return dtype(0)
        from cutlass.cute.runtime import make_ptr

        return make_ptr(dtype, 0, cutlass.AddressSpace.gmem, assumed_align=4)

    def host_call_arg(self, value, key):
        mode, dtype = self._decode_host_key(key)
        if mode == "absent":
            return None
        if mode == "immediate":
            return dtype(value)
        self._validate_pointer_value(value)
        return value.data_ptr()

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: getattr(args, self.name)}

    def resolve(self, param):
        return utils.load_scalar_or_pointer(param, dtype=self._target_dtype())

    def begin(self, gemm, param, smem_tensor, ctx):
        return param


class VecLoad(EpiOp):
    """Base class for broadcast vector loads (row or col) via cp_async.

    Subclasses set `dim` to 0 (M/col) or 1 (N/row) and override `_get_gmem_vec`
    for varlen handling.
    """

    dim = None  # 0 for col (M), 1 for row (N)

    def host_layout(self, key):
        # begin() issues 32-bit copies: a single fp32/int32 can be arbitrarily strided.
        div = max(1, 32 // key[0].width)
        return Layout(div, -1 if div > 1 else None)

    def host_fake_arg(self, key, fctx):
        dtype, ndim = key
        vec_dim = fctx.n if self.dim == 1 else fctx.m
        shape = (fctx.l, vec_dim) if ndim == 2 else (vec_dim,)
        return make_fake_tensor(dtype, shape, *self.host_layout(key))

    @shape_only
    def host_validate(self, value, *, m, n, batch, varlen_m, **_):
        if type(self) not in (RowVecLoad, ColVecLoad):
            return
        vec_dim = n if self.dim == 1 else m
        batch_l = 1 if batch is None else batch
        if self.dim == 0 and varlen_m:
            if tuple(value.shape) != (vec_dim,):
                raise ValueError(
                    f"{self.name} must have shape ({vec_dim},) under varlen_m, "
                    f"got {tuple(value.shape)}"
                )
        elif value.ndim == 1:
            if value.shape[0] != vec_dim:
                raise ValueError(
                    f"{self.name} must have shape ({vec_dim},), got {tuple(value.shape)}"
                )
        elif value.ndim == 2:
            if tuple(value.shape) != (batch_l, vec_dim):
                raise ValueError(
                    f"{self.name} must have shape ({batch_l}, {vec_dim}), got {tuple(value.shape)}"
                )
        else:
            raise ValueError(f"{self.name} must be 1-D or 2-D, got shape {tuple(value.shape)}")

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: assume_stride_divisibility(getattr(args, self.name))}

    def _tile_size(self, cta_tile_shape_mnk):
        return cta_tile_shape_mnk[self.dim]

    def _broadcast_stride(self):
        # Row: stride (0,1) — broadcast along M. Col: stride (1,0) — broadcast along N.
        return (0, 1) if self.dim == 1 else (1, 0)

    def _tile_dim(self, ctx):
        return ctx.tile_N if self.dim == 1 else ctx.tile_M

    def _coord_idx(self):
        return 1 if self.dim == 1 else 0

    def smem_bytes(self, arg_tensor, cta_tile_shape_mnk, epi_tile, warp_shape_mnk=None):
        return EpiSmemBytes(
            unstaged=self._tile_size(cta_tile_shape_mnk) * (arg_tensor.element_type.width // 8)
        )

    def smem_struct_field(self, gemm, params):
        tensor = getattr(params, self.name)
        size = self._tile_size(gemm.cta_tile_shape_mnk)
        return (
            f"s_{self.name}",
            cute.struct.Align[cute.struct.MemRange[tensor.element_type, size], 16],
        )

    def get_smem_tensor(self, gemm, params, storage_epi):
        return getattr(storage_epi, f"s_{self.name}").get_tensor(
            cute.make_layout(self._tile_size(gemm.cta_tile_shape_mnk))
        )

    def needs_async_fence(self):
        return True

    def epi_m_major_score(self, arg_tensor, gemm):
        # It costs more registers (say 4x) to keep rowvec in register vs keeping colvec in register
        return 4 if self.dim == 1 else -1

    def _get_gmem_vec(self, param, ctx):
        """Get the global memory vector for this tile. Override for varlen."""
        if cute.rank(param) == 1:
            return param  # rank-1 (vec,): one vector shared across the batch
        return param[ctx.batch_idx, None]

    @cute.jit
    def _tile_limit(self, mVec, coord_idx, tile_dim, ctx):
        return min(cute.size(mVec, mode=[0]) - coord_idx * tile_dim, tile_dim)

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        dtype = param.element_type
        mVec = self._get_gmem_vec(param, ctx)
        # Concat-interleaved vectors have hierarchical mode 0 ((2, half), (half, 1)):
        # adjacent logical elements are `half` apart, so sub-32-bit dtypes cannot use
        # 32-bit cp.async (num_copy_elems >= 2). Fall back to elementwise CopyUniversalOp
        # into flat interleaved smem; the existing epilogue barrier orders the writes.
        is_concat = const_expr(isinstance(mVec.shape[0], tuple))
        use_async = const_expr(not (is_concat and dtype.width < 32))
        num_copy_elems = const_expr(max(32, dtype.width) // dtype.width if use_async else 1)
        thr_copy = copy_utils.tiled_copy_1d(
            dtype, ctx.num_epi_threads, num_copy_elems, is_async=use_async
        ).get_slice(ctx.tidx)
        tile_dim = self._tile_dim(ctx)
        coord_idx = ctx.tile_coord_mnkl[self._coord_idx()]
        gVec = cute.local_tile(mVec, (tile_dim,), (coord_idx,))
        tVgV = thr_copy.partition_S(gVec)
        tVsV = thr_copy.partition_D(smem_tensor)
        tVcV = thr_copy.partition_S(cute.make_identity_tensor(tile_dim))
        limit = self._tile_limit(mVec, coord_idx, tile_dim, ctx)
        for m in cutlass.range(cute.size(tVsV.shape[1]), unroll_full=True):
            if tVcV[0, m] < tile_dim:  # Guard to avoid writing beyond the smem we've allocated
                pred = cute.make_rmem_tensor(1, Boolean)
                pred[0] = tVcV[0, m] < limit
                cute.copy(thr_copy, tVgV[None, m], tVsV[None, m], pred=pred)
        tDsV = ctx.partition_for_epilogue_fn(
            cute.make_tensor(
                smem_tensor.iterator,
                cute.make_layout((ctx.tile_M, ctx.tile_N), stride=self._broadcast_stride()),
            )
        )
        if const_expr(ctx.tiled_copy_t2r is not None):
            tDsV = ctx.tiled_copy_r2s.retile(tDsV)
        # Pre-allocate register tensor reused across begin_loop calls
        tDsV_sub = cute.group_modes(tDsV, 3, cute.rank(tDsV))[None, None, None, 0]
        tDrV_cvt = cute.make_rmem_tensor(tDsV_sub.layout, gemm.acc_dtype)
        return [tDsV, tDrV_cvt]

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        tDsV, tDrV_cvt = state[0], state[1]
        should_load = Boolean(True)
        if const_expr(self.dim == 1):
            if const_expr(gemm.epi_m_major):
                should_load = epi_coord[0] == 0
        else:
            if const_expr(not gemm.epi_m_major):
                should_load = epi_coord[1] == 0
        if should_load:
            tDsV_cur = cute.group_modes(tDsV, 3, cute.rank(tDsV))[None, None, None, epi_coord]
            tDrV = cute.make_rmem_tensor(tDsV_cur.layout, tDsV_cur.element_type)
            cute.autovec_copy(cute.filter_zeros(tDsV_cur), cute.filter_zeros(tDrV))
            tDrV_cvt.store(tDrV.load().to(gemm.acc_dtype))
        return tDrV_cvt


class RowVecLoad(VecLoad):
    """Loads a row vector (N,) via cp_async, broadcasts along M with stride (0,1)."""

    dim = 1
    fn_port = "row"

    def swapped_op(self):
        return ColVecLoad(self.name) if type(self) is RowVecLoad else None


RowVec = RowVecLoad


class ColVecLoad(VecLoad):
    """Loads a col vector (M,) via cp_async, broadcasts along N with stride (1,0).

    Optimization: with N-major subtile loop, consecutive epi_n iterations for the same
    epi_m share the same column data. The smem→register copy only runs when epi_n == 0.
    Supports varlen_m via domain_offset.
    """

    dim = 0
    fn_port = "col"

    def swapped_op(self):
        return RowVecLoad(self.name) if type(self) is ColVecLoad else None

    @cute.jit
    def _get_gmem_vec(self, param, ctx):
        if const_expr(ctx.varlen_manager.varlen_m):
            # varlen: rank-1 (total_m,) concatenated vector, offset per sequence
            mVec = cute.domain_offset(
                (ctx.varlen_manager.params.cu_seqlens_m[ctx.batch_idx],), param
            )
        elif const_expr(cute.rank(param) == 2):
            mVec = param[ctx.batch_idx, None]
        else:
            mVec = param  # dense rank-1 (m,): one vector shared across the batch
        return mVec

    @cute.jit
    def _tile_limit(self, mVec, coord_idx, tile_dim, ctx):
        return min(
            ctx.varlen_manager.len_m(ctx.batch_idx) - coord_idx * tile_dim,
            tile_dim,
        )


ColVec = ColVecLoad


def _gated_epi_tile_fn(gemm, epi_tile):
    """Halve the N dimension of the epi_tile for gated postact."""
    if isinstance(epi_tile[1], cute.Layout):
        return (epi_tile[0], cute.recast_layout(2, 1, epi_tile[1]))
    return (epi_tile[0], epi_tile[1] // 2)


class TileStore(EpiOp):
    """Tile-sized output tensor stored via TMA (e.g. postact).

    Owns the whole device store path for its tensor: the arch-specific
    register-to-smem tiled copy, dtype conversion with per-op rounding, the
    gated halved-tile machinery (epi tile, STSM register permute, SM120 copy
    override, SM120 epi-tile override), the store predicate, and the
    smem-to-gmem TMA copy. The driver (gemm_base.epilogue) only sequences the
    hooks: ``store_setup`` once per CTA tile, ``store_convert`` once per
    subtile; each op derives everything from its own tensor, so multiple
    TileStores with mixed dtypes compose.

    Args:
        name: field name in EpilogueArguments/Params (e.g. "postact")
        epi_tile_fn: optional (gemm, epi_tile) -> epi_tile override
        gated: half-of-GEMM-N output paired over adjacent accumulator N lanes
            (implies the halved epi tile; 16-bit n-major only; tile_N % 32 on
            SM90)
        rounding: per-op RoundingMode override; None = the kernel-global
            ``gemm.rounding_mode`` (the legacy mixin behavior)
        store_pred_fn: optional ``(gemm, tile_coord_mnkl) -> Boolean``
            evaluated once per CTA tile; False skips this op's gmem store
            (e.g. GemmSymmetric skips the mirrored write on diagonal tiles)
        quant: optional quantize codec (BlockScaleFactorStore) for this
            output, declared where the output is declared. Declaration sugar:
            the EpiMod frontend lifts it into the op set (extra_ops), and the
            driver runs it on the final fragment right before store_convert
            (see gemm_base.epilogue and ComposableEpiMixin._epi_store_quant).
    """

    is_mutated = True

    def __init__(
        self,
        name,
        epi_tile_fn=None,
        gated=False,
        rounding=None,
        store_pred_fn=None,
        quant=None,
        optional=False,
    ):
        super().__init__(name)
        if gated and epi_tile_fn is None:
            epi_tile_fn = _gated_epi_tile_fn
        self.epi_tile_fn = epi_tile_fn
        self.gated = gated
        self.rounding = rounding
        self.store_pred_fn = store_pred_fn
        if quant is not None:
            assert getattr(quant, "quant_output", None) == name, (
                f"quantize codec for output {name!r} must declare output={name!r}"
            )
        self.quant = quant
        self.optional = bool(optional)

    def swapped_op(self):
        if (
            type(self) is TileStore
            and self.epi_tile_fn is None
            and not self.gated
            and self.store_pred_fn is None
            and self.quant is None
        ):
            return self
        return None

    def config_key(self):
        base = (
            _callable_config_key(self.epi_tile_fn),
            self.gated,
            self.rounding,
            _callable_config_key(self.store_pred_fn),
            self.quant.cache_key() if self.quant is not None else None,
        )
        return (*base, True) if self.optional else base

    def is_tile_store(self):
        return True

    def _tma_atom_key(self):
        return f"tma_atom_{self.name}"

    def _smem_layout_key(self):
        return f"epi_{self.name}_smem_layout_staged"

    def _epi_tile_key(self):
        return f"epi_tile_{self.name}"

    # Same gemm-stash pattern as TileLoad: LayoutEnum/dtype can't be recovered
    # from the TMA-prepared tensor in params, so to_params saves them for the
    # device-side hooks. The dtype is also a params field for smem_struct_field.
    def _layout_gemm_attr(self):
        return f"_tile_store_layout_{self.name}"

    def _dtype_gemm_attr(self):
        return f"_tile_store_dtype_{self.name}"

    def _dtype_field(self):
        return f"{self.name}_dtype"

    def host_arg_key(self, value):
        if value is None:
            return None

        major = "n" if value.stride(-1) == 1 else "m"
        return (torch2cute_dtype_map[value.dtype], major)

    def host_layout(self, key):
        # 16-byte aligned lines, along N or along M. A reshaped tile (epi_tile_fn) is
        # n-major by construction (asserted in to_params), whatever the key says.
        dtype, major = key
        n_major = major == "n" or self.epi_tile_fn is not None
        return Layout(div_for_dtype(dtype), -1 if n_major else -2)

    def host_fake_arg(self, key, fctx):
        dtype, major = key
        # A halved/reshaped tile (epi_tile_fn, e.g. gated postact) has an N
        # extent unrelated to the GEMM's n: use a fresh sym. Such tiles are
        # n-major by construction (asserted in to_params). Sub-byte (fp4)
        # tiles also need a fresh sym: their packed contiguous extent must be
        # statically divisible (the FFI packing check).
        if self.epi_tile_fn is not None or dtype.width < 8:
            n = cute.sym_int(divisibility=div_for_dtype(dtype))
        else:
            n = fctx.n
        batch = (fctx.l,) if (fctx.batched and not fctx.varlen_m) else ()
        if fctx.swapped:
            # Crossing order is caller-oriented (n_k, m_k); the caller-stride
            # major label flips with the shape order, so the layout's leading dim is
            # unchanged (both flips cancel). Transposed at trace time.
            assert self.epi_tile_fn is None, "swap_ab: reshaped tiles unsupported"
            shape = (*batch, fctx.n, fctx.m)
        else:
            shape = (*batch, fctx.m, n)
        return make_fake_tensor(dtype, shape, *self.host_layout(key))

    def param_fields(self):
        # Defaults are None so EpilogueParams can be constructed when this op is
        # filtered out (inactive). Active calls always set all five via to_params.
        return [
            (self._tma_atom_key(), object, None),
            (self.name, object, None),
            (self._smem_layout_key(), object, None),
            (self._epi_tile_key(), object, None),
            (self._dtype_field(), object, None),
        ]

    def to_params(self, gemm, args):
        tensor = getattr(args, self.name)
        layout = LayoutEnum.from_tensor(tensor)
        if self.gated:
            # The smem store path degrades to a universal SIMT copy for
            # narrow dtypes (get_smem_store_atom / SM100's get_smem_store_op),
            # so fp8/fp4 gated postact (quantized output) works on SM100 and
            # SM120 (the SM120 halved retile lays the narrow atom over the
            # 16-bit C-atom geometry, same as the fp8/fp4 D store); SM90's
            # STSM path remains 16-bit only.
            assert tensor.element_type.width == 16 or (
                gemm.arch in (100, 120) and tensor.element_type.width in (4, 8)
            ), "gated aux output must be 16-bit (or fp8/fp4 on SM100/SM120)"
            assert gemm.d_layout is None or gemm.d_layout.is_n_major_c()
            assert layout.is_n_major_c()
            if gemm.arch == 90:
                assert gemm.cta_tile_shape_mnk[1] % 32 == 0, (
                    "gated epilogue on SM90 requires tile_N divisible by 32"
                )
        setattr(gemm, self._layout_gemm_attr(), layout)
        setattr(gemm, self._dtype_gemm_attr(), tensor.element_type)
        epi_tile = gemm.epi_smem_tile()  # the storing warps' subtile (an operator's under runs_evt)
        if self.epi_tile_fn:
            epi_tile = self.epi_tile_fn(gemm, epi_tile)
        tma_atom, tma_tensor, smem_layout, epi_tile_out = setup_epi_tensor(
            gemm, tensor, epi_tile=epi_tile
        )
        return {
            self._tma_atom_key(): tma_atom,
            self.name: tma_tensor,
            self._smem_layout_key(): smem_layout,
            self._epi_tile_key(): epi_tile_out,
            self._dtype_field(): tensor.element_type,
        }

    def smem_bytes(self, arg_tensor, cta_tile_shape_mnk, epi_tile, warp_shape_mnk=None):
        if self.epi_tile_fn is not None:
            epi_tile = self.epi_tile_fn(None, epi_tile)
        # epi_tile may contain Layout entries (e.g. SM100 2-CTA CTA-M=64 (2,2)
        # warp layout), so extract the int shape first.
        return EpiSmemBytes(
            # multiply before dividing: sub-byte dtypes (fp4) would floor to 0
            d_stage=cute.size(cute.shape(epi_tile)) * arg_tensor.element_type.width // 8
        )

    def smem_struct_field(self, gemm, params):
        smem_layout = getattr(params, self._smem_layout_key())
        return (
            f"s_{self.name}",
            cute.struct.Align[
                cute.struct.MemRange[
                    getattr(params, self._dtype_field()),
                    cute.cosize(smem_layout),
                ],
                gemm.buffer_align_bytes,
            ],
        )

    def get_smem_tensor(self, gemm, params, storage_epi):
        smem_layout = getattr(params, self._smem_layout_key())
        return getattr(storage_epi, f"s_{self.name}").get_tensor(
            smem_layout.outer,
            swizzle=smem_layout.inner,
        )

    def tma_atoms(self, gemm, params):
        return [getattr(params, self._tma_atom_key())]

    def epi_tile_shape_override(self, arch, cta_tile_shape_mnk, atom_layout_mnk):
        """Static epi-tile override consulted from _setup_attributes (before
        params exist). SM120 gated: each N warp needs 32 elems so the halved
        postact keeps 16 per warp; tile_m may shrink to the M warp extent."""
        if not (self.gated and arch == 120):
            return None
        tile_m = math.gcd(atom_layout_mnk[0] * 16, cute.size(cta_tile_shape_mnk, mode=[0]))
        tile_n = math.gcd(atom_layout_mnk[1] * 8 * 4, cute.size(cta_tile_shape_mnk, mode=[1]))
        return (tile_m, tile_n)

    # --- Device-side store path (driven by gemm_base.epilogue) ---

    def _make_copy_atom_r2s(self, gemm, params, tiled_copy_t2r, dtype_override=None):
        """Build the register-to-shared copy atom for this output."""
        dtype = (
            dtype_override if dtype_override is not None else getattr(gemm, self._dtype_gemm_attr())
        )
        layout = getattr(gemm, self._layout_gemm_attr())
        if gemm.dist_op.runs_evt:
            # an operator's comm warps re-entering the epilogue on their own thread frame: no MMA
            # fragment (tmem load, stmatrix) to shape the atom on, the plain store
            return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype)
        if gemm.arch == 100:
            return blackwell_helpers.get_smem_store_op(
                layout, dtype, gemm.acc_dtype, tiled_copy_t2r
            )
        else:
            return copy_utils.get_smem_store_atom(
                dtype,
                transpose=layout != LayoutEnum.ROW_MAJOR,
                major_mode_size=cute.size(getattr(params, self._epi_tile_key()), mode=[1])
                // gemm.atom_layout_mnk[1],
            )

    def _make_tiled_copy_r2s(self, gemm, params, tiled_copy_r2s, tiled_copy_t2r):
        """Build the register-to-shared tiled copy for this output."""
        copy_atom_r2s = self._make_copy_atom_r2s(gemm, params, tiled_copy_t2r)
        if self.gated and gemm.arch == 120:
            # SM120 halved postact: retile through an N-doubled permuted MMA so
            # each warp's STSM lanes cover the halved tile contiguously. The
            # C-side atom is always the 16-bit STSM one — for narrow (fp8/fp4)
            # quantized postact it only provides the source-layout geometry
            # while copy_atom_r2s is the universal narrow atom, exactly like
            # the D path's tiled_copy_C_atom (see epilog_smem_copy_atom).
            copy_atom_postact_c = self._make_copy_atom_r2s(
                gemm, params, cutlass.Float16, dtype_override=cutlass.Float16
            )
            # dummy tiled mma: only its C-side (M, N) fragment geometry is
            # consumed, which is identical for every mma.sync inst K and
            # operand width — so build it 16-bit even for fp8/blockscaled
            # GEMMs (MmaF16BF16Op rejects fp8 dtypes and inst K 32)
            dummy_dtype = gemm.a_dtype if gemm.a_dtype.width == 16 else cutlass.BFloat16
            op = warp.MmaF16BF16Op(dummy_dtype, gemm.acc_dtype, (16, 8, 16))
            tC = cute.make_layout(gemm.atom_layout_mnk)
            atom_m, atom_n, atom_k = gemm.atom_layout_mnk
            permutation_mnk = (
                gemm.mma_inst_mnk[0] * atom_m,
                gemm.mma_inst_mnk[1] * atom_n * 2,
                16 * atom_k,
            )
            tiled_mma_gated_postact = cute.make_tiled_mma(op, tC, permutation_mnk=permutation_mnk)
            tiled_copy_c_atom = cute.make_tiled_copy_C_atom(
                copy_atom_postact_c, tiled_mma_gated_postact
            )
            return cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_c_atom)
        if self.gated and gemm.arch == 100:
            # Gated aux is half of D's N, but make_tiled_copy_S inherits D's full-N
            # tiler and over-emits 2x — harmless under (4,1) (stride-0 duplicate),
            # corrupting under (2,2) (cta_tile_m=64 + 2-CTA). Retile from aux's own
            # tile: one thread per (M row, N warp) = the tmem_load ownership of regs.
            cta_tile_aux_m = gemm.cta_tile_shape_mnk[0]
            _, num_n_warps, _ = gemm.epi_smem_warp_shape_mnk()
            assert cta_tile_aux_m * num_n_warps == gemm.num_epi_warps * cute.arch.WARP_SIZE, (
                f"gated aux store on SM100 needs one M row per epilogue thread, but "
                f"cta_tile_m={cta_tile_aux_m} x num_n_warps={num_n_warps} != "
                f"{gemm.num_epi_warps * cute.arch.WARP_SIZE} threads. tile_m=64 without 2-CTA "
                f"gives 16 tmem datapaths per warp and is already wrong there without this "
                f"branch too (pre-existing, unfixed). Use tile_m=128 or 256."
            )
            # Index [1] first: on SM100 both epi-tile modes are Layouts, not ints.
            epi_tile_aux_n = cute.size(getattr(params, self._epi_tile_key())[1])
            assert epi_tile_aux_n % num_n_warps == 0, (
                f"gated aux epi tile N={epi_tile_aux_n} must split evenly across "
                f"{num_n_warps} N warps"
            )
            thr_layout = cute.make_layout((cta_tile_aux_m, num_n_warps), stride=(1, cta_tile_aux_m))
            val_layout = cute.make_layout((1, epi_tile_aux_n // num_n_warps))
            return cute.make_tiled_copy_tv(copy_atom_r2s, thr_layout, val_layout)
        return cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_r2s)

    def store_setup(
        self,
        gemm,
        params,
        smem_tensor,
        tiled_copy_r2s,
        tiled_copy_t2r,
        tile_coord_mnkl,
        varlen_manager,
        tidx,
        tile_shape_mn=None,
    ):
        """Per-tile setup. Returns the tail of the driver's store context
        ``(tiled_copy_r2s, tRS_sAux, copy_fn, store_pred)`` where store_pred
        is None (always store) or a per-tile Boolean (the mixin prepends the
        op itself and its quantize codec — see gemm_base.epilogue).
        ``tile_shape_mn`` is the epilogue's frame (None: the CTA tile)."""
        tiled_copy_aux_r2s = self._make_tiled_copy_r2s(gemm, params, tiled_copy_r2s, tiled_copy_t2r)
        tRS_sAux = tiled_copy_aux_r2s.get_slice(tidx).partition_D(smem_tensor)
        batch_idx = tile_coord_mnkl[3]
        if tile_shape_mn is None:
            tile_shape_mn = gemm.cta_tile_shape_mnk[:2]
        if self.gated:
            m, n = tile_shape_mn
            tile_shape_mn = (m, n // 2)
        copy_aux, _, _ = gemm.epilog_gmem_copy_and_partition(
            getattr(params, self._tma_atom_key()),
            varlen_manager.offset_batch_epi(getattr(params, self.name), batch_idx),
            tile_shape_mn,
            getattr(params, self._epi_tile_key()),
            smem_tensor,
            tile_coord_mnkl,
        )
        pred = self.store_pred_fn(gemm, tile_coord_mnkl) if self.store_pred_fn else None
        return (tiled_copy_aux_r2s, tRS_sAux, copy_aux, pred)

    @cute.jit
    def store_convert(
        self, gemm, tRS_rAuxOut, sr_seed, tidx, tile_coord_mnkl, num_prev_subtiles, epi_idx
    ):
        """Convert one subtile's values from acc_dtype to this op's storage
        dtype (per-op rounding), plus the gated STSM register permute."""
        dtype = getattr(gemm, self._dtype_gemm_attr())
        rounding = self.rounding if self.rounding is not None else gemm.rounding_mode
        if const_expr(self.gated and gemm.arch in (90, 120) and dtype.width < 16):
            # The store TV follows the 16-bit STSM C-atom contract (see
            # _make_tiled_copy_r2s); narrow (fp8/fp4) quantized postact
            # applies the same register permute at fp32 granularity
            # BEFORE the convert (after quantize — placement only).
            layout_utils.permute_gated_Cregs_f32(tRS_rAuxOut)
        if const_expr(
            rounding == RoundingMode.RS
            and tRS_rAuxOut.element_type == cutlass.Float32
            and dtype in SR_STORE_DTYPES
        ):
            seed = epilogue_aux_out_sr_seed(sr_seed, tile_coord_mnkl, num_prev_subtiles + epi_idx)
            tRS_rAuxOut_out = convert_f32_frag_sr(tRS_rAuxOut, dtype, seed, tidx)
        else:
            tRS_rAuxOut_out = tRS_rAuxOut.to(dtype)
        if const_expr(self.gated and gemm.arch in (90, 120) and dtype.width == 16):
            # The STSM store contract's register permute (16-bit prmt form).
            layout_utils.permute_gated_Cregs_b16(tRS_rAuxOut_out)
        return tRS_rAuxOut_out

    @cute.jit
    def store_r2s(self, gemm, tiled_copy, frag_out, tRS_s_stage, tidx):
        """Copy one converted subtile from registers to this op's smem stage."""
        # Need contiguous for Sm80 and Sm120 where acc layout is ((2, 2), MMA_M, MMA_N)
        cute.copy(tiled_copy, tiled_copy.retile(frag_out).contiguous(), tRS_s_stage)


class DStore(EpiOp):
    """The main D output's device store path, as a store op.

    D's host plumbing stays kernel-owned — the TMA atom, the staged smem
    layout, and the ``sD`` struct field feed tile/stage sizing, split-K's
    workspace re-pointing, and ``add_to_output`` — so unlike TileStore this op
    has no host hooks and does not live in ``_epi_ops``. The driver
    (gemm_base.epilogue) assembles its store context directly from the
    kernel-built pieces (tiled_copy_r2s, tRS_sD, copy_D); this op owns the
    convert (kernel-global rounding, D's stochastic-rounding seed) and the
    register-to-smem copy (including SM90's fp32 pair-XOR STS.32 path), so
    every stored output — D included — flows through the same
    store_convert / store_r2s hooks and the same quantize seam.
    """

    is_mutated = True

    def __init__(self):
        super().__init__("D")

    @cute.jit
    def store_convert(
        self, gemm, tRS_rD, sr_seed, tidx, tile_coord_mnkl, num_prev_subtiles, epi_idx
    ):
        """Convert one subtile of tRS_rD from acc_dtype to d_dtype."""
        dtype = gemm.d_dtype
        if const_expr(
            gemm.rounding_mode == RoundingMode.RS
            and tRS_rD.element_type == cutlass.Float32
            and dtype in SR_STORE_DTYPES
        ):
            seed = epilogue_sr_seed(sr_seed, tile_coord_mnkl, num_prev_subtiles + epi_idx)
            tRS_rD_out = convert_f32_frag_sr(tRS_rD, dtype, seed, tidx)
        elif const_expr(tRS_rD.element_type != dtype):
            tRS_rD_out = tRS_rD.to(dtype)
        else:
            tRS_rD_out = tRS_rD
        return tRS_rD_out

    @cute.jit
    def store_r2s(self, gemm, tiled_copy, frag_out, tRS_s_stage, tidx):
        if const_expr(gemm.epi_r2s_pair_xor()):
            # fp32 n-major D whose smem swizzle 2-way-conflicts vectorized
            # STS.64: pair-exchanged STS.32 (frag_out is the unconverted f32
            # fragment — pair_xor implies d_dtype == acc_dtype).
            copy_utils.cvt_copy_pair_xor_sts32(frag_out, tRS_s_stage, tidx)
        else:
            # frag_out is tRS_rD (already retiled by the kernel) or its
            # converted same-layout copy: no retile needed.
            cute.copy(tiled_copy, frag_out, tRS_s_stage)


class _TileLoadState(NamedTuple):
    """Per-tile register state produced by TileLoad.begin and consumed by load_s2r /
    begin_loop. tRS_rTile is the register tile partitioned to match tRS_rD's layout;
    tSR_sTile / tSR_rTile drive the per-stage smem→register copy."""

    tiled_copy_s2r: object
    tRS_rTile: object
    tSR_rTile: object
    tSR_sTile: object


class TileLoad(EpiOp):
    """Tile-sized auxiliary input loaded through the epilogue load pipeline.

    TileLoad uses the same staged gmem->smem->register pipeline as GEMM's C operand,
    but it is exposed to the epilogue as ``epi_loop_tensors[name]`` instead of as
    ``tRS_rC``. That lets custom epilogues consume extra MxN tensors without using
    the GEMM C argument.

    Its shared memory is accounted as ``EpiSmemBytes.c_stage``, so it is allocated
    per epilogue load stage. Multiple TileLoads are supported: each has its own TMA
    descriptor and smem buffer, and the pipeline transaction count includes C plus
    all enabled TileLoad buffers. Supported on SM90, SM100, and SM120.
    """

    fn_port = "tile"

    def __init__(self, name=None, epi_tile_fn=None):
        super().__init__(name)
        self.epi_tile_fn = epi_tile_fn

    def swapped_op(self):
        return self if type(self) is TileLoad and self.epi_tile_fn is None else None

    def config_key(self):
        return (_callable_config_key(self.epi_tile_fn),)

    def _tma_atom_key(self):
        return f"tma_atom_{self.name}"

    def _smem_layout_key(self):
        return f"epi_{self.name}_smem_layout_staged"

    def _epi_tile_key(self):
        return f"epi_tile_{self.name}"

    # The original LayoutEnum and element_type can't be recovered from the
    # TMA-prepared tensor that ends up in params (`from_tensor` returns a typing
    # annotation post-TMA, not a Numeric class). We stash both on the gemm at
    # to_params time and read them back in begin(). The dtype is also exposed on
    # the params dataclass for smem_struct_field.
    def _layout_gemm_attr(self):
        return f"_tile_load_layout_{self.name}"

    def _dtype_gemm_attr(self):
        return f"_tile_load_dtype_{self.name}"

    def _dtype_field(self):
        return f"{self.name}_dtype"

    # Same host schema as TileStore: an (m, n[, l]) tile keyed by dtype + major.
    host_arg_key = TileStore.host_arg_key
    host_layout = TileStore.host_layout
    host_fake_arg = TileStore.host_fake_arg

    def param_fields(self):
        # Defaults are None so EpilogueParams can be constructed when this op is
        # filtered out (inactive). Active calls always set all five via to_params.
        return [
            (self._tma_atom_key(), object, None),
            (self.name, object, None),
            (self._smem_layout_key(), object, None),
            (self._epi_tile_key(), object, None),
            (self._dtype_field(), object, None),
        ]

    def to_params(self, gemm, args):
        tensor = getattr(args, self.name)
        setattr(gemm, self._layout_gemm_attr(), LayoutEnum.from_tensor(tensor))
        setattr(gemm, self._dtype_gemm_attr(), tensor.element_type)
        epi_tile = self.epi_tile_fn(gemm, gemm.epi_tile) if self.epi_tile_fn else None
        tma_atom, tma_tensor, smem_layout, epi_tile_out = setup_epi_tensor(
            gemm,
            tensor,
            epi_tile=epi_tile,
            op_type="load",
            stage=gemm.epi_c_stage,
            zero_fill=gemm.epilogue_zero_fill_varlen_m(args),
        )
        return {
            self._tma_atom_key(): tma_atom,
            self.name: tma_tensor,
            self._smem_layout_key(): smem_layout,
            self._epi_tile_key(): epi_tile_out,
            self._dtype_field(): tensor.element_type,
        }

    def is_tile_load(self):
        return True

    def smem_bytes(self, arg_tensor, cta_tile_shape_mnk, epi_tile, warp_shape_mnk=None):
        if self.epi_tile_fn is not None:
            epi_tile = self.epi_tile_fn(None, epi_tile)
        # epi_tile may contain Layout entries (e.g. SM100 2-CTA CTA-M=64 (2,2)
        # warp layout); extract the int shape first.
        return EpiSmemBytes(
            # multiply before dividing: sub-byte dtypes (fp4) would floor to 0
            c_stage=cute.size(cute.shape(epi_tile)) * arg_tensor.element_type.width // 8
        )

    def smem_struct_field(self, gemm, params):
        smem_layout = getattr(params, self._smem_layout_key())
        dtype = getattr(params, self._dtype_field())
        return (
            f"s_{self.name}",
            cute.struct.Align[
                cute.struct.MemRange[dtype, cute.cosize(smem_layout)],
                gemm.buffer_align_bytes,
            ],
        )

    def get_smem_tensor(self, gemm, params, storage_epi):
        smem_layout = getattr(params, self._smem_layout_key())
        return getattr(storage_epi, f"s_{self.name}").get_tensor(
            smem_layout.outer,
            swizzle=smem_layout.inner,
        )

    def tma_atoms(self, gemm, params):
        return [getattr(params, self._tma_atom_key())]

    def load_g2s_copy_fn(
        self,
        gemm,
        params,
        smem_tensor,
        tile_coord_mnkl,
        varlen_manager,
        epi_pipeline,
        tile_shape_mn=None,
    ):
        tensor = getattr(params, self.name)
        batch_idx = tile_coord_mnkl[3]
        copy_tile_fn, _, _ = gemm.epilog_gmem_copy_and_partition(
            getattr(params, self._tma_atom_key()),
            varlen_manager.offset_batch_epi(tensor, batch_idx),
            tile_shape_mn if tile_shape_mn is not None else gemm.cta_tile_shape_mnk[:2],
            getattr(params, self._epi_tile_key()),
            smem_tensor,
            tile_coord_mnkl,
        )
        return copy_utils.tma_producer_copy_fn(copy_tile_fn, epi_pipeline)

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        assert gemm.arch in (90, 100, 120), "TileLoad requires the SM90/SM100/SM120 epilogue path"
        assert ctx.tRS_rD_layout is not None
        smem_load_ref = ctx.tiled_copy_t2r if const_expr(gemm.arch == 100) else gemm.tiled_mma
        tiled_copy_s2r, tRS_rTile, tSR_rTile, tSR_sTile = gemm.epilog_smem_load_and_partition(
            smem_load_ref,
            getattr(gemm, self._layout_gemm_attr()),
            getattr(gemm, self._dtype_gemm_attr()),
            smem_tensor,
            ctx.tRS_rD_layout,
            ctx.tidx,
        )
        # Shape: (s2r-copy-handle, register-tile-as-rD-layout, smem→r retile target,
        # smem→r staged source). begin_loop returns tRS_rTile; load_s2r uses the rest.
        return _TileLoadState(tiled_copy_s2r, tRS_rTile, tSR_rTile, tSR_sTile)

    @cute.jit
    def load_s2r(self, gemm, param, state, stage_idx):
        cute.copy(
            state.tiled_copy_s2r,
            state.tSR_sTile[None, None, None, stage_idx],
            state.tSR_rTile,
        )

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        return state.tRS_rTile


Tile = TileLoad


@cute.jit
def _vec_reduce_combine(a, b, combine, xorsign_abs=False):
    if const_expr(combine == "add"):
        return a + b
    if const_expr(combine == "min"):
        return cute.arch.fmin(a, b, nan=True)
    return cute.arch.fmax(a, b, abs=xorsign_abs, nan=True)


@cute.jit
def _abs_f32_or_f32x2(x):
    if const_expr(isinstance(x, tuple)):
        return (cute.math.absf(x[0]), cute.math.absf(x[1]))
    return cute.math.absf(x)


@cute.jit
def colvec_reduce_accumulate(
    gemm,
    tDrReduce,
    tRS_rInput,
    transform_fn=None,
    rScale=None,
    combine="add",
    transform=None,
):
    """Accumulate into a ColVecReduce buffer.

    ``combine`` is the associative monoid ("add", "max", or "min"); ``transform``
    is an optional elementwise pre-map ("sq" for x^2, "abs" for |x|).
    If ``rScale`` is provided (combine="add", transform=None), accumulates
    ``input * rScale`` using packed mul/fma on SM100.
    """
    if const_expr(combine != "add"):
        assert transform_fn is None and rScale is None, "max/min combines take the input directly"
        xorsign_abs = const_expr(combine == "max" and transform == "abs")
        min_abs = const_expr(combine == "min" and transform == "abs")
        if const_expr(tDrReduce is not None):
            for i in cutlass.range(cute.size(tDrReduce), unroll_full=True):
                v = cute.math.absf(tRS_rInput[i]) if const_expr(min_abs) else tRS_rInput[i]
                tDrReduce[i] = _vec_reduce_combine(
                    tDrReduce[i], v, combine, xorsign_abs=xorsign_abs
                )
        return
    if const_expr(transform == "sq"):
        assert transform_fn is None and rScale is None
        rScale = tRS_rInput
    elif const_expr(transform == "abs"):
        assert transform_fn is None and rScale is None
        transform_fn = _abs_f32_or_f32x2
    if const_expr(tDrReduce is not None):
        if const_expr(transform_fn is None):
            transform_fn = lambda x: x
        if const_expr(gemm.arch != 100):
            for i in cutlass.range(cute.size(tDrReduce), unroll_full=True):
                val = transform_fn(tRS_rInput[i])
                tDrReduce[i] += val * rScale[i] if const_expr(rScale is not None) else val
        else:
            tDrReduce_mn = layout_utils.convert_layout_zero_stride(tDrReduce, tDrReduce.layout)
            tRS_rInput_mn = layout_utils.convert_layout_zero_stride(tRS_rInput, tDrReduce.layout)
            if const_expr(rScale is not None):
                rScale_mn = layout_utils.convert_layout_zero_stride(rScale, tDrReduce.layout)
            for m in cutlass.range(cute.size(tDrReduce_mn, mode=[0]), unroll_full=True):
                inp = lambda n: (tRS_rInput_mn[m, 2 * n], tRS_rInput_mn[m, 2 * n + 1])
                val0 = transform_fn(inp(0))
                assert cute.size(tDrReduce_mn, mode=[1]) % 2 == 0
                if const_expr(rScale is not None):
                    row_sum = cute.arch.mul_packed_f32x2(val0, (rScale_mn[m, 0], rScale_mn[m, 1]))
                else:
                    row_sum = val0
                for n in cutlass.range(1, cute.size(tDrReduce_mn, mode=[1]) // 2, unroll_full=True):
                    val = transform_fn(inp(n))
                    if const_expr(rScale is not None):
                        row_sum = cute.arch.fma_packed_f32x2(
                            val, (rScale_mn[m, 2 * n], rScale_mn[m, 2 * n + 1]), row_sum
                        )
                    else:
                        row_sum = cute.arch.add_packed_f32x2(val, row_sum)
                tDrReduce_mn[m, 0] += row_sum[0] + row_sum[1]


@cute.jit
def rowvec_reduce_accumulate(
    gemm,
    tDrReduce,
    tRS_rInput,
    transform_fn=None,
    rScale=None,
    combine="add",
    transform=None,
):
    """Accumulate into a RowVecReduce buffer.

    Reduces along M dimension, keeping N. The zero-stride layout on M ensures
    elements at different M positions but same N column accumulate correctly.
    ``combine`` is "add", "max", or "min"; ``transform`` is None, "sq", or "abs".
    """
    if const_expr(combine != "add"):
        assert transform_fn is None and rScale is None, "max/min combines take the input directly"
        xorsign_abs = const_expr(combine == "max" and transform == "abs")
        min_abs = const_expr(combine == "min" and transform == "abs")
        if const_expr(tDrReduce is not None):
            for i in cutlass.range(cute.size(tDrReduce), unroll_full=True):
                v = cute.math.absf(tRS_rInput[i]) if const_expr(min_abs) else tRS_rInput[i]
                tDrReduce[i] = _vec_reduce_combine(
                    tDrReduce[i], v, combine, xorsign_abs=xorsign_abs
                )
        return
    if const_expr(transform == "sq"):
        assert transform_fn is None and rScale is None
        rScale = tRS_rInput
    elif const_expr(transform == "abs"):
        assert transform_fn is None and rScale is None
        transform_fn = _abs_f32_or_f32x2
    if const_expr(tDrReduce is not None):
        if const_expr(transform_fn is None):
            transform_fn = lambda x: x
        if const_expr(gemm.arch != 100):
            for i in cutlass.range(cute.size(tDrReduce), unroll_full=True):
                val = transform_fn(tRS_rInput[i])
                tDrReduce[i] += val * rScale[i] if const_expr(rScale is not None) else val
        else:
            # Keep CUTLASS's linear fragment indexing, but use packed f32x2 arithmetic
            # for any transform that accepts and returns an f32x2 tuple.
            # We have to be careful to avoid tDrReduce[2 * i] and tDrReduce[2 * i + 1] aliasing
            # each other. For SM100, tDrReduce has layout ((32,1),1,1):((1,0),0,0) or
            # (((2,2,4),1),2,1):(((1,0,8),0),0,0), so this works. But it's error-prone.
            for i in cutlass.range(cute.size(tRS_rInput) // 2, unroll_full=True):
                acc = (tDrReduce[2 * i], tDrReduce[2 * i + 1])
                val = (tRS_rInput[2 * i], tRS_rInput[2 * i + 1])
                val = transform_fn(val)
                if const_expr(rScale is not None):
                    scale = (rScale[2 * i], rScale[2 * i + 1])
                    tDrReduce[2 * i], tDrReduce[2 * i + 1] = cute.arch.fma_packed_f32x2(
                        val, scale, acc
                    )
                else:
                    tDrReduce[2 * i], tDrReduce[2 * i + 1] = cute.arch.add_packed_f32x2(val, acc)
            if const_expr(cute.size(tRS_rInput) % 2 != 0):
                i = cute.size(tRS_rInput) - 1
                val = transform_fn(tRS_rInput[i])
                tDrReduce[i] += val * rScale[i] if const_expr(rScale is not None) else val


class _ReduceOp:
    """Per-monoid reduction algebra composed into VecReduce and ScalarReduce.

    Plain Python methods (no @cute.jit): dispatch on transform/arch runs at
    trace time so only the active branch emits IR, while VecReduce/ScalarReduce
    stay op-agnostic.
    """

    combine: str = ""
    __slots__ = ("transform", "zero_is_identity", "identity")

    def __init__(self, transform: Optional[str]):
        self.transform = transform

    def atomic_store(self, ptr, val):
        raise NotImplementedError(f"atomic_store not implemented for combine={self.combine!r}")


class _AddReduce(_ReduceOp):
    combine = "add"

    def __init__(self, transform: Optional[str]):
        super().__init__(transform)
        self.zero_is_identity = True
        self.identity = 0.0

    def host_reduce(self, partials, dim):
        return partials.sum(dim=dim)

    def fold_pair(self, acc0, acc1, v0, v1, s_pair, arch):
        if arch == 100:
            if self.transform == "sq":
                return cute.arch.fma_packed_f32x2((v0, v1), (v0, v1), (acc0, acc1))
            if self.transform == "abs":
                return cute.arch.add_packed_f32x2(
                    (cute.math.absf(v0), cute.math.absf(v1)), (acc0, acc1)
                )
            if s_pair is not None:
                return cute.arch.fma_packed_f32x2((v0, v1), s_pair, (acc0, acc1))
            return cute.arch.add_packed_f32x2((v0, v1), (acc0, acc1))
        if self.transform == "sq":
            return acc0 + v0 * v0, acc1 + v1 * v1
        if self.transform == "abs":
            return acc0 + cute.math.absf(v0), acc1 + cute.math.absf(v1)
        if s_pair is not None:
            return acc0 + v0 * s_pair[0], acc1 + v1 * s_pair[1]
        return acc0 + v0, acc1 + v1

    def fold_scalar(self, acc, v, scale, arch):
        if self.transform == "sq":
            return acc + v * v
        if self.transform == "abs":
            return acc + cute.math.absf(v)
        return acc + (v * scale if scale is not None else v)

    def merge_lanes(self, acc0, acc1, arch):
        return acc0 + acc1

    def warp_reduce(self, val):
        return warp_reduce(val, operator.add, dtype=Float32)

    def merge_warps(self, a, b):
        return a + b


class _MaxReduce(_ReduceOp):
    combine = "max"

    def __init__(self, transform: Optional[str]):
        super().__init__(transform)
        self.zero_is_identity = transform == "abs"
        self.identity = 0.0 if self.zero_is_identity else -math.inf

    def host_reduce(self, partials, dim):
        return partials.amax(dim=dim)

    def fold_pair(self, acc0, acc1, v0, v1, s_pair, arch):
        # SM100: fmax(acc, absf(x)) fuses into 3-input FMNMX3.ABS.
        # Off SM100: fmax(acc, x, abs=True) uses max.xorsign.abs to skip
        # per-element absf; the XOR sign is cleared once in warp_reduce.
        is_abs = self.transform == "abs"
        xorsign = is_abs and arch != 100
        if is_abs and arch == 100:
            v0, v1 = cute.math.absf(v0), cute.math.absf(v1)
        return (
            cute.arch.fmax(acc0, v0, abs=xorsign, nan=True),
            cute.arch.fmax(acc1, v1, abs=xorsign, nan=True),
        )

    def fold_scalar(self, acc, v, scale, arch):
        is_abs = self.transform == "abs"
        xorsign = is_abs and arch != 100
        if is_abs and arch == 100:
            v = cute.math.absf(v)
        return cute.arch.fmax(acc, v, abs=xorsign, nan=True)

    def merge_lanes(self, acc0, acc1, arch):
        xorsign = self.transform == "abs" and arch != 100
        return cute.arch.fmax(acc0, acc1, abs=xorsign, nan=True)

    def warp_reduce(self, val):
        return warp_reduce(
            val, cute.arch.fmax, dtype=Float32, abs=self.transform == "abs", nan=True
        )

    def merge_warps(self, a, b):
        return cute.arch.fmax(a, b, nan=True)

    def atomic_store(self, ptr, val):
        if self.transform == "abs":
            # absf clears bit 31 (incl. -NaN -> +NaN), so sign_bit=False emits
            # one ATOMG.MAX.S32 and propagates NaN.
            _ = cute.arch.atomic_fmax(ptr, cute.math.absf(val), sign_bit=False)
        else:
            # Canonicalize any NaN to +qNaN (sign bit 0) so atomic_fmax
            # propagates NaN across all positive/negative/inf values.
            val_canon = cutlass.select_(val == val, val, Float32(math.nan))
            _ = cute.arch.atomic_fmax(ptr, val_canon)


class _MinReduce(_ReduceOp):
    combine = "min"

    def __init__(self, transform: Optional[str]):
        super().__init__(transform)
        self.zero_is_identity = False
        self.identity = math.inf

    def host_reduce(self, partials, dim):
        return partials.amin(dim=dim)

    def fold_pair(self, acc0, acc1, v0, v1, s_pair, arch):
        if self.transform == "abs":
            v0, v1 = cute.math.absf(v0), cute.math.absf(v1)
        return cute.arch.fmin(acc0, v0, nan=True), cute.arch.fmin(acc1, v1, nan=True)

    def fold_scalar(self, acc, v, scale, arch):
        if self.transform == "abs":
            v = cute.math.absf(v)
        return cute.arch.fmin(acc, v, nan=True)

    def merge_lanes(self, acc0, acc1, arch):
        return cute.arch.fmin(acc0, acc1, nan=True)

    def warp_reduce(self, val):
        return warp_reduce(val, cute.arch.fmin, dtype=Float32, nan=True)

    def merge_warps(self, a, b):
        return cute.arch.fmin(a, b, nan=True)


_REDUCE_OPS = {"add": _AddReduce, "max": _MaxReduce, "min": _MinReduce}


def _make_reduce_op(combine: str, transform: Optional[str], scaled: bool = False) -> _ReduceOp:
    if combine not in _REDUCE_OPS:
        raise ValueError(f"unsupported combine {combine!r}")
    if transform not in (None, "sq", "abs"):
        raise ValueError(f"unsupported transform {transform!r}")
    if combine != "add" and transform == "sq":
        raise ValueError(
            f"transform='sq' with combine={combine!r} is unsupported; "
            f"use combine={combine!r}, transform='abs'"
        )
    if scaled and (combine != "add" or transform is not None):
        raise ValueError("scaled reduces only support combine='add' with transform=None")
    return _REDUCE_OPS[combine](transform)


class VecReduce(EpiOp):
    """Base class for row/column vector reductions.

    ``combine`` is the associative monoid: "add" (default), "max", or "min".
    ``transform`` is an optional elementwise pre-map: None (identity), "sq"
    (x^2, fused FMA with combine="add"), or "abs" (|x|; with combine="max",
    folds with PTX max.xorsign.abs and clears its XOR-derived sign once at the
    final store).

    Out-of-bounds accumulator elements are zero (predicated loads), which is
    the fold identity whenever ``zero_is_identity()`` holds (combine="add", or
    combine="max" with transform="abs"). Otherwise (signed max, or any min)
    OOB elements are masked to ``-inf`` / ``+inf`` via a per-element coordinate
    select (``check_oob``, on by default). Pass ``check_oob=False`` to compile
    it out when the reduce dim is known tile-divisible; the frontend host
    rejects ragged shapes then.
    """

    dim = 0  # 0 for colvec output along M, 1 for rowvec output along N
    epi_m_major_preference = 0
    fn_port = "sink"
    is_mutated = True
    # f32 values exchanged through smem per (row, warp) in the inter-warp
    # merge: 1 for plain reduces, 2 for coupled accumulators (OnlineLSE).
    reduce_planes = 1

    def __init__(
        self,
        name=None,
        combine="add",
        transform=None,
        scaled=False,
        check_oob=None,
        optional=False,
    ):
        super().__init__(name)
        self._op = _make_reduce_op(combine, transform, scaled=scaled)
        self.combine = combine
        self.transform = transform
        if check_oob is not None and self.zero_is_identity():
            raise ValueError(
                "check_oob applies only when zero is not the fold identity (signed max or min)"
            )
        # When zero is the fold identity, normalize check_oob to True so the
        # frontend's ragged-shape reject never trips (no mask is emitted).
        self.check_oob = check_oob if check_oob is not None else True
        # scaled=True: the fn returns the two FACTORS ``(val, scale)`` under
        # this op's name and the fold is one fused ``fma(val, scale, acc)`` —
        # the product is never rounded on its own.
        self.scaled = scaled
        self.optional = bool(optional)

    def zero_is_identity(self):
        return self._op.zero_is_identity

    def _identity(self):
        return self._op.identity

    def config_key(self):
        base = (self.combine, self.transform, self.scaled, self.check_oob)
        return (*base, True) if self.optional else base

    def sink_alloc_shape(self, lead, n, tile_m, tile_n, num_seqs=None):
        """Buffer shape for a (lead=(batch?, m) or (total_m,), n) problem at
        (tile_m, tile_n): per-CTA-tile partials along the reduce dim. THE
        single statement of the sink tiling rule — validation (EpiMod.gemm),
        eager allocation (_alloc_sinks), the torch-op fakes, and the autotune
        worst-case/slicing all call this. ``tile_m`` is the PER-CTA M tile
        (``cta_tile_shape_m``: half the config tile under the SM100 2-CTA
        MMA) — the kernel indexes partial slots by the per-CTA tile coord.

        ``num_seqs`` (varlen_m only, dim==1): partial rows use closed-form
        per-sequence offsets ``floor(cu_seqlens_m[b] / tile_m) + b``, bounded
        by ``total_m // tile_m + num_seqs``; gap/tail rows are skipped by
        ``host_finalize_varlen``."""
        if self.dim == 0:
            return (*lead, -(-n // tile_n))
        if num_seqs is not None:
            return (lead[-1] // tile_m + num_seqs, n)
        return (*lead[:-1], -(-lead[-1] // tile_m), n)

    def sink_m_dims(self):
        if type(self).sink_alloc_shape is not VecReduce.sink_alloc_shape:
            return None  # a new shape rule needs its own statement of how it depends on M
        return (-2,) if self.dim == 0 else None  # (..., m, n_tiles) | per-M-tile rows

    def host_finalize(self, partials):
        """Fold the per-tile partial buffer into the user-visible reduce value
        (host side, after the kernel): colvec partials are (..., m, n_tiles),
        rowvec partials (..., m_tiles, n). Subclasses whose partials need a
        non-trivial fold (coupled accumulators) set ``host_finalize = None``
        and the interface layer returns the raw buffer."""
        axis = -1 if self.dim == 0 else -2
        return self._op.host_reduce(partials, axis)

    def _mask_oob_active(self, gemm=None):
        # Also mask OOB lanes on blockscaled GEMMs: padded SFA/SFB bytes (0xff e8m0
        # NaN) pair with TMA-zero-filled values to produce 0 * NaN in OOB lanes.
        return self.check_oob and (
            not self.zero_is_identity()
            or (gemm is not None and getattr(gemm, "blockscaled", False))
        )

    @cute.jit
    def _mask_oob(self, frag, coords, limit, tile_shape_mn, oob_val_override=None):
        """Mask elements past the ragged reduce-dim boundary to the fold
        identity (-inf for max, +inf for min, 0.0 for add), in place — the frag
        is this sink's scratch (one flush per fragment). Rebased compare, same
        idiom as OnlineLSEReduce._fold: the static per-element offset (an ISETP
        immediate) compares against limit - base, deleting the per-element
        coordinate materialization."""
        rd = self._reduce_dim()
        proj_stride = (1, 0) if rd == 0 else (0, 1)
        lay_r = cute.composition(cute.make_layout(tile_shape_mn, stride=proj_stride), coords.layout)
        limit_rel = limit - coords[0][rd]
        oob_val = Float32(self._identity() if oob_val_override is None else oob_val_override)
        for i in cutlass.range(cute.size(frag), unroll_full=True):
            off_r = cute.crd2idx(i, lay_r)
            frag[i] = frag[i] if off_r < limit_rel else oob_val

    @cute.jit
    def fn_sink_flush(self, gemm, state, frag, scale=None):
        if const_expr(self._mask_oob_active(gemm)):
            acc, coords, limit = state
            self._mask_oob(frag, coords, limit, gemm.cta_tile_shape_mnk[:2])
            if const_expr(scale is not None):
                self._mask_oob(scale, coords, limit, gemm.cta_tile_shape_mnk[:2], 0.0)
            state = acc
        if const_expr(self.dim == 0):
            colvec_reduce_accumulate(
                gemm, state, frag, rScale=scale, combine=self.combine, transform=self.transform
            )
        else:
            rowvec_reduce_accumulate(
                gemm, state, frag, rScale=scale, combine=self.combine, transform=self.transform
            )

    def host_layout(self, key):
        return Layout()  # partials: one value a tile, written along the last dim

    def host_fake_arg(self, key, fctx):
        dtype, ndim = key
        # Reduce outputs are partial per CTA tile along the reduced dim:
        # ColVecReduce (l, m, n_tiles), RowVecReduce (l, m_tiles, n); rank 2
        # drops the batch mode (varlen_m / dense-2D calls).
        tiles = cute.sym_int()
        inner = (fctx.m, tiles) if self.dim == 0 else (tiles, fctx.n)
        shape = (fctx.l, *inner) if ndim == 3 else inner
        return make_fake_tensor(dtype, shape, *self.host_layout(key))

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: assume_stride_divisibility(getattr(args, self.name))}

    def epi_m_major_score(self, arg_tensor, gemm):
        return self.epi_m_major_preference

    def _tile_size(self, cta_tile_shape_mnk):
        return cta_tile_shape_mnk[self.dim]

    def _broadcast_stride(self):
        # Col: stride (1,0) broadcasts along N. Row: stride (0,1) broadcasts along M.
        return (1, 0) if self.dim == 0 else (0, 1)

    def _reduce_dim(self):
        return 1 - self.dim

    def _smem_warps(self, warp_shape_mnk):
        warps = warp_shape_mnk[self._reduce_dim()] if warp_shape_mnk is not None else 1
        return max(warps - 1, 0)

    def smem_bytes(self, arg_tensor, cta_tile_shape_mnk, epi_tile, warp_shape_mnk=None):
        smem_warps = self._smem_warps(warp_shape_mnk)
        if smem_warps == 0:
            return EpiSmemBytes()
        return EpiSmemBytes(
            unstaged=self._tile_size(cta_tile_shape_mnk)
            * smem_warps
            * self.reduce_planes
            * (Float32.width // 8)
        )

    def smem_struct_field(self, gemm, params):
        smem_warps = self._smem_warps(gemm.epi_smem_warp_shape_mnk())
        if smem_warps == 0:
            return None
        size = self._tile_size(gemm.cta_tile_shape_mnk) * smem_warps * self.reduce_planes
        return (f"s_{self.name}", cute.struct.Align[cute.struct.MemRange[Float32, size], 16])

    def get_smem_tensor(self, gemm, params, storage_epi):
        smem_warps = self._smem_warps(gemm.epi_smem_warp_shape_mnk())
        if smem_warps == 0:
            return None
        return getattr(storage_epi, f"s_{self.name}").get_tensor(
            cute.make_layout(
                (self._tile_size(gemm.cta_tile_shape_mnk), smem_warps, self.reduce_planes)
            )
        )

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        vec_mma_layout = cute.make_layout((ctx.tile_M, ctx.tile_N), stride=self._broadcast_stride())
        tDrReduce_layout = ctx.partition_for_epilogue_fn(
            cute.make_rmem_tensor(vec_mma_layout, Float32)
        ).layout
        tDrReduce = cute.make_rmem_tensor(tDrReduce_layout, Float32)
        state = (tDrReduce, smem_tensor)
        if const_expr(self._mask_oob_active(gemm)):
            # OOB accumulator zeros are not a max identity (and blockscaled OOB
            # lanes can hold 0 * NaN from padded 0xff scales): mask on the
            # per-element reduce-dim coordinate against the ragged boundary.
            tDcD = ctx.partition_for_epilogue_fn(
                cute.make_identity_tensor((ctx.tile_M, ctx.tile_N))
            )
            if const_expr(self._reduce_dim() == 1):
                limit = ctx.varlen_manager.len_n() - ctx.tile_coord_mnkl[1] * ctx.tile_N
            else:
                limit = (
                    ctx.varlen_manager.len_m(ctx.tile_coord_mnkl[3])
                    - ctx.tile_coord_mnkl[0] * ctx.tile_M
                )
            state = (tDrReduce, smem_tensor, tDcD, limit)
        return state

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        tDrReduce = state[0]
        result = tDrReduce[None, None, None, epi_coord[0], epi_coord[1]]
        if const_expr(epi_coord[self._reduce_dim()] == 0):
            cute.filter_zeros(result).fill(self._identity())
        if const_expr(self._mask_oob_active(gemm)):
            c_cur = state[2][None, None, None, epi_coord[0], epi_coord[1]]
            return (result, c_cur, state[3])
        return result


class ColVecReduce(VecReduce):
    """Column vector reduction: accumulates across N subtiles in registers,
    then reduces across N lanes/warps and writes to gmem per completed M stripe.

    The accumulation itself happens in epi_visit_subtile (user code).
    This op handles the register allocation (begin), per-subtile slicing (begin_loop),
    and reduction + gmem write (end_loop).

    end_loop is a generic TUPLE-VALUED exchange engine: subclasses with
    coupled accumulators (OnlineLSEReduce's (max, sum)) override
    ``reduce_planes`` and the ``_end_loop_values`` / ``_end_loop_smem`` /
    ``_merge`` / ``_finalize`` hooks; the butterfly, smem exchange, and gmem
    write protocol are shared.
    """

    dim = 0
    folds_n = True
    epi_m_major_preference = -1

    @cute.jit
    def _end_loop_values(self, state, epi_coord):
        """Tuple of per-stripe register accumulators (zero-strided slices)."""
        return (state[0][None, None, None, epi_coord[0], epi_coord[1]],)

    @cute.jit
    def _end_loop_smem(self, state):
        return state[1]

    @cute.jit
    def _merge(self, vals, others):
        """Combine two value tuples (same-row partials from different lanes/warps)."""
        xorsign_abs = const_expr(self.combine == "max" and self.transform == "abs")
        return (_vec_reduce_combine(vals[0], others[0], self.combine, xorsign_abs=xorsign_abs),)

    @cute.jit
    def _finalize(self, vals):
        """Value tuple -> the scalar written to gmem."""
        # Two-input max.xorsign.abs preserves the maximum magnitude but XORs
        # operand signs, so clear that arbitrary sign once after the full fold.
        xorsign_abs = const_expr(self.combine == "max" and self.transform == "abs")
        return cute.math.abs(vals[0]) if const_expr(xorsign_abs) else vals[0]

    @cute.jit
    def end_loop_stage(
        self,
        gemm,
        param,
        state,
        epi_coord,
        epi_tile,
        tiled_copy_t2r,
        tiled_copy_r2s,
        tidx,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        """Stage the current M stripe (intra-warp reduce + smem write) when
        its last N subtile has accumulated; merge/gmem-write run in
        end_loop_finish after the driver's shared barrier."""
        staged = None
        frame_mn = const_expr(
            tile_shape_mn if tile_shape_mn is not None else gemm.cta_tile_shape_mnk[:2]
        )
        epi_tile_shape = cute.zipped_divide(cute.make_layout(frame_mn), epi_tile).shape[1]
        if const_expr(epi_coord[1] == epi_tile_shape[1] - 1):
            vals_cur = self._end_loop_values(state, epi_coord)
            sExch = self._end_loop_smem(state)
            tiled_copy = tiled_copy_t2r if tiled_copy_t2r is not None else tiled_copy_r2s
            reference_src = tiled_copy_t2r is None
            lanes_in_N, warps_in_N, warp_n_idx, is_lane_n_leader = _lane_warp_info_n(
                tiled_copy, reference_src, tidx
            )
            num_vals = const_expr(len(vals_cur))

            partition_for_epilogue_fn = partial(
                partition_for_epilogue,
                epi_tile=epi_tile,
                tiled_copy=tiled_copy,
                tidx=tidx,
                reference_src=reference_src,
            )
            tile_M, tile_N = frame_mn
            tDcD = partition_for_epilogue_fn(cute.make_identity_tensor((tile_M, tile_N)))
            tDcD_cur = tDcD[None, None, None, epi_coord[0], epi_coord[1]]
            ref_layout = vals_cur[0].layout
            vals_m = tuple(
                layout_utils.convert_layout_zero_stride(v, ref_layout)[None, 0] for v in vals_cur
            )
            tDcD_m = layout_utils.convert_layout_zero_stride(tDcD_cur, ref_layout)[None, 0]

            # Intra-warp reduction across N lanes, tuple-valued. Swap shuffle
            # when the geometry allows: ~E shuffles+merges instead of the
            # butterfly's E*log2(lanes), and results end DISTRIBUTED (N-lane
            # g owns slice g of this thread-group's rows) so the smem/gmem
            # stores below spread across lanes instead of leader-serializing.
            E = const_expr(cute.size(tDcD_m, mode=[0]))
            num_slices = const_expr(min(lanes_in_N, E))
            use_swap_shuffle = const_expr(
                lanes_in_N > 1
                and E % num_slices == 0
                and num_slices == 1 << int(math.log2(num_slices))
            )
            slice_elems = const_expr(E // num_slices if use_swap_shuffle else E)
            lane_g = cute.arch.lane_idx() % lanes_in_N
            if const_expr(use_swap_shuffle):
                swap_shuffle_reduce(
                    vals_m,
                    self._merge,
                    num_lanes=lanes_in_N,
                    lane_stride=1,
                    slice_elems=slice_elems,
                )
            elif const_expr(lanes_in_N > 1):
                flts = tuple(cute.filter_zeros(v) for v in vals_cur)
                for i in cutlass.range(cute.size(flts[0]), unroll_full=True):
                    off = lanes_in_N // 2
                    while off > 0:
                        others = tuple(cute.arch.shuffle_sync_bfly(f[i], offset=off) for f in flts)
                        merged = self._merge(tuple(f[i] for f in flts), others)
                        # range_constexpr: k indexes Python TUPLES, which
                        # need trace-time ints (staged range vars can't).
                        for k in cutlass.range_constexpr(num_vals):
                            flts[k][i] = merged[k]
                        off = off // 2

            # Stage the partials for the inter-warp merge (rows are absolute
            # CTA-tile rows, so stripes write disjoint slots). The driver's
            # SHARED barrier — one per epi_coord across ALL reduce ops —
            # orders these writes before end_loop_finish.
            if const_expr(warps_in_N > 1):
                if const_expr(use_swap_shuffle):
                    if warp_n_idx > 0 and lane_g < num_slices:
                        for j in cutlass.range_constexpr(slice_elems):
                            row_idx = tDcD_m[lane_g * slice_elems + j][0]
                            for k in cutlass.range_constexpr(num_vals):
                                sExch[row_idx, warp_n_idx - 1, k] = vals_m[k][j]
                else:
                    if warp_n_idx > 0 and is_lane_n_leader:
                        for m in cutlass.range(cute.size(tDcD_m, mode=[0])):
                            row_idx = tDcD_m[m][0]
                            for k in cutlass.range_constexpr(num_vals):
                                sExch[row_idx, warp_n_idx - 1, k] = vals_m[k][m]
            staged = (
                warps_in_N > 1,
                (
                    vals_m,
                    tDcD_m,
                    sExch,
                    warps_in_N,
                    warp_n_idx,
                    is_lane_n_leader,
                    use_swap_shuffle,
                    num_slices,
                    slice_elems,
                    lane_g,
                ),
            )
        return staged

    @cute.jit
    def end_loop_finish(
        self,
        gemm,
        param,
        staged,
        tile_coord_mnkl,
        varlen_manager,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        """Inter-warp merge from smem + gmem write for a stripe staged by
        end_loop_stage (runs after the driver's shared barrier). Under swap
        shuffle each lane merges/writes only its OWNED slice."""
        vals_m, tDcD_m, sExch = staged[0], staged[1], staged[2]
        warps_in_N, warp_n_idx, is_lane_n_leader = staged[3], staged[4], staged[5]
        use_swap_shuffle, num_slices, slice_elems, lane_g = (
            staged[6],
            staged[7],
            staged[8],
            staged[9],
        )
        num_vals = const_expr(len(vals_m))
        if const_expr(warps_in_N > 1):
            if const_expr(use_swap_shuffle):
                if warp_n_idx == 0 and lane_g < num_slices:
                    for j in cutlass.range_constexpr(slice_elems):
                        row_idx = tDcD_m[lane_g * slice_elems + j][0]
                        for warp_n in cutlass.range_constexpr(1, warps_in_N):
                            others = tuple(sExch[row_idx, warp_n - 1, k] for k in range(num_vals))
                            merged = self._merge(tuple(v[j] for v in vals_m), others)
                            for k in cutlass.range_constexpr(num_vals):
                                vals_m[k][j] = merged[k]
            else:
                if warp_n_idx == 0 and is_lane_n_leader:
                    for m in cutlass.range(cute.size(tDcD_m, mode=[0])):
                        row_idx = tDcD_m[m][0]
                        for warp_n in cutlass.range_constexpr(1, warps_in_N):
                            others = tuple(sExch[row_idx, warp_n - 1, k] for k in range(num_vals))
                            merged = self._merge(tuple(v[m] for v in vals_m), others)
                            for k in cutlass.range_constexpr(num_vals):
                                vals_m[k][m] = merged[k]

        # Write to gmem (limits in the epilogue frame)
        store_sink = gemm.store_sink  # bound here: the object cannot cross into a dynamic if
        tile_M = const_expr(
            tile_shape_mn if tile_shape_mn is not None else gemm.cta_tile_shape_mnk[:2]
        )[0]
        batch_idx = tile_coord_mnkl[3]
        limit_m = min(varlen_manager.len_m(batch_idx) - tile_coord_mnkl[0] * tile_M, tile_M)
        limit_n_tiles = param.shape[2] if not varlen_manager.varlen_m else param.shape[1]
        if const_expr(not varlen_manager.varlen_m):
            mColVec = param[batch_idx, None, tile_coord_mnkl[1]]
        else:
            mColVec = cute.domain_offset(
                (varlen_manager.params.cu_seqlens_m[batch_idx],),
                param[None, tile_coord_mnkl[1]],
            )
        gColVec = cute.local_tile(mColVec, (tile_M,), (tile_coord_mnkl[0],))
        if const_expr(use_swap_shuffle):
            in_warp0 = True if const_expr(warps_in_N == 1) else warp_n_idx == 0
            if tile_coord_mnkl[1] < limit_n_tiles and in_warp0 and lane_g < num_slices:
                for j in cutlass.range_constexpr(slice_elems):
                    row_idx = tDcD_m[lane_g * slice_elems + j][0]
                    if row_idx < limit_m:
                        store_sink(gColVec, row_idx, self._finalize(tuple(v[j] for v in vals_m)))
        else:
            should_write_gmem = (
                is_lane_n_leader
                if const_expr(warps_in_N == 1)
                else warp_n_idx == 0 and is_lane_n_leader
            )
            if tile_coord_mnkl[1] < limit_n_tiles and should_write_gmem:
                for m in cutlass.range(cute.size(tDcD_m, mode=[0])):
                    row_idx = tDcD_m[m][0]
                    if row_idx < limit_m:
                        store_sink(gColVec, row_idx, self._finalize(tuple(v[m] for v in vals_m)))


def _validate_column_index(sink_name, idx_op, epi_args):
    idx = epi_args.get(idx_op.name)
    if idx is None:
        raise ValueError(f"sink '{sink_name}' requires the '{idx_op.name}' index operand")
    if idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"'{idx_op.name}' must be int32 or int64, got {idx.dtype}")


class ColVecReduceExclude(ColVecReduce):
    """Reduce across N, skipping column idx[m] in each row without changing D.

    Declare the integer ColVecLoad idx_op in extra_ops. ColVecSelect can share
    the same staged indices. Out-of-range indices exclude nothing.
    """

    def __init__(self, name, idx_op: ColVecLoad, **kwargs):
        super().__init__(name, **kwargs)
        if not isinstance(idx_op, ColVecLoad):
            raise ValueError("idx_op must be a ColVecLoad staging per-row column indices")
        self.idx_op = idx_op

    def config_key(self):
        return (*super().config_key(), self.idx_op.cache_key())

    @shape_only
    def host_validate(self, value, *, epi_args, **_):
        _validate_column_index(self.name, self.idx_op, epi_args)

    def get_smem_tensor(self, gemm, params, storage_epi):
        # We own the inter-warp reduction scratch (None if one warp spans N).
        # ColVecLoad stages idx once; we and ColVecSelect read the same smem view.
        scratch = super().get_smem_tensor(gemm, params, storage_epi)
        return scratch, self.idx_op.get_smem_tensor(gemm, params, storage_epi)

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        scratch, idx = smem_tensor
        base = super().begin(gemm, param, scratch, ctx)
        # Map each thread's fragment to CTA-local (row, col). idx[row] is a global
        # column, so also keep the CTA's starting column for the comparison.
        coord = ctx.partition_for_epilogue_fn(cute.make_identity_tensor((ctx.tile_M, ctx.tile_N)))
        return (*base, coord, idx, ctx.tile_coord_mnkl[1] * ctx.tile_N)

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        acc = super().begin_loop(gemm, state, epi_coord)
        # Slice coord to the current (epi_m, epi_n) subtile; idx and offset stay CTA-wide.
        coord, idx, offset = state[-3:]
        return acc, coord[None, None, None, epi_coord[0], epi_coord[1]], idx, offset

    @cute.jit
    def _fold_excluding(self, gemm, state, frag, scale):
        reduction, coord, idx, offset = state
        if const_expr(self._mask_oob_active(gemm)):
            acc, _, limit = reduction
        else:
            acc = reduction
        for i in cutlass.range(cute.size(frag), unroll_full=True):
            row, col = coord[i]
            # Compare at full index width. Predicate the update (@P FADD for
            # sums) rather than selecting the identity into a copy of frag.
            keep = idx[row] != idx.element_type(offset + col)
            if const_expr(self._mask_oob_active(gemm)):
                keep = keep & (col < limit)
            if keep:
                s = scale[i] if const_expr(scale is not None) else None
                acc[i] = self._op.fold_scalar(acc[i], frag[i], s, gemm.arch)

    @cute.jit
    def fn_sink_flush(self, gemm, state, frag, scale=None):
        # On H100, both 128x192 pingpong and 256x192 cooperative hold 192
        # accumulators per thread and spill with unconditional predication.
        guard = (
            gemm.acc_regs >= 192
            if const_expr(hasattr(gemm, "acc_regs"))
            else getattr(gemm, "pingpong", False)
        )
        if const_expr(guard):
            # Check the few distinct row labels against the CTA's column range
            # first, and keep the common no-hit fold free of index dependencies.
            reduction, coord, idx, offset = state
            hit = Boolean(False)
            for i in cutlass.range(cute.size(frag), unroll_full=True):
                row = coord[i][0]
                hit = hit | (Uint32(Int32(idx[row]) - offset) < Uint32(gemm.cta_tile_shape_mnk[1]))
            if hit:
                self._fold_excluding(gemm, state, frag, scale)
            else:
                super().fn_sink_flush(gemm, reduction, frag, scale)
        else:
            # Smaller accumulator tiles have headroom: avoid a divergent branch and
            # let the compiler schedule exponentials ahead of the index load.
            self._fold_excluding(gemm, state, frag, scale)


def _varlen_segmented_reduce(row_vals, cu_seqlens_m, tile_m_cta, combine="add", identity=0.0):
    """Graph-safe per-sequence fold of tile-row partials laid out at
    ``start[b] = cu_seqlens_m[b] // tile_m_cta + b`` (length ``tiles[b]``).

    Gap rows (at most 1 per sequence when a sequence crosses a tile_m_cta
    boundary, plus empty-sequence slots and unused tail rows) are routed into a
    trailing sentinel bucket that is sliced off — no zero-init of partials
    needed and sequences are strictly independent."""
    import torch

    num_seqs = cu_seqlens_m.shape[0] - 1
    if num_seqs == 0 or row_vals.shape[0] == 0:
        return row_vals.new_full((num_seqs, *row_vals.shape[1:]), identity)
    seq_idx = torch.arange(num_seqs, device=cu_seqlens_m.device, dtype=cu_seqlens_m.dtype)
    seqlens = cu_seqlens_m[1:] - cu_seqlens_m[:-1]
    tiles = torch.div(seqlens + (tile_m_cta - 1), tile_m_cta, rounding_mode="floor")
    starts = torch.div(cu_seqlens_m[:-1], tile_m_cta, rounding_mode="floor") + seq_idx
    ends = starts + tiles
    row_idx = torch.arange(row_vals.shape[0], device=row_vals.device, dtype=starts.dtype)
    seg = torch.searchsorted(starts[1:], row_idx, right=True)
    seg_ids = torch.where(row_idx < ends[seg], seg, num_seqs)
    out = row_vals.new_full((num_seqs + 1, *row_vals.shape[1:]), identity)
    if combine == "add":
        out.index_add_(0, seg_ids, row_vals)
    else:
        assert combine in ("max", "min"), f"unsupported varlen segmented combine {combine!r}"
        idx = seg_ids
        if row_vals.ndim > 1:
            idx = idx.view((-1,) + (1,) * (row_vals.ndim - 1)).expand_as(row_vals)
        reduce_op = "amax" if combine == "max" else "amin"
        out.scatter_reduce_(0, idx, row_vals, reduce=reduce_op, include_self=True)
    return out[:-1]


class RowVecReduce(VecReduce):
    """Row vector reduction: accumulates across M subtiles in registers,
    then reduces across M lanes/warps and writes to gmem per completed N stripe.

    Output shape is (L, ceildiv(M, tile_M), N): one partial sum per CTA-M tile per
    N column. This mirrors ColVecReduce with M/N swapped. Under varlen_m the
    partial rows are per-sequence tile-prefix slots (see sink_alloc_shape's
    num_seqs form and host_finalize_varlen).
    """

    dim = 1
    folds_m = True
    epi_m_major_preference = 4

    def host_finalize_varlen(self, partials, cu_seqlens_m, tile_m_cta):
        """Per-sequence fold of a varlen partial buffer into (num_seqs, n).

        Rows are grouped by closed-form per-sequence offsets
        ``floor(cu_seqlens_m[b] / tile_m_cta) + b`` via segmented reduction
        (device-only, graph-safe, sequences strictly independent); gap and tail
        rows route into a discarded sentinel bucket."""
        return _varlen_segmented_reduce(
            partials, cu_seqlens_m, tile_m_cta, combine=self.combine, identity=self._identity()
        )

    @cute.jit
    def end_loop_stage(
        self,
        gemm,
        param,
        state,
        epi_coord,
        epi_tile,
        tiled_copy_t2r,
        tiled_copy_r2s,
        tidx,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        """Stage the current N stripe (intra-warp reduce + smem write) when
        its last M subtile has accumulated; merge/gmem-write run in
        end_loop_finish after the driver's shared barrier."""
        staged = None
        frame_mn = const_expr(
            tile_shape_mn if tile_shape_mn is not None else gemm.cta_tile_shape_mnk[:2]
        )
        epi_tile_shape = cute.zipped_divide(cute.make_layout(frame_mn), epi_tile).shape[1]
        if const_expr(epi_coord[0] == epi_tile_shape[0] - 1):
            tDrReduce, sDrReduce = state[0], state[1]
            tDrReduce_cur = tDrReduce[None, None, None, epi_coord[0], epi_coord[1]]
            tiled_copy = tiled_copy_t2r if tiled_copy_t2r is not None else tiled_copy_r2s
            reference_src = tiled_copy_t2r is None

            # ── Derive lane layout from tiled_copy ──
            lane_layout_MN, warp_layout_MN = _get_lane_warp_layouts(tiled_copy, reference_src)
            # For RowVecReduce: reduce across M lanes (lanes_in_M threads share same N col)
            lanes_in_M = cute.size(lane_layout_MN, mode=[0])
            lanes_in_N = cute.size(lane_layout_MN, mode=[1])
            is_lane_m_leader = cute.arch.lane_idx() < lanes_in_N
            assert lanes_in_M == 1 << int(math.log2(lanes_in_M)), (
                "lanes_in_M must be a power of 2 for butterfly reduction"
            )
            if const_expr(lanes_in_N > 1):
                assert lane_layout_MN.stride[1] == 1, (
                    "RowVecReduce assumes contiguous N lanes when lanes_in_N > 1"
                )

            tDrReduce_n = layout_utils.convert_layout_zero_stride(
                tDrReduce_cur, tDrReduce_cur.layout
            )[None, 0]

            warp_M = warp_layout_MN[0]
            warps_in_M = const_expr(cute.size(warp_M))
            partition_for_epilogue_fn = partial(
                partition_for_epilogue,
                epi_tile=epi_tile,
                tiled_copy=tiled_copy,
                tidx=tidx,
                reference_src=tiled_copy_t2r is None,
            )
            tile_M, tile_N = frame_mn
            tDcD = partition_for_epilogue_fn(cute.make_identity_tensor((tile_M, tile_N)))
            tDcD_cur = tDcD[None, None, None, epi_coord[0], epi_coord[1]]
            tDcD_n = layout_utils.convert_layout_zero_stride(tDcD_cur, tDrReduce_cur.layout)[
                None, 0
            ]

            # Intra-warp reduction across M lanes (contiguous on SM100
            # N-major output, strided by N lanes otherwise). Swap shuffle
            # when the M lanes form a flat pow2-strided run and the slice
            # count is pow2: ~E shuffles+merges instead of E*log2(lanes),
            # results DISTRIBUTED (M-lane g owns col slice g) so the smem/
            # gmem stores below spread across lanes.
            E = const_expr(cute.size(tDcD_n, mode=[0]))
            s_m_flat = _mode_flat_stride(lane_layout_MN, 0)
            s_m = const_expr(s_m_flat if s_m_flat is not None else 1)
            num_slices = const_expr(min(lanes_in_M, E))
            use_swap_shuffle = const_expr(
                lanes_in_M > 1
                and s_m_flat is not None
                and s_m == 1 << int(math.log2(s_m))
                and E % num_slices == 0
                and num_slices == 1 << int(math.log2(num_slices))
            )
            slice_elems = const_expr(E // num_slices if use_swap_shuffle else E)
            lane_g = (cute.arch.lane_idx() // s_m) % lanes_in_M
            xorsign_abs = const_expr(self.combine == "max" and self.transform == "abs")
            if const_expr(use_swap_shuffle):
                swap_shuffle_reduce(
                    (tDrReduce_n,),
                    lambda vals, others: (
                        _vec_reduce_combine(
                            vals[0], others[0], self.combine, xorsign_abs=xorsign_abs
                        ),
                    ),
                    num_lanes=lanes_in_M,
                    lane_stride=s_m,
                    slice_elems=slice_elems,
                )
            elif const_expr(lanes_in_M > 1):
                for n in cutlass.range(cute.size(tDrReduce_n), unroll_full=True):
                    reduction_rows = lanes_in_M // 2
                    while reduction_rows > 0:
                        tDrReduce_n[n] = _vec_reduce_combine(
                            tDrReduce_n[n],
                            cute.arch.shuffle_sync_bfly(
                                tDrReduce_n[n],
                                offset=cute.crd2idx((reduction_rows, 0), lane_layout_MN),
                            ),
                            self.combine,
                            xorsign_abs=xorsign_abs,
                        )
                        reduction_rows = reduction_rows // 2

            # Stage the partials for the inter-warp merge (cols are absolute
            # CTA-tile cols, so stripes write disjoint slots). The driver's
            # SHARED barrier — one per epi_coord across ALL reduce ops —
            # orders these writes before end_loop_finish.
            warp_idx = cute.arch.make_warp_uniform(tidx // cute.arch.WARP_SIZE)
            warp_m_idx = warp_layout_MN.get_hier_coord(warp_idx)[0]
            if const_expr(warps_in_M > 1):
                if const_expr(use_swap_shuffle):
                    if warp_m_idx > 0 and lane_g < num_slices:
                        for j in cutlass.range_constexpr(slice_elems):
                            col_idx = tDcD_n[lane_g * slice_elems + j][1]
                            sDrReduce[col_idx, warp_m_idx - 1, 0] = tDrReduce_n[j]
                else:
                    if warp_m_idx > 0 and is_lane_m_leader:
                        for n in cutlass.range(cute.size(tDcD_n, mode=[0])):
                            col_idx = tDcD_n[n][1]
                            sDrReduce[col_idx, warp_m_idx - 1, 0] = tDrReduce_n[n]
            staged = (
                warps_in_M > 1,
                (
                    tDrReduce_n,
                    tDcD_n,
                    sDrReduce,
                    warps_in_M,
                    warp_m_idx,
                    is_lane_m_leader,
                    use_swap_shuffle,
                    num_slices,
                    slice_elems,
                    lane_g,
                ),
            )
        return staged

    @cute.jit
    def end_loop_finish(
        self,
        gemm,
        param,
        staged,
        tile_coord_mnkl,
        varlen_manager,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        """Inter-warp merge from smem + gmem write for a stripe staged by
        end_loop_stage (runs after the driver's shared barrier)."""
        tDrReduce_n, tDcD_n, sDrReduce = staged[0], staged[1], staged[2]
        warps_in_M, warp_m_idx, is_lane_m_leader = staged[3], staged[4], staged[5]
        use_swap_shuffle, num_slices, slice_elems, lane_g = (
            staged[6],
            staged[7],
            staged[8],
            staged[9],
        )
        xorsign_abs = const_expr(self.combine == "max" and self.transform == "abs")
        if const_expr(warps_in_M > 1):
            if const_expr(use_swap_shuffle):
                if warp_m_idx == 0 and lane_g < num_slices:
                    for j in cutlass.range_constexpr(slice_elems):
                        col_idx = tDcD_n[lane_g * slice_elems + j][1]
                        for warp_m in cutlass.range_constexpr(1, warps_in_M):
                            tDrReduce_n[j] = _vec_reduce_combine(
                                tDrReduce_n[j],
                                sDrReduce[col_idx, warp_m - 1, 0],
                                self.combine,
                                xorsign_abs=xorsign_abs,
                            )
            else:
                if warp_m_idx == 0 and is_lane_m_leader:
                    for n in cutlass.range(cute.size(tDcD_n, mode=[0])):
                        col_idx = tDcD_n[n][1]
                        for warp_m in cutlass.range_constexpr(1, warps_in_M):
                            tDrReduce_n[n] = _vec_reduce_combine(
                                tDrReduce_n[n],
                                sDrReduce[col_idx, warp_m - 1, 0],
                                self.combine,
                                xorsign_abs=xorsign_abs,
                            )

        # Write to gmem (limits in the epilogue frame)
        store_sink = gemm.store_sink  # bound here: the object cannot cross into a dynamic if
        tile_N = const_expr(
            tile_shape_mn if tile_shape_mn is not None else gemm.cta_tile_shape_mnk[:2]
        )[1]
        batch_idx = tile_coord_mnkl[3]
        if const_expr(not varlen_manager.varlen_m):
            limit_m_tiles = param.shape[1]
            mRowVec = param[batch_idx, tile_coord_mnkl[0], None]
        else:
            # Closed-form per-sequence row offset: floor(cu_seqlens_m[b]/tile_M) + b
            # keeps sequences' partial rows strictly disjoint within total_m // tile_M + num_seqs.
            tile_M = gemm.cta_tile_shape_mnk[0]
            limit_m_tiles = varlen_manager.len_m_tiles(batch_idx, tile_M)
            mRowVec = param[
                varlen_manager.tile_m_offset(batch_idx, tile_M) + tile_coord_mnkl[0], None
            ]
        gRowVec = cute.local_tile(mRowVec, (tile_N,), (tile_coord_mnkl[1],))
        limit_n = min(
            cute.size(mRowVec, mode=[0]) - tile_coord_mnkl[1] * tile_N,
            tile_N,
        )
        # Two-input max.xorsign.abs leaves an XOR-derived sign; clear it once
        # after the full reduction.
        if const_expr(use_swap_shuffle):
            in_warp0 = True if const_expr(warps_in_M == 1) else warp_m_idx == 0
            if tile_coord_mnkl[0] < limit_m_tiles and in_warp0 and lane_g < num_slices:
                for j in cutlass.range_constexpr(slice_elems):
                    col_idx = tDcD_n[lane_g * slice_elems + j][1]
                    if col_idx < limit_n:
                        store_sink(
                            gRowVec,
                            col_idx,
                            cute.math.abs(tDrReduce_n[j])
                            if const_expr(xorsign_abs)
                            else tDrReduce_n[j],
                        )
        else:
            should_write_gmem = (
                is_lane_m_leader
                if const_expr(warps_in_M == 1)
                else warp_m_idx == 0 and is_lane_m_leader
            )
            if tile_coord_mnkl[0] < limit_m_tiles and should_write_gmem:
                for n in cutlass.range(cute.size(tDcD_n, mode=[0])):
                    col_idx = tDcD_n[n][1]
                    if col_idx < limit_n:
                        store_sink(
                            gRowVec,
                            col_idx,
                            cute.math.abs(tDrReduce_n[n])
                            if const_expr(xorsign_abs)
                            else tDrReduce_n[n],
                        )


class ScalarReduce(EpiOp):
    """Per-CTA-tile scalar reduction: accumulates across all subtiles of a CTA
    tile in 2 fp32 registers per thread, then reduces across lanes and epilogue
    warps once in ``epi_end``, writing one float32 per CTA tile to gmem (or
    one global ``atomic_fmax`` per CTA when ``atomic=True``).

    Output shape:
      * non-atomic (per-tile partials, finalized to ``()`` / ``(L,)`` / ``(num_seqs,)``):
          * dense 2D: ``(ceildiv(M, cta_tile_M), ceildiv(N, tile_N))``
          * batched 3D: ``(L, ceildiv(M, cta_tile_M), ceildiv(N, tile_N))``
          * varlen_m: ``(total_m // cta_tile_M + num_seqs, ceildiv(N, tile_N))``
      * ``atomic=True`` (``combine="max"``, signed or ``transform="abs"``):
          * rank-1 ``(1,)`` (dense 2D), ``(L,)`` (batched 3D), or ``(num_seqs,)``
            (varlen_m); no host finalize needed. Auto-allocated buffers are
            initialized to the fold identity (``0.0`` for ``transform="abs"``,
            ``-inf`` for signed max); caller-provided buffers compose on top
            of their existing contents (supporting running max across launches).

    ``combine`` is the associative monoid (``"add"``, ``"max"``, or ``"min"``);
    ``transform`` is an optional elementwise pre-map (``None``, ``"sq"`` for
    x^2, or ``"abs"`` for |x|). Also supports ``scaled=True`` (binary
    ``(val, scale)`` dot product with ``combine="add"``, ``transform=None``),
    ``gated=True`` (half-width post-gate values in ``mode="acc_pair"``), and
    ``packed=True`` (2-lane ``Pair`` values in ``mode="packed_cd_b16x2"``).

    OOB policy: signed max and any min mask OOB elements to ``-inf`` / ``+inf``
    when ``check_oob=True`` (default). Otherwise OOB zeros from TMA loads are
    the identity for zero-preserving epilogues (no mask by default); pass
    ``mask_oob=True`` for non-zero-preserving epilogues (e.g. ``acc + bias``)
    on ragged shapes.

    NaN policy: all combines propagate NaN (matching ``torch.amax`` / ``amin`` /
    ``sum`` so divergent NaN tiles are never masked as ``0`` or ``±inf``).
    Stats are computed on pre-cast fp32 values.
    """

    fn_port = "sink"
    is_mutated = True
    folds_m = True
    folds_n = True

    def __init__(
        self,
        name=None,
        combine="add",
        transform=None,
        scaled=False,
        check_oob=None,
        optional=False,
        gated=False,
        packed=False,
        mask_oob=False,
        atomic=False,
    ):
        super().__init__(name)
        self._op = _make_reduce_op(combine, transform, scaled=scaled)
        if gated and packed:
            raise ValueError("ScalarReduce cannot set both gated=True and packed=True")
        if packed and scaled:
            raise ValueError("ScalarReduce does not support scaled=True with packed=True")
        if atomic and combine != "max":
            raise ValueError("ScalarReduce atomic=True supports combine='max' only")
        self.combine = combine
        self.transform = transform
        self.atomic = bool(atomic)
        if check_oob is not None and self.zero_is_identity():
            raise ValueError(
                "check_oob applies only when zero is not the fold identity (signed max or min)"
            )
        self.check_oob = check_oob if check_oob is not None else True
        self.mask_oob = bool(mask_oob)
        if packed and self._mask_oob_active():
            raise ValueError(
                "ScalarReduce with packed=True does not support per-element OOB masking "
                "(use check_oob=False for signed max/min and mask_oob=False)"
            )
        self.scaled = scaled
        self.optional = bool(optional)
        self.gated = bool(gated)
        self.packed = bool(packed)

    def zero_is_identity(self):
        return self._op.zero_is_identity

    def _identity(self):
        return self._op.identity

    def config_key(self):
        base = (self.combine, self.transform, self.scaled, self.check_oob)
        if self.atomic:
            return (*base, self.optional, self.gated, self.packed, self.mask_oob, True)
        if self.mask_oob:
            return (*base, self.optional, self.gated, self.packed, True)
        if self.packed:
            return (*base, self.optional, self.gated, True)
        if self.gated:
            return (*base, self.optional, True)
        return (*base, True) if self.optional else base

    def sink_alloc_shape(self, lead, n, tile_m, tile_n, num_seqs=None):
        if self.atomic:
            if num_seqs is not None:
                return (num_seqs,)
            return (lead[0],) if len(lead) > 1 else (1,)
        n_tiles = -(-n // tile_n)
        if num_seqs is not None:
            return (lead[-1] // tile_m + num_seqs, n_tiles)
        return (*lead[:-1], -(-lead[-1] // tile_m), n_tiles)

    def sink_m_dims(self):
        if type(self).sink_alloc_shape is not ScalarReduce.sink_alloc_shape:
            return None
        return () if self.atomic else None  # one value per batch | per-M-tile rows

    def sink_alloc_buffer(self, shape, device):
        if self.atomic:
            return torch.full(shape, self._identity(), dtype=torch.float32, device=device)
        return torch.empty(shape, dtype=torch.float32, device=device)

    @shape_only
    def host_validate(self, value, *, m, n, tile_M, tile_N, batch, varlen_m, epi_args):
        if value.dtype != torch.float32:
            raise ValueError(f"sink '{self.name}' must be float32, got {value.dtype}")
        if not value.is_cuda:
            raise ValueError(f"sink '{self.name}' must be on CUDA")
        if value.ndim >= 1 and value.stride(-1) != 1:
            raise ValueError(
                f"sink '{self.name}' must have unit inner stride, got stride {value.stride()}"
            )

    def host_finalize(self, partials):
        return partials if self.atomic else self._op.host_reduce(partials, (-2, -1))

    def host_finalize_varlen(self, partials, cu_seqlens_m, tile_m_cta):
        if self.atomic:
            return partials
        row_vals = self._op.host_reduce(partials, -1)
        return _varlen_segmented_reduce(
            row_vals, cu_seqlens_m, tile_m_cta, combine=self.combine, identity=self._identity()
        )

    def host_layout(self, key):
        return Layout()  # one value a batch, or a tile: written along the last dim

    def host_fake_arg(self, key, fctx):
        dtype, ndim = key
        if self.atomic:
            return make_fake_tensor(dtype, (cute.sym_int(),), *self.host_layout(key))
        m_tiles = cute.sym_int()
        n_tiles = cute.sym_int()
        shape = (fctx.l, m_tiles, n_tiles) if ndim == 3 else (m_tiles, n_tiles)
        return make_fake_tensor(dtype, shape, *self.host_layout(key))

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: assume_stride_divisibility(getattr(args, self.name))}

    def _mask_oob_active(self, gemm=None):
        return self.mask_oob or (
            self.check_oob
            and (
                not self.zero_is_identity()
                or (gemm is not None and getattr(gemm, "blockscaled", False) and not self.packed)
            )
        )

    def _smem_warps(self, warp_shape_mnk):
        warps = warp_shape_mnk[0] * warp_shape_mnk[1] if warp_shape_mnk is not None else 1
        return max(warps - 1, 0)

    def smem_bytes(self, arg_tensor, cta_tile_shape_mnk, epi_tile, warp_shape_mnk=None):
        smem_warps = self._smem_warps(warp_shape_mnk)
        if smem_warps == 0:
            return EpiSmemBytes()
        return EpiSmemBytes(unstaged=((smem_warps * (Float32.width // 8) + 15) // 16) * 16)

    def smem_struct_field(self, gemm, params):
        smem_warps = self._smem_warps(gemm.epi_smem_warp_shape_mnk())
        if smem_warps == 0:
            return None
        return (f"s_{self.name}", cute.struct.Align[cute.struct.MemRange[Float32, smem_warps], 16])

    def get_smem_tensor(self, gemm, params, storage_epi):
        smem_warps = self._smem_warps(gemm.epi_smem_warp_shape_mnk())
        if smem_warps == 0:
            return None
        return getattr(storage_epi, f"s_{self.name}").get_tensor(cute.make_layout(smem_warps))

    @cute.jit
    def _mask_oob(self, frag, coords, limit_m, limit_n, tile_shape_mn, oob_val_override=None):
        lay_m = cute.composition(cute.make_layout(tile_shape_mn, stride=(1, 0)), coords.layout)
        lay_n = cute.composition(cute.make_layout(tile_shape_mn, stride=(0, 1)), coords.layout)
        limit_m_rel = limit_m - coords[0][0]
        limit_n_rel = limit_n - coords[0][1]
        oob_val = Float32(self._identity() if oob_val_override is None else oob_val_override)
        for i in cutlass.range(cute.size(frag), unroll_full=True):
            off_m = cute.crd2idx(i, lay_m)
            off_n = cute.crd2idx(i, lay_n)
            in_bounds = (off_m < limit_m_rel) & (off_n < limit_n_rel)
            frag[i] = frag[i] if in_bounds else oob_val

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        # 2-lane accumulator across all arches: maps directly to packed
        # FFMA2/FADD2 on SM100, gives 2-way ILP on SM90/SM120 to hide 4-cycle
        # FFMA/FMNMX latency (1 extra reg/thread), and keeps begin/flush/end
        # shape-uniform across architectures.
        rAcc = cute.make_rmem_tensor((2,), Float32)
        init_val = Float32(self._identity())
        rAcc[0] = init_val
        rAcc[1] = init_val
        state = (rAcc, smem_tensor)
        if const_expr(self._mask_oob_active(gemm)):
            tDcD = ctx.partition_for_epilogue_fn(
                cute.make_identity_tensor((ctx.tile_M, ctx.tile_N))
            )
            limit_m = (
                ctx.varlen_manager.len_m(ctx.tile_coord_mnkl[3])
                - ctx.tile_coord_mnkl[0] * ctx.tile_M
            )
            limit_n = ctx.varlen_manager.len_n() - ctx.tile_coord_mnkl[1] * ctx.tile_N
            state = (rAcc, smem_tensor, tDcD, limit_m, limit_n)
        return state

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        if const_expr(self._mask_oob_active(gemm)):
            c_cur = state[2][None, None, None, epi_coord[0], epi_coord[1]]
            if const_expr(self.gated):
                c_cur = cute.flat_divide(c_cur, cute.make_layout(2))[0, ...]
            return (state[0], c_cur, state[3], state[4])
        return state[0]

    @cute.jit
    def fn_sink_flush(self, gemm, state, frag, scale=None):
        if const_expr(self._mask_oob_active(gemm)):
            rAcc, coords, limit_m, limit_n = state
            self._mask_oob(frag, coords, limit_m, limit_n, gemm.cta_tile_shape_mnk[:2])
            if const_expr(scale is not None):
                self._mask_oob(scale, coords, limit_m, limit_n, gemm.cta_tile_shape_mnk[:2], 0.0)
        else:
            rAcc = state
        # 2-lane accumulator: packs into FFMA2/FADD2 on SM100 and gives 2-way
        # ILP to hide 4-cycle FFMA/FMNMX latency on SM90/SM120.
        n_el = const_expr(cute.size(frag))
        acc0, acc1 = rAcc[0], rAcc[1]
        for i in cutlass.range(n_el // 2, unroll_full=True):
            s_pair = (scale[2 * i], scale[2 * i + 1]) if const_expr(scale is not None) else None
            acc0, acc1 = self._op.fold_pair(
                acc0, acc1, frag[2 * i], frag[2 * i + 1], s_pair, gemm.arch
            )
        if const_expr(n_el % 2 != 0):
            last = n_el - 1
            s_last = scale[last] if const_expr(scale is not None) else None
            acc0 = self._op.fold_scalar(acc0, frag[last], s_last, gemm.arch)
        rAcc[0], rAcc[1] = acc0, acc1

    @cute.jit
    def end(
        self,
        gemm,
        param,
        state,
        epi_tile,
        tiled_copy_t2r,
        tiled_copy_r2s,
        tile_coord_mnkl,
        varlen_manager,
        tidx,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        rAcc, sReduce = state[0], state[1]
        num_warps = const_expr(gemm.num_epi_warps)
        warp_idx = cute.arch.make_warp_uniform(tidx // cute.arch.WARP_SIZE)
        lane_idx = cute.arch.lane_idx()
        val = self._op.warp_reduce(self._op.merge_lanes(rAcc[0], rAcc[1], gemm.arch))
        if const_expr(num_warps > 1):
            if warp_idx > 0 and lane_idx == 0:
                sReduce[warp_idx - 1] = val
            gemm.epilogue_barrier.arrive_and_wait()
        if warp_idx == 0 and lane_idx == 0:
            if const_expr(num_warps > 1):
                for w in cutlass.range_constexpr(num_warps - 1):
                    val = self._op.merge_warps(val, sReduce[w])
            batch_idx = tile_coord_mnkl[3]
            if const_expr(self.atomic):
                if batch_idx < param.shape[0]:
                    self._op.atomic_store(cute.domain_offset((batch_idx,), param).iterator, val)
            elif const_expr(not varlen_manager.varlen_m):
                tile_m_idx = tile_coord_mnkl[0]
                tile_n_idx = tile_coord_mnkl[1]
                if tile_m_idx < param.shape[1] and tile_n_idx < param.shape[2]:
                    param[batch_idx, tile_m_idx, tile_n_idx] = val
            else:
                tile_M = gemm.cta_tile_shape_mnk[0]
                limit_m_tiles = varlen_manager.len_m_tiles(batch_idx, tile_M)
                tile_n_idx = tile_coord_mnkl[1]
                if tile_coord_mnkl[0] < limit_m_tiles and tile_n_idx < param.shape[1]:
                    param[
                        varlen_manager.tile_m_offset(batch_idx, tile_M) + tile_coord_mnkl[0],
                        tile_n_idx,
                    ] = val


class GroupedColStatsBase(EpiOp):
    """Deterministic per-(tile row, N-group) prepass statistics.

    Prepass-sink + main-phase value-port base: the prepass fn returns the
    statistic input under this op's name; the fold accumulates per
    (row, group of ``group_cols`` N columns) with NO float atomics and NO
    per-subtile smem traffic. ``combine`` (class attribute) selects the fold:
    "add" (default, identity 0.0) or "max" (identity -inf: a TRUE max, never
    clamped). The sweep folds each thread's run into REGISTER accumulators —
    the register index is static:
    rows from the (compile-time) epi_m coordinate, groups by their
    thread-relative visit ORDINAL, which is compile-time per epi_n because
    each thread's per-subtile run lies in exactly one group. At prepass end
    (``fn_prepass_end``) each slot is butterflied across the contiguous
    N-lane group (fixed tree) and the lane leader stores it ONCE to its
    (row, group, warp_n) smem plane — single writer, absolute group recovered
    from the coordinate partition. Smem uniformly holds RAW per-warp_n
    partials. The prepass barrier orders those stores before every consumer
    warp folds the planes in fixed order, applies ``stat_value``, and keeps
    its finalized values in ``rStats``. No second barrier is needed because
    the resolved values are thread-private registers. GroupedColStatsOut
    independently folds the same raw planes once per output slot and writes
    the finalized value directly to gmem.
    Statistics never leave the kernel — the in-kernel counterpart to
    VecReduce's per-tile gmem partials.

    Default host schema: a 1-D host tensor whose length is the group width
    (a real per-group resource like an rmsnorm weight, or a dummy that only
    fixes the width). Stats-only subclasses just set ``combine`` and define
    ``stat_value`` (per-row value from the finalized statistic); subclasses
    carrying extra per-element resources override ``begin``/``begin_loop``/
    ``fn_prepare``, keeping the stats state from ``stats_begin``/
    ``stats_slice`` as element 0 of their state (``fn_sink_flush`` reads it
    there).
    """

    fn_port = "value"
    combine = "add"  # class attribute; "max" folds with fmax from a -inf identity
    # May the last group contain fewer than group_cols valid columns? Opt in
    # only if the op masks padding and can finalize a short group (e.g. max,
    # unlike RMS over a fixed-width head). Groups still cannot cross CTA tiles.
    allow_partial_group = False

    def _combine_op(self):
        return {"add": operator.add, "max": cute.arch.fmax}[self.combine]

    def _fold_identity(self):
        return {"add": 0.0, "max": -math.inf}[self.combine]

    def host_arg_key(self, value):
        if isinstance(value, int):
            # Plain group width: a true constexpr — baked at trace, no kernel
            # argument at all (distinct key from the tensor form, which
            # carries a runtime pointer).
            return ("width", value)
        return (torch2cute_dtype_map[value.dtype], value.shape[0])

    def host_fake_arg(self, key, fctx):
        if key[0] == "width":
            # Baked at trace through the Constexpr[int]-annotated Args field.
            return key[1]
        dtype, group_cols = key
        return make_fake_tensor(
            dtype, (group_cols,), leading_dim=0, divisibility=128 // dtype.width
        )

    def host_call_arg(self, value, key):
        # Constexpr-annotated fields carry no runtime argument: the traced
        # value is baked; pass None at call time (converter emits ConstNone).
        return None if isinstance(value, int) else value

    @staticmethod
    def _group_cols_val(value):
        gc = (
            value
            if isinstance(value, int)
            else (value.shape[0] if isinstance(value, torch.Tensor) and value.ndim == 1 else None)
        )
        return None if (gc is None or isinstance(gc, torch.SymInt) or gc <= 0) else gc

    def tile_n_valid(self, tile_n: int, value) -> bool:
        gc = self._group_cols_val(value)
        return True if gc is None else tile_n % gc == 0

    @shape_only
    def host_validate(self, value, *, n, tile_N, **_):
        """Validate the reduction-group geometry independently of optional
        consumers such as GroupedColStatsOut.

        Groups cannot straddle CTA tiles. A partial final group is only
        valid if the op knows how to mask and finalize it.
        """
        if isinstance(value, int):
            group_cols = value
        elif value.ndim != 1:
            raise ValueError(
                f"'{self.name}': grouped-stats descriptor must be an int width or a "
                f"1-D tensor, got shape {tuple(value.shape)}"
            )
        else:
            group_cols = value.shape[0]
        if group_cols <= 0:
            raise ValueError(f"'{self.name}': grouped-stats width must be positive")
        if tile_N % group_cols or (not self.allow_partial_group and n % group_cols):
            dims = f"tile_N={tile_N}" if self.allow_partial_group else f"N={n} and tile_N={tile_N}"
            raise ValueError(f"'{self.name}': stats group width {group_cols} must divide {dims}")

    def param_fields(self):
        return [(self.name, object, None)]

    def arg_spec_type(self, const=False):
        return cutlass.Constexpr[int] if const else Optional[cute.Tensor]

    def host_arg_form(self, value):
        return "Const" if isinstance(value, int) else ""  # suffix must stay symbol-name-safe

    def _group_cols(self, arg):
        return arg if isinstance(arg, int) else arg.shape[0]

    def _stats_shape_attr(self):
        return f"_{self.name}_stats_smem_shape"

    def to_params(self, gemm, args):
        tensor = getattr(args, self.name)
        # One statistics slot per (tile row, group, warp_n). Sizing by tile_M
        # (not epi_tile[0]) matters on SM90, whose epi tiles are 64 rows:
        # epi_M > 1 subtiles land on distinct rows and must not alias. The
        # warp_n axis keeps a single deterministic writer per slot when the
        # epi warp layout splits N (SM120 always; SM100 2-CTA 64-row tiles).
        rows = gemm.cta_tile_shape_mnk[0]
        groups = gemm.cta_tile_shape_mnk[1] // self._group_cols(tensor)
        setattr(gemm, self._stats_shape_attr(), (rows, groups, gemm.epi_smem_warp_shape_mnk()[1]))
        return {self.name: tensor}

    def smem_bytes(self, arg_tensor, cta_tile_shape_mnk, epi_tile, warp_shape_mnk=None):
        rows = cta_tile_shape_mnk[0]
        groups = cta_tile_shape_mnk[1] // self._group_cols(arg_tensor)
        warps_n = warp_shape_mnk[1] if warp_shape_mnk is not None else 1
        return EpiSmemBytes(unstaged=rows * groups * warps_n * (Float32.width // 8))

    def smem_struct_field(self, gemm, params):
        size = math.prod(getattr(gemm, self._stats_shape_attr()))
        return (f"s_{self.name}", cute.struct.Align[cute.struct.MemRange[Float32, size], 16])

    def get_smem_tensor(self, gemm, params, storage_epi):
        return getattr(storage_epi, f"s_{self.name}").get_tensor(
            cute.make_layout(getattr(gemm, self._stats_shape_attr()))
        )

    @cute.jit
    def stats_begin(self, gemm, smem_tensor, ctx, group_cols):
        """Coordinate partition, row-broadcast reference layout, lane/warp
        geometry, and zeroed accumulators (+ barrier) — everything the fold
        and read-back need."""
        assert gemm.arch in (90, 100, 120), (
            f"{type(self).__name__} needs the acc prepass (SM90/SM100/SM120)"
        )
        tDcC = ctx.partition_for_epilogue_fn(cute.make_identity_tensor((ctx.tile_M, ctx.tile_N)))
        tDrM_ref = ctx.partition_for_epilogue_fn(
            cute.make_rmem_tensor(
                cute.make_layout((ctx.tile_M, ctx.tile_N), stride=(1, 0)), Float32
            )
        )
        if const_expr(ctx.tiled_copy_t2r is not None):
            tDcC = ctx.tiled_copy_r2s.retile(tDcC)
            tDrM_ref = ctx.tiled_copy_r2s.retile(tDrM_ref)
        tDcC = cute.group_modes(tDcC, 3, cute.rank(tDcC))
        ref_layout = cute.group_modes(tDrM_ref, 3, cute.rank(tDrM_ref))[None, None, None, 0].layout
        tiled_copy = ctx.tiled_copy_t2r if ctx.tiled_copy_t2r is not None else ctx.tiled_copy_r2s
        reference_src = ctx.tiled_copy_t2r is None
        lanes_in_N, warps_in_N, warp_n_idx, is_lane_n_leader = _lane_warp_info_n(
            tiled_copy, reference_src, ctx.tidx
        )
        # Reduction ownership is factored by the actual tiled-copy layout:
        # warp-N coordinates contribute partials to the SAME (row, group);
        # every other epilogue warp must partition M and therefore own
        # DISJOINT rows. This rules out an unmodelled replicated/spatial warp
        # mode whose writers would race in the same smem plane.
        _, warp_layout_MN = _get_lane_warp_layouts(tiled_copy, reference_src)
        warps_in_M = const_expr(cute.size(warp_layout_MN, mode=[0]))
        num_epi_warps = const_expr(ctx.num_epi_threads // cute.arch.WARP_SIZE)
        assert warps_in_M * warps_in_N == num_epi_warps, (
            "grouped stats require every non-N epilogue warp to partition M"
        )
        smem_warps_n = const_expr(cute.size(smem_tensor, mode=[2]))
        assert warps_in_N == smem_warps_n, (
            "grouped-stats smem plane count must match the tiled-copy warp-N layout"
        )
        # Fill the smem planes with the fold identity: begin runs before the
        # driver prepass sweep. Needed even though fn_prepass_end STOREs (not
        # adds): a warp whose column interleave misses a group never writes
        # that plane, and persistent tiles reuse the smem — readers must see
        # the identity there.
        # Strided: the flat extent can exceed the epilogue thread count
        # (e.g. 192-row tiles under pingpong's single 128-thread warpgroup,
        # whose exclusive epilogue window covers the shared smem).
        total = const_expr(cute.size(smem_tensor.shape))
        sFlat = cute.make_tensor(smem_tensor.iterator, cute.make_layout(total))
        for i0 in cutlass.range(0, total, ctx.num_epi_threads, unroll_full=True):
            i = i0 + ctx.tidx
            if i < total:
                sFlat[i] = Float32(self._fold_identity())
        ctx.epilogue_barrier.arrive_and_wait()
        lane_info = (lanes_in_N, warps_in_N, warp_n_idx, is_lane_n_leader)
        # Register-resident statistics for the sweep: (rows_total, group ordinals).
        # Static indexing requires each thread's per-subtile run to lie in one
        # group, and subtile/group boundaries to nest.
        epi_shape = cute.zipped_divide(
            cute.make_layout((ctx.tile_M, ctx.tile_N)), ctx.epi_tile
        ).shape
        n_e = const_expr(cute.size(epi_shape[0][1]))
        epi_m_cnt = const_expr(cute.size(epi_shape[1][0]))
        epi_n_cnt = const_expr(cute.size(epi_shape[1][1]))
        # Per-thread column step between consecutive N subtiles: equals n_e when
        # subtiles are contiguous, or n_e // warps_in_N on SM100 2-CTA cta_m=64
        # where each subtile is split across 2 N-warps.
        cols = [cute.crd2idx((0, 0, 0, (0, e)), tDcC.layout)[1] for e in range(epi_n_cnt)]
        step_n = const_expr(cols[1] - cols[0] if epi_n_cnt > 1 else n_e // warps_in_N)
        assert cols == [cols[0] + e * step_n for e in range(epi_n_cnt)], f"{cols=}"
        assert max(group_cols, step_n) % min(group_cols, step_n) == 0, (
            "grouped stats need the per-subtile N step and group width to nest"
        )
        rows_sub = const_expr(
            cute.size(layout_utils.convert_layout_zero_stride(ref_layout, ref_layout), mode=[0])
        )
        warp_span = const_expr(epi_n_cnt * step_n)
        # When warp_span and group_cols nest, every warp groups its epi_n
        # subtiles uniformly by e_per_ord into rStats and stores each
        # (row, group, warp_n) smem slot once. When a warp boundary bisects a
        # group (e.g. tile_N=192, warps_in_N=2 -> warp_span=96 with
        # group_cols=64), warps differ in which epi_n pairs share a group, so
        # keep one rStats slot per epi_n and combine into smem in fn_prepass_end.
        warp_nested = const_expr(max(group_cols, warp_span) % min(group_cols, warp_span) == 0)
        assert warp_nested or warps_in_N > 1, "single N-warp must nest with group_cols"
        e_per_ord = const_expr(min(epi_n_cnt, max(1, group_cols // step_n)) if warp_nested else 1)
        n_ords = const_expr(epi_n_cnt // e_per_ord)
        rStats = cute.make_rmem_tensor((rows_sub * epi_m_cnt, n_ords), Float32)
        rStats.fill(self._fold_identity())
        geom = (rows_sub, e_per_ord, epi_m_cnt, n_ords, warp_nested)
        return (
            smem_tensor,
            tDcC,
            ref_layout,
            group_cols,
            lane_info,
            rStats,
            geom,
            ctx.num_epi_threads,
            ctx.tidx,
        )

    @cute.jit
    def stats_slice(self, state, epi_coord):
        smem_tensor, tDcC, ref_layout, group_cols, lane_info, rStats, geom = state[:7]
        rows_sub, e_per_ord = geom[0], geom[1]
        # Static register indices for this subtile: row base from epi_m, and
        # the group's thread-relative visit ordinal from epi_n.
        row_base = const_expr(epi_coord[0] * rows_sub)
        ord_n = const_expr(epi_coord[1] // e_per_ord)
        return (
            smem_tensor,
            tDcC[None, None, None, epi_coord],
            ref_layout,
            group_cols,
            lane_info,
            rStats,
            row_base,
            ord_n,
        )

    @cute.jit
    def fn_sink_flush(self, gemm, state, frag):
        """Prepass sink: fold frag (the statistic input) into the register
        statistics at static (row, ordinal) slots — no smem and no shuffles
        in the sweep; fn_prepass_end exchanges and stores once per slot."""
        combine = self._combine_op()
        stats = state[0]
        ref_layout, group_cols = stats[2], stats[3]
        rStats, row_base, ord_n = stats[5], stats[6], stats[7]
        x_mn = layout_utils.convert_layout_zero_stride(frag, ref_layout)
        num_rows = const_expr(cute.size(x_mn, mode=[0]))
        num_cols = const_expr(cute.size(x_mn, mode=[1]))
        assert group_cols % num_cols == 0, "thread column run must divide the group width"
        for r in cutlass.range_constexpr(num_rows):
            partial = Float32(self._fold_identity())
            for c in cutlass.range(num_cols, unroll_full=True):
                partial = combine(partial, x_mn[r, c])
            rStats[row_base + r, ord_n] = combine(rStats[row_base + r, ord_n], partial)

    @cute.jit
    def fn_prepass_end(self, gemm, state):
        """Prepass-end flush: butterfly each register slot across the N-lane
        group (fixed tree), retain a finalized register value immediately when
        no cross-warp fold is needed, and store the RAW partial once to its
        (row, group, warp_n) smem plane. The driver's barrier after this hook
        publishes all raw planes before cross-warp register resolution."""
        smem_tensor, tDcC, ref_layout, group_cols, lane_info, rStats, geom = state[0][:7]
        lanes_in_N, warps_in_N, warp_n_idx, is_lane_n_leader = lane_info
        rows_sub, e_per_ord, epi_m_cnt, n_ords, warp_nested = geom
        combine = self._combine_op()
        for em in cutlass.range_constexpr(epi_m_cnt):
            for o in cutlass.range_constexpr(n_ords):
                c_mn = layout_utils.convert_layout_zero_stride(
                    tDcC[None, None, None, (em, o * e_per_ord)], ref_layout
                )
                for r in cutlass.range_constexpr(rows_sub):
                    partial = rStats[em * rows_sub + r, o]
                    if const_expr(lanes_in_N > 1):
                        partial = cute.arch.warp_reduction(
                            partial, combine, threads_in_group=lanes_in_N
                        )
                    if const_expr(warps_in_N == 1):
                        # The full statistic is in hand. Finalize its replicated
                        # all-reduce value in every consumer lane and retain
                        # only the STATS in rStats (never the GEMM accumulator).
                        rStats[em * rows_sub + r, o] = self.stat_value(partial, group_cols)
                    if is_lane_n_leader:
                        # coord = (tile-M row, first column of the run) —
                        # column // group_cols is the absolute group.
                        coord = c_mn[r, 0]
                        g = coord[1] // group_cols
                        if const_expr(warp_nested):
                            smem_tensor[coord[0], g, warp_n_idx] = partial
                        else:
                            smem_tensor[coord[0], g, warp_n_idx] = combine(
                                smem_tensor[coord[0], g, warp_n_idx], partial
                            )

    def prepass_resolve_needed(self, gemm):
        """Cross-warp register resolution is needed exactly when the epilogue
        warp layout splits N. The driver's first prepass barrier has already
        made every raw partial plane visible."""
        return getattr(gemm, self._stats_shape_attr())[2] > 1

    @cute.jit
    def fn_prepass_resolve(self, gemm, state):
        """Post-barrier all-reduce (warps_n > 1): every consumer lane folds
        the raw smem planes for its own (row, group) slots in fixed order,
        applies ``stat_value``, and overwrites its thread-private rStats.
        No shared writes means no second barrier."""
        stats = state[0]
        smem_tensor, tDcC, ref_layout, group_cols, lane_info, rStats, geom = stats[:7]
        warps_in_N = lane_info[1]
        rows_sub, e_per_ord, epi_m_cnt, n_ords, _ = geom
        combine = self._combine_op()
        for em in cutlass.range_constexpr(epi_m_cnt):
            for o in cutlass.range_constexpr(n_ords):
                c_mn = layout_utils.convert_layout_zero_stride(
                    tDcC[None, None, None, (em, o * e_per_ord)], ref_layout
                )
                for r in cutlass.range_constexpr(rows_sub):
                    coord = c_mn[r, 0]
                    group = coord[1] // group_cols
                    total = smem_tensor[coord[0], group, 0]
                    for w in cutlass.range_constexpr(1, warps_in_N):
                        total = combine(total, smem_tensor[coord[0], group, w])
                    rStats[em * rows_sub + r, o] = self.stat_value(total, group_cols)

    # --- Stats-only defaults: the host arg's length fixes the group width;
    # the value port broadcasts a per-row function of the finalized statistic.
    # Subclasses with extra per-element resources override all three, keeping
    # the stats state as element 0 (fn_sink_flush reads it there). ---
    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        return (self.stats_begin(gemm, smem_tensor, ctx, const_expr(self._group_cols(param))),)

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        return [self.stats_slice(state[0], epi_coord)]

    def stat_value(self, total, group_cols):
        """Per-row Float32 value derived from the finalized (row, group)
        statistic — the default ``fn_prepare``'s only hook. ``group_cols``
        is the compile-time group width (for mean-style finalizes)."""
        raise NotImplementedError

    def out(self, name):
        """Companion gmem writer for this op's finalized values — declare it
        in ``extra_ops``; see GroupedColStatsOut."""
        return GroupedColStatsOut(name, self)

    @cute.jit
    def fn_prepare(self, gemm, state, paired):
        stats = state[0]
        c_cur, ref_layout = stats[1], stats[2]
        out = cute.make_rmem_tensor(c_cur.layout.shape, Float32)
        out_mn = layout_utils.convert_layout_zero_stride(out, ref_layout)
        rStats, row_base, ord_n = stats[5], stats[6], stats[7]
        for r in cutlass.range_constexpr(cute.size(out_mn, mode=[0])):
            # Finalized values are register-resident for both the single- and
            # multi-warp_n paths; fn_prepass_end / fn_prepass_resolve wrote
            # them back to rStats before the main sweep.
            v = rStats[row_base + r, ord_n]
            for c in cutlass.range(cute.size(out_mn, mode=[1]), unroll_full=True):
                out_mn[r, c] = v
        return out


class GroupedColStatsOut(EpiOp):
    """Companion gmem writer for a GroupedColStatsBase op: write the sibling's
    finalized per-(row, group) values (``stat_value``) to a
    (l?, m, ceil(N/group_cols)) buffer.

    The sibling's smem contains raw per-warp_n partial planes after the prepass
    barrier. At the first main-phase subtile this op elects one flat writer per
    (row, group), folds those planes in fixed order, finalizes, and writes
    directly to gmem — no finalized-smem publication or second barrier.
    This is outside the per-element hot path (contrast: routing the value port
    through a reduce sink costs a combine per element, and a reduce slot is per
    (row, n-tile) — too coarse for sub-tile groups like per-head rstd).
    Declare via ``extra_ops`` alongside the stats op (the fn never sees it);
    the buffer arg is optional — absent, the op is compiled out."""

    is_mutated = True

    def __init__(self, name, stats_op):
        super().__init__(name)
        assert isinstance(stats_op, GroupedColStatsBase), "stats_op must be a grouped-stats op"
        self.stats_op = stats_op

    def config_key(self):
        return (self.stats_op.cache_key(),)

    def host_fake_arg(self, key, fctx):
        dtype, ndim = key
        groups = cute.sym_int()
        shape = (fctx.l, fctx.m, groups) if ndim == 3 else (fctx.m, groups)
        return make_fake_tensor(dtype, shape, leading_dim=ndim - 1, divisibility=1)

    @shape_only
    def host_validate(self, value, *, m, n, tile_M, tile_N, batch, varlen_m, epi_args):
        """Buffer shape from the sibling's group width (its 1-D arg length):
        (l?, m, n/width), with the groups nesting in N and in the tile."""
        descriptor = epi_args[self.stats_op.name]
        self.stats_op.host_validate(descriptor, n=n, tile_N=tile_N)
        width = self.stats_op._group_cols(descriptor)
        inner = (m, -(-n // width))
        expected = inner if varlen_m or batch is None else (batch, *inner)
        if tuple(value.shape) != expected:
            raise ValueError(f"'{self.name}': expected shape {expected}, got {tuple(value.shape)}")

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: assume_stride_divisibility(getattr(args, self.name))}

    def get_smem_tensor(self, gemm, params, storage_epi):
        # The SIBLING's stats planes (its to_params stashed the shape).
        return getattr(storage_epi, f"s_{self.stats_op.name}").get_tensor(
            cute.make_layout(getattr(gemm, self.stats_op._stats_shape_attr()))
        )

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        return (smem_tensor, ctx.num_epi_threads)

    @cute.jit
    def end_loop_stage(
        self,
        gemm,
        param,
        state,
        epi_coord,
        epi_tile,
        tiled_copy_t2r,
        tiled_copy_r2s,
        tidx,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        """First main-phase subtile: stage this op for the finish phase. No
        barrier request — the sibling's prepass barrier already ordered the
        raw warp_n stats planes this op reads."""
        if const_expr(epi_coord[0] == 0 and epi_coord[1] == 0):
            return (False, (state, tidx))
        return None

    @cute.jit
    def end_loop_finish(
        self,
        gemm,
        param,
        staged,
        tile_coord_mnkl,
        varlen_manager,
        tile_shape_mn: cutlass.Constexpr = None,
    ):
        """Elect one writer per (row, group), fold the sibling's raw warp_n
        planes, finalize, and write directly to gmem. The value port uses
        rStats and never reads stats smem in the main pass."""
        state, tidx = staged
        sStats, num_epi_threads = state
        rows, groups, warps_n = getattr(gemm, self.stats_op._stats_shape_attr())
        group_cols = const_expr(gemm.cta_tile_shape_mnk[1] // groups)
        combine = self.stats_op._combine_op()
        batch_idx = tile_coord_mnkl[3]
        limit_m = min(varlen_manager.len_m(batch_idx) - tile_coord_mnkl[0] * rows, rows)
        # (l, m, G) batched; (m, G) dense-2D (batch_idx == 0) or varlen_m
        # (total_m rows, segment offset via cu_seqlens).
        if const_expr(cute.rank(param) == 3):
            mOut = param[batch_idx, None, None]
        elif const_expr(varlen_manager.varlen_m):
            mOut = cute.domain_offset((varlen_manager.params.cu_seqlens_m[batch_idx], None), param)
        else:
            mOut = param
        limit_g = mOut.shape[1]
        row0 = tile_coord_mnkl[0] * rows
        g0 = tile_coord_mnkl[1] * groups
        total_slots = const_expr(rows * groups)
        for i0 in cutlass.range(0, total_slots, num_epi_threads, unroll_full=True):
            i = i0 + tidx
            if i < total_slots:
                r = i // groups
                g = i % groups
                if r < limit_m and g0 + g < limit_g:
                    stat = sStats[r, g, 0]
                    for w in cutlass.range_constexpr(1, warps_n):
                        stat = combine(stat, sStats[r, g, w])
                    mOut[row0 + r, g0 + g] = self.stats_op.stat_value(stat, group_cols)


class OnlineLSEReduce(ColVecReduce):
    """Online log-sum-exp column reduction: out[m, n_tile] = log sum_n exp(v).

    Host finalize is the logsumexp fold over the per-N-tile partials (see
    ``VecReduce.host_finalize``).

    The coupled (running max, running sum) accumulator is what a plain
    ``combine=`` cannot express: every new value may rescale the sum. The fn
    just returns the logit under this op's name (sink port); numerical
    stability is owned here. Output is per-N-tile partials like ColVecReduce
    ((l, m, n_tiles)); the host finalizes with a (tiny, stable) logsumexp over
    the n_tiles axis.

    Ragged last N tiles are handled like plain max VecReduce: the fold masks
    OOB elements to the fold identity via a per-element select on the N
    coordinate (OOB accumulator zeros are not an LSE identity), so N need not
    be divisible by tile_N. The select keeps the exp chain straight-line —
    measured ~1.4% on an epilogue-exposed shape (H100, 8k x 8k x 512) and
    <0.7% elsewhere, vs ~38% for a per-element branch. Pass
    ``check_oob=False`` (CUTLASS's ``VisitCheckOOB``) to compile it out when
    N is known tile_N-divisible; the frontend host rejects ragged N then.
    """

    def __init__(self, name=None, check_oob=True, optional=False):
        super().__init__(name, optional=optional)
        self.check_oob = check_oob

    def host_finalize(self, partials):
        return torch.logsumexp(partials, dim=-1)

    def config_key(self):
        base = (self.combine, self.check_oob)
        return (*base, True) if self.optional else base

    # The fold identity is a true -inf (exact for genuinely -inf logits,
    # e.g. attention masks — a finite sentinel like -1e30 is not). The one
    # hazard is an all-identity ("empty") slot: exp(x - m_new) with
    # m_new == -inf is (-inf) - (-inf) = NaN, which poisons the sum through
    # every later rescale. Guard: subtract 0 instead when m_new == -inf
    # (one select per SLOT/merge step, not per element) — exp(-inf - 0) = 0,
    # leaving the exact empty state (m = -inf, s = 0).
    _NEG_INF = -math.inf

    # The inter-warp exchange carries the coupled (max, sum) pair per row per
    # non-leader warp; smem sizing and the whole end_loop protocol come from
    # ColVecReduce's tuple-valued engine.
    reduce_planes = 2

    @cute.jit
    def _end_loop_values(self, state, epi_coord):
        return (
            state[0][None, None, None, epi_coord[0], epi_coord[1]],
            state[1][None, None, None, epi_coord[0], epi_coord[1]],
        )

    @cute.jit
    def _end_loop_smem(self, state):
        return state[2]

    @cute.jit
    def _merge(self, vals, others):
        m, s = vals
        om, os = others
        m_new = cute.arch.fmax(m, om)
        m_sub = self._guard_neg_inf(m_new)
        s_new = s * cute.math.exp(m - m_sub, fastmath=True) + os * cute.math.exp(
            om - m_sub, fastmath=True
        )
        return (m_new, s_new)

    @cute.jit
    def _guard_neg_inf(self, m_new):
        """Subtrahend for the exp args: 0 when the running max is still the
        -inf identity (empty slot), so exp(-inf - 0) = 0 instead of
        exp(NaN). One select, amortized over the slot's elements."""
        return Float32(cutlass.select_(m_new == Float32(self._NEG_INF), Float32(0.0), m_new))

    @cute.jit
    def _finalize(self, vals):
        return cute.math.log(vals[1], fastmath=True) + vals[0]

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        vec_mma_layout = cute.make_layout((ctx.tile_M, ctx.tile_N), stride=self._broadcast_stride())
        acc_layout = ctx.partition_for_epilogue_fn(
            cute.make_rmem_tensor(vec_mma_layout, Float32)
        ).layout
        tDrMax = cute.make_rmem_tensor(acc_layout, Float32)
        tDrSum = cute.make_rmem_tensor(acc_layout, Float32)
        state = (tDrMax, tDrSum, smem_tensor)
        if const_expr(self.check_oob):
            # OOB accumulator zeros are NOT an LSE identity (unlike add), so the
            # fold predicates on the per-element N coordinate against the ragged
            # tile boundary. Same partitioning as the accumulators, so linear
            # indices line up in fn_sink_flush.
            tDcD = ctx.partition_for_epilogue_fn(
                cute.make_identity_tensor((ctx.tile_M, ctx.tile_N))
            )
            limit_n = ctx.varlen_manager.len_n() - ctx.tile_coord_mnkl[1] * ctx.tile_N
            state = (tDrMax, tDrSum, smem_tensor, tDcD, limit_n)
        return state

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        m_cur = state[0][None, None, None, epi_coord[0], epi_coord[1]]
        s_cur = state[1][None, None, None, epi_coord[0], epi_coord[1]]
        if const_expr(epi_coord[self._reduce_dim()] == 0):
            cute.filter_zeros(m_cur).fill(self._NEG_INF)
            cute.filter_zeros(s_cur).fill(0.0)
        loop_state = (m_cur, s_cur)
        if const_expr(self.check_oob):
            c_cur = state[3][None, None, None, epi_coord[0], epi_coord[1]]
            loop_state = (m_cur, s_cur, c_cur, state[4])
        return loop_state

    @cute.jit
    def _fold(self, m_acc, s_acc, frag, coords=None, limit_n=None, tile_shape_mn=None):
        # Two-pass block fold per accumulator slot (same-row elements alias
        # through the zero-stride slice; group them and fold the block):
        # THREAD-LOCAL fragment max first (FMNMX tree, no exp), then ONE
        # rescale of the running sum and ONE exp per element; the coupled
        # (max, sum) cross-lane exchange happens once per M stripe in
        # end_loop. The naive per-element online recurrence pays two exps per
        # element, and MUFU.EX2 (quarter-rate pipe) is the fold's wall — this
        # halves it. (Broadcasting a common row max across N lanes per
        # subtile instead would cost log2(lanes_in_N) shuffle+fmax per slot
        # PER SUBTILE to save one exp-ful merge PER STRIPE — strictly more
        # ops at 8 subtiles/stripe.) The OOB select and compare are ALU ops
        # that mostly hide under the MUFU wall.
        if const_expr(coords is not None):
            # Mask OOB lanes to the fold identity (-inf): fmax keeps m_old
            # and exp(-inf - m_sub) = 0, so masked elements contribute
            # nothing; an all-masked slot stays at the exact empty state
            # (m = -inf, s = 0) via the _guard_neg_inf subtrahend. The frag
            # is this sink's scratch (one flush per fragment), so masking in
            # place is safe.
            #
            # Rebased compare: coords[i][1] = n_base(thread) + off_n(i), with
            # off_n static from the partition layout (projected onto N by
            # composing with (tile_M, tile_N):(0, 1)). Comparing the static
            # offset — an ISETP immediate — against limit_n - n_base deletes
            # the per-element coordinate materialization; ptxas can't rebase
            # itself because it sees `base | off` and can't prove the OR adds.
            lay_n = cute.composition(cute.make_layout(tile_shape_mn, stride=(0, 1)), coords.layout)
            limit_rel = limit_n - coords[0][1]
            for i in cutlass.range(cute.size(frag), unroll_full=True):
                off_n = cute.crd2idx(i, lay_n)
                frag[i] = frag[i] if off_n < limit_rel else self._NEG_INF
        ref = m_acc.layout
        frag_g = layout_utils.convert_layout_zero_stride(frag, ref)
        m_g = layout_utils.convert_layout_zero_stride(m_acc, ref)[None, 0]
        s_g = layout_utils.convert_layout_zero_stride(s_acc, ref)[None, 0]
        n_aliased = const_expr(cute.size(frag_g, mode=[1]))
        for si in cutlass.range(cute.size(m_g), unroll_full=True):
            m_old = m_g[si]
            vmax = frag_g[si, 0]
            for j in cutlass.range_constexpr(1, n_aliased):
                vmax = cute.arch.fmax(vmax, frag_g[si, j])
            m_new = cute.arch.fmax(m_old, vmax)
            m_sub = self._guard_neg_inf(m_new)
            s_new = s_g[si] * cute.math.exp(m_old - m_sub, fastmath=True)
            for j in cutlass.range_constexpr(n_aliased):
                s_new = s_new + cute.math.exp(frag_g[si, j] - m_sub, fastmath=True)
            s_g[si] = s_new
            m_g[si] = m_new

    @cute.jit
    def fn_sink_flush(self, gemm, state, frag):
        # With check_oob, OOB columns (ragged last N tile) are masked to the
        # fold identity: the accumulator zeros there are not an LSE identity.
        m_acc, s_acc = state[0], state[1]
        if const_expr(self.check_oob):
            self._fold(
                m_acc, s_acc, frag, state[2], state[3], tile_shape_mn=gemm.cta_tile_shape_mnk[:2]
            )
        else:
            self._fold(m_acc, s_acc, frag)


@dsl_user_op
def _dup_s16sat_from_s32(x: Int32, *, loc=None, ip=None) -> Uint32:
    """sat16(x) packed into both halves of a b32 (one ALU instruction).

    Feeds the f16x2 EQUALITY compares below as raw bit patterns: f16
    equality is bit equality away from NaN/±0, and this scheme is exact for
    ALL int32 inputs when the comparands are small POSITIVE ints — in-range
    values map injectively, high saturation (0x7FFF) and the in-range slice
    [31745, 32767] are f16 NaNs (match nothing), low saturation 0x8000 is
    -0.0 (aliases only a ±0 comparand — callers bias by +1 so no comparand
    is zero), and f16 compares never flush denormals. This replaces a
    cvt.rn.f16.s32 (quarter-rate XU pipe) whose exactness needed a rounding
    argument."""
    return Uint32(prims.convert_and_pack_integer(x, x, T.i16(), is_signed=True, loc=loc, ip=ip))


@dsl_user_op
def _selp_pair_f16x2(
    a2: Uint32, b2: Uint32, f0: Float32, f1: Float32, vin: Float32, *, loc=None, ip=None
) -> Float32:
    """One packed f16x2 equality (HSETP2: TWO predicates per instruction) plus
    the two dependent f32 selects — 3 SASS for 2 elements vs 4 for the scalar
    ISETP+FSEL pair. Inline PTX: the DSL has no two-predicate compare."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(a2).ir_value(loc=loc, ip=ip),
                Uint32(b2).ir_value(loc=loc, ip=ip),
                Float32(f0).ir_value(loc=loc, ip=ip),
                Float32(f1).ir_value(loc=loc, ip=ip),
                Float32(vin).ir_value(loc=loc, ip=ip),
            ],
            "{.reg .pred p, q; .reg .f32 t;\n"
            "setp.eq.f16x2 p|q, $1, $2;\n"
            "selp.f32 t, $3, $5, p;\n"
            "selp.f32 $0, $4, t, q;}",
            "=f,r,r,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


class ColVecSelect(EpiOp):
    """Per-row column selection ("gather along N"): out[m] = the fn value at
    column idx[m], written directly to an (l, m) / (m,) f32 colvec.

    The fn returns the value under this op's name (a plain sink plane). The
    per-row column index arrives through a companion integer ColVecLoad
    (int32/int64) declared in ``extra_ops`` — the fn never sees it. This op
    reads idx[row] straight from the companion's staged smem (one broadcast
    LDS per aliased row-slot; smem is runtime-addressable where register
    fragments are not) and compares in INTEGER against the static
    per-element N offsets (rebased-compare idiom of OnlineLSEReduce._fold:
    one ISETP against an immediate per element). At most one element in the
    whole (M, N) grid satisfies ``col == idx[row]``, so unlike a reduce
    there is no fold, no lane/warp exchange, and no barrier: whichever
    thread holds the matching element predicated-stores it straight to
    gmem. Rows whose index falls outside [0, N) (e.g. ignore_index -100)
    are never written — pre-fill the output when that matters.

    (Routing the index through the fn as a value-port operand instead costs
    measurably more on an epilogue-exposed shape: the broadcast index frags
    get materialized per element, converted to f32, and collected into a
    second sink plane — all deleted by the companion-smem read.)

    Extraction structure (see fn_sink_flush): per M-stripe, precompute WHICH
    epi_n subtile each row-slot's target falls in and OR one-hot bits into a
    Uint32 register mask; every subtile flush then tests one trace-time-
    constant bit (`mask & (1 << epi_n)` = a LOP3 + branch — no smem load, no
    compares on the hot path). The rarely-taken block extracts via packed
    f16x2 equality (setp.eq.f16x2: TWO predicates per instruction, inline
    PTX) — static footprint matters because the block is instantiated per
    subtile and its I-cache pressure is the measurable residual on short-K
    D-less shapes. Free vs the plain online-LSE epilogue at K >= 1024.

    TOMBSTONES — measured dead ends, do not retry (H100, M=4096 V=128256,
    pp 128x192, same-process interleaved medians):
      * idx through the fn value port (scaled two-plane sink): broadcast
        index frags materialized per element + f32 cvt + a second collection
        plane — several times the select tax of the companion-smem read.
      * per-element `if` around the store: ptxas rebuilds the entire gmem
        address chain inside every element's BSSY/BRA block (+25% kernel).
      * separate `hit` boolean guarding the store: ptxas emits the compare
        chain TWICE (a predicate chain for the branch plus FSELs
        re-materialized inside it) — guard on the selected value instead.
      * FMNMX tree over independent selects (more ILP than a serial fold):
        LOSES on the throughput-bound cooperative schedule — the epilogue
        wall is the warpgroup-shared ALU pipe, not select latency.
      * UNFENCED one-hot R2P extraction (flash-attn mask.py digit-inversion
        of the j->offset map; R2P confirmed in SASS): loses to the fenced
        window everywhere (K=512 D-less 1.18x vs 0.98x of plain) — R2P pays
        when every element consumes a predicate every visit (attention
        masking), not needle-in-haystack equality.
      * one-hot R2P as the FENCED block body: correct, but static size is a
        wash vs the scalar chain; select tax at K=512 D-less: scalar
        ISETP+FSEL chain +0.166ms, one-hot R2P +0.137, packed f16x2 +0.124
        (1 I2F.F16 + 4 HSETP2 + 8 FSEL per 8-element slot; ptxas folds the
        offset pairs into HSETP2 half2 immediates and dual-issues the
        broadcast via the .H0_H0 operand) — f16x2 shipped.
    """

    fn_port = "sink"
    is_mutated = True

    def __init__(self, name, idx_op):
        super().__init__(name)
        if not isinstance(idx_op, ColVecLoad):
            raise ValueError(
                f"ColVecSelect {name!r}: idx_op must be the companion ColVecLoad "
                "staging the per-row column indices"
            )
        self.idx_op = idx_op

    def config_key(self):
        return (self.idx_op.cache_key(),)

    def host_fake_arg(self, key, fctx):
        dtype, ndim = key
        shape = (fctx.l, fctx.m) if ndim == 2 else (fctx.m,)
        return make_fake_tensor(dtype, shape, leading_dim=ndim - 1, divisibility=1)

    def param_fields(self):
        return [(self.name, object, None)]

    def to_params(self, gemm, args):
        return {self.name: assume_stride_divisibility(getattr(args, self.name))}

    def sink_alloc_shape(self, lead, n, tile_m, tile_n, num_seqs=None):
        # Full colvec, not per-tile partials: config-independent (tiles
        # ignored), and there is no host_finalize — the buffer IS the result.
        return tuple(lead)

    def sink_m_dims(self):
        if type(self).sink_alloc_shape is not ColVecSelect.sink_alloc_shape:
            return None
        return (-1,)

    @shape_only
    def host_validate(self, value, *, m, n, tile_M, tile_N, batch, varlen_m, epi_args):
        _validate_column_index(self.name, self.idx_op, epi_args)
        expected = (m,) if varlen_m or batch is None else (batch, m)
        if tuple(value.shape) != expected:
            raise ValueError(
                f"sink '{self.name}': expected shape {expected}, got {tuple(value.shape)}"
            )
        if value.dtype != torch.float32:
            raise ValueError(f"sink '{self.name}' must be float32, got {value.dtype}")

    def get_smem_tensor(self, gemm, params, storage_epi):
        return self.idx_op.get_smem_tensor(gemm, params, storage_epi)

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        # Reference colvec-broadcast partition: its zero-N-stride layout
        # groups aliased same-row elements in fn_sink_flush (layout only —
        # the tensor itself is never read or written, so it costs nothing).
        vec_mma_layout = cute.make_layout((ctx.tile_M, ctx.tile_N), stride=(1, 0))
        tDrRef = ctx.partition_for_epilogue_fn(cute.make_rmem_tensor(vec_mma_layout, Float32))
        tDcD = ctx.partition_for_epilogue_fn(cute.make_identity_tensor((ctx.tile_M, ctx.tile_N)))
        if const_expr(ctx.varlen_manager.varlen_m):
            mVec = cute.domain_offset(
                (ctx.varlen_manager.params.cu_seqlens_m[ctx.batch_idx],), param
            )
        elif const_expr(cute.rank(param) == 2):
            mVec = param[ctx.batch_idx, None]
        else:
            mVec = param  # dense rank-1 (m,)
        gVec = cute.local_tile(mVec, (ctx.tile_M,), (ctx.tile_coord_mnkl[0],))
        limit_m = min(
            ctx.varlen_manager.len_m(ctx.batch_idx) - ctx.tile_coord_mnkl[0] * ctx.tile_M,
            ctx.tile_M,
        )
        n_total = ctx.varlen_manager.len_n()
        n_off = ctx.tile_coord_mnkl[1] * ctx.tile_N
        epi_shape = cute.zipped_divide(
            cute.make_layout((ctx.tile_M, ctx.tile_N)), ctx.epi_tile
        ).shape[1]
        n_epi = const_expr(cute.size(epi_shape[1]))
        # step_n is how far this thread's columns move from one N subtile to
        # the next. It equals the subtile width (tile_N // n_epi) when each
        # subtile is one contiguous range of columns. On SM100 2-CTA with
        # tile_M=128 (cta_tile_M=64, cluster_M=2) and n_epi > 1, the (2, 2)
        # epilogue warp layout splits each subtile into two ranges — e.g. for
        # tile_N=256 without C, subtile 0 is columns 0-31 (warps 0-1) and
        # 128-159 (warps 2-3), and subtile 1 is 32-63 and 160-191, so step_n
        # is 32 while the subtile width is 64.
        cols = [cute.crd2idx((0, 0, 0, 0, e), tDcD.layout)[1] for e in range(n_epi)]
        step_n = const_expr(cols[1] - cols[0] if n_epi > 1 else ctx.tile_N)
        assert cols == [cols[0] + e * step_n for e in range(n_epi)], f"{cols=}"
        # Per-stripe state for the subtile bitmask: the rebased target
        # per row-slot and the Uint32 hit mask over epi_n subtiles.
        assert n_epi <= 32, "ColVecSelect: > 32 N subtiles per tile needs mask chunking"
        ref0 = tDrRef[None, None, None, 0, 0]
        n_slots = const_expr(
            cute.size(layout_utils.convert_layout_zero_stride(ref0, ref0.layout), mode=[0])
        )
        tMask = cute.make_rmem_tensor(1, Uint32)
        tRel0 = cute.make_rmem_tensor(n_slots, Int32)
        return (
            smem_tensor,
            tDrRef,
            tDcD,
            gVec,
            limit_m,
            n_total,
            n_off,
            tMask,
            tRel0,
            n_epi,
            step_n,
        )

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        ref_cur = state[1][None, None, None, epi_coord[0], epi_coord[1]]
        c_cur = state[2][None, None, None, epi_coord[0], epi_coord[1]]
        return (state[0], ref_cur, c_cur, *state[3:], epi_coord)

    @cute.jit
    def fn_sink_flush(self, gemm, state, frag):
        (
            sIdx,
            ref_frag,
            coords,
            gVec,
            limit_m,
            n_total,
            n_off,
            tMask,
            tRel0,
            n_epi,
            step_n,
            epi_coord,
        ) = state
        ref = ref_frag.layout
        frag_g = layout_utils.convert_layout_zero_stride(frag, ref)
        coords_g = layout_utils.convert_layout_zero_stride(coords, ref)
        # Static per-element N offset relative to the thread's base column
        # (rebased compare, same idiom as OnlineLSEReduce._fold): the compare
        # is one ISETP against an immediate, no per-element coordinate
        # materialization.
        lay_n = cute.composition(
            cute.make_layout(gemm.cta_tile_shape_mnk[:2], stride=(0, 1)), coords_g.layout
        )
        n_aliased = const_expr(cute.size(frag_g, mode=[1]))
        n_slots = const_expr(cute.size(frag_g, mode=[0]))
        # Stripe-mask window (mask.py philosophy applied to the guard):
        # the rows of a slot are fixed for a whole M stripe, so at the
        # stripe's first subtile compute, per slot, WHICH epi_n subtile
        # (if any) the target falls in, and OR one-hot bits into a
        # Uint32 mask over subtiles. Every flush then tests one
        # trace-time-constant bit — `mask & (1 << epi_n)` is a single
        # LOP3 + branch, with no smem load and no compares on the hot
        # path (vs an LDS -> IADD -> 2x ISETP -> branch chain per slot
        # per subtile). The rare taken block re-derives idx_rel from the
        # stashed rebased target with one immediate subtract per slot.
        # range_constexpr so si is a Python int: crd2idx then folds to
        # Python ints at trace time (static bounds / shift immediates).
        epi_n = const_expr(epi_coord[1])
        if const_expr(epi_n == 0 or gemm.epi_m_major):
            # First subtile of this row-stripe (epi_m_major visits new
            # rows every subtile, so it recomputes every time and the
            # mask degenerates to a per-subtile test — still correct).
            n_base0 = coords_g[0, 0][1] + n_off - epi_n * step_n
            u_idx_ty = Uint64 if const_expr(sIdx.element_type == Int64) else Uint32
            u_n_total = u_idx_ty(n_total)
            mask = Uint32(0)
            for si in cutlass.range_constexpr(n_slots):
                offs = [cute.crd2idx((si, j), lay_n) for j in range(n_aliased)]
                assert max(offs) < step_n, f"ColVecSelect: {max(offs)=} >= {step_n=}"
                row = coords_g[si, 0][0]
                idx_raw = sIdx[row]
                # OOB rows hold garbage indices (predicated g2s copy), and labels
                # outside [0, N) — including int64 values whose low 32 bits alias
                # a class, or indices in a ragged last N-tile tail — must not hit.
                # Unsigned compare in idx_raw's own width catches < 0, >= N, and
                # >= 2**32 before narrowing to Int32.
                valid_idx = (row < limit_m) & (u_idx_ty(idx_raw) < u_n_total)
                t_rel = Int32(cutlass.select_(valid_idx, Int32(idx_raw) - n_base0, -1))
                tRel0[si] = t_rel
                e = t_rel // step_n
                w = t_rel - e * step_n
                # w/e >= 0 both checked: safe under floor OR trunc
                # division semantics for negative t_rel.
                ok = (w >= 0) & (w <= max(offs)) & (e >= 0) & (e < n_epi)
                e_safe = Int32(cutlass.select_(ok, e, 0))  # shift stays in [0, 31]
                mask = mask | Uint32(cutlass.select_(ok, Uint32(1) << e_safe, Uint32(0)))
            tMask[0] = mask
        if Boolean(tMask[0] & (Uint32(1) << epi_n)):
            # Rare block body = packed f16x2 equality (below): what
            # matters here is STATIC size — the block is instantiated
            # per subtile and its I-cache footprint is the dominant
            # residual on short-K D-less shapes (ladder in the class
            # tombstones). Fresh *_cur names: a name born inside a
            # dynamic-if body that is also assigned in a sibling
            # (possibly compiled-out const_expr) arm trips
            # TYPE_UNSTABLE_JOIN (None on the not-taken path).
            for si in cutlass.range_constexpr(n_slots):
                offs_cur = [cute.crd2idx((si, j), lay_n) for j in range(n_aliased)]
                row_cur = coords_g[si, 0][0]
                # +1 bias folded into the immediate (see _select_packed16).
                ir1_cur = Int32(tRel0[si] - (epi_n * step_n - 1))
                self._select_packed16(frag_g, gVec, si, row_cur, ir1_cur, offs_cur, n_aliased)

    @cute.jit
    def _select_packed16(self, frag_g, gVec, si, row, idx1, offs, n_aliased):
        # Packed-16 compare chain: pack sat16(idx1 = idx_rel + 1, the bias
        # pre-folded into the caller's immediate subtract) into both halves
        # of a b32 once, then one setp.eq.f16x2 per OFFSET PAIR yields two
        # predicates per instruction feeding the two selects (inline PTX
        # helpers above). The compares run on raw bit patterns with
        # comparand halves = the +1-biased offsets — trace-time immediates
        # (the stripe rebase already made the offsets thread-independent
        # statics), exact for ALL idx_rel (see _dup_s16sat_from_s32); odd
        # tails pad with an f16 NaN half. The -inf miss sentinel guards the
        # store, so a genuinely -inf value at the target column is not
        # written (as in the legacy kernel).
        assert max(offs) + 1 < 31745, "packed16 select: biased offsets reach the f16 NaN range"
        a2 = _dup_s16sat_from_s32(idx1)
        val = Float32(-math.inf)
        for j in cutlass.range_constexpr(0, n_aliased, 2):
            lo = offs[j] + 1
            hi = offs[j + 1] + 1 if j + 1 < n_aliased else 0x7FFF  # NaN pad
            f1 = frag_g[si, j + 1] if j + 1 < n_aliased else Float32(0.0)
            val = _selp_pair_f16x2(a2, Uint32(lo | (hi << 16)), frag_g[si, j], f1, val)
        if val != Float32(-math.inf):
            gVec[row] = val

    # TOMBSTONE: the one-hot R2P extraction that used to live here (digit-
    # inversion of the j->offset map by pow2 strides, one-hot mask, R2P into
    # the predicate bank, valid-guarded store — flash-attn mask.py idiom) was
    # measured and removed: unfenced it loses to the stripe-mask fence by
    # ~15pp of plain-matmul time, and as the fenced block body it loses to
    # the packed f16x2 chain above (+0.137 vs +0.124ms select tax, K=512
    # D-less) while being no smaller statically. See the class docstring
    # tombstones for the full ladder before resurrecting any of it.
