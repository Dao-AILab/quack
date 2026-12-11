# Copyright (c) 2026, Han Guo, Tri Dao.
"""FlexAttention-style epilogue authoring: a plain Python function over the
accumulator, lowered onto the EpiOp machinery. The design in one page:

Layer map
---------
* quack.epilogue.ops        — EpiOps: per-tensor RESOURCE lifecycle (smem, TMA,
                              fragments, flushes: begin/begin_loop/end_loop/
                              end), host schema hooks (host_arg_key/
                              host_fake_arg/host_call_arg), and VALUE PORTS
                              (below).
* quack.gemm_runtime.identity — the LEAF: semantic fingerprints, digest
                              registries, picklable class/mod refs.
* quack.gemm_runtime.host   — generic host layer: one jit-cached compile fn
                              (the kernel CLASS is a key argument — classes
                              pickle by module+qualname, so disk keys are
                              stable and async workers import the right module
                              by unpickling), plan cache/build/run driven
                              entirely by the op schema.
* this module               — the fn contract + kernel-class minting. A mod is
                              ONE Python function called per element at trace
                              time; the minted class is a standard
                              ComposableEpiMixin subclass (its traced loops
                              live in quack.epilogue.visit), so hand-written
                              mixins remain first-class and anything the fn
                              form can't express (e.g. symmetric's scheduler)
                              stays a mixin. Value vocabulary (Pair/F2/pexp):
                              quack.epilogue.math.
* quack.epilogue.library    — the library of ready mods and reusable ops.

The fn contract
---------------
``fn(acc, **operands) -> {"D": ..., <outputs/sinks>...}``, called once per
accumulator element (or pair). Values are Float32 scalars on pre-SM100 and
:class:`F2` packed pairs on SM100 (same scalar-or-f32x2 contract as
quack.activation, whose functions compose directly; F2 arithmetic lowers to
packed f32x2 intrinsics). ``"D"`` is optional — omit it to leave the raw
accumulator. Loop shapes mirror the hand-written mixins exactly; no tracer
guesses about vectorization.

* OPERANDS are the fn's parameter names after ``acc``. Kinds are inferred
  from tensor metadata at plan time: (l, n) row broadcast / (l, m) col
  broadcast ((total_m,) rank-1 under varlen) / (l, m, n) full-tile load /
  python scalar or 1-element tensor -> Scalar. ``c`` is reserved for the GEMM
  C operand. ``ops={name: EpiOp(...)}`` pins a name to an explicit op when
  inference is ambiguous (m == n) or the op is custom.
* PAIRING (gated / dgated) is also inferred — aux buffer at half GEMM-N pairs
  the accumulator over adjacent N columns; 16-bit C at twice GEMM-N packs C
  and D two lanes per f32 element — and expressed in the body via
  ``unpack``/``pack`` (see :class:`Pair`, whose arithmetic is lane-wise).
  ``paired=("acc",)`` declares pairing when tensors give no signal (RoPE:
  full-width D, no aux).
* SINKS: ``outputs=(names,)`` declares aux tile stores (each TileStore owns
  its own dtype/rounding, so multiple mixed-dtype outputs compose); ``reduces={name:
  ColVecReduce/RowVecReduce/ScalarReduce(name, combine="add"|"max"|"min", transform=None|"sq"|"abs")}`` declares reduce
  outputs (fn returns the per-element value; buffers are per-CTA-tile
  partials). Use ``transform="sq"`` for sum-of-squares (one fused FMA from a
  single fragment) or ``scaled=True`` for a binary product ``(val, scale)``
  so the fold is one fused ``fma(val, scale, acc)`` (never rounded on its own).
  ``outs={name: sink_op}`` is the general form for any sink op
  (e.g. OnlineLSEReduce's coupled (max, sum) accumulator).
* PREPASS: ``prepass=fn2, prepass_outs=(names,)`` runs fn2 over the RAW
  accumulator before any store (driver flag epi_needs_acc_prepass; needs a
  re-readable accumulator — SM90 registers, SM100 tmem with no_release;
  pingpong is fine, its per-warpgroup epilogues are strictly exclusive so the
  stats smem is only temporally shared), feeding prepass sink ops; the same
  op then serves the main fn as a value operand carrying the finalized
  statistic (QK-norm: sq-sums -> dense rstd*w multiplier). Any transform the
  statistics must see is explicit duplicate math in fn2 — by design.
* VARLEN: pass ``cu_seqlens_m`` (and ``A_idx`` for gather); operands/outputs
  are (total_m, ...) shaped, colvecs rank-1. No prepass or TileLoad under
  varlen yet. ``cu_seqlens_n`` is the swap-AB grouped GEMM:
  A (num_seqs, m, k) per-sequence weights, B (total_n, k) the flattened rows,
  D / tile outputs (m, total_n) m-major, a gated mod pairs over M rows; scalar
  operands only (SM100). Blockscaled: SFA per sequence, SFB in per-block atoms
  (``validate_blockscaled_sf``).

Value ports (how new ops join the fn dataflow)
----------------------------------------------
An EpiOp declares ``fn_port`` — the frontend dispatches on it alone, never on
the op's type:
* "row" / "col" / "tile" / "scalar": the built-in fragment kinds (the load
  ops declare these; inference picks the same strings from tensor metadata).
* "value": the fn receives op.name as a value; ``fn_prepare`` turns the op's
  begin_loop state into a dense per-loop-index fragment.
* "apply": the fn receives a CALLABLE — ``y = rope(acc)`` — so the op's math
  slots into the fn dataflow at a user-chosen, review-visible point.
* "sink": the fn returns op.name; the frontend collects a dense fragment and
  hands it to ``fn_sink_flush`` once per subtile (fragment-level, so sinks own
  aliasing/coupled-accumulator numerics and per-subtile rescales).
One attribute makes a custom op compose with everything else here.

Speed-of-light rules (bugs otherwise; all were hit once)
--------------------------------------------------------
* Inside cutlass.range bodies, python-static branches must be
  ``const_expr(...)`` (dict comprehensions dodge the AST rewriting).
* vectorize=True demands plain loop-index addressing (no 2*i — use
  flat_divide pair views) and nonzero strides (densify broadcast fragments
  with an unrolled scalar copy first; see the _dense helpers).
* Sinks fold at fragment level: per-element accumulation into the zero-stride
  aliased accumulator slice double-counts on the SM100 packed path.
* Ragged last tile along the reduce dim: OOB accumulator lanes are ZERO —
  the identity for add and transform="abs", but not for signed max or LSE, so
  signed max/LSE mask OOB lanes to -inf per element by default; check_oob=False
  compiles the predicate out and the host then requires the reduce dim(s)
  tile-divisible (N for colvec/LSE, M for rowvec, both for scalar — varlen_m
  rejected for M-fold).

Caching and identity
--------------------
An EpiMod's ``semantic_key`` deep-fingerprints the fn (source, defaults, and
directly referenced non-dunder globals/closures, recursively — factory patterns
and plain helper edits change it) together with the prepass fn, outputs, mode,
and each op's ``cache_key()`` (type + name + ``config_key()``). The fingerprint
is FAIL-CLOSED: primitives, containers, enums, modules/classes (by name),
plain functions, bare ``@cute.jit`` / ``@dsl_user_op`` helpers, plain bound
methods with keyable receivers, partials, builtins, dataclasses,
``torch.dtype``, and objects implementing ``__quack_semantic_key__(self) ->
object`` are supported. Anything else — including custom decorator wrappers
(``@functools.wraps``, ``ContextDecorator``, ``@lru_cache``,
``torch.no_grad``), wrapped bound methods, and stateful callable instances
(e.g. ``torch.nn.Module``) — raises ``TypeError`` at decoration time rather
than risking silent stale-cubin reuse. EpiOps implement the protocol as their
``cache_key()``.

Author contract for caching:
* Pass varying values through the plain authored fn (or closures/defaults it
  reads directly), and do not mutate semantic inputs after decoration
  (``_identify`` snapshots once at construction; modules/classes key by name,
  not their attributes).
* A bare ``@cute.jit`` / ``@dsl_user_op`` helper counts by its own source
  only — its defaults, closures, and helper references are not walked. Edits
  to registered ``.py`` files (``quack/`` and ``quack.cache.EXTRA_SOURCE_DIRS``,
  registered before first cache use) invalidate the disk cache, not different
  runtime bindings. See :mod:`quack.gemm_runtime.identity` for the full design
  rationale.

Kernel classes are minted per (semantic digest, operand kinds, SM, modes)
but never cross the jit-cache boundary directly: a compile is handed
``(epi_mod, mint_key)`` and mints the class where it runs. The jit cache keys
on the mod's ``semantic_digest`` (what it is) and sends the mod itself, by
value (cloudpickle), to an async worker, so it works the same for a library
mod, a mod made in a test and one typed into a notebook. Same digest -> same
disk ``.o``, across processes and workers.

Staying async-compilable
------------------------
With ``--async-compile`` (and in autotune sweeps) a cold kernel is traced by
a pool worker: another process, with no GPU, that is sent the mod. A mod the
pool cannot use still works, but its kernels compile in-process, one at a
time; ``pytest --async-compile=N --async-compile-strict`` names each such
kernel, its test and the cause. What a new epilogue (or A-transform, same
rules) must respect:

* DSL-traced code lives at MODULE LEVEL. The DSL reads the source file of
  every ``@cute.jit`` / ``@dsl_user_op`` function it traces. The mod is sent
  by value, and in such a copy module-level functions and classes travel by
  name: the worker imports them, source and all. Anything defined inside a
  function (a nested def, a class built in a method, a lambda) travels as
  bytecode with no file behind it, and tracing it fails with
  ``UNSUP_NO_SOURCE``. The epilogue fn itself is exempt: it is called as
  plain Python at trace time, so it may be a closure, generated, or local to
  a test. Only what it CALLS under ``@cute.jit`` must be importable.
* The mod holds nothing that only exists in this process. It is pickled, so
  a compiled kernel, a launch plan or a tensor stored on it makes the pool
  refuse the kernel ("unshippable"). Per-process caches go in the mod's
  ``_PROCESS_LOCAL_CACHES``, which pickling empties.
* Nothing in the trace asks the GPU. Workers see no device; the arch comes
  from ``get_device_capacity`` (pinned by ``QUACK_ARCH``), never from torch
  or the driver.
* One spelling per value in compile-function arguments. The in-memory cache
  compares arguments with ``==``, the disk key pickles them: an IntEnum and
  its int (``RoundingMode.RN`` / ``0``), ``True`` and ``1`` are one entry in
  memory and two kernels on disk. Normalize where the plan is built.

Why this design (and not an epilogue IR)
----------------------------------------
The goals are speed of light AND low marginal cost per new epilogue, and the
two pressures meet at the op boundary:

* The fn is the COMPOSITION site. Ordering (``rope(acc) * alpha`` vs
  ``rope(acc * alpha)``) is explicit user code, reviewable in place — not
  graph topology (EVT trees) or sequencing lists. CuTe-DSL's tracing already
  inlines the fn; an epilogue-level IR would only re-derive what MLIR below
  us optimizes anyway (shared subexpressions are shared SSA values for
  free), while hiding the packed-intrinsic and register-layout control the
  hand-written mixins prove is worth having.
* EpiOps are the EXTENSION site. Whoever adds an op — a new reduction, a
  quantized store, a table load with its own prefetch pipeline — writes the
  resource lifecycle once, and ONE port method (value / apply / sink) makes
  it usable from every fn, composed with every other op, with host plumbing,
  caching, and launch inherited from the schema. The proof cases:
  RotaryCosSinLoad ran verbatim with a 15-line adapter; OnlineLSEReduce
  (a coupled accumulator no combine= flag could express) is one class that
  every mod can name in ``outs=``. Ops written before this frontend existed
  keep working in hand-written mixins unchanged — the fn form is a shortcut
  onto the same machinery, never a second framework.
* The escape hatches are graded, not cliffs: pin one operand (``ops=``),
  add one port method, or drop to a full mixin — each step keeps everything
  else composing.

Everything here is pinned by tests/test_gemm_epilogue.py: bitwise-or-1-ulp
and <=1% perf vs the hand-written mixins for every expressible epilogue.
"""

from __future__ import annotations

import hashlib
import inspect
import sys
from typing import NamedTuple, Optional


import cutlass.cute as cute
import torch
from torch import Tensor
import torch.nn.functional as F

from quack.blockscaled.operand import BlockScaledOperand
from quack.cute_dsl_utils import get_device_capacity, mlir_namedtuple, torch2cute_dtype_map
from quack.epilogue.ops import (
    ColVec,  # noqa: F401  (re-export)
    ColVecLoad,
    EpiOp,
    RowVec,  # noqa: F401  (re-export)
    RowVecLoad,
    Scalar,
    Tile,  # noqa: F401  (re-export)
    TileLoad,
    TileStore,
)
from quack.epilogue.math import F2, F16Lanes, Pair, pack, unpack  # noqa: F401  (re-exports)
from quack.epilogue.visit import _EpiModMixinBase
from quack.gemm_runtime.host import (
    BoundedPlanCache,
    GemmEpiPlan,
    build_gemm_epi_plan,
    run_gemm_epi_plan,
)
from quack.gemm_runtime.identity import (
    GemmMod,
    function_semantic_key as _function_semantic_key,
)
from quack.tile_scheduler import RasterOrderOption
from quack.gemm_config import (
    SplitKMode,
    cta_tile_shape_m,
    default_config,
)
from quack.gemm_tvm_ffi_utils import tensor_key
from quack.gemm_sm80 import GemmSm80
from quack.gemm_sm90 import GemmSm90
from quack.gemm_sm100 import GemmSm100
from quack.gemm_sm120 import GemmSm120
from quack.operand_transform.host import PackedWeight, TransformedOperand, as_transform_mod
from quack.operand_transform.transform import TransformAOperand
from quack.rounding import RoundingMode


_SM_BASE = {8: GemmSm80, 9: GemmSm90, 10: GemmSm100, 11: GemmSm100, 12: GemmSm120}

_EPI_MODES = {"element", "acc_pair", "packed_cd_b16x2"}


_KIND_TO_OP = {
    "row": RowVecLoad,
    "col": ColVecLoad,
    "tile": TileLoad,
    "scalar": Scalar,
}


def _infer_kind(name, value, m, n, varlen_m=False, varlen_n=False):
    if not isinstance(value, torch.Tensor):  # python number or SymInt/SymFloat
        return "scalar"
    if value.ndim == 0 or value.numel() == 1:
        return "scalar"
    if value.ndim in (2, 3) and tuple(value.shape[-2:]) == (m, n):
        return "tile"
    inner = value.shape[-1]
    if value.ndim <= 2 and inner in (m, n):
        if value.ndim == 1:
            # Rank-1 vectors are the varlen forms: (total_m,) colvecs under varlen_m, (total_n,)
            # rowvecs under varlen_n, offset per segment / block on the device side.
            if varlen_m and inner == m:
                return "col"
            if varlen_n and inner == n:
                return "row"
            raise ValueError(
                f"operand '{name}': rank-1 vectors are varlen vectors ((total_m,) colvecs, "
                f"(total_n,) rowvecs); dense calls pass (l, dim)"
            )
        if m == n:
            raise ValueError(
                f"operand '{name}': m == n makes row/col inference ambiguous; "
                f"pin it via @gemm_epilogue(ops={{'{name}': RowVecLoad(...) or ColVecLoad(...)}})"
            )
        return "row" if inner == n else "col"
    raise ValueError(
        f"cannot infer epilogue operand kind for '{name}' with shape {tuple(value.shape)}"
    )


def _require_shape(name, tensor, expected):
    if tensor is None:
        return
    actual = tuple(tensor.shape)
    expected = tuple(expected)
    if actual != expected:
        raise ValueError(f"{name} must have shape {expected}, got {actual}")


def _tile_shape(batch, m, n, varlen_m):
    return (m, n) if varlen_m or batch is None else (batch, m, n)


def _validate_packed_tensor(name, tensor):
    if tensor.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"{name} must be float16 or bfloat16 in packed_cd_b16x2 mode")
    if tensor.stride(-1) != 1:
        raise ValueError(f"{name} must be N-major in packed_cd_b16x2 mode")
    if tensor.storage_offset() % 2 or any(s % 2 for s in tensor.stride()[:-1]):
        raise ValueError(f"{name} storage offset and outer strides must permit a float32 view")


def _mod_gemm_key(A, B, D, C, epi_args, epi_key_overrides, *tail) -> tuple:
    """Plan-cache key for EpiMod.gemm, built from raw call inputs only (no
    validation, no kind inference): full tensor metadata for the GEMM operands
    and every epi_args entry (tensor metadata subsumes the inferred kinds and
    the shape checks; scalars key by presence — their compile mode arrives via
    epi_key_overrides), plus the config tail. A hit is exactly a replay of a
    previously validated call with different data pointers."""
    epi_meta = tuple(
        (name, tensor_key(v) if hasattr(v, "stride") else v is not None)
        for name, v in sorted(epi_args.items())
    )
    overrides = tuple(sorted((epi_key_overrides or {}).items()))
    return (
        tensor_key(A),
        tensor_key(B),
        tensor_key(D),
        tensor_key(C),
        epi_meta,
        overrides,
        *tail,
    )


class EpiMod(GemmMod):
    """A user epilogue function plus the machinery to mint and launch kernels."""

    supports_split_k = True

    def __init__(
        self,
        fn,
        outputs=(),
        ops=None,
        reduces=None,
        mode=None,
        paired=(),
        outs=None,
        prepass=None,
        prepass_outs=(),
        extra_ops=(),
        vectorize=None,
    ):
        self.fn = fn
        # ``outputs`` entries are names or TileStore instances (per-op config:
        # rounding, predicate, quantize codec); a bare name gets a default
        # TileStore.
        self.output_ops = {}
        out_names = []
        quant_ops = []
        self._quant_op_owner = {}
        for out in outputs:
            if isinstance(out, TileStore):
                out_names.append(out.name)
                self.output_ops[out.name] = out
                if out.quant is not None:
                    quant_ops.append(out.quant)
                    self._quant_op_owner[out.quant.name] = out.name
            else:
                out_names.append(out)
        self.outputs = tuple(out_names)
        self.optional_outputs = frozenset(
            name for name, op in self.output_ops.items() if getattr(op, "optional", False)
        )
        # ``extra_ops``: ops the driver consumes that the fn never sees (e.g.
        # Scalar("sr_seed") feeding stochastic-rounding stores). An output's
        # quantize codec (TileStore(quant=...)) is lifted here so its SF tensor
        # arg, params, and begin/end lifecycle ride the standard op plumbing.
        self.extra_ops = tuple(extra_ops) + tuple(quant_ops)
        self.ops = dict(ops or {})
        # Sink-port ops by output name; ``reduces`` is sugar for VecReduce,
        # ``outs`` is the general form (any fn_port == "sink" op).
        self.sinks = {
            name: (op.bind_name(name) if isinstance(op, EpiOp) and op.name is None else op)
            for name, op in {**dict(reduces or {}), **dict(outs or {})}.items()
        }
        self.optional_sinks = frozenset(
            name for name, op in self.sinks.items() if getattr(op, "optional", False)
        )
        paired = tuple(paired)
        if paired:
            if set(paired) != {"acc"}:
                raise ValueError("paired= only supports ('acc',)")
            if mode not in (None, "acc_pair"):
                raise ValueError("paired=('acc',) conflicts with the requested mode")
            mode = "acc_pair"
        self.mode = "element" if mode is None else mode
        if self.mode not in _EPI_MODES:
            raise ValueError(f"unsupported epilogue mode {self.mode!r}; choose one of {_EPI_MODES}")
        self.paired = ("acc",) if self.mode == "acc_pair" else ()
        # None = vectorize the fn loop where supported (SM100). False = escape
        # hatch for DSL vectorizer bugs (fused sincos, arith values reused
        # across pack lanes); free when mainloop-hidden, ~20pp when epilogue-
        # exposed (see gemm_epilogue docstring).
        if vectorize not in (None, False):
            raise ValueError("vectorize= accepts None (auto) or False (escape hatch)")
        self.vectorize = vectorize
        self.prepass = prepass
        self.prepass_outs = tuple(prepass_outs)
        if (prepass is None) != (not self.prepass_outs):
            raise ValueError("prepass= and prepass_outs= come together")
        optional_prepass = set()
        if prepass is not None:
            psig_obj = inspect.signature(prepass)
            psig = list(psig_obj.parameters)
            if not psig or psig[0] != "acc":
                raise ValueError("prepass fn must take 'acc' first")
            self.prepass_operand_names = tuple(psig[1:])
            for pname, pparam in list(psig_obj.parameters.items())[1:]:
                if pparam.default is not inspect.Parameter.empty:
                    optional_prepass.add(pname)
        else:
            self.prepass_operand_names = ()
        self.optional_prepass_operands = frozenset(optional_prepass)

        sig = inspect.signature(fn)
        params = list(sig.parameters)
        if not params or params[0] != "acc":
            raise ValueError("epilogue fn must take 'acc' first")
        self.operand_names = tuple(params[1:])
        optional_operands = set()
        for pname, param in list(sig.parameters.items())[1:]:
            if param.default is inspect.Parameter.empty:
                continue
            optional_operands.add(pname)
            if isinstance(param.default, EpiOp):
                if pname == "c":
                    if not isinstance(param.default, TileLoad):
                        raise ValueError(
                            f"parameter 'c' only accepts Tile() or None as default, got {param.default!r}"
                        )
                else:
                    bound = param.default.bind_name(pname)
                    if pname in self.ops and self.ops[pname].cache_key() != bound.cache_key():
                        raise ValueError(
                            f"conflicting op definitions for {pname!r} in ops= and default marker"
                        )
                    self.ops[pname] = bound
            elif param.default is not None:
                raise ValueError(
                    f"epilogue parameter {pname!r} default must be None or an EpiOp port marker "
                    f"(RowVec(), ColVec(), Tile(), Scalar(...)), got {param.default!r}"
                )
        for name, op in list(self.ops.items()):
            if isinstance(op, EpiOp) and op.name is None:
                op = op.bind_name(name)
                self.ops[name] = op
            if not isinstance(op, EpiOp) or op.name != name:
                raise ValueError(f"op for {name!r} must be an EpiOp named {name!r}")
            if isinstance(op, Scalar) and op.neutral is not None:
                optional_operands.add(name)
        self.optional_operands = frozenset(optional_operands)

        for name, op in self.sinks.items():
            if not isinstance(op, EpiOp) or op.fn_port != "sink" or op.name != name:
                raise ValueError(
                    f"sink op for {name!r} must have fn_port == 'sink' and be named {name!r}"
                )
            if (
                getattr(op, "scaled", False)
                and self.mode == "acc_pair"
                and not getattr(op, "gated", False)
            ):
                raise ValueError(
                    f"sink {name!r}: scaled reduces are not supported in acc_pair mode yet "
                    "unless gated=True (a tuple return already carries the two lanes otherwise)"
                )
            if getattr(op, "gated", False) and self.mode != "acc_pair":
                raise ValueError(f"sink {name!r}: gated=True requires mode='acc_pair'")
            if getattr(op, "packed", False) and self.mode != "packed_cd_b16x2":
                raise ValueError(f"sink {name!r}: packed=True requires mode='packed_cd_b16x2'")
        reserved = {"acc", "D"}
        all_names = set(self.operand_names) | set(self.outputs) | set(self.sinks)
        if all_names & reserved - {"D"}:
            raise ValueError(f"operand/output names may not use reserved names {reserved}")
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError("duplicate output names")
        for op in self.extra_ops:
            if not isinstance(op, EpiOp) or op.name in all_names:
                raise ValueError(f"extra op {op!r} must be an EpiOp with a fresh name")
        self.valid_kwargs = (
            frozenset(self.operand_names)
            | frozenset(self.sinks)
            | frozenset(op.name for op in self.extra_ops)
        ) - {"c"}
        self._identify(
            (
                _function_semantic_key(fn),
                _function_semantic_key(prepass) if prepass is not None else None,
                self.outputs,
                self.mode,
                self.prepass_outs,
                tuple(op.cache_key() for _, op in sorted(self.ops.items())),
                tuple(op.cache_key() for op in self.sinks.values()),
                tuple(op.cache_key() for _, op in sorted(self.output_ops.items())),
                tuple(op.cache_key() for op in self.extra_ops),
                ("vectorize", self.vectorize),
                *(
                    (("optional_operands", tuple(sorted(self.optional_operands))),)
                    if self.optional_operands
                    else ()
                ),
            )
        )
        self._ident = f"{fn.__name__}_{self.semantic_digest[:16]}"
        self._all_ops_map = {**self.ops, **self.sinks, **{o.name: o for o in self.extra_ops}}
        self._minted = {}
        self._plan_cache = BoundedPlanCache()
        self._call_cache = BoundedPlanCache()
        self._sink_shape_cache = BoundedPlanCache(4096)

    # Minted classes (registered dynamic classes), launch plans, the eager
    # __call__ fast path (metadata -> launch recipe) and tuned sink shapes;
    # plans and recipes hold compiled tvm-ffi functions. Add a new cache
    # HERE, not as a bare attribute (see GemmMod._PROCESS_LOCAL_CACHES).
    _PROCESS_LOCAL_CACHES = ("_minted", "_plan_cache", "_call_cache", "_sink_shape_cache")

    def _mint(
        self,
        kind_sig,
        sm,
        paired_acc,
        packed_c,
        prepass_sig,
        rounding,
        arg_forms,
        add_to_output,
        pair_dim="n",  # before the optional actives: mint keys are positional
        active_outputs=None,
        active_sinks=None,
    ):
        eff_outputs = self.outputs if active_outputs is None else tuple(active_outputs)
        eff_sinks = tuple(self.sinks) if active_sinks is None else tuple(active_sinks)
        if eff_outputs == self.outputs and eff_sinks == tuple(self.sinks):
            key = (
                kind_sig,
                sm,
                paired_acc,
                packed_c,
                prepass_sig,
                rounding,
                arg_forms,
                add_to_output,
            )
        else:
            key = (
                kind_sig,
                sm,
                paired_acc,
                packed_c,
                prepass_sig,
                rounding,
                arg_forms,
                add_to_output,
                eff_outputs,
                eff_sinks,
            )
        # pair_dim "m": acc pairs over M rows (swap-AB gated, see TileStore pair_dim)
        if pair_dim != "n":
            key += (pair_dim,)
        cls = self._minted.get(key)
        if cls is not None:
            return cls
        epi_ops = []
        for name, kind in kind_sig:
            if name in self.ops:
                op = self.ops[name]
                if not isinstance(op, EpiOp) or op.name != name:
                    raise ValueError(f"op for {name!r} must be an EpiOp named {name!r}")
                if type(op) in (ColVecLoad, RowVecLoad) and _pinned_visit_kind(op) != kind:
                    # Swap-at-trace flipped this pin into kernel coords; the
                    # visit-kind entry is authoritative so async-worker
                    # re-mints from mint_key alone reconstruct the same class.
                    op = _KIND_TO_OP[kind](name)
                epi_ops.append(op)
            elif kind != "c":
                epi_ops.append(_KIND_TO_OP[kind](name))
        eff_out_set = set(eff_outputs)
        for out_name in eff_outputs:
            op = self.output_ops.get(out_name)
            if op is None:
                op = TileStore(out_name, gated=paired_acc, pair_dim=pair_dim)
            elif paired_acc and not op.gated:
                raise ValueError(f"output op {out_name!r} must be gated in acc_pair mode")
            epi_ops.append(op)
        for sink_name in eff_sinks:
            epi_ops.append(self.sinks[sink_name])
        for op in self.extra_ops:
            owner = self._quant_op_owner.get(op.name)
            if owner is not None and owner not in eff_out_set:
                continue
            epi_ops.append(op)

        # The DSL's TVM-FFI arg-spec converter reads per-field type hints off
        # the NamedTuple, so mint through typing.NamedTuple with the same
        # annotations the hand-written EpilogueArguments use.
        forms_by_name = dict(arg_forms)
        arg_specs = [
            (op.name, op.arg_spec_type(const=forms_by_name.get(op.name) == "Const"))
            for op in epi_ops
        ]
        # Split-K (SERIAL/PARALLEL) per-tile flag + partials workspace; None
        # (and constexpr'd away) for split_k == 1 compiles.
        arg_specs += [
            ("split_k_semaphore", Optional[cute.Tensor]),
            ("split_k_workspace", Optional[cute.Tensor]),
        ]
        Args = NamedTuple("EpilogueArguments", arg_specs)
        Args.__new__.__defaults__ = (None,) * len(arg_specs)
        Args = mlir_namedtuple(Args)
        # Class attribute, not a field: GemmBase reads epilogue_args.add_to_output
        # (duck-typed) to pick the D TMA atom — "add" (cp.reduce.async.bulk,
        # D += delta with no C load) vs "store". A plain bool on the class is
        # trace-time constexpr and invisible to the FFI field walk.
        Args.add_to_output = add_to_output

        active_op_names = {n for n, _ in kind_sig}
        inactive_defaults = tuple((n, None) for n in self.operand_names if n not in active_op_names)
        active_prepass_names = {n for n, _ in prepass_sig}
        prepass_inactive_defaults = tuple(
            (n, None) for n in self.prepass_operand_names if n not in active_prepass_names
        )

        key_hash = hashlib.sha256(repr(key).encode()).hexdigest()[:10]
        cls_name = f"GemmMod_{self._ident}_sm{sm}_{key_hash}"
        class_semantic_key = (self.semantic_digest, key)
        existing = getattr(sys.modules[__name__], cls_name, None)
        if existing is not None:
            if getattr(existing, "_epi_mod_class_semantic_key", None) != class_semantic_key:
                raise RuntimeError(f"dynamic epilogue class-name collision for {cls_name}")
            self._minted[key] = existing
            return existing
        cls = type(
            cls_name,
            (_EpiModMixinBase, _SM_BASE[sm]),
            {
                "_epi_ops": tuple(epi_ops),
                "_epi_mod_fn": staticmethod(self.fn),
                "_epi_mod_operands": kind_sig,
                "_epi_mod_inactive_defaults": inactive_defaults,
                "_epi_mod_outputs": eff_outputs,
                "_epi_mod_sinks": eff_sinks,
                "_epi_mod_group_n": 2 if paired_acc else 1,
                "_epi_mod_pair_dim": pair_dim,
                "_epi_mod_packed_cd": packed_c,
                "_epi_mod_prepass_fn": staticmethod(self.prepass) if self.prepass else None,
                "_epi_mod_prepass_operands": prepass_sig,
                "_epi_mod_prepass_inactive_defaults": prepass_inactive_defaults,
                "_epi_mod_prepass_outs": self.prepass_outs,
                "_epi_mod_rounding": rounding,
                "_epi_mod_vectorize": self.vectorize,
                "_extra_param_fields": (
                    ("split_k_semaphore", Optional[cute.Tensor], None),
                    ("split_k_workspace", Optional[cute.Tensor], None),
                ),
                "_epi_mod_class_semantic_key": class_semantic_key,
                "EpilogueArguments": Args,
                "__module__": __name__,
                "__qualname__": cls_name,
            },
        )
        # Registration is useful for inspection and in-process reuse. The JIT
        # cache receives (this mod, mint key), never this process-local class.
        setattr(sys.modules[__name__], cls_name, cls)
        self._minted[key] = cls
        return cls

    def _unpack_blockscaled_pair(self, A, B, operands, *, caller: str, copy_operands: bool = False):
        """Unpack a ``BlockScaledOperand`` pair into ``(A, B, SFA, SFB, fmt_a, fmt_b, operands)``.

        Validates ``quant_dim`` and folds any NVFP4 ``per_tensor_scale`` into
        ``operands["alpha"]`` (non-mutating when ``copy_operands=True``).
        """
        if not (isinstance(A, BlockScaledOperand) and isinstance(B, BlockScaledOperand)):
            raise TypeError("BlockScaledOperand must be passed for both A and B")
        if A.quant_dim != -1:
            raise ValueError("BlockScaledOperand A must have quant_dim=-1")
        if B.quant_dim != -2:
            raise ValueError("BlockScaledOperand B must have quant_dim=-2")
        if A.per_tensor_scale is not None or B.per_tensor_scale is not None:
            if "alpha" not in self.valid_kwargs:
                raise ValueError(
                    f"{caller} cannot fold BlockScaledOperand per_tensor_scale "
                    "without an 'alpha' parameter"
                )
            pts = A.per_tensor_scale
            if B.per_tensor_scale is not None:
                pts = B.per_tensor_scale if pts is None else pts * B.per_tensor_scale
            pts = pts.reshape(1)
            if copy_operands:
                operands = dict(operands)
            existing_alpha = operands.get("alpha")
            operands["alpha"] = pts if existing_alpha is None else existing_alpha * pts
        return A.qdata, B.qdata, A.scale, B.scale, A.format.name, B.format.name, operands

    def gemm_tuned(self, A, B, D, C=None, *, epi_args: dict, b_kn: bool = False):
        """Autotuned gemm(): config-space sweep via quack.gemm_runtime.autotune (lazy
        import — this module sits below gemm_config in the import graph).
        Unpacks :class:`BlockScaledOperand` pairs directly (with ``b_kn=True``).
        Returns TunedModGemm(plan, config, sinks); see tuned_mod_gemm."""
        from quack.gemm_runtime.autotune import tuned_mod_gemm

        sfa = sfb = bs_format_a = bs_format_b = None
        if isinstance(A, BlockScaledOperand) or isinstance(B, BlockScaledOperand):
            A, B, sfa, sfb, bs_format_a, bs_format_b, epi_args = self._unpack_blockscaled_pair(
                A, B, epi_args, caller=f"{self.fn.__name__}.gemm_tuned()", copy_operands=True
            )
            b_kn = True

        return tuned_mod_gemm(
            self,
            A,
            B,
            D,
            C,
            epi_args=epi_args,
            b_kn=b_kn,
            SFA=sfa,
            SFB=sfb,
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
        )

    def gemm(
        self,
        A,
        B,
        D,
        C=None,
        *,
        epi_args: dict,
        tile_M: int = 128,
        tile_N: int = 256,
        cluster_M: int = 2,
        cluster_N: int = 1,
        tile_K: Optional[int] = None,
        num_warps: Optional[int] = None,
        pingpong: bool = False,
        persistent: bool = True,
        is_dynamic_persistent: bool = False,
        max_swizzle_size: int = 8,
        raster_order: int = RasterOrderOption.Heuristic,  # the scheduler's raster (compile-time)
        tile_count_semaphore=None,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        cu_seqlens_n=None,  # the swap-AB grouped GEMM (see VARLEN in the module docstring)
        rounding_mode: int = RoundingMode.RN,
        epi_key_overrides=None,  # {op_name: key} when the caller owns the key rule (scalar modes)
        b_kn: bool = False,  # B passed (k, n) / (l, k, n), relabeled at trace time (dense SM90+)
        use_tma_gather: bool = False,
        concat_layout=None,
        SFA=None,  # blockscaled scale factors, see quack.gemm
        SFB=None,
        # BlockScaledFormat names for A / B (independent; required when SFA/SFB
        # are passed) — the descriptors drive validation and the MMA dtypes.
        bs_format_a=None,
        bs_format_b=None,
        swap_ab=False,  # swap-at-trace: requires b_kn (B given (k, n)); element mode, sink-less
        split_k: int = 1,  # K-dim split factor (SERIAL/PARALLEL only; see quack.gemm)
        split_k_mode: int = SplitKMode.SERIAL,
        add_to_output: bool = False,  # D += result via the TMA reduce-add store atom
        #                               (cp.reduce.async.bulk — no C load, half the
        #                               accumulate traffic of C=D). The fn still
        #                               returns the DELTA; requires C=None.
        dist_op=None,  # the distributed operator (quack/distributed/, a DistOp): D is the tensor it stores
        #                into (out={"D": d}), dist_op_args its bundle; persistent, on its ragged_dim
        dist_op_args=None,  # the operator's per-call bundle
        # A-operand transform (SM90 RS / SM120 warp-MMA mainloop). Value
        # transforms leave the
        # call contract unchanged. Layout-owning (packed-weight) transforms
        # flip the slots: caller A = ACTIVATIONS (m, k), caller B = the
        # repacked BLOB from fmt.prepare (+ its SF strip via transform_sf);
        # D and tile-shaped epi operands stay caller-oriented (m, n_full) —
        # kernel m is the weight/output-channel dim, so caller row/col vec
        # labels flip exactly like swap_ab.
        transform_a=None,
        transform_sf=None,
        post_init_attrs=(),  # ((attr, value), ...) setattr'd on the gemm object pre-trace
        #                      (constexpr-like knobs, e.g. ("use_pdl", False))
        split_k_buffers=None,  # optional pre-allocated (sem, ws) pair; None allocates per call
        _launch=True,  # False: resolve/compile only (EpiMod.plan) — no kernel launch
    ) -> GemmEpiPlan:
        # one spelling per value in the mint key (the torch custom op passes
        # an int): see "Staying async-compilable" in the module docstring
        rounding_mode = RoundingMode(rounding_mode)
        varlen_m = cu_seqlens_m is not None
        varlen_k = cu_seqlens_k is not None
        varlen = varlen_m or varlen_k
        if varlen_m and varlen_k:
            raise ValueError("Only one of cu_seqlens_m and cu_seqlens_k may be specified")
        gather_A = A_idx is not None
        varlen_n = cu_seqlens_n is not None
        blockscaled = SFA is not None
        concat_key = tuple(sorted(concat_layout)) if concat_layout else ()
        owned_fmt = None
        transform_key = None
        arg_sf = None
        n_over = None
        active_sink_names_pre = tuple(
            sname
            for sname in self.sinks
            if sname not in self.optional_sinks or epi_args.get(sname) is not None
        )
        if transform_a is not None:
            transform_a = as_transform_mod(transform_a)
            owned_fmt = transform_a.owned_fmt
            transform_key = transform_a.plan_key()
            if varlen or varlen_n or gather_A or blockscaled or concat_key or dist_op is not None:
                raise ValueError("transform_a: plain dense GEMM only")
            if swap_ab:
                raise ValueError("transform_a + swap_ab: not supported")
            if owned_fmt is not None:
                if pingpong:
                    raise ValueError("layout-owning transform_a does not support pingpong")
                if self.mode != "element" or active_sink_names_pre or self.prepass is not None:
                    raise ValueError(
                        "layout-owning transform_a supports element-mode sink-less epilogues only"
                    )
                if C is not None:
                    raise ValueError("layout-owning transform_a + C operand: not supported yet")
            resolved = transform_a.resolve_operands(A, B, transform_sf, tile_M, tile_K)
            A_slot, B_slot, A = resolved.a_slot, resolved.b_slot, resolved.A
            arg_sf, tile_K, n_over = resolved.arg_sf, resolved.tile_k, resolved.n_gemm
        elif transform_sf is not None:
            raise ValueError("transform_sf without a layout-owning transform_a")
        else:
            A_slot, B_slot = (B, A) if swap_ab else (A, B)
        SFA_slot, SFB_slot = (SFB, SFA) if swap_ab else (SFA, SFB)
        if tile_count_semaphore is not None and not is_dynamic_persistent:
            raise ValueError("tile_count_semaphore requires is_dynamic_persistent=True")
        if add_to_output:
            if C is not None:
                raise ValueError("add_to_output accumulates onto D (no C operand); pass C=None")
            if D is None:
                raise ValueError("add_to_output requires the D output tensor")
            if D.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                raise ValueError(
                    "add_to_output needs an f32/f16/bf16 D (cp.reduce.async.bulk add), "
                    f"got {D.dtype}"
                )
        if split_k > 1:
            split_k_mode = SplitKMode(split_k_mode)
            if split_k_mode == SplitKMode.SEPARATE:
                raise ValueError(
                    "epilogue-mod GEMM does not support SplitKMode.SEPARATE (the separate "
                    "reduction kernel cannot run epi mods); use SERIAL or PARALLEL"
                )
            if gather_A or swap_ab or varlen_n:
                raise ValueError("split_k does not support gather_A/swap_ab/varlen_n")
            if rounding_mode != RoundingMode.RN:
                raise ValueError("split_k does not support stochastic rounding")
            if D is None:
                raise ValueError("split_k requires the D output tensor")
        if swap_ab:
            from quack.gemm_runtime.autotune import active_sfd_flags, has_packed_fp4_out

            if not b_kn:
                raise ValueError("swap_ab requires b_kn=True (B passed (k, n))")
            if varlen_m or gather_A:
                raise ValueError("swap_ab does not support varlen_m or gather_A")
            if blockscaled and (varlen_k or get_device_capacity(A.device)[0] not in (10, 11)):
                raise ValueError("blockscaled swap_ab requires non-varlen_k SM100/SM110 GEMM")
            if self.mode != "element" or active_sink_names_pre or self.prepass is not None:
                raise ValueError(
                    "swap_ab supports prepass-less element-mode sink-less epilogues only"
                )
            if any(active_sfd_flags(self, epi_args)[:2]):
                raise ValueError("swap_ab does not support quantized (SFD/SFDCol) outputs")
            if has_packed_fp4_out((D, *(epi_args.get(k) for k in self.outputs))):
                raise ValueError("swap_ab does not support packed float4_e2m1fn_x2 outputs")
        dist_op_key = None
        if dist_op is not None:
            if dist_op_args is None:
                raise ValueError("dist_op requires its dist_op_args bundle")
            if D is None and dist_op.runs_evt:
                raise ValueError(
                    "dist_op: the partial the operator reduces is staged into D, pass D"
                )
            if getattr(dist_op, "broadcast", False) and self.outputs:
                raise ValueError(
                    "two-shot AR replicates D and reduce outputs; an aux tensor would land on the "
                    "reducing rank alone (unsupported for now)"
                )
            if not persistent:
                raise ValueError("dist_op: persistent scheduler only")
            if dist_op.num_warps and is_dynamic_persistent:
                raise ValueError("comm warps mirror the static schedule: no CLC")
            ragged = "m" if varlen_m else "n" if varlen_n else None
            if ragged != dist_op.ragged_dim:
                raise ValueError(
                    f"dist_op runs on ragged dim {dist_op.ragged_dim!r}, the call is {ragged!r}"
                )
            # swap_ab: kernel-A is the caller's B, so a gate on A would gate the wrong operand
            if concat_key or swap_ab or split_k > 1:
                raise ValueError("dist_op: no concat_layout / swap_ab / split_k")
            if transform_a is not None:
                raise ValueError("dist_op does not compose with transform_a")
            dist_op_key = dist_op.plan_key()
        elif dist_op_args is not None:
            raise ValueError("dist_op_args without a dist_op")
        # Warm fast path: probe the plan cache on raw-input metadata before any
        # validation or kind inference — a hit is exactly a replay of a
        # previously validated call (the key subsumes everything validation
        # reads), so only the per-call views and the launch remain. The key
        # matches the cold path's record below.
        key = _mod_gemm_key(
            A,
            B,
            D,
            C,
            epi_args,
            epi_key_overrides,
            tile_M,
            tile_N,
            tile_K,
            num_warps,
            cluster_M,
            cluster_N,
            pingpong,
            persistent,
            is_dynamic_persistent,
            max_swizzle_size,
            raster_order,
            A.device,
            tensor_key(cu_seqlens_m),
            tensor_key(cu_seqlens_k),
            gather_A,
            tensor_key(cu_seqlens_n),
            rounding_mode,
            b_kn,
            use_tma_gather,
            concat_key,
            tuple(post_init_attrs),
            tensor_key(SFA),
            tensor_key(SFB),
            bs_format_a,
            bs_format_b,
            swap_ab,
            split_k,
            int(split_k_mode),
            add_to_output,
            dist_op_key,
            transform_key,
            # one slot for the transform's sf-side tensor: the W4 SF strip
            # (owned) or the runtime-operand view (value mods with args)
            tensor_key(transform_sf if arg_sf is None else arg_sf),
            # Per-op host arg keys: dtypes/ranks/static widths that the
            # compiled kernel specializes on (host_arg_key's documented
            # role). Without these, a same-shape call with e.g. a different
            # grouped-stats width would alias a stale plan — the tensor form
            # was only ever saved by the launch-time shape check, and a
            # constexpr-form width has no runtime footprint to check.
            tuple(
                sorted(
                    (name, op.host_arg_key(epi_args.get(name)))
                    for name, op in self._all_ops_map.items()
                )
            ),
            (
                (C.storage_offset() & 1, D.storage_offset() & 1)
                if (self.mode == "packed_cd_b16x2" and C is not None and D is not None)
                else None
            ),
        )
        plan = self._plan_cache.get(key)
        if plan is not None:
            if _launch:
                run_gemm_epi_plan(
                    plan,
                    A_slot,
                    B_slot,
                    D,
                    C,
                    epi_args,
                    dist_op_args=dist_op_args,
                    tile_count_semaphore=tile_count_semaphore,
                    cu_seqlens_m=cu_seqlens_m,
                    cu_seqlens_k=cu_seqlens_k,
                    A_idx=A_idx,
                    cu_seqlens_n=cu_seqlens_n,
                    SFA=SFA_slot,
                    SFB=SFB_slot,
                    split_k_buffers=split_k_buffers,
                )
            return plan
        if varlen_n:
            num_seqs = cu_seqlens_n.shape[0] - 1
            if varlen_m or gather_A or concat_key or swap_ab or b_kn or split_k > 1:
                raise ValueError(
                    "varlen_n: the plain or gated swap-AB GEMM only (no varlen_m / gather_A / "
                    "concat_layout / swap_ab / b_kn / split_k through this path)"
                )
            if not persistent:
                raise ValueError("varlen_n requires persistent=True")
            if A.ndim != 3 or A.shape[0] != num_seqs or A.stride(-1) != 1:
                raise ValueError(f"varlen_n: A is (num_seqs={num_seqs}, m, k), k-major")
            if B.ndim != 2 or B.stride(-1) != 1:
                raise ValueError("varlen_n: B is (total_n, k), k-major")
            if D is not None and (D.ndim != 2 or D.stride(0) != 1):
                raise ValueError("varlen_n: D is (m, total_n), m-major")
            if (C is not None and self.mode != "packed_cd_b16x2") or add_to_output or self.prepass:
                raise ValueError(
                    "varlen_n: no C (except the packed pair mode's), add_to_output or prepass"
                )
            if any(getattr(op, "dim", 1) != 1 for op in self.sinks.values()):
                raise ValueError("varlen_n: row-vector (per token column) sinks only")
            if any(
                not isinstance(self.ops.get(name), (Scalar, RowVecLoad, ColVecLoad)) and name != "c"
                for name in self.operand_names
            ):
                raise ValueError(
                    "varlen_n: scalar, row-vector (per token column) and column-vector (per weight "
                    "row, one per sequence) operands only"
                )
        if blockscaled:
            if gather_A:
                raise ValueError("blockscaled GEMM does not support gather_A yet")
            if tile_K is not None:
                raise ValueError("blockscaled GEMM derives tile_K from the MMA instruction")
        if varlen_m:
            if not persistent:
                raise ValueError("varlen_m requires persistent=True")
            num_seqs = cu_seqlens_m.shape[0] - 1
            if B.ndim != 3 or B.shape[0] != num_seqs:
                raise ValueError(
                    f"varlen_m B is per-sequence indexed: expected (num_seqs={num_seqs}, "
                    f"...) got {tuple(B.shape)}; broadcast a shared B zero-copy via "
                    "B.unsqueeze(0).expand(num_seqs, -1, -1)"
                )
            if A.ndim != 2 or A.stride(-1) != 1:
                raise ValueError("varlen_m: A is (total_m, k), k-major")
            if D is not None and (D.ndim != 2 or D.stride(-1) != 1):
                raise ValueError("varlen_m: D is (total_m, n), n-major")
        if varlen_k:
            if A.ndim != 2 or A.stride(-2) != 1:
                raise ValueError("varlen_k: A is (m, total_k), m-major")
            b_nmajor = (B.stride(-1) == 1) if b_kn else (B.stride(-2) == 1)
            if B.ndim != 2 or not b_nmajor:
                raise ValueError("varlen_k: B is (total_k, n)/(n, total_k), n-major")
        if gather_A:
            if not varlen:
                raise ValueError("gather_A requires varlen")
            if cluster_N != 1:
                raise ValueError("gather_A requires cluster_N=1")
        n_gemm = n_over if n_over is not None else (B.shape[-1] if b_kn else B.shape[-2])
        # Kernel coords under swap-at-trace (and layout-owning transforms):
        # kernel m = caller n, kernel n = caller m. Shape checks on
        # D/C/outputs stay caller-oriented (the tensors cross natively; the
        # trace transposes); operand-kind inference and vec shape checks use
        # kernel coords.
        paired_acc = self.mode == "acc_pair"
        packed_c = self.mode == "packed_cd_b16x2"
        pair_dim = (
            "m" if varlen_n else "n"
        )  # swap-AB gated: the acc pairs over M rows, outputs m-major
        if paired_acc and pair_dim == "n" and (n_gemm % 2 or tile_N % 2):
            raise ValueError("acc_pair mode requires even GEMM N and tile_N")
        post_init_attrs = tuple(post_init_attrs)
        packed_form = None
        if packed_c:
            # Callers pass C (preact pairs) and D (dx/dy out) in their natural
            # 16-bit dtype; the tensors cross the boundary RAW and the trace
            # recasts them to the f32 packed view (GemmBase._recast_packed_cd
            # via cd_packed — no per-call torch views). The original dtype
            # travels to the trace via post_init (implicit_dtype) exactly like
            # the hand-written dgated host path.
            if "c" not in self.operand_names:
                raise ValueError("packed_cd_b16x2 mode requires a 'c' fn parameter")
            if C is None or D is None:
                raise ValueError("packed_cd_b16x2 mode requires both C and D")
            if D.dtype != C.dtype or D.shape != C.shape:
                raise ValueError("packed C requires a matching D of the same dtype and shape")
            if C.dtype not in (torch.float16, torch.bfloat16):
                raise TypeError("C must be float16 or bfloat16 in packed_cd_b16x2 mode")
            post_init_attrs = (*post_init_attrs, ("implicit_dtype", torch2cute_dtype_map[C.dtype]))
        n = n_gemm
        if varlen_m:
            # total_m for operand inference (colvec length); A rows differ
            # under gather_A, so prefer an output's leading extent, falling back
            # to A_idx / A when store_d=False with no aux tile outputs (e.g. stats-only).
            ref_t = (
                D
                if D is not None
                else next(
                    (epi_args.get(o) for o in self.outputs if epi_args.get(o) is not None),
                    A_idx if gather_A else A,
                )
            )
            m = ref_t.shape[0]
        else:
            m = A.shape[-2]
        if paired_acc and pair_dim == "m" and (m % 2 or tile_M % 2):
            raise ValueError("acc_pair over M requires even GEMM M and tile_M")
        # Inference/vec-check dims in kernel coords; base_shape (D/C/outputs)
        # stays caller-oriented (swap-at-trace transposes those at trace).
        m_i, n_i = (n_gemm, m) if (swap_ab or owned_fmt is not None) else (m, n_gemm)
        batch = cu_seqlens_k.shape[0] - 1 if varlen_k else (B.shape[0] if B.ndim == 3 else None)
        base_shape = _tile_shape(batch, m, n_gemm, varlen_m)
        if packed_c:
            if C.stride(-1) == 1 or varlen_m:
                packed_shape = _tile_shape(batch, m, 2 * n_gemm, varlen_m)
                _require_shape("C", C, packed_shape)
                _require_shape("D", D, packed_shape)
                _validate_packed_tensor("C", C)
                _validate_packed_tensor("D", D)
                packed_form = "n"
            else:
                # AB-swapped callers pass m-major C/D: the 16-bit pairs pack
                # along the contiguous M dim (the trace halves M instead of N;
                # same layout the hand-written dgated host's .mT views built).
                packed_shape = _tile_shape(batch, 2 * m, n_gemm, varlen_m)
                _require_shape("C", C, packed_shape)
                _require_shape("D", D, packed_shape)
                if C.stride(-2) != 1 or D.stride(-2) != 1:
                    raise ValueError("packed m-major C/D must be contiguous along M")
                if C.storage_offset() % 2 or D.storage_offset() % 2:
                    raise ValueError("packed m-major C/D storage offsets must permit a f32 view")
                if any(s % 2 for s in (*C.stride()[-1:], *D.stride()[-1:])) or (
                    batch is not None and any(s % 2 for s in (C.stride(0), D.stride(0)))
                ):
                    raise ValueError("packed m-major C/D outer strides must permit a f32 view")
                packed_form = "m"
        else:
            # an operator's D has the extent it declares (RS: the slab); C is applied there and shares it
            cd_shape = base_shape if dist_op is None else dist_op.d_shape(base_shape)
            _require_shape("C", C, cd_shape)
            d_shape = (
                (*cd_shape[:-1], cd_shape[-1] // 2)
                if (D is not None and D.dtype == torch.float4_e2m1fn_x2)
                else cd_shape
            )
            _require_shape("D", D, d_shape)
            if owned_fmt is not None and D is not None:
                div_d = 16 // D.element_size()
                if D.stride(-1) != 1 or (D.shape[0] > 1 and D.stride(0) % div_d != 0):
                    raise ValueError(
                        "layout-owning transform_a: D must be row-major with 16B-aligned row stride"
                    )
        active_outputs = []
        for out_name in self.outputs:
            if epi_args.get(out_name) is None:
                if out_name in self.optional_outputs:
                    continue
                raise ValueError(f"missing epilogue output buffer '{out_name}'")
            active_outputs.append(out_name)
            aux = epi_args[out_name]
            # an aux output follows D's rows (an operator's D: d_shape, e.g. RS's slab)
            out_m = m if dist_op is None else dist_op.d_shape((m, n_gemm))[0]
            out_n = n_gemm
            if paired_acc:
                if pair_dim == "m":
                    out_m //= 2
                else:
                    out_n //= 2
            if aux.dtype == torch.float4_e2m1fn_x2:  # fp4 values are stored packed, two per byte
                if pair_dim == "m":  # along the contiguous dim: M for the M-paired (m-major) aux
                    out_m //= 2
                else:
                    out_n //= 2
            _require_shape(out_name, aux, _tile_shape(batch, out_m, out_n, varlen_m))
            if paired_acc:
                if aux.element_size() != 2 and aux.dtype not in (
                    torch.float8_e4m3fn,
                    torch.float8_e5m2,
                    torch.float4_e2m1fn_x2,
                ):
                    raise TypeError("acc_pair auxiliary output must be 16-bit (or fp8/fp4)")
                lead = 0 if pair_dim == "m" else -1
                if aux.stride(lead) != 1 or (D is not None and D.stride(lead) != 1):
                    raise ValueError(
                        f"acc_pair auxiliary output and D must be {pair_dim.upper()}-major"
                    )
        active_outputs = tuple(active_outputs)
        # Swap-at-trace relabels pinned vec pins into KERNEL coordinates: a
        # caller colvec is the swapped kernel's rowvec (and vice versa), so the
        # pin's class flips for this call. Other orientation-sensitive vec pins
        # (varlen subclasses, reduces) have no swapped form and fail loudly.
        flipped = swap_ab or owned_fmt is not None
        pins = {}
        for name, op in self.ops.items():
            if flipped:
                sw = op.swapped_op()
                if sw is not None:
                    pins[name] = sw
                elif not op.is_inactive_value(epi_args.get(name)):
                    raise ValueError(
                        f"swap_ab/transform_a: pinned op {name!r} of type {type(op).__name__} "
                        "has no swapped orientation"
                    )
                else:
                    pins[name] = op
            else:
                pins[name] = op
        epi_values = {}
        kind_sig = []
        for name in self.operand_names:
            if name == "c":
                if C is None:
                    if "c" in self.optional_operands:
                        continue
                    raise ValueError("epilogue fn takes 'c' but no C operand was passed")
                kind_sig.append(("c", "c"))
                continue
            val = epi_args.get(name)
            pin_op = pins.get(name)
            inactive = pin_op.is_inactive_value(val) if pin_op is not None else (val is None)
            if inactive:
                if name in self.optional_operands:
                    continue
                raise ValueError(f"missing epilogue operand '{name}'")
            if name in pins:
                kind = "pinned"
            else:
                # Infer tile/vec kinds against caller (m, n_gemm) first — TileLoad
                # tensors cross caller-oriented and are transposed at trace time —
                # then flip inferred row/col vector kinds into kernel coordinates.
                kind = _infer_kind(name, val, m, n_gemm, varlen_m, varlen_n)
                if flipped and kind in ("row", "col"):
                    kind = "col" if kind == "row" else "row"
            visit_kind = _pinned_visit_kind(pins[name]) if kind == "pinned" else kind
            if varlen_m and (visit_kind == "tile" or isinstance(pins.get(name), TileLoad)):
                if val.ndim != 2 or val.stride(-1) != 1:
                    raise ValueError(
                        f"operand '{name}': varlen_m TileLoad expects rank-2 N-major tensor, "
                        f"got shape {tuple(val.shape)} stride {tuple(val.stride())}"
                    )
            batch_l = batch if batch is not None else 1
            # a vector along M follows D's rows (an operator's D: d_shape, e.g. RS's slab); under
            # varlen_n M is the weight's rows, one vector per sequence (expert)
            m_d = m_i if dist_op is None else dist_op.d_shape((m_i, n_i))[0]
            if kind == "pinned":
                validate = getattr(pins[name], "host_validate", None)
                if validate is not None:
                    validate(
                        val,
                        m=m_d,
                        n=n_i,
                        tile_M=tile_M,
                        tile_N=tile_N,
                        batch=cu_seqlens_n.shape[0] - 1 if varlen_n else batch,
                        varlen_m=varlen_m,
                        epi_args=epi_args,
                    )
                elif type(pins[name]) is TileLoad:
                    _require_shape(name, val, base_shape)
            elif visit_kind == "row":
                _require_shape(name, val, (batch_l, n_i))
            elif visit_kind == "col":
                if varlen_m:
                    expected = (m_d,)
                elif varlen_n:
                    expected = (cu_seqlens_n.shape[0] - 1, m_d)
                else:
                    expected = (batch_l, m_d)
                _require_shape(name, val, expected)
            elif visit_kind == "tile":
                _require_shape(name, val, base_shape)
            kind_sig.append((name, kind if kind != "pinned" else pins[name].__class__.__name__))
            epi_values[name] = val
        for out_name in active_outputs:
            epi_values[out_name] = epi_args[out_name]
        # Sink partials are per-CTA-tile along the reduce dim: under SM100/110
        # 2-CTA MMA (even cluster_M) each CTA of the pair owns half the M tile,
        # so M-tile-unit buffers count in cta_tile_M, not tile_M.
        cta_tile_M = cta_tile_shape_m(
            tile_M, cluster_M, get_device_capacity(A.device)[0], blockscaled
        )
        active_sinks = []
        for sink_name in self.sinks:
            if epi_args.get(sink_name) is None:
                if sink_name in self.optional_sinks:
                    continue
                raise ValueError(f"missing sink output buffer '{sink_name}'")
            active_sinks.append(sink_name)
            op = self.sinks[sink_name]
            validate = getattr(op, "host_validate", None)
            if validate is not None:
                validate(
                    epi_args[sink_name],
                    m=m,
                    n=n_gemm,
                    tile_M=tile_M,
                    tile_N=tile_N,
                    batch=batch,
                    varlen_m=varlen_m,
                    epi_args=epi_args,
                )
            alloc = getattr(op, "sink_alloc_shape", None)
            if alloc is not None:
                # a per-row sink follows D's rows (an operator's D: d_shape, e.g. RS's slab); a per-M-tile
                # sink (dim 1) counts the GEMM's tiles
                m_k = m
                if dist_op is not None and getattr(op, "dim", 0) == 0:
                    m_k = dist_op.d_shape((m, n_gemm))[0]
                lead_k = (m_k,) if varlen_m or batch is None else (batch, m_k)
                num_seqs_k = (
                    cu_seqlens_m.shape[0] - 1
                    if varlen_m and getattr(op, "folds_m", False)
                    else None
                )
                _require_shape(
                    sink_name,
                    epi_args[sink_name],
                    alloc(lead_k, n_gemm, cta_tile_M, tile_N, num_seqs=num_seqs_k),
                )
            if getattr(op, "check_oob", True) is False:
                # Every folded dim must be tile-divisible (varlen_m boundaries
                # are always potentially ragged).
                if getattr(op, "folds_n", False) and n_gemm % tile_N:
                    raise ValueError(
                        f"sink '{sink_name}': check_oob=False requires N divisible by "
                        f"tile_N (N={n_gemm}, tile_N={tile_N})"
                    )
                if getattr(op, "folds_m", False) and (varlen_m or m % cta_tile_M):
                    raise ValueError(
                        f"sink '{sink_name}': check_oob=False requires M divisible by the "
                        f"per-CTA tile and no varlen_m (M={m}, cta_tile_M={cta_tile_M})"
                    )
            epi_values[sink_name] = epi_args[sink_name]
        active_sinks = tuple(active_sinks)
        for op in self.extra_ops:
            owner = self._quant_op_owner.get(op.name)
            if owner is not None and owner not in active_outputs:
                continue
            if epi_args.get(op.name) is not None and not op.is_inactive_value(epi_args[op.name]):
                validate = getattr(op, "host_validate", None)
                if validate is not None:
                    validate(
                        epi_args[op.name],
                        m=m,
                        n=n_gemm,
                        tile_M=tile_M,
                        tile_N=tile_N,
                        batch=batch,
                        varlen_m=varlen_m,
                        epi_args=epi_args,
                    )
                epi_values[op.name] = epi_args[op.name]
        kind_sig = tuple(kind_sig)

        device_capacity = get_device_capacity(A.device)
        if is_dynamic_persistent and device_capacity[0] == 9 and tile_count_semaphore is None:
            raise ValueError("SM90 dynamic persistent scheduling requires tile_count_semaphore")
        if paired_acc and active_outputs and device_capacity[0] == 9 and tile_N % 32:
            raise ValueError("SM90 acc_pair auxiliary output requires tile_N divisible by 32")
        sf_dtype = sf_vec_size = None
        a_mma_dtype = b_mma_dtype = None
        if blockscaled:
            from quack.gemm_tvm_ffi_utils import (
                resolve_blockscaled_formats,
                validate_blockscaled_sf,
            )

            fmt_a, fmt_b = resolve_blockscaled_formats(bs_format_a, bs_format_b)
            a_mma_dtype = fmt_a.to_cutlass_dtype()
            b_mma_dtype = fmt_b.to_cutlass_dtype()
            num_batches = (
                cu_seqlens_m.shape[0] - 1
                if varlen_m
                else (cu_seqlens_k.shape[0] - 1 if varlen_k else None)
            )
            sf_dtype, sf_vec_size = validate_blockscaled_sf(
                A,
                B,
                SFA,
                SFB,
                device_capacity,
                num_batches=num_batches,
                varlen_k=varlen_k,
                b_kn=b_kn,
                fmt_a=fmt_a,
                fmt_b=fmt_b,
                varlen_n_tile_n=tile_N if varlen_n else None,
                total_n=n_gemm if varlen_n else None,
            )
            if swap_ab:
                a_mma_dtype, b_mma_dtype = b_mma_dtype, a_mma_dtype
        visit_sig = tuple(
            (name, _pinned_visit_kind(pins[name]) if name in pins else kind)
            for name, kind in kind_sig
        )
        prepass_sig = ()
        if self.prepass is not None:
            if packed_c:
                raise ValueError("prepass + packed C: not supported")
            unknown = (
                set(self.prepass_operand_names)
                - self.optional_prepass_operands
                - {n for n, _ in visit_sig}
            )
            if unknown:
                raise ValueError(f"prepass fn reads undeclared operands {unknown}")
            for out_name in self.prepass_outs:
                if out_name not in {n for n, _ in visit_sig} | set(active_sinks):
                    raise ValueError(f"prepass out '{out_name}' must be a declared op")
            prepass_sig = tuple((n, k) for n, k in visit_sig if n in self.prepass_operand_names)
            for pname, pkind in prepass_sig:
                if pkind in ("tile", "c") or isinstance(pins.get(pname), TileLoad):
                    raise ValueError(
                        f"prepass operand '{pname}': TileLoad / C inputs are not staged "
                        "during the accumulator prepass"
                    )
        arg_forms = tuple(
            (name, pins[name].host_arg_form(epi_args[name]))
            for name, _ in kind_sig
            if name in pins and pins[name].host_arg_form(epi_args[name])
        )
        base_mint_key = (
            visit_sig,
            device_capacity[0],
            paired_acc,
            packed_c,
            prepass_sig,
            rounding_mode,
            arg_forms,
            add_to_output,
            pair_dim,
        )
        if active_outputs == self.outputs and active_sinks == tuple(self.sinks):
            mint_key = base_mint_key
        else:
            mint_key = (*base_mint_key, active_outputs, active_sinks)
        GemmCls = self._mint(*mint_key)
        _slot_swap = {"A": "B", "B": "A"}
        slot_concat = (
            tuple(sorted(_slot_swap.get(k, k) for k in concat_key))
            if swap_ab and concat_key
            else concat_key
        )
        plan = build_gemm_epi_plan(
            GemmCls,
            device_capacity,
            A_slot,
            B_slot,
            D,
            C,
            epi_values=epi_values,
            epi_key_overrides=epi_key_overrides,
            tile_M=tile_M,
            tile_N=tile_N,
            cluster_M=cluster_M,
            cluster_N=cluster_N,
            tile_K=tile_K,
            num_warps=num_warps,
            pingpong=pingpong,
            persistent=persistent,
            is_dynamic_persistent=is_dynamic_persistent,
            max_swizzle_size=max_swizzle_size,
            raster_order=raster_order,
            varlen_m=varlen_m,
            varlen_k=varlen_k,
            gather_A=gather_A,
            varlen_n=varlen_n,
            # slot-A relabels via a_transposed (swap_ab); owned transforms
            # pass B (= caller A activations) natively (n, k)
            b_kn=b_kn and not swap_ab and owned_fmt is None,
            swap_ab=swap_ab,
            transform_a=transform_a,
            use_tma_gather=use_tma_gather,
            concat_layout=slot_concat,
            sf_dtype=sf_dtype,
            sf_vec_size=sf_vec_size,
            sf_batched=SFA_slot.ndim == 6 if blockscaled else True,
            sfa_batched=SFA_slot.ndim == 6 if blockscaled else None,
            sfb_batched=SFB_slot.ndim == 6 if blockscaled else None,
            a_mma_dtype=a_mma_dtype,
            b_mma_dtype=b_mma_dtype,
            post_init_attrs=post_init_attrs,
            minted_by=(self, mint_key),
            packed_cd=packed_form,
            split_k=split_k,
            split_k_mode=split_k_mode,
            dist_op=dist_op,
        )
        self._plan_cache[key] = plan
        if _launch:
            run_gemm_epi_plan(
                plan,
                A_slot,
                B_slot,
                D,
                C,
                epi_values,
                dist_op_args=dist_op_args,
                tile_count_semaphore=tile_count_semaphore,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                cu_seqlens_n=cu_seqlens_n,
                SFA=SFA_slot,
                SFB=SFB_slot,
                split_k_buffers=split_k_buffers,
            )
        return plan

    # ── Torch-facing interface (Tier 4 surface) ──────────────────────────
    # One interface parameterized by the epilogue object (see HANDOFF Tier 4):
    # eager ``__call__`` (autotunes via quack.gemm_runtime.autotune, allocates missing
    # outputs), ``plan()`` -> EpiPlan (resolve once; ``run()`` makes zero host
    # decisions). B is (k, n) logical at this surface — the torch convention —
    # with the physical layout free.

    def _lead_shape(self, A, cu_seqlens_m, A_idx, cu_seqlens_k=None):
        if cu_seqlens_m is not None:
            return ((A_idx.shape[0] if A_idx is not None else A.shape[0]),)
        if cu_seqlens_k is not None:
            return (cu_seqlens_k.shape[0] - 1, A.shape[0])
        return tuple(A.shape[:-1])

    def _default_config(self, A, B, transform_a, m_act=None):
        """Per-arch default config; the transform handle may override (the
        measured W4 coverage rule, including ``split_k``)."""
        if transform_a is not None:
            cfg = transform_a.default_config(A, B, m_act=m_act)
            if cfg is not None:
                return cfg
        return default_config(A.device)

    def _alloc_outputs(
        self,
        out,
        A,
        B,
        C,
        store_d,
        out_dtype,
        cu_seqlens_m,
        A_idx,
        n_override=None,
        active_outputs=None,
        cu_seqlens_k=None,
    ):
        """Fill in the outputs the caller left out; out= buffers win."""
        out = dict(out) if out else {}
        n = B.shape[-1] if n_override is None else n_override
        lead = self._lead_shape(A, cu_seqlens_m, A_idx, cu_seqlens_k=cu_seqlens_k)
        dt = out_dtype if out_dtype is not None else A.dtype
        if store_d and out.get("D") is None:
            if self.mode == "packed_cd_b16x2":
                if C is None:
                    raise ValueError("packed_cd_b16x2 requires C; D matches its shape/dtype")
                out["D"] = torch.empty_like(C)
            else:
                d_n = n // 2 if dt == torch.float4_e2m1fn_x2 else n
                out["D"] = torch.empty((*lead, d_n), dtype=dt, device=A.device)
        n_store = n // 2 if self.mode == "acc_pair" else n
        eff_outputs = self.outputs if active_outputs is None else active_outputs
        for name in eff_outputs:
            if out.get(name) is None:
                aux_n = n_store // 2 if dt == torch.float4_e2m1fn_x2 else n_store
                out[name] = torch.empty((*lead, aux_n), dtype=dt, device=A.device)
        return out

    def _autotune_synthetic(
        self,
        A_syn,
        B_syn,
        D_syn,
        C_syn,
        *,
        epi_args,
        b_kn,
        dynamic_scheduler,
        active_sinks=(),
        l_b=0,
        m_b=0,
        n_b=0,
        concat_layout=None,
        add_to_output=False,
        rounding_mode=RoundingMode.RN,
        split_k=1,
        split_k_mode=0,
    ):
        from quack.gemm_runtime.autotune import sink_arg_shapes, tuned_mod_gemm

        if active_sinks:
            shapes = sink_arg_shapes(
                self, m_b, n_b, l=l_b if l_b > 0 else None, device=A_syn.device
            )
            for sname in active_sinks:
                if sname in shapes:
                    epi_args[sname] = torch.empty(
                        shapes[sname], device=A_syn.device, dtype=torch.float32
                    )
        res = tuned_mod_gemm(
            self,
            A_syn,
            B_syn,
            D_syn,
            C_syn,
            epi_args=epi_args,
            b_kn=b_kn,
            dynamic_scheduler=dynamic_scheduler,
            concat_layout=concat_layout,
        )
        return res.config, 1

    def _build_cpp_plan(
        self,
        A_syn,
        B_syn,
        D_syn,
        C_syn,
        *,
        cfg,
        epi_args,
        cu_seqlens_m=None,
        dynamic_scheduler: bool = False,
    ):
        varlen_m = cu_seqlens_m is not None
        active_sinks = tuple(s for s in self.sinks if epi_args.get(s) is not None)
        lead = self._lead_shape(A_syn, cu_seqlens_m, None)
        self._validate_explicit_config(
            cfg,
            A=A_syn,
            transform_a=None,
            n_full=B_syn.shape[-1],
            m=lead[-1],
            n=B_syn.shape[-1],
            lead=lead,
            cu_seqlens_m=cu_seqlens_m,
            A_idx=None,
            SFA=None,
            b_kn=True,
            sfd=False,
            sfd_col=False,
            outputs=(D_syn, *(epi_args.get(k) for k in self.outputs)),
            active_sinks=active_sinks,
            caller_sinks={},
            operands=epi_args,
            caller="torch_ffi",
        )
        dyn = bool(dynamic_scheduler or cfg.is_dynamic_persistent)
        plan = self.gemm(
            A_syn,
            B_syn,
            D_syn,
            C_syn,
            epi_args=epi_args,
            tile_M=cfg.tile_m,
            tile_N=cfg.tile_n,
            tile_K=cfg.tile_k,
            num_warps=cfg.num_warps,
            cluster_M=cfg.cluster_m,
            cluster_N=cfg.cluster_n,
            pingpong=cfg.pingpong,
            persistent=True,
            is_dynamic_persistent=dyn,
            max_swizzle_size=cfg.max_swizzle_size,
            cu_seqlens_m=cu_seqlens_m,
            b_kn=True,
            swap_ab=cfg.swap_ab,
            split_k=1,
            use_tma_gather=cfg.use_tma_gather,
            _launch=False,
        )
        return plan, {}

    def _alloc_sinks(
        self,
        epi_args,
        lead,
        n,
        config,
        device,
        blockscaled=False,
        num_seqs=None,
        active_sinks=None,
    ):
        """Reduce partials are config-shaped scratch, not outputs: allocated
        per call (stream-safe, graph-pool friendly). A caller-provided buffer
        (same name in operands) is used as-is and returned raw. ``num_seqs``
        (varlen_m only): dim==1 partials are per-sequence tile-prefix rows."""
        bufs = {}
        eff_sinks = self.sinks if active_sinks is None else active_sinks
        cap_major = get_device_capacity(device)[0]
        for name in eff_sinks:
            op = self.sinks[name]
            if epi_args.get(name) is not None:
                continue
            cta_tile_m = cta_tile_shape_m(config.tile_m, config.cluster_m, cap_major, blockscaled)
            shape = op.sink_alloc_shape(
                lead,
                n,
                cta_tile_m,
                config.tile_n,
                num_seqs=num_seqs if getattr(op, "folds_m", False) else None,
            )
            # NOTE: for full-vector sinks (ColVecSelect), rows the kernel never
            # writes (out-of-range select indices) stay uninitialized — callers
            # who care pass the buffer.
            bufs[name] = epi_args[name] = op.sink_alloc_buffer(shape, device)
        return bufs

    def _finalize_sink(self, name, buf, cu_seqlens_m, plan):
        """Fold a sink's partial buffer to the user-visible value. Under
        varlen_m, M-fold sinks use per-sequence segmented finalization
        (-> (num_seqs, ...)); everything else keeps the op's plain host_finalize."""
        op = self.sinks[name]
        if cu_seqlens_m is not None:
            finalize_varlen = getattr(op, "host_finalize_varlen", None)
            if finalize_varlen is not None:
                tile_m = cta_tile_shape_m(
                    plan.tile_M, plan.cluster_M, plan.device_capacity_major, plan.blockscaled
                )
                return finalize_varlen(buf, cu_seqlens_m, tile_m)
        finalize = getattr(op, "host_finalize", None)
        return finalize(buf) if finalize is not None else buf

    def _iface_execute(self, config, dynamic_scheduler, ctx, _launch=True):
        A, C, D = ctx["A"], ctx.get("C"), ctx.get("D")
        dyn = dynamic_scheduler or config.is_dynamic_persistent
        epi_args = dict(ctx["operands"])
        active_outputs = ctx.get("active_outputs", self.outputs)
        active_sinks = ctx.get("active_sinks", tuple(self.sinks))
        for name in active_outputs:
            epi_args[name] = ctx["out"][name]
        blockscaled = ctx.get("SFA") is not None
        cu_seqlens_m_ctx = ctx.get("cu_seqlens_m")
        cu_seqlens_k_ctx = ctx.get("cu_seqlens_k")
        sink_bufs = self._alloc_sinks(
            epi_args,
            ctx["lead"],
            ctx["n"],
            config,
            A.device,
            blockscaled,
            num_seqs=None if cu_seqlens_m_ctx is None else cu_seqlens_m_ctx.shape[0] - 1,
            active_sinks=active_sinks,
        )
        semaphore = (
            torch.zeros(1, dtype=torch.int32, device=A.device)
            if dyn and get_device_capacity(A.device)[0] <= 9
            else None
        )
        A_bundle = ctx.get("A_bundle")  # runtime-operand transform: A crosses bundled
        from quack.gemm_runtime.autotune import effective_split_k

        eff_sk = effective_split_k(
            ctx.get("split_k"),
            config,
            has_d=D is not None,
            varlen_m=cu_seqlens_m_ctx is not None,
            varlen_k=cu_seqlens_k_ctx is not None,
            gather_A=ctx.get("A_idx") is not None,
            rounding_mode=ctx["rounding_mode"],
        )
        plan = self.gemm(
            A if A_bundle is None else A_bundle,
            ctx["B_d"],
            D,
            C,
            epi_args=epi_args,
            tile_M=config.tile_m,
            tile_N=config.tile_n,
            tile_K=None if blockscaled else config.tile_k,
            num_warps=config.num_warps,
            cluster_M=config.cluster_m,
            cluster_N=config.cluster_n,
            pingpong=config.pingpong,
            persistent=True,
            is_dynamic_persistent=dyn,
            max_swizzle_size=config.max_swizzle_size,
            raster_order=config.raster_order,
            tile_count_semaphore=semaphore,
            cu_seqlens_m=cu_seqlens_m_ctx,
            cu_seqlens_k=cu_seqlens_k_ctx,
            A_idx=ctx.get("A_idx"),
            SFA=ctx.get("SFA"),
            SFB=ctx.get("SFB"),
            bs_format_a=ctx.get("bs_format_a"),
            bs_format_b=ctx.get("bs_format_b"),
            rounding_mode=ctx["rounding_mode"],
            epi_key_overrides=ctx["epi_key_overrides"],
            b_kn=ctx["b_kn"],
            swap_ab=config.swap_ab,
            split_k=eff_sk,
            split_k_mode=ctx.get("split_k_mode", SplitKMode.SERIAL),
            use_tma_gather=config.use_tma_gather,
            concat_layout=ctx.get("concat_layout"),
            transform_a=ctx.get("transform_a"),
            transform_sf=ctx.get("transform_sf"),
            add_to_output=ctx.get("add_to_output", False),
            dist_op=ctx.get("dist_op"),
            dist_op_args=ctx.get("dist_op_args"),
            _launch=_launch,
        )
        return config, dyn, plan, sink_bufs

    def __call__(
        self,
        A,
        B,  # (k, n) or (l, k, n) — torch convention; physical layout free
        C=None,
        *,
        out=None,  # {name: buffer} incl. "D"; missing entries are allocated
        out_dtype=None,
        store_d=True,
        config=None,  # explicit GemmConfig pins; None + tuned=True autotunes
        tuned=True,
        dynamic_scheduler=False,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        SFA=None,
        SFB=None,
        bs_format_a=None,  # BlockScaledFormat names (see EpiMod.gemm)
        bs_format_b=None,
        rounding_mode=RoundingMode.RN,
        epi_key_overrides=None,
        concat_layout=None,  # tensors whose non-contiguous dim is concat [gate; up]
        transform_a=None,  # A-operand transform (see EpiMod.gemm); with a
        transform_sf=None,  # layout-owning transform, B is the repacked blob
        transform_operands=None,  # {name: tensor} for a runtime-operand transform_a
        add_to_output=False,  # D += result via the TMA reduce-add store atom
        want_outputs=None,  # optional outputs to auto-allocate & return
        want_sinks=None,  # optional sinks to auto-allocate & finalize
        m_bins=None,  # configurable dynamic-M buckets under torch.compile
        split_k=None,  # None = auto (config.split_k), or explicit >= 1 (SERIAL/PARALLEL)
        split_k_mode=SplitKMode.SERIAL,
        dist_op=None,  # the distributed operator (see EpiMod.gemm): a DistOp, with the tensor it stores
        #                into as out={"D": d} and its bundle as dist_op_args
        dist_op_args=None,  # the operator's per-call bundle
        **operands,  # epilogue operand tensors/scalars by fn-parameter name
    ):
        """Eager torch-facing call: resolve config (autotune via
        quack.gemm_runtime.autotune on first sight of a metadata class), allocate
        missing outputs, launch. Returns ``{"D": ..., <declared outputs>,
        <finalized reduces>}``; reduce sinks come back finalized via their op's
        ``host_finalize`` (partials are internal scratch) unless the caller
        passed the partial buffer as an operand.

        The tuned path covers the non-SR, non-explicit-split-K surface (see
        quack.gemm_runtime.autotune, incl. varlen/gather/blockscaled/concat,
        A-operand transforms and dynamic_scheduler=True); other calls resolve
        with the explicit ``config=`` or ``select_valid_config``.

        Under ``torch.compile`` the call records ``quack::gemm_epi_f`` (or
        mutating ``quack::gemm_epi`` for caller-supplied buffers; see
        quack.gemm_runtime.torch_op); with reduce sinks or ``m_bins`` the config
        is pinned at trace time so partials are graph-allocated at exact shapes.
        ``transform_a`` rides the same op: the handle crosses by semantic digest
        (with ``_module_locator`` for cross-process graphs), runtime operand
        tensors ride the op's input list, and the bundle is rebuilt inside the
        op body."""
        if operands:
            unknown = set(operands) - self.valid_kwargs
            if unknown:
                raise TypeError(
                    f"{self.fn.__name__}() got unexpected epilogue operand(s): {sorted(unknown)}"
                )
        if want_outputs is not None:
            if isinstance(want_outputs, (str, bytes)):
                raise TypeError("want_outputs must be an iterable of output names, not a string")
            unknown_out = set(want_outputs) - set(self.outputs)
            if unknown_out:
                raise ValueError(f"unknown want_outputs: {sorted(unknown_out)}")
        if want_sinks is not None:
            if isinstance(want_sinks, (str, bytes)):
                raise TypeError("want_sinks must be an iterable of sink names, not a string")
            unknown_sinks = set(want_sinks) - set(self.sinks)
            if unknown_sinks:
                raise ValueError(f"unknown want_sinks: {sorted(unknown_sinks)}")

        n_out_clip = None
        if isinstance(A, TransformedOperand):
            if transform_a is not None or transform_operands is not None:
                raise ValueError("TransformedOperand already supplies transform_a/operands")
            transform_a = A.mod
            transform_operands = A.operands or None
            A = A.data
        if isinstance(B, PackedWeight):
            if transform_a is not None or transform_sf is not None:
                raise ValueError("PackedWeight already supplies transform_a/transform_sf")
            transform_a = B.mod
            transform_sf = B.sf
            n_out_clip = B.n_out
            B = B.blob

        if isinstance(A, BlockScaledOperand) or isinstance(B, BlockScaledOperand):
            A, B, SFA, SFB, bs_format_a, bs_format_b, operands = self._unpack_blockscaled_pair(
                A, B, operands, caller=f"{self.fn.__name__}()"
            )
            if out_dtype is None:
                out_dtype = C.dtype if C is not None else torch.bfloat16

        active_outputs = (
            self.outputs
            if not self.optional_outputs
            else tuple(
                n
                for n in self.outputs
                if n not in self.optional_outputs
                or (out is not None and out.get(n) is not None)
                or (want_outputs is not None and n in want_outputs)
            )
        )
        active_sinks = (
            tuple(self.sinks)
            if not self.optional_sinks
            else tuple(
                n
                for n in self.sinks
                if n not in self.optional_sinks
                or operands.get(n) is not None
                or (want_sinks is not None and n in want_sinks)
            )
        )

        owned_fmt = None
        transform_key = None
        if transform_a is not None:
            if not hasattr(transform_a, "semantic_digest"):
                transform_a = as_transform_mod(transform_a)
            owned_fmt = transform_a.owned_fmt
            transform_key = transform_a.plan_key()
        needs_transform_operands = transform_a is not None and transform_a.needs_operands
        if needs_transform_operands:
            if isinstance(A, TransformAOperand):
                raise ValueError(
                    "__call__ builds the operand bundle itself from the resolved config: "
                    "pass the plain (M, K) A plus transform_operands={name: tensor} "
                    "(pre-built bundles go to mod.gemm)"
                )
            if not transform_operands:
                raise ValueError(
                    f"transform_a {getattr(transform_a, 'name', transform_a)!r} declares "
                    "runtime operands: pass transform_operands={name: tensor}"
                )
        elif transform_operands:
            raise ValueError("transform_operands requires a transform_a with declared args")
        if split_k not in (None, 1) and split_k_mode == SplitKMode.SEPARATE:
            raise ValueError(
                "epilogue-mod GEMM does not support SplitKMode.SEPARATE; use SERIAL or PARALLEL"
            )
        if add_to_output:
            if C is not None:
                raise ValueError("add_to_output accumulates onto D (no C operand); pass C=None")
            if not store_d or out is None or out.get("D") is None:
                raise ValueError('add_to_output requires the accumulator as out={"D": buf}')

        provided_out = frozenset(k for k, v in (out or {}).items() if v is not None)
        n_pad_clip = None
        if n_out_clip is not None:
            n_pad_clip = transform_a.padded_n(B)
            if n_out_clip != n_pad_clip:
                for k_o in provided_out:
                    v_o = out[k_o]
                    if v_o.shape[-1] != n_pad_clip:
                        raise ValueError(
                            f"PackedWeight with padded N (n_out={n_out_clip} < n_full={n_pad_clip}) "
                            f"requires out=None or n_full-wide output buffers, got {k_o!r} "
                            f"with shape {tuple(v_o.shape)}"
                        )
                pad_n = n_pad_clip - n_out_clip
                m_act = A.shape[-2]
                for k_op, v_op in list(operands.items()):
                    if not isinstance(v_op, torch.Tensor) or k_op in self.sinks:
                        continue
                    op_def = self.ops.get(k_op)
                    is_row_or_tile = (
                        op_def.fn_port in ("row", "tile")
                        if op_def is not None
                        else (
                            (
                                v_op.ndim == 2
                                and v_op.shape[-1] == n_out_clip
                                and m_act != n_out_clip
                            )
                            or (v_op.ndim in (2, 3) and v_op.shape[-2:] == (m_act, n_out_clip))
                        )
                    )
                    if is_row_or_tile and v_op.shape[-1] == n_out_clip:
                        operands[k_op] = F.pad(v_op, (0, pad_n))

        if torch.compiler.is_compiling():
            if epi_key_overrides is not None or dist_op is not None:
                raise NotImplementedError(
                    "epi_key_overrides/dist_op under torch.compile: not supported yet"
                )
            from quack.gemm_runtime.torch_op import compile_call

            result = compile_call(
                self,
                A,
                B,
                C,
                out=out,
                out_dtype=out_dtype,
                store_d=store_d,
                config=config,
                tuned=tuned,
                dynamic_scheduler=dynamic_scheduler,
                concat_layout=concat_layout,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                SFA=SFA,
                SFB=SFB,
                bs_format_a=bs_format_a,
                bs_format_b=bs_format_b,
                rounding_mode=rounding_mode,
                operands=operands,
                transform_a=transform_a,
                transform_sf=transform_sf,
                transform_operands=transform_operands,
                add_to_output=add_to_output,
                m_bins=m_bins,
                active_outputs=active_outputs,
                active_sinks=active_sinks,
                split_k=split_k,
                split_k_mode=split_k_mode,
            )
            if n_out_clip is not None and n_out_clip != n_pad_clip:
                for k_out in list(result):
                    if k_out not in provided_out and k_out not in self.sinks:
                        result[k_out] = result[k_out][..., :n_out_clip]
            return result

        # ── Eager warm fast path: one metadata key -> captured launch recipe.
        ck = None
        if not needs_transform_operands:
            all_ops_map = self._all_ops_map
            packed_parity = (
                (
                    None if C is None else (C.storage_offset() & 1),
                    None
                    if (out is None or out.get("D") is None)
                    else (out["D"].storage_offset() & 1),
                )
                if self.mode == "packed_cd_b16x2"
                else None
            )
            ck = (
                A.device,
                tensor_key(A),
                tensor_key(B),
                tensor_key(C),
                packed_parity,
                tuple(
                    sorted(
                        (
                            kk,
                            tensor_key(v)
                            if hasattr(v, "stride")
                            else (
                                all_ops_map[kk].host_arg_key(v)
                                if kk in all_ops_map
                                else (v is not None)
                            ),
                        )
                        for kk, v in operands.items()
                    )
                ),
                None
                if out is None
                else tuple(sorted((kk, tensor_key(v)) for kk, v in out.items())),
                active_outputs,
                active_sinks,
                out_dtype,
                store_d,
                bool(store_d and out is not None and C is not None and C is out.get("D")),
                config,
                tuned,
                dynamic_scheduler,
                tensor_key(cu_seqlens_m),
                tensor_key(cu_seqlens_k),
                tensor_key(A_idx),
                tensor_key(SFA),
                tensor_key(SFB),
                bs_format_a,
                bs_format_b,
                int(rounding_mode),
                None if epi_key_overrides is None else tuple(sorted(epi_key_overrides.items())),
                transform_key,
                tensor_key(transform_sf),
                add_to_output,
                split_k,
                int(SplitKMode.SERIAL if split_k == 1 else split_k_mode),
                tuple(sorted(concat_layout)) if concat_layout else (),
                None if dist_op is None else dist_op.plan_key(),
            )
            entry = self._call_cache.get(ck)
            if entry is not None:
                plan, recipes, sink_shapes, b_kn_c, swapped, sem_dyn = entry
                outs = dict(out) if out else {}
                for name, shape, stride, dt in recipes:
                    if outs.get(name) is None:
                        outs[name] = torch.empty_strided(shape, stride, dtype=dt, device=A.device)
                epi_values = dict(operands)
                for name in active_outputs:
                    epi_values[name] = outs[name]
                sink_bufs = {}
                for name, shape in sink_shapes:
                    if epi_values.get(name) is None:
                        buf = self.sinks[name].sink_alloc_buffer(shape, A.device)
                        sink_bufs[name] = epi_values[name] = buf
                if owned_fmt is not None:
                    if B.data_ptr() % 16 != 0 or (
                        transform_sf is not None and transform_sf.data_ptr() % 16 != 0
                    ):
                        raise ValueError("repacked W4 blob/SF data_ptr must be 16-byte aligned")
                    A_slot = TransformAOperand(B, transform_sf)
                    B_slot = A
                else:
                    B_w = B if b_kn_c else B.mT
                    A_slot = B_w if swapped else A
                    B_slot = A if swapped else B_w
                sem = torch.zeros(1, dtype=torch.int32, device=A.device) if sem_dyn else None
                run_gemm_epi_plan(
                    plan,
                    A_slot,
                    B_slot,
                    outs.get("D") if store_d else None,
                    C,
                    epi_values,
                    tile_count_semaphore=sem,
                    cu_seqlens_m=cu_seqlens_m,
                    cu_seqlens_k=cu_seqlens_k,
                    A_idx=A_idx,
                    SFA=SFB if swapped else SFA,
                    SFB=SFA if swapped else SFB,
                    dist_op_args=dist_op_args,
                )
                result = dict(outs) if store_d else {kk: v for kk, v in outs.items() if kk != "D"}
                if n_out_clip is not None and n_out_clip != n_pad_clip:
                    for k_out in list(result):
                        if k_out not in provided_out and k_out not in self.sinks:
                            result[k_out] = result[k_out][..., :n_out_clip]
                for name, buf in sink_bufs.items():
                    result[name] = self._finalize_sink(name, buf, cu_seqlens_m, plan)
                return result

        varlen_m = cu_seqlens_m is not None
        varlen_k = cu_seqlens_k is not None
        b_kn = get_device_capacity(A.device)[0] >= 9
        B_d = B if (b_kn or owned_fmt is not None) else B.mT
        n_override = transform_a.padded_n(B) if transform_a is not None else None
        out = self._alloc_outputs(
            out,
            A,
            B,
            C,
            store_d,
            out_dtype,
            cu_seqlens_m,
            A_idx,
            n_override=n_override,
            active_outputs=active_outputs,
            cu_seqlens_k=cu_seqlens_k,
        )
        D = out.get("D") if store_d else None
        lead = self._lead_shape(A, cu_seqlens_m, A_idx, cu_seqlens_k=cu_seqlens_k)
        n = B.shape[-1] if n_override is None else n_override
        use_tuner = (
            tuned
            and config is None
            and rounding_mode == RoundingMode.RN
            and epi_key_overrides is None
            and not add_to_output
            and split_k in (None, 1)
            and dist_op is None  # the operator's buffers are sized per tile: explicit config only
        )
        if use_tuner:
            from quack.gemm_runtime.autotune import sink_arg_shapes, tuned_mod_gemm

            epi_args = dict(operands)
            for name in active_outputs:
                epi_args[name] = out[name]
            owned_sinks = {}
            if active_sinks:
                l = lead[0] if len(lead) == 2 else None
                num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
                shape_key = (
                    lead[-1],
                    n,
                    l,
                    str(A.device),
                    num_seqs,
                    active_sinks,
                    transform_key,
                )
                cache = self._sink_shape_cache
                shapes = cache.get(shape_key)
                if shapes is None:
                    all_shapes = sink_arg_shapes(
                        self,
                        lead[-1],
                        n,
                        l=l,
                        device=A.device,
                        num_seqs=num_seqs,
                        transform_a=transform_a,
                    )
                    shapes = {k: v for k, v in all_shapes.items() if k in active_sinks}
                    cache[shape_key] = shapes
                for name, shape in shapes.items():
                    if epi_args.get(name) is None:
                        epi_args[name] = self.sinks[name].sink_alloc_buffer(shape, A.device)
                        owned_sinks[name] = True
            res = tuned_mod_gemm(
                self,
                A,
                B_d,
                D,
                C,
                epi_args=epi_args,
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
                transform_a=transform_a,
                transform_sf=transform_sf,
                transform_operands=transform_operands,
            )
            sink_bufs = {name: res.sinks[name] for name in owned_sinks}
            cfg_used, plan_used = res.config, res.plan
        else:
            ctx = dict(
                A=A,
                B_d=B_d,
                C=C,
                D=D,
                out=out,
                operands=dict(operands),
                active_outputs=active_outputs,
                active_sinks=active_sinks,
                n=n,
                lead=lead,
                b_kn=b_kn,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                SFA=SFA,
                SFB=SFB,
                bs_format_a=bs_format_a,
                bs_format_b=bs_format_b,
                rounding_mode=rounding_mode,
                epi_key_overrides=epi_key_overrides,
                concat_layout=concat_layout,
                transform_a=transform_a,
                transform_sf=transform_sf,
                add_to_output=add_to_output,
                split_k=split_k,
                split_k_mode=split_k_mode,
                dist_op=dist_op,
                dist_op_args=dist_op_args,
            )
            from quack.gemm_runtime.autotune import active_sfd_flags

            caller_sinks = {k: operands[k] for k in active_sinks if operands.get(k) is not None}
            sfd_active, sfd_col_active, sfd_min_tile_n = active_sfd_flags(self, operands)
            if config is not None:
                self._validate_explicit_config(
                    config,
                    A=A,
                    transform_a=transform_a,
                    n_full=n_override,
                    m=lead[-1],
                    n=n,
                    lead=lead,
                    cu_seqlens_m=cu_seqlens_m,
                    cu_seqlens_k=cu_seqlens_k,
                    A_idx=A_idx,
                    SFA=SFA,
                    b_kn=b_kn,
                    sfd=sfd_active,
                    sfd_col=sfd_col_active,
                    sfd_min_tile_n=sfd_min_tile_n,
                    outputs=(D, *(out.get(k) for k in active_outputs)),
                    active_sinks=active_sinks,
                    caller_sinks=caller_sinks,
                    operands=operands,
                    caller=self.fn.__name__,
                )
                cfg = config
            else:
                from quack.gemm_runtime.autotune import has_packed_fp4_out, select_valid_config

                cfg = select_valid_config(
                    self,
                    A.device,
                    lead[-1],
                    n,
                    active_sinks,
                    A=A,
                    B=B,
                    transform_a=transform_a,
                    blockscaled=SFA is not None,
                    gather_A=A_idx is not None,
                    varlen_m=varlen_m,
                    varlen_k=varlen_k,
                    packed_out=has_packed_fp4_out((D, *(out.get(k) for k in active_outputs))),
                    b_kn=b_kn,
                    sfd=sfd_active,
                    sfd_col=sfd_col_active,
                    sfd_min_tile_n=sfd_min_tile_n,
                    lead=lead,
                    num_seqs=None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1,
                    caller_sinks=caller_sinks,
                    operands=operands,
                    allow_oversized_sinks=False,
                    split_k=split_k or 1,
                    allow_small_m_swap=not concat_layout,
                )
            if needs_transform_operands:
                ctx["A_bundle"] = transform_a.bundle(A, transform_operands, cfg.tile_m, cfg.tile_k)
            _, _, plan_used, sink_bufs = self._iface_execute(cfg, dynamic_scheduler, ctx)
            cfg_used = cfg
        if ck is not None:
            recipes = tuple(
                (name, t.shape, t.stride(), t.dtype)
                for name, t in out.items()
                if name not in provided_out
            )
            sink_shapes = tuple((name, b.shape) for name, b in sink_bufs.items())
            self._call_cache[ck] = (
                plan_used,
                recipes,
                sink_shapes,
                b_kn,
                cfg_used.swap_ab,
                (dynamic_scheduler or cfg_used.is_dynamic_persistent)
                and get_device_capacity(A.device)[0] <= 9,
            )
        result = dict(out) if store_d else {k: v for k, v in out.items() if k != "D"}
        if n_out_clip is not None and n_out_clip != n:
            for k_out in list(result):
                if k_out not in provided_out and k_out not in self.sinks:
                    result[k_out] = result[k_out][..., :n_out_clip]
        for name, buf in sink_bufs.items():
            result[name] = self._finalize_sink(name, buf, cu_seqlens_m, plan_used)
        return result

    def _validate_explicit_config(
        self,
        config,
        *,
        A,
        transform_a,
        n_full,
        m,
        n,
        lead,
        cu_seqlens_m,
        A_idx,
        SFA,
        b_kn,
        sfd,
        sfd_col,
        sfd_min_tile_n=32,
        outputs=(),
        active_sinks,
        caller_sinks,
        operands,
        caller,
        cu_seqlens_k=None,
    ):
        from quack.gemm_runtime.autotune import config_valid, has_packed_fp4_out

        cap = get_device_capacity(A.device)[0]
        if config_valid(
            config,
            device_capacity=cap,
            mod=self,
            transform_a=transform_a,
            n_full=n_full,
            m=m,
            n=n,
            lead=lead,
            num_seqs=None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1,
            gather_A=A_idx is not None,
            varlen_m=cu_seqlens_m is not None,
            varlen_k=cu_seqlens_k is not None,
            blockscaled=SFA is not None,
            packed_out=has_packed_fp4_out(outputs),
            b_kn=b_kn,
            sfd=sfd,
            sfd_col=sfd_col,
            sfd_min_tile_n=sfd_min_tile_n,
            allow_tma_gather=True,
            active_sinks=active_sinks,
            caller_sinks=caller_sinks,
            operands=operands,
            exact_caller_sinks=True,
        ):
            return
        if config.swap_ab and (self.mode != "element" or active_sinks or self.prepass is not None):
            raise ValueError("swap_ab supports prepass-less element-mode sink-less epilogues only")
        if transform_a is not None and cap not in (9, 12):
            raise ValueError(f"transform_a requires SM90 or SM120 (got SM{cap * 10})")
        raise ValueError(f"Invalid GemmConfig for {caller}: {config}")

    def plan(
        self,
        A,
        B,  # (k, n) logical, as in __call__
        C=None,
        *,
        out,  # REQUIRED: buffers for D + every declared output (their
        #        metadata selects the kernel); no "D" entry = no D store
        config=None,  # explicit GemmConfig; None = per-arch default. No
        #               autotuning here (autotune via an eager call, or pass
        #               the tuned config) — plan() never launches.
        dynamic_scheduler=False,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        SFA=None,
        SFB=None,
        bs_format_a=None,  # BlockScaledFormat names (see EpiMod.gemm)
        bs_format_b=None,
        rounding_mode=RoundingMode.RN,
        epi_key_overrides=None,
        concat_layout=None,
        transform_a=None,  # A-operand transform (see EpiMod.gemm); with a
        transform_sf=None,  # layout-owning transform, B is the repacked blob
        transform_operands=None,  # {name: tensor}, as in __call__ (bundle built here)
        add_to_output=False,  # D += result via the TMA reduce-add store atom (see EpiMod.gemm)
        split_k=None,
        split_k_mode=SplitKMode.SERIAL,
        **operands,
    ):
        """Resolve (and compile on a cold cache) WITHOUT launching; returns an
        :class:`EpiPlan` whose ``run()`` makes zero host decisions. Default
        reduce scratch is allocated here and attached to the plan (pass fresh
        ``scratch=`` to run() for concurrent streams)."""
        if operands:
            unknown = set(operands) - self.valid_kwargs
            if unknown:
                raise TypeError(
                    f"{self.fn.__name__}.plan() got unexpected epilogue operand(s): {sorted(unknown)}"
                )
        if isinstance(A, TransformedOperand):
            if transform_a is not None or transform_operands is not None:
                raise ValueError("TransformedOperand already supplies transform_a/operands")
            transform_a = A.mod
            transform_operands = A.operands or None
            A = A.data
        if isinstance(B, PackedWeight):
            if transform_a is not None or transform_sf is not None:
                raise ValueError("PackedWeight already supplies transform_a/transform_sf")
            transform_a = B.mod
            transform_sf = B.sf
            B = B.blob
        if isinstance(A, BlockScaledOperand) or isinstance(B, BlockScaledOperand):
            A, B, SFA, SFB, bs_format_a, bs_format_b, operands = self._unpack_blockscaled_pair(
                A, B, operands, caller=f"{self.fn.__name__}.plan()"
            )
        varlen_m = cu_seqlens_m is not None
        varlen_k = cu_seqlens_k is not None
        b_kn = get_device_capacity(A.device)[0] >= 9
        B_d = B if b_kn else B.mT
        if transform_a is not None:
            transform_a = as_transform_mod(transform_a)
        out = dict(out)
        D = out.get("D")
        active_outputs = []
        for name in self.outputs:
            if out.get(name) is None:
                if name in self.optional_outputs:
                    continue
                raise ValueError(f"plan() requires a buffer for output {name!r}")
            active_outputs.append(name)
        active_outputs = tuple(active_outputs)
        active_sinks = tuple(
            n for n in self.sinks if n not in self.optional_sinks or operands.get(n) is not None
        )
        n = B.shape[-1]
        n_full_plan = None
        A_bundle = None
        if transform_a is not None:
            if transform_a.owned_fmt is not None:
                B_d = B  # the blob crosses kernel-native
                n = n_full_plan = transform_a.padded_n(B)
        from quack.gemm_runtime.autotune import (
            active_sfd_flags,
            has_packed_fp4_out,
            select_valid_config,
        )

        lead_plan = self._lead_shape(A, cu_seqlens_m, A_idx, cu_seqlens_k=cu_seqlens_k)
        caller_sinks_plan = {k: operands[k] for k in active_sinks if operands.get(k) is not None}
        sfd_plan, sfd_col_plan, sfd_min_tile_n_plan = active_sfd_flags(self, operands)
        if config is not None:
            self._validate_explicit_config(
                config,
                A=A,
                transform_a=transform_a,
                n_full=n_full_plan,
                m=lead_plan[-1],
                n=n,
                lead=lead_plan,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                SFA=SFA,
                b_kn=b_kn,
                sfd=sfd_plan,
                sfd_col=sfd_col_plan,
                sfd_min_tile_n=sfd_min_tile_n_plan,
                outputs=(D, *(out.get(k) for k in active_outputs)),
                active_sinks=active_sinks,
                caller_sinks=caller_sinks_plan,
                operands=operands,
                caller=f"{self.fn.__name__}.plan()",
            )
            cfg = config
        else:
            cfg = select_valid_config(
                self,
                A.device,
                lead_plan[-1],
                n,
                active_sinks,
                A=A,
                B=B,
                transform_a=transform_a,
                blockscaled=SFA is not None,
                gather_A=A_idx is not None,
                varlen_m=varlen_m,
                varlen_k=varlen_k,
                packed_out=has_packed_fp4_out((D, *(out.get(k) for k in active_outputs))),
                b_kn=b_kn,
                sfd=sfd_plan,
                sfd_col=sfd_col_plan,
                sfd_min_tile_n=sfd_min_tile_n_plan,
                lead=lead_plan,
                num_seqs=None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1,
                caller_sinks=caller_sinks_plan,
                operands=operands,
                allow_oversized_sinks=False,
                split_k=split_k or 1,
                allow_small_m_swap=not concat_layout,
            )
        dyn = dynamic_scheduler or cfg.is_dynamic_persistent
        if transform_a is not None and transform_a.owned_fmt is None and transform_a.needs_operands:
            if not transform_operands:
                raise ValueError(
                    f"transform_a {transform_a.name!r} declares "
                    "runtime operands: pass transform_operands={name: tensor}"
                )
            A_bundle = transform_a.bundle(A, transform_operands, cfg.tile_m, cfg.tile_k)
        ctx = dict(
            A=A,
            A_bundle=A_bundle,
            B_d=B_d,
            C=C,
            D=D,
            out=out,
            operands=dict(operands),
            active_outputs=active_outputs,
            active_sinks=active_sinks,
            n=n,
            lead=self._lead_shape(A, cu_seqlens_m, A_idx, cu_seqlens_k=cu_seqlens_k),
            b_kn=b_kn,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            SFA=SFA,
            SFB=SFB,
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
            rounding_mode=rounding_mode,
            epi_key_overrides=epi_key_overrides,
            concat_layout=concat_layout,
            transform_a=transform_a,
            transform_sf=transform_sf,
            add_to_output=add_to_output,
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
        _, _, gemm_plan, sink_bufs = self._iface_execute(cfg, dyn, ctx, _launch=False)
        return EpiPlan(
            gemm_plan=gemm_plan,
            config=cfg,
            out_names=active_outputs,
            b_kn=b_kn,
            swapped=cfg.swap_ab,
            transform_a=transform_a,
            transform_sf=transform_sf,
            scratch={
                **sink_bufs,
                **{k: v for k, v in ctx["operands"].items() if k in active_sinks},
            },
        )


# fn_port values a pinned OPERAND may declare. "value": the op's begin_loop
# fragment must be elementwise congruent with tRS_rD and DENSE (the
# vectorizer rejects zero-stride loop loads); it is indexed like a tile
# fragment in every mode. "sink" ports are fn RETURNS, never operands.
_OPERAND_PORTS = {"apply", "col", "row", "scalar", "tile", "value"}


def _pinned_visit_kind(op):
    """The fn-loop visit kind of a pinned operand op: its declared fn_port —
    one method makes any op compose (no isinstance dispatch)."""
    port = op.fn_port
    if port not in _OPERAND_PORTS:
        raise ValueError(
            f"cannot use {type(op).__name__} (fn_port={port!r}) as a fn-frontend "
            "operand (write a mixin)"
        )
    return port


def gemm_epilogue(
    outputs=(),
    ops=None,
    reduces=None,
    mode=None,
    paired=(),
    outs=None,
    prepass=None,
    prepass_outs=(),
    extra_ops=(),
    vectorize=None,
):
    """Decorator: turn an elementwise fn into a fused GEMM epilogue. See module
    docstring for the contract. ``ops`` pins operand names to explicit EpiOp
    instances when shape inference is ambiguous. ``reduces`` declares reduce
    outputs ({name: ColVecReduce(name) or RowVecReduce(name)}): the fn returns
    the per-element value to accumulate under that name, the buffer arrives in
    ``epi_args`` shaped (l, m, n_tiles) for col / (l, m_tiles, n) for row.

    ``mode='acc_pair'`` is expressed in the fn body with ``unpack``/``pack``
    (see :class:`Pair`): gated is ``gate, up = unpack(acc)`` with a
    half-of-GEMM-N aux buffer
    (per-pair aux is 16-bit n-major; interleave gate/up along N in B exactly
    as with the hand-written kernels; row/tile/c operands arrive paired, col
    operands as one scalar since they broadcast along N). Use
    ``mode='packed_cd_b16x2'`` for dgated:
    ``x, y = unpack(c)`` + ``"D": pack(dx, dy)`` with C/D passed as their
    natural 16-bit n-major tensors at twice GEMM-N.

    ``vectorize=False`` keeps the SM100 fn-loop vectorizer off for this
    epilogue (no effect on other archs — only SM100 vectorizes this loop).
    Escape hatch for the upstream DSL vectorizer's crash bugs on 4.8.1 (fused
    two-result ``cute.math.sincos``; an arith-computed value reused in both
    ``pack()`` lanes — nondeterministic segfault/double-free/compile hang;
    both fixed in 4.9.0, re-evaluate removing once QuACK requires >= 4.9.0).
    It disables f32x2 packing of the fn math: free while the epilogue hides
    under the mainloop (rope_posfreq B300 K=4096: novec +0.01% vs vectorized
    +0.46% over bias-only), expensive once exposed (K=512: +72% vs +51% — the
    unpacked stream goes issue-bound). Escape hatch, not a tuning knob.
    Changing it changes the kernel cache key."""

    def wrap(fn):
        return EpiMod(
            fn,
            outputs=outputs,
            ops=ops,
            reduces=reduces,
            mode=mode,
            paired=paired,
            outs=outs,
            prepass=prepass,
            prepass_outs=prepass_outs,
            extra_ops=extra_ops,
            vectorize=vectorize,
        )

    return wrap


class EpiPlan:
    """Prepared launch for one metadata class (the decode / CUDA-graph entry
    point). ``run()`` performs zero host decisions by construction: no key, no
    compile-cache probe, no allocation — only the B relabel the compiled
    signature demands (off SM90+/varlen) and the launch. Tensors must match
    the metadata plan() saw; that promise is the caller's (an interface layer
    holding this plan keys for it)."""

    __slots__ = (
        "gemm_plan",
        "config",
        "out_names",
        "b_kn",
        "scratch",
        "swapped",
        "transform_a",
        "transform_sf",
    )

    def __init__(
        self,
        *,
        gemm_plan,
        config,
        out_names,
        b_kn,
        scratch,
        swapped=False,
        transform_a=None,
        transform_sf=None,
    ):
        self.gemm_plan = gemm_plan
        self.config = config
        self.out_names = out_names
        self.b_kn = b_kn
        self.swapped = swapped
        self.transform_a = transform_a
        self.transform_sf = transform_sf
        # Default reduce partial buffers, allocated at plan(). Shared across
        # run() calls on one stream; pass scratch= for concurrent streams.
        self.scratch = scratch

    def run(
        self,
        A,
        B,  # (k, n) logical, as given to plan()
        C=None,
        *,
        out,
        scratch=None,
        tile_count_semaphore=None,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        SFA=None,
        SFB=None,
        transform_sf=None,
        transform_operands=None,
        **operands,
    ):
        D = out.get("D")
        epi_values = dict(self.scratch if scratch is None else scratch)
        epi_values.update(operands)
        if type(A) is not Tensor or type(B) is not Tensor:
            if isinstance(A, TransformedOperand):
                transform_operands = A.operands or None
                A = A.data
            if isinstance(B, PackedWeight):
                transform_sf = B.sf
                B = B.blob
            if isinstance(A, BlockScaledOperand) and isinstance(B, BlockScaledOperand):
                SFA, SFB = A.scale, B.scale
                if A.per_tensor_scale is not None or B.per_tensor_scale is not None:
                    pts = A.per_tensor_scale
                    if B.per_tensor_scale is not None:
                        pts = B.per_tensor_scale if pts is None else pts * B.per_tensor_scale
                    pts = pts.reshape(1)
                    ex = epi_values.get("alpha")
                    epi_values["alpha"] = pts if ex is None else ex * pts
                A, B = A.qdata, B.qdata
        if self.transform_a is not None:
            sf_use = self.transform_sf if transform_sf is None else transform_sf
            if self.transform_a.owned_fmt is not None:
                resolved = self.transform_a.resolve_operands(
                    A, B, sf_use, self.config.tile_m, self.config.tile_k
                )
                A_slot, B_slot = resolved.a_slot, resolved.b_slot
            else:
                B_d = B if self.b_kn else B.mT
                A_in = (
                    self.transform_a.bundle(
                        A, transform_operands, self.config.tile_m, self.config.tile_k
                    )
                    if self.transform_a.needs_operands
                    else A
                )
                resolved = self.transform_a.resolve_operands(
                    A_in, B_d, sf_use, self.config.tile_m, self.config.tile_k
                )
                A_slot, B_slot = resolved.a_slot, resolved.b_slot
        else:
            if not self.b_kn:
                B = B.mT
            A_slot = B if self.swapped else A
            B_slot = A if self.swapped else B
        for name in self.out_names:
            v = out.get(name)
            if v is not None:
                epi_values[name] = v
        run_gemm_epi_plan(
            self.gemm_plan,
            A_slot,
            B_slot,
            D,
            C,
            epi_values,
            tile_count_semaphore=tile_count_semaphore,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            SFA=SFB if self.swapped else SFA,
            SFB=SFA if self.swapped else SFB,
        )


class StaticEpi:
    """Rung-3 escape hatch: the same plan/run interface for a hand-written
    GEMM class (custom EpiOps, dataflow the fn contract can't express). Power
    API: no operand inference and no allocation — B arrives dispatch-shaped
    (n, k) unless b_kn, epi_args are explicit, outputs are epi_args entries.
    Requires every op with a host argument to implement the host schema trio
    (host_arg_key / host_fake_arg / host_call_arg)."""

    def __init__(self, GemmCls):
        if "<locals>" in getattr(GemmCls, "__qualname__", "") and not hasattr(
            GemmCls, "__quack_cache_key__"
        ):
            raise ValueError(
                f"epilogue_from_class requires a module-level GEMM class for jit_cache "
                f"pickling, got local class {GemmCls.__qualname__!r}"
            )
        self.GemmCls = GemmCls

    def plan(
        self,
        A,
        B,
        D,
        C=None,
        *,
        epi_args,
        config=None,
        dynamic_scheduler=False,
        b_kn=False,
        varlen_m=False,
        varlen_k=False,
        gather_A=False,
        epi_key_overrides=None,
    ):
        cfg = config if config is not None else default_config(A.device)
        dyn = dynamic_scheduler or cfg.is_dynamic_persistent
        gemm_plan = build_gemm_epi_plan(
            self.GemmCls,
            get_device_capacity(A.device),
            A,
            B,
            D,
            C,
            epi_values=epi_args,
            epi_key_overrides=epi_key_overrides,
            tile_M=cfg.tile_m,
            tile_N=cfg.tile_n,
            tile_K=cfg.tile_k,
            num_warps=cfg.num_warps,
            cluster_M=cfg.cluster_m,
            cluster_N=cfg.cluster_n,
            pingpong=cfg.pingpong,
            persistent=True,
            is_dynamic_persistent=dyn,
            max_swizzle_size=cfg.max_swizzle_size,
            raster_order=cfg.raster_order,
            varlen_m=varlen_m,
            varlen_k=varlen_k,
            gather_A=gather_A,
            b_kn=b_kn,
        )
        return EpiPlan(
            gemm_plan=gemm_plan,
            config=cfg,
            out_names=(),
            b_kn=True,  # B is already dispatch-shaped: run() must not relabel
            scratch={},
        )


def epilogue_from_class(GemmCls) -> StaticEpi:
    """Wrap a hand-written epilogue GEMM class in the plan/run interface."""
    return StaticEpi(GemmCls)
