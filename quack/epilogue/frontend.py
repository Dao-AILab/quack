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
* PAIRING is explicit. ``mode="acc_pair"`` groups adjacent N columns into a
  :class:`Pair` per invocation. Aux outputs default to one scalar per pair
  (half N); ``TileStore(name, paired=True)`` takes a Pair (full N, like D).
  ``mode="packed_cd_b16x2"`` instead packs two 16-bit C/D lanes per f32
  element. Use ``unpack``/``pack`` to access or construct the lanes.
* SINKS: ``outputs=(names,)`` declares aux tile stores (each TileStore owns
  its own dtype/rounding, so multiple mixed-dtype outputs compose); ``reduces={name:
  ColVecReduce/RowVecReduce/ScalarReduce(name, combine="add"|"max"|"min", transform=None|"sq"|"abs")}`` declares reduce
  outputs (fn returns the per-element value; buffers are per-CTA-tile
  partials). Use ``transform="sq"`` for sum-of-squares (one fused FMA from a
  single fragment) or ``scaled=True`` for a binary product ``(val, scale)``
  so the fold is one fused ``fma(val, scale, acc)`` (never rounded on its own).
  ``ColVecReduceExclude(name, idx_op=idx)`` skips one column per row. Declare
  ``idx = ColVecLoad(...)`` in ``extra_ops`` and share it with ``ColVecSelect``
  if you also need the selected values.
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
  varlen yet.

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
from quack.gemm_runtime.geometry import (
    alloc_outputs,
    alloc_sink,
    batch_scales,
    blockscaled_output_dtype,
    finalize_sink,
    fold_per_tensor_scales,
    output_shape,
    pad_packed_inputs,
    require_shape as _require_shape,
    storage_shape,
    storage_width,
    validate_blockscaled_pair,
)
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
from quack.gemm_config import (
    GemmConfig,
    SplitKMode,
    config_supports,
    split_k_request,
    cta_tile_shape_m,
    default_config,
)
from quack.gemm_tvm_ffi_utils import tensor_key
from quack.gemm_sm80 import GemmSm80
from quack.gemm_sm90 import GemmSm90
from quack.gemm_sm100 import GemmSm100
from quack.gemm_sm120 import GemmSm120
from quack.operand_transform.host import (
    PackedWeight,
    TransformedOperand,
    as_transform_mod,
    check_w4_alignment,
    check_w4_matrix,
)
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


def _infer_kind(name, value, m, n, varlen_m=False):
    if not isinstance(value, torch.Tensor):  # python number or SymInt/SymFloat
        return "scalar"
    if value.ndim == 0 or value.numel() == 1:
        return "scalar"
    if value.ndim in (2, 3) and tuple(value.shape[-2:]) == (m, n):
        return "tile"
    inner = value.shape[-1]
    if value.ndim <= 2 and inner in (m, n):
        if value.ndim == 1:
            # Rank-1 vectors are the varlen colvec form: (total_m,), offset per
            # segment via cu_seqlens on the device side.
            if not (varlen_m and inner == m):
                raise ValueError(
                    f"operand '{name}': rank-1 vectors are varlen colvecs (total_m,); "
                    f"dense calls pass (l, dim)"
                )
            return "col"
        if m == n:
            raise ValueError(
                f"operand '{name}': m == n makes row/col inference ambiguous; "
                f"pin it via @gemm_epilogue(ops={{'{name}': RowVecLoad(...) or ColVecLoad(...)}})"
            )
        return "row" if inner == n else "col"
    raise ValueError(
        f"cannot infer epilogue operand kind for '{name}' with shape {tuple(value.shape)}"
    )


def _validate_packed_tensor(name, tensor):
    if tensor.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"{name} must be float16 or bfloat16 in packed_cd_b16x2 mode")
    if tensor.stride(-1) != 1:
        raise ValueError(f"{name} must be N-major in packed_cd_b16x2 mode")
    if tensor.storage_offset() % 2 or any(s % 2 for s in tensor.stride()[:-1]):
        raise ValueError(f"{name} storage offset and outer strides must permit a float32 view")


def _operand_key(ops, operands):
    keys = []
    for name, value in operands.items():
        if isinstance(value, Tensor):
            key = tensor_key(value)
        else:
            op = ops.get(name)
            if type(op) is Scalar:
                # The op fixes the dtype. Only presence (including a neutral
                # immediate) changes the launch signature; pointers key above.
                key = value is not None and (op.neutral is None or value != op.neutral)
            else:
                key = op.host_arg_key(value) if op is not None else value is not None
        keys.append((name, key))
    keys.sort()
    return tuple(keys)


def _clip_allocated_outputs(result, provided, sinks, n):
    """Only newly allocated tile outputs lose a packed weight's N padding."""
    for name in result:
        if name not in provided and name not in sinks:
            buf = result[name]
            result[name] = buf[..., : storage_width(n, buf.dtype)]


def _output_key(out):
    if len(out) == 1 and "D" in out:
        return tensor_key(out["D"])
    return tuple(sorted((name, tensor_key(t)) for name, t in out.items()))


def _mod_gemm_key(A, B, D, C, epi_args, epi_key_overrides, *tail) -> tuple:
    """Plan-cache key for EpiMod._gemm, built from raw call inputs only (no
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

        # Resolve width once for allocation, validation, autotuning and device stores.
        self.output_ops = {}
        quant_ops = []
        self._quant_op_owner = {}
        for out in outputs:
            if not isinstance(out, TileStore):
                out = TileStore(out)
            if out.name in self.output_ops:
                raise ValueError("duplicate output names")
            self.output_ops[out.name] = out.bind_mode(self.mode)
            if out.quant is not None:
                quant_ops.append(out.quant)
                self._quant_op_owner[out.quant.name] = out.name
        self.outputs = tuple(self.output_ops)
        self.optional_outputs = frozenset(
            name for name, op in self.output_ops.items() if op.optional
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

    @property
    def is_linear(self):
        # Only the library linear expression has a standalone SEPARATE reducer.
        from quack.epilogue.library import linear

        return self is linear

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
        epi_ops.extend(self.output_ops[name] for name in eff_outputs)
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

    def _unpack_blockscaled_pair(self, A, B, operands, *, caller: str):
        """Unpack a ``BlockScaledOperand`` pair into ``(A, B, SFA, SFB, fmt_a, fmt_b, operands)``.

        Validates ``quant_dim`` and folds any NVFP4 ``per_tensor_scale`` into
        ``operands["alpha"]``.
        """
        validate_blockscaled_pair(A, B)
        if A.per_tensor_scale is not None or B.per_tensor_scale is not None:
            if "alpha" not in self.valid_kwargs:
                raise ValueError(
                    f"{caller} cannot fold BlockScaledOperand per_tensor_scale "
                    "without an 'alpha' parameter"
                )
            operands["alpha"] = fold_per_tensor_scales(operands.get("alpha"), A, B)
        return A.qdata, B.qdata, A.scale, B.scale, A.format.name, B.format.name, operands

    def _gemm(
        self,
        A,
        B,
        D,
        C=None,
        *,
        epi_args: dict,
        config: GemmConfig,
        dynamic_scheduler=False,
        tile_count_semaphore=None,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        batch_idx_permute=None,
        rounding_mode: int = RoundingMode.RN,
        epi_key_overrides=None,  # {op_name: key} when the caller owns the key rule (scalar modes)
        concat_layout=None,
        SFA=None,  # blockscaled scale factors, see quack.gemm
        SFB=None,
        # BlockScaledFormat names for A / B (independent; required when SFA/SFB
        # are passed) — the descriptors drive validation and the MMA dtypes.
        bs_format_a=None,
        bs_format_b=None,
        split_k=None,
        split_k_mode: int = SplitKMode.SERIAL,
        add_to_output: bool = False,  # D += result via the TMA reduce-add store atom
        #                               (cp.reduce.async.bulk — no C load, half the
        #                               accumulate traffic of C=D). The fn still
        #                               returns the DELTA; requires C=None.
        ag_args=None,  # AllGather+GEMM flags contract (see quack/distributed/)
        # A-operand transform (SM90 RS / SM120 warp-MMA mainloop). Value
        # transforms leave the
        # call contract unchanged. Layout-owning (packed-weight) transforms
        # flip the slots: caller A = ACTIVATIONS (m, k), caller B = the
        # repacked BLOB from fmt.prepare (+ its SF strip via transform_sf);
        # C, D and tile-shaped epi operands stay caller-oriented (m, n_full) —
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
        tile_M, tile_N, tile_K = config.tile_m, config.tile_n, config.tile_k
        cluster_M, cluster_N = config.cluster_m, config.cluster_n
        swap_ab = config.swap_ab
        is_dynamic_persistent = config.dynamic(dynamic_scheduler)
        split_k = split_k_request(split_k, split_k_mode, D is not None, config)
        if not config.use_pdl:
            post_init_attrs = (*post_init_attrs, ("use_pdl", False))
        varlen_m = cu_seqlens_m is not None
        varlen_k = cu_seqlens_k is not None
        varlen = varlen_m or varlen_k
        if varlen_m and varlen_k:
            raise ValueError("Only one of cu_seqlens_m and cu_seqlens_k may be specified")
        gather_A = A_idx is not None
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
            if varlen or gather_A or blockscaled or concat_key or ag_args is not None:
                raise ValueError("transform_a: plain dense GEMM only")
            if swap_ab:
                raise ValueError("transform_a + swap_ab: not supported")
            if owned_fmt is not None:
                if config.pingpong:
                    raise ValueError("layout-owning transform_a does not support pingpong")
                if self.mode != "element" or active_sink_names_pre or self.prepass is not None:
                    raise ValueError(
                        "layout-owning transform_a supports element-mode sink-less epilogues only"
                    )
                check_w4_matrix("C", C, allow_col_major=True)
                check_w4_matrix("D", D)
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
        use_d_as_c = False
        if ag_args is not None:
            from quack.gemm_tvm_ffi_utils import validate_ag_geometry

            if varlen or gather_A or not config.persistent or get_device_capacity(A.device)[0] < 9:
                raise ValueError("AllGather+GEMM requires a dense persistent GEMM on SM90+")
            validate_ag_geometry(A, ag_args, tile_M, cluster_M)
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
            if get_device_capacity(A.device)[0] == 8:
                if not self.is_linear:
                    raise ValueError("SM80 add_to_output requires the linear epilogue")
                C, add_to_output, use_d_as_c = D, False, True
        if split_k > 1:
            split_k_mode = SplitKMode(split_k_mode)
            if get_device_capacity(A.device)[0] < 9:
                raise ValueError("split_k > 1 requires SM90+")
            if split_k_mode == SplitKMode.SEPARATE:
                if not self.is_linear or transform_a is not None or varlen_m:
                    raise ValueError(
                        "split_k SEPARATE requires linear GEMM without transforms or varlen_m"
                    )
                if blockscaled:
                    raise NotImplementedError("block-scaled split_k does not support SEPARATE")
                if D.dtype == torch.float4_e2m1fn_x2:
                    raise ValueError("split_k SEPARATE requires an unpacked D")
            if gather_A or ag_args is not None:
                raise ValueError("split_k does not support gather_A/ag")
            if rounding_mode != RoundingMode.RN:
                raise ValueError("split_k does not support stochastic rounding")
        if swap_ab:
            from quack.gemm_runtime.autotune import active_sfd_flags, has_packed_fp4_out

            if varlen_m or gather_A:
                raise ValueError("swap_ab does not support varlen_m or gather_A")
            if blockscaled and (varlen_k or get_device_capacity(A.device)[0] not in (10, 11)):
                raise ValueError("blockscaled swap_ab requires non-varlen_k SM100/SM110 GEMM")
            if self.mode != "element" or active_sink_names_pre or self.prepass is not None:
                raise ValueError(
                    "swap_ab supports prepass-less element-mode sink-less epilogues only"
                )
            if ag_args is not None:
                # With swapped slots kernel-A is caller's B: the AG gate would
                # gate the wrong operand (and the wrong M geometry).
                raise ValueError("swap_ab does not support ag_args (AG shards kernel-A along M)")
            if any(active_sfd_flags(self, epi_args)[:2]):
                raise ValueError("swap_ab does not support quantized (SFD/SFDCol) outputs")
            if has_packed_fp4_out((D, *(epi_args.get(k) for k in self.outputs))):
                raise ValueError("swap_ab does not support packed float4_e2m1fn_x2 outputs")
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
            config,
            is_dynamic_persistent,
            A.device,
            tensor_key(cu_seqlens_m),
            tensor_key(cu_seqlens_k),
            tensor_key(A_idx),
            tensor_key(batch_idx_permute),
            use_d_as_c,
            rounding_mode,
            concat_key,
            tuple(post_init_attrs),
            tensor_key(SFA),
            tensor_key(SFB),
            bs_format_a,
            bs_format_b,
            split_k,
            int(split_k_mode),
            add_to_output,
            ag_args is not None,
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
                    ag_args=ag_args,
                    batch_idx_permute=batch_idx_permute,
                    tile_count_semaphore=tile_count_semaphore,
                    cu_seqlens_m=cu_seqlens_m,
                    cu_seqlens_k=cu_seqlens_k,
                    A_idx=A_idx,
                    SFA=SFA_slot,
                    SFB=SFB_slot,
                    split_k_buffers=split_k_buffers,
                )
            return plan
        if batch_idx_permute is not None:
            batch = (
                cu_seqlens_m.shape[0] - 1
                if varlen_m
                else cu_seqlens_k.shape[0] - 1
                if varlen_k
                else A.shape[0]
                if A.ndim == 3
                else 1
            )
            _require_shape("batch_idx_permute", batch_idx_permute, (batch,))
        if blockscaled:
            if gather_A:
                raise ValueError("blockscaled GEMM does not support gather_A yet")
            if tile_K is not None:
                raise ValueError("blockscaled GEMM derives tile_K from the MMA instruction")
        if varlen_m:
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
            if B.ndim != 2 or B.stride(-1) != 1:
                raise ValueError("varlen_k: B is (total_k, n), n-major")
        if gather_A:
            if not varlen:
                raise ValueError("gather_A requires varlen")
            if cluster_N != 1:
                raise ValueError("gather_A requires cluster_N=1")
        base_shape = output_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx, n_override=n_over)
        m, n_gemm = base_shape[-2:]
        # Kernel coords under swap-at-trace (and layout-owning transforms):
        # kernel m = caller n, kernel n = caller m. Shape checks on
        # D/C/outputs stay caller-oriented (the tensors cross natively; the
        # trace transposes); operand-kind inference and vec shape checks use
        # kernel coords.
        paired_acc = self.mode == "acc_pair"
        packed_c = self.mode == "packed_cd_b16x2"
        if paired_acc and (n_gemm % 2 or tile_N % 2):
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
        # Inference/vec-check dims in kernel coords; base_shape (D/C/outputs)
        # stays caller-oriented (swap-at-trace transposes those at trace).
        m_i, n_i = (n_gemm, m) if (swap_ab or owned_fmt is not None) else (m, n_gemm)
        batch = cu_seqlens_k.shape[0] - 1 if varlen_k else (B.shape[0] if B.ndim == 3 else None)
        if packed_c:
            if C.stride(-1) == 1 or varlen_m:
                packed_shape = (*base_shape[:-1], 2 * n_gemm)
                _require_shape("C", C, packed_shape)
                _require_shape("D", D, packed_shape)
                _validate_packed_tensor("C", C)
                _validate_packed_tensor("D", D)
                packed_form = "n"
            else:
                # AB-swapped callers pass m-major C/D: the 16-bit pairs pack
                # along the contiguous M dim (the trace halves M instead of N;
                # same layout the hand-written dgated host's .mT views built).
                packed_shape = (*base_shape[:-2], 2 * m, n_gemm)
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
            _require_shape("C", C, base_shape)
            if D is not None:
                _require_shape("D", D, storage_shape(base_shape, D.dtype))
        device_capacity = get_device_capacity(A.device)
        active_outputs = []
        for out_name, store in self.output_ops.items():
            aux = epi_args.get(out_name)
            if aux is None:
                if store.optional:
                    continue
                raise ValueError(f"missing epilogue output buffer '{out_name}'")
            active_outputs.append(out_name)
            out_n = store.storage_n(n_gemm, aux.dtype)
            _require_shape(out_name, aux, (*base_shape[:-1], out_n))
            store.validate_output(aux, D, tile_N, device_capacity[0])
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
                kind = _infer_kind(name, val, m, n_gemm, varlen_m)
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
            if kind == "pinned":
                validate = getattr(pins[name], "host_validate", None)
                if validate is not None:
                    validate(
                        val,
                        m=m_i,
                        n=n_i,
                        tile_M=tile_M,
                        tile_N=tile_N,
                        batch=batch,
                        varlen_m=varlen_m,
                        epi_args=epi_args,
                    )
                elif type(pins[name]) is TileLoad:
                    _require_shape(name, val, base_shape)
            elif visit_kind == "row":
                _require_shape(name, val, (batch_l, n_i))
            elif visit_kind == "col":
                expected = (m_i,) if varlen_m else (batch_l, m_i)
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
        cta_tile_M = cta_tile_shape_m(tile_M, cluster_M, device_capacity[0], blockscaled)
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
                lead_k = base_shape[:-1]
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
        quantized = set()
        for op in self.extra_ops:
            owner = self._quant_op_owner.get(op.name)
            if owner is not None and owner not in active_outputs:
                continue
            if epi_args.get(op.name) is not None and not op.is_inactive_value(epi_args[op.name]):
                target = getattr(op, "quant_output", None)
                if target is not None:
                    if target in quantized:
                        raise ValueError(f"multiple scale-factor stores for {target}")
                    quantized.add(target)
                    if target == "D" and (split_k != 1 or add_to_output):
                        raise ValueError("quantized D does not support split_k or add_to_output")
                    op.validate_scale_buffer(
                        epi_args[op.name],
                        D if target == "D" else epi_args[target],
                        cu_seqlens_m,
                        device_capacity[0],
                    )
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
                b_kn=True,
                fmt_a=fmt_a,
                fmt_b=fmt_b,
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
            cluster_K=config.cluster_k,
            tile_K=tile_K,
            num_warps=config.num_warps,
            pingpong=config.pingpong,
            persistent=config.persistent,
            is_dynamic_persistent=is_dynamic_persistent,
            max_swizzle_size=config.max_swizzle_size,
            varlen_m=varlen_m,
            varlen_k=varlen_k,
            gather_A=gather_A,
            # slot-A relabels via a_transposed (swap_ab); owned transforms
            # pass B (= caller A activations) natively (n, k)
            b_kn=not swap_ab and owned_fmt is None,
            swap_ab=swap_ab,
            transform_a=transform_a,
            use_tma_gather=config.use_tma_gather,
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
            has_ag=ag_args is not None,
            has_batch_idx_permute=batch_idx_permute is not None,
            use_d_as_c=use_d_as_c,
            split_k=split_k,
            split_k_mode=split_k_mode,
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
                ag_args=ag_args,
                batch_idx_permute=batch_idx_permute,
                tile_count_semaphore=tile_count_semaphore,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                SFA=SFA_slot,
                SFB=SFB_slot,
                split_k_buffers=split_k_buffers,
            )
        return plan

    def _build_launch_plan(
        self, A, B, D, C, *, cfg, epi_args, cu_seqlens_m=None, dynamic_scheduler=False
    ):
        # Bridge the native launch-slot protocol until it can consume plan directly.
        out = {k: v for k, v in epi_args.items() if k in self.outputs}
        if D is not None:
            out["D"] = D
        operands = {k: v for k, v in epi_args.items() if k not in out}
        plan = self.plan(
            A,
            B,
            c=C,
            out=out,
            config=cfg,
            cu_seqlens_m=cu_seqlens_m,
            dynamic_scheduler=dynamic_scheduler,
            split_k=1,
            **operands,
        )
        return plan.gemm_plan, {}

    def _default_config(self, A, B, transform_a, m_act=None):
        """Per-arch default config; the transform handle may override (the
        measured W4 coverage rule, including ``split_k``)."""
        if transform_a is not None:
            cfg = transform_a.default_config(A, B, m_act=m_act)
            if cfg is not None:
                return cfg
        return default_config(A.device)

    def _autotune_synthetic(
        self,
        A_syn,
        B_syn,
        D_syn,
        C_syn,
        *,
        epi_args,
        dynamic_scheduler=False,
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
        cfg = tuned_mod_gemm(
            self,
            A_syn,
            B_syn,
            D_syn,
            C_syn,
            epi_args=epi_args,
            dynamic_scheduler=dynamic_scheduler,
            concat_layout=concat_layout,
            rounding_mode=rounding_mode,
            split_k=split_k,
            split_k_mode=split_k_mode,
            add_to_output=add_to_output,
            resolve_only=True,
        )
        return cfg, cfg.split_k if split_k is None else split_k

    def _alloc_sinks(
        self,
        epi_args,
        lead,
        n,
        config,
        device,
        blockscaled,
        *,
        num_seqs,
        active_sinks,
    ):
        """Reduce partials are config-shaped scratch, not outputs: allocated
        per call (stream-safe, graph-pool friendly). A caller-provided buffer
        (same name in operands) is used as-is and returned raw. ``num_seqs``
        (varlen_m only): dim==1 partials are per-sequence tile-prefix rows."""
        bufs = {}
        if not active_sinks:
            return bufs
        tile_m = cta_tile_shape_m(
            config.tile_m, config.cluster_m, get_device_capacity(device)[0], blockscaled
        )
        for name in active_sinks:
            if epi_args.get(name) is None:
                bufs[name] = epi_args[name] = alloc_sink(
                    self.sinks[name], lead, n, tile_m, config.tile_n, num_seqs, device
                )
        return bufs

    def _finalize_sink(self, name, buf, cu_seqlens_m, plan):
        tile_m = cta_tile_shape_m(
            plan.tile_M, plan.cluster_M, plan.device_capacity_major, plan.blockscaled
        )
        return finalize_sink(self.sinks[name], buf, cu_seqlens_m, tile_m)

    def _launch_config(
        self,
        config,
        A,
        B,
        D,
        C,
        *,
        dynamic_scheduler,
        split_k,
        transform_a,
        transform_operands,
        _launch=True,
        **kwargs,
    ):
        """Lower a pinned tile the same way for a trial, a plan and a real call."""
        from quack.gemm_runtime.autotune import effective_split_k

        dyn = config.dynamic(dynamic_scheduler)
        sem = (
            torch.zeros(1, dtype=torch.int32, device=A.device)
            if _launch and dyn and get_device_capacity(A.device)[0] <= 9
            else None
        )
        if transform_a is not None and transform_a.needs_operands:
            A = transform_a.bundle(A, transform_operands, config.tile_m, config.tile_k)
        splits = effective_split_k(
            split_k,
            config,
            has_d=D is not None,
            gather_A=kwargs.get("A_idx") is not None,
            rounding_mode=kwargs["rounding_mode"],
        )
        return self._gemm(
            A,
            B,
            D,
            C,
            config=config,
            dynamic_scheduler=dynamic_scheduler,
            tile_count_semaphore=sem,
            split_k=splits,
            transform_a=transform_a,
            _launch=_launch,
            **kwargs,
        )

    def __call__(
        self,
        A,
        B,  # (k, n) or (l, k, n) — torch convention; physical layout free
        *,
        c=None,
        out=None,  # {name: buffer} incl. "D"; missing entries are allocated
        out_dtype=None,
        store_d=True,
        config=None,  # explicit GemmConfig pins; None + tuned=True autotunes
        tuned=True,
        dynamic_scheduler=False,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        batch_idx_permute=None,
        ag_args=None,
        SFA=None,
        SFB=None,
        bs_format_a=None,  # BlockScaledFormat names (see EpiMod._gemm)
        bs_format_b=None,
        rounding_mode=RoundingMode.RN,
        epi_key_overrides=None,
        concat_layout=None,  # tensors whose non-contiguous dim is concat [gate; up]
        transform_a=None,  # A-operand transform (see EpiMod._gemm); with a
        transform_sf=None,  # layout-owning transform, B is the repacked blob
        transform_operands=None,  # {name: tensor} for a runtime-operand transform_a
        add_to_output=False,  # D += result via the TMA reduce-add store atom
        want_outputs=None,  # optional outputs to auto-allocate & return
        want_sinks=None,  # optional sinks to auto-allocate & finalize
        m_bins=None,  # configurable dynamic-M buckets under torch.compile
        split_k=None,  # None = auto (config.split_k), or explicit >= 1 (SERIAL/PARALLEL)
        split_k_mode=SplitKMode.SERIAL,
        _prepare=False,
        **operands,  # epilogue operand tensors/scalars by fn-parameter name
    ):
        """Eager torch-facing call: resolve config (autotune via
        quack.gemm_runtime.autotune on first sight of a metadata class), allocate
        missing outputs, launch. Returns ``{"D": ..., <declared outputs>,
        <finalized reduces>}``; reduce sinks come back finalized via their op's
        ``host_finalize`` (partials are internal scratch) unless the caller
        passed the partial buffer as an operand.

        An explicit config pins the tile. Prepared and collective calls never
        benchmark; otherwise tuned calls use the shared mod tuner.

        Under ``torch.compile`` the call records ``quack::gemm_epi_f`` (or
        mutating ``quack::gemm_epi`` for caller-supplied buffers; see
        quack.gemm_runtime.torch_op); with reduce sinks or ``m_bins`` the config
        is pinned at trace time so partials are graph-allocated at exact shapes.
        ``transform_a`` rides the same op: the handle crosses by semantic digest
        (with ``_module_locator`` for cross-process graphs), runtime operand
        tensors ride the op's input list, and the bundle is rebuilt inside the
        op body."""
        C = c
        if operands:
            unknown = set(operands) - self.valid_kwargs
            if unknown:
                raise TypeError(
                    f"{self.fn.__name__}() got unexpected epilogue operand(s): {sorted(unknown)}"
                )
        split_k = split_k_request(split_k, split_k_mode, store_d, config)
        if ag_args is not None:
            if torch.compiler.is_compiling():
                raise NotImplementedError("AllGather gates require eager or prepared replay")
            if config is None:
                raise ValueError("ag_args requires an explicit config; never tune live collectives")
        if (
            C is None
            and "beta" in operands
            and self.is_linear
            and not self.ops["beta"].is_inactive_value(operands["beta"])
        ):
            raise ValueError("beta requires c")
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
            if B.n_out is not None:
                n_pad_clip = B.padded_n
                if B.n_out != n_pad_clip:
                    n_out_clip = B.logical_n
            B = B.blob

        if isinstance(A, BlockScaledOperand) or isinstance(B, BlockScaledOperand):
            A, B, SFA, SFB, bs_format_a, bs_format_b, operands = self._unpack_blockscaled_pair(
                A, B, operands, caller=f"{self.fn.__name__}()"
            )
            SFA, SFB = batch_scales(
                SFA, SFB, A.ndim == 3 or cu_seqlens_m is not None or cu_seqlens_k is not None
            )
            if out_dtype is None:
                out_dtype = blockscaled_output_dtype(C)

        # Own the result map and drop absent optional stores in one pass.
        # Avoid membership in out.values(): that calls Tensor.__eq__.
        if out:
            out = {k: v for k, v in out.items() if v is not None}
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

        if store_d and out and out.get("D") is not None and not active_outputs:
            # Supplied D determines the storage dtype in both gemm and direct
            # mod calls. An allocation hint cannot select a different plan.
            out_dtype = out["D"].dtype
        if _prepare:
            for name in active_outputs:
                if out.get(name) is None:
                    raise ValueError(f"plan() requires a buffer for output {name!r}")
        transform_key = None
        if transform_a is not None:
            if not hasattr(transform_a, "semantic_digest"):
                transform_a = as_transform_mod(transform_a)
            transform_key = transform_a.plan_key()
        needs_transform_operands = transform_a is not None and transform_a.needs_operands
        if needs_transform_operands:
            if isinstance(A, TransformAOperand):
                raise ValueError(
                    "__call__ builds the operand bundle itself from the resolved config: "
                    "pass the plain (M, K) A plus transform_operands={name: tensor} "
                    "(pre-built bundles go to mod._gemm)"
                )
            if not transform_operands:
                raise ValueError(
                    f"transform_a {getattr(transform_a, 'name', transform_a)!r} declares "
                    "runtime operands: pass transform_operands={name: tensor}"
                )
        elif transform_operands:
            raise ValueError("transform_operands requires a transform_a with declared args")
        if split_k not in (None, 1) and split_k_mode == SplitKMode.SEPARATE and not self.is_linear:
            raise ValueError(
                "epilogue-mod GEMM does not support SplitKMode.SEPARATE; use SERIAL or PARALLEL"
            )
        if add_to_output:
            if C is not None:
                raise ValueError("add_to_output accumulates onto D (no C operand); pass C=None")
            if not store_d or out is None or out.get("D") is None:
                raise ValueError('add_to_output requires the accumulator as out={"D": buf}')

        if n_out_clip is not None:
            provided_out = tuple(out or ())
            for name in provided_out:
                if out[name].shape[-1] != n_pad_clip:
                    raise ValueError(
                        f"PackedWeight with padded N (n_out={n_out_clip} < n_full={n_pad_clip}) "
                        f"requires out=None or n_full-wide output buffers, got {name!r} "
                        f"with shape {tuple(out[name].shape)}"
                    )
            C = pad_packed_inputs(
                self, A.shape[-2], n_out_clip, n_pad_clip, C, operands, prepare=_prepare
            )

        if torch.compiler.is_compiling():
            if epi_key_overrides is not None:
                raise NotImplementedError(
                    "epi_key_overrides under torch.compile: not supported yet"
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
                batch_idx_permute=batch_idx_permute,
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
            if n_out_clip is not None:
                _clip_allocated_outputs(result, provided_out, self.sinks, n_out_clip)
            return result

        # ── Eager warm fast path: one metadata key -> captured launch recipe.
        ck = None
        if not _prepare and not (config is None and tuned and m_bins is not None):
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
                _operand_key(all_ops_map, operands) if operands else (),
                _output_key(out) if out else (),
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
                tensor_key(batch_idx_permute),
                ag_args is not None,
                tensor_key(SFA),
                tensor_key(SFB),
                bs_format_a,
                bs_format_b,
                int(rounding_mode),
                None if epi_key_overrides is None else tuple(sorted(epi_key_overrides.items())),
                transform_key,
                tensor_key(transform_sf),
                tuple(sorted((k, v.device, tensor_key(v)) for k, v in transform_operands.items()))
                if transform_operands
                else None,
                add_to_output,
                split_k,
                int(SplitKMode.SERIAL if split_k == 1 else split_k_mode),
                tuple(sorted(concat_layout)) if concat_layout else (),
            )
            entry = self._call_cache.get(ck)
            if entry is not None:
                replay, recipes, sink_shapes = entry
                plan = replay.gemm_plan
                outs = out or {}
                for name, shape, stride, dt in recipes:
                    if outs.get(name) is None:
                        outs[name] = torch.empty_strided(shape, stride, dtype=dt, device=A.device)
                sink_bufs = {}
                for name, shape in sink_shapes:
                    sink_bufs[name] = self.sinks[name].sink_alloc_buffer(shape, A.device)
                if sink_bufs:
                    operands.update(sink_bufs)
                replay._replay(
                    A,
                    B,
                    C,
                    outs,
                    operands,
                    cu_seqlens_m,
                    cu_seqlens_k,
                    A_idx,
                    batch_idx_permute,
                    ag_args,
                    SFA,
                    SFB,
                    transform_sf,
                    transform_operands,
                    torch.zeros(1, dtype=torch.int32, device=A.device)
                    if plan.scheduler_uses_semaphore
                    else None,
                )
                result = outs if store_d else {kk: v for kk, v in outs.items() if kk != "D"}
                if n_out_clip is not None:
                    _clip_allocated_outputs(result, provided_out, self.sinks, n_out_clip)
                for name, buf in sink_bufs.items():
                    result[name] = self._finalize_sink(name, buf, cu_seqlens_m, plan)
                return result

        n_override = transform_a.padded_n(B) if transform_a is not None else None
        shape = output_shape(A, B, cu_seqlens_m, cu_seqlens_k, A_idx, n_override=n_override)
        provided_out = tuple(out or ())
        out = alloc_outputs(self, shape, A, C, out, store_d, out_dtype, active_outputs)
        D = out.get("D") if store_d else None
        lead, n = shape[:-1], shape[-1]
        if config is None and tuned and m_bins is not None:
            from quack.gemm_runtime.autotune import slice_sinks
            from quack.gemm_runtime.torch_op import resolve_bucketed_config

            caller_sinks = {k: operands[k] for k in active_sinks if operands.get(k) is not None}
            config, split_k = resolve_bucketed_config(
                self,
                A,
                B,
                C,
                out=out,
                out_dtype=out_dtype,
                store_d=store_d,
                tuned=True,
                dynamic_scheduler=dynamic_scheduler,
                concat_layout=concat_layout,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=A_idx,
                batch_idx_permute=batch_idx_permute,
                SFA=SFA,
                rounding_mode=rounding_mode,
                operands=operands,
                add_to_output=add_to_output,
                m_bins=m_bins,
                active_outputs=active_outputs,
                active_sinks=active_sinks,
                caller_sink_map=caller_sinks,
                transform_a=transform_a,
                transform_operands=transform_operands,
                split_k=split_k,
                split_k_mode=split_k_mode,
                bucket_nk=False,
            )
            if caller_sinks:
                tile_m = cta_tile_shape_m(
                    config.tile_m,
                    config.cluster_m,
                    get_device_capacity(A.device)[0],
                    SFA is not None,
                )
                num_seqs = None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1
                operands.update(
                    slice_sinks(self, caller_sinks, lead, n, tile_m, config.tile_n, num_seqs)
                )
        launch_args = dict(
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
            split_k=split_k,
            split_k_mode=split_k_mode,
            rounding_mode=rounding_mode,
            add_to_output=add_to_output,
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
        epi_args = dict(operands)
        for name in active_outputs:
            epi_args[name] = out[name]
        if tuned and config is None and epi_key_overrides is None:
            from quack.gemm_runtime.autotune import sink_arg_shapes, tuned_mod_gemm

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
                for name, sink_shape in shapes.items():
                    if epi_args.get(name) is None:
                        epi_args[name] = self.sinks[name].sink_alloc_buffer(sink_shape, A.device)
                        owned_sinks[name] = True
            res = tuned_mod_gemm(self, A, B, D, C, epi_args=epi_args, **launch_args)
            sink_bufs = {name: res.sinks[name] for name in owned_sinks}
            cfg_used, plan_used = res.config, res.plan
        else:
            from quack.gemm_runtime.autotune import resolve_mod_config

            cfg_used = resolve_mod_config(
                self, config, A, B, D, C, epi_args, active_sinks, **launch_args
            )
            sink_bufs = self._alloc_sinks(
                epi_args,
                lead,
                n,
                cfg_used,
                A.device,
                SFA is not None,
                num_seqs=None if cu_seqlens_m is None else cu_seqlens_m.shape[0] - 1,
                active_sinks=active_sinks,
            )
            plan_used = self._launch_config(
                cfg_used,
                A,
                B,
                D,
                C,
                epi_args=epi_args,
                epi_key_overrides=epi_key_overrides,
                ag_args=ag_args,
                _launch=not _prepare,
                **launch_args,
            )
        replay = EpiPlan(
            gemm_plan=plan_used,
            device=A.device,
            config=cfg_used,
            out_names=active_outputs,
            swapped=cfg_used.swap_ab,
            transform_a=transform_a,
            scratch=sink_bufs if _prepare else None,
            sinks=tuple(self.sinks[name] for name in active_sinks) if _prepare else (),
            store_d=store_d,
        )
        if _prepare:
            return replay
        if ck is not None:
            recipes = tuple(
                (name, t.shape, t.stride(), t.dtype)
                for name, t in out.items()
                if name not in provided_out
            )
            sink_shapes = tuple((name, b.shape) for name, b in sink_bufs.items())
            self._call_cache[ck] = replay, recipes, sink_shapes
        result = dict(out) if store_d else {k: v for k, v in out.items() if k != "D"}
        if n_out_clip is not None:
            _clip_allocated_outputs(result, provided_out, self.sinks, n_out_clip)
        for name, buf in sink_bufs.items():
            result[name] = self._finalize_sink(name, buf, cu_seqlens_m, plan_used)
        return result

    def plan(self, A, B, *, out, **kwargs):
        """Prepare the same call without tuning or launching. Supply all tile outputs.

        Missing reduction scratch and any scheduler counter are allocated once.
        Pass independent scratch and counters for replay on concurrent streams.
        """
        if torch.compiler.is_compiling():
            raise NotImplementedError(
                "Prepare GEMM plans outside torch.compile; call the mod inside"
            )
        return self(
            A, B, out=out, store_d=out.get("D") is not None, tuned=False, _prepare=True, **kwargs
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
    (see :class:`Pair`). For SwiGLU, interleave gate/up along N in B and
    use ``gate, up = unpack(acc)``. Each aux output takes one scalar per
    invocation (half N) unless declared ``TileStore(name, paired=True)``,
    which takes a Pair (full N, like D). Row/tile/c operands arrive paired,
    col operands as one scalar since they broadcast along N. Use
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
    """A prepared launch or the pointer-free recipe on an eager cache hit.

    Replay skips config selection and compilation. Callers must rebind the same
    active ports, scalar modes, tensor metadata and aliases. Only explicit
    plans own default reduction scratch and scheduler counters.
    """

    __slots__ = (
        "gemm_plan",
        "config",
        "out_names",
        "scratch",
        "sinks",
        "tile_count_semaphore",
        "swapped",
        "transform_a",
        "store_d",
    )

    def __init__(
        self,
        *,
        gemm_plan,
        device,
        config,
        out_names,
        scratch,
        sinks=(),
        swapped=False,
        transform_a=None,
        store_d=True,
    ):
        self.gemm_plan = gemm_plan
        self.config = config
        self.out_names = out_names
        self.swapped = swapped
        self.transform_a = transform_a
        self.store_d = store_d
        # Default reduce partial buffers, allocated at plan(). Shared across
        # run() calls on one stream; pass scratch= for concurrent streams.
        self.scratch = scratch
        self.sinks = sinks
        # The dynamic scheduler resets its counter on completion. Like reduce
        # scratch, this default is reusable on one ordered stream only.
        self.tile_count_semaphore = (
            torch.zeros(1, dtype=torch.int32, device=device)
            if scratch is not None and gemm_plan.scheduler_uses_semaphore
            else None
        )

    def alloc_split_k_buffers(self, D, *, cu_seqlens_m=None):
        """Allocate a private (semaphore, workspace) pair for SERIAL or PARALLEL replay."""
        return self.gemm_plan.alloc_split_k_buffers(D, cu_seqlens_m=cu_seqlens_m)

    def run(
        self,
        A,
        B,  # (k, n) logical, as given to plan()
        *,
        c=None,
        out,
        scratch=None,
        split_k_buffers=None,
        tile_count_semaphore=None,
        cu_seqlens_m=None,
        cu_seqlens_k=None,
        A_idx=None,
        batch_idx_permute=None,
        ag_args=None,
        SFA=None,
        SFB=None,
        transform_sf=None,
        transform_operands=None,
        **operands,
    ):
        """Rebind live inputs. Concurrent streams need disjoint scratch and counters.

        Optional split_k_buffers come from alloc_split_k_buffers. SERIAL resets its
        semaphore; PARALLEL additionally needs a zeroed workspace on every launch.
        """
        if split_k_buffers is not None and (
            self.gemm_plan.split_k <= 1 or self.gemm_plan.staged_split_k
        ):
            raise ValueError("split_k_buffers require in-kernel split_k > 1")
        epi_values = dict(self.scratch if scratch is None else scratch)
        epi_values.update(operands)
        for op in self.sinks:
            buf = epi_values.get(op.name)
            if buf is None:
                raise ValueError(f"run() requires the caller's sink buffer {op.name!r}")
            # Only plan-owned buffers are per-call. Explicit buffers may be
            # accumulating a statistic across launches.
            if buf is self.scratch.get(op.name) and getattr(op, "atomic", False):
                buf.fill_(op._identity())
        if type(A) is not Tensor or type(B) is not Tensor:
            if isinstance(A, TransformedOperand):
                transform_operands = A.operands or None
                A = A.data
            if isinstance(B, PackedWeight):
                transform_sf = B.sf
                B = B.blob
            if isinstance(A, BlockScaledOperand) and isinstance(B, BlockScaledOperand):
                SFA, SFB = batch_scales(
                    A.scale,
                    B.scale,
                    A.ndim == 3 or cu_seqlens_m is not None or cu_seqlens_k is not None,
                )
                if A.per_tensor_scale is not None or B.per_tensor_scale is not None:
                    epi_values["alpha"] = fold_per_tensor_scales(epi_values.get("alpha"), A, B)
                A, B = A.qdata, B.qdata
        self._replay(
            A,
            B,
            c,
            out,
            epi_values,
            cu_seqlens_m,
            cu_seqlens_k,
            A_idx,
            batch_idx_permute,
            ag_args,
            SFA,
            SFB,
            transform_sf,
            transform_operands,
            self.tile_count_semaphore if tile_count_semaphore is None else tile_count_semaphore,
            split_k_buffers,
        )

    def _replay(
        self,
        A,
        B,
        C,
        out,
        epi_values,
        cu_seqlens_m,
        cu_seqlens_k,
        A_idx,
        batch_idx_permute,
        ag_args,
        SFA,
        SFB,
        transform_sf,
        transform_operands,
        tile_count_semaphore,
        split_k_buffers=None,
    ):
        """Bind live pointers identically for a prepared call and a warm eager hit."""
        D = out.get("D") if self.store_d else None
        if self.transform_a is not None and self.transform_a.owned_fmt is not None:
            if (transform_sf is not None) != (self.transform_a.owned_fmt.sf_words > 0):
                raise ValueError("PackedWeight replay requires matching scale factors")
            check_w4_alignment("A", A)
            check_w4_alignment("blob", B)
            check_w4_alignment("sf", transform_sf)
            check_w4_alignment("C", C)
            check_w4_alignment("D", D)
            A_slot, B_slot = TransformAOperand(B, transform_sf), A
        else:
            if self.transform_a is not None and self.transform_a.needs_operands:
                A = self.transform_a.bundle(
                    A, transform_operands, self.config.tile_m, self.config.tile_k
                )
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
            split_k_buffers=split_k_buffers,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=A_idx,
            batch_idx_permute=batch_idx_permute,
            ag_args=ag_args,
            SFA=SFB if self.swapped else SFA,
            SFB=SFA if self.swapped else SFB,
        )


class StaticEpi:
    """Rung-3 escape hatch: the same plan/run interface for a hand-written
    GEMM class (custom EpiOps, dataflow the fn contract can't express). Power
    API: B is (K, N) as for every other plan. There is no operand inference
    or allocation: epi_args are explicit and include auxiliary outputs.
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
        varlen_m=False,
        varlen_k=False,
        gather_A=False,
        epi_key_overrides=None,
    ):
        if torch.compiler.is_compiling():
            raise NotImplementedError("Prepare GEMM plans outside torch.compile")
        # A static class cannot acquire additional ports. In particular,
        # GemmDefaultSm* are identity specializations, not dynamic linear mods.
        unknown = set(epi_args) - {op.name for op in self.GemmCls._epi_ops}
        if unknown:
            raise ValueError(f"Unknown static epilogue arguments: {sorted(unknown)}")
        ports = getattr(self.GemmCls, "_epi_mod_operands", None)
        if C is not None and ports is not None and "c" not in dict(ports):
            raise ValueError("Static epilogue has no C port; use linear.plan for a residual")
        cfg = config if config is not None else default_config(A.device)
        capacity = get_device_capacity(A.device)
        if (
            cfg.swap_ab
            or cfg.split_k != 1
            or not config_supports(
                cfg, device_capacity=capacity[0], gather_A=gather_A, varlen_m=varlen_m
            )
        ):
            raise ValueError(f"Invalid GemmConfig for StaticEpi: {cfg}")
        dyn = cfg.dynamic(dynamic_scheduler)
        gemm_plan = build_gemm_epi_plan(
            self.GemmCls,
            capacity,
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
            cluster_K=cfg.cluster_k,
            pingpong=cfg.pingpong,
            persistent=cfg.persistent,
            is_dynamic_persistent=dyn,
            b_kn=True,
            post_init_attrs=() if cfg.use_pdl else (("use_pdl", False),),
            max_swizzle_size=cfg.max_swizzle_size,
            varlen_m=varlen_m,
            varlen_k=varlen_k,
            gather_A=gather_A,
        )
        return EpiPlan(
            gemm_plan=gemm_plan,
            device=A.device,
            config=cfg,
            out_names=(),
            scratch={},
        )


def epilogue_from_class(GemmCls) -> StaticEpi:
    """Wrap a hand-written epilogue GEMM class in the plan/run interface."""
    return StaticEpi(GemmCls)
