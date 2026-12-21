# Copyright (c) 2026, Han Guo, Tri Dao.
"""Ready-to-use fused-GEMM epilogues, written with the @gemm_epilogue fn
contract (quack.epilogue.frontend) on top of the EpiOp library (quack.epilogue.ops).

Each entry is a plain function over the accumulator plus declared resources;
kernels are minted/cached per (fn source, op config, tensor metadata). Pass
tensors via ``mod(A, B, c=C, out={"D": D}, config=cfg, **operands)``.

Sections:
  * packed-polymorphic math helpers (exp) — raw cute.math fns are not
    F2/Pair-aware; wrap transcendentals like this does.
  * reusable domain resources live in ``quack.epilogue``: rotary table loads
    in ``rotary`` and per-head RMSNorm statistics in ``head_rmsnorm``.
  * elementwise mods: linear/bias, residual, activation factories, RMS-fused
    (sq-sum reduce), amax (quantization stats), per-tile LSE partials, online
    LSE (stable, plus the CE-eval variant with target-logit gather),
    transformer-block forward (rms_partial -> rstd_swiglu) and the
    rmsnorm-backward link.
  * paired mods (gated / RoPE) and packed-C/D mods (dgated), via unpack/pack.

Numerics of every mod here are pinned by tests/test_gemm_epilogue.py against
torch references.
"""

from __future__ import annotations

from cutlass import Int32

from quack.activation import (
    act_fn_map,
    dact_fn_map,
    dgate_fn_map,
    dgelu_tanh_approx,
    dswiglu,
    dswiglu_dsv4,
    dswiglu_oai,
    gate_fn_map,
    gelu_tanh_approx,
    relu,
    relu_sq,
    swiglu,
)
from quack.epilogue.ops import (
    ColVec,
    ColVecLoad,
    ColVecReduce,
    ColVecSelect,
    DStore,
    OnlineLSEReduce,
    RowVec,
    RowVecLoad,
    RowVecReduce,
    Scalar,
    ScalarReduce,
    Tile,
    TileLoad,
    TileStore,
)
from quack.epilogue.head_rmsnorm import HeadRstd
from quack.epilogue.quantize_out import BlockScaleFactorStore
from quack.epilogue.rotary import rotary_cos_sin_load
from quack.epilogue.math import exp, fma, pack, unpack
from quack.epilogue.frontend import gemm_epilogue
from quack.gemm_default_epi import linear_value


@gemm_epilogue(outputs=("postact",))
def norm_gelu(acc, rstd, weight):
    x = acc * rstd * weight
    return {"D": x, "postact": gelu_tanh_approx(x)}


@gemm_epilogue()
def scaled_residual(acc, c, alpha):
    return {"D": acc * alpha + c}


@gemm_epilogue()
def scaled_mm(acc, sa=ColVec(), sb=RowVec()):
    """Rowwise FP8 GEMM: sa scales each row of A, sb each column of B."""
    if sa is not None:
        acc = acc * sa
    if sb is not None:
        acc = acc * sb
    return {"D": acc}


def make_act_mod(fn):
    """Activation-mod factory — exercises closure-salted cache identity."""

    @gemm_epilogue(outputs=("postact",))
    def act_mod(acc):
        return {"D": acc, "postact": fn(acc)}

    return act_mod


relu_mod = make_act_mod(relu)


relu_sq_mod = make_act_mod(relu_sq)


@gemm_epilogue(outputs=("postact",), ops={"preact": TileLoad("preact")})
def dgelu_mod(acc, preact):
    """GemmDAct as a mod: preact is the saved pre-activation, acc is dout; D = dx, postact = act(preact)."""
    dx, out = dgelu_tanh_approx(preact, acc)
    return {"D": dx, "postact": out}


@gemm_epilogue(
    outputs=("postact",),
    ops={"preact": TileLoad("preact")},
    reduces={"dbias": RowVecReduce("dbias")},
)
def dgelu_dbias_mod(acc, preact):
    """dgelu_mod + fused bias grad: dbias[n] = sum_m dx, the post-act-grad
    rowvec (the preact bias's gradient)."""
    dx, out = dgelu_tanh_approx(preact, acc)
    return {"D": dx, "postact": out, "dbias": dx}


@gemm_epilogue(outputs=("premult",), reduces={"sqsum": ColVecReduce("sqsum", scaled=True)})
def rms_fused(acc, weight):
    """GemmSqReduce as a mod: sqsum accumulated on pre-scale acc, D = acc * weight.
    The scaled reduce returns the factors so the fold is one fma(acc, acc, sum)."""
    return {"D": acc * weight, "sqsum": (acc, acc), "premult": acc}


@gemm_epilogue(
    ops={"preact": TileLoad("preact", elems_per_acc=2)},
    outputs=(DStore(elems_per_acc=2), "postact"),
)
def dswiglu_mod(acc, preact):
    """GemmDGated as a mod: acc = dout (per pair), preact = interleaved (x, y) preact.
    Both preact and D carry elems_per_acc=2 (twice the contiguous extent)."""
    x, y = unpack(preact)
    dx, dy, out = dswiglu(x, y, acc)
    return {"D": pack(dx, dy), "postact": out}


def make_dgated_moe_mod(dgate):
    """MoE-expert fc2-dgrad epilogue factory (the gpt-oss shape: biased FFN +
    per-token router score on the expert output). acc = d(expert_out) @ W2^T
    UNSCALED, score colvec = the router weight. Emits:
      * D = packed dpreact with the score folded (dpreact = dgate(x, y, s*dout))
        — both fc1 backward GEMMs stay plain;
      * postact = score-scaled recomputed activation, so fc2-wgrad pairs it
        with the plain dout;
      * dscore[m] = sum_n(postact * unscaled dout) = <expert_out, d(final)>
        per token — the router score grad, one fma via the scaled reduce;
      * the fc1 bias grad as an N-wide rowvec PAIR (the preact is 2N-wide and
        a rowvec slot is one f32): host interleaves db[0::2] = dbias_g,
        db[1::2] = dbias_u, matching the packed (x, y) preact layout."""

    @gemm_epilogue(
        outputs=(DStore(elems_per_acc=2), "postact"),
        ops={
            "preact": TileLoad("preact", elems_per_acc=2),
            "score": ColVecLoad("score"),
        },
        reduces={
            "dscore": ColVecReduce("dscore", scaled=True),
            "dbias_g": RowVecReduce("dbias_g"),
            "dbias_u": RowVecReduce("dbias_u"),
        },
    )
    def dgated_moe_mod(acc, preact, score):
        x, y = unpack(preact)
        dx, dy, out = dgate(x, y, acc * score)
        return {
            "D": pack(dx, dy),
            "postact": out * score,
            "dscore": (out, acc),
            "dbias_g": dx,
            "dbias_u": dy,
        }

    return dgated_moe_mod


dswiglu_moe_mod = make_dgated_moe_mod(dswiglu)


# gpt-oss exact: swiglu_oai with the swiglu_limit=7.0 preact clamp (grads
# zeroed where the clamp saturates).
dswiglu_oai_moe_mod = make_dgated_moe_mod(lambda x, y, dout: dswiglu_oai(x, y, dout, limit=7.0))

# DeepSeek-V4 exact MoE expert fc2-dgrad: this factory is intentionally named
# ``*_moe_mod`` because it also consumes the router score and emits dscore plus
# fc1-bias partials. It is not varlen-specific; dense dgrad uses dswiglu_dsv4
# through the regular dgated path above.
# The activation has swiglu_limit=10.0 (gate clamped above, up two-sided;
# grads zeroed where the clamp saturates).
dswiglu_dsv4_moe_mod = make_dgated_moe_mod(dswiglu_dsv4)


@gemm_epilogue(
    ops={"preact": TileLoad("preact", elems_per_acc=2)},
    outputs=(DStore(elems_per_acc=2), "postact"),
    reduces={"dsum": ColVecReduce("dsum")},
)
def dswiglu_dpreact_mod(acc, preact):
    """dswiglu_mod + the rstd-correction stat on the raw preact: dsum[m] =
    sum over the full 2N preact dim of dpreact * preact (= dx*x + dy*y per
    pair — dswiglu_rstd_preact_mod's dsum without the deferred rstd). A
    two-product sum, so the scaled (val, scale) fma fold does not apply."""
    x, y = unpack(preact)
    dx, dy, out = dswiglu(x, y, acc)
    return {"D": pack(dx, dy), "postact": out, "dsum": fma(dx, x, dy * y)}


@gemm_epilogue(
    ops={
        "preact": TileLoad("preact", elems_per_acc=2),
        "rstd": ColVecLoad("rstd"),
    },
    outputs=(DStore(elems_per_acc=2), "postact"),
    reduces={"dsum": ColVecReduce("dsum", scaled=True)},
)
def dswiglu_norm_mod(acc, preact, rstd):
    """Full dgated: colvec-scaled dout, reduce on unscaled dout (folded as
    fma(out, dout, acc) via the scaled reduce), scaled postact."""
    x, y = unpack(preact)
    dx, dy, out = dswiglu(x, y, acc * rstd)
    return {"D": pack(dx, dy), "postact": out * rstd, "dsum": (out, acc)}


@gemm_epilogue(outputs=(TileStore("postact", elems_per_acc=0.5),), mode="acc_pair")
def swiglu_mod(acc):
    """GemmGated as a mod: the accumulator pairs over adjacent N because the
    postact buffer is half of GEMM-N."""
    gate, up = unpack(acc)
    return {"postact": swiglu(gate, up)}


def _make_gated_quant_mod(activation):
    """Build a gated activation + quantized postact epilogue mod."""
    act = gate_fn_map[activation]

    @gemm_epilogue(
        outputs=(
            TileStore(
                "postact",
                elems_per_acc=0.5,
                quant=BlockScaleFactorStore("postact_sf", output="postact"),
            ),
        ),
        extra_ops=(Scalar("sfd_norm_const"),),
        mode="acc_pair",
    )
    def gated_quant_epi(acc):
        gate, up = unpack(acc)
        return {"postact": act(gate, up)}

    return gated_quant_epi


def _register_global_mod(attr_name: str, mod):
    """Bind ``mod`` to a module-level global so ``GemmMod._module_locator()``
    finds ``(module, attr_name)`` at import time.

    That lets fresh processes, async-compile workers, and ``torch.compile``
    custom ops resolve library mods by import path (zero closure pickling, and
    no ``@lru_cache`` / ``exec()`` inside Dynamo traces).
    """
    globals()[attr_name] = mod
    return mod


def _slug(x) -> str:
    return "none" if x is None else str(x).replace("-", "_")


_GATED_QUANT_MODS = {
    gate_k: _register_global_mod(f"_mod_gated_quant_{_slug(gate_k)}", _make_gated_quant_mod(gate_k))
    for gate_k in gate_fn_map
}


def gated_quant_mod(activation):
    """gemm + gated activation + QUANTIZED postact (the MoE FC1 fusion):
    ``postact`` is fp8 e4m3 or packed fp4 values (its dtype picks
    mxfp8/mxfp4/nvfp4 together with the SF dtype), ``postact_sf`` the blocked
    (l?, rm, rk, 32, 4, 4) scale-factor tensor the kernel writes (rk over the
    HALF-width postact N), and the optional ``sfd_norm_const`` scalar folds
    1/per_tensor_scale into the SFs (nvfp4). SM100 and SM120. SF vectors live in
    accumulator space — one vector of ``vec`` postact values spans 2*vec acc
    columns — see BlockScaleFactorStore(output=...)."""
    return _GATED_QUANT_MODS[activation]


swiglu_quant_mod = _GATED_QUANT_MODS["swiglu"]


@gemm_epilogue(outputs=(TileStore("postact", elems_per_acc=0.5),), mode="acc_pair")
def norm_swiglu_mod(acc, rstd, bias):
    """Gated with rowvec bias (arrives paired) + colvec (scalar), D writeback.
    Pair arithmetic is lane-wise, so the affine part runs before unpacking."""
    v = acc * rstd + bias
    g, u = unpack(v)
    return {"postact": swiglu(g, u), "D": pack(g, u)}


@gemm_epilogue()
def identity_epi(acc):
    """Plain GEMM through the mod path. D's dtype is free, so this is the
    fp32-output wgrad building block: dW(n,k) = dout^T @ x runs as
    ``identity_epi(dout.mT, x, out={"D": dW_f32})`` — A arrives M'-major and B
    N'-major (both views, no copies) and the epilogue writes the f32
    accumulator directly (bf16 matmuls can't emit fp32 through torch)."""
    return {"D": acc}


@gemm_epilogue()
def residual_epi(acc, res):
    """Coda Residual: full-tile aux input added to the accumulator."""
    return {"D": acc + res}


@gemm_epilogue(mode="acc_pair")
def rope_epi(acc, table):
    """Coda RoPE: rotate adjacent-N pairs by an interleaved cos/sin table
    ((..., 2j) = cos, (..., 2j+1) = sin), congruent with the D tile."""
    x1, x2 = unpack(acc)
    cos, sin = unpack(table)
    return {"D": pack(fma(-x2, sin, x1 * cos), fma(x1, sin, x2 * cos))}


@gemm_epilogue(reduces={"sexp": ColVecReduce("sexp")})
def lse_partial_epi(acc, scale):
    """Coda LSE, per-tile flavor: sexp[m, tile] = sum_n exp(acc * scale);
    the host finalizes log(sum(partials)). NOTE: no online max — needs a
    max-combine reduce for large-logit stability (Coda's LSEReduce is online)."""
    return {"D": acc, "sexp": exp(acc, scale=scale)}


@gemm_epilogue(outs={"lse": OnlineLSEReduce("lse")})
def lse_epi(acc):
    """Logits + stable online (max, sum) LSE partials (l, m, n_tiles). Host:
    lse = logsumexp(partials, -1)."""
    return {"D": acc, "lse": acc}


_lse_target_idx = ColVecLoad("target")


@gemm_epilogue(
    outs={
        "lse": OnlineLSEReduce("lse"),
        "target_logit": ColVecSelect("target_logit", idx_op=_lse_target_idx),
    },
    extra_ops=(_lse_target_idx,),
)
def lse_target_epi(acc):
    """Cross-entropy-eval LM-head epilogue: write the logits, accumulate stable online
    (max, sum) LSE partials (l, m, n_tiles), and gather each row's target-column logit into an
    (l, m) f32 colvec — exact, never rounded through the D dtype (the anchor for the
    fused linear-cross-entropy backward). ``target`` (an (l, m) int32/int64
    colvec in epi_args) feeds the select through its companion load, not the
    fn; rows with out-of-range targets (e.g. ignore_index -100) leave
    target_logit untouched. Host CE forward:
    loss = logsumexp(lse, -1) - target_logit."""
    return {"D": acc, "lse": acc, "target_logit": acc}


@gemm_epilogue(ops={"rstd": ColVecLoad("rstd")}, outs={"lse": OnlineLSEReduce("lse")})
def rstd_lse_epi(acc, rstd):
    """LM-head epilogue of a Coda-style transformer stack: apply the final
    boundary's deferred rstd (colvec), write the logits, and accumulate the
    stable online (max, sum) LSE partials (l, m, n_tiles). Host CE forward:
    lse = logsumexp(partials, -1); loss = lse - logits.gather(-1, target)."""
    v = acc * rstd
    return {"D": v, "lse": v}


@gemm_epilogue(reduces={"amax": ColVecReduce("amax", combine="max", transform="abs")})
def amax_epi(acc):
    """Per-tile column amax — the quantized-output (SFD) building block.
    transform="abs" folds raw inputs with the fused PTX max.abs operation; OOB
    zeros are its identity, so ragged last N tiles need no per-element mask."""
    return {"D": acc, "amax": acc}


# --- LLM training-dynamics stats epilogues (ScalarReduce) ---------------------
# Per-CTA-tile (sqsum, amax) reductions on pre-cast fp32 values: ~0-2% kernel
# overhead on LLM shapes (both sinks optional, compiled out when omitted; NaNs
# propagate). Host RMS = sqrt(sqsum / numel), crest factor = amax / RMS.


@gemm_epilogue(
    reduces={
        "sqsum": ScalarReduce("sqsum", combine="add", transform="sq", optional=True),
        "amax": ScalarReduce("amax", combine="max", transform="abs", optional=True),
    }
)
def linear_stats_epi(acc, c=Tile()):
    """Plain / residual-add linear GEMM + optional per-tile (sqsum, amax) stats.
    Covers QKV, O_proj / MLP_down (with residual ``c``), dgrad, and wgrad
    (with gradient accumulation ``c``). ``c`` and both sinks compile out when None."""
    y = acc + c if c is not None else acc
    return {"D": y, "sqsum": y, "amax": y}


@gemm_epilogue(
    reduces={
        "sqsum": ScalarReduce("sqsum", combine="add", transform="sq", optional=True),
        "amax": ScalarReduce("amax", combine="max", transform="abs", optional=True),
    }
)
def scaled_mm_stats_epi(acc, sa=ColVec(), sb=RowVec()):
    """Rowwise FP8 GEMM (``sa`` per row of A, ``sb`` per col of B) + optional
    per-tile (sqsum, amax) stats for activation / dgrad dynamic-range monitoring."""
    if sa is not None:
        acc = acc * sa
    if sb is not None:
        acc = acc * sb
    return {"D": acc, "sqsum": acc, "amax": acc}


@gemm_epilogue(
    outputs=(TileStore("postact", elems_per_acc=0.5),),
    reduces={
        "sqsum": ScalarReduce(
            "sqsum", combine="add", transform="sq", elems_per_acc=0.5, optional=True
        ),
        "amax": ScalarReduce(
            "amax", combine="max", transform="abs", elems_per_acc=0.5, optional=True
        ),
    },
    mode="acc_pair",
)
def swiglu_stats_epi(acc):
    """MLP gate+up forward: writes preact D and post-SwiGLU ``postact``, plus
    optional per-tile (sqsum, amax) stats on ``postact``."""
    gate, up = unpack(acc)
    out = swiglu(gate, up)
    return {"D": pack(gate, up), "postact": out, "sqsum": out, "amax": out}


@gemm_epilogue(
    ops={"preact": TileLoad("preact", elems_per_acc=2)},
    outputs=(DStore(elems_per_acc=2), "postact"),
    reduces={
        "sqsum": ScalarReduce(
            "sqsum", combine="add", transform="sq", elems_per_acc=2, optional=True
        ),
        "amax": ScalarReduce(
            "amax", combine="max", transform="abs", elems_per_acc=2, optional=True
        ),
    },
)
def dswiglu_stats_epi(acc, preact):
    """MLP down_proj dgrad + dSwiGLU: writes packed ``dpreact`` to D and
    recomputed ``postact``, plus optional per-tile (sqsum, amax) on ``dpreact``."""
    x, y = unpack(preact)
    dx, dy, out = dswiglu(x, y, acc)
    d = pack(dx, dy)
    return {"D": d, "postact": out, "sqsum": d, "amax": d}


@gemm_epilogue(
    outs={"lse": OnlineLSEReduce("lse")},
    reduces={
        "sqsum": ScalarReduce("sqsum", combine="add", transform="sq", optional=True),
        "amax": ScalarReduce("amax", combine="max", transform="abs", optional=True),
    },
)
def lse_stats_epi(acc):
    """LM-head forward: writes logits D + online LSE partials (for CE / z-loss)
    + optional per-tile logit (sqsum, amax) stats."""
    return {"D": acc, "lse": acc, "sqsum": acc, "amax": acc}


def _sq_prepass(acc):
    """Prepass fn: the statistic input, explicit (this replaces epirope's
    _prenorm_vec_ops replay registry — any pre-norm transform would be
    duplicated here in plain sight)."""
    return {"qk": acc * acc}


_head_rstd_op = HeadRstd("qk", eps=1e-6)


@gemm_epilogue(
    ops={"qk": _head_rstd_op},
    prepass=_sq_prepass,
    prepass_outs=("qk",),
    extra_ops=(_head_rstd_op.out("rstd_out"),),
)
def head_rmsnorm_epi(acc, qk):
    """Per-head RMSNorm, no weight: qk is the per-(row, head) rstd from the
    HeadRstd statistic (its (head_dim,) host arg only fixes the head width).
    Optional rstd_out (l?, m, n/head_dim): the finalized rstd per (row,
    head), written from the prepass stats — the backward needs it."""
    return {"D": acc * qk}


_qknorm_rstd_op = HeadRstd("qk", eps=1e-6)


@gemm_epilogue(
    ops={"qk": _qknorm_rstd_op, "w": RowVecLoad("w")},
    prepass=_sq_prepass,
    prepass_outs=("qk",),
    extra_ops=(_qknorm_rstd_op.out("rstd_out"),),
)
def qknorm_epi(acc, qk, w):
    """Weighted per-head RMSNorm: the rstd statistic and the norm weight are
    independent resources, multiplied in plain sight. w is an ordinary (N,)
    rowvec — pass the head weight repeated per head; qk's host arg fixes
    head_dim (an int, or any tensor whose length is head_dim).
    Optional rstd_out (l?, m, n/head_dim): the finalized rstd per (row,
    head) — the backward needs it."""
    return {"D": acc * qk * w}


@gemm_epilogue(
    outputs=(TileStore("preact", optional=True),),
    ops={
        "cs": rotary_cos_sin_load("cs"),
        "qk": HeadRstd("qk", eps=1e-6),
        "w": RowVecLoad("w"),
    },
    prepass=_sq_prepass,
    prepass_outs=("qk",),
    mode="acc_pair",
)
def qk_rope_epi(acc, cs, qk, w):
    """Per-head RMSNorm then rotary. Optionally save the raw Q/K projection
    as ``preact`` for backward, before weighting and rotation. TMA table (see
    rotary_cos_sin_load): at the winning clustered-pingpong configs the LDG
    table's register cost is what tips this composition into spills."""
    x1, x2 = unpack(acc * qk * w)
    c, s = unpack(cs)
    return {"D": pack(fma(-x2, s, x1 * c), fma(x1, s, x2 * c)), "preact": acc}


@gemm_epilogue(
    ops={
        "cs": rotary_cos_sin_load("cs", tma=False),
        "qk": HeadRstd("qk", eps=1e-6),
        "w": RowVecLoad("w"),
    },
    prepass=_sq_prepass,
    prepass_outs=("qk",),
    mode="acc_pair",
)
def qk_rope_ldg_epi(acc, cs, qk, w):
    """qk_rope_epi on the gmem->rmem table op (see rope_table_ldg_epi)."""
    x1, x2 = unpack(acc * qk * w)
    c, s = unpack(cs)
    return {"D": pack(fma(-x2, s, x1 * c), fma(x1, s, x2 * c))}


@gemm_epilogue(
    outputs=("resid_out",),
    ops={"weight": RowVecLoad("weight")},
    reduces={"sqsum": ColVecReduce("sqsum", scaled=True)},
)
def rms_partial_epi(acc, c, weight):
    """GEMM1 of a block: y = acc + residual(C); write the residual stream (aux),
    the weight-applied output (D — rstd deferred: row scaling commutes through
    the NEXT gemm), and the per-tile sq-sum partials for rstd finalization."""
    y = acc + c
    return {"D": y * weight, "resid_out": y, "sqsum": (y, y)}


@gemm_epilogue(reduces={"dots": ColVecReduce("dots", scaled=True)})
def rms_bwd_partial_epi(acc, y, rstd, w):
    """RMSNorm backward around a dgrad GEMM: acc = dz @ W2^T (= d(norm out)).
    t = acc*w, xhat = saved_prenorm(TileLoad) * rstd; write D = rstd*t and the
    per-tile partials of the correction dot mean(t * xhat)."""
    t = acc * w
    xhat = y * rstd
    return {"D": t * rstd, "dots": (t, xhat)}


# --- Deferred-rstd norm backward (transformer-block bwd, Coda-style) ----------
# Mid-stack boundary: the fwd applied gamma at the producing GEMM (a = h*gamma,
# rstd deferred into the NEXT gemm's epilogue), so the dgrad of a boundary GEMM
# receives acc = da carrying no rstd. dh = da*gamma + residual grad + the
# rstd-gradient correction colvec (host: corr = -(rstd^3/d) * dsum_finalized,
# with dsum from the fc2-dgrad epilogue; qkv side: -(rstd^2/d) * sum(dQKV*QKV)).
# dgamma = sum_m da*h lands as RowVecReduce partials (l, m_tiles, n), finalized
# by a host .sum over tiles.


@gemm_epilogue(
    ops={"w": RowVecLoad("w"), "corr": ColVecLoad("corr")},
    reduces={"dw": RowVecReduce("dw", scaled=True)},
)
def rms_bwd_apply_epi(acc, c, y, w, corr):
    """Norm-bwd apply around a dgrad GEMM (mid-stack boundary): acc = da,
    c = incoming residual-stream grad, y = saved residual h (TileLoad),
    w = gamma rowvec, corr colvec. D = dh_total; dw partials = dgamma."""
    return {"D": acc * w + c + y * corr, "dw": (acc, y)}


@gemm_epilogue(
    ops={"w": RowVecLoad("w"), "corr": ColVecLoad("corr")},
    reduces={"dw": RowVecReduce("dw", scaled=True)},
)
def rms_bwd_apply_last_epi(acc, y, w, corr):
    """rms_bwd_apply_epi without the residual-grad C: the FINAL boundary
    (lm_head dgrad) — the last residual h_L has no consumer besides the norm."""
    return {"D": acc * w + y * corr, "dw": (acc, y)}


@gemm_epilogue(
    ops={"w": RowVecLoad("w"), "rstd": ColVecLoad("rstd")},
    reduces={
        "dots": ColVecReduce("dots", scaled=True),
        "dw": RowVecReduce("dw", scaled=True),
    },
)
def rms_bwd_entry_epi(acc, c, y, rstd, w):
    """Conventional (non-deferred) rmsnorm bwd around a dgrad GEMM, for the
    ENTRY boundary where the fwd used a standalone full rmsnorm: acc = da with
    a = (y*rstd)*w. Emits D = rstd*t + c (t = acc*w) plus BOTH stats — the
    correction dot partials (finalized and applied by a terminal elementwise
    pass: dh = D - xhat*rstd*mean(dots)) and dgamma partials over xhat."""
    t = acc * w
    xhat = y * rstd
    return {"D": t * rstd + c, "dots": (t, xhat), "dw": (acc, xhat)}


# --- Variant mods & pre-registered tables (zero exec() / Dynamo-safe) ---------
# The gemm_interface entry points (gemm_act / gemm_dact / gemm_norm_act /
# gemm_rms) ride these. The operand names (mAuxOut, mRowVecBroadcast,
# mColVecBroadcast, mColVecReduce, sr_seed) are the wire names shared with
# run_gemm_epi_plan epi_values and concat_layout keys.
#
# Optional inputs declare default-marker ports (Scalar/Tile/RowVec/ColVec) and
# compile out cleanly inside _mint when omitted or neutral, eliminating all
# runtime string codegen (compile(..., "exec")). Pre-populating module-level
# registries binds every library mod in globals() at import time, so
# MODS_BY_DIGEST and _module_locator() resolve across processes and TorchDynamo
# never traces through @lru_cache or exec().

_SR_OPS = (Scalar("sr_seed", dtype=Int32),)
_D_QUANT_OPS = (
    BlockScaleFactorStore("mSFD"),
    BlockScaleFactorStore("mSFDCol", direction="col"),
    Scalar("sfd_norm_const", neutral=1.0),
)
_AUX_QUANT_OPS = (
    BlockScaleFactorStore("mAuxSFD", output="mAuxOut", norm_const_name="aux_sfd_norm_const"),
    BlockScaleFactorStore(
        "mAuxSFDCol", direction="col", output="mAuxOut", norm_const_name="aux_sfd_norm_const"
    ),
    Scalar("aux_sfd_norm_const", neutral=1.0),
)


def _make_linear_act_mod(activation, gated: bool, sr: bool):
    act = (gate_fn_map if gated else act_fn_map)[activation]
    if gated:

        def linear_act_epi(
            acc,
            alpha=Scalar(neutral=1.0),
            c=Tile(),
            mRowVecBroadcast=RowVec(),
            mColVecBroadcast=ColVec(),
        ):
            x = acc * alpha if alpha is not None else acc
            if c is not None:
                x = x + c
            if mRowVecBroadcast is not None:
                x = x + mRowVecBroadcast
            if mColVecBroadcast is not None:
                x = x + mColVecBroadcast
            g, u = unpack(x)
            return {"D": pack(g, u), "mAuxOut": act(g, u)}

    else:

        def linear_act_epi(
            acc,
            alpha=Scalar(neutral=1.0),
            c=Tile(),
            mRowVecBroadcast=RowVec(),
            mColVecBroadcast=ColVec(),
        ):
            x = acc * alpha if alpha is not None else acc
            if c is not None:
                x = x + c
            if mRowVecBroadcast is not None:
                x = x + mRowVecBroadcast
            if mColVecBroadcast is not None:
                x = x + mColVecBroadcast
            return {"D": x, "mAuxOut": act(x) if act is not None else x}

    return gemm_epilogue(
        outputs=(TileStore("mAuxOut", elems_per_acc=0.5 if gated else 1),),
        mode="acc_pair" if gated else None,
        extra_ops=(_SR_OPS if sr else ()) + _D_QUANT_OPS + _AUX_QUANT_OPS,
    )(linear_act_epi)


@gemm_epilogue(extra_ops=_SR_OPS + _D_QUANT_OPS)
def linear(
    acc,
    c=Tile(),
    alpha=Scalar(neutral=1.0),
    beta=Scalar(neutral=1.0),
    bias=RowVec(),
    col_bias=ColVec(),
):
    """D = alpha * acc + beta * C + bias + col_bias, all terms optional."""
    return {"D": linear_value(acc, c, alpha, beta, bias, col_bias)}


def _make_norm_act_mod(activation, gated: bool, sr: bool):
    act = (gate_fn_map if gated else act_fn_map)[activation]
    if gated:

        def norm_act_epi(
            acc,
            alpha=Scalar(neutral=1.0),
            c=Tile(),
            mRowVecBroadcast=RowVec(),
            mColVecBroadcast=ColVec(),
        ):
            x = acc * alpha if alpha is not None else acc
            if c is not None:
                x = x + c
            if mColVecBroadcast is not None:
                x = x * mColVecBroadcast
            if mRowVecBroadcast is not None:
                x = x * mRowVecBroadcast
            g, u = unpack(x)
            return {"D": pack(g, u), "mAuxOut": act(g, u)}

    else:

        def norm_act_epi(
            acc,
            alpha=Scalar(neutral=1.0),
            c=Tile(),
            mRowVecBroadcast=RowVec(),
            mColVecBroadcast=ColVec(),
        ):
            x = acc * alpha if alpha is not None else acc
            if c is not None:
                x = x + c
            if mColVecBroadcast is not None:
                x = x * mColVecBroadcast
            if mRowVecBroadcast is not None:
                x = x * mRowVecBroadcast
            return {"D": x, "mAuxOut": act(x) if act is not None else x}

    return gemm_epilogue(
        outputs=(TileStore("mAuxOut", elems_per_acc=0.5 if gated else 1),),
        mode="acc_pair" if gated else None,
        extra_ops=(_SR_OPS if sr else ()) + _D_QUANT_OPS + _AUX_QUANT_OPS,
    )(norm_act_epi)


def _make_dact_mod(activation, has_reduce: bool):
    dact = dact_fn_map[activation]

    def dact_epi(acc, preact, mColVecBroadcast=ColVec(), alpha=Scalar(neutral=1.0)):
        acc = acc * alpha if alpha is not None else acc
        dout = acc * mColVecBroadcast if mColVecBroadcast is not None else acc
        if dact is None:
            dx, out = dout, preact
        else:
            dx, out = dact(preact, dout)
        postact = out * mColVecBroadcast if mColVecBroadcast is not None else out
        if has_reduce:
            return {"D": dx, "mAuxOut": postact, "mColVecReduce": (out, acc)}
        return {"D": dx, "mAuxOut": postact}

    return gemm_epilogue(
        outputs=("mAuxOut",),
        ops={"preact": TileLoad("preact")},
        reduces={"mColVecReduce": ColVecReduce("mColVecReduce", scaled=True)}
        if has_reduce
        else None,
    )(dact_epi)


def _make_dgated_mod(activation, has_reduce: bool):
    dgate = dgate_fn_map[activation]

    def dgated_epi(acc, preact, mColVecBroadcast=ColVec(), alpha=Scalar(neutral=1.0)):
        acc = acc * alpha if alpha is not None else acc
        x, y = unpack(preact)
        dout = acc * mColVecBroadcast if mColVecBroadcast is not None else acc
        dx, dy, out = dgate(x, y, dout)
        postact = out * mColVecBroadcast if mColVecBroadcast is not None else out
        if has_reduce:
            return {"D": pack(dx, dy), "mAuxOut": postact, "mColVecReduce": (out, acc)}
        return {"D": pack(dx, dy), "mAuxOut": postact}

    return gemm_epilogue(
        outputs=(DStore(elems_per_acc=2), "mAuxOut"),
        ops={"preact": TileLoad("preact", elems_per_acc=2)},
        reduces={"mColVecReduce": ColVecReduce("mColVecReduce", scaled=True)}
        if has_reduce
        else None,
    )(dgated_epi)


def _make_rstd_gated_mod(activation):
    gate = gate_fn_map[activation]

    @gemm_epilogue(
        outputs=(TileStore("postact", elems_per_acc=0.5),),
        ops={"rstd": ColVec("rstd")},
        mode="acc_pair",
    )
    def rstd_gated_epi(acc, rstd):
        g, u = unpack(acc * rstd)
        return {"postact": gate(g, u)}

    return rstd_gated_epi


def _make_rstd_gated_preact_mod(activation):
    gate = gate_fn_map[activation]

    @gemm_epilogue(
        outputs=(TileStore("postact", elems_per_acc=0.5),),
        ops={"rstd": ColVec("rstd")},
        mode="acc_pair",
    )
    def rstd_gated_preact_epi(acc, rstd):
        g, u = unpack(acc)
        gs, us = unpack(acc * rstd)
        return {"D": pack(g, u), "postact": gate(gs, us)}

    return rstd_gated_preact_epi


def _make_dgated_rstd_preact_mod(activation):
    dgate = dgate_fn_map[activation]

    @gemm_epilogue(
        outputs=(DStore(elems_per_acc=2), "postact"),
        ops={
            "preact": TileLoad("preact", elems_per_acc=2),
            "rstd": ColVec("rstd"),
        },
        reduces={"dsum": ColVecReduce("dsum")},
    )
    def dgated_rstd_preact_epi(acc, preact, rstd):
        g, u = unpack(preact)
        gs, us = g * rstd, u * rstd
        dgs, dus, s = dgate(gs, us, acc)
        return {"D": pack(dgs * rstd, dus * rstd), "postact": s, "dsum": fma(dgs, g, dus * u)}

    return dgated_rstd_preact_epi


def _make_sq_reduce_mod(has_aux: bool, optional_aux: bool = False):
    def sq_reduce_epi(acc, alpha=Scalar(neutral=1.0), c=Tile(), mRowVecBroadcast=RowVec()):
        x = acc * alpha if alpha is not None else acc
        if c is not None:
            x = x + c
        d = x * mRowVecBroadcast if mRowVecBroadcast is not None else x
        if has_aux or optional_aux:
            return {"D": d, "mColVecReduce": (x, x), "mAuxOut": x}
        return {"D": d, "mColVecReduce": (x, x)}

    # Scaled reduce: (x, x) folds as one fma(x, x, acc) per pair instead of FMUL+FADD.
    # No host finalize: __call__ returns the RAW per-tile partials, and gemm_rms
    # fuses sum + rsqrt in rms_final_reduce (a host torch.sum would reorder the fold).
    reduce_op = ColVecReduce("mColVecReduce", scaled=True)
    reduce_op.host_finalize = None
    outputs = (
        (TileStore("mAuxOut", optional=True),)
        if optional_aux
        else (("mAuxOut",) if has_aux else ())
    )
    return gemm_epilogue(
        outputs=outputs,
        reduces={"mColVecReduce": reduce_op},
        extra_ops=_D_QUANT_OPS,
    )(sq_reduce_epi)


def _make_ln_affine_act_mod(activation):
    act = act_fn_map[activation]

    @gemm_epilogue(
        outputs=("postact",),
        ops={
            "s": ColVecLoad("s"),
            "t": ColVecLoad("t"),
            "wg": RowVecLoad("wg"),
            "wb": RowVecLoad("wb"),
        },
    )
    def ln_affine_act_epi(acc, s, t, wg, wb):
        z = (acc * s - t * wg) + wb
        return {"D": z, "postact": act(z) if act is not None else z}

    return ln_affine_act_epi


def _make_dact_ln_stats_mod(activation, sinks: str):
    dact = dact_fn_map[activation]
    ops = {"preact": TileLoad("preact"), "s": ColVec("s")}
    reduces = {"r1": ColVecReduce("r1", scaled=True)}
    if sinks in ("full", "dwb"):
        reduces["dwb"] = RowVecReduce("dwb")
    if sinks == "full":
        ops["t"] = ColVec("t")
        reduces["dwg"] = RowVecReduce("dwg", scaled=True)

        def dact_ln_stats_epi(acc, preact, s, t):
            dz, _ = (acc, preact) if dact is None else dact(preact, acc)
            return {"D": dz * s, "r1": (dz, preact), "dwb": dz, "dwg": (dz, t)}

    else:

        def dact_ln_stats_epi(acc, preact, s):
            dz, _ = (acc, preact) if dact is None else dact(preact, acc)
            if sinks == "dwb":
                return {"D": dz * s, "r1": (dz, preact), "dwb": dz}
            return {"D": dz * s, "r1": (dz, preact)}

    return gemm_epilogue(ops=ops, reduces=reduces)(dact_ln_stats_epi)


def _make_ln_bwd_apply_mod(sinks: str):
    reduces = {"dw": RowVecReduce("dw", scaled=True)}
    if sinks == "full":
        reduces["dbias"] = RowVecReduce("dbias")

    @gemm_epilogue(
        ops={
            "w": RowVecLoad("w"),
            "corr_mul": ColVecLoad("corr_mul"),
            "corr_add": ColVecLoad("corr_add"),
        },
        reduces=reduces,
    )
    def ln_bwd_apply_gen_epi(acc, c, y, w, corr_mul, corr_add):
        dh = acc * w + c + y * corr_mul + corr_add
        if sinks == "full":
            return {"D": dh, "dw": (acc, y), "dbias": dh}
        return {"D": dh, "dw": (acc, y)}

    return ln_bwd_apply_gen_epi


def _make_dact_dbias_mod(activation):
    dact = dact_fn_map[activation]

    @gemm_epilogue(ops={"preact": TileLoad("preact")}, reduces={"dwb": RowVecReduce("dwb")})
    def dact_dbias_epi(acc, preact):
        dz, _ = (acc, preact) if dact is None else dact(preact, acc)
        return {"D": dz, "dwb": dz}

    return dact_dbias_epi


# Pre-register every factory variant as a module global at import time (see
# _register_global_mod): _module_locator() resolves each mod by import path
# across processes / async-compile workers without tracing @lru_cache under Dynamo.
_LINEAR_ACT_MODS = {
    (act_k, False, sr): _register_global_mod(
        f"_mod_linear_act_{_slug(act_k)}_sr{int(sr)}", _make_linear_act_mod(act_k, False, sr)
    )
    for act_k in act_fn_map
    for sr in (False, True)
} | {
    (gate_k, True, sr): _register_global_mod(
        f"_mod_linear_gated_{_slug(gate_k)}_sr{int(sr)}", _make_linear_act_mod(gate_k, True, sr)
    )
    for gate_k in gate_fn_map
    for sr in (False, True)
}

_NORM_ACT_MODS = {
    (act_k, False, sr): _register_global_mod(
        f"_mod_norm_act_{_slug(act_k)}_sr{int(sr)}", _make_norm_act_mod(act_k, False, sr)
    )
    for act_k in act_fn_map
    for sr in (False, True)
} | {
    (gate_k, True, sr): _register_global_mod(
        f"_mod_norm_gated_{_slug(gate_k)}_sr{int(sr)}", _make_norm_act_mod(gate_k, True, sr)
    )
    for gate_k in gate_fn_map
    for sr in (False, True)
}

_DACT_MODS = {
    (act_k, red): _register_global_mod(
        f"_mod_dact_{_slug(act_k)}_r{int(red)}", _make_dact_mod(act_k, red)
    )
    for act_k in dact_fn_map
    for red in (False, True)
}

_DGATED_MODS = {
    (gate_k, red): _register_global_mod(
        f"_mod_dgated_{_slug(gate_k)}_r{int(red)}", _make_dgated_mod(gate_k, red)
    )
    for gate_k in dgate_fn_map
    for red in (False, True)
}

_RSTD_GATED_MODS = {
    gate_k: _register_global_mod(f"_mod_rstd_gated_{_slug(gate_k)}", _make_rstd_gated_mod(gate_k))
    for gate_k in gate_fn_map
}
_RSTD_GATED_PREACT_MODS = {
    gate_k: _register_global_mod(
        f"_mod_rstd_gated_preact_{_slug(gate_k)}", _make_rstd_gated_preact_mod(gate_k)
    )
    for gate_k in gate_fn_map
}
_DGATED_RSTD_PREACT_MODS = {
    gate_k: _register_global_mod(
        f"_mod_dgated_rstd_preact_{_slug(gate_k)}", _make_dgated_rstd_preact_mod(gate_k)
    )
    for gate_k in dgate_fn_map
}

_SQ_REDUCE_MODS = {
    aux: _register_global_mod(f"_mod_sq_reduce_aux{int(aux)}", _make_sq_reduce_mod(aux))
    for aux in (False, True)
}

_LN_AFFINE_ACT_MODS = {
    act_k: _register_global_mod(
        f"_mod_ln_affine_act_{_slug(act_k)}", _make_ln_affine_act_mod(act_k)
    )
    for act_k in act_fn_map
}

_DACT_LN_STATS_MODS = {
    (act_k, sk): _register_global_mod(
        f"_mod_dact_ln_stats_{_slug(act_k)}_{sk}", _make_dact_ln_stats_mod(act_k, sk)
    )
    for act_k in dact_fn_map
    for sk in ("full", "dwb", "r1")
}

_LN_BWD_APPLY_MODS = {
    sk: _register_global_mod(f"_mod_ln_bwd_apply_{sk}", _make_ln_bwd_apply_mod(sk))
    for sk in ("full", "dw")
}

_DACT_DBIAS_MODS = {
    act_k: _register_global_mod(f"_mod_dact_dbias_{_slug(act_k)}", _make_dact_dbias_mod(act_k))
    for act_k in dact_fn_map
}


def linear_act_mod(activation, *, gated=False, sr=False):
    """gemm_act/gemm_gated as a mod: D = alpha * acc (+ C + rowvec + colvec),
    aux = act(D). Math order matches apply_linear_epilogue: alpha scales the
    accumulator only (before C / rowvec / colvec), so ``act(alpha * A @ B)``
    is a pre-activation scale. Optional inputs compile out via default port
    markers."""
    return _LINEAR_ACT_MODS[(activation, bool(gated), bool(sr))]


def norm_act_mod(activation, *, gated=False, sr=False):
    """gemm_norm_act as a mod: x = (alpha * acc + C) * colvec * rowvec; D = x,
    aux = act(x). Scale order: colvec then rowvec. ``alpha`` scales the
    accumulator ONLY (before C and the norm scales) — it exists to carry NVFP4
    per-tensor dequant scales, which belong to the matmul product alone.
    Optional inputs compile out via default port markers."""
    return _NORM_ACT_MODS[(activation, bool(gated), bool(sr))]


def dact_mod(activation, *, has_reduce=False):
    """gemm_dact as a mod: preact is the saved pre-activation, acc is dout; D = dx, aux = act(preact).
    Scale multiplies dout (dact is linear in it) and the postact; reduce
    accumulates postact * unscaled dout, matching dgated_mod. Optional
    mColVecBroadcast compiles out via its default port marker."""
    return _DACT_MODS[(activation, bool(has_reduce))]


def dgated_mod(activation, *, has_reduce=False):
    """gemm_dgated as a mod: acc = dout (per pair), preact = interleaved (x, y) preact.
    Reduce accumulates postact * unscaled dout; postact is scaled after.
    Optional mColVecBroadcast compiles out via its default port marker."""
    return _DGATED_MODS[(activation, bool(has_reduce))]


def rstd_gated_mod(activation):
    """GEMM2 of a block: apply the deferred rstd (colvec), then gated-activation
    pairs (gate_fn_map key: swiglu = llama, geglu = Gemma)."""
    return _RSTD_GATED_MODS[activation]


def rstd_gated_preact_mod(activation):
    """rstd_gated_mod that ALSO stores the UNSCALED preact (D = the raw
    accumulator pairs) — the training-mode gate_up epilogue: the saved preact
    is the exact operand dgated_rstd_preact_mod's backward needs (rstd is
    saved separately as an f32 colvec, so scaling stays exact in bwd)."""
    return _RSTD_GATED_PREACT_MODS[activation]


def dgated_rstd_preact_mod(activation):
    """Backward of s = gate(rstd * GU) — scale BEFORE activation, the
    llama/Gemma rstd_gated_preact_mod convention (dgated_mod/dswiglu_norm_mod
    invert s = rstd * gate(GU), scale-after). acc = ds (dout), preact = packed
    UNSCALED preact GU, rstd colvec. Emits D = dGU (grad wrt the unscaled
    preact — rstd folded here so both downstream bwd GEMMs are plain), the
    exact recomputed postact s (fc2-wgrad operand), and the rstd-gradient stat
    dsum = sum_pairs(dgs*g + dus*u) per tile (host: corr = -(rstd^3/d)*sum).
    dsum is a plain reduce: the stat is a two-product sum, so the scaled
    (val, scale) fma fold does not apply."""
    return _DGATED_RSTD_PREACT_MODS[activation]


rstd_swiglu_epi = _RSTD_GATED_MODS["swiglu"]
rstd_swiglu_preact_epi = _RSTD_GATED_PREACT_MODS["swiglu"]
dswiglu_rstd_preact_mod = _DGATED_RSTD_PREACT_MODS["swiglu"]


def sq_reduce_mod(*, has_aux=False):
    """gemm_rms's sq-reduce as a mod: x = alpha * acc (+ C); reduce[m] +=
    sum_n x^2 (before the rowvec scale); optional aux = x; D = x * rowvec.
    ``alpha`` scales the accumulator ONLY (NVFP4 per-tensor dequant scales);
    it MUST land before the sq-reduce or the host rsqrt normalizes the wrong
    magnitude (RMSNorm's scale invariance would hide most of the error).
    Optional inputs compile out via default port markers."""
    return _SQ_REDUCE_MODS[bool(has_aux)]


# --- SigLIP / deferred-LayerNorm transformer block ----------------------------
# LayerNorm defers through a GEMM like RMSNorm with ONE extra colvec: for
#   z = LN(h) @ W^T + b,  LN(h) = (h - mu)*sig*gamma + beta, sig = rsqrt(var+eps)
#   z = sig ⊙ [(h*gamma) @ W^T] - (sig*mu) ⊙ (W@gamma) + (W@beta + b)
# The producing GEMM writes a = h*gamma plus (sum, sqsum) partials (host
# finalizes mu, sig); the consuming GEMM applies two colvecs (s = sig,
# t = sig*mu) and two HOST-PRECOMPUTED per-layer rowvecs (wg = W@gamma,
# wb = W@beta + linear_bias). Backward: the boundary's stat reduces (r1 =
# sum_j dz*z, column-sums dwb/dwg for dbeta and the rank-1 dW corrections)
# live in the epilogue that PRODUCES dz — one GEMM earlier, so the correction
# colvecs arrive finalized at the next dgrad's apply epilogue (no self-stat).
# Full algebra + host finalizers: tests/test_siglip_pipeline.py.


@gemm_epilogue(
    ops={
        "s": ColVecLoad("s"),
        "t": ColVecLoad("t"),
        "wg": RowVecLoad("wg"),
        "wb": RowVecLoad("wb"),
    }
)
def ln_affine_epi(acc, s, t, wg, wb):
    """Consuming GEMM of a deferred-LayerNorm boundary (SigLIP qkv proj):
    D = s*acc - t*wg + wb."""
    return {"D": (acc * s - t * wg) + wb}


def ln_affine_act_mod(activation):
    """SigLIP/ViT fc1: deferred-LN affine then activation (act_fn_map key —
    gelu_tanh_approx for SigLIP, gelu_erf for timm/torchvision ViT, quick_gelu
    for CLIP); D = the bf16 preact (saved for dact in bwd), postact feeds fc2."""
    return _LN_AFFINE_ACT_MODS[activation]


ln_affine_gelu_epi = _LN_AFFINE_ACT_MODS["gelu_tanh_approx"]


@gemm_epilogue(
    outputs=("resid_out",),
    ops={"bias": RowVecLoad("bias"), "weight": RowVecLoad("weight")},
    reduces={
        "hsum": ColVecReduce("hsum"),
        "sqsum": ColVecReduce("sqsum", scaled=True),
    },
)
def ln_partial_epi(acc, c, bias, weight):
    """Producing GEMM of a deferred-LayerNorm boundary (SigLIP out_proj/fc2):
    y = acc + linear bias + residual(C); write the residual stream, the
    gamma-applied next-GEMM input, and BOTH LayerNorm stats' per-tile partials
    (host: mu = sum/d, sig = rsqrt(sqsum/d - mu^2 + eps), t = sig*mu)."""
    y = acc + bias + c
    return {"D": y * weight, "resid_out": y, "hsum": y, "sqsum": (y, y)}


def dact_ln_stats_mod(activation, sinks="full"):
    """SigLIP/ViT fc2-dgrad: acc = dpostact, preact = saved bf16 preact z. dz
    through act' (dact_fn_map key); D = s*dz (the boundary's sig folded so
    fc1-dgrad AND fc1-wgrad stay plain). Boundary-bwd stats: r1 = per-row sum
    dz*z (feeds dsig with the wb-dot host correction), dwb = column-sum dz
    (dbeta + linear-bias grad + rank-1 dW term), dwg = column-sum t*dz
    (dgamma's W-path + rank-1 dW term).

    ``sinks`` trades in-kernel rowvec sinks for host GEMVs off the stored D
    (the VecReduce end-loop flush is ~60% of epilogue time at K~1152; every
    colsum is recoverable because D = s*dz is bijective per row):
      * "full": r1 + dwb + dwg in-kernel (the original).
      * "dwb":  r1 + dwb; host dwg = mu^T @ D with mu = t/s (one GEMV).
      * "r1":   r1 only;  host dwb = (1/s)^T @ D, dwg = mu^T @ D — one
        (2, m) @ (m, n) GEMM re-reading D once.
    The dropped ``t`` colvec leaves the signature entirely (compiled out)."""
    return _DACT_LN_STATS_MODS[(activation, sinks)]


dgelu_ln_stats_epi = _DACT_LN_STATS_MODS[("gelu_tanh_approx", "full")]


def ln_bwd_apply_mod(sinks="full"):
    """LayerNorm-bwd apply around a dgrad GEMM (SigLIP fc1-dgrad/qkv-dgrad):
    acc = da (grad of a = h*gamma), c = residual grad, y = saved residual h.
    D = dh_total = acc*w + c + y*corr_mul + corr_add, with the two correction
    colvecs host-finalized from the PREVIOUS bwd GEMM's boundary stats:
      dsig = (r1 - sum_j dz*wb)/sig ; dmu = -sig * sum_j dz*wg
      corr_mul = -dsig*sig^3/d ; corr_add = (dmu + dsig*sig^3*mu)/d.
    dw partials = dgamma's a-path (sum_m da*h); dbias = column-sums of the
    OUTPUT dh (the producing linear's bias grad lives downstream).

    ``sinks``: "full" = dw + dbias in-kernel; "dw" drops the dbias
    RowVecReduce — dbias is the column-sum of the STORED D, recoverable
    host-side (ones GEMV / fold into a downstream read of D). dw = sum_m
    acc*y is NOT recoverable (acc unsaved)."""
    return _LN_BWD_APPLY_MODS[sinks]


ln_bwd_apply_epi = _LN_BWD_APPLY_MODS["full"]


def dact_dbias_mod(activation):
    """Standard-organization fc2-dgrad (SigLIP/ViT): act' (dact_fn_map key)
    from the saved preact, UNSCALED dz out (the boundary's LN-bwd runs as a
    separate narrow fused kernel), plus the fc1-bias grad column-sums. Contrast
    dact_ln_stats_mod (deferred org: sig-folded D + 3 boundary-stat sinks)."""
    return _DACT_DBIAS_MODS[activation]


dgelu_dbias_epi = _DACT_DBIAS_MODS["gelu_tanh_approx"]
