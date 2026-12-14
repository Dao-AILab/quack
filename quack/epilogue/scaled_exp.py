# Copyright (c) 2026, Tri Dao.
"""Scaled-exp epilogue: two-phase stable exp store with LSE partials.

Stores E = exp(acc) with a per-(row, n-tile) POWER-OF-TWO offset and emits
the partials to reconstruct it — the generic stable-softmax-numerator /
logsumexp building block (the linear-CE forward gemm1 is the motivating
consumer; the CE itself lives in the host glue).

Phase 1 (acc prepass): per-(row, n-tile) MAX of the raw accumulator via a
max-combine GroupedColStats fold (-inf identity: a TRUE max, so k < 0 on
all-negative tiles -- the tightest offset, no E underflow however negative
the logits get).

Phase 2: k = rne(max * log2e) per row feeds back as a value port; the main
fn stores E = exp2(acc*log2e - k) bf16 (a POWER-OF-TWO offset: downstream
pow2 strip scales are exact bf16 multiplies; RNE not ceil, so E <= sqrt(2)
rather than <= 1 -- integer-ness is what pow2 exactness needs, and bf16 has
range to spare), and emits per-(row, n-tile) partials sum_exp = sum(E) and
max_log2_out = k ITSELF, written straight from the finalized prepass
statistics by a GroupedColStatsOut companion (one store per (row, n-tile),
nothing in the per-element path). Consumers read k directly -- there is
nothing to re-derive and no rounding convention to match on the host side.
"""

import math

import cutlass
import cutlass.cute as cute
from cutlass import Float32, const_expr

from quack.epilogue.ops import (
    ColVecLoad,
    ColVecReduce,
    ColVecReduceExclude,
    ColVecSelect,
    GroupedColStatsBase,
)
from quack.epilogue.math import pexp2
from quack.epilogue.frontend import gemm_epilogue

LOG2E = 1.4426950408889634


class MaxLog2(GroupedColStatsBase):
    """Prepass sink: per-(row, whole-tile_N) MAX via the base max combine
    (-inf identity: a true max, negative for all-negative tiles), delivered
    in log2 units. Value port: k = max * log2e per
    row, rounded to an integer (RNE) when ``round_to_int`` -- integer k makes
    downstream 2^(k - k_r) scales exact powers of two.
    round_to_int=False skips the rounding for the tightest offset
    (E <= 1 instead of <= sqrt(2)) when pow2 exactness doesn't matter. Host
    arg: the group width as a plain int (== tile_N), e.g. max_log2=192; a
    1-D tensor works too (its length is the width, contents unused)."""

    combine = "max"

    def __init__(self, name, round_to_int=True, *, check_oob=True):
        super().__init__(name)
        self.round_to_int = round_to_int
        # One group spans tile_N. Only the masked variant can accept N % tile_N:
        # padded columns contribute -inf to the max and zero to the exp sum.
        self.allow_partial_group = check_oob

    def config_key(self):
        return (self.round_to_int, self.allow_partial_group)

    def tile_n_valid(self, tile_n: int, value) -> bool:
        gc = self._group_cols_val(value)
        return True if gc is None else tile_n == gc

    @cute.jit
    def begin(self, gemm, param, smem_tensor, ctx):
        group_cols = const_expr(self._group_cols(param))
        assert ctx.tile_N == group_cols, "MaxLog2 groups the whole tile_N"
        limit = ctx.varlen_manager.len_n() - ctx.tile_coord_mnkl[1] * ctx.tile_N
        return self.stats_begin(gemm, smem_tensor, ctx, group_cols), limit

    @cute.jit
    def begin_loop(self, gemm, state, epi_coord):
        return self.stats_slice(state[0], epi_coord), state[1]

    @cute.jit
    def _mask_tail(self, state, frag, fill):
        if const_expr(not self.allow_partial_group):
            return
        stats, limit = state
        coord, group_cols = stats[1], stats[3]
        if limit < group_cols:
            for i in cutlass.range(cute.size(frag), unroll_full=True):
                frag[i] = cutlass.select_(coord[i][1] < limit, frag[i], Float32(fill))

    @cute.jit
    def fn_sink_flush(self, gemm, state, frag):
        # An OOB logit of zero would dominate an all-negative tile.
        self._mask_tail(state, frag, -math.inf)
        super().fn_sink_flush(gemm, state, frag)

    @cute.jit
    def fn_prepare(self, gemm, state, paired):
        # On the second pass give OOB columns exp2(0 - inf) = 0 for the sum.
        k = super().fn_prepare(gemm, state, paired)
        self._mask_tail(state, k, math.inf)
        return k

    @cute.jit
    def stat_value(self, total, group_cols):
        k = total * Float32(LOG2E)
        if const_expr(self.round_to_int):
            k = cute.math.roundeven(k)
        return k


def _max_prepass(acc):
    return {"max_log2": acc}


_max_log2_op = MaxLog2("max_log2")


@gemm_epilogue(
    ops={"max_log2": _max_log2_op},
    prepass=_max_prepass,
    prepass_outs=("max_log2",),
    reduces={"sum_exp": ColVecReduce("sum_exp")},
    # One finalized k per (row, n-tile), including a partial last tile.
    extra_ops=(_max_log2_op.out("max_log2_out"),),
)
def scaled_exp_epi(acc, max_log2):
    # sum_exp folds e (POST-exp); max_log2 is the finalized k from the
    # phase-1 prepass (PRE-exp, log2 units), written out via max_log2_out.
    e = pexp2(acc * LOG2E - max_log2)
    return {"D": e, "sum_exp": e}


def _make_target_epi(*, exclude_target, check_oob=True):
    # Gather the raw fp32 target logit from the same accumulator used for E.
    stats = MaxLog2("max_log2", check_oob=check_oob)
    target = ColVecLoad("target")
    reduce = (
        ColVecReduceExclude("sum_exp", idx_op=target) if exclude_target else ColVecReduce("sum_exp")
    )

    @gemm_epilogue(
        ops={"max_log2": stats},
        prepass=_max_prepass,
        prepass_outs=("max_log2",),
        reduces={"sum_exp": reduce},
        outs={"target_logit": ColVecSelect("target_logit", idx_op=target)},
        extra_ops=(stats.out("max_log2_out"), target),
    )
    def scaled_exp_target_epi(acc, max_log2):
        e = pexp2(acc * LOG2E - max_log2)
        return {"D": e, "sum_exp": e, "target_logit": acc}

    return scaled_exp_target_epi


# The general-purpose sum includes every column. LCE training separates the
# target mass (a) from the non-target mass (b). When p_y is near 1, a + b can
# round to a, so L - z_y and p_y - 1 can both vanish. Keeping b lets us use
# log1p(b / a) and -b / (a + b) instead. Only sum_exp differs, not E.
scaled_exp_target_epi = _make_target_epi(exclude_target=False)
scaled_exp_nontarget_epi = _make_target_epi(exclude_target=True)
# Avoid carrying both tail masks through the register-heavy H100 epilogue
# when the caller can prove every tile is full.
scaled_exp_nontarget_full_epi = _make_target_epi(exclude_target=True, check_oob=False)
