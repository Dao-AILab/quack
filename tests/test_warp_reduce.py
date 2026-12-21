# Copyright (c) 2026, Tri Dao.
"""Edge-case tests for warp_reduce (REDUX / CREDUX and sub-warp butterfly)."""

import math
import operator
import struct

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32

from quack.reduce import warp_reduce


def _f32_from_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]


_POS_QNAN = _f32_from_bits(0x7FC00000)
_NEG_QNAN = _f32_from_bits(0xFFC00000)
_SUBNORM = _f32_from_bits(0x00000001)

_CASES = [
    ("mixed_pos_nan", [_POS_QNAN] + [-5.0, -2.0, 1.0, 3.5] + [-1.0] * 27),
    ("mixed_neg_nan", [_NEG_QNAN] + [-5.0, -2.0, 1.0, 3.5] + [-1.0] * 27),
    ("mixed_nan_zero", [_POS_QNAN, _NEG_QNAN] + [0.0] * 30),
    ("mixed_nan_ninf", [_POS_QNAN, _NEG_QNAN] + [-math.inf] * 30),
    ("mixed_nan_pinf", [_POS_QNAN, _NEG_QNAN] + [math.inf] * 30),
    ("all_pos_nan", [_POS_QNAN] * 32),
    ("all_neg_nan", [_NEG_QNAN] * 32),
    ("all_mixed_nan", [_POS_QNAN, _NEG_QNAN] * 16),
    ("neg_only", [-100.0 + i for i in range(32)]),
    ("signed_zeros", [-0.0] * 16 + [0.0] * 16),
    ("subnormals", [-_SUBNORM] * 16 + [_SUBNORM] * 16),
    ("half0_nan_half1_fin", [_POS_QNAN] * 16 + [-3.0] * 16),
    ("half0_fin_half1_nan", [-3.0] * 16 + [_NEG_QNAN] * 16),
]

_OP_MAP = {
    "max": max,
    "cutlass.max": cutlass.max,
    "fmax": cute.arch.fmax,
    "min": min,
    "cutlass.min": cutlass.min,
    "fmin": cute.arch.fmin,
}


def _ref_reduce(vals, is_max: bool, use_abs: bool, use_nan: bool) -> float:
    xs = [abs(v) if use_abs else v for v in vals]
    nans = [v for v in xs if math.isnan(v)]
    nums = [v for v in xs if not math.isnan(v)]
    if use_nan and nans:
        return float("nan")
    if not nums:
        return float("nan")
    return max(nums) if is_max else min(nums)


def _compile_warp_reduce(op_kind: str, g: int, use_abs: bool, use_nan: bool):
    op = _OP_MAP[op_kind]

    @cute.kernel
    def k(mIn: cute.Tensor, mOut: cute.Tensor):
        tid = cute.arch.thread_idx()[0]
        mOut[tid] = warp_reduce(
            mIn[tid], op, threads_in_group=g, dtype=Float32, abs=use_abs, nan=use_nan
        )

    @cute.jit
    def launch(mIn: cute.Tensor, mOut: cute.Tensor):
        k(mIn, mOut).launch(grid=[1, 1, 1], block=[32, 1, 1])

    inp = torch.zeros(32, dtype=torch.float32, device="cuda")
    out = torch.zeros(32, dtype=torch.float32, device="cuda")
    return cute.compile(launch, cute.runtime.from_dlpack(inp), cute.runtime.from_dlpack(out))


@pytest.mark.parametrize(
    "op_kind,use_abs",
    [
        ("max", False),
        ("cutlass.max", False),
        ("fmax", False),
        ("fmax", True),
        ("min", False),
        ("cutlass.min", False),
        ("fmin", False),
        ("fmin", True),
    ],
)
@pytest.mark.parametrize("g", [8, 16, 32])
@pytest.mark.parametrize("use_nan", [False, True])
def test_warp_reduce_f32_minmax_edge_cases(op_kind, use_abs, g, use_nan):
    is_max = "max" in op_kind
    compiled = _compile_warp_reduce(op_kind, g, use_abs, use_nan)
    inp = torch.empty(32, dtype=torch.float32, device="cuda")
    out = torch.empty(32, dtype=torch.float32, device="cuda")

    for cname, vals in _CASES:
        inp.copy_(torch.tensor(vals, dtype=torch.float32))
        compiled(cute.runtime.from_dlpack(inp), cute.runtime.from_dlpack(out))
        torch.cuda.synchronize()
        got = out.cpu().tolist()
        for seg in range(0, 32, g):
            exp = _ref_reduce(vals[seg : seg + g], is_max, use_abs, use_nan)
            for lane in range(seg, seg + g):
                gv = got[lane]
                if math.isnan(exp):
                    assert math.isnan(gv), f"{op_kind} g={g} abs={use_abs} nan={use_nan} {cname}"
                else:
                    assert not math.isnan(gv) and gv == exp, (
                        f"{op_kind} g={g} abs={use_abs} nan={use_nan} {cname}: exp {exp}, got {gv}"
                    )


@pytest.mark.parametrize("op_kind", ["add", "max", "min"])
@pytest.mark.parametrize("g", [8, 16, 32])
def test_warp_reduce_i32_edge_cases(op_kind, g):
    op = {"add": operator.add, "max": cutlass.max, "min": cutlass.min}[op_kind]

    @cute.kernel
    def k(mIn: cute.Tensor, mOut: cute.Tensor):
        tid = cute.arch.thread_idx()[0]
        mOut[tid] = warp_reduce(mIn[tid], op, threads_in_group=g, dtype=Int32)

    @cute.jit
    def launch(mIn: cute.Tensor, mOut: cute.Tensor):
        k(mIn, mOut).launch(grid=[1, 1, 1], block=[32, 1, 1])

    inp = torch.empty(32, dtype=torch.int32, device="cuda")
    out = torch.empty(32, dtype=torch.int32, device="cuda")
    compiled = cute.compile(launch, cute.runtime.from_dlpack(inp), cute.runtime.from_dlpack(out))

    i32_min, i32_max = -(1 << 31), (1 << 31) - 1
    cases = [
        ("range", [i - 16 for i in range(32)]),
        ("extremes", [i32_min] * 16 + [i32_max] * 16),
        ("mixed_extremes", [i32_min if i == 0 else (i32_max if i == 31 else i) for i in range(32)]),
    ]
    for cname, vals in cases:
        if op_kind == "add" and cname != "range":
            continue
        inp.copy_(torch.tensor(vals, dtype=torch.int32))
        compiled(cute.runtime.from_dlpack(inp), cute.runtime.from_dlpack(out))
        torch.cuda.synchronize()
        got = out.cpu().tolist()
        for seg in range(0, 32, g):
            seg_vals = vals[seg : seg + g]
            exp = (
                sum(seg_vals)
                if op_kind == "add"
                else (max(seg_vals) if op_kind == "max" else min(seg_vals))
            )
            for lane in range(seg, seg + g):
                assert got[lane] == exp, f"{op_kind} g={g} {cname}: exp {exp}, got {got[lane]}"
