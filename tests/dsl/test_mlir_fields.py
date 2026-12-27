# Copyright (c) 2026, Tri Dao.
"""MlirFieldsMixin and ParamsBase: Python objects carried through kernel and control-flow regions."""

from dataclasses import dataclass
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32
from cutlass._mlir import ir
from cutlass.cute.runtime import from_dlpack

from quack.cute_dsl_utils import MlirFieldsMixin, ParamsBase


class _Accumulator(MlirFieldsMixin):
    # `dtype` and `scale` aren't listed: they stay compile-time constants. `coords` holds
    # two values and `unused` none, so fields don't line up one to one with MLIR values.
    _mlir_fields = ("src", "unused", "coords", "total")

    def __init__(self, src, scale: int, dtype):
        self.src, self.unused = src, None
        self.coords = (Int32(0), Int32(0))
        self.total = Float32(0)
        self.scale, self.dtype = scale, dtype

    def add(self, i):
        assert type(self.scale) is int and self.dtype is Float32
        self.total += self.src[i].to(self.dtype) * self.scale
        self.coords = (self.coords[0] + 1, i)


@cute.kernel
def _kernel(acc, out: cute.Tensor, n: Int32):
    for i in cutlass.range(n):
        if i % 3 != 0:
            acc.add(i)
    if cute.arch.thread_idx()[0] == 0:
        out[0], out[1], out[2] = acc.total, Float32(acc.coords[0]), Float32(acc.coords[1])


@cute.jit
def _launch(src: cute.Tensor, out: cute.Tensor, n: Int32):
    _kernel(_Accumulator(src, 2, Float32), out, n).launch(grid=(1, 1, 1), block=(32, 1, 1))


def test_state_through_kernel_loop_and_branch():
    src = torch.randn(17, dtype=torch.float32, device="cuda")
    out = torch.zeros(3, dtype=torch.float32, device="cuda")
    _launch(from_dlpack(src), from_dlpack(out), 17)
    picked = [i for i in range(17) if i % 3 != 0]
    expected = torch.stack(
        [src[picked].sum() * 2, src.new_tensor(len(picked)), src.new_tensor(picked[-1])]
    )
    torch.testing.assert_close(out, expected)


@dataclass
class _Params(ParamsBase):
    src: cute.Tensor
    tile: tuple
    width: int
    dtype: type
    unused: Optional[cute.Tensor] = None


@cute.kernel
def _params_kernel(params: _Params, out: cute.Tensor, n: Int32):
    # Ints stay compile-time, also inside a tuple: SM90's epi tile shape sizes registers and
    # layouts. CuTe-DSL alone would make all three Int32 kernel arguments.
    assert all(type(x) is int for x in (*params.tile, params.width))
    assert params.dtype is Float32 and params.unused is None
    regs = cute.make_rmem_tensor(params.tile, params.dtype)
    regs.fill(0.0)
    for i in cutlass.range(n):
        if i % params.width == 0:
            regs[1, 2] += params.src[i]
    if cute.arch.thread_idx()[0] == 0:
        out[0] = regs[1, 2]


@cute.jit
def _launch_params(src: cute.Tensor, out: cute.Tensor, n: Int32):
    params = _Params(src, tile=(2, 3), width=4, dtype=Float32)
    _params_kernel(params, out, n).launch(grid=(1, 1, 1), block=(32, 1, 1))


def test_params_base_keeps_static_fields_static():
    src = torch.randn(17, dtype=torch.float32, device="cuda")
    out = torch.zeros(1, dtype=torch.float32, device="cuda")
    _launch_params(from_dlpack(src), from_dlpack(out), 17)
    torch.testing.assert_close(out[0], src[::4].sum())


@cute.kernel
def _local_state_kernel(src: cute.Tensor, out: cute.Tensor, n: Int32):
    acc = _Accumulator(src, 2, Float32)  # coords enter the loop as Python numbers
    for i in cutlass.range(n):
        acc.add(i)
    if cute.arch.thread_idx()[0] == 0:
        out[0], out[1] = acc.total, Float32(acc.coords[0])


@cute.jit
def _launch_local_state(src: cute.Tensor, out: cute.Tensor, n: Int32):
    _local_state_kernel(src, out, n).launch(grid=(1, 1, 1), block=(32, 1, 1))


def test_rebuild_emits_no_constants(monkeypatch):
    """Extracting an Int32 that holds a Python number emits a constant. Counting the values
    with a second extraction left an unused one behind in every region."""
    emitted = []
    rebuild = MlirFieldsMixin.__new_from_mlir_values__

    def recording_rebuild(self, values):
        ops = ir.InsertionPoint.current.block.operations
        before = len(ops)
        new = rebuild(self, values)
        emitted.append([op.name for op in list(ops)[before:]])
        return new

    monkeypatch.setattr(MlirFieldsMixin, "__new_from_mlir_values__", recording_rebuild)
    src = torch.randn(17, dtype=torch.float32, device="cuda")
    out = torch.zeros(2, dtype=torch.float32, device="cuda")
    _launch_local_state(from_dlpack(src), from_dlpack(out), 17)
    torch.testing.assert_close(out, torch.stack([src.sum() * 2, src.new_tensor(17.0)]))
    assert emitted and not any("arith.constant" in names for names in emitted), emitted
