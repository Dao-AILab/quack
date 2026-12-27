# Copyright (c) 2025, Tri Dao.

"""Tests for NamedTuple-based arguments with TVM-FFI compilation."""

import warnings
from typing import NamedTuple, Optional

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import const_expr

from quack.compile_utils import make_fake_tensor as fake_tensor
from quack.cute_dsl_utils import mlir_namedtuple
from quack.varlen_utils import VarlenArguments


@cute.kernel
def _copy_if_present(mOut: cute.Tensor, mSrc: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < mOut.shape[0]:
        mOut[tidx] = mSrc[tidx]


@cute.jit
def copy_from_varlen(mOut: cute.Tensor, args: VarlenArguments):
    if const_expr(args.mCuSeqlensM is not None):
        _copy_if_present(mOut, args.mCuSeqlensM).launch(grid=(1, 1, 1), block=(128, 1, 1))


def _compile_copy_from_varlen():
    n = cute.sym_int()
    out_fake = fake_tensor(cute.Int32, (n,), divisibility=1)
    cu_seqlens_fake = fake_tensor(cute.Int32, (n,), divisibility=1)
    varlen_args = VarlenArguments(mCuSeqlensM=cu_seqlens_fake)
    return cute.compile(copy_from_varlen, out_fake, varlen_args, options="--enable-tvm-ffi")


@pytest.mark.parametrize("N", [8, 32, 64])
def test_varlen_namedtuple_tvm_ffi(N):
    """Compile a kernel taking VarlenArguments (NamedTuple) via TVM-FFI and run it."""
    compiled_fn = _compile_copy_from_varlen()
    cu_seqlens = torch.arange(N, dtype=torch.int32, device="cuda")
    out = torch.zeros(N, dtype=torch.int32, device="cuda")
    compiled_fn(out, VarlenArguments(mCuSeqlensM=cu_seqlens))
    torch.testing.assert_close(out, cu_seqlens)


@cute.kernel
def _mask_to_int(mOut: cute.Tensor, mMask: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < mOut.shape[0]:
        mOut[tidx] = 1 if mMask[tidx] else 0


@cute.jit
def mask_to_int(mOut: cute.Tensor, mMask: cute.Tensor):
    assert mMask.element_type == cutlass.Boolean
    _mask_to_int(mOut, mMask).launch(grid=(1, 1, 1), block=(128, 1, 1))


def test_boolean_fake_tensor_tvm_ffi():
    """Boolean fake tensors compile (regression: Boolean.width == 1 bit made
    assumed_align = divisibility * width // 8 == 0) and run with real bool tensors."""
    n = cute.sym_int()
    out_fake = fake_tensor(cute.Int32, (n,), divisibility=4)
    mask_fake = fake_tensor(cutlass.Boolean, (n,), divisibility=4)
    compiled = cute.compile(mask_to_int, out_fake, mask_fake, options="--enable-tvm-ffi")

    torch.manual_seed(0)
    mask = torch.rand(64, device="cuda") > 0.5
    out = torch.empty(64, dtype=torch.int32, device="cuda")
    compiled(out, mask)
    torch.testing.assert_close(out, mask.to(torch.int32))


def test_sub_byte_fake_tensor_alignment():
    """Sub-byte dtypes divide down to bytes (int4 div=32 -> 16B) and floor to
    at least 1: bool never claims more than the always-safe 1 byte, since
    callers pick divisibility for wide dtypes' vectorization and a sliced bool
    mask can sit at any byte offset."""
    n = cute.sym_int()
    assert fake_tensor(cutlass.Int4, (n,), divisibility=32)._assumed_align == 16
    assert fake_tensor(cutlass.Float4E2M1FN, (n,), divisibility=32)._assumed_align == 16
    assert fake_tensor(cutlass.Boolean, (n,), divisibility=4)._assumed_align == 1
    assert fake_tensor(cutlass.Boolean, (n,), divisibility=1)._assumed_align == 1


@cute.kernel
def _double(mOut: cute.Tensor, mA: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < mOut.shape[0]:
        mOut[tidx] = mA[tidx] * 2


@mlir_namedtuple
class MyArgs(NamedTuple):
    mOut: cute.Tensor
    mA: cute.Tensor
    mUnused: Optional[cute.Tensor] = None


@cute.jit
def apply_tuple_annotated(args: tuple):
    """Like a GEMM's ``epilogue_args: tuple``: each mod mints its own NamedTuple class, so
    the annotation can't name it and the DSL converts the fields from their values."""
    assert args.mUnused is None
    _double(args.mOut, args.mA).launch(grid=(1, 1, 1), block=(128, 1, 1))


def test_namedtuple_under_tuple_annotation():
    n = cute.sym_int()
    fakes = MyArgs(*(fake_tensor(cute.Float32, (n,), divisibility=1) for _ in range(2)))
    compiled = cute.compile(apply_tuple_annotated, fakes, options="--enable-tvm-ffi")

    a = torch.randn(32, dtype=torch.float32, device="cuda")
    out = torch.zeros(32, dtype=torch.float32, device="cuda")
    compiled(MyArgs(mOut=out, mA=a))
    torch.testing.assert_close(out, a * 2)


@cute.jit
def launch_without_args(mOut: cute.Tensor, mA: cute.Tensor, args: VarlenArguments):
    assert args == VarlenArguments()
    _double(mOut, mA).launch(grid=(1, 1, 1), block=(128, 1, 1))


def test_all_none_namedtuple_does_not_warn():
    """CuTe-DSL warns about an undecorated one, e.g. a plain GEMM's EpilogueArguments."""
    n = cute.sym_int()
    fakes = [fake_tensor(cute.Float32, (n,), divisibility=1) for _ in range(2)]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*cannot be converted to a JitArgument")
        compiled = cute.compile(
            launch_without_args, *fakes, VarlenArguments(), options="--enable-tvm-ffi"
        )
    a = torch.randn(32, dtype=torch.float32, device="cuda")
    out = torch.zeros(32, dtype=torch.float32, device="cuda")
    compiled(out, a, VarlenArguments())
    torch.testing.assert_close(out, a * 2)


def test_namedtuple_rejects_constexpr():
    """The DSL's converter would make it a run-time argument of a kernel compiled without
    one ("incorrect number of operands"); say so where the class is defined."""
    with pytest.raises(TypeError, match="Bad.op: .* cannot be Constexpr"):

        @mlir_namedtuple
        class Bad(NamedTuple):
            mA: cute.Tensor
            op: "cutlass.Constexpr[int]" = 0  # a string, as under PEP 563
