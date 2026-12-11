# Copyright (c) 2025, Tri Dao.

"""Tests for NamedTuple-based arguments with TVM-FFI compilation."""

import inspect
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import const_expr

import quack.cache

# Ensure the Constexpr converter patch is loaded.
import quack.cute_dsl_utils  # noqa: F401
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


def test_varlen_construction():
    """Smoke test that VarlenArguments NamedTuple has the right interface."""
    # Default construction (all None)
    args = VarlenArguments()
    assert args.mCuSeqlensM is None
    assert args.mCuSeqlensK is None
    assert args.mCuSeqlensN is None
    assert args.mAIdx is None
    assert hasattr(args, "_fields")
    assert args._fields == ("mCuSeqlensM", "mCuSeqlensK", "mCuSeqlensN", "mAIdx")

    # Keyword construction
    t = torch.zeros(4, dtype=torch.int32, device="cuda")
    args2 = VarlenArguments(mCuSeqlensM=t, mCuSeqlensK=None, mAIdx=t)
    assert args2.mCuSeqlensM is t
    assert args2.mCuSeqlensK is None
    assert args2.mAIdx is t


class MyEnum(IntEnum):
    ADD = 0
    MUL = 1


@mlir_namedtuple
class MyArgs(NamedTuple):
    mOut: cute.Tensor
    mA: cute.Tensor
    op: cutlass.Constexpr[int] = 0


@cute.kernel
def _apply_op_add(mOut: cute.Tensor, mA: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < mOut.shape[0]:
        mOut[tidx] = mA[tidx] + 1


@cute.kernel
def _apply_op_mul(mOut: cute.Tensor, mA: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < mOut.shape[0]:
        mOut[tidx] = mA[tidx] * 2


@cute.jit
def apply_op(args: MyArgs):
    if const_expr(args.op == MyEnum.ADD):
        _apply_op_add(args.mOut, args.mA).launch(grid=(1, 1, 1), block=(128, 1, 1))
    else:
        _apply_op_mul(args.mOut, args.mA).launch(grid=(1, 1, 1), block=(128, 1, 1))


@cute.jit
def apply_op_tuple_annotated(args: tuple):
    """Like a GEMM's ``epilogue_args: tuple``: the NamedTuple class is not in
    the annotation, so the converter patch must read the field annotations
    off the value."""
    if const_expr(args.op == MyEnum.ADD):
        _apply_op_add(args.mOut, args.mA).launch(grid=(1, 1, 1), block=(128, 1, 1))
    else:
        _apply_op_mul(args.mOut, args.mA).launch(grid=(1, 1, 1), block=(128, 1, 1))


@pytest.mark.parametrize("fn", [apply_op, apply_op_tuple_annotated])
@pytest.mark.parametrize("op", [MyEnum.ADD, MyEnum.MUL])
def test_constexpr_in_namedtuple(op, fn):
    """Constexpr fields are baked in at compile time, passed as None at call time."""
    n = cute.sym_int()
    out_fake = fake_tensor(cute.Float32, (n,), divisibility=1)
    a_fake = fake_tensor(cute.Float32, (n,), divisibility=1)

    compiled = cute.compile(
        fn,
        MyArgs(mOut=out_fake, mA=a_fake, op=int(op)),
        options="--enable-tvm-ffi",
    )

    a = torch.arange(32, dtype=torch.float32, device="cuda")  # a + 1 != a * 2
    out = torch.zeros(32, dtype=torch.float32, device="cuda")
    # At call time, constexpr fields must be None (baked into compiled fn)
    compiled(MyArgs(mOut=out, mA=a, op=None))

    expected = (a + 1) if op == MyEnum.ADD else (a * 2)
    torch.testing.assert_close(out, expected)


@dataclass
class MyDataclassArgs:
    mOut: cute.Tensor
    mA: cute.Tensor
    op: cutlass.Constexpr[int] = 0


@cute.jit
def apply_op_dataclass(args: MyDataclassArgs):
    if const_expr(args.op == MyEnum.ADD):
        _apply_op_add(args.mOut, args.mA).launch(grid=(1, 1, 1), block=(128, 1, 1))
    else:
        _apply_op_mul(args.mOut, args.mA).launch(grid=(1, 1, 1), block=(128, 1, 1))


@pytest.mark.parametrize("op", [MyEnum.ADD, MyEnum.MUL])
def test_constexpr_in_dataclass(op):
    """Dataclass args are the converter's own: it converts each field with
    is_constexpr=..., recursing through the patched function, and a
    Constexpr field keeps its value at call time (checked against the baked
    one). The patch used to take no keyword arguments, so a dataclass
    argument with fields failed to compile with a TypeError."""
    n = cute.sym_int()
    out_fake = fake_tensor(cute.Float32, (n,), divisibility=1)
    a_fake = fake_tensor(cute.Float32, (n,), divisibility=1)
    compiled = cute.compile(
        apply_op_dataclass,
        MyDataclassArgs(mOut=out_fake, mA=a_fake, op=int(op)),
        options="--enable-tvm-ffi",
    )

    a = torch.randn(32, dtype=torch.float32, device="cuda")
    out = torch.zeros(32, dtype=torch.float32, device="cuda")
    compiled(MyDataclassArgs(mOut=out, mA=a, op=int(op)))

    expected = (a + 1) if op == MyEnum.ADD else (a * 2)
    torch.testing.assert_close(out, expected)


def test_converter_patch_forwards_keywords():
    """The converter's keyword-only arguments reach it through the patch.
    It passes ``adapted=`` (4.9+) only to a function whose own signature
    takes it, so the patch must take ``**kwargs``."""
    from cutlass.base_dsl.tvm_ffi_builder import spec
    from cutlass.cute import _tvm_ffi_args_spec_converter as cv

    from quack.cute_dsl_utils import _original_convert_single_arg

    assert cv._convert_single_arg is not _original_convert_single_arg
    ctx = cv.ConverterContext()
    # A dataclass's Constexpr field: the converter's literal, checked at call time.
    param = cv._convert_single_arg(3, "x", cutlass.Constexpr[int], ctx, is_constexpr=True)
    assert isinstance(param, spec.ConstInt) and param.value == 3
    # A NamedTuple's Constexpr field: no runtime argument, None at call time.
    param = cv._convert_single_arg(3, "x", cutlass.Constexpr[int], ctx)
    assert isinstance(param, spec.ConstNone)
    if "adapted" in inspect.signature(_original_convert_single_arg).parameters:
        # The converter's own test for whether it may pass adapted= (4.9+).
        assert cv._accepts_adapted_keyword(cv._convert_single_arg)
        # An unsupported value the DSL adapted: converted as the adapted value.
        param = cv._convert_single_arg(object(), "x", None, ctx, adapted=cutlass.Int32(3))
        assert isinstance(param, spec.Var) and str(param.dtype) == "int32"
