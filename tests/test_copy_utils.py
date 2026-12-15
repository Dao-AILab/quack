# Copyright (c) 2025-2026, QuACK team.

import re

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import LoadCacheMode, StoreCacheMode
from cutlass.cute.runtime import from_dlpack
import pytest
import torch

from quack import copy_utils


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize(
    "elems,max_copy_bits,expected_bits", [(8, 64, 64), (8, 256, 256), (12, 256, 128)]
)
def test_vector_copy(rank, elems, max_copy_bits, expected_bits):
    # Each thread owns the entire vector even when it takes multiple atoms to copy it.
    if torch.cuda.get_device_capability()[0] < 10:
        expected_bits = min(expected_bits, 128)

    @cute.kernel
    def kernel(x: cute.Tensor, y: cute.Tensor):
        tidx = cute.arch.thread_idx()[0]
        if cutlass.const_expr(rank == 1):
            thr, src = copy_utils.vectorized_thread_partition(
                x, tidx, 32, elems, is_source=True, max_copy_bits=max_copy_bits
            )
        else:
            thr = copy_utils.tiled_copy_2d(
                x.element_type, 8, 32, elems, max_copy_bits=max_copy_bits
            ).get_slice(tidx)
            src = thr.partition_S(x)
        assert src.shape[0][0] * x.element_type.width == expected_bits
        frag = cute.make_rmem_tensor_like(src)
        cute.copy(thr, src, frag)
        copy_utils.copy(frag, thr.partition_D(y), max_copy_bits=max_copy_bits)

    @cute.jit
    def launch(x: cute.Tensor, y: cute.Tensor):
        kernel(x, y).launch(grid=(1, 1, 1), block=(32, 1, 1))

    shape = (32 * elems,) if rank == 1 else (4, 8 * elems)
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    args = [from_dlpack(t, assumed_align=32) for t in (x, y)]
    compiled = cute.compile(launch, *args, options="--keep-ptx")
    compiled(*args)
    torch.testing.assert_close(y, x, rtol=0, atol=0)
    if expected_bits == 256:
        for op in ("ld", "st"):
            assert re.search(rf"{op}\.global.*\.v(?:4\.\w64|8\.\w32)", compiled.__ptx__)


@pytest.mark.parametrize("flat,max_bits", [(False, 256), (True, 256), (True, 128)])
def test_streaming_copy(flat, max_bits):
    @cute.kernel
    def kernel(x: cute.Tensor, y: cute.Tensor):
        tidx = cute.arch.thread_idx()[0]
        if cutlass.const_expr(flat):
            src = cute.local_tile(x, (8,), (tidx,))
            dst = cute.local_tile(y, (8,), (tidx,))
            frag = cute.make_rmem_tensor_like(src)
            copy_utils.copy(src, frag, max_copy_bits=max_bits, cache_mode=LoadCacheMode.STREAMING)
        else:
            thr, src = copy_utils.vectorized_thread_partition(
                x,
                tidx,
                32,
                8,
                is_source=True,
                max_copy_bits=256,
                cache_mode=LoadCacheMode.STREAMING,
            )
            dst = thr.partition_D(y)
            frag = cute.make_rmem_tensor_like(src)
            cute.copy(thr, src, frag)
        copy_utils.copy(frag, dst, max_copy_bits=max_bits, cache_mode=StoreCacheMode.STREAMING)

    @cute.jit
    def launch(x: cute.Tensor, y: cute.Tensor):
        kernel(x, y).launch(grid=(1, 1, 1), block=(32, 1, 1))

    x = torch.randn(256, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    args = [from_dlpack(t, assumed_align=32) for t in (x, y)]
    compiled = cute.compile(launch, *args, options="--keep-ptx")
    compiled(*args)
    torch.testing.assert_close(y, x, rtol=0, atol=0)
    for op in ("ld", "st"):
        assert f"{op}.global.cs." in compiled.__ptx__


def test_narrow_predicated_store():
    # Each predicate covers an entire 8-float vector, not one 128-bit chunk.
    @cute.kernel
    def kernel(x: cute.Tensor, y: cute.Tensor):
        tidx = cute.arch.thread_idx()[0]
        thr, src = copy_utils.vectorized_thread_partition(
            x, tidx, 32, 8, is_source=True, max_copy_bits=256
        )
        frag = cute.make_rmem_tensor_like(src)
        cute.copy(thr, src, frag)
        pred = cute.make_rmem_tensor((src.shape[0][1], 2), cutlass.Boolean)
        for i in cutlass.range_constexpr(src.shape[0][1]):
            pred[i, 0] = tidx < 16
            pred[i, 1] = tidx >= 16
        copy_utils.copy(frag, thr.partition_D(y), max_copy_bits=128, pred=pred)

    @cute.jit
    def launch(x: cute.Tensor, y: cute.Tensor):
        kernel(x, y).launch(grid=(1, 1, 1), block=(32, 1, 1))

    x = torch.randn(512, device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)
    launch(from_dlpack(x, assumed_align=32), from_dlpack(y, assumed_align=32))
    expected = x.clone()
    expected[128:384] = 0
    torch.testing.assert_close(y, expected, rtol=0, atol=0)


@pytest.mark.parametrize("wide_partition", [False, True])
def test_async_copy_caps_at_128_bits(wide_partition):
    @cute.kernel
    def kernel(x: cute.Tensor, y: cute.Tensor):
        tidx = cute.arch.thread_idx()[0]
        smem = cutlass.memory.SmemAllocator().allocate_tensor(
            x.element_type, x.layout, byte_alignment=16
        )
        thr = copy_utils.tiled_copy_1d(
            x.element_type, 32, 16, is_async=not wide_partition, max_copy_bits=256
        ).get_slice(tidx)
        src, dst = thr.partition_S(x), thr.partition_D(smem)
        if cutlass.const_expr(wide_partition):
            copy_utils.copy(src, dst, is_async=True, max_copy_bits=256)
        else:
            assert src.shape[0][0] * x.element_type.width == 128
            cute.copy(thr, src, dst)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        copy_utils.copy(dst, thr.partition_D(y), max_copy_bits=256)

    @cute.jit
    def launch(x: cute.Tensor, y: cute.Tensor):
        kernel(x, y).launch(grid=(1, 1, 1), block=(32, 1, 1))

    x = torch.randn(512, device="cuda", dtype=torch.bfloat16)
    y = torch.full_like(x, float("nan"))
    launch(from_dlpack(x, assumed_align=32), from_dlpack(y, assumed_align=32))
    torch.testing.assert_close(y, x, rtol=0, atol=0)
