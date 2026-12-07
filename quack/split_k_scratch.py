# Copyright (c) 2026, QuACK team.
# PDL-chained zero-fill of the per-call split-K scratch (semaphore flags, and the PARALLEL
# workspace). A torch zero_() between two GEMMs (a fill kernel or a memset) is a non-PDL node:
# the next GEMM can only launch once it finishes, and it only starts once the previous GEMM
# has fully drained, so the GEMMs' programmatic overlap is lost. This kernel joins the PDL chain
# instead: it releases its dependents immediately (the next GEMM launches and runs its
# prologue under the previous GEMM's tail), then waits for its own prerequisite grid before
# storing anything — the caching allocator may hand back memory the previous GEMM is still
# using — and the next GEMM's griddepcontrol.wait (which precedes all of its gmem accesses)
# then covers both the zeroing and, transitively, the previous GEMM.

from typing import Optional

import cuda.bindings.driver as cuda

import cutlass.cute as cute
from cutlass import Int32, const_expr

import torch

from quack.cache import jit_cache
from quack.compile_utils import make_fake_tensor as fake_tensor


class ZeroSplitKScratch:
    """Zero a flat Int32 semaphore array and, optionally, a flat workspace (as Int32 bits,
    length divisible by 4: zeroed in 16-byte vectors). One element / vector per thread."""

    num_threads = 256

    @cute.jit
    def __call__(self, mSem: cute.Tensor, mWs: Optional[cute.Tensor], stream: cuda.CUstream):
        if const_expr(mWs is None):
            num_items = cute.size(mSem)
        else:
            # The workspace has at least one 16-byte vector per tile, so it covers mSem.
            num_items = cute.size(mWs) // 4
        self.kernel(mSem, mWs).launch(
            grid=[cute.ceil_div(num_items, self.num_threads), 1, 1],
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, mSem: cute.Tensor, mWs: Optional[cute.Tensor]):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        i = bidx * self.num_threads + tidx
        if i < cute.size(mSem):
            mSem[i] = Int32(0)
        if const_expr(mWs is not None):
            mWs_v = cute.make_tensor(
                mWs.iterator, cute.make_layout((cute.size(mWs) // 4, 4), stride=(4, 1))
            )
            if i < cute.size(mWs_v, mode=[0]):
                zero = cute.make_rmem_tensor((4,), Int32)
                zero.fill(0)
                cute.autovec_copy(zero, mWs_v[i, None])


@jit_cache
def _compile_zero_split_k_scratch(has_ws: bool):
    sem_cute = fake_tensor(Int32, (cute.sym_int(),), leading_dim=0)
    ws_cute = (
        fake_tensor(Int32, (cute.sym_int(divisibility=4),), divisibility=4, leading_dim=0)
        if has_ws
        else None
    )
    return cute.compile(
        ZeroSplitKScratch(),
        sem_cute,
        ws_cute,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _flat(t: torch.Tensor) -> torch.Tensor:
    # The scratch is allocated dense (in kernel stride order), so a flat view covers it.
    return t.as_strided((t.numel(),), (1,))


def zero_split_k_scratch(sem: torch.Tensor, ws: Optional[torch.Tensor] = None) -> None:
    """Zero the split-K semaphore (and the workspace, if given) on the current stream."""
    _compile_zero_split_k_scratch(ws is not None)(
        _flat(sem), _flat(ws).view(torch.int32) if ws is not None else None
    )
