#!/usr/bin/env python3
"""MXFP8 GEMM + reduce-scatter + residual and RMSNorm statistic, fused in one kernel (tensor parallelism).

Each rank holds a K shard of A and B in mxfp8; every rank ends with its M slab of
D = (sum over ranks of A @ B.T + C) * weight and the slab's rstd. Blackwell (SM100).

    torchrun --nproc_per_node=8 examples/example_gemm_reduce_scatter.py
"""

import os

import torch
import torch.distributed as dist

from quack.blockscaled.operand import BlockScaledOperand
from quack.distributed import ReduceScatterRunner
from quack.epilogue.library import sq_reduce_mod
from quack.rms_final_reduce import rms_final_reduce

M, N, K_LOCAL = 4096, 2048, 2048
TILE_M, TILE_N = 128, 256
FORMAT = "mxfp8_e4m3"


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    slab = M // world

    torch.manual_seed(rank)
    A = BlockScaledOperand.quantize(torch.randn(M, K_LOCAL, device=device) / 8, FORMAT)
    B = BlockScaledOperand.quantize(torch.randn(N, K_LOCAL, device=device) / 8, FORMAT)
    C = torch.randn(slab, N, device=device, dtype=torch.bfloat16)  # this rank's residual slab
    torch.manual_seed(0)
    weight = torch.randn(N, device=device)  # the norm weight, the same on every rank

    # The runner owns the symmetric buffers; the GEMM takes the operator and its arguments.
    rs = ReduceScatterRunner(M, N, torch.bfloat16, TILE_M, TILE_N)
    sq_sums = torch.zeros(slab, N // TILE_N, device=device)  # per-tile squared sums of each row
    sq_reduce_mod(has_c=True, has_rowvec=True, has_aux=False).gemm(
        A.qdata,
        B.qdata,
        rs.d,
        C,
        epi_args={"mRowVecBroadcast": weight, "mColVecReduce": sq_sums},
        tile_M=TILE_M,
        tile_N=TILE_N,
        cluster_M=1,
        cluster_N=1,
        SFA=A.scale,
        SFB=B.scale,
        bs_format_a=FORMAT,
        bs_format_b=FORMAT,
        dist_op=rs.op,
        dist_op_args=rs.prepare(),
    )
    rstd = rms_final_reduce(sq_sums, scale=1.0 / N)

    # Verify correctness against torch + NCCL on the dequantized operands.
    ref = torch.empty(slab, N, device=device)
    dist.reduce_scatter_single(ref, A.dequantize(torch.float32) @ B.dequantize(torch.float32).T)
    ref += C.float()
    err_d = (rs.d.float() - ref * weight).abs().max().item()
    err_rstd = (rstd - torch.rsqrt(ref.square().mean(-1) + 1e-6)).abs().max().item()
    print(f"rank {rank}: max error D {err_d:.4f}, rstd {err_rstd:.4f}")
    dist.barrier()


if __name__ == "__main__":
    main()
