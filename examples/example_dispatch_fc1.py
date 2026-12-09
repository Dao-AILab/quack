#!/usr/bin/env python3
"""NVFP4 MoE dispatch fused into the grouped FC1 GEMM with ReLU^2 (expert parallelism).

Each rank holds E_LOCAL experts and T_LOCAL tokens in nvfp4; the GEMM pulls the tokens routed to this
rank's experts (and their scales) from the peers while it computes. Blackwell (SM100).

    torchrun --nproc_per_node=8 examples/example_dispatch_fc1.py
"""

import os

import torch
import torch.distributed as dist

from quack.blockscaled.operand import BlockScaledOperand
from quack.blockscaled.quantize import nvfp4_per_tensor_scale, unpack_scale_blocked_to_2d
from quack.distributed import DispatchRunner
from quack.epilogue.library import linear_act_mod

H, I = 1024, 512
E_LOCAL, TOPK, T_LOCAL = 4, 2, 512
TILE_M, TILE_N = 256, 256
FORMAT = "nvfp4"


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)

    # The same tokens and routing on every rank (for the reference); each rank uses its own slice.
    torch.manual_seed(0)
    x_all = torch.randn(world * T_LOCAL, H, device=device)
    topk_all = torch.rand(world * T_LOCAL, world * E_LOCAL, device=device).topk(TOPK).indices.int()
    mine = slice(rank * T_LOCAL, (rank + 1) * T_LOCAL)
    torch.manual_seed(1 + rank)
    w = torch.randn(E_LOCAL, I, H, device=device) * 0.05  # this rank's experts

    # nvfp4: block scales travel with the rows, the per-tensor scales fold into the epilogue's alpha.
    pts_w = nvfp4_per_tensor_scale(w.abs().amax())
    pts_x = nvfp4_per_tensor_scale(x_all.abs().amax())
    W = BlockScaledOperand.quantize(w, FORMAT, per_tensor_scale=pts_w)
    X = BlockScaledOperand.quantize(x_all, FORMAT, per_tensor_scale=pts_x)
    x_sf = unpack_scale_blocked_to_2d(X.scale[None], world * T_LOCAL, H // X.format.sf_vec_size)[0]

    # The runner owns the symmetric buffers; prepare() publishes this rank's tokens and routes the call.
    max_rows = world * T_LOCAL * TOPK
    dispatch = DispatchRunner(T_LOCAL, TOPK, H, FORMAT, max_rows, TILE_N, E_LOCAL, ragged_dim="n")
    args = dispatch.prepare(X.qdata[mine], topk_all[mine], x_sf[mine])
    postact = torch.zeros(max_rows, I, device=device, dtype=torch.bfloat16)
    fc1 = linear_act_mod(
        "relu_sq", gated=False, has_c=False, has_rowvec=False, has_colvec=False, has_alpha=True
    )
    fc1.gemm(
        W.qdata,
        dispatch.rows,
        None,
        None,
        tile_M=TILE_M,
        tile_N=TILE_N,
        cluster_M=2,
        cluster_N=1,
        cu_seqlens_n=dispatch.cu,
        epi_args={"alpha": float(pts_w * pts_x), "mAuxOut": postact.T},
        SFA=W.scale,
        SFB=dispatch.sf_pool,
        bs_format_a=FORMAT,
        bs_format_b=FORMAT,
        dist_op=dispatch.op,
        dist_op_args=args,
    )

    # Verify correctness on the dequantized operands: each row's token is its slot // TOPK.
    cu = dispatch.cu.tolist()
    x_rows = X.dequantize(torch.float32)[dispatch.s_scatter[: cu[-1]].long() // TOPK]
    w_dq = W.dequantize(torch.float32)
    err = 0.0
    for e in range(E_LOCAL):
        rows = slice(cu[e], cu[e + 1])
        ref = (x_rows[rows] @ w_dq[e].T).relu().square()
        err = max(err, (postact[rows].float() - ref).abs().max().item())
    print(f"rank {rank}: {cu[-1]} routed rows, max error {err:.4f}")
    dist.barrier()


if __name__ == "__main__":
    main()
