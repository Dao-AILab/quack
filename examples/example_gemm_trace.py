#!/usr/bin/env python3
"""Trace an SM90 GEMM kernel.

Run with IKET:
    python -m iket.cli.main --output-dir /tmp/quack_gemm_iket --clobber \
        --context-buffer-size 512M profile --postprocess all --keep \
        --max-ts-cnt-per-warp 8192 -- \
        env PYTHONPATH=. python examples/example_gemm_trace.py
"""

import torch

from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm

M, N, K = 4096, 4096, 4096
TILE_M, TILE_N = 128, 192
CLUSTER_M, CLUSTER_N = 2, 1


def main():
    A = torch.randn(1, M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(1, N, K, device="cuda", dtype=torch.float16)
    D = torch.empty(1, M, N, device="cuda", dtype=torch.float16)

    config = GemmConfig(
        tile_m=TILE_M,
        tile_n=TILE_N,
        cluster_m=CLUSTER_M,
        cluster_n=CLUSTER_N,
        pingpong=True,
        is_dynamic_persistent=False,
    )
    gemm(A, B.mT, out=D, config=config)

    # Verify correctness.
    ref = A[0] @ B[0].T
    print(f"max error: {(D[0] - ref).abs().max().item():.4f}")
    print("collect traces with iket.cli profile.")


if __name__ == "__main__":
    main()
