"""Time the varlen-M GEMM on shapes that stress the CLC padding drain.

The cases vary what sets the cost of the drain (cancel_pending_tail in quack/tile_scheduler.py):
the number of sequences, their length relative to a cluster's M block, the clusters along N, and
the compute time of a tile (K). The tile and cluster are fixed, so padding counts are comparable.

    python benchmarks/benchmark_clc_varlen_drain.py --warmup 50 --rep 500
"""

import argparse
from dataclasses import dataclass

import torch
from triton.testing import do_bench

from quack.epilogue.library import linear
from quack.gemm_config import GemmConfig

# A tile spans the 2 CTAs of a cluster, so a cluster covers TILE_M rows
TILE_M, TILE_N = 128, 256


@dataclass(frozen=True)
class Case:
    L: int
    seqlen: int
    N: int
    K: int
    gather: bool = False
    tma_gather: bool = False


CASES = {
    "note_exact": Case(256, 128, 2048, 512),  # the shape cited in cancel_pending_tail
    "tail_anchor": Case(256, 128, 1024, 1024),  # same padding, longer K and narrower N
    "tail_gather": Case(256, 128, 1024, 1024, gather=True),
    "tail_tma": Case(256, 128, 1024, 1024, gather=True, tma_gather=True),
    "two_mtiles": Case(256, 256, 1024, 1024),  # more real work, 33% padding
    "no_padding": Case(256, 1, 1024, 1024),  # as many real clusters as tail_anchor
    "small_l": Case(16, 128, 1024, 1024),  # few pending clusters: the drain's fixed overhead
    "small_n": Case(256, 128, 256, 1024),  # one N tile instead of four
    "compute_heavy": Case(256, 128, 1024, 8192),
    "ci_regression": Case(5, 8192, 2048, 8192),  # the July 2026 corruption; little padding
}


def run_case(name: str, case: Case, warmup: int, rep: int) -> None:
    L, seqlen, N, K = case.L, case.seqlen, case.N, case.K
    M = L * seqlen
    cu_seqlens = torch.arange(0, M + 1, seqlen, dtype=torch.int32, device="cuda")
    A = torch.empty(M, K, dtype=torch.bfloat16, device="cuda")
    B = torch.empty(L, K, N, dtype=torch.bfloat16, device="cuda")
    D = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    kwargs = dict(out={"D": D}, cu_seqlens_m=cu_seqlens)
    if case.gather:
        kwargs["A_idx"] = torch.arange(M, dtype=torch.int32, device="cuda")
    config = GemmConfig(
        tile_m=TILE_M,
        tile_n=TILE_N,
        cluster_m=2,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=True,
        use_tma_gather=case.tma_gather,
        device_capacity=10,
    )
    plan = linear.plan(A, B, config=config, **kwargs)
    us = do_bench(lambda: plan.run(A, B, **kwargs), warmup=warmup, rep=rep) * 1e3
    clusters_n = -(-N // TILE_N)
    real = L * -(-seqlen // TILE_M) * clusters_n
    grid = (M + L * (TILE_M - 1)) // TILE_M * clusters_n
    print(
        f"{name:14s} {L=:3d} {seqlen=:4d} {N=:4d} {K=:4d} {real=:5d} {grid=:5d} "
        f"padding={1 - real / grid:5.1%} {us:8.2f} us",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    print(f"{torch.cuda.get_device_name()}, tile {TILE_M}x{TILE_N}, cluster 2x1")
    for name in args.cases:
        run_case(name, CASES[name], args.warmup, args.rep)


if __name__ == "__main__":
    main()
