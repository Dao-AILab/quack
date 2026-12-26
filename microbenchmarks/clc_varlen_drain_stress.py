"""Does the varlen GEMM's tail drain ever lose a tile? Production kernels, unmodified.

Heavily padded varlen-M batches, launched back to back, with cluster shapes that have a fallback.
A tile that is never computed keeps the NaN it was filled with. The July 2026 corruption needed a
co-tenant process and queued launches (AI/clc_spurious_invalid_investigation.md), so also run it
with --contend. microbenchmarks/clc_try_cancel.py tests the hardware behavior behind it.

    python microbenchmarks/clc_varlen_drain_stress.py [--contend] [--seconds 60]
"""

import argparse
import sys
import time

import torch
from clc_try_cancel import co_tenant

from quack.epilogue.library import linear
from quack.gemm_config import GemmConfig

CASES = ((256, 300, 1024, 128), (700, 40, 512, 64), (64, 2000, 1024, 512))  # L, max len, N/cn, K


def make_case(L, max_len, N, K, cluster, depth, gen):
    lens = torch.randint(1, max_len, (L,), generator=gen)
    cu = torch.cat([torch.zeros(1, dtype=torch.int64), lens.cumsum(0)]).to(torch.int32).cuda()
    M = int(cu[-1])
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(L, K, N, device="cuda", dtype=torch.bfloat16)
    outs = [torch.empty(M, N, device="cuda", dtype=torch.bfloat16) for _ in range(depth)]
    config = GemmConfig(
        tile_m=256,
        tile_n=256,
        cluster_m=cluster[0],
        cluster_n=cluster[1],
        pingpong=False,
        is_dynamic_persistent=True,
        device_capacity=10,
    )
    plan = linear.plan(A, B, config=config, out={"D": outs[0]}, cu_seqlens_m=cu)

    def launch(D):
        plan.run(A, B, out={"D": D}, cu_seqlens_m=cu)

    ref = torch.cat([A[cu[i] : cu[i + 1]].float() @ B[i].float() for i in range(L)])
    launch(outs[0])
    torch.testing.assert_close(outs[0].float(), ref, rtol=2e-2, atol=0.7)
    return launch, outs, outs[0].clone()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=60, help="per cluster shape")
    ap.add_argument("--depth", type=int, default=12, help="launches queued back to back")
    ap.add_argument("--contend", action="store_true", help="time-slice with a second process")
    args = ap.parse_args()
    bad_total = 0
    with co_tenant(args.contend):
        for cluster in ((2, 1), (2, 2), (4, 1), (4, 2), (2, 4)):
            gen = torch.Generator().manual_seed(0)
            cases = [
                make_case(L, max_len, N * cluster[1], K, cluster, args.depth, gen)
                for L, max_len, N, K in CASES
            ]
            launches, bad, t_end = 0, 0, time.time() + args.seconds
            while time.time() < t_end:
                for launch, outs, expected in cases:
                    for D in outs:
                        D.fill_(float("nan"))
                    torch.cuda.synchronize()
                    for D in outs:
                        launch(D)
                    torch.cuda.synchronize()
                    launches += len(outs)
                    bad += sum(not torch.equal(D, expected) for D in outs)
            bad_total += bad
            print(f"cluster {cluster}: {launches} launches, {bad} with lost tiles", flush=True)
    sys.exit(bool(bad_total))


if __name__ == "__main__":
    main()
