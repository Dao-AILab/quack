#!/usr/bin/env python3
"""Compare cluster footprints for symmetric GEMM (out = A @ A^T [+ C]).

Each round times CUDA graph replays on a single buffer set per config, rotating config order.
Speedups are medians of per-round ratios to the baseline (the first config), with the 25-75%
range over rounds.

    python benchmarks/benchmark_gemm_symmetric_footprint.py --M 2048 4096 --K 256 1024
"""

import argparse
from functools import partial
import math
import statistics

import torch

from quack.bench.bench_utils import bench_candidates_interleaved
from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_config import GemmConfig, cta_tile_shape_m
from quack.gemm_interface import gemm_symmetric

# (tile_m, tile_n, cluster_m, cluster_n, pingpong). The first is the baseline.
CONFIGS = {
    9: [
        (128, 256, 2, 1, False),
        (128, 128, 1, 1, True),
        (128, 128, 2, 2, True),
        (256, 128, 1, 2, False),
        (192, 192, 1, 1, False),
        (64, 256, 4, 1, True),
        (128, 192, 2, 1, True),
        (128, 192, 1, 2, True),
        (128, 192, 1, 1, True),
        (128, 208, 2, 1, True),
        (128, 160, 2, 1, True),
        (128, 128, 2, 1, True),
        (256, 192, 1, 1, False),
        (256, 192, 1, 2, False),
        (128, 256, 1, 1, False),
        (128, 96, 1, 1, True),
        (64, 128, 1, 1, True),
        (64, 96, 1, 1, True),
        (64, 64, 1, 1, True),
        (64, 64, 2, 2, True),
        (64, 32, 1, 1, True),
    ],
    10: [
        (256, 256, 2, 1, False),
        (256, 128, 2, 2, False),
        (128, 128, 1, 1, False),
        (256, 256, 4, 2, False),
        (128, 128, 2, 1, False),
        (256, 192, 2, 1, False),
        (256, 224, 2, 1, False),
        (256, 128, 2, 1, False),
        (256, 256, 2, 2, False),
        (256, 192, 2, 2, False),
        (128, 256, 1, 1, False),
        (128, 192, 1, 1, False),
        (128, 128, 2, 2, False),
        (128, 192, 2, 1, False),
        (128, 256, 2, 1, False),
        (128, 192, 2, 2, False),
        (128, 160, 2, 2, False),
        (256, 64, 2, 1, False),
        (128, 64, 2, 1, False),
        (128, 64, 1, 1, False),
        (128, 32, 1, 1, False),
    ],
    12: [
        (128, 128, 1, 1, True),
        (128, 128, 1, 1, False),
        (128, 160, 1, 1, True),
        (192, 96, 1, 1, True),
        (128, 96, 1, 1, True),
        (128, 64, 1, 1, True),
        (64, 128, 1, 1, True),
        (64, 96, 1, 1, True),
        (64, 64, 1, 1, True),
        (64, 64, 1, 1, False),
        (64, 32, 1, 1, True),
    ],
}


def label(c, sm):
    fm = cta_tile_shape_m(c[0], c[2], sm) * c[2]
    fn = c[1] * c[3]
    return f"{c[0]}x{c[1]} {c[2]}x{c[3]}{' pp' if c[4] else ''}{'' if fm == fn else ' *'}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--M", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    p.add_argument("--K", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--C", type=int, nargs="+", default=[0], help="0: no C, 1: add C")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--only", type=int, nargs="+", help="config indices (0 is always kept)")
    args = p.parse_args()
    if args.rounds < 2:
        p.error("--rounds must be at least 2 to report quartiles")

    sm = get_device_capacity(torch.device("cuda"))[0]
    configs = CONFIGS[10 if sm == 11 else sm]
    if args.only:
        configs = [c for i, c in enumerate(configs) if i == 0 or i in args.only]
    names = [label(c, sm) for c in configs]
    candidates = [
        GemmConfig(
            tile_m=tm,
            tile_n=tn,
            cluster_m=cm,
            cluster_n=cn,
            pingpong=pp,
            is_dynamic_persistent=sm >= 10,
            device_capacity=sm,
        )
        for tm, tn, cm, cn, pp in configs
    ]
    print(f"{torch.cuda.get_device_name()}  times in us; * = non-square footprint", flush=True)

    for has_c in args.C:
        for M in args.M:
            for K in args.K:
                torch.manual_seed(0)
                a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
                out = torch.empty(M, M, device="cuda", dtype=torch.bfloat16)
                c = None
                if has_c:
                    c = torch.randn_like(out)
                    c = c + c.mT
                ref = a.float() @ a.float().mT
                ref = ref + c.float() if has_c else ref
                fn = partial(gemm_symmetric, a, a.mT, C=c, out=out)
                for cfg in candidates:
                    out.fill_(float("nan"))
                    fn(config=cfg)
                    err = (out - ref).abs().max().item()
                    assert err < 0.1 and torch.equal(out, out.mT), (cfg, err)
                del ref
                samples = {}
                medians, errors, _ = bench_candidates_interleaved(
                    fn,
                    candidates,
                    rounds=args.rounds,
                    max_buffers=1,  # reuse the same inputs and output, as in the warm L2 sweep
                    samples_out=samples,
                )
                if errors:
                    raise RuntimeError(f"M={M} K={K} C={has_c}: {errors}")
                print(f"\nM={M} K={K} C={has_c}", flush=True)
                baseline = samples[candidates[0]]
                for name, cfg in zip(names, candidates):
                    q = statistics.quantiles([b / v for b, v in zip(baseline, samples[cfg])], n=4)
                    print(
                        f"  {name:20s} {medians[cfg] * 1e3:9.1f}  "
                        f"{q[1]:.3f}x  [{q[0]:.3f}, {q[2]:.3f}]",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
