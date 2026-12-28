#!/usr/bin/env python3
"""Two ways to accumulate a symmetric GEMM in place, out += A @ A^T.

  load: load one triangle of out as C, and store the sum to both halves
  add:  add the product to both halves with TMA reduce-add stores, and load nothing

``none`` (out = A @ A^T) is the cost without accumulation. Each round times CUDA graph replays
of every config, rotating the order and the buffers (--warm: a single set of buffers).

    python benchmarks/benchmark_gemm_symmetric_inplace.py --M 1024 4096 --K 128 1024
"""

import argparse
from functools import partial
import math
import statistics

import torch

from quack.bench.bench_utils import bench_candidates_interleaved
from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_config import symmetric_configs
from quack.gemm_symmetric import symmetric


def run(a, b, out, *, config):
    mode, cfg = config
    kwargs = {"none": {}, "load": {"c": out}, "add": {"add_to_output": True}}[mode]
    symmetric(a, b, out={"D": out}, config=cfg, **kwargs)


def label(c):
    return f"{c.tile_m}x{c.tile_n} {c.cluster_m}x{c.cluster_n}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--M", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
    p.add_argument("--K", type=int, nargs="+", default=[64, 256, 1024, 4096])
    p.add_argument("--out-dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--verbose", action="store_true", help="print every config, not only the best")
    args = p.parse_args()

    configs = symmetric_configs(get_device_capacity(torch.device("cuda"))[0])
    candidates = [(mode, cfg) for cfg in configs for mode in ("none", "load", "add")]
    print(f"{torch.cuda.get_device_name()}  out: {args.out_dtype}  times in us, best config")
    print("speedup: median over rounds of load / add, each at its own best config [quartiles]")
    print(f"{'M':>6}{'K':>6}{'none':>10}{'load':>10}{'add':>10}  speedup", flush=True)
    speedups = []
    for M in args.M:
        for K in args.K:
            torch.manual_seed(0)
            a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
            out = torch.zeros(M, M, device="cuda", dtype=getattr(torch, args.out_dtype))
            samples = {}
            medians, errors, cold = bench_candidates_interleaved(
                partial(run, a, a.mT, out),
                candidates,
                rounds=args.rounds,
                max_buffers=1 if args.warm else 256,
                samples_out=samples,
            )
            if errors:
                raise RuntimeError(f"M={M} K={K}: {errors}")
            best = {
                mode: min((c for c in candidates if c[0] == mode), key=medians.get)
                for mode in ("none", "load", "add")
            }
            ratios = [x / y for x, y in zip(samples[best["load"]], samples[best["add"]])]
            q = statistics.quantiles(ratios, n=4)
            speedups.append(q[1])
            times = "".join(f"{medians[best[mode]] * 1e3:10.1f}" for mode in best)
            print(
                f"{M:6}{K:6}{times}  {q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}]  "
                f"load {label(best['load'][1])}, add {label(best['add'][1])}"
                f"{'' if cold or args.warm else '  (not L2-cold)'}",
                flush=True,
            )
            if args.verbose:
                for cfg in configs:
                    load, add = medians["load", cfg], medians["add", cfg]
                    print(
                        f"    {label(cfg):14s}{load * 1e3:10.1f}{add * 1e3:10.1f}  {load / add:.3f}"
                    )
    print(f"geomean {statistics.geometric_mean(speedups):.3f}  min {min(speedups):.3f}")


if __name__ == "__main__":
    main()
