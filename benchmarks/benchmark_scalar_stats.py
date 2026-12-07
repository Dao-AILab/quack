#!/usr/bin/env python3
"""Interleaved benchmark: ScalarReduce vs ColVecReduce vs RowVecReduce vs Unfused stats.

Measures both kernel-only overhead (preallocated partial buffers, no finalize)
and end-to-end overhead (including reducing partials to scalar sqsum + amax),
against plain GEMM (identity_epi) and unfused GEMM + PyTorch stats.
"""

import argparse
import random
import statistics

import torch

from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.library import identity_epi, linear_stats_epi
from quack.epilogue.ops import ColVecReduce, RowVecReduce
from quack.gemm_config import cta_tile_shape_m


@gemm_epilogue(
    reduces={
        "sqsum": ColVecReduce("sqsum", transform="sq"),
        "amax": ColVecReduce("amax", combine="max", transform="abs"),
    }
)
def col_stats_epi(acc):
    return {"D": acc, "sqsum": acc, "amax": acc}


@gemm_epilogue(
    reduces={
        "sqsum": RowVecReduce("sqsum", transform="sq"),
        "amax": RowVecReduce("amax", combine="max", transform="abs"),
    }
)
def row_stats_epi(acc):
    return {"D": acc, "sqsum": acc, "amax": acc}


def _default_tile(cap_major):
    if cap_major == 10:
        return dict(tile_M=256, tile_N=256, cluster_M=2, cluster_N=1, pingpong=False)
    if cap_major == 12:
        return dict(tile_M=128, tile_N=128, cluster_M=1, cluster_N=1, pingpong=False)
    return dict(tile_M=128, tile_N=192, cluster_M=2, cluster_N=1, pingpong=True)


def _interleaved_bench(variants, warmup=15, rounds=40):
    """Time each callable with single-launch interleaving and random round order."""
    names = list(variants.keys())
    burn_a = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    burn_b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")

    for _ in range(warmup):
        for name in names:
            variants[name]()
    torch.cuda.synchronize()

    times_ms = {name: [] for name in names}
    rng = random.Random(0)
    for _ in range(rounds):
        order = list(names)
        rng.shuffle(order)
        events = []
        torch.matmul(burn_a, burn_b)
        for name in order:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            variants[name]()
            e.record()
            events.append((name, s, e))
        torch.cuda.synchronize()
        for name, s, e in events:
            times_ms[name].append(s.elapsed_time(e))

    return {name: statistics.median(vals) for name, vals in times_ms.items()}


def bench_shape(m, n, k, tile_cfg, warmup, rounds):
    cap_major = torch.cuda.get_device_capability()[0]
    cta_tile_m = cta_tile_shape_m(tile_cfg["tile_M"], tile_cfg["cluster_M"], cap_major, False)
    tile_n = tile_cfg["tile_N"]

    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * (k**-0.5)
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    D = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")

    m_tiles = (m + cta_tile_m - 1) // cta_tile_m
    n_tiles = (n + tile_n - 1) // tile_n

    scalar_sq = torch.empty((m_tiles, n_tiles), dtype=torch.float32, device="cuda")
    scalar_am = torch.empty((m_tiles, n_tiles), dtype=torch.float32, device="cuda")
    col_sq = torch.empty((m, n_tiles), dtype=torch.float32, device="cuda")
    col_am = torch.empty((m, n_tiles), dtype=torch.float32, device="cuda")
    row_sq = torch.empty((m_tiles, n), dtype=torch.float32, device="cuda")
    row_am = torch.empty((m_tiles, n), dtype=torch.float32, device="cuda")

    kw = dict(**tile_cfg)

    def plain():
        identity_epi.gemm(A, B, D, epi_args={}, **kw)

    def scalar_sq_only():
        linear_stats_epi.gemm(A, B, D, epi_args={"sqsum": scalar_sq}, **kw)

    def scalar_am_only():
        linear_stats_epi.gemm(A, B, D, epi_args={"amax": scalar_am}, **kw)

    def scalar_both_kern():
        linear_stats_epi.gemm(A, B, D, epi_args={"sqsum": scalar_sq, "amax": scalar_am}, **kw)

    def scalar_both_e2e():
        linear_stats_epi.gemm(A, B, D, epi_args={"sqsum": scalar_sq, "amax": scalar_am}, **kw)
        _ = scalar_sq.sum()
        _ = scalar_am.amax()

    def col_both_kern():
        col_stats_epi.gemm(A, B, D, epi_args={"sqsum": col_sq, "amax": col_am}, **kw)

    def col_both_e2e():
        col_stats_epi.gemm(A, B, D, epi_args={"sqsum": col_sq, "amax": col_am}, **kw)
        _ = col_sq.sum()
        _ = col_am.amax()

    def row_both_kern():
        row_stats_epi.gemm(A, B, D, epi_args={"sqsum": row_sq, "amax": row_am}, **kw)

    def row_both_e2e():
        row_stats_epi.gemm(A, B, D, epi_args={"sqsum": row_sq, "amax": row_am}, **kw)
        _ = row_sq.sum()
        _ = row_am.amax()

    def unfused_e2e():
        identity_epi.gemm(A, B, D, epi_args={}, **kw)
        df = D.float()
        _ = (df * df).sum()
        _ = D.abs().amax()

    variants = {
        "plain": plain,
        "scalar_sq": scalar_sq_only,
        "scalar_am": scalar_am_only,
        "scalar_both(k)": scalar_both_kern,
        "scalar_both(e2e)": scalar_both_e2e,
        "col_both(k)": col_both_kern,
        "col_both(e2e)": col_both_e2e,
        "row_both(k)": row_both_kern,
        "row_both(e2e)": row_both_e2e,
        "unfused(e2e)": unfused_e2e,
    }

    med = _interleaved_bench(variants, warmup=warmup, rounds=rounds)
    base = med["plain"]
    flops = 2.0 * m * n * k
    print(
        f"\n=== M={m}, N={n}, K={k} (tile={tile_cfg['tile_M']}x{tile_cfg['tile_N']}, "
        f"cluster={tile_cfg['cluster_M']}x{tile_cfg['cluster_N']}, pingpong={tile_cfg['pingpong']}) ==="
    )
    print(f"{'Variant':<18} {'Time (us)':>10} {'TFLOPS':>9} {'Overhead':>10}")
    print("-" * 50)
    for name, ms in med.items():
        tflops = flops / (ms * 1e-3) / 1e12
        ovh = (ms / base - 1.0) * 100.0
        print(f"{name:<18} {ms * 1e3:>10.1f} {tflops:>9.1f} {ovh:>+9.2f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--rounds", type=int, default=40)
    args = parser.parse_args()

    cap = torch.cuda.get_device_capability()
    print(f"GPU: {torch.cuda.get_device_name()} (SM{cap[0]}{cap[1]})")
    tile_cfg = _default_tile(cap[0])

    shapes = [
        (8192, 4096, 1024),  # short-K (epilogue-exposed)
        (8192, 4096, 4096),  # standard square / QKV / O_proj
        (8192, 14336, 4096),  # MLP up/gate (Llama-8B)
        (8192, 4096, 14336),  # MLP down (Llama-8B)
        (4096, 128256, 4096),  # LM head
        (4096, 4096, 8192),  # wgrad
    ]
    for m, n, k in shapes:
        bench_shape(m, n, k, tile_cfg, args.warmup, args.rounds)


if __name__ == "__main__":
    main()
