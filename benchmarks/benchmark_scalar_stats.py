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
from quack.gemm_config import GemmConfig, cta_tile_shape_m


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
        return GemmConfig(
            tile_m=256, tile_n=256, cluster_m=2, pingpong=False, is_dynamic_persistent=False
        )
    if cap_major == 12:
        return GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
        )
    return GemmConfig(
        tile_m=128, tile_n=192, cluster_m=2, pingpong=True, is_dynamic_persistent=False
    )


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
    cta_tile_m = cta_tile_shape_m(tile_cfg.tile_m, tile_cfg.cluster_m, cap_major, False)
    tile_n = tile_cfg.tile_n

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

    bt, out = B.mT, {"D": D}

    def prepare(mod, **operands):
        plan = mod.plan(A, bt, out=out, config=tile_cfg, **operands)
        return lambda: plan.run(A, bt, out=out, **operands)

    plain = prepare(identity_epi)
    scalar_sq_only = prepare(linear_stats_epi, sqsum=scalar_sq)
    scalar_am_only = prepare(linear_stats_epi, amax=scalar_am)
    scalar_both_kern = prepare(linear_stats_epi, sqsum=scalar_sq, amax=scalar_am)
    col_both_kern = prepare(col_stats_epi, sqsum=col_sq, amax=col_am)
    row_both_kern = prepare(row_stats_epi, sqsum=row_sq, amax=row_am)

    def scalar_both_e2e():
        scalar_both_kern()
        _ = scalar_sq.sum()
        _ = scalar_am.amax()

    def col_both_e2e():
        col_both_kern()
        _ = col_sq.sum()
        _ = col_am.amax()

    def row_both_e2e():
        row_both_kern()
        _ = row_sq.sum()
        _ = row_am.amax()

    def unfused_e2e():
        plain()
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
        f"\n=== M={m}, N={n}, K={k} (tile={tile_cfg.tile_m}x{tile_cfg.tile_n}, "
        f"cluster={tile_cfg.cluster_m}x{tile_cfg.cluster_n}, pingpong={tile_cfg.pingpong}) ==="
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
