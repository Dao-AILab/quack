# Copyright (c) 2026, QuACK team.
"""8-rank AllGather+GEMM benchmark: quack overlapped AG+GEMM vs baselines.

Methods:
  gemm_only   local persistent GEMM on the pre-gathered A (compute roof)
  quack_ag    this work: reverse-ring CE push + flag-gated shard-rotated persistent GEMM; the caller's
              shard is copied into the symmetric buffer every call
  quack_ag_zc the same with the shard produced in place (next_local_slot): the reported number
  quack_ag_noflags  the gated GEMM with flags pre-satisfied and no transport (kernel-side cost)
  nccl_seq   NCCL all_gather_into_tensor, then the same quack GEMM (exposed comm)
  torch_fused torch.ops.symm_mem.fused_all_gather_matmul (if available)
  quack_ag_swiglu / quack_ag_rope      quack_ag_zc with the gate/up GEMM's gated SwiGLU or the QKV GEMM's
                                       RoPE fused in the epilogue
  nccl_seq_swiglu / nccl_seq_rope      NCCL all_gather_into_tensor, then the same fused GEMM

Protocol = the other distributed benches' (quack.bench.bench_utils.bench_l2_rotate_dist): one captured
200-call window over rotated clones of (B, D), warmed by replaying itself, one replay timed, cross-rank
max, the best of --rounds. Run:

  torchrun --nproc_per_node=8 benchmarks/benchmark_all_gather_gemm.py

Traps that produced WRONG conclusions until fixed (do not relearn):

- Settled clocks: 100+ warmup and long windows — boost-clock short runs
  read 15-25% fast. Rounds of interleaved bursts approximate this; final
  numbers deserve a quiet node.
- Matched input distributions: CUTLASS examples fill random ints in
  [-2, 2], sustaining +10-13% clocks vs randn (zeros: +40%). Match data
  before comparing anything.
- Matched consistency model: static-buffer baselines (ex82/PK/TE) stage
  the LOCAL shard outside the timed loop (their cross-rank transport still
  runs per iteration) — the honest quack comparator for them is
  quack_ag_zc; quack_ag additionally pays the per-iteration producer
  dependency.
- Window timing: a dist.barrier per iteration injects cross-rank skew and
  forbids cross-iteration pipelining (+139% -> +69% at one shape when
  fixed). One event pair over a window of back-to-back calls is the honest
  protocol.
- Captured call count: short graphs flatter capture_lockstep=False (qkv-8B
  TP4: 226 us at 2 calls per graph, 251 at 16 and up; lockstep 231 at
  every count), so the window is long.
- Cross-rank pacing is load-bearing for PERF, not just correctness:
  stripping signals/barriers measures SLOWER (unpaced comm drifts into
  peers' compute windows).

Standings for context (settled clocks, matched data, July 2026, ms/iter at
8192x2048 / 16384x4096 / 32768x2048, K=8192 bf16): TP4 quack (pull era)
0.266/0.869/0.930 — post-refactor ce_push measured parity-or-better
(0.251/0.847/0.867, boost regime) — vs CUTLASS ex82 0.255/0.921/0.924,
cuBLASMp SPLIT_P2P 0.281/0.834/0.957, ParallelKittens 0.278/0.909/1.044
(collapses at TP2), TE UB ring_exchange 0.286/0.897/0.961. TP8 ce_push
beats-or-ties TE at all common points (incl. 0.972 vs 0.997 at
32768x2048). quack is the only implementation paying the per-iteration
producer dependency in these numbers.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from quack.bench.bench_utils import bench_l2_rotate_dist, l2_rotate_arg_sets_dist
from quack.distributed import AllGather, AllGatherArguments, AllGatherRunner
from quack.epilogue.library import linear_act_mod, rope_epi
from quack.gemm import gemm as quack_gemm


def bench_shape(m_total, n_local, k, dtype, rank, world_size, device, rounds, args):
    shard_m = m_total // world_size
    torch.manual_seed(1234)
    b = (torch.randn(n_local, k, dtype=dtype, device=device) / 8).contiguous()
    torch.manual_seed(1000 + rank)
    a_shard = (torch.randn(shard_m, k, dtype=dtype, device=device) / 8).contiguous()
    a_full = torch.empty(m_total, k, dtype=dtype, device=device)
    dist.all_gather_into_tensor(a_full, a_shard)
    d = torch.empty(m_total, n_local, dtype=dtype, device=device)

    ag = AllGatherRunner(shard_m, k, dtype, device=device)
    gemm_cfg = dict(
        tile_M=args.tile_m, tile_N=args.tile_n, cluster_M=args.cluster_m, cluster_N=args.cluster_n
    )

    sets = l2_rotate_arg_sets_dist(b, d)  # every method is fn(b, d) over these

    def run_gemm_only(b=b, d=d):
        quack_gemm(
            a_full,
            b,
            d,
            None,
            None,
            gemm_cfg["tile_M"],
            gemm_cfg["tile_N"],
            gemm_cfg["cluster_M"],
            gemm_cfg["cluster_N"],
            max_swizzle_size=args.swizzle,
            is_dynamic_persistent=args.dynamic_persistent,
        )

    def ag_gemm(a, b, d):
        with ag.prepare(a) as (a_buf, ag_args):
            quack_gemm(
                a_buf,
                b,
                d,
                None,
                None,
                gemm_cfg["tile_M"],
                gemm_cfg["tile_N"],
                gemm_cfg["cluster_M"],
                gemm_cfg["cluster_N"],
                max_swizzle_size=args.swizzle,
                is_dynamic_persistent=args.dynamic_persistent,
                dist_op=AllGather(),
                dist_op_args=ag_args,
            )

    def run_quack_ag(b=b, d=d):
        ag_gemm(a_shard, b, d)

    # Zero-copy variant: the producer wrote A directly into the symmetric
    # buffer (both double-buffer slots prefilled below), matching PK's
    # methodology where local staging is outside the timed loop.
    for _ in range(len(ag.bufs)):
        ag.next_local_slot().copy_(a_shard)
        ag.last_parity ^= 1  # two flips = restored; visits both slots
    torch.cuda.synchronize(device)

    def run_quack_ag_zc(b=b, d=d):
        ag_gemm(ag.next_local_slot(), b, d)

    def run_nccl_seq(b=b, d=d):
        dist.all_gather_into_tensor(a_full, a_shard)
        run_gemm_only(b, d)

    # AG schedule + gating with flags pre-satisfied and zero comm: isolates the
    # kernel-side cost of the rotated shard-major schedule + flag checks.
    preflags = torch.full((world_size,), 2**30, dtype=torch.int32, device=device)
    # preset epoch <= preset flags: the gate (flag - epoch >= 0, modular) is
    # always satisfied.
    pre_epoch = torch.ones(1, dtype=torch.int32, device=device)

    def run_quack_ag_noflags(b=b, d=d):
        quack_gemm(
            a_full,
            b,
            d,
            None,
            None,
            gemm_cfg["tile_M"],
            gemm_cfg["tile_N"],
            gemm_cfg["cluster_M"],
            gemm_cfg["cluster_N"],
            max_swizzle_size=args.swizzle,
            is_dynamic_persistent=args.dynamic_persistent,
            dist_op=AllGather(),
            dist_op_args=AllGatherArguments(
                flags=preflags, epoch=pre_epoch, num_shards=world_size, first_shard=rank
            ),
        )

    methods = {
        "gemm_only": run_gemm_only,
        "quack_ag_noflags": run_quack_ag_noflags,
        "quack_ag": run_quack_ag,
        "quack_ag_zc": run_quack_ag_zc,
        "nccl_seq": run_nccl_seq,
    }

    if args.torch_fused:
        group_name = dist.group.WORLD.group_name
        a_shard_symm = symm_mem.empty(shard_m, k, dtype=dtype, device=device)
        symm_mem.rendezvous(a_shard_symm, group_name)
        a_shard_symm.copy_(a_shard)

        def run_torch_fused(b=b, d=d):
            torch.ops.symm_mem.fused_all_gather_matmul(a_shard_symm, [b.T], 0, group_name)

        methods["torch_fused"] = run_torch_fused

    # correctness spot-check before timing
    ref = a_full.to(dtype).float() @ b.float().T
    run_quack_ag()
    torch.cuda.synchronize(device)
    err = (d.float() - ref).abs().max().item()
    d2 = torch.empty_like(d)
    quack_gemm(
        a_full,
        b,
        d2,
        None,
        None,
        gemm_cfg["tile_M"],
        gemm_cfg["tile_N"],
        gemm_cfg["cluster_M"],
        gemm_cfg["cluster_N"],
        max_swizzle_size=args.swizzle,
        is_dynamic_persistent=args.dynamic_persistent,
    )
    torch.cuda.synchronize(device)
    tol = (d2.float() - ref).abs().max().item() + 1e-4
    assert err <= 2 * tol, f"rank{rank} quack_ag mismatch: {err} vs tol {tol}"

    # the TP block's fused epilogues on the same route: gated SwiGLU on gate/up (pairs interleaved along
    # N), RoPE on QKV (an interleaved cos/sin table); nccl_seq_* = the gather, then the same fused GEMM
    torch.manual_seed(4322)
    table = torch.randn(m_total, n_local, dtype=dtype, device=device)
    postact = torch.empty(m_total, n_local // 2, dtype=dtype, device=device)
    swiglu = linear_act_mod("swiglu", gated=True, has_c=False, has_rowvec=False, has_colvec=False)
    epi_cfg = dict(
        gemm_cfg,
        max_swizzle_size=args.swizzle,
        is_dynamic_persistent=args.dynamic_persistent,
    )

    def run_quack_ag_swiglu(b=b, d=d):
        with ag.prepare(ag.next_local_slot()) as (a_buf, ag_args):
            swiglu.gemm(
                a_buf,
                b,
                None,
                None,
                epi_args=dict(mAuxOut=postact),
                dist_op=AllGather(),
                dist_op_args=ag_args,
                **epi_cfg,
            )

    def run_nccl_seq_swiglu(b=b, d=d):
        dist.all_gather_into_tensor(a_full, a_shard)
        swiglu.gemm(a_full, b, None, None, epi_args=dict(mAuxOut=postact), **epi_cfg)

    def run_quack_ag_rope(b=b, d=d):
        with ag.prepare(ag.next_local_slot()) as (a_buf, ag_args):
            rope_epi.gemm(
                a_buf,
                b,
                d,
                None,
                epi_args=dict(table=table),
                dist_op=AllGather(),
                dist_op_args=ag_args,
                **epi_cfg,
            )

    def run_nccl_seq_rope(b=b, d=d):
        dist.all_gather_into_tensor(a_full, a_shard)
        rope_epi.gemm(a_full, b, d, None, epi_args=dict(table=table), **epi_cfg)

    cos, sin = table.float()[:, 0::2], table.float()[:, 1::2]

    def swiglu_ref(x):
        return torch.nn.functional.silu(x[:, 0::2]) * x[:, 1::2]

    def rope_ref(x):
        x1, x2 = x[:, 0::2], x[:, 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).reshape(m_total, n_local)

    refq = ref.to(dtype).float()  # the baseline's one rounding
    for name, fn, out, epi_ref in (
        ("quack_ag_swiglu", run_quack_ag_swiglu, postact, swiglu_ref),
        ("nccl_seq_swiglu", run_nccl_seq_swiglu, postact, swiglu_ref),
        ("quack_ag_rope", run_quack_ag_rope, d, rope_ref),
        ("nccl_seq_rope", run_nccl_seq_rope, d, rope_ref),
    ):
        fn()
        torch.cuda.synchronize(device)
        err = (out.float() - epi_ref(ref)).abs().max().item()
        tol = (epi_ref(refq) - epi_ref(ref)).abs().max().item() + 1e-4
        assert err <= 2 * tol, f"rank{rank} {name} mismatch: {err} vs tol {tol}"
        methods[name] = fn

    # every method captured (the runner's default schedule: each call paced behind the barrier)
    flops = 2 * m_total * n_local * k
    results = {
        name: min(bench_l2_rotate_dist(fn, sets) for _ in range(rounds))
        for name, fn in methods.items()
    }
    if rank == 0:
        roof = results["gemm_only"]
        print(
            f"\nM={m_total} N_local={n_local} K={k} {dtype} TP={world_size} "
            f"(shard {shard_m}x{k}, {2 * shard_m * k / 1e6:.0f} MB/shard... "
            f"{a_shard.numel() * a_shard.element_size() / 1e6:.1f} MB)"
        )
        for name, med in results.items():
            tflops = flops / (med * 1e-3) / 1e12
            print(
                f"  {name:<16} {med:8.3f} ms  {tflops:7.0f} TFLOPS  "
                f"overhead vs roof {100 * (med / roof - 1):6.1f}%"
            )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shapes",
        type=str,
        default="8192,2048,8192;16384,2048,8192;16384,4096,8192;32768,2048,8192",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tile-m", type=int, default=128)
    parser.add_argument("--tile-n", type=int, default=256)
    parser.add_argument("--cluster-m", type=int, default=2)
    parser.add_argument("--cluster-n", type=int, default=1)
    parser.add_argument("--swizzle", type=int, default=8)
    parser.add_argument("--dynamic-persistent", action="store_true", help="Dynamic persistent")
    parser.add_argument("--torch-fused", action="store_true")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank % torch.cuda.device_count())
    device = torch.device("cuda", rank % torch.cuda.device_count())
    dist.init_process_group("nccl")
    dtype = getattr(torch, args.dtype)

    for shape in args.shapes.split(";"):
        m_total, n_local, k = map(int, shape.split(","))
        bench_shape(m_total, n_local, k, dtype, rank, world_size, device, args.rounds, args)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
