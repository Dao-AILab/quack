"""What does clusterlaunchcontrol.try_cancel grant, and when does it refuse?

The CLC tile scheduler (quack/tile_scheduler.py) relies on answers that NVIDIA does not document.
Rerun this on a new architecture or driver:

    python microbenchmarks/clc_try_cancel.py                   # ~4 minutes, needs an SM100 GPU
    python microbenchmarks/clc_try_cancel.py --contend         # with a co-tenant process

1. Grant order. cancel_pending_tail cancels pending clusters once its cluster has been granted
   padding, which loses output if it can still reach real work. Without fallback clusters, grants
   are in order. With them, real work CAN be pending after padding: a fallback cluster takes part
   of a block, and the rest stays behind while preferred clusters move on. The drain is safe
   because a preferred cluster is only ever granted whole blocks.
2. Spurious refusals. With a co-tenant process and launches queued back to back, try_cancel can
   answer "nothing pending" while hundreds of clusters are. So a refusal proves nothing, and must
   not start a drain (AI/clc_spurious_invalid_investigation.md).

The kernel replicates the scheduler warp: one multicast try_cancel in flight, retire on padding or
on a refusal, then serial observed cancels. Clusters are flat, P CTAs with a fallback of F, and
every grid x is accounted for. Per launch, a block being P consecutive x:

    closure   x not launched, granted or drained exactly once. Grants are counted with the
              thief's size, so this also checks that a stolen cluster has the thief's size.
    killed    real x canceled by a drain. In production, output that is silently never computed.
    late      real x granted to a query issued after a preferred cluster had decoded padding, so
              it was pending then. Expected in mixed launches.
    late>P    ... of these, granted to a preferred cluster. Must be 0.
    part>P    blocks of which a preferred cluster was granted only a part. Must be 0.
    refused   leftover parts pending while a preferred cluster was told that nothing is.
    spurious  grants to a preferred cluster right after a refusal: the refusal was wrong. Only
              "refuse" retries, so only it can see them. Expected with --contend.

Three experiments per shape. "drain" is the production rule. "refuse" has no padding or drain:
fallback clusters are slow, so leftovers stay pending, and preferred ones keep asking. "control"
drains while real work is pending and must report killed > 0, or the probe is blind.
"""

import argparse
import contextlib
import subprocess
import sys
import time

import torch

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Int32, Int64, const_expr
from cutlass.cute.runtime import from_dlpack

SHAPES = ((2, None), (2, 1), (4, 2), (8, 2))  # (P, F)
GRID_CTAS = 3200  # ~20 waves of one CTA per SM
SMEM = 200 * 1024  # one CTA per SM, like the GEMM kernels
DRAIN_CAP = 256  # CLC_DRAIN_MAX_CANCELS
NEVER = 1 << 62
CONTENDER = """
import time, torch
a = torch.randn(4096, 4096, device="cuda")
while True:
    t = time.time()
    while time.time() - t < 3:
        for _ in range(20): a = (a @ a).clamp_(-1, 1)
        torch.cuda.synchronize()
    time.sleep(2)
"""


@contextlib.contextmanager
def co_tenant(enabled):
    """Time-slice the GPU with a second process."""
    proc = subprocess.Popen([sys.executable, "-c", CONTENDER]) if enabled else None
    try:
        if proc is not None:
            time.sleep(5)  # until it is running
        yield
    finally:
        if proc is not None:
            proc.kill()


def make_launch(P, F, *, drain, early, retries, fallback_slowdown, work_ns=8000):
    @cute.kernel
    def kernel(
        launched: cute.Tensor,  # all (x, launch)
        granted: cute.Tensor,
        drained: cute.Tensor,
        spurious: cute.Tensor,  # by the x of the cluster that was refused
        thief: cute.Tensor,  # size of the cluster x was granted to
        t_request: cute.Tensor,  # when the query that x was granted to was issued
        t_padding: cute.Tensor,  # when a grant of padding was decoded
        t_refused: cute.Tensor,  # when a preferred cluster's refusals began
        q: Int32,
        num_real: Int32,
        num_blocks: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        x = Int32(cute.arch.block_idx()[0])
        size, rank = cute.arch.cluster_size(), cute.arch.block_idx_in_cluster()
        smem = cutlass.memory.SmemAllocator()
        resp = smem.allocate_tensor(Int32, cute.make_layout((4, 2)), byte_alignment=16)
        mbar = smem.allocate_tensor(Int64, cute.make_layout(2), byte_alignment=8)
        if tidx == 0:
            cute.arch.atomic_add(launched.iterator + (q * num_blocks * P + x), Int32(1))
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(mbar.iterator + i, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

        if tidx == 0 and rank == 0:
            block, padding = x // P, Boolean(False)
            going = Boolean(block < num_real)
            phase, tries = Int32(0), Int32(retries)
            while going:
                now = Int64(cute.arch.globaltimer())
                r = Int32(0)
                while r < size:  # the response is multicast: arm every CTA's barrier
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator, 16, r)
                    r += 1
                cute.arch.issue_clc_query(mbar.iterator, resp[None, 0].iterator, multicast=True)
                cute.arch.mbarrier_wait(mbar.iterator, phase)
                phase = phase ^ 1
                first, _, _, valid = cute.arch.clc_response(resp[None, 0].iterator)
                cute.arch.fence_view_async_shared()
                if valid != 0:
                    if size == P and tries < retries:
                        cute.arch.atomic_add(spurious.iterator + (q * num_blocks * P + x), Int32(1))
                    tries = Int32(retries)
                    first, r = Int32(first), Int32(0)
                    block = first // P
                    while r < size:
                        at = q * num_blocks * P + first + r
                        cute.arch.atomic_add(granted.iterator + at, Int32(1))
                        thief[first + r, q] = size
                        t_request[first + r, q] = now
                        r += 1
                    if block >= num_real - early:
                        t_padding[first, q] = Int64(cute.arch.globaltimer())
                        padding, going = Boolean(True), Boolean(False)
                    else:  # a tile's worth of work, uneven across tiles
                        reps = Int32(fallback_slowdown) if size < P else Int32(1)
                        ns = work_ns // 2 + (first * 7919) % work_ns
                        while reps > 0:
                            cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[ns])
                            reps -= 1
                else:
                    if size == P and tries == retries:
                        t_refused[x, q] = now
                    tries -= 1
                    going = Boolean(size == P and tries >= 0)
                    if going:
                        cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[Int32(1000)])

            if const_expr(drain) and padding and size == P:
                phase, k = Int32(0), Int32(0)
                budget = cutlass.min(Int32(DRAIN_CAP), num_blocks - block)
                while k < budget:
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator + 1, 16)
                    cute.arch.issue_clc_query(
                        mbar.iterator + 1, resp[None, 1].iterator, multicast=False
                    )
                    cute.arch.mbarrier_wait(mbar.iterator + 1, phase)
                    phase = phase ^ 1
                    first, _, _, valid = cute.arch.clc_response(resp[None, 1].iterator)
                    cute.arch.fence_view_async_shared()
                    k += 1
                    if valid != 0:
                        first, r = Int32(first), Int32(0)
                        while r < size:
                            at = q * num_blocks * P + first + r
                            cute.arch.atomic_add(drained.iterator + at, Int32(1))
                            thief[first + r, q] = size
                            r += 1
                    else:
                        k = budget
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

    @cute.jit
    def launch(
        launched: cute.Tensor,
        granted: cute.Tensor,
        drained: cute.Tensor,
        spurious: cute.Tensor,
        thief: cute.Tensor,
        t_request: cute.Tensor,
        t_padding: cute.Tensor,
        t_refused: cute.Tensor,
        q: Int32,
        num_real: Int32,
        num_blocks: Int32,
    ):
        kernel(
            launched,
            granted,
            drained,
            spurious,
            thief,
            t_request,
            t_padding,
            t_refused,
            q,
            num_real,
            num_blocks,
        ).launch(
            grid=(num_blocks * P, 1, 1),
            block=(32, 1, 1),
            smem=SMEM,
            cluster=(P, 1, 1),
            fallback_cluster=None if F is None else (F, 1, 1),
        )

    return launch


def run(P, F, seconds, depth, real_fracs, **kernel_args):
    num_blocks = GRID_CTAS // P
    shape = (depth, num_blocks * P)  # launches are queued back to back, `depth` at a time
    counts = [torch.zeros(shape, dtype=torch.int32, device="cuda") for _ in range(5)]
    times = [torch.zeros(shape, dtype=torch.int64, device="cuda") for _ in range(3)]
    launched, granted, drained, spurious, thief = counts
    t_request, t_padding, t_refused = times
    tensors = [from_dlpack(t.t()) for t in (*counts, *times)]
    fn = cute.compile(
        make_launch(P, F, **kernel_args), *tensors, Int32(0), Int32(1), Int32(num_blocks)
    )
    block = torch.arange(shape[1], device="cuda") // P
    names = (
        "launches",
        "drained",
        "closure",
        "killed",
        "late",
        "late>P",
        "part>P",
        "refused",
        "spurious",
    )
    total = dict.fromkeys(names, 0)
    t_end = time.time() + seconds
    while time.time() < t_end:
        num_real = int(num_blocks * real_fracs[total["launches"] // depth % len(real_fracs)])
        for t in counts:
            t.zero_()
        t_padding.fill_(NEVER)
        t_refused.fill_(NEVER)
        for q in range(depth):
            fn(*tensors, Int32(q), Int32(num_real), Int32(num_blocks))
        torch.cuda.synchronize()

        real, got, to_preferred = block < num_real, granted > 0, thief == P
        saw_padding = torch.where(to_preferred, t_padding, NEVER).amin(1, keepdim=True)
        late = got & real & (t_request > saw_padding)
        whole = (to_preferred & (granted + drained > 0)).view(depth, num_blocks, P)
        pending = (got & (t_request > t_refused.amin(1, keepdim=True))).view(whole.shape)
        for name, bad in (
            ("closure", launched + granted + drained != 1),
            ("drained", drained > 0),
            ("killed", (drained > 0) & real),
            ("late", late),
            ("late>P", late & to_preferred),
            ("part>P", whole.any(2) & ~whole.all(2)),
            ("refused", pending.any(2) & ~pending.all(2)),
        ):
            total[name] += int(bad.sum())
        total["spurious"] += int(spurious.sum())
        total["launches"] += depth
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=20, help="per experiment")
    ap.add_argument("--depth", type=int, default=20, help="launches queued back to back")
    ap.add_argument("--contend", action="store_true", help="time-slice with a second process")
    args = ap.parse_args()
    padded = dict(real_fracs=(0.95, 0.7, 0.5), drain=True)
    experiments = {
        "drain": dict(**padded, early=0, retries=0, fallback_slowdown=1),
        "refuse": dict(real_fracs=(1,), drain=False, early=0, retries=300, fallback_slowdown=20),
        "control": dict(**padded, early=20, retries=0, fallback_slowdown=1),
    }
    failures, refused, late = [], 0, 0
    with co_tenant(args.contend):
        for P, F in SHAPES:
            for name, kw in experiments.items():
                res = run(P, F, args.seconds, args.depth, **kw)
                label = f"P={P} F={F or '-'} {name}"
                print(f"{label:16s}", *(f"{k}={v}" for k, v in res.items()), flush=True)
                must_be_0 = ["closure", "part>P"]
                if name == "control":
                    if res["killed"] == 0:
                        failures.append(f"{label}: nothing killed, the probe is blind")
                else:
                    must_be_0 += ["killed", "late>P"]
                    refused, late = refused + res["refused"], late + res["late"]
                failures += [f"{label}: {k}={res[k]}" for k in must_be_0 if res[k]]
    if not (refused and late):
        failures.append("no leftover part was ever pending: this run says nothing about them")
    print("UNSAFE or inconclusive:\n  " + "\n  ".join(failures) if failures else "SAFE")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
