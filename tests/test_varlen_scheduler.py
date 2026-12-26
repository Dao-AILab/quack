"""VarlenMTileScheduler decode against a Python reference, for every work index of batch
layouts that stress the cu_seqlens window scan and the cached raster-group reciprocal."""

import pytest
import torch

import cutlass.cute as cute
from cutlass import Int32
from cutlass.cute.runtime import from_dlpack

from quack.tile_scheduler import (
    RasterOrderOption,
    VarlenMTileScheduler,
    VarlenMTileSchedulerArguments,
)

BLOCK = 128
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cute.kernel
def _decode(params: VarlenMTileScheduler.Params, ids: cute.Tensor, out: cute.Tensor, n: Int32):
    sched = VarlenMTileScheduler.create(params)
    i = Int32(0)
    while i < n:
        tile = sched._decode_clc_grant(ids[i], Int32(0), Int32(0), Int32(1))
        pid_m, pid_n, _, batch = tile.tile_idx
        if cute.arch.lane_idx() == 0:
            out[i, 0] = pid_m
            out[i, 1] = pid_n
            out[i, 2] = batch
            out[i, 3] = Int32(tile.is_valid_tile)
        i += 1


def _launch(raster, permuted):
    @cute.jit
    def launch(
        cu, perm, ids, out, n: Int32, num_batch: Int32, total_m: Int32, ncl_n: Int32, width: Int32
    ):
        params = VarlenMTileScheduler.to_underlying_arguments(
            VarlenMTileSchedulerArguments(
                (None, ncl_n, num_batch),
                total_m,
                cu,
                raster,
                width,
                (BLOCK, 1),
                (1, 1, 1),
                batch_idx_permute=perm if permuted else None,
            )
        )
        _decode(params, ids, out, n).launch(grid=(1, 1, 1), block=(32, 1, 1))

    return launch


def _reference(lens, perm, ncl_n, width, along_n, ids):
    m_clusters = [-(-lens[b] // BLOCK) for b in perm]
    starts = [0]
    for m in m_clusters:
        starts.append(starts[-1] + m * ncl_n)
    out = []
    step = 0
    for i in ids:
        if i >= starts[-1]:
            out.append((0, 0, 0, 0))
            continue
        step = 0 if i < starts[step] else step
        while starts[step + 1] <= i:
            step += 1
        m = m_clusters[step]
        n_fast, n_slow = (ncl_n, m) if along_n else (m, ncl_n)
        w = min(width, n_fast)
        group, rest = divmod(i - starts[step], w * n_slow)
        slow, fast = divmod(rest, min(w, n_fast - group * w))
        slow = n_slow - 1 - slow if group % 2 else slow
        fast += group * w
        out.append((slow, fast, perm[step], 1) if along_n else (fast, slow, perm[step], 1))
    return out


LENS = {
    "mixed": [1, 128, 129, 0, 0, 1000, 127, 0, 5000, 256],
    "one_batch": [3000],
    "empty": [0, 0, 0],
    "windows": [0] * 31 + [300] + [0] * 61 + [1, 200] + [0] * 40 + [129] + [0] * 5,
    "many_small": [(37 * i) % 300 for i in range(150)],
    "huge": [2**30, 5, 2**30 - 1000],
}


@requires_cuda
@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("raster", [RasterOrderOption.AlongN, RasterOrderOption.AlongM])
def test_varlen_decode_matches_reference(raster, permuted):
    gen = torch.Generator().manual_seed(0)
    # Fixed-size buffers, so one compiled launcher serves every case.
    cu_dev, perm_dev = (torch.zeros(256, dtype=torch.int32, device="cuda") for _ in range(2))
    ids_dev = torch.zeros(20000, dtype=torch.int32, device="cuda")
    out = torch.zeros((20000, 4), dtype=torch.int32, device="cuda")
    tensors = [from_dlpack(t) for t in (cu_dev, perm_dev, ids_dev, out)]
    fn = cute.compile(_launch(raster, permuted), *tensors, *(Int32(1) for _ in range(5)))
    for name, lens in LENS.items():
        cu = torch.tensor([0] + lens, dtype=torch.int64).cumsum(0)
        perm = torch.randperm(len(lens), generator=gen) if permuted else torch.arange(len(lens))
        # Poison past the last offset: reading it would overflow the window's prefix sum.
        cu_dev[::2], cu_dev[1::2] = 0, 2**31 - 1
        cu_dev[: len(cu)].copy_(cu)
        perm_dev[: len(perm)].copy_(perm)
        for ncl_n, width in ((1, 8), (7, 8), (8, 8), (19, 8), (24, 8), (100, 3), (19, 64)):
            total = sum(-(-x // BLOCK) for x in lens) * ncl_n
            top = min(total + 3, 2**31 - 1)
            if total < 19000:
                up = torch.arange(top)
            else:  # the ends of the range, and a random sample of it
                up = torch.cat([torch.arange(500), torch.arange(top - 500, top)])
                up = torch.cat([up, torch.randint(0, top, (3000,), generator=gen)]).sort().values
            # Ascending as granted, strided as by a wave of clusters, and going backwards.
            valid = up[up < total]
            shuffled = valid[torch.randperm(len(valid), generator=gen)][:2000]
            for ids in (up, up[::13], shuffled):
                if len(ids) == 0:
                    continue
                ids_dev[: len(ids)].copy_(ids)
                out.fill_(-1)
                scalars = (len(ids), len(lens), int(cu[-1]), ncl_n, width)
                fn(*tensors, *(Int32(x) for x in scalars))
                got = out[: len(ids)].cpu()
                assert (got[:, 3] >= 0).all(), "decode kernel did not run"
                ref = torch.tensor(
                    _reference(
                        lens,
                        perm.tolist(),
                        ncl_n,
                        width,
                        raster == RasterOrderOption.AlongN,
                        ids.tolist(),
                    ),
                    dtype=torch.int32,
                )
                got[got[:, 3] == 0] = 0  # the coordinates of an invalid tile are garbage
                assert torch.equal(got, ref), (name, ncl_n, width)
