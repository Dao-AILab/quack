"""Small pinned numerical workloads for `qk capture --suite gemm-epi`."""

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from cuda.bindings import driver as cu

from quack import copy_utils
from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm, gemm_act


def trace_copies():
    # This file runs once in a disposable process, possibly against a revision
    # predating qk. Load the same observer on both sides, not the revision's.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from qk.layout import from_cute

    layouts = {}

    def wrap(original, side):
        index = 0

        def capture(copy, tensor, *args, **kwargs):
            nonlocal index
            result = original(copy, tensor, *args, **kwargs)
            if len(tensor.layout.shape) == 3:
                # TV on the register side, physical offsets on the SMEM side.
                layouts[f"{side}:{index}"] = from_cute(
                    tensor, copy=copy, side="src" if side == "store" else "dst"
                )
                index += 1
            return result

        return capture

    for side, name in (
        ("load", "partition_S_position_independent"),
        ("store", "partition_D_position_independent"),
    ):
        setattr(copy_utils, name, wrap(getattr(copy_utils, name), side))
    return layouts


def launch_info(launch):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        outputs = launch()
    graph.replay()
    torch.cuda.synchronize()
    status, nodes, count = cu.cuGraphGetNodes(cu.CUgraph(graph.raw_cuda_graph()), 8)
    if status or count != 1:
        raise RuntimeError(f"expected a single graph node: {status}, {count}")
    status, node = cu.cuGraphKernelNodeGetParams(nodes[0])
    if status:
        raise RuntimeError(f"cannot query launch: {status}")
    threads = node.blockDimX * node.blockDimY * node.blockDimZ
    status, blocks = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        node.func, threads, node.sharedMemBytes
    )
    if status:
        raise RuntimeError(f"cannot query occupancy: {status}")
    return outputs, dict(threads=threads, dynamic_smem=node.sharedMemBytes, max_ctas_per_sm=blocks)


def main(case):
    torch.manual_seed(2026)
    cap = torch.cuda.get_device_capability()
    cfg = GemmConfig(
        tile_m=128,
        tile_n=128,
        cluster_m=1,
        device_capacity=cap[0],
        pingpong=cap[0] == 9,
        is_dynamic_persistent=cap[0] in (10, 11),
    )
    m, n, k = 272, 304, 256
    # Small integral products keep the reference exact, including the gated result.
    tensor = lambda *shape: torch.randint(-2, 3, shape, dtype=torch.bfloat16, device="cuda")
    a, b = tensor(m, k), tensor(n, k).T
    ref = a.float() @ b.float()
    c = tensor(m, n) if case == "add" else None
    if c is not None:
        ref += c.float()

    def launch():
        if case == "reglu":
            return gemm_act(a, b, activation="reglu", config=cfg)
        return gemm(a, b, c=c, config=cfg), None

    def check(pre, post):
        torch.testing.assert_close(pre, ref.bfloat16(), atol=0, rtol=0)
        if case == "reglu":
            expected = ref[:, ::2].relu() * ref[:, 1::2]
            torch.testing.assert_close(post, expected.bfloat16(), atol=0, rtol=0)

    layouts = trace_copies()
    check(*launch())
    outputs, resources = launch_info(launch)
    check(*outputs)
    meta = dict(
        config=asdict(cfg),
        mnk=(m, n, k),
        dtype=str(a.dtype),
        seed=2026,
        device=torch.cuda.get_device_name(),
        capability=cap,
        reference="exact",
        layouts=layouts,
        resources=resources,
    )
    (Path(os.environ["CUTE_DSL_DUMP_DIR"]) / "metadata.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main(sys.argv[1])
