# Copyright (c) 2026, QuACK team.
"""SM100 GEMMs whose staged K-major B smem layout CuTeDSL's slice_ can't take apart.

GemmSm100 used to drop the stage mode of the A / B smem layouts with cute.slice_, which aborts the
process (SIGABRT while tracing, NVIDIA/cutlass#3454, #3784) for swizzled layouts with some row
counts: K-major 16-bit B with an odd multiple of 8 columns per CTA (tile_n 24, 40, ... at 1-CTA,
48, 80, ... at 2-CTA) and K-major tf32 B with a multiple of 8 above 32 that isn't a multiple of 32
(tile_n 40, 48, ... at 1-CTA, and 160 / 224 at 2-CTA, which are in the autotune list).
"""

import pytest
import torch

from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm

requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 11),
    reason="SM100-family tcgen05 GEMM",
)

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "tf32": torch.float32}
# (dtype, swap_ab, tile_m, cluster_m, tile_n); cluster_m 2 selects the 2-CTA MMA
CASES = [
    ("bf16", False, 128, 1, 24),
    ("bf16", False, 128, 1, 40),
    ("bf16", False, 256, 2, 48),
    ("bf16", False, 128, 2, 80),
    ("bf16", True, 128, 1, 24),
    ("bf16", True, 256, 2, 48),
    ("fp16", False, 128, 1, 40),
    ("tf32", False, 128, 1, 40),
    ("tf32", False, 128, 1, 48),
    ("tf32", False, 128, 2, 160),
    ("tf32", False, 256, 2, 160),
    ("tf32", False, 256, 2, 224),
]


@requires_sm100
@pytest.mark.parametrize("dt,swap_ab,tile_m,cluster_m,tile_n", CASES)
def test_gemm_k_major_b_staged_layout(dt, swap_ab, tile_m, cluster_m, tile_n):
    M, N, K = 300, 1000, 512  # ragged on both sides
    torch.manual_seed(0)
    A = (torch.randn(M, K, device="cuda") / 4).to(DTYPES[dt])
    B = (torch.randn(N, K, device="cuda") / 4).to(DTYPES[dt]).mT  # k-major
    cfg = GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        swap_ab=swap_ab,
        pingpong=False,
        is_dynamic_persistent=True,
        device_capacity=torch.cuda.get_device_capability()[0],
    )
    out_dtype = torch.float32 if dt == "tf32" else torch.bfloat16
    out = gemm(A, B, out_dtype=out_dtype, config=cfg, tuned=False)
    ref = A.float() @ B.float()
    assert ((out.float() - ref).norm() / ref.norm()).item() < 2e-2
