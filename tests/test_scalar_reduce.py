# Copyright (c) 2026, Tri Dao.
"""Numerical tests for ScalarReduce and LLM training-dynamics stats epilogues."""

import math

import pytest
import torch
import torch.nn.functional as F

from quack.gemm_config import GemmConfig, SplitKMode, cta_tile_shape_m, default_config
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.library import (
    dswiglu_stats_epi,
    linear_stats_epi,
    lse_stats_epi,
    scaled_mm_stats_epi,
    swiglu_stats_epi,
)
from quack.epilogue.ops import (
    ColVecReduce,
    DStore,
    RowVecReduce,
    ScalarReduce,
    TileLoad,
    TileStore,
)
from quack.epilogue.math import pack, unpack
from quack.gemm_runtime.autotune import sink_arg_shapes, slice_sinks

_IS_SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
_IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


@gemm_epilogue(reduces={"scalar_max": ScalarReduce("scalar_max", combine="max")})
def _scalar_max_epi(acc):
    return {"D": acc, "scalar_max": acc}


@gemm_epilogue(reduces={"sqsum": ScalarReduce("sqsum", scaled=True)})
def _scalar_sqsum_dless_epi(acc):
    return {"sqsum": (acc, acc)}


@gemm_epilogue(
    reduces={
        "sqsum": ScalarReduce("sqsum", transform="sq"),
        "amax": ScalarReduce("amax", combine="max", transform="abs"),
    }
)
def _scalar_stats_varlen_epi(acc):
    return {"D": acc, "sqsum": acc, "amax": acc}


@gemm_epilogue(
    reduces={
        "s_add": ScalarReduce("s_add", combine="add", mask_oob=True),
        "s_sq": ScalarReduce("s_sq", transform="sq", mask_oob=True),
        "s_am": ScalarReduce("s_am", combine="max", transform="abs", mask_oob=True),
        "s_l1": ScalarReduce("s_l1", transform="abs", mask_oob=True),
    }
)
def _scalar_nonzero_mask_oob_epi(acc):
    y = acc + 1.0
    return {"D": y, "s_add": y, "s_sq": y, "s_am": y, "s_l1": y}


@gemm_epilogue(
    reduces={
        "col_sq": ColVecReduce("col_sq", transform="sq"),
        "row_l1": RowVecReduce("row_l1", transform="abs"),
    }
)
def _vec_transform_epi(acc):
    return {"D": acc, "col_sq": acc, "row_l1": acc}


@gemm_epilogue(
    outputs=(TileStore("postact", elems_per_acc=0.5),),
    reduces={
        "g_scaled": ScalarReduce("g_scaled", combine="add", scaled=True, elems_per_acc=0.5),
        "g_max": ScalarReduce("g_max", combine="max", elems_per_acc=0.5),
    },
    mode="acc_pair",
)
def _scalar_gated_scaled_max_epi(acc):
    g, u = unpack(acc)
    out = g + u
    return {"postact": out, "g_scaled": (out, out), "g_max": out}


@gemm_epilogue(
    ops={"preact": TileLoad("preact", elems_per_acc=2)},
    outputs=(DStore(elems_per_acc=2),),
    reduces={"p_max": ScalarReduce("p_max", combine="max", elems_per_acc=2, check_oob=False)},
)
def _scalar_packed_max_no_oob_epi(acc, preact):
    x, y = unpack(preact)
    d = pack(x + acc, y - acc)
    return {"D": d, "p_max": d}


@gemm_epilogue(
    reduces={
        "s_min": ScalarReduce("s_min", combine="min"),
        "s_amin": ScalarReduce("s_amin", combine="min", transform="abs"),
        "c_min": ColVecReduce("c_min", combine="min"),
        "r_amin": RowVecReduce("r_amin", combine="min", transform="abs"),
    }
)
def _min_reduce_epi(acc):
    return {"D": acc, "s_min": acc, "s_amin": acc, "c_min": acc, "r_amin": acc}


@gemm_epilogue(
    reduces={
        "amax": ScalarReduce("amax", combine="max", transform="abs", atomic=True),
        "smax": ScalarReduce("smax", combine="max", atomic=True),
    }
)
def _atomic_max_epi(acc):
    return {"D": acc, "amax": acc, "smax": acc}


@gemm_epilogue(reduces={"amax": ScalarReduce("amax", combine="max", transform="abs", atomic=True)})
def _atomic_amax_varlen_epi(acc):
    return {"D": acc, "amax": acc}


def _ref_gemm(A, B):
    return torch.matmul(A.float(), B.float().mT)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("m,n,k", [(256, 256, 256), (300, 312, 128)])
@pytest.mark.parametrize("cluster_m", [1, 2] if _IS_SM100 else [1])
def test_linear_stats_epi_partials(batched, m, n, k, cluster_m):
    torch.manual_seed(0)
    if batched:
        A = torch.randn(2, m, k, dtype=torch.bfloat16, device="cuda") * 0.1
        B = torch.randn(2, n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    else:
        A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
        B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1

    tile_M = 128 * cluster_m if _IS_SM100 else 128
    tile_N = 128
    cta_tile_M = 128

    D = torch.empty((*A.shape[:-1], n), dtype=torch.bfloat16, device="cuda")
    m_tiles = (m + cta_tile_M - 1) // cta_tile_M
    n_tiles = (n + tile_N - 1) // tile_N
    part_shape = (2, m_tiles, n_tiles) if batched else (m_tiles, n_tiles)
    sqsum = torch.empty(part_shape, dtype=torch.float32, device="cuda")
    amax = torch.empty(part_shape, dtype=torch.float32, device="cuda")

    linear_stats_epi(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=tile_M,
            tile_n=tile_N,
            cluster_m=cluster_m,
            pingpong=False,
            is_dynamic_persistent=False,
        ),
        sqsum=sqsum,
        amax=amax,
    )

    ref = _ref_gemm(A, B)
    torch.testing.assert_close(D.float(), ref, atol=2e-2, rtol=2e-2)

    for tm in range(m_tiles):
        r0, r1 = tm * cta_tile_M, min((tm + 1) * cta_tile_M, m)
        for tn in range(n_tiles):
            c0, c1 = tn * tile_N, min((tn + 1) * tile_N, n)
            tile_ref = ref[..., r0:r1, c0:c1]
            torch.testing.assert_close(
                sqsum[..., tm, tn], (tile_ref * tile_ref).sum(dim=(-2, -1)), atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(
                amax[..., tm, tn], tile_ref.abs().amax(dim=(-2, -1)), atol=1e-3, rtol=1e-3
            )

    torch.testing.assert_close(
        sqsum.sum(dim=(-2, -1)), (ref * ref).sum(dim=(-2, -1)), atol=2e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        amax.amax(dim=(-2, -1)), ref.abs().amax(dim=(-2, -1)), atol=1e-3, rtol=1e-3
    )


@pytest.mark.parametrize("has_c", [False, True])
@pytest.mark.parametrize("want_sinks", [(), ("sqsum",), ("amax",), ("sqsum", "amax")])
def test_linear_stats_epi_optional_and_residual(has_c, want_sinks):
    torch.manual_seed(1)
    m, n, k = 300, 312, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    C = torch.randn(m, n, dtype=torch.bfloat16, device="cuda") * 0.2 if has_c else None

    res = linear_stats_epi(A, B.mT, c=C, want_sinks=want_sinks, tuned=False)
    ref = _ref_gemm(A, B) + (C.float() if has_c else 0.0)
    torch.testing.assert_close(res["D"].float(), ref, atol=2e-2, rtol=2e-2)

    if "sqsum" in want_sinks:
        assert res["sqsum"].shape == ()
        torch.testing.assert_close(res["sqsum"], (ref * ref).sum(), atol=5e-2, rtol=1e-2)
    else:
        assert "sqsum" not in res
    if "amax" in want_sinks:
        assert res["amax"].shape == ()
        torch.testing.assert_close(res["amax"], ref.abs().amax(), atol=2e-3, rtol=1e-3)
    else:
        assert "amax" not in res


def test_scaled_mm_stats_epi():
    torch.manual_seed(10)
    m, n, k = 300, 312, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    sa = torch.rand(1, m, dtype=torch.float32, device="cuda") + 0.5
    sb = torch.rand(1, n, dtype=torch.float32, device="cuda") + 0.5

    res = scaled_mm_stats_epi(
        A.unsqueeze(0),
        B.unsqueeze(0).mT,
        sa=sa,
        sb=sb,
        want_sinks=("sqsum", "amax"),
        tuned=False,
    )
    ref = _ref_gemm(A.unsqueeze(0), B.unsqueeze(0)) * sa.unsqueeze(-1) * sb.unsqueeze(-2)
    torch.testing.assert_close(res["D"].float(), ref, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(res["sqsum"], (ref * ref).sum(dim=(-2, -1)), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(res["amax"], ref.abs().amax(dim=(-2, -1)), atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("m,n,k", [(256, 256, 128), (300, 320, 128)])
def test_swiglu_stats_epi(m, n, k):
    torch.manual_seed(11)
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(2 * n, k, dtype=torch.bfloat16, device="cuda") * 0.1

    res = swiglu_stats_epi(A, B.mT, want_sinks=("sqsum", "amax"), tuned=False)
    ref_pre = _ref_gemm(A, B)
    gate, up = ref_pre[:, 0::2], ref_pre[:, 1::2]
    ref_post = F.silu(gate) * up

    torch.testing.assert_close(res["D"].float(), ref_pre, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["postact"].float(), ref_post, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["sqsum"], (ref_post * ref_post).sum(), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(res["amax"], ref_post.abs().amax(), atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("m,n,k", [(256, 256, 128), (300, 312, 128)])
def test_dswiglu_stats_epi(m, n, k):
    torch.manual_seed(12)
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    C = torch.randn(m, 2 * n, dtype=torch.bfloat16, device="cuda") * 0.5

    res = dswiglu_stats_epi(A, B.mT, preact=C, want_sinks=("sqsum", "amax"), tuned=False)

    dout = _ref_gemm(A, B)
    x = C[:, 0::2].float().detach().requires_grad_(True)
    y = C[:, 1::2].float().detach().requires_grad_(True)
    out = F.silu(x) * y
    out.backward(dout)
    ref_dpre = torch.stack([x.grad, y.grad], dim=-1).reshape(m, 2 * n)

    torch.testing.assert_close(res["D"].float(), ref_dpre, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["postact"].float(), out.detach(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["sqsum"], (ref_dpre * ref_dpre).sum(), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(res["amax"], ref_dpre.abs().amax(), atol=2e-3, rtol=1e-3)


def test_lse_stats_epi():
    torch.manual_seed(13)
    m, n, k = 300, 312, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.2
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.2

    res = lse_stats_epi(A, B.mT, want_sinks=("sqsum", "amax"), tuned=False)
    ref = _ref_gemm(A, B)
    ref_lse = torch.logsumexp(ref, dim=-1)

    torch.testing.assert_close(res["D"].float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["lse"], ref_lse, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["sqsum"], (ref * ref).sum(), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(res["amax"], ref.abs().amax(), atol=2e-3, rtol=1e-3)


def test_scalar_reduce_max_ragged_oob_negative():
    """Ragged M and N with strictly negative outputs: OOB zeros must NOT win."""
    torch.manual_seed(2)
    m, n, k = 197, 208, 128
    A = torch.rand(m, k, dtype=torch.bfloat16, device="cuda") + 0.5
    B = -(torch.rand(n, k, dtype=torch.bfloat16, device="cuda") + 0.5)

    res = _scalar_max_epi(A, B.mT, tuned=False)
    ref = _ref_gemm(A, B)
    assert ref.max().item() < -1.0
    torch.testing.assert_close(res["scalar_max"], ref.amax(), atol=1e-1, rtol=1e-2)


def test_scalar_reduce_dless_persistent():
    """Multi-wave D-less ScalarReduce verifies per-tile partials across waves."""
    torch.manual_seed(3)
    m, n, k = 4096, 4096, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.05
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
    tile_M = 256 if _IS_SM100 else 128
    cluster_M = 2 if _IS_SM100 else 1
    tile_N = 128
    cta_tile_M = 128
    sqsum = torch.empty((m // cta_tile_M, n // tile_N), dtype=torch.float32, device="cuda")

    _scalar_sqsum_dless_epi(
        A,
        B.mT,
        out={},
        config=GemmConfig(
            tile_m=tile_M,
            tile_n=tile_N,
            cluster_m=cluster_M,
            pingpong=False,
            is_dynamic_persistent=False,
        ),
        store_d=False,
        sqsum=sqsum,
    )
    ref = _ref_gemm(A, B)
    ref_tiles = (ref * ref).view(m // cta_tile_M, cta_tile_M, n // tile_N, tile_N).sum(dim=(1, 3))
    torch.testing.assert_close(sqsum, ref_tiles, atol=5e-2, rtol=1e-2)


def test_scalar_reduce_varlen_m():
    """varlen_m per-sequence ScalarReduce finalization for sqsum and amax,
    including an empty sequence."""
    torch.manual_seed(4)
    seqlens = [100, 0, 260, 150]
    total_m = sum(seqlens)
    n, k = 312, 128
    cu_seqlens_m = torch.tensor([0, 100, 100, 360, 510], dtype=torch.int32, device="cuda")
    A = torch.randn(total_m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(len(seqlens), n, k, dtype=torch.bfloat16, device="cuda") * 0.1

    res = _scalar_stats_varlen_epi(A, B.mT, cu_seqlens_m=cu_seqlens_m, tuned=False)
    assert res["sqsum"].shape == (len(seqlens),)
    assert res["amax"].shape == (len(seqlens),)
    for b, (s, e) in enumerate(zip(cu_seqlens_m[:-1].tolist(), cu_seqlens_m[1:].tolist())):
        if s == e:
            assert res["sqsum"][b].item() == 0.0
            assert res["amax"][b].item() == 0.0
            continue
        ref = _ref_gemm(A[s:e], B[b])
        torch.testing.assert_close(res["D"][s:e].float(), ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(res["sqsum"][b], (ref * ref).sum(), atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(res["amax"][b], ref.abs().amax(), atol=2e-3, rtol=1e-3)


def test_varlen_segmented_finalize_independence():
    """Sequences must not contaminate each other (large/small, inf, empty, gap & tail poison)."""
    cu = torch.tensor([0, 128, 128, 256], dtype=torch.int32, device="cuda")
    # Closed-form starts = floor(cu[:-1]/128) + b = [0, 2, 3], tiles = [1, 0, 1]:
    # seq 0 owns row 0; row 1 is a boundary gap; row 2 is empty seq 1; seq 2 owns row 3;
    # row 4 is an unused tail row. Poison all unused rows (1, 2, 4).
    partials_big = torch.tensor(
        [[float(2**28)], [float("nan")], [float("inf")], [1.0], [float("nan")]],
        dtype=torch.float32,
        device="cuda",
    )
    op_sq = ScalarReduce("sq", transform="sq")
    out_big = op_sq.host_finalize_varlen(partials_big, cu, 128)
    assert out_big.tolist() == [float(2**28), 0.0, 1.0]

    partials_inf = torch.tensor(
        [[float("inf")], [float("nan")], [float("nan")], [1.0], [float("inf")]],
        dtype=torch.float32,
        device="cuda",
    )
    out_inf = op_sq.host_finalize_varlen(partials_inf, cu, 128)
    assert math.isinf(out_inf[0].item()) and out_inf[1].item() == 0.0 and out_inf[2].item() == 1.0

    op_am = ScalarReduce("am", combine="max", transform="abs")
    out_am = op_am.host_finalize_varlen(partials_inf, cu, 128)
    assert math.isinf(out_am[0].item()) and out_am[1].item() == 0.0 and out_am[2].item() == 1.0

    op_row = RowVecReduce("rw", combine="add")
    row_p = torch.tensor(
        [
            [float(2**28), float("inf")],
            [float("nan"), float("nan")],
            [float("inf"), float("nan")],
            [1.0, 2.0],
            [float("nan"), float("nan")],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    out_row = op_row.host_finalize_varlen(row_p, cu, 128)
    assert out_row[0, 0].item() == float(2**28) and math.isinf(out_row[0, 1].item())
    assert out_row[1].tolist() == [0.0, 0.0]
    assert out_row[2].tolist() == [1.0, 2.0]


def test_scalar_reduce_mask_oob_nonzero_fn():
    """Non-zero-preserving epilogue (acc + 1) on ragged M/N with mask_oob=True."""
    torch.manual_seed(14)
    m, n, k = 300, 312, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1

    res = _scalar_nonzero_mask_oob_epi(A, B.mT, tuned=False)
    ref = _ref_gemm(A, B) + 1.0
    torch.testing.assert_close(res["D"].float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["s_add"], ref.sum(), atol=1.0, rtol=1e-2)
    torch.testing.assert_close(res["s_sq"], (ref * ref).sum(), atol=2.0, rtol=1e-2)
    torch.testing.assert_close(res["s_am"], ref.abs().amax(), atol=2e-3, rtol=1e-3)
    torch.testing.assert_close(res["s_l1"], ref.abs().sum(), atol=1.0, rtol=1e-2)


def test_vec_reduce_transform_sq_and_abs():
    """Uniform transform='sq' / transform='abs' on ColVecReduce and RowVecReduce."""
    torch.manual_seed(18)
    m, n, k = 300, 312, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1

    res = _vec_transform_epi(A, B.mT, tuned=False)
    ref = _ref_gemm(A, B)
    torch.testing.assert_close(res["col_sq"], (ref * ref).sum(dim=-1), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(res["row_l1"], ref.abs().sum(dim=0), atol=5e-2, rtol=1e-2)


def test_scalar_reduce_nan_propagation():
    """Divergent NaN (mixed or all-NaN tile) must propagate to sqsum, amax, and max."""
    m, n, k = 256, 256, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    # Mixed NaN: single NaN in A poisons row 0
    A_mix = A.clone()
    A_mix[0, 0] = float("nan")
    res_mix = linear_stats_epi(A_mix, B.mT, want_sinks=("sqsum", "amax"), tuned=False)
    assert torch.isnan(res_mix["sqsum"]).item()
    assert torch.isnan(res_mix["amax"]).item()
    res_max = _scalar_max_epi(A_mix, B.mT, tuned=False)
    assert torch.isnan(res_max["scalar_max"]).item()

    # All-NaN tile must also report NaN, never 0 or -inf
    A_all = torch.full((m, k), float("nan"), dtype=torch.bfloat16, device="cuda")
    res_all = linear_stats_epi(A_all, B.mT, want_sinks=("sqsum", "amax"), tuned=False)
    assert torch.isnan(res_all["sqsum"]).item()
    assert torch.isnan(res_all["amax"]).item()
    res_all_max = _scalar_max_epi(A_all, B.mT, tuned=False)
    assert torch.isnan(res_all_max["scalar_max"]).item()


def test_scalar_reduce_gated_scaled_and_max():
    """gated=True with scaled=True and combine='max' on ragged M/N."""
    torch.manual_seed(15)
    m, n, k = 300, 320, 128
    A = torch.rand(m, k, dtype=torch.bfloat16, device="cuda") + 0.5
    B = -(torch.rand(2 * n, k, dtype=torch.bfloat16, device="cuda") + 0.5)

    res = _scalar_gated_scaled_max_epi(A, B.mT, tuned=False)
    ref_pre = _ref_gemm(A, B)
    ref_out = ref_pre[:, 0::2] + ref_pre[:, 1::2]
    assert ref_out.max().item() < -1.0
    torch.testing.assert_close(res["g_scaled"], (ref_out * ref_out).sum(), atol=5.0, rtol=1e-2)
    torch.testing.assert_close(res["g_max"], ref_out.amax(), atol=2e-1, rtol=1e-2)


def test_scalar_reduce_packed_max_no_oob():
    """packed=True with combine='max', check_oob=False on tile-divisible shape."""
    torch.manual_seed(16)
    m, n, k = 256, 256, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    C = torch.randn(m, 2 * n, dtype=torch.bfloat16, device="cuda") * 0.5

    res = _scalar_packed_max_no_oob_epi(A, B.mT, preact=C, tuned=False)
    acc_ref = _ref_gemm(A, B)
    d_ref = torch.stack([C[:, 0::2].float() + acc_ref, C[:, 1::2].float() - acc_ref], dim=-1)
    torch.testing.assert_close(res["p_max"], d_ref.amax(), atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(not _IS_SM100, reason="SM100 2-CTA cta_tile_M=64 test")
def test_scalar_reduce_sm100_2cta_cta_m64():
    """SM100 2-CTA MMA with tile_M=128, cluster_M=2 (cta_tile_M=64)."""
    torch.manual_seed(17)
    m, n, k = 300, 312, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    D = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    m_tiles = (m + 63) // 64
    n_tiles = (n + 127) // 128
    sq = torch.empty((m_tiles, n_tiles), dtype=torch.float32, device="cuda")
    am = torch.empty((m_tiles, n_tiles), dtype=torch.float32, device="cuda")

    linear_stats_epi(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=128, tile_n=128, cluster_m=2, pingpong=False, is_dynamic_persistent=False
        ),
        sqsum=sq,
        amax=am,
    )
    ref = _ref_gemm(A, B)
    torch.testing.assert_close(sq.sum(), (ref * ref).sum(), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(am.amax(), ref.abs().amax(), atol=2e-3, rtol=1e-3)


def test_scalar_reduce_host_validate():
    m, n, k = 256, 256, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    D = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    # A 2x2 partial grid on every arch. A two-CTA 128-row tile on SM100
    # would need four rows and fail shape validation before dtype/stride.
    cfg = GemmConfig(
        tile_m=128, tile_n=128, cluster_m=1, pingpong=False, is_dynamic_persistent=False
    )
    bad_dtype = torch.empty((2, 2), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="must be float32"):
        linear_stats_epi(A, B.mT, out={"D": D}, config=cfg, sqsum=bad_dtype)
    bad_stride = torch.empty((2, 2), dtype=torch.float32, device="cuda").T
    with pytest.raises(ValueError, match="unit inner stride"):
        linear_stats_epi(A, B.mT, out={"D": D}, config=cfg, sqsum=bad_stride)


@pytest.mark.parametrize("mode", [SplitKMode.SERIAL, SplitKMode.PARALLEL])
def test_scalar_reduce_split_k(mode):
    torch.manual_seed(6)
    m, n, k = 256, 256, 1024
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.05
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05

    res = linear_stats_epi(
        A, B.mT, want_sinks=("sqsum", "amax"), tuned=False, split_k=2, split_k_mode=mode
    )
    ref = _ref_gemm(A, B)
    torch.testing.assert_close(res["D"].float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res["sqsum"], (ref * ref).sum(), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(res["amax"], ref.abs().amax(), atol=2e-3, rtol=1e-3)


def test_scalar_reduce_torch_compile():
    torch.manual_seed(7)
    m, n, k = 300, 312, 128
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1

    @torch.compile(fullgraph=True)
    def fn(a, b):
        out = linear_stats_epi(a, b, want_sinks=("sqsum", "amax"), tuned=False)
        return out["D"], out["sqsum"], out["amax"]

    D, sqsum, amax = fn(A, B.mT)
    ref = _ref_gemm(A, B)
    torch.testing.assert_close(D.float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(sqsum, (ref * ref).sum(), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(amax, ref.abs().amax(), atol=2e-3, rtol=1e-3)


@pytest.mark.skipif(not _IS_SM90, reason="SM90 pingpong test")
def test_scalar_stats_sm90_pingpong():
    torch.manual_seed(5)
    m, n, k = 512, 512, 256
    A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    D = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    sqsum = torch.empty((m // 128, n // 128), dtype=torch.float32, device="cuda")
    amax = torch.empty((m // 128, n // 128), dtype=torch.float32, device="cuda")

    linear_stats_epi(
        A,
        B.mT,
        out={"D": D},
        config=GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=True, is_dynamic_persistent=False
        ),
        sqsum=sqsum,
        amax=amax,
    )
    ref = _ref_gemm(A, B)
    torch.testing.assert_close(sqsum.sum(), (ref * ref).sum(), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(amax.amax(), ref.abs().amax(), atol=1e-3, rtol=1e-3)


def test_scalar_reduce_sink_arg_shapes_and_slice():
    """Autotuner worst-case allocation and per-config slicing for ScalarReduce."""
    m, n = 300, 312
    shapes = sink_arg_shapes(linear_stats_epi, m, n, device="cuda")
    assert set(shapes) == {"sqsum", "amax"}
    bufs = {k: torch.empty(s, dtype=torch.float32, device="cuda") for k, s in shapes.items()}
    cfg = default_config("cuda")
    tile_m = cta_tile_shape_m(cfg.tile_m, cfg.cluster_m, cfg.device_capacity)
    views = slice_sinks(linear_stats_epi, bufs, (m,), n, tile_m, cfg.tile_n, None)
    for name in ("sqsum", "amax"):
        assert views[name].shape <= bufs[name].shape
        assert views[name].ndim == 2

    # Run with the sliced (non-contiguous outer-stride) views directly
    torch.manual_seed(8)
    A = torch.randn(m, 128, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(n, 128, dtype=torch.bfloat16, device="cuda") * 0.1
    res = linear_stats_epi(A, B.mT, config=cfg, sqsum=views["sqsum"], amax=views["amax"])
    ref = _ref_gemm(A, B)
    torch.testing.assert_close(res["D"].float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(views["sqsum"].sum(), (ref * ref).sum(), atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(views["amax"].amax(), ref.abs().amax(), atol=2e-3, rtol=1e-3)


def test_scalar_reduce_invalid_config_guards():
    with pytest.raises(ValueError, match="transform='sq' with combine='max'"):
        ScalarReduce("x", combine="max", transform="sq")
    with pytest.raises(ValueError, match="transform='sq' with combine='max'"):
        ColVecReduce("x", combine="max", transform="sq")
    with pytest.raises(ValueError, match="scaled reduces"):
        ScalarReduce("x", transform="sq", scaled=True)
    with pytest.raises(ValueError, match="scaled=True with elems_per_acc=2"):
        ScalarReduce("x", scaled=True, elems_per_acc=2)
    with pytest.raises(ValueError, match="OOB masking"):
        ScalarReduce("x", combine="max", elems_per_acc=2)
    with pytest.raises(ValueError, match="OOB masking"):
        ScalarReduce("x", combine="add", elems_per_acc=2, mask_oob=True)
    with pytest.raises(ValueError, match="mode='acc_pair'"):
        gemm_epilogue(reduces={"x": ScalarReduce("x", elems_per_acc=0.5)})(
            lambda acc: {"D": acc, "x": acc}
        )
    with pytest.raises(ValueError, match="mode='element'"):
        gemm_epilogue(reduces={"x": ScalarReduce("x", elems_per_acc=2)}, mode="acc_pair")(
            lambda acc: {"D": acc, "x": acc}
        )
    with pytest.raises(ValueError, match="atomic=True supports combine='max' only"):
        ScalarReduce("x", combine="add", atomic=True)
    with pytest.raises(ValueError, match="atomic=True supports combine='max' only"):
        ScalarReduce("x", combine="min", atomic=True)


def test_min_reduce_ragged_oob_positive():
    """combine='min' (signed and abs) on ragged M/N with strictly positive outputs:
    OOB zeros must NOT win (masked to +inf)."""
    torch.manual_seed(19)
    m, n, k = 197, 208, 128
    A = torch.rand(m, k, dtype=torch.bfloat16, device="cuda") + 0.5
    B = torch.rand(n, k, dtype=torch.bfloat16, device="cuda") + 0.5

    res = _min_reduce_epi(A, B.mT, tuned=False)
    ref = _ref_gemm(A, B)
    assert ref.min().item() > 1.0
    torch.testing.assert_close(res["s_min"], ref.amin(), atol=1e-1, rtol=1e-2)
    torch.testing.assert_close(res["s_amin"], ref.abs().amin(), atol=1e-1, rtol=1e-2)
    torch.testing.assert_close(res["c_min"], ref.amin(dim=-1), atol=1e-1, rtol=1e-2)
    torch.testing.assert_close(res["r_amin"], ref.abs().amin(dim=0), atol=1e-1, rtol=1e-2)

    # NaN propagation on ScalarReduce(combine="min")
    A_nan = A.clone()
    A_nan[0, 0] = float("nan")
    res_nan = _min_reduce_epi(A_nan, B.mT, tuned=False)
    assert torch.isnan(res_nan["s_min"]).item()
    assert torch.isnan(res_nan["s_amin"]).item()


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("negative_only", [False, True])
def test_scalar_reduce_atomic_max(batched, negative_only):
    """Global atomic max (signed + abs max): dense 2D, batched 3D, strictly negative,
    compose-on-top across multiple GEMMs, and NaN propagation."""
    torch.manual_seed(20)
    m, n, k = 300, 312, 128
    shape_a = (2, m, k) if batched else (m, k)
    shape_b = (2, n, k) if batched else (n, k)
    if negative_only:
        A = torch.rand(shape_a, dtype=torch.bfloat16, device="cuda") + 0.5
        B = -(torch.rand(shape_b, dtype=torch.bfloat16, device="cuda") + 0.5)
    else:
        A = torch.randn(shape_a, dtype=torch.bfloat16, device="cuda") * 0.1
        B = torch.randn(shape_b, dtype=torch.bfloat16, device="cuda") * 0.1

    # 1. Auto-allocated (initialized to 0.0 / -inf)
    res = _atomic_max_epi(A, B.mT, tuned=False)
    ref = _ref_gemm(A, B)
    exp_shape = (2,) if batched else (1,)
    assert res["amax"].shape == exp_shape
    assert res["smax"].shape == exp_shape
    ref_am = ref.abs().amax(dim=(-2, -1)).reshape(exp_shape)
    ref_sm = ref.amax(dim=(-2, -1)).reshape(exp_shape)
    torch.testing.assert_close(res["amax"], ref_am, atol=1e-1 if negative_only else 2e-3, rtol=1e-2)
    torch.testing.assert_close(res["smax"], ref_sm, atol=1e-1 if negative_only else 2e-3, rtol=1e-2)

    # 2. Compose-on-top across two launches into caller-owned buffers
    if not batched and not negative_only:
        A2 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.3
        B2 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.3
        ref2 = _ref_gemm(A2, B2)
        buf_am = torch.zeros(1, dtype=torch.float32, device="cuda")
        buf_sm = torch.full((1,), -math.inf, dtype=torch.float32, device="cuda")
        _atomic_max_epi(A, B.mT, amax=buf_am, smax=buf_sm, tuned=False)
        _atomic_max_epi(A2, B2.mT, amax=buf_am, smax=buf_sm, tuned=False)
        torch.testing.assert_close(
            buf_am[0], torch.maximum(ref.abs().amax(), ref2.abs().amax()), atol=5e-3, rtol=1e-2
        )
        torch.testing.assert_close(
            buf_sm[0], torch.maximum(ref.amax(), ref2.amax()), atol=5e-3, rtol=1e-2
        )

        # 3. NaN propagation (mixed NaN + negative values)
        A_nan = A.clone()
        A_nan[0, 0] = float("nan")
        res_nan = _atomic_max_epi(A_nan, B.mT, tuned=False)
        assert torch.isnan(res_nan["amax"][0]).item()
        assert torch.isnan(res_nan["smax"][0]).item()


def test_prepared_atomic_sink_ownership():
    """Plan scratch starts fresh; explicit buffers accumulate across launches."""
    a = torch.ones(128, 128, device="cuda", dtype=torch.bfloat16)
    b = torch.ones_like(a)
    out = {"D": torch.empty_like(a)}
    plan = _atomic_max_epi.plan(a, b, out=out)
    for x in (a, -a * 0.5):
        plan.run(x, b, out=out)
        ref = x.float() @ b.float()
        torch.testing.assert_close(plan.scratch["amax"][0], ref.abs().amax())
        torch.testing.assert_close(plan.scratch["smax"][0], ref.amax())

    buf = torch.zeros(1, device=a.device)
    plan = _atomic_max_epi.plan(a, b, out=out, amax=buf)
    with pytest.raises(ValueError, match="amax"):
        plan.run(a, b, out=out)
    plan.run(a, b, out=out, amax=buf)
    plan.run(-a * 0.5, b, out=out, amax=buf)
    torch.testing.assert_close(buf[0], (a.float() @ b.float()).amax())


def test_scalar_reduce_atomic_varlen_and_compile():
    """atomic=True amax under varlen_m (with empty sequence) and torch.compile."""
    torch.manual_seed(21)
    seqlens = [100, 0, 260]
    cu = torch.tensor([0, 100, 100, 360], dtype=torch.int32, device="cuda")
    n, k = 312, 128
    A = torch.randn(sum(seqlens), k, dtype=torch.bfloat16, device="cuda") * 0.1
    B = torch.randn(len(seqlens), n, k, dtype=torch.bfloat16, device="cuda") * 0.1

    res = _atomic_amax_varlen_epi(A, B.mT, cu_seqlens_m=cu, tuned=False)
    assert res["amax"].shape == (len(seqlens),)
    assert res["amax"][1].item() == 0.0
    for b, (s, e) in enumerate([(0, 100), (100, 100), (100, 360)]):
        if s == e:
            continue
        ref = _ref_gemm(A[s:e], B[b])
        torch.testing.assert_close(res["amax"][b], ref.abs().amax(), atol=2e-3, rtol=1e-3)

    # torch.compile fullgraph
    A_d = torch.randn(300, k, dtype=torch.bfloat16, device="cuda") * 0.1
    B_d = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1

    @torch.compile(fullgraph=True)
    def fn(a, b):
        out = _atomic_max_epi(a, b, tuned=False)
        return out["D"], out["amax"], out["smax"]

    D, am, sm = fn(A_d, B_d.mT)
    ref_d = _ref_gemm(A_d, B_d)
    torch.testing.assert_close(D.float(), ref_d, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(am[0], ref_d.abs().amax(), atol=2e-3, rtol=1e-3)
    torch.testing.assert_close(sm[0], ref_d.amax(), atol=2e-3, rtol=1e-3)
