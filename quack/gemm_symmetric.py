from typing import NamedTuple, Optional

from torch import Tensor

import cutlass.cute as cute
from cutlass import Float32, Int32, const_expr

import quack.layout_utils as layout_utils
from quack.cute_dsl_utils import get_device_capacity, mlir_namedtuple
from quack.epilogue.ops import Scalar, TileStore
from quack.gemm_config import cta_tile_shape_m
from quack.gemm_default_epi import GemmDefaultEpiMixin
from quack.gemm_runtime.host import (
    BoundedPlanCache,
    GemmEpiPlan,
    build_gemm_epi_plan,
    run_gemm_epi_plan,
)
from quack.gemm_sm80 import GemmSm80
from quack.gemm_sm90 import GemmSm90
from quack.gemm_sm100 import GemmSm100
from quack.gemm_sm120 import GemmSm120
from quack.gemm_tvm_ffi_utils import (
    resolve_blockscaled_formats,
    scalar_mode,
    tensor_key,
    validate_blockscaled_sf,
)
from quack.tile_scheduler import TriangularTileScheduler


def _symmetric_offdiag_pred(gemm, tile_coord_mnkl):
    """Skip the mirrored aux write on diagonal tiles — the aux output is D.mT,
    so the diagonal tile would write the same gmem twice."""
    square_tile_m = tile_coord_mnkl[0] // gemm.cluster_shape_mnk[0]
    square_tile_n = tile_coord_mnkl[1] // gemm.cluster_shape_mnk[1]
    return square_tile_m != square_tile_n


class GemmSymmetricMixin(GemmDefaultEpiMixin):
    """The default (linear) epilogue plus an aux output that is the transposed
    mirror of D (PostAct = D.mT) on a triangular tile schedule; the store
    predicate on the TileStore op skips the mirrored write on diagonal tiles.
    On SM90+, when ``mAuxOut`` is omitted (``None``), ``rotate_batch_last``
    derives ``mAuxOut = select(mD, [1, 0, 2])`` at trace time so callers avoid
    any host ``D.mT`` view."""

    _epi_ops = (
        Scalar("alpha", neutral=1.0),
        Scalar("beta", neutral=1.0),
        Scalar("sr_seed", dtype=Int32),
        TileStore("mAuxOut", store_pred_fn=_symmetric_offdiag_pred),
    )

    @mlir_namedtuple
    class EpilogueArguments(NamedTuple):
        mAuxOut: Optional[cute.Tensor] = None
        alpha: Optional[Float32 | cute.Tensor] = None
        beta: Optional[Float32 | cute.Tensor] = None
        sr_seed: Optional[Int32 | cute.Tensor] = None

    def get_scheduler_class(self, varlen_m: bool = False, varlen_n: bool = False):
        return TriangularTileScheduler

    def rotate_batch_last(self, mA, mB, mD, mC, epilogue_args, append_batch_if_2d=False):
        mA, mB, mD, mC, epilogue_args = super().rotate_batch_last(
            mA, mB, mD, mC, epilogue_args, append_batch_if_2d=append_batch_if_2d
        )
        if const_expr(epilogue_args.mAuxOut is None and mD is not None):
            epilogue_args = epilogue_args._replace(mAuxOut=layout_utils.select(mD, [1, 0, 2]))
        return mA, mB, mD, mC, epilogue_args

    @cute.jit
    def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
        GemmDefaultEpiMixin.epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC)
        # The mirrored output IS the (linear-epilogue) D values.
        return (tRS_rD,)


class GemmSymmetricSm80(GemmSymmetricMixin, GemmSm80):
    pass


class GemmSymmetricSm90(GemmSymmetricMixin, GemmSm90):
    pass


class GemmSymmetricSm100(GemmSymmetricMixin, GemmSm100):
    pass


class GemmSymmetricSm120(GemmSymmetricMixin, GemmSm120):
    pass


_SM_TO_SYMMETRIC_CLS = {
    8: GemmSymmetricSm80,
    9: GemmSymmetricSm90,
    10: GemmSymmetricSm100,
    11: GemmSymmetricSm100,
    12: GemmSymmetricSm120,
}

_gemm_symmetric_plan_cache = BoundedPlanCache()


def gemm_symmetric(
    A: Tensor,  # (l, m, k) or (m, k)
    B: Tensor,  # (l, m, k) or (m, k), or (l, k, m) / (k, m) when b_kn=True
    D: Tensor,  # (l, m, m) or (m, m)
    C: Optional[Tensor],  # (l, m, m) or (m, m)
    tile_count_semaphore: Optional[Tensor],  # (1,)
    tile_M: int,
    tile_N: int,
    cluster_M: int,
    cluster_N: int,
    tile_K: int | None = None,
    pingpong: bool = False,
    persistent: bool = True,
    is_dynamic_persistent: bool = False,
    max_swizzle_size: int = 8,
    alpha: float | Tensor = 1.0,
    beta: float | Tensor = 1.0,
    SFA: Optional[Tensor] = None,  # (l, rm, rk, 32, 4, 4) blocked scale factors, or 5-D if 2D A
    SFB: Optional[Tensor] = None,  # (l, rm, rk, 32, 4, 4) — B is operand-shaped (m, k)
    # BlockScaledFormat names for A / B (independent); required when SFA/SFB are
    # passed (see quack.gemm.gemm).
    bs_format_a: Optional[str] = None,
    bs_format_b: Optional[str] = None,
    b_kn: bool = False,
    cu_seqlens_k: Optional[Tensor] = None,
) -> GemmEpiPlan:
    alpha_mode = scalar_mode(alpha)
    beta_mode = scalar_mode(beta)
    key = (
        tensor_key(A),
        tensor_key(B),
        tensor_key(D),
        tensor_key(C),
        tensor_key(cu_seqlens_k),
        tile_count_semaphore is not None,
        A.device,
        tile_M,
        tile_N,
        tile_K,
        cluster_M,
        cluster_N,
        pingpong,
        persistent,
        is_dynamic_persistent,
        max_swizzle_size,
        alpha_mode,
        beta_mode,
        tensor_key(SFA),
        tensor_key(SFB),
        bs_format_a,
        bs_format_b,
        b_kn,
    )
    plan = _gemm_symmetric_plan_cache.get(key)
    if plan is None:
        plan = _build_gemm_symmetric_plan(
            A,
            B,
            D,
            C,
            tile_count_semaphore=tile_count_semaphore,
            tile_M=tile_M,
            tile_N=tile_N,
            cluster_M=cluster_M,
            cluster_N=cluster_N,
            tile_K=tile_K,
            pingpong=pingpong,
            persistent=persistent,
            is_dynamic_persistent=is_dynamic_persistent,
            max_swizzle_size=max_swizzle_size,
            alpha=alpha,
            beta=beta,
            SFA=SFA,
            SFB=SFB,
            bs_format_a=bs_format_a,
            bs_format_b=bs_format_b,
            b_kn=b_kn,
            cu_seqlens_k=cu_seqlens_k,
        )
        _gemm_symmetric_plan_cache[key] = plan
    epi_values = (
        None
        if plan.epi_static is not None
        else {
            "mAuxOut": None if plan.device_capacity_major >= 9 else D.mT,
            "alpha": alpha,
            "beta": beta,
        }
    )
    run_gemm_epi_plan(
        plan,
        A,
        B,
        D,
        C,
        epi_values,
        tile_count_semaphore=tile_count_semaphore,
        cu_seqlens_k=cu_seqlens_k,
        SFA=SFA,
        SFB=SFB,
    )
    return plan


def _build_gemm_symmetric_plan(
    A,
    B,
    D,
    C,
    *,
    tile_count_semaphore,
    tile_M,
    tile_N,
    cluster_M,
    cluster_N,
    tile_K,
    pingpong,
    persistent,
    is_dynamic_persistent,
    max_swizzle_size,
    alpha,
    beta,
    SFA=None,
    SFB=None,
    bs_format_a=None,
    bs_format_b=None,
    b_kn=False,
    cu_seqlens_k=None,
) -> GemmEpiPlan:
    varlen_k = cu_seqlens_k is not None
    device_capacity = get_device_capacity(A.device)
    assert device_capacity[0] in [8, 9, 10, 11, 12], (
        "Only SM8x, SM90, SM100, SM110, and SM120 are supported"
    )
    trace_aux = device_capacity[0] >= 9
    if b_kn:
        assert device_capacity[0] >= 9, "b_kn requires SM90+"
    if varlen_k:
        assert A.ndim == 2 and A.stride(-2) == 1, "varlen_k requires A to be (m, total_k) m-major"
        assert B.ndim == 2 and ((B.stride(-1) == 1) if b_kn else (B.stride(-2) == 1)), (
            "varlen_k requires B to be (total_k, m)/(m, total_k) n-major"
        )
        assert D.ndim == 3 and D.shape[0] == cu_seqlens_k.shape[0] - 1, (
            f"varlen_k D batch dim mismatch: {tuple(D.shape)} vs {cu_seqlens_k.shape[0] - 1}"
        )

    # The compiled fakes share no m/n sym, so squareness is enforced here.
    n_ext = B.shape[-1] if b_kn else B.shape[-2]
    assert A.shape[-2] == n_ext == D.shape[-2] == D.shape[-1], (
        "gemm_symmetric requires square output: A (m, k), B (m, k)/(k, m), D (m, m)"
    )
    sf_dtype = sf_vec_size = a_mma_dtype = b_mma_dtype = None
    sf_batched = True
    sfa_batched = sfb_batched = None
    if SFA is not None:
        assert tile_K is None, "blockscaled GEMM derives tile_K from the MMA instruction"
        fmt_a, fmt_b = resolve_blockscaled_formats(bs_format_a, bs_format_b)
        a_mma_dtype = fmt_a.to_cutlass_dtype()
        b_mma_dtype = fmt_b.to_cutlass_dtype()
        sf_dtype, sf_vec_size = validate_blockscaled_sf(
            A,
            B,
            SFA,
            SFB,
            device_capacity,
            num_batches=cu_seqlens_k.shape[0] - 1 if varlen_k else None,
            varlen_k=varlen_k,
            b_kn=b_kn,
            fmt_a=fmt_a,
            fmt_b=fmt_b,
        )
        sf_batched = SFA.ndim == 6
        sfa_batched = SFA.ndim == 6
        sfb_batched = SFB.ndim == 6
    if A.ndim != 3 and not varlen_k:
        assert B.ndim == 2 and D.ndim == 2 and (C is None or C.ndim == 2), (
            "2D (unbatched) A requires 2D B, D, and C"
        )
        assert device_capacity[0] in [9, 10, 11, 12], "2D (unbatched) operands require SM90+"

    if is_dynamic_persistent and device_capacity[0] <= 9:
        assert tile_count_semaphore is not None, (
            "Dynamic persistent tile scheduler in SM90 requires a semaphore in GMEM"
        )

    cta_tm = cta_tile_shape_m(tile_M, cluster_M, device_capacity[0], SFA is not None)
    assert cta_tm * cluster_M == tile_N * cluster_N, (
        f"gemm_symmetric requires a square cluster footprint (cta_tile_m * cluster_m == "
        f"tile_n * cluster_n), got {cta_tm * cluster_M} vs {tile_N * cluster_N}"
    )
    # Transpose D so the "aux" output writes the mirrored off-diagonal tile;
    # SM90+ relabels mD at trace time (GemmSymmetricMixin.rotate_batch_last).
    epi_values = {
        "mAuxOut": None if trace_aux else D.mT,
        "alpha": alpha,
        "beta": beta,
    }
    return build_gemm_epi_plan(
        _SM_TO_SYMMETRIC_CLS[device_capacity[0]],
        device_capacity,
        A,
        B,
        D,
        C,
        epi_values=epi_values,
        tile_M=tile_M,
        tile_N=tile_N,
        cluster_M=cluster_M,
        cluster_N=cluster_N,
        tile_K=tile_K,
        pingpong=pingpong,
        persistent=persistent,
        is_dynamic_persistent=is_dynamic_persistent,
        max_swizzle_size=max_swizzle_size,
        varlen_k=varlen_k,
        b_kn=b_kn,
        sf_dtype=sf_dtype,
        sf_vec_size=sf_vec_size,
        sf_batched=sf_batched,
        sfa_batched=sfa_batched,
        sfb_batched=sfb_batched,
        a_mma_dtype=a_mma_dtype,
        b_mma_dtype=b_mma_dtype,
    )
