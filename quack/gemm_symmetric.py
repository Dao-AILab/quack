"""Symmetric GEMM: the linear epilogue on a triangle of tiles, with D mirrored across the diagonal.

``symmetric`` is an ordinary epilogue mod. What the epilogue function can't express (which tiles
run, the mirrored view of D, which columns each tile stores) is in its ``kernel_mixin``. Call it
through :func:`quack.gemm_interface.gemm_symmetric`.

``symmetric(a, b, out={"D": d}, add_to_output=True)`` accumulates with TMA reduce-add stores to
both halves of D. ``gemm_symmetric(C=d, out=d)`` loads one triangle of D instead, because that is
usually faster: adding reads all of D from DRAM, not half. Adding wins for small M, or if D is in
L2 (benchmarks/benchmark_gemm_symmetric_inplace.py). It rounds the product to D's dtype first.
"""

import cutlass
import cutlass.cute as cute
from cutlass import const_expr

import quack.layout_utils as layout_utils
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.ops import Scalar, Tile, TileStore
from quack.gemm_config import symmetric_config_valid, symmetric_configs, symmetric_diag_block
from quack.gemm_default_epi import linear_value
from quack.rounding import RoundingMode
from quack.tile_scheduler import TriangularTileScheduler


def _store_cols(gemm, tile_coord_mnkl, include_diag):
    """Number of leading epi subtile columns of this CTA tile to store, to D or to the mirror.

    D is split into square blocks of gemm.diag_block. A CTA stores its row of blocks up to the
    diagonal block to D, and mirrors all but that one. So each element is written exactly once.
    If the footprint isn't square, epi subtiles can be past the diagonal block, and are dropped.
    They may load C while another tile overwrites it (D can alias C), but no stored value depends
    on that.
    """
    tile_m, tile_n = gemm.cta_tile_shape_mnk[:2]
    num_blocks = tile_coord_mnkl[0] * tile_m // gemm.diag_block + include_diag
    return (num_blocks * gemm.diag_block - tile_coord_mnkl[1] * tile_n) // gemm.epi_tile_n


def _mirror_cols(gemm, tile_coord_mnkl):
    return _store_cols(gemm, tile_coord_mnkl, include_diag=0)


class SymmetricKernelMixin:
    """A triangular tile schedule, and a second store of D to its transpose (see _store_cols)."""

    tuning_configs = staticmethod(symmetric_configs)

    @staticmethod
    def config_error(config, *, m, n, device_capacity, blockscaled, device_minor=0):
        # The mirrored store of an M x N output is N x M: it is only in bounds if D is square.
        if m != n:
            return f"gemm_symmetric requires a square output, got {m} x {n}"
        desc = (config.tile_m, config.tile_n, config.cluster_m, config.cluster_n)
        if config.swap_ab or config.split_k not in (None, 1) or config.cluster_k != 1:
            return f"gemm_symmetric does not support swap_ab, split_k > 1, or cluster_k > 1: {desc}"
        if not symmetric_config_valid(
            config,
            device_capacity=device_capacity,
            device_minor=device_minor,
            blockscaled=blockscaled,
        ):
            return (
                f"gemm_symmetric requires a valid SM{device_capacity}0 config with a supported "
                f"cluster footprint (see symmetric_footprint_ok): {desc}"
            )
        return None

    def get_scheduler_class(self, varlen_m: bool = False):
        assert not varlen_m, "gemm_symmetric does not support varlen_m"
        return TriangularTileScheduler

    def rotate_batch_last(self, mA, mB, mD, epilogue_args, append_batch_if_2d=False):
        mA, mB, mD, epilogue_args = super().rotate_batch_last(
            mA, mB, mD, epilogue_args, append_batch_if_2d=append_batch_if_2d
        )
        # The mirror is a view of D made at trace time, so callers never pass it.
        epilogue_args = epilogue_args._replace(mAuxOut=layout_utils.select(mD, [1, 0, 2]))
        return mA, mB, mD, epilogue_args

    def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
        # EpiMod accepts these. Stochastic rounding would round D and its mirror differently.
        if self._epi_mod_rounding != RoundingMode.RN or self.split_k > 1:
            raise ValueError("gemm_symmetric does not support stochastic rounding or split_k")
        # Resolved here because SM100's epi_tile is a host-side layout the kernel can't query.
        self.epi_tile_n = cute.size(self.epi_tile[1])
        self.footprint_m, self.footprint_n = (
            t * c for t, c in zip(self.cta_tile_shape_mnk[:2], self.cluster_shape_mnk[:2])
        )
        self.diag_block = symmetric_diag_block(
            self.cta_tile_shape_mnk[0], self.footprint_m, self.footprint_n
        )
        assert self.diag_block % self.epi_tile_n == 0, (
            f"epilogue tile N={self.epi_tile_n} must divide the diagonal block {self.diag_block}"
        )
        return super().epi_to_underlying_arguments(args, loc=loc, ip=ip)

    def epi_d_store_cols(self, tile_coord_mnkl):
        if const_expr(self.footprint_m == self.footprint_n):
            return None  # no cluster reaches past its diagonal block
        return _store_cols(self, tile_coord_mnkl, include_diag=1)

    @cute.jit
    def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD):
        """One element at a time. The generic loop's packed pairs change SM100's FMAs, and so
        its rounding."""
        c = epi_loop_tensors.get("c")
        alpha, beta = epi_loop_tensors.get("alpha"), epi_loop_tensors.get("beta")
        for i in cutlass.range(cute.size(tRS_rD), unroll_full=True):
            c_i = c[i].to(tRS_rD.element_type) if const_expr(c is not None) else None
            tRS_rD[i] = self._epi_mod_fn(tRS_rD[i], c=c_i, alpha=alpha, beta=beta)["D"]
        return (tRS_rD,)  # the mirror stores D's own values


@gemm_epilogue(
    # Not an output: the caller has no buffer to pass for it.
    extra_ops=(TileStore("mAuxOut", store_cols_fn=_mirror_cols, part_of_d=True),),
    kernel_mixin=SymmetricKernelMixin,
)
def symmetric(acc, c=Tile(), alpha=Scalar(neutral=1.0), beta=Scalar(neutral=1.0)):
    """D = alpha * acc + beta * C."""
    return {"D": linear_value(acc, c, alpha, beta, None, None)}
