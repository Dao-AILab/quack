# Copyright (c) 2025, Wentao Guo, Tri Dao.
"""Linear math shared by the generated GEMM epilogue and standalone finalizers."""

import cutlass
import cutlass.cute as cute
from cutlass import const_expr

import quack.utils as utils


def linear_value(acc, c, alpha, beta, bias, col_bias):
    x = acc * alpha if alpha is not None else acc
    if c is not None:
        x = x + (c * beta if beta is not None else c)
    if bias is not None:
        x = x + bias
    if col_bias is not None:
        x = x + col_bias
    return x


@cute.jit
def apply_linear_epilogue(tRS_rD, tRS_rC, alpha, beta, rowvec, colvec):
    """Fragment adapter for the symmetric mirror and the split-K reducer."""
    a = utils.load_scalar_or_pointer(alpha) if const_expr(alpha is not None) else None
    b = utils.load_scalar_or_pointer(beta) if const_expr(beta is not None) else None
    for i in cutlass.range(cute.size(tRS_rD), unroll_full=True):
        c = tRS_rC[i].to(tRS_rD.element_type) if const_expr(tRS_rC is not None) else None
        row = rowvec[i] if const_expr(rowvec is not None) else None
        col = colvec[i] if const_expr(colvec is not None) else None
        tRS_rD[i] = linear_value(tRS_rD[i], c, a, b, row, col)
