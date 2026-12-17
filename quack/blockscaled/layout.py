# Copyright (c) 2026, QuACK team.
"""Trace-time views of packed GEMM operands and their scale factors."""

import cutlass.cute as cute

from quack import layout_utils


def reinterpret_packed_fp6(mT, dtype):
    """View a (mn, 3k/4[, l]) Uint8 tensor as a (mn, k[, l]) packed-fp6 tensor.

    The byte tensor holds a little-endian 6-bit stream along K (element i at
    bits [6i, 6i+6) of its row), so the K mode (mode 1, stride 1 - sub-byte
    operands are K-major) scales by 8/6 in extent and keeps stride 1. The K
    EXTENT conversion is exact: K % 128 makes every row whole 96-byte groups.

    The non-K STRIDE conversion (x4//3, floor) is NOT exact for byte pitches
    that aren't multiples of 3 (e.g. a padded 416 B row pitch -> 554.67 fp6
    elements, floored to 554 = 415.5 B). This is safe because the FFI arg
    spec admits only 32 B-aligned pitches and the tensormap encode rounds the
    element stride back to the nearest TMA granule, recovering the true pitch
    exactly: the residue is < 0.75 B either way (verified bit-exact with
    poisoned padding at pitches 416/448/544/4128, both floor and ceil -
    AI/probe_fp6_pitch.py). The 32 B stride validation is load-bearing for
    correctness here, not just for the tensormap's alignment rule.
    """
    shape = tuple(s * 4 // 3 if i == 1 else s for i, s in enumerate(mT.shape))
    stride = tuple(st if i == 1 else st * 4 // 3 for i, st in enumerate(mT.stride))
    ptr = cute.recast_ptr(mT.iterator, dtype=dtype)
    return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))


def blocked_sf_view(sf: cute.Tensor, operand: cute.Tensor, atom: cute.Layout, *, varlen_m=False):
    """View one blocked scale buffer in the operand's (M/N, K[, L]) coordinates.

    Only the inner 128-row x 4-scale atom is contiguous. A flattened operand's
    ragged axis has per-sequence padding in sf, so use the buffer extent there.
    """
    if cute.rank(sf) == 5:  # unbatched: restore the leading batch mode
        sf = layout_utils.expand(sf, 0, 1)
    if cute.rank(operand) == 3:
        shape = operand.shape
    elif varlen_m:
        shape = (sf.shape[1] * cute.size(atom, mode=[0]), operand.shape[1])
    else:  # varlen_k
        shape = (operand.shape[0], sf.shape[2] * cute.size(atom, mode=[1]))
    layout = layout_utils.tile_atom_to_shape_SF_strided(shape, atom, sf.stride)
    return cute.make_tensor(sf.iterator, layout)
