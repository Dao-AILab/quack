# Copyright (c) 2026, Tri Dao.
"""Bit-plane mask helpers for RNG operand transforms (dropout). The generator is
quack.rounding.philox (4x32, 7 rounds — same engine as the SR epilogue).

The dropout scheme: canonical 64-k word ``k64 = k // 64`` covers 32 elements
per lane per m-atom (2 row-pairs x 4 k16 blocks x 2 b16x2 regs = 32 elements),
matching WGMMA fragment ownership cleanly (thread-local generation, no
shuffles, no redundancy) while staying a pure function of ``(m, k, seed,
offset)``.

Bit-plane extraction: the quantized drop probability ``threshold / 256`` is
reduced to lowest dyadic terms ``m / 2^b`` (``b = 0`` for ``threshold == 0``,
``1 <= b <= 8`` otherwise). Each 32-bit random word supplies one bit-plane
across all 32 elements of a 64-k word:
  - ``b = 1`` (``p = 0.5``): 1 Philox call covers 4 consecutive 64-k words (8x fewer calls).
  - ``b = 2`` (``p = 0.25, 0.75``): 1 Philox call covers 2 consecutive 64-k words (4x fewer calls).
  - ``b = 3, 4`` (``p = m/8, m/16``): 1 Philox call per 64-k word (2x fewer calls).
  - ``b = 5..8`` (general ``m/256``): 2 Philox calls per 64-k word.
On SM90 cooperative mainloops, ``b >= 3`` batches two consecutive 64-k words
together on even spans (``batch2=True``) for 2x Philox ILP while skipping RNG
on odd spans, preserving bit-identical masks.

The ``b`` bit-planes are combined into a single 32-bit keep-bitmask word using
``ceil((b - 1) / 2)`` 3-input ``LOP3`` instructions (exact keep probability
``(2^b - m) / 2^b = 1 - threshold / 256``).

Unpacking to ``bf16x2`` / ``f16x2`` masks uses SASS ``PRMT`` sign-bit
replication (selector bit 3 = 1 replicates bit 7 of the chosen byte):
  - ``prmt(w << sh, 0, 0x9988)`` expands bits ``{7, 15}`` -> ``{lo16, hi16}`` ``0xFFFF/0x0000``.
  - ``prmt(w << sh, 0, 0xBBAA)`` expands bits ``{23, 31}`` -> ``{lo16, hi16}`` ``0xFFFF/0x0000``.
Shifting ``w`` by ``sh = 0..7`` walks all 32 mask bits through ``{7, 15, 23,
31}`` without any float compare (``HSET2``), and ANDs directly onto the b16x2
register. The effective drop probability is ``min(round(p * 256), 255) / 256``;
the mainloop never multiplies — fold ``1 / (1 - p_eff)`` into the epilogue
alpha or a later scale.
"""

import cutlass.cute as cute
from cutlass import Uint32, Uint64
from cutlass.cutlass_dsl import dsl_user_op

from quack.rounding import philox  # noqa: F401  (re-exported for transforms)

# Odd 64-bit mix folding the offset stream into the philox key.
PHILOX_OFFSET_MIX = 0x9E3779B97F4A7C15

# PRMT sign-replicate selectors expanding 2 bits of a 32-bit keep-bitmask into
# 0xFFFF/0x0000 16-bit lane masks (no HSET2 needed):
#   0x8 = sign(byte 0) = bit 7,   0x9 = sign(byte 1) = bit 15
#   0xA = sign(byte 2) = bit 23,  0xB = sign(byte 3) = bit 31
PRMT_MASK_H0 = 0x9988  # bits {7, 15}  -> {lo16, hi16}
PRMT_MASK_H1 = 0xBBAA  # bits {23, 31} -> {lo16, hi16}

# LOP3 immLut for two consecutive bit-plane comparator steps on (y, u1, u2):
#   t   = (y | u1) if k1 else (y & u1)
#   out = (t | u2) if k2 else (t & u2)
# With a=0xF0 (y), b=0xCC (u1), c=0xAA (u2):
_BITPLANE_LOP3_LUT = {
    (1, 1): 0xFE,  # (a | b) | c
    (1, 0): 0xA8,  # (a | b) & c
    (0, 1): 0xEA,  # (a & b) | c
    (0, 0): 0x80,  # (a & b) & c
}


def bitplane_params(threshold: int) -> tuple[int, tuple[int, ...]]:
    """Reduce drop probability ``threshold / 256`` to lowest dyadic ``m / 2^b``.

    Returns ``(b, k_bits)`` where ``b == 0`` for ``threshold == 0`` (keep all),
    otherwise ``1 <= b <= 8`` and ``k_bits`` are the LSB-first binary bits of
    ``k = 2^b - m`` (always odd, so ``k_bits[0] == 1``).
    """
    assert 0 <= threshold <= 255
    if threshold == 0:
        return 0, ()
    m, b = threshold, 8
    while (m & 1) == 0 and b > 1:
        m >>= 1
        b -= 1
    k = (1 << b) - m
    return b, tuple((k >> j) & 1 for j in range(b))


@dsl_user_op
def combine_bitplanes(planes, k_bits: tuple, *, loc=None, ip=None) -> Uint32:
    """Combine ``b = len(k_bits)`` independent random u32 bit-planes into a
    single u32 keep-bitmask with exact per-bit keep probability ``k / 2^b``.

    Uses ``ceil((b - 1) / 2)`` 3-input LOP3 instructions (0 for b=1, 1 for
    b=2..3, 2 for b=4..5, 3 for b=6..7, 4 for b=8).
    """
    y = Uint32(planes[0])
    b = len(k_bits)
    j = 1
    while j + 1 < b:
        lut = _BITPLANE_LOP3_LUT[(k_bits[j], k_bits[j + 1])]
        y = cute.arch.lop3(y, Uint32(planes[j]), Uint32(planes[j + 1]), lut, loc=loc, ip=ip)
        j += 2
    if j < b:
        u = Uint32(planes[j])
        y = (y | u) if k_bits[j] else (y & u)
    return y


@dsl_user_op
def _philox_word(k_word, gm, q, key, rounds: int, *, loc=None, ip=None) -> tuple:
    kg = (k_word << 2) | q
    cnt = (Uint64(Uint32(kg)) << Uint64(32)) | Uint64(Uint32(gm))
    return philox(cnt, key, n_rounds=rounds, loc=loc, ip=ip)


@dsl_user_op
def _gen_one_mask_word(
    k64,
    gm,
    q,
    key,
    b_planes: int,
    k_bits: tuple,
    rounds: int,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Generate one 32-bit keep-bitmask word for canonical 64-k span ``k64`` (``b_planes >= 3``)."""
    if b_planes <= 4:
        u = _philox_word(k64, gm, q, key, rounds, loc=loc, ip=ip)
        return combine_bitplanes(u[:b_planes], k_bits, loc=loc, ip=ip)
    u0 = _philox_word(k64 << 1, gm, q, key, rounds, loc=loc, ip=ip)
    u1 = _philox_word((k64 << 1) | 1, gm, q, key, rounds, loc=loc, ip=ip)
    return combine_bitplanes((u0 + u1)[:b_planes], k_bits, loc=loc, ip=ip)


@dsl_user_op
def gen_mask_words(
    blk,
    gm,
    q,
    key,
    b_planes: int,
    k_bits: tuple,
    rounds: int,
    batch2: bool = False,
    *,
    loc=None,
    ip=None,
) -> tuple:
    """Generate the ``words_per_blk`` (4 for b=1, 2 for b=2 or batch2, 1 otherwise)
    32-bit keep-bitmask words for canonical block ``blk`` and row-pair ``gm``."""
    if b_planes <= 2:
        u = _philox_word(blk, gm, q, key, rounds, loc=loc, ip=ip)
        if b_planes == 1:
            return u
        return (
            combine_bitplanes(u[:2], k_bits, loc=loc, ip=ip),
            combine_bitplanes(u[2:], k_bits, loc=loc, ip=ip),
        )
    if batch2:
        return (
            _gen_one_mask_word(blk << 1, gm, q, key, b_planes, k_bits, rounds, loc=loc, ip=ip),
            _gen_one_mask_word(
                (blk << 1) | 1, gm, q, key, b_planes, k_bits, rounds, loc=loc, ip=ip
            ),
        )
    return (_gen_one_mask_word(blk, gm, q, key, b_planes, k_bits, rounds, loc=loc, ip=ip),)
