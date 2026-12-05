# Copyright (C) 2025, Tri Dao.
import itertools
import math
import operator
import os
from enum import IntEnum
from typing import Optional, List, Tuple
from functools import lru_cache, partial
from dataclasses import dataclass


def _realize_int(x) -> int:
    """Realize a Python/Dynamo integer (incl. LazyConstantVariable under dynamic=True)
    into a concrete Python int."""
    _ = x == 0
    return operator.index(x)


def _validate_m_bins(bins) -> Tuple[int, ...]:
    vals = tuple(_realize_int(x) for x in bins)
    if vals and (any(x <= 0 for x in vals) or list(vals) != sorted(set(vals))):
        raise ValueError(f"m_bins must be strictly increasing positive ints, got {bins!r}")
    return vals


def _parse_env_m_bins() -> Tuple[int, ...]:
    raw = os.environ.get("QUACK_M_BINS", "").strip()
    if not raw:
        return (32, 128, 512, 4096)
    return _validate_m_bins([int(x.strip()) for x in raw.split(",") if x.strip()])


DEFAULT_M_BINS: Tuple[int, ...] = _parse_env_m_bins()


def get_default_m_bins() -> Tuple[int, ...]:
    return DEFAULT_M_BINS


def set_default_m_bins(bins: Tuple[int, ...] | List[int]) -> None:
    global DEFAULT_M_BINS
    DEFAULT_M_BINS = _validate_m_bins(bins)


def bucket_dim(dim, bins: Optional[Tuple[int, ...]] = None) -> int:
    """Bucket a dimension (int or SymInt) into configurable regime bins using
    guarded `<=` comparisons so TorchDynamo resolves SymInts to plain Python ints
    under ShapeEnv range guards."""
    if bins is None:
        bins = DEFAULT_M_BINS
    else:
        bins = _validate_m_bins(bins)
    if not bins:
        return _realize_int(dim)
    for b in bins:
        if dim <= b:
            return int(b)
    return int(bins[-1]) * 2


class SplitKMode(IntEnum):
    """How split-K partial results are combined into the output.

    The canonical public import path is ``from quack.gemm_interface import SplitKMode``
    (re-exported there next to the gemm entry points that take it). The definition has
    to live in this leaf module: the kernel layer (quack.gemm_kernel) consumes it at
    import time, and gemm_interface imports the epilogue and kernel classes, so
    defining it there would be a circular import.

    IntEnum (like RoundingMode) so values cross the torch.library custom-op schema
    boundary as plain ints and pickle stably for the jit-cache key.
    """

    # All modes commit raw f32 partials; the full epilogue runs exactly once, on the
    # entity that owns the completed sum (f32 accumulation in every mode).
    # Per-output-tile turnstile orders the partial commits in split order; the last
    # split finalizes: bitwise deterministic run to run.
    SERIAL = 0
    # Partials commit in arrival order (no waiting); the last split finalizes after an
    # arrival counter fills: lowest latency, NOT deterministic run to run.
    PARALLEL = 1
    # Each split stores f32 partials to its own workspace slice; a separate reduction
    # kernel (quack/split_k_reduce.py) sums them in a deterministic order and applies
    # the epilogue.
    SEPARATE = 2


_SPLIT_K_MODES = tuple(SplitKMode)


def split_k_request(split_k, mode, store_d, config=None):
    """Resolve caller intent before selection. Only an unpinned None is automatic."""
    if split_k is None and config is not None:
        split_k = config.split_k
    if split_k == 1:
        return 1
    if split_k is not None and split_k < 1:
        raise ValueError("split_k must be >= 1")
    if mode not in _SPLIT_K_MODES:
        raise ValueError(f"invalid split_k_mode: {mode!r}")
    if split_k is not None and not store_d:
        raise ValueError("split_k requires the D output tensor")
    return split_k


@dataclass(frozen=True)
class GemmConfig:
    tile_m: int = 128
    tile_n: int = 192
    tile_k: int | None = None
    num_warps: int | None = None
    pingpong: bool = True
    # by default, we use dynamic persistent tile scheduler on SM100 but not on SM90
    is_dynamic_persistent: bool = True
    cluster_m: int = 2
    cluster_n: int = 1
    cluster_k: int = 1
    split_k: int = 1
    swap_ab: bool = False
    # raster_order: int = 1
    max_swizzle_size: int = 8
    device_capacity: int = 9
    # whether to use TMA gather (vs normal cp.async) for gather_A on SM100
    use_tma_gather: bool = False
    persistent: bool = True
    use_pdl: bool = True
    # Rubin B-collector keep/reuse: tile_m is twice the MMA inst M (256 1CTA /
    # 512 2CTA, per-CTA M=256), each B slab feeds a FILL->LASTUSE pair over
    # two accumulator M-halves. Geometry alone cannot disambiguate
    # tile256-1CTA-breuse from the tile256-2CTA default, hence the flag.
    breuse: bool = False

    def dynamic(self, force=False):
        """Non-persistent grids never use a work counter or CLC."""
        if force and not self.persistent:
            raise ValueError("dynamic_scheduler requires a persistent config")
        return self.persistent and (force or self.is_dynamic_persistent)


def is_2cta_sm100(
    tile_m: int, cluster_m: int, blockscaled: bool = False, breuse: bool = False
) -> bool:
    """Whether SM100/SM110 selects 2-CTA MMA instructions (splitting tile_m
    across the CTA pair): even cluster_m with tile_m in {128, 256} (dense) or
    {256} only (blockscaled). Under breuse tile_m is twice inst M, so
    tile512 is 2-CTA and tile256 is 1-CTA even with even cluster_m
    (cluster parity for tile512 is enforced by validation). Single source
    of truth shared by ``GemmSm100.use_2cta_instrs`` and ``cta_tile_shape_m``."""
    if breuse:
        return tile_m == 512
    valid_2cta_m = (256,) if blockscaled else (128, 256)
    return cluster_m % 2 == 0 and tile_m in valid_2cta_m


def cta_tile_shape_m(
    tile_m: int,
    cluster_m: int,
    device_capacity: int,
    blockscaled: bool = False,
    breuse: bool = False,
) -> int:
    """Per-CTA M tile. Tile schedulers, OOB limits, and reduce-sink partial
    slots all count M in this unit — host-side buffers sized per M tile must
    use it too."""
    if device_capacity in (10, 11) and is_2cta_sm100(tile_m, cluster_m, blockscaled, breuse):
        return tile_m // 2
    return tile_m


def symmetric_diag_block(cta_tile_m: int, footprint_m: int, footprint_n: int) -> int:
    """Size of the square blocks of D that symmetric GEMM stores directly or mirrors as a whole.

    Either dimension of the cluster footprint works: the clusters scheduled for a row reach the
    end of its diagonal block. But the rows of a CTA must all be in one block. The N dimension
    is better if it allows that, because then no block boundary cuts through a tile's columns.
    """
    return footprint_n if footprint_n % cta_tile_m == 0 else footprint_m


def symmetric_footprint_ok(
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    cluster_n: int,
    device_capacity: int,
    blockscaled: bool = False,
) -> bool:
    """Can symmetric GEMM run clusters of this footprint, cta_tile_m * cluster_m by
    tile_n * cluster_n? Any square works. Otherwise tiles straddle the diagonal, and stores are
    masked per epilogue subtile."""
    cta_tile_m = cta_tile_shape_m(tile_m, cluster_m, device_capacity, blockscaled)
    footprint_m, footprint_n = cta_tile_m * cluster_m, tile_n * cluster_n
    if footprint_m == footprint_n:
        return True
    if device_capacity < 9 or tile_n % 16:
        return False
    # 2-CTA MMA with 64 rows per CTA: an epilogue subtile is two separate strips of columns, one in
    # each half of the tile. The mask can't split them, so no block may end inside a tile.
    diag_block = symmetric_diag_block(cta_tile_m, footprint_m, footprint_n)
    if device_capacity in (10, 11) and cta_tile_m != 128 and diag_block % tile_n:
        return False
    # TriangularTileScheduler packs a period of its leftover rows into 64 bits.
    return footprint_n // math.gcd(footprint_m, footprint_n) <= 16


def symmetric_config_valid(
    c: GemmConfig,
    *,
    device_capacity: Optional[int] = None,
    device_minor: int = 0,
    blockscaled: bool = False,
) -> bool:
    """Can ``c`` run symmetric GEMM (supported cluster footprint, no swap/split-K)?"""
    if c.swap_ab or c.split_k not in (None, 1) or c.cluster_k != 1 or c.breuse:
        return False
    cap = c.device_capacity if device_capacity is None else device_capacity
    if not config_supports(c, device_capacity=cap, device_minor=device_minor):
        return False
    if blockscaled and not blockscaled_config_ok(c, device_capacity=cap, device_minor=device_minor):
        return False
    return symmetric_footprint_ok(
        c.tile_m, c.tile_n, c.cluster_m, c.cluster_n, cap, blockscaled=blockscaled
    )


def symmetric_configs(device_capacity: int) -> List[GemmConfig]:
    """Symmetric GEMM's candidates for tuning. The first is the default of ``tuned=False``.

    Bf16 on H100, GB300 and RTX 5090, M = 256 to 16384 and K = 256 to 4096: the best of these is
    within 1% of the best config in benchmark_gemm_symmetric_footprint.py on average. Small tiles
    win for small M, because one triangle of large ones doesn't fill the GPU.
    """
    # (tile_m, tile_n, cluster_m, cluster_n, pingpong)
    if device_capacity == 8:
        tiles = [(128, 128, 1, 1, False)]
    elif device_capacity == 9:
        tiles = [
            (128, 128, 2, 2, True),
            (128, 128, 1, 1, True),
            (128, 160, 2, 1, True),
            (128, 96, 1, 1, True),
            (64, 128, 1, 1, True),
            (64, 96, 1, 1, True),
            (64, 64, 1, 1, True),
            (64, 32, 1, 1, True),
        ]
    elif device_capacity in (10, 11):
        tiles = [
            (256, 256, 2, 1, False),
            (256, 224, 2, 1, False),
            (128, 256, 2, 1, False),
            (128, 192, 2, 1, False),
            (128, 192, 1, 1, False),
            (128, 128, 2, 1, False),
            (128, 64, 2, 1, False),
        ]
    elif device_capacity == 12:
        tiles = [
            (128, 128, 1, 1, True),  # the only good one for blockscaled inputs
            (128, 64, 1, 1, True),
            (64, 96, 1, 1, True),
            (64, 64, 1, 1, True),
            (64, 32, 1, 1, True),
        ]
    else:
        raise NotImplementedError(f"gemm_symmetric does not support SM{device_capacity}0")
    return [
        GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            pingpong=pingpong,
            is_dynamic_persistent=device_capacity >= 10,
            device_capacity=config_capacity(device_capacity),
        )
        for tile_m, tile_n, cluster_m, cluster_n, pingpong in tiles
    ]


def blockscaled_config_ok(
    c: GemmConfig, device_capacity: Optional[int] = None, device_minor: int = 0
) -> bool:
    """Can this config run a blockscaled GEMM (SM100 tcgen05 MMA, or SM120
    warp MMA)? THE single statement of the constraint set — all autotune and
    fallback paths call this. ``device_minor`` is the device's minor arch
    (7 = Rubin); breuse shapes gate on it."""
    cap = c.device_capacity if device_capacity is None else device_capacity
    if c.breuse and (cap, device_minor) != (10, 7):
        return False
    # Require whole scale atoms; validate_blockscaled_sf checks the actual vector size.
    min_k = 128 if cap == 12 else 64
    if c.tile_k is not None and (c.tile_k < min_k or c.tile_k % 64):
        return False
    if cap == 12:
        # SM120 warp-MMA blockscaled: SF smem/partition helpers are whole-128-tile
        # granular, SM120 has no TMA multicast, and the mainloop requires >= 2
        # k-blocks per tile (tile_k >= 128 for inst_K=64 FP4 and 4*32=128 MX).
        return (
            c.tile_m in (128, 256)
            and c.tile_n in (128, 256)
            and c.cluster_m == 1
            and c.cluster_n == 1
            and c.cluster_k == 1
        )
    return (
        cap in (10, 11)
        # breuse: tile_m = 2*inst_m (256 1CTA any cluster_m, 512 2CTA even)
        and c.tile_m in ((256, 512) if c.breuse else (128, 256))
        and (c.tile_m != (512 if c.breuse else 256) or c.cluster_m % 2 == 0)
        # SF tmem datapath is 64-N granular; tcgen05 MMA N is capped at 256
        and c.tile_n % 64 == 0
        and 64 <= c.tile_n <= 256
        # SF multicast is limited to 4 CTAs per cluster dim; cluster_k must be 1
        and c.cluster_m <= 4
        and c.cluster_n <= 4
        and c.cluster_k == 1
    )


def config_supports(
    config: GemmConfig,
    *,
    gather_A: bool = False,
    varlen_m: bool = False,
    device_capacity: Optional[int] = None,
    device_minor: int = 0,
) -> bool:
    """Structural validity of a config for target SM, cluster dims, and gather_A / varlen_m.

    Single source of truth shared by ``config_valid`` and the analytic heuristic's
    candidate spaces. ``device_capacity`` is the major arch (the config-family
    tag: Rubin (10, 7) and Thor (11, 0) share SM100 configs); ``device_minor``
    carries the minor arch for Rubin-only legality.
    """
    cap = config.device_capacity if device_capacity is None else device_capacity
    cm, cn, ck = config.cluster_m, config.cluster_n, config.cluster_k
    if ck != 1 or cm <= 0 or cn <= 0 or (cm & (cm - 1)) != 0 or (cn & (cn - 1)) != 0:
        return False
    # Mirrors cute_dsl_utils.max_cluster_size (16 on SM90/SM10x incl. Rubin
    # until 32b multicast masks land, 8 on SM110 Thor, 1 on SM8x), plus
    # SM120 GEMM's 1x1 constraint (no TMA multicast).
    max_cluster = 16 if cap in (9, 10) else (8 if cap == 11 else 1)
    if cm * cn > max_cluster:
        return False
    # GemmSm100 always constructs a persistent scheduler and needs a nonzero grid cap.
    if not config.persistent and (config.pingpong or cap in (10, 11)):
        return False
    if config.breuse:
        # Rubin-only, wide-K fp8/blockscaled (dtype gate in config_valid and
        # kernel), tiler_N == inst_N so 32 <= tile_n <= 256 (step 32 covers
        # 2-CTA MN-major B too), tile_k wide-aligned, plain path only.
        if (cap, device_minor) != (10, 7):
            return False
        if (
            config.tile_m not in (256, 512)
            or not (32 <= config.tile_n <= 256)
            or config.tile_n % 32 != 0
        ):
            return False
        if config.tile_k is not None and config.tile_k % 64 != 0:
            return False
        if config.tile_m == 512 and cm % 2 != 0:
            return False
        if config.swap_ab or gather_A or varlen_m or config.split_k != 1:
            return False
    elif cap in (10, 11) and config.tile_m == 256 and cm % 2 != 0:
        return False
    if (gather_A or varlen_m) and config.swap_ab:
        return False
    if gather_A:
        if cn != 1:
            return False
        if cap == 9 and config.tile_n == 208:
            return False
    return True


def _get_sm90_configs(
    epilogue: Optional[str] = None,
    tune_coop: bool = True,
) -> List[GemmConfig]:
    tile_n_vals = [128, 160, 192, 208]
    tile_mn_vals_coop = [(256, tile_n) for tile_n in tile_n_vals] + [
        (128, 224),
        (128, 256),
        # (192, 256),  # Getting IOT instruction (core dumped) in the bwd
    ]
    tile_mn_vals_pingpong = [(128, tile_n) for tile_n in tile_n_vals] + [(192, 128)]
    if epilogue in ["lse"]:
        tile_mn_vals_coop = [(m, n) for m, n in tile_mn_vals_coop if m != 192]
    tile_mn_vals = []
    if tune_coop:
        tile_mn_vals += [(m, n, False) for m, n in tile_mn_vals_coop]
    tile_mn_vals += [(m, n, True) for m, n in tile_mn_vals_pingpong]
    cluster = [(1, 2), (2, 1)]
    # cluster = [(1, 1), (1, 2), (2, 1)]
    if epilogue in ["lse"]:
        cluster = [(1, 2), (2, 1)]
    swap_ab_vals = [False, True]
    if epilogue in ["lse", "gated"]:
        swap_ab_vals = [False]

    return [
        GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            pingpong=pingpong,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            swap_ab=swap_ab,
            device_capacity=9,
            is_dynamic_persistent=False,  # default to not use dynamic persistent on SM90
            use_tma_gather=False,  # TMA gather not supported on SM90
        )
        for (tile_m, tile_n, pingpong), (cluster_m, cluster_n), swap_ab in itertools.product(
            tile_mn_vals,
            cluster,
            swap_ab_vals,
        )
    ]


def _get_sm80_configs() -> List[GemmConfig]:
    tile_mn_warps_vals = [
        (128, 128, 4),
        (128, 128, 8),
        (128, 160, 4),
        # TODO: Make 128x160 work with 8 warps. It currently makes the accumulator
        # N layout odd and fails epilogue retile.
        (128, 192, 4),
        (128, 192, 8),
        (128, 256, 8),
        (128, 64, 4),
        (64, 128, 4),
    ]
    return [
        GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            num_warps=num_warps,
            pingpong=False,
            cluster_m=1,
            cluster_n=1,
            swap_ab=swap_ab,
            device_capacity=8,
            is_dynamic_persistent=False,
            use_tma_gather=False,
        )
        for (tile_m, tile_n, num_warps), tile_k, swap_ab in itertools.product(
            tile_mn_warps_vals, [32, 64], [False, True]
        )
    ]


def _get_sm100_configs(
    epilogue: Optional[str] = None,
) -> List[GemmConfig]:
    tile_n_vals = [16, 32, 64, 128, 160, 192, 224, 256]
    tile_mn_cluster_vals = (
        [(128, tile_n, (1, 1)) for tile_n in tile_n_vals]
        + [(128, tile_n, (1, 2)) for tile_n in tile_n_vals]
        + [(128, tile_n, (2, 1)) for tile_n in tile_n_vals]
        + [(128, tile_n, (2, 2)) for tile_n in tile_n_vals]
        + [(256, tile_n, (2, 1)) for tile_n in tile_n_vals]
        + [(256, tile_n, (2, 2)) for tile_n in tile_n_vals]
        + [(256, 512, (2, 1))]
    )
    # Larger cluster shapes for 2SM MMA + CLC only to avoid excessive CGA quant
    tile_mn_cluster_vals_clc_only = [(256, tile_n, (4, 2)) for tile_n in tile_n_vals] + [
        (256, tile_n, (2, 4)) for tile_n in tile_n_vals
    ]
    swap_ab_vals = [False, True]
    if epilogue in ["lse", "gated"]:
        swap_ab_vals = [False]
    GemmConfigCls = partial(
        GemmConfig, pingpong=False, device_capacity=10
    )  # There's no pingpong on Sm100
    use_tma_gather_vals = [True, False]
    tile_mn_cluster_clc_vals = [
        (tmc, use_clc) for tmc in tile_mn_cluster_vals for use_clc in (True, False)
    ] + [(tmc, True) for tmc in tile_mn_cluster_vals_clc_only]
    configs = [
        GemmConfigCls(
            tile_m=m,
            tile_n=n,
            cluster_m=cm,
            cluster_n=cn,
            swap_ab=sab,
            max_swizzle_size=8,
            is_dynamic_persistent=use_clc,
            use_tma_gather=use_tma_gather,
        )
        for ((m, n, (cm, cn)), use_clc), sab, use_tma_gather in itertools.product(
            tile_mn_cluster_clc_vals, swap_ab_vals, use_tma_gather_vals
        )
    ]
    # Rubin (10, 7) B-collector keep/reuse candidates (fp8/blockscaled only;
    # pruned by config_valid on non-Rubin devices and unsupported dtypes/modes).
    breuse_tile_n_vals = [64, 128, 160, 192, 224, 256]
    breuse_cluster_vals = (
        [(256, n, (1, 1)) for n in breuse_tile_n_vals]
        + [(256, n, (1, 2)) for n in breuse_tile_n_vals]
        + [(256, n, (2, 1)) for n in breuse_tile_n_vals]
        + [(256, n, (2, 2)) for n in breuse_tile_n_vals]
        + [(512, n, (2, 1)) for n in breuse_tile_n_vals]
        + [(512, n, (2, 2)) for n in breuse_tile_n_vals]
    )
    breuse_clc_only = [(512, n, (4, 2)) for n in breuse_tile_n_vals] + [
        (512, n, (2, 4)) for n in breuse_tile_n_vals
    ]
    breuse_clc_vals = [
        (tmc, use_clc) for tmc in breuse_cluster_vals for use_clc in (True, False)
    ] + [(tmc, True) for tmc in breuse_clc_only]
    configs.extend(
        GemmConfigCls(
            tile_m=m,
            tile_n=n,
            cluster_m=cm,
            cluster_n=cn,
            swap_ab=False,
            max_swizzle_size=8,
            is_dynamic_persistent=use_clc,
            use_tma_gather=False,
            breuse=True,
        )
        for (m, n, (cm, cn)), use_clc in breuse_clc_vals
    )
    return configs


def _get_sm120_configs(
    epilogue: Optional[str] = None,
    tune_coop: bool = True,
) -> List[GemmConfig]:
    tile_mn_vals_coop = [(128, 128), (128, 64), (64, 128), (128, 160), (128, 192)]
    tile_mn_vals_pingpong = [(128, 128), (128, 64), (64, 128), (128, 160)]
    tile_mn_vals = []
    if tune_coop:
        tile_mn_vals += [(m, n, False) for m, n in tile_mn_vals_coop]
    tile_mn_vals += [(m, n, True) for m, n in tile_mn_vals_pingpong]
    swap_ab_vals = [False, True]
    if epilogue in ["lse", "gated"]:
        swap_ab_vals = [False]
    return [
        GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            pingpong=pingpong,
            cluster_m=1,
            cluster_n=1,
            swap_ab=swap_ab,
            device_capacity=12,
            is_dynamic_persistent=True,
            use_tma_gather=False,  # TMA gather not supported on SM120
        )
        for (tile_m, tile_n, pingpong), swap_ab in itertools.product(tile_mn_vals, swap_ab_vals)
    ]


def get_all_configs(
    epilogue: Optional[str] = None,
    tune_coop: bool = True,
) -> List[GemmConfig]:
    """Return autotuning configs for all supported device capabilities.

    Each GemmConfig is tagged with its target device_capacity, so the caller can
    filter at runtime by comparing ``config_capacity`` of the tag and of the
    actual device. This avoids querying the device (and initializing a CUDA
    context) at import time.
    """
    return (
        _get_sm80_configs()
        + _get_sm90_configs(epilogue, tune_coop)
        + _get_sm100_configs(epilogue)
        + _get_sm120_configs(epilogue, tune_coop)
    )


def config_capacity(device_capacity: int) -> int:
    """The config family of a device_capacity (a GPU's major arch or a config tag).

    Thor (SM110) runs the SM100 kernel, so it shares the SM100 configs: configs
    tagged 10 or 11 run on either.
    """
    return 10 if device_capacity == 11 else device_capacity


def default_config(device) -> GemmConfig:
    """Per-arch default config (canonical home; gemm_interface re-exports)."""
    from quack.cute_dsl_utils import get_device_capacity

    return _default_config_for_cap(get_device_capacity(device)[0])


def blockscaled_default_config(m: int, n: int, device_capacity: int = 10) -> GemmConfig:
    """Default config for blockscaled GEMM (SM100 unless ``device_capacity``
    says otherwise).

    On SM100, large shapes use a (256, 256) tile: it makes num_acc_stage == 1,
    which turns on ``overlap_accum_sf`` (a second TMEM accumulator stage) so
    the per-tile scale-apply + TMEM drain overlaps the next tile's MMA instead
    of serializing after it.

    On SM120 (warp MMA, no clusters), (128, 128) pingpong — riding CLC via
    is_dynamic_persistent — measured best across mxfp8/nvfp4/mxfp4 at 2048³
    through 8192³ on RTX 5090 (interleaved medians, 2026-07-30). The older
    snapshot codebase's fp4-at->=8192 (256, 128) cooperative rule (see
    AI/sm120_blockscaled_gemm_worklog.md) no longer holds: (256, 128) is now
    the WORST of the three candidates at 8192³ (nvfp4 1051 vs pingpong 1354
    TF); the sole exception is mxfp4 8192³ where (128, 128) coop leads
    pingpong by ~5% — not enough for a format-special rule.
    """
    if device_capacity == 12:
        return _blockscaled_config(128, 128, (1, 1), device_capacity=12, pingpong=True)
    if m >= 512 and n >= 256:
        tile_m, tile_n, cluster = 256, 256, (2, 1)
    elif m >= 512 and n >= 128:
        tile_m, tile_n, cluster = 256, 128, (2, 1)
    else:
        tile_m, tile_n, cluster = 128, 128, (1, 1)
    return _blockscaled_config(tile_m, tile_n, cluster)


_SM100_SWAP_CONFIGS = {
    tile_n: GemmConfig(
        tile_m=256 if tile_n >= 64 else 128,
        tile_n=tile_n,
        cluster_m=2 if tile_n >= 64 else 1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=True,
        swap_ab=True,
        device_capacity=10,
    )
    for tile_n in (16, 32, 64, 128)
}


def small_m_swap_config(
    m: int,
    n: int,
    sm_count: Optional[int],
    device_capacity: int,
    blockscaled: bool = False,
    l: int = 1,
    split_k: int = 1,
) -> Optional[GemmConfig]:
    """Per-arch swap-AB default for decode-size M, or None.

    On SM100/SM110 (0 < M <= 128), swaps weights onto kernel M and tokens onto
    the narrowest legal token tile ((64, 128) for blockscaled, since the SF
    TMEM datapath is 64-N granular; (16, 32, 64, 128) for dense; tiles >= 64
    use 2-CTA MMA). Splits into a smaller tile when total CTAs fit within 3/4
    of an SM wave, avoiding extra weight reads once weight tiles already fill
    over half the GPU.
    """
    if device_capacity in (10, 11):
        if m <= 0 or m > 128 or n <= 0:
            return None
        token_tiles = (64, 128) if blockscaled else (16, 32, 64, 128)
        weight_tiles = ((n + 127) // 128) * l * split_k
        wave_budget = (3 * sm_count) // 4 if sm_count is not None else 0
        tile_n = next(
            (
                t
                for t in token_tiles
                if t >= m
                or (sm_count is not None and weight_tiles * ((m + t - 1) // t) <= wave_budget)
            ),
            token_tiles[-1],
        )
        return _SM100_SWAP_CONFIGS[tile_n]
    return None


@lru_cache(maxsize=None)
def _blockscaled_config(tile_m, tile_n, cluster, device_capacity=10, pingpong=False):
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster[0],
        cluster_n=cluster[1],
        pingpong=pingpong,
        is_dynamic_persistent=True,
        device_capacity=device_capacity,
    )


@lru_cache(maxsize=None)
def _default_config_for_cap(cap):
    if cap == 8:
        return GemmConfig(
            tile_m=128,
            tile_n=128,
            tile_k=32,
            num_warps=4,
            cluster_m=1,
            cluster_n=1,
            pingpong=False,
            is_dynamic_persistent=False,
            device_capacity=8,
        )
    elif cap in [10, 11]:
        return GemmConfig(
            tile_m=256,
            tile_n=256,
            cluster_m=2,
            cluster_n=1,
            pingpong=False,
            is_dynamic_persistent=True,
            device_capacity=10,
        )
    elif cap == 12:
        return GemmConfig(
            tile_m=128,
            tile_n=128,
            cluster_m=1,
            cluster_n=1,
            pingpong=True,
            is_dynamic_persistent=True,
            device_capacity=12,
        )
    else:
        return GemmConfig(
            tile_m=128,
            tile_n=192,
            cluster_m=2,
            cluster_n=1,
            pingpong=True,
            is_dynamic_persistent=False,
        )
