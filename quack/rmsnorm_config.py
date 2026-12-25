# Copyright (c) 2025, Wentao Guo, Ted Zadouri, Tri Dao.

"""Launch configuration for the RMSNorm forward and backward kernels.

Mirrors :mod:`quack.gemm_config`: frozen dataclasses that capture the launch
knobs, plus arch-specific factories that own the heuristics.

To benchmark or retune these heuristics after kernel changes, see
``benchmarks/tune_norm_heuristics.py`` (includes the retuning guide in its
module docstring).
"""

import itertools
import math
from dataclasses import dataclass
from typing import List, Optional

import torch

from quack.cute_dsl_utils import max_cluster_size, max_full_gpu_cluster_size


@dataclass(frozen=True)
class RmsNormFwdConfig:
    num_threads: int
    threads_per_row: int
    cluster_n: int
    # None = compute once into registers; "smem" / "gmem" = reload x (and
    # residual) before the post-reduction epilogue.
    reload_from: Optional[str]
    # Defer the weight/bias load until after the row reduction.
    delay_w_load: bool = False

    def smem_bytes(
        self,
        N: int,
        dtype_width: int,
        *,
        vecsize: int,
        arch_major: int,
        res_width: int = 0,
        is_layernorm: bool = False,
    ) -> int:
        """Dynamic bytes per CTA, in RMSNorm.kernel's allocation order."""
        row_quantum = self.threads_per_row * vecsize
        cluster_n = min(self.cluster_n, max_cluster_size(arch_major), max(1, N // row_quantum))
        quantum = row_quantum * cluster_n
        tile_n = (N + quantum - 1) // quantum * row_quantum
        tile_elems = self.num_threads // self.threads_per_row * tile_n
        size = tile_elems * dtype_width // 8
        if res_width > 0:
            size = (size + 15) // 16 * 16
            size += tile_elems * res_width // 8
        size = (size + 7) // 8 * 8
        stages = 2 if is_layernorm else 1
        size += self.num_threads // 32 * cluster_n * stages * 4
        if cluster_n > 1:
            size = (size + 7) // 8 * 8
            size += stages * 8
        return size

    @classmethod
    def from_analytical_heuristic(
        cls,
        N: int,
        dtype_width: int,
        arch_major: Optional[int] = None,
        is_layernorm: bool = False,
        *,
        arch_minor: Optional[int] = None,
        res_width: int = 0,
        vecsize: Optional[int] = None,
    ) -> "RmsNormFwdConfig":
        """Pick a launch config from the unified analytical heuristic.

        ``arch_major`` / ``arch_minor`` default to the current device's
        capability. One unified ``row_bytes``-based ladder covers SM80/SM86/SM89,
        SM90, SM100/103, and SM120, parameterized by each arch's hardware
        ``max_cluster`` (1 on SM8x, 8 on SM110/SM12x, 16 on SM90/SM10x) and exact
        opt-in smem capacity. For autotuning, use :func:`get_all_fwd_configs`.
        """
        capacity = _max_dynamic_smem_bytes(arch_major, arch_minor)
        if arch_major is None:
            arch_major = _detect_arch_major()
        if vecsize is None:
            vecsize = math.gcd(N, 128 // max(dtype_width, res_width or dtype_width))
        return _select_fwd_config(
            N,
            dtype_width,
            arch_major,
            is_layernorm,
            res_width=res_width,
            vecsize=vecsize,
            capacity=capacity,
        )


def _select_fwd_config(
    N: int,
    dtype_width: int,
    arch_major: int,
    is_layernorm: bool,
    *,
    res_width: int = 0,
    vecsize: Optional[int] = None,
    capacity: Optional[int] = None,
) -> RmsNormFwdConfig:
    """Unified forward launch heuristic for RMSNorm and LayerNorm (SM80..SM120).

    The forward kernel buffers one stage of ``sX`` (plus optional ``sRes``) in
    smem without TMA, and keeps ``x`` in fp32 registers across the row
    reduction(s) unless ``reload_from="smem"``.

    Knob rationale (validated on A100, RTX 4090, H100, B300, and RTX 5090):
    - **Clustering (``cluster_n``):** Sized in ``row_bytes = N * dtype_bytes``
      (capped by ``max_cluster_size(arch_major)``) so fp16/bf16 and fp32 share
      one smem- and bandwidth-proportional ladder:
      - ``<= 32 KB``: single CTA (<=32 KB ``sX``, <=64 KB with same-dtype
        residual -> fits SM120's 99 KB smem and avoids cluster sync on narrow rows).
      - ``<= 64 KB``: 4-CTA clusters (16 KB/CTA; beats c1/c2 by 4-13% on H100/B300).
      - ``<= 128 KB``: 8-CTA clusters (16 KB/CTA; beats c1/c2 by ~22% on B300 fp32 32K).
      - ``> 128 KB``: ``max_cluster`` (16 on SM90/SM100, 8 on SM110/SM120; keeps each
        CTA <=32 KB without residual and <=64 KB with same-dtype residual up to
        bf16 128K / fp32 64K).
      The ladder stops at ``max_full_gpu_cluster_size`` (4 on SM110, whose 8-CTA
      clusters only run on 8 of 20 SMs: c4 matched or beat c8, by up to 2x, at
      bf16 64K-128K / fp32 32K-128K on Thor), so CTAs there hold up to twice
      the bytes above (e.g. 64 KB ``sX`` at bf16 128K).
      If the chosen cluster overflows ``capacity`` (e.g. mixed-dtype fp32
      residual on SM120), ``cluster_n`` is doubled up to ``max_cluster``.
    - **CTA threads (``num_threads``, ``threads_per_row``):** Narrow rows
      (``N <= 2048``) pack multiple rows per 128-thread CTA: ``N <= 1024``
      (and ``N <= 1536`` for LayerNorm, whose two row reductions pay the
      cross-warp smem barrier twice) stays at ``tpr <= 32`` (1 warp/row = pure
      warp-shuffle reduction with no cross-warp smem barrier, beating ``tpr=64``
      by up to 13% at ``N=1024`` and up to 27% on LayerNorm ``1024 < N <= 1536``
      on B200), while wider rows up to ``N <= 2048`` bump to ``tpr=64`` (cutting
      elements per thread from 64 to 32 and avoiding small/medium-M regressions
      at ``N=2048`` across SM90/SM100/SM120). Wider rows use 1 row/CTA
      (128 threads when per-CTA ``tile_n < 16K``, 256 threads at ``>= 16K`` to
      cap per-thread elements and avoid LN spills on A100/RTX 4090 where 128
      threads at 16K LN is 1.10-1.17x slower).
    - **Reloading ``x`` from smem (``reload_from``):** Triggered at
      ``elems_per_thread >= 64`` for 16-bit inputs (or ``>= 128`` for fp32).
      Keeping ``>=64`` low-precision elements live as fp32 across reductions
      (especially LayerNorm's 2-pass ``x`` + ``x_centered``) spills the
      255-reg/thread file (up to 12.2x slower at N=16K bf16 LN on A100 and
      1.25-1.29x slower at N=8K/16K bf16 LN on B300), whereas fp32 at 64
      elems/thread (e.g. N=8K) avoids widening overhead and reloading 256 B/thread
      from smem is slower (up to 1.32x on B300).
    """
    max_cluster = max_cluster_size(arch_major)
    spread_cluster = max_full_gpu_cluster_size(arch_major)
    row_bytes = N * (dtype_width // 8)
    if max_cluster == 1 or row_bytes <= 32 * 1024:
        cluster_n = 1
    elif row_bytes <= 64 * 1024:
        cluster_n = min(4, spread_cluster)
    elif row_bytes <= 128 * 1024:
        cluster_n = min(8, spread_cluster)
    else:
        cluster_n = spread_cluster

    if vecsize is None:
        vecsize = math.gcd(N, 128 // max(dtype_width, res_width or dtype_width))
    if capacity is None:
        capacity = _max_dynamic_smem_bytes(arch_major)

    def _make_cfg(cn: int) -> RmsNormFwdConfig:
        if N <= 64:
            nt, tpr = 128, 8
        elif N <= 128:
            nt, tpr = 128, 16
        elif N <= (1536 if is_layernorm else 1024):
            # 1 warp/row: pure warp-shuffle reduction with no cross-warp smem barrier.
            # LayerNorm pays the barrier twice, so 1 warp/row stays faster up to N=1536.
            nt, tpr = 128, 32
        elif N <= 2048:
            nt, tpr = 128, 64
        else:
            tile_n_est = N // cn
            nt = tpr = 256 if tile_n_est >= 16 * 1024 else 128
        elems_per_thread = (N // cn) // tpr
        reload_from = (
            "smem"
            if elems_per_thread >= 128 or (dtype_width < 32 and elems_per_thread >= 64)
            else None
        )
        return RmsNormFwdConfig(
            num_threads=nt,
            threads_per_row=tpr,
            cluster_n=cn,
            reload_from=reload_from,
            delay_w_load=False,
        )

    cn = min(cluster_n, max_cluster)
    cfg = _make_cfg(cn)
    if capacity > 0:
        useful_max_cluster = min(max_cluster, max(1, (N // vecsize) // cfg.threads_per_row))
        while (
            cn * 2 <= useful_max_cluster
            and cfg.smem_bytes(
                N,
                dtype_width,
                vecsize=vecsize,
                arch_major=arch_major,
                res_width=res_width,
                is_layernorm=is_layernorm,
            )
            > capacity
        ):
            cn *= 2
            cfg = _make_cfg(cn)
    return cfg


def resolve_rmsnorm_fwd_config(
    N: int,
    dtype_width: int,
    *,
    res_width: int = 0,
    vecsize: Optional[int] = None,
    is_layernorm: bool = False,
    config: Optional[RmsNormFwdConfig] = None,
) -> RmsNormFwdConfig:
    """Resolve the fwd heuristic config (if None) and reject configs that exceed CTA smem."""
    if vecsize is None:
        vecsize = math.gcd(N, 128 // max(dtype_width, res_width or dtype_width))
    if config is None:
        config = RmsNormFwdConfig.from_analytical_heuristic(
            N,
            dtype_width,
            is_layernorm=is_layernorm,
            res_width=res_width,
            vecsize=vecsize,
        )
    capacity = _max_dynamic_smem_bytes()
    if capacity:
        from quack.cute_dsl_utils import get_device_capacity

        major, minor = get_device_capacity()
        needed = config.smem_bytes(
            N,
            dtype_width,
            vecsize=vecsize,
            arch_major=major,
            res_width=res_width,
            is_layernorm=is_layernorm,
        )
        if needed > capacity:
            raise ValueError(
                f"RMSNorm requires {needed} bytes of dynamic shared memory "
                f"per CTA, but sm_{major}{minor} supports {capacity} bytes"
            )
    return config


@dataclass(frozen=True)
class RmsNormBwdConfig:
    num_threads: int
    threads_per_row: int
    cluster_n: int
    # None = recompute from registers; "smem" = reload from shared memory.
    reload_wdy: Optional[str]
    reload_x: Optional[str]
    use_tma: bool
    # Number of smem stages used by the prefetch pipeline. Drives both the
    # cp.async (use_tma=False) and TMA (use_tma=True) paths, which lead by
    # ``smem_stages - 1`` batches. Larger depths hide more latency at the cost
    # of smem footprint.
    smem_stages: int = 2

    def uses_tma(
        self,
        N: int,
        dtype_width: int,
        dout_width: int,
        per_head: bool,
        tma_aligned: bool = True,
    ) -> bool:
        # TMA requires 16-byte alignment on row width, base pointers, and row strides.
        return (
            self.use_tma
            and tma_aligned
            and not per_head
            and (N * dtype_width // 8) % 16 == 0
            and (N * dout_width // 8) % 16 == 0
        )

    def smem_bytes(
        self,
        N: int,
        dtype_width: int,
        dout_width: int,
        *,
        vecsize: int,
        arch_major: int,
        per_head: bool = False,
        is_layernorm: bool = False,
        tma_aligned: bool = True,
    ) -> int:
        """Dynamic bytes per CTA, in RMSNormBackward.kernel's allocation order."""
        # ReductionBase caps the cluster to nonempty tiles, then rounds each tile
        # up to a whole vector per thread (including partial rows).
        row_quantum = self.threads_per_row * vecsize
        cluster_n = min(self.cluster_n, max_cluster_size(arch_major), max(1, N // row_quantum))
        quantum = row_quantum * cluster_n
        tile_n = (N + quantum - 1) // quantum * row_quantum
        tile_elems = self.num_threads // self.threads_per_row * tile_n
        use_tma = self.uses_tma(N, dtype_width, dout_width, per_head, tma_aligned=tma_aligned)
        align = 128 if use_tma else 16
        # The cluster reduction pipeline's two full/empty barrier pairs are
        # in the reserved partition, before the aligned X and dO data buffers.
        size = max(32, align) if cluster_n > 1 else 0
        size += tile_elems * self.smem_stages * dtype_width // 8
        size = (size + align - 1) // align * align
        size += tile_elems * self.smem_stages * dout_width // 8
        # Two reduction slots per warp and peer (two pairs for LayerNorm).
        size += self.num_threads // 32 * cluster_n * 2 * (2 if is_layernorm else 1) * 4
        return size + (self.smem_stages * 2 * 8 if use_tma else 0)

    @classmethod
    def from_analytical_heuristic(
        cls,
        N: int,
        dtype_width: int,
        dout_width: int,
        arch_major: Optional[int] = None,
        T_hint: int = 0,
        num_acc: int = 1,
        *,
        arch_minor: Optional[int] = None,
        vecsize: Optional[int] = None,
        per_head: bool = False,
        is_layernorm: bool = False,
        tma_aligned: bool = True,
    ) -> "RmsNormBwdConfig":
        """Pick a launch config from the hand-tuned analytical heuristic.

        ``arch_major`` / ``arch_minor`` default to the current device's capability:
        - ``arch_major >= 9``: unified SM90+ heuristic (Hopper, Blackwell SM10x,
          RTX 50 SM12x), parameterized by each arch's opt-in smem capacity and
          hardware max cluster size.
        - ``arch_major < 9``: legacy SM8x path (no cluster, no TMA; 163 KB on
          SM80 vs 99 KB on SM86/SM89).
        ``num_acc`` is the number of persistent fp32 row accumulators the kernel
        carries (dw and/or db partials); it drives register-pressure decisions.
        For autotuning, use :func:`get_all_bwd_configs`.
        """
        capacity = _max_dynamic_smem_bytes(arch_major, arch_minor)
        if arch_major is None:
            arch_major = _detect_arch_major()
        if vecsize is None:
            vecsize = math.gcd(N, 128 // max(dtype_width, dout_width))
        if arch_major >= 9:
            return _select_sm90_plus_bwd_config(
                N,
                dtype_width,
                dout_width,
                arch_major,
                T_hint,
                num_acc,
                vecsize=vecsize,
                per_head=per_head,
                is_layernorm=is_layernorm,
                capacity=capacity,
                tma_aligned=tma_aligned,
            )
        return _select_sm80_bwd_config(
            N,
            dtype_width,
            dout_width,
            arch_major,
            vecsize=vecsize,
            per_head=per_head,
            is_layernorm=is_layernorm,
            capacity=capacity,
        )


def resolve_rmsnorm_bwd_config(
    N: int,
    dtype_width: int,
    dout_width: int,
    *,
    vecsize: Optional[int] = None,
    per_head: bool = False,
    is_layernorm: bool = False,
    T_hint: int = 0,
    num_acc: int = 1,
    config: Optional[RmsNormBwdConfig] = None,
    tma_aligned: bool = True,
) -> RmsNormBwdConfig:
    """Resolve the heuristic config (if None) and reject configs that exceed CTA smem."""
    if vecsize is None:
        vecsize = math.gcd(N, 128 // max(dtype_width, dout_width))
    layout = dict(
        vecsize=vecsize,
        per_head=per_head,
        is_layernorm=is_layernorm,
        tma_aligned=tma_aligned,
    )
    if config is None:
        config = RmsNormBwdConfig.from_analytical_heuristic(
            N, dtype_width, dout_width, T_hint=T_hint, num_acc=num_acc, **layout
        )
    capacity = _max_dynamic_smem_bytes()
    if capacity:
        from quack.cute_dsl_utils import get_device_capacity

        major, minor = get_device_capacity()
        needed = config.smem_bytes(N, dtype_width, dout_width, arch_major=major, **layout)
        if needed > capacity:
            raise ValueError(
                f"RMSNormBackward requires {needed} bytes of dynamic shared memory "
                f"per CTA, but sm_{major}{minor} supports {capacity} bytes"
            )
    return config


def _narrow_row_bwd_config(N: int) -> Optional[RmsNormBwdConfig]:
    """Safety floor for very narrow rows (N <= 512) shared across all archs."""
    if N <= 64:
        threads_per_row = 8
    elif N <= 128:
        threads_per_row = 16
    elif N <= 256:
        threads_per_row = 32
    elif N <= 512:
        threads_per_row = 64
    else:
        return None
    return RmsNormBwdConfig(
        num_threads=128,
        threads_per_row=threads_per_row,
        cluster_n=1,
        reload_wdy=None,
        reload_x=None,
        use_tma=False,
    )


def _fit_bwd_smem(
    make_cfg,
    N: int,
    threads_per_row: int,
    cluster_n: int,
    dtype_width: int,
    dout_width: int,
    arch_major: int,
    vecsize: Optional[int],
    per_head: bool,
    is_layernorm: bool,
    capacity: Optional[int],
    tma_aligned: bool = True,
) -> RmsNormBwdConfig:
    """Fit ``(cluster_n, smem_stages)`` under ``capacity`` while keeping derived flags in sync.

    1. Double ``cluster_n`` up to ``min(max_full_gpu_cluster_size, _cap_cluster_n)``
       until the exact CTA smem footprint fits.
    2. If that still overflows, step ``smem_stages`` down to 1 so wide rows
       (e.g. fp32 64K / bf16 128K on SM120) still launch single-buffered.
    3. Only then double ``cluster_n`` on up to ``max_cluster``. This only differs
       from 1-2 on SM110, where single-stage c4 beat double-stage c8 at bf16 128K
       by up to 2.3x (but lost 1.2x on bf16/fp32 LayerNorm).
    """
    max_cluster = max_cluster_size(arch_major)
    spread_cluster = max_full_gpu_cluster_size(arch_major)
    if vecsize is None:
        vecsize = math.gcd(N, 128 // max(dtype_width, dout_width))
    if capacity is None:
        capacity = _max_dynamic_smem_bytes(arch_major)
    cn = min(cluster_n, max_cluster)
    stages = 2
    cfg = make_cfg(cn, stages)
    if capacity > 0:
        layout = dict(
            vecsize=vecsize,
            arch_major=arch_major,
            per_head=per_head,
            is_layernorm=is_layernorm,
            tma_aligned=tma_aligned,
        )
        useful_max_cluster = max(1, (N // vecsize) // threads_per_row)

        def overflows(c: RmsNormBwdConfig) -> bool:
            return c.smem_bytes(N, dtype_width, dout_width, **layout) > capacity

        for limit in (spread_cluster, max_cluster):
            while cn * 2 <= min(limit, useful_max_cluster) and overflows(cfg):
                cn *= 2
                cfg = make_cfg(cn, stages)
            while stages > 1 and overflows(cfg):
                stages -= 1
                cfg = make_cfg(cn, stages)
    return cfg


def _select_sm80_bwd_config(
    N: int,
    dtype_width: int,
    dout_width: int,
    arch_major: int = 8,
    *,
    vecsize: Optional[int] = None,
    per_head: bool = False,
    is_layernorm: bool = False,
    capacity: Optional[int] = None,
) -> RmsNormBwdConfig:
    """Launch heuristic for RMSNorm/LayerNorm bwd on SM8x (Ampere/Ada: no cluster, no TMA).

    Because SM8x lacks cluster reductions (``cluster_n=1``) and TMA
    (``use_tma=False``), wide rows accumulate large per-thread fragments and hit
    smem limits early (163 KB on A100 SM80, 99 KB on RTX 4090 SM89).

    Knob rationale (validated on A100 SXM4 80GB):
    - **CTA threads:** 128 for ``N <= 4096`` (keeps high occupancy), 256 for
      ``N > 4096`` (halves per-thread fp32 ``dw``/``db`` accumulators).
    - **Reloading from smem:** ``reload_wdy="smem"`` once per-thread fragment
      reaches ``>= 64 B`` (eliminates a 12.8x register spill at bf16 N=16K LN
      and 1.66x at bf16 N=16K RMSNorm on A100); ``reload_x="smem"`` once
      fragment reaches ``>= 128 B`` (bf16 32K, fp32 16K).
    - **SMEM fitting:** ``_fit_bwd_smem`` steps ``smem_stages`` from 2 to 1
      when double-buffered ``sX + sdO`` overflows smem, enabling bf16 32K and
      fp32 16K on A100 (and bf16 16K / fp32 8K on 99 KB SM89) instead of OOB.
    """
    if (narrow := _narrow_row_bwd_config(N)) is not None:
        return narrow

    max_bytes = max(dtype_width, dout_width) // 8
    num_threads = threads_per_row = 128 if N <= 4096 else 256

    def _make_cfg(cn: int, stages: int) -> RmsNormBwdConfig:
        bytes_per_thread_frag = (N // cn) // threads_per_row * max_bytes
        return RmsNormBwdConfig(
            num_threads=num_threads,
            threads_per_row=threads_per_row,
            cluster_n=cn,
            reload_wdy="smem" if bytes_per_thread_frag >= 64 else None,
            reload_x="smem" if bytes_per_thread_frag >= 128 else None,
            use_tma=False,
            smem_stages=stages,
        )

    return _fit_bwd_smem(
        _make_cfg,
        N,
        threads_per_row,
        cluster_n=1,
        dtype_width=dtype_width,
        dout_width=dout_width,
        arch_major=arch_major,
        vecsize=vecsize,
        per_head=per_head,
        is_layernorm=is_layernorm,
        capacity=capacity,
    )


def _select_sm90_plus_bwd_config(
    N: int,
    dtype_width: int,
    dout_width: int,
    arch_major: int = 10,
    T_hint: int = 0,
    num_acc: int = 1,
    *,
    vecsize: Optional[int] = None,
    per_head: bool = False,
    is_layernorm: bool = False,
    capacity: Optional[int] = None,
    tma_aligned: bool = True,
) -> RmsNormBwdConfig:
    """Unified launch heuristic for RMSNorm/LayerNorm bwd on SM90, SM100/103, and SM120.

    All three architectures share the same 64K-register SM file (255 regs/thread),
    TMA, and DSMEM cluster reductions; they differ in opt-in smem capacity
    (227 KB on SM90/SM100 vs 99 KB on SM120) and max cluster size (16 vs 8).

    Knob rationale (validated L2-cold across H100, B300, and RTX 5090):
    - **Clustering (``cluster_n``):** Sized in ``row_bytes = N * max(x, dout)``
      and 1-stage ``sX + sdO`` bytes ``stage_row_bytes = N * (x + dout)``:
      - ``stage_row_bytes >= 256 KB`` (bf16/bf16 >= 64K, fp32/fp32 >= 32K):
        ``max_cluster`` (16 on SM90/SM100, 8 on SM110/SM120). Capping at 8 on 227 KB
        GPUs left 16K elems/CTA at bf16 128K and spilled registers (1.5-2.2x
        slower on B300, 4.6-6x slower on H100), and slowed bf16 64K by 12-18%
        on H100. Gating on ``stage_row_bytes`` rather than ``max(x, dout)``
        avoids over-clustering mixed-dtype 32K (bf16/fp32, fp32/bf16), whose
        true 1-stage ``sX + sdO`` is only 192 KB (24 KB/CTA at c8) and regressed
        5-16% on B200 when pushed to c16.
      - ``row_bytes >= 48 KB`` (bf16 32K, fp32 16K, mixed 32K): 8-CTA clusters
        (step back to 4 only when ``T_hint <= 1024`` and ``row_bytes <= 64 KB``
        so small batches keep enough clusters per wave).
      - Both cap at ``max_full_gpu_cluster_size`` (4 on SM110, whose 8-CTA
        clusters only run on 8 of 20 SMs: c4 beat c8 by up to 1.8x at bf16
        32K-128K / fp32 32K-64K on Thor).
      - ``16..48 KB`` (bf16 16K, fp32 8K): single CTA on SM100 (empirically
        beats 2-CTA by ~1.6x on B300); 2-CTA on SM90 (empirically +15-39% on
        H100); auto-bumped from 1 to 2 on SM120 by ``_fit_bwd_smem`` (128 KB
        overflows SM120's 99 KB limit).
      - ``<= 16 KB``: single CTA to avoid cluster sync overhead.
    - **CTA threads (``num_threads``, ``threads_per_row``):** Default 128 for
      occupancy; bump to 256 whenever per-CTA elements would spill fp32
      ``dw``/``db`` accumulators:
      - single/2-CTA wide rows (``row_bytes > 16 KB``);
      - clustered tiles with ``> 8K`` elems/CTA (past 64 elems/thread at 128
        threads, fp32 ``dw`` accumulators spill across all 255-reg SM90+ GPUs:
        up to 23x on H100 SM90 and 22x on B200 SM100 at 128K < N < 256K c16,
        up to 10.6x on Thor SM110 at 32K < N < 64K c4, and up to 8x on RTX 5090
        SM120 at 64K < N < 128K c8), or ``== 8K`` elems/CTA with
        ``num_acc >= 2`` (LayerNorm: fixes bf16 64K on SM120 and 128K on
        SM90/SM100) or fp32 ``x`` (``dtype_width >= 32``: +15% on H100, +30% on
        B200 at fp32 128K, tie on Thor 32K and RTX 5090 64K);
      - single-CTA ``row_bytes >= 16 KB`` (e.g. bf16 8K) with ``num_acc >= 2``
        on SM90/SM120 (on SM100, ``128/c1/T/sm/sm`` beats ``256/c1/T/sm/-`` by
        ~1.3x at bf16 8K LN).
    - **TMA (``use_tma``):** Frees per-thread ``cp.async`` address registers and
      wins or ties on SM90 and SM100 (up to +18-27% on H100, +11-20% on B300).
      Kept off for single-CTA bf16 RMSNorm at 16..32 KB, where ``cp.async``
      matches or edges out TMA on B300, and for clustered tiles on SM110/SM12x:
      there ``cp.async`` was 1.06x faster on average on the RTX 5090 (up to
      1.24x at bf16 64K-128K) and 1.03x on Thor (up to 1.44x, but 5-15% slower
      at bf16 32K LayerNorm), for single-CTA 16-bit tiles with ``row_bytes > 16 KB``
      (bf16/fp16 8K < N <= 12K) on SM120 (where TMA drops from 267 to 176-194 GB/s
      past N=8192 on RTX 5070 Laptop: 1.38-1.51x slower at M=4096, 1.63-1.68x at
      M=512, even with zero spills and <255 regs), and for wide 256-thread 16-bit
      clustered tiles
      (``>= 96 B``/thread, e.g. bf16 192K-256K RMSNorm and LayerNorm), where
      TMA address math triggers register spills on both SM90 (1.4-1.6x RMSNorm
      256K, 7.3-7.6x LayerNorm 256K, 1.16-1.25x LayerNorm 192K on H100) and
      SM100 (1.26-1.76x RMSNorm 256K, 1.05-1.18x LayerNorm 192K-256K on B200).
      Narrower tiles, 128-thread tiles, and fp32 tiles keep TMA on SM90/SM100.
    - **Reloading (``reload_wdy``, ``reload_x``):** Reload ``wdy`` from smem on
      clustered rows or ``>= 64 B``/thread fragments. Reload ``x`` only on wide
      single-CTA tiles (fp32 ``>= 64 B``/thread, or ``num_acc >= 2`` with
      ``>= 128 B``/thread such as B300 bf16 8K LN at 128 threads); clustered
      tiles keep ``x`` in registers (avoids smem traffic, +31% on 5090 bf16 128K LN).
    - **Huge clustered tiles (``>= 128`` allocated elems/thread, SM110 only):**
      Reached when the cluster is capped below what the row needs (bf16 128K at
      c4). Reload ``x`` from smem: 1.25-2.5x faster than keeping it in registers
      on Thor, except bf16/fp32 LayerNorm (1.3x slower). Unmeasured elsewhere, so
      not applied (reachable at bf16 ~128K with 128 threads on SM12x and from
      bf16 512K on SM90/SM100).
    - **SMEM fitting (``_fit_bwd_smem``):** Reaches exact ``smem_bytes <= capacity``
      whenever some cluster/stage combination fits, by doubling ``cluster_n`` (up
      to ``max_full_gpu_cluster_size``), stepping ``smem_stages`` down from 2 to 1
      (enabling fp32 64K / bf16 128K on SM120), and only then doubling
      ``cluster_n`` up to ``max_cluster``. Otherwise it returns the last candidate
      and ``resolve_rmsnorm_bwd_config`` rejects the shape.
    """
    if (narrow := _narrow_row_bwd_config(N)) is not None:
        return narrow

    max_bytes = max(dtype_width, dout_width) // 8
    row_bytes = N * max_bytes
    # Actual 1-stage sX + sdO smem bytes; avoids overestimating mixed-dtype
    # (bf16/fp32, fp32/bf16) 32K rows (192 KB) as fp32/fp32 (256 KB).
    stage_row_bytes = N * (dtype_width + dout_width) // 8
    max_cluster = max_cluster_size(arch_major)
    spread_cluster = max_full_gpu_cluster_size(arch_major)

    if stage_row_bytes >= 256 * 1024:
        cluster_n = spread_cluster
    elif row_bytes >= 48 * 1024:
        cluster_n = min(4 if 0 < T_hint <= 1024 and row_bytes <= 64 * 1024 else 8, spread_cluster)
    elif row_bytes > 16 * 1024:
        cluster_n = 2 if arch_major == 9 else 1
    else:
        cluster_n = 1

    # Ceiling elems/CTA (matches kernel vector rounding so ragged N > 8192*cn doesn't
    # undercount into 128 threads). All SM90+ GPUs share a 255-reg/thread SM file:
    # at 128 threads, each thread holds tile_n_est/128 fp32 dw (and db if LN) regs
    # plus in-register x (reload_x=None on clustered tiles):
    # - tile_n_est == 8192 (64 elems/thread): 16-bit RMSNorm (~64 dw + 32 x regs) fits
    #   at 128 threads for higher occupancy; LayerNorm (num_acc >= 2, +64 db regs) and
    #   fp32 x (dtype_width >= 32, +32 x regs) cross into register pressure -> 256.
    # - tile_n_est > 8192 (> 64 elems/thread): spills at 128 threads on every SM90+ arch
    #   (c16: 128K-256K on SM90/SM100, c8: 64K-128K on SM120, c4: 32K-64K on SM110) -> 256.
    tile_n_est = -(-N // min(cluster_n, max_cluster))
    if (
        # Single/2-CTA wide rows (bf16 >8K / fp32 >4K): >64 elems/thread at 128 threads.
        (row_bytes > 16 * 1024 and cluster_n <= 2)
        or (
            cluster_n >= 2
            and (tile_n_est > 8192 or (tile_n_est == 8192 and (num_acc >= 2 or dtype_width >= 32)))
        )
        # Single-CTA 16 KB LayerNorm (bf16 8K): 256 threads avoids spills on SM90/SM120;
        # SM100 prefers 128 threads with reload_x="smem".
        or (cluster_n == 1 and row_bytes >= 16 * 1024 and num_acc >= 2 and arch_major != 10)
    ):
        num_threads, threads_per_row = 256, 256
    else:
        num_threads, threads_per_row = 128, 128

    if vecsize is None:
        vecsize = math.gcd(N, 128 // max(dtype_width, dout_width))
    # Clustered tiles load with cp.async on SM110/SM12x (measured on Thor and the RTX 5090);
    # SM90/SM100 keep TMA.
    cp_async_clusters = arch_major in (11, 12)

    def _make_cfg(cn: int, stages: int) -> RmsNormBwdConfig:
        bytes_per_thread_frag = (N // cn) // threads_per_row * max_bytes
        # Elements per thread as the kernel allocates them (tiles round up to whole vectors).
        alloc_elems_per_thread = -(-N // (threads_per_row * vecsize * cn)) * vecsize
        # The x reload for huge clustered tiles was measured only on SM110.
        huge_cluster_tile = arch_major == 11 and cn >= 2 and alloc_elems_per_thread >= 128
        if cn >= 2:
            # Wide 256-thread 16-bit clustered tiles (>= 96 B/thread, e.g. bf16 192K-256K
            # RMSNorm/LayerNorm) spill under TMA on both SM90 (up to 1.6x RMSNorm, 7.6x
            # LayerNorm 256K) and SM100 (up to 2.0x RMSNorm, 1.18x LayerNorm); cp.async avoids
            # the spill. 128-thread tiles, narrower tiles, and fp32 tiles keep TMA.
            wide_16bit_tile = (
                max_bytes == 2 and threads_per_row >= 256 and bytes_per_thread_frag >= 96
            )
            use_tma = not (cp_async_clusters or wide_16bit_tile)
        else:
            # Single-CTA 16-bit tiles with row_bytes > 16 KB (N=8200..12288) on SM120
            # drop from ~267 to 176-194 GB/s under TMA on RTX 5070 Laptop even without
            # register spills (N=9216..12288 emit 144-192 UTMALDG.2D per row pair vs
            # 128 at N=8192); fp32 and N <= 8192 keep TMA.
            sm120_wide_single_16bit = arch_major == 12 and max_bytes == 2 and row_bytes > 16 * 1024
            use_tma = not sm120_wide_single_16bit and (
                (max_bytes >= 4 and row_bytes >= 16 * 1024) or num_acc >= 2 or row_bytes <= 8 * 1024
            )
        reload_wdy = "smem" if cn >= 2 or bytes_per_thread_frag >= 64 else None
        reload_x = (
            "smem"
            if huge_cluster_tile
            or (
                cn == 1
                and (
                    (max_bytes >= 4 and bytes_per_thread_frag >= 64)
                    or (num_acc >= 2 and bytes_per_thread_frag >= 128)
                )
            )
            else None
        )
        return RmsNormBwdConfig(
            num_threads=num_threads,
            threads_per_row=threads_per_row,
            cluster_n=cn,
            reload_wdy=reload_wdy,
            reload_x=reload_x,
            use_tma=use_tma,
            smem_stages=stages,
        )

    return _fit_bwd_smem(
        _make_cfg,
        N,
        threads_per_row,
        cluster_n,
        dtype_width,
        dout_width,
        arch_major,
        vecsize,
        per_head,
        is_layernorm,
        capacity,
        tma_aligned=tma_aligned,
    )


def _get_sm_count_default(N: int, sm_count: int) -> int:
    # Tune persistent cluster count for occupancy vs dw_partial/db_partial HBM
    # traffic. For N > 8192 (clustered tiles, cluster_n >= 2), sm_count // 2 is
    # >= 1 full wave of clusters (1 wave at c2, 4 at c8, 8 at c16) while cutting
    # dw_partial size 4x vs sm_count * 2 (+7-18% faster on H100 & RTX 5090).
    if N <= 256:
        return sm_count * 16
    if N <= 1024:
        return sm_count * 8
    if N <= 2048:
        return sm_count * 4
    if N <= 4096:
        return sm_count * 2
    if N <= 8192:
        return sm_count
    return max(1, sm_count // 2)


def _get_sm_count_blackwell(N: int, sm_count: int) -> int:
    # SM100/SM110 keep single-CTA tiles up to N=16384 bf16, so 2 CTAs/SM stays
    # higher-occupancy there.
    if N <= 256:
        return sm_count * 16
    if N <= 1024:
        return sm_count * 8
    if N <= 2048:
        return sm_count * 4
    return sm_count * 2


def get_sm_count(N: int, device: torch.device) -> int:
    """Return the persistent backward grid size (``dw_partial`` / ``db_partial`` row count).

    This only affects performance (wave occupancy vs partial-gradient buffer
    size and reduction traffic), never numerical correctness.
    """
    props = torch.cuda.get_device_properties(device)
    if props.major in (10, 11):
        return _get_sm_count_blackwell(N, props.multi_processor_count)
    return _get_sm_count_default(N, props.multi_processor_count)


_CTA_THREAD_SIZE = (128, 256)
# Both tuners sweep 64/128/256 threads per row. The forward grid is built before N
# is known, so it must also enumerate 8/16/32: the heuristic uses these widths for
# narrow rows (e.g. 32 at N=1024). The per-call pruner keeps only the exact heuristic
# config at those widths, rather than benchmarking every narrow-row variant.
_SWEEP_THREADS_PER_ROW = (64, 128, 256)
_FWD_THREADS_PER_ROW = (8, 16, 32, *_SWEEP_THREADS_PER_ROW)
# Stage 1 enables wide rows on 99 KB/163 KB GPUs (and 256K fp32 on 227 KB);
# stages 2-3 cover double/triple prefetching, and the pruner drops any
# candidate whose exact smem_bytes exceeds opt-in capacity.
_AUTOTUNE_SMEM_STAGES = (1, 2, 3)


def _max_dynamic_smem_bytes(
    arch_major: Optional[int] = None,
    arch_minor: Optional[int] = None,
) -> int:
    """Per-CTA opt-in dynamic smem capacity for the target arch.

    GPU-blind on purpose: resolves the capability via ``get_device_capacity``
    (honors ``QUACK_ARCH``) and looks the capacity up in the DSL's per-arch
    table instead of calling ``torch.cuda.get_device_properties``. Async-compile
    pool workers pin ``QUACK_ARCH`` before importing so ``torch.cuda`` is never
    touched in forked children.

    When ``arch_major`` is explicitly given, looks up ``sm_{arch_major}{minor}``
    (using ``arch_minor`` if passed, else the live/``QUACK_ARCH`` minor when
    ``major`` matches, else ``0``) so heuristics and tests targeting a specific
    arch (including SM80 163 KB vs SM86/SM89 99 KB) work identically on any host.

    Returns 0 when no capability can be determined (callers treat this as
    "no smem-budget guard").
    """
    import os

    from cutlass.memory import SmemAllocator

    if arch_major is not None:
        if arch_minor is not None:
            minor = arch_minor
        else:
            minor = 0
            if os.environ.get("QUACK_ARCH") is not None or torch.cuda.is_available():
                from quack.cute_dsl_utils import get_device_capacity

                dev_major, dev_minor = get_device_capacity()
                if dev_major == arch_major:
                    minor = dev_minor
        major = arch_major
    else:
        if os.environ.get("QUACK_ARCH") is None and not torch.cuda.is_available():
            return 0
        from quack.cute_dsl_utils import get_device_capacity

        major, minor = get_device_capacity()
    try:
        # Matches torch's shared_memory_per_block_optin for all supported archs
        # (e.g. sm_90/sm_100/sm_103: 232448, sm_80: 166912, sm_86/sm_89/sm_120: 101376).
        return SmemAllocator.capacity_in_bytes(f"sm_{major}{minor}")
    except ValueError:
        return 0


def _detect_arch_major() -> int:
    """Return the major device capability of the current CUDA device.

    Honors the ``QUACK_ARCH`` override (via ``get_device_capacity``) so
    GPU-blind processes — compile-pool workers, CPU-only boxes — never
    initialize CUDA here. This function runs when ``quack.rmsnorm`` is imported
    (its module-level ``get_all_fwd_configs()`` call), so a raw
    ``torch.cuda.current_device()`` would create a CUDA context on import,
    which both slows imports and poisons forked children (torch's
    "Cannot re-initialize CUDA in forked subprocess" guard).

    Falls back to 0 (no-cluster, no-TMA) when CUDA is unavailable so the
    autotune search space stays well-defined for CPU-only imports.
    """
    import os

    if os.environ.get("QUACK_ARCH") is None and not torch.cuda.is_available():
        return 0
    from quack.cute_dsl_utils import get_device_capacity

    return get_device_capacity()[0]


def get_all_fwd_configs() -> List[RmsNormFwdConfig]:
    """Exhaustive search space of RMSNorm fwd configs for the current device.

    The search space is over launch knobs only — ``device_capacity`` is not a
    tunable parameter, so the current device's capability is queried once and
    used to bound ``cluster_n``.
    """
    arch_major = _detect_arch_major()
    max_cluster = max_cluster_size(arch_major)
    cluster_vals = tuple(c for c in (1, 2, 4, 8, 16) if c <= max_cluster)
    reload_from_vals = (None, "smem", "gmem")
    delay_w_load_vals = (False,)

    configs: List[RmsNormFwdConfig] = []
    for num_threads, threads_per_row, cluster_n, reload_from, delay_w_load in itertools.product(
        _CTA_THREAD_SIZE,
        _FWD_THREADS_PER_ROW,
        cluster_vals,
        reload_from_vals,
        delay_w_load_vals,
    ):
        if threads_per_row > num_threads:
            continue
        if num_threads % threads_per_row != 0:
            continue
        configs.append(
            RmsNormFwdConfig(
                num_threads=num_threads,
                threads_per_row=threads_per_row,
                cluster_n=cluster_n,
                reload_from=reload_from,
                delay_w_load=delay_w_load,
            )
        )
    return configs


def get_all_bwd_configs() -> List[RmsNormBwdConfig]:
    """Exhaustive search space of RMSNorm bwd configs for the current device.

    Like :func:`get_all_fwd_configs`, the current device's capability bounds
    ``cluster_n`` and gates ``use_tma`` (TMA requires SM90+). ``smem_stages``
    sweeps the safe depths in :data:`_AUTOTUNE_SMEM_STAGES`.
    """
    arch_major = _detect_arch_major()
    max_cluster = max_cluster_size(arch_major)
    cluster_vals = tuple(c for c in (1, 2, 4, 8, 16) if c <= max_cluster)
    use_tma_vals = (False, True) if arch_major >= 9 else (False,)
    reload_vals = (None, "smem")

    configs: List[RmsNormBwdConfig] = []
    for (
        num_threads,
        threads_per_row,
        cluster_n,
        reload_wdy,
        reload_x,
        use_tma,
        smem_stages,
    ) in itertools.product(
        _CTA_THREAD_SIZE,
        _SWEEP_THREADS_PER_ROW,
        cluster_vals,
        reload_vals,
        reload_vals,
        use_tma_vals,
        _AUTOTUNE_SMEM_STAGES,
    ):
        if threads_per_row > num_threads:
            continue
        if num_threads % threads_per_row != 0:
            continue
        configs.append(
            RmsNormBwdConfig(
                num_threads=num_threads,
                threads_per_row=threads_per_row,
                cluster_n=cluster_n,
                reload_wdy=reload_wdy,
                reload_x=reload_x,
                use_tma=use_tma,
                smem_stages=smem_stages,
            )
        )
    return configs


def _rmsnorm_fwd_vecsize(kwargs: dict) -> int:
    from quack.compile_utils import tensor_align_elems

    x = kwargs["x"]
    N = int(x.size(-1))
    return math.gcd(
        N,
        *(
            tensor_align_elems(t)
            if (t.shape[-1] <= 1 or t.stride(-1) == 1)
            else max(16 // t.element_size(), 1)
            for name in ("x", "weight", "bias", "residual", "out", "residual_out")
            if (t := kwargs.get(name)) is not None
        ),
    )


def rmsnorm_fwd_tuning_key(named_args: dict) -> tuple:
    """Alignment portion of the rmsnorm_fwd_tuned autotune cache key."""
    return (_rmsnorm_fwd_vecsize(named_args),)


def _rmsnorm_bwd_alignment(kwargs: dict) -> tuple[int, bool]:
    from quack.compile_utils import tensor_align_elems

    x = kwargs["x"]
    dout = kwargs.get("dout")
    N = int(x.size(-1))
    x_bytes = x.element_size()
    dout_bytes = dout.element_size() if dout is not None else x_bytes
    vecsize = math.gcd(
        N,
        *(
            tensor_align_elems(t)
            if (t.shape[-1] <= 1 or t.stride(-1) == 1)
            else max(16 // t.element_size(), 1)
            for name in ("x", "weight", "dout", "dx", "dresidual_out", "dresidual")
            if (t := kwargs.get(name)) is not None
        ),
    )
    for name in ("dw_partial", "db_partial"):
        if (t := kwargs.get(name)) is not None and (t.shape[-1] <= 1 or t.stride(-1) == 1):
            t_align = tensor_align_elems(t)
            if t_align < 4:
                vecsize = math.gcd(vecsize, t_align)
    x_tma_ok = (x.shape[-1] > 1 and x.stride(-1) != 1) or tensor_align_elems(x) * x_bytes == 16
    dout_tma_ok = (
        dout is None
        or (dout.shape[-1] > 1 and dout.stride(-1) != 1)
        or tensor_align_elems(dout) * dout_bytes == 16
    )
    return vecsize, (x_tma_ok and dout_tma_ok)


def rmsnorm_bwd_tuning_key(named_args: dict) -> tuple:
    """Alignment portion of the rmsnorm_bwd_tuned autotune cache key."""
    return _rmsnorm_bwd_alignment(named_args)


def prune_invalid_rmsnorm_fwd_configs(configs, named_args: dict, **kwargs):
    """Select forward autotune candidates for this row from the device-specific grid.

    The regular sweep drops layouts with ``threads_per_row * cluster_n > N`` to
    avoid idle lanes or CTAs. This is a performance filter, not a launch limit:
    on tiny rows even the heuristic can leave lanes idle. Keep its exact config
    so the tuner can compare against the untuned path. The per-CTA shared-memory
    limit still applies to every candidate, including the heuristic.
    """
    kwargs = named_args | kwargs
    x = kwargs["x"]
    residual = kwargs.get("residual")
    is_layernorm = bool(kwargs.get("is_layernorm", False))
    N = int(x.size(-1))
    x_width = x.element_size() * 8
    res_width = residual.element_size() * 8 if residual is not None else 0
    vecsize = _rmsnorm_fwd_vecsize(kwargs)
    arch_major = _detect_arch_major()
    capacity = _max_dynamic_smem_bytes()
    heuristic = _select_fwd_config(
        N,
        x_width,
        arch_major,
        is_layernorm,
        res_width=res_width,
        vecsize=vecsize,
        capacity=capacity,
    )
    smallest_overflow = None
    pruned = []
    for ac in configs:
        c = ac.kwargs["config"]
        if c != heuristic and (
            c.threads_per_row not in _SWEEP_THREADS_PER_ROW or c.threads_per_row * c.cluster_n > N
        ):
            continue
        if capacity:
            needed = c.smem_bytes(
                N,
                x_width,
                vecsize=vecsize,
                arch_major=arch_major,
                res_width=res_width,
                is_layernorm=is_layernorm,
            )
            if needed > capacity:
                if smallest_overflow is None or needed < smallest_overflow:
                    smallest_overflow = needed
                continue
        pruned.append(ac)
    if not pruned and smallest_overflow is not None:
        from quack.cute_dsl_utils import get_device_capacity

        major, minor = get_device_capacity()
        raise ValueError(
            f"No RMSNorm autotune config fits N={N}, x={x_width} bits: smallest requires "
            f"{smallest_overflow} bytes of dynamic shared memory per CTA, but sm_{major}{minor} "
            f"supports {capacity} bytes"
        )
    return pruned


def prune_invalid_rmsnorm_bwd_configs(configs, named_args: dict, **kwargs):
    """Check the per-CTA smem budget and fwd shape filter, plus ``use_tma`` drops
    that mirror the runtime ``USE_TMA`` guard in :class:`RMSNormBackward`
    (``USE_TMA = use_tma and not per_head and row_bytes_x % 16 == 0 and
    row_bytes_do % 16 == 0``). Configs that would silently fall back to the
    cp.async path are dropped here so the autotune bench doesn't time the
    same kernel twice and pick whichever happens to bench faster by noise.
    """
    kwargs = named_args | kwargs
    x = kwargs["x"]
    dout = kwargs.get("dout")
    N = int(x.size(-1))
    per_head = bool(kwargs.get("per_head", x.dim() == 3))
    is_layernorm = bool(kwargs.get("is_layernorm", False))
    x_bytes = x.element_size()
    dout_bytes = dout.element_size() if dout is not None else x_bytes
    vecsize, tma_aligned = _rmsnorm_bwd_alignment(kwargs)
    arch_major = _detect_arch_major()
    capacity = _max_dynamic_smem_bytes()
    smallest_overflow = None
    pruned = []
    for ac in configs:
        c = ac.kwargs["config"]
        if c.threads_per_row * c.cluster_n > N:
            continue
        if c.use_tma and not c.uses_tma(
            N, x_bytes * 8, dout_bytes * 8, per_head, tma_aligned=tma_aligned
        ):
            continue
        if capacity:
            needed = c.smem_bytes(
                N,
                x_bytes * 8,
                dout_bytes * 8,
                vecsize=vecsize,
                arch_major=arch_major,
                per_head=per_head,
                is_layernorm=is_layernorm,
                tma_aligned=tma_aligned,
            )
            if needed > capacity:
                if smallest_overflow is None or needed < smallest_overflow:
                    smallest_overflow = needed
                continue
        pruned.append(ac)
    if not pruned and smallest_overflow is None:
        # Narrow rows (N < 64) drop every sweep candidate (tpr >= 64 > N); fall back to
        # the analytical narrow-row heuristic so rmsnorm_bwd_tuned still launches cleanly.
        from quack.autotuner import AutotuneConfig

        heuristic = RmsNormBwdConfig.from_analytical_heuristic(
            N,
            x_bytes * 8,
            dout_bytes * 8,
            arch_major=arch_major,
            vecsize=vecsize,
            per_head=per_head,
            is_layernorm=is_layernorm,
            tma_aligned=tma_aligned,
        )
        needed = heuristic.smem_bytes(
            N,
            x_bytes * 8,
            dout_bytes * 8,
            vecsize=vecsize,
            arch_major=arch_major,
            per_head=per_head,
            is_layernorm=is_layernorm,
            tma_aligned=tma_aligned,
        )
        if not capacity or needed <= capacity:
            pruned.append(AutotuneConfig(config=heuristic))
        else:
            smallest_overflow = needed
    if not pruned and smallest_overflow is not None:
        from quack.cute_dsl_utils import get_device_capacity

        major, minor = get_device_capacity()
        raise ValueError(
            f"No RMSNormBackward autotune config fits N={N}, x={x_bytes * 8} bits, "
            f"dout={dout_bytes * 8} bits: smallest requires {smallest_overflow} bytes "
            f"of dynamic shared memory per CTA, but sm_{major}{minor} supports {capacity} bytes"
        )
    return pruned
