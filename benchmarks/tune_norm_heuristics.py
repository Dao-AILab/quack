"""Unified L2-cold heuristic tuning and data-collection benchmark for RMSNorm / LayerNorm.

Measures the analytical heuristic in ``quack.rmsnorm_config`` against a swept
candidate grid ("oracle") across forward/backward, RMSNorm/LayerNorm, multiple
``(activation, weight)`` dtype pairs, optional residual-add fusion, and shape
regimes.

Protocol:
- Thermal warmup (``gpu_thermal_warmup``) to settle GPU clocks before timing.
- L2-cold buffer rotation (``bench_candidates_interleaved`` /
  ``bench_cuda_graph_l2_rotate``) with ``torch.randn`` inputs so timings reflect
  DRAM/HBM-backed execution rather than L2 replays.
- Interleaved rounds with rotated candidate order and median aggregation to
  cancel clock drift and shared-node jitter.
- Set ``QUACK_CACHE_ENABLED=0`` when ablating ``@cute.kernel`` / ``const_expr``
  edits so stale cubins do not mask timing changes.

Retuning Guide (for future changes to ``quack/rmsnorm.py`` or new GPUs):
- **Generality first:** Prefer a single physical rule driven by ``row_bytes``,
  ``tile_n``, per-thread fragment bytes, ``vecsize``, ``max_cluster``, and exact
  per-CTA ``smem_bytes <= capacity``. Accepting a 1-2% gap from per-shape oracle
  is preferable to per-GPU or per-dtype branches. Only split by arch class
  (e.g., SM8x lacking clusters/TMA) or specialize a key arch (e.g., SM100) for
  real hardware boundaries or large (>5-10% / register-spill) wins.
- **Architecture matrix:**
  - SM80 (A100, 163 KB smem, no cluster/TMA) vs SM86/SM89 (3090/4090, 99 KB smem,
    no cluster/TMA — ``_max_dynamic_smem_bytes()`` uses ``(major, minor)`` so
    SM86/SM89 step down to ``smem_stages=1`` at bf16 16K / fp32 8K).
  - SM90 (H100, 227 KB smem, max cluster 16, TMA).
  - SM100/SM103 (B200/B300, 227 KB smem, max cluster 16, TMA; top priority).
  - SM120 (RTX 5090, 99 KB smem, max cluster 8, TMA; also verify CI path via
    ``QUACK_ARCH=120`` on H100).
- **What to sweep:**
  - Passes & ops: both ``fwd`` and ``bwd``; both ``rmsnorm`` (``num_acc=1``) and
    ``layernorm`` (``num_acc=2`` hits the 255-reg/thread spill cliff earlier).
  - Dtype pairs: ``bf16/fp32`` (``vecsize=4``, 64-bit loads), ``bf16/bf16``
    (``vecsize=8``, 128-bit loads shift TMA vs ``cp.async`` and ragged-N rounding),
    and ``fp32/fp32`` (2x ``row_bytes`` and 2x smem reload traffic, no widening).
  - Residual fusion (``--residual same`` / ``fp32``): doubles FWD smem with
    ``sRes`` and adds ``dres``/``dres_out`` register pressure in BWD.
  - Shape regimes: ``--regime small-m`` (``T_hint <= 1024`` wave quantization)
    and ``--regime wide`` (ragged N like 6152 / 12304 that round ``tile_n`` over
    99 KB smem, plus non-power-of-2 interior points like 1536 / 49152 / 98304 /
    196608 between heuristic thresholds so register-spill cliffs don't hide
    between powers of 2).
- **SMEM model & docs:** If you change smem allocations in ``RMSNorm`` or
  ``RMSNormBackward``, update ``RmsNorm{Fwd,Bwd}Config.smem_bytes`` to match
  ``SmemAllocator`` byte-for-byte, verify ``test_rmsnorm_bwd_config_sm120_smem_budget``
  (native + ``QUACK_ARCH=120/89/80``), and update the knob-rationale docstrings
  in ``quack/rmsnorm_config.py``.

Examples:
    # Full default sweep (fwd+bwd, rmsnorm+layernorm, bf16/fp32 + bf16/bf16 + fp32/fp32)
    python benchmarks/tune_norm_heuristics.py --out-json out/norm_b300.json

    # Quick bf16-weight vs fp32-weight comparison on backward only
    python benchmarks/tune_norm_heuristics.py --passes bwd --dtypes bf16/fp32,bf16/bf16 --top-k 3

    # Small-M wave-quantization sweep (tests T_hint <= 1024 clustering)
    python benchmarks/tune_norm_heuristics.py --passes bwd --regime small-m

    # Exhaustive oracle search on specific shapes with residual fusion
    python benchmarks/tune_norm_heuristics.py --shapes 4096x8192,2048x16384 --residual same --grid full

    # Compare against an earlier baseline JSON on the same GPU
    python benchmarks/tune_norm_heuristics.py --compare-json out/norm_before.json
"""

import argparse
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from quack.bench.bench_utils import (
    bench_candidates_interleaved,
    collect_gpu_env,
    gpu_thermal_warmup,
)
from quack.cute_dsl_utils import max_cluster_size
from quack.rmsnorm import _bucket_T_hint, rmsnorm_bwd_tuned, rmsnorm_fwd_tuned
from quack.rmsnorm_config import (
    RmsNormBwdConfig,
    RmsNormFwdConfig,
    get_all_bwd_configs,
    get_all_fwd_configs,
    get_sm_count,
)

DTYPE_MAP: Dict[str, Optional[torch.dtype]] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "none": None,
}

DTYPE_SHORT: Dict[Optional[torch.dtype], str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    None: "none",
}

VALID_PASSES = ("fwd", "bwd")
OP_ALIASES: Dict[str, bool] = {
    "rmsnorm": False,
    "rms": False,
    "layernorm": True,
    "ln": True,
}

_HEATMAP_DIMS = (1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768)
_HEATMAP_SHAPES = [(m, n) for n in _HEATMAP_DIMS for m in _HEATMAP_DIMS]

# Shape regimes: (M, N) lists chosen to keep total working set similar across N
# while crossing every smem, cluster, and register-pressure boundary.
SHAPE_REGIMES: Dict[str, Dict[str, List[Tuple[int, int]]]] = {
    "default": {
        "16bit": [
            (4096, 1024),
            (4096, 1536),  # between 1-warp (1024) and 2-warp (2048) fwd boundary
            (4096, 4096),
            (4096, 8192),
            (4096, 16384),
            (2048, 32768),
            (1024, 65536),
            (1024, 98304),  # SM120 c8 (8K, 16K) elems/CTA interior
            (1024, 131072),
            (512, 196608),  # SM90/SM100 c16 (8K, 16K) elems/CTA & 96 B/thr cutoff
        ],
        "32bit": [
            (4096, 1536),  # between 1-warp (1024) and 2-warp (2048) fwd boundary
            (4096, 4096),
            (4096, 8192),
            (2048, 16384),
            (2048, 32768),
            (1024, 49152),  # SM110 c4 (8K, 16K) elems/CTA interior
            (1024, 65536),
        ],
    },
    "small-m": {
        "16bit": [
            (256, 4096),
            (512, 8192),
            (512, 16384),
            (512, 32768),
            (512, 65536),
        ],
        "32bit": [
            (256, 4096),
            (512, 8192),
            (512, 16384),
            (512, 32768),
        ],
    },
    "wide": {
        "16bit": [
            (4096, 12304),  # ragged tile_n rounding across 99 KB smem
            (2048, 32768),
            (2048, 49152),  # SM110 c4 (8K, 16K) elems/CTA interior
            (1024, 65536),
            (1024, 98304),  # SM120 c8 (8K, 16K) elems/CTA interior
            (1024, 131072),
            (512, 196608),  # SM90/SM100 c16 (8K, 16K) elems/CTA & 96 B/thr cutoff
            (512, 262144),
        ],
        "32bit": [
            (4096, 6152),  # ragged tile_n rounding across 99 KB smem
            (2048, 16384),
            (2048, 32768),
            (1024, 49152),  # SM110 c4 (8K, 16K) elems/CTA interior
            (1024, 65536),
            (512, 131072),
            (512, 196608),  # SM90/SM100 c16 (8K, 16K) elems/CTA interior
        ],
    },
    # 8x8 Cartesian T x D grid matching PR #132/#138 heatmaps (64 shapes x 4 dtypes = 256).
    "heatmap": {
        "16bit": _HEATMAP_SHAPES,
        "32bit": _HEATMAP_SHAPES,
    },
}

# Focused candidate grids indexed by max row_bytes (first matching band wins).
# FWD entries: (num_threads, threads_per_row, cluster_n); swept over reload_from in (None, "smem").
_FWD_FOCUSED_BANDS: Tuple[Tuple[int, Tuple[Tuple[int, int, int], ...]], ...] = (
    (
        8 * 1024,
        ((128, 32, 1), (128, 64, 1), (128, 128, 1), (256, 64, 1), (256, 128, 1), (256, 256, 1)),
    ),
    (
        32 * 1024,
        ((128, 64, 1), (128, 128, 1), (256, 128, 1), (256, 256, 1), (128, 128, 2), (256, 256, 2)),
    ),
    (
        64 * 1024,
        ((256, 256, 1), (128, 128, 2), (256, 256, 2), (128, 128, 4), (256, 256, 4), (128, 128, 8)),
    ),
    (
        1 << 60,
        (
            (256, 256, 1),
            (256, 256, 2),
            (128, 128, 4),
            (256, 256, 4),
            (128, 128, 8),
            (256, 256, 8),
            (128, 128, 16),
            (256, 256, 16),
        ),
    ),
)

# BWD entries (SM90+): (num_threads, cluster_n, use_tma, reload_wdy, reload_x);
# swept over smem_stages in (2, 1).
_BWD_FOCUSED_BANDS: Tuple[
    Tuple[int, Tuple[Tuple[int, int, bool, Optional[str], Optional[str]], ...]], ...
] = (
    (
        8 * 1024,
        (
            (128, 1, False, None, None),
            (128, 1, True, None, None),
            (128, 1, True, "smem", None),
            (256, 1, False, None, None),
            (256, 1, True, None, None),
        ),
    ),
    (
        16 * 1024,
        (
            (128, 1, False, None, None),
            (128, 1, False, "smem", None),
            (128, 1, True, "smem", None),
            (128, 1, True, "smem", "smem"),
            (256, 1, False, None, None),
            (256, 1, True, "smem", None),
            (256, 2, False, "smem", None),
        ),
    ),
    (
        32 * 1024,
        (
            (128, 1, True, "smem", "smem"),
            (256, 1, False, None, None),
            (256, 1, False, "smem", None),
            (256, 1, True, "smem", None),
            (256, 1, True, "smem", "smem"),
            (128, 2, False, "smem", None),
            (128, 2, True, "smem", None),
            (256, 2, False, "smem", None),
            (256, 2, True, "smem", None),
            (128, 4, False, "smem", None),
            (128, 4, True, "smem", None),
        ),
    ),
    (
        64 * 1024,
        (
            (128, 4, False, "smem", None),
            (128, 4, True, "smem", None),
            (128, 4, True, "smem", "smem"),
            (256, 4, False, "smem", None),
            (256, 4, True, "smem", None),
            (128, 8, False, "smem", None),
            (128, 8, False, "smem", "smem"),
            (128, 8, True, "smem", None),
            (128, 8, True, "smem", "smem"),
            (256, 8, False, "smem", None),
            (256, 8, True, "smem", None),
        ),
    ),
    (
        1 << 60,
        (
            (128, 8, False, "smem", None),
            (128, 8, False, "smem", "smem"),
            (128, 8, True, "smem", None),
            (128, 8, True, "smem", "smem"),
            (256, 8, False, "smem", None),
            (256, 8, False, "smem", "smem"),
            (256, 8, True, "smem", None),
            (256, 8, True, "smem", "smem"),
            (128, 16, False, "smem", None),
            (128, 16, False, "smem", "smem"),
            (128, 16, True, "smem", None),
            (128, 16, True, "smem", "smem"),
            (256, 16, False, "smem", None),
            (256, 16, True, "smem", None),
        ),
    ),
)


def _select_band(row_bytes: int, bands: Sequence[Tuple[int, Sequence[Any]]]) -> Sequence[Any]:
    for limit, specs in bands:
        if row_bytes <= limit:
            return specs
    return bands[-1][1]


def _lookup_dtype(name: str) -> Optional[torch.dtype]:
    key = name.strip().lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unknown dtype {name!r}; expected one of {sorted(DTYPE_MAP)}")
    return DTYPE_MAP[key]


def parse_dtype_specs(
    spec: str,
) -> List[Tuple[torch.dtype, torch.dtype, Optional[torch.dtype]]]:
    """Parse comma-separated ``x[:out][/weight]`` dtype specs.

    Examples:
      - ``bf16/fp32`` -> ``(bf16, bf16, fp32)`` (out/dout defaults to x)
      - ``bf16:fp32`` -> ``(bf16, fp32, fp32)`` (weight defaults to fp32)
      - ``fp32:bf16/bf16`` -> ``(fp32, bf16, bf16)``
    """
    specs = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        act_out_s, w_s = item.split("/", 1) if "/" in item else (item, "fp32")
        if ":" in act_out_s:
            act_s, out_s = act_out_s.split(":", 1)
        else:
            act_s, out_s = act_out_s, act_out_s
        act_dt, out_dt, w_dt = _lookup_dtype(act_s), _lookup_dtype(out_s), _lookup_dtype(w_s)
        if act_dt is None or out_dt is None:
            raise ValueError(f"Activation/output dtype cannot be 'none': {item}")
        specs.append((act_dt, out_dt, w_dt))
    return specs


def parse_shapes(spec: str) -> List[Tuple[int, int]]:
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "x" not in item.lower():
            raise ValueError(f"Invalid shape {item!r}; expected MxN (e.g. 4096x8192)")
        m_s, n_s = item.lower().split("x", 1)
        out.append((int(m_s), int(n_s)))
    return out


def parse_passes(spec: str) -> List[str]:
    passes = []
    for raw in spec.split(","):
        p = raw.strip().lower()
        if not p:
            continue
        if p not in VALID_PASSES:
            raise ValueError(f"Unknown pass {raw!r}; expected one of {VALID_PASSES}")
        if p not in passes:
            passes.append(p)
    return passes


def parse_ops(spec: str) -> List[bool]:
    """Return deduplicated list of ``is_layernorm`` flags in CLI order."""
    is_ln_list: List[bool] = []
    for raw in spec.split(","):
        o = raw.strip().lower()
        if not o:
            continue
        if o not in OP_ALIASES:
            raise ValueError(f"Unknown op {raw!r}; expected one of {sorted(OP_ALIASES)}")
        is_ln = OP_ALIASES[o]
        if is_ln not in is_ln_list:
            is_ln_list.append(is_ln)
    return is_ln_list


def short_fwd_cfg(c: RmsNormFwdConfig) -> str:
    rf = "sm" if c.reload_from == "smem" else ("gm" if c.reload_from == "gmem" else "-")
    return f"{c.num_threads}/{c.threads_per_row}/c{c.cluster_n}/{rf}"


def short_bwd_cfg(c: RmsNormBwdConfig) -> str:
    rw = "sm" if c.reload_wdy == "smem" else "-"
    rx = "sm" if c.reload_x == "smem" else "-"
    tma = "T" if c.use_tma else "F"
    nt_s = (
        str(c.num_threads)
        if c.num_threads == c.threads_per_row
        else f"{c.num_threads}/{c.threads_per_row}"
    )
    return f"{nt_s}/c{c.cluster_n}/s{c.smem_stages}/{tma}/{rw}/{rx}"


def _compute_vecsize(N: int, dtypes: Sequence[Optional[torch.dtype]]) -> int:
    widths = [dt.itemsize * 8 for dt in dtypes if dt is not None]
    return math.gcd(N, 128 // max(widths))


def fwd_candidates(
    N: int,
    x_bits: int,
    res_bits: int,
    vecsize: int,
    arch_major: int,
    is_ln: bool,
    capacity: int,
    grid_mode: str,
    heuristic_cfg: RmsNormFwdConfig,
) -> List[RmsNormFwdConfig]:
    max_cn = max_cluster_size(arch_major)
    if grid_mode == "heuristic":
        raw = []
    elif grid_mode == "full":
        raw = [
            c
            for c in get_all_fwd_configs()
            if c.reload_from != "gmem"
            and (c.threads_per_row == c.num_threads or (c.cluster_n == 1 and N <= 2048))
        ]
    else:
        row_bytes = N * (x_bits // 8)
        if max_cn == 1:
            specs = (
                _FWD_FOCUSED_BANDS[0][1]
                if row_bytes <= 8 * 1024
                else ((128, 128, 1), (256, 256, 1))
            )
        else:
            specs = _select_band(row_bytes, _FWD_FOCUSED_BANDS)
        raw = [
            RmsNormFwdConfig(nt, tpr, cn, rf, delay_w_load=False)
            for nt, tpr, cn in specs
            for rf in (None, "smem")
        ]

    seen = set()
    cands: List[RmsNormFwdConfig] = []
    for cfg in [heuristic_cfg, *raw]:
        if cfg in seen or cfg.cluster_n > max_cn or cfg.threads_per_row * cfg.cluster_n > N:
            continue
        smem = cfg.smem_bytes(
            N,
            x_bits,
            vecsize=vecsize,
            arch_major=arch_major,
            res_width=res_bits,
            is_layernorm=is_ln,
        )
        if capacity and smem > capacity:
            continue
        seen.add(cfg)
        cands.append(cfg)
    return cands


def bwd_candidates(
    N: int,
    x_bits: int,
    dout_bits: int,
    vecsize: int,
    arch_major: int,
    is_ln: bool,
    capacity: int,
    grid_mode: str,
    heuristic_cfg: RmsNormBwdConfig,
) -> List[RmsNormBwdConfig]:
    max_cn = max_cluster_size(arch_major)
    if grid_mode == "heuristic":
        raw = []
    elif grid_mode == "full":
        raw = [
            c
            for c in get_all_bwd_configs()
            if c.threads_per_row == c.num_threads or (c.cluster_n == 1 and N <= 2048)
        ]
    else:
        if max_cn == 1:
            specs = [
                (nt, 1, False, rw, rx)
                for nt in (128, 256)
                for rw, rx in ((None, None), ("smem", None), ("smem", "smem"))
            ]
        else:
            specs = _select_band(N * (max(x_bits, dout_bits) // 8), _BWD_FOCUSED_BANDS)
        raw = [
            RmsNormBwdConfig(nt, nt, cn, rw, rx, use_tma, stages)
            for nt, cn, use_tma, rw, rx in specs
            for stages in (2, 1)
        ]

    seen = set()
    cands: List[RmsNormBwdConfig] = []
    for cfg in [heuristic_cfg, *raw]:
        if cfg in seen or cfg.cluster_n > max_cn or cfg.threads_per_row * cfg.cluster_n > N:
            continue
        if arch_major < 9 and cfg.use_tma:
            continue
        if cfg.use_tma and not cfg.uses_tma(N, x_bits, dout_bits, per_head=False):
            continue
        smem = cfg.smem_bytes(
            N, x_bits, dout_bits, vecsize=vecsize, arch_major=arch_major, is_layernorm=is_ln
        )
        if capacity and smem > capacity:
            continue
        seen.add(cfg)
        cands.append(cfg)
    return cands


def _resolve_res_dtype(residual_mode: str, act_dt: torch.dtype) -> Optional[torch.dtype]:
    if residual_mode == "none":
        return None
    if residual_mode == "same":
        return act_dt
    return _lookup_dtype(residual_mode)


def _fill_nan(tensors: Sequence[Optional[torch.Tensor]]) -> None:
    for t in tensors:
        if t is not None:
            t.fill_(float("nan"))


def _fwd_ref_outputs(
    x: torch.Tensor,
    out_dt: torch.dtype,
    w: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    res: Optional[torch.Tensor],
    eps: float,
    is_ln: bool,
) -> List[torch.Tensor]:
    xf = x.float() + res.float() if res is not None else x.float()
    mean_ref = xf.mean(dim=-1) if is_ln else None
    xc = xf - mean_ref.unsqueeze(-1) if is_ln else xf
    rstd_ref = torch.rsqrt(xc.square().mean(dim=-1) + eps)
    y = xc * rstd_ref.unsqueeze(-1)
    if w is not None:
        y = y * w.float()
    if bias is not None:
        y = y + bias.float()
    refs = [y.to(out_dt), rstd_ref]
    if is_ln:
        refs.append(mean_ref)
    if res is not None:
        refs.append(xf.to(res.dtype))
    return refs


def _bwd_ref_outputs(
    x: torch.Tensor,
    w: Optional[torch.Tensor],
    dout: torch.Tensor,
    rstd: torch.Tensor,
    mean: Optional[torch.Tensor],
    dres_out: Optional[torch.Tensor],
    separate_dres: bool,
    has_dw: bool,
    has_db: bool,
    is_ln: bool,
    inv_sqrt_m: float,
) -> List[torch.Tensor]:
    xf = x.float()
    x_hat = (xf - mean.unsqueeze(-1)) * rstd.unsqueeze(-1) if is_ln else xf * rstd.unsqueeze(-1)
    dy = dout.float()
    wdy = dy * w.float() if w is not None else dy
    c1 = (x_hat * wdy).mean(dim=-1, keepdim=True)
    c2 = wdy.mean(dim=-1, keepdim=True) if is_ln else 0.0
    dx_f32 = (wdy - x_hat * c1 - c2) * rstd.unsqueeze(-1)
    if dres_out is not None:
        dx_f32 = dx_f32 + dres_out.float()
    refs = [dx_f32.to(x.dtype)]
    if separate_dres:
        refs.append(dx_f32.to(dres_out.dtype))
    if has_dw:
        refs.append((dy * x_hat).sum(dim=0) * inv_sqrt_m)
    if has_db:
        refs.append(dy.sum(dim=0) * inv_sqrt_m)
    return refs


def _setup_fwd(
    M: int,
    N: int,
    act_dt: torch.dtype,
    out_dt: torch.dtype,
    w_dt: Optional[torch.dtype],
    res_dt: Optional[torch.dtype],
    is_ln: bool,
    env: dict,
    grid_mode: str,
    verify: bool,
):
    arch_major, arch_minor = env["arch_major"], env["arch_minor"]
    x_bits = act_dt.itemsize * 8
    res_bits = res_dt.itemsize * 8 if res_dt is not None else 0
    bias_dt = w_dt if (is_ln and w_dt is not None) else None
    vecsize = _compute_vecsize(N, (act_dt, out_dt, w_dt, bias_dt, res_dt))

    h_cfg = RmsNormFwdConfig.from_analytical_heuristic(
        N,
        x_bits,
        arch_major=arch_major,
        arch_minor=arch_minor,
        is_layernorm=is_ln,
        res_width=res_bits,
        vecsize=vecsize,
    )
    cands = fwd_candidates(
        N, x_bits, res_bits, vecsize, arch_major, is_ln, env["smem_optin_bytes"], grid_mode, h_cfg
    )

    def _build():
        torch.manual_seed(0)
        x = torch.randn(M, N, device="cuda", dtype=act_dt)
        w = torch.randn(N, device="cuda", dtype=w_dt) if w_dt is not None else None
        bias = torch.randn(N, device="cuda", dtype=bias_dt) if bias_dt is not None else None
        res = torch.randn(M, N, device="cuda", dtype=res_dt) if res_dt is not None else None
        res_out = torch.empty_like(res) if res is not None else None
        out = torch.empty(M, N, device="cuda", dtype=out_dt)
        rstd = torch.empty(M, device="cuda", dtype=torch.float32)
        mean = torch.empty(M, device="cuda", dtype=torch.float32) if is_ln else None

        # Traffic: read x (+res) + write out (+res_out) + write rstd (+mean).
        n_bytes = M * N * (act_dt.itemsize + out_dt.itemsize) + M * 4 * (2 if is_ln else 1)
        if res is not None:
            n_bytes += 2 * M * N * res_dt.itemsize

        bound = partial(
            rmsnorm_fwd_tuned.fn,
            x,
            w,
            out,
            bias=bias,
            rstd=rstd,
            mean=mean,
            residual=res,
            residual_out=res_out,
            eps=1e-6,
            is_layernorm=is_ln,
            per_head=False,
        )
        if verify:
            ref_outputs = _fwd_ref_outputs(x, out_dt, w, bias, res, 1e-6, is_ln)
            verify_fn = lambda a, kw: (
                [a[2], kw["rstd"]]
                + ([kw["mean"]] if is_ln else [])
                + ([kw["residual_out"]] if res is not None else [])
            )
            reset_fn = lambda a, kw: _fill_nan((a[2], kw["rstd"], kw["mean"], kw["residual_out"]))
        else:
            ref_outputs = verify_fn = reset_fn = None
        return bound, n_bytes, verify_fn, ref_outputs, reset_fn

    return vecsize, h_cfg, cands, short_fwd_cfg, _build


def _setup_bwd(
    M: int,
    N: int,
    act_dt: torch.dtype,
    out_dt: torch.dtype,
    w_dt: Optional[torch.dtype],
    res_dt: Optional[torch.dtype],
    is_ln: bool,
    env: dict,
    grid_mode: str,
    verify: bool,
):
    arch_major, arch_minor = env["arch_major"], env["arch_minor"]
    x_bits = act_dt.itemsize * 8
    dout_bits = out_dt.itemsize * 8
    has_dw = w_dt is not None
    has_db = is_ln and has_dw
    num_acc = int(has_dw) + int(has_db)
    # Match production: same-dtype residual reuses dx (dresidual=None); separate
    # dresidual buffer is allocated only for mixed-dtype residuals.
    separate_dres = res_dt is not None and res_dt != act_dt
    vecsize = _compute_vecsize(N, (act_dt, out_dt, w_dt, res_dt))

    h_cfg = RmsNormBwdConfig.from_analytical_heuristic(
        N,
        x_bits,
        dout_bits,
        arch_major=arch_major,
        arch_minor=arch_minor,
        T_hint=_bucket_T_hint(M),
        num_acc=num_acc,
        vecsize=vecsize,
        is_layernorm=is_ln,
    )
    cands = bwd_candidates(
        N, x_bits, dout_bits, vecsize, arch_major, is_ln, env["smem_optin_bytes"], grid_mode, h_cfg
    )

    def _build():
        torch.manual_seed(0)
        x = torch.randn(M, N, device="cuda", dtype=act_dt)
        w = torch.randn(N, device="cuda", dtype=w_dt) if w_dt is not None else None
        dout = torch.randn(M, N, device="cuda", dtype=out_dt)
        rstd = torch.ones(M, device="cuda", dtype=torch.float32)
        mean = torch.zeros(M, device="cuda", dtype=torch.float32) if is_ln else None
        dx = torch.empty_like(x)
        dres_out = torch.randn(M, N, device="cuda", dtype=res_dt) if res_dt is not None else None
        dres = torch.empty_like(dres_out) if separate_dres else None
        sm_count = get_sm_count(N, x.device)
        dw_p = torch.empty(sm_count, N, device="cuda", dtype=torch.float32) if has_dw else None
        db_p = torch.empty(sm_count, N, device="cuda", dtype=torch.float32) if has_db else None

        # Traffic: read x + dout (+dres_out) + write dx (+dres) + write dw_partial (+db_partial).
        n_bytes = M * N * (2 * act_dt.itemsize + out_dt.itemsize) + num_acc * sm_count * N * 4
        if dres_out is not None:
            n_bytes += M * N * res_dt.itemsize * (2 if separate_dres else 1)

        bound = partial(
            rmsnorm_bwd_tuned.fn,
            x,
            w,
            dout,
            rstd,
            dx,
            dw_partial=dw_p,
            db_partial=db_p,
            dresidual_out=dres_out,
            dresidual=dres,
            sm_count=sm_count if not (has_dw or has_db) else None,
            per_head=False,
            has_dw_partial=has_dw,
            has_db_partial=has_db,
            mean=mean,
            is_layernorm=is_ln,
        )
        # Scale M-row partial sums by 1/sqrt(M) so comparison stays O(1)
        # against bench_candidates_interleaved's fixed fp32 tolerance.
        inv_sqrt_m = 1.0 / math.sqrt(M)
        if verify:
            ref_outputs = _bwd_ref_outputs(
                x, w, dout, rstd, mean, dres_out, separate_dres, has_dw, has_db, is_ln, inv_sqrt_m
            )
            verify_fn = lambda a, kw: (
                [a[4]]
                + ([kw["dresidual"]] if separate_dres else [])
                + ([kw["dw_partial"].sum(dim=0) * inv_sqrt_m] if has_dw else [])
                + ([kw["db_partial"].sum(dim=0) * inv_sqrt_m] if has_db else [])
            )
            reset_fn = lambda a, kw: _fill_nan(
                (a[4], kw["dresidual"], kw["dw_partial"], kw["db_partial"])
            )
        else:
            ref_outputs = verify_fn = reset_fn = None
        return bound, n_bytes, verify_fn, ref_outputs, reset_fn

    return vecsize, h_cfg, cands, short_bwd_cfg, _build


def bench_case(
    pass_name: str,
    M: int,
    N: int,
    act_dt: torch.dtype,
    out_dt: torch.dtype,
    w_dt: Optional[torch.dtype],
    res_dt: Optional[torch.dtype],
    is_ln: bool,
    env: dict,
    grid_mode: str,
    rounds: int,
    warmup: float = 25.0,
    rep: float = 50.0,
    verify: bool = True,
) -> dict:
    setup_fn = _setup_fwd if pass_name == "fwd" else _setup_bwd
    vecsize, h_cfg, cands, short_cfg, fn_builder = setup_fn(
        M, N, act_dt, out_dt, w_dt, res_dt, is_ln, env, grid_mode, verify
    )
    base = {
        "pass": pass_name,
        "op": "ln" if is_ln else "rmsnorm",
        "M": M,
        "N": N,
        "act_dtype": DTYPE_SHORT[act_dt],
        "out_dtype": DTYPE_SHORT[out_dt],
        "weight_dtype": DTYPE_SHORT[w_dt],
        "residual_dtype": DTYPE_SHORT[res_dt],
        "vecsize": vecsize,
        "heuristic_cfg": short_cfg(h_cfg),
        "heuristic_fields": asdict(h_cfg),
    }
    if not cands:
        return {**base, "status": "no_fit"}

    bound_fn, n_bytes, verify_fn, ref_outputs, reset_fn = fn_builder()
    times, errors, l2_cold = bench_candidates_interleaved(
        bound_fn,
        cands,
        rounds=rounds,
        warmup=warmup,
        rep=rep,
        verify_outputs=verify_fn,
        ref_outputs=ref_outputs,
        reset_outputs=reset_fn,
    )
    err_map = {short_cfg(c): msg for c, msg in errors.items()}
    if not times:
        return {**base, "status": "all_failed", "errors": err_map, "l2_cold": l2_cold}

    ranked = sorted(times.items(), key=lambda kv: kv[1])
    best_cfg, best_ms = ranked[0]
    h_ms = times.get(h_cfg)
    return {
        **base,
        "status": "ok",
        "bytes": n_bytes,
        "l2_cold": l2_cold,
        "heuristic_ms": h_ms,
        "heuristic_gbps": (n_bytes / (h_ms * 1e-3) / 1e9) if h_ms is not None else None,
        "heuristic_error": errors.get(h_cfg),
        "oracle_cfg": short_cfg(best_cfg),
        "oracle_fields": asdict(best_cfg),
        "oracle_ms": best_ms,
        "oracle_gbps": n_bytes / (best_ms * 1e-3) / 1e9,
        "ratio": (h_ms / best_ms) if h_ms is not None else None,
        "errors": err_map,
        "candidates": [{"cfg": short_cfg(c), "ms": ms, "fields": asdict(c)} for c, ms in ranked],
    }


def _fmt_dtype_spec(rec: dict) -> str:
    act = rec["act_dtype"]
    out = rec.get("out_dtype", act)
    w = rec["weight_dtype"]
    return f"{act}/{w}" if out == act else f"{act}:{out}/{w}"


def _record_key(rec: dict) -> tuple:
    return (
        rec["pass"],
        rec["op"],
        rec["M"],
        rec["N"],
        rec["act_dtype"],
        rec.get("out_dtype", rec["act_dtype"]),
        rec["weight_dtype"],
        rec["residual_dtype"],
    )


def _geomean(vals: Sequence[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _print_row(rec: dict, baseline_map: Dict[tuple, dict], top_k: int) -> None:
    dt_s = _fmt_dtype_spec(rec)
    op_s = "LN" if rec["op"] == "ln" else "RMS"
    prefix = f"{rec['N']:6d} {rec['M']:5d} {dt_s:>14} {op_s:>3} {rec['vecsize']:2d}"
    if rec["status"] != "ok":
        print(f"{prefix} | {rec['status'].upper():>18}", flush=True)
        if rec.get("errors"):
            first_cfg, first_msg = next(iter(rec["errors"].items()))
            print(f"    error ({first_cfg}): {first_msg}", flush=True)
        return

    h_ms_s = f"{rec['heuristic_ms']:6.3f}" if rec["heuristic_ms"] is not None else "   ERR"
    ratio_s = f"{rec['ratio']:5.2f}" if rec["ratio"] is not None else "  ERR"
    warm_tag = "" if rec.get("l2_cold", True) else " [L2-warm]"
    base_s = ""
    if baseline_map:
        b = baseline_map.get(_record_key(rec))
        if b and b.get("heuristic_ms") is not None and rec["heuristic_ms"] is not None:
            base_s = f" {b['heuristic_ms'] / rec['heuristic_ms']:5.2f}x"
        else:
            base_s = "    ---"
    print(
        f"{prefix} | {rec['heuristic_cfg']:>18} {h_ms_s} | "
        f"{rec['oracle_cfg']:>18} {rec['oracle_ms']:6.3f} {rec['oracle_gbps']:5.0f} | "
        f"{ratio_s}{base_s}{warm_tag}",
        flush=True,
    )
    if rec.get("heuristic_error"):
        print(f"    HEURISTIC ERROR: {rec['heuristic_error']}", flush=True)
    if top_k > 1:
        top = rec["candidates"][:top_k]
        top_str = ", ".join(f"{c['cfg']}={c['ms']:.3f}ms" for c in top)
        print(f"    top-{len(top)}: {top_str}", flush=True)


def print_summary(records: List[dict], baseline_map: Dict[tuple, dict]) -> None:
    print("\n=== Summary by (pass, x[:out]/weight, op) ===")
    groups: Dict[tuple, List[dict]] = {}
    for rec in records:
        gk = (rec["pass"], _fmt_dtype_spec(rec), rec["op"])
        groups.setdefault(gk, []).append(rec)

    for (p, dt_pair, op), recs in groups.items():
        ok = [r for r in recs if r["status"] == "ok" and r["ratio"] is not None]
        if not ok:
            print(f"  {p:3s} {dt_pair:14s} {op:7s}: 0/{len(recs)} fit")
            continue
        ratios = [r["ratio"] for r in ok]
        line = (
            f"  {p:3s} {dt_pair:14s} {op:7s}: "
            f"h/o geomean={_geomean(ratios):.3f}x, max={max(ratios):.3f}x ({len(ok)}/{len(recs)} fit)"
        )
        spdups = []
        for r in ok:
            b = baseline_map.get(_record_key(r))
            if b and b.get("heuristic_ms") is not None and r["heuristic_ms"] is not None:
                spdups.append(b["heuristic_ms"] / r["heuristic_ms"])
        if spdups:
            line += (
                f" | vs_base geomean={_geomean(spdups):.3f}x "
                f"(min={min(spdups):.3f}x, max={max(spdups):.3f}x)"
            )
        print(line)

    for p in VALID_PASSES:
        ok = [
            r for r in records if r["pass"] == p and r["status"] == "ok" and r["ratio"] is not None
        ]
        if not ok:
            continue
        ratios = [r["ratio"] for r in ok]
        print(
            f"\nOVERALL {p.upper()}: h/o geomean={_geomean(ratios):.3f}x, "
            f"max={max(ratios):.3f}x ({len(ok)} cases)"
        )
        outliers = sorted([r for r in ok if r["ratio"] > 1.05], key=lambda r: -r["ratio"])[:8]
        if outliers:
            print(f"  Top {p.upper()} outliers (h/o > 1.05x):")
            for r in outliers:
                print(
                    f"    {r['act_dtype']}/{r['weight_dtype']} {r['op']:7s} "
                    f"M={r['M']} N={r['N']:6d}: "
                    f"h={r['heuristic_cfg']} ({r['heuristic_ms']:.3f}ms) vs "
                    f"o={r['oracle_cfg']} ({r['oracle_ms']:.3f}ms) -> {r['ratio']:.2f}x"
                )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified L2-cold heuristic benchmark for RMSNorm / LayerNorm."
    )
    parser.add_argument(
        "--passes",
        default="fwd,bwd",
        help="Comma-separated passes to run: fwd, bwd (default: fwd,bwd)",
    )
    parser.add_argument(
        "--ops",
        default="rmsnorm,layernorm",
        help="Comma-separated ops: rmsnorm, layernorm (default: rmsnorm,layernorm)",
    )
    parser.add_argument(
        "--dtypes",
        default="bf16/fp32,bf16/bf16,fp32/fp32",
        help="Comma-separated x[:out][/weight] specs (e.g. bf16/fp32 or bf16:fp32,fp32:bf16)",
    )
    parser.add_argument(
        "--residual",
        default="none",
        choices=("none", "same", "fp32", "bf16"),
        help="Residual-add fusion dtype (default: none)",
    )
    parser.add_argument(
        "--regime",
        default="default",
        choices=tuple(SHAPE_REGIMES.keys()),
        help="Built-in (M, N) shape regime (default: default)",
    )
    parser.add_argument(
        "--shapes",
        default=None,
        help="Explicit comma-separated MxN shapes overriding --regime (e.g. 4096x8192,2048x16384)",
    )
    parser.add_argument(
        "--grid",
        default="focused",
        choices=("heuristic", "focused", "full"),
        help="Candidate sweep: heuristic (1 cfg, fast A/B), focused, or full (default: focused)",
    )
    parser.add_argument("--rounds", type=int, default=3, help="Interleaved rounds (default: 3)")
    parser.add_argument(
        "--warmup-ms",
        type=float,
        default=25.0,
        help="Per-candidate warmup duration in ms (default: 25)",
    )
    parser.add_argument(
        "--rep-ms",
        type=float,
        default=50.0,
        help="Per-candidate timed duration per round in ms (default: 50)",
    )
    parser.add_argument(
        "--warmup-s", type=float, default=0.5, help="Initial thermal warmup seconds (default: 0.5)"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=1,
        help="Print top-K candidate configs per case when >1 (default: 1)",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Write full structured results (env + per-candidate timings) to JSON",
    )
    parser.add_argument(
        "--compare-json",
        type=Path,
        default=None,
        help="Compare heuristic timings against a previous JSON baseline",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip numerical cross-check of candidate outputs against the first valid config",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    passes = parse_passes(args.passes)
    op_flags = parse_ops(args.ops)
    dtype_specs = parse_dtype_specs(args.dtypes)
    explicit_shapes = parse_shapes(args.shapes) if args.shapes else None

    baseline_map: Dict[tuple, dict] = {}
    if args.compare_json is not None:
        base_data = json.loads(args.compare_json.read_text())
        for rec in base_data.get("records", []):
            baseline_map[_record_key(rec)] = rec

    env = collect_gpu_env()
    print(
        f"GPU: {env['gpu_name']} | {env['arch']} | SMs={env['sm_count']} | "
        f"L2={env['l2_bytes'] // (1024 * 1024)}MB | smem_optin={env['smem_optin_bytes']}B | "
        f"driver={env['driver']} | commit={env['git_commit']}",
        flush=True,
    )
    gpu_thermal_warmup(args.warmup_s)

    records: List[dict] = []
    for p in passes:
        print(
            f"\n=== {p.upper()} (grid={args.grid}, residual={args.residual}) ===\n"
            f"{'N':>6} {'M':>5} {'x[:out]/w':>14} {'op':>3} {'vs':>2} | "
            f"{'heuristic':>18} {'ms':>6} | {'oracle':>18} {'ms':>6} {'GB/s':>5} | {'h/o':>5}"
            + (f" {'vs_b':>6}" if baseline_map else ""),
            flush=True,
        )
        print("-" * (103 + (7 if baseline_map else 0)), flush=True)

        for act_dt, out_dt, w_dt in dtype_specs:
            res_dt = _resolve_res_dtype(args.residual, act_dt)
            shapes = (
                explicit_shapes
                if explicit_shapes is not None
                else SHAPE_REGIMES[args.regime][
                    "32bit" if max(act_dt.itemsize, out_dt.itemsize) >= 4 else "16bit"
                ]
            )
            for M, N in shapes:
                for is_ln in op_flags:
                    rec = bench_case(
                        p,
                        M,
                        N,
                        act_dt,
                        out_dt,
                        w_dt,
                        res_dt,
                        is_ln,
                        env,
                        args.grid,
                        args.rounds,
                        warmup=args.warmup_ms,
                        rep=args.rep_ms,
                        verify=not args.no_verify,
                    )
                    torch.cuda.empty_cache()
                    records.append(rec)
                    _print_row(rec, baseline_map, args.top_k)
                    if args.out_json is not None:
                        args.out_json.parent.mkdir(parents=True, exist_ok=True)
                        payload = {"env": env, "args": vars(args), "records": records}
                        args.out_json.write_text(json.dumps(payload, indent=2, default=str))

    print_summary(records, baseline_map)

    if args.out_json is not None:
        print(f"\nWrote {len(records)} records to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
