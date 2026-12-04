"""Plot PR #132/#138-style heatmaps from ``tune_norm_heuristics.py`` JSON files.

Renders:
- 2x2 speedup heatmap (``--before`` vs ``--after``, % speedup per ``(T, D)`` cell
  across up to 4 ``(x, out/dout)`` dtype combos, centered at 0%).
- 2x2 %SOL HBM utilization heatmap(s) on a fixed 0-100 RdYlGn scale.

Examples:
    # Compare main heuristic vs new heuristic on B300 (8 TB/s HBM3e)
    python benchmarks/plot_norm_heatmap.py \\
        --before out/b300_main.json \\
        --after out/b300_new.json \\
        --out-dir out/plots \\
        --hbm-tbps 8.0

    # Single run %SOL heatmap
    python benchmarks/plot_norm_heatmap.py --after out/b300_new.json --out-dir out/plots
"""

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

# Default peak HBM bandwidth (TB/s) by GPU substring when --hbm-tbps is omitted.
_DEFAULT_HBM_TBPS = (
    ("B300", 8.0),
    ("B200", 8.0),
    ("GB200", 8.0),
    ("H200", 4.8),
    ("H100", 3.35),
    ("5090", 1.792),
    ("4090", 1.008),
    ("A100", 2.039),
)


def _infer_hbm_tbps(env: dict) -> float:
    name = env.get("gpu_name", "")
    for key, tbps in _DEFAULT_HBM_TBPS:
        if key in name:
            return tbps
    return 8.0


def _fmt_dim(v: int) -> str:
    return f"{v // 1024}K" if v >= 1024 and v % 1024 == 0 else str(v)


def _geomean(vals: List[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _dtype_combo(rec: dict) -> str:
    return f"{rec['act_dtype']}/{rec.get('out_dtype', rec['act_dtype'])}"


def _rec_key(rec: dict) -> Tuple:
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


def _filter_records(data: dict, pass_name: str, op_name: str) -> List[dict]:
    return [
        r
        for r in data.get("records", [])
        if r.get("pass") == pass_name
        and r.get("op") == op_name
        and r.get("status") == "ok"
        and r.get("heuristic_ms") is not None
    ]


def _grid_axes(records: List[dict]) -> Tuple[List[int], List[int], List[str]]:
    ms = sorted({r["M"] for r in records})
    ns = sorted({r["N"] for r in records})
    combos: List[str] = []
    for r in records:
        c = _dtype_combo(r)
        if c not in combos:
            combos.append(c)
    return ms, ns, combos


def _make_subplot_grid(n_combos: int):
    ncols = 1 if n_combos == 1 else 2
    nrows = math.ceil(n_combos / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6.8 * ncols + 1.2, 5.6 * nrows + 1.1), squeeze=False
    )
    return fig, axes.ravel()


def plot_speedup(
    before_recs: List[dict],
    after_recs: List[dict],
    title: str,
    out_path: Path,
) -> None:
    before_map: Dict[Tuple, dict] = {_rec_key(r): r for r in before_recs}
    paired = [(before_map[_rec_key(r)], r) for r in after_recs if _rec_key(r) in before_map]
    if not paired:
        raise ValueError("No overlapping records between --before and --after")

    ms_vals, ns_vals, combos = _grid_axes([a for _, a in paired])
    fig, axes = _make_subplot_grid(len(combos))

    all_ratios: List[float] = []
    diffs = []
    for b, a in paired:
        ratio = b["heuristic_ms"] / a["heuristic_ms"]
        all_ratios.append(ratio)
        diffs.append((ratio, b, a))

    pcts_all = [(r - 1.0) * 100.0 for r in all_ratios]
    vmax = max(15.0, min(60.0, max(abs(min(pcts_all)), abs(max(pcts_all)))))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    for ax, combo in zip(axes, combos):
        grid = np.full((len(ns_vals), len(ms_vals)), np.nan)
        combo_ratios = []
        for b, a in paired:
            if _dtype_combo(a) != combo:
                continue
            ratio = b["heuristic_ms"] / a["heuristic_ms"]
            combo_ratios.append(ratio)
            i = ns_vals.index(a["N"])
            j = ms_vals.index(a["M"])
            grid[i, j] = (ratio - 1.0) * 100.0

        im = ax.imshow(grid, origin="lower", cmap="RdYlGn", norm=norm, aspect="auto")
        ax.set_xticks(range(len(ms_vals)), [_fmt_dim(v) for v in ms_vals])
        ax.set_yticks(range(len(ns_vals)), [_fmt_dim(v) for v in ns_vals])
        ax.set_xlabel("T (rows / M)")
        ax.set_ylabel("D (hidden / N)")
        gm_pct = (_geomean(combo_ratios) - 1.0) * 100.0 if combo_ratios else 0.0
        ax.set_title(f"x/dout = {combo}  (geomean {gm_pct:+.1f}%)")
        for i in range(len(ns_vals)):
            for j in range(len(ms_vals)):
                val = grid[i, j]
                if not np.isnan(val):
                    color = "white" if abs(val) > 0.65 * vmax else "black"
                    ax.text(j, i, f"{val:+.1f}%", ha="center", va="center", fontsize=8, color=color)

    for ax in axes[len(combos) :]:
        ax.axis("off")

    fig.subplots_adjust(right=0.90, top=0.88, hspace=0.32, wspace=0.25)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.02, 0.72])
    fig.colorbar(im, cax=cbar_ax, label="Speedup (%)  [>0 = new faster]")

    gm = (_geomean(all_ratios) - 1.0) * 100.0
    med = (statistics.median(all_ratios) - 1.0) * 100.0
    faster = sum(1 for p in pcts_all if p >= 0.5)
    reg5 = sum(1 for p in pcts_all if p <= -5.0)
    fig.suptitle(
        f"{title}\n"
        f"Geomean: {gm:+.1f}% | Median: {med:+.1f}% | "
        f"Max: {max(pcts_all):+.1f}% | Min: {min(pcts_all):+.1f}% | "
        f"Faster (>=0.5%): {faster}/{len(pcts_all)}, Regress (>=5%): {reg5}",
        fontsize=11,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"\n=== {title} ===")
    print(
        f"Overall ({len(pcts_all)} shapes): geomean={gm:+.2f}%, median={med:+.2f}%, "
        f"max={max(pcts_all):+.1f}%, min={min(pcts_all):+.1f}%, "
        f"faster={faster}, regress>=5%={reg5}"
    )
    for combo in combos:
        cr = [r for r, _, a in diffs if _dtype_combo(a) == combo]
        cp = [(r - 1.0) * 100.0 for r in cr]
        print(
            f"  {combo:9s}: geomean={(_geomean(cr) - 1) * 100:+.2f}%, "
            f"min={min(cp):+.1f}%, max={max(cp):+.1f}%"
        )
    diffs.sort(key=lambda x: -x[0])
    print("  Top 5 wins:")
    for r, b, a in diffs[:5]:
        print(
            f"    {_dtype_combo(a):9s} T={a['M']:5d} D={a['N']:5d}: "
            f"{b['heuristic_ms']:.3f}ms ({b['heuristic_cfg']}) -> "
            f"{a['heuristic_ms']:.3f}ms ({a['heuristic_cfg']})  [{(r - 1) * 100:+.1f}%]"
        )
    print("  Top 5 regressions:")
    for r, b, a in reversed(diffs[-5:]):
        if r < 1.0:
            print(
                f"    {_dtype_combo(a):9s} T={a['M']:5d} D={a['N']:5d}: "
                f"{b['heuristic_ms']:.3f}ms ({b['heuristic_cfg']}) -> "
                f"{a['heuristic_ms']:.3f}ms ({a['heuristic_cfg']})  [{(r - 1) * 100:+.1f}%]"
            )
    print(f"Saved {out_path}")


def plot_sol(records: List[dict], hbm_tbps: float, title: str, out_path: Path) -> None:
    ms_vals, ns_vals, combos = _grid_axes(records)
    fig, axes = _make_subplot_grid(len(combos))

    for ax, combo in zip(axes, combos):
        grid = np.full((len(ns_vals), len(ms_vals)), np.nan)
        sols = []
        for r in records:
            if _dtype_combo(r) != combo:
                continue
            gbps = r.get("heuristic_gbps") or (r["bytes"] / (r["heuristic_ms"] * 1e-3) / 1e9)
            sol = gbps / (hbm_tbps * 1000.0) * 100.0
            sols.append(sol)
            grid[ns_vals.index(r["N"]), ms_vals.index(r["M"])] = sol

        im = ax.imshow(grid, origin="lower", cmap="RdYlGn", vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_xticks(range(len(ms_vals)), [_fmt_dim(v) for v in ms_vals])
        ax.set_yticks(range(len(ns_vals)), [_fmt_dim(v) for v in ns_vals])
        ax.set_xlabel("T (rows / M)")
        ax.set_ylabel("D (hidden / N)")
        gm = _geomean(sols) if sols else 0.0
        pk = max(sols) if sols else 0.0
        ax.set_title(f"x/dout = {combo}  (geomean {gm:.0f}%, peak {pk:.0f}%)")
        for i in range(len(ns_vals)):
            for j in range(len(ms_vals)):
                val = grid[i, j]
                if not np.isnan(val):
                    color = "white" if val < 25 or val > 85 else "black"
                    ax.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=8, color=color)

    for ax in axes[len(combos) :]:
        ax.axis("off")

    fig.subplots_adjust(right=0.90, top=0.90, hspace=0.32, wspace=0.25)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.02, 0.74])
    fig.colorbar(im, cax=cbar_ax, label=f"% of HBM peak ({hbm_tbps:g} TB/s)")
    fig.suptitle(title, fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot speedup and %SOL heatmaps from tune_norm_heuristics.py JSONs."
    )
    parser.add_argument("--before", type=Path, default=None, help="Baseline JSON (optional)")
    parser.add_argument("--after", type=Path, required=True, help="New heuristic JSON")
    parser.add_argument("--before-label", default="main", help="Label for baseline (default: main)")
    parser.add_argument("--after-label", default="new", help="Label for new run (default: new)")
    parser.add_argument(
        "--pass",
        dest="pass_name",
        default="bwd",
        choices=("fwd", "bwd"),
        help="Pass (default: bwd)",
    )
    parser.add_argument("--op", default="rmsnorm", choices=("rmsnorm", "ln"), help="Op to plot")
    parser.add_argument(
        "--hbm-tbps",
        type=float,
        default=None,
        help="Peak HBM bandwidth in TB/s for %SOL (auto-detected from GPU name if omitted)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("out/plots"), help="Output directory")
    args = parser.parse_args()

    after_data = json.loads(args.after.read_text())
    after_env = after_data.get("env", {})
    gpu = after_env.get("gpu_name", "GPU")
    hbm_tbps = args.hbm_tbps if args.hbm_tbps is not None else _infer_hbm_tbps(after_env)

    after_recs = _filter_records(after_data, args.pass_name, args.op)
    if not after_recs:
        raise ValueError(f"No matching ({args.pass_name}, {args.op}) records in {args.after}")

    plot_sol(
        after_recs,
        hbm_tbps,
        f"{args.op.upper()} {args.pass_name.upper()} %SOL — {args.after_label} ({gpu})",
        args.out_dir / f"sol_{args.after_label}_{args.op}_{args.pass_name}.png",
    )

    if args.before is not None:
        before_data = json.loads(args.before.read_text())
        before_recs = _filter_records(before_data, args.pass_name, args.op)
        plot_sol(
            before_recs,
            hbm_tbps,
            f"{args.op.upper()} {args.pass_name.upper()} %SOL — {args.before_label} ({gpu})",
            args.out_dir / f"sol_{args.before_label}_{args.op}_{args.pass_name}.png",
        )
        plot_speedup(
            before_recs,
            after_recs,
            f"{args.op.upper()} {args.pass_name.upper()} Speedup: {args.after_label} vs {args.before_label} ({gpu})",
            args.out_dir / f"speedup_{args.op}_{args.pass_name}.png",
        )


if __name__ == "__main__":
    main()
