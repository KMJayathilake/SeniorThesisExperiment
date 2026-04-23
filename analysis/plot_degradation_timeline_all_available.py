"""Plot degradation timeline with all available per-tier methods.

This variant keeps the original SA storyline, adds exhaustive where available,
and overlays practical-stage quantum method points.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _mean_accept_for_solver(path: Path, solver_name: str) -> float | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "solver_name" not in df.columns or "accepted" not in df.columns:
        return None
    sub = df[df["solver_name"] == solver_name]
    if sub.empty:
        return None
    return float(pd.to_numeric(sub["accepted"], errors="coerce").mean())


def _detect_degradation_onset(
    tier_labels: list[str],
    values: list[float],
    *,
    min_drop: float = 0.05,
) -> tuple[int, str] | None:
    """Return (index, label) of first meaningful accepted-rate drop."""
    if len(tier_labels) != len(values):
        return None
    for idx in range(1, len(values)):
        prev = values[idx - 1]
        cur = values[idx]
        if pd.isna(prev) or pd.isna(cur):
            continue
        if (prev - cur) >= min_drop:
            return idx, tier_labels[idx]
    return None


def _plot_all_available(*, csv_dir: Path, practical_summary_csv: Path, out_png: Path) -> None:
    tiers = [
        ("A1 easy", "sweep_qubo_penalty_frozen_tier_a1_ultra_tiny.csv"),
        ("A1 mixed", "sweep_qubo_penalty_frozen_tier_a1_mixed.csv"),
        ("A1 hard-small", "sweep_qubo_penalty_frozen_tier_a1_hard_small.csv"),
        ("A2 near-oracle", "sweep_qubo_penalty_frozen_tier_a2_near_oracle.csv"),
        ("A2 overlap", "sweep_qubo_penalty_frozen_tier_a2_overlap_richer.csv"),
        ("Practical promoted", "sweep_qubo_penalty_frozen_tier_a2_practical_default_large.csv"),
    ]
    xs = list(range(len(tiers)))

    sa_vals: list[float] = []
    ex_vals: list[float] = []
    for _, fn in tiers:
        path = csv_dir / fn
        sa = _mean_accept_for_solver(path, "simulated_annealing")
        ex = _mean_accept_for_solver(path, "exhaustive")
        sa_vals.append(float("nan") if sa is None else sa)
        ex_vals.append(float("nan") if ex is None else ex)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10.8, 5.4))
    plt.plot(xs, sa_vals, marker="o", linewidth=2.2, label="local_sa (accepted)")
    plt.plot(xs, ex_vals, marker="s", linewidth=1.8, linestyle="--", label="exhaustive (accepted, where available)")

    onset = _detect_degradation_onset([t for t, _ in tiers], sa_vals, min_drop=0.05)
    if onset is not None:
        onset_x, onset_label = onset
        onset_y = sa_vals[onset_x]
        plt.axvline(onset_x, color="#d62728", linestyle=":", linewidth=1.6, alpha=0.9, label="degradation onset")
        plt.scatter([onset_x], [onset_y], color="#d62728", s=80, zorder=5)
        plt.annotate(
            f"degradation begins: {onset_label}",
            (onset_x, onset_y),
            xytext=(10, -22),
            textcoords="offset points",
            fontsize=8,
            color="#d62728",
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#d62728", "alpha": 0.8},
        )

    # Practical-stage quantum points from frozen post summary.
    practical = pd.read_csv(practical_summary_csv)
    practical = practical[practical["mode"].isin(["direct_qpu", "chain_aware_c1", "chain_aware_greedy", "chain_aware_c2"])].copy()
    x_practical = xs[-1]
    labels = {
        "direct_qpu": "direct_qpu",
        "chain_aware_c1": "chain-aware c1",
        "chain_aware_greedy": "chain-aware greedy",
        "chain_aware_c2": "chain-aware c2",
    }
    offsets = {
        "direct_qpu": -0.10,
        "chain_aware_c1": -0.03,
        "chain_aware_greedy": 0.04,
        "chain_aware_c2": 0.11,
    }
    for _, row in practical.iterrows():
        mode = str(row["mode"])
        y = float(row["mean_accepted"])
        x = x_practical + offsets.get(mode, 0.0)
        plt.scatter([x], [y], s=70, label=labels.get(mode, mode))
        plt.annotate(labels.get(mode, mode), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)

    plt.xticks(xs, [t for t, _ in tiers], rotation=20, ha="right")
    plt.ylim(0.0, 1.05)
    plt.ylabel("Accepted rate")
    plt.title("Transition-to-Practical Timeline with Degradation Onset")
    plt.grid(alpha=0.25)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def _main() -> None:
    ap = argparse.ArgumentParser(description="Plot timeline with all available methods per tier")
    ap.add_argument("--csv-dir", default="experiments/results/csv")
    ap.add_argument(
        "--practical-summary-csv",
        default="experiments/results/csv/chain_aware_cost_quality_summary_post.csv",
    )
    ap.add_argument(
        "--out-png",
        default="experiments/results/figures/chain_aware_final/fig_qpu_degradation_timeline_all_available.png",
    )
    args = ap.parse_args()
    _plot_all_available(
        csv_dir=Path(args.csv_dir),
        practical_summary_csv=Path(args.practical_summary_csv),
        out_png=Path(args.out_png),
    )


if __name__ == "__main__":
    _main()
