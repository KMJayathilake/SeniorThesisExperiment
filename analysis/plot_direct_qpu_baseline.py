"""Direct-QPU baseline plot across increasing structural load tiers."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _mean_col(path: Path, col: str) -> float:
    df = pd.read_csv(path)
    return float(pd.to_numeric(df[col], errors="coerce").mean())


def plot_direct_qpu_baseline(*, csv_dir: Path, out_png: Path) -> None:
    tiers = [
        ("A1 easy", "qpu_pilot_results_a1_easy_post.csv"),
        ("A1 mixed", "qpu_pilot_results_a1_mixed_post.csv"),
        ("A1 hard-small", "qpu_pilot_results_a1_hard_small_post.csv"),
        ("A2 near-oracle", "qpu_pilot_results_a2_near_oracle_post.csv"),
        ("A2 overlap", "qpu_pilot_results_a2_overlap_slice_post.csv"),
    ]
    xs = list(range(len(tiers)))
    labels = [name for name, _ in tiers]

    accepted: list[float] = []
    reduced: list[float] = []
    unsat: list[float] = []
    for _, fn in tiers:
        p = csv_dir / fn
        accepted.append(_mean_col(p, "qpu_accepted_rate_samples"))
        reduced.append(_mean_col(p, "qpu_reduced_pass_rate_samples"))
        unsat.append(_mean_col(p, "qpu_mean_full_unsat_rate_samples"))

    quality = [a + r - u for a, r, u in zip(accepted, reduced, unsat, strict=False)]

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(9.8, 5.0))
    ax1.plot(xs, accepted, marker="o", linewidth=2.2, color="#d62728", label="accepted rate")
    ax1.set_ylabel("Accepted rate", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")
    ax1.set_ylim(-0.02, 0.25)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(xs, quality, marker="s", linewidth=2.0, color="#1f77b4", label="direct-QPU quality (a+r-u)")
    ax2.set_ylabel("Direct-QPU quality score", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_title("Direct-QPU Baseline: Rapid Degradation with Structural Load")

    onset_idx = min(range(len(accepted)), key=lambda i: accepted[i])
    ax1.annotate(
        "negative baseline region",
        (onset_idx, accepted[onset_idx]),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=8,
        color="#d62728",
    )
    fig.text(
        0.02,
        0.02,
        "Interpretation: Direct QPU is the negative quantum baseline; "
        "raw execution quality degrades as structural load increases.",
        fontsize=8.5,
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _main() -> None:
    p = argparse.ArgumentParser(description="Plot direct-QPU baseline degradation figure")
    p.add_argument("--csv-dir", default="experiments/results/csv")
    p.add_argument("--out-png", default="plots/directq_pubaseline.png")
    args = p.parse_args()
    plot_direct_qpu_baseline(csv_dir=Path(args.csv_dir), out_png=Path(args.out_png))


if __name__ == "__main__":
    _main()

