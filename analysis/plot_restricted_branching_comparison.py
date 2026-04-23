"""Plot restricted-branching comparison: c=1 vs c=2 vs greedy."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_restricted_branching_comparison(*, summary_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(summary_csv)
    keep_modes = ["chain_aware_c1", "chain_aware_c2", "chain_aware_greedy"]
    d = df[df["mode"].isin(keep_modes)].copy()
    if d.empty:
        raise ValueError("No c1/c2/greedy rows found in summary CSV.")

    order = ["chain_aware_c1", "chain_aware_greedy", "chain_aware_c2"]
    labels = {
        "chain_aware_c1": "c=1",
        "chain_aware_greedy": "greedy",
        "chain_aware_c2": "c=2",
    }
    d["mode"] = pd.Categorical(d["mode"], categories=order, ordered=True)
    d = d.sort_values("mode")
    xs = list(range(len(d)))
    names = [labels.get(str(m), str(m)) for m in d["mode"].astype(str)]

    accepted = pd.to_numeric(d["mean_accepted"], errors="coerce").fillna(0.0).tolist()
    reduced = pd.to_numeric(d["mean_reduced_pass"], errors="coerce").fillna(0.0).tolist()
    runtime = pd.to_numeric(d["mean_qpu_runtime_sec"], errors="coerce").fillna(0.0).tolist()
    subs = pd.to_numeric(d["mean_qpu_submissions"], errors="coerce").fillna(0.0).tolist()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))

    w = 0.35
    ax1.bar([x - w / 2 for x in xs], accepted, width=w, label="accepted")
    ax1.bar([x + w / 2 for x in xs], reduced, width=w, label="reduced pass")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(names)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Rate")
    ax1.set_title("Quality")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8)

    ax2.bar([x - w / 2 for x in xs], subs, width=w, label="submissions/bank")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Mean submissions per bank")
    ax2.grid(axis="y", alpha=0.25)
    ax2b = ax2.twinx()
    ax2b.plot(xs, runtime, marker="o", color="#d62728", label="runtime s/bank")
    ax2b.set_ylabel("Mean runtime (s) per bank")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax2.set_title("Cost")

    fig.suptitle("Restricted Branching Comparison: c=1 vs greedy vs c=2")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _main() -> None:
    p = argparse.ArgumentParser(description="Plot c1 vs c2 vs greedy restricted-branching comparison")
    p.add_argument(
        "--summary-csv",
        default="experiments/results/csv/chain_aware_cost_quality_summary_post.csv",
    )
    p.add_argument(
        "--out-png",
        default="experiments/results/figures/chain_aware_final/fig_restricted_branching_c1_c2_greedy_comparison.png",
    )
    args = p.parse_args()
    plot_restricted_branching_comparison(
        summary_csv=Path(args.summary_csv),
        out_png=Path(args.out_png),
    )


if __name__ == "__main__":
    _main()

