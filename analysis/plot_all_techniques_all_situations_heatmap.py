from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


TECHNIQUE_ORDER = [
    "oracle_exhaustive",
    "local_sa",
    "direct_qpu",
    "chain_aware_c1",
    "chain_aware_greedy",
    "chain_aware_c2",
    "hybrid",
]

SITUATION_ORDER = [
    "A1_easy",
    "A1_mixed",
    "A1_hard_small",
    "A2_near_oracle",
    "A2_overlap_slice",
    "A2_overlap_richer",
    "Practical_promoted",
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot technique×situation heatmap (coverage + accepted rate).")
    ap.add_argument(
        "--coverage-csv",
        default="experiments/results/analysis/all_techniques_all_situations/coverage_matrix.csv",
    )
    ap.add_argument(
        "--out-png",
        default="experiments/results/figures/chain_aware_final/fig_all_techniques_all_situations_heatmap.png",
    )
    args = ap.parse_args()

    cov = pd.read_csv(args.coverage_csv)
    cov["situation"] = pd.Categorical(cov["situation"], categories=SITUATION_ORDER, ordered=True)
    cov["technique"] = pd.Categorical(cov["technique"], categories=TECHNIQUE_ORDER, ordered=True)
    cov = cov.sort_values(["technique", "situation"]).reset_index(drop=True)

    # Pivot for plotting.
    present = cov.pivot(index="technique", columns="situation", values="present")
    acc = cov.pivot(index="technique", columns="situation", values="accepted_rate")

    out_path = Path(args.out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})

    # Panel 1: coverage
    ax = axes[0]
    mat = present.fillna(0.0).to_numpy()
    im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="Greys")
    ax.set_title("Coverage (1=present, 0=missing)")
    ax.set_yticks(range(len(present.index)))
    ax.set_yticklabels([str(x) for x in present.index])
    ax.set_xticks(range(len(present.columns)))
    ax.set_xticklabels([str(x) for x in present.columns], rotation=25, ha="right")
    for i, tech in enumerate(present.index):
        for j, sit in enumerate(present.columns):
            v = present.loc[tech, sit]
            txt = "✓" if pd.notna(v) and float(v) >= 1.0 else "×"
            ax.text(j, i, txt, ha="center", va="center", fontsize=10, color="#0a0a0a" if txt == "✓" else "#6a6a6a")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel 2: accepted rate (mask missing)
    ax2 = axes[1]
    acc_mat = acc.to_numpy()
    # Mask missing entries (NaN) so they plot as light gray.
    im2 = ax2.imshow(acc_mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
    ax2.set_title("Accepted rate (NaN = missing)")
    ax2.set_yticks(range(len(acc.index)))
    ax2.set_yticklabels([str(x) for x in acc.index])
    ax2.set_xticks(range(len(acc.columns)))
    ax2.set_xticklabels([str(x) for x in acc.columns], rotation=25, ha="right")
    for i, tech in enumerate(acc.index):
        for j, sit in enumerate(acc.columns):
            v = acc.loc[tech, sit]
            if pd.isna(v):
                ax2.text(j, i, "—", ha="center", va="center", fontsize=10, color="#7a7a7a")
            else:
                ax2.text(j, i, f"{float(v):.2f}", ha="center", va="center", fontsize=9, color="white" if float(v) < 0.5 else "black")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


if __name__ == "__main__":
    main()

