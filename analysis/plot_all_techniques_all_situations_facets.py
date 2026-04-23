from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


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

METRICS = [
    ("accepted_rate", "Accepted rate", (0.0, 1.05)),
    ("reduced_pass_rate", "Reduced verify pass rate", (0.0, 1.05)),
    ("full_unsat_rate", "Full unsat rate (lower is better)", (0.0, 1.05)),
    ("runtime_sec_per_bank", "Runtime per bank (s)", None),
    ("submissions_per_bank", "Submissions per bank", None),
]


def _load_long_df(long_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(long_csv)
    df = df[df["metric"].isin([m[0] for m in METRICS])].copy()
    df = df[df["situation"].notna()].copy()
    df["situation"] = pd.Categorical(df["situation"], categories=SITUATION_ORDER, ordered=True)
    df["technique"] = pd.Categorical(df["technique"], categories=TECHNIQUE_ORDER, ordered=True)
    return df.sort_values(["metric", "technique", "situation"]).reset_index(drop=True)


def _plot_metric_ax(ax, df: pd.DataFrame, metric: str, title: str, ylim: tuple[float, float] | None) -> None:
    sub = df[df["metric"] == metric].copy()
    color_cycle = plt.rcParams.get("axes.prop_cycle", None)
    colors = [c["color"] for c in list(color_cycle)] if color_cycle is not None else []

    for i, tech in enumerate(TECHNIQUE_ORDER):
        ss = sub[sub["technique"] == tech].copy()
        if ss.empty:
            continue
        xs = [SITUATION_ORDER.index(str(x)) for x in ss["situation"].astype(str).tolist()]
        ys = pd.to_numeric(ss["value"], errors="coerce").to_list()
        color = colors[i % len(colors)] if colors else None
        ax.plot(xs, ys, marker="o", linewidth=1.6, alpha=0.9, label=tech, color=color)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xticks(range(len(SITUATION_ORDER)))
    ax.set_xticklabels(SITUATION_ORDER, rotation=20, ha="right")


def _metric_filename_suffix(metric: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", metric).strip("_")
    return safe or "metric"


def _legend_handles() -> list[Line2D]:
    color_cycle = plt.rcParams.get("axes.prop_cycle", None)
    colors = [c["color"] for c in list(color_cycle)] if color_cycle is not None else []
    handles: list[Line2D] = []
    for i, tech in enumerate(TECHNIQUE_ORDER):
        color = colors[i % len(colors)] if colors else None
        handles.append(Line2D([0], [0], color=color, marker="o", linestyle="-", linewidth=2.0, label=str(tech)))
    return handles


def _save_legend_only_png(*, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 2.35))
    ax.axis("off")
    handles = _legend_handles()
    ax.legend(
        handles=handles,
        labels=[h.get_label() for h in handles],
        loc="center",
        ncol=2,
        frameon=True,
        fontsize=9,
        handlelength=2.6,
        columnspacing=1.2,
        handletextpad=0.6,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot faceted panels across metrics for technique×situation.")
    ap.add_argument(
        "--long-csv",
        default="experiments/results/analysis/all_techniques_all_situations/normalized_metrics_long.csv",
    )
    ap.add_argument(
        "--out-png",
        default="experiments/results/figures/chain_aware_final/fig_all_techniques_all_situations_facets.png",
    )
    ap.add_argument(
        "--split-panels",
        action="store_true",
        help="Also write one PNG per metric next to --out-png (named <stem>__<metric>.png).",
    )
    ap.add_argument(
        "--split-panels-extra",
        action="store_true",
        help=(
            "When used with --split-panels, also write per-metric PNGs with no on-plot legend "
            "(<stem>__<metric>_no_legend.png) and a standalone legend PNG (<stem>__legend_only.png). "
            "Note: the default per-metric PNG (<stem>__<metric>.png) already places the legend outside the axes."
        ),
    )
    args = ap.parse_args()

    df = _load_long_df(Path(args.long_csv))

    out_path = Path(args.out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nrows = len(METRICS)
    fig, axes = plt.subplots(nrows, 1, figsize=(12.8, 3.15 * nrows), sharex=True)
    if nrows == 1:
        axes = [axes]

    for ax, (metric, title, ylim) in zip(axes, METRICS):
        _plot_metric_ax(ax, df, metric, title, ylim)

    # Put the legend outside the top subplot so it does not occlude curves.
    axes[0].legend(
        loc="lower left",
        bbox_to_anchor=(1.01, 1.02),
        borderaxespad=0.0,
        fontsize=8,
        ncol=1,
        frameon=True,
    )
    plt.tight_layout(rect=(0.0, 0.0, 0.78, 1.0))
    plt.savefig(out_path, dpi=200)
    plt.close()

    if args.split_panels:
        stem = out_path.stem
        parent = out_path.parent
        if args.split_panels_extra:
            _save_legend_only_png(out_path=parent / f"{stem}__legend_only.png")

        for metric, title, ylim in METRICS:
            fig1, ax1 = plt.subplots(1, 1, figsize=(12.8, 4.2))
            _plot_metric_ax(ax1, df, metric, title, ylim)
            ax1.legend(
                loc="lower left",
                bbox_to_anchor=(1.02, 1.02),
                borderaxespad=0.0,
                fontsize=8,
                ncol=1,
                frameon=True,
            )
            plt.tight_layout(rect=(0.0, 0.0, 0.78, 1.0))
            split_path = parent / f"{stem}__{_metric_filename_suffix(metric)}.png"
            plt.savefig(split_path, dpi=200)
            plt.close()

            if args.split_panels_extra:
                fig3, ax3 = plt.subplots(1, 1, figsize=(12.8, 4.2))
                _plot_metric_ax(ax3, df, metric, title, ylim)
                plt.tight_layout()
                clean_path = parent / f"{stem}__{_metric_filename_suffix(metric)}_no_legend.png"
                plt.savefig(clean_path, dpi=200)
                plt.close()


if __name__ == "__main__":
    main()

