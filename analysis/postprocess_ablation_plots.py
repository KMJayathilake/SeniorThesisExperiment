"""Generate thesis-ready postprocessing ablation figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STAGE_ORDER = ["raw", "steepest", "mqc", "rmqc"]
TRANSITION_ORDER = ["raw_to_steepest", "steepest_to_mqc", "raw_to_mqc", "mqc_to_rmqc"]


def make_postprocess_ablation_plots(
    *,
    summary_csv: str,
    improvement_csv: str,
    output_dir: str,
    stage_csvs: list[str] | None = None,
    labels: list[str] | None = None,
) -> list[str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(summary_csv)
    improve = pd.read_csv(improvement_csv)
    created: list[str] = []

    # Figure 1: feasible-rate by stage.
    stage_rows = summary[summary["stage"].isin(STAGE_ORDER)].copy()
    if not stage_rows.empty:
        fig_path = out_dir / "fig_postprocess_feasible_rate_by_stage.png"
        _grouped_bar(
            data=stage_rows,
            category_col="dataset",
            series_col="stage",
            value_col="feasible_rate",
            ylabel="Feasible rate",
            title="Postprocess Feasible Rate by Stage",
            output_path=fig_path,
            series_order=STAGE_ORDER,
            y_max=1.0,
        )
        created.append(str(fig_path))

    # Figure 2: mean energy improvement by transition.
    energy_rows = improve[improve["metric"] == "energy_delta"].copy()
    if not energy_rows.empty:
        fig_path = out_dir / "fig_postprocess_energy_delta_by_transition.png"
        _grouped_bar(
            data=energy_rows,
            category_col="dataset",
            series_col="transition",
            value_col="mean_delta",
            ylabel="Mean energy decrease (before - after)",
            title="Energy Improvement Across Pipeline Transitions",
            output_path=fig_path,
            series_order=TRANSITION_ORDER,
            y_max=None,
        )
        created.append(str(fig_path))

    # Figure 3: winner-stage share by dataset.
    winner_rows = summary[summary["stage"].astype(str).str.startswith("winner::")].copy()
    if not winner_rows.empty:
        winner_rows["winner_stage"] = winner_rows["stage"].str.replace("winner::", "", regex=False)
        fig_path = out_dir / "fig_postprocess_winner_stage_share.png"
        _grouped_bar(
            data=winner_rows,
            category_col="dataset",
            series_col="winner_stage",
            value_col="feasible_rate",
            ylabel="Share of runs where stage wins",
            title="Final Winner Stage Share",
            output_path=fig_path,
            series_order=STAGE_ORDER,
            y_max=1.0,
        )
        created.append(str(fig_path))

    # Optional Figure 4: stage-wise energy distribution boxplot.
    if stage_csvs:
        fig_path = out_dir / "fig_postprocess_energy_boxplot_by_stage.png"
        _stage_energy_boxplot(stage_csvs=stage_csvs, labels=labels, output_path=fig_path)
        created.append(str(fig_path))

    return created


def _grouped_bar(
    *,
    data: pd.DataFrame,
    category_col: str,
    series_col: str,
    value_col: str,
    ylabel: str,
    title: str,
    output_path: Path,
    series_order: list[str],
    y_max: float | None,
) -> None:
    categories = sorted(data[category_col].astype(str).unique().tolist())
    present_series = [s for s in series_order if s in set(data[series_col].astype(str).unique().tolist())]
    if not categories or not present_series:
        return
    pivot = (
        data.assign(**{category_col: data[category_col].astype(str), series_col: data[series_col].astype(str)})
        .pivot(index=category_col, columns=series_col, values=value_col)
        .reindex(index=categories, columns=present_series)
        .fillna(0.0)
    )

    x = list(range(len(categories)))
    width = 0.8 / max(1, len(present_series))
    plt.figure(figsize=(9, 4.8))
    for i, s in enumerate(present_series):
        vals = pd.to_numeric(pivot[s], errors="coerce").fillna(0.0).tolist()
        offset = (i - (len(present_series) - 1) / 2.0) * width
        plt.bar([xi + offset for xi in x], vals, width=width, label=s)
    plt.xticks(x, categories)
    plt.ylabel(ylabel)
    plt.title(title)
    if y_max is not None:
        plt.ylim(0.0, y_max)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()


def _stage_energy_boxplot(*, stage_csvs: list[str], labels: list[str] | None, output_path: Path) -> None:
    labels = labels or [Path(p).stem for p in stage_csvs]
    if len(labels) != len(stage_csvs):
        labels = [Path(p).stem for p in stage_csvs]
    frames: list[pd.DataFrame] = []
    for path, label in zip(stage_csvs, labels):
        df = pd.read_csv(path)
        if df.empty or "stage" not in df.columns or "energy" not in df.columns:
            continue
        sub = df[df["stage"].isin(STAGE_ORDER)].copy()
        if sub.empty:
            continue
        sub["dataset"] = label
        sub["energy"] = pd.to_numeric(sub["energy"], errors="coerce")
        frames.append(sub[["dataset", "stage", "energy"]])
    if not frames:
        return

    all_df = pd.concat(frames, ignore_index=True).dropna(subset=["energy"])
    if all_df.empty:
        return

    combos: list[tuple[str, str]] = []
    for d in sorted(all_df["dataset"].astype(str).unique().tolist()):
        for s in STAGE_ORDER:
            if ((all_df["dataset"] == d) & (all_df["stage"] == s)).any():
                combos.append((d, s))
    if not combos:
        return

    plot_data = [
        all_df[(all_df["dataset"] == d) & (all_df["stage"] == s)]["energy"].to_numpy() for d, s in combos
    ]
    tick_labels = [f"{d}\n{s}" for d, s in combos]
    plt.figure(figsize=(max(9.0, 0.8 * len(plot_data)), 5.2))
    plt.boxplot(plot_data, tick_labels=tick_labels, showfliers=False)
    plt.ylabel("Energy")
    plt.title("Stage-wise Energy Distribution")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate postprocess ablation figures")
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--improvement-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stage-csv", action="append", default=[])
    parser.add_argument("--label", action="append", default=None)
    args = parser.parse_args()

    make_postprocess_ablation_plots(
        summary_csv=args.summary_csv,
        improvement_csv=args.improvement_csv,
        output_dir=args.out_dir,
        stage_csvs=args.stage_csv,
        labels=args.label,
    )


if __name__ == "__main__":
    _main()

