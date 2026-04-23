"""Build a 3-panel postprocessing ablation tradeoff figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

STAGE_ORDER = ["raw", "steepest", "mqc", "rmqc"]


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    s = series.astype(str).str.strip().str.lower()
    return s.isin({"1", "true", "t", "yes", "y"})


def _collect_stage_stats(stage_csvs: list[Path], labels: list[str] | None = None) -> pd.DataFrame:
    labels = labels or [p.stem for p in stage_csvs]
    rows: list[dict[str, float | str]] = []
    for path, label in zip(stage_csvs, labels):
        if not path.exists():
            continue
        df = pd.read_csv(path)
        required = {"stage", "feasible", "accepted_thesis", "stage_runtime_ms", "full_unsat_rate"}
        if df.empty or not required.issubset(df.columns):
            continue
        df = df[df["stage"].isin(STAGE_ORDER)].copy()
        if df.empty:
            continue
        df["feasible_bool"] = _as_bool(df["feasible"])
        df["accepted_bool"] = _as_bool(df["accepted_thesis"])
        df["stage_runtime_ms"] = pd.to_numeric(df["stage_runtime_ms"], errors="coerce")
        df["full_unsat_rate"] = pd.to_numeric(df["full_unsat_rate"], errors="coerce")
        by_stage = (
            df.groupby("stage", as_index=False)
            .agg(
                accepted_rate=("accepted_bool", "mean"),
                feasible_rate=("feasible_bool", "mean"),
                mean_runtime_ms=("stage_runtime_ms", "mean"),
                mean_full_unsat=("full_unsat_rate", "mean"),
            )
            .copy()
        )
        by_stage["dataset"] = label
        by_stage["quality_score"] = (
            by_stage["accepted_rate"] + by_stage["feasible_rate"] - by_stage["mean_full_unsat"].fillna(0.0)
        )
        rows.extend(by_stage.to_dict(orient="records"))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["stage"] = pd.Categorical(out["stage"], categories=STAGE_ORDER, ordered=True)
    out = out.sort_values(["dataset", "stage"]).reset_index(drop=True)
    return out


def _grouped_bar(ax, frame: pd.DataFrame, value_col: str, ylabel: str, title: str) -> None:
    datasets = sorted(frame["dataset"].astype(str).unique().tolist())
    stages = [s for s in STAGE_ORDER if s in set(frame["stage"].astype(str).unique().tolist())]
    x = list(range(len(stages)))
    width = 0.8 / max(1, len(datasets))
    for i, ds in enumerate(datasets):
        vals: list[float] = []
        sub = frame[frame["dataset"] == ds].copy()
        sub["stage"] = sub["stage"].astype(str)
        for st in stages:
            r = sub[sub["stage"] == st]
            vals.append(float(r.iloc[0][value_col]) if len(r) else 0.0)
        offset = (i - (len(datasets) - 1) / 2.0) * width
        ax.bar([xi + offset for xi in x], vals, width=width, label=ds)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)


def plot_postprocessing_ablation_tradeoff(
    *,
    stage_csvs: list[Path],
    out_png: Path,
    labels: list[str] | None = None,
) -> None:
    stats = _collect_stage_stats(stage_csvs=stage_csvs, labels=labels)
    if stats.empty:
        raise ValueError("No usable stage-level postprocessing data found.")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8))

    _grouped_bar(
        axes[0],
        stats,
        value_col="accepted_rate",
        ylabel="Accepted rate",
        title="Accepted Rate by Stage",
    )

    datasets = sorted(stats["dataset"].astype(str).unique().tolist())
    for ds in datasets:
        sub = stats[stats["dataset"] == ds].copy().sort_values("stage")
        axes[1].plot(
            pd.to_numeric(sub["mean_runtime_ms"], errors="coerce").fillna(0.0),
            pd.to_numeric(sub["quality_score"], errors="coerce").fillna(0.0),
            marker="o",
            label=ds,
        )
        for _, row in sub.iterrows():
            axes[1].annotate(str(row["stage"]), (float(row["mean_runtime_ms"]), float(row["quality_score"])), xytext=(4, 4), textcoords="offset points", fontsize=7)
    axes[1].set_xlabel("Mean stage runtime (ms)")
    axes[1].set_ylabel("Quality score = accepted + feasible - unsat")
    axes[1].set_title("Quality vs Runtime")
    axes[1].grid(alpha=0.25)

    _grouped_bar(
        axes[2],
        stats,
        value_col="feasible_rate",
        ylabel="Feasible rate",
        title="Feasible Rate by Stage",
    )

    handles, legend_labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, legend_labels, loc="upper center", ncols=max(1, len(legend_labels)), frameon=False)
    fig.suptitle("Postprocessing Ablation Tradeoff", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _main() -> None:
    p = argparse.ArgumentParser(description="Build postprocessing ablation tradeoff figure")
    p.add_argument(
        "--stage-csv",
        action="append",
        default=[],
        help="Stage comparison CSV (can pass multiple)",
    )
    p.add_argument(
        "--label",
        action="append",
        default=None,
        help="Optional label matching each --stage-csv",
    )
    p.add_argument(
        "--out-png",
        default="experiments/results/figures/chain_aware_final/postprocessingablationtradeoff.png",
    )
    args = p.parse_args()

    stage_csvs = [Path(pth) for pth in args.stage_csv] if args.stage_csv else [
        Path("experiments/results/csv/postprocess_stage_comparison_pilot.csv"),
        Path("experiments/results/csv/postprocess_stage_comparison_branch_smoke.csv"),
    ]
    labels = args.label if args.label else None
    plot_postprocessing_ablation_tradeoff(
        stage_csvs=stage_csvs,
        out_png=Path(args.out_png),
        labels=labels,
    )


if __name__ == "__main__":
    _main()

