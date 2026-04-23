"""Summarize frozen postprocessing ablation arms into one thesis table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    t = s.astype(str).str.strip().str.lower()
    return t.isin({"1", "true", "t", "yes", "y"})


def _winner_stage(candidate_id: str | None) -> str | None:
    if not candidate_id or not isinstance(candidate_id, str):
        return None
    if candidate_id.startswith("raw_"):
        return "raw"
    if candidate_id.startswith("steepest_"):
        return "steepest"
    if candidate_id.startswith("mqc_"):
        return "mqc"
    if candidate_id.startswith("rmqc_"):
        return "rmqc"
    return "other"


def summarize_frozen_ablation(
    *,
    arm_labels: list[str],
    arm_csvs: list[str],
    out_csv: str,
    out_json: str,
    out_figure: str | None = None,
) -> pd.DataFrame:
    if len(arm_labels) != len(arm_csvs) or not arm_labels:
        raise ValueError("arm_labels and arm_csvs must be non-empty and same length")

    rows: list[dict[str, object]] = []
    details: list[dict[str, object]] = []

    for label, csv_path in zip(arm_labels, arm_csvs):
        p = Path(csv_path)
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if df.empty:
            continue
        if "post_enabled" in df.columns:
            df = df[_as_bool(df["post_enabled"])].copy()
        if df.empty:
            continue

        feasible = _as_bool(df.get("post_winner_feasible", pd.Series(False, index=df.index)))
        energy = pd.to_numeric(df.get("post_winner_logical_energy"), errors="coerce")
        t_total = pd.to_numeric(df.get("post_pipeline_timings_ms"), errors="coerce")
        t_chain = pd.to_numeric(df.get("post_time_chain_repair_ms"), errors="coerce")
        t_dedupe = pd.to_numeric(df.get("post_time_deduplicate_ms"), errors="coerce")
        t_steep = pd.to_numeric(df.get("post_time_steepest_descent_ms"), errors="coerce")
        t_mqc = pd.to_numeric(df.get("post_time_mqc_ms"), errors="coerce")
        t_rmqc = pd.to_numeric(df.get("post_time_rmqc_ms"), errors="coerce")

        stage_best_steep = _as_bool(
            df.get("post_stage_best_steepest_feasible", pd.Series(False, index=df.index))
        )
        stage_best_mqc = _as_bool(df.get("post_stage_best_mqc_feasible", pd.Series(False, index=df.index)))
        stage_best_rmqc = _as_bool(df.get("post_stage_best_rmqc_feasible", pd.Series(False, index=df.index)))

        winners = df.get("post_winner_candidate_id", pd.Series([None] * len(df))).map(_winner_stage)
        winner_counts = {str(k): int(v) for k, v in winners.value_counts(dropna=True).to_dict().items()}

        run_count = int(len(df))
        feasible_count = int(feasible.sum())
        feasible_rate = float(feasible_count / run_count) if run_count else 0.0
        row = {
            "arm": label,
            "run_count": run_count,
            "feasible_count": feasible_count,
            "feasible_rate": feasible_rate,
            "mean_winner_energy": float(energy.mean()) if energy.notna().any() else None,
            "median_winner_energy": float(energy.median()) if energy.notna().any() else None,
            "mean_runtime_ms": float(t_total.mean()) if t_total.notna().any() else None,
            "median_runtime_ms": float(t_total.median()) if t_total.notna().any() else None,
            "mean_time_chain_repair_ms": float(t_chain.mean()) if t_chain.notna().any() else None,
            "mean_time_deduplicate_ms": float(t_dedupe.mean()) if t_dedupe.notna().any() else None,
            "mean_time_steepest_ms": float(t_steep.mean()) if t_steep.notna().any() else None,
            "mean_time_mqc_ms": float(t_mqc.mean()) if t_mqc.notna().any() else None,
            "mean_time_rmqc_ms": float(t_rmqc.mean()) if t_rmqc.notna().any() else None,
            "mqc_improved_over_steepest_count": int((stage_best_mqc.astype(int) > stage_best_steep.astype(int)).sum()),
            "rmqc_improved_over_mqc_count": int((stage_best_rmqc.astype(int) > stage_best_mqc.astype(int)).sum()),
            "winner_stage_counts_json": json.dumps(winner_counts, separators=(",", ":")),
        }
        rows.append(row)
        details.append({"arm": label, "winner_stage_counts": winner_counts})

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        out_df.to_csv(out_csv, index=False)
        Path(out_json).write_text(json.dumps({"arms": []}, indent=2), encoding="utf-8")
        return out_df

    if "raw" in out_df["arm"].tolist():
        raw_row = out_df[out_df["arm"] == "raw"].iloc[0]
        out_df["feasible_rate_lift_vs_raw"] = out_df["feasible_rate"] - float(raw_row["feasible_rate"])
        if pd.notna(raw_row["mean_runtime_ms"]):
            out_df["mean_runtime_delta_vs_raw_ms"] = out_df["mean_runtime_ms"] - float(raw_row["mean_runtime_ms"])
        else:
            out_df["mean_runtime_delta_vs_raw_ms"] = None
    else:
        out_df["feasible_rate_lift_vs_raw"] = None
        out_df["mean_runtime_delta_vs_raw_ms"] = None

    out_df.to_csv(out_csv, index=False)
    payload = {"arms": out_df.to_dict(orient="records"), "details": details}
    Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if out_figure:
        fig_path = Path(out_figure)
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        _plot_tradeoff(out_df, fig_path)
    return out_df


def _plot_tradeoff(df: pd.DataFrame, out_path: Path) -> None:
    sub = df.dropna(subset=["mean_runtime_ms", "feasible_rate"]).copy()
    if sub.empty:
        return
    plt.figure(figsize=(8.4, 4.8))
    plt.scatter(sub["mean_runtime_ms"], sub["feasible_rate"], s=70)
    for _, r in sub.iterrows():
        plt.annotate(str(r["arm"]), (float(r["mean_runtime_ms"]), float(r["feasible_rate"])), xytext=(4, 4), textcoords="offset points", fontsize=8)
    plt.xlabel("Mean runtime (ms)")
    plt.ylabel("Feasible rate")
    plt.ylim(0.0, 1.0)
    plt.title("Frozen Ablation: Quality vs Runtime by Arm")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen postprocess ablation arms")
    parser.add_argument("--arm-label", action="append", required=True)
    parser.add_argument("--arm-csv", action="append", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-figure", default=None)
    args = parser.parse_args()
    summarize_frozen_ablation(
        arm_labels=args.arm_label,
        arm_csvs=args.arm_csv,
        out_csv=args.out_csv,
        out_json=args.out_json,
        out_figure=args.out_figure,
    )


if __name__ == "__main__":
    _main()

