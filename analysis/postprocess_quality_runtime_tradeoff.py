"""Compute quality-vs-runtime tradeoff for postprocessing pipelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PIPELINES = ["raw", "chain_repair_only", "steepest", "mqc", "rmqc"]
PIPELINE_ORDER = {k: i for i, k in enumerate(PIPELINES)}


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    s = series.astype(str).str.strip().str.lower()
    return s.isin({"1", "true", "t", "yes", "y"})


def _bootstrap_rate_ci(vals: np.ndarray, *, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    if vals.size == 0:
        return 0.0, 0.0
    boots = np.empty(n_boot, dtype=float)
    idx = np.arange(vals.size)
    for i in range(n_boot):
        pick = rng.choice(idx, size=vals.size, replace=True)
        boots[i] = float(np.mean(vals[pick]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def _candidate_stage(cid: str | None) -> str | None:
    if not cid:
        return None
    if cid.startswith("raw_"):
        return "raw"
    if cid.startswith("steepest_"):
        return "steepest"
    if cid.startswith("mqc_"):
        return "mqc"
    if cid.startswith("rmqc_"):
        return "rmqc"
    return None


def _numeric_col(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def build_quality_runtime_tradeoff(
    *,
    runner_csvs: list[str],
    labels: list[str] | None,
    out_csv: str,
    out_json: str,
    out_figure: str | None,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    if not runner_csvs:
        raise ValueError("runner_csvs must be non-empty")
    if labels is not None and len(labels) not in (0, len(runner_csvs)):
        raise ValueError("labels must be omitted or match number of runner_csvs")
    labels = labels or [Path(p).stem for p in runner_csvs]

    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {"datasets": []}
    rng = np.random.default_rng(seed)

    for path_str, label in zip(runner_csvs, labels):
        p = Path(path_str)
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if df.empty:
            continue
        if "post_enabled" in df.columns:
            df = df[_as_bool(df["post_enabled"])].copy()
        if df.empty:
            continue

        feas_raw = _as_bool(df.get("post_stage_best_raw_feasible", pd.Series(False, index=df.index)))
        feas_steep = _as_bool(df.get("post_stage_best_steepest_feasible", pd.Series(False, index=df.index)))
        feas_mqc = _as_bool(df.get("post_stage_best_mqc_feasible", pd.Series(False, index=df.index)))
        has_rmqc = "post_stage_total_rmqc" in df.columns and (
            pd.to_numeric(df.get("post_stage_total_rmqc"), errors="coerce").fillna(0) > 0
        ).any()
        feas_rmqc = _as_bool(df.get("post_stage_best_rmqc_feasible", pd.Series(False, index=df.index)))

        t_chain = _numeric_col(df, "post_time_chain_repair_ms", default=0.0)
        t_dedupe = _numeric_col(df, "post_time_deduplicate_ms", default=0.0)
        t_steep = _numeric_col(df, "post_time_steepest_descent_ms", default=0.0)
        t_mqc = _numeric_col(df, "post_time_mqc_ms", default=0.0)
        t_rmqc = _numeric_col(df, "post_time_rmqc_ms", default=0.0)

        pipeline_data: dict[str, tuple[pd.Series, pd.Series]] = {
            "raw": (feas_raw, pd.Series(0.0, index=df.index)),
            "chain_repair_only": (feas_raw, (t_chain + t_dedupe)),
            "steepest": (feas_steep, (t_chain + t_dedupe + t_steep)),
            "mqc": (feas_mqc, (t_chain + t_dedupe + t_steep + t_mqc)),
        }
        if has_rmqc:
            pipeline_data["rmqc"] = (feas_rmqc, (t_chain + t_dedupe + t_steep + t_mqc + t_rmqc))

        n = int(len(df))
        wins = (
            df.get("post_winner_candidate_id", pd.Series([None] * len(df)))
            .astype(object)
            .map(lambda x: _candidate_stage(x if isinstance(x, str) else None))
        )
        best_stage_reached = np.where(
            pd.to_numeric(df.get("post_stage_total_rmqc"), errors="coerce").fillna(0) > 0,
            "rmqc",
            "mqc",
        )

        dataset_meta = {
            "label": label,
            "runs": n,
            "mqc_improved_over_steepest_count": int((feas_mqc.astype(int) > feas_steep.astype(int)).sum()),
            "rmqc_improved_over_mqc_count": int((feas_rmqc.astype(int) > feas_mqc.astype(int)).sum())
            if has_rmqc
            else 0,
            "best_stage_reached_counts": {k: int(v) for k, v in pd.Series(best_stage_reached).value_counts().items()},
            "final_winner_stage_counts": {k: int(v) for k, v in wins.value_counts().items()},
        }
        summary["datasets"].append(dataset_meta)

        for pipeline, (feas, runtime_ms) in pipeline_data.items():
            feas_np = feas.astype(int).to_numpy(dtype=float)
            rate = float(feas_np.mean()) if len(feas_np) else 0.0
            ci_lo, ci_hi = _bootstrap_rate_ci(feas_np, n_boot=bootstrap_samples, rng=rng)
            rt = pd.to_numeric(runtime_ms, errors="coerce").fillna(0.0)
            rows.append(
                {
                    "dataset": label,
                    "pipeline": pipeline,
                    "run_count": n,
                    "feasible_count": int(feas.sum()),
                    "feasible_rate": rate,
                    "feasible_rate_ci95_lo": ci_lo,
                    "feasible_rate_ci95_hi": ci_hi,
                    "mean_runtime_ms": float(rt.mean()),
                    "median_runtime_ms": float(rt.median()),
                    "p90_runtime_ms": float(rt.quantile(0.90)),
                    "quality_per_100ms": (float(rate / (rt.mean() / 100.0)) if rt.mean() > 0 else None),
                }
            )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.sort_values(
            ["dataset", "pipeline"], key=lambda s: s.map(PIPELINE_ORDER).fillna(999) if s.name == "pipeline" else s
        ).reset_index(drop=True)

    out_csv_path = Path(out_csv)
    out_json_path = Path(out_json)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv_path, index=False)
    out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if out_figure and not out_df.empty:
        fig_path = Path(out_figure)
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        _plot_tradeoff(out_df, fig_path)
    return out_df


def _plot_tradeoff(df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8.8, 5.0))
    markers = ["o", "s", "^", "D", "P", "X"]
    for i, dataset in enumerate(sorted(df["dataset"].unique().tolist())):
        sub = df[df["dataset"] == dataset].copy()
        sub["order"] = sub["pipeline"].map(PIPELINE_ORDER).fillna(999)
        sub = sub.sort_values("order")
        plt.plot(
            sub["mean_runtime_ms"],
            sub["feasible_rate"],
            marker=markers[i % len(markers)],
            linewidth=1.6,
            label=str(dataset),
        )
        for _, r in sub.iterrows():
            plt.annotate(
                str(r["pipeline"]),
                (float(r["mean_runtime_ms"]), float(r["feasible_rate"])),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    plt.xlabel("Mean postprocess runtime (ms)")
    plt.ylabel("Feasible rate")
    plt.ylim(0.0, 1.0)
    plt.title("Postprocess Quality vs Runtime Tradeoff")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Summarize postprocess quality-runtime tradeoff")
    parser.add_argument("--runner-csv", action="append", required=True)
    parser.add_argument("--label", action="append", default=None)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-figure", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_quality_runtime_tradeoff(
        runner_csvs=args.runner_csv,
        labels=args.label,
        out_csv=args.out_csv,
        out_json=args.out_json,
        out_figure=args.out_figure,
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )


if __name__ == "__main__":
    _main()

