"""Build thesis-ready ablation summary from stage-comparison CSV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ["raw", "steepest", "mqc", "rmqc"]
ENERGY_TRANSITIONS = [("raw", "steepest"), ("steepest", "mqc"), ("raw", "mqc"), ("mqc", "rmqc")]


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    s = series.astype(str).str.strip().str.lower()
    return s.isin({"1", "true", "t", "yes", "y"})


def _bootstrap_ci_stat(
    values: np.ndarray, *, stat: str, n_boot: int, rng: np.random.Generator
) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=values.size, replace=True)
        if stat == "mean":
            boots.append(float(np.mean(sample)))
        else:
            boots.append(float(np.median(sample)))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5])
    return float(lo), float(hi)


def _bootstrap_ci_paired_diff(
    a: np.ndarray, b: np.ndarray, *, n_boot: int, rng: np.random.Generator
) -> tuple[float | None, float | None]:
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return None, None
    n = a.size
    boots = []
    idxs = np.arange(n)
    for _ in range(n_boot):
        pick = rng.choice(idxs, size=n, replace=True)
        boots.append(float(np.mean(b[pick]) - np.mean(a[pick])))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5])
    return float(lo), float(hi)


def _winner_stage_per_run(df: pd.DataFrame) -> pd.DataFrame:
    ranked = df.copy()
    ranked["feasible_bool"] = _as_bool(ranked["feasible"])
    ranked["accepted_bool"] = _as_bool(ranked.get("accepted_thesis", pd.Series(False, index=ranked.index)))
    ranked["num_original_violations"] = pd.to_numeric(
        ranked.get("num_original_violations"), errors="coerce"
    ).fillna(10**9)
    ranked["energy"] = pd.to_numeric(ranked.get("energy"), errors="coerce").fillna(np.inf)
    ranked["stage_order"] = ranked["stage"].map({s: i for i, s in enumerate(STAGES)}).fillna(999)
    ranked = ranked.sort_values(
        by=["run_id", "feasible_bool", "accepted_bool", "num_original_violations", "energy", "stage_order"],
        ascending=[True, False, False, True, True, True],
        kind="stable",
    )
    return ranked.groupby("run_id", as_index=False).first()[["run_id", "stage"]]


def build_postprocess_ablation_summary(
    *,
    stage_csvs: list[str],
    labels: list[str] | None,
    out_summary_csv: str,
    out_improvement_csv: str,
    out_json: str,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not stage_csvs:
        raise ValueError("stage_csvs must be non-empty")
    if labels is not None and len(labels) not in (0, len(stage_csvs)):
        raise ValueError("labels must be omitted or match number of stage_csvs")
    labels = labels or [Path(p).stem for p in stage_csvs]

    summary_rows: list[dict[str, object]] = []
    improvement_rows: list[dict[str, object]] = []
    json_payload: dict[str, object] = {"datasets": []}
    rng = np.random.default_rng(seed)

    for path_str, label in zip(stage_csvs, labels):
        path = Path(path_str)
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        if "feasible" not in df.columns or "stage" not in df.columns or "run_id" not in df.columns:
            continue

        df = df.copy()
        df["feasible_bool"] = _as_bool(df["feasible"])
        df["energy"] = pd.to_numeric(df.get("energy"), errors="coerce")
        df["num_original_violations"] = pd.to_numeric(df.get("num_original_violations"), errors="coerce")
        df = df[df["stage"].isin(STAGES)].copy()
        if df.empty:
            continue

        runs_total = int(df["run_id"].nunique())
        by_stage = (
            df.groupby("stage", as_index=False)
            .agg(
                run_count=("run_id", "nunique"),
                feasible_count=("feasible_bool", "sum"),
                feasible_rate=("feasible_bool", "mean"),
                median_energy=("energy", "median"),
                mean_energy=("energy", "mean"),
                median_num_original_violations=("num_original_violations", "median"),
            )
            .sort_values("stage", key=lambda s: s.map({k: i for i, k in enumerate(STAGES)}))
        )

        for _, r in by_stage.iterrows():
            summary_rows.append(
                {
                    "dataset": label,
                    "stage": r["stage"],
                    "runs_total": runs_total,
                    "run_count": int(r["run_count"]),
                    "feasible_count": int(r["feasible_count"]),
                    "feasible_rate": float(r["feasible_rate"]),
                    "median_energy": float(r["median_energy"]) if pd.notna(r["median_energy"]) else None,
                    "mean_energy": float(r["mean_energy"]) if pd.notna(r["mean_energy"]) else None,
                    "median_num_original_violations": (
                        float(r["median_num_original_violations"])
                        if pd.notna(r["median_num_original_violations"])
                        else None
                    ),
                }
            )

        piv_energy = df.pivot_table(index="run_id", columns="stage", values="energy", aggfunc="first")
        piv_feas = (
            df.pivot_table(index="run_id", columns="stage", values="feasible_bool", aggfunc="max")
            .fillna(False)
            .astype(bool)
        )
        for s1, s2 in ENERGY_TRANSITIONS:
            if s1 not in piv_energy.columns or s2 not in piv_energy.columns:
                continue
            delta = (piv_energy[s1] - piv_energy[s2]).dropna()
            if len(delta) == 0:
                continue
            lo_med, hi_med = _bootstrap_ci_stat(
                delta.to_numpy(dtype=float), stat="median", n_boot=bootstrap_samples, rng=rng
            )
            lo_mean, hi_mean = _bootstrap_ci_stat(
                delta.to_numpy(dtype=float), stat="mean", n_boot=bootstrap_samples, rng=rng
            )
            improvement_rows.append(
                {
                    "dataset": label,
                    "metric": "energy_delta",
                    "transition": f"{s1}_to_{s2}",
                    "n_runs": int(len(delta)),
                    "improved_count": int((delta > 0).sum()),
                    "equal_count": int((delta == 0).sum()),
                    "worse_count": int((delta < 0).sum()),
                    "median_delta": float(delta.median()),
                    "mean_delta": float(delta.mean()),
                    "median_delta_ci95_lo": lo_med,
                    "median_delta_ci95_hi": hi_med,
                    "mean_delta_ci95_lo": lo_mean,
                    "mean_delta_ci95_hi": hi_mean,
                }
            )

            if s1 in piv_feas.columns and s2 in piv_feas.columns:
                a = piv_feas.loc[delta.index, s1].to_numpy(dtype=float)
                b = piv_feas.loc[delta.index, s2].to_numpy(dtype=float)
                lift = float(np.mean(b) - np.mean(a))
                lo_lift, hi_lift = _bootstrap_ci_paired_diff(a, b, n_boot=bootstrap_samples, rng=rng)
                improvement_rows.append(
                    {
                        "dataset": label,
                        "metric": "feasible_rate_lift",
                        "transition": f"{s1}_to_{s2}",
                        "n_runs": int(len(delta)),
                        "improved_count": int(np.sum(b > a)),
                        "equal_count": int(np.sum(b == a)),
                        "worse_count": int(np.sum(b < a)),
                        "median_delta": None,
                        "mean_delta": lift,
                        "median_delta_ci95_lo": None,
                        "median_delta_ci95_hi": None,
                        "mean_delta_ci95_lo": lo_lift,
                        "mean_delta_ci95_hi": hi_lift,
                    }
                )

        winners = _winner_stage_per_run(df)
        winner_counts = winners["stage"].value_counts().to_dict()
        for stage in STAGES:
            summary_rows.append(
                {
                    "dataset": label,
                    "stage": f"winner::{stage}",
                    "runs_total": runs_total,
                    "run_count": int(runs_total),
                    "feasible_count": int(winner_counts.get(stage, 0)),
                    "feasible_rate": float(winner_counts.get(stage, 0) / runs_total) if runs_total else 0.0,
                    "median_energy": None,
                    "mean_energy": None,
                    "median_num_original_violations": None,
                }
            )

        json_payload["datasets"].append(
            {
                "label": label,
                "runs_total": runs_total,
                "by_stage": by_stage.to_dict(orient="records"),
                "winner_stage_counts": {k: int(v) for k, v in winner_counts.items()},
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    improvement_df = pd.DataFrame(improvement_rows)

    out_summary_path = Path(out_summary_csv)
    out_improve_path = Path(out_improvement_csv)
    out_json_path = Path(out_json)
    out_summary_path.parent.mkdir(parents=True, exist_ok=True)
    out_improve_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_summary_path, index=False)
    improvement_df.to_csv(out_improve_path, index=False)
    out_json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    return summary_df, improvement_df


def _main() -> None:
    parser = argparse.ArgumentParser(description="Summarize postprocess ablation results")
    parser.add_argument("--stage-csv", action="append", required=True, help="Input stage-comparison CSV")
    parser.add_argument("--label", action="append", default=None, help="Dataset label for matching --stage-csv")
    parser.add_argument("--out-summary-csv", required=True)
    parser.add_argument("--out-improvement-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_postprocess_ablation_summary(
        stage_csvs=args.stage_csv,
        labels=args.label,
        out_summary_csv=args.out_summary_csv,
        out_improvement_csv=args.out_improvement_csv,
        out_json=args.out_json,
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )


if __name__ == "__main__":
    _main()

