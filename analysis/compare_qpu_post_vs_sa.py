"""Compare postprocessed QPU outcomes against SA baseline per bank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    s = series.astype(str).str.strip().str.lower()
    return s.isin({"1", "true", "t", "yes", "y"})


def compare_qpu_post_vs_sa(
    *,
    qpu_post_csv: str,
    sa_csv: str,
    out_csv: str,
    out_json: str,
) -> pd.DataFrame:
    qpu = pd.read_csv(qpu_post_csv)
    sa = pd.read_csv(sa_csv)

    if "submit_status" in qpu.columns:
        qpu = qpu[qpu["submit_status"] == "ok"].copy()
    if qpu.empty:
        out_df = pd.DataFrame()
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_csv, index=False)
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps({"sample_count": 0}, indent=2), encoding="utf-8")
        return out_df

    feasible = _as_bool(qpu.get("post_winner_feasible", pd.Series(False, index=qpu.index)))
    qpu = qpu.copy()
    qpu["post_winner_feasible_bool"] = feasible
    qpu["post_winner_logical_energy_num"] = pd.to_numeric(
        qpu.get("post_winner_logical_energy"), errors="coerce"
    )
    qpu["post_pipeline_timings_ms_num"] = pd.to_numeric(
        qpu.get("post_pipeline_timings_ms"), errors="coerce"
    )

    qpu_by_bank = (
        qpu.groupby("bank_id", as_index=False)
        .agg(
            qpu_post_any_feasible=("post_winner_feasible_bool", "max"),
            qpu_post_mean_feasible_rate=("post_winner_feasible_bool", "mean"),
            qpu_post_best_feasible_rate=("post_winner_feasible_bool", "max"),
            qpu_post_best_energy=("post_winner_logical_energy_num", "min"),
            qpu_post_mean_runtime_ms=("post_pipeline_timings_ms_num", "mean"),
            qpu_row_count=("post_winner_feasible_bool", "count"),
        )
        .copy()
    )

    sa_by_bank = (
        sa.groupby("bank_id", as_index=False)
        .agg(
            sa_accepted_rate=("accepted", "mean"),
            sa_reduced_pass_rate=("reduced_verify_pass", "mean"),
            sa_full_unsat_rate=("full_syndrome_unsat_rate", "mean"),
            sa_median_hamming=("hamming_to_x_true", "median"),
            sa_mean_runtime_sec=("solve_time_sec", "mean"),
        )
        .copy()
    )

    merged = qpu_by_bank.merge(sa_by_bank, on="bank_id", how="inner")
    merged["delta_mean_feasible_rate_qpu_post_minus_sa_accept"] = (
        merged["qpu_post_mean_feasible_rate"] - merged["sa_accepted_rate"]
    )
    merged["delta_any_feasible_qpu_post_minus_sa_accept"] = (
        merged["qpu_post_any_feasible"].astype(int) - (merged["sa_accepted_rate"] > 0).astype(int)
    )
    merged["qpu_post_matches_sa_accept_all"] = merged["qpu_post_mean_feasible_rate"] >= merged["sa_accepted_rate"]
    merged["qpu_post_has_any_feasible"] = merged["qpu_post_any_feasible"].astype(bool)

    out_df = merged.sort_values("bank_id").copy()
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    summary = {
        "sample_count": int(len(out_df)),
        "qpu_post_any_feasible_bank_fraction": (
            float(out_df["qpu_post_has_any_feasible"].mean()) if len(out_df) else 0.0
        ),
        "qpu_post_mean_feasible_rate_avg": (
            float(out_df["qpu_post_mean_feasible_rate"].mean()) if len(out_df) else 0.0
        ),
        "sa_accepted_rate_avg": float(out_df["sa_accepted_rate"].mean()) if len(out_df) else 0.0,
        "mean_delta_feasible_rate_qpu_post_minus_sa_accept": (
            float(out_df["delta_mean_feasible_rate_qpu_post_minus_sa_accept"].mean()) if len(out_df) else 0.0
        ),
        "qpu_post_beats_sa_on_mean_rate_count": (
            int((out_df["qpu_post_mean_feasible_rate"] > out_df["sa_accepted_rate"]).sum())
            if len(out_df)
            else 0
        ),
        "qpu_post_matches_or_beats_sa_on_mean_rate_count": (
            int((out_df["qpu_post_mean_feasible_rate"] >= out_df["sa_accepted_rate"]).sum())
            if len(out_df)
            else 0
        ),
    }
    out_json_path = Path(out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_df


def _main() -> None:
    parser = argparse.ArgumentParser(description="Compare postprocessed QPU against SA baseline")
    parser.add_argument("--qpu-post-csv", required=True)
    parser.add_argument("--sa-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    compare_qpu_post_vs_sa(
        qpu_post_csv=args.qpu_post_csv,
        sa_csv=args.sa_csv,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    _main()

