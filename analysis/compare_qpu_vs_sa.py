"""Compare QPU pilot results against local SA baseline on same instances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def compare_qpu_vs_sa(*, qpu_csv: str, sa_csv: str, out_csv: str, out_json: str) -> pd.DataFrame:
    qpu = pd.read_csv(qpu_csv)
    sa = pd.read_csv(sa_csv)

    qpu_best = (
        qpu.sort_values(
            ["qpu_accepted_rate_samples", "qpu_reduced_pass_rate_samples", "qpu_mean_full_unsat_rate_samples"],
            ascending=[False, False, True],
        )
        .groupby("bank_id", as_index=False)
        .head(1)
        .copy()
    )
    sa_by_bank = (
        sa.groupby("bank_id", as_index=False)
        .agg(
            sa_accepted_rate=("accepted", "mean"),
            sa_reduced_pass_rate=("reduced_verify_pass", "mean"),
            sa_mean_full_unsat_rate=("full_syndrome_unsat_rate", "mean"),
            sa_median_hamming=("hamming_to_x_true", "median"),
            sa_mean_runtime_sec=("solve_time_sec", "mean"),
        )
    )

    merged = qpu_best.merge(sa_by_bank, on="bank_id", how="inner")
    merged["delta_accepted_rate_qpu_minus_sa"] = (
        merged["qpu_accepted_rate_samples"] - merged["sa_accepted_rate"]
    )
    merged["delta_reduced_rate_qpu_minus_sa"] = (
        merged["qpu_reduced_pass_rate_samples"] - merged["sa_reduced_pass_rate"]
    )
    merged["delta_unsat_qpu_minus_sa"] = (
        merged["qpu_mean_full_unsat_rate_samples"] - merged["sa_mean_full_unsat_rate"]
    )

    out_df = merged.sort_values("bank_id").copy()
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    summary = {
        "sample_count": int(len(out_df)),
        "mean_delta_accepted_rate_qpu_minus_sa": float(out_df["delta_accepted_rate_qpu_minus_sa"].mean())
        if len(out_df)
        else 0.0,
        "mean_delta_reduced_rate_qpu_minus_sa": float(out_df["delta_reduced_rate_qpu_minus_sa"].mean())
        if len(out_df)
        else 0.0,
        "mean_delta_unsat_qpu_minus_sa": float(out_df["delta_unsat_qpu_minus_sa"].mean()) if len(out_df) else 0.0,
        "qpu_beats_sa_on_acceptance_count": int((out_df["delta_accepted_rate_qpu_minus_sa"] > 0).sum())
        if len(out_df)
        else 0,
    }
    out_json_path = Path(out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_df


def _main() -> None:
    parser = argparse.ArgumentParser(description="Compare QPU pilot against local SA baseline")
    parser.add_argument("--qpu-csv", required=True)
    parser.add_argument("--sa-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    compare_qpu_vs_sa(
        qpu_csv=args.qpu_csv,
        sa_csv=args.sa_csv,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    _main()

