"""Summarize QPU tuning sweep and identify best settings."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def build_qpu_tuning_summary(*, qpu_csv: str, out_csv: str, out_json: str) -> pd.DataFrame:
    qpu_path = Path(qpu_csv)
    out_path = Path(out_csv)
    json_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    if not qpu_path.exists():
        grouped = _empty_grouped()
        grouped.to_csv(out_path, index=False)
        summary = {
            "rows": 0,
            "best_setting": {},
            "message": "input qpu csv not found",
            "missing_input_csv": str(qpu_path),
            "failure_counts_by_type": {},
        }
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return grouped

    qpu = pd.read_csv(qpu_csv)
    failure_counts = _failure_counts_by_type(qpu)
    successful = _successful_rows(qpu)

    if len(successful) == 0:
        grouped = _empty_grouped()
    else:
        grouped = (
            successful.groupby(["chain_strength", "auto_scale", "num_spin_reversal_transforms"], as_index=False)
            .agg(
                accepted_rate=("qpu_accepted_rate_samples", "mean"),
                reduced_pass_rate=("qpu_reduced_pass_rate_samples", "mean"),
                mean_full_unsat_rate=("qpu_mean_full_unsat_rate_samples", "mean"),
                median_best_verified_hamming=("qpu_best_verified_hamming", "median"),
                mean_chain_break_fraction=("qpu_mean_chain_break_fraction", "mean"),
                mean_runtime_sec=("qpu_runtime_sec", "mean"),
                sample_count=("bank_id", "count"),
                unique_bank_count=("bank_id", "nunique"),
            )
            .sort_values(
                ["accepted_rate", "reduced_pass_rate", "mean_full_unsat_rate", "median_best_verified_hamming"],
                ascending=[False, False, True, True],
            )
        )
    grouped.to_csv(out_path, index=False)

    best = grouped.iloc[0].to_dict() if len(grouped) else {}
    best = _json_sanitize(best)
    summary = {
        "rows": int(len(grouped)),
        "best_setting": best,
        "failure_counts_by_type": failure_counts,
        "successful_rows": int(len(successful)),
        "total_rows": int(len(qpu)),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return grouped


def _main() -> None:
    parser = argparse.ArgumentParser(description="Summarize QPU tuning results")
    parser.add_argument("--qpu-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    build_qpu_tuning_summary(qpu_csv=args.qpu_csv, out_csv=args.out_csv, out_json=args.out_json)


def _json_sanitize(obj):
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _empty_grouped() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "chain_strength",
            "auto_scale",
            "num_spin_reversal_transforms",
            "accepted_rate",
            "reduced_pass_rate",
            "mean_full_unsat_rate",
            "median_best_verified_hamming",
            "mean_chain_break_fraction",
            "mean_runtime_sec",
            "sample_count",
            "unique_bank_count",
        ]
    )


def _failure_counts_by_type(qpu: pd.DataFrame) -> dict[str, int]:
    if "submit_status" not in qpu.columns:
        return {}
    failures = qpu[qpu["submit_status"] != "ok"].copy()
    if len(failures) == 0:
        return {}
    if "submit_error_type" not in failures.columns:
        return {"unknown": int(len(failures))}
    types = failures["submit_error_type"].fillna("unknown").astype(str)
    return {k: int(v) for k, v in types.value_counts().to_dict().items()}


def _successful_rows(qpu: pd.DataFrame) -> pd.DataFrame:
    if "submit_status" not in qpu.columns:
        return qpu
    return qpu[qpu["submit_status"] == "ok"].copy()


if __name__ == "__main__":
    _main()

