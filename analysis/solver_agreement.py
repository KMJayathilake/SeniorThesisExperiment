"""Summarize SA-vs-exhaustive agreement on overlapping runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def summarize_solver_agreement(csv_path: str, output_json: str) -> dict[str, float | int]:
    """Compute overlap and agreement metrics between SA and exhaustive rows."""
    df = pd.read_csv(csv_path)
    required = {
        "solver_name",
        "bank_id",
        "lambda_check",
        "mu_xor",
        "mu_enc",
        "gamma_bias",
        "llr_clip",
        "accepted",
        "reduced_verify_pass",
    }
    if not required.issubset(df.columns):
        raise ValueError(f"missing required columns: {sorted(required - set(df.columns))}")

    key_cols = ["bank_id", "lambda_check", "mu_xor", "mu_enc", "gamma_bias", "llr_clip"]
    ex = df[df["solver_name"] == "exhaustive"].copy()
    sa = df[df["solver_name"] == "simulated_annealing"].copy()
    if ex.empty or sa.empty:
        summary = {
            "overlap_count": 0,
            "acceptance_agreement_rate": 0.0,
            "reduced_verify_agreement_rate": 0.0,
            "both_accepted_rate": 0.0,
            "exhaustive_only_accepted_rate": 0.0,
            "sa_only_accepted_rate": 0.0,
        }
        Path(output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    joined = ex.merge(sa, on=key_cols, how="inner", suffixes=("_exhaustive", "_sa"))
    if joined.empty:
        summary = {
            "overlap_count": 0,
            "acceptance_agreement_rate": 0.0,
            "reduced_verify_agreement_rate": 0.0,
            "both_accepted_rate": 0.0,
            "exhaustive_only_accepted_rate": 0.0,
            "sa_only_accepted_rate": 0.0,
        }
        Path(output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    accept_eq = (joined["accepted_exhaustive"] == joined["accepted_sa"]).mean()
    reduced_eq = (joined["reduced_verify_pass_exhaustive"] == joined["reduced_verify_pass_sa"]).mean()
    both_accepted = (joined["accepted_exhaustive"] & joined["accepted_sa"]).mean()
    ex_only = (joined["accepted_exhaustive"] & ~joined["accepted_sa"]).mean()
    sa_only = (~joined["accepted_exhaustive"] & joined["accepted_sa"]).mean()

    summary = {
        "overlap_count": int(len(joined)),
        "acceptance_agreement_rate": float(accept_eq),
        "reduced_verify_agreement_rate": float(reduced_eq),
        "both_accepted_rate": float(both_accepted),
        "exhaustive_only_accepted_rate": float(ex_only),
        "sa_only_accepted_rate": float(sa_only),
    }
    if "hamming_to_x_true_exhaustive" in joined.columns and "hamming_to_x_true_sa" in joined.columns:
        delta = (joined["hamming_to_x_true_sa"] - joined["hamming_to_x_true_exhaustive"]).abs()
        summary["median_abs_hamming_gap"] = float(delta.median())

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _main() -> None:
    parser = argparse.ArgumentParser(description="Summarize SA-vs-exhaustive agreement")
    parser.add_argument("--csv", required=True, help="Frozen sweep CSV path")
    parser.add_argument("--out", required=True, help="Output JSON path for agreement summary")
    args = parser.parse_args()
    summarize_solver_agreement(csv_path=args.csv, output_json=args.out)


if __name__ == "__main__":
    _main()

