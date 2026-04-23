"""Per-bank QPU versus SA comparison with structural features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_qpu_vs_sa_per_bank(
    *,
    qpu_csv: str,
    sa_csv: str,
    out_csv: str,
    out_json: str,
) -> pd.DataFrame:
    qpu = pd.read_csv(qpu_csv)
    sa = pd.read_csv(sa_csv)
    qpu = _filter_success_rows(qpu)

    qpu_best = (
        qpu.sort_values(
            [
                "qpu_accepted_rate_samples",
                "qpu_reduced_pass_rate_samples",
                "qpu_mean_full_unsat_rate_samples",
                "qpu_best_verified_hamming",
            ],
            ascending=[False, False, True, True],
            na_position="last",
        )
        .groupby("bank_id", as_index=False)
        .head(1)
        .copy()
    )
    qpu_best = qpu_best.rename(
        columns={
            "chain_strength": "qpu_chain_strength",
            "auto_scale": "qpu_auto_scale",
            "qpu_accepted_rate_samples": "qpu_accepted_rate",
            "qpu_reduced_pass_rate_samples": "qpu_reduced_pass_rate",
            "qpu_mean_full_unsat_rate_samples": "qpu_full_unsat_rate",
            "qpu_best_verified_hamming": "qpu_hamming",
        }
    )

    sa_by_bank = (
        sa.groupby("bank_id", as_index=False)
        .agg(
            sa_accepted_rate=("accepted", "mean"),
            sa_reduced_pass_rate=("reduced_verify_pass", "mean"),
            sa_full_unsat_rate=("full_syndrome_unsat_rate", "mean"),
            sa_hamming=("hamming_to_x_true", "median"),
        )
        .copy()
    )

    keep_cols = [
        "bank_id",
        "qubo_N_total",
        "qubo_Achain",
        "qubo_Axor",
        "qubo_Aenc",
        "r",
        "m_prime",
        "qpu_chain_strength",
        "qpu_auto_scale",
        "qpu_accepted_rate",
        "qpu_reduced_pass_rate",
        "qpu_full_unsat_rate",
        "qpu_hamming",
    ]
    merged = qpu_best[keep_cols].merge(sa_by_bank, on="bank_id", how="inner")
    merged["delta_accepted_rate_qpu_minus_sa"] = merged["qpu_accepted_rate"] - merged["sa_accepted_rate"]
    merged["delta_reduced_rate_qpu_minus_sa"] = merged["qpu_reduced_pass_rate"] - merged["sa_reduced_pass_rate"]
    merged["delta_unsat_qpu_minus_sa"] = merged["qpu_full_unsat_rate"] - merged["sa_full_unsat_rate"]
    merged["delta_hamming_qpu_minus_sa"] = merged["qpu_hamming"] - merged["sa_hamming"]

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
        "median_delta_hamming_qpu_minus_sa": float(out_df["delta_hamming_qpu_minus_sa"].median()) if len(out_df) else 0.0,
        "qpu_beats_sa_on_acceptance_count": int((out_df["delta_accepted_rate_qpu_minus_sa"] > 0).sum())
        if len(out_df)
        else 0,
        "qpu_beats_sa_on_unsat_count": int((out_df["delta_unsat_qpu_minus_sa"] < 0).sum()) if len(out_df) else 0,
    }
    out_json_path = Path(out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_df


def _filter_success_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "submit_status" not in df.columns:
        return df
    return df[df["submit_status"] == "ok"].copy()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build per-bank QPU vs SA comparison")
    parser.add_argument("--qpu-csv", required=True)
    parser.add_argument("--sa-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    build_qpu_vs_sa_per_bank(
        qpu_csv=args.qpu_csv,
        sa_csv=args.sa_csv,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    _main()

