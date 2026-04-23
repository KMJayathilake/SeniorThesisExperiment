"""Build one baseline report for the promoted practical default setting."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_default_setting_report(*, sweep_csv: str, bank_csv: str, out_csv: str) -> pd.DataFrame:
    sweep = pd.read_csv(sweep_csv)
    bank = pd.read_csv(bank_csv)
    merged = sweep.merge(
        bank[
            [
                "bank_id",
                "r",
                "m_prime",
                "avg_residual_weight",
                "qubo_Achain",
                "qubo_Axor",
                "qubo_Aenc",
                "qubo_N_total",
            ]
        ],
        on="bank_id",
        how="left",
    )

    def _pick(col: str) -> pd.Series:
        if col in merged.columns:
            return merged[col]
        left = f"{col}_x"
        right = f"{col}_y"
        if left in merged.columns:
            return merged[left]
        if right in merged.columns:
            return merged[right]
        return pd.Series([float("nan")] * len(merged))

    row = {
        "accepted_rate": float(merged["accepted"].mean()),
        "reduced_verify_pass_rate": float(merged["reduced_verify_pass"].mean()),
        "mean_full_syndrome_unsat_rate": float(merged["full_syndrome_unsat_rate"].mean()),
        "mean_runtime_sec": float(merged["solve_time_sec"].mean()),
        "median_hamming_to_x_true": float(merged["hamming_to_x_true"].median()),
        "median_r": float(_pick("r").median()),
        "median_m_prime": float(_pick("m_prime").median()),
        "median_avg_residual_weight": float(_pick("avg_residual_weight").median()),
        "median_Achain": float(_pick("qubo_Achain").median()),
        "median_Axor": float(_pick("qubo_Axor").median()),
        "median_Aenc": float(_pick("qubo_Aenc").median()),
        "median_N_total": float(_pick("qubo_N_total").median()),
        "sample_count": int(len(merged)),
        "unique_bank_count": int(merged["bank_id"].nunique()),
    }
    out = pd.DataFrame([row])
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build default practical setting baseline report")
    parser.add_argument("--sweep-csv", required=True)
    parser.add_argument("--bank-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    build_default_setting_report(
        sweep_csv=args.sweep_csv,
        bank_csv=args.bank_csv,
        out_csv=args.out_csv,
    )


if __name__ == "__main__":
    _main()

