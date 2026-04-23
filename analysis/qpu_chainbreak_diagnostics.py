"""Diagnose QPU quality versus chain-break behavior."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_qpu_chainbreak_diagnostics(
    *,
    qpu_csv: str,
    out_chain_csv: str,
    out_bin_csv: str,
    out_bank_csv: str,
    out_json: str,
) -> dict[str, object]:
    qpu = pd.read_csv(qpu_csv)
    if qpu.empty:
        raise ValueError("qpu_csv has no rows")

    qpu = _filter_success_rows(qpu)
    qpu = qpu[qpu["qpu_mean_chain_break_fraction"].notna()].copy()
    if qpu.empty:
        raise ValueError("qpu_csv has no successful rows with chain-break data")

    per_chain = (
        qpu.groupby(["chain_strength", "auto_scale", "num_spin_reversal_transforms"], as_index=False)
        .agg(
            mean_chain_break_fraction=("qpu_mean_chain_break_fraction", "mean"),
            median_chain_break_fraction=("qpu_mean_chain_break_fraction", "median"),
            accepted_rate=("qpu_accepted_rate_samples", "mean"),
            reduced_pass_rate=("qpu_reduced_pass_rate_samples", "mean"),
            mean_full_unsat_rate=("qpu_mean_full_unsat_rate_samples", "mean"),
            median_best_verified_hamming=("qpu_best_verified_hamming", "median"),
            sample_count=("bank_id", "count"),
            unique_bank_count=("bank_id", "nunique"),
        )
        .sort_values(["accepted_rate", "reduced_pass_rate", "mean_full_unsat_rate"], ascending=[False, False, True])
    )

    qpu_bins = qpu.copy()
    qpu_bins["chain_break_bin"] = _chain_break_bins(qpu_bins["qpu_mean_chain_break_fraction"])
    per_bin = (
        qpu_bins.groupby("chain_break_bin", as_index=False, observed=False)
        .agg(
            mean_chain_break_fraction=("qpu_mean_chain_break_fraction", "mean"),
            accepted_rate=("qpu_accepted_rate_samples", "mean"),
            reduced_pass_rate=("qpu_reduced_pass_rate_samples", "mean"),
            mean_full_unsat_rate=("qpu_mean_full_unsat_rate_samples", "mean"),
            median_best_verified_hamming=("qpu_best_verified_hamming", "median"),
            sample_count=("bank_id", "count"),
            unique_bank_count=("bank_id", "nunique"),
        )
        .sort_values("mean_chain_break_fraction", ascending=True)
    )

    per_bank = (
        qpu.groupby("bank_id", as_index=False)
        .agg(
            mean_chain_break_fraction=("qpu_mean_chain_break_fraction", "mean"),
            median_chain_break_fraction=("qpu_mean_chain_break_fraction", "median"),
            best_accepted_rate=("qpu_accepted_rate_samples", "max"),
            best_reduced_pass_rate=("qpu_reduced_pass_rate_samples", "max"),
            best_full_unsat_rate=("qpu_mean_full_unsat_rate_samples", "min"),
            best_verified_hamming=("qpu_best_verified_hamming", "min"),
            mean_qubo_N_total=("qubo_N_total", "mean"),
            mean_Achain=("qubo_Achain", "mean"),
            mean_Axor=("qubo_Axor", "mean"),
            mean_Aenc=("qubo_Aenc", "mean"),
            mean_r=("r", "mean"),
            mean_m_prime=("m_prime", "mean"),
            setting_count=("chain_strength", "count"),
        )
        .sort_values(["best_accepted_rate", "best_reduced_pass_rate", "best_full_unsat_rate"], ascending=[False, False, True])
    )

    _write_csv(per_chain, out_chain_csv)
    _write_csv(per_bin, out_bin_csv)
    _write_csv(per_bank, out_bank_csv)

    summary: dict[str, object] = {
        "rows": int(len(qpu)),
        "unique_bank_count": int(qpu["bank_id"].nunique()),
        "per_chain_rows": int(len(per_chain)),
        "per_bin_rows": int(len(per_bin)),
        "per_bank_rows": int(len(per_bank)),
        "chain_break_fraction": {
            "mean": float(qpu["qpu_mean_chain_break_fraction"].mean()),
            "median": float(qpu["qpu_mean_chain_break_fraction"].median()),
            "min": float(qpu["qpu_mean_chain_break_fraction"].min()),
            "max": float(qpu["qpu_mean_chain_break_fraction"].max()),
        },
        "best_chain_setting": per_chain.iloc[0].to_dict() if len(per_chain) else {},
    }
    out_json_path = Path(out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(_json_sanitize(summary), indent=2), encoding="utf-8")
    return summary


def _filter_success_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "submit_status" not in df.columns:
        return df
    return df[df["submit_status"] == "ok"].copy()


def _chain_break_bins(series: pd.Series) -> pd.Series:
    return pd.cut(
        series,
        bins=[-1.0, 0.10, 0.20, 1.0],
        labels=["low_<=0.10", "mid_(0.10,0.20]", "high_>0.20"],
    )


def _write_csv(df: pd.DataFrame, path_str: str) -> None:
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _json_sanitize(obj):
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float) and pd.isna(obj):
        return None
    return obj


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build QPU chain-break diagnostics")
    parser.add_argument("--qpu-csv", required=True)
    parser.add_argument("--out-chain-csv", required=True)
    parser.add_argument("--out-bin-csv", required=True)
    parser.add_argument("--out-bank-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    build_qpu_chainbreak_diagnostics(
        qpu_csv=args.qpu_csv,
        out_chain_csv=args.out_chain_csv,
        out_bin_csv=args.out_bin_csv,
        out_bank_csv=args.out_bank_csv,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    _main()

