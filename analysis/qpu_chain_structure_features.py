"""Extract chain-aware structural features and dominance scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_qpu_chain_structure_features(
    *,
    qpu_csv: str,
    out_per_setting_csv: str,
    out_per_bank_csv: str,
    out_json: str,
) -> dict[str, Any]:
    qpu = pd.read_csv(qpu_csv)
    if qpu.empty:
        raise ValueError("qpu_csv has no rows")
    qpu = _filter_success_rows(qpu)
    if qpu.empty:
        raise ValueError("qpu_csv has no successful rows")

    work = qpu.copy()
    work["dominance_score"] = _dominance_score(work)

    per_setting_cols = [
        "bank_id",
        "chain_strength",
        "auto_scale",
        "num_spin_reversal_transforms",
        "qpu_accepted_rate_samples",
        "qpu_reduced_pass_rate_samples",
        "qpu_mean_full_unsat_rate_samples",
        "qpu_best_verified_hamming",
        "qpu_mean_chain_break_fraction",
        "qubo_N_total",
        "qubo_Achain",
        "qubo_Axor",
        "qubo_Aenc",
        "r",
        "m_prime",
        "dominance_score",
    ]
    per_setting = work[per_setting_cols].sort_values(
        ["dominance_score", "qpu_accepted_rate_samples", "qpu_reduced_pass_rate_samples"],
        ascending=[False, False, False],
    )

    per_bank = (
        work.groupby("bank_id", as_index=False)
        .agg(
            mean_dominance_score=("dominance_score", "mean"),
            max_dominance_score=("dominance_score", "max"),
            mean_chain_break_fraction=("qpu_mean_chain_break_fraction", "mean"),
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
        .sort_values(["mean_dominance_score", "best_accepted_rate"], ascending=[False, False])
    )

    _write_csv(per_setting, out_per_setting_csv)
    _write_csv(per_bank, out_per_bank_csv)

    summary = {
        "rows": int(len(work)),
        "unique_bank_count": int(work["bank_id"].nunique()),
        "per_setting_rows": int(len(per_setting)),
        "per_bank_rows": int(len(per_bank)),
        "dominance_score": {
            "mean": float(work["dominance_score"].mean()),
            "median": float(work["dominance_score"].median()),
            "min": float(work["dominance_score"].min()),
            "max": float(work["dominance_score"].max()),
        },
        "top_dominance_banks": per_bank.head(5).to_dict(orient="records"),
        "note": (
            "Dominance score is a first-pass proxy from current run-level structural and chain-break features. "
            "Per-variable embedding-chain features should be added in next iteration."
        ),
    }
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_json_sanitize(summary), indent=2), encoding="utf-8")
    return summary


def _filter_success_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "submit_status" not in df.columns:
        return df
    return df[df["submit_status"] == "ok"].copy()


def _dominance_score(df: pd.DataFrame) -> pd.Series:
    n_total = _z(df, "qubo_N_total")
    achain = _z(df, "qubo_Achain")
    axor = _z(df, "qubo_Axor")
    m_prime = _z(df, "m_prime")
    chain_break = _z(df, "qpu_mean_chain_break_fraction")
    # Weighted proxy: emphasize problem size, chain overhead, and observed chain-break risk.
    return 1.0 * n_total + 1.0 * achain + 0.5 * axor + 0.5 * m_prime + 1.0 * chain_break


def _z(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([0.0] * len(df), index=df.index)
    s = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    std = float(s.std())
    if std == 0.0:
        return pd.Series([0.0] * len(df), index=df.index)
    return (s - float(s.mean())) / std


def _write_csv(df: pd.DataFrame, path_str: str) -> None:
    out = Path(path_str)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)


def _json_sanitize(obj):
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float) and pd.isna(obj):
        return None
    return obj


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build chain-aware structural feature summaries from QPU results")
    parser.add_argument("--qpu-csv", required=True)
    parser.add_argument("--out-per-setting-csv", required=True)
    parser.add_argument("--out-per-bank-csv", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    build_qpu_chain_structure_features(
        qpu_csv=args.qpu_csv,
        out_per_setting_csv=args.out_per_setting_csv,
        out_per_bank_csv=args.out_per_bank_csv,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    _main()

