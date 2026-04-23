"""Summarize c=1 chain-aware branch behavior vs direct QPU (per bank)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_chain_aware_c1_branch_analysis(
    *,
    per_bank_csv: str,
    direct_qpu_csv: str,
    out_csv: str,
    out_json: str,
) -> pd.DataFrame:
    """Rows must be chain-aware per_bank results with branch_depth=1."""
    bank = pd.read_csv(per_bank_csv)
    direct = pd.read_csv(direct_qpu_csv)
    if "branch_depth" in bank.columns:
        bank = bank[bank["branch_depth"] == 1].copy()
    direct_best = (
        direct.sort_values(
            ["qpu_accepted_rate_samples", "qpu_reduced_pass_rate_samples", "qpu_mean_full_unsat_rate_samples"],
            ascending=[False, False, True],
        )
        .groupby("bank_id", as_index=False)
        .head(1)
    )
    dcols = {
        "bank_id": "bank_id",
        "qubo_N_total": "direct_qubo_N_total",
        "qubo_Achain": "direct_qubo_Achain",
        "qubo_Axor": "direct_qubo_Axor",
        "qubo_Aenc": "direct_qubo_Aenc",
        "qpu_accepted_rate_samples": "direct_accept",
        "qpu_reduced_pass_rate_samples": "direct_reduced",
        "qpu_mean_full_unsat_rate_samples": "direct_unsat",
    }
    use = [c for c in dcols if c in direct_best.columns]
    direct_sub = direct_best[use].rename(columns={k: dcols[k] for k in use})

    merged = bank.merge(direct_sub, on="bank_id", how="left")
    merged["delta_N_total_vs_direct"] = merged["winning_subproblem_N_total"] - merged["direct_qubo_N_total"]
    merged["delta_accept_vs_direct"] = merged["chainaware_accepted_rate"] - merged["direct_accept"]
    merged["delta_reduced_vs_direct"] = merged["chainaware_reduced_pass_rate"] - merged["direct_reduced"]
    merged["delta_unsat_vs_direct"] = merged["chainaware_full_unsat_rate"] - merged["direct_unsat"]

    out = merged.sort_values("bank_id")
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    summary = {
        "rows": int(len(out)),
        "mean_delta_accept_vs_direct": float(out["delta_accept_vs_direct"].mean()) if len(out) else 0.0,
        "mean_delta_reduced_vs_direct": float(out["delta_reduced_vs_direct"].mean()) if len(out) else 0.0,
        "mean_delta_unsat_vs_direct": float(out["delta_unsat_vs_direct"].mean()) if len(out) else 0.0,
        "mean_delta_N_total_vs_direct": float(out["delta_N_total_vs_direct"].mean()) if len(out) else 0.0,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out


def _main() -> None:
    p = argparse.ArgumentParser(description="c=1 chain-aware branch analysis")
    p.add_argument("--per-bank-csv", required=True)
    p.add_argument("--direct-qpu-csv", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    build_chain_aware_c1_branch_analysis(
        per_bank_csv=args.per_bank_csv,
        direct_qpu_csv=args.direct_qpu_csv,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    _main()
