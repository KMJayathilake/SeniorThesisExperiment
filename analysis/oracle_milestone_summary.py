"""Create compact oracle milestone comparison summary (easy/mixed/hard/A2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_oracle_milestone_summary(
    *,
    easy_bank_csv: str,
    easy_sweep_csv: str,
    easy_agreement_json: str,
    mixed_bank_csv: str,
    mixed_sweep_csv: str,
    mixed_agreement_json: str,
    hard_bank_csv: str | None = None,
    hard_sweep_csv: str | None = None,
    hard_agreement_json: str | None = None,
    near_bank_csv: str | None = None,
    near_sweep_csv: str | None = None,
    near_agreement_json: str | None = None,
    output_csv: str,
) -> pd.DataFrame:
    rows = [
        _one_tier_row(
            tier="A1_easy",
            bank_csv=easy_bank_csv,
            sweep_csv=easy_sweep_csv,
            agreement_json=easy_agreement_json,
        ),
        _one_tier_row(
            tier="A1_mixed",
            bank_csv=mixed_bank_csv,
            sweep_csv=mixed_sweep_csv,
            agreement_json=mixed_agreement_json,
        ),
    ]
    if hard_bank_csv and hard_sweep_csv and hard_agreement_json:
        rows.append(
            _one_tier_row(
                tier="A1_hard_small",
                bank_csv=hard_bank_csv,
                sweep_csv=hard_sweep_csv,
                agreement_json=hard_agreement_json,
            )
        )
    if near_bank_csv and near_sweep_csv and near_agreement_json:
        rows.append(
            _one_tier_row(
                tier="A2_near_oracle",
                bank_csv=near_bank_csv,
                sweep_csv=near_sweep_csv,
                agreement_json=near_agreement_json,
            )
        )
    out = pd.DataFrame(rows)
    out = _annotate_first_degradation_tiers(out)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def _one_tier_row(*, tier: str, bank_csv: str, sweep_csv: str, agreement_json: str) -> dict[str, Any]:
    bank = pd.read_csv(bank_csv)
    sweep = pd.read_csv(sweep_csv)
    agreement = json.loads(Path(agreement_json).read_text(encoding="utf-8"))
    first_disagreement_count = _solver_disagreement_count(sweep)
    accepted_series = sweep["accepted"] if "accepted" in sweep.columns else pd.Series([True] * len(sweep))
    reduced_series = (
        sweep["reduced_verify_pass"]
        if "reduced_verify_pass" in sweep.columns
        else pd.Series([True] * len(sweep))
    )
    unsat_series = (
        sweep["full_syndrome_unsat_count"]
        if "full_syndrome_unsat_count" in sweep.columns
        else pd.Series([0] * len(sweep))
    )
    first_nonzero_violation_count = int(
        (
            (~accepted_series.astype(bool))
            | (~reduced_series.astype(bool))
            | (unsat_series > 0)
        ).sum()
    )
    return {
        "tier": tier,
        "bank_size": int(len(bank)),
        "bank_qubo_n_min": int(bank["qubo_N_total"].min()) if len(bank) else 0,
        "bank_qubo_n_median": float(bank["qubo_N_total"].median()) if len(bank) else 0.0,
        "bank_qubo_n_max": int(bank["qubo_N_total"].max()) if len(bank) else 0,
        "rows_exhaustive": int((sweep["solver_name"] == "exhaustive").sum()),
        "rows_sa": int((sweep["solver_name"] == "simulated_annealing").sum()),
        "overlap_count": int(agreement.get("overlap_count", 0)),
        "acceptance_agreement_rate": float(agreement.get("acceptance_agreement_rate", 0.0)),
        "reduced_verify_agreement_rate": float(agreement.get("reduced_verify_agreement_rate", 0.0)),
        "median_abs_hamming_gap": float(agreement.get("median_abs_hamming_gap", 0.0)),
        "first_disagreement_count": first_disagreement_count,
        "first_nonzero_violation_count": first_nonzero_violation_count,
        "accepted_rate_exhaustive": float(
            sweep.loc[sweep["solver_name"] == "exhaustive", "accepted"].mean()
        ),
        "accepted_rate_sa": float(
            sweep.loc[sweep["solver_name"] == "simulated_annealing", "accepted"].mean()
        ),
        "full_unsat_rate_exhaustive": float(
            sweep.loc[sweep["solver_name"] == "exhaustive", "full_syndrome_unsat_rate"].mean()
        ),
        "full_unsat_rate_sa": float(
            sweep.loc[sweep["solver_name"] == "simulated_annealing", "full_syndrome_unsat_rate"].mean()
        ),
    }


def _solver_disagreement_count(sweep: pd.DataFrame) -> int:
    key_cols = ["bank_id", "lambda_check", "mu_xor", "mu_enc", "gamma_bias", "llr_clip"]
    required = set(key_cols + ["accepted", "reduced_verify_pass", "solver_name"])
    if not required.issubset(sweep.columns):
        return 0
    ex = sweep[sweep["solver_name"] == "exhaustive"][
        key_cols + ["accepted", "reduced_verify_pass"]
    ].copy()
    sa = sweep[sweep["solver_name"] == "simulated_annealing"][
        key_cols + ["accepted", "reduced_verify_pass"]
    ].copy()
    if ex.empty or sa.empty:
        return 0
    merged = ex.merge(sa, on=key_cols, how="inner", suffixes=("_ex", "_sa"))
    if merged.empty:
        return 0
    disagree = (
        (merged["accepted_ex"] != merged["accepted_sa"])
        | (merged["reduced_verify_pass_ex"] != merged["reduced_verify_pass_sa"])
    )
    return int(disagree.sum())


def _annotate_first_degradation_tiers(df: pd.DataFrame) -> pd.DataFrame:
    tier_order = ["A1_easy", "A1_mixed", "A1_hard_small", "A2_near_oracle"]
    ordered = [t for t in tier_order if t in set(df["tier"].tolist())]
    view = df.set_index("tier").loc[ordered]

    nonperfect_agreement = view[
        (view["overlap_count"] > 0)
        & (
            (view["acceptance_agreement_rate"] < 1.0)
            | (view["reduced_verify_agreement_rate"] < 1.0)
        )
    ]
    nonzero_violation = view[view["first_nonzero_violation_count"] > 0]
    acceptance_drop = view[
        (view["accepted_rate_exhaustive"] < 1.0) | (view["accepted_rate_sa"] < 1.0)
    ]
    solver_divergence = view[
        (view["overlap_count"] > 0)
        & (
            (view["acceptance_agreement_rate"] < 1.0)
            | (view["reduced_verify_agreement_rate"] < 1.0)
            | (view["first_disagreement_count"] > 0)
        )
    ]
    shared_degradation = view[view["first_nonzero_violation_count"] > 0]

    first_nonperfect = nonperfect_agreement.index[0] if len(nonperfect_agreement) else "none"
    first_violation = nonzero_violation.index[0] if len(nonzero_violation) else "none"
    first_drop = acceptance_drop.index[0] if len(acceptance_drop) else "none"
    first_solver_divergence = solver_divergence.index[0] if len(solver_divergence) else "none"
    first_shared_degradation = shared_degradation.index[0] if len(shared_degradation) else "none"

    out = view.reset_index()
    out["first_tier_with_nonperfect_agreement"] = first_nonperfect
    out["first_tier_with_nonzero_violation"] = first_violation
    out["first_tier_with_acceptance_drop"] = first_drop
    out["first_tier_with_solver_divergence"] = first_solver_divergence
    out["first_tier_with_shared_degradation"] = first_shared_degradation
    return out


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build oracle milestone summary (easy/mixed/hard/A2)")
    parser.add_argument("--easy-bank-csv", required=True)
    parser.add_argument("--easy-sweep-csv", required=True)
    parser.add_argument("--easy-agreement-json", required=True)
    parser.add_argument("--mixed-bank-csv", required=True)
    parser.add_argument("--mixed-sweep-csv", required=True)
    parser.add_argument("--mixed-agreement-json", required=True)
    parser.add_argument("--hard-bank-csv", required=False)
    parser.add_argument("--hard-sweep-csv", required=False)
    parser.add_argument("--hard-agreement-json", required=False)
    parser.add_argument("--near-bank-csv", required=False)
    parser.add_argument("--near-sweep-csv", required=False)
    parser.add_argument("--near-agreement-json", required=False)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()
    build_oracle_milestone_summary(
        easy_bank_csv=args.easy_bank_csv,
        easy_sweep_csv=args.easy_sweep_csv,
        easy_agreement_json=args.easy_agreement_json,
        mixed_bank_csv=args.mixed_bank_csv,
        mixed_sweep_csv=args.mixed_sweep_csv,
        mixed_agreement_json=args.mixed_agreement_json,
        hard_bank_csv=args.hard_bank_csv,
        hard_sweep_csv=args.hard_sweep_csv,
        hard_agreement_json=args.hard_agreement_json,
        near_bank_csv=args.near_bank_csv,
        near_sweep_csv=args.near_sweep_csv,
        near_agreement_json=args.near_agreement_json,
        output_csv=args.out_csv,
    )


if __name__ == "__main__":
    _main()

