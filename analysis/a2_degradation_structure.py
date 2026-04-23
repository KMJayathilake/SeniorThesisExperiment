"""Analyze structure-vs-degradation behavior in A2 near-oracle results."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


STRUCTURE_COLS = [
    "r",
    "m_prime",
    "avg_residual_weight",
    "qubo_Achain",
    "qubo_Axor",
    "qubo_Aenc",
    "qubo_N_total",
]

OUTCOME_COLS = [
    "accepted",
    "reduced_verify_pass",
    "full_syndrome_unsat_rate",
]


def analyze_a2_degradation_structure(
    *,
    sweep_csv: str,
    bank_csv: str,
    output_dir: str,
    lambda_check: float,
    mu_xor: float,
    mu_enc: float,
    gamma_bias: float,
    llr_clip: float,
) -> None:
    """Build structure/degradation analysis artifacts for A2 near-oracle."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sweep = pd.read_csv(sweep_csv)
    bank = pd.read_csv(bank_csv)

    promoted = sweep[
        (sweep["lambda_check"] == float(lambda_check))
        & (sweep["mu_xor"] == float(mu_xor))
        & (sweep["mu_enc"] == float(mu_enc))
        & (sweep["gamma_bias"] == float(gamma_bias))
        & (sweep["llr_clip"] == float(llr_clip))
    ].copy()

    promoted_path = out_dir / "a2_promoted_setting_rows.csv"
    promoted.to_csv(promoted_path, index=False)

    # Bank-level aggregation for promoted setting.
    by_bank = (
        promoted.groupby("bank_id", as_index=False)
        .agg(
            accepted_rate=("accepted", "mean"),
            reduced_pass_rate=("reduced_verify_pass", "mean"),
            mean_full_unsat_rate=("full_syndrome_unsat_rate", "mean"),
            median_hamming_to_x_true=("hamming_to_x_true", "median"),
            sample_count=("run_id", "count"),
        )
        .sort_values(["accepted_rate", "reduced_pass_rate", "mean_full_unsat_rate"], ascending=[False, False, True])
    )
    merged = by_bank.merge(
        bank[["bank_id", *STRUCTURE_COLS]],
        on="bank_id",
        how="left",
    )
    merged_path = out_dir / "a2_structure_by_bank.csv"
    merged.to_csv(merged_path, index=False)

    # Correlation report (Pearson) between structure and outcomes.
    corr_rows: list[dict[str, object]] = []
    for feature in STRUCTURE_COLS:
        if feature not in merged.columns:
            continue
        for outcome in ["accepted_rate", "reduced_pass_rate", "mean_full_unsat_rate"]:
            if outcome not in merged.columns:
                continue
            pair = merged[[feature, outcome]].dropna()
            if len(pair) < 2 or float(pair[feature].std()) == 0.0 or float(pair[outcome].std()) == 0.0:
                corr_value = float("nan")
            else:
                corr_value = float(pair[feature].corr(pair[outcome]))
            corr_rows.append(
                {
                    "feature": feature,
                    "outcome": outcome,
                    "pearson_corr": corr_value,
                    "sample_count": int(len(pair)),
                }
            )
    corr_df = pd.DataFrame(corr_rows).sort_values(["outcome", "pearson_corr"], ascending=[True, False])
    corr_path = out_dir / "a2_feature_correlation.csv"
    corr_df.to_csv(corr_path, index=False)

    # Global setting ranking for current A2 run.
    setting_rank = (
        sweep.groupby(["lambda_check", "mu_xor", "mu_enc", "gamma_bias", "llr_clip"], as_index=False)
        .agg(
            accepted_rate=("accepted", "mean"),
            reduced_pass_rate=("reduced_verify_pass", "mean"),
            mean_full_unsat_rate=("full_syndrome_unsat_rate", "mean"),
            median_hamming_to_x_true=("hamming_to_x_true", "median"),
            mean_solve_time_sec=("solve_time_sec", "mean"),
            sample_count=("run_id", "count"),
        )
        .sort_values(
            ["accepted_rate", "reduced_pass_rate", "mean_full_unsat_rate", "median_hamming_to_x_true"],
            ascending=[False, False, True, True],
        )
    )
    setting_rank_path = out_dir / "a2_setting_ranking.csv"
    setting_rank.to_csv(setting_rank_path, index=False)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Analyze A2 structure-vs-degradation behavior")
    parser.add_argument("--sweep-csv", required=True)
    parser.add_argument("--bank-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--lambda-check", type=float, default=12.0)
    parser.add_argument("--mu-xor", type=float, default=24.0)
    parser.add_argument("--mu-enc", type=float, default=12.0)
    parser.add_argument("--gamma-bias", type=float, default=0.1)
    parser.add_argument("--llr-clip", type=float, default=6.0)
    args = parser.parse_args()
    analyze_a2_degradation_structure(
        sweep_csv=args.sweep_csv,
        bank_csv=args.bank_csv,
        output_dir=args.out_dir,
        lambda_check=float(args.lambda_check),
        mu_xor=float(args.mu_xor),
        mu_enc=float(args.mu_enc),
        gamma_bias=float(args.gamma_bias),
        llr_clip=float(args.llr_clip),
    )


if __name__ == "__main__":
    _main()

