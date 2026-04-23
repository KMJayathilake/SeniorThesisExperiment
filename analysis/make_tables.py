"""Generate thesis summary tables from runner CSV output."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def make_tables(csv_path: str, output_dir: str) -> None:
    """Create thesis summary tables from one experiment CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    _make_bp_tuning_table(df, out / "table_bp_tuning.csv")
    _make_qubo_size_table(df, out / "table_qubo_size.csv")
    _make_solver_comparison_table(df, out / "table_solver_comparison.csv")


def _make_bp_tuning_table(df: pd.DataFrame, output_path: Path) -> None:
    required = {
        "noise_e",
        "bp_alpha",
        "bp_tau",
        "r",
        "m_prime",
        "solve_time_sec",
        "bp_fraction_fixed",
        "bp_unsat_rate",
    }
    if not required.issubset(df.columns):
        pd.DataFrame().to_csv(output_path, index=False)
        return

    table = (
        df.groupby(["noise_e", "bp_alpha", "bp_tau"], as_index=False)
        .agg(
            median_r=("r", "median"),
            median_m_prime=("m_prime", "median"),
            median_solve_time_sec=("solve_time_sec", "median"),
            mean_bp_fraction_fixed=("bp_fraction_fixed", "mean"),
            mean_bp_unsat_rate=("bp_unsat_rate", "mean"),
        )
        .sort_values(["noise_e", "bp_alpha", "bp_tau"])
    )
    table.to_csv(output_path, index=False)


def _make_qubo_size_table(df: pd.DataFrame, output_path: Path) -> None:
    required = {
        "lambda_check",
        "mu_xor",
        "mu_enc",
        "gamma_bias",
        "r",
        "qubo_Achain",
        "qubo_Axor",
        "qubo_Aenc",
        "qubo_N_total",
    }
    if not required.issubset(df.columns):
        pd.DataFrame().to_csv(output_path, index=False)
        return

    table = (
        df.groupby(["lambda_check", "mu_xor", "mu_enc", "gamma_bias"], as_index=False)
        .agg(
            median_r=("r", "median"),
            median_Achain=("qubo_Achain", "median"),
            median_Axor=("qubo_Axor", "median"),
            median_Aenc=("qubo_Aenc", "median"),
            median_N_total=("qubo_N_total", "median"),
        )
        .sort_values(["lambda_check", "mu_xor", "mu_enc", "gamma_bias"])
    )
    table.to_csv(output_path, index=False)


def _make_solver_comparison_table(df: pd.DataFrame, output_path: Path) -> None:
    required = {
        "solver_name",
        "solve_time_sec",
        "accepted",
        "full_syndrome_unsat_rate",
        "hamming_to_x_true",
    }
    if not required.issubset(df.columns):
        pd.DataFrame().to_csv(output_path, index=False)
        return

    table = (
        df.groupby("solver_name", as_index=False)
        .agg(
            median_runtime_sec=("solve_time_sec", "median"),
            accepted_rate=("accepted", "mean"),
            mean_full_syndrome_unsat_rate=("full_syndrome_unsat_rate", "mean"),
            mean_hamming_to_x_true=("hamming_to_x_true", "mean"),
        )
        .sort_values("solver_name")
    )
    table.to_csv(output_path, index=False)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis summary tables from runner CSV")
    parser.add_argument("--csv", required=True, help="Input CSV path")
    parser.add_argument("--out", required=True, help="Output directory for tables")
    args = parser.parse_args()
    make_tables(csv_path=args.csv, output_dir=args.out)


if __name__ == "__main__":
    _main()

