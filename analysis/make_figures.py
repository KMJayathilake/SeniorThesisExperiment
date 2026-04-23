"""Generate thesis figures from runner CSV output."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def make_figures(csv_path: str, output_dir: str) -> None:
    """Create core thesis figures from one experiment CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    # Figure 1: BP fixed fraction vs noise e.
    if {"noise_e", "bp_fraction_fixed"}.issubset(df.columns):
        grouped = (
            df.groupby("noise_e", as_index=False)["bp_fraction_fixed"]
            .mean()
            .sort_values("noise_e")
        )
        _line_plot(
            x=grouped["noise_e"],
            y=grouped["bp_fraction_fixed"],
            xlabel="noise e",
            ylabel="mean |F| / n",
            title="BP Fixed Fraction vs Noise",
            output_path=out / "fig_bp_fixed_fraction_vs_noise.png",
        )

    # Figure 2: residual size r vs tau.
    if {"bp_tau", "r"}.issubset(df.columns):
        grouped = df.groupby("bp_tau", as_index=False)["r"].mean().sort_values("bp_tau")
        _line_plot(
            x=grouped["bp_tau"],
            y=grouped["r"],
            xlabel="tau",
            ylabel="mean residual size r",
            title="Residual Size vs Tau",
            output_path=out / "fig_residual_size_vs_tau.png",
        )

    # Figure 3 (bridge): r vs total QUBO size N.
    if {"r", "qubo_N_total"}.issubset(df.columns):
        _scatter_plot(
            x=df["r"],
            y=df["qubo_N_total"],
            xlabel="residual size r",
            ylabel="total QUBO variables N_total",
            title="Bridge: Residual Size vs QUBO Size",
            output_path=out / "fig_bridge_r_vs_qubo_size.png",
        )

    # Figure 4: verification pass rates by solver.
    required = {
        "solver_name",
        "accepted",
        "reduced_verify_pass",
        "encoding_verify_pass",
    }
    if required.issubset(df.columns):
        metrics = (
            df.groupby("solver_name", as_index=False)[
                ["accepted", "reduced_verify_pass", "encoding_verify_pass"]
            ]
            .mean()
            .melt(id_vars="solver_name", var_name="metric", value_name="rate")
        )
        _grouped_bar(
            data=metrics,
            category_col="solver_name",
            series_col="metric",
            value_col="rate",
            xlabel="solver",
            ylabel="mean pass rate",
            title="Verification Pass Rates by Solver",
            output_path=out / "fig_solver_verification_pass_rates.png",
        )


def _line_plot(x, y, xlabel: str, ylabel: str, title: str, output_path: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(x, y, marker="o")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _scatter_plot(x, y, xlabel: str, ylabel: str, title: str, output_path: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.scatter(x, y, alpha=0.65)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _grouped_bar(
    data: pd.DataFrame,
    category_col: str,
    series_col: str,
    value_col: str,
    xlabel: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    categories = sorted(data[category_col].unique().tolist())
    series = sorted(data[series_col].unique().tolist())
    pivot = data.pivot(index=category_col, columns=series_col, values=value_col).reindex(categories)

    x = range(len(categories))
    width = 0.8 / max(1, len(series))
    plt.figure(figsize=(8, 4))
    for i, s in enumerate(series):
        vals = pivot[s].fillna(0.0).tolist()
        offset = (i - (len(series) - 1) / 2.0) * width
        plt.bar([xi + offset for xi in x], vals, width=width, label=s)
    plt.xticks(list(x), categories)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(0.0, 1.0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis figures from runner CSV")
    parser.add_argument("--csv", required=True, help="Input CSV path")
    parser.add_argument("--out", required=True, help="Output directory for figures")
    args = parser.parse_args()
    make_figures(csv_path=args.csv, output_dir=args.out)


if __name__ == "__main__":
    _main()

