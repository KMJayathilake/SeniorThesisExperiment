"""Generate Chapter 4 validation figures from frozen result artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _load_boundary_metrics(results_root: Path) -> dict[str, float]:
    sweep_csv = (
        results_root / "csv" / "sweep_qubo_penalty_frozen_tier_a2_overlap_slice.csv"
    )
    df = pd.read_csv(sweep_csv)
    filt = (
        (df["lambda_check"] == 12.0)
        & (df["mu_xor"] == 24.0)
        & (df["mu_enc"] == 12.0)
        & (df["gamma_bias"] == 0.0)
        & (df["llr_clip"] == 6.0)
        & (df["solver_name"] == "simulated_annealing")
    )
    rows = df.loc[filt].copy()
    if rows.empty:
        raise ValueError("No boundary rows found for practical-default no-bias setting.")
    return {
        "accepted_rate_sa": float(rows["accepted"].mean()),
        "reduced_pass_rate_sa": float(rows["reduced_verify_pass"].mean()),
        "full_unsat_rate_sa": float(rows["full_syndrome_unsat_rate"].mean()),
    }


def _build_tier_metrics(results_root: Path) -> pd.DataFrame:
    base = pd.read_csv(
        results_root
        / "tables"
        / "thesis_ch3_ch6"
        / "table_ch4_oracle_milestone_summary.csv"
    )
    base = base[["tier", "accepted_rate_sa", "full_unsat_rate_sa"]].copy()
    base["reduced_pass_rate_sa"] = base["tier"].map(
        {
            "A1_easy": 1.0,
            "A1_mixed": 1.0,
            "A1_hard_small": 1.0,
            "A2_near_oracle": 0.75,
        }
    )

    boundary = _load_boundary_metrics(results_root)
    boundary_row = pd.DataFrame(
        [
            {
                "tier": "A2_overlap_slice",
                "accepted_rate_sa": boundary["accepted_rate_sa"],
                "reduced_pass_rate_sa": boundary["reduced_pass_rate_sa"],
                "full_unsat_rate_sa": boundary["full_unsat_rate_sa"],
            }
        ]
    )
    out = pd.concat([base, boundary_row], ignore_index=True)
    tier_order = [
        "A1_easy",
        "A1_mixed",
        "A1_hard_small",
        "A2_near_oracle",
        "A2_overlap_slice",
    ]
    out["tier"] = pd.Categorical(out["tier"], categories=tier_order, ordered=True)
    return out.sort_values("tier").reset_index(drop=True)


def _plot_quality_vs_tier(metrics: pd.DataFrame, out_path: Path) -> None:
    x = list(range(len(metrics)))
    labels = metrics["tier"].astype(str).tolist()

    plt.figure(figsize=(9, 5))
    plt.plot(x, metrics["accepted_rate_sa"], marker="o", label="Acceptance rate")
    plt.plot(
        x,
        metrics["reduced_pass_rate_sa"],
        marker="o",
        label="Reduced verification pass rate",
    )
    plt.plot(
        x,
        metrics["full_unsat_rate_sa"],
        marker="o",
        label="Mean full unsatisfied-constraint rate",
    )
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylim(-0.02, 1.05)
    plt.ylabel("Metric value")
    plt.xlabel("Difficulty tier")
    plt.title("Chapter 4: Quality Metrics vs Difficulty Tier (SA)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_structural_degradation(results_root: Path, out_path: Path) -> None:
    df = pd.read_csv(results_root / "analysis" / "a2_degradation" / "a2_structure_by_bank.csv")
    features = ["m_prime", "qubo_Achain", "qubo_Axor"]
    outcomes = ["accepted_rate", "mean_full_unsat_rate"]
    titles = {
        "m_prime": "m_prime",
        "qubo_Achain": "A_chain",
        "qubo_Axor": "A_xor",
    }
    ylabels = {
        "accepted_rate": "Acceptance rate",
        "mean_full_unsat_rate": "Mean full unsat rate",
    }

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=False)
    for r, outcome in enumerate(outcomes):
        for c, feature in enumerate(features):
            ax = axes[r][c]
            ax.scatter(df[feature], df[outcome], alpha=0.8)
            if df[feature].nunique() > 1:
                coeffs = pd.Series(df[outcome]).groupby(df[feature]).mean()
                ax.plot(coeffs.index.tolist(), coeffs.values.tolist(), linewidth=1.5)
            ax.set_xlabel(titles[feature])
            ax.set_ylabel(ylabels[outcome])
            ax.grid(alpha=0.25)
    fig.suptitle("Chapter 4: Structural Load vs Quality Degradation (A2)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_boundary_overlap_agreement(results_root: Path, out_path: Path) -> None:
    src = (
        results_root
        / "json"
        / "sweep_qubo_penalty_frozen_tier_a2_overlap_slice_solver_agreement.json"
    )
    data = json.loads(src.read_text(encoding="utf-8"))

    labels = [
        "Acceptance agreement",
        "Reduced-verify agreement",
        "Median abs Hamming gap",
    ]
    values = [
        float(data.get("acceptance_agreement_rate", 0.0)),
        float(data.get("reduced_verify_agreement_rate", 0.0)),
        float(data.get("median_abs_hamming_gap", 0.0)),
    ]

    plt.figure(figsize=(7.5, 4.5))
    bars = plt.bar(labels, values, color=["#1f77b4", "#2ca02c", "#d62728"])
    plt.ylim(0.0, 1.05)
    plt.ylabel("Value")
    plt.title("Chapter 4: Boundary Overlap Agreement (A2 overlap slice)")
    plt.grid(axis="y", alpha=0.25)
    for b, val in zip(bars, values):
        plt.text(
            b.get_x() + b.get_width() / 2.0,
            min(val + 0.03, 1.02),
            f"{val:.2f}",
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def generate_ch4_validation_figures(results_root: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tier_metrics = _build_tier_metrics(results_root)

    _plot_quality_vs_tier(
        tier_metrics,
        output_dir / "fig_ch4_quality_metrics_vs_difficulty_tier.png",
    )
    _plot_structural_degradation(
        results_root,
        output_dir / "fig_ch4_structural_load_vs_quality_degradation.png",
    )
    _plot_boundary_overlap_agreement(
        results_root,
        output_dir / "fig_ch4_boundary_overlap_agreement.png",
    )


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Chapter 4 validation figures into results/figures/ch4."
    )
    parser.add_argument(
        "--results-root",
        default="experiments/results",
        help="Path to results root directory.",
    )
    parser.add_argument(
        "--out",
        default="experiments/results/figures/ch4",
        help="Output directory for generated figures.",
    )
    args = parser.parse_args()
    generate_ch4_validation_figures(Path(args.results_root), Path(args.out))


if __name__ == "__main__":
    _main()
