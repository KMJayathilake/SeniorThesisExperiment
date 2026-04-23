from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
TABLES_OUT = RESULTS / "tables" / "thesis_ch3_ch6"
FIG_OUT = RESULTS / "figures" / "thesis_ch3_ch6"
DOC_OUT = ROOT / "docs" / "CH3_CH6_DATA_PLOTS_TABLES.md"


SITUATION_ORDER = [
    "A1_easy",
    "A1_mixed",
    "A1_hard_small",
    "A2_near_oracle",
    "A2_overlap_slice",
    "Practical_promoted",
]

TECHNIQUE_ORDER = [
    "direct_qpu",
    "chain_aware_c1",
    "chain_aware_greedy",
    "chain_aware_c2",
    "hybrid",
    "local_sa",
]


def ensure_dirs() -> None:
    TABLES_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)


def load_normalized_long() -> pd.DataFrame:
    path = RESULTS / "analysis" / "all_techniques_all_situations" / "normalized_metrics_long.csv"
    return pd.read_csv(path)


def build_practical_table(df_long: pd.DataFrame) -> pd.DataFrame:
    df = df_long[
        (df_long["situation"] == "Practical_promoted")
        & (df_long["technique"].isin(TECHNIQUE_ORDER))
        & (df_long["metric"].isin(["accepted_rate", "reduced_pass_rate", "full_unsat_rate", "runtime_sec_per_bank", "submissions_per_bank"]))
    ].copy()

    table = (
        df.pivot_table(index="technique", columns="metric", values="value", aggfunc="mean")
        .reindex(TECHNIQUE_ORDER)
        .reset_index()
    )
    table["composite_quality"] = (
        table["accepted_rate"] + table["reduced_pass_rate"] - table["full_unsat_rate"]
    )
    return table


def build_tier_acceptance_table(df_long: pd.DataFrame) -> pd.DataFrame:
    df = df_long[
        (df_long["metric"] == "accepted_rate")
        & (df_long["technique"].isin(["direct_qpu", "chain_aware_c2", "hybrid", "local_sa", "oracle_exhaustive"]))
        & (df_long["situation"].isin(SITUATION_ORDER))
    ][["situation", "technique", "value"]].copy()
    df["situation"] = pd.Categorical(df["situation"], categories=SITUATION_ORDER, ordered=True)
    return df.sort_values(["situation", "technique"])


def save_tables(practical: pd.DataFrame, tier_accept: pd.DataFrame) -> None:
    practical.to_csv(TABLES_OUT / "table_ch4_practical_method_comparison.csv", index=False)
    tier_accept.to_csv(TABLES_OUT / "table_ch4_tier_acceptance_timeline.csv", index=False)

    oracle_src = RESULTS / "csv" / "oracle_milestone_summary_easy_mixed_hard_a2.csv"
    oracle = pd.read_csv(oracle_src)
    oracle.to_csv(TABLES_OUT / "table_ch4_oracle_milestone_summary.csv", index=False)

    rank_src = RESULTS / "csv" / "a2_near_oracle_setting_ranking.csv"
    rank = pd.read_csv(rank_src)
    rank.to_csv(TABLES_OUT / "table_ch3_setting_ranking.csv", index=False)


def fig_practical_quality_metrics(practical: pd.DataFrame) -> str:
    disp = practical.copy()
    disp["validity_rate"] = 1.0 - disp["full_unsat_rate"]
    metrics = ["accepted_rate", "reduced_pass_rate", "validity_rate"]
    x = range(len(disp))
    width = 0.25

    plt.figure(figsize=(11, 6))
    for i, metric in enumerate(metrics):
        plt.bar([xi + (i - 1) * width for xi in x], disp[metric], width=width, label=metric)
    plt.xticks(list(x), disp["technique"], rotation=20)
    plt.ylim(0, 1.05)
    plt.ylabel("Rate")
    plt.title("Practical Promoted: Quality Metrics by Method")
    plt.legend()
    plt.tight_layout()

    out_name = "fig_ch4_practical_quality_metrics.png"
    plt.savefig(FIG_OUT / out_name, dpi=220)
    plt.close()
    return out_name


def fig_quality_runtime_frontier(practical: pd.DataFrame) -> str:
    plt.figure(figsize=(10, 6))
    plt.scatter(
        practical["runtime_sec_per_bank"],
        practical["composite_quality"],
        s=110,
    )
    for _, row in practical.iterrows():
        plt.annotate(
            row["technique"],
            (row["runtime_sec_per_bank"], row["composite_quality"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    plt.xlabel("Runtime per bank (s)")
    plt.ylabel("Composite verified quality (accepted + reduced - unsat)")
    plt.title("Practical Promoted: Quality vs Runtime Frontier")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out_name = "fig_ch4_quality_runtime_frontier.png"
    plt.savefig(FIG_OUT / out_name, dpi=220)
    plt.close()
    return out_name


def fig_tier_degradation(tier_accept: pd.DataFrame) -> str:
    plt.figure(figsize=(11, 6))
    for technique in tier_accept["technique"].unique():
        subset = tier_accept[tier_accept["technique"] == technique].sort_values("situation")
        plt.plot(subset["situation"], subset["value"], marker="o", label=technique)

    plt.ylim(0, 1.05)
    plt.ylabel("Accepted rate")
    plt.title("Accepted-Rate Degradation Timeline Across Tiers")
    plt.xticks(rotation=20)
    plt.grid(alpha=0.3)
    plt.legend(ncol=2)
    plt.tight_layout()

    out_name = "fig_ch4_tier_degradation_timeline.png"
    plt.savefig(FIG_OUT / out_name, dpi=220)
    plt.close()
    return out_name


def fig_setting_tradeoff() -> str:
    rank = pd.read_csv(RESULTS / "csv" / "a2_near_oracle_setting_ranking.csv")
    plt.figure(figsize=(10, 6))
    plt.scatter(rank["mean_solve_time"], rank["mean_full_unsat_rate"], s=90)
    for _, row in rank.head(3).iterrows():
        label = f"({int(row['lambda_check'])},{int(row['mu_xor'])},{int(row['mu_enc'])},{row['gamma_bias']:.1f},{int(row['llr_clip'])})"
        plt.annotate(label, (row["mean_solve_time"], row["mean_full_unsat_rate"]), textcoords="offset points", xytext=(5, 4), fontsize=8)

    plt.xlabel("Mean solve time (s)")
    plt.ylabel("Mean full unsat rate")
    plt.title("A2 Near-Oracle Setting Ranking Tradeoff")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out_name = "fig_ch3_setting_tradeoff.png"
    plt.savefig(FIG_OUT / out_name, dpi=220)
    plt.close()
    return out_name


def write_markdown(practical: pd.DataFrame, fig_names: list[str]) -> None:
    top3 = practical.sort_values("composite_quality", ascending=False).head(3).copy()
    top3["runtime_sec_per_bank"] = top3["runtime_sec_per_bank"].round(4)
    top3["composite_quality"] = top3["composite_quality"].round(6)

    lines = [
        "# Chapter 3-6 Data, Tables, and Plots",
        "",
        "This pack adds thesis-ready quantitative artifacts for Chapters 3-6, generated directly from frozen result CSV files in `experiments/results/`.",
        "",
        "## Added Tables",
        "",
        "- `experiments/results/tables/thesis_ch3_ch6/table_ch3_setting_ranking.csv`",
        "- `experiments/results/tables/thesis_ch3_ch6/table_ch4_oracle_milestone_summary.csv`",
        "- `experiments/results/tables/thesis_ch3_ch6/table_ch4_practical_method_comparison.csv`",
        "- `experiments/results/tables/thesis_ch3_ch6/table_ch4_tier_acceptance_timeline.csv`",
        "",
        "## Added Figures",
        "",
    ]
    lines.extend([f"- `experiments/results/figures/thesis_ch3_ch6/{name}`" for name in fig_names])
    lines.extend(
        [
            "",
            "## Chapter Integration Guide",
            "",
            "### Chapter 3 (Methodology)",
            "- Use `table_ch3_setting_ranking.csv` to justify promoted default and fallback settings.",
            "- Use `fig_ch3_setting_tradeoff.png` to show the runtime/unsat tradeoff among candidate settings.",
            "",
            "### Chapter 4 (Results)",
            "- Use `table_ch4_oracle_milestone_summary.csv` for A1/A2 transition evidence.",
            "- Use `table_ch4_practical_method_comparison.csv` and `fig_ch4_practical_quality_metrics.png` for practical-family method comparison.",
            "- Use `fig_ch4_tier_degradation_timeline.png` for difficulty progression narrative.",
            "- Use `fig_ch4_quality_runtime_frontier.png` for quality-runtime operating frontier.",
            "",
            "### Chapter 5 (Discussion)",
            "- Interpret the frontier and tier timeline together to discuss quality-cost roles (baseline, branch variants, fallback).",
            "",
            "### Chapter 6 (Conclusion)",
            "- Summarize with top composite methods and their runtime implications.",
            "",
            "## Top-3 Methods on Practical Promoted (by composite quality)",
            "",
            top3.to_markdown(index=False),
            "",
        ]
    )

    DOC_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df_long = load_normalized_long()

    practical = build_practical_table(df_long)
    tier_accept = build_tier_acceptance_table(df_long)
    save_tables(practical, tier_accept)

    figs = [
        fig_practical_quality_metrics(practical),
        fig_quality_runtime_frontier(practical),
        fig_tier_degradation(tier_accept),
        fig_setting_tradeoff(),
    ]

    write_markdown(practical, figs)
    print("Generated Chapter 3-6 artifacts:")
    print(f"- Tables: {TABLES_OUT}")
    print(f"- Figures: {FIG_OUT}")
    print(f"- Guide: {DOC_OUT}")


if __name__ == "__main__":
    main()
