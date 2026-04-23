"""Generate final thesis figures for chain-aware + hybrid postprocessed comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def make_final_plots(
    *,
    hybrid_summary_csv: str,
    chainaware_cost_csv: str,
    out_dir: str,
) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    h = pd.read_csv(hybrid_summary_csv)
    c = pd.read_csv(chainaware_cost_csv)

    # Unified comparison frame: direct + chain-aware modes + hybrid
    cmap = {
        "direct_qpu": "direct_qpu",
        "chain_aware_c1": "chain_aware_c1_post",
        "chain_aware_c2": "chain_aware_c2_post",
        "chain_aware_greedy": "chain_aware_greedy_post",
    }
    c = c[c["mode"].isin(cmap.keys())].copy()
    c["mode"] = c["mode"].map(cmap)
    c = c.rename(
        columns={
            "mean_qpu_submissions": "mean_submissions_per_bank",
            "mean_qpu_runtime_sec": "mean_runtime_sec_per_bank",
        }
    )
    keep = [
        "mode",
        "mean_accepted",
        "mean_reduced_pass",
        "mean_full_unsat",
        "mean_hamming",
        "mean_submissions_per_bank",
        "mean_runtime_sec_per_bank",
    ]
    merged = pd.concat([c[keep], h[keep]], ignore_index=True).drop_duplicates(subset=["mode"], keep="last")

    order = [
        "direct_qpu",
        "chain_aware_c1_post",
        "chain_aware_greedy_post",
        "chain_aware_c2_post",
        "hybrid",
    ]
    merged["mode"] = pd.Categorical(merged["mode"], categories=order, ordered=True)
    merged = merged.sort_values("mode").reset_index(drop=True)

    # 1) Quality metrics grouped bar.
    fig1 = out / "fig_final_quality_metrics_by_mode.png"
    _plot_quality_bars(merged, fig1)
    created.append(str(fig1))

    # 2) Cost metrics grouped bar.
    fig2 = out / "fig_final_cost_metrics_by_mode.png"
    _plot_cost_bars(merged, fig2)
    created.append(str(fig2))

    # 3) Quality vs runtime frontier scatter.
    fig3 = out / "fig_final_quality_vs_runtime_frontier.png"
    _plot_frontier(merged, fig3)
    created.append(str(fig3))

    return created


def _plot_quality_bars(df: pd.DataFrame, out_path: Path) -> None:
    labels = df["mode"].astype(str).tolist()
    x = list(range(len(labels)))
    width = 0.24
    accepted = pd.to_numeric(df["mean_accepted"], errors="coerce").fillna(0.0).tolist()
    reduced = pd.to_numeric(df["mean_reduced_pass"], errors="coerce").fillna(0.0).tolist()
    one_minus_unsat = (1.0 - pd.to_numeric(df["mean_full_unsat"], errors="coerce").fillna(1.0)).tolist()

    plt.figure(figsize=(10.5, 4.8))
    plt.bar([i - width for i in x], accepted, width=width, label="mean accepted")
    plt.bar(x, reduced, width=width, label="mean reduced pass")
    plt.bar([i + width for i in x], one_minus_unsat, width=width, label="1 - mean full unsat")
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylim(0.0, 1.05)
    plt.ylabel("Rate")
    plt.title("Final Quality Metrics by Mode (postprocessed)")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_cost_bars(df: pd.DataFrame, out_path: Path) -> None:
    labels = df["mode"].astype(str).tolist()
    x = list(range(len(labels)))
    width = 0.35
    subs = pd.to_numeric(df["mean_submissions_per_bank"], errors="coerce").fillna(0.0).tolist()
    runtime = pd.to_numeric(df["mean_runtime_sec_per_bank"], errors="coerce").fillna(0.0).tolist()

    fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
    ax1.bar([i - width / 2 for i in x], subs, width=width, label="submissions/bank")
    ax1.set_ylabel("Mean submissions per bank")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.grid(axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.bar([i + width / 2 for i in x], runtime, width=width, color="#ff7f0e", label="runtime s/bank")
    ax2.set_ylabel("Mean runtime (s) per bank")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
    plt.title("Final Cost Metrics by Mode (postprocessed)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_frontier(df: pd.DataFrame, out_path: Path) -> None:
    runtime = pd.to_numeric(df["mean_runtime_sec_per_bank"], errors="coerce").fillna(0.0).to_numpy()
    accepted = pd.to_numeric(df["mean_accepted"], errors="coerce").fillna(0.0).to_numpy()
    reduced = pd.to_numeric(df["mean_reduced_pass"], errors="coerce").fillna(0.0).to_numpy()
    unsat = pd.to_numeric(df["mean_full_unsat"], errors="coerce").fillna(1.0).to_numpy()
    quality = accepted + reduced + (1.0 - unsat)

    plt.figure(figsize=(7.8, 5.2))
    plt.scatter(runtime, quality, s=70)
    for xi, yi, lbl in zip(runtime.tolist(), quality.tolist(), df["mode"].astype(str).tolist()):
        plt.annotate(lbl, (xi, yi), xytext=(5, 5), textcoords="offset points", fontsize=8)
    plt.xlabel("Mean runtime per bank (s)")
    plt.ylabel("Composite quality = accepted + reduced + (1-unsat)")
    plt.title("Quality vs Runtime Frontier (postprocessed)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _main() -> None:
    p = argparse.ArgumentParser(description="Final chain-aware/hybrid comparison plots")
    p.add_argument("--hybrid-summary-csv", required=True)
    p.add_argument("--chainaware-cost-csv", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    make_final_plots(
        hybrid_summary_csv=args.hybrid_summary_csv,
        chainaware_cost_csv=args.chainaware_cost_csv,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    _main()
