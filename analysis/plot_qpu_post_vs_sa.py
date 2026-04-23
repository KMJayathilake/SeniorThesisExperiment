"""Plots for postprocessed QPU vs SA comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_qpu_post_vs_sa(*, compare_csv: str, out_dir: str) -> list[str]:
    df = pd.read_csv(compare_csv)
    if df.empty:
        return []

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # Keep a compact, readable label for bank axis.
    df = df.copy()
    df["bank_short"] = (
        df["bank_id"]
        .astype(str)
        .str.replace("a2_practical_default_large-", "", regex=False)
        .str.replace("seed", "s", regex=False)
    )
    df = df.sort_values("bank_short", kind="stable")

    # 1) Per-bank feasible rate: post-QPU mean vs SA acceptance.
    fig1 = out / "fig_qpu_post_vs_sa_bank_feasible_rate.png"
    _grouped_bar_two_series(
        labels=df["bank_short"].tolist(),
        y1=pd.to_numeric(df["qpu_post_mean_feasible_rate"], errors="coerce").fillna(0.0).tolist(),
        y2=pd.to_numeric(df["sa_accepted_rate"], errors="coerce").fillna(0.0).tolist(),
        y1_name="QPU post (mean feasible rate)",
        y2_name="SA (accepted rate)",
        title="Per-Bank Feasible Rate: QPU Post vs SA",
        ylabel="Rate",
        out_path=fig1,
    )
    created.append(str(fig1))

    # 2) Per-bank gap: (QPU post mean feasible) - (SA accepted).
    fig2 = out / "fig_qpu_post_vs_sa_per_bank_rate_gap.png"
    _single_bar(
        labels=df["bank_short"].tolist(),
        values=pd.to_numeric(
            df["delta_mean_feasible_rate_qpu_post_minus_sa_accept"], errors="coerce"
        ).fillna(0.0).tolist(),
        title="Per-Bank Rate Gap: QPU Post - SA",
        ylabel="Delta feasible/accepted rate",
        out_path=fig2,
    )
    created.append(str(fig2))

    # 3) QPU post quality vs runtime, bank-level.
    fig3 = out / "fig_qpu_post_bank_quality_vs_runtime.png"
    _scatter_quality_runtime(
        x=pd.to_numeric(df["qpu_post_mean_runtime_ms"], errors="coerce").fillna(0.0).tolist(),
        y=pd.to_numeric(df["qpu_post_mean_feasible_rate"], errors="coerce").fillna(0.0).tolist(),
        labels=df["bank_short"].tolist(),
        title="QPU Post: Bank-Level Quality vs Runtime",
        xlabel="Mean postprocess runtime (ms)",
        ylabel="Mean feasible rate",
        out_path=fig3,
    )
    created.append(str(fig3))

    # 4) Executive single-panel summary: global means + CI.
    fig4 = out / "fig_qpu_post_vs_sa_executive_summary.png"
    _executive_summary_plot(df=df, out_path=fig4)
    created.append(str(fig4))
    return created


def _grouped_bar_two_series(
    *,
    labels: list[str],
    y1: list[float],
    y2: list[float],
    y1_name: str,
    y2_name: str,
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    x = list(range(len(labels)))
    width = 0.4
    plt.figure(figsize=(max(9.0, 0.6 * len(labels)), 4.8))
    plt.bar([i - width / 2 for i in x], y1, width=width, label=y1_name)
    plt.bar([i + width / 2 for i in x], y2, width=width, label=y2_name)
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylim(0.0, 1.05)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def _single_bar(*, labels: list[str], values: list[float], title: str, ylabel: str, out_path: Path) -> None:
    x = list(range(len(labels)))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in values]
    plt.figure(figsize=(max(9.0, 0.6 * len(labels)), 4.8))
    plt.bar(x, values, color=colors)
    plt.axhline(0.0, color="black", linewidth=1.0)
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def _scatter_quality_runtime(
    *,
    x: list[float],
    y: list[float],
    labels: list[str],
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Path,
) -> None:
    plt.figure(figsize=(7.8, 4.8))
    plt.scatter(x, y, s=55)
    for xi, yi, lbl in zip(x, y, labels):
        plt.annotate(lbl, (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=8)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.ylim(0.0, 1.0)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def _bootstrap_mean_ci(values: np.ndarray, *, n_boot: int = 4000, seed: int = 42) -> tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = np.arange(values.size)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        pick = rng.choice(idx, size=values.size, replace=True)
        boots[i] = float(np.mean(values[pick]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def _executive_summary_plot(*, df: pd.DataFrame, out_path: Path) -> None:
    qpu = pd.to_numeric(df["qpu_post_mean_feasible_rate"], errors="coerce").dropna().to_numpy(dtype=float)
    sa = pd.to_numeric(df["sa_accepted_rate"], errors="coerce").dropna().to_numpy(dtype=float)
    rt = pd.to_numeric(df["qpu_post_mean_runtime_ms"], errors="coerce").dropna().to_numpy(dtype=float)

    qpu_mean = float(np.mean(qpu)) if qpu.size else 0.0
    sa_mean = float(np.mean(sa)) if sa.size else 0.0
    qpu_lo, qpu_hi = _bootstrap_mean_ci(qpu, n_boot=4000, seed=42)
    sa_lo, sa_hi = _bootstrap_mean_ci(sa, n_boot=4000, seed=43)

    means = [qpu_mean, sa_mean]
    lower = [qpu_mean - qpu_lo, sa_mean - sa_lo]
    upper = [qpu_hi - qpu_mean, sa_hi - sa_mean]
    labels = ["QPU post (mean feasible)", "SA (accepted)"]

    plt.figure(figsize=(7.4, 4.8))
    x = [0, 1]
    plt.bar(x, means, color=["#1f77b4", "#ff7f0e"], yerr=[lower, upper], capsize=6)
    plt.xticks(x, labels)
    plt.ylim(0.0, 1.05)
    plt.ylabel("Global average rate across banks")
    plt.title("Executive Summary: Postprocessed QPU vs SA")
    plt.grid(axis="y", alpha=0.25)

    gap = qpu_mean - sa_mean
    rt_mean = float(np.mean(rt)) if rt.size else 0.0
    annotation = (
        f"Gap (QPU-SA): {gap:+.3f}\n"
        f"QPU post avg runtime: {rt_mean:.1f} ms/bank\n"
        f"Banks: {len(df)}"
    )
    plt.text(
        0.03,
        0.97,
        annotation,
        transform=plt.gca().transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Plot postprocessed QPU vs SA comparisons")
    parser.add_argument("--compare-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    plot_qpu_post_vs_sa(compare_csv=args.compare_csv, out_dir=args.out_dir)


if __name__ == "__main__":
    _main()

