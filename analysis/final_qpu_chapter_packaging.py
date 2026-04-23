"""Build final QPU chapter artifacts: Table A, Figure B, Figure C."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def build_final_qpu_artifacts(
    *,
    chainaware_cost_post_csv: str,
    hybrid_vs_chainaware_csv: str,
    sa_practical_csv: str,
    chainaware_cost_pre_csv: str | None = None,
    out_table_csv: str,
    out_table_md: str,
    out_table_json: str,
    out_fig_budget_png: str,
    out_fig_timeline_png: str,
    out_fig_scorecard_png: str | None = None,
    out_fig_pareto_png: str | None = None,
    out_fig_post_uplift_png: str | None = None,
) -> pd.DataFrame:
    cost = pd.read_csv(chainaware_cost_post_csv)
    hy = pd.read_csv(hybrid_vs_chainaware_csv)
    sa = pd.read_csv(sa_practical_csv)

    # Build SA summary (bank-normalized mean for fairness).
    sa_bank = (
        sa.groupby("bank_id", as_index=False)
        .agg(
            accepted_rate=("accepted", "mean"),
            reduced_rate=("reduced_verify_pass", "mean"),
            full_unsat=("full_syndrome_unsat_rate", "mean"),
            hamming=("hamming_to_x_true", "median"),
            runtime_sec=("solve_time_sec", "mean"),
        )
        .copy()
    )
    sa_row = {
        "method": "local_sa",
        "accepted_rate": float(sa_bank["accepted_rate"].mean()),
        "reduced_verify_pass_rate": float(sa_bank["reduced_rate"].mean()),
        "full_unsat_rate": float(sa_bank["full_unsat"].mean()),
        "hamming": float(sa_bank["hamming"].mean()),
        "submissions_per_bank": None,
        "runtime_sec_per_bank": float(sa_bank["runtime_sec"].mean()),
    }

    def _row_from_cost(mode: str, method: str) -> dict[str, Any]:
        r = cost[cost["mode"] == mode].iloc[0]
        return {
            "method": method,
            "accepted_rate": float(r["mean_accepted"]),
            "reduced_verify_pass_rate": float(r["mean_reduced_pass"]),
            "full_unsat_rate": float(r["mean_full_unsat"]),
            "hamming": float(r["mean_hamming"]) if pd.notna(r["mean_hamming"]) else None,
            "submissions_per_bank": float(r["mean_qpu_submissions"]),
            "runtime_sec_per_bank": float(r["mean_qpu_runtime_sec"]),
        }

    def _row_from_hybrid(method: str = "hybrid_fallback") -> dict[str, Any]:
        r = hy[hy["mode"] == "hybrid"].iloc[0]
        return {
            "method": method,
            "accepted_rate": float(r["mean_accepted"]),
            "reduced_verify_pass_rate": float(r["mean_reduced_pass"]),
            "full_unsat_rate": float(r["mean_full_unsat"]),
            "hamming": float(r["mean_hamming"]) if pd.notna(r["mean_hamming"]) else None,
            "submissions_per_bank": float(r["mean_submissions_per_bank"]),
            "runtime_sec_per_bank": float(r["mean_runtime_sec_per_bank"]),
        }

    rows = [
        _row_from_cost("direct_qpu", "direct_qpu"),
        _row_from_cost("chain_aware_c1", "chain_aware_c1_post_promoted"),
        _row_from_cost("chain_aware_greedy", "chain_aware_greedy_post_budget"),
        _row_from_cost("chain_aware_c2", "chain_aware_c2_post_explored"),
        _row_from_hybrid("hybrid_fallback"),
        sa_row,
    ]
    out = pd.DataFrame(rows)
    role_map = {
        "direct_qpu": "negative baseline",
        "chain_aware_c1_post_promoted": "promoted direct-QPU improvement",
        "chain_aware_greedy_post_budget": "budget-aware variant",
        "chain_aware_c2_post_explored": "explored, not promoted",
        "hybrid_fallback": "quantum-assisted fallback",
        "local_sa": "strongest practical baseline",
    }
    out["role_in_thesis"] = out["method"].map(role_map).fillna("reference")

    out["composite_verified_quality"] = (
        out["accepted_rate"] + out["reduced_verify_pass_rate"] - out["full_unsat_rate"]
    )

    # Save table A
    Path(out_table_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_table_csv, index=False)
    records = [_json_sanitize_dict(r) for r in out.to_dict(orient="records")]
    Path(out_table_json).write_text(
        json.dumps({"rows": records}, indent=2),
        encoding="utf-8",
    )
    _write_md_table(out, Path(out_table_md))

    # Figure B: quality vs QPU budget (direct/c1/greedy/c2)
    _plot_quality_vs_budget(out, Path(out_fig_budget_png))

    # Figure C: degradation timeline + practical-stage quantum points
    _plot_degradation_timeline(
        sa_sweep_dir=Path(sa_practical_csv).parent,
        practical_rows=out[out["method"].isin(
            ["direct_qpu", "chain_aware_c1_post_promoted", "chain_aware_greedy_post_budget", "chain_aware_c2_post_explored", "hybrid_fallback"]
        )].copy(),
        out_path=Path(out_fig_timeline_png),
    )
    if out_fig_scorecard_png:
        _plot_scorecard_heatmap(out, Path(out_fig_scorecard_png))
    if out_fig_pareto_png:
        _plot_pareto_all_methods(out, Path(out_fig_pareto_png))
    if out_fig_post_uplift_png and chainaware_cost_pre_csv:
        _plot_post_uplift(
            pre_df=pd.read_csv(chainaware_cost_pre_csv),
            post_df=cost.copy(),
            out_path=Path(out_fig_post_uplift_png),
        )
    return out


def _write_md_table(df: pd.DataFrame, out_md: Path) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Table A: Final Method Comparison",
        "",
        "| method | accepted rate | reduced verify pass | full unsat | hamming | submissions/bank | runtime/bank (s) | composite quality | role in thesis |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in df.iterrows():
        lines.append(
            "| {m} | {a:.6g} | {b:.6g} | {u:.6g} | {h} | {s} | {t:.6g} | {c:.6g} | {role} |".format(
                m=r["method"],
                a=r["accepted_rate"],
                b=r["reduced_verify_pass_rate"],
                u=r["full_unsat_rate"],
                h=("" if pd.isna(r["hamming"]) else f"{float(r['hamming']):.6g}"),
                s=("" if pd.isna(r["submissions_per_bank"]) else f"{float(r['submissions_per_bank']):.6g}"),
                t=r["runtime_sec_per_bank"],
                c=r["composite_verified_quality"],
                role=r["role_in_thesis"],
            )
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_quality_vs_budget(df: pd.DataFrame, out_path: Path) -> None:
    d = df[df["method"].isin(["direct_qpu", "chain_aware_c1_post_promoted", "chain_aware_greedy_post_budget", "chain_aware_c2_post_explored"])].copy()
    x = pd.to_numeric(d["submissions_per_bank"], errors="coerce").fillna(0.0).to_numpy()
    y = pd.to_numeric(d["composite_verified_quality"], errors="coerce").fillna(0.0).to_numpy()
    labels = d["method"].astype(str).tolist()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.8, 5.0))
    plt.scatter(x, y, s=75)
    for xi, yi, lbl in zip(x.tolist(), y.tolist(), labels):
        plt.annotate(lbl, (xi, yi), xytext=(5, 5), textcoords="offset points", fontsize=8)
    plt.xlabel("QPU submissions per bank")
    plt.ylabel("Composite verified quality (accepted + reduced - unsat)")
    plt.title("Figure B: Quality vs QPU Budget (direct vs chain-aware)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_scorecard_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    m = df.copy()
    m = m[~m["method"].isin(["local_sa"])].copy()
    metrics = {
        "accepted_rate": True,
        "reduced_verify_pass_rate": True,
        "full_unsat_rate": False,
        "hamming": False,
        "runtime_sec_per_bank": False,
    }
    arr = []
    for col, higher_better in metrics.items():
        s = pd.to_numeric(m[col], errors="coerce")
        if s.notna().sum() == 0:
            arr.append([0.0] * len(m))
            continue
        lo, hi = float(s.min()), float(s.max())
        if hi == lo:
            norm = pd.Series([0.5] * len(s), index=s.index)
        else:
            norm = (s - lo) / (hi - lo)
        if not higher_better:
            norm = 1.0 - norm
        arr.append(norm.fillna(0.0).tolist())
    import numpy as np

    mat = np.array(arr, dtype=float)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9.0, 4.8))
    im = plt.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    plt.yticks(range(len(metrics)), list(metrics.keys()))
    plt.xticks(range(len(m)), m["method"].tolist(), rotation=20, ha="right")
    plt.title("Method Scorecard Heatmap (normalized, higher is better)")
    plt.colorbar(im, fraction=0.03, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_pareto_all_methods(df: pd.DataFrame, out_path: Path) -> None:
    d = df.copy()
    x = pd.to_numeric(d["runtime_sec_per_bank"], errors="coerce").fillna(0.0).to_numpy()
    y = pd.to_numeric(d["composite_verified_quality"], errors="coerce").fillna(0.0).to_numpy()
    labels = d["method"].astype(str).tolist()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8.0, 5.2))
    plt.scatter(x, y, s=75)
    for xi, yi, lbl in zip(x.tolist(), y.tolist(), labels):
        plt.annotate(lbl, (xi, yi), xytext=(5, 5), textcoords="offset points", fontsize=8)
    plt.xlabel("Runtime per bank (s)")
    plt.ylabel("Composite verified quality")
    plt.title("All-method Pareto View (quality vs runtime)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_post_uplift(*, pre_df: pd.DataFrame, post_df: pd.DataFrame, out_path: Path) -> None:
    map_mode = {
        "direct_qpu": "direct_qpu",
        "chain_aware_c1": "chain_aware_c1",
        "chain_aware_c2": "chain_aware_c2",
        "chain_aware_greedy": "chain_aware_greedy",
    }
    pre = pre_df[pre_df["mode"].isin(map_mode.keys())][["mode", "composite_verified_quality"]].copy()
    post = post_df[post_df["mode"].isin(map_mode.keys())][["mode", "composite_verified_quality"]].copy()
    merged = pre.merge(post, on="mode", suffixes=("_pre", "_post"))
    merged["uplift"] = merged["composite_verified_quality_post"] - merged["composite_verified_quality_pre"]
    merged["mode"] = merged["mode"].map(map_mode)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8.2, 4.8))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in merged["uplift"]]
    plt.bar(merged["mode"], merged["uplift"], color=colors)
    plt.axhline(0.0, color="black", linewidth=1.0)
    plt.ylabel("Composite quality uplift (post - pre)")
    plt.title("Postprocessing Uplift by Method")
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _plot_degradation_timeline(*, sa_sweep_dir: Path, practical_rows: pd.DataFrame, out_path: Path) -> None:
    # Tier storyline from SA sweep artifacts.
    files = [
        ("A1 easy", "sweep_qubo_penalty_frozen_tier_a1_ultra_tiny.csv"),
        ("A1 mixed", "sweep_qubo_penalty_frozen_tier_a1_mixed.csv"),
        ("A1 hard-small", "sweep_qubo_penalty_frozen_tier_a1_hard_small.csv"),
        ("A2 near-oracle", "sweep_qubo_penalty_frozen_tier_a2_near_oracle.csv"),
        ("A2 overlap", "sweep_qubo_penalty_frozen_tier_a2_overlap_richer.csv"),
        ("Practical promoted", "sweep_qubo_penalty_frozen_tier_a2_practical_default_large.csv"),
    ]
    xs = list(range(len(files)))
    sa_accept: list[float] = []
    for _, fn in files:
        p = sa_sweep_dir / fn
        if p.exists():
            d = pd.read_csv(p)
            sa_accept.append(float(pd.to_numeric(d.get("accepted"), errors="coerce").mean()))
        else:
            sa_accept.append(float("nan"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10.2, 5.0))
    plt.plot(xs, sa_accept, marker="o", linewidth=2.0, label="local_sa (accepted)")

    # Quantum methods are evaluated on practical promoted stage in this pipeline.
    x_pr = xs[-1]
    mapping = {
        "direct_qpu": "direct_qpu",
        "chain_aware_c1_post_promoted": "chain-aware c1",
        "chain_aware_greedy_post_budget": "chain-aware greedy",
        "chain_aware_c2_post_explored": "chain-aware c2",
        "hybrid_fallback": "hybrid",
    }
    offsets = {
        "direct_qpu": -0.10,
        "chain_aware_c1_post_promoted": -0.04,
        "chain_aware_greedy_post_budget": 0.02,
        "chain_aware_c2_post_explored": 0.08,
        "hybrid_fallback": 0.14,
    }
    colors = {
        "direct_qpu": "#d62728",
        "chain_aware_c1_post_promoted": "#1f77b4",
        "chain_aware_greedy_post_budget": "#ff7f0e",
        "chain_aware_c2_post_explored": "#2ca02c",
        "hybrid_fallback": "#9467bd",
    }
    for m, lbl in mapping.items():
        rr = practical_rows[practical_rows["method"] == m]
        if len(rr):
            y = float(rr.iloc[0]["accepted_rate"])
            x = x_pr + offsets.get(m, 0.0)
            plt.scatter([x], [y], s=70, color=colors.get(m, "#333333"), label=lbl)
            plt.annotate(lbl, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8)

    plt.xticks(xs, [x[0] for x in files], rotation=20, ha="right")
    plt.ylim(0.0, 1.05)
    plt.ylabel("Accepted rate")
    plt.title("Figure C: Degradation Timeline (tiers) with practical-stage quantum comparisons")
    plt.grid(alpha=0.25)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _json_sanitize_dict(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            out[k] = None
        else:
            out[k] = v
    return out


def _main() -> None:
    p = argparse.ArgumentParser(description="Build final QPU chapter table and figures")
    p.add_argument("--chainaware-cost-post-csv", required=True)
    p.add_argument("--hybrid-vs-chainaware-csv", required=True)
    p.add_argument("--sa-practical-csv", required=True)
    p.add_argument("--chainaware-cost-pre-csv", default="")
    p.add_argument("--out-table-csv", required=True)
    p.add_argument("--out-table-md", required=True)
    p.add_argument("--out-table-json", required=True)
    p.add_argument("--out-fig-budget-png", required=True)
    p.add_argument("--out-fig-timeline-png", required=True)
    p.add_argument("--out-fig-scorecard-png", default="")
    p.add_argument("--out-fig-pareto-png", default="")
    p.add_argument("--out-fig-post-uplift-png", default="")
    args = p.parse_args()
    build_final_qpu_artifacts(
        chainaware_cost_post_csv=args.chainaware_cost_post_csv,
        hybrid_vs_chainaware_csv=args.hybrid_vs_chainaware_csv,
        sa_practical_csv=args.sa_practical_csv,
        chainaware_cost_pre_csv=args.chainaware_cost_pre_csv or None,
        out_table_csv=args.out_table_csv,
        out_table_md=args.out_table_md,
        out_table_json=args.out_table_json,
        out_fig_budget_png=args.out_fig_budget_png,
        out_fig_timeline_png=args.out_fig_timeline_png,
        out_fig_scorecard_png=args.out_fig_scorecard_png or None,
        out_fig_pareto_png=args.out_fig_pareto_png or None,
        out_fig_post_uplift_png=args.out_fig_post_uplift_png or None,
    )


if __name__ == "__main__":
    _main()
