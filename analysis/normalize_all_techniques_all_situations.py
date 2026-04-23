"""Normalize all technique×situation results for plotting.

Outputs:
- normalized_metrics_long.csv: long-form metrics by (situation, technique)
- coverage_matrix.csv: pivoted presence matrix (+ optional accepted-rate values)

This script intentionally supports mixing:
- tier sweep CSVs (solver_name in {simulated_annealing, exhaustive})
- QPU-facing postprocessed summaries (direct_qpu, chain-aware c1/c2/greedy, hybrid)

It does not attempt to force submissions/bank comparisons for classical solvers.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd


SITUATION_ORDER = [
    "A1_easy",
    "A1_mixed",
    "A1_hard_small",
    "A2_near_oracle",
    "A2_overlap_slice",
    "A2_overlap_richer",
    "Practical_promoted",
]


def _safe_mean(df: pd.DataFrame, col: str) -> float | None:
    if col not in df.columns or df.empty:
        return None
    v = pd.to_numeric(df[col], errors="coerce")
    if v.notna().sum() == 0:
        return None
    return float(v.mean())


def _safe_nunique(df: pd.DataFrame, col: str) -> int | None:
    if col not in df.columns or df.empty:
        return None
    return int(df[col].astype(str).nunique())


def _emit_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["situation"] = pd.Categorical(out["situation"], categories=SITUATION_ORDER, ordered=True)
    out = out.sort_values(["situation", "technique", "metric"]).reset_index(drop=True)
    return out


def _add_metric_rows(
    rows: list[dict[str, Any]],
    *,
    situation: str,
    technique: str,
    source_file: str,
    bank_count: int | None,
    accepted_rate: float | None,
    reduced_pass_rate: float | None,
    full_unsat_rate: float | None,
    runtime_sec_per_bank: float | None,
    submissions_per_bank: float | None,
) -> None:
    base = {
        "situation": situation,
        "technique": technique,
        "source_file": source_file,
        "bank_count": bank_count,
        "is_imputed_or_missing": False,
    }
    metrics = {
        "accepted_rate": accepted_rate,
        "reduced_pass_rate": reduced_pass_rate,
        "full_unsat_rate": full_unsat_rate,
        "runtime_sec_per_bank": runtime_sec_per_bank,
        "submissions_per_bank": submissions_per_bank,
    }
    for metric, value in metrics.items():
        rows.append({**base, "metric": metric, "value": value})


def _normalize_tier_sweep(*, csv_path: Path, situation: str) -> list[dict[str, Any]]:
    df = pd.read_csv(csv_path)
    rows: list[dict[str, Any]] = []
    if "solver_name" not in df.columns:
        return rows

    for solver_name, technique in [
        ("simulated_annealing", "local_sa"),
        ("exhaustive", "oracle_exhaustive"),
    ]:
        sub = df[df["solver_name"] == solver_name].copy()
        if sub.empty:
            continue
        _add_metric_rows(
            rows,
            situation=situation,
            technique=technique,
            source_file=str(csv_path).replace("\\", "/"),
            bank_count=_safe_nunique(sub, "bank_id"),
            accepted_rate=_safe_mean(sub, "accepted"),
            reduced_pass_rate=_safe_mean(sub, "reduced_verify_pass"),
            full_unsat_rate=_safe_mean(sub, "full_syndrome_unsat_rate"),
            runtime_sec_per_bank=(
                float(sub.groupby("bank_id")["solve_time_sec"].mean().mean())
                if ("bank_id" in sub.columns and "solve_time_sec" in sub.columns)
                else _safe_mean(sub, "solve_time_sec")
            ),
            submissions_per_bank=None,
        )
    return rows


def _normalize_chainaware_cost_quality(*, csv_path: Path, situation: str) -> list[dict[str, Any]]:
    df = pd.read_csv(csv_path)
    rows: list[dict[str, Any]] = []
    required = {"mode", "mean_accepted", "mean_reduced_pass", "mean_full_unsat", "mean_qpu_submissions", "mean_qpu_runtime_sec", "bank_count"}
    if not required.issubset(df.columns):
        return rows

    mode_to_tech = {
        "direct_qpu": "direct_qpu",
        "chain_aware_c1": "chain_aware_c1",
        "chain_aware_c2": "chain_aware_c2",
        "chain_aware_greedy": "chain_aware_greedy",
    }
    for mode, tech in mode_to_tech.items():
        sub = df[df["mode"] == mode]
        if sub.empty:
            continue
        r = sub.iloc[0]
        _add_metric_rows(
            rows,
            situation=situation,
            technique=tech,
            source_file=str(csv_path).replace("\\", "/"),
            bank_count=int(r["bank_count"]) if pd.notna(r["bank_count"]) else None,
            accepted_rate=float(r["mean_accepted"]),
            reduced_pass_rate=float(r["mean_reduced_pass"]),
            full_unsat_rate=float(r["mean_full_unsat"]),
            runtime_sec_per_bank=float(r["mean_qpu_runtime_sec"]),
            submissions_per_bank=float(r["mean_qpu_submissions"]),
        )
    return rows


def _normalize_hybrid_vs_chainaware(*, csv_path: Path, situation: str) -> list[dict[str, Any]]:
    df = pd.read_csv(csv_path)
    rows: list[dict[str, Any]] = []
    required = {"mode", "mean_accepted", "mean_reduced_pass", "mean_full_unsat", "mean_runtime_sec_per_bank", "mean_submissions_per_bank", "bank_count"}
    if not required.issubset(df.columns):
        return rows

    # This file is named like a comparison table, but for normalization we only ingest the hybrid row here.
    # Chain-aware modes for Practical_promoted come from `chain_aware_cost_quality_summary_post.csv` to avoid
    # accidental overwrites during de-duplication.
    mode_to_tech = {
        "hybrid": "hybrid",
    }
    for mode, tech in mode_to_tech.items():
        sub = df[df["mode"] == mode]
        if sub.empty:
            continue
        r = sub.iloc[0]
        _add_metric_rows(
            rows,
            situation=situation,
            technique=tech,
            source_file=str(csv_path).replace("\\", "/"),
            bank_count=int(r["bank_count"]) if pd.notna(r["bank_count"]) else None,
            accepted_rate=float(r["mean_accepted"]),
            reduced_pass_rate=float(r["mean_reduced_pass"]),
            full_unsat_rate=float(r["mean_full_unsat"]),
            runtime_sec_per_bank=float(r["mean_runtime_sec_per_bank"]),
            submissions_per_bank=float(r["mean_submissions_per_bank"]),
        )
    return rows


def _situation_id_to_label(situation_id: str) -> str | None:
    sid = situation_id.strip().lower()
    mapping = {
        "a1_easy": "A1_easy",
        "a1_mixed": "A1_mixed",
        "a1_hard_small": "A1_hard_small",
        "a2_near_oracle": "A2_near_oracle",
        "a2_overlap_slice": "A2_overlap_slice",
        "a2_overlap_richer": "A2_overlap_richer",
    }
    return mapping.get(sid)


def _best_row_per_bank(df: pd.DataFrame, *, bank_col: str = "bank_id") -> pd.DataFrame:
    """Pick one row per bank using thesis-style priority keys when available."""
    if df.empty or bank_col not in df.columns:
        return df
    work = df.copy()
    work[bank_col] = work[bank_col].astype(str)

    # Prefer post thesis acceptance when present.
    if "post_winner_accepted_thesis" in work.columns:
        work["_k_accept"] = pd.to_numeric(work["post_winner_accepted_thesis"], errors="coerce").fillna(0.0)
    elif "qpu_accepted_rate_samples" in work.columns:
        work["_k_accept"] = pd.to_numeric(work["qpu_accepted_rate_samples"], errors="coerce").fillna(0.0)
    else:
        work["_k_accept"] = 0.0

    if "qpu_found_verified_post" in work.columns:
        work["_k_found"] = pd.to_numeric(work["qpu_found_verified_post"], errors="coerce").fillna(0.0)
    elif "qpu_found_verified" in work.columns:
        work["_k_found"] = pd.to_numeric(work["qpu_found_verified"], errors="coerce").fillna(0.0)
    else:
        work["_k_found"] = 0.0

    if "qpu_mean_full_unsat_rate_samples" in work.columns:
        work["_k_unsat"] = pd.to_numeric(work["qpu_mean_full_unsat_rate_samples"], errors="coerce").fillna(1.0)
    else:
        work["_k_unsat"] = 1.0

    if "qpu_best_verified_hamming_post" in work.columns:
        work["_k_h"] = pd.to_numeric(work["qpu_best_verified_hamming_post"], errors="coerce")
    elif "qpu_best_verified_hamming" in work.columns:
        work["_k_h"] = pd.to_numeric(work["qpu_best_verified_hamming"], errors="coerce")
    else:
        work["_k_h"] = pd.Series([pd.NA] * len(work))

    work = work.sort_values(
        by=[bank_col, "_k_accept", "_k_found", "_k_unsat", "_k_h"],
        ascending=[True, False, False, True, True],
    )
    return work.groupby(bank_col, as_index=False).head(1).drop(columns=["_k_accept", "_k_found", "_k_unsat", "_k_h"], errors="ignore")


def _normalize_direct_qpu_pilot_post(*, csv_path: Path, situation_label: str) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    if "submit_status" in df.columns:
        df = df[df["submit_status"].astype(str) == "ok"].copy()
    df = _best_row_per_bank(df)
    if df.empty:
        return []
    rows: list[dict[str, Any]] = []
    _add_metric_rows(
        rows,
        situation=situation_label,
        technique="direct_qpu",
        source_file=str(csv_path).replace("\\", "/"),
        bank_count=int(df["bank_id"].nunique()) if "bank_id" in df.columns else None,
        accepted_rate=_safe_mean(df, "qpu_accepted_rate_samples"),
        reduced_pass_rate=_safe_mean(df, "qpu_reduced_pass_rate_samples"),
        full_unsat_rate=_safe_mean(df, "qpu_mean_full_unsat_rate_samples"),
        runtime_sec_per_bank=float(df.groupby("bank_id")["qpu_runtime_sec"].sum().mean())
        if ("bank_id" in df.columns and "qpu_runtime_sec" in df.columns)
        else _safe_mean(df, "qpu_runtime_sec"),
        submissions_per_bank=float(len(df) / max(df["bank_id"].nunique(), 1)) if "bank_id" in df.columns else None,
    )
    return rows


def _normalize_hybrid_pilot_post(*, csv_path: Path, situation_label: str) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    if "submit_status" in df.columns:
        df = df[df["submit_status"].astype(str) == "ok"].copy()
    df = _best_row_per_bank(df)
    if df.empty:
        return []
    rows: list[dict[str, Any]] = []
    _add_metric_rows(
        rows,
        situation=situation_label,
        technique="hybrid",
        source_file=str(csv_path).replace("\\", "/"),
        bank_count=int(df["bank_id"].nunique()) if "bank_id" in df.columns else None,
        accepted_rate=_safe_mean(df, "qpu_accepted_rate_samples"),
        reduced_pass_rate=_safe_mean(df, "qpu_reduced_pass_rate_samples"),
        full_unsat_rate=_safe_mean(df, "qpu_mean_full_unsat_rate_samples"),
        runtime_sec_per_bank=_safe_mean(df, "qpu_runtime_sec"),
        submissions_per_bank=float(len(df) / max(df["bank_id"].nunique(), 1)) if "bank_id" in df.columns else 1.0,
    )
    return rows


def _normalize_chainaware_per_bank_post(*, csv_path: Path, situation_label: str, technique: str) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    rows: list[dict[str, Any]] = []
    _add_metric_rows(
        rows,
        situation=situation_label,
        technique=technique,
        source_file=str(csv_path).replace("\\", "/"),
        bank_count=int(df["bank_id"].nunique()) if "bank_id" in df.columns else None,
        accepted_rate=_safe_mean(df, "chainaware_accepted_rate"),
        reduced_pass_rate=_safe_mean(df, "chainaware_reduced_pass_rate"),
        full_unsat_rate=_safe_mean(df, "chainaware_full_unsat_rate"),
        runtime_sec_per_bank=_safe_mean(df, "qpu_total_runtime_sec"),
        submissions_per_bank=_safe_mean(df, "qpu_submission_count"),
    )
    return rows


def _normalize_new_situation_qpu_outputs(*, results_csv_dir: Path) -> list[dict[str, Any]]:
    """Ingest per-situation outputs written by configs/all_situations/*.json runs."""
    rows: list[dict[str, Any]] = []
    for p in sorted(results_csv_dir.glob("qpu_pilot_results_*_post.csv")):
        stem = p.name.replace("qpu_pilot_results_", "").replace("_post.csv", "")
        sit = _situation_id_to_label(stem)
        if sit is None:
            continue
        rows.extend(_normalize_direct_qpu_pilot_post(csv_path=p, situation_label=sit))

    for p in sorted(results_csv_dir.glob("qpu_hybrid_*_post.csv")):
        stem = p.name.replace("qpu_hybrid_", "").replace("_post.csv", "")
        sit = _situation_id_to_label(stem)
        if sit is None:
            continue
        rows.extend(_normalize_hybrid_pilot_post(csv_path=p, situation_label=sit))

    for p in sorted(results_csv_dir.glob("chain_aware_c1_*_post_per_bank.csv")):
        stem = p.name.replace("chain_aware_c1_", "").replace("_post_per_bank.csv", "")
        sit = _situation_id_to_label(stem)
        if sit is None:
            continue
        rows.extend(
            _normalize_chainaware_per_bank_post(
                csv_path=p, situation_label=sit, technique="chain_aware_c1"
            )
        )

    for p in sorted(results_csv_dir.glob("chain_aware_c2_*_post_per_bank.csv")):
        stem = p.name.replace("chain_aware_c2_", "").replace("_post_per_bank.csv", "")
        sit = _situation_id_to_label(stem)
        if sit is None:
            continue
        rows.extend(
            _normalize_chainaware_per_bank_post(
                csv_path=p, situation_label=sit, technique="chain_aware_c2"
            )
        )

    for p in sorted(results_csv_dir.glob("chain_aware_greedy_*_post_per_bank.csv")):
        stem = p.name.replace("chain_aware_greedy_", "").replace("_post_per_bank.csv", "")
        sit = _situation_id_to_label(stem)
        if sit is None:
            continue
        rows.extend(
            _normalize_chainaware_per_bank_post(
                csv_path=p, situation_label=sit, technique="chain_aware_greedy"
            )
        )

    return rows


def build_normalized_outputs(
    *,
    results_csv_dir: Path,
    chainaware_cost_post_csv: Path,
    hybrid_vs_chainaware_post_csv: Path,
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # Tier sweeps (classical baselines).
    tier_map = {
        "A1_easy": results_csv_dir / "sweep_qubo_penalty_frozen_tier_a1_ultra_tiny.csv",
        "A1_mixed": results_csv_dir / "sweep_qubo_penalty_frozen_tier_a1_mixed.csv",
        "A1_hard_small": results_csv_dir / "sweep_qubo_penalty_frozen_tier_a1_hard_small.csv",
        "A2_near_oracle": results_csv_dir / "sweep_qubo_penalty_frozen_tier_a2_near_oracle.csv",
        "A2_overlap_slice": results_csv_dir / "sweep_qubo_penalty_frozen_tier_a2_overlap_slice.csv",
        "A2_overlap_richer": results_csv_dir / "sweep_qubo_penalty_frozen_tier_a2_overlap_richer.csv",
        "Practical_promoted": results_csv_dir / "sweep_qubo_penalty_frozen_tier_a2_practical_default_large.csv",
    }
    for situation, path in tier_map.items():
        if path.exists():
            rows.extend(_normalize_tier_sweep(csv_path=path, situation=situation))

    # Per-situation QPU/hybrid/chain-aware post runs (fills non-practical cells).
    rows.extend(_normalize_new_situation_qpu_outputs(results_csv_dir=results_csv_dir))

    # Practical promoted QPU-facing summaries (postprocessed).
    if chainaware_cost_post_csv.exists():
        rows.extend(_normalize_chainaware_cost_quality(csv_path=chainaware_cost_post_csv, situation="Practical_promoted"))
    if hybrid_vs_chainaware_post_csv.exists():
        rows.extend(_normalize_hybrid_vs_chainaware(csv_path=hybrid_vs_chainaware_post_csv, situation="Practical_promoted"))

    long_df = _emit_rows(rows)
    # De-duplicate duplicate (situation, technique, metric) rows by preferring the newest source_file path.
    if not long_df.empty:
        long_df = long_df.sort_values(["situation", "technique", "metric", "source_file"]).drop_duplicates(
            subset=["situation", "technique", "metric"], keep="last"
        )
    out_long = out_dir / "normalized_metrics_long.csv"
    long_df.to_csv(out_long, index=False)

    # Coverage matrix: presence + accepted_rate (if present).
    present = (
        long_df.dropna(subset=["value"])
        .assign(present=1)
        .groupby(["situation", "technique"], as_index=False, observed=False)["present"]
        .max()
    )
    accepted = (
        long_df[long_df["metric"] == "accepted_rate"]
        .groupby(["situation", "technique"], as_index=False, observed=False)["value"]
        .mean()
        .rename(columns={"value": "accepted_rate"})
    )
    cov = present.merge(accepted, on=["situation", "technique"], how="outer")

    # Ensure full grid for plotting scripts (missing cells explicit).
    techniques = sorted(set(long_df["technique"].astype(str).tolist()) | set(accepted["technique"].astype(str).tolist()))
    full_grid = pd.MultiIndex.from_product([SITUATION_ORDER, techniques], names=["situation", "technique"]).to_frame(index=False)
    cov = full_grid.merge(cov, on=["situation", "technique"], how="left")
    cov["present"] = cov["present"].fillna(0.0)
    cov["situation"] = pd.Categorical(cov["situation"], categories=SITUATION_ORDER, ordered=True)
    cov = cov.sort_values(["situation", "technique"]).reset_index(drop=True)
    out_cov = out_dir / "coverage_matrix.csv"
    cov.to_csv(out_cov, index=False)
    return out_long, out_cov


def _main() -> None:
    ap = argparse.ArgumentParser(description="Normalize technique×situation results for plotting")
    ap.add_argument("--results-csv-dir", default="experiments/results/csv")
    ap.add_argument("--chainaware-cost-post-csv", default="experiments/results/csv/chain_aware_cost_quality_summary_post.csv")
    ap.add_argument("--hybrid-vs-chainaware-post-csv", default="experiments/results/csv/hybrid_vs_chainaware_post_summary.csv")
    ap.add_argument("--out-dir", default="experiments/results/analysis/all_techniques_all_situations")
    args = ap.parse_args()
    build_normalized_outputs(
        results_csv_dir=Path(args.results_csv_dir),
        chainaware_cost_post_csv=Path(args.chainaware_cost_post_csv),
        hybrid_vs_chainaware_post_csv=Path(args.hybrid_vs_chainaware_post_csv),
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    _main()

