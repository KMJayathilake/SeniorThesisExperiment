"""Build a small representative QPU pilot bank from practical defaults."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_qpu_pilot_bank(config_path: str) -> list[dict[str, Any]]:
    """Select representative easy/medium/hard instances for QPU pilot."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    bank_summary = pd.read_csv(cfg["bank_summary_csv"])
    local_sweep = pd.read_csv(cfg["local_baseline_csv"])

    by_bank = (
        local_sweep.groupby("bank_id", as_index=False)
        .agg(
            sa_accepted_rate=("accepted", "mean"),
            sa_reduced_pass_rate=("reduced_verify_pass", "mean"),
            sa_mean_unsat_rate=("full_syndrome_unsat_rate", "mean"),
            sa_median_hamming=("hamming_to_x_true", "median"),
            sa_mean_runtime_sec=("solve_time_sec", "mean"),
        )
    )
    merged = bank_summary.merge(by_bank, on="bank_id", how="left")
    if merged.empty:
        raise ValueError("no overlapping bank_ids between bank summary and local baseline sweep")

    q1 = float(merged["qubo_N_total"].quantile(0.33))
    q2 = float(merged["qubo_N_total"].quantile(0.66))
    merged["difficulty_tier"] = merged["qubo_N_total"].apply(
        lambda x: "easy" if x <= q1 else ("medium" if x <= q2 else "hard")
    )

    counts = cfg.get("counts", {"easy": 3, "medium": 3, "hard": 3})
    selected: list[pd.DataFrame] = []
    for tier in ["easy", "medium", "hard"]:
        n_take = int(counts.get(tier, 0))
        if n_take <= 0:
            continue
        pool = merged[merged["difficulty_tier"] == tier].copy()
        if pool.empty:
            continue
        # Prefer instances with stronger local verification behavior.
        pool = pool.sort_values(
            ["sa_accepted_rate", "sa_reduced_pass_rate", "sa_mean_unsat_rate", "qubo_N_total"],
            ascending=[False, False, True, True],
        )
        selected.append(pool.head(n_take))

    if not selected:
        raise ValueError("no instances selected for pilot bank")
    out_df = pd.concat(selected, ignore_index=True)

    out_dir = Path(cfg["output"]["pilot_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(cfg["output"]["pilot_csv"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json = Path(cfg["output"]["pilot_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)

    out_df.to_csv(out_csv, index=False)
    payload = {
        "source_bank_dir": cfg["bank_dir"],
        "selection": {
            "counts": counts,
            "qubo_n_quantiles": {"q33": q1, "q66": q2},
        },
        "instances": out_df.to_dict(orient="records"),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_df.to_dict(orient="records")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build representative QPU pilot bank")
    parser.add_argument("--config", required=True, help="Path to qpu_pilot_bank JSON config")
    args = parser.parse_args()
    build_qpu_pilot_bank(args.config)


if __name__ == "__main__":
    _main()

