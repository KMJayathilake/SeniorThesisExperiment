"""Build a small easiest-practical subset for focused QPU replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_qpu_easy_subset_bank(config_path: str) -> list[dict[str, Any]]:
    """Select a tiny structurally easy subset from practical default bank."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    bank_summary = pd.read_csv(cfg["bank_summary_csv"])
    local_sweep = pd.read_csv(cfg["local_baseline_csv"])
    keep_count = int(cfg.get("keep_count", 5))
    if keep_count <= 0:
        raise ValueError("keep_count must be positive")

    sa_by_bank = (
        local_sweep.groupby("bank_id", as_index=False)
        .agg(
            sa_accepted_rate=("accepted", "mean"),
            sa_reduced_pass_rate=("reduced_verify_pass", "mean"),
            sa_mean_unsat_rate=("full_syndrome_unsat_rate", "mean"),
            sa_median_hamming=("hamming_to_x_true", "median"),
        )
    )
    merged = bank_summary.merge(sa_by_bank, on="bank_id", how="inner")
    if merged.empty:
        raise ValueError("no overlapping bank_ids between bank summary and local baseline sweep")

    # Difficulty-first ordering with SA sanity tie-breakers.
    selected = merged.sort_values(
        [
            "qubo_N_total",
            "qubo_Achain",
            "qubo_Axor",
            "qubo_Aenc",
            "r",
            "m_prime",
            "sa_accepted_rate",
            "sa_reduced_pass_rate",
            "sa_mean_unsat_rate",
            "bank_id",
        ],
        ascending=[True, True, True, True, True, True, False, False, True, True],
    ).head(keep_count)

    out_csv = Path(cfg["output"]["subset_csv"])
    out_json = Path(cfg["output"]["subset_json"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out_csv, index=False)

    payload = {
        "source_bank_dir": cfg["bank_dir"],
        "selection": {
            "keep_count": keep_count,
            "ordering": [
                "qubo_N_total",
                "qubo_Achain",
                "qubo_Axor",
                "qubo_Aenc",
                "r",
                "m_prime",
                "sa_accepted_rate(desc)",
                "sa_reduced_pass_rate(desc)",
                "sa_mean_unsat_rate",
                "bank_id",
            ],
        },
        "instances": selected.to_dict(orient="records"),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return selected.to_dict(orient="records")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build easy practical subset bank for QPU replay")
    parser.add_argument("--config", required=True, help="Path to easy subset bank config JSON")
    args = parser.parse_args()
    build_qpu_easy_subset_bank(args.config)


if __name__ == "__main__":
    _main()

