"""Mine c=2 per-branch CSV for winner patterns and structural hints for greedy policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def mine_c2_branches(*, per_branch_csv: str, out_json: str, out_csv: str | None = None) -> dict[str, Any]:
    df = pd.read_csv(per_branch_csv)
    if df.empty:
        raise ValueError("per_branch_csv is empty")
    if "branch_depth" in df.columns:
        df = df[df["branch_depth"] == 2].copy()
    ok = df[df.get("submit_status", "ok") == "ok"].copy()
    winners = ok[ok["is_winning_branch"] == True].copy()  # noqa: E712

    pair_counts = (
        winners.groupby(["branch_value", "branch_value_2"], as_index=False)
        .size()
        .rename(columns={"size": "winner_count"})
        .sort_values("winner_count", ascending=False)
    )

    # Winners vs non-winners: structural stats (one row per branch line, ok only)
    struct_cols = ["subproblem_N_total", "subproblem_Achain", "subproblem_Axor", "subproblem_Aenc"]
    summary: dict[str, Any] = {
        "rows_total": int(len(df)),
        "rows_ok": int(len(ok)),
        "winner_rows": int(len(winners)),
        "unique_banks": int(winners["bank_id"].nunique()) if len(winners) else 0,
        "winner_branch_pair_counts": pair_counts.to_dict(orient="records"),
    }

    if len(ok):
        wmask = ok["is_winning_branch"] == True  # noqa: E712
        for c in struct_cols:
            if c in ok.columns:
                summary[f"mean_{c}_winners"] = float(ok.loc[wmask, c].mean()) if wmask.any() else None
                summary[f"mean_{c}_nonwinners"] = float(ok.loc[~wmask, c].mean()) if (~wmask).any() else None

        if "qpu_mean_full_unsat_rate_samples" in ok.columns:
            summary["mean_unsat_winners"] = float(ok.loc[wmask, "qpu_mean_full_unsat_rate_samples"].mean()) if wmask.any() else None
            summary["mean_unsat_nonwinners"] = float(ok.loc[~wmask, "qpu_mean_full_unsat_rate_samples"].mean()) if (~wmask).any() else None

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if out_csv:
        pair_counts.to_csv(out_csv, index=False)
    return summary


def _main() -> None:
    p = argparse.ArgumentParser(description="Mine c=2 branch patterns")
    p.add_argument("--per-branch-csv", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-pair-counts-csv", default="")
    args = p.parse_args()
    mine_c2_branches(
        per_branch_csv=args.per_branch_csv,
        out_json=args.out_json,
        out_csv=args.out_pair_counts_csv or None,
    )


if __name__ == "__main__":
    _main()
