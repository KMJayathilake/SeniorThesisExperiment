"""Measure whether greedy keeps (and matches) the full c=2 winning branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def greedy_vs_c2_overlap(
    *,
    c2_per_branch_csv: str,
    greedy_per_branch_csv: str,
    out_csv: str,
    out_json: str,
) -> pd.DataFrame:
    c2 = pd.read_csv(c2_per_branch_csv)
    g = pd.read_csv(greedy_per_branch_csv)

    c2 = c2[(c2.get("submit_status", "ok") == "ok") & (c2["is_winning_branch"] == True)].copy()  # noqa: E712
    if "branch_depth" in c2.columns:
        c2 = c2[c2["branch_depth"] == 2].copy()

    if "branch_depth" in g.columns:
        g = g[g["branch_depth"] == 2].copy()
    if "chain_aware_mode" in g.columns:
        g = g[g["chain_aware_mode"] == "greedy_score_top_k"].copy()

    if "greedy_kept_for_qpu" in g.columns:
        g_kept = g[g["greedy_kept_for_qpu"] == True].copy()  # noqa: E712
    else:
        g_kept = g[g.get("submit_status", "ok") == "ok"].copy()

    c2_pairs = (
        c2[["bank_id", "branch_value", "branch_value_2"]]
        .drop_duplicates(subset=["bank_id"], keep="first")
        .rename(
            columns={
                "branch_value": "c2_winning_branch_value",
                "branch_value_2": "c2_winning_branch_value_2",
            }
        )
    )
    kept_pairs = (
        g_kept[["bank_id", "branch_value", "branch_value_2"]]
        .drop_duplicates()
        .rename(columns={"branch_value": "greedy_kept_branch_value", "branch_value_2": "greedy_kept_branch_value_2"})
    )
    greedy_winner_pairs = (
        g[(g.get("submit_status", "ok") == "ok") & (g["is_winning_branch"] == True)][["bank_id", "branch_value", "branch_value_2"]]  # noqa: E712
        .drop_duplicates(subset=["bank_id"], keep="first")
        .rename(
            columns={
                "branch_value": "greedy_winning_branch_value",
                "branch_value_2": "greedy_winning_branch_value_2",
            }
        )
    )

    out = c2_pairs.copy()
    # Build tuple lists explicitly to avoid pandas tuple casting oddities across versions.
    kept_map: dict[str, list[tuple[int, int]]] = {}
    for _, r in kept_pairs.iterrows():
        b = str(r["bank_id"])
        kept_map.setdefault(b, []).append((int(r["greedy_kept_branch_value"]), int(r["greedy_kept_branch_value_2"])))

    out["bank_id"] = out["bank_id"].astype(str)
    out["c2_winner_tuple"] = list(
        zip(out["c2_winning_branch_value"].astype(int), out["c2_winning_branch_value_2"].astype(int), strict=False)
    )
    out["greedy_kept_tuples"] = out["bank_id"].map(lambda b: kept_map.get(str(b), []))
    out["greedy_kept_full_c2_winner"] = out.apply(lambda r: r["c2_winner_tuple"] in r["greedy_kept_tuples"], axis=1)

    out = out.merge(greedy_winner_pairs, on="bank_id", how="left")
    out["greedy_winner_matches_c2_winner"] = out.apply(
        lambda r: (
            int(r["c2_winning_branch_value"]) == int(r["greedy_winning_branch_value"])
            and int(r["c2_winning_branch_value_2"]) == int(r["greedy_winning_branch_value_2"])
        )
        if pd.notna(r.get("greedy_winning_branch_value")) and pd.notna(r.get("greedy_winning_branch_value_2"))
        else False,
        axis=1,
    )
    out["greedy_kept_count"] = out["greedy_kept_tuples"].map(len)

    # CSV-friendly copy
    out_csv_df = out.copy()
    out_csv_df["c2_winner_tuple"] = out_csv_df["c2_winner_tuple"].map(str)
    out_csv_df["greedy_kept_tuples"] = out_csv_df["greedy_kept_tuples"].map(str)

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_csv_df.to_csv(out_csv, index=False)

    summary: dict[str, Any] = {
        "banks_compared": int(len(out)),
        "mean_greedy_kept_count": float(out["greedy_kept_count"].mean()) if len(out) else None,
        "fraction_kept_full_c2_winner": float(out["greedy_kept_full_c2_winner"].mean()) if len(out) else None,
        "fraction_greedy_winner_matches_c2_winner": float(out["greedy_winner_matches_c2_winner"].mean()) if len(out) else None,
    }
    payload = {"summary": summary, "rows": out_csv_df.to_dict(orient="records")}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_csv_df


def _main() -> None:
    p = argparse.ArgumentParser(description="Greedy vs full c=2 winner overlap")
    p.add_argument("--c2-per-branch-csv", required=True)
    p.add_argument("--greedy-per-branch-csv", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    greedy_vs_c2_overlap(
        c2_per_branch_csv=args.c2_per_branch_csv,
        greedy_per_branch_csv=args.greedy_per_branch_csv,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    _main()
