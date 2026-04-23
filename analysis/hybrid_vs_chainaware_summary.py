"""Compare hybrid pilot against chain-aware postprocessed modes on aligned bank IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_hybrid_vs_chainaware_summary(
    *,
    hybrid_csv: str,
    chainaware_c1_per_bank_csv: str,
    chainaware_c2_per_bank_csv: str,
    chainaware_greedy_per_bank_csv: str,
    greedy_chain_aware_mode: str = "greedy_score_top_k",
    out_csv: str,
    out_json: str,
    out_md: str,
) -> pd.DataFrame:
    h = pd.read_csv(hybrid_csv)
    h = h[h.get("submit_status", "ok") == "ok"].copy()
    h["bank_id"] = h["bank_id"].astype(str)

    c1 = pd.read_csv(chainaware_c1_per_bank_csv)
    c2 = pd.read_csv(chainaware_c2_per_bank_csv)
    g = pd.read_csv(chainaware_greedy_per_bank_csv)
    for df in (c1, c2, g):
        df["bank_id"] = df["bank_id"].astype(str)
    if "branch_depth" in c1.columns:
        c1 = c1[c1["branch_depth"] == 1].copy()
    if "branch_depth" in c2.columns:
        c2 = c2[c2["branch_depth"] == 2].copy()
    if "branch_depth" in g.columns:
        g = g[g["branch_depth"] == 2].copy()
    if "chain_aware_mode" in g.columns:
        g = g[g["chain_aware_mode"] == greedy_chain_aware_mode].copy()

    common = set(h["bank_id"]).intersection(set(c1["bank_id"]), set(c2["bank_id"]), set(g["bank_id"]))
    h = h[h["bank_id"].isin(common)].copy()
    c1 = c1[c1["bank_id"].isin(common)].copy()
    c2 = c2[c2["bank_id"].isin(common)].copy()
    g = g[g["bank_id"].isin(common)].copy()

    rows: list[dict[str, Any]] = [
        {
            "mode": "hybrid",
            "bank_count": int(h["bank_id"].nunique()),
            "mean_accepted": float(h["qpu_accepted_rate_samples"].mean()),
            "mean_reduced_pass": float(h["qpu_reduced_pass_rate_samples"].mean()),
            "mean_full_unsat": float(h["qpu_mean_full_unsat_rate_samples"].mean()),
            "mean_hamming": float(pd.to_numeric(h.get("qpu_best_verified_hamming"), errors="coerce").mean()),
            "mean_runtime_sec_per_bank": float(h.groupby("bank_id")["qpu_runtime_sec"].sum().mean()),
            "mean_submissions_per_bank": float(len(h) / max(h["bank_id"].nunique(), 1)),
            "post_accept_rate": float(pd.to_numeric(h.get("post_winner_accepted_thesis"), errors="coerce").mean()),
            "post_found_verified_rate": float(pd.to_numeric(h.get("qpu_found_verified_post"), errors="coerce").mean()),
        },
        _agg_chainaware("chain_aware_c1_post", c1),
        _agg_chainaware("chain_aware_c2_post", c2),
        _agg_chainaware("chain_aware_greedy_post", g),
    ]

    out = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    Path(out_json).write_text(
        json.dumps({"rows": rows, "compared_bank_ids": sorted(common), "bank_count": len(common)}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Hybrid vs chain-aware (postprocessed)",
        "",
        "| mode | mean accept | mean reduced | mean unsat | mean hamming | submissions/bank | runtime s/bank | post accept rate | post found rate | banks |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in out.iterrows():
        lines.append(
            "| {mode} | {a:.6g} | {b:.6g} | {u:.6g} | {h:.6g} | {s:.6g} | {t:.6g} | {pa:.6g} | {pf:.6g} | {n} |".format(
                mode=r["mode"],
                a=r["mean_accepted"],
                b=r["mean_reduced_pass"],
                u=r["mean_full_unsat"],
                h=r["mean_hamming"],
                s=r["mean_submissions_per_bank"],
                t=r["mean_runtime_sec_per_bank"],
                pa=r["post_accept_rate"],
                pf=r["post_found_verified_rate"],
                n=int(r["bank_count"]),
            )
        )
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _agg_chainaware(label: str, df: pd.DataFrame) -> dict[str, Any]:
    return {
        "mode": label,
        "bank_count": int(df["bank_id"].nunique()),
        "mean_accepted": float(df["chainaware_accepted_rate"].mean()),
        "mean_reduced_pass": float(df["chainaware_reduced_pass_rate"].mean()),
        "mean_full_unsat": float(df["chainaware_full_unsat_rate"].mean()),
        "mean_hamming": float(pd.to_numeric(df.get("chainaware_hamming"), errors="coerce").mean()),
        "mean_runtime_sec_per_bank": float(df["qpu_total_runtime_sec"].mean()),
        "mean_submissions_per_bank": float(df["qpu_submission_count"].mean()),
        "post_accept_rate": float(pd.to_numeric(df.get("chainaware_post_winner_accepted_thesis"), errors="coerce").mean()),
        "post_found_verified_rate": float(pd.to_numeric(df.get("chainaware_post_found_verified"), errors="coerce").mean()),
    }


def _main() -> None:
    p = argparse.ArgumentParser(description="Hybrid vs chain-aware post summary")
    p.add_argument("--hybrid-csv", required=True)
    p.add_argument("--chainaware-c1-per-bank-csv", required=True)
    p.add_argument("--chainaware-c2-per-bank-csv", required=True)
    p.add_argument("--chainaware-greedy-per-bank-csv", required=True)
    p.add_argument("--greedy-chain-aware-mode", default="greedy_score_top_k")
    p.add_argument("--out-csv", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", required=True)
    args = p.parse_args()
    build_hybrid_vs_chainaware_summary(
        hybrid_csv=args.hybrid_csv,
        chainaware_c1_per_bank_csv=args.chainaware_c1_per_bank_csv,
        chainaware_c2_per_bank_csv=args.chainaware_c2_per_bank_csv,
        chainaware_greedy_per_bank_csv=args.chainaware_greedy_per_bank_csv,
        greedy_chain_aware_mode=args.greedy_chain_aware_mode,
        out_csv=args.out_csv,
        out_json=args.out_json,
        out_md=args.out_md,
    )


if __name__ == "__main__":
    _main()
