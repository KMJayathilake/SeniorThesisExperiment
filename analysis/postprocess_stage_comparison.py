"""Build a long-form postprocessing stage comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

STAGES = ["raw", "steepest", "mqc", "rmqc"]


def _run_key(row: pd.Series) -> str:
    if "run_id" in row and pd.notna(row["run_id"]):
        return str(row["run_id"])
    if "branch_run_id" in row and pd.notna(row["branch_run_id"]):
        return str(row["branch_run_id"])
    bank = str(row.get("bank_id", "unknown_bank"))
    cs = str(row.get("chain_strength", "na"))
    nr = str(row.get("num_reads", "na"))
    return f"{bank}-cs{cs}-nr{nr}"


def build_stage_comparison(*, in_csv: str, out_csv: str, out_json: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(in_csv)
    rows: list[dict[str, object]] = []

    for _, r in df.iterrows():
        run_key = _run_key(r)
        prev: dict[str, object] | None = None
        for stage in STAGES:
            total_col = f"post_stage_total_{stage}"
            if total_col not in df.columns:
                continue
            source_count = int(pd.to_numeric(r.get(total_col), errors="coerce") or 0)
            if source_count <= 0:
                continue

            cur = {
                "run_id": run_key,
                "bank_id": r.get("bank_id"),
                "stage": stage,
                "candidate_rank_within_stage": 1,
                "candidate_id": r.get(f"post_stage_best_{stage}_candidate_id"),
                "energy": pd.to_numeric(r.get(f"post_stage_best_{stage}_energy"), errors="coerce"),
                "feasible": bool(r.get(f"post_stage_best_{stage}_feasible", False)),
                "num_original_violations": pd.to_numeric(
                    r.get(f"post_stage_best_{stage}_num_original_violations"), errors="coerce"
                ),
                "num_residual_xor_violations": pd.to_numeric(
                    r.get(f"post_stage_best_{stage}_reduced_violation_flag"), errors="coerce"
                ),
                "num_unary_violations": pd.to_numeric(
                    r.get(f"post_stage_best_{stage}_num_unary_violations"), errors="coerce"
                ),
                "num_encoding_violations": pd.to_numeric(
                    r.get(f"post_stage_best_{stage}_num_encoding_violations"), errors="coerce"
                ),
                "num_gadget_violations": pd.to_numeric(
                    r.get(f"post_stage_best_{stage}_num_gadget_violations"), errors="coerce"
                ),
                "full_unsat_rate": pd.to_numeric(
                    r.get(f"post_stage_best_{stage}_full_unsat_rate"), errors="coerce"
                ),
                "accepted_thesis": bool(r.get(f"post_stage_best_{stage}_accepted_thesis", False)),
                "source_count": source_count,
                "changed_from_previous_stage": False,
                "stage_runtime_ms": None,
                "cumulative_runtime_ms": None,
            }
            t_chain = pd.to_numeric(r.get("post_time_chain_repair_ms"), errors="coerce")
            t_dedupe = pd.to_numeric(r.get("post_time_deduplicate_ms"), errors="coerce")
            t_steep = pd.to_numeric(r.get("post_time_steepest_descent_ms"), errors="coerce")
            t_mqc = pd.to_numeric(r.get("post_time_mqc_ms"), errors="coerce")
            t_rmqc = pd.to_numeric(r.get("post_time_rmqc_ms"), errors="coerce")
            base = float((0.0 if pd.isna(t_chain) else t_chain) + (0.0 if pd.isna(t_dedupe) else t_dedupe))
            if stage == "raw":
                cur["stage_runtime_ms"] = base
                cur["cumulative_runtime_ms"] = base
            elif stage == "steepest":
                cur["stage_runtime_ms"] = None if pd.isna(t_steep) else float(t_steep)
                cur["cumulative_runtime_ms"] = base + (0.0 if pd.isna(t_steep) else float(t_steep))
            elif stage == "mqc":
                cur["stage_runtime_ms"] = None if pd.isna(t_mqc) else float(t_mqc)
                cur["cumulative_runtime_ms"] = (
                    base
                    + (0.0 if pd.isna(t_steep) else float(t_steep))
                    + (0.0 if pd.isna(t_mqc) else float(t_mqc))
                )
            elif stage == "rmqc":
                cur["stage_runtime_ms"] = None if pd.isna(t_rmqc) else float(t_rmqc)
                cur["cumulative_runtime_ms"] = (
                    base
                    + (0.0 if pd.isna(t_steep) else float(t_steep))
                    + (0.0 if pd.isna(t_mqc) else float(t_mqc))
                    + (0.0 if pd.isna(t_rmqc) else float(t_rmqc))
                )

            if prev is not None:
                changed = any(
                    [
                        cur["feasible"] != prev.get("feasible"),
                        cur["candidate_id"] != prev.get("candidate_id"),
                        pd.to_numeric(cur["energy"], errors="coerce")
                        != pd.to_numeric(prev.get("energy"), errors="coerce"),
                        pd.to_numeric(cur["num_original_violations"], errors="coerce")
                        != pd.to_numeric(prev.get("num_original_violations"), errors="coerce"),
                        pd.to_numeric(cur["num_residual_xor_violations"], errors="coerce")
                        != pd.to_numeric(prev.get("num_residual_xor_violations"), errors="coerce"),
                    ]
                )
                cur["changed_from_previous_stage"] = bool(changed)
            rows.append(cur)
            prev = cur

    out = pd.DataFrame(rows)
    out = out.sort_values(["run_id", "stage"], kind="stable").reset_index(drop=True)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    if out_json:
        summary = {
            "row_count": int(len(out)),
            "run_count": int(out["run_id"].nunique()) if not out.empty else 0,
            "feasible_rows": int(pd.to_numeric(out["feasible"], errors="coerce").fillna(False).sum())
            if not out.empty
            else 0,
            "feasible_by_stage": (
                out.groupby("stage", as_index=False)["feasible"].sum().to_dict(orient="records")
                if not out.empty
                else []
            ),
        }
        json_path = Path(out_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build postprocess stage comparison CSV")
    parser.add_argument("--in-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=False, default=None)
    args = parser.parse_args()
    build_stage_comparison(in_csv=args.in_csv, out_csv=args.out_csv, out_json=args.out_json)


if __name__ == "__main__":
    _main()

