"""Cost vs quality summary: direct QPU, chain-aware c=1, c=2, and greedy top-k."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


def _composite_verified_quality(
    mean_accepted: float | None,
    mean_reduced: float | None,
    mean_unsat: float | None,
) -> float | None:
    """Scalar quality proxy: higher is better (accept + reduced − full unsat), all in [0,1] typical."""
    if mean_accepted is None or mean_reduced is None or mean_unsat is None:
        return None
    if any(isinstance(x, float) and math.isnan(x) for x in (mean_accepted, mean_reduced, mean_unsat)):
        return None
    return float(mean_accepted) + float(mean_reduced) - float(mean_unsat)


def _enrich_cost_quality_row(row: dict[str, Any]) -> dict[str, Any]:
    """Add composite quality and cost-normalized proxies (same composite for every mode)."""
    out = dict(row)
    q = _composite_verified_quality(
        out.get("mean_accepted"),  # type: ignore[arg-type]
        out.get("mean_reduced_pass"),
        out.get("mean_full_unsat"),
    )
    out["composite_verified_quality"] = q
    subs = out.get("mean_qpu_submissions")
    runtime = out.get("mean_qpu_runtime_sec")
    if q is not None and subs is not None and float(subs) > 0:
        out["quality_per_submission_proxy"] = float(q) / float(subs)
    else:
        out["quality_per_submission_proxy"] = None
    if q is not None and runtime is not None and float(runtime) > 0:
        out["quality_per_second_proxy"] = float(q) / float(runtime)
    else:
        out["quality_per_second_proxy"] = None
    return out


def _agg_mode(
    label: str,
    per_bank_csv: str | None,
    *,
    branch_depth: int | None = None,
    chain_aware_mode: str | None = None,
    bank_ids_filter: set[str] | None = None,
) -> dict[str, Any] | None:
    if not per_bank_csv or not Path(per_bank_csv).exists():
        return None
    df = pd.read_csv(per_bank_csv)
    if chain_aware_mode is not None and "chain_aware_mode" in df.columns:
        df = df[df["chain_aware_mode"] == chain_aware_mode].copy()
    if branch_depth is not None and "branch_depth" in df.columns:
        df = df[df["branch_depth"] == branch_depth].copy()
    elif branch_depth is not None and "branch_depth" not in df.columns:
        # Legacy per_bank CSV without branch_depth: assume file matches requested depth.
        pass
    if bank_ids_filter is not None and "bank_id" in df.columns:
        df = df[df["bank_id"].astype(str).isin(bank_ids_filter)].copy()
    if df.empty:
        return {
            "mode": label,
            "branch_depth": branch_depth,
            "chain_aware_mode": chain_aware_mode,
            "bank_count": 0,
            "mean_accepted": None,
            "mean_reduced_pass": None,
            "mean_full_unsat": None,
            "mean_hamming": None,
            "mean_qpu_submissions": None,
            "mean_qpu_runtime_sec": None,
            "total_qpu_submissions": None,
            "total_qpu_runtime_sec": None,
        }
    ham = pd.to_numeric(df["chainaware_hamming"], errors="coerce")
    base = {
        "mode": label,
        "branch_depth": branch_depth,
        "chain_aware_mode": chain_aware_mode,
        "bank_count": int(len(df)),
        "mean_accepted": float(df["chainaware_accepted_rate"].mean()),
        "mean_reduced_pass": float(df["chainaware_reduced_pass_rate"].mean()),
        "mean_full_unsat": float(df["chainaware_full_unsat_rate"].mean()),
        "mean_hamming": float(ham.mean()) if ham.notna().any() else None,
        "mean_qpu_submissions": float(df["qpu_submission_count"].mean()),
        "mean_qpu_runtime_sec": float(df["qpu_total_runtime_sec"].mean()),
        "total_qpu_submissions": int(df["qpu_submission_count"].sum()),
        "total_qpu_runtime_sec": float(df["qpu_total_runtime_sec"].sum()),
    }
    return base


def _direct_row(direct_qpu_csv: str | None, *, bank_ids_filter: set[str] | None = None) -> dict[str, Any] | None:
    if not direct_qpu_csv or not Path(direct_qpu_csv).exists():
        return None
    df = pd.read_csv(direct_qpu_csv)
    if bank_ids_filter is not None and "bank_id" in df.columns:
        df = df[df["bank_id"].astype(str).isin(bank_ids_filter)].copy()
    if df.empty:
        return None
    ham = pd.to_numeric(df.get("qpu_best_verified_hamming"), errors="coerce")
    base = {
        "mode": "direct_qpu",
        "branch_depth": None,
        "chain_aware_mode": None,
        "bank_count": int(df["bank_id"].nunique()),
        "mean_accepted": float(df["qpu_accepted_rate_samples"].mean()),
        "mean_reduced_pass": float(df["qpu_reduced_pass_rate_samples"].mean()),
        "mean_full_unsat": float(df["qpu_mean_full_unsat_rate_samples"].mean()),
        "mean_hamming": float(ham.mean()) if ham.notna().any() else None,
        "mean_qpu_submissions": float(len(df) / max(df["bank_id"].nunique(), 1)),
        "mean_qpu_runtime_sec": float(df.groupby("bank_id")["qpu_runtime_sec"].sum().mean()),
        "total_qpu_submissions": int(len(df)),
        "total_qpu_runtime_sec": float(df["qpu_runtime_sec"].sum()),
    }
    return base


def _mode_bank_ids(
    per_bank_csv: str | None,
    *,
    branch_depth: int | None = None,
    chain_aware_mode: str | None = None,
) -> set[str]:
    if not per_bank_csv or not Path(per_bank_csv).exists():
        return set()
    df = pd.read_csv(per_bank_csv)
    if chain_aware_mode is not None and "chain_aware_mode" in df.columns:
        df = df[df["chain_aware_mode"] == chain_aware_mode].copy()
    if branch_depth is not None and "branch_depth" in df.columns:
        df = df[df["branch_depth"] == branch_depth].copy()
    if "bank_id" not in df.columns:
        return set()
    return set(df["bank_id"].astype(str).tolist())


def _direct_bank_ids(direct_qpu_csv: str | None) -> set[str]:
    if not direct_qpu_csv or not Path(direct_qpu_csv).exists():
        return set()
    df = pd.read_csv(direct_qpu_csv)
    if "bank_id" not in df.columns:
        return set()
    return set(df["bank_id"].astype(str).tolist())


def build_cost_quality_summary(
    *,
    direct_qpu_csv: str,
    chainaware_c1_per_bank_csv: str,
    chainaware_c2_per_bank_csv: str | None,
    chainaware_greedy_per_bank_csv: str | None = None,
    greedy_chain_aware_mode: str = "greedy_score_top_k",
    align_bank_ids: bool = True,
    out_csv: str,
    out_json: str,
    out_md: str,
) -> pd.DataFrame:
    compared_bank_ids: set[str] | None = None
    if align_bank_ids:
        candidate_sets: list[set[str]] = []
        s_direct = _direct_bank_ids(direct_qpu_csv)
        if s_direct:
            candidate_sets.append(s_direct)
        s_c1 = _mode_bank_ids(chainaware_c1_per_bank_csv, branch_depth=1)
        if s_c1:
            candidate_sets.append(s_c1)
        s_c2 = _mode_bank_ids(chainaware_c2_per_bank_csv, branch_depth=2)
        if s_c2:
            candidate_sets.append(s_c2)
        s_g = _mode_bank_ids(
            chainaware_greedy_per_bank_csv,
            branch_depth=2,
            chain_aware_mode=greedy_chain_aware_mode,
        )
        if s_g:
            candidate_sets.append(s_g)
        if candidate_sets:
            compared_bank_ids = set.intersection(*candidate_sets)

    rows: list[dict[str, Any]] = []
    d = _direct_row(direct_qpu_csv, bank_ids_filter=compared_bank_ids)
    if d:
        rows.append(d)
    m1 = _agg_mode(
        "chain_aware_c1",
        chainaware_c1_per_bank_csv,
        branch_depth=1,
        bank_ids_filter=compared_bank_ids,
    )
    if m1:
        rows.append(m1)
    m2 = _agg_mode(
        "chain_aware_c2",
        chainaware_c2_per_bank_csv,
        branch_depth=2,
        bank_ids_filter=compared_bank_ids,
    )
    if m2 and (m2.get("bank_count") or 0) > 0:
        rows.append(m2)
    mg = _agg_mode(
        "chain_aware_greedy",
        chainaware_greedy_per_bank_csv,
        branch_depth=2,
        chain_aware_mode=greedy_chain_aware_mode,
        bank_ids_filter=compared_bank_ids,
    )
    if mg and (mg.get("bank_count") or 0) > 0:
        rows.append(mg)

    rows = [_enrich_cost_quality_row(r) for r in rows]

    out = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    payload = {
        "modes": [_json_sanitize(r) for r in rows],
        "composite_quality_definition": (
            "composite_verified_quality = mean_accepted + mean_reduced_pass - mean_full_unsat "
            "(higher is better; same definition for every mode for fair comparison)."
        ),
        "proxy_definitions": {
            "quality_per_submission_proxy": "composite_verified_quality / mean_qpu_submissions_per_bank",
            "quality_per_second_proxy": "composite_verified_quality / mean_qpu_runtime_sec_per_bank",
        },
        "align_bank_ids": bool(align_bank_ids),
        "compared_bank_ids": sorted(compared_bank_ids) if compared_bank_ids is not None else None,
        "note": (
            "Direct QPU mean_qpu_submissions is reads-weighted average submissions per bank across chain settings in the CSV. "
            "Compare greedy primarily vs chain_aware_c1 and chain_aware_c2, not only vs direct_qpu."
        ),
    }
    Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Chain-aware cost vs quality",
        "",
        "Composite quality (same for all modes): mean accept + mean reduced pass − mean full unsat (higher is better).",
        "Cost-normalized proxies: composite ÷ mean QPU submissions per bank, and composite ÷ mean QPU seconds per bank.",
        "Primary bar for new methods is **vs chain-aware c=1** (and vs c=2 on cost), not only vs direct QPU.",
        "Rows are aligned on the same bank IDs before aggregation when alignment is enabled.",
        "",
        "| mode | mean accept | mean reduced | mean unsat | mean Hamming | subs/bank | s/bank | composite | q/sub | q/s | banks |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in out.iterrows():
        lines.append(
            "| {mode} | {a} | {b} | {u} | {h} | {s} | {t} | {cq} | {qs} | {qt} | {n} |".format(
                mode=r.get("mode"),
                a=_fmt(r.get("mean_accepted")),
                b=_fmt(r.get("mean_reduced_pass")),
                u=_fmt(r.get("mean_full_unsat")),
                h=_fmt(r.get("mean_hamming")),
                s=_fmt(r.get("mean_qpu_submissions")),
                t=_fmt(r.get("mean_qpu_runtime_sec")),
                cq=_fmt(r.get("composite_verified_quality")),
                qs=_fmt(r.get("quality_per_submission_proxy")),
                qt=_fmt(r.get("quality_per_second_proxy")),
                n=r.get("bank_count"),
            )
        )
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _fmt(x: Any) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{float(x):.6g}"


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _main() -> None:
    p = argparse.ArgumentParser(description="Chain-aware cost vs quality table")
    p.add_argument("--direct-qpu-csv", required=True)
    p.add_argument("--chainaware-c1-per-bank-csv", required=True)
    p.add_argument("--chainaware-c2-per-bank-csv", default=None)
    p.add_argument("--chainaware-greedy-per-bank-csv", default=None)
    p.add_argument("--greedy-chain-aware-mode", default="greedy_score_top_k")
    p.add_argument("--align-bank-ids", action="store_true", default=True)
    p.add_argument("--no-align-bank-ids", dest="align_bank_ids", action="store_false")
    p.add_argument("--out-csv", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", required=True)
    args = p.parse_args()
    build_cost_quality_summary(
        direct_qpu_csv=args.direct_qpu_csv,
        chainaware_c1_per_bank_csv=args.chainaware_c1_per_bank_csv,
        chainaware_c2_per_bank_csv=args.chainaware_c2_per_bank_csv,
        chainaware_greedy_per_bank_csv=args.chainaware_greedy_per_bank_csv,
        greedy_chain_aware_mode=args.greedy_chain_aware_mode,
        align_bank_ids=bool(args.align_bank_ids),
        out_csv=args.out_csv,
        out_json=args.out_json,
        out_md=args.out_md,
    )


if __name__ == "__main__":
    _main()
