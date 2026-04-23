"""CSV/JSON export for postprocessing reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from postprocess.types import PostprocessReport, RankedCandidate


def ranked_to_row(c: RankedCandidate) -> dict[str, Any]:
    return {
        "candidate_id": c.candidate_id,
        "stage": c.stage,
        "feasible": c.feasible,
        "num_original_violations": c.num_original_violations,
        "num_gadget_violations": c.num_gadget_violations,
        "logical_energy": c.logical_energy,
        "chain_break_fraction": c.chain_break_fraction,
        "num_occurrences": c.num_occurrences,
        "accepted_thesis": c.verification.accepted_thesis,
        "reduced_ok": c.verification.reduced_ok,
        "unary_ok": c.verification.unary_ok,
        "encoding_ok": c.verification.encoding_ok,
        "full_unsat_rate": c.verification.full_unsat_rate,
        "reason": c.verification.reason,
        "hamming_to_x_true": c.verification.hamming_to_x_true,
        "assignment": list(c.assignment),
        "variable_ids": list(c.variable_ids),
    }


def write_report_csv_json(
    report: PostprocessReport,
    *,
    csv_path: str | Path,
    json_path: str | Path,
) -> None:
    rows = [ranked_to_row(c) for c in report.ranked]
    if csv_path:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                for r in rows:
                    w.writerow(r)

    if not json_path:
        return
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "raw_sample_count": report.raw_sample_count,
        "after_chain_repair_count": report.after_chain_repair_count,
        "after_dedup_count": report.after_dedup_count,
        "after_steepest_count": report.after_steepest_count,
        "after_mqc_count": report.after_mqc_count,
        "after_rmqc_count": report.after_rmqc_count,
        "timings_ms": [{"stage": t.stage, "duration_ms": t.duration_ms} for t in report.timings],
        "diagnostics": _json_safe(report.diagnostics),
        "legacy_eval": _json_safe(report.legacy_eval),
        "winner": ranked_to_row(report.winner) if report.winner else None,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _json_safe(obj: Any) -> Any:
    """Convert diagnostics payloads into plain JSON-serializable structures."""
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    # numpy scalars / arrays and similar objects that expose tolist()
    if hasattr(obj, "tolist"):
        try:
            return _json_safe(obj.tolist())
        except Exception:
            pass
    return str(obj)
