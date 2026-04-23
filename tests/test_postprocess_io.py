from __future__ import annotations

import json

import numpy as np

from postprocess.io import write_report_csv_json
from postprocess.types import PostprocessReport, RankedCandidate, StageTiming, VerificationResult


def _candidate() -> RankedCandidate:
    v = VerificationResult(
        feasible=True,
        accepted_thesis=True,
        reduced_ok=True,
        unary_ok=True,
        encoding_ok=True,
        full_unsat_count=0,
        full_unsat_rate=0.0,
        gadget_violation_count=0,
        reason="ok",
        logical_energy=0.0,
        hamming_to_x_true=0,
    )
    return RankedCandidate(
        candidate_id="mqc_final",
        stage="mqc",
        feasible=True,
        num_original_violations=0,
        num_gadget_violations=0,
        logical_energy=0.0,
        chain_break_fraction=0.0,
        num_occurrences=1,
        verification=v,
        assignment=(0, 1),
        variable_ids=(0, 1),
    )


def test_write_report_json_handles_numpy_diagnostics(tmp_path) -> None:
    report = PostprocessReport(
        raw_sample_count=2,
        after_chain_repair_count=2,
        after_dedup_count=2,
        after_steepest_count=2,
        after_mqc_count=1,
        after_rmqc_count=1,
        winner=_candidate(),
        ranked=[_candidate()],
        timings=[StageTiming(stage="mqc", duration_ms=1.2)],
        diagnostics={
            "rmqc": {
                "round_samples": [np.array([0, 1], dtype=np.int8)],
                "final_energy": np.float64(0.0),
            }
        },
        legacy_eval={"ok": np.int64(1)},
    )
    csv_path = tmp_path / "cands.csv"
    json_path = tmp_path / "report.json"
    write_report_csv_json(report, csv_path=csv_path, json_path=json_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["diagnostics"]["rmqc"]["round_samples"] == [[0, 1]]
    assert payload["legacy_eval"]["ok"] == 1
