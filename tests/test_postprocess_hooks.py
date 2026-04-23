from __future__ import annotations

from postprocess.types import PostprocessReport, RankedCandidate, StageTiming, VerificationResult
from runner.postprocess_hooks import merge_postprocess_report


def _candidate(candidate_id: str, stage: str, feasible: bool, energy: float) -> RankedCandidate:
    v = VerificationResult(
        feasible=feasible,
        accepted_thesis=feasible,
        reduced_ok=feasible,
        unary_ok=feasible,
        encoding_ok=feasible,
        full_unsat_count=0 if feasible else 1,
        full_unsat_rate=0.0 if feasible else 1.0,
        gadget_violation_count=0,
        reason="ok" if feasible else "violated",
        logical_energy=energy,
        hamming_to_x_true=0,
    )
    return RankedCandidate(
        candidate_id=candidate_id,
        stage=stage,
        feasible=feasible,
        num_original_violations=0 if feasible else 1,
        num_gadget_violations=0,
        logical_energy=energy,
        chain_break_fraction=0.0,
        num_occurrences=1,
        verification=v,
        assignment=(0, 1),
        variable_ids=(0, 1),
    )


def test_merge_postprocess_report_exports_stage_best_fields() -> None:
    raw = _candidate("raw_best", "raw", False, 10.0)
    steep = _candidate("steep_best", "steepest", True, 4.0)
    report = PostprocessReport(
        raw_sample_count=10,
        after_chain_repair_count=10,
        after_dedup_count=8,
        after_steepest_count=8,
        after_mqc_count=1,
        after_rmqc_count=0,
        winner=steep,
        ranked=[steep, raw],
        timings=[
            StageTiming(stage="chain_repair", duration_ms=2.0),
            StageTiming(stage="deduplicate", duration_ms=3.0),
            StageTiming(stage="steepest_descent", duration_ms=4.0),
            StageTiming(stage="mqc", duration_ms=5.0),
            StageTiming(stage="verify", duration_ms=1.0),
            StageTiming(stage="rank", duration_ms=0.5),
        ],
        diagnostics={
            "stage_total_counts": {"raw": 2, "steepest": 1, "mqc": 1, "rmqc": 0},
            "stage_feasible_counts": {"raw": 0, "steepest": 1, "mqc": 1, "rmqc": 0},
            "stage_best": {
                "raw": {
                    "candidate_id": "raw_best",
                    "feasible": False,
                    "logical_energy": 10.0,
                    "num_original_violations": 1,
                    "num_gadget_violations": 0,
                    "accepted_thesis": False,
                    "reduced_ok": False,
                    "unary_ok": False,
                    "encoding_ok": False,
                    "full_unsat_rate": 1.0,
                    "hamming_to_x_true": 3,
                },
                "steepest": {
                    "candidate_id": "steep_best",
                    "feasible": True,
                    "logical_energy": 4.0,
                    "num_original_violations": 0,
                    "num_gadget_violations": 0,
                    "accepted_thesis": True,
                    "reduced_ok": True,
                    "unary_ok": True,
                    "encoding_ok": True,
                    "full_unsat_rate": 0.0,
                    "hamming_to_x_true": 0,
                },
            },
        },
        legacy_eval=None,
    )
    merged = merge_postprocess_report({}, report)
    assert merged["post_stage_best_raw_candidate_id"] == "raw_best"
    assert merged["post_stage_best_raw_energy"] == 10.0
    assert merged["post_stage_best_raw_num_unary_violations"] == 1
    assert merged["post_stage_best_steepest_candidate_id"] == "steep_best"
    assert merged["post_stage_best_steepest_energy"] == 4.0
    assert merged["post_stage_best_steepest_num_unary_violations"] == 0
    assert merged["post_time_chain_repair_ms"] == 2.0
    assert merged["post_time_deduplicate_ms"] == 3.0
    assert merged["post_time_steepest_descent_ms"] == 4.0
    assert merged["post_time_mqc_ms"] == 5.0
    assert merged["post_time_rmqc_ms"] == 0.0
    assert merged["post_time_verify_ms"] == 1.0
    assert merged["post_time_rank_ms"] == 0.5
