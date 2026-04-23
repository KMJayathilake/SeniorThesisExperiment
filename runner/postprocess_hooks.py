"""Merge QPU postprocessing report into runner evaluation dicts (additive columns)."""

from __future__ import annotations

from typing import Any

from postprocess.types import PostprocessReport


def merge_postprocess_report(evaluated: dict[str, Any], report: PostprocessReport) -> dict[str, Any]:
    """Append post_* fields; keep original keys (raw QPU / legacy verification)."""
    out = dict(evaluated)
    out["post_enabled"] = True
    w = report.winner
    if w:
        out["post_winner_candidate_id"] = w.candidate_id
        out["post_winner_feasible"] = bool(w.feasible)
        out["post_winner_logical_energy"] = float(w.logical_energy)
        out["post_winner_full_unsat_count"] = int(w.verification.full_unsat_count)
        out["post_winner_accepted_thesis"] = bool(w.verification.accepted_thesis)
        out["qpu_found_verified_post"] = bool(w.feasible)
        if w.feasible and w.verification.logical_energy is not None:
            out["qpu_best_verified_energy_post"] = float(w.verification.logical_energy)
        else:
            out["qpu_best_verified_energy_post"] = None
        if w.verification.hamming_to_x_true is not None:
            out["qpu_best_verified_hamming_post"] = int(w.verification.hamming_to_x_true)
        else:
            out["qpu_best_verified_hamming_post"] = None
    else:
        out["post_winner_candidate_id"] = None
        out["post_winner_feasible"] = False
        out["post_winner_logical_energy"] = None
        out["post_winner_full_unsat_count"] = None
        out["post_winner_accepted_thesis"] = False
        out["qpu_found_verified_post"] = False
        out["qpu_best_verified_energy_post"] = None
        out["qpu_best_verified_hamming_post"] = None

    timing_by_stage: dict[str, float] = {}
    for t in report.timings:
        timing_by_stage[t.stage] = float(timing_by_stage.get(t.stage, 0.0) + float(t.duration_ms))
    out["post_pipeline_timings_ms"] = float(sum(t.duration_ms for t in report.timings))
    out["post_time_chain_repair_ms"] = float(timing_by_stage.get("chain_repair", 0.0))
    out["post_time_deduplicate_ms"] = float(timing_by_stage.get("deduplicate", 0.0))
    out["post_time_steepest_descent_ms"] = float(timing_by_stage.get("steepest_descent", 0.0))
    out["post_time_mqc_ms"] = float(timing_by_stage.get("mqc", 0.0))
    out["post_time_rmqc_ms"] = float(timing_by_stage.get("rmqc", 0.0))
    out["post_time_verify_ms"] = float(timing_by_stage.get("verify", 0.0))
    out["post_time_rank_ms"] = float(timing_by_stage.get("rank", 0.0))
    out["post_raw_sample_count"] = int(report.raw_sample_count)
    out["post_after_dedup_count"] = int(report.after_dedup_count)
    out["post_candidate_count"] = int(len(report.ranked))
    out["post_feasible_count"] = int(sum(1 for c in report.ranked if c.feasible))
    stage_totals = report.diagnostics.get("stage_total_counts", {}) if isinstance(report.diagnostics, dict) else {}
    stage_feasible = report.diagnostics.get("stage_feasible_counts", {}) if isinstance(report.diagnostics, dict) else {}
    for stage in ("raw", "steepest", "mqc", "rmqc"):
        out[f"post_stage_total_{stage}"] = int(stage_totals.get(stage, 0))
        out[f"post_stage_feasible_{stage}"] = int(stage_feasible.get(stage, 0))
    stage_best = report.diagnostics.get("stage_best", {}) if isinstance(report.diagnostics, dict) else {}
    for stage in ("raw", "steepest", "mqc", "rmqc"):
        sb = stage_best.get(stage, {})
        out[f"post_stage_best_{stage}_candidate_id"] = sb.get("candidate_id")
        out[f"post_stage_best_{stage}_feasible"] = bool(sb.get("feasible", False))
        out[f"post_stage_best_{stage}_energy"] = sb.get("logical_energy")
        out[f"post_stage_best_{stage}_num_original_violations"] = sb.get("num_original_violations")
        out[f"post_stage_best_{stage}_num_gadget_violations"] = sb.get("num_gadget_violations")
        out[f"post_stage_best_{stage}_accepted_thesis"] = bool(sb.get("accepted_thesis", False))
        out[f"post_stage_best_{stage}_reduced_violation_flag"] = (
            0 if sb.get("reduced_ok", False) else (1 if sb else None)
        )
        out[f"post_stage_best_{stage}_num_unary_violations"] = (
            0 if sb.get("unary_ok", False) else (1 if sb else None)
        )
        out[f"post_stage_best_{stage}_num_encoding_violations"] = (
            0 if sb.get("encoding_ok", False) else (1 if sb else None)
        )
        out[f"post_stage_best_{stage}_full_unsat_rate"] = sb.get("full_unsat_rate")
        out[f"post_stage_best_{stage}_hamming_to_x_true"] = sb.get("hamming_to_x_true")
    return out


def postprocess_options_from_cfg(cfg: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Return (enabled, options dict) from runner JSON config."""
    sec = cfg.get("postprocess") or {}
    enabled = bool(sec.get("enabled", False))
    return enabled, sec
