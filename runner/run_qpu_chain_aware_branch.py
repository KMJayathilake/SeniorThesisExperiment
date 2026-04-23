"""Run chain-aware QPU branch-and-solve pilots (c=1 or c=2 logical residual branches)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from postprocess.pipeline import (
    legacy_evaluate_branch_partial,
    postprocess_config_from_dict,
    run_postprocessing_pipeline,
)
from qubo.build import QUBOBuildConfig, build_residual_qubo
from runner.postprocess_hooks import merge_postprocess_report
from runner.run_qpu_pilot import (
    _classify_submit_failure,
    _filter_supported_sampler_kwargs,
    _find_bank_file,
    _reconstruct,
    _expand_qpu_setting_grid,
    _model_to_bqm,
)


def run_qpu_chain_aware_branch(config_path: str) -> dict[str, Any]:
    """Run branch-and-solve on selected banks and compare against baselines."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    pilot = json.loads(Path(cfg["pilot_bank_json"]).read_text(encoding="utf-8"))
    bank_dir = Path(cfg["bank_dir"])

    out_branch_csv = Path(cfg["output"]["per_branch_csv"])
    out_bank_csv = Path(cfg["output"]["per_bank_csv"])
    out_compare_csv = Path(cfg["output"]["compare_csv"])
    out_summary_json = Path(cfg["output"]["summary_json"])
    out_json_dir = Path(cfg["output"]["detail_json_dir"])
    for p in [out_branch_csv, out_bank_csv, out_compare_csv, out_summary_json, out_json_dir]:
        p.parent.mkdir(parents=True, exist_ok=True)
    out_json_dir.mkdir(parents=True, exist_ok=True)

    token = cfg.get("dwave", {}).get("token") or os.environ.get(cfg.get("dwave", {}).get("token_env", "DWAVE_API_TOKEN"))
    if not token:
        raise ValueError("D-Wave token not provided (config token or environment token_env)")

    try:
        import dimod  # type: ignore
        from dwave.system import DWaveSampler, EmbeddingComposite  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"QPU dependencies missing: {exc}") from exc

    solver_name = cfg.get("dwave", {}).get("solver_name")
    raw_sampler = DWaveSampler(token=token, solver=solver_name) if solver_name else DWaveSampler(token=token)
    sampler = EmbeddingComposite(raw_sampler)
    solver_identity = str(getattr(getattr(raw_sampler, "solver", None), "identity", ""))

    qubo_cfg = QUBOBuildConfig(**cfg["qubo"])
    qpu_grid = _expand_qpu_setting_grid(cfg.get("qpu", {}))
    branch_depth = int(cfg.get("branch_depth", 1))
    if branch_depth not in (1, 2):
        raise ValueError("branch_depth must be 1 or 2")

    per_branch_rows: list[dict[str, Any]] = []
    per_bank_rows: list[dict[str, Any]] = []

    for instance in pilot["instances"]:
        bank_id = str(instance["bank_id"])
        bank_file = _find_bank_file(bank_dir, bank_id)
        bank = json.loads(bank_file.read_text(encoding="utf-8"))
        full_system, bp_result, x_true = _reconstruct(bank)

        built = build_residual_qubo(bp_result, qubo_cfg)
        base_bqm = _model_to_bqm(built.model, dimod)
        baseline_N_total = int(built.model.variable_count)
        baseline_counts = _subproblem_counts(base_bqm, built.instance.variable_map)

        if branch_depth == 1:
            branch_plans = _branch_plans_c1(bp_result=bp_result, built=built, bqm=base_bqm)
        else:
            branch_plans = _branch_plans_c2(bp_result=bp_result, built=built, bqm=base_bqm)

        bank_rows: list[dict[str, Any]] = []
        row_counter = 0
        for plan in branch_plans:
            branch_fixed: dict[int, int] = plan["branch_fixed"]
            selected_meta: dict[str, Any] = plan["selected_meta"]

            bqm_branch = base_bqm.copy()
            skip_reason: str | None = None
            sub_counts = dict(baseline_counts)
            for qv, val in branch_fixed.items():
                if int(qv) not in set(bqm_branch.variables):
                    skip_reason = "InvalidBranchVariable"
                    break
            if skip_reason is None:
                for qv, val in branch_fixed.items():
                    bqm_branch.fix_variable(int(qv), int(val))
                sub_counts = _subproblem_counts(bqm_branch, built.instance.variable_map)
                if bqm_branch.num_variables == 0:
                    skip_reason = "EmptySubproblem"

            if skip_reason is not None:
                row = _base_branch_row(
                    bank_id=bank_id,
                    bank=bank,
                    solver_identity=solver_identity,
                    selected_meta=selected_meta,
                    branch_depth=branch_depth,
                    baseline_N_total=baseline_N_total,
                    baseline_Achain=baseline_counts["Achain"],
                    baseline_Axor=baseline_counts["Axor"],
                    baseline_Aenc=baseline_counts["Aenc"],
                    qpu_setting={"chain_strength": None, "num_reads": None, "auto_scale": None},
                    sub_counts=sub_counts,
                )
                row["submit_status"] = "branch_skipped_invalid"
                row["submit_error_type"] = skip_reason
                row["submit_error_message"] = (
                    "selected branch variable not present in BQM"
                    if skip_reason == "InvalidBranchVariable"
                    else "subproblem has zero free variables after branch fixing"
                )
                row["branch_run_id"] = f"{bank_id}-r{row_counter}"
                row_counter += 1
                bank_rows.append(row)
                per_branch_rows.append(row)
                _write_detail_row(out_json_dir=out_json_dir, row=row)
                continue

            for qpu_setting in qpu_grid:
                sample_kwargs: dict[str, Any] = {
                    "num_reads": int(qpu_setting["num_reads"]),
                    "chain_strength": float(qpu_setting["chain_strength"]),
                }
                nsrt = int(qpu_setting.get("num_spin_reversal_transforms", 0))
                if nsrt > 0:
                    sample_kwargs["num_spin_reversal_transforms"] = nsrt
                if "auto_scale" in qpu_setting:
                    sample_kwargs["auto_scale"] = bool(qpu_setting["auto_scale"])
                sample_kwargs = _filter_supported_sampler_kwargs(raw_sampler, sample_kwargs)

                row = _base_branch_row(
                    bank_id=bank_id,
                    bank=bank,
                    solver_identity=solver_identity,
                    selected_meta=selected_meta,
                    branch_depth=branch_depth,
                    baseline_N_total=baseline_N_total,
                    baseline_Achain=baseline_counts["Achain"],
                    baseline_Axor=baseline_counts["Axor"],
                    baseline_Aenc=baseline_counts["Aenc"],
                    qpu_setting=qpu_setting,
                    sub_counts=sub_counts,
                )
                row["num_reads"] = int(sample_kwargs["num_reads"])
                row["auto_scale"] = bool(sample_kwargs.get("auto_scale", True))
                row["num_spin_reversal_transforms"] = int(sample_kwargs.get("num_spin_reversal_transforms", 0))
                row["branch_run_id"] = f"{bank_id}-r{row_counter}"
                row_counter += 1

                try:
                    t0 = time.perf_counter()
                    sampleset = sampler.sample(bqm_branch, **sample_kwargs)
                    elapsed = time.perf_counter() - t0
                    evaluated = _evaluate_branch_samples(
                        sampleset=sampleset,
                        built=built,
                        bp_result=bp_result,
                        full_system=full_system,
                        x_true=x_true,
                        fixed_assignments=branch_fixed,
                        logical_bqm_branch=bqm_branch,
                        postprocess=cfg.get("postprocess"),
                    )
                    row.update(
                        {
                            "submit_status": "ok",
                            "qpu_runtime_sec": float(elapsed),
                            "qpu_best_energy": float(evaluated["best_energy"]),
                            "qpu_found_verified": bool(evaluated["found_verified"]),
                            "qpu_best_verified_energy": evaluated["best_verified_energy"],
                            "qpu_best_verified_hamming": evaluated["best_verified_hamming"],
                            "qpu_accepted_rate_samples": float(evaluated["accepted_rate"]),
                            "qpu_reduced_pass_rate_samples": float(evaluated["reduced_pass_rate"]),
                            "qpu_mean_full_unsat_rate_samples": float(evaluated["mean_unsat_rate"]),
                            "qpu_mean_chain_break_fraction": evaluated["mean_chain_break_fraction"],
                        }
                    )
                    # Keep postprocess metrics additive in the main CSV row.
                    for k, v in evaluated.items():
                        if k.startswith("post_") or k.endswith("_post"):
                            row[k] = v
                except Exception as exc:  # pragma: no cover - depends on runtime backend behavior
                    row["submit_status"] = _classify_submit_failure(exc)
                    row["submit_error_type"] = type(exc).__name__
                    row["submit_error_message"] = str(exc)

                bank_rows.append(row)
                per_branch_rows.append(row)
                _write_detail_row(out_json_dir=out_json_dir, row=row)

        best_row = _select_best_bank_row(bank_rows)
        if best_row is not None:
            best_id = str(best_row["branch_run_id"])
            for r in bank_rows:
                r["is_winning_branch"] = str(r["branch_run_id"]) == best_id
            per_bank_rows.append(
                _bank_rollup(
                    bank_id=bank_id,
                    bank_rows=bank_rows,
                    winner=best_row,
                    branch_depth=branch_depth,
                    baseline_N_total=baseline_N_total,
                    baseline_Achain=baseline_counts["Achain"],
                    baseline_Axor=baseline_counts["Axor"],
                    baseline_Aenc=baseline_counts["Aenc"],
                )
            )
        else:
            per_bank_rows.append(
                _bank_rollup(
                    bank_id=bank_id,
                    bank_rows=bank_rows,
                    winner=None,
                    branch_depth=branch_depth,
                    baseline_N_total=baseline_N_total,
                    baseline_Achain=baseline_counts["Achain"],
                    baseline_Axor=baseline_counts["Axor"],
                    baseline_Aenc=baseline_counts["Aenc"],
                )
            )

    _write_csv(per_branch_rows, out_branch_csv)
    _write_csv(per_bank_rows, out_bank_csv)

    compare_df, summary = _build_comparison(
        per_bank_rows=per_bank_rows,
        direct_qpu_csv=cfg.get("baselines", {}).get("direct_qpu_csv"),
        sa_csv=cfg.get("baselines", {}).get("sa_csv"),
        branch_depth=branch_depth,
    )
    out_compare_csv.parent.mkdir(parents=True, exist_ok=True)
    compare_df.to_csv(out_compare_csv, index=False)
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    out_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _branch_plans_c1(*, bp_result, built, bqm) -> list[dict[str, Any]]:
    residual = bp_result.reduced_system
    if residual is None:
        raise ValueError("bp_result.reduced_system required for branch selection")
    selected = _select_branch_variable(bp_result=bp_result, built=built, bqm=bqm)
    u = int(selected["selected_local_residual_idx"])
    q = int(built.residual_to_qubo[u])
    g = int(residual.residual_index_map[u])
    out: list[dict[str, Any]] = []
    for val in (0, 1):
        out.append(
            {
                "branch_fixed": {q: int(val)},
                "selected_meta": {
                    "branch_depth": 1,
                    "selected_local_residual_idx": u,
                    "selected_global_bit_idx": g,
                    "selected_qubo_var_idx": q,
                    "selected_score": float(selected["selected_score"]),
                    "selection_rule": str(selected["selection_rule"]),
                    "branch_value": int(val),
                    "branch_value_2": None,
                    "selected_local_residual_idx_2": None,
                    "selected_global_bit_idx_2": None,
                    "selected_qubo_var_idx_2": None,
                    "selected_score_2": None,
                },
            }
        )
    return out


def _branch_plans_c2(*, bp_result, built, bqm) -> list[dict[str, Any]]:
    residual = bp_result.reduced_system
    if residual is None:
        raise ValueError("bp_result.reduced_system required for branch selection")
    r = int(residual.residual_index_map.size)
    if r < 2:
        raise ValueError("branch_depth=2 requires at least two residual logical variables")
    pair = _select_two_branch_variables(bp_result=bp_result, built=built, bqm=bqm)
    u1, s1 = pair[0]
    u2, s2 = pair[1]
    q1 = int(built.residual_to_qubo[u1])
    q2 = int(built.residual_to_qubo[u2])
    g1 = int(residual.residual_index_map[u1])
    g2 = int(residual.residual_index_map[u2])
    rule = (
        "top-2 distinct locals by max(2*check_participation + 1.5*high_weight_participation + "
        "qubo_degree + 0.25*abs_linear)"
    )
    out: list[dict[str, Any]] = []
    for v1 in (0, 1):
        for v2 in (0, 1):
            out.append(
                {
                    "branch_fixed": {q1: int(v1), q2: int(v2)},
                    "selected_meta": {
                        "branch_depth": 2,
                        "selected_local_residual_idx": int(u1),
                        "selected_global_bit_idx": g1,
                        "selected_qubo_var_idx": q1,
                        "selected_score": float(s1),
                        "selection_rule": rule,
                        "branch_value": int(v1),
                        "branch_value_2": int(v2),
                        "selected_local_residual_idx_2": int(u2),
                        "selected_global_bit_idx_2": g2,
                        "selected_qubo_var_idx_2": q2,
                        "selected_score_2": float(s2),
                    },
                }
            )
    return out


def _select_two_branch_variables(*, bp_result, built, bqm) -> list[tuple[int, float]]:
    residual = bp_result.reduced_system
    if residual is None:
        raise ValueError("bp_result.reduced_system required")
    r = int(residual.residual_index_map.size)
    supports = [tuple(int(u) for u in row.support) for row in residual.reduced_rows]
    scores = _score_residual_variables(
        residual_size=r,
        supports=supports,
        residual_to_qubo=built.residual_to_qubo,
        bqm=bqm,
    )
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ranked) < 2:
        raise ValueError("need at least two scored residual variables")
    return [ranked[0], ranked[1]]


def _select_branch_variable(*, bp_result, built, bqm) -> dict[str, Any]:
    residual = bp_result.reduced_system
    if residual is None:
        raise ValueError("bp_result.reduced_system required for branch selection")
    r = int(residual.residual_index_map.size)
    supports = [tuple(int(u) for u in row.support) for row in residual.reduced_rows]
    scores = _score_residual_variables(
        residual_size=r,
        supports=supports,
        residual_to_qubo=built.residual_to_qubo,
        bqm=bqm,
    )
    best_local, best_score = max(scores.items(), key=lambda kv: kv[1])
    return {
        "selected_local_residual_idx": int(best_local),
        "selected_score": float(best_score),
        "selection_rule": "max(2*check_participation + 1.5*high_weight_participation + qubo_degree + 0.25*abs_linear)",
    }


def _score_residual_variables(
    *,
    residual_size: int,
    supports: list[tuple[int, ...]],
    residual_to_qubo: np.ndarray,
    bqm,
) -> dict[int, float]:
    participation = [0.0] * residual_size
    high_weight = [0.0] * residual_size
    for support in supports:
        w = len(support)
        for u in support:
            if 0 <= u < residual_size:
                participation[u] += 1.0
                if w >= 3:
                    high_weight[u] += float(w - 2)

    scores: dict[int, float] = {}
    for u in range(residual_size):
        q = int(residual_to_qubo[u])
        degree = float(len(bqm.adj.get(q, {})))
        linear_abs = abs(float(bqm.linear.get(q, 0.0)))
        score = 2.0 * participation[u] + 1.5 * high_weight[u] + degree + 0.25 * linear_abs
        scores[u] = float(score)
    return scores


def _base_branch_row(
    *,
    bank_id: str,
    bank: dict[str, Any],
    solver_identity: str,
    selected_meta: dict[str, Any],
    branch_depth: int,
    baseline_N_total: int,
    baseline_Achain: int,
    baseline_Axor: int,
    baseline_Aenc: int,
    qpu_setting: dict[str, Any],
    sub_counts: dict[str, Any],
) -> dict[str, Any]:
    meta = selected_meta
    row: dict[str, Any] = {
        "bank_id": bank_id,
        "instance_source_type": str(bank.get("instance_source_type", "unknown")),
        "branch_depth": int(branch_depth),
        "baseline_N_total": int(baseline_N_total),
        "baseline_Achain": int(baseline_Achain),
        "baseline_Axor": int(baseline_Axor),
        "baseline_Aenc": int(baseline_Aenc),
        "selected_local_residual_idx": int(meta["selected_local_residual_idx"]),
        "selected_global_bit_idx": int(meta["selected_global_bit_idx"]),
        "selected_qubo_var_idx": int(meta["selected_qubo_var_idx"]),
        "selection_score": float(meta["selected_score"]),
        "selection_rule": str(meta["selection_rule"]),
        "branch_value": meta.get("branch_value"),
        "branch_value_2": meta.get("branch_value_2"),
        "selected_local_residual_idx_2": meta.get("selected_local_residual_idx_2"),
        "selected_global_bit_idx_2": meta.get("selected_global_bit_idx_2"),
        "selected_qubo_var_idx_2": meta.get("selected_qubo_var_idx_2"),
        "selection_score_2": meta.get("selected_score_2"),
        "chain_strength": qpu_setting.get("chain_strength"),
        "num_reads": qpu_setting.get("num_reads"),
        "num_spin_reversal_transforms": int(qpu_setting.get("num_spin_reversal_transforms", 0))
        if qpu_setting.get("num_spin_reversal_transforms") is not None
        else None,
        "auto_scale": qpu_setting.get("auto_scale"),
        "qpu_solver_identity": solver_identity,
        "subproblem_N_total": int(sub_counts["N_total"]),
        "subproblem_Achain": int(sub_counts["Achain"]),
        "subproblem_Axor": int(sub_counts["Axor"]),
        "subproblem_Aenc": int(sub_counts["Aenc"]),
        "qpu_runtime_sec": None,
        "qpu_best_energy": None,
        "qpu_found_verified": False,
        "qpu_best_verified_energy": None,
        "qpu_best_verified_hamming": None,
        "qpu_accepted_rate_samples": None,
        "qpu_reduced_pass_rate_samples": None,
        "qpu_mean_full_unsat_rate_samples": None,
        "qpu_mean_chain_break_fraction": None,
        "submit_status": "ok",
        "submit_error_type": "",
        "submit_error_message": "",
        "is_winning_branch": False,
        "branch_run_id": "",
    }
    return row


def _subproblem_counts(bqm, variable_map: tuple[Any, ...]) -> dict[str, int]:
    active = set(int(v) for v in bqm.variables)
    counts = {"N_total": len(active), "Achain": 0, "Axor": 0, "Aenc": 0}
    for idx in active:
        kind = variable_map[idx].kind
        if kind == "chain_ancilla":
            counts["Achain"] += 1
        elif kind == "product_ancilla":
            counts["Axor"] += 1
        elif kind == "encoding_ancilla":
            counts["Aenc"] += 1
    return counts


def _evaluate_branch_samples(
    *,
    sampleset,
    built,
    bp_result,
    full_system,
    x_true: np.ndarray,
    fixed_assignments: dict[int, int],
    logical_bqm_branch: Any,
    postprocess: dict[str, Any] | None = None,
) -> dict[str, Any]:
    legacy = legacy_evaluate_branch_partial(
        sampleset,
        fixed_assignments=fixed_assignments,
        built=built,
        bp_result=bp_result,
        full_system=full_system,
        x_true=x_true,
    )
    sec = postprocess or {}
    if not bool(sec.get("enabled", False)):
        legacy = dict(legacy)
        legacy["post_enabled"] = False
        return legacy

    rep = run_postprocessing_pipeline(
        logical_bqm=logical_bqm_branch,
        built=built,
        bp_result=bp_result,
        full_system=full_system,
        x_true=x_true,
        logical_sampleset=sampleset,
        partial_fixed_assignments=fixed_assignments,
        legacy_metrics=legacy,
        config=postprocess_config_from_dict(sec.get("config") or {}),
        export_csv=sec.get("export_report_csv"),
        export_json=sec.get("export_report_json"),
    )
    return merge_postprocess_report(legacy, rep)


def _select_best_bank_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    ok_rows = [r for r in rows if r.get("submit_status") == "ok"]
    if not ok_rows:
        return None
    return max(ok_rows, key=_bank_quality_key)


def _bank_quality_key(row: dict[str, Any]) -> tuple[float, float, float, float, float]:
    accepted = float(row.get("qpu_accepted_rate_samples") or 0.0)
    reduced = float(row.get("qpu_reduced_pass_rate_samples") or 0.0)
    found_verified = 1.0 if bool(row.get("qpu_found_verified")) else 0.0
    unsat = float(row.get("qpu_mean_full_unsat_rate_samples") or 1.0)
    hamming = row.get("qpu_best_verified_hamming")
    h_score = -float(hamming) if hamming is not None else -1e6
    return (accepted, reduced, found_verified, -unsat, h_score)


def _bank_rollup(
    bank_id: str,
    bank_rows: list[dict[str, Any]],
    winner: dict[str, Any] | None,
    *,
    branch_depth: int,
    baseline_N_total: int,
    baseline_Achain: int,
    baseline_Axor: int,
    baseline_Aenc: int,
) -> dict[str, Any]:
    runtime_sum = float(sum(float(r.get("qpu_runtime_sec") or 0.0) for r in bank_rows))
    submission_count = int(sum(1 for r in bank_rows if r.get("submit_status") == "ok"))
    out = {
        "bank_id": bank_id,
        "branch_depth": int(branch_depth),
        "baseline_N_total": int(baseline_N_total),
        "baseline_Achain": int(baseline_Achain),
        "baseline_Axor": int(baseline_Axor),
        "baseline_Aenc": int(baseline_Aenc),
        "qpu_submission_count": submission_count,
        "qpu_total_runtime_sec": runtime_sum,
        "selected_local_residual_idx": winner.get("selected_local_residual_idx") if winner else None,
        "selected_global_bit_idx": winner.get("selected_global_bit_idx") if winner else None,
        "selected_qubo_var_idx": winner.get("selected_qubo_var_idx") if winner else None,
        "selected_local_residual_idx_2": winner.get("selected_local_residual_idx_2") if winner else None,
        "selected_global_bit_idx_2": winner.get("selected_global_bit_idx_2") if winner else None,
        "selected_qubo_var_idx_2": winner.get("selected_qubo_var_idx_2") if winner else None,
        "winning_branch_value": winner.get("branch_value") if winner else None,
        "winning_branch_value_2": winner.get("branch_value_2") if winner else None,
        "winning_chain_strength": winner.get("chain_strength") if winner else None,
        "winning_auto_scale": winner.get("auto_scale") if winner else None,
        "winning_subproblem_N_total": winner.get("subproblem_N_total") if winner else None,
        "winning_subproblem_Achain": winner.get("subproblem_Achain") if winner else None,
        "winning_subproblem_Axor": winner.get("subproblem_Axor") if winner else None,
        "winning_subproblem_Aenc": winner.get("subproblem_Aenc") if winner else None,
        "chainaware_accepted_rate": winner.get("qpu_accepted_rate_samples") if winner else None,
        "chainaware_reduced_pass_rate": winner.get("qpu_reduced_pass_rate_samples") if winner else None,
        "chainaware_full_unsat_rate": winner.get("qpu_mean_full_unsat_rate_samples") if winner else None,
        "chainaware_hamming": winner.get("qpu_best_verified_hamming") if winner else None,
        "chainaware_found_verified": winner.get("qpu_found_verified") if winner else False,
        # Postprocess-aware winner diagnostics (additive; legacy columns remain unchanged).
        "post_enabled": winner.get("post_enabled") if winner else False,
        "chainaware_post_winner_accepted_thesis": winner.get("post_winner_accepted_thesis") if winner else False,
        "chainaware_post_winner_feasible": winner.get("post_winner_feasible") if winner else False,
        "chainaware_post_full_unsat_count": winner.get("post_winner_full_unsat_count") if winner else None,
        "chainaware_post_energy": winner.get("qpu_best_verified_energy_post") if winner else None,
        "chainaware_post_hamming": winner.get("qpu_best_verified_hamming_post") if winner else None,
        "chainaware_post_found_verified": winner.get("qpu_found_verified_post") if winner else False,
        "chainaware_post_pipeline_timings_ms": winner.get("post_pipeline_timings_ms") if winner else None,
    }
    return out


def _build_comparison(
    *,
    per_bank_rows: list[dict[str, Any]],
    direct_qpu_csv: str | None,
    sa_csv: str | None,
    branch_depth: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    base = pd.DataFrame(per_bank_rows).copy()
    if base.empty:
        return base, {"sample_count": 0, "branch_depth": int(branch_depth)}

    merged = base
    if direct_qpu_csv:
        direct = pd.read_csv(direct_qpu_csv)
        direct_best = (
            direct.sort_values(
                ["qpu_accepted_rate_samples", "qpu_reduced_pass_rate_samples", "qpu_mean_full_unsat_rate_samples"],
                ascending=[False, False, True],
            )
            .groupby("bank_id", as_index=False)
            .head(1)
            .rename(
                columns={
                    "qpu_accepted_rate_samples": "direct_qpu_accepted_rate",
                    "qpu_reduced_pass_rate_samples": "direct_qpu_reduced_pass_rate",
                    "qpu_mean_full_unsat_rate_samples": "direct_qpu_full_unsat_rate",
                    "qpu_best_verified_hamming": "direct_qpu_hamming",
                }
            )
        )
        merged = merged.merge(
            direct_best[
                [
                    "bank_id",
                    "direct_qpu_accepted_rate",
                    "direct_qpu_reduced_pass_rate",
                    "direct_qpu_full_unsat_rate",
                    "direct_qpu_hamming",
                ]
            ],
            on="bank_id",
            how="left",
        )
    if sa_csv:
        sa = pd.read_csv(sa_csv)
        sa_by_bank = (
            sa.groupby("bank_id", as_index=False)
            .agg(
                sa_accepted_rate=("accepted", "mean"),
                sa_reduced_pass_rate=("reduced_verify_pass", "mean"),
                sa_full_unsat_rate=("full_syndrome_unsat_rate", "mean"),
                sa_hamming=("hamming_to_x_true", "median"),
            )
        )
        merged = merged.merge(sa_by_bank, on="bank_id", how="left")

    if "direct_qpu_accepted_rate" in merged.columns:
        merged["delta_chainaware_minus_direct_accept"] = merged["chainaware_accepted_rate"] - merged["direct_qpu_accepted_rate"]
        merged["delta_chainaware_minus_direct_reduced"] = (
            merged["chainaware_reduced_pass_rate"] - merged["direct_qpu_reduced_pass_rate"]
        )
        merged["delta_chainaware_minus_direct_unsat"] = (
            merged["chainaware_full_unsat_rate"] - merged["direct_qpu_full_unsat_rate"]
        )
    if "sa_accepted_rate" in merged.columns:
        merged["delta_chainaware_minus_sa_accept"] = merged["chainaware_accepted_rate"] - merged["sa_accepted_rate"]
        merged["delta_chainaware_minus_sa_reduced"] = merged["chainaware_reduced_pass_rate"] - merged["sa_reduced_pass_rate"]
        merged["delta_chainaware_minus_sa_unsat"] = merged["chainaware_full_unsat_rate"] - merged["sa_full_unsat_rate"]

    summary = {
        "branch_depth": int(branch_depth),
        "sample_count": int(len(merged)),
        "mean_chainaware_accept": _safe_mean(merged, "chainaware_accepted_rate"),
        "mean_chainaware_reduced": _safe_mean(merged, "chainaware_reduced_pass_rate"),
        "mean_chainaware_unsat": _safe_mean(merged, "chainaware_full_unsat_rate"),
        "mean_qpu_submissions_per_bank": _safe_mean(merged, "qpu_submission_count"),
        "mean_qpu_runtime_sec_per_bank": _safe_mean(merged, "qpu_total_runtime_sec"),
    }
    if "delta_chainaware_minus_direct_accept" in merged.columns:
        summary["mean_delta_chainaware_minus_direct_accept"] = _safe_mean(merged, "delta_chainaware_minus_direct_accept")
        summary["mean_delta_chainaware_minus_direct_reduced"] = _safe_mean(
            merged, "delta_chainaware_minus_direct_reduced"
        )
        summary["mean_delta_chainaware_minus_direct_unsat"] = _safe_mean(merged, "delta_chainaware_minus_direct_unsat")
    if "delta_chainaware_minus_sa_accept" in merged.columns:
        summary["mean_delta_chainaware_minus_sa_accept"] = _safe_mean(merged, "delta_chainaware_minus_sa_accept")
        summary["mean_delta_chainaware_minus_sa_reduced"] = _safe_mean(merged, "delta_chainaware_minus_sa_reduced")
        summary["mean_delta_chainaware_minus_sa_unsat"] = _safe_mean(merged, "delta_chainaware_minus_sa_unsat")
    return merged.sort_values("bank_id").copy(), summary


def _safe_mean(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns or len(df) == 0:
        return 0.0
    return float(pd.to_numeric(df[col], errors="coerce").mean())


def _write_detail_row(*, out_json_dir: Path, row: dict[str, Any]) -> None:
    bank_id = str(row["bank_id"])
    rid = str(row["branch_run_id"])
    path = out_json_dir / f"{bank_id}-{rid}.json"
    path.write_text(json.dumps(row, indent=2), encoding="utf-8")


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run chain-aware QPU branch pilot (branch_depth 1 or 2)")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run_qpu_chain_aware_branch(args.config)


if __name__ == "__main__":
    _main()

