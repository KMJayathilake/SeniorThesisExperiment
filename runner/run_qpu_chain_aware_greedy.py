"""Chain-aware QPU with greedy (budgeted) c=2 branching: rank four logical branches, QPU only top-k."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from qubo.build import QUBOBuildConfig, build_residual_qubo
from runner.run_qpu_chain_aware_branch import (
    _bank_rollup,
    _base_branch_row,
    _branch_plans_c2,
    _build_comparison,
    _evaluate_branch_samples,
    _select_best_bank_row,
    _subproblem_counts,
    _write_csv,
    _write_detail_row,
)
from runner.run_qpu_pilot import (
    _classify_submit_failure,
    _filter_supported_sampler_kwargs,
    _find_bank_file,
    _reconstruct,
    _expand_qpu_setting_grid,
    _model_to_bqm,
)

GREEDY_MODE = "greedy_score_top_k"


def greedy_structural_score(sub_counts: dict[str, int]) -> float:
    """Higher is better: prefer smaller residual BQM and fewer ancillas (cheap structural proxy)."""
    return -(
        float(sub_counts["N_total"])
        + 0.15 * float(sub_counts["Achain"])
        + 0.08 * float(sub_counts["Axor"])
        + 0.05 * float(sub_counts["Aenc"])
    )


def run_qpu_chain_aware_greedy(config_path: str) -> dict[str, Any]:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    pilot = json.loads(Path(cfg["pilot_bank_json"]).read_text(encoding="utf-8"))
    bank_dir = Path(cfg["bank_dir"])
    top_k = int(cfg.get("greedy_top_k", 2))
    if top_k < 1 or top_k > 4:
        raise ValueError("greedy_top_k must be in 1..4")
    log_pruned = bool(cfg.get("greedy_log_pruned_rows", False))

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
    branch_depth = 2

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

        try:
            branch_plans = _branch_plans_c2(bp_result=bp_result, built=built, bqm=base_bqm)
        except ValueError:
            branch_plans = []

        # Score all four conceptual branches; rank 0 = best structural score among valid.
        plan_entries: list[dict[str, Any]] = []
        for plan in branch_plans:
            branch_fixed: dict[int, int] = plan["branch_fixed"]
            selected_meta: dict[str, Any] = plan["selected_meta"]
            skip_reason: str | None = None
            sub_counts = dict(baseline_counts)
            for qv, val in branch_fixed.items():
                if int(qv) not in set(base_bqm.variables):
                    skip_reason = "InvalidBranchVariable"
                    break
            if skip_reason is None:
                bqm_try = base_bqm.copy()
                for qv, val in branch_fixed.items():
                    bqm_try.fix_variable(int(qv), int(val))
                sub_counts = _subproblem_counts(bqm_try, built.instance.variable_map)
                if bqm_try.num_variables == 0:
                    skip_reason = "EmptySubproblem"
            score: float | None = None
            if skip_reason is None:
                score = greedy_structural_score(sub_counts)
            plan_entries.append(
                {
                    "plan": plan,
                    "branch_fixed": branch_fixed,
                    "selected_meta": selected_meta,
                    "skip_reason": skip_reason,
                    "sub_counts": sub_counts,
                    "score": score,
                }
            )

        valid_entries = [e for e in plan_entries if e["score"] is not None]
        valid_entries.sort(key=lambda e: float(e["score"]), reverse=True)
        struct_rank_by_plan_id: dict[int, int] = {id(e["plan"]): r for r, e in enumerate(valid_entries)}
        kept_plan_ids = {id(e["plan"]) for e in valid_entries[:top_k]}

        def _annotate_greedy_fields(row: dict[str, Any], *, entry: dict[str, Any]) -> None:
            row["chain_aware_mode"] = GREEDY_MODE
            row["greedy_top_k"] = top_k
            row["greedy_structural_score"] = entry["score"]
            row["greedy_structural_rank"] = struct_rank_by_plan_id.get(id(entry["plan"]))
            row["greedy_kept_for_qpu"] = True

        bank_rows: list[dict[str, Any]] = []
        row_counter = 0

        if log_pruned:
            for e in plan_entries:
                if e["skip_reason"] is not None:
                    continue
                if id(e["plan"]) in kept_plan_ids:
                    continue
                meta = e["selected_meta"]
                pr = _base_branch_row(
                    bank_id=bank_id,
                    bank=bank,
                    solver_identity=solver_identity,
                    selected_meta=meta,
                    branch_depth=branch_depth,
                    baseline_N_total=baseline_N_total,
                    baseline_Achain=baseline_counts["Achain"],
                    baseline_Axor=baseline_counts["Axor"],
                    baseline_Aenc=baseline_counts["Aenc"],
                    qpu_setting={"chain_strength": None, "num_reads": None, "auto_scale": None},
                    sub_counts=e["sub_counts"],
                )
                pr["chain_aware_mode"] = GREEDY_MODE
                pr["greedy_top_k"] = top_k
                pr["greedy_structural_score"] = e["score"]
                pr["greedy_structural_rank"] = struct_rank_by_plan_id.get(id(e["plan"]))
                pr["greedy_kept_for_qpu"] = False
                pr["submit_status"] = "greedy_pruned"
                pr["submit_error_type"] = ""
                pr["submit_error_message"] = "not in top-k by greedy_structural_score"
                pr["branch_run_id"] = f"{bank_id}-prune-{row_counter}"
                row_counter += 1
                bank_rows.append(pr)
                per_branch_rows.append(pr)
                _write_detail_row(out_json_dir=out_json_dir, row=pr)

        for e in plan_entries:
            branch_fixed = e["branch_fixed"]
            selected_meta = e["selected_meta"]
            skip_reason = e["skip_reason"]
            sub_counts = e["sub_counts"]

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
                row["chain_aware_mode"] = GREEDY_MODE
                row["greedy_top_k"] = top_k
                row["greedy_structural_score"] = None
                row["greedy_structural_rank"] = None
                row["greedy_kept_for_qpu"] = False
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

            if id(e["plan"]) not in kept_plan_ids:
                continue

            bqm_branch = base_bqm.copy()
            for qv, val in branch_fixed.items():
                bqm_branch.fix_variable(int(qv), int(val))
            sub_counts = _subproblem_counts(bqm_branch, built.instance.variable_map)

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
                _annotate_greedy_fields(row, entry=e)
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
                except Exception as exc:  # pragma: no cover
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
                r["is_winning_branch"] = str(r["branch_run_id"]) == best_id and r.get("submit_status") == "ok"
            rollup = _bank_rollup(
                bank_id=bank_id,
                bank_rows=bank_rows,
                winner=best_row,
                branch_depth=branch_depth,
                baseline_N_total=baseline_N_total,
                baseline_Achain=baseline_counts["Achain"],
                baseline_Axor=baseline_counts["Axor"],
                baseline_Aenc=baseline_counts["Aenc"],
            )
            rollup["chain_aware_mode"] = GREEDY_MODE
            rollup["greedy_top_k"] = top_k
            per_bank_rows.append(rollup)
        else:
            for r in bank_rows:
                r["is_winning_branch"] = False
            rollup = _bank_rollup(
                bank_id=bank_id,
                bank_rows=bank_rows,
                winner=None,
                branch_depth=branch_depth,
                baseline_N_total=baseline_N_total,
                baseline_Achain=baseline_counts["Achain"],
                baseline_Axor=baseline_counts["Axor"],
                baseline_Aenc=baseline_counts["Aenc"],
            )
            rollup["chain_aware_mode"] = GREEDY_MODE
            rollup["greedy_top_k"] = top_k
            per_bank_rows.append(rollup)

    _write_csv(per_branch_rows, out_branch_csv)
    _write_csv(per_bank_rows, out_bank_csv)

    compare_df, summary = _build_comparison(
        per_bank_rows=per_bank_rows,
        direct_qpu_csv=cfg.get("baselines", {}).get("direct_qpu_csv"),
        sa_csv=cfg.get("baselines", {}).get("sa_csv"),
        branch_depth=branch_depth,
    )
    summary["chain_aware_mode"] = GREEDY_MODE
    summary["greedy_top_k"] = top_k
    out_compare_csv.parent.mkdir(parents=True, exist_ok=True)
    compare_df.to_csv(out_compare_csv, index=False)
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    out_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _main() -> None:
    parser = argparse.ArgumentParser(description="Chain-aware greedy QPU (top-k of four c=2 branches)")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run_qpu_chain_aware_greedy(args.config)


if __name__ == "__main__":
    _main()
