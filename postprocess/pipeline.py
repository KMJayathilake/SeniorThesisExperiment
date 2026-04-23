"""End-to-end QPU postprocessing orchestrator."""

from __future__ import annotations

from typing import Any

import numpy as np

from anneal.verify import verify_qubo_solution
from pipeline.contracts import BPResult, SparseParitySystem
from postprocess.chain_repair import logical_samples_to_sampleset, unembed_and_repair
from postprocess.greedy_refine import refine_with_steepest_descent
from postprocess.metrics import MetricsCollector, report_from_collector
from postprocess.mqc import mqc_reduce_samples
from postprocess.ranking import rank_candidates, ranking_key, verification_to_ranked
from postprocess.rmqc import rmqc
from postprocess.types import ChainRepairMode, LogicalSample, PostprocessConfig, PostprocessReport
from postprocess.verify import verify_residual_candidate
from qubo.build import BuiltResidualQUBO


def legacy_evaluate_sampleset(
    sampleset: Any,
    *,
    built: BuiltResidualQUBO,
    bp_result: BPResult,
    full_system: SparseParitySystem,
    x_true: np.ndarray | None,
) -> dict[str, Any]:
    """Same aggregates as runner.run_qpu_pilot._evaluate_samples (raw QPU, no postprocess)."""
    records = sampleset.record
    accepted_weight = 0
    reduced_weight = 0
    total_weight = 0
    unsat_weighted = 0.0
    best_verified_energy: float | None = None
    best_verified_hamming: int | None = None
    best_energy = float("inf")
    chain_break_values: list[float] = []

    for rec in records:
        sample_arr = np.asarray(rec.sample, dtype=np.int8)
        energy = float(rec.energy)
        occ = int(rec.num_occurrences)
        total_weight += occ
        best_energy = min(best_energy, energy)
        verified = verify_qubo_solution(
            bp_result=bp_result,
            full_system=full_system,
            built_qubo=built,
            qubo_assignment=sample_arr,
        )
        if verified.accepted:
            accepted_weight += occ
        if verified.reduced_ok:
            reduced_weight += occ
        unsat_weighted += float(verified.unsatisfied_full_rate) * occ
        if verified.accepted and (best_verified_energy is None or energy < best_verified_energy):
            best_verified_energy = energy
            best_verified_hamming = (
                int(np.sum(np.abs(verified.lifted_assignment - x_true))) if x_true is not None else None
            )

        if "chain_break_fraction" in records.dtype.names:
            chain_break_values.extend([float(rec.chain_break_fraction)] * occ)

    accepted_rate = float(accepted_weight / total_weight) if total_weight else 0.0
    reduced_rate = float(reduced_weight / total_weight) if total_weight else 0.0
    mean_unsat = float(unsat_weighted / total_weight) if total_weight else 0.0
    mean_chain_break = float(np.mean(chain_break_values)) if chain_break_values else None
    return {
        "best_energy": best_energy,
        "found_verified": best_verified_energy is not None,
        "best_verified_energy": best_verified_energy,
        "best_verified_hamming": best_verified_hamming,
        "accepted_rate": accepted_rate,
        "reduced_pass_rate": reduced_rate,
        "mean_unsat_rate": mean_unsat,
        "mean_chain_break_fraction": mean_chain_break,
    }


def _sampleset_to_arrays(sampleset: Any) -> tuple[list[np.ndarray], list[float], list[int], list[float | None]]:
    samples: list[np.ndarray] = []
    energies: list[float] = []
    occs: list[int] = []
    cbfs: list[float | None] = []
    variables = tuple(int(v) for v in sampleset.variables)
    order = {v: i for i, v in enumerate(variables)}
    for rec in sampleset.record:
        arr = np.zeros(len(variables), dtype=np.int8)
        for vi, val in zip(sampleset.variables, rec.sample):
            arr[order[int(vi)]] = int(val)
        samples.append(arr)
        energies.append(float(rec.energy))
        occs.append(int(rec.num_occurrences))
        if "chain_break_fraction" in sampleset.record.dtype.names:
            cbfs.append(float(rec.chain_break_fraction))
        else:
            cbfs.append(None)
    return samples, energies, occs, cbfs


def postprocess_config_from_dict(d: dict[str, Any] | None) -> PostprocessConfig:
    """Build PostprocessConfig from JSON/YAML-style dict (runner configs)."""
    from dataclasses import fields

    if not d:
        return PostprocessConfig()
    valid = {f.name for f in fields(PostprocessConfig)}
    kwargs: dict[str, Any] = {}
    for k, v in d.items():
        if k not in valid:
            continue
        if k == "chain_repair" and isinstance(v, str):
            kwargs[k] = ChainRepairMode(v)
        else:
            kwargs[k] = v
    return PostprocessConfig(**kwargs)


def expand_partial_assignment(
    sub_vec: np.ndarray,
    variable_ids: tuple[int, ...],
    n_total: int,
    fixed_assignments: dict[int, int],
) -> np.ndarray:
    """Map a sub-BQM sample to full QUBO assignment (branch-and-solve)."""
    full = np.zeros(int(n_total), dtype=np.int8)
    for k, v in fixed_assignments.items():
        full[int(k)] = int(v)
    for i, vid in enumerate(variable_ids):
        full[int(vid)] = int(sub_vec[i])
    return full


def legacy_evaluate_branch_partial(
    sampleset: Any,
    *,
    fixed_assignments: dict[int, int],
    built: BuiltResidualQUBO,
    bp_result: BPResult,
    full_system: SparseParitySystem,
    x_true: np.ndarray | None,
) -> dict[str, Any]:
    """Legacy metrics for a partial (subproblem) sampleset; matches branch runner logic."""
    records = sampleset.record
    vars_order = [int(v) for v in sampleset.variables]
    n_total = int(built.model.variable_count)
    accepted_weight = 0
    reduced_weight = 0
    total_weight = 0
    unsat_weighted = 0.0
    best_energy = float("inf")
    best_verified_energy: float | None = None
    best_verified_hamming: int | None = None
    chain_break_values: list[float] = []

    for rec in records:
        occ = int(rec.num_occurrences)
        total_weight += occ
        sample_full = expand_partial_assignment(
            np.asarray(rec.sample, dtype=np.int8),
            tuple(vars_order),
            n_total,
            fixed_assignments,
        )
        energy = float(rec.energy)
        best_energy = min(best_energy, energy)
        verified = verify_qubo_solution(
            bp_result=bp_result,
            full_system=full_system,
            built_qubo=built,
            qubo_assignment=sample_full,
        )
        if verified.accepted:
            accepted_weight += occ
        if verified.reduced_ok:
            reduced_weight += occ
        unsat_weighted += float(verified.unsatisfied_full_rate) * occ
        if verified.accepted and (best_verified_energy is None or energy < best_verified_energy):
            best_verified_energy = energy
            best_verified_hamming = (
                int(np.sum(np.abs(verified.lifted_assignment - x_true))) if x_true is not None else None
            )
        if "chain_break_fraction" in records.dtype.names:
            chain_break_values.extend([float(rec.chain_break_fraction)] * occ)

    accepted_rate = float(accepted_weight / total_weight) if total_weight else 0.0
    reduced_rate = float(reduced_weight / total_weight) if total_weight else 0.0
    mean_unsat = float(unsat_weighted / total_weight) if total_weight else 0.0
    mean_chain_break = float(np.mean(chain_break_values)) if chain_break_values else None
    return {
        "best_energy": best_energy,
        "found_verified": best_verified_energy is not None,
        "best_verified_energy": best_verified_energy,
        "best_verified_hamming": best_verified_hamming,
        "accepted_rate": accepted_rate,
        "reduced_pass_rate": reduced_rate,
        "mean_unsat_rate": mean_unsat,
        "mean_chain_break_fraction": mean_chain_break,
    }


def _dedupe_topk(
    samples: list[np.ndarray],
    energies: list[float],
    occs: list[int],
    top_k: int,
) -> tuple[list[np.ndarray], list[float], list[int]]:
    agg: dict[tuple[int, ...], list[float | int]] = {}
    for s, e, o in zip(samples, energies, occs):
        t = tuple(int(x) for x in s)
        if t not in agg:
            agg[t] = [float(e), int(o)]
        else:
            agg[t][1] = int(agg[t][1]) + int(o)
            if float(e) < float(agg[t][0]):
                agg[t][0] = float(e)
    items = sorted(agg.items(), key=lambda kv: kv[1][0])[: int(top_k)]
    out_s = [np.array(list(t), dtype=np.int8) for t, _ in items]
    out_e = [float(v[0]) for _, v in items]
    out_o = [int(v[1]) for _, v in items]
    return out_s, out_e, out_o


def run_postprocessing_pipeline(
    *,
    logical_bqm: Any,
    built: BuiltResidualQUBO,
    bp_result: BPResult,
    full_system: SparseParitySystem,
    x_true: np.ndarray | None = None,
    logical_sampleset: Any | None = None,
    embedded_sampleset: Any | None = None,
    embedding: dict[int, frozenset] | None = None,
    config: PostprocessConfig | None = None,
    export_csv: str | None = None,
    export_json: str | None = None,
    dimod_module: Any | None = None,
    partial_fixed_assignments: dict[int, int] | None = None,
    legacy_metrics: dict[str, Any] | None = None,
) -> PostprocessReport:
    """Run chain repair -> dedupe -> steepest descent -> MQC -> optional RMQC -> verify -> rank.

    If ``partial_fixed_assignments`` is set (branch-and-solve), ``logical_sampleset`` must cover
    only the free variables of ``logical_bqm``; candidates are expanded before thesis verification.
    Pass ``legacy_metrics`` from the caller when using partial mode, or leave None to compute via
    :func:`legacy_evaluate_branch_partial`.
    """
    cfg = config or PostprocessConfig()
    coll = MetricsCollector()
    diagnostics: dict[str, Any] = {}

    try:
        import dimod as dimod_mod
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("dimod is required for postprocessing pipeline") from exc
    dimod = dimod_module or dimod_mod

    with coll.time_stage("chain_repair"):
        raw_embedding_note = None
        if embedded_sampleset is not None and cfg.chain_repair in (
            ChainRepairMode.MAJORITY_VOTE,
            ChainRepairMode.MINIMIZE_ENERGY,
        ):
            if embedding is None:
                raise ValueError("embedding required when embedded_sampleset is provided")
            logical_sampleset, raw_meta = unembed_and_repair(
                embedded_sampleset,
                logical_bqm=logical_bqm,
                embedding=embedding,
                mode=cfg.chain_repair,
            )
            raw_embedding_note = raw_meta
        if logical_sampleset is None:
            raise ValueError("logical_sampleset required (or embedded_sampleset + embedding for unembed)")

    if partial_fixed_assignments is not None:
        legacy = legacy_metrics or legacy_evaluate_branch_partial(
            logical_sampleset,
            fixed_assignments=partial_fixed_assignments,
            built=built,
            bp_result=bp_result,
            full_system=full_system,
            x_true=x_true,
        )
    else:
        legacy = legacy_metrics or legacy_evaluate_sampleset(
            logical_sampleset,
            built=built,
            bp_result=bp_result,
            full_system=full_system,
            x_true=x_true,
        )
    diagnostics["raw_embedding"] = raw_embedding_note
    variable_ids = tuple(int(v) for v in logical_sampleset.variables)

    samples, energies, occs, _ = _sampleset_to_arrays(logical_sampleset)
    coll.raw_count = int(sum(occs))
    coll.after_chain_repair = len(samples)

    with coll.time_stage("deduplicate"):
        if cfg.deduplicate_before_mqc:
            d_samples, d_energies, d_occs = _dedupe_topk(samples, energies, occs, cfg.mqc_top_k_unique)
        else:
            d_samples = samples[: cfg.mqc_top_k_unique]
            d_energies = energies[: cfg.mqc_top_k_unique]
            d_occs = occs[: cfg.mqc_top_k_unique]
        coll.after_dedup = len(d_samples)
        coll.unique_before_mqc = len(d_samples)

    candidates_verify: list[tuple[str, np.ndarray, int, float | None]] = []

    # Baseline candidate: best-energy deduped sample
    if d_samples:
        best_idx = int(np.argmin(d_energies))
        candidates_verify.append(
            ("raw_dedup_best", d_samples[best_idx].copy(), int(d_occs[best_idx]), None)
        )

    working_samples = [s.copy() for s in d_samples]
    working_energies = list(d_energies)
    working_occs = list(d_occs)

    if cfg.enable_steepest_descent and working_samples:
        with coll.time_stage("steepest_descent"):
            logical_objs = [
                LogicalSample(
                    assignment=tuple(int(x) for x in s),
                    variable_ids=variable_ids,
                    energy=float(e),
                    num_occurrences=int(o),
                    origin="pre_steepest",
                )
                for s, e, o in zip(working_samples, working_energies, working_occs)
            ]
            pre_ss = logical_samples_to_sampleset(logical_objs, dimod)
            refined_sampleset, sd_rows = refine_with_steepest_descent(logical_bqm, pre_ss)
            diagnostics["steepest_descent"] = [
                {"in": r.input_energy, "out": r.output_energy, "delta": r.delta_energy, "changed": r.changed}
                for r in sd_rows
            ]
            rs, re, ro, _ = _sampleset_to_arrays(refined_sampleset)
            coll.after_steepest = len(rs)
            if rs:
                sbest = int(np.argmin(re))
                candidates_verify.append(
                    ("steepest_best", rs[sbest].copy(), int(ro[sbest]), None)
                )
            working_samples = [s.copy() for s in rs]
            working_energies = list(re)
            working_occs = list(ro)
    else:
        coll.after_steepest = coll.after_dedup

    mqc_out: np.ndarray | None = None
    with coll.time_stage("mqc"):
        if cfg.enable_mqc and len(working_samples) >= 1:
            mqc_out, mqc_diag = mqc_reduce_samples(
                working_samples,
                variable_ids,
                logical_bqm,
                pairing=cfg.mqc_pairing,
            )
            coll.after_mqc = 1
            diagnostics["mqc"] = mqc_diag
            candidates_verify.append(("mqc_final", mqc_out.copy(), 1, None))
        elif working_samples:
            mqc_out = working_samples[0].copy()
            coll.after_mqc = 1
            candidates_verify.append(("mqc_skipped_single", mqc_out.copy(), int(working_occs[0]), None))

    rmqc_out: np.ndarray | None = None
    with coll.time_stage("rmqc"):
        if cfg.enable_rmqc and cfg.enable_mqc and len(working_samples) >= 1:
            rng = np.random.default_rng(cfg.rmqc_seed)
            rmqc_out, rmqc_diag = rmqc(
                working_samples,
                variable_ids,
                logical_bqm,
                rounds=int(cfg.rmqc_rounds),
                pairing=cfg.mqc_pairing,
                rng=rng,
            )
            coll.after_rmqc = 1
            diagnostics["rmqc"] = rmqc_diag
            candidates_verify.append(("rmqc_final", rmqc_out.copy(), 1, None))
        else:
            coll.after_rmqc = 0

    n_total_verify = int(built.model.variable_count)
    ranked_list = []
    for cid, vec, occ, cbf in candidates_verify:
        if partial_fixed_assignments is not None:
            full_vec = expand_partial_assignment(
                vec, variable_ids, n_total_verify, partial_fixed_assignments
            )
            verify_ids = tuple(range(n_total_verify))
            ver = verify_residual_candidate(
                sample_binary=full_vec,
                variable_ids=verify_ids,
                built=built,
                bp_result=bp_result,
                full_system=full_system,
                x_true=x_true,
                require_encoding_validity=cfg.require_encoding_validity,
                check_full_parity=cfg.check_full_parity,
            )
            assign_tuple = tuple(int(x) for x in full_vec)
            var_ids_rank = verify_ids
        else:
            ver = verify_residual_candidate(
                sample_binary=vec,
                variable_ids=variable_ids,
                built=built,
                bp_result=bp_result,
                full_system=full_system,
                x_true=x_true,
                require_encoding_validity=cfg.require_encoding_validity,
                check_full_parity=cfg.check_full_parity,
            )
            assign_tuple = tuple(int(x) for x in vec)
            var_ids_rank = variable_ids
        ranked_list.append(
            verification_to_ranked(
                candidate_id=cid,
                stage=cid.split("_")[0],
                assignment=assign_tuple,
                variable_ids=var_ids_rank,
                verification=ver,
                num_occurrences=occ,
                chain_break_fraction=cbf,
                provenance={},
            )
        )

    stage_best: dict[str, dict[str, Any]] = {}
    for c in ranked_list:
        prev = stage_best.get(c.stage)
        if prev is None or ranking_key(c) < ranking_key(prev["_candidate"]):
            stage_best[c.stage] = {
                "_candidate": c,
                "candidate_id": c.candidate_id,
                "feasible": bool(c.feasible),
                "logical_energy": float(c.logical_energy),
                "num_original_violations": int(c.num_original_violations),
                "num_gadget_violations": int(c.num_gadget_violations),
                "accepted_thesis": bool(c.verification.accepted_thesis),
                "reduced_ok": bool(c.verification.reduced_ok),
                "unary_ok": bool(c.verification.unary_ok),
                "encoding_ok": bool(c.verification.encoding_ok),
                "full_unsat_rate": float(c.verification.full_unsat_rate),
                "hamming_to_x_true": c.verification.hamming_to_x_true,
            }
    for k in list(stage_best.keys()):
        stage_best[k].pop("_candidate", None)

    ranked = rank_candidates(ranked_list)
    winner = ranked[0] if ranked else None
    stage_feasible_counts: dict[str, int] = {}
    stage_total_counts: dict[str, int] = {}
    for c in ranked:
        stage_total_counts[c.stage] = stage_total_counts.get(c.stage, 0) + 1
        if c.feasible:
            stage_feasible_counts[c.stage] = stage_feasible_counts.get(c.stage, 0) + 1
    diagnostics["stage_total_counts"] = stage_total_counts
    diagnostics["stage_feasible_counts"] = stage_feasible_counts
    diagnostics["stage_best"] = stage_best

    report = report_from_collector(
        coll,
        winner=winner,
        ranked=ranked,
        legacy_eval=legacy,
        diagnostics=diagnostics,
    )

    if export_csv or export_json:
        from postprocess.io import write_report_csv_json

        write_report_csv_json(
            report,
            csv_path=export_csv or "",
            json_path=export_json or "",
        )

    return report
