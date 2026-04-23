"""Run D-Wave hybrid BQM pilot on a fixed representative bank set."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from qubo.build import QUBOBuildConfig, build_residual_qubo
from runner.run_qpu_pilot import (
    _ancilla_count,
    _compute_bqm_coeff_stats,
    _evaluate_samples,
    _find_bank_file,
    _model_to_bqm,
    _reconstruct,
    _write_csv,
)


def run_qpu_hybrid_pilot(config_path: str) -> list[dict[str, Any]]:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    pilot = json.loads(Path(cfg["pilot_bank_json"]).read_text(encoding="utf-8"))
    bank_dir = Path(cfg["bank_dir"])
    out_csv = Path(cfg["output"]["csv_path"])
    out_json_dir = Path(cfg["output"]["json_dir"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json_dir.mkdir(parents=True, exist_ok=True)

    token = cfg.get("dwave", {}).get("token") or os.environ.get(cfg.get("dwave", {}).get("token_env", "DWAVE_API_TOKEN"))
    if not token:
        raise ValueError("D-Wave token not provided (config token or environment token_env)")

    try:
        import dimod  # type: ignore
        from dwave.system import LeapHybridSampler  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Hybrid QPU dependencies missing: {exc}") from exc

    sampler = LeapHybridSampler(token=token)
    solver_identity = str(getattr(getattr(sampler, "solver", None), "identity", ""))
    requested_time_limit = float((cfg.get("hybrid") or {}).get("time_limit_s", 5.0))

    qubo_cfg = QUBOBuildConfig(**cfg["qubo"])
    rows: list[dict[str, Any]] = []

    for instance in pilot["instances"]:
        bank_id = str(instance["bank_id"])
        bank_file = _find_bank_file(bank_dir, bank_id)
        bank = json.loads(bank_file.read_text(encoding="utf-8"))
        full_system, bp_result, x_true = _reconstruct(bank)
        built = build_residual_qubo(bp_result, qubo_cfg)
        bqm = _model_to_bqm(built.model, dimod)
        coeff_stats = _compute_bqm_coeff_stats(bqm)
        min_t = float(sampler.min_time_limit(bqm))
        time_limit = max(requested_time_limit, min_t)

        row: dict[str, Any] = {
            "bank_id": bank_id,
            "instance_source_type": str(bank.get("instance_source_type", "unknown")),
            # Keep direct-QPU schema compatibility for downstream analyses.
            "chain_strength": None,
            "num_reads": None,
            "num_spin_reversal_transforms": 0,
            "auto_scale": None,
            "qpu_solver_identity": solver_identity,
            "qpu_solver_id": solver_identity,
            "qpu_runtime_sec": None,
            "qpu_best_energy": None,
            "qpu_found_verified": False,
            "qpu_best_verified_energy": None,
            "qpu_best_verified_hamming": None,
            "qpu_accepted_rate_samples": None,
            "qpu_reduced_pass_rate_samples": None,
            "qpu_mean_full_unsat_rate_samples": None,
            "qpu_mean_chain_break_fraction": None,
            "qubo_N_total": int(built.model.variable_count),
            "qubo_Achain": _ancilla_count(built, "chain_ancilla"),
            "qubo_Axor": _ancilla_count(built, "product_ancilla"),
            "qubo_Aenc": _ancilla_count(built, "encoding_ancilla"),
            "r": int(bp_result.residual_indices.size),
            "m_prime": len(bp_result.reduced_system.reduced_rows) if bp_result.reduced_system else 0,
            "coeff_min_h_before_submit": coeff_stats["min_h"],
            "coeff_max_h_before_submit": coeff_stats["max_h"],
            "coeff_min_j_before_submit": coeff_stats["min_j"],
            "coeff_max_j_before_submit": coeff_stats["max_j"],
            "max_abs_h_before_submit": coeff_stats["max_abs_h"],
            "max_abs_j_before_submit": coeff_stats["max_abs_j"],
            "hybrid_time_limit_s_requested": requested_time_limit,
            "hybrid_time_limit_s_used": time_limit,
            "submit_status": "ok",
            "submit_error_type": "",
            "submit_error_message": "",
        }

        try:
            t0 = time.perf_counter()
            sampleset = sampler.sample(bqm, time_limit=time_limit)
            elapsed = time.perf_counter() - t0
            evaluated = _evaluate_samples(
                sampleset=sampleset,
                built=built,
                bp_result=bp_result,
                full_system=full_system,
                x_true=x_true,
                logical_bqm=bqm,
                postprocess=cfg.get("postprocess"),
            )
            row.update(
                {
                    "qpu_runtime_sec": float(elapsed),
                    "qpu_best_energy": float(evaluated["best_energy"]),
                    "qpu_found_verified": bool(evaluated["found_verified"]),
                    "qpu_best_verified_energy": (
                        float(evaluated["best_verified_energy"]) if evaluated["best_verified_energy"] is not None else None
                    ),
                    "qpu_best_verified_hamming": (
                        int(evaluated["best_verified_hamming"]) if evaluated["best_verified_hamming"] is not None else None
                    ),
                    "qpu_accepted_rate_samples": float(evaluated["accepted_rate"]),
                    "qpu_reduced_pass_rate_samples": float(evaluated["reduced_pass_rate"]),
                    "qpu_mean_full_unsat_rate_samples": float(evaluated["mean_unsat_rate"]),
                    "qpu_mean_chain_break_fraction": evaluated["mean_chain_break_fraction"],
                }
            )
            for k, v in evaluated.items():
                if k.startswith("post_") or k.endswith("_post"):
                    row[k] = v
        except Exception as exc:
            row["submit_status"] = "submit_failed_other"
            row["submit_error_type"] = type(exc).__name__
            row["submit_error_message"] = str(exc)

        rows.append(row)
        _write_detail_row(out_json_dir=out_json_dir, row=row)

    _write_csv(rows, out_csv)
    return rows


def _write_detail_row(*, out_json_dir: Path, row: dict[str, Any]) -> None:
    bank_id = str(row["bank_id"])
    path = out_json_dir / f"{bank_id}.json"
    path.write_text(json.dumps(row, indent=2), encoding="utf-8")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid BQM pilot on selected instances")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run_qpu_hybrid_pilot(args.config)


if __name__ == "__main__":
    _main()
