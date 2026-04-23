"""Run QUBO penalty sweep on frozen residual bank instances."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from anneal.metrics import compute_verification_rate_metrics
from anneal.solve import SolveConfig, solve_qubo
from anneal.verify import verify_qubo_solution
from pipeline.constants import BIT_COUNT
from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow, SparseParitySystem
from qubo.build import QUBOBuildConfig, build_residual_qubo


def run_qubo_sweep_frozen(config_path: str) -> list[dict[str, Any]]:
    """Execute QUBO penalty sweep using frozen residual banks."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    output_csv = Path(cfg["output"]["csv_path"])
    output_json_dir = Path(cfg["output"]["json_dir"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json_dir.mkdir(parents=True, exist_ok=True)

    bank_files = sorted(Path(cfg["bank_dir"]).glob("**/*.json"))
    if not bank_files:
        raise ValueError(f"no bank files found under {cfg['bank_dir']}")

    qubo_grid = list(_expand_qubo_grid(cfg["qubo_grid"]))
    all_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    skipped_solver_rows: list[dict[str, Any]] = []

    for bank_file in bank_files:
        bank = json.loads(bank_file.read_text(encoding="utf-8"))
        full_system, bp_result, x_true = _reconstruct(bank)
        for qubo_params in qubo_grid:
            built = build_residual_qubo(bp_result, QUBOBuildConfig(**qubo_params))
            qubo_achain = _ancilla_count(built, "chain_ancilla")
            qubo_axor = _ancilla_count(built, "product_ancilla")
            qubo_aenc = _ancilla_count(built, "encoding_ancilla")
            qubo_n_total = int(built.model.variable_count)
            gate = _oracle_gate_decision(
                cfg=cfg,
                qubo_n_total=qubo_n_total,
                ancilla_total=qubo_achain + qubo_axor + qubo_aenc,
            )
            if not gate["eligible"]:
                rejected_rows.append(
                    {
                        "experiment_name": cfg["experiment_name"],
                        "bank_id": bank["bank_id"],
                        "regime_id": bank["regime_id"],
                        "seed": int(bank["seed"]),
                        "n_rows": int(bank["regime"]["n_rows"]),
                        "noise_e": float(bank["regime"]["noise_e"]),
                        "bp_tau": float(bank["regime"]["bp_tau"]),
                        "bp_alpha": float(bank["regime"]["bp_alpha"]),
                        "bp_max_iters": int(bank["regime"]["bp_max_iters"]),
                        "r": int(bp_result.residual_indices.size),
                        "m_prime": len(bp_result.reduced_system.reduced_rows) if bp_result.reduced_system else 0,
                        "lambda_check": float(qubo_params["lambda_xor"]),
                        "mu_xor": float(qubo_params["mu_xor"]),
                        "mu_enc": float(qubo_params["mu_encoding"]),
                        "gamma_bias": float(qubo_params["bias_gamma"]),
                        "llr_clip": float(qubo_params["bias_llr_clip"]),
                        "qubo_Achain": qubo_achain,
                        "qubo_Axor": qubo_axor,
                        "qubo_Aenc": qubo_aenc,
                        "qubo_ancilla_total": qubo_achain + qubo_axor + qubo_aenc,
                        "qubo_N_total": qubo_n_total,
                        "oracle_gate_reason": gate["reason"],
                    }
                )
                continue
            for solver_name in cfg["solver"]["names"]:
                eligibility = _solver_eligibility(
                    solver_name=solver_name,
                    qubo_n_total=qubo_n_total,
                    solver_cfg=cfg["solver"],
                )
                if not eligibility["eligible"]:
                    skipped_solver_rows.append(
                        {
                            "experiment_name": cfg["experiment_name"],
                            "bank_id": bank["bank_id"],
                            "regime_id": bank["regime_id"],
                            "seed": int(bank["seed"]),
                            "solver_name": solver_name,
                            "qubo_N_total": qubo_n_total,
                            "exhaustive_max_vars": int(cfg["solver"].get("exhaustive_max_vars", 22)),
                            "solver_eligibility_reason": eligibility["reason"],
                        }
                    )
                    continue
                solve_cfg = _solver_cfg(cfg["solver"], solver_name, seed=int(bank["seed"]))
                t0 = time.perf_counter()
                sol = solve_qubo(built.model, solve_cfg)
                dt = time.perf_counter() - t0
                verified = verify_qubo_solution(
                    bp_result=bp_result,
                    full_system=full_system,
                    built_qubo=built,
                    qubo_assignment=sol.assignment,
                )
                hamming = int(np.sum(np.abs(verified.lifted_assignment - x_true)))
                metrics = compute_verification_rate_metrics(
                    bp_result=bp_result,
                    full_system=full_system,
                    built_qubo=built,
                    sample_assignments=[sol.assignment],
                )

                row = {
                    "experiment_name": cfg["experiment_name"],
                    "run_id": _run_id(bank_id=bank["bank_id"], qubo_params=qubo_params, solver_name=solver_name),
                    "bank_id": bank["bank_id"],
                    "instance_source_type": str(bank.get("instance_source_type", "frozen_bp")),
                    "regime_id": bank["regime_id"],
                    "seed": int(bank["seed"]),
                    "n_rows": int(bank["regime"]["n_rows"]),
                    "noise_e": float(bank["regime"]["noise_e"]),
                    "bp_tau": float(bank["regime"]["bp_tau"]),
                    "bp_alpha": float(bank["regime"]["bp_alpha"]),
                    "bp_max_iters": int(bank["regime"]["bp_max_iters"]),
                    "r": int(bp_result.residual_indices.size),
                    "m_prime": len(bp_result.reduced_system.reduced_rows) if bp_result.reduced_system else 0,
                    "lambda_check": float(qubo_params["lambda_xor"]),
                    "mu_xor": float(qubo_params["mu_xor"]),
                    "mu_enc": float(qubo_params["mu_encoding"]),
                    "gamma_bias": float(qubo_params["bias_gamma"]),
                    "llr_clip": float(qubo_params["bias_llr_clip"]),
                    "qubo_Achain": qubo_achain,
                    "qubo_Axor": qubo_axor,
                    "qubo_Aenc": qubo_aenc,
                    "qubo_ancilla_total": qubo_achain + qubo_axor + qubo_aenc,
                    "qubo_N_total": qubo_n_total,
                    "solver_name": solver_name,
                    "solver_eligible": bool(eligibility["eligible"]),
                    "solver_eligibility_reason": eligibility["reason"],
                    "exhaustive_max_vars": int(cfg["solver"].get("exhaustive_max_vars", 22)),
                    "solve_time_sec": float(dt),
                    "best_energy": float(sol.energy),
                    "accepted": bool(verified.accepted),
                    "reduced_verify_pass": bool(verified.reduced_ok),
                    "unary_verify_pass": bool(verified.unary_ok),
                    "encoding_verify_pass": bool(verified.encoding_ok),
                    "full_syndrome_unsat_count": int(verified.unsatisfied_full_count),
                    "full_syndrome_unsat_rate": float(verified.unsatisfied_full_rate),
                    "hamming_to_x_true": hamming,
                    "raw_minimum_energy_rate": float(metrics.raw_minimum_energy_rate),
                    "reduced_verification_pass_rate": float(metrics.reduced_verification_pass_rate),
                    "full_acceptance_rate": float(metrics.full_acceptance_rate),
                    "encoding_filter_drop_rate": float(metrics.encoding_filter_drop_rate),
                }
                all_rows.append(row)

                json_payload = {
                    "run_id": row["run_id"],
                    "bank_id": bank["bank_id"],
                    "instance_source_type": str(bank.get("instance_source_type", "frozen_bp")),
                    "qubo_params": qubo_params,
                    "solver_name": solver_name,
                    "solve_time_sec": float(dt),
                    "best_energy": float(sol.energy),
                    "verification": {
                        "accepted": bool(verified.accepted),
                        "reason": verified.reason,
                        "reduced_ok": bool(verified.reduced_ok),
                        "unary_ok": bool(verified.unary_ok),
                        "encoding_ok": bool(verified.encoding_ok),
                        "full_unsat_count": int(verified.unsatisfied_full_count),
                        "full_unsat_rate": float(verified.unsatisfied_full_rate),
                        "hamming_to_x_true": hamming,
                    },
                }
                out_file = output_json_dir / f"{row['run_id']}.json"
                out_file.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    _write_csv(all_rows, output_csv)
    _write_csv(
        rejected_rows,
        Path(cfg["output"].get("oracle_rejected_csv_path", str(output_csv).replace(".csv", "_oracle_rejected.csv"))),
    )
    _write_csv(
        skipped_solver_rows,
        Path(cfg["output"].get("solver_skipped_csv_path", str(output_csv).replace(".csv", "_solver_skipped.csv"))),
    )
    return all_rows


def _reconstruct(bank: dict[str, Any]) -> tuple[SparseParitySystem, BPResult, np.ndarray]:
    full_rows = tuple(
        SparseParityRow(
            support=tuple(int(x) for x in row["support"]),
            rhs=int(row["rhs"]),
            probe_id=row.get("probe_id"),
        )
        for row in bank["full_system"]["rows"]
    )
    full_system = SparseParitySystem.from_rows(
        rows=full_rows,
        bit_count=int(bank["full_system"]["bit_count"]),
        estimated_bsc_error=float(bank["full_system"]["estimated_bsc_error"]),
    )
    residual_rows = tuple(
        SparseParityRow(
            support=tuple(int(x) for x in row["support"]),
            rhs=int(row["rhs"]),
            probe_id=row.get("probe_id"),
        )
        for row in bank["residual"]["rows"]
    )
    residual = ResidualSystem(
        reduced_rows=residual_rows,
        residual_index_map=np.array(bank["residual"]["residual_index_map"], dtype=np.int64),
        unary_fixes={int(k): int(v) for k, v in bank["residual"]["unary_fixes"].items()},
        dropped_row_count=int(bank["residual"]["dropped_row_count"]),
    )
    bp = BPResult(
        posterior_llr=np.array(bank["bp"]["posterior_llr"], dtype=np.float64),
        hard_bits=np.array(bank["bp"]["hard_bits"], dtype=np.int8),
        fixed_indices=np.array(bank["bp"]["fixed_indices"], dtype=np.int64),
        residual_indices=np.array(bank["bp"]["residual_indices"], dtype=np.int64),
        reduced_system=residual,
        stats=BPStats(
            residual_bit_count=int(len(bank["bp"]["residual_indices"])),
            retained_check_count=len(residual_rows),
            average_residual_row_weight=(
                float(np.mean([len(r.support) for r in residual_rows])) if residual_rows else 0.0
            ),
            unsatisfied_check_count=0,
            unsatisfied_check_rate=float(bank["bp"]["bp_unsat_rate"]),
        ),
    )
    x_true = np.array(bank["synthetic"]["x_true"], dtype=np.int8)
    return full_system, bp, x_true


def _expand_qubo_grid(grid_cfg: dict[str, Any]):
    keys = sorted(grid_cfg.keys())
    values = [v if isinstance(v, list) else [v] for v in [grid_cfg[k] for k in keys]]
    for combo in itertools.product(*values):
        base = dict(zip(keys, combo))
        yield {
            "lambda_xor": float(base["lambda_check"]),
            "lambda_unary": float(base.get("lambda_unary", 10.0)),
            "mu_xor": float(base["mu_xor"]),
            "lambda_encoding": float(base["mu_enc"]),
            "mu_encoding": float(base["mu_enc"]),
            "bias_gamma": float(base["gamma_bias"]),
            "bias_llr_clip": float(base["llr_clip"]),
        }


def _solver_cfg(solver_cfg: dict[str, Any], name: str, seed: int) -> SolveConfig:
    lowered = name.lower()
    method = "simulated"
    if lowered == "exhaustive":
        method = "exhaustive"
    elif lowered in {"simulated", "simulated_annealing", "sa"}:
        method = "simulated"
    return SolveConfig(
        method=method,
        exhaustive_max_variables=int(solver_cfg.get("exhaustive_max_vars", 22)),
        num_reads=int(solver_cfg.get("sa_reads", 100)),
        steps_per_read=int(solver_cfg.get("sa_sweeps", 2000)),
        seed=seed,
    )


def _solver_eligibility(solver_name: str, qubo_n_total: int, solver_cfg: dict[str, Any]) -> dict[str, Any]:
    lowered = solver_name.lower()
    exhaustive_max = int(solver_cfg.get("exhaustive_max_vars", 22))
    if lowered == "exhaustive":
        if qubo_n_total <= exhaustive_max:
            return {"eligible": True, "reason": "eligible_exhaustive_n_leq_threshold"}
        return {
            "eligible": False,
            "reason": (
                f"ineligible_exhaustive_n_gt_threshold:"
                f"{qubo_n_total}>{exhaustive_max}"
            ),
        }
    return {"eligible": True, "reason": "eligible_solver_does_not_require_exhaustive_threshold"}


def _oracle_gate_decision(cfg: dict[str, Any], qubo_n_total: int, ancilla_total: int) -> dict[str, Any]:
    gate = cfg.get("oracle_gate")
    if gate is None:
        return {"eligible": True, "reason": "no_oracle_gate"}
    max_n = gate.get("max_qubo_n_total")
    max_anc = gate.get("max_ancilla_total")
    if max_n is not None and qubo_n_total > int(max_n):
        return {
            "eligible": False,
            "reason": f"ineligible_qubo_n_total_gt_threshold:{qubo_n_total}>{int(max_n)}",
        }
    if max_anc is not None and ancilla_total > int(max_anc):
        return {
            "eligible": False,
            "reason": f"ineligible_ancilla_total_gt_threshold:{ancilla_total}>{int(max_anc)}",
        }
    return {"eligible": True, "reason": "eligible_oracle_gate"}


def _ancilla_count(built, kind: str) -> int:
    return sum(1 for d in built.instance.variable_map if d.kind == kind)


def _run_id(bank_id: str, qubo_params: dict[str, Any], solver_name: str) -> str:
    payload = json.dumps({"bank_id": bank_id, "qubo_params": qubo_params, "solver": solver_name}, sort_keys=True)
    h = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    return f"{bank_id}-{solver_name}-{h}"


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run QUBO penalty sweep on frozen residual banks")
    parser.add_argument("--config", required=True, help="Path to frozen-bank sweep JSON config")
    args = parser.parse_args()
    run_qubo_sweep_frozen(args.config)


if __name__ == "__main__":
    _main()

