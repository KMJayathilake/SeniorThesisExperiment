"""Single-run orchestration for thesis pipeline experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from anneal.solve import SolveConfig, solve_qubo
from anneal.verify import verify_qubo_solution
from bp.decoder import BPConfig, decode_bp
from oracle.synthetic import generate_synthetic_thesis_instance
from pipeline.constants import BIT_COUNT
from pipeline.contracts import ProblemMetadata
from qubo.build import QUBOBuildConfig, build_residual_qubo
from runner.schemas import ResultRow


def run_one(config: dict[str, Any], seed: int) -> tuple[list[ResultRow], dict[str, Any]]:
    """Execute one end-to-end run and return CSV rows + rich JSON payload."""
    cfg_hash = config_hash(config)
    ts_utc = datetime.now(timezone.utc).isoformat()
    run_id = make_run_id(config=config, seed=seed)
    instance_cfg = config["instance"]
    bp_cfg = config["bp"]
    qubo_cfg = config["qubo"]
    solver_cfg = config["solver"]

    synthetic = generate_synthetic_thesis_instance(
        row_count=int(instance_cfg["n_rows"]),
        min_weight=int(instance_cfg["row_weight_min"]),
        max_weight=int(instance_cfg["row_weight_max"]),
        bsc_error=float(instance_cfg["noise_e"]),
        coeff_method=str(instance_cfg.get("coeff_method", "exact_pmf")),
        metadata=ProblemMetadata(
            probe_family=str(instance_cfg.get("generator_family", "sparse_affine_gf2")),
            generator_version=str(instance_cfg.get("generator_version", "runner-v1")),
            seed=seed,
        ),
        rng=np.random.default_rng(seed),
    )
    problem = synthetic.problem
    bp_result = decode_bp(
        problem,
        BPConfig(
            max_iterations=int(bp_cfg["max_iters"]),
            damping_alpha=float(bp_cfg["damping_alpha"]),
            confidence_threshold=float(bp_cfg["tau"]),
            stabilize_epsilon=float(bp_cfg.get("stop_epsilon", 1e-4)),
            target_unsatisfied_rate=(
                float(bp_cfg["target_unsat_rate"])
                if bp_cfg.get("target_unsat_rate") is not None
                else None
            ),
        ),
    )
    if bp_result.reduced_system is None:
        raise ValueError("BP did not produce reduced_system")
    built_qubo = build_residual_qubo(
        bp_result,
        QUBOBuildConfig(
            lambda_xor=float(qubo_cfg["lambda_check"]),
            mu_xor=float(qubo_cfg["mu_xor"]),
            lambda_encoding=float(qubo_cfg["mu_enc"]),
            mu_encoding=float(qubo_cfg["mu_enc"]),
            bias_gamma=float(qubo_cfg["gamma_bias"]),
            bias_llr_clip=float(qubo_cfg["llr_clip"]),
        ),
    )

    residual = bp_result.reduced_system
    residual_weights = [len(r.support) for r in residual.reduced_rows]
    residual_hist = _histogram(residual_weights)
    row_weights = [len(r.support) for r in problem.parity_system.rows]
    row_hist = _histogram(row_weights)

    ancilla_counts = _ancilla_counts(built_qubo)
    fixed_bit_accuracy = _fixed_bit_accuracy(
        x_true=synthetic.x_true,
        hard_bits=bp_result.hard_bits,
        fixed_indices=bp_result.fixed_indices,
    )
    overall_hamming_to_x_true = int(np.sum(np.abs(bp_result.hard_bits - synthetic.x_true)))
    overall_hamming_rate = float(overall_hamming_to_x_true / BIT_COUNT)
    common = {
        "experiment_name": str(config["experiment_name"]),
        "run_id": run_id,
        "config_hash": cfg_hash,
        "timestamp_utc": ts_utc,
        "seed": seed,
        "instance_source": str(instance_cfg["source"]),
        "n_bits": BIT_COUNT,
        "n_rows": len(problem.parity_system.rows),
        "noise_e": float(problem.parity_system.estimated_bsc_error or 0.0),
        "row_weight_mean": float(np.mean(row_weights)) if row_weights else 0.0,
        "bp_max_iters": int(bp_cfg["max_iters"]),
        "bp_alpha": float(bp_cfg["damping_alpha"]),
        "bp_tau": float(bp_cfg["tau"]),
        "bp_iters_used": None,
        "bp_stop_reason": "stabilize_or_max",
        "bp_unsat_rate": float(bp_result.stats.unsatisfied_check_rate),
        "bp_mean_abs_llr": float(np.mean(np.abs(bp_result.posterior_llr))),
        "bp_fraction_fixed": float(bp_result.fixed_indices.size / BIT_COUNT),
        "bp_fraction_residual": float(bp_result.residual_indices.size / BIT_COUNT),
        "bp_fixed_bit_accuracy": fixed_bit_accuracy,
        "bp_hamming_to_x_true": overall_hamming_to_x_true,
        "bp_hamming_rate": overall_hamming_rate,
        "r": int(residual.residual_index_map.size),
        "m_prime": len(residual.reduced_rows),
        "avg_residual_weight": float(np.mean(residual_weights)) if residual_weights else 0.0,
        "n_unary_fixes": len(residual.unary_fixes),
        "n_dropped_rows": int(residual.dropped_row_count),
        "n_retained_rows": len(residual.reduced_rows),
        "lambda_check": float(qubo_cfg["lambda_check"]),
        "mu_xor": float(qubo_cfg["mu_xor"]),
        "mu_enc": float(qubo_cfg["mu_enc"]),
        "gamma_bias": float(qubo_cfg["gamma_bias"]),
        "llr_clip": float(qubo_cfg["llr_clip"]),
        "qubo_Achain": ancilla_counts["chain_ancilla"],
        "qubo_Axor": ancilla_counts["product_ancilla"],
        "qubo_Aenc": ancilla_counts["encoding_ancilla"],
        "qubo_N_total": int(built_qubo.model.variable_count),
        "qubo_density": _qubo_density(built_qubo.model.variable_count, built_qubo.model.quadratic),
        "python_version": platform.python_version(),
        "git_commit": _git_commit_hash(),
    }

    rows: list[ResultRow] = []
    solver_results_json: list[dict[str, Any]] = []
    solver_names = [str(x) for x in solver_cfg["names"]]
    exhaustive_threshold = int(solver_cfg.get("exhaustive_max_vars", 22))
    exhaustive_allowed = bool(built_qubo.model.variable_count <= exhaustive_threshold)
    for idx, solver_name in enumerate(solver_names):
        method, selection_reason = _solver_method_from_name(
            solver_name,
            exhaustive_allowed=exhaustive_allowed,
            exhaustive_threshold=exhaustive_threshold,
            variable_count=built_qubo.model.variable_count,
        )
        solve_config = SolveConfig(
            method=method,
            exhaustive_max_variables=exhaustive_threshold,
            num_reads=int(solver_cfg.get("sa_reads", 100)),
            steps_per_read=int(solver_cfg.get("sa_sweeps", 2000)),
            seed=seed + idx,
        )
        t0 = time.perf_counter()
        solution = solve_qubo(built_qubo.model, solve_config)
        dt = time.perf_counter() - t0
        verified = verify_qubo_solution(
            bp_result=bp_result,
            full_system=problem.parity_system,
            built_qubo=built_qubo,
            qubo_assignment=solution.assignment,
            require_encoding_validity=True,
        )
        hamming_to_x_true = int(np.sum(np.abs(verified.lifted_assignment - synthetic.x_true)))

        row = ResultRow(
            data={
                **common,
                "solver_name": solver_name,
                "solve_time_sec": float(dt),
                "best_energy": float(solution.energy),
                "search_space_exhausted": bool(solution.method_used == "exhaustive"),
                "solver_method_requested": method,
                "exhaustive_allowed": exhaustive_allowed,
                "exhaustive_max_vars": exhaustive_threshold,
                "solver_selection_reason": selection_reason,
                "reduced_verify_pass": bool(verified.reduced_ok),
                "unary_verify_pass": bool(verified.unary_ok),
                "encoding_verify_pass": bool(verified.encoding_ok),
                "lift_verify_pass": bool(verified.reduced_ok and verified.unary_ok),
                "full_syndrome_unsat_count": int(verified.unsatisfied_full_count),
                "full_syndrome_unsat_rate": float(verified.unsatisfied_full_rate),
                "accepted": bool(verified.accepted),
                "hamming_to_x_true": hamming_to_x_true,
            }
        )
        rows.append(row)
        solver_results_json.append(
            {
                "solver_name": solver_name,
                "solve_time_sec": float(dt),
                "method_used": solution.method_used,
                "method_requested": method,
                "exhaustive_allowed": exhaustive_allowed,
                "exhaustive_max_vars": exhaustive_threshold,
                "selection_reason": selection_reason,
                "best_energy": float(solution.energy),
                "verification": {
                    "accepted": bool(verified.accepted),
                    "reduced_ok": bool(verified.reduced_ok),
                    "unary_ok": bool(verified.unary_ok),
                    "encoding_ok": bool(verified.encoding_ok),
                    "reason": verified.reason,
                    "full_unsat_count": int(verified.unsatisfied_full_count),
                    "full_unsat_rate": float(verified.unsatisfied_full_rate),
                    "hamming_to_x_true": hamming_to_x_true,
                },
            }
        )

    rich_json: dict[str, Any] = {
        "run_id": run_id,
        "config_hash": cfg_hash,
        "timestamp_utc": ts_utc,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "git_commit": _git_commit_hash(),
        },
        "config": config,
        "instance_summary": {
            "source": instance_cfg["source"],
            "seed": seed,
            "n_bits": BIT_COUNT,
            "n_rows": len(problem.parity_system.rows),
            "noise_e": float(problem.parity_system.estimated_bsc_error or 0.0),
            "row_weight_mean": float(np.mean(row_weights)) if row_weights else 0.0,
            "row_weight_histogram": row_hist,
            "metadata": {
                "probe_family": problem.metadata.probe_family,
                "generator_version": problem.metadata.generator_version,
                "tags": problem.metadata.tags,
            },
        },
        "bp_summary": {
            "bp_fraction_fixed": float(bp_result.fixed_indices.size / BIT_COUNT),
            "bp_fraction_residual": float(bp_result.residual_indices.size / BIT_COUNT),
            "bp_fixed_bit_accuracy": fixed_bit_accuracy,
            "bp_hamming_to_x_true": overall_hamming_to_x_true,
            "bp_hamming_rate": overall_hamming_rate,
            "bp_unsat_rate": float(bp_result.stats.unsatisfied_check_rate),
            "bp_mean_abs_llr": float(np.mean(np.abs(bp_result.posterior_llr))),
        },
        "residual_summary": {
            "r": int(residual.residual_index_map.size),
            "m_prime": len(residual.reduced_rows),
            "n_unary_fixes": len(residual.unary_fixes),
            "n_dropped_rows": int(residual.dropped_row_count),
            "n_retained_rows": len(residual.reduced_rows),
            "avg_residual_weight": float(np.mean(residual_weights)) if residual_weights else 0.0,
            "residual_weight_histogram": residual_hist,
        },
        "qubo_summary": {
            **ancilla_counts,
            "qubo_N_total": int(built_qubo.model.variable_count),
            "qubo_density": _qubo_density(built_qubo.model.variable_count, built_qubo.model.quadratic),
            "lambda_check": float(qubo_cfg["lambda_check"]),
            "mu_xor": float(qubo_cfg["mu_xor"]),
            "mu_enc": float(qubo_cfg["mu_enc"]),
            "gamma_bias": float(qubo_cfg["gamma_bias"]),
            "llr_clip": float(qubo_cfg["llr_clip"]),
        },
        "solver_results": solver_results_json,
    }
    return rows, rich_json


def make_run_id(config: dict[str, Any], seed: int) -> str:
    """Deterministic run id for reproducible artifacts."""
    short = config_hash(config)[:10]
    return f"{config['experiment_name']}-s{seed}-{short}"


def config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _histogram(values: list[int]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for v in values:
        key = str(v)
        hist[key] = hist.get(key, 0) + 1
    return hist


def _ancilla_counts(built_qubo) -> dict[str, int]:
    counts = {
        "chain_ancilla": 0,
        "product_ancilla": 0,
        "encoding_ancilla": 0,
    }
    for descriptor in built_qubo.instance.variable_map:
        if descriptor.kind in counts:
            counts[descriptor.kind] += 1
    return counts


def _solver_method_from_name(
    name: str,
    *,
    exhaustive_allowed: bool,
    exhaustive_threshold: int,
    variable_count: int,
) -> tuple[str, str]:
    lowered = name.lower()
    if lowered == "exhaustive":
        if exhaustive_allowed:
            return "auto", (
                f"requested exhaustive; allowed because variable_count={variable_count} "
                f"<= exhaustive_max_vars={exhaustive_threshold}"
            )
        return "simulated", (
            f"requested exhaustive; forced simulated because variable_count={variable_count} "
            f"> exhaustive_max_vars={exhaustive_threshold}"
        )
    if lowered == "simulated":
        return lowered, "requested simulated baseline"
    if lowered in {"simulated_annealing", "sa"}:
        return "simulated", "requested simulated annealing baseline"
    if lowered == "auto":
        return "auto", "requested auto selection"
    raise ValueError(f"unknown solver name: {name}")


def _qubo_density(n: int, quad: dict[tuple[int, int], float]) -> float:
    if n <= 1:
        return 0.0
    possible = n * (n - 1) / 2.0
    offdiag = sum(1 for i, j in quad.keys() if i != j)
    return float(offdiag / possible)


def _git_commit_hash() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def _fixed_bit_accuracy(x_true: np.ndarray, hard_bits: np.ndarray, fixed_indices: np.ndarray) -> float | None:
    if fixed_indices.size == 0:
        return None
    idx = fixed_indices.astype(np.int64)
    return float(np.mean((x_true[idx] == hard_bits[idx]).astype(np.float64)))


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run one thesis pipeline experiment from JSON config")
    parser.add_argument("--config", required=True, help="Path to JSON config")
    parser.add_argument("--seed", required=True, type=int, help="Run seed")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rows, rich = run_one(cfg, seed=args.seed)
    print(json.dumps({"row_count": len(rows), "run_id": rich["run_id"]}, indent=2))


if __name__ == "__main__":
    _main()

