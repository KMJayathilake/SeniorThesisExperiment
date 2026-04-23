"""Generate canonical residual fixtures used before Milestone D."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bp.decoder import BPConfig, decode_bp
from oracle.synthetic import generate_synthetic_thesis_instance
from pipeline.verify import (
    lift_residual_solution,
    parity_syndrome_metrics,
    verify_reduced_parity_system,
)


OUT_DIR = ROOT / "experiments" / "fixtures"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("tiny", 2026001, 64, 0.06, 2, 4),
        ("medium", 2026002, 220, 0.10, 2, 5),
        ("stress", 2026003, 480, 0.14, 3, 7),
    ]
    for name, seed, rows, e, min_w, max_w in specs:
        fixture = _build_fixture(
            name=name,
            seed=seed,
            row_count=rows,
            bsc_error=e,
            min_weight=min_w,
            max_weight=max_w,
        )
        out_path = OUT_DIR / f"{name}.json"
        out_path.write_text(json.dumps(fixture, indent=2), encoding="utf-8")


def _build_fixture(
    *,
    name: str,
    seed: int,
    row_count: int,
    bsc_error: float,
    min_weight: int,
    max_weight: int,
) -> dict:
    rng = np.random.default_rng(seed)
    synth = generate_synthetic_thesis_instance(
        row_count=row_count,
        bsc_error=bsc_error,
        min_weight=min_weight,
        max_weight=max_weight,
        rng=rng,
    )
    problem = synth.problem
    bp = decode_bp(
        problem,
        BPConfig(
            max_iterations=40,
            damping_alpha=0.6,
            confidence_threshold=1.25,
            stabilize_epsilon=1e-4,
            target_unsatisfied_rate=None,
        ),
    )
    assert bp.reduced_system is not None
    residual_assignment = bp.hard_bits[bp.residual_indices.astype(np.int64)].astype(np.int8)
    reduced_ok = verify_reduced_parity_system(bp.reduced_system, residual_assignment)
    lifted = lift_residual_solution(
        base_assignment=bp.hard_bits.copy(),
        residual_index_map=bp.reduced_system.residual_index_map,
        residual_assignment=residual_assignment,
    )
    full_metrics = parity_syndrome_metrics(problem.parity_system, lifted)

    return {
        "fixture_name": name,
        "seed": seed,
        "full_system": {
            "bit_count": problem.parity_system.bit_count,
            "row_count": len(problem.parity_system.rows),
            "estimated_bsc_error": problem.parity_system.estimated_bsc_error,
            "rows": [
                {"support": list(row.support), "rhs": int(row.rhs), "probe_id": row.probe_id}
                for row in problem.parity_system.rows
            ],
        },
        "bp_output": {
            "fixed_indices": bp.fixed_indices.tolist(),
            "residual_indices": bp.residual_indices.tolist(),
            "hard_bits": bp.hard_bits.tolist(),
            "posterior_llr": bp.posterior_llr.tolist(),
            "stats": {
                "residual_bit_count": bp.stats.residual_bit_count,
                "retained_check_count": bp.stats.retained_check_count,
                "average_residual_row_weight": bp.stats.average_residual_row_weight,
                "unsatisfied_check_count": bp.stats.unsatisfied_check_count,
                "unsatisfied_check_rate": bp.stats.unsatisfied_check_rate,
            },
        },
        "reduced_system": {
            "residual_index_map": bp.reduced_system.residual_index_map.tolist(),
            "unary_fixes": {str(k): int(v) for k, v in bp.reduced_system.unary_fixes.items()},
            "dropped_row_count": bp.reduced_system.dropped_row_count,
            "rows": [
                {"support": list(row.support), "rhs": int(row.rhs), "probe_id": row.probe_id}
                for row in bp.reduced_system.reduced_rows
            ],
        },
        "verification": {
            "reduced_assignment_ok": bool(reduced_ok),
            "lifted_unsatisfied_check_count": int(full_metrics.unsatisfied_count),
            "lifted_unsatisfied_check_rate": float(full_metrics.unsatisfied_rate),
        },
        "x_true": synth.x_true.tolist(),
        "noise_bits": synth.noise_bits.tolist(),
        "metadata": {
            "probe_family": problem.metadata.probe_family,
            "generator_version": problem.metadata.generator_version,
            "tags": problem.metadata.tags,
        },
    }


if __name__ == "__main__":
    main()

