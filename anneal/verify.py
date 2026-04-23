"""Post-solve verification for residual QUBO solutions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.contracts import BPResult
from pipeline.contracts import SparseParitySystem
from pipeline.verify import (
    lift_residual_solution,
    parity_syndrome_metrics,
    verify_encoding_validity,
    verify_reduced_parity_system,
)
from qubo.build import BuiltResidualQUBO


@dataclass(frozen=True)
class VerifiedSolution:
    """Verification outcome for one QUBO sample."""

    accepted: bool
    reduced_ok: bool
    unary_ok: bool
    encoding_ok: bool
    reason: str
    residual_assignment: np.ndarray
    lifted_assignment: np.ndarray
    unsatisfied_full_count: int
    unsatisfied_full_rate: float


def verify_qubo_solution(
    *,
    bp_result: BPResult,
    full_system: SparseParitySystem,
    built_qubo: BuiltResidualQUBO,
    qubo_assignment: np.ndarray,
    require_encoding_validity: bool = True,
) -> VerifiedSolution:
    """Verify sample against residual XOR constraints before acceptance."""
    bp_result.validate()
    if bp_result.reduced_system is None:
        raise ValueError("bp_result.reduced_system is required for QUBO verification")
    residual = bp_result.reduced_system
    residual.validate()
    if qubo_assignment.ndim != 1 or qubo_assignment.size != built_qubo.model.variable_count:
        raise ValueError(
            "qubo_assignment must be 1D with length "
            f"{built_qubo.model.variable_count}, got {qubo_assignment.shape}"
        )
    if not np.isin(qubo_assignment, [0, 1]).all():
        raise ValueError("qubo_assignment must be binary")

    residual_values = qubo_assignment[built_qubo.residual_to_qubo.astype(np.int64)].astype(np.int8)
    reduced_ok = verify_reduced_parity_system(residual, residual_values)
    unary_ok = all(int(residual_values[k]) == int(v) for k, v in residual.unary_fixes.items())

    lifted = lift_residual_solution(
        base_assignment=bp_result.hard_bits,
        residual_index_map=residual.residual_index_map,
        residual_assignment=residual_values,
    )
    encoding_ok, _ = verify_encoding_validity(lifted)
    full_metrics = parity_syndrome_metrics(full_system, lifted)
    accepted = reduced_ok and unary_ok and (encoding_ok if require_encoding_validity else True)
    reason = "accepted"
    if not reduced_ok:
        reason = "failed residual XOR verification"
    elif not unary_ok:
        reason = "failed unary residual constraints"
    elif require_encoding_validity and not encoding_ok:
        reason = "failed encoding-validity check"

    return VerifiedSolution(
        accepted=accepted,
        reduced_ok=reduced_ok,
        unary_ok=unary_ok,
        encoding_ok=encoding_ok,
        reason=reason,
        residual_assignment=residual_values,
        lifted_assignment=lifted,
        unsatisfied_full_count=full_metrics.unsatisfied_count,
        unsatisfied_full_rate=full_metrics.unsatisfied_rate,
    )

