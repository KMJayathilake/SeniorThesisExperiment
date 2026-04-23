"""Verification for postprocessed candidates (thesis semantics first, energy second)."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from anneal.verify import verify_qubo_solution
from pipeline.contracts import BPResult, SparseParitySystem
from postprocess.types import VerificationResult
from qubo.build import BuiltResidualQUBO


class GadgetChecker(Protocol):
    """Optional plug-in for ancilla/gadget consistency counts."""

    def count_violations(self, qubo_assignment: np.ndarray, built: BuiltResidualQUBO) -> int: ...


def verify_residual_candidate(
    *,
    sample_binary: np.ndarray,
    variable_ids: tuple[int, ...],
    built: BuiltResidualQUBO,
    bqm: Any | None = None,
    bp_result: BPResult,
    full_system: SparseParitySystem,
    x_true: np.ndarray | None,
    require_encoding_validity: bool = True,
    check_full_parity: bool = False,
    gadget_checker: GadgetChecker | None = None,
) -> VerificationResult:
    """Verify one logical binary candidate against GF(2) residual + encoding + optional full parity."""
    if len(sample_binary) != len(variable_ids):
        raise ValueError("sample_binary length must match variable_ids")
    n = int(built.model.variable_count)
    if len(sample_binary) != n:
        raise ValueError("sample must cover full QUBO variable count")
    qubo_assignment = np.asarray(sample_binary, dtype=np.int8)
    # Thesis objective (gadget QUBO) — consistent for full and branch-expanded assignments.
    logical_energy = float(built.model.evaluate(qubo_assignment))

    v = verify_qubo_solution(
        bp_result=bp_result,
        full_system=full_system,
        built_qubo=built,
        qubo_assignment=qubo_assignment,
        require_encoding_validity=require_encoding_validity,
    )

    gadget_violations = 0
    if gadget_checker is not None:
        gadget_violations = int(gadget_checker.count_violations(qubo_assignment, built))

    num_original_violations = int(v.unsatisfied_full_count)

    feasible = bool(v.accepted) and (not check_full_parity or v.unsatisfied_full_count == 0)

    hamming: int | None = None
    if x_true is not None:
        hamming = int(np.sum(np.abs(v.lifted_assignment - x_true)))

    return VerificationResult(
        feasible=feasible,
        accepted_thesis=bool(v.accepted),
        reduced_ok=bool(v.reduced_ok),
        unary_ok=bool(v.unary_ok),
        encoding_ok=bool(v.encoding_ok),
        full_unsat_count=int(v.unsatisfied_full_count),
        full_unsat_rate=float(v.unsatisfied_full_rate),
        gadget_violation_count=gadget_violations,
        reason=str(v.reason),
        logical_energy=logical_energy,
        hamming_to_x_true=hamming,
    )
