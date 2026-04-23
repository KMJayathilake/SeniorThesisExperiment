"""Verification-rate metrics for residual QUBO experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anneal.verify import verify_qubo_solution
from pipeline.contracts import BPResult, SparseParitySystem
from qubo.build import BuiltResidualQUBO


@dataclass(frozen=True)
class VerificationRateMetrics:
    """Pass rates vs raw energy-optimal sample rate."""

    sample_count: int
    raw_minimum_energy_rate: float
    reduced_verification_pass_rate: float
    full_acceptance_rate: float
    encoding_filter_drop_rate: float


def compute_verification_rate_metrics(
    *,
    bp_result: BPResult,
    full_system: SparseParitySystem,
    built_qubo: BuiltResidualQUBO,
    sample_assignments: list[np.ndarray],
) -> VerificationRateMetrics:
    """Compute verification pass rates over a sample set."""
    if not sample_assignments:
        raise ValueError("sample_assignments must be non-empty")

    energies = [built_qubo.model.evaluate(x) for x in sample_assignments]
    min_e = min(energies)
    eps = 1e-9
    min_energy_count = sum(abs(e - min_e) <= eps for e in energies)

    reduced_ok_count = 0
    accepted_count = 0
    pre_encoding_accept_count = 0

    for x in sample_assignments:
        result = verify_qubo_solution(
            bp_result=bp_result,
            full_system=full_system,
            built_qubo=built_qubo,
            qubo_assignment=x,
            require_encoding_validity=True,
        )
        if result.reduced_ok:
            reduced_ok_count += 1
        if result.reduced_ok and result.unary_ok:
            pre_encoding_accept_count += 1
        if result.accepted:
            accepted_count += 1

    n = float(len(sample_assignments))
    return VerificationRateMetrics(
        sample_count=len(sample_assignments),
        raw_minimum_energy_rate=min_energy_count / n,
        reduced_verification_pass_rate=reduced_ok_count / n,
        full_acceptance_rate=accepted_count / n,
        encoding_filter_drop_rate=(pre_encoding_accept_count - accepted_count) / n,
    )

