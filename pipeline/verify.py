"""Verification and invariant helpers used across stages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import BIT_COUNT, BITS_PER_COEFF, INVALID_CODEWORD
from .contracts import ResidualSystem, SparseParitySystem


@dataclass(frozen=True)
class SyndromeMetrics:
    """Parity-check violation metrics."""

    unsatisfied_count: int
    total_checks: int

    @property
    def unsatisfied_rate(self) -> float:
        if self.total_checks == 0:
            return 0.0
        return self.unsatisfied_count / self.total_checks


def verify_full_parity_system(system: SparseParitySystem, assignment: np.ndarray) -> bool:
    """Return True iff all GF(2) parity checks are satisfied."""
    system.validate()
    vec = _validate_assignment(assignment=assignment, expected_len=system.bit_count)
    for row in system.rows:
        lhs = int(np.bitwise_xor.reduce(vec[np.array(row.support, dtype=np.int64)]))
        if lhs != row.rhs:
            return False
    return True


def verify_reduced_parity_system(system: ResidualSystem, residual_assignment: np.ndarray) -> bool:
    """Return True iff all reduced-system parity checks are satisfied."""
    system.validate()
    vec = _validate_assignment(
        assignment=residual_assignment,
        expected_len=system.residual_index_map.size,
    )
    for row in system.reduced_rows:
        lhs = int(np.bitwise_xor.reduce(vec[np.array(row.support, dtype=np.int64)]))
        if lhs != row.rhs:
            return False
    return True


def parity_syndrome_metrics(system: SparseParitySystem, assignment: np.ndarray) -> SyndromeMetrics:
    """Compute syndrome-style unsatisfied-check metrics."""
    system.validate()
    vec = _validate_assignment(assignment=assignment, expected_len=system.bit_count)
    bad = 0
    for row in system.rows:
        lhs = int(np.bitwise_xor.reduce(vec[np.array(row.support, dtype=np.int64)]))
        bad += int(lhs != row.rhs)
    return SyndromeMetrics(unsatisfied_count=bad, total_checks=len(system.rows))


def lift_residual_solution(
    *,
    base_assignment: np.ndarray,
    residual_index_map: np.ndarray,
    residual_assignment: np.ndarray,
) -> np.ndarray:
    """Lift residual assignment back to the full global bit vector."""
    base = _validate_assignment(assignment=base_assignment, expected_len=BIT_COUNT).copy()
    if residual_index_map.ndim != 1:
        raise ValueError(f"residual_index_map must be 1D, got {residual_index_map.shape}")
    if not np.issubdtype(residual_index_map.dtype, np.integer):
        raise ValueError(f"residual_index_map must be integer dtype, got {residual_index_map.dtype}")
    if residual_index_map.size != residual_assignment.size:
        raise ValueError("residual_index_map length must match residual_assignment length")
    if residual_index_map.size and (residual_index_map.min() < 0 or residual_index_map.max() >= BIT_COUNT):
        raise ValueError(f"residual_index_map must be in [0, {BIT_COUNT})")

    residual = _validate_assignment(assignment=residual_assignment, expected_len=residual_index_map.size)
    base[residual_index_map.astype(np.int64)] = residual
    return base


def verify_encoding_validity(assignment: np.ndarray) -> tuple[bool, list[int]]:
    """Return whether assignment avoids invalid coefficient codeword 111."""
    vec = _validate_assignment(assignment=assignment, expected_len=BIT_COUNT)
    coeff_bits = vec.reshape(BIT_COUNT // BITS_PER_COEFF, BITS_PER_COEFF)
    invalid_coeffs: list[int] = []
    for coeff_idx, triple in enumerate(coeff_bits):
        if tuple(int(x) for x in triple) == tuple(int(x) for x in INVALID_CODEWORD):
            invalid_coeffs.append(coeff_idx)
    return (len(invalid_coeffs) == 0, invalid_coeffs)


def _validate_assignment(*, assignment: np.ndarray, expected_len: int) -> np.ndarray:
    if assignment.ndim != 1:
        raise ValueError(f"assignment must be 1D, got {assignment.shape}")
    if assignment.shape[0] != expected_len:
        raise ValueError(f"assignment length must be {expected_len}, got {assignment.shape[0]}")
    if not np.issubdtype(assignment.dtype, np.integer):
        raise ValueError(f"assignment must be integer dtype, got {assignment.dtype}")
    if not np.isin(assignment, [0, 1]).all():
        raise ValueError("assignment values must be in {0, 1}")
    return assignment.astype(np.int8, copy=False)

