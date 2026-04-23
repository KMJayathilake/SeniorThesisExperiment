"""Residualization from full parity system to BP residual system."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.contracts import ResidualSystem, SparseParityRow, SparseParitySystem


@dataclass(frozen=True)
class ResidualProfile:
    """Residual-size profiling metrics used for QUBO feasibility."""

    residual_bit_count: int
    retained_check_count: int
    average_residual_row_weight: float
    residual_row_weight_histogram: dict[int, int]


def build_residual_system(
    *,
    parity_system: SparseParitySystem,
    hard_bits: np.ndarray,
    fixed_indices: np.ndarray,
    residual_indices: np.ndarray,
) -> tuple[ResidualSystem, ResidualProfile]:
    """Construct reduced (H', y') over residual indices J with GF(2) semantics."""
    parity_system.validate()
    _validate_bits(hard_bits, expected_len=parity_system.bit_count, name="hard_bits")
    _validate_indices(fixed_indices, parity_system.bit_count, "fixed_indices")
    _validate_indices(residual_indices, parity_system.bit_count, "residual_indices")

    if np.intersect1d(fixed_indices, residual_indices).size:
        raise ValueError("fixed_indices and residual_indices must be disjoint")
    union = np.union1d(fixed_indices, residual_indices)
    if union.size != parity_system.bit_count:
        raise ValueError("fixed_indices and residual_indices must partition all bit indices")

    residual_map = np.sort(residual_indices.astype(np.int64, copy=False))
    global_to_local = {int(g): int(u) for u, g in enumerate(residual_map)}
    fixed_set = set(int(x) for x in fixed_indices.tolist())

    reduced_rows: list[SparseParityRow] = []
    unary_votes: dict[int, int] = {}
    dropped_row_count = 0
    retained_weights: list[int] = []

    for row in parity_system.rows:
        fixed_support = [j for j in row.support if j in fixed_set]
        residual_support_global = [j for j in row.support if j in global_to_local]

        known_parity = 0
        if fixed_support:
            known_parity = int(np.bitwise_xor.reduce(hard_bits[np.array(fixed_support, dtype=np.int64)]))
        adjusted_rhs = int(row.rhs) ^ known_parity

        if len(residual_support_global) == 0:
            dropped_row_count += 1
            continue

        if len(residual_support_global) == 1:
            local_idx = global_to_local[residual_support_global[0]]
            unary_votes[local_idx] = unary_votes.get(local_idx, 0) + (1 if adjusted_rhs == 1 else -1)
            dropped_row_count += 1
            continue

        local_support = tuple(sorted(global_to_local[j] for j in residual_support_global))
        reduced_row = SparseParityRow(support=local_support, rhs=adjusted_rhs, probe_id=row.probe_id)
        reduced_row.validate(bit_count=residual_map.size)
        reduced_rows.append(reduced_row)
        retained_weights.append(len(local_support))

    # Convert noisy singleton observations into hard unary fixes only on strict vote majority.
    unary_fixes: dict[int, int] = {}
    for local_idx, score in unary_votes.items():
        if score > 0:
            unary_fixes[local_idx] = 1
        elif score < 0:
            unary_fixes[local_idx] = 0
        # score == 0 => tie, do not hard-fix this variable.

    residual_system = ResidualSystem(
        reduced_rows=tuple(reduced_rows),
        residual_index_map=residual_map,
        unary_fixes=unary_fixes,
        dropped_row_count=dropped_row_count,
    )
    residual_system.validate()

    hist: dict[int, int] = {}
    for w in retained_weights:
        hist[w] = hist.get(w, 0) + 1
    avg_weight = float(np.mean(retained_weights)) if retained_weights else 0.0
    profile = ResidualProfile(
        residual_bit_count=int(residual_map.size),
        retained_check_count=len(reduced_rows),
        average_residual_row_weight=avg_weight,
        residual_row_weight_histogram=hist,
    )
    return residual_system, profile


def _validate_bits(arr: np.ndarray, *, expected_len: int, name: str) -> None:
    if arr.ndim != 1 or arr.size != expected_len:
        raise ValueError(f"{name} must be 1D length {expected_len}, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must use integer dtype, got {arr.dtype}")
    if not np.isin(arr, [0, 1]).all():
        raise ValueError(f"{name} values must be in {{0,1}}")


def _validate_indices(arr: np.ndarray, bit_count: int, name: str) -> None:
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must use integer dtype, got {arr.dtype}")
    if arr.size and (arr.min() < 0 or arr.max() >= bit_count):
        raise ValueError(f"{name} indices must be in [0, {bit_count})")
    if np.unique(arr).size != arr.size:
        raise ValueError(f"{name} must contain unique indices")

