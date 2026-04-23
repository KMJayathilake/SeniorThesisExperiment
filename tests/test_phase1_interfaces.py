from __future__ import annotations

import numpy as np
import pytest

from pipeline.constants import BIT_COUNT
from pipeline.contracts import (
    BPResult,
    BPStats,
    ProblemInstance,
    ProblemMetadata,
    ResidualSystem,
    SparseParityRow,
    SparseParitySystem,
)
from pipeline.indexing import ResidualIndexing, bit_coordinate, flat_bit_index
from pipeline.verify import (
    lift_residual_solution,
    parity_syndrome_metrics,
    verify_encoding_validity,
    verify_full_parity_system,
    verify_reduced_parity_system,
)


def test_flat_index_round_trip() -> None:
    for poly in (0, 1):
        for coeff in (0, 17, 255):
            for plane in (2, 1, 0):
                idx = flat_bit_index(poly, coeff, plane)
                got = bit_coordinate(idx)
                assert (got.poly_idx, got.coeff_idx, got.bit_plane) == (poly, coeff, plane)


def test_sparse_parity_row_validate_happy_path() -> None:
    row = SparseParityRow(support=(0, 5, 42), rhs=1, probe_id="probe-001")
    row.validate()


def test_sparse_parity_row_rejects_duplicates() -> None:
    row = SparseParityRow(support=(1, 1, 2), rhs=0)
    with pytest.raises(ValueError, match="unique"):
        row.validate()


def test_sparse_system_validates_bsc_range() -> None:
    row = SparseParityRow(support=(0, 1), rhs=1)
    sys_ok = SparseParitySystem.from_rows(rows=(row,), estimated_bsc_error=0.10)
    sys_ok.validate()

    sys_bad = SparseParitySystem.from_rows(rows=(row,), estimated_bsc_error=0.60)
    with pytest.raises(ValueError, match="estimated_bsc_error"):
        sys_bad.validate()


def test_bp_result_partition_contract() -> None:
    posterior = np.zeros(BIT_COUNT, dtype=np.float64)
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    fixed = np.arange(0, 1000, dtype=np.int64)
    residual = np.arange(1000, BIT_COUNT, dtype=np.int64)
    reduced_row = SparseParityRow(support=(0, 2), rhs=1)
    reduced_system = ResidualSystem(
        reduced_rows=(reduced_row,),
        residual_index_map=residual,
        unary_fixes={1: 0},
        dropped_row_count=0,
    )
    stats = BPStats(
        residual_bit_count=residual.size,
        retained_check_count=1,
        average_residual_row_weight=2.0,
        unsatisfied_check_count=0,
        unsatisfied_check_rate=0.0,
    )

    result = BPResult(
        posterior_llr=posterior,
        hard_bits=hard,
        fixed_indices=fixed,
        residual_indices=residual,
        reduced_system=reduced_system,
        stats=stats,
    )
    result.validate()


def test_residual_system_local_indexing_contract() -> None:
    reduced_row = SparseParityRow(support=(0, 2), rhs=1)
    residual_map = np.array([10, 22, 35], dtype=np.int64)
    residual = ResidualSystem(
        reduced_rows=(reduced_row,),
        residual_index_map=residual_map,
        unary_fixes={1: 0},
        dropped_row_count=3,
    )
    residual.validate()


def test_problem_instance_requires_noise_error() -> None:
    row = SparseParityRow(support=(0, 1), rhs=1)
    system = SparseParitySystem.from_rows(rows=(row,), estimated_bsc_error=0.12)
    instance = ProblemInstance(
        parity_system=system,
        metadata=ProblemMetadata(probe_family="toy", generator_version="v1", seed=123),
    )
    instance.validate()


def test_residual_indexing_round_trip() -> None:
    mapping = ResidualIndexing(global_indices=np.array([10, 22, 35], dtype=np.int64))
    assert mapping.to_global(1) == 22
    assert mapping.to_residual(35) == 2


def test_parity_verify_and_metrics() -> None:
    system = SparseParitySystem.from_rows(
        rows=(
            SparseParityRow(support=(0, 1), rhs=1),
            SparseParityRow(support=(1, 2), rhs=0),
        ),
        estimated_bsc_error=0.1,
    )
    x = np.zeros(BIT_COUNT, dtype=np.int8)
    x[0] = 1
    assert verify_full_parity_system(system, x)
    metrics = parity_syndrome_metrics(system, x)
    assert metrics.unsatisfied_count == 0
    assert metrics.total_checks == 2


def test_reduced_verify_and_lift() -> None:
    residual = ResidualSystem(
        reduced_rows=(SparseParityRow(support=(0, 1), rhs=1),),
        residual_index_map=np.array([100, 200], dtype=np.int64),
        unary_fixes={},
        dropped_row_count=0,
    )
    q = np.array([1, 0], dtype=np.int8)
    assert verify_reduced_parity_system(residual, q)
    base = np.zeros(BIT_COUNT, dtype=np.int8)
    lifted = lift_residual_solution(
        base_assignment=base,
        residual_index_map=residual.residual_index_map,
        residual_assignment=q,
    )
    assert lifted[100] == 1
    assert lifted[200] == 0


def test_encoding_validity_detects_invalid_111() -> None:
    x = np.zeros(BIT_COUNT, dtype=np.int8)
    x[0:3] = np.array([1, 1, 1], dtype=np.int8)
    ok, bad = verify_encoding_validity(x)
    assert not ok
    assert bad == [0]

