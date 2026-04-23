from __future__ import annotations

import numpy as np

from pipeline.constants import BIT_COUNT
from pipeline.contracts import SparseParityRow, SparseParitySystem
from qubo.residualize import build_residual_system


def test_residualization_row_handling_and_mapping() -> None:
    # Rows:
    # 0) support only fixed bits -> dropped
    # 1) singleton residual -> unary fix
    # 2) residual weight 2 -> retained
    # 3) residual weight 3 -> retained
    rows = (
        SparseParityRow(support=(0, 1), rhs=1, probe_id="r0"),
        SparseParityRow(support=(0, 2), rhs=0, probe_id="r1"),
        SparseParityRow(support=(2, 3), rhs=1, probe_id="r2"),
        SparseParityRow(support=(1, 2, 4), rhs=0, probe_id="r3"),
    )
    system = SparseParitySystem.from_rows(rows=rows, estimated_bsc_error=0.1)
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    hard[0] = 1
    hard[1] = 0
    hard[2] = 1
    hard[3] = 0
    hard[4] = 1

    residual = np.array([2, 3, 4], dtype=np.int64)
    fixed = np.array([j for j in range(BIT_COUNT) if j not in {2, 3, 4}], dtype=np.int64)
    reduced, profile = build_residual_system(
        parity_system=system,
        hard_bits=hard,
        fixed_indices=fixed,
        residual_indices=residual,
    )

    # row 0 dropped (no residual), row 1 unary, rows 2-3 retained
    assert reduced.dropped_row_count == 2
    assert reduced.residual_index_map.tolist() == [2, 3, 4]
    assert reduced.unary_fixes == {0: 1}  # row1: rhs(0) xor fixed bit x0(1) = 1
    assert len(reduced.reduced_rows) == 2
    assert reduced.reduced_rows[0].support == (0, 1)  # global (2,3) -> local (0,1)
    assert reduced.reduced_rows[0].rhs == 1
    assert reduced.reduced_rows[1].support == (0, 2)  # global (2,4) -> local (0,2)
    assert reduced.reduced_rows[1].rhs == 0

    assert profile.residual_bit_count == 3
    assert profile.retained_check_count == 2
    assert profile.average_residual_row_weight == 2.0
    assert profile.residual_row_weight_histogram == {2: 2}


def test_residualization_conflicting_unary_constraints_tie_out() -> None:
    rows = (
        SparseParityRow(support=(0, 2), rhs=0),
        SparseParityRow(support=(0, 2), rhs=1),
    )
    system = SparseParitySystem.from_rows(rows=rows, estimated_bsc_error=0.0)
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    hard[0] = 0
    residual = np.array([2], dtype=np.int64)
    fixed = np.array([j for j in range(BIT_COUNT) if j != 2], dtype=np.int64)

    reduced, _profile = build_residual_system(
        parity_system=system,
        hard_bits=hard,
        fixed_indices=fixed,
        residual_indices=residual,
    )
    # Equal conflicting singleton evidence should produce no hard unary fix.
    assert reduced.unary_fixes == {}

