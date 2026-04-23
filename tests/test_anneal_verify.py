from __future__ import annotations

import numpy as np

from anneal.solve import SolveConfig, solve_qubo
from anneal.verify import verify_qubo_solution
from pipeline.constants import BIT_COUNT
from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow, SparseParitySystem
from qubo.build import QUBOBuildConfig, build_residual_qubo


def test_qubo_solve_and_verify_accepts_valid_residual_solution() -> None:
    # Reduced system over local residual bits u0,u1 with u0 xor u1 = 1 and unary u0=1.
    reduced = ResidualSystem(
        reduced_rows=(SparseParityRow(support=(0, 1), rhs=1),),
        residual_index_map=np.array([0, 1], dtype=np.int64),
        unary_fixes={0: 1},
        dropped_row_count=0,
    )
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    fixed = np.array([j for j in range(BIT_COUNT) if j not in {0, 1}], dtype=np.int64)
    residual = np.array([0, 1], dtype=np.int64)
    stats = BPStats(
        residual_bit_count=2,
        retained_check_count=1,
        average_residual_row_weight=2.0,
        unsatisfied_check_count=0,
        unsatisfied_check_rate=0.0,
    )
    bp = BPResult(
        posterior_llr=np.zeros(BIT_COUNT, dtype=np.float64),
        hard_bits=hard,
        fixed_indices=fixed,
        residual_indices=residual,
        reduced_system=reduced,
        stats=stats,
    )
    full_system = SparseParitySystem.from_rows(
        rows=(SparseParityRow(support=(0, 1), rhs=1),),
        estimated_bsc_error=0.0,
    )
    built = build_residual_qubo(bp, QUBOBuildConfig(bias_gamma=0.0))
    solution = solve_qubo(built.model, SolveConfig(method="exhaustive"))
    verified = verify_qubo_solution(
        bp_result=bp,
        full_system=full_system,
        built_qubo=built,
        qubo_assignment=solution.assignment,
    )
    assert verified.accepted
    assert verified.reduced_ok
    assert verified.unary_ok


def test_verify_rejects_wrong_qubo_assignment() -> None:
    reduced = ResidualSystem(
        reduced_rows=(SparseParityRow(support=(0, 1), rhs=1),),
        residual_index_map=np.array([0, 1], dtype=np.int64),
        unary_fixes={0: 1},
        dropped_row_count=0,
    )
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    fixed = np.array([j for j in range(BIT_COUNT) if j not in {0, 1}], dtype=np.int64)
    residual = np.array([0, 1], dtype=np.int64)
    bp = BPResult(
        posterior_llr=np.zeros(BIT_COUNT, dtype=np.float64),
        hard_bits=hard,
        fixed_indices=fixed,
        residual_indices=residual,
        reduced_system=reduced,
        stats=BPStats(
            residual_bit_count=2,
            retained_check_count=1,
            average_residual_row_weight=2.0,
            unsatisfied_check_count=0,
            unsatisfied_check_rate=0.0,
        ),
    )
    full_system = SparseParitySystem.from_rows(
        rows=(SparseParityRow(support=(0, 1), rhs=1),),
        estimated_bsc_error=0.0,
    )
    built = build_residual_qubo(bp, QUBOBuildConfig(bias_gamma=0.0))
    bad = np.zeros(built.model.variable_count, dtype=np.int8)  # fails unary u0=1 and xor target
    verified = verify_qubo_solution(
        bp_result=bp,
        full_system=full_system,
        built_qubo=built,
        qubo_assignment=bad,
    )
    assert not verified.accepted
    assert not verified.unary_ok

