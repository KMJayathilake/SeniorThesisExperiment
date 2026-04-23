from __future__ import annotations

import numpy as np

from anneal.solve import SolveConfig, solve_qubo
from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow, SparseParitySystem
from postprocess.verify import verify_residual_candidate
from qubo.build import QUBOBuildConfig, build_residual_qubo


def test_verify_residual_accepts_exhaustive_solution() -> None:
    from pipeline.constants import BIT_COUNT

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
    sol = solve_qubo(built.model, SolveConfig(method="exhaustive"))
    vids = tuple(range(built.model.variable_count))
    vr = verify_residual_candidate(
        sample_binary=sol.assignment,
        variable_ids=vids,
        built=built,
        bp_result=bp,
        full_system=full_system,
        x_true=None,
    )
    assert vr.accepted_thesis
    assert vr.feasible
