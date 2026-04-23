from __future__ import annotations

import numpy as np

from anneal.metrics import compute_verification_rate_metrics
from pipeline.constants import BIT_COUNT
from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow, SparseParitySystem
from qubo.build import QUBOBuildConfig, build_residual_qubo


def test_verification_rate_metrics_fields() -> None:
    reduced = ResidualSystem(
        reduced_rows=(SparseParityRow(support=(0, 1), rhs=1),),
        residual_index_map=np.array([0, 1], dtype=np.int64),
        unary_fixes={0: 1},
        dropped_row_count=0,
    )
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    residual = np.array([0, 1], dtype=np.int64)
    fixed = np.array([j for j in range(BIT_COUNT) if j not in {0, 1}], dtype=np.int64)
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

    good = np.zeros(built.model.variable_count, dtype=np.int8)
    good[built.residual_to_qubo[0]] = 1
    bad = np.zeros(built.model.variable_count, dtype=np.int8)

    metrics = compute_verification_rate_metrics(
        bp_result=bp,
        full_system=full_system,
        built_qubo=built,
        sample_assignments=[good, bad],
    )
    assert metrics.sample_count == 2
    assert 0.0 <= metrics.raw_minimum_energy_rate <= 1.0
    assert 0.0 <= metrics.reduced_verification_pass_rate <= 1.0
    assert 0.0 <= metrics.full_acceptance_rate <= 1.0
    assert 0.0 <= metrics.encoding_filter_drop_rate <= 1.0

