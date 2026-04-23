from __future__ import annotations

import math

import numpy as np

from bp.decoder import BPConfig, decode_bp
from bp.llr import check_channel_reliability, prior_llr_for_bit_plane
from pipeline.constants import BIT_COUNT
from pipeline.contracts import ProblemInstance, ProblemMetadata, SparseParityRow, SparseParitySystem


def test_prior_llrs_match_cbd3_marginals() -> None:
    assert math.isclose(prior_llr_for_bit_plane(0), 0.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(prior_llr_for_bit_plane(1), math.log(7.0 / 9.0), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(prior_llr_for_bit_plane(2), math.log(21.0 / 11.0), rel_tol=0.0, abs_tol=1e-12)


def test_channel_reliability_for_bsc() -> None:
    lch, rho = check_channel_reliability(0.1)
    assert math.isclose(lch, math.log(0.9 / 0.1), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(rho, 0.8, rel_tol=0.0, abs_tol=1e-12)


def test_bp_noiseless_singleton_checks_recover_bits() -> None:
    # Easy planted instance: first 3 bits are fixed by singleton checks.
    rows = (
        SparseParityRow(support=(0,), rhs=1),
        SparseParityRow(support=(1,), rhs=0),
        SparseParityRow(support=(2,), rhs=1),
    )
    system = SparseParitySystem.from_rows(rows=rows, estimated_bsc_error=0.0)
    problem = ProblemInstance(
        parity_system=system,
        metadata=ProblemMetadata(probe_family="unit", generator_version="bp-test"),
    )
    cfg = BPConfig(max_iterations=8, damping_alpha=1.0, confidence_threshold=5.0, stabilize_epsilon=0.0)
    result = decode_bp(problem, cfg)

    assert result.hard_bits.shape == (BIT_COUNT,)
    assert int(result.hard_bits[0]) == 1
    assert int(result.hard_bits[1]) == 0
    assert int(result.hard_bits[2]) == 1

    # High-confidence constrained bits should be in F.
    assert 0 in set(result.fixed_indices.tolist())
    assert 1 in set(result.fixed_indices.tolist())
    assert 2 in set(result.fixed_indices.tolist())
    assert result.stats.unsatisfied_check_count == 0
    assert result.reduced_system is not None
    assert np.array_equal(np.sort(result.reduced_system.residual_index_map), np.sort(result.residual_indices))


def test_bp_result_partition_invariants_hold() -> None:
    rows = (SparseParityRow(support=(0, 1), rhs=1),)
    system = SparseParitySystem.from_rows(rows=rows, estimated_bsc_error=0.05)
    problem = ProblemInstance(parity_system=system)
    result = decode_bp(problem, BPConfig(max_iterations=3, confidence_threshold=1.0))
    # validate() is also called internally; this checks runtime object shape.
    result.validate()
    assert result.fixed_indices.size + result.residual_indices.size == BIT_COUNT
    assert result.stats.retained_check_count is not None
    assert result.stats.average_residual_row_weight is not None

