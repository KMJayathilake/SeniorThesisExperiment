from __future__ import annotations

import numpy as np

from oracle.synthetic import (
    generate_synthetic_thesis_instance,
    generate_toy_sparse_parity_system,
    sample_secret_coefficients,
    sample_secret_matrix,
)
from pipeline.constants import BIT_COUNT
from pipeline.contracts import ProblemMetadata
from pipeline.verify import verify_full_parity_system


def test_sample_secret_coefficients_domain_exact_pmf() -> None:
    rng = np.random.default_rng(1234)
    s = sample_secret_coefficients(size=2000, method="exact_pmf", rng=rng)
    assert s.shape == (2000,)
    assert np.all((s >= -3) & (s <= 3))


def test_sample_secret_coefficients_domain_cbd3_bits() -> None:
    rng = np.random.default_rng(5678)
    s = sample_secret_coefficients(size=2000, method="cbd3_bits", rng=rng)
    assert s.shape == (2000,)
    assert np.all((s >= -3) & (s <= 3))


def test_sample_secret_matrix_shape() -> None:
    rng = np.random.default_rng(999)
    m = sample_secret_matrix(k=2, n=256, method="exact_pmf", rng=rng)
    assert m.shape == (2, 256)
    assert np.all((m >= -3) & (m <= 3))


def test_generate_toy_sparse_parity_system_index_safety() -> None:
    rng = np.random.default_rng(2026)
    system = generate_toy_sparse_parity_system(
        row_count=64,
        bit_count=BIT_COUNT,
        min_weight=2,
        max_weight=5,
        estimated_bsc_error=0.12,
        rng=rng,
    )

    assert len(system.rows) == 64
    for row in system.rows:
        assert 2 <= len(row.support) <= 5
        assert all(0 <= idx < BIT_COUNT for idx in row.support)
        assert row.rhs in (0, 1)


def test_generate_synthetic_thesis_instance_noiseless_model() -> None:
    rng = np.random.default_rng(31415)
    instance = generate_synthetic_thesis_instance(
        row_count=80,
        bsc_error=0.0,
        min_weight=2,
        max_weight=6,
        rng=rng,
    )
    instance.validate()
    assert instance.x_true.shape == (BIT_COUNT,)
    assert instance.noise_bits.shape == (80,)
    assert np.all(instance.noise_bits == 0)
    assert verify_full_parity_system(instance.problem.parity_system, instance.x_true)


def test_generate_synthetic_thesis_instance_noisy_has_metadata_and_bounds() -> None:
    rng = np.random.default_rng(2718)
    metadata = ProblemMetadata(
        probe_family="toy-probes",
        generator_version="A-upgrade-v1",
        seed=2718,
        tags={"team": "thesis"},
    )
    instance = generate_synthetic_thesis_instance(
        row_count=128,
        bsc_error=0.12,
        min_weight=2,
        max_weight=5,
        metadata=metadata,
        rng=rng,
    )
    instance.validate()
    assert instance.problem.parity_system.estimated_bsc_error == 0.12
    assert instance.problem.metadata.tags["synthetic_frontend"] == "true"
    assert instance.problem.metadata.tags["team"] == "thesis"
    assert np.all((instance.x_true == 0) | (instance.x_true == 1))

