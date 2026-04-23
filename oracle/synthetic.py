"""Synthetic generators for Milestone A."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np

from pipeline.constants import BIT_COUNT, COEFF_COUNT
from pipeline.contracts import (
    ProblemInstance,
    ProblemMetadata,
    SparseParityRow,
    SparseParitySystem,
    SyntheticProblemInstance,
)
from oracle.encoding import encode_coefficient

# Exact CBD3 PMF over {-3..3}: [1, 6, 15, 20, 15, 6, 1] / 64.
_CBD3_VALUES = np.arange(-3, 4, dtype=np.int8)
_CBD3_PROB = np.array([1, 6, 15, 20, 15, 6, 1], dtype=np.float64) / 64.0


def sample_secret_coefficients(
    size: int = COEFF_COUNT,
    *,
    method: Literal["exact_pmf", "cbd3_bits"] = "exact_pmf",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample synthetic secret coefficients in [-3, 3].

    - exact_pmf: direct categorical draw from the CBD3 distribution.
    - cbd3_bits: sample as Bin(3,1/2) - Bin(3,1/2), matching CBD3 form.
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    rng = rng if rng is not None else np.random.default_rng()
    if method == "exact_pmf":
        return rng.choice(_CBD3_VALUES, size=size, p=_CBD3_PROB).astype(np.int8)
    if method == "cbd3_bits":
        a = rng.binomial(n=3, p=0.5, size=size)
        b = rng.binomial(n=3, p=0.5, size=size)
        return (a - b).astype(np.int8)
    raise ValueError(f"unsupported method: {method}")


def sample_secret_matrix(
    *,
    k: int = 2,
    n: int = 256,
    method: Literal["exact_pmf", "cbd3_bits"] = "exact_pmf",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample secret coefficients in matrix form with shape (k, n)."""
    if k <= 0 or n <= 0:
        raise ValueError(f"k and n must be positive, got k={k}, n={n}")
    flat = sample_secret_coefficients(size=k * n, method=method, rng=rng)
    return flat.reshape(k, n)


def generate_toy_sparse_parity_system(
    *,
    row_count: int,
    bit_count: int = BIT_COUNT,
    min_weight: int = 2,
    max_weight: int = 6,
    estimated_bsc_error: float | None = None,
    rng: np.random.Generator | None = None,
) -> SparseParitySystem:
    """Generate a toy sparse GF(2) parity system for decoder development."""
    if row_count <= 0:
        raise ValueError(f"row_count must be positive, got {row_count}")
    if bit_count <= 0:
        raise ValueError(f"bit_count must be positive, got {bit_count}")
    if min_weight < 1:
        raise ValueError(f"min_weight must be >= 1, got {min_weight}")
    if max_weight < min_weight:
        raise ValueError(f"max_weight must be >= min_weight, got {max_weight} < {min_weight}")
    if max_weight > bit_count:
        raise ValueError(f"max_weight must be <= bit_count ({bit_count}), got {max_weight}")

    rng = rng if rng is not None else np.random.default_rng()
    rows: list[SparseParityRow] = []
    for i in range(row_count):
        weight = int(rng.integers(min_weight, max_weight + 1))
        support = tuple(sorted(int(x) for x in rng.choice(bit_count, size=weight, replace=False)))
        rhs = int(rng.integers(0, 2))
        row = SparseParityRow(support=support, rhs=rhs, probe_id=f"toy-{i}")
        row.validate()
        rows.append(row)

    system = SparseParitySystem.from_rows(
        rows=tuple(rows),
        bit_count=bit_count,
        estimated_bsc_error=estimated_bsc_error,
    )
    system.validate()
    return system


def generate_synthetic_thesis_instance(
    *,
    row_count: int,
    bit_count: int = BIT_COUNT,
    min_weight: int = 2,
    max_weight: int = 6,
    bsc_error: float = 0.0,
    coeff_method: Literal["exact_pmf", "cbd3_bits"] = "exact_pmf",
    metadata: ProblemMetadata | None = None,
    rng: np.random.Generator | None = None,
) -> SyntheticProblemInstance:
    """Generate canonical synthetic instance: (H, y, e, x_true, metadata)."""
    if bit_count != BIT_COUNT:
        raise ValueError(f"bit_count must be {BIT_COUNT} for canonical thesis interface, got {bit_count}")
    if not (0.0 <= bsc_error < 0.5):
        raise ValueError(f"bsc_error must be in [0, 0.5), got {bsc_error}")

    rng = rng if rng is not None else np.random.default_rng()
    meta = metadata if metadata is not None else ProblemMetadata()

    coeffs = sample_secret_coefficients(size=COEFF_COUNT, method=coeff_method, rng=rng)
    x_true = _encode_coefficients_to_bits(coeffs)

    rows: list[SparseParityRow] = []
    noise_bits = rng.binomial(n=1, p=bsc_error, size=row_count).astype(np.int8)
    for i in range(row_count):
        weight = int(rng.integers(min_weight, max_weight + 1))
        support = tuple(sorted(int(x) for x in rng.choice(bit_count, size=weight, replace=False)))
        lhs = int(np.bitwise_xor.reduce(x_true[np.array(support, dtype=np.int64)]))
        rhs = lhs ^ int(noise_bits[i])
        row = SparseParityRow(support=support, rhs=rhs, probe_id=f"synthetic-{i}")
        row.validate(bit_count=bit_count)
        rows.append(row)

    parity = SparseParitySystem.from_rows(
        rows=tuple(rows),
        bit_count=bit_count,
        estimated_bsc_error=bsc_error,
    )
    problem = ProblemInstance(
        parity_system=parity,
        metadata=replace(
            meta,
            tags={
                **meta.tags,
                "synthetic_frontend": "true",
                "coeff_method": coeff_method,
                "row_count": str(row_count),
            },
        ),
    )
    instance = SyntheticProblemInstance(
        problem=problem,
        x_true=x_true,
        noise_bits=noise_bits,
    )
    instance.validate()
    return instance


def _encode_coefficients_to_bits(coefficients: np.ndarray) -> np.ndarray:
    if coefficients.shape != (COEFF_COUNT,):
        raise ValueError(f"coefficients must have shape ({COEFF_COUNT},), got {coefficients.shape}")
    bits = np.zeros(BIT_COUNT, dtype=np.int8)
    cursor = 0
    for v in coefficients:
        b2, b1, b0 = encode_coefficient(int(v))
        bits[cursor : cursor + 3] = np.array([b2, b1, b0], dtype=np.int8)
        cursor += 3
    return bits

