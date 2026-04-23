"""Typed data contracts between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import BIT_COUNT
from .sparse import derive_column_supports, validate_neighbor_consistency


@dataclass(frozen=True)
class SparseParityRow:
    """One sparse GF(2) parity row: XOR(x_j for j in support) = rhs."""

    support: tuple[int, ...]
    rhs: int
    probe_id: str | None = None

    def validate(self, *, bit_count: int = BIT_COUNT) -> None:
        if self.rhs not in (0, 1):
            raise ValueError(f"rhs must be 0 or 1, got {self.rhs}")
        if not self.support:
            raise ValueError("support must be non-empty")
        if tuple(sorted(self.support)) != self.support:
            raise ValueError("support must be sorted ascending")
        if len(set(self.support)) != len(self.support):
            raise ValueError("support indices must be unique")
        for idx in self.support:
            if not 0 <= idx < bit_count:
                raise ValueError(f"support index out of range: {idx}")


@dataclass(frozen=True)
class ProblemMetadata:
    """Source metadata for reproducibility."""

    probe_family: str = "unknown"
    generator_version: str = "unknown"
    seed: int | None = None
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SparseParitySystem:
    """Sparse oracle-derived LDPC instance over encoded bits."""

    rows: tuple[SparseParityRow, ...]
    column_supports: tuple[tuple[int, ...], ...]
    bit_count: int = BIT_COUNT
    estimated_bsc_error: float | None = None

    @classmethod
    def from_rows(
        cls,
        *,
        rows: tuple[SparseParityRow, ...],
        bit_count: int = BIT_COUNT,
        estimated_bsc_error: float | None = None,
    ) -> SparseParitySystem:
        col_supports = derive_column_supports(
            row_supports=tuple(row.support for row in rows),
            bit_count=bit_count,
        )
        return cls(
            rows=rows,
            column_supports=col_supports,
            bit_count=bit_count,
            estimated_bsc_error=estimated_bsc_error,
        )

    def validate(self) -> None:
        if self.bit_count <= 0:
            raise ValueError(f"bit_count must be positive, got {self.bit_count}")
        if not self.rows:
            raise ValueError("rows must be non-empty")
        if len(self.column_supports) != self.bit_count:
            raise ValueError(
                f"column_supports must have length bit_count={self.bit_count}, got {len(self.column_supports)}"
            )
        if self.estimated_bsc_error is not None and not (0.0 <= self.estimated_bsc_error < 0.5):
            raise ValueError(
                f"estimated_bsc_error must be in [0, 0.5), got {self.estimated_bsc_error}"
            )

        row_supports = tuple(row.support for row in self.rows)
        for row in self.rows:
            row.validate(bit_count=self.bit_count)
        validate_neighbor_consistency(
            row_supports=row_supports,
            column_supports=self.column_supports,
            bit_count=self.bit_count,
        )


@dataclass(frozen=True)
class ProblemInstance:
    """Canonical BP input contract: (H, y, e, metadata)."""

    parity_system: SparseParitySystem
    metadata: ProblemMetadata = field(default_factory=ProblemMetadata)

    def validate(self) -> None:
        self.parity_system.validate()
        if self.parity_system.estimated_bsc_error is None:
            raise ValueError("parity_system.estimated_bsc_error must be set for BP reliability logic")


@dataclass(frozen=True)
class SyntheticProblemInstance:
    """Canonical synthetic thesis-interface instance: (H, y, e, x_true, metadata)."""

    problem: ProblemInstance
    x_true: np.ndarray
    noise_bits: np.ndarray

    def validate(self) -> None:
        self.problem.validate()
        _require_1d_int_bits(self.x_true, "x_true")
        if self.x_true.shape[0] != self.problem.parity_system.bit_count:
            raise ValueError(
                "x_true length must match parity_system bit_count "
                f"({self.problem.parity_system.bit_count}), got {self.x_true.shape[0]}"
            )
        _require_1d_int_bits(self.noise_bits, "noise_bits")
        if self.noise_bits.shape[0] != len(self.problem.parity_system.rows):
            raise ValueError(
                "noise_bits length must match number of rows "
                f"({len(self.problem.parity_system.rows)}), got {self.noise_bits.shape[0]}"
            )

        # Validate the generated observation model:
        # y_i = XOR_j h_ij x_true_j XOR noise_i
        for i, row in enumerate(self.problem.parity_system.rows):
            lhs = int(np.bitwise_xor.reduce(self.x_true[np.array(row.support, dtype=np.int64)]))
            expected_rhs = lhs ^ int(self.noise_bits[i])
            if row.rhs != expected_rhs:
                raise ValueError(
                    f"row {i} violates synthetic GF(2)+BSC model: rhs={row.rhs}, expected={expected_rhs}"
                )


@dataclass(frozen=True)
class ResidualSystem:
    """Reduced residual parity system passed to QUBO stage."""

    reduced_rows: tuple[SparseParityRow, ...]
    residual_index_map: np.ndarray
    unary_fixes: dict[int, int]
    dropped_row_count: int

    def validate(self) -> None:
        _require_1d_indices(self.residual_index_map, "residual_index_map")
        if len(set(self.residual_index_map.tolist())) != self.residual_index_map.size:
            raise ValueError("residual_index_map must contain unique global indices")

        if self.dropped_row_count < 0:
            raise ValueError("dropped_row_count must be non-negative")

        for k, v in self.unary_fixes.items():
            if not isinstance(k, int):
                raise ValueError("unary_fixes keys must be int local indices")
            if not 0 <= k < self.residual_index_map.size:
                raise ValueError(f"unary_fixes key out of range: {k}")
            if v not in (0, 1):
                raise ValueError(f"unary_fixes values must be 0/1, got {v}")

        for row in self.reduced_rows:
            row.validate(bit_count=self.residual_index_map.size)
            if any(idx >= self.residual_index_map.size for idx in row.support):
                raise ValueError("reduced row uses index outside residual variable range")


@dataclass(frozen=True)
class BPStats:
    """Residual summary statistics reported by BP handoff."""

    residual_bit_count: int
    retained_check_count: int | None
    average_residual_row_weight: float | None
    unsatisfied_check_count: int
    unsatisfied_check_rate: float

    def validate(self) -> None:
        if self.residual_bit_count < 0:
            raise ValueError("residual_bit_count must be non-negative")
        if self.retained_check_count is not None and self.retained_check_count < 0:
            raise ValueError("retained_check_count must be non-negative when provided")
        if self.average_residual_row_weight is not None and self.average_residual_row_weight < 0.0:
            raise ValueError("average_residual_row_weight must be non-negative when provided")
        if self.unsatisfied_check_count < 0:
            raise ValueError("unsatisfied_check_count must be non-negative")
        if not 0.0 <= self.unsatisfied_check_rate <= 1.0:
            raise ValueError("unsatisfied_check_rate must be in [0, 1]")


@dataclass(frozen=True)
class BPResult:
    """Output contract for Milestone B consumed by residualization/QUBO."""

    posterior_llr: np.ndarray
    hard_bits: np.ndarray
    fixed_indices: np.ndarray
    residual_indices: np.ndarray
    reduced_system: ResidualSystem | None
    stats: BPStats

    def validate(self) -> None:
        _require_1d_int_bits(self.hard_bits, "hard_bits")
        if self.hard_bits.shape[0] != BIT_COUNT:
            raise ValueError(
                f"hard_bits must have length {BIT_COUNT}, got {self.hard_bits.shape[0]}"
            )

        if self.posterior_llr.ndim != 1 or self.posterior_llr.shape[0] != BIT_COUNT:
            raise ValueError(
                f"posterior_llr must be 1D length {BIT_COUNT}, got {self.posterior_llr.shape}"
            )

        _require_1d_indices(self.fixed_indices, "fixed_indices")
        _require_1d_indices(self.residual_indices, "residual_indices")

        if np.intersect1d(self.fixed_indices, self.residual_indices).size:
            raise ValueError("fixed_indices and residual_indices must be disjoint")

        union = np.union1d(self.fixed_indices, self.residual_indices)
        if union.size != BIT_COUNT or not np.array_equal(union, np.arange(BIT_COUNT, dtype=np.int64)):
            raise ValueError("fixed_indices and residual_indices must partition all bit indices")

        self.stats.validate()
        if self.reduced_system is not None:
            self.reduced_system.validate()
            if not np.array_equal(
                np.sort(self.residual_indices), np.sort(self.reduced_system.residual_index_map)
            ):
                raise ValueError("residual_indices must match reduced_system.residual_index_map")


@dataclass(frozen=True)
class QUBOVariableDescriptor:
    """One QUBO variable mapping entry."""

    kind: str
    local_index: int

    def validate(self) -> None:
        allowed_kinds = {"residual_bit", "chain_ancilla", "product_ancilla", "encoding_ancilla"}
        if self.kind not in allowed_kinds:
            raise ValueError(f"kind must be one of {sorted(allowed_kinds)}, got {self.kind}")
        if self.local_index < 0:
            raise ValueError("local_index must be non-negative")


@dataclass(frozen=True)
class ResidualQUBOInstance:
    """QUBO-stage input contract built from residual system."""

    residual_system: ResidualSystem
    variable_map: tuple[QUBOVariableDescriptor, ...]

    def validate(self) -> None:
        self.residual_system.validate()
        if not self.variable_map:
            raise ValueError("variable_map must be non-empty")
        for descriptor in self.variable_map:
            descriptor.validate()


def _require_1d_indices(arr: np.ndarray, name: str) -> None:
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must use integer dtype, got {arr.dtype}")
    if arr.size and (arr.min() < 0 or arr.max() >= BIT_COUNT):
        raise ValueError(f"{name} indices must lie in [0, {BIT_COUNT})")
    if np.unique(arr).size != arr.size:
        raise ValueError(f"{name} must contain unique indices")


def _require_1d_int_bits(arr: np.ndarray, name: str) -> None:
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must use integer dtype, got {arr.dtype}")
    if arr.size and not np.isin(arr, [0, 1]).all():
        raise ValueError(f"{name} values must be in {{0, 1}}")

