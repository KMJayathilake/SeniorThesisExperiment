"""Sparse parity neighbor-list utilities."""

from __future__ import annotations


def derive_column_supports(
    *, row_supports: tuple[tuple[int, ...], ...], bit_count: int
) -> tuple[tuple[int, ...], ...]:
    """Derive canonical column supports N(j) from row supports M(i)."""
    if bit_count <= 0:
        raise ValueError(f"bit_count must be positive, got {bit_count}")
    columns: list[list[int]] = [[] for _ in range(bit_count)]
    for i, support in enumerate(row_supports):
        for j in support:
            if not 0 <= j < bit_count:
                raise ValueError(f"row {i} has out-of-range column {j} for bit_count={bit_count}")
            columns[j].append(i)
    return tuple(tuple(col) for col in columns)


def validate_neighbor_consistency(
    *,
    row_supports: tuple[tuple[int, ...], ...],
    column_supports: tuple[tuple[int, ...], ...],
    bit_count: int,
) -> None:
    """Ensure row supports M(i) and column supports N(j) are mutually consistent."""
    if len(column_supports) != bit_count:
        raise ValueError(
            f"column_supports length must equal bit_count={bit_count}, got {len(column_supports)}"
        )
    derived = derive_column_supports(row_supports=row_supports, bit_count=bit_count)
    if derived != column_supports:
        raise ValueError("row supports and column supports are inconsistent")

