"""Sparse Tanner-graph helpers for BP."""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.contracts import SparseParitySystem


@dataclass(frozen=True)
class TannerGraph:
    """Canonical Tanner graph neighbor sets M(i), N(j)."""

    row_neighbors: tuple[tuple[int, ...], ...]  # M(i)
    col_neighbors: tuple[tuple[int, ...], ...]  # N(j)
    rhs: tuple[int, ...]
    bit_count: int

    @property
    def check_count(self) -> int:
        return len(self.row_neighbors)


def build_tanner_graph(system: SparseParitySystem) -> TannerGraph:
    """Build BP-ready Tanner graph from canonical sparse parity system."""
    system.validate()
    return TannerGraph(
        row_neighbors=tuple(row.support for row in system.rows),
        col_neighbors=system.column_supports,
        rhs=tuple(int(row.rhs) for row in system.rows),
        bit_count=system.bit_count,
    )

