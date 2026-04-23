"""Schemas and utilities for runner config and outputs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResultRow:
    """Flat row saved to CSV for aggregation."""

    data: dict[str, object]

