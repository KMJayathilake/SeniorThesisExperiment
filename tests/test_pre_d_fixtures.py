from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.contracts import ResidualSystem, SparseParityRow, SparseParitySystem
from pipeline.verify import (
    lift_residual_solution,
    parity_syndrome_metrics,
    verify_reduced_parity_system,
)


def test_pre_d_fixture_bank_exists_and_is_well_formed() -> None:
    root = Path(__file__).resolve().parents[1]
    fixture_dir = root / "experiments" / "fixtures"
    names = ["tiny", "medium", "stress"]

    for name in names:
        path = fixture_dir / f"{name}.json"
        assert path.exists(), f"missing fixture file: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))

        assert data["fixture_name"] == name
        assert "full_system" in data
        assert "bp_output" in data
        assert "reduced_system" in data
        assert "verification" in data


def test_pre_d_fixture_lifting_and_consistency() -> None:
    root = Path(__file__).resolve().parents[1]
    fixture_dir = root / "experiments" / "fixtures"
    names = ["tiny", "medium", "stress"]

    for name in names:
        data = json.loads((fixture_dir / f"{name}.json").read_text(encoding="utf-8"))
        full = data["full_system"]
        rows = tuple(
            SparseParityRow(
                support=tuple(int(x) for x in row["support"]),
                rhs=int(row["rhs"]),
                probe_id=row["probe_id"],
            )
            for row in full["rows"]
        )
        system = SparseParitySystem.from_rows(
            rows=rows,
            bit_count=int(full["bit_count"]),
            estimated_bsc_error=float(full["estimated_bsc_error"]),
        )

        hard = np.array(data["bp_output"]["hard_bits"], dtype=np.int8)
        residual_map = np.array(data["reduced_system"]["residual_index_map"], dtype=np.int64)
        residual_assignment = hard[residual_map]
        lifted = lift_residual_solution(
            base_assignment=hard.copy(),
            residual_index_map=residual_map,
            residual_assignment=residual_assignment,
        )
        assert np.array_equal(lifted, hard)

        reduced_rows = tuple(
            SparseParityRow(
                support=tuple(int(x) for x in row["support"]),
                rhs=int(row["rhs"]),
                probe_id=row["probe_id"],
            )
            for row in data["reduced_system"]["rows"]
        )
        unary = {int(k): int(v) for k, v in data["reduced_system"]["unary_fixes"].items()}
        reduced = ResidualSystem(
            reduced_rows=reduced_rows,
            residual_index_map=residual_map,
            unary_fixes=unary,
            dropped_row_count=int(data["reduced_system"]["dropped_row_count"]),
        )
        reduced_ok = verify_reduced_parity_system(reduced, residual_assignment)
        assert reduced_ok == bool(data["verification"]["reduced_assignment_ok"])

        metrics = parity_syndrome_metrics(system, lifted)
        assert metrics.unsatisfied_count == int(data["verification"]["lifted_unsatisfied_check_count"])

