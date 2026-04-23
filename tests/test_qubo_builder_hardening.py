from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from anneal.solve import SolveConfig, solve_qubo
from pipeline.constants import BIT_COUNT
from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow
from qubo.build import QUBOBuildConfig, build_residual_qubo


def test_known_optimum_fixtures() -> None:
    root = Path(__file__).resolve().parents[1]
    fixture_dir = root / "experiments" / "qubo_fixtures"
    for name in ["tiny_unique", "weight3_unique"]:
        data = json.loads((fixture_dir / f"{name}.json").read_text(encoding="utf-8"))
        bp = _bp_from_fixture(data)
        cfg = QUBOBuildConfig(**data["qubo_config"])
        built = build_residual_qubo(bp, cfg)
        sol = solve_qubo(built.model, SolveConfig(method="exhaustive"))

        residual_vals = sol.assignment[built.residual_to_qubo.astype(np.int64)].astype(np.int8).tolist()
        assert residual_vals == data["expected"]["unique_residual_assignment"]
        assert abs(sol.energy - float(data["expected"]["minimum_energy"])) <= 1e-9

        kinds = [desc.kind for desc in built.instance.variable_map]
        assert kinds.count("chain_ancilla") == int(data["expected"]["chain_ancilla_count"])
        assert kinds.count("product_ancilla") == int(data["expected"]["product_ancilla_count"])
        assert kinds.count("encoding_ancilla") == int(data["expected"]["encoding_ancilla_count"])


def test_builder_weight3_weight4_and_partial_triple_behavior() -> None:
    # mixed rows sharing residual bits and containing a partial coefficient triple.
    reduced = ResidualSystem(
        reduced_rows=(
            SparseParityRow(support=(0, 1, 2), rhs=0, probe_id="w3"),
            SparseParityRow(support=(1, 2, 3, 4), rhs=1, probe_id="w4"),
            SparseParityRow(support=(2, 5), rhs=1, probe_id="w2"),
        ),
        residual_index_map=np.array([0, 1, 2, 3, 4, 6], dtype=np.int64),
        unary_fixes={},
        dropped_row_count=0,
    )
    bp = _bp_from_residual(reduced, posterior_llr=np.zeros(6, dtype=np.float64))
    built = build_residual_qubo(bp, QUBOBuildConfig(bias_gamma=0.0))
    kinds = [d.kind for d in built.instance.variable_map]

    # ancilla counts are additive across rows: (w3 -> 1/1), (w4 -> 2/2), (w2 -> 0/0).
    assert kinds.count("chain_ancilla") == 3
    assert kinds.count("product_ancilla") == 3

    # encoding ancilla applies only to full residual triples:
    # coefficient 0 has bits {0,1,2} present -> one ancilla; others partial -> none.
    assert kinds.count("encoding_ancilla") == 1


def test_weight4_fixture_expected_ancilla_counts() -> None:
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "experiments" / "qubo_fixtures" / "weight4_mixed.json").read_text(encoding="utf-8"))
    bp = _bp_from_fixture(data)
    built = build_residual_qubo(bp, QUBOBuildConfig(**data["qubo_config"]))
    kinds = [d.kind for d in built.instance.variable_map]
    assert kinds.count("chain_ancilla") == int(data["expected"]["chain_ancilla_count"])
    assert kinds.count("product_ancilla") == int(data["expected"]["product_ancilla_count"])
    assert kinds.count("encoding_ancilla") == int(data["expected"]["encoding_ancilla_count"])


def _bp_from_fixture(data: dict) -> BPResult:
    residual_map = np.array(data["residual_system"]["residual_index_map"], dtype=np.int64)
    rows = tuple(
        SparseParityRow(
            support=tuple(int(x) for x in row["support"]),
            rhs=int(row["rhs"]),
            probe_id=row.get("probe_id"),
        )
        for row in data["residual_system"]["rows"]
    )
    unary = {int(k): int(v) for k, v in data["residual_system"]["unary_fixes"].items()}
    reduced = ResidualSystem(
        reduced_rows=rows,
        residual_index_map=residual_map,
        unary_fixes=unary,
        dropped_row_count=int(data["residual_system"]["dropped_row_count"]),
    )
    post_local = np.array(data["bp_result"]["posterior_llr"], dtype=np.float64)
    return _bp_from_residual(reduced, posterior_llr=post_local)


def _bp_from_residual(reduced: ResidualSystem, posterior_llr: np.ndarray) -> BPResult:
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    fixed = np.array([j for j in range(BIT_COUNT) if j not in set(reduced.residual_index_map.tolist())], dtype=np.int64)
    residual = reduced.residual_index_map.copy()
    llr = np.zeros(BIT_COUNT, dtype=np.float64)
    llr[residual] = posterior_llr
    stats = BPStats(
        residual_bit_count=int(residual.size),
        retained_check_count=len(reduced.reduced_rows),
        average_residual_row_weight=float(np.mean([len(r.support) for r in reduced.reduced_rows]))
        if reduced.reduced_rows
        else 0.0,
        unsatisfied_check_count=0,
        unsatisfied_check_rate=0.0,
    )
    return BPResult(
        posterior_llr=llr,
        hard_bits=hard,
        fixed_indices=fixed,
        residual_indices=residual,
        reduced_system=reduced,
        stats=stats,
    )

