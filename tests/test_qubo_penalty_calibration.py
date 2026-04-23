from __future__ import annotations

import numpy as np

from anneal.solve import SolveConfig, solve_qubo
from anneal.verify import verify_qubo_solution
from pipeline.constants import BIT_COUNT
from pipeline.contracts import BPResult, BPStats, ResidualSystem, SparseParityRow, SparseParitySystem
from qubo.build import QUBOBuildConfig, build_residual_qubo
from qubo.gadgets import xor_definition_terms


def test_too_small_mu_allows_illegal_product_ancilla_minimum() -> None:
    # Standalone xor-definition model (x,y,a,w): with very small mu, illegal w can dominate.
    from qubo.build import QUBOModel

    model = QUBOModel(variable_count=4, offset=0.0, linear={}, quadratic={})
    const, lin, quad = xor_definition_terms(0, 1, 2, 3, scale=1.0, mu=0.1)
    model.add_constant(const)
    for i, c in lin.items():
        model.add_linear(i, c)
    for (i, j), c in quad.items():
        model.add_quadratic(i, j, c)

    sol = solve_qubo(model, SolveConfig(method="exhaustive"))
    x, y, _a, w = [int(v) for v in sol.assignment.tolist()]
    assert w != (x * y)


def test_large_bias_can_override_parity_if_penalty_too_small() -> None:
    reduced = ResidualSystem(
        reduced_rows=(SparseParityRow(support=(0, 1), rhs=1),),
        residual_index_map=np.array([0, 1], dtype=np.int64),
        unary_fixes={},
        dropped_row_count=0,
    )
    # Strong negative LLRs favor q=1 for both bits (parity-violating for rhs=1).
    bp = _bp_from_residual(reduced, np.array([-5.0, -5.0], dtype=np.float64))
    full_system = SparseParitySystem.from_rows(
        rows=(SparseParityRow(support=(0, 1), rhs=1),),
        estimated_bsc_error=0.0,
    )

    weak = build_residual_qubo(
        bp,
        QUBOBuildConfig(lambda_xor=0.4, lambda_unary=10.0, mu_xor=1.0, bias_gamma=2.5, bias_llr_clip=6.0),
    )
    weak_sol = solve_qubo(weak.model, SolveConfig(method="exhaustive"))
    weak_ver = verify_qubo_solution(
        bp_result=bp,
        full_system=full_system,
        built_qubo=weak,
        qubo_assignment=weak_sol.assignment,
    )
    assert not weak_ver.reduced_ok

    strong = build_residual_qubo(
        bp,
        QUBOBuildConfig(lambda_xor=20.0, lambda_unary=10.0, mu_xor=12.0, bias_gamma=2.5, bias_llr_clip=6.0),
    )
    strong_sol = solve_qubo(strong.model, SolveConfig(method="exhaustive"))
    strong_ver = verify_qubo_solution(
        bp_result=bp,
        full_system=full_system,
        built_qubo=strong,
        qubo_assignment=strong_sol.assignment,
    )
    assert strong_ver.reduced_ok


def test_encoding_penalty_can_lose_to_bias_when_too_small() -> None:
    # Full residual triple for one coefficient; no parity rows.
    reduced = ResidualSystem(
        reduced_rows=tuple(),
        residual_index_map=np.array([0, 1, 2], dtype=np.int64),
        unary_fixes={},
        dropped_row_count=0,
    )
    # Strong bias toward all ones (111 invalid codeword).
    bp = _bp_from_residual(reduced, np.array([-6.0, -6.0, -6.0], dtype=np.float64))
    full_system = SparseParitySystem.from_rows(
        rows=(SparseParityRow(support=(0, 1), rhs=0),),  # dummy row to keep non-empty system
        estimated_bsc_error=0.0,
    )

    weak = build_residual_qubo(
        bp,
        QUBOBuildConfig(
            lambda_xor=8.0,
            lambda_unary=10.0,
            mu_xor=12.0,
            lambda_encoding=0.1,
            mu_encoding=0.1,
            bias_gamma=2.0,
            bias_llr_clip=6.0,
        ),
    )
    weak_sol = solve_qubo(weak.model, SolveConfig(method="exhaustive"))
    weak_ver = verify_qubo_solution(
        bp_result=bp,
        full_system=full_system,
        built_qubo=weak,
        qubo_assignment=weak_sol.assignment,
    )
    assert not weak_ver.encoding_ok

    strong = build_residual_qubo(
        bp,
        QUBOBuildConfig(
            lambda_xor=8.0,
            lambda_unary=10.0,
            mu_xor=12.0,
            lambda_encoding=14.0,
            mu_encoding=14.0,
            bias_gamma=2.0,
            bias_llr_clip=6.0,
        ),
    )
    strong_sol = solve_qubo(strong.model, SolveConfig(method="exhaustive"))
    strong_ver = verify_qubo_solution(
        bp_result=bp,
        full_system=full_system,
        built_qubo=strong,
        qubo_assignment=strong_sol.assignment,
    )
    assert strong_ver.encoding_ok


def _bp_from_residual(reduced: ResidualSystem, local_llr: np.ndarray) -> BPResult:
    hard = np.zeros(BIT_COUNT, dtype=np.int8)
    residual = reduced.residual_index_map.copy()
    fixed = np.array([j for j in range(BIT_COUNT) if j not in set(residual.tolist())], dtype=np.int64)
    llr = np.zeros(BIT_COUNT, dtype=np.float64)
    llr[residual] = local_llr
    return BPResult(
        posterior_llr=llr,
        hard_bits=hard,
        fixed_indices=fixed,
        residual_indices=residual,
        reduced_system=reduced,
        stats=BPStats(
            residual_bit_count=int(residual.size),
            retained_check_count=len(reduced.reduced_rows),
            average_residual_row_weight=(
                float(np.mean([len(r.support) for r in reduced.reduced_rows])) if reduced.reduced_rows else 0.0
            ),
            unsatisfied_check_count=0,
            unsatisfied_check_rate=0.0,
        ),
    )

