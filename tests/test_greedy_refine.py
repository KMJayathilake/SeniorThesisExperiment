from __future__ import annotations


def test_steepest_descent_improves_or_equal_toy() -> None:
    import dimod

    from postprocess.greedy_refine import refine_with_steepest_descent

    bqm = dimod.BinaryQuadraticModel.from_ising({0: 0.4, 1: -0.1}, {(0, 1): 0.5}).change_vartype(dimod.BINARY)
    init = dimod.ExactSolver().sample(bqm)
    refined, rows = refine_with_steepest_descent(bqm, init)
    assert len(refined) == len(init)
    assert len(rows) == len(init.record)
    for r in rows:
        assert r.output_energy <= r.input_energy + 1e-9
