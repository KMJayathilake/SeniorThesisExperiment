from __future__ import annotations

import numpy as np


def test_reduce_pair_symmetric_energy_vs_parents() -> None:
    import dimod

    from postprocess.mqc import energy_binary_array, reduce_pair_binary_symmetric

    rng = np.random.default_rng(42)
    for n in (2, 4, 6):
        h = {i: float(rng.standard_normal()) for i in range(n)}
        J = {}
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() > 0.35:
                    J[(i, j)] = float(rng.standard_normal())
        bqm = dimod.BinaryQuadraticModel.from_ising(h, J).change_vartype(dimod.BINARY)
        var_ids = tuple(range(n))
        for _ in range(30):
            x1 = rng.integers(0, 2, size=n, dtype=np.int8)
            x2 = rng.integers(0, 2, size=n, dtype=np.int8)
            xr = reduce_pair_binary_symmetric(x1, x2, var_ids, bqm)
            e1 = energy_binary_array(x1, var_ids, bqm)
            e2 = energy_binary_array(x2, var_ids, bqm)
            er = energy_binary_array(xr, var_ids, bqm)
            assert er <= min(e1, e2) + 1e-7


def test_mqc_reduce_samples_single_sample() -> None:
    import dimod

    from postprocess.mqc import mqc_reduce_samples

    bqm = dimod.BinaryQuadraticModel.from_ising({0: 0.2}, {}).change_vartype(dimod.BINARY)
    x = np.array([1], dtype=np.int8)
    out, diag = mqc_reduce_samples([x], (0,), bqm)
    assert out.shape == (1,)
    assert diag["final_energy"] is not None
