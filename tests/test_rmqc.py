from __future__ import annotations

import numpy as np


def test_rmqc_reproducible_with_seed() -> None:
    import dimod

    from postprocess.rmqc import rmqc

    bqm = dimod.BinaryQuadraticModel.from_ising({0: 0.1, 1: -0.2, 2: 0.05}, {(0, 1): 0.4, (1, 2): 0.3}).change_vartype(
        dimod.BINARY
    )
    rng = np.random.default_rng(0)
    samples = [rng.integers(0, 2, size=3, dtype=np.int8) for _ in range(8)]
    vids = (0, 1, 2)
    a, d1 = rmqc(samples, vids, bqm, rounds=3, rng=np.random.default_rng(123))
    b, d2 = rmqc(samples, vids, bqm, rounds=3, rng=np.random.default_rng(123))
    assert np.array_equal(a, b)
    assert d1["final_energy"] == d2["final_energy"]
