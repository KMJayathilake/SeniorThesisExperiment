from __future__ import annotations

import itertools

from qubo.gadgets import (
    penalty_encoding_validity,
    penalty_xor_definition,
    penalty_xor_target,
)


def test_xor_target_penalty_truth_table() -> None:
    for x, y in itertools.product([0, 1], repeat=2):
        p0 = penalty_xor_target(x, y, 0)
        p1 = penalty_xor_target(x, y, 1)
        assert p0 == 0 if (x ^ y) == 0 else p0 > 0
        assert p1 == 0 if (x ^ y) == 1 else p1 > 0


def test_xor_definition_penalty_minimized_on_valid_states() -> None:
    mu = 8.0
    for x, y, a in itertools.product([0, 1], repeat=3):
        vals = [(w, penalty_xor_definition(x, y, a, w, mu)) for w in [0, 1]]
        min_penalty = min(v for _, v in vals)
        if a == (x ^ y):
            assert min_penalty == 0
        else:
            assert min_penalty > 0


def test_encoding_validity_penalizes_only_invalid_111() -> None:
    mu = 8.0
    lam = 6.0
    for b2, b1, b0 in itertools.product([0, 1], repeat=3):
        vals = [penalty_encoding_validity(b2, b1, b0, w, mu, lam) for w in [0, 1]]
        min_penalty = min(vals)
        if (b2, b1, b0) == (1, 1, 1):
            assert min_penalty > 0
        else:
            assert min_penalty == 0

