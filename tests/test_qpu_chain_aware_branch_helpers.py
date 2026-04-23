from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from runner.run_qpu_chain_aware_branch import _build_comparison, _score_residual_variables
from runner.run_qpu_chain_aware_greedy import greedy_structural_score


class _DummyBQM:
    def __init__(self) -> None:
        self.linear = {0: 2.0, 1: 0.0, 2: 0.0}
        self.adj = {
            0: {1: 1.0, 2: 1.0},
            1: {0: 1.0},
            2: {0: 1.0},
        }


def test_greedy_structural_score_prefers_smaller_subproblem() -> None:
    small = {"N_total": 10, "Achain": 1, "Axor": 1, "Aenc": 0}
    large = {"N_total": 20, "Achain": 2, "Axor": 2, "Aenc": 1}
    assert greedy_structural_score(small) > greedy_structural_score(large)


def test_score_residual_variables_prefers_high_participation() -> None:
    scores = _score_residual_variables(
        residual_size=3,
        supports=[(0, 1, 2), (0, 2), (0, 1)],
        residual_to_qubo=np.array([0, 1, 2], dtype=np.int64),
        bqm=_DummyBQM(),
    )
    best_local, _ = max(scores.items(), key=lambda kv: kv[1])
    assert best_local == 0


def test_build_comparison_smoke(tmp_path: Path) -> None:
    direct = tmp_path / "direct.csv"
    sa = tmp_path / "sa.csv"
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "qpu_accepted_rate_samples": 0.0,
                "qpu_reduced_pass_rate_samples": 0.0,
                "qpu_mean_full_unsat_rate_samples": 0.5,
                "qpu_best_verified_hamming": None,
            }
        ]
    ).to_csv(direct, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "accepted": 1,
                "reduced_verify_pass": 1,
                "full_syndrome_unsat_rate": 0.0,
                "hamming_to_x_true": 0,
            }
        ]
    ).to_csv(sa, index=False)
    per_bank_rows = [
        {
            "bank_id": "b1",
            "qpu_submission_count": 2,
            "qpu_total_runtime_sec": 1.2,
            "chainaware_accepted_rate": 0.1,
            "chainaware_reduced_pass_rate": 0.2,
            "chainaware_full_unsat_rate": 0.3,
            "chainaware_hamming": 3,
        }
    ]
    out_df, summary = _build_comparison(
        per_bank_rows=per_bank_rows,
        direct_qpu_csv=str(direct),
        sa_csv=str(sa),
        branch_depth=1,
    )
    assert len(out_df) == 1
    assert summary["sample_count"] == 1
    assert summary["branch_depth"] == 1
    assert "mean_delta_chainaware_minus_direct_accept" in summary

