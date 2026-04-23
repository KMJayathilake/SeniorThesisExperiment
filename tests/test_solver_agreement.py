from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.solver_agreement import summarize_solver_agreement


def test_solver_agreement_overlap(tmp_path: Path) -> None:
    csv_path = tmp_path / "rows.csv"
    out_path = tmp_path / "agreement.json"
    df = pd.DataFrame(
        [
            {
                "solver_name": "exhaustive",
                "bank_id": "b1",
                "lambda_check": 8.0,
                "mu_xor": 12.0,
                "mu_enc": 12.0,
                "gamma_bias": 0.25,
                "llr_clip": 6.0,
                "accepted": True,
                "reduced_verify_pass": True,
                "hamming_to_x_true": 2,
            },
            {
                "solver_name": "simulated_annealing",
                "bank_id": "b1",
                "lambda_check": 8.0,
                "mu_xor": 12.0,
                "mu_enc": 12.0,
                "gamma_bias": 0.25,
                "llr_clip": 6.0,
                "accepted": True,
                "reduced_verify_pass": True,
                "hamming_to_x_true": 3,
            },
        ]
    )
    df.to_csv(csv_path, index=False)
    summary = summarize_solver_agreement(str(csv_path), str(out_path))

    assert summary["overlap_count"] == 1
    assert summary["acceptance_agreement_rate"] == 1.0
    assert summary["both_accepted_rate"] == 1.0
    assert Path(out_path).exists()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["overlap_count"] == 1

