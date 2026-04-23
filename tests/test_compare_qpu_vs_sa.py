from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.compare_qpu_vs_sa import compare_qpu_vs_sa


def test_compare_qpu_vs_sa_smoke(tmp_path: Path) -> None:
    qpu = tmp_path / "qpu.csv"
    sa = tmp_path / "sa.csv"
    out_csv = tmp_path / "out.csv"
    out_json = tmp_path / "out.json"

    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "qpu_accepted_rate_samples": 1.0,
                "qpu_reduced_pass_rate_samples": 1.0,
                "qpu_mean_full_unsat_rate_samples": 0.0,
            },
            {
                "bank_id": "b2",
                "qpu_accepted_rate_samples": 0.5,
                "qpu_reduced_pass_rate_samples": 0.5,
                "qpu_mean_full_unsat_rate_samples": 0.1,
            },
        ]
    ).to_csv(qpu, index=False)
    pd.DataFrame(
        [
            {"bank_id": "b1", "accepted": 1, "reduced_verify_pass": 1, "full_syndrome_unsat_rate": 0.0, "hamming_to_x_true": 0, "solve_time_sec": 1.0},
            {"bank_id": "b2", "accepted": 0, "reduced_verify_pass": 0, "full_syndrome_unsat_rate": 0.2, "hamming_to_x_true": 2, "solve_time_sec": 1.0},
        ]
    ).to_csv(sa, index=False)

    df = compare_qpu_vs_sa(
        qpu_csv=str(qpu),
        sa_csv=str(sa),
        out_csv=str(out_csv),
        out_json=str(out_json),
    )
    assert len(df) == 2
    assert out_csv.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["sample_count"] == 2

