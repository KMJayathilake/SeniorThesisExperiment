from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.default_setting_report import build_default_setting_report


def test_default_setting_report_smoke(tmp_path: Path) -> None:
    sweep = tmp_path / "sweep.csv"
    bank = tmp_path / "bank.csv"
    out = tmp_path / "out.csv"

    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "accepted": 1,
                "reduced_verify_pass": 1,
                "full_syndrome_unsat_rate": 0.0,
                "solve_time_sec": 0.2,
                "hamming_to_x_true": 1,
            },
            {
                "bank_id": "b2",
                "accepted": 0,
                "reduced_verify_pass": 1,
                "full_syndrome_unsat_rate": 0.1,
                "solve_time_sec": 0.3,
                "hamming_to_x_true": 3,
            },
        ]
    ).to_csv(sweep, index=False)
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "r": 10,
                "m_prime": 8,
                "avg_residual_weight": 2.3,
                "qubo_Achain": 4,
                "qubo_Axor": 4,
                "qubo_Aenc": 1,
                "qubo_N_total": 19,
            },
            {
                "bank_id": "b2",
                "r": 12,
                "m_prime": 9,
                "avg_residual_weight": 2.5,
                "qubo_Achain": 5,
                "qubo_Axor": 5,
                "qubo_Aenc": 2,
                "qubo_N_total": 24,
            },
        ]
    ).to_csv(bank, index=False)

    df = build_default_setting_report(sweep_csv=str(sweep), bank_csv=str(bank), out_csv=str(out))
    assert len(df) == 1
    assert out.exists()

