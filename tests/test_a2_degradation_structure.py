from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.a2_degradation_structure import analyze_a2_degradation_structure


def test_a2_degradation_structure_smoke(tmp_path: Path) -> None:
    sweep_csv = tmp_path / "sweep.csv"
    bank_csv = tmp_path / "bank.csv"
    out_dir = tmp_path / "out"

    pd.DataFrame(
        [
            {
                "run_id": "r1",
                "bank_id": "b1",
                "lambda_check": 12.0,
                "mu_xor": 24.0,
                "mu_enc": 12.0,
                "gamma_bias": 0.1,
                "llr_clip": 6.0,
                "accepted": 1,
                "reduced_verify_pass": 1,
                "full_syndrome_unsat_rate": 0.0,
                "hamming_to_x_true": 0,
                "solve_time_sec": 0.2,
            },
            {
                "run_id": "r2",
                "bank_id": "b2",
                "lambda_check": 8.0,
                "mu_xor": 12.0,
                "mu_enc": 12.0,
                "gamma_bias": 0.0,
                "llr_clip": 6.0,
                "accepted": 0,
                "reduced_verify_pass": 0,
                "full_syndrome_unsat_rate": 0.1,
                "hamming_to_x_true": 4,
                "solve_time_sec": 0.3,
            },
        ]
    ).to_csv(sweep_csv, index=False)

    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "r": 10,
                "m_prime": 8,
                "avg_residual_weight": 2.2,
                "qubo_Achain": 5,
                "qubo_Axor": 4,
                "qubo_Aenc": 1,
                "qubo_N_total": 20,
            },
            {
                "bank_id": "b2",
                "r": 12,
                "m_prime": 10,
                "avg_residual_weight": 2.5,
                "qubo_Achain": 7,
                "qubo_Axor": 6,
                "qubo_Aenc": 2,
                "qubo_N_total": 27,
            },
        ]
    ).to_csv(bank_csv, index=False)

    analyze_a2_degradation_structure(
        sweep_csv=str(sweep_csv),
        bank_csv=str(bank_csv),
        output_dir=str(out_dir),
        lambda_check=12.0,
        mu_xor=24.0,
        mu_enc=12.0,
        gamma_bias=0.1,
        llr_clip=6.0,
    )

    assert (out_dir / "a2_promoted_setting_rows.csv").exists()
    assert (out_dir / "a2_structure_by_bank.csv").exists()
    assert (out_dir / "a2_feature_correlation.csv").exists()
    assert (out_dir / "a2_setting_ranking.csv").exists()

