from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.make_tables import make_tables


def test_make_tables_smoke(tmp_path: Path) -> None:
    csv_path = tmp_path / "rows.csv"
    df = pd.DataFrame(
        [
            {
                "noise_e": 0.01,
                "bp_alpha": 0.3,
                "bp_tau": 1.5,
                "r": 100,
                "m_prime": 60,
                "solve_time_sec": 0.2,
                "bp_fraction_fixed": 0.8,
                "bp_unsat_rate": 0.1,
                "lambda_check": 8.0,
                "mu_xor": 12.0,
                "mu_enc": 12.0,
                "gamma_bias": 0.25,
                "qubo_Achain": 10,
                "qubo_Axor": 10,
                "qubo_Aenc": 5,
                "qubo_N_total": 125,
                "solver_name": "simulated_annealing",
                "accepted": 1,
                "full_syndrome_unsat_rate": 0.05,
                "hamming_to_x_true": 20
            },
            {
                "noise_e": 0.05,
                "bp_alpha": 0.6,
                "bp_tau": 2.0,
                "r": 180,
                "m_prime": 95,
                "solve_time_sec": 0.5,
                "bp_fraction_fixed": 0.6,
                "bp_unsat_rate": 0.2,
                "lambda_check": 8.0,
                "mu_xor": 12.0,
                "mu_enc": 12.0,
                "gamma_bias": 0.25,
                "qubo_Achain": 20,
                "qubo_Axor": 20,
                "qubo_Aenc": 9,
                "qubo_N_total": 229,
                "solver_name": "exhaustive",
                "accepted": 0,
                "full_syndrome_unsat_rate": 0.15,
                "hamming_to_x_true": 40
            },
        ]
    )
    df.to_csv(csv_path, index=False)
    out = tmp_path / "tables"
    make_tables(str(csv_path), str(out))

    assert (out / "table_bp_tuning.csv").exists()
    assert (out / "table_qubo_size.csv").exists()
    assert (out / "table_solver_comparison.csv").exists()

