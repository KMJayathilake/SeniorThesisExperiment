from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.make_figures import make_figures


def test_make_figures_smoke(tmp_path: Path) -> None:
    csv_path = tmp_path / "rows.csv"
    df = pd.DataFrame(
        [
            {
                "noise_e": 0.01,
                "bp_fraction_fixed": 0.8,
                "bp_tau": 1.5,
                "r": 100,
                "qubo_N_total": 150,
                "solver_name": "simulated_annealing",
                "accepted": 1,
                "reduced_verify_pass": 1,
                "encoding_verify_pass": 1,
            },
            {
                "noise_e": 0.05,
                "bp_fraction_fixed": 0.6,
                "bp_tau": 2.0,
                "r": 200,
                "qubo_N_total": 300,
                "solver_name": "exhaustive",
                "accepted": 0,
                "reduced_verify_pass": 1,
                "encoding_verify_pass": 0,
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    out_dir = tmp_path / "figs"
    make_figures(str(csv_path), str(out_dir))
    assert (out_dir / "fig_bp_fixed_fraction_vs_noise.png").exists()
    assert (out_dir / "fig_residual_size_vs_tau.png").exists()
    assert (out_dir / "fig_bridge_r_vs_qubo_size.png").exists()
    assert (out_dir / "fig_solver_verification_pass_rates.png").exists()

