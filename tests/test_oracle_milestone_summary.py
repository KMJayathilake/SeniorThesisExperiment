from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.oracle_milestone_summary import build_oracle_milestone_summary


def test_oracle_milestone_summary_smoke(tmp_path: Path) -> None:
    easy_bank = tmp_path / "easy_bank.csv"
    easy_sweep = tmp_path / "easy_sweep.csv"
    easy_ag = tmp_path / "easy_ag.json"
    mixed_bank = tmp_path / "mixed_bank.csv"
    mixed_sweep = tmp_path / "mixed_sweep.csv"
    mixed_ag = tmp_path / "mixed_ag.json"
    out_csv = tmp_path / "out.csv"

    pd.DataFrame([{"qubo_N_total": 4}, {"qubo_N_total": 5}]).to_csv(easy_bank, index=False)
    pd.DataFrame([{"qubo_N_total": 8}, {"qubo_N_total": 9}]).to_csv(mixed_bank, index=False)
    pd.DataFrame(
        [
            {"solver_name": "exhaustive", "accepted": 1, "full_syndrome_unsat_rate": 0.0},
            {"solver_name": "simulated_annealing", "accepted": 1, "full_syndrome_unsat_rate": 0.0},
        ]
    ).to_csv(easy_sweep, index=False)
    pd.DataFrame(
        [
            {"solver_name": "exhaustive", "accepted": 1, "full_syndrome_unsat_rate": 0.0},
            {"solver_name": "simulated_annealing", "accepted": 0, "full_syndrome_unsat_rate": 0.2},
        ]
    ).to_csv(mixed_sweep, index=False)
    easy_ag.write_text(
        json.dumps(
            {
                "overlap_count": 1,
                "acceptance_agreement_rate": 1.0,
                "reduced_verify_agreement_rate": 1.0,
                "median_abs_hamming_gap": 0.0,
            }
        ),
        encoding="utf-8",
    )
    mixed_ag.write_text(
        json.dumps(
            {
                "overlap_count": 1,
                "acceptance_agreement_rate": 0.0,
                "reduced_verify_agreement_rate": 1.0,
                "median_abs_hamming_gap": 1.0,
            }
        ),
        encoding="utf-8",
    )

    out = build_oracle_milestone_summary(
        easy_bank_csv=str(easy_bank),
        easy_sweep_csv=str(easy_sweep),
        easy_agreement_json=str(easy_ag),
        mixed_bank_csv=str(mixed_bank),
        mixed_sweep_csv=str(mixed_sweep),
        mixed_agreement_json=str(mixed_ag),
        output_csv=str(out_csv),
    )
    assert len(out) == 2
    assert out_csv.exists()

