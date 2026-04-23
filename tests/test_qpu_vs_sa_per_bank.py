from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.qpu_vs_sa_per_bank import build_qpu_vs_sa_per_bank


def test_qpu_vs_sa_per_bank_smoke(tmp_path: Path) -> None:
    qpu = tmp_path / "qpu.csv"
    sa = tmp_path / "sa.csv"
    out_csv = tmp_path / "out.csv"
    out_json = tmp_path / "out.json"

    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "chain_strength": 2.0,
                "auto_scale": True,
                "qpu_accepted_rate_samples": 0.3,
                "qpu_reduced_pass_rate_samples": 0.4,
                "qpu_mean_full_unsat_rate_samples": 0.3,
                "qpu_best_verified_hamming": 6,
                "qubo_N_total": 30,
                "qubo_Achain": 6,
                "qubo_Axor": 6,
                "qubo_Aenc": 4,
                "r": 14,
                "m_prime": 12,
                "submit_status": "ok",
            },
            {
                "bank_id": "b1",
                "chain_strength": 8.0,
                "auto_scale": True,
                "qpu_accepted_rate_samples": 0.1,
                "qpu_reduced_pass_rate_samples": 0.2,
                "qpu_mean_full_unsat_rate_samples": 0.5,
                "qpu_best_verified_hamming": 10,
                "qubo_N_total": 30,
                "qubo_Achain": 6,
                "qubo_Axor": 6,
                "qubo_Aenc": 4,
                "r": 14,
                "m_prime": 12,
                "submit_status": "ok",
            },
            {
                "bank_id": "b2",
                "chain_strength": 2.0,
                "auto_scale": True,
                "qpu_accepted_rate_samples": 0.0,
                "qpu_reduced_pass_rate_samples": 0.0,
                "qpu_mean_full_unsat_rate_samples": 0.7,
                "qpu_best_verified_hamming": None,
                "qubo_N_total": 32,
                "qubo_Achain": 7,
                "qubo_Axor": 7,
                "qubo_Aenc": 4,
                "r": 16,
                "m_prime": 14,
                "submit_status": "ok",
            },
        ]
    ).to_csv(qpu, index=False)
    pd.DataFrame(
        [
            {"bank_id": "b1", "accepted": 1, "reduced_verify_pass": 1, "full_syndrome_unsat_rate": 0.0, "hamming_to_x_true": 0},
            {"bank_id": "b2", "accepted": 0, "reduced_verify_pass": 0, "full_syndrome_unsat_rate": 0.1, "hamming_to_x_true": 2},
        ]
    ).to_csv(sa, index=False)

    out = build_qpu_vs_sa_per_bank(
        qpu_csv=str(qpu),
        sa_csv=str(sa),
        out_csv=str(out_csv),
        out_json=str(out_json),
    )
    assert len(out) == 2
    assert out_csv.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["sample_count"] == 2

