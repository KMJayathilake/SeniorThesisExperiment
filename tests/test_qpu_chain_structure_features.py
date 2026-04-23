from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.qpu_chain_structure_features import build_qpu_chain_structure_features


def test_qpu_chain_structure_features_smoke(tmp_path: Path) -> None:
    qpu = tmp_path / "qpu.csv"
    out_setting = tmp_path / "per_setting.csv"
    out_bank = tmp_path / "per_bank.csv"
    out_json = tmp_path / "summary.json"

    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "chain_strength": 8.0,
                "auto_scale": True,
                "num_spin_reversal_transforms": 0,
                "qpu_accepted_rate_samples": 0.0,
                "qpu_reduced_pass_rate_samples": 0.0,
                "qpu_mean_full_unsat_rate_samples": 0.4,
                "qpu_best_verified_hamming": None,
                "qpu_mean_chain_break_fraction": 0.15,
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
                "chain_strength": 12.0,
                "auto_scale": True,
                "num_spin_reversal_transforms": 0,
                "qpu_accepted_rate_samples": 0.01,
                "qpu_reduced_pass_rate_samples": 0.01,
                "qpu_mean_full_unsat_rate_samples": 0.5,
                "qpu_best_verified_hamming": 3,
                "qpu_mean_chain_break_fraction": 0.22,
                "qubo_N_total": 38,
                "qubo_Achain": 10,
                "qubo_Axor": 10,
                "qubo_Aenc": 4,
                "r": 18,
                "m_prime": 16,
                "submit_status": "ok",
            },
        ]
    ).to_csv(qpu, index=False)

    out = build_qpu_chain_structure_features(
        qpu_csv=str(qpu),
        out_per_setting_csv=str(out_setting),
        out_per_bank_csv=str(out_bank),
        out_json=str(out_json),
    )
    assert out["rows"] == 2
    assert out_setting.exists()
    assert out_bank.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["unique_bank_count"] == 2

