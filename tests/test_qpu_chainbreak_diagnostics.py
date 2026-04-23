from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.qpu_chainbreak_diagnostics import build_qpu_chainbreak_diagnostics


def test_qpu_chainbreak_diagnostics_smoke(tmp_path: Path) -> None:
    qpu = tmp_path / "qpu.csv"
    out_chain = tmp_path / "per_chain.csv"
    out_bin = tmp_path / "per_bin.csv"
    out_bank = tmp_path / "per_bank.csv"
    out_json = tmp_path / "summary.json"

    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "chain_strength": 2.0,
                "auto_scale": True,
                "num_spin_reversal_transforms": 0,
                "qpu_accepted_rate_samples": 0.2,
                "qpu_reduced_pass_rate_samples": 0.3,
                "qpu_mean_full_unsat_rate_samples": 0.4,
                "qpu_best_verified_hamming": 8,
                "qpu_mean_chain_break_fraction": 0.08,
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
                "chain_strength": 4.0,
                "auto_scale": True,
                "num_spin_reversal_transforms": 0,
                "qpu_accepted_rate_samples": 0.1,
                "qpu_reduced_pass_rate_samples": 0.2,
                "qpu_mean_full_unsat_rate_samples": 0.5,
                "qpu_best_verified_hamming": 10,
                "qpu_mean_chain_break_fraction": 0.22,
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
                "num_spin_reversal_transforms": 0,
                "qpu_accepted_rate_samples": 0.0,
                "qpu_reduced_pass_rate_samples": 0.0,
                "qpu_mean_full_unsat_rate_samples": 0.6,
                "qpu_best_verified_hamming": None,
                "qpu_mean_chain_break_fraction": 0.16,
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

    summary = build_qpu_chainbreak_diagnostics(
        qpu_csv=str(qpu),
        out_chain_csv=str(out_chain),
        out_bin_csv=str(out_bin),
        out_bank_csv=str(out_bank),
        out_json=str(out_json),
    )
    assert summary["rows"] == 3
    assert out_chain.exists()
    assert out_bin.exists()
    assert out_bank.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["per_chain_rows"] == 2

