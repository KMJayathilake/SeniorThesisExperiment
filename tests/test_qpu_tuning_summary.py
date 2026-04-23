from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.qpu_tuning_summary import build_qpu_tuning_summary


def test_qpu_tuning_summary_smoke(tmp_path: Path) -> None:
    qpu = tmp_path / "qpu.csv"
    out_csv = tmp_path / "out.csv"
    out_json = tmp_path / "out.json"
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "chain_strength": 2.0,
                "auto_scale": True,
                "num_spin_reversal_transforms": 0,
                "qpu_accepted_rate_samples": 0.5,
                "qpu_reduced_pass_rate_samples": 0.6,
                "qpu_mean_full_unsat_rate_samples": 0.2,
                "qpu_best_verified_hamming": 4,
                "qpu_mean_chain_break_fraction": 0.1,
                "qpu_runtime_sec": 1.0,
            },
            {
                "bank_id": "b2",
                "chain_strength": 4.0,
                "auto_scale": False,
                "num_spin_reversal_transforms": 0,
                "qpu_accepted_rate_samples": 0.8,
                "qpu_reduced_pass_rate_samples": 0.9,
                "qpu_mean_full_unsat_rate_samples": 0.05,
                "qpu_best_verified_hamming": 2,
                "qpu_mean_chain_break_fraction": 0.05,
                "qpu_runtime_sec": 1.2,
            },
        ]
    ).to_csv(qpu, index=False)

    out = build_qpu_tuning_summary(qpu_csv=str(qpu), out_csv=str(out_csv), out_json=str(out_json))
    assert len(out) == 2
    assert out_csv.exists()
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["rows"] == 2


def test_qpu_tuning_summary_missing_input(tmp_path: Path) -> None:
    out_csv = tmp_path / "out.csv"
    out_json = tmp_path / "out.json"
    out = build_qpu_tuning_summary(
        qpu_csv=str(tmp_path / "missing.csv"),
        out_csv=str(out_csv),
        out_json=str(out_json),
    )
    assert len(out) == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["rows"] == 0
    assert "missing_input_csv" in payload


def test_qpu_tuning_summary_partial_success(tmp_path: Path) -> None:
    qpu = tmp_path / "qpu.csv"
    out_csv = tmp_path / "out.csv"
    out_json = tmp_path / "out.json"
    pd.DataFrame(
        [
            {
                "bank_id": "b1",
                "chain_strength": 2.0,
                "auto_scale": True,
                "num_spin_reversal_transforms": 0,
                "qpu_accepted_rate_samples": 0.5,
                "qpu_reduced_pass_rate_samples": 0.6,
                "qpu_mean_full_unsat_rate_samples": 0.2,
                "qpu_best_verified_hamming": 4,
                "qpu_mean_chain_break_fraction": 0.1,
                "qpu_runtime_sec": 1.0,
                "submit_status": "ok",
                "submit_error_type": "",
            },
            {
                "bank_id": "b2",
                "chain_strength": 4.0,
                "auto_scale": False,
                "num_spin_reversal_transforms": 0,
                "qpu_accepted_rate_samples": None,
                "qpu_reduced_pass_rate_samples": None,
                "qpu_mean_full_unsat_rate_samples": None,
                "qpu_best_verified_hamming": None,
                "qpu_mean_chain_break_fraction": None,
                "qpu_runtime_sec": None,
                "submit_status": "submit_failed_out_of_range",
                "submit_error_type": "SolverFailureError",
            },
        ]
    ).to_csv(qpu, index=False)
    out = build_qpu_tuning_summary(qpu_csv=str(qpu), out_csv=str(out_csv), out_json=str(out_json))
    assert len(out) == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["successful_rows"] == 1
    assert payload["failure_counts_by_type"]["SolverFailureError"] == 1

