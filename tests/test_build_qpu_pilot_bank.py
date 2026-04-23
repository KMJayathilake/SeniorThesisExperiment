from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from runner.build_qpu_pilot_bank import build_qpu_pilot_bank


def test_build_qpu_pilot_bank_smoke(tmp_path: Path) -> None:
    summary = tmp_path / "summary.csv"
    baseline = tmp_path / "baseline.csv"
    cfg = tmp_path / "cfg.json"

    pd.DataFrame(
        [
            {"bank_id": "b1", "qubo_N_total": 20},
            {"bank_id": "b2", "qubo_N_total": 30},
            {"bank_id": "b3", "qubo_N_total": 40},
        ]
    ).to_csv(summary, index=False)
    pd.DataFrame(
        [
            {"bank_id": "b1", "accepted": 1, "reduced_verify_pass": 1, "full_syndrome_unsat_rate": 0.0, "hamming_to_x_true": 0, "solve_time_sec": 1.0},
            {"bank_id": "b2", "accepted": 1, "reduced_verify_pass": 1, "full_syndrome_unsat_rate": 0.0, "hamming_to_x_true": 1, "solve_time_sec": 1.0},
            {"bank_id": "b3", "accepted": 0, "reduced_verify_pass": 0, "full_syndrome_unsat_rate": 0.2, "hamming_to_x_true": 3, "solve_time_sec": 1.0},
        ]
    ).to_csv(baseline, index=False)

    payload = {
        "bank_dir": str(tmp_path / "banks"),
        "bank_summary_csv": str(summary),
        "local_baseline_csv": str(baseline),
        "counts": {"easy": 1, "medium": 1, "hard": 1},
        "output": {
            "pilot_dir": str(tmp_path / "pilot_dir"),
            "pilot_csv": str(tmp_path / "pilot.csv"),
            "pilot_json": str(tmp_path / "pilot.json"),
        },
    }
    cfg.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out = build_qpu_pilot_bank(str(cfg))
    assert len(out) == 3
    assert Path(payload["output"]["pilot_csv"]).exists()
    assert Path(payload["output"]["pilot_json"]).exists()

