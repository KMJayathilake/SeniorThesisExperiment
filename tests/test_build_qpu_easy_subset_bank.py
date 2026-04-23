from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from runner.build_qpu_easy_subset_bank import build_qpu_easy_subset_bank


def test_build_qpu_easy_subset_bank_smoke(tmp_path: Path) -> None:
    summary = tmp_path / "summary.csv"
    baseline = tmp_path / "baseline.csv"
    cfg = tmp_path / "cfg.json"

    pd.DataFrame(
        [
            {"bank_id": "b1", "qubo_N_total": 20, "qubo_Achain": 4, "qubo_Axor": 4, "qubo_Aenc": 4, "r": 10, "m_prime": 8},
            {"bank_id": "b2", "qubo_N_total": 24, "qubo_Achain": 5, "qubo_Axor": 5, "qubo_Aenc": 4, "r": 11, "m_prime": 9},
            {"bank_id": "b3", "qubo_N_total": 22, "qubo_Achain": 6, "qubo_Axor": 6, "qubo_Aenc": 4, "r": 12, "m_prime": 10},
        ]
    ).to_csv(summary, index=False)
    pd.DataFrame(
        [
            {"bank_id": "b1", "accepted": 1, "reduced_verify_pass": 1, "full_syndrome_unsat_rate": 0.0, "hamming_to_x_true": 0},
            {"bank_id": "b2", "accepted": 1, "reduced_verify_pass": 1, "full_syndrome_unsat_rate": 0.0, "hamming_to_x_true": 1},
            {"bank_id": "b3", "accepted": 1, "reduced_verify_pass": 1, "full_syndrome_unsat_rate": 0.0, "hamming_to_x_true": 2},
        ]
    ).to_csv(baseline, index=False)

    payload = {
        "bank_dir": str(tmp_path / "banks"),
        "bank_summary_csv": str(summary),
        "local_baseline_csv": str(baseline),
        "keep_count": 2,
        "output": {
            "subset_csv": str(tmp_path / "subset.csv"),
            "subset_json": str(tmp_path / "subset.json"),
        },
    }
    cfg.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out = build_qpu_easy_subset_bank(str(cfg))
    assert len(out) == 2
    assert out[0]["bank_id"] == "b1"
    assert Path(payload["output"]["subset_csv"]).exists()
    assert Path(payload["output"]["subset_json"]).exists()

