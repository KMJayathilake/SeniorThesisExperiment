from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.pre_qpu_feasibility import build_pre_qpu_feasibility_report


def test_pre_qpu_feasibility_smoke(tmp_path: Path) -> None:
    bank = tmp_path / "bank.csv"
    out = tmp_path / "report.json"
    pd.DataFrame(
        [
            {"bank_id": "b1", "qubo_Achain": 4, "qubo_Axor": 4, "qubo_Aenc": 1, "qubo_N_total": 20},
            {"bank_id": "b2", "qubo_Achain": 6, "qubo_Axor": 6, "qubo_Aenc": 2, "qubo_N_total": 30},
        ]
    ).to_csv(bank, index=False)

    report = build_pre_qpu_feasibility_report(bank_csv=str(bank), out_json=str(out), representative_count=2)
    assert report["sample_count"] == 2
    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["logical_n_total"]["max"] == 30

