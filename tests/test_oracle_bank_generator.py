from __future__ import annotations

import json
from pathlib import Path

from runner.generate_oracle_residual_bank import generate_oracle_residual_bank


def test_generate_oracle_residual_bank_smoke(tmp_path: Path) -> None:
    cfg = {
        "base_seed": 7,
        "qubo_probe": {
            "lambda_xor": 8.0,
            "lambda_unary": 10.0,
            "mu_xor": 12.0,
            "lambda_encoding": 12.0,
            "mu_encoding": 12.0,
            "bias_gamma": 0.0,
            "bias_llr_clip": 6.0,
        },
        "families": [
            {
                "id": "easy",
                "candidate_count": 6,
                "residual_bits_min": 4,
                "residual_bits_max": 6,
                "rows_min": 3,
                "rows_max": 5,
                "weight_choices": [2],
                "unary_fraction": 0.25,
                "full_triple_count": 0,
                "allow_all_bit_planes": False,
            }
        ],
        "freeze_filter": {
            "max_r": 8,
            "max_m_prime": 8,
            "max_avg_residual_weight": 2.2,
            "max_weight3plus_rows": 0,
        },
        "oracle_gate": {
            "max_qubo_n_total": 40,
        },
        "selection": {"keep_top_k": 4},
        "output": {
            "bank_dir": str(tmp_path / "banks"),
            "summary_csv": str(tmp_path / "summary.csv"),
            "rejected_csv": str(tmp_path / "rejected.csv"),
            "summary_json": str(tmp_path / "summary.json"),
        },
    }
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    rows = generate_oracle_residual_bank(str(path))

    assert rows
    assert Path(cfg["output"]["summary_csv"]).exists()
    assert Path(cfg["output"]["rejected_csv"]).exists()
    assert Path(cfg["output"]["summary_json"]).exists()
    assert list((tmp_path / "banks").glob("**/*.json"))

