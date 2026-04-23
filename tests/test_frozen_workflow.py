from __future__ import annotations

import json
from pathlib import Path

from runner.freeze_residual_banks import freeze_residual_banks
from runner.run_qubo_sweep_frozen import run_qubo_sweep_frozen


def test_freeze_and_qubo_sweep_smoke(tmp_path: Path) -> None:
    freeze_cfg = {
        "seeds": [0],
        "baseline_qubo": {
            "lambda_xor": 8.0,
            "lambda_unary": 10.0,
            "mu_xor": 12.0,
            "lambda_encoding": 12.0,
            "mu_encoding": 12.0,
            "bias_gamma": 0.25,
            "bias_llr_clip": 6.0,
        },
        "regimes": [
            {
                "id": "mini",
                "n_rows": 80,
                "row_weight_min": 2,
                "row_weight_max": 4,
                "noise_e": 0.03,
                "bp_tau": 0.5,
                "bp_alpha": 0.6,
                "bp_max_iters": 30,
                "target_unsat_rate": None,
            }
        ],
        "output": {
            "bank_dir": str(tmp_path / "banks"),
            "summary_csv": str(tmp_path / "banks_summary.csv"),
        },
    }
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(freeze_cfg, indent=2), encoding="utf-8")
    rows = freeze_residual_banks(str(freeze_path))
    assert len(rows) == 1
    assert Path(freeze_cfg["output"]["summary_csv"]).exists()
    assert list((tmp_path / "banks").glob("**/*.json"))

    sweep_cfg = {
        "experiment_name": "mini_frozen_sweep",
        "bank_dir": str(tmp_path / "banks"),
        "qubo_grid": {
            "lambda_check": [8.0],
            "mu_xor": [12.0],
            "mu_enc": [12.0],
            "gamma_bias": [0.25],
            "llr_clip": 6.0,
        },
        "solver": {
            "names": ["exhaustive", "simulated_annealing"],
            "exhaustive_max_vars": 1,
            "sa_reads": 2,
            "sa_sweeps": 20,
        },
        "output": {
            "csv_path": str(tmp_path / "frozen_sweep.csv"),
            "json_dir": str(tmp_path / "frozen_json"),
            "solver_skipped_csv_path": str(tmp_path / "frozen_sweep_solver_skipped.csv"),
        },
    }
    sweep_path = tmp_path / "sweep.json"
    sweep_path.write_text(json.dumps(sweep_cfg, indent=2), encoding="utf-8")
    out_rows = run_qubo_sweep_frozen(str(sweep_path))
    assert len(out_rows) == 1
    assert Path(sweep_cfg["output"]["csv_path"]).exists()
    assert Path(sweep_cfg["output"]["solver_skipped_csv_path"]).exists()
    assert list(Path(sweep_cfg["output"]["json_dir"]).glob("*.json"))


def test_freeze_filter_rejects_and_writes_rejected_csv(tmp_path: Path) -> None:
    freeze_cfg = {
        "seeds": [0],
        "qubo_probe": {
            "lambda_xor": 8.0,
            "lambda_unary": 10.0,
            "mu_xor": 12.0,
            "lambda_encoding": 12.0,
            "mu_encoding": 12.0,
            "bias_gamma": 0.0,
            "bias_llr_clip": 6.0,
        },
        "regimes": [
            {
                "id": "mini",
                "n_rows": 80,
                "row_weight_min": 2,
                "row_weight_max": 4,
                "noise_e": 0.03,
                "bp_tau": 0.5,
                "bp_alpha": 0.6,
                "bp_max_iters": 30,
                "target_unsat_rate": None,
            }
        ],
        "freeze_filter": {
            "max_r": 0,
        },
        "output": {
            "bank_dir": str(tmp_path / "banks"),
            "summary_csv": str(tmp_path / "banks_summary.csv"),
            "rejected_csv": str(tmp_path / "banks_rejected.csv"),
        },
    }
    freeze_path = tmp_path / "freeze_reject.json"
    freeze_path.write_text(json.dumps(freeze_cfg, indent=2), encoding="utf-8")
    rows = freeze_residual_banks(str(freeze_path))
    assert len(rows) == 0
    assert not list((tmp_path / "banks").glob("**/*.json"))
    assert Path(freeze_cfg["output"]["rejected_csv"]).exists()

