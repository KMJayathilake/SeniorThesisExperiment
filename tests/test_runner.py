from __future__ import annotations

import json
from pathlib import Path

from runner.run_one import run_one
from runner.run_sweep import expand_grid, run_sweep


def _base_config(tmp_path: Path) -> dict:
    return {
        "experiment_name": "runner_test",
        "seeds": [3],
        "instance": {
            "source": "synthetic",
            "n_bits": 1536,
            "n_rows": 40,
            "row_weight_min": 2,
            "row_weight_max": 4,
            "noise_e": [0.02, 0.05],
            "generator_family": "sparse_affine_gf2",
            "coeff_method": "exact_pmf",
            "generator_version": "runner-test",
        },
        "bp": {
            "max_iters": [15],
            "damping_alpha": [0.5],
            "tau": [1.5],
            "stop_epsilon": 1e-4,
            "target_unsat_rate": None,
        },
        "qubo": {
            "lambda_check": [8.0],
            "mu_xor": [10.0],
            "mu_enc": [8.0],
            "gamma_bias": [0.2],
            "llr_clip": 6.0,
        },
        "solver": {
            "names": ["exhaustive", "simulated_annealing"],
            "exhaustive_max_vars": 18,
            "sa_reads": 20,
            "sa_sweeps": 80,
        },
        "output": {
            "save_instance_json": False,
            "save_full_llrs": False,
            "csv_path": str(tmp_path / "results" / "rows.csv"),
            "json_dir": str(tmp_path / "results" / "json"),
        },
    }


def test_expand_grid_counts() -> None:
    cfg = _base_config(Path("."))
    expanded = expand_grid(cfg)
    assert len(expanded) == 2  # noise_e has two values


def test_run_one_deterministic_for_fixed_seed(tmp_path: Path) -> None:
    cfg = _base_config(tmp_path)
    expanded = expand_grid(cfg)[0]
    rows1, rich1 = run_one(expanded, seed=7)
    rows2, rich2 = run_one(expanded, seed=7)
    assert rich1["run_id"] == rich2["run_id"]
    nondeterministic = {"solve_time_sec", "timestamp_utc"}
    stable1 = [{k: v for k, v in r.data.items() if k not in nondeterministic} for r in rows1]
    stable2 = [{k: v for k, v in r.data.items() if k not in nondeterministic} for r in rows2]
    assert stable1 == stable2
    assert len(rows1) == len(expanded["solver"]["names"])
    assert "config_hash" in rows1[0].data
    assert "solver_selection_reason" in rows1[0].data
    assert "exhaustive_allowed" in rows1[0].data
    assert "bp_fixed_bit_accuracy" in rows1[0].data


def test_run_sweep_writes_csv_and_json(tmp_path: Path) -> None:
    cfg = _base_config(tmp_path)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    rows = run_sweep(str(path))
    assert len(rows) == 2 * 1 * 2  # grid(2) * seeds(1) * solvers(2)

    csv_path = Path(cfg["output"]["csv_path"])
    assert csv_path.exists()
    json_dir = Path(cfg["output"]["json_dir"])
    files = sorted(json_dir.glob("*.json"))
    assert len(files) == 2  # one per expanded config x seed

