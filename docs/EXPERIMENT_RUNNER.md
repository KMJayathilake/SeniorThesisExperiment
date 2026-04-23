# Experiment Runner

Run a full end-to-end sweep:

- `python -m runner.run_sweep --config "configs/thesis_main.json"`

Recommended sweep configs:

- BP sweep: `python -m runner.run_sweep --config "configs/sweep_bp.json"`
- BP calibration pilot (row-budget + tau/alpha/T): `python -m runner.run_sweep --config "configs/sweep_bp_calibration.json"`
- QUBO penalty sweep: `python -m runner.run_sweep --config "configs/sweep_qubo_penalty.json"`
- Frozen-bank QUBO penalty sweep:
  1) `python -m runner.freeze_residual_banks --config "configs/freeze_residual_banks.json"`
  2) `python -m runner.run_qubo_sweep_frozen --config "configs/sweep_qubo_penalty_frozen.json"`
- Solver comparison: `python -m runner.run_sweep --config "configs/sweep_solver_compare.json"`

Run one config/seed:

- `python -m runner.run_one --config "configs/thesis_main.json" --seed 0`

## Pipeline stages per run

1. Synthetic instance generation
2. BP decoding
3. Residualization
4. QUBO build
5. Solver execution (one row per solver)
6. Verification and acceptance

## Outputs

- CSV rows: `experiments/results/csv/*.csv`
- Rich JSON per run: `experiments/results/json/*.json`

CSV is intended for plots/tables; JSON is for reproducibility/debugging.

Each CSV row includes reproducibility/trace fields:

- `run_id`
- `config_hash`
- `timestamp_utc`
- `seed`
- `git_commit` (if available)

Solver selection fields are also recorded:

- `solver_method_requested`
- `exhaustive_allowed`
- `exhaustive_max_vars`
- `solver_selection_reason`

## Basic figure generation

Example:

- `python -m analysis.make_figures --csv "experiments/results/csv/sweep_bp.csv" --out "experiments/results/figures/sweep_bp"`

Generated figures include:

- BP fixed fraction vs noise
- residual size vs tau
- bridge figure `r` vs `N_total`
- verification pass rates by solver

## Basic table generation

Example:

- `python -m analysis.make_tables --csv "experiments/results/csv/sweep_bp.csv" --out "experiments/results/tables/sweep_bp"`

Generated tables:

- `table_bp_tuning.csv`
- `table_qubo_size.csv`
- `table_solver_comparison.csv`

