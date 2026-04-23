# Alpine Runbook (CU Boulder)

This guide explains how to run the thesis pipeline on Alpine for large sweeps.

If Alpine is unavailable, use the local fallback plan in:

- `docs/LOCAL_TWO_TIER_PLAN.md`

## 1) Upload project to Alpine

From your local machine:

```bash
rsync -av --exclude ".venv" --exclude ".pytest_cache" --exclude "experiments/results" \
  "/path/to/Thesis Experiment/" <identikey>@login.rc.colorado.edu:~/thesis-experiment/
```

Then log in:

```bash
ssh <identikey>@login.rc.colorado.edu
cd ~/thesis-experiment
```

## 2) Create Python environment

Use either module + venv or conda (choose one).

### Option A: module + venv

```bash
module purge
module load python
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: conda

```bash
module purge
module load anaconda
conda create -y -n thesis-pipeline python=3.12
conda activate thesis-pipeline
pip install -r requirements.txt
```

## 3) Smoke test before big jobs

```bash
python -m pytest -q -p no:cacheprovider tests/test_runner.py tests/test_frozen_workflow.py
python -m runner.run_one --config "configs/thesis_main.json" --seed 0
```

If this fails, do not submit long sweeps yet.

## 4) Recommended execution order on Alpine

1. BP calibration sweep
2. Freeze residual banks (selected regimes)
3. Frozen-bank QUBO penalty sweep
4. Solver comparison sweep

Use these commands directly (interactive test):

```bash
python -m runner.run_sweep --config "configs/sweep_bp_calibration.json"
python -m runner.freeze_residual_banks --config "configs/freeze_residual_banks.json"
python -m runner.run_qubo_sweep_frozen --config "configs/sweep_qubo_penalty_frozen.json"
python -m runner.run_sweep --config "configs/sweep_solver_compare.json"
```

For real runs, use Slurm batch jobs.

## 5) Slurm batch template

Create `scripts/slurm_run.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=thesis-sweep
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=amilan
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd ~/thesis-experiment
mkdir -p logs

module purge
module load python
source .venv/bin/activate

python -m runner.run_sweep --config "configs/sweep_bp_calibration.json"
```

Submit:

```bash
sbatch scripts/slurm_run.sh
```

## 6) Use chunked runs (important)

Do **not** run one giant monolithic sweep in one job.

Split by:

- regime (`aggressive`, `balanced`, `conservative`)
- seed blocks
- penalty subsets

This improves restart safety and cluster throughput.

## 7) Output handling

All outputs are under `experiments/results/`:

- CSV: `experiments/results/csv/`
- JSON: `experiments/results/json/`
- Figures: `experiments/results/figures/`
- Tables: `experiments/results/tables/`

Keep per-job CSVs separate, then merge after all jobs finish.

## 8) Post-run analysis

```bash
python -m analysis.make_figures --csv "experiments/results/csv/<your.csv>" --out "experiments/results/figures/<name>"
python -m analysis.make_tables --csv "experiments/results/csv/<your.csv>" --out "experiments/results/tables/<name>"
```

## 9) Reproducibility checklist

Make sure rows include:

- `run_id`
- `config_hash`
- `seed`
- `timestamp_utc`
- `git_commit` (when available)

This is already produced by the runner and should be preserved in merged CSV files.

## 10) Ready-to-use Slurm scripts in this repo

These scripts are provided under `scripts/`:

- `scripts/slurm_run_bp.sh`
- `scripts/slurm_freeze_banks.sh`
- `scripts/slurm_run_qubo_frozen.sh`
- `scripts/slurm_run_qubo_frozen_array.sh`

Set your account once and submit:

```bash
sed -i 's/<YOUR_ACCOUNT>/YOUR_ACCOUNT_NAME/g' scripts/slurm_*.sh
sbatch scripts/slurm_run_bp.sh
sbatch scripts/slurm_freeze_banks.sh
sbatch scripts/slurm_run_qubo_frozen.sh
```

For array-based frozen sweeps:

```bash
sbatch scripts/slurm_run_qubo_frozen_array.sh
```

By default, array jobs read chunk configs from:

- `configs/qubo_frozen_chunks.txt`

which points to:

- `configs/sweep_qubo_penalty_frozen_chunk_g01.json`
- `configs/sweep_qubo_penalty_frozen_chunk_g025.json`
- `configs/sweep_qubo_penalty_frozen_chunk_g05.json`

## QPU postprocessing (chain repair → steepest descent → MQC/RMQC)

Package: `postprocess/`. Pipeline entrypoint: `postprocess.pipeline.run_postprocessing_pipeline`.

Enable on QPU runners by adding to the experiment JSON:

```json
"postprocess": {
  "enabled": true,
  "config": {
    "chain_repair": "none",
    "enable_steepest_descent": true,
    "enable_mqc": true,
    "enable_rmqc": false,
    "rmqc_rounds": 5,
    "rmqc_seed": 42,
    "mqc_top_k_unique": 256
  },
  "export_report_csv": "experiments/results/csv/postprocess_candidates.csv",
  "export_report_json": "experiments/results/json/postprocess_summary.json"
}
```

Raw QPU metrics in CSV columns are unchanged; postprocessed winner fields are additive (`post_*`, `qpu_*_post`).

Demo: `python scripts/run_postprocess_demo.py`

