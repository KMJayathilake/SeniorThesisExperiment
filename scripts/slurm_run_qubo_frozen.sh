#!/bin/bash
#SBATCH --job-name=thesis-qubo-frozen
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=amilan
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-"$HOME/thesis-experiment"}
CONFIG=${CONFIG:-"configs/sweep_qubo_penalty_frozen_pilot.json"}

cd "$PROJECT_DIR"
mkdir -p logs

module purge
module load python
source .venv/bin/activate

python -m runner.run_qubo_sweep_frozen --config "$CONFIG"

