#!/bin/bash
#SBATCH --job-name=thesis-qubo-array
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=amilan
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-"$HOME/thesis-experiment"}
CONFIG_LIST=${CONFIG_LIST:-"configs/qubo_frozen_chunks.txt"}

cd "$PROJECT_DIR"
mkdir -p logs

module purge
module load python
source .venv/bin/activate

CONFIG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CONFIG_LIST")
if [[ -z "${CONFIG}" ]]; then
  echo "No config found for array index ${SLURM_ARRAY_TASK_ID}" >&2
  exit 1
fi

python -m runner.run_qubo_sweep_frozen --config "$CONFIG"

