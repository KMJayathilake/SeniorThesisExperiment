#!/bin/bash
#SBATCH --job-name=thesis-freeze-banks
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=amilan
#SBATCH --time=16:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-"$HOME/thesis-experiment"}
CONFIG=${CONFIG:-"configs/freeze_residual_banks.json"}

cd "$PROJECT_DIR"
mkdir -p logs

module purge
module load python
source .venv/bin/activate

python -m runner.freeze_residual_banks --config "$CONFIG"

