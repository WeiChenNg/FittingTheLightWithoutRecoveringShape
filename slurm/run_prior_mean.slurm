#!/bin/bash
#SBATCH --job-name=csp_prior_mean
#SBATCH --output=slurm_logs/%j_csp_prior_mean.out
#SBATCH --error=slurm_logs/%j_csp_prior_mean.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

echo "=== Preflight unit tests on staff17 ==="
"$PY" -m pytest -v tests/

echo "=== Running Prior-Mean Mirror zero-image baseline (all 3 splits) ==="
"$PY" -u scripts/run_prior_mean_val.py --device cuda --out results/prior_mean_val.json

echo "=== PRIOR-MEAN VAL COMPLETE ==="
