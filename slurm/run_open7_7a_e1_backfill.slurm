#!/bin/bash
#SBATCH --job-name=csp_o7_e1bf
#SBATCH --output=slurm_logs/%j_csp_o7_e1bf.out
#SBATCH --error=slurm_logs/%j_csp_o7_e1bf.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --signal=TERM@60

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${SLURM_SUBMIT_DIR:-/media/D1/ait_users/${USER}/SolarHeatTransfuse}"
PY="$PWD/.venv/bin/python"

echo "=== Open #7 7a E1 Backfill | Host=$(hostname) User=${USER} Job=${SLURM_JOB_ID:-local} ==="
"$PY" -u scripts/run_open7_7a_e1_backfill.py
echo "=== OPEN7 7A E1 BACKFILL COMPLETE ==="
