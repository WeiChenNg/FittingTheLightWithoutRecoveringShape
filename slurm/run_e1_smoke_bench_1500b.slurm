#!/bin/bash
#SBATCH --job-name=csp_e1_b1500
#SBATCH --output=slurm_logs/%j_csp_e1_b1500.out
#SBATCH --error=slurm_logs/%j_csp_e1_b1500.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

# 1) Batched throughput benchmark (M=6,18,30 at 20 rays; M=6,18 at 100 rays; ~3 min total)
"$PY" -u scripts/run_e1_smoke.py --rays --bench --device cuda

# 2) Run 1500 rays on the last 3 smoke mirrors in parallel with staff16 (which runs the first 3)
"$PY" -u scripts/run_e1_smoke.py --rays 1500 --mirror-ids AM35 AP41 BD73 --max-epochs 2500 --log-every 100 --device cuda --out-dir results/e1_smoke_1500_b
echo "=== E1 BENCH + 1500-B COMPLETE ==="
