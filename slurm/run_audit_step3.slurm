#!/bin/bash
#SBATCH --job-name=csp_audit_s3
#SBATCH --output=slurm_logs/%j_csp_audit_s3.out
#SBATCH --error=slurm_logs/%j_csp_audit_s3.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_nurbs_degree_consistency.py tests/test_split_loader.py -v
"$PY" -u scripts/run_audit_step3.py --device cuda --n-seeds-mc 40 --skip-raw-defl
echo "=== SLURM AUDIT STEP 3 COMPLETE ==="
