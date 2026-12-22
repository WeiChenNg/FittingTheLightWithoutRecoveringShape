#!/bin/bash
#SBATCH --job-name=csp_audit_4b
#SBATCH --output=slurm_logs/%j_csp_audit_4b.out
#SBATCH --error=slurm_logs/%j_csp_audit_4b.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_nurbs_degree_consistency.py tests/test_kcurve_verdict.py tests/test_split_loader.py

for SPLIT in east_west near_far id_random; do
    echo "=== Audited #4b [$SPLIT | deg=[3,3] | H6 | MAP-300 + R3-conv + Langevin] ==="
    "$PY" -u scripts/run_audit_4b.py --split "$SPLIT" --map-steps 300 --max-conv-steps 2000 --device cuda
done

"$PY" -u scripts/run_audit_4b.py --analyze
echo "=== SLURM AUDITED #4B COMPLETE ==="
