#!/bin/bash
#SBATCH --job-name=csp_audit_4c
#SBATCH --output=slurm_logs/%j_csp_audit_4c.out
#SBATCH --error=slurm_logs/%j_csp_audit_4c.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_nurbs_degree_consistency.py tests/test_sim2sim.py tests/test_split_loader.py

for SPLIT in east_west near_far id_random; do
    echo "=== Audited #4c Sim-to-Sim [$SPLIT | deg=[3,3] | H6 | MAP-300] ==="
    "$PY" -u scripts/run_audit_4c.py --split "$SPLIT" --map-steps 300 --device cuda
done

"$PY" -u scripts/run_audit_4c.py --analyze
echo "=== SLURM AUDITED #4C COMPLETE ==="
