#!/bin/bash
#SBATCH --job-name=csp_sim2sim4c
#SBATCH --output=slurm_logs/%j_csp_sim2sim4c.out
#SBATCH --error=slurm_logs/%j_csp_sim2sim4c.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --signal=TERM@300

# Pre-registered Open #4c sim-to-sim control per LEDGER.md v6.7 (MAP-only 300-step H6, 3-seed isolation).
# Estimated runtime on 1x RTX 4090: ~1.5 hours total across all 3 splits.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_kcurve_verdict.py tests/test_sim2sim.py

for SPLIT in east_west near_far id_random; do
    OUT="results/sim2sim_${SPLIT}_H6_map300.json"
    echo "=== Open #4c Sim-to-Sim MAP-300 [$SPLIT | H6] ==="
    "$PY" -u scripts/run_sim2sim_val.py --split "$SPLIT" --map-steps 300 --device cuda --out "$OUT"
done

"$PY" -u scripts/analyze_sim2sim.py _H6_map300
echo "=== OPEN #4C SIM-TO-SIM COMPLETE ==="
