#!/bin/bash
#SBATCH --job-name=csp_e1_smk20
#SBATCH --output=slurm_logs/%j_csp_e1_smk20.out
#SBATCH --error=slurm_logs/%j_csp_e1_smk20.err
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

"$PY" -m unittest tests/test_e1_peer_a.py tests/test_nurbs_degree_consistency.py tests/test_split_loader.py -v
"$PY" -u scripts/run_e1_smoke.py --rays 20 100 --max-epochs 2500 --log-every 100 --bench --device cuda
echo "=== E1 SMOKE (20/100 + BENCH) COMPLETE ==="
