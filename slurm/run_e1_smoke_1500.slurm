#!/bin/bash
#SBATCH --job-name=csp_e1_s1500
#SBATCH --output=slurm_logs/%j_csp_e1_s1500.out
#SBATCH --error=slurm_logs/%j_csp_e1_s1500.err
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
cd /media/D1/ait_users/staff16/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_e1_peer_a.py tests/test_nurbs_degree_consistency.py tests/test_split_loader.py -v
"$PY" -u scripts/run_e1_smoke.py --rays 1500 --max-epochs 2500 --log-every 100 --device cuda
echo "=== E1 SMOKE (1500 RAYS) COMPLETE ==="
