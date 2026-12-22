#!/bin/bash
#SBATCH --job-name=csp_o7_7a_smk
#SBATCH --output=slurm_logs/%j_csp_o7_7a_smk.out
#SBATCH --error=slurm_logs/%j_csp_o7_7a_smk.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_receiver_loss.py tests/test_nurbs_degree_consistency.py tests/test_split_loader.py -v
"$PY" -u scripts/run_open7_7a_smoke.py --device cuda --out results/open7_exploration/7a_smoke.json
echo "=== OPEN7 7A SMOKE COMPLETE ==="
