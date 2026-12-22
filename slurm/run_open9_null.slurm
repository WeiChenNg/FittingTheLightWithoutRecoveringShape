#!/bin/bash
#SBATCH --job-name=csp_o9null
#SBATCH --output=slurm_logs/%j_csp_o9null.out
#SBATCH --error=slurm_logs/%j_csp_o9null.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
# Open #9 P-1 null model (scripts/open9_null_model.py), TRAIN mirrors only, formal mode.
#   sbatch --export=ALL,CSP_CODE_SHA=<clean local commit> slurm/run_open9_null.slurm
set -euo pipefail
: "${CSP_CODE_SHA:?set CSP_CODE_SHA to the clean local commit that was synced}"
export PYTHONHASHSEED=0
cd "${SLURM_SUBMIT_DIR:-/media/D1/ait_users/${USER}/SolarHeatTransfuse}"
PY="$PWD/.venv/bin/python"
"$PY" -m unittest tests/test_open9_null.py tests/test_open8.py
for S in east_west near_far id_random; do
  echo "=== Open #9 null [$S] ==="
  "$PY" -u scripts/open9_null_model.py --split "$S" --draws 8 --device cuda
done
echo "=== SLURM OPEN #9 NULL COMPLETE ==="
