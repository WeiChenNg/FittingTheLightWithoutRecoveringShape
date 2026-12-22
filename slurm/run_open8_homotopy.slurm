#!/bin/bash
#SBATCH --job-name=csp_open8
#SBATCH --output=slurm_logs/%j_csp_open8.out
#SBATCH --error=slurm_logs/%j_csp_open8.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --signal=TERM@300
# Open #8 (docs/OPEN8_MECHANISM_DRAFT.md): TRAIN mirrors only. One split per job:
#   sbatch --export=ALL,SPLIT=id_random slurm/run_open8_homotopy.slurm
# Resumable per fold (re-submit the same SPLIT to continue). Run the analysis locally afterwards:
#   PYTHONHASHSEED=0 python scripts/analyze_open8.py

set -euo pipefail
: "${SPLIT:?set SPLIT=id_random|near_far|east_west}"
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${SLURM_SUBMIT_DIR:-/media/D1/ait_users/${USER}/SolarHeatTransfuse}"
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_open8.py tests/test_nurbs_degree_consistency.py tests/test_split_loader.py
echo "=== Open #8 homotopy [$SPLIT | TRAIN only | K=10 | MAP-300 | alpha 0..1] ==="
"$PY" -u scripts/run_open8_homotopy_train.py --split "$SPLIT" --device cuda
echo "=== SLURM OPEN #8 [$SPLIT] COMPLETE ==="
