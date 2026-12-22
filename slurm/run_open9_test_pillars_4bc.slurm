#!/bin/bash
#SBATCH --job-name=csp_o9_4bc
#SBATCH --output=slurm_logs/%j_csp_o9_4bc.out
#SBATCH --error=slurm_logs/%j_csp_o9_4bc.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --signal=TERM@300
# Open #9 Test baselines (H0/H6) + EP-2 (#4b K=1,2,5,10) + EP-3 (#4c K=1,2,5,10 + CRN).
# Run AFTER run_open9_test_p1.slurm completes for the same SPLIT (reuses P-1 alpha=1 K=10 surfaces).
set -euo pipefail
: "${SPLIT:?set SPLIT=id_random|near_far|east_west}"
: "${CSP_CODE_SHA:?set CSP_CODE_SHA to frozen clean local commit SHA}"
: "${PREREG_REF:?set PREREG_REF to external Zenodo DOI}"
if [ "${ALLOW_TEST:-0}" != "1" ]; then
  echo "ERROR: Test is SEALED. Pass ALLOW_TEST=1 ONLY after Zenodo timestamp & researcher release." >&2
  exit 1
fi
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${SLURM_SUBMIT_DIR:-/media/D1/ait_users/${USER}/SolarHeatTransfuse}"
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_open9_pillars.py tests/test_split_loader.py
"$PY" -u scripts/run_open9_test_pillars_4bc.py \
  --split "$SPLIT" \
  --allow-test \
  --prereg-ref "$PREREG_REF" \
  --frame-splits results/test/test_frame_splits_archive.json \
  --device cuda
echo "=== SLURM OPEN #9 TEST EP-2/3 [$SPLIT] COMPLETE ==="
