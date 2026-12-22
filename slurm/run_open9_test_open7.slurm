#!/bin/bash
#SBATCH --job-name=csp_o9_o7
#SBATCH --output=slurm_logs/%j_csp_o9_o7.out
#SBATCH --error=slurm_logs/%j_csp_o9_o7.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --signal=TERM@300
# Open #9 Test EP-4 (Open #7 7a + 7b + 6 sensitivities + E1 7a backfill).
# Run AFTER P-1 and EP-1 K=10 surfaces are complete (and r10_test_pack.pt is synced from Mac).
set -euo pipefail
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

"$PY" -m unittest tests/test_open9_pillars.py tests/test_open7_val.py
R10_ARGS=()
if [ -f results/test/r10_test_pack.pt ]; then
  R10_ARGS+=(--r10-pack results/test/r10_test_pack.pt)
fi
"$PY" -u scripts/run_open9_test_open7.py \
  --allow-test \
  --prereg-ref "$PREREG_REF" \
  --frame-splits results/test/test_frame_splits_archive.json \
  --device cuda \
  "${R10_ARGS[@]}"
echo "=== SLURM OPEN #9 TEST EP-4 COMPLETE ==="
