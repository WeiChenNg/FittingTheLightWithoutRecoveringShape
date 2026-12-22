#!/bin/bash
#SBATCH --job-name=csp_o9_e1
#SBATCH --output=slurm_logs/%j_csp_o9_e1.out
#SBATCH --error=slurm_logs/%j_csp_o9_e1.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --signal=TERM@300
# Open #9 Test EP-1 E1 K=10 (a1_tuned, a2_tuned, a1_default). Optional SLICE=lo:hi for sharding.
set -euo pipefail
: "${SPLIT:?set SPLIT=id_random|near_far|east_west}"
: "${VARIANT:?set VARIANT=a1_tuned|a2_tuned|a1_default}"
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

"$PY" -m unittest tests/test_open9_pillars.py tests/test_e1_val.py
EXTRA_ARGS=()
if [ -n "${SLICE:-}" ]; then
  EXTRA_ARGS+=(--slice "$SLICE")
fi
if [ -n "${TARGET_EPOCHS:-}" ]; then
  EXTRA_ARGS+=(--target-epochs "$TARGET_EPOCHS")
fi
if [ "${AGGREGATE_ONLY:-0}" = "1" ]; then
  EXTRA_ARGS+=(--aggregate-only)
fi

"$PY" -u scripts/run_open9_test_e1.py \
  --split "$SPLIT" \
  --variant "$VARIANT" \
  --allow-test \
  --prereg-ref "$PREREG_REF" \
  --frame-splits results/test/test_frame_splits_archive.json \
  --device cuda \
  "${EXTRA_ARGS[@]}"
echo "=== SLURM OPEN #9 TEST EP-1 [$SPLIT/$VARIANT] COMPLETE ==="
