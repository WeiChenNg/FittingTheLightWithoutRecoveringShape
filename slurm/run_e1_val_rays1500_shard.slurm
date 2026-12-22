#!/bin/bash
#SBATCH --job-name=csp_e1_r1500
#SBATCH --output=slurm_logs/%j_csp_e1_r1500.out
#SBATCH --error=slurm_logs/%j_csp_e1_r1500.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --signal=TERM@300

# Stage 2C: Sensitivity 4 — A1 (H0) N_RAYS_OPT=1500 at K=10 (<=6 mirrors per <=6h job per LEDGER.md 6-7).
# HARD GATE: Refuses to run unless CONFIRM_VAL_RELEASE=1 is explicitly exported AFTER researcher sign-off.
# Usage:
#   sbatch --export=ALL,CONFIRM_VAL_RELEASE=1,SPLIT=id_random,SLICE="0:6" slurm/run_e1_val_rays1500_shard.slurm

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ "${CONFIRM_VAL_RELEASE:-0}" != "1" ]; then
    echo "ERROR: E1 Val release gate locked. Export CONFIRM_VAL_RELEASE=1 only after researcher approves Stage 1." >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:-/media/D1/ait_users/${USER}/SolarHeatTransfuse}"
PY="$PWD/.venv/bin/python"

SPLIT="${SPLIT:?Set SPLIT to id_random, near_far, or east_west}"
SLICE="${SLICE:?Set SLICE (<=6 mirrors, e.g. 0:6) to stay within 6h wall-clock limit}"
EPOCH_TIERS="${EPOCH_TIERS:-2500}"
MERGE_ARG=""
if [ "${MERGE_ONLY:-0}" = "1" ]; then
    MERGE_ARG="--merge-shards"
fi

echo "=== E1 1500-Ray Shard | Host=$(hostname) User=${USER} Job=${SLURM_JOB_ID:-local} SPLIT=${SPLIT} SLICE=${SLICE} ==="
# shellcheck disable=SC2086
"$PY" -u scripts/run_e1_val.py \
    --mode val \
    --confirm-val-release \
    --split "${SPLIT}" \
    --variant a1_rays1500 \
    --ks 10 \
    --mirror-slice "${SLICE}" \
    --epoch-tiers ${EPOCH_TIERS} \
    ${MERGE_ARG} \
    --device cuda \
    --out-dir results/e1

echo "=== E1 1500-RAY SHARD COMPLETE ==="
