#!/bin/bash
#SBATCH --job-name=csp_e1_val
#SBATCH --output=slurm_logs/%j_csp_e1_val.out
#SBATCH --error=slurm_logs/%j_csp_e1_val.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --signal=TERM@300

# Stage 2B: E1 Val A1/A2 shard (<=6h per job, dual-4090 parallelizable).
# HARD GATE: Refuses to run unless CONFIRM_VAL_RELEASE=1 is explicitly exported AFTER researcher sign-off.
# Usage:
#   sbatch --export=ALL,CONFIRM_VAL_RELEASE=1,SPLIT=id_random,VARIANT=a1_tuned,KS="10 5" slurm/run_e1_val_k_shard.slurm
# Optional env vars: SLICE="0:16", EPOCH_TIERS="2500 5000 10000", CONT_UNIT="mirror_any", MERGE_ONLY="1"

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
VARIANT="${VARIANT:?Set VARIANT to a1_tuned, a1_default, a2_tuned, or a2_default}"
KS="${KS:-10}"
EPOCH_TIERS="${EPOCH_TIERS:-2500 5000 10000}"
CONT_UNIT="${CONT_UNIT:-mirror_any}"
SLICE_ARG=""
if [ -n "${SLICE:-}" ]; then
    SLICE_ARG="--mirror-slice ${SLICE}"
fi
MERGE_ARG=""
if [ "${MERGE_ONLY:-0}" = "1" ]; then
    MERGE_ARG="--merge-shards"
fi

echo "=== E1 Val Shard | Host=$(hostname) User=${USER} Job=${SLURM_JOB_ID:-local} SPLIT=${SPLIT} VARIANT=${VARIANT} KS=[${KS}] SLICE=${SLICE:-all} ==="
# shellcheck disable=SC2086
"$PY" -u scripts/run_e1_val.py \
    --mode val \
    --confirm-val-release \
    --split "${SPLIT}" \
    --variant "${VARIANT}" \
    --ks ${KS} \
    --epoch-tiers ${EPOCH_TIERS} \
    --continuation-unit "${CONT_UNIT}" \
    ${SLICE_ARG} \
    ${MERGE_ARG} \
    --device cuda \
    --out-dir results/e1

echo "=== E1 VAL SHARD COMPLETE ==="
