#!/bin/bash
#SBATCH --job-name=csp_e1_tune
#SBATCH --output=slurm_logs/%j_csp_e1_tune.out
#SBATCH --error=slurm_logs/%j_csp_e1_tune.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --signal=TERM@300

# Stage 2A: A1 (H0) 3x3 never-Val train-subset tuning shard (<=6h per job, dual-4090 parallelizable).
# Usage (after researcher approves Stage 1 report):
#   sbatch --export=ALL,SPLIT=id_random,CFG_INDICES="0 1 2" slurm/run_e1_tune_shard.slurm
# Optional env vars: EPOCH_TIERS="2500", SLICE="0:16", SUBSET_STRATEGY="stratified_r", FINALIZE="1"

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${SLURM_SUBMIT_DIR:-/media/D1/ait_users/${USER}/SolarHeatTransfuse}"
PY="$PWD/.venv/bin/python"

SPLIT="${SPLIT:?Set SPLIT to id_random, near_far, or east_west}"
CFG_INDICES="${CFG_INDICES:-0 1 2 3 4 5 6 7 8}"
EPOCH_TIERS="${EPOCH_TIERS:-2500}"
SUBSET_STRATEGY="${SUBSET_STRATEGY:-stratified_r}"
SLICE_ARG=""
if [ -n "${SLICE:-}" ]; then
    SLICE_ARG="--mirror-slice ${SLICE}"
fi
FINALIZE_ARG=""
if [ "${FINALIZE:-0}" = "1" ]; then
    FINALIZE_ARG="--finalize-tuning"
fi

echo "=== E1 Tune Shard | Host=$(hostname) User=${USER} Job=${SLURM_JOB_ID:-local} SPLIT=${SPLIT} CFGS=[${CFG_INDICES}] TIERS=[${EPOCH_TIERS}] ==="
# shellcheck disable=SC2086
"$PY" -u scripts/run_e1_val.py \
    --mode tune \
    --split "${SPLIT}" \
    --config-indices ${CFG_INDICES} \
    --epoch-tiers ${EPOCH_TIERS} \
    --subset-strategy "${SUBSET_STRATEGY}" \
    ${SLICE_ARG} \
    ${FINALIZE_ARG} \
    --device cuda \
    --out-dir results/e1

echo "=== E1 TUNE SHARD COMPLETE ==="
