#!/bin/bash
#SBATCH --job-name=csp_o7_val
#SBATCH --output=slurm_logs/%j_csp_o7_val.out
#SBATCH --error=slurm_logs/%j_csp_o7_val.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --signal=TERM@300

# STAGE 2 ONLY — DO NOT SUBMIT BEFORE RESEARCHER SIGNS OFF ON STAGE 1 REPORT AND UNREGISTERED CHOICES!
set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${SLURM_SUBMIT_DIR:-/media/D1/ait_users/${USER}/SolarHeatTransfuse}"
PY="$PWD/.venv/bin/python"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | PWD: $PWD ==="
"$PY" -m unittest tests/test_receiver_loss.py tests/test_split_loader.py tests/test_open7_x8.py tests/test_open7_val.py -v

R10_ARG=""
if [ -f "results/open7_val/r10_val_pack.pt" ]; then
    R10_ARG="--r10-pack results/open7_val/r10_val_pack.pt"
fi

BUIE_ARG=""
if [ "${OPEN7_INCLUDE_BUIE:-1}" = "1" ]; then
    BUIE_ARG="--include-buie"
fi

"$PY" -u scripts/run_open7_val.py \
    --mode val \
    --confirm-val-release \
    --device cuda \
    $R10_ARG \
    $BUIE_ARG \
    --out results/open7_val/open7_val_raw.json

"$PY" -u scripts/analyze_open7_val.py \
    --raw results/open7_val/open7_val_raw.json \
    --out results/open7_val/open7_val_verdict.json \
    --n-boot 10000

echo "=== OPEN7 VAL FORMAL RUN COMPLETE ==="
