#!/bin/bash
#SBATCH --job-name=csp_o7_dryrun
#SBATCH --output=slurm_logs/%j_csp_o7_dryrun.out
#SBATCH --error=slurm_logs/%j_csp_o7_dryrun.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --signal=TERM@300

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Works identically on staff16 or staff17
cd "${SLURM_SUBMIT_DIR:-/media/D1/ait_users/${USER}/SolarHeatTransfuse}"
PY="$PWD/.venv/bin/python"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | PWD: $PWD ==="
"$PY" -m unittest tests/test_receiver_loss.py tests/test_split_loader.py tests/test_open7_x8.py tests/test_open7_val.py -v

R10_ARG=""
if [ -f "results/open7_val/stage1_dryrun/r10_dryrun_pack.pt" ]; then
    R10_ARG="--r10-pack results/open7_val/stage1_dryrun/r10_dryrun_pack.pt"
fi

echo "=== 1) Stage-1 dry-run (Val pipeline with full Train(S) Prior-Mean on never-Val Train mirrors) ==="
"$PY" -u scripts/run_open7_val.py \
    --mode dry_run_train \
    --dry-run-n 10 \
    --device cuda \
    --include-buie \
    $R10_ARG \
    --out results/open7_val/stage1_dryrun/open7_dryrun_raw.json

"$PY" -u scripts/analyze_open7_val.py \
    --raw results/open7_val/stage1_dryrun/open7_dryrun_raw.json \
    --out results/open7_val/stage1_dryrun/open7_dryrun_verdict.json \
    --n-boot 10000 \
    --check-dryrun-parity

echo "=== 2) Stage-1 exact LOO Prior-Mean parity check vs X4/X8a ==="
"$PY" -u scripts/run_open7_val.py \
    --mode dry_run_train \
    --dry-run-n 10 \
    --dry-run-loo-pm \
    --device cuda \
    --out results/open7_val/stage1_dryrun/open7_dryrun_loo_parity_raw.json

"$PY" -u scripts/analyze_open7_val.py \
    --raw results/open7_val/stage1_dryrun/open7_dryrun_loo_parity_raw.json \
    --out results/open7_val/stage1_dryrun/open7_dryrun_loo_parity_verdict.json \
    --n-boot 2000 \
    --check-dryrun-parity

echo "=== OPEN7 STAGE-1 DRY-RUN COMPLETE ==="
