#!/bin/bash
#SBATCH --job-name=csp_e1_s1dry
#SBATCH --output=slurm_logs/%j_csp_e1_s1dry.out
#SBATCH --error=slurm_logs/%j_csp_e1_s1dry.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --signal=TERM@300

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Works identically on staff16 or staff17
cd "${SLURM_SUBMIT_DIR:-/media/D1/ait_users/${USER}/SolarHeatTransfuse}"
PY="$PWD/.venv/bin/python"

echo "=== Host: $(hostname) | User: ${USER} | Job: ${SLURM_JOB_ID:-local} | PWD: $PWD ==="
"$PY" -m unittest tests/test_e1_peer_a.py tests/test_e1_val.py tests/test_kcurve_verdict.py tests/test_nurbs_degree_consistency.py tests/test_split_loader.py -v

echo "=== E1 Stage-1 Never-Val Dry-Run (ZERO Val, ZERO Pilot, ZERO Test) ==="
"$PY" -u scripts/run_e1_val.py \
    --mode dry_run_train \
    --device cuda \
    --out-dir results/e1/stage1_dryrun

"$PY" -u scripts/analyze_e1_val.py \
    --e1-dir results/e1/stage1_dryrun \
    --dry-run \
    --out results/e1/stage1_dryrun/e1_dryrun_verdict.json

echo "=== E1 STAGE-1 DRY-RUN COMPLETE ==="
