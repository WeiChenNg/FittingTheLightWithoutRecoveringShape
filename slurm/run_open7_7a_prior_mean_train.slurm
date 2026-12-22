#!/bin/bash
#SBATCH --job-name=csp_o7_7a_pm
#SBATCH --output=slurm_logs/%j_csp_o7_7a_pm.out
#SBATCH --error=slurm_logs/%j_csp_o7_7a_pm.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_receiver_loss.py tests/test_split_loader.py tests/test_open7_x8.py -v
"$PY" -u scripts/run_open7_7a_prior_mean_train.py \
    --device cuda \
    --ref-7a results/open7_exploration/7a_train_losses.json \
    --out results/open7_exploration/7a_train_prior_mean_losses.json
echo "=== OPEN7 X8 7A PRIOR-MEAN TRAIN LOSSES COMPLETE ==="
