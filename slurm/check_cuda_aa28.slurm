#!/bin/bash
#SBATCH --job-name=aa28_cuda_chk
#SBATCH --output=slurm_logs/%j_aa28_cuda_chk.out
#SBATCH --error=slurm_logs/%j_aa28_cuda_chk.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00

set -euo pipefail
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
.venv/bin/python -u scripts/verify_cuda_aa28.py
.venv/bin/python -m pytest -v tests/test_split_loader.py
