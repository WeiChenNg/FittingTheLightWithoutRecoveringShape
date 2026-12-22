#!/bin/bash
#SBATCH --job-name=csp_o4_s1
#SBATCH --output=slurm_logs/%j_csp_o4_s1.out
#SBATCH --error=slurm_logs/%j_csp_o4_s1.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=09:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

echo "=== Preflight unit tests (19 tests including [3,3] parity guard) ==="
"$PY" -m pytest -v tests/

echo "=== 1/7: pca_langevin [id_random | H5] ==="
"$PY" -u scripts/run_open4_val.py --split id_random --method pca_langevin --device cuda

echo "=== 2/7: pca_langevin [near_far | H6] ==="
"$PY" -u scripts/run_open4_val.py --split near_far --method pca_langevin --device cuda

echo "=== 3/7: radial_pca_langevin [near_far | H6] (Radial [1/r, r] Ablation) ==="
"$PY" -u scripts/run_open4_val.py --split near_far --method radial_pca_langevin --device cuda

echo "=== 4/7: pca_langevin [east_west | H4] ==="
"$PY" -u scripts/run_open4_val.py --split east_west --method pca_langevin --device cuda

echo "=== 5/7: artist_ensemble [id_random | H5] ==="
"$PY" -u scripts/run_open4_val.py --split id_random --method artist_ensemble --device cuda

echo "=== 6/7: artist_ensemble [near_far | H6] ==="
"$PY" -u scripts/run_open4_val.py --split near_far --method artist_ensemble --device cuda

echo "=== 7/7: artist_ensemble [east_west | H4] ==="
"$PY" -u scripts/run_open4_val.py --split east_west --method artist_ensemble --device cuda

echo "=== OPEN #4 STAGE 1 (OU-LANGEVIN + RADIAL ABLATION + ARTIST-ENSEMBLE) COMPLETE ==="
