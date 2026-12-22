#!/bin/bash
#SBATCH --job-name=csp_o4_smoke
#SBATCH --output=slurm_logs/%j_csp_o4_smoke.out
#SBATCH --error=slurm_logs/%j_csp_o4_smoke.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00

set -euo pipefail
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

echo "=== Preflight unit tests (18 tests) ==="
"$PY" -m pytest -v tests/

echo "=== Smoke 1/4: pca_svgd (id_random, H5) ==="
"$PY" -u scripts/run_open4_val.py --split id_random --method pca_svgd --smoke --device cuda --out results/_smoke_pca_svgd.json

echo "=== Smoke 2/4: pca_langevin (id_random, H5) ==="
"$PY" -u scripts/run_open4_val.py --split id_random --method pca_langevin --smoke --device cuda --out results/_smoke_pca_langevin.json

echo "=== Smoke 3/4: radial_pca_svgd (near_far, H6) ==="
"$PY" -u scripts/run_open4_val.py --split near_far --method radial_pca_svgd --smoke --device cuda --out results/_smoke_radial_pca_svgd.json

echo "=== Smoke 4/4: artist_ensemble (east_west, H4) ==="
"$PY" -u scripts/run_open4_val.py --split east_west --method artist_ensemble --smoke --device cuda --out results/_smoke_artist_ensemble.json

echo "=== SMOKE TEST COMPLETE ==="
rm -f results/_smoke_*.json
