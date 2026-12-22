#!/bin/bash
#SBATCH --job-name=csp_o4_s2
#SBATCH --output=slurm_logs/%j_csp_o4_s2.out
#SBATCH --error=slurm_logs/%j_csp_o4_s2.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

run_if_missing() {
    local out_file="$1"
    shift
    if [ -f "$out_file" ]; then
        echo "=== SKIP (already complete): $out_file ==="
    else
        "$@"
    fi
}

echo "=== 0/11: Catch-up artist_ensemble [east_west | H4] if Stage 1 timed out ==="
run_if_missing results/open4_artist_ensemble_east_west.json \
    "$PY" -u scripts/run_open4_val.py --split east_west --method artist_ensemble --device cuda

echo "=== 1/11: pca_svgd [id_random | H5] ==="
run_if_missing results/open4_pca_svgd_id_random.json \
    "$PY" -u scripts/run_open4_val.py --split id_random --method pca_svgd --device cuda

echo "=== 2/11: pca_svgd [near_far | H6] ==="
run_if_missing results/open4_pca_svgd_near_far.json \
    "$PY" -u scripts/run_open4_val.py --split near_far --method pca_svgd --device cuda

echo "=== 3/11: radial_pca_svgd [near_far | H6] ==="
run_if_missing results/open4_radial_pca_svgd_near_far.json \
    "$PY" -u scripts/run_open4_val.py --split near_far --method radial_pca_svgd --device cuda

echo "=== 4/11: pca_svgd [east_west | H4] ==="
run_if_missing results/open4_pca_svgd_east_west.json \
    "$PY" -u scripts/run_open4_val.py --split east_west --method pca_svgd --device cuda

echo "=== 5/11: Unified H6 baselines [id_random] ==="
run_if_missing results/h6_baselines_id_random.json \
    "$PY" -u scripts/run_h6_baselines_val.py --split id_random --device cuda

echo "=== 6/11: Unified H6 baselines [east_west] ==="
run_if_missing results/h6_baselines_east_west.json \
    "$PY" -u scripts/run_h6_baselines_val.py --split east_west --device cuda

echo "=== 7/11: pca_langevin [id_random | H6 sensitivity] ==="
run_if_missing results/open4_pca_langevin_id_random_H6.json \
    "$PY" -u scripts/run_open4_val.py --split id_random --method pca_langevin --forward-override H6 --device cuda

echo "=== 8/11: artist_ensemble [id_random | H6 sensitivity] ==="
run_if_missing results/open4_artist_ensemble_id_random_H6.json \
    "$PY" -u scripts/run_open4_val.py --split id_random --method artist_ensemble --forward-override H6 --device cuda

echo "=== 9/11: pca_langevin [east_west | H6 sensitivity] ==="
run_if_missing results/open4_pca_langevin_east_west_H6.json \
    "$PY" -u scripts/run_open4_val.py --split east_west --method pca_langevin --forward-override H6 --device cuda

echo "=== 10/11: artist_ensemble [east_west | H6 sensitivity] ==="
run_if_missing results/open4_artist_ensemble_east_west_H6.json \
    "$PY" -u scripts/run_open4_val.py --split east_west --method artist_ensemble --forward-override H6 --device cuda

echo "=== OPEN #4 STAGE 2 (SVGD + UNIFIED H6 SENSITIVITY) COMPLETE ==="
