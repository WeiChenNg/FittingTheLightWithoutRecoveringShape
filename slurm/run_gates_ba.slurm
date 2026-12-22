#!/bin/bash
#SBATCH --job-name=csp_gates_ba
#SBATCH --output=slurm_logs/%j_csp_gates_ba.out
#SBATCH --error=slurm_logs/%j_csp_gates_ba.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

echo "=== Preflight unit tests on staff17 ==="
"$PY" -m pytest -v tests/

echo "=== 1/6: Gate B (ID-Random) ==="
"$PY" -u scripts/run_gate_b.py --split id_random --device cuda

echo "=== 2/6: Gate B (Near->Far) ==="
"$PY" -u scripts/run_gate_b.py --split near_far --device cuda

echo "=== 3/6: Gate B (West->East) ==="
"$PY" -u scripts/run_gate_b.py --split east_west --device cuda

echo "=== 4/6: Gate A (ID-Random) ==="
"$PY" -u scripts/run_gate_a.py --split id_random --device cuda

echo "=== 5/6: Gate A (Near->Far) ==="
"$PY" -u scripts/run_gate_a.py --split near_far --device cuda

echo "=== 6/6: Gate A (West->East) ==="
"$PY" -u scripts/run_gate_a.py --split east_west --device cuda

echo "=== ALL 3 SPLITS GATES B & A COMPLETE ==="
