#!/bin/bash
#SBATCH --job-name=csp_kcurve
#SBATCH --output=slurm_logs/%j_csp_kcurve.out
#SBATCH --error=slurm_logs/%j_csp_kcurve.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --signal=TERM@300

# [DEPRECATED 2026-12-11 — SUPERSEDED BY slurm/run_audit_4b.slurm (deg-[3,3] truth cache)]
# Legacy 150-step K-curve outputs archived under results/archive/2026-12_biased_truth/.
# K-curve (LEDGER.md v6.5, Open #4b; confirmed 2026-12-09). Expected ~3-3.5 h on one RTX 4090.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_kcurve_verdict.py

for SPLIT in east_west near_far id_random; do
    OUT="results/archive/2026-12_biased_truth/kcurve_${SPLIT}_H6.json"
    if [ -f "$OUT" ] && "$PY" -c "import json,sys; sys.exit(0 if '10' in json.load(open('$OUT'))['by_k'] else 1)"; then
        echo "=== SKIP (complete): $OUT ==="
    else
        echo "=== K-curve [$SPLIT | H6] ==="
        "$PY" -u scripts/run_kcurve_val.py --split "$SPLIT" --forward-override H6 --device cuda
    fi
done

"$PY" -u scripts/analyze_kcurve.py _H6_deg3_map300
echo "=== K-CURVE COMPLETE ==="
