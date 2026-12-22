#!/bin/bash
#SBATCH --job-name=csp_kcurve300
#SBATCH --output=slurm_logs/%j_csp_kcurve300.out
#SBATCH --error=slurm_logs/%j_csp_kcurve300.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --signal=TERM@300

# [DEPRECATED 2026-12-11 — SUPERSEDED BY slurm/run_audit_4b.slurm]
# Historical note: this script copied Langevin fields from the 150-step files (which used different PYTHONHASHSEED
# train pools) onto 300-step MAP files under the legacy deg-[2,2] cache. All outputs moved to
# results/archive/2026-12_biased_truth/. Use slurm/run_audit_4b.slurm for audited same-run MAP+Langevin.
echo "ERROR: slurm/run_kcurve_map300.slurm is deprecated; use slurm/run_audit_4b.slurm instead." >&2
exit 1
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest tests/test_kcurve_verdict.py

for SPLIT in east_west near_far id_random; do
    OUT="results/kcurve_${SPLIT}_H6_map300.json"
    echo "=== K-curve MAP-300 [$SPLIT | H6] ==="
    "$PY" -u scripts/run_kcurve_val.py --split "$SPLIT" --forward-override H6 --map-steps 300 --skip-langevin --device cuda --out "$OUT"
    "$PY" -c "
import json
from pathlib import Path
src = json.loads(Path('results/kcurve_${SPLIT}_H6.json').read_text())
dst_p = Path('${OUT}')
dst = json.loads(dst_p.read_text())
for k, entry in dst['by_k'].items():
    if 'langevin' in src['by_k'][k]:
        entry['langevin'] = src['by_k'][k]['langevin']
dst_p.write_text(json.dumps(dst, indent=2))
"
done

"$PY" -u scripts/analyze_kcurve.py _H6_map300
echo "=== K-CURVE MAP-300 COMPLETE ==="
