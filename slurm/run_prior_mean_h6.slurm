#!/bin/bash
#SBATCH --job-name=csp_prior_mean_h6
#SBATCH --output=slurm_logs/%j_csp_prior_mean_h6.out
#SBATCH --error=slurm_logs/%j_csp_prior_mean_h6.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --signal=TERM@300

# [DEPRECATED 2026-12-11 — SUPERSEDED BY slurm/run_audit_step3.slurm (deg-[3,3] truth cache)]
# Legacy H6 Prior-Mean & K-curve files archived under results/archive/2026-12_biased_truth/.
# Active audited files: results/prior_mean_val_H6_deg3.json & results/kcurve_verdict_H6_deg3_map300.json.
set -euo pipefail
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
PY="$PWD/.venv/bin/python"

"$PY" -m unittest discover -s tests -p "test_*.py"
"$PY" -u scripts/run_prior_mean_val.py --forward-override H6 --paint-splits balanced --device cuda --out results/archive/2026-12_biased_truth/prior_mean_val_H6.json
"$PY" -u scripts/analyze_kcurve.py _H6_deg3_map300
echo "=== PRIOR-MEAN H6 & K-CURVE VERDICT REFRESH COMPLETE ==="
