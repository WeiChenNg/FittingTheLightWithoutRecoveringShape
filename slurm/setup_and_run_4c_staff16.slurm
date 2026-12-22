#!/bin/bash
#SBATCH --job-name=csp_s16_4c
#SBATCH --output=slurm_logs/%j_csp_s16_4c.out
#SBATCH --error=slurm_logs/%j_csp_s16_4c.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --signal=TERM@300

set -euo pipefail
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /media/D1/ait_users/staff16/SolarHeatTransfuse
mkdir -p envs results results/surfaces slurm_logs

UV="$HOME/.local/bin/uv"
if [ ! -x "$UV" ]; then
    echo "=== Installing uv into $HOME/.local/bin ==="
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
VENV_DIR="$PWD/.venv"

echo "=== Host & GPU ==="
hostname
nvidia-smi

echo "=== Creating locked Python 3.11.18 venv (matching staff17) ==="
if [ ! -x "$VENV_DIR/bin/python" ]; then
    "$UV" venv --python 3.11.18 "$VENV_DIR"
fi

echo "=== Installing exact locked packages (matching staff17) ==="
"$UV" pip install --python "$VENV_DIR/bin/python" \
    torch==2.15.0 \
    torchvision==0.29.2 \
    artist-csp==2.0.0 \
    paint-csp==3.1.0 \
    numpy==2.4.6 \
    scipy==1.17.1 \
    h5py==3.16.0 \
    pillow==13.0.0 \
    requests==2.34.2 \
    matplotlib \
    pytest

"$UV" pip freeze --python "$VENV_DIR/bin/python" > envs/csp-inv-staff16-freeze.txt
PY="$VENV_DIR/bin/python"

echo "=== Running unit tests ==="
"$PY" -m unittest tests/test_nurbs_degree_consistency.py tests/test_sim2sim.py tests/test_split_loader.py

echo "=== Running Audited #4c Sim-to-Sim on staff16 ==="
for SPLIT in east_west near_far id_random; do
    echo "=== Audited #4c [$SPLIT | deg=[3,3] | H6 | MAP-300] ==="
    "$PY" -u scripts/run_audit_4c.py --split "$SPLIT" --map-steps 300 --device cuda
done

echo "=== SLURM STAFF16 SETUP + AUDITED #4C COMPLETE ==="
