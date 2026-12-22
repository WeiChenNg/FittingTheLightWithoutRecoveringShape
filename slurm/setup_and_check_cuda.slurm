#!/bin/bash
#SBATCH --job-name=csp_env_cuda
#SBATCH --output=slurm_logs/%j_csp_env_cuda.out
#SBATCH --error=slurm_logs/%j_csp_env_cuda.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail
cd /media/D1/ait_users/staff17/SolarHeatTransfuse
mkdir -p envs results slurm_logs

UV="$HOME/.local/bin/uv"
VENV_DIR="$PWD/.venv"

echo "=== Host & GPU ==="
hostname
nvidia-smi

echo "=== Creating locked Python 3.11.18 venv ==="
if [ ! -x "$VENV_DIR/bin/python" ]; then
    "$UV" venv --python 3.11.18 "$VENV_DIR"
fi

echo "=== Installing locked packages (matching Mac csp-inv) ==="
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

echo "=== Exporting locked environment manifest ==="
"$UV" pip freeze --python "$VENV_DIR/bin/python" > envs/csp-inv-staff17-freeze.txt
grep -iE '^(torch|artist|paint|scipy|numpy|h5py|pillow|requests|pytest|nvidia)' envs/csp-inv-staff17-freeze.txt || true

echo "=== Running AA28 CUDA consistency verification ==="
"$VENV_DIR/bin/python" scripts/verify_cuda_aa28.py
