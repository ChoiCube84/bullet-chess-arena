#!/bin/bash
#SBATCH --job-name=bca-allstar
#SBATCH -p titanxp
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

export OMP_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=6
export MKL_NUM_THREADS=6

cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [ ! -f run_tournament.py ]; then
  echo "ERROR: run_tournament.py not found in SLURM_SUBMIT_DIR."
  echo "Run 'sbatch' from the repo root (bullet-chess-arena)."
  exit 2
fi

# Host-persistent dirs
mkdir -p "$HOME/bca_models" "$HOME/bca_hf_cache" "$HOME/bca_runs" "$HOME/bca_venv" "$HOME/bca_pip_cache"

DOCKER_IMAGE="25fallcsed490f/cluster:2.7.1-cuda11.8-cudnn9-devel-with-nsight"
CONTAINER_NAME="bca_${USER}_${SLURM_JOB_ID}"

# Avoid port collisions between concurrent jobs on same node.
BASE_PORT=$((5555 + (${SLURM_JOB_ID} % 500)))

docker pull "$DOCKER_IMAGE"

docker run --rm --ipc=host --shm-size=8G \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
  -e SLURM_JOB_ID="${SLURM_JOB_ID}" \
  -e BASE_PORT="${BASE_PORT}" \
  -e POSTECH_API_KEY="${POSTECH_API_KEY-}" \
  -e HF_HOME=/HF \
  -e PIP_CACHE_DIR=/PIPCACHE \
  -v "$PWD":/HOME \
  -v "$HOME/bca_models":/HOME/models \
  -v "$HOME/bca_hf_cache":/HF \
  -v "$HOME/bca_runs":/RUNS \
  -v "$HOME/bca_venv":/VENV \
  -v "$HOME/bca_pip_cache":/PIPCACHE \
  --name "$CONTAINER_NAME" \
  "$DOCKER_IMAGE" \
  bash -lc "$(cat <<'EOF'
set -euo pipefail

cd /HOME

# Ensure venv support exists in the container
apt-get update
apt-get install -y python3-venv

if [ ! -x /VENV/bin/python ]; then
  python3 -m venv /VENV
fi

source /VENV/bin/activate
python -V

if [ ! -f /VENV/.bca_requirements_ok ]; then
  pip install -U pip
  pip install -r requirements.txt
  # Safety: avoid the wrong underscore package ever being installed
  pip uninstall -y huggingface_hub || true
  pip install -U 'huggingface-hub<1.0'
  touch /VENV/.bca_requirements_ok
fi

# Optional: if using Postech API agents
export POSTECH_API_MAX_IN_FLIGHT=1

python cluster_download_models.py --agents agents.cluster.json --models-dir /HOME/models

RUN_DIR=/RUNS/${SLURM_JOB_ID:-manual}
mkdir -p "$RUN_DIR"

python run_tournament.py \
  --registry-file agents.cluster.json \
  --data-dir "$RUN_DIR" \
  --keep-ratings \
  --time 10.0 \
  --rounds 1 \
  --parallel 4 \
  --postech-api-max-in-flight 1 \
  --local-model-pool-size 2 \
  --local-model-pool-base-port "${BASE_PORT}" \
  --local-model-pool-gpus '0,1'
EOF
)"
