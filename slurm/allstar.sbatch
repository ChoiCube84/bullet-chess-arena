#!/bin/bash
#SBATCH --job-name=bca-allstar
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

module purge || true
module load cuda || true

# If your cluster blocks outbound internet on compute nodes, do the clone/download
# step on a login node and point SLURM_SUBMIT_DIR at the checked-out repo.
REPO_URL="https://github.com/ChoiCube84/bullet-chess-arena.git"
WORKDIR="${SLURM_SUBMIT_DIR:-$PWD}/bullet-chess-arena-${SLURM_JOB_ID:-manual}"

mkdir -p "$WORKDIR"
cd "$WORKDIR"

if [ ! -d .git ]; then
  git clone "$REPO_URL" .
fi

python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -U huggingface_hub

# Optional: if using Postech API agents
# export POSTECH_API_KEY="..."

# Reduce gateway timeouts when many matches run concurrently
export POSTECH_API_MAX_IN_FLIGHT=1

# Prefetch local GGUF/mmproj referenced by the cluster agent registry
python cluster_download_models.py --agents agents.cluster.json --models-dir models

# "All-star battle" (cluster): use a smaller local-only roster to reliably finish <= 1 day.
# Time control: 10+0 (10 minutes, no increment).
python run_tournament.py \
  --data-dir "runs/${SLURM_JOB_ID:-manual}" \
  --registry-file agents.cluster.json \
  --time 10.0 \
  --rounds 1 \
  --parallel 2 \
  --local-model-pool-size 2 \
  --local-model-pool-gpus "0,1"
