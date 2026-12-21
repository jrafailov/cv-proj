#!/usr/bin/env bash
# GPU + CPU cost table on HPC. Pin the GPU type so every run uses the same card.
#   sbatch --account=<torch_pr_...> scripts/cost.sbatch
#   sbatch --account=<torch_pr_...> --gres=gpu:h100:1 scripts/cost.sbatch
# Torch needs an HPC project account (projects.hpc.nyu.edu); list yours with
#   sacctmgr -nP show assoc user=$USER format=account
# Check which GPU types exist with: sinfo -o "%P %G" | sort -u
#SBATCH --job-name=aigi-cost
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=cost-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

export PATH="$HOME/.local/bin:$PATH"
# Keep uv's cache off /home, which has a 30k-file quota on Torch.
export UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH:-$HOME}/.uv-cache}"

nvidia-smi --query-gpu=name,driver_version --format=csv
uv sync -q
uv run python -m aigi.cost --out docs/results/cost
