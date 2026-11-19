#!/usr/bin/env bash
# GPU + CPU cost table on HPC. Pin the GPU type so every run uses the same card.
#   sbatch scripts/cost.sbatch                 # default GPU type below
#   sbatch --gres=gpu:a100:1 scripts/cost.sbatch
# Check which GPU types exist with: sinfo -o "%P %G" | sort -u
#SBATCH --job-name=aigi-cost
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/cost-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

nvidia-smi --query-gpu=name,driver_version --format=csv
uv sync -q
uv run python -m aigi.cost --out results
