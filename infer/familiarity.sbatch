#!/bin/bash
# E17 scoring on GPU (vLLM). Arguments pass to `python -m infer.familiarity score`. Use infer/familiarity_submit.sh.
#SBATCH --job-name=familiarity
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/e17/%x_%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/infer/env.sh"   # submit from the repo root
export HF_HUB_OFFLINE=1
nvidia-smi -L
python -m infer.familiarity score "$@"
