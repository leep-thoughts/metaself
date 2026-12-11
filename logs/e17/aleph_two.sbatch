#!/bin/bash
#SBATCH --job-name=fam-aleph2
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e17/%x_%j.out
# E17: retry the texts Aleph left unscored for gemma-4-26b-a4b and qwen35-122b (resumable, CPU, HTTP only).
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/infer/env.sh"
require_vulcan
set -a; source ~/.aleph_tyk.env; set +a
for m in gemma-4-26b-a4b qwen35-122b; do
    python -m infer.familiarity score --backend aleph --model "$m" --judge "$m" --sets ifeval --workers 4 \
        > "logs/e17/aleph2_$m.log" 2>&1 &
done
wait
