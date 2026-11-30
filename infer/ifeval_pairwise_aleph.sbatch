#!/bin/bash
# N1: pairwise IFEval judgments by the 8 Aleph rubric judges (CPU job: HTTP calls only).
# Needs: python -m infer.ifeval_pairwise build. Resumable: resubmit to continue.
#   sbatch infer/ifeval_pairwise_aleph.sbatch
#SBATCH --job-name=ifpair-aleph
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%j.out

set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/infer/env.sh"   # submit from the repo root
require_vulcan
set -a; source ~/.aleph_tyk.env; set +a
MODELS=$(python -c "from infer.ifeval_rubric import ALEPH; print(' '.join(ALEPH))")
mkdir -p logs/ifeval_pairwise
for m in $MODELS; do
    python -m infer.ifeval_pairwise judge --model "$m" --workers 8 > "logs/ifeval_pairwise/judge_$m.log" 2>&1 &
done
wait
echo "judging done $(date +%T)"; tail -qn1 logs/ifeval_pairwise/judge_*.log
