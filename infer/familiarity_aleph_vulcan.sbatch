#!/bin/bash
# E17 (logs/e17/PLAN.md), Aleph part: the 8 Aleph judges score the IFEval answers (E9's 494 prompts x 14 models)
# as raw text (completions, echo + log-probabilities). CPU job (HTTP calls only). Resumable: resubmit to continue.
#   sbatch infer/familiarity_aleph_vulcan.sbatch
#SBATCH --job-name=fam-aleph
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/e17/%x_%j.out

set -uo pipefail
source "${SLURM_SUBMIT_DIR:-.}/infer/env.sh"   # submit from the repo root
require_vulcan
set -a; source ~/.aleph_tyk.env; set +a
MODELS=$(python -c "from infer.ifeval_rubric import ALEPH; print(' '.join(ALEPH))")
for m in $MODELS; do
    python -m infer.familiarity score --backend aleph --model "$m" --judge "$m" --sets ifeval --workers 4 \
        > "logs/e17/aleph_$m.log" 2>&1 &
done
wait
echo "done $(date +%T)"; tail -qn1 logs/e17/aleph_*.log
