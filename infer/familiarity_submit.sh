#!/bin/bash
# E17 (logs/e17/PLAN.md), GPU part: the 11 open judges score Chen's answers (E8) and the IFEval answers (E9)
# as raw text (infer/familiarity.py). YOU SUBMIT (GPU). From the repo root:
#   python -m infer.familiarity build          # CPU, done once -> infer/data/familiarity_items.jsonl
#   bash infer/familiarity_submit.sh            # all 11 judges
#   bash infer/familiarity_submit.sh qwen-2.5-7b gemma-2-9b    # only these
# Writes infer/data/familiarity_<judge>.jsonl (resumable: resubmit to continue).
# Size: 36,964 texts per judge, prompt scoring only (1 output token).
set -euo pipefail
cd "$(dirname "$0")/.."
source infer/env.sh > /dev/null
[ -f infer/data/familiarity_items.jsonl ] || { echo "run: python -m infer.familiarity build"; exit 1; }
TIME=${TIME:-03:00:00}
JUDGES=${*:-$(python -c "from infer.yang_data import JUDGES; print(' '.join(JUDGES))")}
for j in $JUDGES; do
    read -r repo gpus < <(python -c "from infer.yang_data import JUDGES; r, g = JUDGES['$j']; print(r, g)")
    [ "$gpus" -gt 0 ] || { echo "skip $j: does not fit on one $GPU_TYPE node (run it on Vulcan)"; continue; }
    id=$(sbatch --parsable --job-name=fam-$j $(gpu_flags $gpus) --time=$TIME \
        infer/familiarity.sbatch --model "$repo" --judge "$j" --backend vllm --tensor-parallel "$gpus")
    echo "familiarity $j: job $id"
done
