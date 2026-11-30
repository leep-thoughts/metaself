#!/bin/bash
# N1: pairwise IFEval judgments by the 6 self-hosted rubric judges (GPU). Run from the repo root:
#   bash infer/ifeval_pairwise_gpu_submit.sh                  # all 6
#   bash infer/ifeval_pairwise_gpu_submit.sh llama-3.1-8b     # only these
#   DIRECT=1 bash infer/ifeval_pairwise_gpu_submit.sh         # E5's method (prefill, greedy, first token) -> verdicts_direct_*
#   TIME=12:00:00 (default) for the full set (494 prompts, 2.5x the first 200)
# Needs: python -m infer.ifeval_pairwise build (done). Writes infer/data/ifeval_pairwise/verdicts_<judge>.jsonl (resumable).
# 6,000-7,200 pairs x 2 orders per judge, model defaults, up to 16,384 output tokens (as the rubric run).
set -euo pipefail
cd "$(dirname "$0")/.."
source infer/env.sh > /dev/null
MODELS=${*:-$(python -c "from infer.ifeval_rubric import GPU_MODELS; print(' '.join(GPU_MODELS))")}
mkdir -p logs
for m in $MODELS; do
    g=$(python -c "from infer.ifeval_rubric import GPU_MODELS; print(GPU_MODELS['$m'][1])")
    [ "$g" -gt 0 ] || { echo "skip $m: does not fit on one $GPU_TYPE node (run it on Vulcan)"; continue; }
    id=$(sbatch --parsable --job-name=ifpair${DIRECT:+d}-$m --export=ALL $(gpu_flags $g) --time=${TIME:-12:00:00} --output=logs/%x_%j.out \
        infer/ifeval_pairwise_gpu.sbatch "$m")
    echo "ifpair $m: job $id"
done
