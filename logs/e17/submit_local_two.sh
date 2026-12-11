#!/bin/bash
# E17: score gemma-4-26b-a4b and qwen35-122b on Vulcan GPUs with vLLM (Aleph stalled for these two, 10 Dec).
# YOU SUBMIT (GPU), from the repo root, after the download job (hf-download) has finished:
#   bash logs/e17/submit_local_two.sh                    # both
#   bash logs/e17/submit_local_two.sh gemma-4-26b-a4b    # only this one
# Checkpoints: google/gemma-4-26B-A4B-it (bf16, 52 GB, 2 GPUs); Qwen/Qwen3.5-122B-A10B-FP8 (127 GB, 4 GPUs).
# Same raw format as every other judge (item, then answer; no chat template), IFEval set only (6,916 texts).
# Not needed in the end (11 Dec): Aleph finished both judges. gemma failed at load (vLLM 0.25 vs the installed
# transformers: Gemma 4 per-layer head_dim); qwen cancelled before it ran.
# Outputs go to infer/data/familiarity_local/, apart from the partial Aleph files; the overlap checks Aleph
# against local scoring before the local files replace them.
set -euo pipefail
cd "$(dirname "$0")/../.."
source infer/env.sh > /dev/null
mkdir -p infer/data/familiarity_local
sub() {   # judge repo gpus
    id=$(sbatch --parsable --job-name=fam-$1 $(gpu_flags $3) --time=${TIME:-08:00:00} \
        infer/familiarity.sbatch --model "$2" --judge "$1" --backend vllm --tensor-parallel "$3" --sets ifeval \
        --output infer/data/familiarity_local/familiarity_$1.jsonl)
    echo "familiarity $1: job $id"
}
want=${1:-all}
if [ "$want" = all ] || [ "$want" = gemma-4-26b-a4b ]; then sub gemma-4-26b-a4b google/gemma-4-26B-A4B-it 2; fi
if [ "$want" = all ] || [ "$want" = qwen35-122b ]; then sub qwen35-122b Qwen/Qwen3.5-122B-A10B-FP8 4; fi
