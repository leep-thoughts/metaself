#!/bin/bash
# N1: one self-hosted rubric judge on pairwise IFEval (GPU). Submitted by infer/ifeval_pairwise_gpu_submit.sh.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/infer/env.sh"   # submit from the repo root
export HF_HUB_OFFLINE=1
nvidia-smi -L
python -m infer.ifeval_pairwise gpu-judge --model "$1" ${DIRECT:+--direct}
