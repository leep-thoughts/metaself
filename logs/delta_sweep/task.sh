#!/bin/bash
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
D=(0.02 0.03 0.04 0.05 0.06 0.08 0.10 0.12 0.15); H=(0 1 full)
d=${D[$((SLURM_ARRAY_TASK_ID % 9))]}; h=${H[$((SLURM_ARRAY_TASK_ID / 9))]}
export SAMEPAIR_TAG=samepair3 SAMEPAIR_DELTA=$d
[ "$h" != full ] && export SAMEPAIR_HALF=$h
[ "$h" = full ] && [ "$d" = 0.04 ] && { echo "full 0.04 already done"; exit 0; }
python -W ignore -m analysis.samepair > logs/delta_sweep/d${d}_h${h}.log 2>&1
