#!/bin/bash
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
D=(0.02 0.03 0.04 0.05 0.06 0.08 0.10 0.12 0.15); H=(0 1 full)
i=$SLURM_ARRAY_TASK_ID; ds=$([ $i -lt 27 ] && echo ifeval || echo healthbench); i=$((i % 27))
d=${D[$((i % 9))]}; h=${H[$((i / 9))]}
export RUBRIC_DATASET=$ds MIX_DELTA=$d
[ $ds = ifeval ] && export SECOND_CLEAN=1
[ "$h" != full ] && export MIX_HALF=$h
[ "$h" = full ] && [ "$d" = 0.04 ] && { echo "full 0.04 already done"; exit 0; }
python -W ignore -m analysis.rubric_mixture > logs/delta_sweep_rubric/${ds}_d${d}_h${h}.log 2>&1
