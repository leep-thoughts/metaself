#!/bin/bash
#SBATCH --job-name=e21-leak
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e21/slurm_%A_%a.out
# E21 (logs/e21/PLAN.md): every fix rerun with favour spread to familiar models (analysis/leak.py).
# 0-6 LEAK=0.025, 7-13 LEAK=0.05. Within: rubric today, rubric B, rubric table (C), Chen today + table, Chen B,
# IFEval pairwise today + table, IFEval pairwise B.
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
i=$SLURM_ARRAY_TASK_ID
export LEAK=$([ $i -lt 7 ] && echo 0.025 || echo 0.05)
{
case $((i % 7)) in
  0) SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
  1) FIX=B SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
  2) python -W ignore -m analysis.table_fill rubric ;;
  3) export SAMEPAIR_TAG=samepair3; python -W ignore -m analysis.samepair && python -W ignore -m analysis.table_fill pairwise ;;
  4) FIX=B SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.samepair ;;
  5) export SAMEPAIR_SOURCE=ifeval; python -W ignore -m analysis.samepair && python -W ignore -m analysis.table_fill pairwise ;;
  6) FIX=B SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.samepair ;;
esac
} > logs/e21/task_$i.log 2>&1
