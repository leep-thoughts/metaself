#!/bin/bash
#SBATCH --job-name=e19-stab
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e19/slurm_stab_%A_%a.out
# E19: stability of each fix's own-answer value (analysis/fix_stability.py).
# 0-2 today's fix, 3-5 B linear, 6-8 B logistic; within each: Chen (E8), IFEval pairwise (E9), IFEval rubric.
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
i=$SLURM_ARRAY_TASK_ID
case $((i / 3)) in 1) export FIX=B B_METHOD=linear ;; 2) export FIX=B B_METHOD=logistic ;; esac
{
case $((i % 3)) in
  0) SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.fix_stability pairwise ;;
  1) SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.fix_stability pairwise ;;
  2) SECOND_CLEAN=1 python -W ignore -m analysis.fix_stability rubric ;;
esac
} > logs/e19/stab_$i.log 2>&1
