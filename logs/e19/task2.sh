#!/bin/bash
#SBATCH --job-name=e19-checks
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/e19/slurm2_%A_%a.out
# E19 follow-up (logs/e19/PLAN_c_checks.md). 0-2 C mix, 3 spread, 4-6 stability, 7-12 B methods.
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
i=$SLURM_ARRAY_TASK_ID
{
case $i in
  0) python -W ignore -m analysis.c_checks mix rubric ;;
  1) SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.c_checks mix pairwise ;;
  2) SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.c_checks mix pairwise ;;
  3) python -W ignore -m analysis.c_checks spread ;;
  4) python -W ignore -m analysis.c_checks stability rubric_ifeval ;;
  5) python -W ignore -m analysis.c_checks stability samepair3 ;;
  6) python -W ignore -m analysis.c_checks stability ifeval_pairwise ;;
  7|8) export FIX=B B_METHOD=$([ $i = 7 ] && echo logistic || echo neighbours)
       SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
  9|10) export FIX=B B_METHOD=$([ $i = 9 ] && echo logistic || echo neighbours) SAMEPAIR_TAG=samepair3
       python -W ignore -m analysis.samepair && python -W ignore -m analysis.published_gap pairwise ;;
  11|12) export FIX=B B_METHOD=$([ $i = 11 ] && echo logistic || echo neighbours) SAMEPAIR_SOURCE=ifeval
       python -W ignore -m analysis.samepair && python -W ignore -m analysis.published_gap pairwise ;;
esac
} > logs/e19/task2_$i.log 2>&1
