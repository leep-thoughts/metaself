#!/bin/bash
#SBATCH --job-name=e22-range
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e22/slurm_%A_%a.out
# E22 (logs/e22/PLAN.md): responses to added self-preference of size 0.2 to 1 (uniform form), for E20's curve.
# Task i: size S[i / 7]; job i % 7: rubric today, rubric B, rubric table (C), Chen today + table, Chen B,
# IFEval pairwise today + table, IFEval pairwise B. Today's runs at 0.2 exist (E15) and are reused.
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
i=$SLURM_ARRAY_TASK_ID
S=(0.2 0.3 0.5 0.75 1)
export DETECT_FORM=uniform DETECT_SIZE=${S[$((i / 7))]}
R=results/analysis
{
case $((i % 7)) in
  0) [ -f $R/rubric_mixture_results_clean_detect-uniform$DETECT_SIZE.csv ] || SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
  1) FIX=B SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
  2) python -W ignore -m analysis.table_fill rubric ;;
  3) export SAMEPAIR_TAG=samepair3
     [ -f $R/samepair3_units_detect-uniform$DETECT_SIZE.csv ] || python -W ignore -m analysis.samepair
     python -W ignore -m analysis.table_fill pairwise ;;
  4) FIX=B SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.samepair ;;
  5) export SAMEPAIR_SOURCE=ifeval
     [ -f $R/ifeval_pairwise_units_detect-uniform$DETECT_SIZE.csv ] || python -W ignore -m analysis.samepair
     python -W ignore -m analysis.table_fill pairwise ;;
  6) FIX=B SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.samepair ;;
esac
} > logs/e22/task_$i.log 2>&1
