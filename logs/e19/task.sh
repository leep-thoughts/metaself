#!/bin/bash
#SBATCH --job-name=e19-fixes
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/e19/slurm_%A_%a.out
# E19 (logs/e19/PLAN.md): fix candidates. Array 0-8, see the plan's table.
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
i=$SLURM_ARRAY_TASK_ID
run() { echo "$(date +%T) $*"; env "$@"; }
case $i in
  0) FIX=aprime SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
  1) FIX=B      SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
  2|3) export FIX=$([ $i = 2 ] && echo aprime || echo B) SAMEPAIR_TAG=samepair3
       python -W ignore -m analysis.samepair && python -W ignore -m analysis.published_gap pairwise ;;
  4|5) export FIX=$([ $i = 4 ] && echo aprime || echo B) SAMEPAIR_SOURCE=ifeval
       python -W ignore -m analysis.samepair && python -W ignore -m analysis.published_gap pairwise ;;
  6) python -W ignore -m analysis.table_fill rubric ;;
  7) SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.table_fill pairwise ;;
  8) SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.table_fill pairwise ;;
esac > logs/e19/task_$i.log 2>&1
