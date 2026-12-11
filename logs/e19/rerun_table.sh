#!/bin/bash
#SBATCH --job-name=e19-table
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/e19/slurm3_%A_%a.out
# Rerun of table_fill after the empty-cell fix (corrected "table, as published"); after task2 (reads the tables).
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
case $SLURM_ARRAY_TASK_ID in
  0) python -W ignore -m analysis.table_fill rubric ;;
  1) SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.table_fill pairwise ;;
  2) SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.table_fill pairwise ;;
esac > logs/e19/rerun_table_$SLURM_ARRAY_TASK_ID.log 2>&1
