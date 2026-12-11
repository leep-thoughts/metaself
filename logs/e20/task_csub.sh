#!/bin/bash
#SBATCH --job-name=e20-csub
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e20/slurm_csub_%A_%a.out
# E20: C refitted on 20 random 75% subsets of the models. 0 rubric, 1 Chen (E8), 2 IFEval pairwise (E9).
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
i=$SLURM_ARRAY_TASK_ID
{
case $i in
  0) python -W ignore -m analysis.c_subsets rubric ;;
  1) SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.c_subsets pairwise ;;
  2) SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.c_subsets pairwise ;;
esac
} > logs/e20/csub_$i.log 2>&1
