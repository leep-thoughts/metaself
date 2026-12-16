#!/bin/bash
#SBATCH --job-name=e25-scale
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/e25/slurm_%A_%a.out
# E25: judge rankings under three scales (logs/e25/scale_rank.py). 0 = Chen (E8), 1 = IFEval pairwise (E9),
# 2 = IFEval rubric, 3 = HealthBench rubric. CPU only.
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
case $SLURM_ARRAY_TASK_ID in
  0) SAMEPAIR_TAG=samepair3 python -W ignore logs/e25/scale_rank.py pairwise > logs/e25/chen.txt 2>&1 ;;
  1) SAMEPAIR_SOURCE=ifeval python -W ignore logs/e25/scale_rank.py pairwise > logs/e25/ifeval_pairwise.txt 2>&1 ;;
  2) python -W ignore logs/e25/scale_rank.py rubric > logs/e25/rubric_ifeval.txt 2>&1 ;;
  3) RUBRIC_DATASET=healthbench python -W ignore logs/e25/scale_rank.py rubric > logs/e25/rubric_healthbench.txt 2>&1 ;;
esac
