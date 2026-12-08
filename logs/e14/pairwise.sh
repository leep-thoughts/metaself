#!/bin/bash
#SBATCH --job-name=e14-gap
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/e14/slurm_%A_%a.out
# E14 (logs/e14/PLAN.md), pairwise part: 0 = E8 (samepair3), 1 = E9 (IFEval)
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.published_gap pairwise > logs/e14/pairwise_e8.log 2>&1
else
  SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.published_gap pairwise > logs/e14/pairwise_e9.log 2>&1
fi
