#!/bin/bash
#SBATCH --job-name=e19-trees
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=logs/e19/slurm_trees_%A_%a.out
# E19: B with tree methods (logs/e19/PLAN_c_checks.md). 0-1 rubric, 2-3 Chen (E8), 4-5 IFEval pairwise (E9).
cd /scratch/haobin4/metaself; source infer/env_analysis.sh >/dev/null 2>&1
i=$SLURM_ARRAY_TASK_ID
export FIX=B B_METHOD=$([ $((i % 2)) = 0 ] && echo boosting || echo forest)
{
case $i in
  0|1) SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
  2|3) export SAMEPAIR_TAG=samepair3; python -W ignore -m analysis.samepair && python -W ignore -m analysis.published_gap pairwise ;;
  4|5) export SAMEPAIR_SOURCE=ifeval; python -W ignore -m analysis.samepair && python -W ignore -m analysis.published_gap pairwise ;;
esac
} > logs/e19/trees_$i.log 2>&1
