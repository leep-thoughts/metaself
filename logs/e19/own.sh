#!/bin/bash
#SBATCH --job-name=e19-own
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/e19/slurm_own_%A_%a.out
# E19: own-answer values for A' and B, pairwise (rerun after a file-name bug in published_gap.py)
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
i=$SLURM_ARRAY_TASK_ID
export FIX=$([ $((i % 2)) = 0 ] && echo aprime || echo B)
if [ $i -lt 2 ]; then export SAMEPAIR_TAG=samepair3; else export SAMEPAIR_SOURCE=ifeval; fi
python -W ignore -m analysis.published_gap pairwise > logs/e19/own_$i.log 2>&1
