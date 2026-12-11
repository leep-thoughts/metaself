#!/bin/bash
#SBATCH --job-name=e20-runs
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e20/slurm_runs_%A_%a.out
# E20 inputs (logs/e20/PLAN.md). 0-7: IFEval pairwise (E9) at other band widths (as E12 did for Chen and rubric).
# 8-16: B (linear) at bands 0.06, 0.1, 0.15 for Chen (E8), IFEval pairwise (E9), IFEval rubric.
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
i=$SLURM_ARRAY_TASK_ID
D=(0.02 0.03 0.05 0.06 0.08 0.1 0.12 0.15)
BD=(0.06 0.1 0.15)
{
if [ $i -lt 8 ]; then
  SAMEPAIR_SOURCE=ifeval SAMEPAIR_DELTA=${D[$i]} python -W ignore -m analysis.samepair
else
  j=$((i - 8)); d=${BD[$((j % 3))]}; export FIX=B
  case $((j / 3)) in
    0) SAMEPAIR_TAG=samepair3 SAMEPAIR_DELTA=$d python -W ignore -m analysis.samepair ;;
    1) SAMEPAIR_SOURCE=ifeval SAMEPAIR_DELTA=$d python -W ignore -m analysis.samepair ;;
    2) SECOND_CLEAN=1 MIX_DELTA=$d python -W ignore -m analysis.rubric_mixture ;;
  esac
fi
} > logs/e20/runs_$i.log 2>&1
