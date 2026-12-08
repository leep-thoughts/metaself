#!/bin/bash
#SBATCH --job-name=e18-sim
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/e18/slurm_%A_%a.out
# E18 (logs/e18/PLAN.md): 2 datasets x 6 simulated judges
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
DS=(e8 rubric); SIMS=(a-e0.1 a-e0.25 b-shared-t0.5 b-shared-t1 b-own-t0.5 b-own-t1)
i=$SLURM_ARRAY_TASK_ID; d=${DS[$((i / 6))]}; export SIM_JUDGE=${SIMS[$((i % 6))]}
case $d in
  e8) SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.samepair ;;
  rubric) SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
esac > logs/e18/${d}_${SIM_JUDGE}.log 2>&1
