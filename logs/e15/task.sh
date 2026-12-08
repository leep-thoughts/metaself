#!/bin/bash
#SBATCH --job-name=e15-detect
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/e15/slurm_%A_%a.out
# E15 (logs/e15/PLAN.md): 4 datasets x 5 forms x 4 sizes; array index -> (dataset, form, size)
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
DS=(e8 e9 rubric healthbench); FO=(uniform close wrong concentrated logodds); SZ=(0.02 0.05 0.1 0.2)
i=$SLURM_ARRAY_TASK_ID; d=${DS[$((i / 20))]}; f=${FO[$((i / 4 % 5))]}; s=${SZ[$((i % 4))]}
[ "$f" = uniform ] && [ "$s" = 0.1 ] && { echo "default: already done"; exit 0; }
export DETECT_FORM=$f DETECT_SIZE=$s
case $d in
  e8) SAMEPAIR_TAG=samepair3 python -W ignore -m analysis.samepair ;;
  e9) SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.samepair ;;
  rubric) SECOND_CLEAN=1 python -W ignore -m analysis.rubric_mixture ;;
  healthbench) RUBRIC_DATASET=healthbench python -W ignore -m analysis.rubric_mixture ;;
esac > logs/e15/${d}_${f}${s}.log 2>&1
