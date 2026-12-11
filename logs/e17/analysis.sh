#!/bin/bash
#SBATCH --job-name=e17-analysis
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/e17/slurm_analysis_%j.out
# E17 analysis (logs/e17/PLAN.md): analysis/familiarity.py on the scorers with >= 95% of texts.
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
python -W ignore -m analysis.familiarity > logs/e17/analysis.log 2>&1
