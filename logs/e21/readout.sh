#!/bin/bash
#SBATCH --job-name=e21-readout
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/e21/slurm_readout_%j.out
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
python -W ignore -m analysis.recovery_leak > logs/e21/readout.txt 2>&1
