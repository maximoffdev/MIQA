#!/bin/bash
#SBATCH --job-name=npistar_splitcheck
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
miqa "$EXP/pipeline/01_validation/check_split_leakage.py" "$SLURM_CPUS_PER_TASK"
