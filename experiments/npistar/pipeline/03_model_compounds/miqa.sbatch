#!/bin/bash
# MIQA (total-charge-conditioned charge model) on all minima of SET, 4 shards.
#SBATCH --job-name=npistar_miqa
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
: "${SET:?}"
files=$(ls "$W/$SET"/minima/*.extxyz | awk -v s=$SLURM_ARRAY_TASK_ID 'NR%4==s')
mkdir -p "$W/$SET/miqa_units"
maxi -m fairchem.core.scripts.npistar_minima_contacts --minima $files --charge-model conditioned \
  --device cpu --out "$W/$SET/miqa_units/contacts_part${SLURM_ARRAY_TASK_ID}.csv"
