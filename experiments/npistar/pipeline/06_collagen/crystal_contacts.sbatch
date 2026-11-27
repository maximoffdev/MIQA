#!/bin/bash
# MIQA on the prepared collagen and thioredoxin crystal structures, 4 tasks.
#SBATCH --job-name=npistar_crystal_miqa
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
P=$W/phase4
files=$(ls -S "$P"/prepared/*.pdb | awk -v s=$SLURM_ARRAY_TASK_ID -v n=4 '(NR-1)%n==s')
miqa -m fairchem.core.scripts.npistar_protein_contacts --prepared $files --out-dir "$P/crystal_contacts"
