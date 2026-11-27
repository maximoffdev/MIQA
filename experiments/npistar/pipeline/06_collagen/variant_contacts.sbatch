#!/bin/bash
# MIQA on the 60 relaxed variants, 6 tasks.
#SBATCH --job-name=npistar_variant_miqa
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
P=$W/phase4
files=$(ls "$P"/variants/*.pdb | awk -v s=$SLURM_ARRAY_TASK_ID -v n=6 '(NR-1)%n==s')
[ -z "$files" ] && exit 0
miqa -m fairchem.core.scripts.npistar_protein_contacts --prepared $files --out-dir "$P/variant_contacts"
