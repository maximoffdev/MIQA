#!/bin/bash
# MIQA (unconditioned charge model) on every prepared protein; 12 tasks, largest first,
# dealt round-robin; entries already done are skipped.
#SBATCH --job-name=npistar_protein_miqa
#SBATCH --cpus-per-task=32
#SBATCH --mem=480G
#SBATCH --time=08:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
P=$W/phase3
files=$(ls -S "$P"/prepared/*.pdb | awk -v s=$SLURM_ARRAY_TASK_ID -v n=12 '(NR-1)%n==s' \
  | while read -r f; do e=$(basename "$f" .pdb); [ -s "$P/contacts/$e.csv" ] || echo "$f"; done)
[ -z "$files" ] && exit 0
miqa -m fairchem.core.scripts.npistar_protein_contacts --prepared $files --out-dir "$P/contacts"
