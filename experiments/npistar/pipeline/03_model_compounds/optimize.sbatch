#!/bin/bash
# UMA optimization of the starting conformers of one compound per task.
# SET=phase2 (esters, (thio)amides, acids/carboxylates) or phase2b (Pandey prolines)
#SBATCH --job-name=npistar_optimize
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
: "${SET:?}"
f=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$W/$SET/start_list.txt")
miqa -m fairchem.core.scripts.npistar_optimize_conformers --start "$f" --out "$W/$SET/minima" --device cpu
