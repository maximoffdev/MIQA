#!/bin/bash
# One task per (variant, Xaa pucker, Yaa pucker): 15 variants (data/collagen/variants.txt)
# x 4 pucker combinations, built on the 3B0S helix and relaxed with UMA.
#SBATCH --job-name=npistar_variants
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --array=0-59
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
P=$W/phase4
mapfile -t variants < "$EXP/data/collagen/variants.txt"
t=$SLURM_ARRAY_TASK_ID
variant=${variants[$((t / 4))]}
puckers=(endo endo endo exo exo endo exo exo)
miqa -m fairchem.core.scripts.npistar_collagen_variants --template "$P/prepared/3B0S.pdb" \
  --chains A B C --variant "$variant" --x-pucker ${puckers[$((2 * (t % 4)))]} \
  --y-pucker ${puckers[$((2 * (t % 4) + 1))]} --out-dir "$P/variants" --merge-mole
