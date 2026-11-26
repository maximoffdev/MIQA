#!/bin/bash
# Protonate and prepare every protein of data/proteins/protein_set.csv (prep environment).
#SBATCH --job-name=npistar_prepare
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
P=$W/phase3
mkdir -p "$P"
: > "$P/prepare_failed.txt"
for e in $(tail -n +2 "$EXP/data/proteins/protein_set.csv" | cut -d, -f1); do
  prep "$SCRIPTS/npistar_prepare_proteins.py" --cif "$W/pdb_subA/cif/$e.cif.gz" --out "$P/prepared" \
    || echo "$e" >> "$P/prepare_failed.txt"
done
echo "failed: $(wc -l < "$P/prepare_failed.txt")"
