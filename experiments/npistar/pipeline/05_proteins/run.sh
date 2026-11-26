#!/bin/bash
# Fig. 8d-f, Supplementary Fig. S4: backbone contacts in sub-Angstrom protein structures.
source "$(dirname "$0")/../common.sh"
# 1. downloads: all X-ray entries <= 1.0 A (mmCIF + metadata) and the RCSB 30 % clusters
prep "$SCRIPTS/npistar_fetch_pdb.py" --max-resolution 1.0 --out "$W/pdb_subA"
curl -fsSL -o "$W/pdb_subA/clusters-by-entity-30.txt" \
  https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-30.txt
# 2. selection; the published set is data/proteins/protein_set.csv (the PDB and its
#    clusters change over time, so a new selection is compared, not used)
mkdir -p "$W/phase3"
prep "$SCRIPTS/npistar_select_proteins.py" --metadata "$W/pdb_subA/metadata.jsonl" \
  --clusters "$W/pdb_subA/clusters-by-entity-30.txt" --out "$W/phase3/selected.csv"
diff <(cut -d, -f1 "$EXP/data/proteins/protein_set.csv") <(cut -d, -f1 "$W/phase3/selected.csv") \
  || echo "note: today's selection differs from data/proteins/protein_set.csv"
# 3. preparation, MIQA, DSSP and B-factors, BMRB shifts
submit "$EXP/pipeline/05_proteins/prepare.sbatch"
submit "$EXP/pipeline/05_proteins/contacts.sbatch"
prep "$SCRIPTS/npistar_protein_annotations.py" --selected "$EXP/data/proteins/protein_set.csv" \
  --cif-dir "$W/pdb_subA/cif" --out "$W/phase3/annotations.csv"
prep "$SCRIPTS/npistar_fetch_bmrb.py" --metadata "$W/pdb_subA/metadata.jsonl" --out "$W/bmrb"
