#!/bin/bash
# Collagen and fluoroprolines (Supplementary Fig. S5). Needs the minima of
# 03_model_compounds for the free-residue pucker preferences.
source "$(dirname "$0")/../common.sh"
P=$W/phase4
mkdir -p "$P"
# 1. crystal structures of data/collagen/structures.csv (kind = crystal)
ids=$(awk -F, 'NR > 1 && $2 == "crystal" {print $1}' "$EXP/data/collagen/structures.csv")
prep "$SCRIPTS/npistar_fetch_pdb.py" --ids $ids --out "$W/pdb_phase4"
prep "$SCRIPTS/npistar_prepare_proteins.py" --cif $(for e in $ids; do echo "$W/pdb_phase4/cif/$e.cif.gz"; done) \
  --out "$P/prepared_pro"
miqa -m fairchem.core.scripts.npistar_restore_substituents --prepared "$P"/prepared_pro/*.pdb --out-dir "$P/prepared"
submit "$EXP/pipeline/06_collagen/crystal_contacts.sbatch"
# 2. designed variants on the 3B0S helix, and their MIQA
submit "$EXP/pipeline/06_collagen/variants.sbatch"
submit "$EXP/pipeline/06_collagen/variant_contacts.sbatch"
# 3. free (4R)-chloroproline monomer for the pucker preference (the other residues are in 03)
prep "$SCRIPTS/npistar_build_conformers.py" --molecules "$EXP/data/collagen/clp_monomer.csv" --out "$P/monomers/start"
ls "$P"/monomers/start/*.extxyz > "$P/monomers/start_list.txt"
SET=phase4/monomers submit --export=ALL --array=0-0 "$EXP/pipeline/03_model_compounds/optimize.sbatch"
