#!/bin/bash
# Fig. 8c, Table 2, Supplementary Fig. S1: model compounds vs measured K_trans/cis.
# Compute part; the analysis (trans_minus_cis_*.py, dependent_correlations.py) runs in
# ../run_analysis.sh because dependent_correlations.py also needs 04_explicit_water.
source "$(dirname "$0")/../common.sh"
for set in phase2:molecules.csv phase2b:pandey_models.csv; do
  dir=${set%%:*}; csv=${set#*:}
  prep "$SCRIPTS/npistar_build_conformers.py" --molecules "$EXP/data/model_compounds/$csv" --out "$W/$dir/start"
  ls "$W/$dir"/start/*.extxyz > "$W/$dir/start_list.txt"
  n=$(wc -l < "$W/$dir/start_list.txt")
  SET=$dir submit --export=ALL --array=0-$((n - 1)) "$EXP/pipeline/03_model_compounds/optimize.sbatch"
  SET=$dir submit --export=ALL "$EXP/pipeline/03_model_compounds/miqa.sbatch"
done
