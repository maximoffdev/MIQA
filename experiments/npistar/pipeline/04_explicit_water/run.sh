#!/bin/bash
# Explicit water (Supplementary Information): UMA MD droplets of the model compounds.
# Needs the minima of 03_model_compounds.
source "$(dirname "$0")/../common.sh"
mkdir -p "$W/phase2_solv"
miqa "$EXP/pipeline/04_explicit_water/list_states.py" "$W/phase2/minima" "$W/phase2b/minima" > "$W/phase2_solv/states.txt"
n=$(wc -l < "$W/phase2_solv/states.txt")
submit --array=0-$((n - 1)) "$EXP/pipeline/04_explicit_water/md.sbatch"
for mode in gas solvated stripped; do
  MODE=$mode submit --export=ALL "$EXP/pipeline/04_explicit_water/miqa.sbatch"
done
