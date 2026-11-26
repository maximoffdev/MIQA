#!/bin/bash
# All analysis steps, from the intermediates under $NPISTAR_WORK to results/ (minutes, CPU).
# Order matters: the difference tests (03) also use the explicit-water table (04).
source "$(dirname "$0")/common.sh"
P=$EXP/pipeline
prep "$P/01_validation/merge_validation.py"
prep "$P/01_validation/table1_validation.py"
prep "$P/02_nbo_calibration/nbo_vs_miqa.py"
prep "$P/03_model_compounds/trans_minus_cis_esters_amides.py"
prep "$P/03_model_compounds/trans_minus_cis_pandey.py"
prep "$P/04_explicit_water/explicit_water.py"
prep "$P/03_model_compounds/dependent_correlations.py"
prep "$P/05_proteins/proteins.py"
prep "$P/05_proteins/bmrb_shifts.py"
prep "$P/06_collagen/collagen.py"
miqa "$EXP/figures/export_structures.py"
"$EXP/figures/run.sh"
