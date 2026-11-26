#!/bin/bash
# Fig. 8b, Supplementary Fig. S2: MIQA vs NBO n->pi* energies (Bartlett et al. 2013).
source "$(dirname "$0")/../common.sh"
# data/nbo/bartlett2013_nbo.csv is in the repository; to re-extract it from the SI .xls:
#   prep "$EXP/pipeline/02_nbo_calibration/extract_bartlett_nbo.py"
submit "$EXP/pipeline/02_nbo_calibration/bartlett_contacts.sbatch"
prep "$EXP/pipeline/02_nbo_calibration/nbo_vs_miqa.py"
