#!/bin/bash
# Fig. 8b, Supplementary Fig. S2: MIQA vs NBO n->pi* energies of the Bartlett et al. 2013
# fragments, NBO at the MIQA level of theory (M06-2X/jun-cc-pVDZ).
source "$(dirname "$0")/../common.sh"
P=$EXP/pipeline/02_nbo_calibration
# In the repository: data/nbo/bartlett2013_geometry.csv (fragment list, from the SI .xls:
# extract_bartlett_geometry.py) and data/nbo/m062x_inputs/*.gjf (from the SI Gaussian
# inputs: prepare_nbo_inputs.py). Run each input with Gaussian 16 (g16 < name.gjf >
# name.log) in $W/nbo_m062x/gaussian/, then:
prep "$P/extract_nbo_e2.py"
submit "$P/bartlett_contacts.sbatch"
prep "$P/nbo_vs_miqa.py"
