#!/bin/bash
# SI Table 1 and SI Fig. 20: MIQA vs DFT-IQA on held-out carbonyl contacts.
source "$(dirname "$0")/../common.sh"
submit "$EXP/pipeline/01_validation/contact_validation.sbatch"
prep "$EXP/pipeline/01_validation/merge_validation.py"
submit "$EXP/pipeline/01_validation/split_check.sbatch"
prep "$EXP/pipeline/01_validation/table1_validation.py"
