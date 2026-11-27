#!/bin/bash
# UMA MD of one (compound, isomer, pucker) state in a TIP3P droplet per task
# (lines of $W/phase2_solv/states.txt from list_states.py).
#SBATCH --job-name=npistar_md
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
read -r minima state < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$W/phase2_solv/states.txt")
miqa -m fairchem.core.scripts.npistar_solvated_md --minima "$minima" --states "$state" \
  --water-box "$EXP/data/water/water_box_tip3p.pdb" --out "$W/phase2_solv/md" --merge-mole \
  --shell 6.0 --relax-steps 100 --equil-steps 400 --prod-steps 600 --sample-every 100
