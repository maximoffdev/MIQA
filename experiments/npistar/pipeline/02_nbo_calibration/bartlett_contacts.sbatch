#!/bin/bash
# MIQA on the Bartlett 2013 fragments, both charge models (task 0: unconditioned, 1: conditioned)
#SBATCH --job-name=npistar_bartlett
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
cms=(unconditioned conditioned); cm=${cms[$SLURM_ARRAY_TASK_ID]}
mkdir -p "$W/results/bartlett"
# 1w6s_356_386 contains an element outside the model's set and is a doublet
maxi -m fairchem.core.scripts.npistar_predict_contacts \
  --xyz-dir "$EXP/data/nbo/bartlett2013_fragments" --exclude 1w6s_356_386 \
  --charge-model $cm --device cpu --out "$W/results/bartlett/contacts_${cm}.csv"
