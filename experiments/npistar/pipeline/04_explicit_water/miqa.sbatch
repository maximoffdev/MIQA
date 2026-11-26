#!/bin/bash
# MIQA (unconditioned charge model), 8 shards.
# MODE=gas: the gas-phase minima (control); solvated / stripped: droplet snapshots
# with / without their water.
#SBATCH --job-name=npistar_water_miqa
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
: "${MODE:?}"
S=$W/phase2_solv
mkdir -p "$S/miqa"
info="--info-columns start_isomer start_pucker omega time_fs n_waters"
case $MODE in
  gas) files=$(ls "$W"/phase2/minima/*.extxyz "$W"/phase2b/minima/*.extxyz | awk -v s=$SLURM_ARRAY_TASK_ID 'NR%8==s'); flags="" ;;
  solvated) files=$(ls "$S"/md/*.extxyz | awk -v s=$SLURM_ARRAY_TASK_ID 'NR%8==s'); flags="--solvated $info" ;;
  stripped) files=$(ls "$S"/md/*.extxyz | awk -v s=$SLURM_ARRAY_TASK_ID 'NR%8==s'); flags="--strip-solvent $info" ;;
  *) echo "unknown MODE=$MODE" >&2; exit 1 ;;
esac
maxi -m fairchem.core.scripts.npistar_minima_contacts --minima $files \
  --charge-model unconditioned --device cpu $flags --out "$S/miqa/${MODE}_part${SLURM_ARRAY_TASK_ID}.csv"
