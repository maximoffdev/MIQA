#!/bin/bash
# MIQA vs DFT-IQA on carbonyl O...C pairs: test split (36 shards) and 5smallPeptides
# (4 shards), both charge models. Tasks 0-35 / 36-71 test, 72-75 / 76-79 peptides.
#SBATCH --job-name=npistar_validation
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-79
#SBATCH --output=logs/%x_%A_%a.out
source "$NPISTAR_REPO/experiments/npistar/pipeline/common.sh"
: "${NPISTAR_IQA_DATA:?}"
TEST=$NPISTAR_IQA_DATA/sumformulasplit/test
PEP=$NPISTAR_IQA_DATA/HCNOSPClF_combined_datasets_filtered0.001/test/5smallPeptides
OUT=$W/results/contact_validation
mkdir -p "$OUT"
t=$SLURM_ARRAY_TASK_ID
if   [ $t -lt 36 ]; then cm=conditioned;   set=test;     dir=$TEST; s=$t;        n=36; extra=--only-carbonyl-pairs
elif [ $t -lt 72 ]; then cm=unconditioned; set=test;     dir=$TEST; s=$((t-36)); n=36; extra=--only-carbonyl-pairs
elif [ $t -lt 76 ]; then cm=conditioned;   set=peptides; dir=$PEP;  s=$((t-72)); n=4;  extra=
else                     cm=unconditioned; set=peptides; dir=$PEP;  s=$((t-76)); n=4;  extra=
fi
miqa -m fairchem.core.scripts.npistar_contact_validation --pkl-dirs "$dir" --charge-model $cm $extra \
  --shard $s --num-shards $n --device cpu \
  --out "$OUT/${set}_${cm}_shard${s}.csv" --summary "$OUT/${set}_${cm}_shard${s}_summary.csv"
