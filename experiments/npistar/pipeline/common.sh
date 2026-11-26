# Sourced by every run.sh and job script of the pipeline.
set -euo pipefail
: "${NPISTAR_REPO:?source pipeline/env.sh first}" "${NPISTAR_WORK:?}" "${NPISTAR_PY_MAXI:?}" "${NPISTAR_PY_PREP:?}"
EXP=$NPISTAR_REPO/experiments/npistar
SCRIPTS=$NPISTAR_REPO/src/fairchem/core/scripts
W=$NPISTAR_WORK
export HF_HUB_OFFLINE=1  # UMA weights from the local cache
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
maxi() { "$NPISTAR_PY_MAXI" "$@"; }       # MIQA, UMA, ASE (fairchem installed)
prep() { "$NPISTAR_PY_PREP" -I "$@"; }    # RDKit, OpenMM/PDBFixer, gemmi, DSSP, analysis
# submit from $W so that the relative log paths (logs/...) of the job files land there
submit() { (cd "$W" && mkdir -p logs && sbatch --parsable --wait "$@"); }
