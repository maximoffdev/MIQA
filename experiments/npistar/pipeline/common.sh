# Sourced by every run.sh and job script of the pipeline.
set -euo pipefail
: "${NPISTAR_REPO:?source pipeline/env.sh first}" "${NPISTAR_WORK:?}" "${NPISTAR_PY_MIQA:?}" "${NPISTAR_PY_PREP:?}" "${MIQA_CHECKPOINT_DIR:?}"
export MIQA_CHECKPOINT_DIR
EXP=$NPISTAR_REPO/experiments/npistar
SCRIPTS=$NPISTAR_REPO/src/fairchem/core/scripts
W=$NPISTAR_WORK
export HF_HUB_OFFLINE=1  # UMA weights from the local cache
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
miqa() { "$NPISTAR_PY_MIQA" "$@"; }       # MIQA, UMA, ASE (fairchem installed)
# RDKit, OpenMM/PDBFixer, gemmi, DSSP (mkdssp from the same environment), analysis
prep() { PATH="$(dirname "$NPISTAR_PY_PREP"):$PATH" "$NPISTAR_PY_PREP" -I "$@"; }
# submit from $W so that the relative log paths (logs/...) of the job files land there
submit() { (cd "$W" && mkdir -p logs && sbatch --parsable --wait "$@"); }
