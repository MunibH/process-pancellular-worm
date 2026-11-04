#!/bin/bash
# =============================================================================
# Slurm job for run_spatiotemporal.py (2-D time × A-P coupling of the g5HT kymograph to locomotion).
#
# Submitted by batch/launch_spatiotemporal_slurm.py:
#   STAGE=worm:     array job, one task per worm (line SLURM_ARRAY_TASK_ID+1 of MANIFEST): --stage features, then
#                   --stage encode (per-bin encoders, joblib over bins)
#   STAGE=features: array job, features only
#   STAGE=decode:   single job (afterok on the array): nested decoding over feature sets, hazard model, tuning
#   STAGE=encode_level / decode_level: the K_fluc-vs-level comparison (array of per-bin encoders of the level
#                   kymograph, then one decoding job); launcher flag --level
# CPU-only. Extra arguments are forwarded to run_spatiotemporal.py.
# =============================================================================
#SBATCH --job-name=g5ht_spatiotemporal
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --output=batch/logs/%x_%A_%a.out
#SBATCH --error=batch/logs/%x_%A_%a.err

set -euo pipefail

: "${STAGE:?STAGE not set (worm | features | decode | encode_level | decode_level)}"
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"

cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
# joblib runs one bin / (set, target) per process: keep BLAS single-threaded
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "-------------------------------------------------------------------------------"
echo "host          = $(hostname)"
echo "stage         = $STAGE"
echo "array task    = ${SLURM_ARRAY_TASK_ID:-NA} of job ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-NA}}"
echo "cpus/task     = ${SLURM_CPUS_PER_TASK:-NA}   mem = ${SLURM_MEM_PER_NODE:-NA}M"
echo "args          = $*"
echo "time          = $(date)"
echo "-------------------------------------------------------------------------------"

TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"
if [ "$STAGE" = decode ] || [ "$STAGE" = decode_level ]; then
    $TIME uv run --no-sync python -u run_spatiotemporal.py --stage "$STAGE" --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
elif [ "$STAGE" = encode_level ]; then
    : "${MANIFEST:?MANIFEST not set (worm names, one per line)}"
    WORM=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
    $TIME uv run --no-sync python -u run_spatiotemporal.py --stage encode_level --worm "$WORM" --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
else
    : "${MANIFEST:?MANIFEST not set (worm names, one per line)}"
    WORM=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
    $TIME uv run --no-sync python -u run_spatiotemporal.py --stage features --worm "$WORM" "$@"
    if [ "$STAGE" = worm ]; then
        $TIME uv run --no-sync python -u run_spatiotemporal.py --stage encode --worm "$WORM" --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
    fi
fi
