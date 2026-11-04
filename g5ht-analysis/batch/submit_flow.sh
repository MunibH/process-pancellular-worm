#!/bin/bash
# =============================================================================
# Slurm job for run_flow.py (2-D optical flow of the z-projected g5HT pattern).
#
# Submitted by batch/launch_flow_slurm.py:
#   STAGE=flow:    array job, one task per "<worm> <signal>" line (SLURM_ARRAY_TASK_ID+1) of MANIFEST
#   STAGE=events:  array job, one task per worm line of MANIFEST (afterok on the flow array)
#   STAGE=sweep:   array job, one task per worm line of MANIFEST
#   STAGE=movie:   array job, one task per worm line of MANIFEST (afterok on the events array)
#   STAGE=pool:    single job (afterok on the events array)
#   STAGE=bench:   array job, one task per "<worm> <method>" line of MANIFEST (flow-method bench; BLAS uses all CPUs)
#   STAGE=bench-pool / bench-movie: array job, one task per worm line of MANIFEST (afterok on the bench array)
# CPU-only. Extra arguments are forwarded to run_flow.py.
# =============================================================================
#SBATCH --job-name=g5ht_flow
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=1:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=batch/logs/%x_%A_%a.out
#SBATCH --error=batch/logs/%x_%A_%a.err

set -euo pipefail

: "${STAGE:?STAGE not set (flow | events | sweep | movie | pool | bench | bench-pool | bench-movie)}"
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"

cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
# joblib runs one block of frame pairs per process: keep BLAS single-threaded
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
if [ "$STAGE" = pool ] || [ "$STAGE" = bench-group ]; then
    $TIME uv run --no-sync python -u run_flow.py --stage "$STAGE" "$@"
else
    : "${MANIFEST:?MANIFEST not set}"
    LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
    read -r WORM SIGNAL <<< "$LINE"
    if [ "$STAGE" = flow ]; then
        $TIME uv run --no-sync python -u run_flow.py --stage flow --worm "$WORM" --signal "$SIGNAL" --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
    elif [ "$STAGE" = bench ]; then
        # the multi-frame estimators are single-process numpy/scipy: let BLAS / OpenMP use the task's CPUs
        export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
        $TIME uv run --no-sync python -u run_flow.py --stage bench --worm "$WORM" --bench-method "$SIGNAL" --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
    else
        $TIME uv run --no-sync python -u run_flow.py --stage "$STAGE" --worm "$WORM" --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
    fi
fi
