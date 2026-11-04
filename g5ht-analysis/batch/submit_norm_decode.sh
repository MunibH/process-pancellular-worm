#!/bin/bash
# =============================================================================
# Slurm job for run_norm_decode.py (normalisation comparison + cross-group decoding).
#
# Submitted by batch/launch_norm_decode_slurm.py:
#   STAGE=cache: array job, one task per worm name (line SLURM_ARRAY_TASK_ID+1 of MANIFEST)
#   STAGE=fit:   single job (afterok on the cache array): --stage fit then --stage couple; extra args forwarded
#   STAGE=couple: only the amplitude-carrying readouts (scale_metrics.py)
# CPU-only.
# =============================================================================
#SBATCH --job-name=g5ht_normdec
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=batch/logs/%x_%A_%a.out
#SBATCH --error=batch/logs/%x_%A_%a.err

set -euo pipefail

: "${STAGE:?STAGE not set (cache | fit)}"
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"

cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
# joblib runs one (method, target) per process: keep BLAS single-threaded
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
if [ "$STAGE" = cache ]; then
    : "${MANIFEST:?MANIFEST not set (worm names, one per line)}"
    WORM=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
    $TIME uv run --no-sync python -u run_norm_decode.py --stage cache --worm "$WORM" "$@"
elif [ "$STAGE" = couple ]; then
    $TIME uv run --no-sync python -u run_norm_decode.py --stage couple --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
else
    # STAGE=fit: decoding, then the amplitude-carrying readouts
    $TIME uv run --no-sync python -u run_norm_decode.py --stage fit --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
    $TIME uv run --no-sync python -u run_norm_decode.py --stage couple --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
fi
