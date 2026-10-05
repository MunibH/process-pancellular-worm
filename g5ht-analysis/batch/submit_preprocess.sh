#!/bin/bash
# =============================================================================
# Slurm ARRAY job: one task runs run_preprocess.py (g5ht_preproc) on one dataset.
#
# Normally submitted by batch/launch_preprocess_slurm.py, which writes the manifest (one nd2 per
# line), sets --array/--mem/--time by stage, exports MANIFEST/REPO_DIR, and forwards extra args
# (e.g. --stages signal, --set k=v) to run_preprocess.py via "$@".
#
# Manual example:
#   sbatch --array=0-4 --mem=64G --export=ALL,MANIFEST=/abs/manifest.txt batch/submit_preprocess.sh
# CPU-only; never requests a GPU.
# =============================================================================
#SBATCH --job-name=g5ht_preprocess
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=1:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=batch/logs/%x_%A_%a.out
#SBATCH --error=batch/logs/%x_%A_%a.err

set -euo pipefail

: "${MANIFEST:?MANIFEST not set (path to the dataset manifest file)}"
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"

cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
# numpy/scipy BLAS threads would oversubscribe the per-z thread pool
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

DATASET=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")

echo "-------------------------------------------------------------------------------"
echo "host          = $(hostname)"
echo "array task    = ${SLURM_ARRAY_TASK_ID:-NA} of job ${SLURM_ARRAY_JOB_ID:-NA}"
echo "dataset       = $DATASET"
echo "cpus/task     = ${SLURM_CPUS_PER_TASK:-NA}   mem = ${SLURM_MEM_PER_NODE:-NA}M"
echo "pipeline args = $*"
echo "time          = $(date)"
echo "-------------------------------------------------------------------------------"

# /usr/bin/time -v appends peak memory ("Maximum resident set size") to the .err log
TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"
$TIME uv run --no-sync python -u run_preprocess.py "$DATASET" "$@"
