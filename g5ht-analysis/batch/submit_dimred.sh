#!/bin/bash
# =============================================================================
# Slurm ARRAY job: one task runs run_dimred.py (g5ht_dimred) on one dataset.
#
# Submitted by batch/launch_dimred_slurm.py (manifest of nd2 paths, extra args forwarded to
# run_dimred.py). CPU-only.
# =============================================================================
#SBATCH --job-name=g5ht_dimred
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=batch/logs/%x_%A_%a.out
#SBATCH --error=batch/logs/%x_%A_%a.err

set -euo pipefail

: "${MANIFEST:?MANIFEST not set (path to the dataset manifest file)}"
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"

cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
# dimensionality reduction is dominated by BLAS (SVDs / matmuls): give BLAS every allocated CPU
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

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
$TIME uv run --no-sync python -u run_dimred.py "$DATASET" "$@"
