#!/bin/bash
# =============================================================================
# Slurm ARRAY job: one task converts one dataset's registered TIFFs → Zarr.
#
# Normally submitted via parbatch/launch_zarr.py, which sets --array,
# --export, and resource overrides on the sbatch command line.
#
# Manual submission example:
#   sbatch --array=0-4 \
#          --export=ALL,MANIFEST=/abs/path/manifest.txt,REG_TYPE=registered_finetuned,FORCE=0 \
#          parbatch/submit_zarr.sh
# =============================================================================
#SBATCH --job-name=g5ht_zarr
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=parbatch/logs/%x_%A_%a.out
#SBATCH --error=parbatch/logs/%x_%A_%a.err

set -euo pipefail

: "${MANIFEST:?MANIFEST not set (path to the dataset manifest file)}"
: "${PIPELINE_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"   # launch*.py always exports this
REG_TYPE="${REG_TYPE:-registered_finetuned}"
FORCE="${FORCE:-0}"

cd "$PIPELINE_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1

FORCE_ARG=""
if [ "$FORCE" = "1" ]; then
    FORCE_ARG="--force"
fi

echo "-------------------------------------------------------------------------------"
echo "host        = $(hostname)"
echo "array task  = ${SLURM_ARRAY_TASK_ID:-NA} of job ${SLURM_ARRAY_JOB_ID:-NA}"
echo "manifest    = $MANIFEST"
echo "reg_type    = $REG_TYPE"
echo "force       = $FORCE"
echo "cpus/task   = ${SLURM_CPUS_PER_TASK:-NA}"
echo "time        = $(date)"
echo "-------------------------------------------------------------------------------"

stdbuf -oL -eL uv run --no-sync python -u parbatch/run_zarr.py \
    --manifest "$MANIFEST" \
    --index    "$SLURM_ARRAY_TASK_ID" \
    --reg-type "$REG_TYPE" \
    $FORCE_ARG
