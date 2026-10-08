#!/bin/bash
# =============================================================================
# Slurm ARRAY job: one array task validates one processed g5ht dataset.
#
# This script is normally submitted via parbatch/launch_validation.py, which:
#   - parses datasets.txt (VALIDATE_REGISTRATION section) into a manifest,
#   - sets --array=0-(N-1) so each dataset maps to a unique $SLURM_ARRAY_TASK_ID,
#   - passes MANIFEST / PIPELINE_DIR / STACK_LENGTH / NOISE_PATH / MOVIES_ONLY via --export,
#   - overrides --output / --error / etc. on the sbatch command line.
#
# The #SBATCH lines below are the DEFAULTS for a bare manual submission;
# anything launch_validation.py passes on the command line overrides them.
#
# Manual submission example (when not using launch_validation.py):
#   sbatch --array=0-4 \
#          --export=ALL,MANIFEST=/abs/path/manifest.txt,PIPELINE_DIR=$PWD,STACK_LENGTH=41,NOISE_PATH=$PWD/noise/noise_111125.tif \
#          parbatch/submit_validation.sh
# =============================================================================
#SBATCH --job-name=g5ht_validate
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=parbatch/logs/%x_%A_%a.out
#SBATCH --error=parbatch/logs/%x_%A_%a.err

set -euo pipefail

# ---- required / defaulted environment (set by launch_validation.py via --export) ----
: "${MANIFEST:?MANIFEST not set (path to the dataset manifest file)}"
: "${PIPELINE_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"   # launch*.py always exports this
STACK_LENGTH="${STACK_LENGTH:-41}"
MOVIES_ONLY="${MOVIES_ONLY:-0}"                  # 1 = only write registered_*.mp4 / *_overlay.mp4
NOISE_PATH="${NOISE_PATH:-$PIPELINE_DIR/noise/noise_111125.tif}"

# ---- environment setup ----
cd "$PIPELINE_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1

# ---- resolve the nd2 path for this array task ----
ND2=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
if [ -z "$ND2" ]; then
    echo "ERROR: no entry at index $SLURM_ARRAY_TASK_ID in $MANIFEST" >&2
    exit 1
fi

echo "-------------------------------------------------------------------------------"
echo "host        = $(hostname)"
echo "array task  = ${SLURM_ARRAY_TASK_ID:-NA} of job ${SLURM_ARRAY_JOB_ID:-NA}"
echo "dataset     = $ND2"
echo "manifest    = $MANIFEST"
echo "stack_length= $STACK_LENGTH"
echo "noise_path  = $NOISE_PATH"
echo "movies_only = $MOVIES_ONLY"
echo "cpus/task   = ${SLURM_CPUS_PER_TASK:-NA}"
echo "time        = $(date)"
echo "-------------------------------------------------------------------------------"

stdbuf -oL -eL uv run --no-sync python -u validate_processed_output.py \
    --nd2 "$ND2" \
    --stack-length "$STACK_LENGTH" \
    --noise-path "$NOISE_PATH" \
    $( [ "$MOVIES_ONLY" = "1" ] && echo --movies-only )
