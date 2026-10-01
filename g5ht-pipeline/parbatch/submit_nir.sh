#!/bin/bash
# =============================================================================
# Slurm ARRAY job: one array task processes one dataset through the NIR
# behaviour pipeline (sync -> segmentation -> spline -> orientation ->
# locomotion -> posture -> save nir_rez.h5).
#
# This script is normally submitted via parbatch/launch_nir.py, which:
#   - parses the '# NIR' section of datasets.txt into a timestamped manifest
#     (one nd2 path per line),
#   - sets --array=0-(N-1) so each dataset maps to a unique $SLURM_ARRAY_TASK_ID,
#   - passes MANIFEST / FORCE / MAX_FRAMES / PIPELINE_DIR via --export,
#   - overrides --output/--error/--gpus/--time/etc. on the sbatch command line.
#
# The #SBATCH lines below are the DEFAULTS used for a bare manual submission;
# anything launch_nir.py passes on the command line overrides them.
#
# Manual submission examples (when not using launch_nir.py):
#   # with a GPU for segmentation:
#   sbatch --array=0-4 --gpus=h100:1 \
#          --export=ALL,MANIFEST=/abs/path/manifest.txt,FORCE=0 \
#          parbatch/submit_nir.sh
#   # CPU-only (segmentation falls back to CPU):
#   sbatch --array=0-8 \
#          --export=ALL,MANIFEST=/abs/path/manifest.txt,FORCE=0 \
#          parbatch/submit_nir.sh
#
# Default partition is ou_bcs_normal (BCS production); NIR jobs that want a GPU
# for segmentation MUST add --gpus on the sbatch line (launch_nir.py does this
# by default with h100:1).
# =============================================================================
#SBATCH --job-name=g5ht_nir
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=parbatch/logs/%x_%A_%a.out
#SBATCH --error=parbatch/logs/%x_%A_%a.err

set -euo pipefail

# ---- required / defaulted environment (set by launch_nir.py via --export) ----
: "${MANIFEST:?MANIFEST not set (path to the dataset manifest file)}"
: "${PIPELINE_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"   # launch*.py always exports this
FORCE="${FORCE:-0}"
MAX_FRAMES="${MAX_FRAMES:-}"   # empty = all frames

# ---- environment setup ----
cd "$PIPELINE_DIR"
export PATH="$HOME/.local/bin:$PATH"   # make sure `uv` is on PATH

# Force unbuffered stdout/stderr so prints appear in the Slurm .out/.err in real time.
# Without this, Python switches stdout to block-buffering when redirected to a file,
# which makes the job look hung between tqdm progress bars even when it's making progress.
export PYTHONUNBUFFERED=1

# ---- translate exported vars into CLI args ----
FORCE_ARG=""
if [ "$FORCE" = "1" ]; then
    FORCE_ARG="--force"
fi

MAXFRAMES_ARG=""
if [ -n "$MAX_FRAMES" ]; then
    MAXFRAMES_ARG="--max-frames $MAX_FRAMES"
fi

echo "-------------------------------------------------------------------------------"
echo "host        = $(hostname)"
echo "array task  = ${SLURM_ARRAY_TASK_ID:-NA} of job ${SLURM_ARRAY_JOB_ID:-NA}"
echo "manifest    = $MANIFEST"
echo "cpus/task   = ${SLURM_CPUS_PER_TASK:-NA}"
echo "gpu(s)      = ${CUDA_VISIBLE_DEVICES:-none}"
echo "force       = $FORCE   max_frames = ${MAX_FRAMES:-all}"
echo "time        = $(date)"
echo "-------------------------------------------------------------------------------"

# ---- run exactly one dataset (selected by the array task id) ----
# -u: unbuffered stdout/stderr (belt-and-suspenders with PYTHONUNBUFFERED=1 above);
# stdbuf -oL -eL: line-buffer the shell-side pipes feeding the .out / .err files.
stdbuf -oL -eL uv run --no-sync python -u parbatch/run_nir.py \
    --manifest "$MANIFEST" \
    --index "$SLURM_ARRAY_TASK_ID" \
    $FORCE_ARG \
    $MAXFRAMES_ARG