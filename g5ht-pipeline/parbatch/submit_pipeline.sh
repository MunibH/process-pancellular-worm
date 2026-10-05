#!/bin/bash
# =============================================================================
# Slurm ARRAY job: one array task processes one dataset through the g5ht pipeline.
#
# This script is normally submitted via parbatch/launch.py, which:
#   - parses datasets.txt into a timestamped manifest (one nd2 path per line),
#   - sets --array=0-(N-1) so each dataset maps to a unique $SLURM_ARRAY_TASK_ID,
#   - passes STAGE / MANIFEST / STEPS / FORCE / PIPELINE_DIR via --export,
#   - overrides --output/--error/--gpus/etc. on the sbatch command line.
#
# The #SBATCH lines below are the DEFAULTS used for a bare manual submission;
# anything launch.py passes on the command line overrides them.
#
# Manual submission examples (when not using launch.py):
#   # stage 1 needs a GPU:
#   sbatch --array=0-4 --gpus=h100:1 \
#          --export=ALL,STAGE=1,MANIFEST=/abs/path/manifest.txt,FORCE=0 \
#          parbatch/submit_pipeline.sh
#   # stage 2 is CPU-only:
#   sbatch --array=0-8 \
#          --export=ALL,STAGE=2,MANIFEST=/abs/path/manifest.txt,FORCE=0 \
#          parbatch/submit_pipeline.sh
#
# Default partition is ou_bcs_normal (BCS production, 24h walltime, no GPU
# requested by default — stage 1 jobs MUST add --gpus on the sbatch line).
# =============================================================================
#SBATCH --job-name=g5ht_pipeline
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=parbatch/logs/%x_%A_%a.out
#SBATCH --error=parbatch/logs/%x_%A_%a.err

set -euo pipefail

# ---- required / defaulted environment (set by launch.py via --export) ----
: "${STAGE:?STAGE not set (expected 1 or 2)}"
: "${MANIFEST:?MANIFEST not set (path to the dataset manifest file)}"
: "${PIPELINE_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"   # launch*.py always exports this
FORCE="${FORCE:-0}"
STEPS="${STEPS:-}"          # ':' separated list, e.g. "1:2:3"; empty = all steps

# ---- environment setup ----
cd "$PIPELINE_DIR"
export PATH="$HOME/.local/bin:$PATH"   # make sure `uv` is on PATH

# Force unbuffered stdout/stderr so prints appear in the Slurm .out/.err in real time.
# Without this, Python switches stdout to block-buffering when redirected to a file,
# which makes the job look hung between tqdm progress bars even when it's making progress.
export PYTHONUNBUFFERED=1

# ---- translate exported vars into CLI args ----
STEP_ARGS=""
if [ -n "$STEPS" ]; then
    STEP_ARGS="--steps ${STEPS//:/ }"
fi

FORCE_ARG=""
if [ "$FORCE" = "1" ]; then
    FORCE_ARG="--force"
fi

echo "-------------------------------------------------------------------------------"
echo "host        = $(hostname)"
echo "stage       = $STAGE"
echo "array task  = ${SLURM_ARRAY_TASK_ID:-NA} of job ${SLURM_ARRAY_JOB_ID:-NA}"
echo "manifest    = $MANIFEST"
echo "cpus/task   = ${SLURM_CPUS_PER_TASK:-NA}"
echo "gpu(s)      = ${CUDA_VISIBLE_DEVICES:-none}"
echo "force       = $FORCE   steps = ${STEPS:-all}"
echo "reg preset  = ${G5HT_REG_PRESET:-auto}"
echo "time        = $(date)"
echo "-------------------------------------------------------------------------------"

# ---- run exactly one dataset (selected by the array task id) ----
# -u: unbuffered stdout/stderr (belt-and-suspenders with PYTHONUNBUFFERED=1 above);
# stdbuf -oL -eL: line-buffer the shell-side pipes feeding the .out / .err files.
stdbuf -oL -eL uv run --no-sync python -u parbatch/run_stage.py \
    --stage "$STAGE" \
    --manifest "$MANIFEST" \
    --index "$SLURM_ARRAY_TASK_ID" \
    $STEP_ARGS \
    $FORCE_ARG
