#!/bin/bash
# =============================================================================
# Slurm ARRAY job: one array task fine-tunes one dataset through WHOLISTIC
# registration (wholistic_g5ht.py). This stage requires a GPU.
#
# This script is normally submitted via parbatch/launch_wholistic.py, which:
#   - parses the #WHOLISTIC section of the g5ht datasets.txt into a timestamped
#     manifest (one dataset directory per line),
#   - sets --array=0-(N-1) so each dataset maps to a unique $SLURM_ARRAY_TASK_ID,
#   - passes MANIFEST / WHOLISTIC_DIR / EXTRA_ARGS via --export,
#   - overrides --output/--error/--gpus/etc. on the sbatch command line.
#
# The #SBATCH lines below are the DEFAULTS used for a bare manual submission;
# anything launch_wholistic.py passes on the command line overrides them.
#
# Manual submission example (3 datasets):
#   sbatch --array=0-2 --gpus=h100:1 \
#          --export=ALL,MANIFEST=/abs/path/manifest.txt \
#          parbatch/submit_wholistic.sh
# =============================================================================
#SBATCH --job-name=g5ht_wholistic
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gpus=h100:1
#SBATCH --output=parbatch/logs/%x_%A_%a.out
#SBATCH --error=parbatch/logs/%x_%A_%a.err

set -euo pipefail

# ---- required / defaulted environment (set by launch_wholistic.py via --export) ----
: "${MANIFEST:?MANIFEST not set (path to the dataset manifest file)}"
: "${WHOLISTIC_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"   # launch_wholistic.py always exports this
EXTRA_ARGS="${EXTRA_ARGS:-}"   # forwarded verbatim to wholistic_g5ht (e.g. --limit 10)

# ---- environment setup ----
cd "$WHOLISTIC_DIR"
export PATH="$HOME/.local/bin:$PATH"   # make sure `uv` is on PATH

echo "-------------------------------------------------------------------------------"
echo "host        = $(hostname)"
echo "array task  = ${SLURM_ARRAY_TASK_ID:-NA} of job ${SLURM_ARRAY_JOB_ID:-NA}"
echo "manifest    = $MANIFEST"
echo "cpus/task   = ${SLURM_CPUS_PER_TASK:-NA}"
echo "gpu(s)      = ${CUDA_VISIBLE_DEVICES:-none}"
echo "extra args  = ${EXTRA_ARGS:-none}"
echo "time        = $(date)"
echo "-------------------------------------------------------------------------------"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "nvidia-smi: no GPU visible"

# ---- fine-tune exactly one dataset (selected by the array task id) ----
# Slurm reindexes the allocated GPU, so the visible device is always id 0.
# --no-sync: never (re)install from compute nodes; array tasks would race on the shared venv.
uv run --no-sync python parbatch/run_wholistic.py \
    --manifest "$MANIFEST" \
    --index "$SLURM_ARRAY_TASK_ID" \
    --gpu 0 \
    $EXTRA_ARGS
