#!/bin/bash
# =============================================================================
# Slurm ARRAY job: one array task preprocesses one g5ht dataset via run_preprocess.py.
#
# Normally submitted via batch/launch_preprocess_slurm.py, which:
#   - parses datasets.txt into a timestamped manifest (one nd2 path per line),
#   - sets --array=0-(N-1) so each dataset maps to a unique $SLURM_ARRAY_TASK_ID,
#   - passes MANIFEST/REPO_DIR via --export,
#   - forwards any extra CLI args (e.g. --reg-type, --no-figures) straight to
#     run_preprocess.py via "$@".
#
# Manual submission example (when not using launch_preprocess_slurm.py):
#   sbatch --array=0-4 \
#          --export=ALL,MANIFEST=/abs/path/manifest.txt \
#          batch/submit_preprocess.sh
#
# Default partition is ou_bcs_normal -- this pipeline is CPU-only and never requests a GPU.
# =============================================================================
#SBATCH --job-name=g5ht_preprocess
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=batch/logs/%x_%A_%a.out
#SBATCH --error=batch/logs/%x_%A_%a.err

set -euo pipefail

# ---- required / defaulted environment (set by launch_preprocess_slurm.py via --export) ----
: "${MANIFEST:?MANIFEST not set (path to the dataset manifest file)}"
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"   # launch_preprocess_slurm.py always exports this

# ---- environment setup ----
cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"   # make sure `uv` is on PATH
export PYTHONUNBUFFERED=1              # prints show up in the .out file in real time

# ---- extract the specific dataset for this array task ----
# SLURM_ARRAY_TASK_ID is 0-indexed; add 1 because sed line numbers are 1-indexed
DATASET=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")

echo "-------------------------------------------------------------------------------"
echo "host          = $(hostname)"
echo "array task    = ${SLURM_ARRAY_TASK_ID:-NA} of job ${SLURM_ARRAY_JOB_ID:-NA}"
echo "manifest      = $MANIFEST"
echo "dataset       = $DATASET"
echo "cpus/task     = ${SLURM_CPUS_PER_TASK:-NA}"
echo "pipeline args = $@"
echo "time          = $(date)"
echo "-------------------------------------------------------------------------------"

# ---- run exactly one dataset ----
stdbuf -oL -eL uv run --no-sync python -u run_preprocess.py "$DATASET" "$@"
