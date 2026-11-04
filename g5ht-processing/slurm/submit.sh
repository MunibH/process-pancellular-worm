#!/bin/bash
# Generic Slurm ARRAY task for g5ht-processing: runs one `g5ht` command on one manifest line.
# Submitted by `g5ht slurm <step>` (slurm/launch.py), which exports MANIFEST, PROJECT_DIR,
# WHOLISTIC_DIR and CMD and sets the resources on the sbatch command line.
#
# Manual submission:
#   sbatch --array=0-2 --export=ALL,MANIFEST=/abs/m.txt,CMD="nir run" slurm/submit.sh
#SBATCH --job-name=g5ht
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
set -euo pipefail
: "${MANIFEST:?MANIFEST not set}"
: "${CMD:?CMD not set (g5ht command tokens, e.g. 'nir run')}"
: "${PROJECT_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
export WHOLISTIC_DIR="${WHOLISTIC_DIR:-$(dirname "$PROJECT_DIR")/wholistic_registration}"
cd "$PROJECT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID:-NA}/${SLURM_ARRAY_JOB_ID:-NA} cpus=${SLURM_CPUS_PER_TASK:-NA} gpu=${CUDA_VISIBLE_DEVICES:-none} $(date)"
echo "manifest=$MANIFEST cmd=$CMD"
# shellcheck disable=SC2086
stdbuf -oL -eL uv run --no-sync python -u -m g5ht_processing.slurm.run \
    --manifest "$MANIFEST" --index "$SLURM_ARRAY_TASK_ID" -- $CMD
