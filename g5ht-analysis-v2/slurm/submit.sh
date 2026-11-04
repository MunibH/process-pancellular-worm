#!/bin/bash
# Generic Slurm ARRAY task for g5ht-analysis-v2 (submitted by `g5ht-analysis slurm <study> --stage S`).
#SBATCH --job-name=g5ht_analysis
#SBATCH --partition=ou_bcs_normal,mit_normal
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
set -euo pipefail
: "${MANIFEST:?}" "${STUDY:?}" "${STAGE:?}"
: "${PROJECT_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
EXTRA="${EXTRA:-}"
cd "$PROJECT_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# BLAS threads: 1 by default (the studies parallelise with joblib over --jobs); a stage may ask for all CPUs
T="${BLAS_THREADS:-1}"; [ "$T" = "all" ] && T="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID:-NA}/${SLURM_ARRAY_JOB_ID:-NA} cpus=${SLURM_CPUS_PER_TASK:-NA} gpu=${CUDA_VISIBLE_DEVICES:-none} $(date)"
echo "study=$STUDY stage=$STAGE manifest=$MANIFEST extra=$EXTRA"
# shellcheck disable=SC2086
/usr/bin/time -v uv run --no-sync python -u -m g5ht_analysis.slurm.run --study "$STUDY" --stage "$STAGE" \
    --manifest "$MANIFEST" --index "$SLURM_ARRAY_TASK_ID" -- $EXTRA
