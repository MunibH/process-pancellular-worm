#!/bin/bash
# Slurm array job for parbatch/run_register.py (submitted by parbatch/launch_register.py).
#   MANIFEST          one line per task: <dataset_dir> <index> <index> ...
#   G5HT_REG_PRESET   elastix preset (baseline / preset / p1>p2 / auto)
#   G5HT_REG_THREADS  ITK threads per volume; SLURM_CPUS_PER_TASK / this = volumes in parallel
#   FORCE=1           re-register volumes that already have output
#SBATCH --job-name=g5ht_reg
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
set -euo pipefail
: "${MANIFEST:?MANIFEST not set}"
: "${PIPELINE_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PIPELINE_DIR"
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
# numeric libraries other than ITK stay single-threaded inside each worker process
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "host=$(hostname) task=${SLURM_ARRAY_TASK_ID:-NA}/${SLURM_ARRAY_JOB_ID:-NA} cpus=${SLURM_CPUS_PER_TASK:-NA} \
threads/volume=${G5HT_REG_THREADS:-4} preset=${G5HT_REG_PRESET:-auto} $(date)"
FORCE_ARG=""; [ "${FORCE:-0}" = "1" ] && FORCE_ARG="--force"
stdbuf -oL -eL uv run --no-sync python -u parbatch/run_register.py --manifest "$MANIFEST" \
    --index "$SLURM_ARRAY_TASK_ID" $FORCE_ARG
