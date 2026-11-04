#!/bin/bash
# Slurm job for the registration benchmark (submitted by `g5ht benchmark launch`).
#   BENCH_CMD     frames|run|existing|select|aggregate|prepare  (prepare = frames + existing)
#   METHODS_FILE  one method per line; array task i runs line i (BENCH_CMD=run)
#   BENCH_ENV     processing (default; g5ht-processing venv, CPU) or wholistic (wholistic_registration
#                 venv with CuPy; used for wh: methods, which need a GPU)
#   DATASET, PROJECT_DIR, WHOLISTIC_DIR, EXTRA_ARGS
#SBATCH --job-name=g5ht_regbench
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
set -euo pipefail
: "${DATASET:?}"; : "${BENCH_CMD:?}"
: "${PROJECT_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
: "${WHOLISTIC_DIR:=$(dirname "$PROJECT_DIR")/wholistic_registration}"
BENCH_ENV="${BENCH_ENV:-processing}"
cd "$PROJECT_DIR"
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 WHOLISTIC_DIR
# keep every numeric library inside the allocation
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} \
       OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=${SLURM_CPUS_PER_TASK:-8}
if [ "$BENCH_ENV" = wholistic ]; then
  # the interpreter is the wholistic venv's (CuPy); PYTHONPATH makes g5ht_processing importable from it.
  # --no-sync: never install from a compute node (run `uv sync` once).
  export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
  PY="uv run --no-sync --project $WHOLISTIC_DIR python -u -m g5ht_processing.registration.benchmark"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "nvidia-smi: no GPU visible"
else
  PY="uv run --no-sync python -u -m g5ht_processing.registration.benchmark"
fi
EXTRA_ARGS="${EXTRA_ARGS:-}"
echo "host=$(hostname) cmd=$BENCH_CMD env=$BENCH_ENV task=${SLURM_ARRAY_TASK_ID:-NA} cpus=${SLURM_CPUS_PER_TASK:-NA} gpu=${CUDA_VISIBLE_DEVICES:-none} $(date)"
case "$BENCH_CMD" in
  prepare)
    $PY frames --dataset "$DATASET" $EXTRA_ARGS
    $PY existing --dataset "$DATASET" $EXTRA_ARGS ;;
  run)
    METHOD="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$METHODS_FILE")"
    echo "method=$METHOD"
    $PY run --dataset "$DATASET" --method "$METHOD" $EXTRA_ARGS ;;
  *)
    $PY "$BENCH_CMD" --dataset "$DATASET" $EXTRA_ARGS ;;
esac
