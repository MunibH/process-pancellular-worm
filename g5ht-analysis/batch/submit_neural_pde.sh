#!/bin/bash
# =============================================================================
# Slurm job for run_neural_pde.py (neural reaction-diffusion PDE fits of the z-projected g5HT movie).
#
# Submitted by batch/launch_neural_pde_slurm.py:
#   STAGE=fit:      GPU array, one task per "<worm> <signal> <model> <D_fixed|free> <k_fixed|none> <seed>" line of MANIFEST
#   STAGE=spectral: CPU array, one task per "<worm> <signal>" line (model-free spectral rates + onset lags)
#   STAGE=synth:    GPU array, one task per "<worm> <case>" line (synthetic truths through the pipeline)
#   STAGE=pool:     single CPU job (afterok on everything else)
# Extra arguments are forwarded to run_neural_pde.py.
# =============================================================================
#SBATCH --job-name=g5ht_npde
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=1:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=batch/logs/%x_%A_%a.out
#SBATCH --error=batch/logs/%x_%A_%a.err

set -euo pipefail

: "${STAGE:?STAGE not set (fit | spectral | synth | pool)}"
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"

cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "-------------------------------------------------------------------------------"
echo "host          = $(hostname)"
echo "stage         = $STAGE"
echo "array task    = ${SLURM_ARRAY_TASK_ID:-NA} of job ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-NA}}"
echo "cpus/task     = ${SLURM_CPUS_PER_TASK:-NA}   mem = ${SLURM_MEM_PER_NODE:-NA}M   gpus = ${CUDA_VISIBLE_DEVICES:-none}"
echo "args          = $*"
echo "time          = $(date)"
echo "-------------------------------------------------------------------------------"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"
if [ "$STAGE" = pool ]; then
    $TIME uv run --no-sync python -u run_neural_pde.py --stage pool "$@"
else
    : "${MANIFEST:?MANIFEST not set}"
    LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
    if [ "$STAGE" = fit ]; then
        read -r WORM SIGNAL MODEL DFIX KFIX SEED <<< "$LINE"
        EXTRA=()
        [ "$DFIX" != free ] && EXTRA+=(--D-fixed "$DFIX")
        [ "$KFIX" != none ] && EXTRA+=(--k-fixed "$KFIX")
        $TIME uv run --no-sync python -u run_neural_pde.py --stage fit --worm "$WORM" --signal "$SIGNAL" --model "$MODEL" --seed "$SEED" "${EXTRA[@]}" "$@"
    elif [ "$STAGE" = spectral ]; then
        read -r WORM SIGNAL <<< "$LINE"
        $TIME uv run --no-sync python -u run_neural_pde.py --stage spectral --worm "$WORM" --signal "$SIGNAL" --device cpu "$@"
    elif [ "$STAGE" = synth ]; then
        read -r WORM CASE <<< "$LINE"
        $TIME uv run --no-sync python -u run_neural_pde.py --stage synth --worm "$WORM" --case "$CASE" "$@"
    else
        echo "unknown STAGE $STAGE" >&2; exit 2
    fi
fi
