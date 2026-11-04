#!/bin/bash
# Slurm job for run_kernel_decode.py (spatiotemporal-kernel decoding / encoding). Submitted by
# batch/launch_kernel_decode_slurm.py: STAGE=worm (array, one task per line of MANIFEST) or STAGE=pool (one job).
#SBATCH --job-name=g5ht_kernel
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=batch/logs/%x_%A_%a.out
#SBATCH --error=batch/logs/%x_%A_%a.err
set -euo pipefail
: "${STAGE:?STAGE not set (worm | pool)}"
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host $(hostname)  stage $STAGE  task ${SLURM_ARRAY_TASK_ID:-NA}  cpus ${SLURM_CPUS_PER_TASK:-NA}  args $*  $(date)"
TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"
if [ "$STAGE" = pool ]; then
    $TIME uv run --no-sync python -u run_kernel_decode.py --stage pool --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
else
    : "${MANIFEST:?MANIFEST not set}"
    WORM=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
    $TIME uv run --no-sync python -u run_kernel_decode.py --stage worm --worm "$WORM" --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
fi
