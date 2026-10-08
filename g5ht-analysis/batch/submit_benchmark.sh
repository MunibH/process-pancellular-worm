#!/bin/bash
# Slurm job: g5ht_preproc.benchmark (correction-mode benchmark on GFP-control + sensor worms).
# Submitted by batch/launch_benchmark_slurm.py, which exports REPO_DIR and BENCH_ARGS.
#SBATCH --job-name=g5ht_bench
#SBATCH --partition=ou_bcs_normal
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=batch/logs/%x_%j.out
#SBATCH --error=batch/logs/%x_%j.err
set -euo pipefail
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host $(hostname)  args: $*  time $(date)"
TIME=""; [ -x /usr/bin/time ] && TIME="/usr/bin/time -v"
$TIME uv run --no-sync python -u -m g5ht_preproc.benchmark "$@"
