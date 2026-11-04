#!/bin/bash
# Execute every study notebook headlessly (scripts/check_notebooks.py --execute) on a compute node.
#   sbatch slurm/run_notebooks.sh                 # all notebooks
#   sbatch slurm/run_notebooks.sh 03_normalization_decoding 07_reversal_glm   # a subset
#SBATCH --job-name=g5ht_notebooks
#SBATCH --partition=ou_bcs_normal,mit_normal
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-NA} $(date)"
uv run --no-sync python scripts/check_notebooks.py --execute "$@"
echo "exit=$? $(date)"
