#!/bin/bash
# Leave-one-recording-out CV, one fold per array task. First arg = CV dir, rest -> `nirseg cv`.
#   ../g5ht-pipeline/.venv/bin/python -m nirseg cv --list          # fold index -> recording
#   sbatch --array=0-9 slurm/cv.sh runs/cv_v1 [--epochs 30 ...]
#   ../g5ht-pipeline/.venv/bin/python -m nirseg cv-summary runs/cv_v1
#SBATCH --job-name=nirseg_cv
#SBATCH --partition=ou_bcs_normal
#SBATCH --gpus=h100:1
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${1:?usage: sbatch --array=0-N slurm/cv.sh <cv_dir> [nirseg cv flags]}"
CV_DIR="$1"; shift
PY="${NIRSEG_PY:-../g5ht-pipeline/.venv/bin/python}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "host=$(hostname) fold=${SLURM_ARRAY_TASK_ID:-?} $(date)"
"$PY" -m nirseg cv --cv-dir "$CV_DIR" --num-workers 6 "$@"
echo "exit=$? $(date)"
