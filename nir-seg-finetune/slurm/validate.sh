#!/bin/bash
# Validation / video QC on CPU (no GPU queue wait). All args -> `python -m nirseg`.
#   sbatch slurm/validate.sh validate --weights old=../g5ht-pipeline/segment/..._0310.pt new=runs/x/weights.pt
#   sbatch slurm/validate.sh video-qc --dataset <rec> --step 2 --weights old=... new=...
#SBATCH --job-name=nirseg_validate
#SBATCH --partition=ou_bcs_normal,mit_normal
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY="${NIRSEG_PY:-../g5ht-pipeline/.venv/bin/python}"
T="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
"$PY" -m nirseg "$@"
echo "exit=$? $(date)"
