#!/bin/bash
# Finetune on a GPU node. All args go to `python -m nirseg train`.
#   sbatch slurm/finetune.sh --out-dir runs/v3_rec --test-datasets <rec>
#   sbatch slurm/finetune.sh --config runs/my_config.json
#SBATCH --job-name=nirseg_train
#SBATCH --partition=ou_bcs_normal
#SBATCH --gpus=h100:1
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PY="${NIRSEG_PY:-../g5ht-pipeline/.venv/bin/python}"   # torch+cu128 env shared with the pipeline
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} $(date)"
"$PY" -m nirseg train --num-workers 6 "$@"
echo "exit=$? $(date)"
