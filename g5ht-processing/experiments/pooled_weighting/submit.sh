#!/bin/bash
# EXPERIMENT: compare pooled-sum weighting schemes on every recording of a datasets.txt section.
# One array task per recording; nothing in the data folders is written (results -> ./results/).
#
#   cd g5ht-processing
#   N=$(uv run --no-sync python experiments/pooled_weighting/list_datasets.py PREPROCESS | wc -l)
#   sbatch --array=0-$((N-1)) experiments/pooled_weighting/submit.sh PREPROCESS
#
#SBATCH --job-name=g5ht_poolw
#SBATCH --partition=ou_bcs_normal,mit_normal
#SBATCH --time=0:40:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
set -euo pipefail
SECTION="${1:-PREPROCESS}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONUNBUFFERED=1
ND2=$(.venv/bin/python experiments/pooled_weighting/list_datasets.py "$SECTION" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
echo "task ${SLURM_ARRAY_TASK_ID}: $ND2"
.venv/bin/python -W ignore experiments/pooled_weighting/weighting.py "$ND2"
