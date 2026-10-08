#!/bin/bash
# Final chain after the regress_rfp_modes default: stage B x3 -> dimred x3 -> compare_registrations.
set -u
cd /orcd/home/002/munib/code/g5ht/g5ht-analysis
export PATH="$HOME/.local/bin:$PATH"
W=/orcd/data/flavell/001/g5ht/DATA/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001.nd2
C=/orcd/data/flavell/001/g5ht/DATA/20260925/date-20260925_strain-gfprfp_condition-starvedpatch_worm003.nd2
WD=${W%.nd2}
until squeue -u $USER >/dev/null 2>&1; do echo "slurm down $(date +%H:%M)"; sleep 120; done
# wait for the benchmark to finish (it reads the extract caches; harmless, but keep the node load sane)
until ! squeue -u $USER -h -n g5ht_bench | grep -q .; do sleep 120; done
J1=$(uv run --no-sync python batch/launch_preprocess_slurm.py --nd2 $W --nd2 $C --stages signal --mem 32G 2>&1 | grep -oE "Submitted batch job [0-9]+" | awk '{print $4}')
J2=$(G5HT_TAG=elastix uv run --no-sync python batch/launch_preprocess_slurm.py --nd2 $W --stages signal --mem 32G --reg-type registered_elastix --tag elastix 2>&1 | grep -oE "Submitted batch job [0-9]+" | awk '{print $4}')
echo "stage B jobs: $J1 (finetuned+control) $J2 (elastix)"
D1=$(uv run --no-sync python batch/launch_dimred_slurm.py --nd2 $W --after $J1 --scale 2.16 2>&1 | grep -oE "Submitted batch job [0-9]+" | awk '{print $4}')
D2=$(uv run --no-sync python batch/launch_dimred_slurm.py --nd2 $C --after $J1 2>&1 | grep -oE "Submitted batch job [0-9]+" | awk '{print $4}')
D3=$(G5HT_TAG=elastix uv run --no-sync python batch/launch_dimred_slurm.py --nd2 $W --after $J2 --scale 2.16 --tag elastix 2>&1 | grep -oE "Submitted batch job [0-9]+" | awk '{print $4}')
echo "dimred jobs: $D1 $D2 $D3"
CMP=$(sbatch --parsable -p ou_bcs_normal,mit_normal -c 4 --mem=24G --time=0:40:00 --job-name=g5ht_cmp -o batch/logs/g5ht_cmp_%j.out -e batch/logs/g5ht_cmp_%j.err --dependency=afterok:$D1:$D3 --wrap="cd $PWD && export PATH=\$HOME/.local/bin:\$PATH && uv run --no-sync python -m g5ht_preproc.compare_registrations --nd2 $W --tags '' elastix --out $WD/compare_registrations.html")
echo "compare job: $CMP"
until ! squeue -u $USER -h -o "%j" | grep -qE "g5ht_(dimred|pre_|cmp)"; do sleep 120; done
echo "ALL DONE $(date +%H:%M)"
sacct -u $USER -S today --format=JobID,JobName%12,State,Elapsed -n | grep -E "g5ht" | grep -v "\.bat\|\.ext" | tail -9
for f in batch/logs/g5ht_pre_B_${J1}_*.out batch/logs/g5ht_pre_B_${J2}_*.out; do echo "== $f"; grep -E "valid voxels|control population|null region|posture coupling|RFP modes|figure .* failed|Error|Traceback" $f | cut -c1-230; done
for J in $D1 $D2 $D3; do echo "== dimred $J"; grep -E "window all|PCA \(union\)|NMF|parcels:|screens:|saved|Error|Traceback" batch/logs/g5ht_dimred_${J}_0.out | grep -v "window peri\|window pre\|window post" | cut -c1-230 | head -8; done
echo "== compare"; tail -3 batch/logs/g5ht_cmp_${CMP}.out; cat $WD/compare_registrations.csv 2>/dev/null | cut -c1-200
