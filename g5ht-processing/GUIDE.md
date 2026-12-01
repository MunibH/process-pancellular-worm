Written by claude. I distilled it down to something more quicker to read and use: see `GUIDEv2.md`

# g5ht-processing — step-by-step guide

This is the order in which a recording is processed, with the command for each step, what it
reads and writes, and what to check before moving on. Everything runs through the `g5ht`
command (`uv run --no-sync g5ht ...` from this directory, or activate `.venv`). Heavy steps run
on Slurm with `g5ht slurm <step>`; never run them on a login node.

Contents: [0 Setup](#0-setup) · [1 Registry](#1-the-dataset-registry-datasetstxt) ·
[2 Stage 1](#2-stage-1-confocal-steps-17) · [3 Nose annotation](#3-nose-annotation-manual) ·
[4 Stage 2](#4-stage-2-confocal-steps-811) · [5 Benchmark](#5-registration-benchmark-optional) ·
[5b Landmarks](#5b-landmark-constrained-registration-pilot-experimental) ·
[6 WHOLISTIC](#6-wholistic-fine-tuning-gpu) · [7 Zarr](#7-zarr-export--metadata) ·
[8 NIR](#8-nir-behaviour-pipeline) · [9 ROIs](#9-rois-labelme) · [10 Encounter](#10-encounter-label) ·
[11 Preprocess](#11-preprocessing) · [12 Validation](#12-validation-and-status) ·
[C Parameters](#appendix-c-parameters) · [D Slurm](#appendix-d-slurm-defaults)

---

## 0. Setup

```bash
cd ~/code/g5ht/g5ht-processing
uv sync --frozen                         # once; python 3.12 env in .venv
uv run --no-sync g5ht --help             # the command line
uv run --no-sync g5ht slurm list         # steps that can be submitted as Slurm arrays
```

* `uv run --no-sync` runs inside the env without re-resolving it (array tasks would race on a sync).
* WHOLISTIC (6) needs its own env: `cd ../wholistic_registration && uv sync --frozen`, then test on a
  GPU node: `srun -p ou_bcs_normal --gpus=1 --time=0:15:00 --pty bash`, `nvidia-smi`,
  `uv run --no-sync python -c "from wholistic_registration.utils import CUPY_AVAILABLE; print(CUPY_AVAILABLE)"`.
* Notebooks: open `g5ht.code-workspace`; run notebooks with the `.venv` kernel of this project.
* Tests (synthetic data, light): `uv run --no-sync python -m pytest tests -q`.

**Dataset selection.** Every per-dataset command takes `--nd2 PATH` (repeatable; the `.nd2`
path, the output directory or the bare dataset name all work) or `--section NAME` (a section of
`datasets.txt`). `g5ht slurm <step>` uses the step's default section (§D) unless told otherwise.

**Environment variables.** `G5HT_DATASETS` (registry file), `G5HT_DATA_ROOT`
(`/orcd/data/flavell/001/g5ht/DATA`), `WHOLISTIC_DIR`, `G5HT_REG_EVAL_DIR` (benchmark outputs,
shared with the old pipeline), `G5HT_REG_PRESET`, `G5HT_REG_THREADS`, `G5HT_TAG` (preprocess
output tag), `G5HT_STALL_TIMEOUT` (worker watchdog, s).

---

## 1. The dataset registry: `datasets.txt`

One file lists every recording under `# SECTION` headers; a section runs until the next `#` line.
Entries are absolute `.nd2` paths; a trailing `(note)` is ignored; missing files are skipped.
Move a line from section to section as the dataset progresses:

| Section | Consumed by |
|---|---|
| `STAGE1` | `g5ht slurm stage1` |
| `ORIENT` | `notebooks/annotate_nose.ipynb` |
| `STAGE2` | `g5ht slurm stage2`, `g5ht slurm register`, `g5ht presets` |
| `WHOLISTIC` | `g5ht slurm wholistic` |
| `MAKE_ZARR` | `g5ht slurm zarr` |
| `NIR` | `g5ht slurm nir` |
| `VALIDATE_REGISTRATION` | `g5ht slurm validate` |
| `PREPROCESS` | `g5ht slurm preprocess`, `g5ht encounter ...`, `g5ht roi ...`, `g5ht metadata`, `g5ht slurm nir-locomotion` (every processed dataset stays here) |
| `DONE` | nothing reads it: park datasets that need no further processing |

Outputs of `/…/DATE/name.nd2` are written next to it in `/…/DATE/name/` (Appendix B). Plan for
about 200 GB of scratch per recording while it is being processed.

---

## 2. Stage 1: confocal steps 1–7

Shear correction → channel alignment → bleach correction → MIP → z-selection → MIP segmentation
(DeepLabV3+, GPU optional) → spline.

```bash
g5ht slurm stage1                                    # every # STAGE1 dataset, CPU (5 h, 32 cpu, 32 G)
g5ht slurm stage1 --gpus h100:1 --time 4:00:00       # segment on a GPU (usually slower to schedule than it saves)
g5ht slurm stage1 -- --steps 6 7 --force             # re-run a subset (args after -- go to `g5ht stage1`)
g5ht stage1 --nd2 /path/worm.nd2 --steps 4           # one dataset, in the current job/shell
```

Inputs: the `.nd2`, `resources/noise_111125.tif` (camera noise), optional
`<name>_chan_alignment.nd2` (beads; used for channel alignment when present).
Outputs: `shear_corrected/`, `channel_aligned/` (≈47 GB each; deletable afterwards),
`bleach_corrected/`, `mip_bleach_corrected.tif/.mp4`, `means.png`, `z_selection.csv`,
`label.tif`, `frames.json`, `spline.json`, `dilated.tif`. A step is skipped when ≥95 % of its
per-volume outputs exist (`--force` re-runs it).

Check: `mip_bleach_corrected.mp4` plays through, `bleach_corrected/bleaching_diagnostics.png`
shows a flat corrected RFP, `label.tif` covers the worm. Common failures: the ND2 is truncated
(check `g5ht status`), `chan_align_params_histograms.png` shows a bimodal shift (bad beads file).

Parameters (Appendix C): `stack_length` (41), `z_keep` (by recording date: the last two planes
before 2025-12-01, the first two after), bleach `block/0.04/total`, `gfprfp` strains are
bleach-corrected on both channels.

---

## 3. Nose annotation (manual)

Open `notebooks/annotate_nose.ipynb`, select the `ORIENT` section, click the nose on frame 0 of
each dataset (and on any frame where the automatic orientation needs a constraint). It writes
`<dataset>/orient_nose.csv` (`frame,nose_y,nose_x`); the last cell runs the orientation step, 
so you can then immediately re-run the GUI and see if the orientation is constrained enough or if more frames need to be labeled.
Orientation is run again on these constraints in Step 8 below

---

## 4. Stage 2: confocal steps 8–11

Orient (Viterbi over head/tail flips, constrained by the nose clicks) → warp/straighten
(Z, 2, 200, 500) → select the fixed (reference) frame → elastix registration of every volume
to it.

```bash
g5ht slurm stage2                                    # 8-11 serially per dataset (20 h, 32 cpu)
# faster: 8-10 per dataset, then 11 as an array of 50-volume chunks
g5ht slurm stage2 --time 6:00:00 -- --steps 8 9 10
g5ht slurm register                                  # step 11 chunks (4 h, 16 cpu each)
g5ht presets --section STAGE2                        # elastix presets + each dataset's benchmark selection
g5ht stage2 --nd2 … --steps 10 --force               # re-select the fixed frame (or pin it in fixed_frame.txt)
```

Outputs: `oriented.json`, `oriented_flips.csv`, `oriented.png`, `warped/`, `masks/`,
`fixed_NNNN.tif`, `fixed_mask_NNNN.tif`, `fixed_frame_montage.png`, `registered_elastix/`
(each TIFF records its preset), `registered_elastix_masks/`. The elastix preset is `auto`
(the dataset's benchmark selection, else `baseline`); override with `--reg-preset` or
`$G5HT_REG_PRESET`. Voxel size is 0.36 × 0.36 × 1.08 µm (never the ND2 metadata value).

Check: `oriented.png` (head at index 0 everywhere), `oriented_flips.csv` (few jumps),
`fixed_frame_montage.png` (straight, sharp reference), then §13 validation.


---

## 6. WHOLISTIC fine-tuning (GPU)

GPU patch-wise optical-flow refinement of `registered_elastix/` → `registered_finetuned/`.
Lives in `../wholistic_registration` (own env).

```bash
g5ht slurm wholistic                                   # preset auto (benchmark selection; skips verdict "none")
g5ht slurm wholistic --time 10:00:00 -- -- --overwrite # args after the second -- go to wholistic_g5ht.py
g5ht wholistic --nd2 … --dry-run                       # print the command it would run
```

If the benchmark verdict is "no WHOLISTIC" (its gain is only blur) the dataset is skipped: use
`--reg-type registered_elastix` in §7 and §11.

---

## 7. Zarr export + metadata

```bash
g5ht slurm zarr                                        # <dataset>/registered_finetuned.zarr (N, C, Z, H, W)
g5ht slurm zarr -- --reg-type registered_elastix
g5ht metadata --nd2 …                                  # <dataset>/metadata.json (fps, nframes, encounter, bad frames, ...)
```

The zarr carries attrs: nd2 metadata, `frame_indices`, `fixed_frame_index`, `reg_preset`,
`encounter` (from `qc/encounter.json`), `bad_frames`, `metadata`. Re-run `g5ht zarr --force`
or `g5ht metadata` after changing the encounter label if you want the attrs refreshed
(preprocessing reads `qc/encounter.json` directly, so this is optional).

---

## 8. NIR behaviour pipeline

Sync (confocal ↔ NIR clocks) → U-Net segmentation → spline → head/tail orientation →
**orientation check** (DLC nose/grinder vs spline ends) → locomotion → posture → `nir/nir_rez.h5`.

```bash
g5ht slurm nir                                         # # NIR datasets (3 h, 16 cpu, 64 G, h100:1)
g5ht nir orient-check --nd2 …                          # re-run only the check (+ apply flips)
g5ht nir pumps --nd2 …                                 # automatic pumping detection -> nir/pumps_detected.csv (diagnostic only)
g5ht nir confocal-video --nd2 …                        # NIR next to the confocal MIP -> review/nir_confocal_synced.mp4
g5ht nir flip --nd2 … --from-csv nir/orient_manual.csv # apply flips chosen in the widget
```

Outputs in `<dataset>/nir/`: `nir_rez.h5` (format_version 2), `sync_results.h5`,
`nir_params.json`, `orient_check.csv/.png`, figures, the NIR video.

**Pumping** is hand-labelled. The pipeline reads pumping only from `nir/pumps.csv`
(`beh_pumping` in `preprocessed.zarr`, and the pumping changepoint of the encounter suggestion);
`g5ht nir pumps` writes `nir/pumps_detected.csv`, which nothing downstream reads. To annotate:

```bash
g5ht labels export --kind pumps --pending      # prints the how-to and the scp commands for nir/nir_video.mp4
# annotate on your machine -> <recording name>/pumps.csv  (Datavyu export; pumps.onset in ms from the video start)
g5ht labels import --kind pumps --src <zip or folder>      # checks units / range, backs up, installs nir/pumps.csv
g5ht slurm preprocess --nd2 … -- --stages signal           # puts the rate into beh_pumping
```

`nir_rez.h5:locomotion/` holds world positions (mm) of nose/metacorpus/grinder, `facing_unit`
(grinder → nose), `velocity` (mm/s, signed along facing: > 0 forward), `speed`,
`reversal_mask`, `valid`, `time_s`, with attrs `method = v2_stage_minus_offset`. **Velocity is
computed as described in Appendix A; outputs from before this version are wrong and must be
backfilled.**

Check the orientation: `orient_check.png` (timeline of head/tail votes and applied flips; worst
frames). To review by eye open `notebooks/check_nir_orientation.ipynb`, scrub to the flagged
frames (blue dot = spline head, markers = DLC nose/grinder), mark flips, save, then
`g5ht nir flip`. Posture (`posture/*`) depends on orientation; velocity does not (it uses DLC).

---

## 9. ROIs (labelme)

```bash
g5ht labels status                               # which datasets lack encounter / ROI / pumping labels
g5ht labels export --kind roi --pending          # zip of fixed_zNN.png per dataset + the scp / labelme commands
# label in labelme on your machine (polygons; labels below), zip the folders, scp the zip back
g5ht labels import --kind roi --src <zip>        # checks each json, backs up replaced ones, rebuilds roi.tif
g5ht roi check --nd2 …           # roi_overlay.png
```

The hand-off zips live in `<DATA>/label_handoff/{outbox,inbox,backups}` (`G5HT_HANDOFF_DIR`; ssh host
in the printed commands from `G5HT_SSH_HOST`, default `orcd-login.mit.edu`). The single steps still exist:

```bash
g5ht roi export --nd2 …          # fixed-frame RFP z-slices -> <dataset>/fixed_png/fixed_zNN.png (+ README.txt)
g5ht roi build --nd2 …           # labelme json -> roi.tif (Z,H,W uint8; ImageJ 'Labels' in a fixed order)
g5ht roi check --nd2 …           # roi_overlay.png
g5ht roi quantify --nd2 …        # ROI traces from preprocess/preprocessed.zarr -> quantified_roi.csv/.png  (after §11)
```

Labels (index order is fixed, 0 = background): `ventral_nerve_cord`, `nerve_ring`, `isthmus`,
`procorpus`, `dorsal_nerve_cord`, `terminal_bulb`, `metacorpus`.

---

## 10. Encounter label

The encounter is the volume at which the nose first touches the food. The canonical label is
`<dataset>/qc/encounter.json` (`confocal_volume`); `metadata.json:encounter_frame` is a fallback;
the automatic suggestion (changepoints of pumping ↑, speed ↓, global signal ↑, produced by §11)
is used only when confident and nothing manual exists.

```bash
g5ht encounter show --nd2 …          # every label and its source
g5ht encounter suggest --nd2 …       # the automatic suggestion (needs a §11 run)
g5ht encounter set --nd2 … 134       # set it by hand (volume index)
g5ht encounter accept --nd2 …        # accept the suggestion
g5ht studio --nd2 …                  # Preprocess Studio (Dash): encounter tab with the changepoints, bad frames, re-run
```

The easiest way to label many recordings is `notebooks/label_encounter.ipynb`: it lists the recordings
without `qc/encounter.json`, plots speed / pumping / signal with every existing label, shows NIR frames
before, at and after a movable candidate, and saves the label. The Studio runs on a compute node; forward
the port (`ssh -L 8050:<node>:8050 …`). After changing the label re-run stage B (§11, `--stages signal`).

`confocal_volume` is the **acquisition** volume number. Since schema 2.2 every per-volume array of
`preprocessed.zarr` is on that grid (§11), so the label, the behaviour and the signal share one index.
`metadata.json:encounter_frame` values were never confirmed against that convention: for recordings with
dropped volumes confirm them in the notebook (the review scorecard flags these).

---

## 13. Validation and status

```bash
g5ht slurm validate                      # <dataset>/validation/: summary.csv, verdict.txt, one figure per step, movies
g5ht slurm validate -- --movies-only     # just the four full-length registered movies (1 h, 16 G)
g5ht status --out status.csv             # one row per recording under the data root: what exists, verdicts, versions
```

Registration is scored on every volume (`validation/registration/registration_per_frame.csv`,
`*_worst_frames.png`). Review `verdict.txt` before preprocessing.

---
