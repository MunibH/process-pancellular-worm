# g5ht-processing — step-by-step guide

This is the order in which a recording is processed, with the command for each step, what it
reads and writes, and what to check before moving on. Everything runs through the `g5ht`
command (`uv run --no-sync g5ht ...` from this directory, or activate `.venv`). Heavy steps run
on Slurm with `g5ht slurm <step>`; never run them on a login node.

Contents: [0 Setup](#0-setup) · [1 Registry](#1-the-dataset-registry-datasetstxt) ·
[2 Stage 1](#2-stage-1-confocal-steps-17) · [3 Nose annotation](#3-nose-annotation-manual) ·
[4 Stage 2](#4-stage-2-confocal-steps-811) · [5 Benchmark](#5-registration-benchmark-optional) ·
[6 WHOLISTIC](#6-wholistic-fine-tuning-gpu) · [7 Zarr](#7-zarr-export--metadata) ·
[8 NIR](#8-nir-behaviour-pipeline) · [9 ROIs](#9-rois-labelme) · [10 Encounter](#10-encounter-label) ·
[11 Preprocess](#11-preprocessing) · [12 Validation](#12-validation-and-status) ·
[A Velocity bug](#appendix-a-the-velocity-bug-and-the-backfill) · [B Outputs](#appendix-b-per-dataset-output-directory) ·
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
`fixed_frame_montage.png` (straight, sharp reference), then §12 validation.

---

## 5. Registration benchmark (optional)

Per-dataset sweep of elastix presets, selection, then the WHOLISTIC sweep on the selected
elastix output (`sweep → strategies → select → wh:@selected + blur:@selected → aggregate`).

```bash
g5ht benchmark -- launch --dataset <dir>               # dependent Slurm chain (args after -- go to registration.benchmark)
g5ht benchmark -- launch --dataset <dir> --dry-run     # print the chain
g5ht benchmark -- select --dataset <dir>               # sub-commands: frames, existing, run, select, aggregate, launch
```

Outputs go to `$G5HT_REG_EVAL_DIR/<dataset>/` (`selected_preset.json`, `selected_wholistic.json`,
`report.md`, figures). `g5ht presets` shows the selections; `auto` presets in §4/§6 use them.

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
g5ht nir pumps --nd2 …                                 # automatic pumping detection -> nir/pumps_detected.csv
g5ht nir flip --nd2 … --from-csv nir/orient_manual.csv # apply flips chosen in the widget
```

Outputs in `<dataset>/nir/`: `nir_rez.h5` (format_version 2), `sync_results.h5`,
`nir_params.json`, `orient_check.csv/.png`, figures, the NIR video, `pumps_detected.csv`
(hand labels in `pumps.csv` win when present).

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
g5ht roi export --nd2 …          # fixed-frame RFP z-slices -> <dataset>/fixed_png/fixed_zNN.png (+ README.txt)
# download fixed_png/, label in labelme (polygons; labels below), upload the fixed_zNN.json files back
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

The Studio runs on a compute node; forward the port
(`ssh -L 8050:<node>:8050 …`). After changing the label re-run stage B (§11, `--stages signal`).
The data tour notebook also plots the encounter against pumping/speed for a quick visual check.

---

## 11. Preprocessing

Two stages. **extract** (heavy, cached): background subtraction, RFP references, ZNCC, tissue
mask, 3×3 binning of (x,y) → `preprocess/extract.zarr`. **signal** (minutes): frame QC, noise model,
misregistration flags, motion correction, pre-encounter + percentile baselines, gap filling,
zero-phase filtering, voxel validity, QC report → `preprocess/preprocessed.zarr` (schema 2) +
`preprocess/qc/{report.html, summary.json, qc_report.txt, encounter_suggestion.json}`.

```bash
g5ht slurm preprocess                                   # extract + signal (2 h, 8 cpu, 64 G)
g5ht slurm preprocess --time 1:00:00 --mem 24G -- --stages signal      # stage B only
g5ht preprocess --nd2 … --set correction=regress_local  # parameter overrides (saved with --save-params)
g5ht preprocess --nd2 … --reg-type registered_elastix   # when WHOLISTIC was skipped
```

Defaults worth knowing: motion correction `correction=regress_rfp_modes`, baselines estimated
per region (`baseline_space=group`), primary R₀ = pre-encounter window (a global-percentile R₀
variant is kept too). Behaviour on the volume clock is stored alongside: `beh_velocity`,
`beh_speed`, `beh_reversal`, `beh_pumping`, `beh_posture_*` (schema 2, `schema_minor` 1). Load with
`from g5ht_processing.preproc import load_preprocessed; pp = load_preprocessed(nd2)`.

Check `qc/report.html` first (bad-frame fraction, baseline map, encounter changepoints). Then
§10 if the encounter label is missing/disputed, then re-run `--stages signal`.

---

## 12. Validation and status

```bash
g5ht slurm validate                      # <dataset>/validation/: summary.csv, verdict.txt, one figure per step, movies
g5ht slurm validate -- --movies-only     # just the four full-length registered movies (1 h, 16 G)
g5ht status --out status.csv             # one row per recording under the data root: what exists, verdicts, versions
```

Registration is scored on every volume (`validation/registration/registration_per_frame.csv`,
`*_worst_frames.png`). Review `verdict.txt` before preprocessing.

---

## Appendix A: the velocity bug and the backfill

Before this version the NIR pipeline computed the world position of a DLC body point as
`stage + (pixel − centre)·mm/px`. The image moves **with** the stage, so the correct position is
`stage − (pixel − centre)·mm/px`. A compensating minus sign in the old velocity projection hid
half of the error, leaving the in-frame (tracking-residual) term with the wrong sign. Affected:
`nir_rez.h5:locomotion/*` (velocity, reversal_mask, pos_*_mm) and
`preprocessed.zarr:beh_velocity / beh_speed` of every dataset processed before the fix.
Pumping and posture do not depend on position and were fine.

The corrected definition (this package):

```
world = stage − (feature_px − centre_px) · mm_per_px
facing = unit(world[nose] − world[grinder])
velocity(t) = (world_metacorpus(t+k) − world_metacorpus(t−k)) / (t_{t+k} − t_{t−k}) · facing(t)   (k ≈ 1 s)
speed = ‖…‖ ;  reversal = velocity < −0.01 mm/s for ≥ 1 s
```

The stage position is logged slower than the 20 fps camera (≈ 39 % of NIR frames have no stage
sample, median gap 0.1 s), so the stage track is linearly interpolated over gaps ≤ 1 s
(`Params.stage_max_gap_s`) and low-confidence DLC dropouts over gaps ≤ 0.25 s before the
difference is taken; longer gaps stay NaN. Without this a ±1 s central difference is NaN on
three quarters of the frames and no reversal ever lasts 1 s.

Backfill already-processed datasets (light; keeps the old group as `locomotion_v1_buggy`):

```bash
g5ht slurm nir-locomotion --dry-run                       # what would change
g5ht slurm nir-locomotion                              # rewrite locomotion/*, format_version -> 2
g5ht slurm preprocess --time 1:00:00 --mem 24G -- --stages signal                    # regenerate beh_*
```

Analysis caches built from the old `beh_velocity` (e.g. `g5ht-analysis/notebooks/norm_decode_cache/*.npz`)
must be rebuilt afterwards.

## Appendix B: per-dataset output directory

| Path | Produced by |
|---|---|
| `shear_corrected/`, `channel_aligned/`, `bleach_corrected/` | stage 1 steps 1–3 (≈47 GB each) |
| `mip_bleach_corrected.tif/.mp4`, `means.png`, `z_selection.csv` | steps 4–5 |
| `label.tif`, `frames.json`, `spline.json`, `dilated.tif` | steps 6–7 |
| `orient_nose.csv`, `oriented.json`, `oriented_flips.csv` | nose annotation, step 8 |
| `warped/`, `masks/`, `fixed_NNNN.tif`, `fixed_mask_NNNN.tif`, `fixed_frame.txt` (pin) | steps 9–10 |
| `registered_elastix/`, `registered_elastix_masks/` | step 11 |
| `registered_finetuned/` | WHOLISTIC |
| `registered_<type>.zarr`, `metadata.json` | `g5ht zarr`, `g5ht metadata` |
| `nir/` (`nir_rez.h5`, `sync_results.h5`, `orient_check.*`, `pumps*.csv`, video) | `g5ht nir` |
| `fixed_png/`, `roi.tif`, `roi_overlay.png`, `quantified_roi.*` | `g5ht roi` |
| `qc/encounter.json` | `g5ht encounter`, Studio |
| `preprocess/` (`extract.zarr`, `preprocessed.zarr`, `params.json`, `annotations.json`, `qc/`) | `g5ht preprocess` |
| `validation/` | `g5ht validate` |
| `processing_params.json` | you (per-dataset PipelineConfig overrides) |

## Appendix C: parameters

`g5ht_processing/config.py:PipelineConfig` holds every stage-1/2/NIR/export parameter with its
default; override per dataset in `<dataset>/processing_params.json` or per run with
`--set field=value`. Preprocessing parameters are `preproc/params.py:PreprocParams`
(`<dataset>/preprocess/params.json`, `g5ht preprocess --set k=v`). Imaging constants
(voxel size 0.36 × 0.36 × 1.08 µm, 41 planes, 1/0.533 vol/s) live in `common/imaging.py`.

## Appendix D: Slurm defaults

`g5ht slurm <step>` (`--time/--cpus/--mem/--gpus/--partition/--max-concurrent/--after/--dry-run`
override; partition `ou_bcs_normal`, or `ou_bcs_normal,mit_normal` for the light CPU steps):

| step | section | time | cpus | mem | gpu |
|---|---|---|---|---|---|
| stage1 | STAGE1 | 5:00:00 | 32 | 32G | none (h100:1 optional) |
| stage2 | STAGE2 | 20:00:00 | 32 | 32G | none |
| register | STAGE2 | 4:00:00 | 16 | 32G | none (50 volumes / task) |
| wholistic | WHOLISTIC | 2:00:00 | 16 | 32G | h100:1 |
| zarr | MAKE_ZARR | 0:30:00 | 4 | 10G | none |
| nir | NIR | 3:00:00 | 16 | 64G | h100:1 |
| nir-locomotion | PREPROCESS | 0:20:00 | 4 | 8G | none |
| validate | VALIDATE_REGISTRATION | 2:00:00 | 32 | 32G | none |
| preprocess | PREPROCESS | 2:00:00 | 8 | 64G | none |
| roi-quantify | PREPROCESS | 0:30:00 | 4 | 16G | none |

Logs: `slurm/logs/<job>_<array>_<task>.{out,err}`; manifests: `slurm/manifests/`.
