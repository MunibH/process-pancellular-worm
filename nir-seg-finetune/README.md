# nir-seg-finetune (`nirseg`)

Finetuning and validating the NIR worm-segmentation UNet used by
`g5ht-pipeline/nir/nir_segment.py`. Everything that used to be spread over
`g5ht-pipeline/segment/`, `nir_v2.ipynb`, `SegElegan/SAM.ipynb` and a PowerShell
script now lives here as one package with one CLI.

```
extract ──> sam ──> [hand cleanup in labelme] ──> build ──> train ──> validate / cv / video-qc
   ▲                                                                              │
   └──────────────────── hard_frames.csv (frames the current model gets wrong) ◄──┘
```

## Notebook (interactive, on a GPU node)

`finetune_nir_seg.ipynb` runs the whole loop with the g5ht-pipeline kernel:

- status and train/val/test roles per recording (`<labels>/_splits.json`)
- automatic extraction (uniform / random / hard-frame CSV) and manual extraction with an
  interactive frame picker that draws the current model's mask
- SAM, run automatically in SegElegan's venv when the kernel lacks `segment_anything`
- the labelme round trip: a zip of unreviewed frames plus scp/labelme commands for your
  local machine, then import of the cleaned zip (validated, backed up, marked *reviewed*)
- build, train, validation against the current pipeline weights, optional LORO CV,
  video QC feeding back into the picker, diagnose, and an opt-in deploy cell

Every section reads its inputs from disk, so it can be re-run after a kernel restart.
SAM labels that were never reviewed are excluded from training (`not_reviewed` flag).

## CLI

Run from this directory with the pipeline's venv (it has torch + CUDA):

```bash
PY=../g5ht-pipeline/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # on the login node
$PY -m nirseg --help
```

The `sam` step needs `segment_anything`, which is only in SegElegan's venv:
`/home/munib/code/SegElegan/.venv/bin/python -m nirseg sam ...` (run from this directory).

## Steps

| # | command | in → out |
|---|---------|----------|
| 0 | `status` | per-recording progress (extracted / SAM / reviewed / curated / split) |
| 1 | `extract --dataset D [--n 100 --mode uniform\|random \| --frames F... \| --frames-csv hard_frames.csv]` | `<DATA>/<date>/D.h5` → `raw_frames/D/<frame>.png` |
| 2 | `sam --dataset D` | raw PNGs → `nir_seg_training_data/D/<frame>.{png,json}` (+ `_sam_previews/D/`) |
| – | `export-labels --datasets D` → zip + commands; fix polygons in **labelme** locally; `import-labels cleaned.zip` | `_handoff/{outbox,inbox,backups}`, `_handoff/reviewed.csv` |
| 3 | `build [--datasets ...]` | all labelled recording dirs → `curated/{images,masks}/D__<frame>…`, `manifest.csv`, `qc/` |
| 4 | `train [--test-datasets R] [--epochs 30] …` (or `sbatch slurm/finetune.sh …`) | → `runs/<ts>/weights.pt` + validation |
| 5 | `validate --weights old=… new=… [--run runs/<ts> --part test]` | → per-frame/per-recording metrics + figures |
| 6 | `cv --list`; `sbatch --array=0-9 slurm/cv.sh runs/cv1`; `cv-summary runs/cv1` | leave-one-recording-out estimate |
| 7 | `video-qc --dataset D --step 2 --weights old=… new=…` | label-free QC on a full recording → `hard_frames.csv` |
| – | `diagnose` | weights × normalization modes (sanity check for a new init checkpoint) |

Default paths are in `nirseg/paths.py`. Every one can be overridden with a flag.
Sub-directories of the label root that start with `_`, `unlabeled_` or `combined` are ignored.

## Deploying new weights

`weights.pt` is a plain state dict, the format `nir_segment.load_model` expects
(checked: the pipeline loads it). Point the pipeline at it, e.g. in `nir/params.py` or
per run: `p.segmentation_weights = '.../nir-seg-finetune/runs/<ts>/weights.pt'`.
Nothing here overwrites `g5ht-pipeline/segment/*.pt`. Copy a run's weights there by hand
once you have accepted it.

## Validation (new)

All validation runs inference the way the pipeline does: per-frame z-score of the
full, unpadded 732×968 frame, then a 0.5 threshold. The numbers therefore carry over.

**Per-frame metrics** (`nirseg/metrics.py`):

- `dice`, `iou`, `boundary_f1` (2 px tolerance), `hd95_px`.
- `dice_clean`: Dice after the pipeline's `clean_mask` (largest component, holes filled).
  This is what the skeleton is built from.
- `n_components`, `area_ratio`.
- `centerline_dist_px`: symmetric mean distance between predicted and label skeletons.
- `skel_len_rel_err`.
- `failure` = empty prediction, `dice_clean < 0.8`, or skeleton length off by more than 25%.

**Splits by recording.** The old dataset renamed everything to `image_000123.png`
and split frames at random. That put frames from the same recording, often only a
few seconds apart, in both train and val, so the reported val Dice (0.979 for
`_FINETUNED.pt`) is optimistic. `build` keeps `dataset__frame` names. `train` holds out
whole recordings for val (used for epoch selection) and, optionally, for test (never
used for selection). `--split-mode random` reproduces the old behaviour if you want to compare.

**Reports** are written to `validation/<part>/` of a run, or to `--out`:

- `overall.csv`: frames pooled, plus recording-averaged (`*_recavg`).
- `by_recording.csv` / `.png`.
- `paired.csv` / `.png`: per recording, how many improved or got worse against the reference model.
- `thresholds.csv` / `.png`: Dice against threshold.
- `worst_<model>.png`: the lowest-`dice_clean` frames, label in orange and prediction in blue.

**LORO CV** (`cv`) answers "how well does this recipe do on a recording it has never
seen?" with one fold per recording.

**`video-qc`** needs no labels. It streams a recording and flags these frames:

- empty masks
- fragmented masks (largest component < 95% of foreground)
- area or skeleton-length jumps
- flicker (IoU with the previous frame < 0.6)
- disagreement between models

The flagged frames go to `hard_frames.csv`, which you feed back into
`extract --frames-csv` so the next labelling round targets the failures.

### First look (2026-11-05, CPU, scratch subset)

These are two recordings: fedpatch worm002 (15 labelled frames) and ADF-TeTx worm005
(16 frames). Both are probably in `_FINETUNED.pt`'s training set (it postdates the
520-frame dataset), so treat the numbers as optimistic.

| model | Dice | dice_clean | boundary F1 | centerline median (px) | failure rate |
|---|---|---|---|---|---|
| `_0310` (pretrained) | 0.864 | 0.914 | 0.58 | 3.4 | 32% |
| `_FINETUNED` | 0.959 | 0.939 | 0.86 | 1.2 | 3% |

The one finetuned failure is the important case. In worm005 frame 0 the model also
segments a long straight object (a slide edge or fiber), and that object wins the
largest-component vote: `dice_clean` = 0 even though plain Dice is 0.62. `video-qc` on
frames 0–400 of that recording shows the finetuned model tracking that object for frames
0–36 (skeleton ≈ 750 px and straight, largest fraction ≈ 0.5) before it snaps back to the
worm. Frames like these are what the next labelling round should target.

## Where the old code went

| old | new |
|---|---|
| `nir_v2.ipynb` "SAVE FRAME PNGs for SegElegan" | `nirseg/extract.py` |
| `SegElegan/SAM.ipynb` (SAM setup, worm filtering, labelme export) | `nirseg/sam_label.py`, `nirseg/worm_filter.py`, `nirseg/labelme_io.py` |
| `segment/combine_data.ps1` + `finetune_nir_segment.ipynb` mask cells | `nirseg/build.py` (keeps recording names, adds QC) |
| `segment/nir_segment_dataloader.py` | `nirseg/data.py` |
| `nir/nir_preprocess.py` | `nirseg/preprocess.py` |
| `segment/unet_model.py`, `unet_part.py` | `nirseg/model.py` (same state-dict layout) |
| `segment/finetune_nir_segment.py`, `train_nir_segment.py` | `nirseg/train.py`, `nirseg/losses.py` |
| `segment/diagnose_preprocessing.py` | `nirseg/diagnose.py` |
| `finetune_nir_segment.ipynb` training-log plot | `figures.plot_history` → `runs/<ts>/curves.png` |

The originals were left in place: `g5ht-pipeline` still imports `segment.unet_model`
and reads the weights from `segment/`.

### Behaviour changes from the old training script

- Normalization runs on the full frame *before* padding or cropping, which matches inference.
  The old code z-scored the padded frame, or the crop.
- BatchNorm freezing is re-applied after every `model.train()` instead of monkeypatching `train`.
- The best epoch is chosen on val hard-Dice (`--select-on loss` for the old behaviour).
- There is no interactive prompt, so it is safe under Slurm. Weights are always saved to the run
  dir, and `summary.json` and `validation/` record whether they beat the init weights.
- Labelme polygon vertices are rounded rather than truncated when rasterized.

## Tests

`$PY tests/test_nirseg.py` (or `pytest tests/` where pytest is installed) uses
synthetic data only (about 1 min on CPU). It covers preprocessing, model I/O at odd sizes,
the labelme round-trip, the metrics, worm-versus-bubble filtering, leak-free splits,
`build` QC flags, and train → validate and video-qc smoke runs.
