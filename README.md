# g5ht

End-to-end processing and analysis for whole-brain **GRAB-5HT (g5ht)** confocal recordings
in freely moving *C. elegans*, with simultaneous NIR behavior imaging.

Raw `.nd2` recordings go through five phases:

1. **Pipeline processing:** denoising, shear and channel correction, segmentation, worm
   straightening and elastix registration to a fixed reference volume (`g5ht-pipeline`).
2. **Fine-tuning:** GPU WHOLISTIC patch-wise optical-flow registration
   (`wholistic_registration`).
3. **Packaging and validation:** registered TIFFs become a Zarr store, NIR behavior is
   synced and processed, and registration is validated (`g5ht-pipeline`).
4. **Preprocessing:** ratiometric dR/R0 preprocessing with reliability QC (`g5ht-analysis`).
5. **Analysis:** behavior ↔ 5-HT analyses and registration-quality checks (`g5ht-analysis`).

The three sub-projects used to be separate checkouts under `~/code/`. They now live together
here, but each keeps its **own git repository and its own `uv` virtualenv**.

---

## Directory structure

```
g5ht/
├── README.md                    ← you are here
├── g5ht.code-workspace          ← VS Code workspace with all three projects + DATA
├── g5ht_common/                 ← shared, stdlib-only helpers (importable from every venv)
│   ├── paths.py                 ←   REPO_ROOT, PIPELINE_DIR, DATASETS_TXT, NOISE_TIF, SEGMENT_DIR
│   └── datasets.py              ←   datasets.txt parsing, dataset_dir / get_output_dir
│
├── g5ht-pipeline/               ← [git] confocal processing, Zarr export, NIR, validation
│   ├── datasets.txt             ←   ★ the dataset registry used by EVERY stage (see below)
│   ├── pipeline.ipynb           ←   step-by-step single-dataset walkthrough (steps 1–12)
│   ├── annotate_nose.ipynb      ←   interactive nose annotation (between stage 1 and 2)
│   ├── nir_v2.ipynb             ←   interactive NIR behavior pipeline
│   ├── parbatch/                ←   Slurm array launchers (launch_*.py → submit_*.sh → run_*.py)
│   ├── batch_pipeline_stage1.py ←   stage 1 driver: steps 1–7 (per dataset)
│   ├── batch_pipeline_stage2.py ←   stage 2 driver: steps 8–11 (per dataset)
│   ├── shear_correct.py, get_channel_alignment.py, median_channel_alignment.py,
│   │   apply_channel_alignment.py, bleach_correct.py, mip.py, drift_estimation.py,
│   │   segment_torch.py, spline.py, orient.py, warp.py, select_fixed.py, reg.py
│   │                            ←   one module per pipeline step (each has a sys.argv main())
│   ├── tiff_to_zarr.py          ←   registered TIFF series → <reg_type>.zarr
│   ├── validate_processed_output.py ← per-dataset QC figures/metrics (validation/)
│   ├── check_status.py          ←   CSV report of processing status for every .nd2
│   ├── nir/                     ←   NIR behavior package: sync, segmentation, orient, locomotion, posture
│   ├── segment/                 ←   segmentation model code + weights (DeepLab MIP, U-Net NIR)
│   ├── utils.py, plot_utils.py, grid_utils.py, benchmark*.py, quantify_roi*.py, ...
│   ├── elx_files/  noise/       ←   elastix templates, camera noise reference
│   └── scripts/  data_transfer/ ←   ad-hoc helper notebooks / transfer notes
│
├── wholistic_registration/      ← [git] WHOLISTIC non-rigid registration (fine-tuning)
│   ├── wholistic_g5ht.py        ←   g5ht driver: registered_elastix/ → registered_finetuned/
│   ├── wholistic_g5ht.ipynb     ←   interactive version
│   ├── parbatch/                ←   Slurm GPU array launcher
│   └── src/wholistic_registration/  ← upstream WHOLISTIC library (installed by `uv sync`)
│
└── g5ht-analysis/               ← [git] preprocessing + analysis
    ├── batch/                   ←   Slurm array launcher for preprocessing
    ├── run_preprocess.py        ←   CLI: preprocess one dataset / a datasets.txt section
    ├── preprocess_steps/        ←   step0 (config) … step5 (save) preprocessing pipeline
    ├── preprocess_tools/        ←   params, I/O, reliability QC, figures, mpl QC viewer
    ├── preprocess.py, preprocess_methods.py, validate_preprocessing.py
    │                            ←   preprocessing primitives + method comparisons
    ├── run_behavior_analysis.py / .ipynb ← behavior ↔ 5-HT analysis driver
    ├── behavior/                ←   analysis library used by run_behavior_analysis
    ├── nir/                     ←   behavior loading (aggregate.py) + Dash QC app (nir/qc)
    ├── cluster.py, cluster_v2.py, decompose.py ← clustering / PCA / ICA
    ├── *.ipynb                  ←   QC dashboards and dated analysis notebooks
    └── notebooks/               ←   exploratory diffusion / voxel notebooks
```

---

## Environment setup

All three projects need **Python 3.12** and use [`uv`](https://docs.astral.sh/uv/), installed
at `~/.local/bin/uv`. Each project has its own `pyproject.toml` and `uv.lock`, so set them up
one at a time:

```bash
cd ~/code/g5ht/g5ht-pipeline          && uv sync --frozen   # numpy 2.x, itk-elastix, torch, zarr 3, nd2reader
cd ~/code/g5ht/g5ht-analysis          && uv sync --frozen   # + dash/plotly for the QC app
cd ~/code/g5ht/wholistic_registration && uv sync --frozen   # torch + cupy-cuda12x (needs an NVIDIA GPU), zarr 2
```

* Run things with `uv run --no-sync python ...` from inside the project directory, as the
  Slurm scripts do. `--no-sync` skips re-resolving the environment on every array task.
* Check that the WHOLISTIC GPU stack works from an interactive GPU job:
  ```bash
  nvidia-smi
  uv run python -c "import torch; print(torch.cuda.is_available())"
  uv run python -c "import cupy; cupy.zeros(3).sum(); print('cupy OK')"
  ```
* `g5ht_common` needs no installation. Entry points put the repo root on `sys.path`, and
  `g5ht-pipeline/utils.py` and `g5ht-analysis/utils.py` re-export its helpers. Any notebook
  that does `import utils` therefore gets `utils.parse_datasets`, `utils.DATASETS_TXT` and so on.
* Open `g5ht.code-workspace` in VS Code. Notebooks must run with their own folder as the
  working directory (the workspace sets `jupyter.notebookFileRoot` to do this), because they
  import sibling modules such as `utils`.

> **After moving the repo:** a `uv` venv records its absolute location in `bin/activate` and
> in console-script shebangs. `.venv/bin/python` keeps working after a move, but if
> `source .venv/bin/activate` or a console script misbehaves, recreate the venv with
> `rm -rf .venv && uv sync --frozen`.

---

## The dataset registry: `g5ht-pipeline/datasets.txt`

Every launcher and notebook selects its datasets from **sections** of this one file. A
section starts at a `# NAME` header and runs until the next line starting with `#`. Each
entry is the absolute path to an `.nd2` file. An optional trailing `(note)` is ignored, and
entries whose file does not exist are skipped.

```
# STAGE1
/orcd/data/flavell/001/g5ht/DATA/20260714/date-20260714_strain-EXg5HT-NSMT_condition-starvedpatch_worm005.nd2  (dim)
```

To process a dataset, move its line from section to section as it progresses. These are the
sections that code reads:

| Section | Consumed by | Phase |
|---|---|---|
| `STAGE1` | `parbatch/launch.py --stage 1`, `batch_pipeline_stage1.py` | 1 |
| `ORIENT` | `annotate_nose.ipynb`, `pipeline.ipynb` (nose annotation) | 1 |
| `STAGE2` | `parbatch/launch.py --stage 2`, `batch_pipeline_stage2.py` | 1 |
| `WHOLISTIC` | `wholistic_registration/parbatch/launch_wholistic.py` | 2 |
| `MAKE_ZARR` | `parbatch/launch_zarr.py` | 3 |
| `NIR` | `parbatch/launch_nir.py`, `nir_v2.ipynb` | 3 |
| `VALIDATE_REGISTRATION` | `parbatch/launch_validation.py` | 3 |
| `PREPROCESS` | `g5ht-analysis/batch/launch_preprocess_slurm.py`, `run_preprocess.py` | 4 |
| `DONE` | `g5ht-analysis/zmip_roi_ts.ipynb` | 5 |

Any launcher accepts `--section OTHER` to read a different section, and `--datasets PATH`
(or the `G5HT_DATASETS` environment variable) to use a different registry file.

---

## Execution workflow

All launchers follow the same pattern. Run them **on a Slurm login node, from the project
directory**. Each one:

1. reads a section of `datasets.txt`;
2. writes a timestamped manifest to `parbatch/manifests/` (or `batch/manifests/`);
3. submits `submit_*.sh` as a Slurm **array** with one task per dataset. Each task runs
   `run_*.py --manifest M --index $SLURM_ARRAY_TASK_ID`.

Every launcher supports `--dry-run` (write the manifest and print `sbatch` without submitting),
`--max-concurrent N`, and `--partition/--time/--cpus/--mem/--gpus` overrides. Logs go to
`parbatch/logs/%x_%A_%a.{out,err}`.

### Phase 1: pipeline processing (`g5ht-pipeline`)

```bash
cd ~/code/g5ht/g5ht-pipeline

# Stage 1: steps 1–7   (# STAGE1)
#   1 shear correction  2 channel alignment  3 bleach correction  4 MIP
#   5 drift / z-selection  6 segmentation (DeepLab, GPU optional)  7 spline
uv run --no-sync python parbatch/launch.py --stage 1 --time 5:00:00 --gpus=None
uv run --no-sync python parbatch/launch.py --stage 1 --steps 6 7 --force    # re-run a subset

# Nose annotation   (# ORIENT): open annotate_nose.ipynb, click the nose on frame 0
#   (plus any frames that need help) → writes <dataset>/orient_nose.csv

# Stage 2: steps 8–11   (# STAGE2)
#   8 orient  9 warp (straighten)  10 select fixed frame  11 elastix register
uv run --no-sync python parbatch/launch.py --stage 2 --time 20:00:00
```

`pipeline.ipynb` runs the same steps interactively for one recording. Use it for debugging
and for choosing parameters. The serial drivers `batch_pipeline_stage{1,2}.py` remain for
running without Slurm.

### Phase 2: WHOLISTIC fine-tuning (`wholistic_registration`, GPU)

```bash
cd ~/code/g5ht/wholistic_registration
uv run --no-sync python parbatch/launch_wholistic.py                       # (# WHOLISTIC)
uv run --no-sync python parbatch/launch_wholistic.py --time 10:00:00 -- --overwrite
uv run --no-sync python parbatch/launch_wholistic.py -- --limit 10 --smooth-penalty 0.2   # args after -- go to wholistic_g5ht.py
```

Reads `<dataset>/registered_elastix/*.tif`, `masks/` and `fixed_*.tif`, and writes
`<dataset>/registered_finetuned/`. To run one dataset directly:
`uv run python wholistic_g5ht.py --dataset <dataset_dir> --gpu 0 [--limit 10]`.

### Phase 3: Zarr export, NIR and sync, validation (`g5ht-pipeline`)

```bash
cd ~/code/g5ht/g5ht-pipeline
uv run --no-sync python parbatch/launch_zarr.py                            # (# MAKE_ZARR) → <dataset>/registered_finetuned.zarr
uv run --no-sync python parbatch/launch_zarr.py --reg-type registered_elastix
uv run --no-sync python parbatch/launch_nir.py --time 3:00:00 --gpus h100:1     # (# NIR) sync + NIR segmentation + behavior
uv run --no-sync python parbatch/launch_validation.py                      # (# VALIDATE_REGISTRATION) → <dataset>/validation/
```

* The NIR pipeline (`nir/nir_pipeline.py`) runs **sync → segmentation → spline → head/tail
  orientation → locomotion → posture** and writes `<dataset>/nir/nir_rez.h5`.
  `nir_v2.ipynb` is the interactive version.
* Validation writes `validation/summary.csv` plus one figure per step (shear, channel, bleach,
  MIP, segmentation, spline, orient, warp, fixed, registration, fine-tuned). Review it before
  preprocessing.
* Zarr metadata (baseline/encounter frames, bad frames) is added in `pipeline.ipynb` §12 and
  `add_zarr_metadata.ipynb`.

### Phase 4: batch preprocessing (`g5ht-analysis`)

```bash
cd ~/code/g5ht/g5ht-analysis
uv run --no-sync python batch/launch_preprocess_slurm.py                    # (# PREPROCESS)
uv run --no-sync python batch/launch_preprocess_slurm.py --reg-type registered_finetuned --no-figures
uv run --no-sync python run_preprocess.py /path/to/recording.nd2            # one dataset, locally
```

Launcher flags it doesn't recognise are forwarded to `run_preprocess.py`. The pipeline is
`preprocess_steps`:

`step0` config → `step1` load zarr → `step2` registration-reliability QC → `step3` mask →
`step4` ratio, dR/R0, filtering → `step5` save.

Outputs go to `<dataset>/preprocess/` (`preprocessed.zarr`, `qc/summary.json`,
`qc/qc_report.txt`, figures).

### Phase 5: analysis and registration QC (`g5ht-analysis`)

* `run_behavior_analysis.py` / `.ipynb`: behavior ↔ extracellular 5-HT analysis. Every
  `behavior.analysis.Config` field is also a CLI flag:
  `uv run --no-sync python run_behavior_analysis.py <nd2> --skip-pixel --n-jobs 8`
* `preprocess_qc_dash.ipynb`, `preprocess_qc_walkthrough.ipynb`, `data_viewer.ipynb`, and
  `python -m nir.qc ...` (Dash app; works over SSH port-forwarding): check registration and
  fine-tuning quality.
* `validate_preprocessing.py`, `cluster*.py`, `decompose.py`, and the dated
  `analysis_*/preprocess_*` notebooks: method comparisons and exploratory analyses.

---

## Configuration and conventions

**Per-dataset output directory.** Outputs for `/…/DATE/name.nd2` are written next to it in
`/…/DATE/name/` (`g5ht_common.datasets.dataset_dir`). Inside that directory:

| Path | Produced by |
|---|---|
| `shear_corrected/`, `channel_aligned/`, `bleach_corrected/` | steps 1–3 (≈47 GB each; the first two can be deleted afterwards) |
| `mip_bleach_corrected.tif`, `means.png`, `focus.png`, `z_selection.csv` | steps 4–5 |
| `label.tif`, `frames.json`, `spline.json`, `dilated.tif` | steps 6–7 |
| `orient_nose.csv`, `oriented.json` | nose annotation, step 8 |
| `warped/`, `masks/`, `fixed_NNNN.tif`, `fixed_mask_NNNN.tif` | steps 9–10 |
| `registered_elastix/` | step 11 |
| `registered_finetuned/` | WHOLISTIC |
| `registered_finetuned.zarr` | `tiff_to_zarr.py` |
| `nir/nir_rez.h5` | NIR pipeline |
| `validation/` | `validate_processed_output.py` |
| `preprocess/` | `g5ht-analysis` preprocessing |

Plan for **about 200 GB of scratch space per recording** while it is being processed.

**Key parameters**

| Where | Parameter | Meaning |
|---|---|---|
| `batch_pipeline_stage1.py`, `pipeline.ipynb` | `STACK_LENGTH = 41` | z-slices per volume |
| | `z2keep` | drops the 2 unstable piezo slices: the last two before 2025-12-01, the first two after |
| `g5ht_common/paths.py` | `NOISE_TIF` | camera noise reference used for denoising |
| `segment_torch.py` | `CHECKPOINT` | DeepLabV3+ MIP segmentation weights (`segment/*.pth`) |
| `nir/params.py` (`Params`) | `segmentation_weights`, frame rates, spline/posture settings | NIR pipeline configuration; `g5ht-analysis/nir/params.py` mirrors it |
| `wholistic_g5ht.py` | `--registered-subdir registered_elastix`, `--ref-channel 1` (RFP), `--sensor-channel 0` (GFP), `--iter 10`, `--smooth-penalty 0.08` | fine-tuning settings |
| `run_preprocess.py` | `--reg-type registered_finetuned` | which registered Zarr to preprocess |
| `preprocess_tools/params.py` | `PreprocConfig`, `ReliabilityConfig` | crop, smoothing/binning, reliability thresholds |
| `behavior/analysis.py` | `Config` | analysis windows, lags, shuffles, detrending |

**Slurm defaults** (all partitions default to `ou_bcs_normal`):

| Launcher | time | CPUs | mem | GPU |
|---|---|---|---|---|
| `launch.py --stage 1` | 3:00:00 | 32 | 32G | h100:1 (use `--gpus=None` for CPU) |
| `launch.py --stage 2` | 3:00:00 (usually run with 20:00:00) | 32 | 32G | none |
| `launch_wholistic.py` | 2:00:00 | 16 | 32G | h100:1 |
| `launch_zarr.py` | 0:30:00 | 4 | 10G | none (`ou_bcs_normal,mit_normal`) |
| `launch_nir.py` | 3:00:00 | 16 | 64G | h100:1 |
| `launch_validation.py` | 1:00:00 | 8 | 10G | none |
| `launch_preprocess_slurm.py` | 1:00:00 | 8 | 256G | none |

**Environment variables.** `G5HT_DATASETS` overrides the registry path. `PIPELINE_DIR`,
`WHOLISTIC_DIR` and `REPO_DIR` are exported to the Slurm scripts by the launchers. When a
script is submitted by hand they default to the directory `sbatch` was run from.

**Paths.** Repository files are resolved relative to the code, through `g5ht_common.paths` or
`Path(__file__)`, so the checkout can live anywhere. The only absolute paths left are data
locations on the cluster (`/orcd/data/flavell/001/...`) and sibling checkouts that are not
part of this repo (`~/code/SegElegan`, `~/code/swt`).
