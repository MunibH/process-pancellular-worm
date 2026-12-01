
# key issues with current datasets that could probably be resolved with improving registration or collecting new data
1. recording length too short
2. no good baseline period, because pre-encounter activation already there when recording starts
3. anterior/posterior registration errors
4. body wall registration errors
5. pick relatively bright worms that are appropriate age
   1. consistentcy in age is probably important


# 2026-11-02
This is likely outdated, see the `README` and `GUIDE` files in `g5ht-processing/` which now holds all the data processing code

Latest processing code is in `g5ht-processing/`. 

Latest analysis code is in `g5ht-analysis-v2/`.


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
4. **Preprocessing:** clean per-voxel dR/R0 with bad-frame/voxel masks, encounter-aligned baselines and the Preprocess Studio app (`g5ht-analysis/g5ht_preproc`).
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
│   ├── datasets.py              ←   datasets.txt parsing, dataset_dir / get_output_dir
│   └── imaging.py               ←   voxel size (0.36, 0.36, 1.08) µm and z ratio 3.0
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
│   ├── registration/            ←   elastix presets, registration benchmark + selection (README.md)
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
    ├── g5ht_preproc/            ←   two-stage preprocessing package (extract → signal), QC report,
    │                                annotate CLI, Preprocess Studio web app (g5ht_preproc/app)
    ├── g5ht_dimred/             ←   validated dimensionality reduction (PCA/ICA/parcels/DMD/complex PCA),
    │                                spatiotemporal dynamics, cross-dataset comparison (run_dimred.py)
    ├── archive/dimred_v0/       ←   archived decompose.py / cluster*.py / coherence clustering
    ├── tests/                   ←   synthetic-data tests for g5ht_preproc and g5ht_dimred
    ├── legacy/                  ←   superseded preprocess.py / preprocess_steps / validate_preprocessing.py
    ├── preprocess_methods.py, preprocess_tools/
    │                            ←   older primitives kept for notebooks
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
cd ~/code/g5ht/g5ht-analysis          && uv sync --frozen   # + dash/plotly for the QC app; installs g5ht_preproc (editable)
cd ~/code/g5ht/wholistic_registration && uv sync --frozen   # cupy-cuda12x[ctk] (GPU; CUDA libs as wheels), zarr 2
```

* Run things with `uv run --no-sync python ...` from inside the project directory, as the
  Slurm scripts do. `--no-sync` skips re-resolving the environment on every array task.
* Check that the WHOLISTIC GPU stack works from an interactive GPU job
  (`srun -p ou_bcs_normal --gpus=1 --time=0:15:00 --pty bash`, then `cd wholistic_registration`):
  ```bash
  nvidia-smi
  uv run --no-sync python -c "from wholistic_registration.utils import CUPY_AVAILABLE; print('GPU:', CUPY_AVAILABLE)"
  ```
  WHOLISTIC refuses to run without a GPU (see `wholistic_registration/docs/gpu_setup.md`).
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
#   step 11 uses each dataset's benchmarked elastix preset ('auto', the default; 'baseline' without a benchmark)
uv run --no-sync python parbatch/launch.py --stage 2 --time 20:00:00
#   faster: steps 8-10 per dataset, then step 11 as a Slurm array over chunks of 50 volumes
uv run --no-sync python parbatch/launch.py --stage 2 --steps 8 9 10 --time 6:00:00
uv run --no-sync python parbatch/launch_register.py
```

Registration (elastix here, WHOLISTIC fine-tuning of the elastix output in phase 2) has named,
benchmarked presets and a per-dataset benchmark: see
[`g5ht-pipeline/registration/README.md`](g5ht-pipeline/registration/README.md). Step 11 also writes
`registered_elastix_masks/` (each frame's worm mask moved by the same transform).
`launch.py --stage 2 --list-reg-presets` shows the presets and each dataset's selection.
The voxel size is **0.36 × 0.36 × 1.08 µm** (x, y, z), defined once in `g5ht_common/imaging.py`.
The ND2 metadata pixel size (0.7715 µm) is wrong; never use it.

`pipeline.ipynb` runs the same steps interactively for one recording. Use it for debugging
and for choosing parameters. The serial drivers `batch_pipeline_stage{1,2}.py` remain for
running without Slurm.

### Phase 2: WHOLISTIC fine-tuning (`wholistic_registration`, GPU)

```bash
cd ~/code/g5ht/wholistic_registration
uv run --no-sync python parbatch/launch_wholistic.py                       # (# WHOLISTIC), --preset auto: each dataset's benchmark selection;
                                                                           # skips datasets where WHOLISTIC adds nothing beyond blur
uv run --no-sync python parbatch/launch_wholistic.py --time 10:00:00 -- --overwrite
uv run --no-sync python parbatch/launch_wholistic.py -- --limit 10 --smooth-penalty 0.2   # args after -- go to wholistic_g5ht.py
```

Reads `<dataset>/registered_elastix/*.tif`, `fixed_*.tif` and `fixed_mask_*.tif`, and writes
`<dataset>/registered_finetuned/`. Needs a GPU (run `uv sync` in `wholistic_registration/` once).
To run one dataset directly, inside a GPU job:
`uv run --no-sync python wholistic_g5ht.py --dataset <dataset_dir> --gpu 0 [--limit 10]`.
WHOLISTIC only refines the elastix output. Presets (`recommended`, `warped-mask`, `legacy`, `auto`)
are described in
[`wholistic_registration/README.md`](wholistic_registration/README.md#using-wholistic-in-the-g5ht-pipeline).
If the benchmark verdict for a dataset is "no WHOLISTIC" (its lncc gain is only resampling blur),
use `--reg-type registered_elastix` downstream instead of `registered_finetuned`.

### Phase 3: Zarr export, NIR and sync, validation (`g5ht-pipeline`)

```bash
cd ~/code/g5ht/g5ht-pipeline
uv run --no-sync python parbatch/launch_zarr.py                            # (# MAKE_ZARR) → <dataset>/registered_finetuned.zarr
uv run --no-sync python parbatch/launch_zarr.py --reg-type registered_elastix
uv run --no-sync python parbatch/launch_nir.py --time 3:00:00 --gpus h100:1     # (# NIR) sync + NIR segmentation + behavior
uv run --no-sync python parbatch/launch_validation.py                      # (# VALIDATE_REGISTRATION) → <dataset>/validation/
uv run --no-sync python parbatch/launch_validation.py --movies-only        # only the full-length registered_*/ *_overlay movies
```

* The NIR pipeline (`nir/nir_pipeline.py`) runs **sync → segmentation → spline → head/tail
  orientation → locomotion → posture** and writes `<dataset>/nir/nir_rez.h5`.
  `nir_v2.ipynb` is the interactive version.
* Validation writes `validation/summary.csv` plus one figure per step (shear, channel, bleach,
  MIP, segmentation, spline, orient, warp, fixed, registration, fine-tuned). Review it before
  preprocessing. Registration (steps 11/12) is scored on **every** volume in one parallel
  pass, which also writes full-length movies (no frame skipping) to
  `validation/registration/` (`registered_elastix.mp4`, `registered_elastix_overlay.mp4`,
  `11_fixed_vs_registered.mp4`) and `validation/finetuned/` (`registered_finetuned.mp4`,
  `registered_finetuned_overlay.mp4`, `12_elastix_vs_finetuned.mp4`). It also writes
  per-volume NCC in `validation/registration/registration_per_frame.csv` and montages of the
  lowest-NCC volumes in `*_worst_frames.png`. `--movies-only` writes just the four standalone
  movies, `registered_<x>.mp4` (red=RFP, green=GFP) and `registered_<x>_overlay.mp4` (magenta=fixed RFP,
  green=registered RFP, so aligned structure looks white), as H.264 to the same folders. It
  touches no metrics or `verdict.txt`. Runtime is set by `/orcd/data` NFS read throughput (each
  registered folder is about 19 GB), so the launcher defaults to 32 parallel readers.
* Zarr metadata (baseline/encounter frames, bad frames) is added in `pipeline.ipynb` §12 and
  `add_zarr_metadata.ipynb`.

### Phase 4: batch preprocessing (`g5ht-analysis`)

```bash
cd ~/code/g5ht/g5ht-analysis
uv run --no-sync python batch/launch_preprocess_slurm.py                    # (# PREPROCESS): extract + signal
uv run --no-sync python batch/launch_preprocess_slurm.py --nd2 /path/worm.nd2   # one dataset
python -m g5ht_preproc.annotate /path/worm.nd2 --encounter 134             # manual step (or use the Studio)
uv run --no-sync python batch/launch_preprocess_slurm.py --stages signal    # re-run stage B only (minutes)
```

`g5ht_preproc` runs in two stages. **extract** is heavy: it subtracts background, computes the
RFP references and ZNCC, builds a generous tissue mask and caches binned channels in
`preprocess/extract.zarr`. **signal** is light: frame QC, the RFP noise model, per-sample
misregistration flags, motion correction, pre-encounter and percentile baselines, gap handling
and zero-phase filtering, the artifact-only voxel mask, and the QC report. Outputs go to
`<dataset>/preprocess/`: `preprocessed.zarr` (schema v2), `qc/report.html`, `qc/summary.json`
and `qc/qc_report.txt`. Load them with `g5ht_preproc.load_preprocessed(nd2)`. The canonical
encounter label is `<dataset>/qc/encounter.json`. Use the Preprocess Studio
(`python -m g5ht_preproc.app`, on a compute node) to inspect, annotate, tune and re-run. See
[`g5ht-analysis/README.md`](g5ht-analysis/README.md) for the full reference.

### Phase 5: analysis and registration QC (`g5ht-analysis`)

* `run_behavior_analysis.py` / `.ipynb`: behavior ↔ extracellular 5-HT analysis. Every
  `behavior.analysis.Config` field is also a CLI flag:
  `uv run --no-sync python run_behavior_analysis.py <nd2> --skip-pixel --n-jobs 8`
* `python -m g5ht_preproc.app` (Preprocess Studio), `preprocess_qc_dash.ipynb`, `data_viewer.ipynb`, and
  `python -m nir.qc ...` (Dash apps; work over SSH port-forwarding): check registration,
  fine-tuning and preprocessing quality.
* `run_dimred.py` / `batch/launch_dimred_slurm.py` / `notebooks/dimred.ipynb` (`g5ht_dimred`): validated
  dimensionality reduction (spatial-scale sweep, SVCA rank, union-of-epochs PCA, ICA, NMF, parcels,
  DMD, complex-PCA propagation, encounter coding directions, global-signal residual; windows
  all/peri/pre/post) → `<dataset>/dimred/<run>/report.html`, `components.h5`, `features.csv`,
  `features_long.csv`, `rois.csv` for behavior models.
* `legacy/validate_preprocessing.py` and the dated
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
| `g5ht_common/imaging.py` | `VOXEL_SIZE_XYZ_UM = (0.36, 0.36, 1.08)`, `Z_RATIO = 3.0` | voxel size used by all registration code |
| `reg.py` / `launch.py --reg-preset` / `$G5HT_REG_PRESET` | `auto` (default: the benchmark selection, else `baseline`), `baseline` (physical voxel size), `baseline_unit` (legacy unit spacing), a preset (`_iso`/`_mask` flavors), `p1>p2` chain, or `auto` | elastix parameters (`registration/elastix_presets.py`) |
| `wholistic_g5ht.py` | `--preset auto` (default: the benchmark selection for the elastix output it was benchmarked on), else `recommended` (smooth penalty 0.2, z ratio 3.0, fixed-frame mask, fold repair 40; the worm001 benchmark winner), `--ref-channel 1` (RFP), `--sensor-channel 0` (GFP) | fine-tuning settings |
| `run_preprocess.py` | `--reg-type`, `--stages`, `--set k=v` | which registered Zarr / stages / parameter overrides |
| `g5ht_preproc/params.py` | `PreprocParams` (+ per-dataset `<dataset>/preprocess/params.json`) | background, binning, frame/voxel QC, correction, baselines, filtering |
| `behavior/analysis.py` | `Config` | analysis windows, lags, shuffles, detrending |

**Slurm defaults** (all partitions default to `ou_bcs_normal`):

| Launcher | time | CPUs | mem | GPU |
|---|---|---|---|---|
| `launch.py --stage 1` | 3:00:00 | 32 | 32G | h100:1 (use `--gpus=None` for CPU) |
| `launch.py --stage 2` | 3:00:00 (usually run with 20:00:00) | 32 | 32G | none |
| `launch_wholistic.py` | 2:00:00 | 16 | 32G | h100:1 |
| `launch_zarr.py` | 0:30:00 | 4 | 10G | none (`ou_bcs_normal,mit_normal`) |
| `launch_nir.py` | 3:00:00 | 16 | 64G | h100:1 |
| `launch_validation.py` | 2:00:00 (1:00:00 `--movies-only`) | 32 | 32G (16G `--movies-only`) | none |
| `launch_register.py` | 4:00:00 | 16 | 32G | none (4 volumes x 4 threads per task, 50 volumes per task) |
| `launch_preprocess_slurm.py` | 2:00:00 (signal only 1:00:00) | 8 | 64G (signal only 24G) | none (`ou_bcs_normal,mit_normal`) |
| `launch_dimred_slurm.py` | 2:00:00 | 8 | 48G | none (`ou_bcs_normal,mit_normal`) |
| `launch_norm_decode_slurm.py` | 1:00:00 (fit 2:00:00) | 4 (fit 8) | 4G (fit 16G) | none (`ou_bcs_normal,mit_normal`) |
| `launch_spatiotemporal_slurm.py` | 2:00:00 | 4 (decode 8) | 6G (decode 16G) | none (`ou_bcs_normal,mit_normal`) |
| `launch_flow_slurm.py` | 1:30:00 (pool 1:00:00, movie 2:00:00) | 4 (events / movie 2) | 8G (events 12G, movie 10G, pool 16G) | none (`ou_bcs_normal,mit_normal`) |
| `launch_neural_pde_slurm.py` | 1:30:00 (synth 3:00:00, spectral / pool 0:30:00) | 4 (pool 2) | 24G (spectral / pool 16G) | h100:1 for fit / synth (`--gpus none` for CPU); spectral / pool none (`ou_bcs_normal,mit_normal`) |

**Environment variables.** `G5HT_DATASETS` overrides the registry path. `G5HT_REG_PRESET` sets
the stage 2 elastix preset (`launch.py --reg-preset` exports it). `PIPELINE_DIR`,
`WHOLISTIC_DIR` and `REPO_DIR` are exported to the Slurm scripts by the launchers. When a
script is submitted by hand they default to the directory `sbatch` was run from.

**Paths.** Repository files are resolved relative to the code, through `g5ht_common.paths` or
`Path(__file__)`, so the checkout can live anywhere. The only absolute paths left are data
locations on the cluster (`/orcd/data/flavell/001/...`) and sibling checkouts that are not
part of this repo (`~/code/SegElegan`, `~/code/swt`).
