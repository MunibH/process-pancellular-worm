# g5ht-analysis-v2 — guide

One package, `g5ht_analysis`, organised by study. Every study has: a sub-package with the analysis code and its
figures, a run module (`g5ht-analysis <study> --stage ...`, also `scripts/run_<study>.py`), Slurm stages
(`g5ht-analysis slurm <study> ...`), a cache directory (`cache/<study>/`), and one notebook (`notebooks/NN_*.ipynb`)
that explains and shows the results. Data loading comes from `g5ht-processing` (`g5ht_processing.preproc`,
`g5ht_processing.nir`): nothing here re-implements preprocessing.

Contents: [Setup](#setup) · [Layout](#layout) · [The worm registry](#the-worm-registry) · [Caches and figures](#caches-and-figures) ·
[Running studies](#running-studies) · [Studies](#studies): 00 QC · 01 artifacts · 02 dimred · 03 normalisation/decoding ·
04 spatiotemporal · 05 kernel decoding · 06 spatial information · 07 reversal GLM · 08 state decoding · 09 flow ·
10 flow methods · 11 neural PDE · 12 groups · 13 volume visualisations · [Legacy](#legacy) · [Tests](#tests) ·
[Caveats](#caveats)

---

## Setup

```bash
cd ~/code/g5ht/g5ht-analysis-v2
uv sync                                   # installs ../g5ht-processing as an editable dependency
uv run --no-sync g5ht-analysis --help
uv run --no-sync g5ht-analysis slurm list
uv run --no-sync python scripts/import_caches.py --dry-run   # then without --dry-run: copies the old caches (7.8 GB)
```

Light work (notebooks reading caches, tables, figures) is fine on a login node; every `--stage` that fits models
runs through Slurm (`g5ht-analysis slurm ...`) or inside an `srun` job. Notebooks need the project's `.venv` kernel.

## Layout

```
g5ht_analysis/
  common/     registry (worms.csv) · paths/caches · style (one set_style, all colours) · signals · stats · events ·
              io (npz) · recording (Recording = the old Session) · prepare (per-worm behaviour table) · plotting
  viewers/    interactive QC widgets for one recording, walkthrough helpers, 3-D ROI overlay, MIP movies
  artifacts/  RFP-mode / posture artifact story, posture-amplitude model, motion benchmark, registration comparison, RRR
  dimred/     validated dimensionality reduction (PCA/ICA/NMF/parcels/DMD/cPCA, coding directions), coherence clustering
  behavior/   signal vs locomotion: normalisation + cross-group decoding, encoding scales, velocity coupling, genotype groups
  reversals/  locomotion states, reversal GLMs, decay comparison, state GLM/HMM, presentation figures
  spatial/    time × A-P coupling, kernel decoding, spatial information, voxel autocorrelation, pixel maps
  flow/       2-D optical flow, estimator bench, group summaries, movies
  pde/        neural reaction-diffusion fits; the 1-D geometry model (legacy input)
  legacy/     verbatim pre-preprocessed.zarr code + catalogue (legacy/README.md)
  slurm/      generic launcher + per-task runner · cli.py · make_figures.py · import_caches.py
scripts/      thin wrappers (run_<study>.py, make_figures.py, import_caches.py, check_notebooks.py)
notebooks/    00 … 13 (one per study) + legacy/
tests/        synthetic-data tests + old-vs-new parity tests
cache/ figures/ movies/   outputs (gitignored)
```

## The worm registry

`worms.csv` lists the 14 recordings used by the pooled analyses (9 sensor worms `worm001…010` — `worm008` is a
duplicate of `worm003` and is not a row — and 5 GFP controls `ctrl001…005`) with their `.nd2` paths, group
(`g5ht` | `gfp`), `in_fits` (ctrl001 is 72 s long and is left out of per-worm fits), `in_pool`, and whether it is
one of the default flow worms. `from g5ht_analysis.common import registry`: `registry.ALL` (name → `Worm`),
`registry.SENSOR/CONTROL` (name → nd2), `registry.worm('worm001').dataset` (the `g5ht_processing` `Dataset`),
`registry.EXCLUDE_FIT`, `registry.FLOW_WORMS`. Studies that run on every processed dataset (dimred, groups) read
`g5ht-processing/datasets.txt` instead.

## Caches and figures

| study | cache dir (`cache/…`) | main files |
|---|---|---|
| per-worm tables | `worms/` | `<worm>.npz` (prepare table `D_*`, kymograph, posture angles, null region) |
| normalization | `normalization/` | results.csv, predictions.npz, kernels.npz, encoding*.csv, eta*.csv, gain.csv, tau_sweep.csv, group_leaky_*.csv |
| spatiotemporal | `spatiotemporal/` | features_<w>.npz, encode[_level]_<w>.csv (+kernels), decode[_level].csv, pooled.npz, rfp_zmip_<w>.npz |
| kernel | `kernel/` | worm_<w>.npz, pooled.npz |
| space_info | `space_info/` | worm_<w>.npz, pooled.npz |
| state_glm | `state_glm/` | worm_<w>.npz, pool.npz |
| rev_glm | `rev_glm/` | <w>.npz |
| flow | `flow/` | flow_<w>_<sig>.npz, events_*, sweep_*, bench_<w>_<method>.npz, bench_group_stlk_bc.npz, pooled.npz |
| neural_pde | `neural_pde/` | fit_*.npz, spectral_*.npz, pool_<w>.npz, lap_*.npz |
| story / artifacts | `story/`, `artifacts/benchmarks/` | story caches, motion benchmark CSVs |
| groups | `groups/` | <dataset>.npz |

The cache root is `cache/` (`G5HT_ANALYSIS_CACHE` overrides it; the old per-study variables `FLOW_CACHE_DIR`,
`KD_CACHE_DIR`, `NPDE_CACHE_DIR`, `ST_CACHE_DIR`, `SI_CACHE_DIR`, `SG_CACHE_DIR` still work). File names are the
same as in `g5ht-analysis/notebooks/*_cache`, so `scripts/import_caches.py` is all it takes to reuse the existing
results. Figures: `figures/<study>/` via `common.style.savefig`; `g5ht-analysis figures --which presentation|story|all`
regenerates the two saved sets (`figures/presentation/01…13_*.{png,pdf}`, `figures/story/01…12_*.{png,svg}`).
Movies: `movies/flow/`.

## Running studies

```bash
g5ht-analysis <study> --help                                  # the study's stages and options
g5ht-analysis normalization --stage cache --worm worm001      # one task locally (inside an srun job for heavy stages)
g5ht-analysis slurm normalization --stage cache               # Slurm array over the registry (one task per worm)
g5ht-analysis slurm normalization --chain                     # the whole chain with dependencies (cache → fit → couple)
g5ht-analysis slurm flow --stage bench --worms worm001 -- --n-shift 50   # args after -- go to the study
g5ht-analysis slurm list                                      # every stage: array/single, time, cpus, mem, gpu, chain
```

Each array task runs `g5ht-analysis <study> --stage S --worm <manifest line>`; manifests and logs live under
`slurm/manifests/` and `slurm/logs/`. Resources default to what the old launchers used (see `slurm list`); override with
`--time/--cpus/--mem/--gpus/--partition/--max-concurrent`, chain onto an existing job with `--after JOBID`, and preview
with `--dry-run`.

---

## Studies

### 00 Recording QC — `notebooks/00_recording_qc.ipynb` (`viewers/`, `common/recording.py`)
*Question:* is one preprocessed recording trustworthy (registration, baselines, masks, behaviour sync) before it enters
a pooled analysis? `Recording(nd2)` wraps `g5ht_processing.preproc.load_preprocessed` with lazy planes, projections
(cached in the dataset's `preprocess/qc/validation_cache/`), `traces()` (every per-volume behaviour/QC trace incl. the
new `reversal`), ROIs. Widgets: frame scrubber, kymograph/frames/ROI/RFP-mode/mask/baseline views, GFP-only test,
behaviour view, RFP profile tool; the signal-vs-velocity scatter; the preprocessing walkthrough helpers. No Slurm stage.

### 01 Artifact story — `notebooks/01_artifacts_story.ipynb` (`artifacts/`)
*Question:* how much of the sensor signal is motion / posture artifact, and does a GFP control reproduce it?
`story.py` (figures 01–12 of the RFP-modes story, `fit_and_write_excess` writes `preprocess/qc/posture_excess.npz`
into the dataset), `posture_amplitude.py` (event-triggered amplitudes, conserved-mass test, artifact model),
`motion_benchmark.py` (correction modes × patch flags; `g5ht-analysis motion-benchmark`, Slurm single job 8 cpu / 64 G / 3 h),
`compare_registrations.py` (elastix vs WHOLISTIC preprocessing/dimred summary), `rrr.py` (reduced-rank regression of
movement; ported from `gfp_control.ipynb`). Figures: `g5ht-analysis figures --which story`.
Caveat (memory `g5ht-posture-coupling`): a worse-registered GFP control reproduces the sensor's posture coupling — never
present sensor-vs-control coupling as biology without the RFP channel and the control next to it.

### 02 Dimensionality reduction — `notebooks/02_dimred.ipynb` (`dimred/`)
*Question:* which spatial components carry reliable variance, in which encounter window, and are they biology or artifact?
`g5ht-analysis dimred --worm worm001 [--run NAME --set k=v --methods ... --windows ... --scale ... --no-sweep]`
(= old `run_dimred.py`; Slurm array over datasets, 8 cpu / 48 G / 3 h). Output per dataset:
`<dataset>/dimred/<run>/{report.html, figures/, summary.json, features.csv, features_long.csv, rois.csv, components.h5, <window>/...}`.
Also `python -m g5ht_analysis.dimred.compare` (runs/registrations), `python -m g5ht_analysis.dimred.posture_verdict`,
and the ported coherence spectral clustering (`dimred/coherence_clustering.py`). Tests: `tests/test_dimred.py`.

### 03 Normalisation and decoding — `notebooks/03_normalization_decoding.ipynb` (`behavior/`)
*Question:* after a scale-honest normalisation, how much of the global signal relates to locomotion in sensor worms vs
GFP controls? Stages (`g5ht-analysis normalization`): `cache` (per-worm tables → `cache/worms/`, array 4 cpu / 4 G / 1 h)
→ `fit` (cross-group ridge/logistic decoding, 8 cpu / 16 G / 2 h) → `couple` (encoding scales `scale_metrics`, leaky
velocity coupling `velocity_coupling`). Modules: `signal_behavior` (phase plane, cycle tuning, ETAs, lags),
`normalization` (+`_figures`), `scale_metrics`, `velocity_coupling`.

### 04 Spatiotemporal coupling — `notebooks/04_spatiotemporal_coupling.ipynb` (`spatial/spatiotemporal*.py`)
*Question:* does the A-P structure of the signal carry behavioural information beyond its mean? Stages
(`g5ht-analysis spatiotemporal`): `worm` (= features + encode per worm, array 4 cpu / 6 G / 2 h) → `decode`
(8 cpu / 16 G / 2 h); `encode_level` → `decode_level`. Units are pooled SD (`stf.unit`, `st.scale_note`).

### 05 Kernel decoding — `notebooks/05_kernel_decoding.ipynb` (`spatial/kernel_decode*.py`)
*Question:* with an explicit spatial × temporal basis, which nested model (level, space, full, PCs, movement) decodes
behaviour, does it transfer across worms, and what effect size is detectable? Stages: `worm` (4 cpu / 8 G / 2 h) → `pool`
(8 cpu / 16 G / 3 h).

### 06 Spatial information — `notebooks/06_spatial_information.ipynb` (`spatial/space_info*.py`, `pixel_maps.py`)
*Question:* beyond the level, do SVD deviation modes add information against a surrogate null? Stages: `worm`
(4 cpu / 8 G / 4 h) → `pool` (8 cpu / 16 G / 3 h); options `--targets`, `--no-gbm`, `--tag`. The notebook ends with the
ported per-pixel onset-latency and pixelwise-ridge FDR maps.

### 07 Reversal GLM — `notebooks/07_reversal_glm.ipynb` (`reversals/`)
*Question:* does the kymograph predict P(reverse) better than the level? `g5ht-analysis rev-glm --stage all`
(single job 8 cpu / 16 G / 2 h). `decay_compare` (decays followed by a reversal vs not, phase of fall), presentation
figures (`reversals/figures.py`, `g5ht-analysis figures --which presentation`).

### 08 State decoding — `notebooks/08_state_decoding.ipynb` (`reversals/states.py`, `state_glm*.py`)
*Question:* with persistent (hysteresis) state labels, can a multinomial GLM + HMM decode forward/pause/reverse and
reversal onsets? Stages: `worm` (4 cpu / 8 G / 4 h) → `pool` (now implemented; 8 cpu / 16 G / 1 h).

### 09 Flow fields — `notebooks/09_flow_fields.ipynb` (`flow/`)
*Question:* does the signal move (transport) or only change in place? TV-L1 flow of the z-projection with lag sweeps,
noise controls (spatially / temporally matched noise), events, pooled summaries and movies. Stages (`g5ht-analysis flow`):
`flow` (array worm × signal, 4 cpu / 10 G / 2:30) → `events` (2 cpu / 16 G / 2 h) → `pool` (4 cpu / 16 G / 1 h) and
`movie` (2 cpu / 10 G / 2:30); `sweep`. Default worms: worm001/002/004 (`worms.csv` flow column).
Memory `g5ht-flow-fields`: keep every sensor panel next to the RFP flow and a noise control.

### 10 Flow methods — `notebooks/10_flow_methods.ipynb` (`flow/methods.py`, `group.py`)
*Question:* which estimator (stlk_bc, tvl1_gated, farneback, kymo1d) best explains held-out change, and what does the
chosen one (stlk_bc) say across worms? Stages: `bench` (array worm × method, 4 cpu / 24 G / 2:30, BLAS on all cpus) →
`bench-pool` → `bench-movie`, `bench-group`.

### 11 Neural PDE — `notebooks/11_neural_pde.ipynb` (`pde/`)
*Question:* on the flow-support domain, do diffusion + decay + a neural source explain the mean-projection dynamics,
and is D identifiable? Input = `cache/flow/flow_<worm>_<signal>.npz`. Stages (`g5ht-analysis neural-pde`): `spectral`
(CPU array), `fit` (GPU array h100:1, 4 cpu / 24 G / 1:30; ladder / profile / kprofile / null / secondary expand into
manifest lines), `synth` (GPU, 3 h), `pool` (CPU). Memory `g5ht-neural-pde`: read fits via held-out scores next to
decay-only and the nulls. `pde/reaction_diffusion_1d.py` is the earlier geometry-constrained 1-D model (registered-TIF input).

### 12 Group comparisons — `notebooks/12_group_comparisons.ipynb` (`behavior/groups.py`)
*Question:* do genotypes (IS-WT, IS-ADF-TeTx, IS-NSM-TeTx, EX-WT, EX-NSMT, mod-5) differ in the encounter-aligned ROI
response, and how do signal, velocity and P(reversal) depend on the distance to food? Ported from the pipeline-side
`roi_quantify` / `ROI_signal_time_dist` / `zmip_roi_ts` notebooks onto `preprocessed.zarr` + `nir_rez.h5` v2.
`g5ht-analysis groups --stage all [--section PREPROCESS --roi nerve_ring]`.

### 13 Volume visualisations — `notebooks/13_volume_visualizations.ipynb` (`viewers/roi3d.py`, `movies.py`, `spatial/voxel_acf.py`)
3-D ROI/anatomy overlay (plotly HTML), 3-axis MIP GIF, side-view W-MIP movie, z-slice GIF, orthographic wall-MIP animation,
per-voxel autocorrelation peak-lag map. Outputs under `movies/viewers/` and `figures/viewers/`.

## Legacy

`g5ht_analysis/legacy/README.md` catalogues every pre-`preprocessed.zarr` file kept verbatim (v1 preprocessing,
`behavior/analysis.py` toolkit, dimred v0, the classical reaction-diffusion fitting stack and the recovered diffusion
notebooks, old QC/data viewers, pipeline-side ROI notebooks) with its input format, successor and unique bits. Nothing in
`legacy/` is imported by current code except `diffusion_utils` (the reference solver in `tests/test_neural_pde.py`).

## Tests

`uv run --no-sync python -m pytest tests -q` (synthetic data; parity tests compare the new `common` helpers against the
old implementations imported from `../g5ht-analysis/notebooks`). `scripts/check_notebooks.py --figures` lists figure
functions no notebook or figure set references; `--execute` runs the notebooks headlessly — submit it as
`sbatch slurm/run_notebooks.sh [NAME ...]` (8 cpu / 48 G / 8 h; executed copies land in `cache/notebook_runs/`,
including the failing cell's traceback when one fails; log in `slurm/logs/g5ht_notebooks_<job>.out`).

## Caveats

* **Velocity.** `beh_velocity`, `beh_speed` and `beh_reversal` must come from a `nir_rez.h5` with `format_version 2`
  (the velocity sign fix in `g5ht-processing`, GUIDE.md Appendix A there). Worm caches built before the backfill carry the
  old velocity; rebuild them (`g5ht-analysis slurm normalization --stage cache`) after `g5ht slurm nir-locomotion` +
  `g5ht slurm preprocess -- --stages signal`, then re-run the downstream stages.
* **Three state-labelling rules** coexist on purpose (`common/events.py`): frame-wise threshold (`state`), hysteresis
  bouts (`state2`), stitched reversals (`rev`). Each study names the one it uses; do not swap them silently.
* **Three ROI orders** exist (`g5ht_processing.preproc.access.ROI_ORDER`, `dimred.constants.ROI_ORDER`, the legacy
  toolkit); look ROIs up by name, never by index.
* Pause greys differ between figure families by design (`style.STATE_COLORS`, `STATE_COLORS_QC`, `STATE_COLORS_BY_NAME`).
