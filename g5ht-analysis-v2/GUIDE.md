# g5ht-analysis-v2 — guide

One package, `g5ht_analysis`, organised by study. Every study has: a sub-package with the analysis code and its
figures, a run module (`g5ht-analysis <study> --stage ...`, also `scripts/run_<study>.py`), Slurm stages
(`g5ht-analysis slurm <study> ...`), a cache directory (`cache/<study>/`), and one notebook (`notebooks/NN_*.ipynb`)
that explains and shows the results. Data loading comes from `g5ht-processing` (`g5ht_processing.preproc`,
`g5ht_processing.nir`): nothing here re-implements preprocessing.

Contents: [Setup](#setup) · [Layout](#layout) · [The worm registry](#the-worm-registry) · [Caches and figures](#caches-and-figures) ·
[Running studies](#running-studies) · [Studies](#studies): 00 QC · 01 artifacts · 02 dimred · 03 normalisation/decoding ·
04 spatiotemporal · 05 kernel decoding · 06 spatial information · 07 reversal GLM · 08 state decoding · 09 flow ·
10 flow methods · 11 neural PDE · 12 groups · 13 volume visualisations · 14 SNR map · 15 global signal 1-D · 16 kinematics · 17 behaviour states · 18 nose bending · 19 signal vs behaviour · 20 flow dynamics · 21 flow with a rate term · 22 common A-P axis · 23 nerve-ring section · 24 build caches · 25 recording QC · 26 results across worms · [Legacy](#legacy) · [Tests](#tests) ·
[Caveats](#caveats)

## if you re-ran preprocessing in g5ht-processing:

**Notebook 24 (`notebooks/24_build_caches.ipynb`, or `g5ht-analysis caches`) now does this:** its status table marks every cache that is older than the product as stale and rebuilds it in the right order. The manual list below is kept for reference.

Commands, in order

Run these from g5ht-analysis-v2 once preprocessing has finished:

uv run --no-sync g5ht-analysis slurm normalization --stage cache --worms worm001
uv run --no-sync g5ht-analysis states --stage summary --worm worm001
uv run --no-sync g5ht-analysis nose --worm worm001
uv run --no-sync g5ht-analysis sigbeh --stage summary --worm worm001
uv run --no-sync g5ht-analysis global1d --worm worm001

Only if the encounter or volume count changed, run this before the last four:

uv run --no-sync g5ht-analysis slurm kinematics --stage extract --worm worm001

For review plots after running preprocessing ( should go in g5ht-processing guide)
uv run --no-sync g5ht slurm review --nd2 /orcd/data/flavell/001/g5ht/DATA/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001.nd2

uv run --no-sync g5ht slurm review-movies --nd2 /orcd/data/flavell/001/g5ht/DATA/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001.nd2 -- --force --no-synced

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
  global1d/   one recording's 1-D global signal vs behaviour: config, loading, rise / fall detection + metrics, validation
  kinematics/ 20 Hz posture velocity (pooled eigenworms), movement probability, their relation to S and to the A-P kymograph
  states/     20 Hz behaviour states (HMM on travel / posture / curvature / head / nose features), nose / head bending events, their relation to S and the kymograph
  nose/       20 Hz nose bending angle (signed / |deg|), amplitude, frequency (Hilbert / spectral / zero crossings), NIR overlays and movies
  sigbeh/     notebook 19: S and the A-P kymograph vs velocity, speed, v_posture envelope, pumping, nose bending (self-contained analyses + figures)
  apalign/    notebook 22: hand-matched landmarks -> piecewise-linear map of each worm's A-P axis onto worm001's; interactive tool + before / after validation
  nralign/    notebook 23: nerve-ring cross-section (M-L x D-V) on a common frame: A-P band + ring fit per worm (interactive tool), ring map onto worm001, signal sections pre / post encounter
  caches/     notebook 24: one ordered list of every cache step of notebooks 15-23 and 25 (status: ok / stale / missing / blocked; build)
  recqc/      notebook 25: recording QC of every preprocessed dataset (checks, full-recording figures, decision tool); the saved decision is common/usable.py
  xworm/      notebook 26: results across worms on the common A-P axis and nerve ring: kymographs, maps, time series, per-pixel timing relative to the encounter, pre-encounter activity
  pde/        neural reaction-diffusion fits; the 1-D geometry model (legacy input)
  legacy/     verbatim pre-preprocessed.zarr code + catalogue (legacy/README.md)
  slurm/      generic launcher + per-task runner · cli.py · make_figures.py · import_caches.py
scripts/      thin wrappers (run_<study>.py, make_figures.py, import_caches.py, check_notebooks.py)
notebooks/    00 … 22 (one per study) + legacy/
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
| snr | `snr/` | <worm>.npz (per-voxel snr decomposition, split halves, regressor R², speed coupling, decile traces) |
| global1d | `global1d/` | <worm>_<method>.csv (one row per rise / fall, every metric), _summary.csv, [_sweep / _robustness].csv, pooled_<method>.csv |
| kinematics | `kinematics/` | <worm>.npz (20 Hz centreline angles, length, NIR speed / velocity, body / head curvature, NIR + confocal clocks, frame→volume map, own PCA), eigenworms.npz (pooled basis, 8 modes), summary/<worm>.csv (notebook §6) |
| states | `states/` | features.npz (20 Hz raw + scaled features, all worms), fits/<model>_k<K>.npz, model_<model>.npz (chosen K, parameters, names), <worm>.npz (20 Hz state, posterior, GMM label per model), summary/<worm>.csv; movies in `movies/states/` |
| nose | `nose/` | <worm>.npz (20 Hz nose angle / amplitude / frequency columns, QC checks, tip-vertex-back points, spectrogram, half-cycle table); movies in `movies/nose/` |
| sigbeh | `sigbeh/` | summary/<worm>_behaviours.csv (one row per behaviour), _events.csv (one row per bout kind), _signal.csv (zigzag rises / falls); pooled-analysis files _falls / _fallrev / _revloc / _frames / _coherence .csv, _hazard / _fallstack .npz |
| flowdyn | `flowdyn/` | <worm>_flow.npz (input frames, centred + past-only field, mask, behaviour table), <worm>_models.npz (apparent flow of the no-transport models), <worm>_source.npz / _source_models.npz (fits with a gain / loss term, notebook 21), <worm>_{events,sources,sinks,cycles,summary,signatures,models,model_positions,latency,verdict,decay_rate_ap}.csv; movies in `movies/flowdyn/` |
| apalign | `apalign/` | <worm>_anat.npz (RFP z-max image, 1-D RFP A-P profile, valid columns, anterior tissue edge). The hand-placed landmarks are NOT in the cache: `<dataset>/landmarks/ap_landmarks.json` |
| nralign | `nralign/` | <worm>_xsec.npz (signal over the nerve-ring band: mean and max (T, 39, 66), valid-voxel count, time, the band it was cut from). Hand-made bands and rings are NOT in the cache: `<dataset>/landmarks/nr_landmarks.json` |
| recqc | `recqc/` | <dataset>.npz (per-volume traces, 20 Hz behaviour, projections, kymographs, check inputs; ~5 MB) and kin/<dataset>.npz (the recording's own 20 Hz kinematics, registered or not). The decision is NOT in the cache: `<dataset>/qc/usable.json` |

The cache root is `cache/` (`G5HT_ANALYSIS_CACHE` overrides it; the old per-study variables `FLOW_CACHE_DIR`,
`KD_CACHE_DIR`, `NPDE_CACHE_DIR`, `ST_CACHE_DIR`, `SI_CACHE_DIR`, `SG_CACHE_DIR` still work). File names are the
same as in `g5ht-analysis/notebooks/*_cache`, so `scripts/import_caches.py` is all it takes to reuse the existing
results. Figures: `figures/<study>/` via `common.style.savefig`; `g5ht-analysis figures --which presentation|story|all`
regenerates the two saved sets (`figures/presentation/01…13_*.{png,pdf}`, `figures/story/01…12_*.{png,svg}`).
Movies: `movies/flow/`, `movies/flowdyn/`.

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
`bench-pool` → `bench-movie`, `bench-group`; `side-movie` (array, 2 cpu / 10 G / 2:30, after `bench`): the preprocessed
frame next to the same frame + one method's past-only field (default `stlk_bc`; `flow/movies.py` `SideBySideMovie` /
`render_side_by_side`) -> `movies/flow/side_<worm>_<method>.mp4`; usage in notebook 10, section 14.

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

### 14 SNR map — `notebooks/14_snr_map.ipynb` (`artifacts/snr.py`, `snr_figures.py`)
What the preprocess `snr_map` ("low-passed / residual variance") is: a slow-to-fast power ratio (0.3 Hz split; white
noise ≈ 0.47). Its maps look good partly because the QC report auto-scales each worm. On a shared scale controls are
flat and sensor structure is the post-encounter global response. Tests it as a mask / weight / readout (held-out
selection test). Cache: `g5ht-analysis slurm snr --stage cache --all-worms` (≈ 1 min per worm, 4 cpu / 16 G).
Movie (§10, `artifacts/snr_movie.py`): sliding-window snr map over time -> `movies/snr/<worm>_snr_w60_zmean.mp4`, embedded in
the notebook; prebuild with `g5ht-analysis slurm snr --stage movie --worms ...`.

### 15 Global signal, 1-D — `notebooks/15_global_signal_1d.ipynb` (`global1d/`)
*Question:* on **one** recording, every 1-D global-signal-vs-behaviour readout in one place, plus the rises and falls
of the signal: how they are detected, whether the detection holds, and their metrics. One `Config`
(`global1d/config.py`: `load` worm / source / signal / units, `prep`, `detect`, `metrics`, `style`) drives everything;
`cfg.with_(detect=dict(...))` returns a modified copy, `config.PRESETS` holds the legacy peak rules
(`signal_behavior`, `decay_compare`) and the new ones (`zigzag` default, `derivative`).
Part A calls the existing readouts (`behavior.signal_behavior`, `velocity_coupling`, `scale_metrics`,
`reversals.decay_compare`) through `global1d/analyses.py` — nothing re-implemented. Part B: `excursions.detect`
(zigzag = alternating turning points with hysteresis δ; find_peaks = legacy; derivative = slope runs) and
`excursions.measure` (amp, duration, t10/t50/t90, 10–90 % duration, shape, max slope = legacy "decay rate", exponential
τ from t10 with `tau_ok`, snr, behaviour / reversals inside, neighbours); `validation` (AR(1) noise floor, smoothing ×
prominence sweep, per-event robustness over 75 settings, detector agreement, the legacy functions themselves).
Without the notebook: `g5ht-analysis global1d --all-worms [--preset NAME --units U --signal S --set sec.field=val
--figures --sweep --robustness --pooled]` (seconds per worm; Slurm stage `events`, 2 cpu / 4 G). Tests:
`tests/test_global1d.py`. §16 (`global1d/browse.py`) flips through every dataset of a `datasets.txt` section straight from
`preprocessed.zarr` (signal, peaks / troughs, velocity) and diagnoses each one (✓ / ! / ✗ with the `g5ht` command that
produces what is missing); a section runs to the next upper-case `# HEADER`, so comments under a header are allowed. Caveat: with `prom_mode='sd'` δ scales with the worm's whole-window SD, so big swings raise
the bar for small ones; check §13a/§13d before comparing event counts across worms.

### 16 Kinematics vs the global signal — `notebooks/16_kinematics_global.ipynb` (`kinematics/`)
*Question:* how do overall movement, head movement, speed and velocity relate to moment-to-moment changes of the global
signal S and of the A-P signal (who leads whom)?

**Data.** `g5ht-analysis slurm kinematics --chain --all-worms` runs two stages:
- `extract` (array, ~15 s per worm warm) reads `<dataset>/nir/nir_rez.h5` + `sync_results.h5` once and writes
  `cache/kinematics/<worm>.npz`. It holds the 20 Hz angles, pixel centrelines, raw-frame indices and the `<dataset>.h5`
  path (for video overlays), speed, curvature, DLC keypoints, the stage position (lab frame) and clocks.
  - Frames are mapped to volumes by `confocal_to_nir`. The NIR clock drifts ~7 s against `t_s`, so the clocks are
    never matched by time.
  - It refuses `format_version` 1 files unless `--allow-v1`.
- `basis` fits one PCA over an equal number of usable frames per worm → `eigenworms.npz`. It stores `arc_um` and must
  match `kin.arc_um`; `--arc-um X` refits.

`--stage status` shows what each worm has.

**Body coordinates.** Angles are resampled at 100 points over the first `kin.arc_um` = 500 µm from the nose
(`posture.resample_arc`). The NIR pipeline samples at *fractions* of the visible centreline, which jumps when the tail
leaves the image (worm005: the visible end is at the image edge in 79 % of frames; one-frame length jumps from 684 to
857 µm sent α₁ from −3 to +8 rad with no movement). Frames shorter than 500 µm, or whose first 500 µm touches the image
edge (`edge_px`), are invalid.
- Usable frames: ≥ 99 % in most worms. Lower in worm006 (79 %), ctrl002 (62 %, nose at the edge), ctrl005 (68 %) and
  ctrl003 (91 %).
- Pooled basis variance: 0.54 / 0.33 / 0.10 / 0.02 for modes 1–4 (0.99 cumulative). Modes 3–4 carry the head bends;
  4 modes capture 98 % of the head's bending variance.

**Despiking.** 2–10 % of NIR frames carry a single-frame centreline glitch (> 0.5 rad in some mode). A 5-frame running
median (`kin.despike_frames`) is applied to α and to the head angles before d/dt.

**P(move) and P(move_head)** (`movement`) are amounts on a 0–1 scale, not classifiers.
- P(move) = v_posture (Savitzky–Golay 0.5 s, order 3, 4 modes), volume mean, smoothed `move.smooth_s` = 1 s, then
  linear 5th → 0 and 99th percentile → 1 of this worm (`scope='pooled'`: of all worms), clipped.
- P(move_head) = the head shape velocity (RMS dθ/dt over 0–110 µm, `kin.head_um`), rescaled the same way. It is
  computed independently; `head_source='nose_rel_speed'` uses DLC instead.
- P(speed) = NIR speed (`move.speed_source='k_speed'`) rescaled the same way.
- **P(move_all)** = max(P(move), P(speed)) (`move.combine`; `'rms'` averages instead). It counts any movement: shape
  change or travel. Where one of the two is missing, it uses the other. `p_all_speed` = 1 where P(speed) sets it.
- An earlier GMM, and then an anchored logistic regression, were dropped: the user wants simple amounts, not
  classifiers.

**Behaviour episodes** (`catalog`, config `cat`) check the P's against behaviour defined **only from the raw measures**
(speed, velocity, v_posture, head / body shape velocity; this worm's percentiles after 1 s smoothing; runs ≥ 2 s):
- still; pause; head only; shape change without travel; travel with little shape change;
- slow / fast forward and reverse;
- vigorous.

The direction threshold `cat.vel_thr` defaults to the speed's 25th percentile. These worms are slow (99th percentile
≈ 30 µm/s), so a fixed 10 µm/s leaves no slow forward or reverse at all. The functions:
- `profile` and `check` (low / mid / high expectations in `EXPECT`);
- `coverage` (share of each independent measure's top 10 % that a P scores ≥ 0.2);
- `missed` (runs where some measure is clearly moving but P(move_all) < 0.2).

Lab frame: `Kin.lab_xy` = stage − (px − image centre) × mm/px, the NIR locomotion transform (x axis drawn inverted to
match the camera). The stage is logged slower than the camera: ~40 % of frames are NaN raw, and gaps ≤ 1 s are
interpolated on load. The spline nose lands within 10 µm (median) of the DLC nose.

**Validation figures** (§1, §3; raw `img_nir` frames):
- `mode_regions`: weight share per body region.
- `region_r2`: bending variance captured per position vs n_modes.
- `mode_postures`: shape at ±2 SD of each mode.
- `mode_overlay`: centreline coloured by e_i on a real frame.
- `mode_change_frames`: the largest sustained 1 s change of each α_i as video frames.
- `movement_frames`: centreline trails at the 5th / 50th / 95th percentile of each P.
- `move_trace`, `move_dist` (Spearman matrix of all movement measures).
- `figures_catalog` (§3a', §3d–§3j):
  - `move_all_trace` (with an episode ethogram) and `move_all_scatter`;
  - `metric_ladder` (centrelines over 2 s at the 5–95th percentile of a P, lab frame and video);
  - `category_profile` and `coverage_heatmap`;
  - `episode` (frames, lab track with net travel, the P's, 20 Hz shape velocities, velocity);
  - `episode_movie` (.mp4 via imageio-ffmpeg → `movies/kinematics/`; video + lab track + traces with a cursor).

**Relations.**
- `relate`: S and dS/dt vs P(move), P(move_head), NIR speed and velocity (`vel_lp`). Pearson / Spearman with
  block-bootstrap CIs and circular-shift p; r(τ) with τ > 0 = behaviour follows S; binned trends; bout-triggered S.
- `apxcorr`: r(x, τ) maps of the kymograph against S (with the `m0_lbo` self-correlation control) and against each
  movement measure, on raw traces and on d/dt (moment-to-moment changes).

Tests: `tests/test_kinematics.py`.

**P(move_all) checks (2026-11-10; worm001, worm005, worm009, ctrl002):**
- Every `check` expectation passes in worm001 and worm005.
- P(move_all) catches 100 % of the top-10 % speed and shape moments. P(move) alone catches 88–95 % of the speed
  moments (for example, the start of a reversal, where the worm backs up before its shape changes).
- S vs P(move_all) in worm001: r = −0.60 (P(move) −0.51, speed −0.53).
- The remaining misses are mostly the NIR body angular velocity spiking on a still worm (worm005 76–83 s), and
  |d|κ|/dt| spikes from centreline jitter.

**Findings (2026-11-09, defaults, 14 worms):**
- P(move) vs P(move_head): ρ 0.72–0.96. The head moves with the body most of the time, so P(move_head) is not
  head-*only* movement.
- P(move) vs NIR speed: ρ 0.24–0.73.
- r(S, P(move)) at shift p ≤ 0.01: −0.51 / −0.48 / −0.39 / −0.55 / −0.62 in worms 001 / 002 / 004 / 007 / 010.
  Not significant in 003 / 005 / 006 / 009 or in the GFP controls.
- r(S, speed): significant and negative in 001 / 002 / 004 / 005 / 009 / 010; positive in ctrl001 (+0.58) and
  ctrl005 (+0.31).
- r(S, velocity) ≈ 0 in sensor worms.

### 17 Behaviour states and nose / head bending — `notebooks/17_behavior_states.ipynb` (`states/`)

Unsupervised behaviour classification at 20 Hz, nose / head bending metrics, and how both relate to S and to the
A-P kymograph. One recording per run; the models are shared by all worms.

**Data.** `g5ht-analysis slurm states --chain` (after `slurm kinematics --chain`), about 30 minutes:

| stage | what | output |
|---|---|---|
| `basis` | pooled eigenworms of the `feat.arc_um` stretch | `cache/kinematics/eigenworms_arc600.npz` |
| `features` | 20 Hz features + bending, every worm | `cache/states/features.npz` |
| `fit` | array, one task per (model, K): leave-worms-out likelihood, full fit (4 starts), GMM | `cache/states/fits/<model>_k<K>.npz` |
| `decode` | choose K, order / name / colour the states, classify every frame | `model_<model>.npz`, `<worm>.npz` |
| `summary` | states / bending against S, per worm | `summary/<worm>.csv` |

Options go after `--`: `--arc-um 650`, `--signed`, `--k-loco 5` (also `--k-head`, `--k-nose`, `--k-joint`). Changing K
only needs `--stage decode` (about a minute); changing features needs the whole chain.
`g5ht-analysis states --stage status` lists what exists.

**Bending (`bends.py`).** Signed angle at a vertex on the centreline (0° = straight), the construction of
`swt_ynet_flv/bending.ipynb` (180° − interior angle) with a sign:
- nose: vertex 40 µm, back point 80 µm; head: 110 / 220 µm; body: middle / end of the stretch; `b_kp`: the head
  angle from the DLC keypoints (independent check; r = 0.82 with the spline angle in worm001).
- **Bending events** (Huang et al. 2008): three consecutive extrema that cross the midline (criterion 1) or swing
  by > `bend.alpha` × the start (criterion 2). Extrema need prominence ≥ `bend.prom_k` × the jitter SD (from second
  differences of the raw angle; worm001: nose 5.1°, head 2.4°).
- **Frequency** = events / s ÷ 2 in a `bend.win_s` window; **amplitude** = |start − middle|; **deep bend** =
  |body angle| > 90° for ≥ 0.5 s (not a certified omega: the tail is out of view).
- Volume-clock columns: `nose_freq`, `head_freq`, `nose_amp`, `head_amp`, `d_nose`, `d_head`, `b_*_abs`, `deep`;
  0–1 amounts `p_nose` (P(move_nose)) and `p_headbend` (P(bend_head)), rescaled like P(move).
- Notebook 18 (`nose/`) measures the same nose angle with its own QC and frequency estimators.

**Features (`features.py`).** Blocks: travel (`vel`, `speed`), posture (`wave_amp`, `wave_rot`, `a3_abs`, `a4_abs`,
`v_post`, `body_vpost`, `b_body_abs`), curvature (|κ| in 50 µm bins behind the head → pooled PCs, `curv_rate`),
head, nose. Decisions:
- **`feat.arc_um` = 600.** Visible length differs between recordings (median 620–900 µm). Frames long enough:
  94 % at 600, 80 % at 650, 67 % at 700 (worm009: 81 % / 20 % / 10 %). Head and nose features do not depend on it.
- **Sign-free by default.** Raw α and κ flip with the side the worm lies on and with the phase of the body wave;
  `feat.signed=True` adds them.
- **Scaling.** Travel / posture / curvature per worm (robust SD; velocity and `wave_rot` keep 0 at 0). Head / nose
  features the same in every worm: with per-worm scaling of the zero-inflated frequency / amplitude, the head
  states split by worm.
- `body_angvel` is not used (spikes on still worms).

**Models (`model.py`, hmmlearn).** Gaussian HMM, full covariance, fitted on every 2nd frame of all worms; one per
feature set: `loco`, `head`, `nose` (every frame gets all three labels) and `joint` (everything, one label).
Automatic K = smallest K after which a state adds < `model.gain_min` of the held-out gain, capped
(`k_max_auto` 6, `k_max_block` 4 for head / nose), then stepped down until two random starts agree
(`min_seed_ari` 0.7). 2026-11-10 result:

| model | K | states | note |
|---|---|---|---|
| loco | 3 | reverse, pause, forward | seed ARI 1.00; K ≥ 4 was 0.35–0.54 (not reproducible) |
| head | 3 | quiet, moderate, strong bending | K ≥ 6 degenerates (fits skipped) |
| nose | 2 | quiet, bending | "bending" is most of the time (median 92 % in sensor worms, range 26–97 %): a coarse label; use `nose_freq` / `p_nose` for detail |
| joint | 6 | reverse, pause still, slow forward, pause bending, medium and fast forward (× head/nose quiet / active) | seed ARI 0.77 |

Names are suggestions (`name_states`); the notebook has `STATE_NAMES` to override them. Per-volume columns:
`<model>_p<k>` (occupancy 0–1) and `<model>_state` (majority).

**Signal analyses.** `evoke.py`: S / dS by state (shift null), behaviour-triggered S, signal-triggered behaviour
(rises / falls from `global1d.excursions`), lagged correlations, cross-validated ridge of dS/dt on variable groups
(alone / unique R²). `spatial.py`: A-P profile by state, onset-triggered kymograph with a map-wide threshold and
per-position half-change times, r(x, τ) against any behaviour column. Figures: `figures.py`, `figures_signal.py`;
movies (`state_movie`) go to `movies/states/`.

**First results (2026-11-10, all 14 worms; `summary/*.csv`).**
- Sensor worms: S is lower in the forward state (median −0.97 pooled SD; beyond chance in 6 / 9) and in reverse
  (−0.43; 5 / 9), higher in pause (+0.23; 6 / 9). GFP controls: 0 / 5, 0 / 5 and 1 / 5.
- r(S, P(move_all)) median −0.40 in sensor worms (7 / 9 beyond chance), +0.14 in GFP (3 / 5).
- Nose and head bending correlate with S more weakly (nose amplitude −0.26, 5 / 9; nose frequency −0.10, 3 / 9).
- S is in pooled-SD units of the sensor, so GFP effect sizes are small by construction; compare the counts.

Tests: `tests/test_states.py` (angles, the two event criteria, deep bends, HMM recovery and K choice, sequence
splitting, bouts / occupancy, scaling, triggered kymograph delay).

### 18 Nose bending — `notebooks/18_nose_bending.ipynb` (`nose/`)

A foundation notebook. It shows how to load one dataset (`d.D` per volume, `kin` at 20 Hz, their clocks), draw NIR
frames with the centreline and DLC keypoints, and build a new behaviour metric step by step. The metric is the
**nose bending angle**.

- **Angle.** The signed turn (deg) from the back segment (80 → 40 µm from the nose) to the nose segment (40 → 0 µm),
  measured on `kin.splines` at fixed µm. + = counter-clockwise on screen (dorsal / ventral unknown). This is the
  same geometry as notebook 17's `b_nose`. `nose.fit='line'` fits each segment instead of using its chord.
- **QC.** A frame needs a centreline ≥ back_um, its stretch clear of the image edge, and the spline nose within
  25 px of the DLC nose (catches head/tail flips).
- **Amplitude.** `deg` (despiked, bridged ≤ 0.25 s, 0.15 s smoothed), `abs`, `speed` = |dθ/dt|, and `env` =
  Hilbert envelope of the band-passed (0.15–3 Hz) angle. "Bending" = env ≥ 5°.
- **Frequency** (NaN while not bending):
  - `f_hilb`: Hilbert phase rate;
  - `f_spec`: peak of a 4 s sliding spectrum;
  - `f_zc`: 1 / (2 × mean half-cycle duration) in 4 s.

  `halves` has one row per half-cycle (peak angle, side, duration).
- **Per-volume columns** joined to `d.D`: `nose_deg`, `nose_abs`, `nose_env`, `nose_speed`, `nose_f_*`,
  `nose_bending` and `nose_frac`.
- **Figures** (`nose/figures.py`):
  - `frame` / `frame_strip` / `draw_nose`: overlays;
  - `overlay_stack`: posture fans in nose coordinates;
  - `timeseries`: S, velocity + states, pumping, angle, amplitude, frequency, spectrogram;
  - `distributions` by state;
  - `method_check`: vs the DLC keypoint angle, and between estimators;
  - `triggered`: around reversal onsets and ends.

  `ND.reversal_episodes(d)` gives a table for picking the reversal → forward examples.
- **Movies.** `MV.nose_movie(d, cfg, t0, t1)` shows the head close-up following the bend vertex next to scrolling S,
  velocity, angle and frequency. It renders about 6 frames/s.
- **Commands:**
  - `g5ht-analysis nose --worm worm001 [--stage figures]`;
  - `g5ht-analysis nose --stage movie --worm worm001 --t0 100 --t1 130 --step 2`.

  It needs `cache/kinematics/<worm>.npz`. Everything runs on the login node in seconds, so there are no Slurm
  stages.

Tests: `tests/test_nose.py`.

**First look (2026-11-10, worm001, defaults):**
- 99.97 % of frames pass QC.
- Median |angle| 11°, 95th percentile 36°.
- r(spline angle, DLC keypoint angle) = 0.96.
- Median nose frequency while bending ≈ 0.4 Hz on all three estimators.
- In the 81–116 s example, the nose is quiet during the reversal. Large swings (envelope 20–30°) start after it,
  while S falls and pumping drops.
- 87 % of post-encounter frames are above the 5° "bending" threshold. Raise `env_min_deg` for a stricter "wiggling".

### 19 Signal and behaviour, in one place — `notebooks/19_signal_vs_behavior.ipynb` (`sigbeh/`)

One recording at a time: the global 1-D signal S and the A-P kymograph against velocity, speed, the envelope of
v_posture, pumping and nose bending. It gathers the analyses that matter from notebooks 03, 15, 16 and 18.

**One package.** Every analysis and figure of the notebook is implemented in `sigbeh/`; the notebook imports nothing
else. `sigbeh` takes the *data* from the shared foundations, so numbers match the other notebooks:
`global1d.data` / `excursions` (S, states, kymograph, zigzag), `kinematics.data` (eigenworms, v_posture),
`nose.metrics` (the notebook-18 nose angle), `common/*`. `data.load` refuses any detector other than zigzag.

| module | contents |
|---|---|
| `config.py` | extends the nose / kinematics / global1d config with `env`, `motion`, `beh`, `ev`, `an`, `ap` |
| `envelope.py` | upper / lower envelope of v_posture (20 Hz) → `vpost_up`, `vpost_lo`, `vpost_range` per volume |
| `motion.py` | **motion energy** `motion` = √(½·P² + ½·T²), P = glitch-cleaned v_posture envelope / its 95th pct, T = speed (same window) / its 95th pct; `motion_inst` (20 Hz, no envelope); `candidates` / `diagnostics` / `states` / `explore` compare scalings, weights and time scales (notebook §2f); `cfg.motion` |
| `data.py` | `load`, the behaviour registry `BEH`, `behaviours(d)` (drops empty columns), `signal_events` |
| `events.py` | bouts of forward / pause / reverse / reversal / moving / nose bending / pumping and their metrics. **moving** = `ev.move_col` (default `motion`; `vpost_up` = the definition before 2026-11-16) above its `ev.move_pct` percentile |
| `analyses.py` | `corr_table`, `lagged`, `binned`, `phase_plane`, `cycle_tuning`, `integration`, `deintegration`, `triggered`, `in_excursions`, `hazard` (by slope / level / phase), `hazard_map` (horizons, intervals, lags), `hazard_joint` (S × dS/dt), `coherence`, `summary` |
| `apstruct.py` | §12g, the A-P signal from the ground up, sensor next to a GFP control: K = β·m + R (common mode m = A-P mean); position × position correlation of K and of R, correlation vs distance, residual modes (and whether mode 1 is a timing pattern, r with dm/dt), domains (minima of the neighbour correlation of R); per-position gain, share, lead, locking, size, fastest rise / fall; encoding (velocity + motion energy at lags −10…40 s → K(x), ridge, blocked CV): behaviour alone, common mode alone, both → ΔR² beyond the common mode with a shift null; kernels for K and R. Figure `ap_structure` (3 figures) |
| `smotion.py` | §7b, S against the motion energy (as a percentile within the recording): level of S, its change over the 10 s before / after, dS/dt now, by motion bin (`curves`, crossover percentiles, shift-null bands); threshold `sweep`; `lag_curves` / `lag_map` (P(S rising) at t + lag, stillest vs most vigorous 20 %); `across` = every `<worm>_frames.csv` with sign-flip tests per group. Figures `s_motion`, `s_motion_compare` (this worm vs sensor vs GFP pooled), `s_motion_across` |
| `revfall.py` | falls / rises against reversals: `fall_table` (class per fall), `fall_summary` (against time-shifted reversals), `reversal_location`, `split_rows` |
| `ap.py` | `kymograph`, `xcorr` (r(x, τ) with a map-wide threshold), `triggered_kymo`, `local_phase` + `cycle_tuning` (§12d: behaviour across the slow cycle of each A-P position), `triggered_stack` + `compare_kymo` (two classes of events, label-shuffle null), `hazard` (§12e: hazard by each position's own signal) ; §12d2: `phase_kymo` (K and dK/dt on ONE clock, the phase of S, with each row's lead in s), `phase_kymo_split` + `split_table` (inside vs outside reversals / velocity sign at the same phase of S, map-wide shift null), and `cycle_tuning` now also returns the "if only S" map `pred`, `resid`, `resid_sig`, `pred_preferred` (the slant the time offset alone produces; the older `diff` also counts that offset) ; `cycle_latency` / `latency_table`: seconds from the start of each position's own cycle to every onset (median, IQR, per-onset jitter null) |
| `figures.py` | all figures ; `ap_cycle_latency` (when in each position's cycle onsets happen) and `ap_phase_kymo`, `ap_phase_kymo_split`, `ap_cycle_explain` (§12d2: one clock for every position; dashed "if only S" ridge also drawn on `ap_cycle_maps` and `ap_story`) and `ap_story` (notebook §12f: kymograph, slow band, phase, per-position profiles, phase × position behaviour maps and reversal latencies on one page, data only) |
| `run_sigbeh.py` | `g5ht-analysis slurm sigbeh --stage summary --all-worms` → `cache/sigbeh/summary/<worm>_{behaviours,events,signal}.csv`, plus the pooled-analysis files `_falls.csv`, `_fallrev.csv`, `_revloc.csv`, `_hazard.npz`, `_fallstack.npz`, `_frames.csv`, `_coherence.csv`, `_motion.csv` (`run_extra`) |
| `pooled.py` | §13b, worm = unit: `hazard` (maps averaged over worms, sign-flip test), `profile` (A-P hazard depth on a common grid), `kymo` (falls with / without a reversal, labels shuffled within worm), `onset_model` + `onset_summary` (leave-one-worm-out hazard regression for reversal onsets) |

**Behaviour columns** (`beh.cols`): `vel_um`, `speed_um` (µm/s), `vpost_up` (rad/s), `pump_lp` (Hz), `nose_env` (deg).
Others available: `vpost_lo`, `vpost_range`, `v_post`, `nose_abs`, `nose_speed`, `nose_f_spec`.
- **Envelope.** `env.method='rolling'`: running max (min) over `env.win_s` (2 s) then a moving average of the same
  length; `'peaks'`: lines through the local extrema. The upper envelope is the "amount of movement".
- **Pumping** exists only where `nir/pumps.csv` was hand-labelled (worm001–006); it is skipped elsewhere.
- **Bouts.** forward / pause / reverse = the velocity state; reversal = the merged rule; moving = `vpost_up` above
  its `ev.move_pct` percentile; nose bending = `nose_env` ≥ `nose.env_min_deg`; pumping = hysteresis around the
  median rate. Continuous kinds: gaps < `ev.merge_s` filled, bouts < `ev.min_s` dropped. Each bout has duration,
  interval (start → start), gap (end → start), value, distance, and S / dS/dt at and after the onset.

**Decisions and pitfalls.**
- **Motion energy (2026-11-16).** Chosen after scoring 15 formulations on 15 recordings (§2f, `_motion.csv`):
  equal-weight quadrature of the v_posture envelope and the 2 s speed average, each divided by its own 95th
  percentile. Do not z-score the terms (stillness becomes negative, squaring makes it "energetic") and do not
  min-max them (single mis-tracked NIR frames of 50–140 rad/s set the scale; the rolling-max envelope spreads each
  one over 2 s). The scale is per recording: E hides that GFP worms move ~2x more; set `motion.v_ref`,
  `v_ref_inst`, `speed_ref` for a common scale. The state labels used for scoring (`motion.states`) are only
  partly independent of the inputs. `motion` is in `beh.cols` and defines `moving` bouts, so the movement
  start / stop hazards differ from runs before this date.
- **Lagged nulls shift by more than the lag range** (`an.min_shift_s + an.max_lag_s`). A shift shorter than the lag
  range is undone by one of the lags, so the null contains the real effect (a test caught this).
- **Integration** is shown two ways: r(S, leaky integral of the behaviour) against τ, and the same model without
  smoothing the behaviour, r(dS/dt + S/τ, raw behaviour). Smoothing alone raises r and widens the chance band.
- **Hazard by slope:** P(a bout starts within `an.hazard_horizon_s`) in equal-count bins of dS/dt, over volumes not
  already in the behaviour; null = the onset train shifted. With a perfectly periodic S the shift null cannot
  distinguish phases (every shift is phase-locked too); real S is irregular enough.
- **§12d, behaviour across the phase of each position's signal.** `ap.local_phase` band-passes K(x, t) to
  `prep.band_s` and takes the Hilbert phase per position (same convention as `D['phase']`); `ap.cycle_tuning` bins
  each behaviour by that phase → a (position, phase) map, with the section-8 curve (phase of S) as reference row.
  Read the check figure first: positions tightly locked to S with no offset can only repeat section 8. Aids:
  phase lead / locking of each position to S (locking has a shift null: unrelated slow signals lock to ~0.2–0.4 by
  chance), map minus the S row, depth along the head against a map-wide threshold, and the preferred phase against
  "expected if the behaviour follows S" (= S's preferred phase + the position's lead). Parameters:
  `ap.phase_bins`, `ap.phase_min_count`. The kymograph covers only the post-encounter window, so the band-pass has
  edge effects in the first and last ~half cycle.
- **Falls with / without a reversal (§11b, 12b).** Classes: during / already reversing / just before
  (`an.rev_pre_s`) / none. Chance = the reversal trace shifted in time: long falls contain a reversal by length
  alone, so the fraction is only meaningful against it (and against rises).
- **Hazard maps (§11c–e).** Rows = equal-count bins of S or dS/dt, columns = horizons (cumulative), intervals between
  horizons, or lags on both sides of the volume. Colour = P / overall P; ● = beyond the largest |z| of a shifted map.
  Zero-onset cells are drawn at the blue end: with few onsets, read patterns, not cells. S smoothed and dS/dt use a
  window centred on the volume (`prep.smooth_s`), so they contain up to half of it of the future: effects at the
  shortest horizon can be the behaviour changing S. The lag map and the pooled model (covariates lagged by
  `prep.smooth_s`/2) address this.
- **Phase hazard / cycle statistics and the shift null.** A shifted onset train stays locked to a regular cycle, so
  the null is weak when S is close to periodic (a test needed an irregular phase to detect a planted effect).
- **A-P hazard (§12e).** Depth = (P in the position's highest bin − lowest bin) / overall P, with S as reference
  row; "differs from S" uses the RMS of (map row − S row) against the same under shifts.
- **Coherence (§8b).** Multitaper over the whole recording (`an.coh_nw`); with ~5 slow cycles and 4 tapers the chance
  level is high (0.5–0.9 at long periods), so only the comparison with the shift null means anything.
- **Pooling (§13b).** Per-worm quantile bins (not common edges: amplitudes differ between worms and groups);
  sign-flip tests across worms (smallest p = 2 / 2ⁿ: 4 controls cannot reach 0.05). The onset model's base includes
  the worm's own onset rate (known for the left-out worm too, identically in every nested model).
- With `nose.env_min_deg` = 5°, "nose bending" bouts cover ~95 % of worm001: raise it for meaningful nose bouts.
- GFP controls have many more zigzag rises / falls (47–73 against 3–25) because `prom_mode='sd'` scales the threshold
  with each worm's own SD: event counts are not comparable across groups.

**First results (2026-11-10, 14 worms).**
- r(S, speed): median −0.40 in sensor worms (7 / 9 beyond chance), +0.10 in GFP (2 / 5).
- r(S, v_posture envelope): −0.32 (4 / 9); GFP +0.10 (1 / 5). r(S, nose bending): −0.23 (4 / 9); GFP −0.03 (0 / 5).
- r(S, velocity) ≈ 0 at lag 0 (+0.07). r(S, pumping): +0.13 (2 / 6 labelled worms).
- No behaviour correlates with dS/dt at lag 0 in more than 2 worms.
- S after reverse-state onsets: median −0.36 pooled SD over 20 s, but outside the random-time band in only 1 / 9.
- Hazard trends with dS/dt are beyond chance in at most 1 worm per bout kind.

Tests: `tests/test_sigbeh.py` (motion energy: scale, glitch robustness, state separation, moving bouts; envelope, bouts and intervals, planted lag, integration / de-integration time
constant, phase plane, cycle phase, hazard, triggered averages, A-P lag gradient, per-position cycle tuning, fall
classes against chance, `compare_kymo`, hazard maps at the planted horizon / lag, A-P hazard at the driving position,
coherence frequency and lag, and an end-to-end run of the per-worm files, pooling and every new figure).

### 20 Flow dynamics of one recording — `notebooks/20_flow_release_dynamics.ipynb` (`flowdyn/`)

One recording, the stlk_bc estimator only, new code (nothing imported from `flow/`). It replaces the old flow
events with the zigzag rises / falls of notebooks 15 / 19, localises the "release point" and the "sink" seen in the
u_x kymograph, and tests whether the "contraction" after each release needs transport.

**The caveat everything rests on.** The estimator fits brightness constancy with no gain / loss term, so along A-P
u_x = −(∂S/∂t)/(∂S/∂x). A profile that grows in place gives flow out of its peak, one that shrinks in place gives
flow into its peak, and the sign flip sits at the peak of the current profile. `flowdyn/synthetic.py` has four
ground-truth movies (three with zero transport) that all show a source then a sink.

| module | what it holds |
|---|---|
| `config.py` | every parameter (`Config().with_(section=dict(...))`, `cfg.table()`) |
| `data.py` | `load_fields` (Recording), `make_bundle` / `save_flow` / `load_flow` (the bundle `B`), `events` (global1d zigzag mapped to flow frames), `cycles`, `event_frames` |
| `estimate.py` | the estimator: `prepare`, `solve` (centred or past-only), `estimate`, `flow_of_movie` (same pipeline on a model movie) |
| `project.py` | `kymos` (S, u_x, u_y, div; strips), `series`, `eta` (shift null), `eta_norm` (time-normalised), `event_fields`, `speed_by_state`, `direction_hist`, `extent`, `tracers` |
| `release.py` | source / sink: `step_locate` / `locate` (u_x sign flip + bootstrap), `focus` (2-D focus of expansion / contraction), `div_extremum`, `increment`, `onset_latency`, `rise_table`, `fall_table`, `cycle_table`, `flip_track`, `flip_latency` |
| `kinetics.py` | `fall_rates` / `rise_rates` / `pixel_rates` (λ per position), `heterogeneity`, `model_movies` → `model_flows` → `compare` / `model_sinks` / `net_flow`, `signatures` (redistribution, gain at the sink, fine-structure shift, width), `verdict` |
| `figures.py`, `movies.py` | every figure; `SideMovie`, `render_all`; `TrioMovie`, `render_trio`, `rate_of_change` (signal \| ∂S/∂t with decays outlined \| flow arrows) |
| `decay.py`, `decay_figures.py` | notebook §13, the decays only: `decay.analyze(B, A, cfg)` (decay frames, dS/dt and decay-rate kymographs, per-decay × A-P loss / rate / local peak time, mean frames, A-P profiles with bootstrap intervals over decays, the two readings of the loss), `summary`, `export`, `truth_scenarios`; `aligned` (decays stacked on their peak), `rate_flow` (decay rate against flow speed / convergence), `sink_relations` (rate and positions relative to the sink, sink of the no-transport models); `fig_kymos` (all data, nothing masked, incl. divergence), `fig_events`, `fig_average`, `fig_frames`, `fig_where_when`, `fig_rates`, `fig_rate_flow`, `fig_rate_sink`, `fig_readings`, `fig_truth` |
| `run_flowdyn.py` | `estimate`, `analyze`, `export`, `slurm_commands`; CLI stages |

```bash
g5ht-analysis flowdyn --stage estimate --worm worm001      # ~1.5 min, < 3 GB -> cache/flowdyn/worm001_flow.npz
g5ht-analysis flowdyn --stage analyze  --worm worm001      # tables + no-transport models
g5ht-analysis flowdyn --stage movies   --worm worm001      # movies/flowdyn/ (+ clips/); --centred, --no-full, --no-clips
g5ht-analysis flowdyn --stage trio     --worm worm001      # movies/flowdyn/<worm>_trio.mp4 (+ clips/*_trio.mp4)
g5ht-analysis slurm flowdyn --chain --worms worm001        # estimate -> analyze + movies
g5ht-analysis slurm flowdyn --stage trio --worms worm001 -- --set flow.sigma_xy=0.1 --set flow.sigma_d=1.0 --set flow.erode_px=1
```
**Three-panel movie (`trio`).** Stacked, on one clock: the signal; ∂S/∂t (blue = decaying, red = rising, dark = no
change; cyan outline = decaying faster than 30 % of the decay colour limit; decays and rises have separate colour
limits because decays are slower); the flow arrows coloured by speed over the faded signal. Default arrows = the
centred field, so the three panels show the same instant (`--past-only` for the lagging field of `SideMovie`).
`--rate frac` shows (∂S/∂t)/(S − floor) in 1/s (uniform across a bump that only fades in place); `--field rate`
draws the notebook-21 field (fit with a rate term) instead. The flow cache must have been made with the same
`flow.*` parameters as passed (`--set`, as for every stage).
**Optional temporal low-pass before the fit.** `flow.lowpass_hz` (default 0 = off; e.g.
`cfg.with_(flow=dict(lowpass_hz=0.2))` or `--set flow.lowpass_hz=0.2`) applies a zero-phase Butterworth low-pass
(`flow.lowpass_order`, default 4) along time to the spatially smoothed frames before the estimator
(`estimate.lowpass_time`, called by `prepare`). The filtered frames are the bundle's `X`, so every figure, table and
movie uses them. It is a cache parameter: changing it needs the `estimate` stage again. The noise threshold τ is
computed by passing simulated noise through the same filter. Because the filter is zero-phase, the "past-only"
field then depends on later frames as well.

**Optional denoising through the rate of change.** `flow.denoise='rate'` (default `'none'`; with `denoise_px=3`,
`denoise_s=3`) runs `estimate.rate_denoise` after the low-pass: frames are modelled as floor + static pattern × gain,
the pattern (time-mean above the floor) is kept and the gain is fitted by local least squares over a Gaussian
neighbourhood, so the fractional rate of change is smooth over `denoise_px` px and `denoise_s` s while the fine
structure of the image stays. It assumes fine structure does not move; brightness changes moving over more than
`denoise_px` are kept. Cache parameter (re-run `estimate`); τ is computed with simulated noise passed through it.
Background (worm001, 0.2 Hz low-pass): the ∂S/∂t map of a fall anticorrelates with itself 4 s later (r = −0.46) and
only 70 % of bright pixels decay at a given instant, i.e. ∂S/∂t is dominated by fluctuations at the top of the
pass-band; with 'rate' (3 px, 3 s) r = +0.76 and 89 % decay, for 12 % of the temporal variance removed (a Gaussian
blur of the frames with the same widths: r = 0.74, 28 % removed).

**Decay section (§13, `decay.py`).** Standalone (needs `B`, `A`, `cfg`): `D = DK.analyze(B, A, cfg)` takes seconds
and does not run the estimator. "Decay frames" = usable frames inside the zigzag falls (`cfg.decay.window='fall'`,
or `'sink'` for the first `release.sink_win_s` of each). It shows where the signal is lost (ΔR/R₀), where it is lost
fastest for its size (decay rate −(dS/dt)/(S − b), 1/s; fitted λ(x) with intervals over decays, half-times, a
per-pixel map), when each position starts to decay, and the flow during decays. The ambiguity is stated as one
equation with two unknowns, ∂a/∂t + ∇·(u a) = −k a (a = S − b): `budget` computes the loss rate k required if
nothing moves (u = 0) and if the estimated flow is real; they place the uptake at different positions
(`fig_readings`), and `fig_truth` applies both to 1-D simulations with known λ(x) and u(x). The flow exists only
where the signal gate is on (worm001, 2026-11-18 settings: 9 % of head pixel-frames during decays, 23 % of the lost
signal), so the transport reading covers only that part. Parameters: `cfg.decay` (`DecayCfg`). Outputs:
`cache/flowdyn/<worm>_decays.csv`, `_decay_profiles.csv`, `_decay_sinks.csv`.
Since 2026-11-19 the section shows all data first, with nothing masked by event (`fig_kymos`: signal, dS/dt,
fractional rate, u_x, divergence; grey = no value), then single decays (`fig_events`), their average and whether
averaging is justified (`fig_average`: leave-one-out r of each decay against the mean of the others), the decay
rate against flow speed and convergence (`fig_rate_flow`; the line rate = convergence is what pure transport into a
point would give; the same correlation is computed on the no-transport models as the control), and the decay rate
relative to the sink (`fig_rate_sink`: rate against distance from the sink, sink vs signal maximum / largest loss /
fastest rate, and the sink of the no-transport models). `cfg.decay.landmarks_um = {name: µm}` draws anatomical
reference lines on every A-P axis of the section (empty by default). worm001: the sink is 3 µm from the signal
maximum and 1–4 µm from the sink of the no-transport models, but 25 µm posterior of the fastest decay.

**Presentation figures (§14, `decay_slides.py`).** `DS.render(B, A, D, cfg, which=None, save=None)` draws clean
versions of the decay figures from the same `D`: `maps` (mean signal | decay rate per pixel), `profiles` (λ(x),
half-time, u_x, |u_x|), `frames` (all / thirds × signal | decay rate | flow), `sink` (rate and the signal at the
peak / 33 % / 67 % of the decay, aligned on the sink), `readings` (§13i). Rules: median over decays with a 95 % band
only, one sink (the median), one A-P axis, and one fixed three-column canvas in inches (`_canvas`) so panels of
different figures line up; figures are shown and saved uncropped (`bbox_inches=None`), as
`figures/flowdyn/<worm>_decay_slide_<name>.{png,pdf}`.

In the notebook, `RUN_FLOW = None | 'local' | 'slurm'` loads the cache, runs the estimator in place, or prints the
Slurm commands; `MAKE_MOVIES = True` renders the movies.

**Reading the results.** A no-transport model that reproduces the measured flow shows transport is not needed, not
that it is absent (a free per-pixel rate can imitate real advection; see `tests/test_flowdyn.py`). The separable
model is the strict one. The discriminating signatures are the fine-structure shift, signal gained at the sink and
the width of the profile. worm001: sink 12 µm posterior of the source, on the signal-profile peak; no gain at the
sink, no structure moving, profile broadens; decay fastest at the peak (half-time 16 s at 64–77 µm); rises have a
net posterior direction the separable model lacks.

### 21 Flow with a gain / loss term — `notebooks/21_flow_with_rate_term.ipynb` (`flowdyn/source.py`, `source_figures.py`)

Addresses the caveat of notebook 20 inside the estimator: the same windowed fit with an extra unknown,
`S_t + u·∇S = m (S − b)` (`mult`: a rate, 1/s) or `= c` (`add`: a uniform source). For conserved signal carried by
u and lost at rate λ, `m = −(λ + ∇·u)`, so `λ = −m − ∇·u`. Needs the notebook-20 flow cache.

- `source.solve(inp, fc, model, sc)` → u_x, u_y, m / c, `ident` (0 = motion and rate indistinguishable in that
  window; estimates below `SourceCfg.ident_min` are dropped), and the variance shares `r2_rate` (u = 0), `r2_flow`
  (plain), `r2_full`, `uniq_flow`, `uniq_rate`, `shared`.
- `source.analyze(B, A, cfg, sc)` → fits (cached in `cache/flowdyn/<worm>_source.npz`), kymographs, `partition`,
  `event_flow` (what is left of the source / sink jump), `rate_profile`, and `model_alias`: the same fit on the
  no-transport movies of notebook 20 (`<worm>_source_models.npz`), i.e. the flow that remains when nothing moves.
- `source.validate(cfg)` → the fits on the synthetic ground truth (table + runs for `source_figures.fig_validation`).
- CLI: `g5ht-analysis flowdyn --stage source --worm worm001 [--models mult add]`; Slurm stage `source`.

**Limits that stay** (stated in the notebook, measured in its §2 and §8): the rate is assumed uniform over the
window, and uniform motion of a Gaussian-like bump is exactly a rate varying linearly along A-P, so rate gradients
leak into flow; the rate is assumed constant over 6 frames, so fast rises leak more than decays; `add` is worse
than `mult` everywhere. Ground truth: translation kept (0.996 of 1 µm/s); false flow of an in-place decay reduced
to 2 % (uniform), ~20 % (standing profile or rate gradient); in-place rises to 17–88 %; true contraction recovered
(r = 0.98 with the true velocity, λ 0.064 vs 0.071 /s).

worm001: the jump across the source falls from 1.07 to 0.42 µm/s and across the sink from −1.00 to −0.20; the rate
alone explains 0.23 of the windowed S_t², flow alone 0.12, flow beyond the rate 0.01; a tail-ward drift of
+0.24 µm/s during rises survives and the no-transport controls do not reproduce it.

Notebook 20 §9c (`figures.fig_rate_kymo`, `fig_cycles_rate`, `kinetics.rate_kymo`, `rate_at_marks`) puts u_x, the
sources / sinks and the fractional rate of change (dS/dt)/(S − b) on one time axis. Notebook 21 is written in plain
language: `source_figures.fig_intuition` (why fading and sliding differ), `fig_scorecard` (ground-truth test), then
the recording; technical views are in its §7.

All spatial axes in the notebook-20 / 21 figures and movies are in µm (A-P from the nose, D-V), with the same
limits and ticks as the kymographs (`figures._ap`, `_space`, `_image`).

### 22 A common A-P axis across worms — `notebooks/22_ap_common_axis.ipynb` (`apalign/`)

Every recording is straightened onto the same grid, but the same anatomy sits at different columns in each worm
(the grid starts at the first centreline point, not at an anatomical point, and worms differ in size; the constant
`NOSE_BIN = 33.3` of `spatial/spatiotemporal.py` is off by a different amount per worm). Here worm001 is the common
axis: the user marks numbered points (1, 2, 3, ...; the same number = the same anatomical place) on worm001 and on
each other worm, on RFP z-max projections, and a monotone piecewise-linear map through the pairs puts any A-P array
of that worm on worm001's axis. A per-worm D-V flip (worm upside down relative to worm001) is saved with the points.

| module | what |
|---|---|
| `config.py` | `load` (reference, worms, kymograph array, `landmark_dir`), `map` (`seed_from_pilot`, `extrapolate`), `kymo` (window, `scale`, `min_worms`, `require_encounter`), `style` |
| `mapping.py` | `ApMap(target, reference)` with `to_ref` / `to_target` (native px), `warp_columns` (arrays on the 166 product columns), `warp_native` (native px), `flip_dv` and `warp_image` (A-P map + D-V flip for (..., D-V, A-P) arrays: use these for 2-D / 3-D work), `leave_one_out`, `segment_table`; point-set logic `order`, `numbers`, `renumber`, `bounds`, `spread`, `review`. Pure numpy |
| `data.py` | `load_anatomy` (z-max of `rfp_ref_native`, cached), `load_kymo`, `stack` (all worms on a common time grid, before / after), `load_record` / `load_landmarks` / `save_landmarks`, `load_dv_flip`, `load_map(worm)` (carries `dv_flip`), `status` (with `review`), `point_colors` |
| `tool.py` | `ap_align_tool(cfg)`: ipympl tool, needs `%matplotlib widget` |
| `figures.py` | `fig_images`, `fig_landmarks`, `fig_rfp_profiles`, `fig_leave_one_out`, `fig_kymo_grid`, `fig_mean_kymo`, `fig_mean_profiles`, `fig_similarity` |

```bash
g5ht-analysis apalign                      # which worms are labelled
g5ht-analysis apalign --stage figures      # validation figures -> figures/apalign/
```

**The tool.** Four stacked panels on one A-P axis (µm): worm001 with its points, the worm being labelled with
draggable lines, a magenta / green overlay of worm001 and the mapped worm, and the two RFP A-P profiles.
- Points: worm001 defines them. The NUMBER shown (and the colour, `style.cmap_points`) is the point's rank along
  worm001, anterior first. `add point` + a click on worm001 creates one and renumbers everything behind it.
- Labelling: drag a line (it stops at its neighbours), left-click a dashed line (= where the current map predicts a
  missing point) to place it, right-click a line to remove it from that worm. Keys: ← → nudge, delete, ctrl+z / y.
- Reference: `edit reference` unlocks worm001's lines; right-click twice deletes a point for every worm.
- `flip D-V` mirrors the shown worm about its midline (saved as `dv_flip`).
- Worm list tags: `·` new, `✓` up to date, `!` needs a look (worm001 gained a point or one of its points moved since
  the worm was saved), `*` unsaved. `next to do` walks the unfinished worms. Undo / redo cover the whole session.
- `save`, `save reference`, `save all` write `<dataset>/landmarks/ap_landmarks.json` (written whole via a temporary
  file; previous file kept as `.bak`). Saving is refused while a map is unusable.
- A worm001 without a file starts from its landmark-pilot points; unlabelled worms start from a guess (worm001's
  points shifted to the worm's anterior tissue edge) that is never saved unless the user saves that worm.
- Every action is a method taking point numbers (`tool.set`, `remove`, `add_reference_point`, `set_flip`, `undo`,
  `save`, `save_all`, `todo`); the tests drive the tool through these and through synthetic mouse events.

**Decisions and pitfalls.**
- Points are stored in native px (0.36 µm); product column c is centred at native px 3 c + 1.
- Identity vs number: files key points by a stable id that is never reused; numbers are derived from worm001's
  current order (`mapping.numbers` / `renumber`). So adding or deleting a reference point renumbers every worm
  without rewriting any file. `data.load_landmarks` returns numbers by default (`numbered=False` for ids). Files of
  the first version (keys nose … phx_int) are read as ids 1-6 (`data.LEGACY_NAMES`).
- Order is enforced, not checked afterwards: a worm only holds points worm001 has, in worm001's order
  (`mapping.bounds`), so a usable map exists whenever two points are shared.
- Missing points are never auto-placed at the predicted position: that would add no information and make the
  leave-one-out error of that point exactly zero.
- A map uses the points a worm shares with worm001 and always worm001's current positions. `data.status` /
  `load_maps` report worms that need review (`mapping.review`, from the reference snapshot stored in each file).
- `dv_flip` reverses image rows (mirror about the centreline). It does not touch A-P kymographs; any 2-D / 3-D
  cross-worm comparison must go through `warp_image` / `flip_dv`.
- Beyond the outermost points the nearest segment's stretch continues (`map.extrapolate`); nothing checks the map
  posterior of the last point.
- After mapping, the points used coincide by construction. The accuracy number is the leave-one-out error
  (`fig_leave_one_out`); the RFP comparison is not independent of the labels, the signal comparisons are.
- Time is aligned to the encounter. ctrl002, ctrl003 and ctrl005 have no encounter label and are left out of the
  time-aligned figures unless `kymo.require_encounter=False`; ctrl001 (72 s) is excluded from averages.
- `sigbeh/pooled.py` still aligns worms by the constant nose position; switching it to `warp_columns` is the next step.

Tests: `tests/test_apalign.py`: the map recovers a known piecewise stretch, invalid columns stay NaN, D-V flip;
point numbering / bounds / review; and the tool itself driven headless on fake anatomy in a temporary folder (adding
a reference point renumbers and old files stay valid, drags stop at neighbours, undo / redo, two-step reference
deletion, review flags, guesses never saved silently, damaged file reported).

### 23 The nerve ring in cross-section — `notebooks/23_nerve_ring_section.ipynb` (`nralign/`)

Notebook 22 aligns worms along A-P. This study aligns them in the other two axes, in the cross-section through the
nerve ring: M-L (= imaging depth z, 39 slices x 1.08 µm) and D-V (rows). Per worm the user picks the A-P **band**
of the nerve ring and fits a **ring** (donut) to the section through it: a centre plus right / bottom / left / top
of the inner edge and of the outer edge. Two worms are matched by ring coordinates (angle θ, normalised radius ρ:
0 centre, 1 inner edge, 2 outer edge). The purpose is the distribution and spread of the signal in the ring before
vs after the encounter.

| module | what |
|---|---|
| `config.py` | `load` (reference, worms, `landmark_dir`, `ap_landmark_dir`, `cache_dir`), `band`, `ring` (guess radii, unrolled grid), `signal` (`project` mean / max, `min_voxels`, pre / post windows, `scale`, `require_encounter`), `style` |
| `ring.py` | pure numpy. `Ring` (centre, 4 inner + 4 outer radii; `to_polar`, `from_polar`, `moved` with limits, `flipped`, `recentred`), `RingMap(target, reference, dv_flip)` (`to_ref`, `to_target`, `scales`), `sample` (NaN-aware bilinear), `warp_section`, `unroll`, `ring_coords`, `zone_means`, `leave_one_out` |
| `data.py` | `load_record` / `save_record` (`nr_landmarks.json`), `predicted_band` (through the notebook-22 A-P map), `review_reasons`, `status`, `load_map` / `load_maps`, `load_volume`, `section`, `extract` (signal cache), `load_signal`, `stack` |
| `tool.py` | `nr_align_tool(cfg)`: ipympl tool, needs `%matplotlib widget` |
| `figures.py` | `fig_bands`, `fig_sections`, `fig_ring_geometry` (+ `loo_table`), `fig_anatomy_mean`, `fig_signal_maps`, `fig_signal_mean`, `fig_polar_kymo` (radial / angular), `fig_radial_profiles`, `fig_zone_traces`, `fig_similarity` |

```bash
g5ht-analysis nralign                                     # band / ring / signal-cache state per worm
g5ht-analysis slurm nralign --stage extract --all-worms   # cut the signal sections (~10 s, 0.5 GB per worm)
g5ht-analysis nralign --stage figures                     # every figure -> figures/nralign/
```

**The tool.** Top row: worm001 and the shown worm from the side with their band (two draggable lines). Bottom row:
worm001's section with its ring, the shown worm's section with its ring, and a magenta / green check of the worm
mapped onto worm001.
- Reference first: with nothing saved, `edit reference` is ticked; set worm001's band, fit its ring, `save
  reference`. A target cannot be saved while worm001's ring is a starting guess.
- Band of a target: starts as worm001's band through the worm's notebook-22 A-P map (dashed, `predicted`, follows
  worm001's band); dragging a line makes it `manual`; `band: follow A-P map` reverts. No A-P map = a copy of
  worm001's px positions, with a warning.
- Ring: side handles move along their own axis only and stop at the other edge; the cross moves the whole ring;
  outer handles may sit up to 12 µm outside the image (ring cut by the image edge). `centre on inner edge` recentres
  without moving handles. A new worm starts with worm001's shape on its own tissue centroid: a guess, flagged until
  a handle moves or `accept ring` is pressed.
- Tags `·` new, `✓` done, `!` needs a look, `*` unsaved; `next to do`; undo / redo; arrow keys nudge; atomic saves
  with `.bak`; errors shown in the tool. Every action is a method (`set_band`, `follow_map`, `move`, `recentre`,
  `accept`, `reset`, `save`, `save_reference`, ...).

**Decisions and pitfalls.**
- Polar map, not two independent 1-D stretches: separable stretches misplace the ring on the diagonals. Between the
  4 sides each edge follows a quarter ellipse. Angles are kept: there is no roll correction (a rolled worm would
  show as a pattern rotated in θ).
- Frames: rings are stored in the RAW image frame (µm); the ALIGNED frame applies the worm's D-V flip
  (dv -> 72 - dv). The flip lives only in notebook 22's `ap_landmarks.json`; changing it there does not invalidate
  saved rings. `RingMap` holds aligned rings plus `dv_flip`, and `warp_section` / `unroll` / `ring_coords` take RAW
  arrays and do the flip in coordinates (the product grid covers 71.28 of the 72 µm, so arrays are never reversed).
- M-L is imaging depth, not anatomical left / right, and deep slices are dimmer: left-right differences are
  optical until shown otherwise.
- A ring saved without being adjusted has `ring_guess: true` and gives no map (`data.usable`).
- Review flags (`data.review_reasons`): ring not fitted / still a guess; band moved since the ring was fitted
  (`ring_band_px`); a `predicted` band that is no longer where the A-P map puts worm001's band.
- Signal sections are cached per worm, keyed by the band they were cut from: a moved band makes the cache `stale`
  and `stack` then skips the worm (rerun `extract`). Both `mean` and `max` over the band are cached; analyses
  default to `mean` (max of a noisy ratio is biased upward); anatomy images use max.
- Only `valid_mask` voxels enter, and a section pixel needs `signal.min_voxels` (2) of them: rim pixels on one
  voxel are noisy. Much of the section is therefore empty (grey), differently per worm; averages show worms per
  pixel and need `signal.min_worms`.
- After alignment the 8 handles coincide by construction. Accuracy = leave-one-out (one radius from the other three
  of its edge). The RFP comparison is not independent of the fit; the signal comparison is.
- Unrolled (θ, ρ) views and zone traces need only each worm's own ring, no resampling onto worm001.
- ctrl002, ctrl003, ctrl005 have no encounter label (left out unless `signal.require_encounter=False`); ctrl001 is
  excluded from averages.

Tests: `tests/test_nralign.py`: ring coordinates round-trip and the map sends handles onto handles; limits;
a ring-bound pattern lands on the reference ring after warping (with and without D-V flip), NaN stays NaN; the tool
driven headless (band follows the A-P map, clamped drags, undo, raw-frame saving, review flags, guess saved as
guess, damaged file reported); and extract -> stack on fake data.

### 24 Build every cache — `notebooks/24_build_caches.ipynb` (`caches/`)

One place for every cache that notebooks 15-23 and 25 read. `caches/steps.py` holds an ordered list of `Step`s
(worm tables → kinematics → pooled eigenworms → [behaviour states] → sigbeh summaries → flow (estimate, analyze,
decays, rate-term fit) → A-P anatomy → nerve-ring sections → recording-QC caches → [exports]). Each step knows its
items (worm, flow worm, recording, (model, K), or "all"), its outputs, its inputs and the plain function that builds
it (called directly, not through `main()`: some `main()`s switch matplotlib to Agg).

```bash
g5ht-analysis caches                                   # status of every step
g5ht-analysis caches --stage detail --step sigbeh      # one row per item
g5ht-analysis caches --stage build [--step kin basis] [--worm worm001] [--force] [--optional] [--heavy]
g5ht-analysis slurm caches --stage build               # the same as one Slurm job
```

- **States of an item:** ok / stale / missing / blocked. Stale = an input is newer than an output, judged by file
  times (the product's `created_at` for the preprocessed zarr), or a cache made with other settings (flow: compared
  parameter by parameter without loading the flow; nerve ring: cut from another band). Rebuilding an upstream cache
  therefore marks everything downstream stale, on purpose. Blocked = a hand-made file is missing (nerve-ring band).
- **Behaviour of the recording (step `beh`, notebook §2b; added 2026-11-20).** Not a cache and not built here:
  it is made by `g5ht-processing` (`g5ht slurm nir`, then `g5ht slurm preprocess -- --stages signal`, which writes
  `beh_*` into the product). `behaviour(ctx)` lists per worm the raw NIR file (`<date folder>/<dataset>.h5`), the
  NIR results, the sync file and `beh_velocity` in the product; `submit_behaviour(ctx, dry_run=True)` submits the
  two chained Slurm jobs for worms in state missing (`g5ht-analysis caches --stage behaviour [--submit]`). A worm
  with no raw NIR file is blocked there, and through `Step.needs` in worms / kin / sigbeh / st_summary / g1d / nose
  (`detail` has a `why` column; `run` prints the reason and skips). Before this, such a worm gave
  `KeyError: 'velocity'` in the worm tables and `cache/worms/<worm>.npz missing` in sigbeh. A raw file whose name
  differs only in the date (acquisition typo) is reported with the `ln -s` that would expose it.
- **Optional steps** (`kind` = optional; built only with `RUN_STATES` / `RUN_OPTIONAL` in the notebook, `--optional`
  or `--step` on the command line): the whole behaviour-state chain of notebook 17 (`st_*`; the HMM fits also need
  `heavy`), and two exports nothing reads (global1d event tables, nose arrays). The user's call (2026-11-20): the
  states analysis is optional always.
- **Login-node guard:** `run` raises without a Slurm job (`SLURM_JOB_ID`) unless `allow_login`; the status tables work
  anywhere. Note that an interactive Slurm session counts as a compute node: executing the notebook there builds.
- **Flow settings:** one flow cache per worm, tied to `flow.*`. `Ctx.flow_settings` defaults to notebook 20's
  (`sigma_xy=0.1, sigma_d=1.0, erode_px=1, lowpass_hz=0.2, denoise='rate'`); notebook 21 asks for the package
  defaults and so refuses that cache until the two notebooks agree. The rate-term fit uses notebook 21's `SourceCfg`
  (`Ctx.source_settings`), not the command line's.
- `_st_fits` lists the (model, K) fits that exist on disk (the configured grid only for a model with none), so a
  deliberately smaller grid is not reported missing.
- `common.usable.fingerprint` is memoised for 60 s (`fresh=True` bypasses): the status tables ask for it per item.
- Notebooks 15-23 carry a one-line pointer to this notebook; their own cache cells are untouched.

Tests: `tests/test_caches.py` (missing → ok → stale by file times, downstream staleness, failures do not stop the
rest, heavy and login guards, flow-settings comparison).

### 25 Recording QC and the usable decision — `notebooks/25_recording_qc.ipynb` (`recqc/`, `common/usable.py`)

Supersedes notebook 00 as the place to judge a recording (00 stays for interactive digging). Covers every dataset of
a `datasets.txt` section (default PREPROCESS, 43), registered in `worms.csv` or not.

| module | what |
|---|---|
| `common/usable.py` | the decision file `<dataset>/qc/usable.json`: `verdict` (usable / not_usable / unsure), `aspects` (signal, locomotion, posture_nose, pumping, encounter), `t_range_s`, `reasons`, `note`, `fingerprint`; `load` / `save` / `table`; `Decision.ok(aspect)`; `REASONS` |
| `common/registry.py` | `usable(aspect=None, include_unreviewed=True)`, `decision(name)`, `by_group(..., usable_only=False, aspect=None)`: opt-in, defaults unchanged |
| `recqc/config.py` | `load` (section, datasets, `decision_dir`, `cache_dir`), `check` (every threshold), `view`, `style` |
| `recqc/data.py` | `recordings`, `prerequisites` (what exists + the command that fixes it), `build` → `cache/recqc/<dataset>.npz`, `load` → `Bundle`, `cache_state` |
| `recqc/checks.py` | `run` → list of `Check` (aspect, item, ok / warn / fail / info / na, value, rule, meaning), `suggest`, `summary` |
| `recqc/figures.py` | `fig_space`, `fig_quality_maps`, `fig_signal_maps`, `fig_imaging`, `fig_signal`, `fig_behaviour`, `fig_tracking`, `fig_zoom`, `fig_coupling` (`PANELS`); `cohort_table`, `fig_contact` |
| `recqc/tool.py` | `review_tool(cfg)`: ipywidgets decision tool (works with inline matplotlib) |

```bash
g5ht-analysis recqc                          # prerequisites + decision per recording
g5ht-analysis slurm recqc --stage build      # QC caches (one job; ~5 s per recording)
g5ht-analysis recqc --stage figures --dataset worm001
```

**Decisions and pitfalls.**
- The automatic checks are a guide. `suggest`: not usable when a signal check fails; unsure when the encounter fails
  or a key check warns (`KEY_CHECKS`); else usable. Thresholds were calibrated on the 43 recordings of 2026-11-20
  (suggestion = not usable exactly for the 6 scorecard FAILs); the null-region warning sits at ×5 because typical
  recordings are at ×2-4. The local registration score has no absolute scale (worm001's median is 0.77 and it is a
  good recording): the registration check uses the fraction of volumes flagged `zncc`, not a score threshold.
- A decision stores a fingerprint (product `created_at`, schema, volumes, encounter volume, NIR format). When it no
  longer matches, the decision is kept and flagged stale (`!` in the tool); saving again confirms it.
- `not_usable` saves all aspects off; `usable` needs at least one aspect; `not_usable` / `unsure` need a reason or
  a note. The usable time range (s from the recording start) is stored and returned, not applied anywhere yet.
- The QC keeps its own kinematics files (`cache/recqc/kin/`), re-read from the NIR results whenever they or the
  product's volume clock change. It deliberately does not read `cache/kinematics/<worm>.npz`: on 2026-11-20 six of
  those had a different volume count than the re-preprocessed product.
- All QC figures use seconds from the recording START (the whole recording is under review); other notebooks use
  seconds from the encounter. Motion energy and P(move) are scaled on the whole recording here (notebook 19: on
  the post-encounter window), so compare recordings on the rad/s and µm/s rows.
- `build` never reads the 4-D movie: S, maps and snapshots come from `zmip`; projections from the static volumes.
- `kinematics.posture.to_volumes` used to raise when no frame of a recording was valid; it now returns NaN.
- Old NIR files (format 1) are read with `allow_v1` so the recording can be reviewed; the velocity check fails.
- Group of an unregistered recording is parsed from its name (gfprfp → gfp, ADF-TeTx / ADFT → adft, NSMT → nsmt).

Tests: `tests/test_recqc.py` (decision round trip, staleness, registry filters with unchanged defaults, checks on
synthetic recordings, the tool driven headless incl. every tab, cohort table).

### 26 Results across worms — `notebooks/26_across_worms.ipynb` (`xworm/`)

Uses notebook 22's A-P maps and notebook 23's ring maps to put every worm on one clock (time from the encounter)
and one frame (worm001's), then: A-P kymographs, A-P x D-V maps, nerve-ring maps / kymographs / time series (single
worms and averages), and a per-pixel timing analysis that localises pre-encounter activity whatever its timing.
Default group: g5ht.

| module | what |
|---|---|
| `xworm/config.py` | `load` (groups, notebook-25 decision, `signal` = ratio / gfp / rfp), `time`, `filter` (extra low-pass), `baseline`, `scale`, `latency`, `style` |
| `xworm/channels.py` | GFP and RFP alone on the three views: `extract` → `cache/xworm/<worm>_chan.npz` (from `extract.zarr`), `state`, `load` (relative fluorescence, bleach curve divided out, 0.3 Hz low-pass) |
| `xworm/data.py` | `table(cfg)` (who is in and why not, encounter label vs product), `load(cfg, what)` → the bundle `D` (`ap`, `apdv`, `sec`, `polar`, `ang`, `rad`, `zones`, `sect`, `g`; all `(W, Tg, ...)`), `regions`, `sub`, `judge` |
| `xworm/baseline.py` | `lowpass` (the extra low-pass, pre-encounter piece only by default), `quiet_window` (per worm, on the whole-head trace), `rebase` (x' = (1 + x) / (1 + b) - 1), `moving_mean`, `smooth` |
| `xworm/latency.py` | `times` (one worm: amp, noise, responds, t10 / t50 / t90, rise, t_on, a_pre, pre_ratio, occ), `maps`, `pool`, `run(D, what)`, `bin_space`, `realign` |
| `xworm/behavior.py` | signal vs behaviour after the encounter (notebook sections 11 - 13): `load` → bundle `Bh` (one record per worm on its own volume times; behaviour from notebook 25's QC cache), `stages` (raw / minus the common component / minus the delayed common component), `tuning` (behaviour by each position's own phase, time-shift chance level), `phase_kymo` (signal on the whole-head clock), `xcorr`, `encode` (held-out R2 from behaviour, from the delayed common component, `unique` = what behaviour adds), `triggered` (reversal starts), `pool_*` (across worms: sign-flip / random-rotation tests), `summary`, `synthetic` (made-up worms with a known answer) |
| `xworm/behfig.py` | `fig_beh_windows`, `fig_beh_example`, `fig_phase_curves`, `fig_stages`, `fig_common`, `fig_phase_maps`, `fig_phase_worms`, `fig_phase_kymo`, `fig_xcorr`, `fig_encode`, `fig_rev_triggered` |
| `xworm/osc.py` | the slow cycles themselves, no behaviour (notebook section 14): `units(Bh, 'pos' \| 'reg')` → bundle `U` (A-P positions, or the 10 regions between the notebook-22 reference points), `measures` (per place: size, cycle length three ways, rhythmicity, share in the slow band, spread of peak-to-peak times, locking / lead against the whole head, chance level from random-drift signals), `pairs` (per pair of places: phase locking + time-shift level, delay from the phase, correlations, cross-correlation peak and delay, envelope correlation), `pool_measures`, `pool_pairs` (sign-flip test of the delays), `distance`, `summary` |
| `xworm/oscfig.py` | `fig_osc_example`, `fig_osc_traces`, `fig_osc_spectra`, `fig_osc_profiles`, `fig_osc_matrices`, `fig_osc_worms`, `fig_osc_delays`, `fig_osc_distance` |
| `xworm/figures.py` | `fig_coverage`, `fig_baseline`, `fig_filter`, `fig_absolute` / `absolute_table`, `fig_kymo` / `_grid` / `_mean` (`what` = ap, ang, rad), `fig_traces` (g, regions, zones, sect), `fig_windows` / `_grid` (apdv, sec, polar), `fig_latency_demo` / `_check` / `_profiles` / `_maps` / `_worms`, `fig_onset_gallery` / `_summary`, `onset_table`, `core`, `fig_realigned`, `fig_relative` |

```bash
g5ht-analysis xworm                     # the worm table
g5ht-analysis xworm --stage figures     # every figure -> figures/xworm/ (compute node: ~2 GB)
g5ht-analysis slurm xworm --stage extract --all-worms   # GFP / RFP alone, only for --signal gfp | rfp (~1 min, ~4 GB read per worm)
g5ht-analysis xworm --stage figures --signal gfp
g5ht-analysis xworm --stage figures --no-beh       # without the signal-vs-behaviour and slow-cycle figures (sections 11 - 14)
```

**Decisions and pitfalls.**
- `load.signal='gfp'` / `'rfp'` run the whole notebook on one channel (dG/G). The product holds only the ratio, so
  the channels are cut from the stage-A cache into `cache/xworm/<worm>_chan.npz` (optional step `xworm` of notebook
  24). On 2026-11-30 GFP gave the same picture as the ratio and RFP showed no nerve-ring band before the encounter.
- Extra low-pass (`filter.lowpass_hz` 0.05 Hz): pre-encounter movement wiggles sit at about 0.05 - 0.25 Hz, below the
  product's 0.3 Hz cutoff. It is applied to the pre-encounter piece only, ending `guard_s` (5 s) before the encounter,
  with mirrored ('even') padding: filtering across the encounter, or with scipy's default 'odd' padding, spreads the
  start of the response backward and manufactures a pre-encounter ramp (seen on worm010 / 014 / 025).
- Worms already active when the recording starts have no quiet stretch: their dR/R is flat before the encounter
  whatever the baseline. `fig_absolute` shows the core ratio over a reference region (A-P 40 - 80 um) with no
  baseline in time; `baseline.scope='all'` lets the quiet window lie after the encounter.
- Colours: signal from 0 up on a one-sided map (`style.signed=True` = two-sided); times on a two-sided map with the
  encounter in the middle.
- Part 2 (sections 11 - 13, `cfg.beh`): signal vs behaviour pooled across worms. Sensor worms from `beh.t_from_s`
  (5 s) after the encounter, GFP controls (`beh.ctrl_groups`) on their whole recording beside them. Every analysis
  runs on three stages of each A-P position: as recorded, minus the common component at the same moment, minus the
  common component with delays allowed (±20 s). Only the third stage tests "more than one time course plus a
  delay": a delayed copy minus the original leaves a residual that is still locked to the cycle.
- The common component is the MEDIAN over the other positions (`beh.common`). With the mean, a signal carried by a
  few positions leaks into it and comes back, sign reversed, at every other position (seen on the made-up worms).
- `encode` fits "common component + behaviour" in two steps per training set (behaviour on the residual). A joint
  ridge with one strength made `unique` negative (-0.15) wherever behaviour added nothing.
- A phase analysis ignores amplitude: a tiny residual can be tuned. Read `fig_encode` (held-out R2) beside the
  phase maps.
- Worms with fewer than `beh.min_cycles` (2) slow cycles or with a position covered in less than `beh.min_cover`
  (60 %) of the window are listed in `Bh['status']` with the reason, not analysed.
- Part 3 (section 14, `cfg.osc`): the slow cycles on their own, for A-P positions and for the 10 landmark regions,
  on the bundle `Bh` of Part 2 (same worms, window and band). Delay sign in every place x place matrix: + = the
  ROW place is earlier.
- "Is it a rhythm" is tested against random-drift signals (random walk + measurement noise with the place's
  variance, 1- and 2-sample correlation and gaps) pushed through the same band-pass: band-passing any drift looks
  like a wave. Rhythmicity = the FIRST side peak of the autocorrelation of the slow band (the largest value at
  any later delay picks the 2nd or 3rd repeat; the correlation at "one period" taken from the phase is wrong
  because the three ways of measuring the cycle length do not agree on a broad-band signal).
- Section 15 (single cycles): `osc.cycle_bundle` (trace from `osc.cyc_from_s` = -30 s, so the encounter rise is
  whole; sensor worms only, no minimum number of cycles) → `osc.cycles(Bc, 'head' | '<region>')` = one row per
  cycle, found as peaks / troughs on the smoothed trace (not with the band-pass, which distorts the first rise);
  `first_vs_later`, `oscfig.fig_cycle_traces`, `oscfig.fig_cycles`. The first cycle starts at the foot of the
  rise (`osc.cyc_foot`), not at the lowest pre-encounter point, so its duration is not inflated.
- No cache for the ratio signal: products + `cache/nralign` are read in about 60 s. A worm needs an A-P map and an encounter in
  its product; without a fitted ring or an up-to-date section cache it is NaN in the ring arrays (`D['has_ring']`).
- Time 0 is the product's encounter frame. `table` compares it with `qc/encounter.json` (`label` column). On
  2026-11-30 eight products held an older encounter than their label (worm009, 011, 012, 017, 020, 023, 024, 026;
  up to 67 s off) and were re-run with `g5ht preprocess --stages signal --force`. The label's `confocal_volume` is
  the right key (it equals the NIR-sync volume for every worm); its `confocal_time_s` is on an older clock for
  worm004 and must not be used. `nralign.data.cache_state` now reports `stale` when the cached encounter time differs
  from the product's.
- Baseline: one quiet window per worm (20 s stretch at the 20th percentile of the pre-encounter stretch means of
  the whole-head trace), applied to every pixel. Per-pixel windows (`baseline.per='pixel'`) push noisy pixels up;
  the lowest stretch (`pct=0`) follows dips. `baseline.windows` sets a worm's window by hand.
- Re-basing happens on each worm's own grid, before mapping (mapping is linear interpolation).
- Noise for the timing is the robust s.d. of the trace's change over 10 s (`latency.noise='diff'`): a median-based
  s.d. over the pre-encounter period counts an early step as noise and then misses it.
- Two times per pixel on purpose: main rise (walk back from 90 % of the response) and first active (first 5 s above
  the active level). They differ for a worm that steps up early and rises again at the encounter.
- First-active times depend on how long a worm was recorded before the encounter (`latency.search_from_s`).
- Window maps use one colour limit before the encounter and another after it; kymograph grids one per panel.
- `fig_realigned` uses only worms first active earlier than `before` (default -10 s), selected by the core trace.
- Everything is descriptive: no chance level, no GFP control (the controls have no encounter label).

Tests: `tests/test_xworm.py` (slow-cycle tools on signals with a known answer, locking and delays on the made-up worms for positions and regions; signal vs behaviour on made-up worms: the stages remove a delayed common component and keep a local signal, phase tuning and `unique` survive only where the signal is local, the sign-flip test; moving means with gaps; the extra low-pass removes wiggles without a backward leak; the quiet window finds the low stretch and re-basing recovers
a known signal; per-pixel bias; short / missing pre-encounter periods; timing recovers known times on made-up
traces; binning, re-alignment, pooling; the decision rule; the bundle keeps each worm on its own clock; every
figure draws).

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
