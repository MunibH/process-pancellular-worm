> Part of the unified `g5ht` repo. See [`../README.md`](../README.md) for setup, the full
> pipeline → WHOLISTIC → zarr/NIR/validation → preprocessing workflow, and conventions.

# Preprocessing: `g5ht_preproc`

This turns `<dataset>/registered_finetuned.zarr` (T, C=2, Z, H, W; GFP = GRAB-5HT sensor,
RFP = static expression marker) into **clean per-voxel dR/R0 time series**. The output carries
explicit bad-frame, bad-sample and bad-voxel masks, the food encounter, and two baselines.

Run everything heavy on a compute node (Slurm or `srun`), never on the login node.

## Workflow

```bash
cd ~/code/g5ht/g5ht-analysis

# 1. Stage A + B for every dataset in '# PREPROCESS' (or --nd2 <path> for one)
uv run --no-sync python batch/launch_preprocess_slurm.py

# 2. Manual step: check <dataset>/preprocess/qc/report.html, then label the encounter
#    (and any bad frames) in the Studio, the NIR QC app, or the CLI:
uv run --no-sync python -m g5ht_preproc.annotate /path/worm.nd2 --encounter 134
uv run --no-sync python -m g5ht_preproc.annotate /path/worm.nd2 --accept-suggestion
uv run --no-sync python -m g5ht_preproc.annotate /path/worm.nd2 --bad-frames 410-418,900

# 3. Re-run only stage B (minutes) so the pre-encounter baseline / bad frames apply
uv run --no-sync python batch/launch_preprocess_slurm.py --nd2 /path/worm.nd2 --stages signal

# Overview of all datasets (light)
uv run --no-sync python -m g5ht_preproc.summary --section PREPROCESS --out preprocess_summary.html
```

In analysis code:

```python
from g5ht_preproc import load_preprocessed
from g5ht_preproc.access import voxel_matrix, roi_traces, aligned_time, downsample_roi

pp = load_preprocessed('/path/worm.nd2')          # lazy: arrays load on first access
Y = pp.dRR0_filtered                               # (T, Z, H, W) analysis-ready, NaN = invalid
ok = pp.frame_ok                                   # (T,) good frames
t = aligned_time(pp)                               # seconds from the encounter
Yv, coords, w = voxel_matrix(pp)                   # (T, V) valid voxels + table (z,y,x,rfp,weight,R0)
pp_pct = load_preprocessed('/path/worm.nd2', baseline='pct')   # global-percentile baseline variant
```

`load_preprocessed` also reads legacy (v1) outputs, which after the first new run live in
`<dataset>/preprocess_legacy/`. `run_behavior_analysis.py` already uses it.

## Two stages

| stage | input → output | cost | re-run when |
|---|---|---|---|
| **extract** | `registered_finetuned.zarr` → `preprocess/extract.zarr` | ~20 GB RAM, 10–20 min, Slurm | registration changed or a stage-A parameter changed (`--force`) |
| **signal** | `extract.zarr` → `preprocess/preprocessed.zarr` + `preprocess/qc/` | a few GB, minutes | anything else: encounter, bad frames, thresholds, correction, filter |

The extract cache is reused automatically while the source zarr and the stage-A parameters are
unchanged.

### Stage A (extract)
1. **Missing pixels.** Exact zeros are out-of-FOV padding from warping/registration and are
   treated as missing, never as signal.
2. **Background.** For each (frame, z, channel), take the median of the non-zero pixels more than
   `bg_dilate_px` outside the anatomical mask, smooth it over `bg_smooth_s`, and subtract it.
   GFP is dim (in-mask median ~7 counts against a ~3-count background), so skipping this step
   compresses dR/R0.
3. **References and registration QC.** Per z, compute the temporal-median RFP and GFP, and the
   RFP ZNCC of every frame against that reference.
4. **Generous tissue mask.** The anatomical mask (`fixed_mask_*.tif`) ∩ RFP above a
   low-probability (0.2) GMM tissue split.
5. **3×3 in-plane binning** (0.36 µm px → ~1.08 µm ≈ isotropic with the 1.08 µm z step),
   NaN-aware and restricted to tissue pixels.

### Stage B (signal)
1. **Bad frames** (`frame_ok`, `bad_reason_t` bits: `manual`, `zncc`, `intensity`, `missing`):
   * per-z MAD outliers of the RFP ZNCC give bad (t, z) slices, and planes whose mean ZNCC is
     below 0.5 are chronically bad;
   * a frame is bad when more than 30% of good planes are flagged, when its global RFP is more
     than 40% off its running level, when it is mostly out of FOV, or when the user listed it
     (`metadata.json` `bad_frames` + `preprocess/annotations.json`).
   * Bad samples are **NaN**, never silently interpolated.
2. **Static-RFP noise model.** `var = a + b·F`, fitted on intensity-binned medians of RFP and
   GFP. This gives every voxel its *expected* noise from its expression level.
3. **Per-sample RFP misregistration flags** (`bad_sample`). RFP is static, so after dividing out
   the per-frame global factor (bleaching and whole-volume dips, which the correction handles), a
   sample is flagged when it jumps more than `sample_z_k`·σ_expected or its slow level drifts more
   than 30% from the voxel's own level. This catches local misregistration that a slice-wide ZNCC
   misses.
4. **Motion/expression correction** (`correction`):
   * `ratio`: G/R.
   * `ratio_static`: G/R_ref, which adds no RFP noise but leaves GFP bleaching in.
   * `regress`: (G − β·hp(R)) / lp(R), a TMAC-like regression of the fast artifact shared by
     both channels, while division by the slow RFP still cancels bleaching.
   * `bleach` (`none`/`rfp`/`gfp`/`both`) optionally divides out exponential fits. A GFP fit can
     absorb sustained 5-HT changes, so it is off by default.
5. **Encounter.** Priority: `qc/encounter.json` (manual), then `metadata.json` (with a warning on
   disagreement), then a data-inferred suggestion. The suggestion comes from single-changepoint
   fits to pumping (↑), speed (↓) and the global signal (↑); it is used only if ≥2 signals agree
   within 15 s.
6. **Baselines.**
   * `R0_pre` = per-voxel median over good frames in a window ending 30 s before the encounter.
     The guard shrinks to 5 s if needed, and at least 10 s of good frames are required.
   * `R0_pct` = 10th percentile of the *low-passed* signal, which avoids the noise bias of a raw
     low percentile.
   * The primary baseline is `R0_pre` when it is available; `baseline='pct'` gives the other.
7. **Gaps and filtering.**
   * `dRR0` is unfiltered, with NaN at bad samples.
   * `dRR0_filtered` is **analysis-ready**: gaps ≤ `max_fill_s` (3 s) are linearly filled
     (recorded in `filled`) and longer gaps stay NaN. A **zero-phase** Butterworth low-pass
     (0.3 Hz) runs without bridging long gaps, so there is no causal phase lag to bias
     behavior-lag estimates.
8. **Voxel validity** (`valid_mask`, `exclude_reason` bits). Voxels are excluded **only for
   artifacts**:
   * `outside_tissue`, `low_expression`, `noisy` (expected per-sample dR/R noise >
     `max_rel_noise`), `rfp_unstable` (RFP fluctuates ≫ its noise model);
   * `bad_samples`, `saturated`, `low_finite`, `no_baseline`, `bad_zplane`, `small_component`.
   * Quiet voxels are kept: SNR is saved as a QC map only, never used as a cut.
9. **QC.** `qc/report.html` is self-contained, with figures, PASS/WARN checks and parameters.
   `qc/qc_report.txt`, `qc/summary.json` and `qc/*.png` are written alongside.

## Output: `preprocess/preprocessed.zarr` (schema v2)

| array | shape | meaning |
|---|---|---|
| `dRR0_filtered` | (T,Z,H,W) f4 | **analysis-ready** dR/R0 (primary baseline; NaN = invalid voxel / bad sample / long gap) |
| `dRR0` | (T,Z,H,W) f4 | unfiltered dR/R0 |
| `ratio` | (T,Z,H,W) f4 | corrected signal before the baseline (G/R for `ratio`) |
| `bad_sample`, `filled` | (T,Z,H,W) bool | per-sample RFP misregistration flags / short-gap fills |
| `zmip` | (T,H,W) f4 | z-max of `dRR0_filtered` |
| `valid_mask`, `exclude_reason` | (Z,H,W) | validity and the reason bits (`g5ht_preproc.params.EXCL`) |
| `R0_pre`, `R0_pct` | (Z,H,W) | baselines (baseline GFP/RFP = expression-normalized sensor level, comparable across regions) |
| `rfp_ref`, `gfp_ref` | (Z,H,W) | binned bg-subtracted channel levels |
| `expected_noise`, `weight` | (Z,H,W) | noise-model dR/R noise and 1/σ² weight (median valid voxel = 1) |
| `snr_map`, `noise_map`, `finite_frac`, `rfp_excess`, `bad_sample_frac`, `beta_motion`, `tissue_frac`, `sat_frac` | (Z,H,W) | voxel QC maps |
| `frame_ok`, `bad_reason_t`, `t_s` | (T,) | good frames, reason bits (`FRAME_BAD`), confocal time (NIR sync when available) |
| `bad_tz`, `zncc_tz`, `bad_z` | (T,Z), (Z,) | slice-level registration QC |
| `global_rfp`, `global_gfp`, `global_signal`, `bleach_rfp`, `bleach_gfp`, `missing_frac_t` | (T,) | global traces and bleach fits |
| `rfp_ref_native`, `valid_mask_native` | (Z,200,500) | full-resolution RFP reference and mask, for overlays |

The attrs hold `params`, `encounter` {frame, source, confidence, time_s},
`encounter_suggestion`, `baseline` {source, window}, `noise_model`, `bleach_fit`, `mask`
(threshold and exclusion counts), `frames`, the source zarr attrs and `git_rev`.

## Parameters

All parameters live in `g5ht_preproc/params.py` (`PreprocParams`, documented inline).
Resolution order: defaults → `<dataset>/preprocess/params.json` (non-default fields only,
written by the Studio or `--save-params`) → `--set key=value`.

```bash
uv run --no-sync python run_preprocess.py worm.nd2 --stages signal --set correction=regress max_rel_noise=0.8 --save-params
```

## Preprocess Studio (web app)

```bash
srun -p ou_bcs_normal -c 4 --mem=32G --time=4:00:00 --pty \
    uv run --no-sync python -m g5ht_preproc.app --nd2 /path/worm.nd2
# then, on your laptop:  ssh -L <port>:<node>:<port> <user>@<login-host>   (the app prints the exact command)
```

| tab | what you can do |
|---|---|
| Datasets | status of every dataset in `datasets.txt` (extract, output, encounter, % valid, warnings); click to select |
| Frames | ZNCC (t, z) heatmap, global RFP/GFP, applied vs manual bad frames; box-select → mark/unmark bad; z-MIP + NIR frame at the cursor |
| Encounter | pumping, speed and global signal with changepoints and the baseline window; set the encounter at the cursor or accept the suggestion (writes `qc/encounter.json`) |
| Mask | live thresholds (tissue fraction, noise floor, RFP instability, bad-sample/finite fractions, optional GMM) on the stored QC maps; exclusion reasons over the RFP; save to `params.json` |
| Signals | z-MIP movie; click a voxel → GFP/RFP, ratio, dRR0, filtered, flags; live comparison of correction modes and cutoffs for that voxel; population trace |
| Parameters | every parameter (orange = stage A); preview stage B on a few planes; save; run stage B in-process; submit Slurm (signal or extract+signal); live log |
| Report | the dataset's `report.html` |

## Tests

```bash
uv run --no-sync python tests/test_preproc.py      # synthetic data with known truth; seconds
```

They cover background recovery, injected misregistered frames and local jitter, dim and
saturated voxels, the shared motion artifact (ratio/regress remove it), encounter changepoints,
baselines, the pct-baseline identity, manual bad frames, and the loader round-trip.

## Other tools
* `python -m g5ht_preproc.benchmark --out <dir> --control <gfp ctrl nd2s> --sensor <nd2s>`
  scores correction × bleach modes (Slurm). On GFP controls all remaining variance is artifact.
* `python -m g5ht_preproc.qc <nd2>` regenerates the QC report for an existing output.
* `notebooks/preprocess_walkthrough.ipynb` covers loading, baselines, voxel matrices, previewing
  parameters on a few planes, and annotating from Jupyter.
* `legacy/` holds the superseded pipeline (`preprocess.py`, `preprocess_steps/`,
  `validate_preprocessing.py`). `preprocess_methods.py` and `preprocess_tools/` are kept for
  older notebooks.

# Dimensionality reduction: `g5ht_dimred`

Validated low-dimensional descriptions of the volumetric 5-HT signal, used as features for behavior
models and to describe its spatiotemporal dynamics. Input: `g5ht_preproc` output (`dRR0_filtered`).
Output: `<dataset>/dimred/<run>/`, containing `report.html`, `summary.json`, `features.csv`, one
`<method>.npz/.json` per decomposition, ROI/A-P profiles and figures.

```bash
# Slurm (8 CPUs, 48G): the standard recipe on one dataset, a section, or a named variant
uv run --no-sync python batch/launch_dimred_slurm.py --nd2 /path/worm.nd2
uv run --no-sync python batch/launch_dimred_slurm.py                       # '# PREPROCESS' section
uv run --no-sync python batch/launch_dimred_slurm.py --nd2 /path/worm.nd2 --run onfood --set window=post
# compare datasets (light)
uv run --no-sync python -m g5ht_dimred.compare w1.nd2 w2.nd2 --method ica --out dimred_compare.html
```

```python
from g5ht_dimred import pipeline
res = pipeline.load('/path/worm.nd2')          # saved run: res.decs, res.summary, res.features (DataFrame)
```

Interactive walkthrough: `notebooks/dimred.ipynb` (compute-node kernel).

## Recipe (`g5ht_dimred/pipeline.py`)

| step | method | validation |
|---|---|---|
| data | voxels × good frames, each voxel scaled by its noise σ in the fitted band (SNR units); pre/post epochs; ROI labels from `roi.tif` | — |
| rank | **SVCA**: held-out cross-covariance between two spatially separated voxel halves (checkerboard of 2×6×6 blocks with a 1-voxel guard band, so halves never share binning/resampling noise), jointly, pre and post. A dimension counts if it beats a time-shift null **and** at least half its variance is shared (signal ≥ noise); rank = leading run | shuffle-null parallel analysis (within-epoch circular shifts; conservative for slow/oscillatory signals), bi-cross-validated reconstruction vs rank with the SVCA shared-variance ceiling |
| PCA | `epoch_weighting='union'` (default): union of each epoch's own reliable subspace + the encounter step, rotated to joint axes | epoch capture (held-out, vs epoch-only fits), split-half and block-bootstrap reproducibility |
| ICA | spatial FastICA in the PCA subspace → localized sources | restart stability (ICASSO-like), split-half, bootstrap |
| parcels | Ward clustering with 3-D grid connectivity on the PCA-denoised embedding | K = finest parcellation that is split-half reproducible (adjusted Rand ≥ 0.5); held-out leave-one-out prediction shown for each K |
| DMD | TLS-DMD in the PCA subspace (optional delays), jointly and per epoch | rank chosen by held-out 5-s-ahead prediction gain over persistence/AR(1) (one step ahead is trivially predicted for slow signals); bootstrap eigenvalues |
| complex PCA | Hilbert-transform PCA → amplitude (where) and lag (when) maps; phase vs A-P is fitted by a **linear wave** (phase = c + kx) and a **radial source** (phase = c − k\|x − x₀\|: spread outward from x₀ in both directions), plus a standing index \|⟨e^{2iφ}⟩\| for anti-phase (see-saw) patterns | circular-linear R per model, spatial-block bootstrap CI on the chosen model's speed |
| screens | high-passed time courses vs artifact QC traces (ZNCC, global RFP, bad-sample and missing fractions; global GFP is the population signal and is info only), edge dominance, spatial similarity to the registration-instability map, drift power | `suspect` flags listed in the report |
| spread | parcel lag vs A-P distance and encounter-onset delay vs distance: wave (lag ∝ x) vs diffusion (lag ∝ x², t = x²/2D) | model R² |

Why `union`: the pre-encounter dynamics are small and short. A plain joint PCA spends its
components on the large post-encounter variance. Row-reweighting (`equal_variance`) recovers the
pre-encounter structure, but on synthetic data it costs ~17% of post-encounter fit. The union of
per-epoch reliable subspaces gets the same pre-encounter capture with no post-encounter cost. What
can be resolved pre-encounter is still bounded by how much pre-encounter data exists, and the
per-epoch SVCA / epoch-capture panels report this for every dataset.

Reading the results:
- **Shared structure.** ICA cannot separate a propagating oscillation (a rotation-invariant 2-D
  subspace): such components show low stability and are better described by complex PCA.
- **Real dynamics.** DMD frequencies and timescales only mean something when the held-out
  prediction gain is positive.
- **Responses vs waves.** A complex-PCA mode whose envelope is one transient at the encounter
  describes the encounter response, not a travelling wave.
- **Model choice.** In worm001 the dominant complex-PCA mode has an inverted-V phase profile
  (earliest near the nerve ring, later both anteriorly and posteriorly). That is a central source
  spreading outward, not a one-directional wave, which is why the radial-source model exists. A
  high standing index means anti-phase regions rather than propagation.

## Configuration (`g5ht_dimred/constants.py: DimRedConfig`)

`signal`, `pool` (extra z/y/x pooling), `scaling` (`noise`/`none`/`zscore`), `epoch_weighting`,
`window` (`all`/`pre`/`post`), `guard_s`, `block_s`/`gap_s` (CV blocks), `split_block`/`split_guard`,
`min_reliable_frac`, `max_rank`, `rank` (fix), `n_shuffles`, `ica_restarts`, `parcel_ks`/`n_parcels`,
`dmd_rank`/`dmd_delays`/`dmd_tls`/`dmd_horizon_s`, `cpca_band`/`cpca_k`, `n_boot`. Override on the
CLI with `--set key=value`.

Run times are dominated by I/O when the cluster file system is busy. For worm001 on a busy day,
reading the preprocessed signal took about 5 minutes of a 45-minute run, and opening the NIR files
took longer still. Preprocessing therefore now stores per-frame behavior traces (`beh_*`) and
`bad_sample_frac_t` in `preprocessed.zarr`, so analyses never reopen NIR files or 4-D masks.

Tests: `uv run --no-sync python tests/test_dimred.py`. They use synthetic volumes with a known
step, a weak pre-encounter oscillation, a travelling wave of known speed, localized sources and
noise, and check the recovered rank, sources, wave frequency, speed and direction, parcels,
pre/post capture and the noise-component flags.

The previous decomposition code (`decompose.py`, `cluster*.py`, coherence clustering, voxel
segmentation) is archived in `archive/dimred_v0/`.

## Analysis ideas

* First, need a reliable dimensionality reduction technique for the serotonin voxel activity. Too many voxels to relate to very few behavior variables.
  * I want the dimensionality reduction technique to include spatiotemporal information ideally. That way it's easy to relate the components/dimensions to spatial/temporal features and use in downstream modeling. (dynamic mode decomposition comes to mind, but not sure if it's the best option..might be the best option)

* Probability of movement (non-zero velocity) in different serotonin activity bins (on food
  only).
* Regression to find voxels that are correlated with, or predictive of, movement.
* Need to incorporate spatiotemporal dynamics in any model. The idea is that diffusion of serotonin from one location to another could influence behavior, and we need a model that can capture that
* 
