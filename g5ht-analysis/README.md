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
uv run --no-sync python batch/launch_preprocess_slurm.py --nd2 /orcd/data/flavell/001/g5ht/DATA/20260925/date-20260925_strain-gfprfp_condition-starvedpatch_worm003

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

## Registration error: the strategy

Registration error (misregistration during fast movement, defocus, posture-locked deformation) is a
property of the **RFP channel and the registration**, so it is measured there and never from behaviour:
behaviour (posture, speed, pumping) correlates with real 5-HT dynamics, and regressing it out would remove
biology. Three layers, each reported in the QC:

1. **Gross misregistration → flagged, not analysed.** Plane and patch ZNCC, per-sample RFP flags,
   `startup` frames, and the voxel exclusions `bad_samples` / `rfp_unstable` / `reg_noisy`
   (`rfp_excess > rfp_excess_max`, `nuisance_var_frac > max_nuisance_frac`).
2. **Shared artifact modes → regressed out using RFP only.** `regress_local` (own RFP, patch ZNCC, global
   RFP) and `regress_rfp_modes` (+ the top `rfp_modes_k` temporal modes of the whole-worm high-passed RFP:
   common-mode frame events and deformation patterns alike). The default is chosen by the GFP-control
   benchmark, where every bit of remaining variance is artifact, under the constraint that the sensor
   worm's nerve-ring response survives.
3. **What remains posture-coupled → shown and flagged, never deleted.** Stage B stores the body angles from
   the NIR spline per volume (`beh_posture_angles` (T,100), eigenworm projections `beh_posture_pc` (T,4),
   head / body curvature, angular velocity); the QC kymograph shows the 5-HT kymograph over the body-angle
   kymograph, and `summary.json['posture_coupling']` gives the max |r| per A-P bin between the signal's
   spatial pattern (per-frame mean removed, high-passed) and the angle segments, with a shuffle null and
   the variance explained on held-out blocks. Dimred lists posture-coupled components in their own column
   (`posture_abs_r`), outside the artifact count, and offers analysis-only cuts (`max_rfp_excess`,
   `max_patch_bad_frac`, `max_nuisance_frac`, `max_posture_r`).

Measured on 2026-10-07 (control = 20260925 gfprfp worm003, sensor = worm001): the control's A-P pattern
has **no** posture coupling (median max-|r| 0.11 = null), its visible stripes being common-mode frame
events; worm001 has 0.28 overall, 0.71 pre-encounter (misregistered nose) and 0.34 post-encounter (biology
or deformation; the report shows which components carry it). The per-voxel posture residual is diffuse and
not predicted by `rfp_excess` or `patch_bad_frac`, which is why layer 1 alone cannot remove it.

## GFP-control worms

`dataset_kind` is inferred from the folder name (`gfprfp`, `eftgfp` → `gfp_control`; override with
`--set dataset_kind=…`). A control has no sensor, so no resting level below its median and no
pre-encounter window: `baseline_source='percentile'` with `baseline_percentile=50` on the **pooled**
signal (`baseline_space='group'`), the encounter is ignored, the informative-voxel criteria
(`min_coherence`, `min_snr`) are off (they would select noise), and the QC checks that the population
dR/R0 sits at 0 (median within ±0.05, 1st/99th percentiles within ±0.3). Measured before this change the
control's dR/R0 sat at +0.45 (per-voxel 10th percentile of a noisy trace, biased low by ~1.3σ).

## Alternative registrations (`G5HT_TAG`)

`G5HT_TAG=elastix` (or `--tag elastix` on `run_preprocess.py` / `run_dimred.py`; both Slurm launchers
forward the environment) writes `preprocess_elastix/` and `dimred_elastix/` instead of `preprocess/` and
`dimred/`, so `--reg-type registered_elastix` can be run next to the default without clobbering it
(`qc/encounter.json`, `metadata.json` are shared; `annotations.json` falls back to the untagged file).
Build the zarr first: `g5ht-pipeline/tiff_to_zarr.py --nd2 <nd2> --reg-type registered_elastix`.
`python -m g5ht_preproc.compare_registrations --nd2 <nd2> --tags '' elastix` writes one HTML/CSV with the
masked, ratio-based comparison (valid voxels and overlap, patch ZNCC, flagged samples, null region, posture
coupling, nerve-ring response, dimred rank / flags / NMF, side-by-side kymographs).

**Verdict for worm001 (20251028), 2026-10-07, both with `regress_rfp_modes`** (`compare_registrations.csv` in the
dataset dir): elastix alone registers worse than the finetuned registration (median patch ZNCC 0.76 vs 0.87,
10th percentile 0.25 vs 0.40, 96 vs 74 bad frames) and keeps far fewer voxels (50k vs 86k valid, 28 % vs 47 %
of tissue) because the registration-quality cuts remove more. On what survives, the two give the same
analysis picture: null-region std 0.094 vs 0.088, dimred rank 6 vs 6, NMF reproducible (K=3 r 0.95 vs K=4
r 0.86), nerve-ring response 5.2 vs 4.1 dR/R0·s. Elastix's posture coupling is lower (0.30 vs 0.43 median,
pre-encounter 0.66 vs 0.84) but only because its anterior voxels, where the coupling lives, were excluded;
its surviving voxels are not cleaner (RFP excess 1.03 vs 1.00, patch-flagged fraction 0.059 vs 0.043). The
finetuned registration stays the default; the elastix output is kept as `preprocess_elastix/` for
cross-checking components (a component present in both registrations is not a registration artifact).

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
2. **Background** (`bg_mode='ap'`, default). For each (frame, z, channel) the non-zero pixels of
   an annulus `bg_inner_px`–`bg_outer_px` (3–20 px) around the anatomical mask are grouped into
   x-columns of `bg_column_px` (30 px); each column's 10–90 % trimmed mean (`bg_stat`; the old
   integer-count median left a uniform +0.7–1 count offset in GFP) is smoothed along x and over
   `bg_smooth_s`, interpolated to every pixel column and subtracted. This follows the haze
   gradient next to the tissue (RFP: +5–8 counts within 6 px) and its change in time. `'global'`
   restores the single off-worm scalar. GFP is dim (in-mask median ~7 counts against a ~5-count
   background), so skipping this step compresses dR/R0.
3. **References and registration QC.** Per z, compute the temporal-median RFP and GFP, the RFP
   ZNCC of every frame against that reference, and the **local** ZNCC inside overlapping
   `patch_px` (48 px) patches stepping by `patch_step_px` (24 px) (`zncc_patch_tz`, (T,Z,nP)).
   A plane-level ZNCC cannot see the nose (~15 % of a plane) sliding during fast movement; the
   patches can (worm001 pre-encounter: nose 0.85–0.94 vs 0.985 elsewhere).
4. **Generous tissue mask.** The anatomical mask (`fixed_mask_*.tif`) ∩ RFP above a
   low-probability (0.2) GMM tissue split.
5. **3×3 in-plane binning** (0.36 µm px → ~1.08 µm ≈ isotropic with the 1.08 µm z step),
   NaN-aware and restricted to tissue pixels.

### Stage B (signal)
1. **Bad frames** (`frame_ok`, `bad_reason_t` bits: `manual`, `zncc`, `intensity`, `missing`,
   `startup`):
   * per-z MAD outliers of the RFP ZNCC give bad (t, z) slices, and planes whose mean ZNCC is
     below 0.5 are chronically bad;
   * a frame is bad when more than 30% of good planes are flagged, when its global RFP is more
     than 40% off its running level, when it is mostly out of FOV, or when the user listed it
     (`metadata.json` `bad_frames` + `preprocess/annotations.json`);
   * `startup`: the first `skip_start_s` (3 s) are always dropped (worm001 has a GFP-only flash
     in frames 0–1, +100 % anteriorly, plus the low-pass's ringing after it), and any frame in the
     first `startup_check_s` (10 s) whose tissue-median GFP or RFP is > `startup_mad_k` MADs from
     frames 10–60 s.
   * Bad samples are **NaN**, never silently interpolated.
2. **Static-RFP noise model.** `var = a + b·F`, fitted on intensity-binned medians of RFP and
   GFP. This gives every voxel its *expected* noise from its expression level.
3. **Per-sample misregistration flags** (`bad_sample`, uint8 bits `rfp_fast`, `rfp_slow`,
   `patch`; `g5ht_preproc.params.BAD_SAMPLE`). RFP is static, so after dividing out the per-frame
   global factor (bleaching and whole-volume dips, which the correction handles), a sample is
   flagged when it jumps more than `sample_z_k` (4) × the larger of its model and *measured* noise
   (motion adds noise the shot-noise model does not know about: nose 1.7×), or its slow level
   drifts more than 30% from the voxel's own level. `patch`: the min ZNCC over the voxel's covering
   patches is below `patch_zncc_floor` (0.90) or below that patch's median − `patch_zncc_mad_k`
   MAD. Voxels with more than `max_bad_sample_frac` RFP-flagged or `max_patch_bad_frac` (0.5)
   patch-flagged samples are excluded (`bad_samples`).
4. **Motion/expression correction** (`correction`):
   * `ratio`: G/R.
   * `ratio_static`: G/R_ref, which adds no RFP noise but leaves GFP bleaching in.
   * `gfp_nuisance`: non-ratiometric, (G − RFP-derived nuisance fit) / R_ref. The per-sample RFP never
     enters the denominator (no RFP shot noise, no gradient-mismatch artifact), the same nuisance
     regressors as `regress_rfp_modes` remove the shared registration / defocus structure (same 20 %-of-reference
     RFP guard on the samples), but shared
     intensity fluctuations (illumination, z-drift, partial volume) are no longer cancelled. Benchmarked
     against the ratio modes on the GFP control (`benchmarks/gfp_only_20261007`, see below).
   * `regress`: (G − β·hp(R)) / lp(R), a TMAC-like regression of the fast artifact shared by
     both channels, while division by the slow RFP still cancels bleaching.
   * `regress_local` (default): as `regress` with two more RFP-derived nuisance regressors per voxel, the
     high-passed patch ZNCC and the high-passed global RFP (ridge-regularised least squares, RFP
     coefficient ≥ 0). Misregistration changes G/R even when both channels move together because
     their spatial gradients differ, and that residual tracks the patch ZNCC. Behaviour traces are
     never used. Maps: `beta_motion`, `beta_zncc`, `beta_grfp`, `nuisance_var_frac`. Chosen as the
     default by the GFP-control benchmark (below).
   * `denominator='smooth'` (default): the *relative* RFP fluctuation R/R_ref (flagged samples
     removed) is smoothed with a 3-D Gaussian (`rfp_smooth_um` 1.5 µm) per frame and multiplied
     back by each voxel's own level. RFP is static, so this removes RFP shot noise from the ratio
     while keeping every voxel's expression and the frame-wise motion/intensity term. `'sample'`
     divides by the raw per-sample RFP (the old behaviour).
   * `bleach` (`none`/`rfp`/`gfp`/`both`) optionally divides out exponential fits. `rfp` removes
     the slow rise a bleaching RFP denominator adds to the ratio (worm001: 11 %) but leaves GFP
     bleaching in; a GFP fit can absorb sustained 5-HT changes. Off by default.
   * Frames in which more than `max_invalid_frac_t` (35 %) of candidate voxels are NaN after the
     per-sample flags (frames next to bad runs, partial misregistration) are dropped too.
5. **Encounter.** Priority: `qc/encounter.json` (manual), then `metadata.json` (with a warning on
   disagreement), then a data-inferred suggestion. The suggestion comes from single-changepoint
   fits to pumping (↑), speed (↓) and the global signal (↑); it is used only if ≥2 signals agree
   within 15 s. The QC report lists every label found (`qc/encounter.json`, its `.bak`,
   `qc_session.json`, `metadata.json`) when they disagree.
6. **Baselines.**
   * `R0_pre` = per-voxel median over good frames in a window ending 30 s before the encounter.
     The guard shrinks to 5 s if needed, and at least 10 s of good frames are required.
   * `R0_pct` = 10th percentile of the *low-passed* signal, which avoids the noise bias of a raw
     low percentile.
   * **Group baseline** (`baseline_space='group'`, default): the percentile is taken on the spatially
     pooled, dimensionless low-passed ratio (`baseline_group_um` 4 µm in-plane) and scaled by each voxel's
     own level (a low percentile of a noisy per-voxel trace is biased low: +45 % on the GFP control, 3× less
     when pooled), then the map is smoothed over artifact-clean neighbours (`baseline_smooth_um` 2 µm).
     `'local'` smooths the per-voxel maps only; `'voxel'` neither.
     With ~4 counts of GFP a 75-frame median is noisy enough that a few voxels land at R0 ≈ 0 and
     carried ~47 % of all dR/R0 variance in worm001; the regional estimate removes that while
     keeping the slow anatomical variation. The per-voxel maps are kept as `R0_pre_voxel` /
     `R0_pct_voxel` for QC; `baseline_space='voxel'` restores the old behaviour.
   * The primary baseline is `R0_pre` when it is available; `baseline='pct'` gives the other.
7. **Gaps and filtering.**
   * `dRR0` is unfiltered, with NaN at bad samples.
   * `dRR0_filtered` is **analysis-ready**: gaps ≤ `max_fill_s` (3 s) are linearly filled
     (recorded in `filled`) and longer gaps stay NaN. A **zero-phase** Butterworth low-pass
     (0.3 Hz) runs without bridging long gaps, so there is no causal phase lag to bias
     behavior-lag estimates.
   * A slow-detrended variant (running 20th percentile over 90 s removed) is not stored; dimred
     computes it on load (`detrend_s`), and `qc/population.png` shows it for the population trace.
8. **Voxel validity** (`valid_mask`, `exclude_reason` bits). Artifact reasons first:
   * `outside_tissue`, `low_expression`, `noisy` (expected per-sample dR/R noise >
     `max_rel_noise`), `rfp_unstable` (RFP fluctuates ≫ its noise model);
   * `bad_samples`, `saturated`, `low_finite`, `no_baseline`, `bad_zplane`, `small_component`.
   Then three **informative-voxel** criteria (each disabled with `None`), because a voxel that
   cannot carry a usable dR/R0 only adds noise to every decomposition:
   * `low_baseline`: regional R0 below `min_R0_frac` (0.25) × the median R0 of its z-plane;
   * `incoherent`: `coherence_map` (Pearson r of the voxel's `dRR0_filtered` with the mean of its
     ring neighbours at Chebyshev distance 2, which skips the resampling-correlated nearest
     neighbours) below `min_coherence` (0.15). A circular-shift null is recorded per plane
     (`coherence_null95`, `meta['coherence']`) but only used as a threshold with
     `coherence_use_null=True`, because slow signals shared across voxels inflate it;
   * `low_snr`: `snr_map` (low-passed / residual variance) below `min_snr` (0.6; white noise
     gives ≈ 0.47).
   The Studio's Mask tab has live sliders for all three.
   Weights (`weight`) use the larger of the model noise and the measured in-band noise
   (`noise_total`), so motion noise lowers a voxel's weight.
9. **Negative-control region.** Anterior of the metacorpus there are no 5-HT release sites
   (`null_roi='procorpus'` from `roi.tif` ∪ tissue anterior of the `null_ref_roi` edge). Its
   weighted trace (`null_region_t`, `null_mask`) is a QC gate, never a regressor: pre-encounter it
   must sit within 1.5× its noise floor and not track registration quality (|r| < 0.3 with the
   patch ZNCC). A scatter test compares the post-encounter GFP change in the off-worm annulus next
   to it with the change inside it (ratio ≈ 1 → optical spread from the pharynx, ≈ 0 → tissue).
10. **QC.** `qc/report.html` is self-contained, with figures, PASS/WARN checks and parameters.
   `qc/qc_report.txt`, `qc/summary.json` and `qc/*.png` are written alongside. New checks: the
   share of dR/R0 variance carried by the top 0.1 % of voxels (must be < 5 %), the signal-based
   exclusion counts, and disagreeing encounter labels.

## Output: `preprocess/preprocessed.zarr` (schema v2)

| array | shape | meaning |
|---|---|---|
| `dRR0_filtered` | (T,Z,H,W) f4 | **analysis-ready** dR/R0 (primary baseline; NaN = invalid voxel / bad sample / long gap) |
| `dRR0` | (T,Z,H,W) f4 | unfiltered dR/R0 |
| `ratio` | (T,Z,H,W) f4 | corrected signal before the baseline (G/R for `ratio`) |
| `bad_sample`, `filled` | (T,Z,H,W) uint8 / bool | per-sample flag bits (`BAD_SAMPLE`: rfp_fast, rfp_slow, patch; 0 = usable) / short-gap fills |
| `zmip` | (T,H,W) f4 | z-max of `dRR0_filtered` |
| `valid_mask`, `exclude_reason` | (Z,H,W) | validity and the reason bits (`g5ht_preproc.params.EXCL`) |
| `R0_pre`, `R0_pct` | (Z,H,W) | baselines (regional when `baseline_space='local'`; baseline GFP/RFP = expression-normalized sensor level, comparable across regions) |
| `R0_pre_voxel`, `R0_pct_voxel`, `coherence_map`, `coherence_null95` | (Z,H,W), (Z,) | per-voxel baselines before regional smoothing; local-coherence map and its per-plane shift null |
| `rfp_ref`, `gfp_ref` | (Z,H,W) | binned bg-subtracted channel levels |
| `expected_noise`, `weight` | (Z,H,W) | noise-model dR/R noise and 1/σ² weight (median valid voxel = 1) |
| `snr_map`, `noise_map`, `finite_frac`, `rfp_excess`, `bad_sample_frac`, `beta_motion`, `tissue_frac`, `sat_frac` | (Z,H,W) | voxel QC maps |
| `frame_ok`, `bad_reason_t`, `t_s` | (T,) | good frames, reason bits (`FRAME_BAD`), confocal time (NIR sync when available) |
| `bad_tz`, `zncc_tz`, `bad_z` | (T,Z), (Z,) | slice-level registration QC |
| `global_rfp`, `global_gfp`, `global_signal`, `bleach_rfp`, `bleach_gfp`, `missing_frac_t`, `invalid_frac_t`, `zncc_patch_mean_t`, `null_region_t` | (T,) | global traces, bleach fits, fraction of candidate voxels invalid per frame, mean patch ZNCC, negative-control trace |
| `patch_bad_frac`, `beta_zncc`, `beta_grfp`, `nuisance_var_frac`, `noise_total`, `null_mask` | (Z,H,W) | local-misregistration flag fraction, `regress_*` coefficient maps and explained nuisance fraction, total noise, negative-control mask |
| `rfp_mode_t`, `rfp_mode_loading`, `beta_modes` | (T,k), (k,Z,H,W) | `regress_rfp_modes` only: RFP temporal modes and their per-voxel coefficients |
| `beh_posture_angles`, `beh_posture_pc`, `beh_posture_head_curv`, `beh_posture_body_curv`, `beh_posture_angvel` | (T,100), (T,4), (T,) | posture per volume from the NIR spline (when `nir/` exists) |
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
cd ~/code/g5ht/g5ht-analysis
srun -p ou_bcs_normal -c 4 --mem=32G --time=4:00:00 --pty \
 uv run --no-sync python -m g5ht_preproc.app --nd2 /path/worm.nd2
# then, on your local computer:  ssh -L <port>:<node>:<port> <user>@<login-host>   (the app prints the command for you)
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

## 2-D coupling of the kymograph to locomotion (`spatiotemporal_coupling_20261024.ipynb`)

Question: which features of the time × anterior-posterior kymograph K(x, t) relate to locomotion, and does any
spatial feature carry information **beyond the A-P mean** m0(t) (the 1-D signal of
`normalization_decoding_20261022.ipynb`)? Code: `notebooks/spatiotemporal.py` (analysis),
`notebooks/spatiotemporal_figures.py` (figures), `run_spatiotemporal.py` (Slurm stages),
`tests/test_spatiotemporal.py` (synthetic kymographs with a known travelling front and gating).

```bash
uv run --no-sync python batch/launch_spatiotemporal_slurm.py                # per-worm array (features + per-bin encoding), then decode
uv run --no-sync python batch/launch_spatiotemporal_slurm.py --decode-only  # nested decoding / hazard only (minutes)
uv run --no-sync python tests/test_spatiotemporal.py                        # ~1 min, login-node safe
sbatch -p ou_bcs_normal,mit_normal -c 4 --mem=12G -t 1:00:00 -J g5ht_st_nb -o batch/logs/g5ht_st_nb_%j.out batch/logs/st_nb_run.sh   # execute the notebook headlessly
```

Caches in `notebooks/spatiotemporal_cache/`: `features_<worm>.npz` (spatial features, separability, gain maps,
triggered kymographs, gating, artifact), `encode_<worm>.csv/npz` (per-bin M1 encoders), `decode.csv` + `pooled.npz`
(nested decoding, hazard model, tuning), `rfp_zmip_<worm>.npz` (static RFP z-max in the kymograph frame, built once
from the preprocessed zarr by `st.load_rfp_zmip`).

Conventions (the notebook's glossary cell is the reference):
* **Units.** Every amplitude is in *pooled SD*: the kymograph is divided by one scale for all 14 worms, the RMS over
  worms of the per-worm SD of the A-P-mean trace (0.214 ΔR/R0, so 1 pooled SD ≈ a 21 % change of G/R). Per-worm
  z-scoring would inflate the GFP controls to sensor size. `st.scale_note(P)` / `stf.unit(label, P)` put the
  conversion on every axis. Scale-free scores (r, R², AUC, positions, times) are always reported next to a
  scale-sensitive amplitude.
* **Two centrings.** `K_abs` = level vs the pre-encounter baseline (extent, front, gating); `K_fluc` = fluctuation
  about each column's own mean (every covariance / encoding / decoding analysis).
* **Residual after the mean.** R(x, t) = K_fluc − β(x)·m0(t): what the level alone cannot rebuild (≈ SVD components
  2+). "Space adds information" means the `mean+resid` decoder beats the dimension-matched `mean+resid_null` control.
  All decoding feature sets are fitted and scored on the same frames of each worm (`decode_inputs` intersects the
  finite rows after filling gaps ≤ 5 s), so Δr between sets is paired.
* **Fit membership.** `ctrl001` (72 s) is shown in descriptive panels but is too short for the fits that need 60 s
  lags or CV blocks (`st.EXCLUDE_FIT`); every sensor worm is in every fit.
* **Full kymograph vs level alone (section 5b).** `feature_sets_level` builds two decoding designs of identical
  shape (every bin × every lag): `kymo` = K_fluc, `level` = β(x)·m0(t) (`level_recon`); `--stage decode_level`
  fits them (`decode_level.csv`), `--stage encode_level` fits the per-bin M1 encoder to the level kymograph
  (`encode_level_<worm>.csv`); launcher: `batch/launch_spatiotemporal_slurm.py --level`. A better fit of `kymo`
  means the part of the pattern that moves independently of the level relates to behaviour.
* **Spatiotemporal-kernel test (`kernel_decoding_20261027.ipynb`, `notebooks/kernel_decode.py`,
  `run_kernel_decode.py`, launcher `batch/launch_kernel_decode_slurm.py`, caches `notebooks/kernel_cache/`).**
  The direct test of "spatiotemporal profile vs temporal profile alone": a ridge decoder with an explicit weight map
  W(x, τ) = Bx·C·Bτᵀ (5 A-P bumps × 8 lag filters, −60 … +30 s) learned within worm (blocked CV, 60 s gaps = the
  longest lag) for the level β(x)·m0(t) (L), a rank-1 kernel (S), the full kernel (F) and SVD-mode variants, with
  bin-shuffle / lag-reversal controls and explicit signal-movement features; the encoding direction (behaviour →
  every bin, rank-1 per behaviour vs full, held-out explained variance in pooled SD², scale-sensitive); a
  fixed-weight transfer in shared units (sd_expl, cov(ŷ, y)); and a power curve from spatial coupling injected into
  the real behaviour. Tests: `tests/test_kernel_decode.py`.
* **Spatial-information test (`spatial_information_20261027.ipynb`, `notebooks/space_info.py`, `run_space_info.py`,
  launcher `batch/launch_space_info_slurm.py`, caches `notebooks/space_info_cache/`).** The fresh, intuitive version of
  the question: K = β(x)·m0(t) + R; R is decomposed into deviation modes fitted per CV fold; within-worm ridge decoders
  of behaviour from the lagged level (`mean`), the lagged best fixed weighting (`proj`) and either plus the lagged
  mode time courses, on identical frames (5 blocks, 60 s gaps, causal 0–60 s and full −28–60 s windows); added R² with
  a plain shift null and a *surrogate* null that keeps the modes' relation to the level; partial-correlation maps;
  gradient-boosting read-out; power curve by injecting mode-1 (orthogonalised to the level) into the real behaviour;
  toy kymographs (`tests/synthetic_spatiotemporal.toy`) and the front-gated synthetic as positive controls.
  Tests: `tests/test_space_info.py`.
* **Persistent locomotion states (`notebooks/states.py`, `state_decoding_20261027.ipynb`).** A state is entered when the
  per-volume velocity meets a sustained criterion (reverse < −0.005 mm/s or forward > +0.005 mm/s for ≥ 1 s; pause
  |v| < 0.003 mm/s for ≥ 3 s) and persists until another state is entered, so bouts are stitched. `st.behaviour_table`
  adds `state2`, `is_forward2/is_pause2/is_reverse2`, `rev_onset10`/`fwd_onset10` (an onset within 10 s, NaN while in
  the state). The notebook compares old and new labels, shows the level around reversal onsets, and reruns the
  state decoding with proper classifiers (`notebooks/state_glm.py`, `run_state_glm.py`, launcher
  `batch/launch_state_glm_slurm.py --no-pool`, caches `notebooks/state_glm_cache/`): a multinomial logistic GLM for the
  three-state ethogram and a binomial GLM for the reversal onset on the space_info features, plus an HMM (transitions
  from the training labels, tempered GLM posteriors as emissions) that decodes the ethogram; metrics per worm (per-state
  and macro AUC, McFadden pseudo-R², log-loss, accuracy, balanced accuracy, macro F1, Brier) and predicted ethograms.
  Tests: `tests/test_states.py`.
* **Presentation figures (`notebooks/pres_figures.py`, `make_presentation_figures.py` → `figures/presentation/NN_*.png|pdf`).**
  Clean one-message figures for talks: input/output examples (kymograph, level, velocity with reversals), the
  level-vs-pattern decomposition, the plain reversal labels (`rev_glm.label_reverse`: v < −2 µm/s, gaps < 5 s stitched),
  reversal-triggered kymographs and level (sensor vs GFP), the drops-vs-reversals counts, the hazard vs the level's rate
  of change, per-worm cross-validated P(reverse) with discrete predicted reversals, and the AUC summaries. Needs
  `rev_glm_cache` (`run_rev_glm.py`); run on a compute node (`batch/logs/pres_run.sh`).
* **Reversal GLM notebook (`reversal_glm_20261027.ipynb`, `notebooks/rev_glm.py`).** Per-worm logistic GLMs for
  P(reverse) from the level vs the whole kymograph (lags 0 … 60 s causal, −28 … +30 s around), in-sample vs blocked CV,
  with the presentation figures. Section 8 (`notebooks/decay_compare.py`) is model-free: decays of the level (onsets of
  runs with dm0/dt < −0.05 pooled SD/s) followed by a reversal within 10 s vs not, their full K_fluc windows, level-free
  residual difference maps with permutation nulls, timing and depth features. Section 9 adds the **phase of the fall**:
  a fall runs from a peak of the smoothed level to the next trough (prominence ≥ 0.5 pooled SD, ≥ 8 s apart) and the
  phase is the fraction of the fall completed; `dc.reversal_phase` counts reversal onsets per phase bin against the time
  spent there (shift null), `dc.add_phase` adds the phase at decay onset to the decay tables. Run headlessly with
  `batch/logs/rev_glm_run.sh` (fit + execute) or `batch/logs/rg_nb_only.sh` (execute only).
* **Anatomy figure.** `stf.fig_setup_anatomy` shows worm001's static RFP z-max with the A-P axis vertical next to its
  kymograph: nose at 0 µm (straightened-frame column 33.3), common support 0 … 141 µm in 6.5 µm coarse bins, and one
  frame's profile defining the extent E_θ and the front x_f.

## 2-D optical flow of the z-projected pattern (`flow_fields_20261026.ipynb`)

Question: does the ΔR/R₀ pattern *move* in the straightened worm frame (z-projected), how fast, where to, and when
(encounter, 5-HT rises / falls, forward / reverse onset / offset, pumping, head bends)? Code: `notebooks/flow.py`
(preprocessing, TV-L1 flow, derived fields, events, nulls, tracers, pooling), `notebooks/flow_figures.py` (figures),
`notebooks/flow_movies.py` (movies), `run_flow.py` (Slurm stages), `tests/test_flow.py` + `tests/synthetic_flow.py`
(synthetic blobs with known translation / rise / widening; ≈ 2–4 min, login-node safe).

```bash
uv run --no-sync python batch/launch_flow_slurm.py                      # worm001/002/004: flow array (worm × signal) -> events -> pool + movies
uv run --no-sync python batch/launch_flow_slurm.py --worm worm003 --sweep   # one worm, plus the lag × integration sweep
uv run --no-sync python batch/launch_flow_slurm.py --stages events,pool,movie   # from the existing flow caches
uv run --no-sync python tests/test_flow.py                               # synthetic recovery tests
```

Pipeline per worm and signal (`fl.run_flow_stage`): valid-voxel z-projection (`Session.projections`; `dRR0` = max z =
the stored `zmip`, `dRR0_mean` = mean z, `gfp` / `rfp` intensity projections, `dRR0_raw` = max z without
normalisation) → support (finite in ≥ 80 % of frames, ≥ 5 valid planes; statistics on the 3-px-eroded support) →
NaN-aware Gaussian σ_xy = 2 px → **per-frame normalisation** (S − mean)/scale with scale = within-support SD low-passed
at 0.1 Hz and floored at 2× the noise floor (a uniform rise of a fixed pattern violates brightness constancy and reads
as expansion; frames at the floor are "pattern-less" and excluded) → **frame integration**: each end of a lag-k pair
is the boxcar mean of W = k/2 frames (`fl.INTEGRATE`; the data are 0.3-Hz low-passed, so single frames 1 s apart differ
by a sub-pixel, noise-dominated amount — the first run's k = 2 median speed equalled its noise control) → skimage TV-L1
between the integrated frames (t, t + k) for k = 1, 2, 4, 8, 16 (**k = 8 ≈ 4.3 s, W = 4 primary**; forward + backward;
reliable = forward-backward error < max(0.3 px, 0.5 |d|)) → µm/s (1.08 µm px, dt ≈ 0.533 s) → speed, direction,
divergence, curl, flux S·u, continuity budget ∂S/∂t = −∇·(S u) + σ (R²_adv), A-P kymographs, state means, direction
histograms, ROI series → **window mean** (`fl.window_mean_flow`: centred 10-s vector mean of the reliable field, its
speed |⟨u⟩| and the directional coherence C = |⟨u⟩|/⟨|u|⟩; every arrow / streamline / HSV panel shows this field with
arrows only where C ≥ 0.5) → noise controls: the band (flow between two noise realisations of the same integrated frame,
same spatial correlation; lower = adjacent-window, upper = lag-k differential SD) and the **noise sequence**
(`fl.noise_sequence`: a frame plus an AR(1) noise sequence with the data's temporal correlation, integrated / solved /
window-averaged like the data — the null for the window-mean speed and for C) → ILK agreement at the primary lag →
**front velocity** (`fl.front_velocity`: outward-positive normal velocity of the iso-contours v_n = (∂S/∂t)/|∇S|, 2-s
temporal Gaussian, defined where |∇S| > 2 × noise gradient; on the raw signal it is "where a release spreads", the only
motion a brightness change defines; on normalised signals it measures shape change only).

Caches in `notebooks/flow_cache/` (`FLOW_CACHE_DIR`; ≈ 250–350 MB per worm × signal): `flow_<worm>_<signal>.npz`
(float16 displacements per lag, packed reliability, smoothed frames, summaries incl. the window-mean / coherence block
`wm`, kymographs, series, the `front` block), `events_<worm>.npz` (event catalogue, triggered fields with 200
circular-shift nulls per signal × lag ∈ {2, 8} × event (+ k = 16 for encounter / rise / fall; window-mean, coherence and
v_n fields at k = 8), sensor-vs-RFP coherence, continuity counterfactuals u_sensor / u_rfp / u_max / 0 on the mean
projection, tracers from the encounter and the rises through the per-pair and the window-mean field), `sweep_<worm>.npz`
(lag × W grid), `pooled.npz`. Movies in `movies/flow/` (`FLOW_MOVIE_DIR`): one full movie per worm (10 fps ≈ 5× real
time; window-mean field, coherence-masked outlined arrows, front-velocity panel of the raw signal; `--instant` for
per-pair arrows, `--panels ...,CURL` for curl) and clips around the encounter, rises, falls and reverse onsets;
file names carry the lag (`flow_<worm>_k8.mp4`, `clips/clip_<worm>_<event>_<i>_k8.mp4`). The superseded v1
per-pair (k = 2) movies are kept in `movies/flow/v1_k2/`.

Conventions:
* **Lags and integration.** k = 1 is at the solver's precision floor (≈ 0.15 px measured on worm001): real motion gives
  a speed that is flat across k, noise a speed ∝ 1/k (`fig_speed_vs_lag`, the headline check). Each lag compares two
  W = k/2-frame means, so the curve tests the integration itself; the sweep (`fig_sweep`) repeats it for W = 1, k/4, k/2.
  A lag-k pair (t, t + k) is attributed to volume t + k//2 (`fl.align`) so every event / state analysis is on volume
  indices. Figures and movies show the 10-s window-mean field; "instantaneous" / `--instant` means the per-pair field.
* **Axes.** `d[t, 0] = dy`, `d[t, 1] = dx`; u_x > 0 = posterior-ward, u_y > 0 = down the image; curl = ∂u_y/∂x − ∂u_x/∂y
  in image coordinates. Direction histograms and the colour wheel use 0° = posterior.
* **Nulls everywhere.** Every sensor panel is drawn next to the RFP flow (registration), the noise control and the GFP
  controls when run; the continuity budget is also evaluated with the RFP flow applied to the sensor signal. Never read a
  sensor-only flow statistic as serotonin transport.
* **Calibration.** Synthetic translation is recovered within 15° and ~25 % in speed (TV-L1 under-estimates smooth
  Gaussian blobs by ~15 %); a widening blob gives the theoretical positive divergence; a brightening fixed pattern gives
  spurious divergence only without normalisation.
* **Memory.** Loading a flow cache expands ≈ 55 MB per lag plus ≈ 80 MB of front fields (`fl.load_flow(..., lags=(8,))`
  to limit; `lags=()` keeps only summaries and the front block); the notebook loads the main worm at k = 2 and 8 and
  other worms at the primary lag only.

### Flow-method bench (`flow_methods_20261027.ipynb`, `notebooks/flow_methods.py`)

Why: the TV-L1 fields look like noise. worm001 is not noise-dominated per pixel (72 % of pixels have a temporal SD above
3× the noise, 76 % a real gradient); the change over seconds is mostly **in-place release / decay** and the true
displacements are sub-pixel per frame, so a per-pair brightness-constancy solver explains brightening with motion and
returns patches that change every pair. The bench runs four estimators behind one interface on worm001 and scores them
without synthetic data. Two decisions shape everything (user, 2026-10-27):

* **What is estimated: the signal.** Every estimator is weighted by a soft **signal gate** — 0 in the blue "no signal"
  range of the display colour scale, 1 in the red range, a smooth ramp between `GATE_FRAC` = 35 % and 55 % of the
  display range (1st … 99.7th percentile), Gaussian-feathered over 3 px so the gate edge is never a gradient. Changes in
  the blue background never drive the flow; the red / blue boundary (a release spreading or decaying) is estimated. A
  hard threshold is deliberately not used: a mask edge is the strongest gradient in the frame.
* **When the arrows move: past-only fields.** Centred windows (6-frame Gaussian, 10-s vector mean) make a field that
  *leads* the change it describes. Every estimator therefore also produces a **causal** estimate (past-only smoothing,
  backward differences, past-only window, pair fields indexed by their last frame; `out['causal']`, look-ahead 0) and
  that is what the montage, the kymographs and the movie draw — the arrows never precede the change and lag it by the
  mean lag of the past-only window (≈ 2.5 s for the multi-frame fits, ≈ 7 s for the 10-s pair means; `P['lag_s']`).
  The centred field is kept for the fit score.

Estimators (`fm.METHODS`): `stlk_bc` (multi-frame Lucas–Kanade / spatiotemporal structure tensor: one least-squares fit
of I_t + u·∇I = 0 per voxel over a 6-frame × 5-px Gaussian window, derivative σ = 1.5, closed form, no warping; full
flow where both tensor eigenvalues exceed the noise gradient, normal flow where one does), `tvl1_gated` (the pipeline's
TV-L1 on the gated raw frames, k = 8 / W = 4, 10-s vector mean), `farneback` (polynomial expansion on the same gated
frames) and `kymo1d` (A-P velocity from the structure tensor of the dorsal / mid / ventral kymographs). Dropped after
the first bench (2026-10-27): the brightness-change / transport models (no movement beyond in-place change), Horn–Schunck
(slow, no gain), ensemble PIV, the raw front velocity, the object tracker. Every result carries `cls` (2 full, 1 normal
/ A-P only, 0 none) and `conf`.

Scores (`fm.score`, `fm.scoreboard`): **warp-fit R²** (primary) — warp raw frame t by the centred field at the pair's
midpoint and score the prediction of raw frame t + k against "nothing moves" at k = 8, 16, judged against the same
number for the noise sequence (± 3 SD; the centred windows contain the target, so even a smooth noise field "fits" a
little) and for the RFP channel; **causal forecast** alongside — the past-only field at t predicting the next k frames:
a persistence test that the apparent motion of a release (a front that stops after a few seconds) does not pass, and
the null does not either; stability (angular change between volumes, autocorrelation, roughness), coverage, speed by
state; pairwise cosine agreement. A method *qualifies* when its fit beats the null's fit by 3 null-SDs; ranked by fit R².
The noise sequence: a data frame + AR(1) noise with the data's spatial correlation, ρ from the high-passed residual, σ
from the lag-1 difference (the lag-ratio estimate of `flow.noise_sequence` saturates at 0.95 and turns the null into a
slowly deforming random pattern that every estimator "fits").

Run (worm001 only by default): `uv run --no-sync python batch/launch_flow_slurm.py --stages bench,bench-pool,bench-movie`
(one array task per estimator, 4 CPU / 24 G; `--bench-method stlk_bc` for a subset; pool and movie wait on the array).
Caches `notebooks/flow_cache/bench_worm001_<method>.npz` (centred and causal fields as float16, class, confidence,
scores, the RFP and null runs, gate levels) and `bench_worm001.npz` (scoreboard, agreement, data facts, gate, the A-P
kymographs of every field per strip — `P['kymos']` — and montage moments); movie `movies/flow/bench_worm001.mp4` +
`clips/bench_worm001_rise_*.mp4` (2 × 2 panels, thin arrows, one scale). Figures: `fig_bench_facts`, `fig_bench_gate`,
`fig_bench_montage`, `fig_bench_scoreboard`, `fig_bench_kymos` (the x-direction projection of every field, per strip),
`fig_bench_stability`, `fig_bench_agreement`. The notebook only reads the caches.

**Part II — `stlk_bc` on all worms (`notebooks/flow_group.py`, stage `bench-group`).** After the bench, the multi-frame
LK field is run on worm001 / worm002 / worm004 (`--stages bench,bench-pool --bench-method stlk_bc --worm …`) and pooled:
per worm the per-frame 1-D quantities on the active pixels (`fg.field_series`: median speed, *outward* A-P / D-V
velocity ⟨u_x·sign(x − x_c)⟩ / ⟨u_y·sign(y − y_c)⟩ about the signal centroid — spreading > 0, contracting < 0 — net A-P /
D-V drift, active fraction), the 1-D projections (A-P kymographs u_x(t, x) per dorsal / middle / ventral strip, D-V
kymographs u_y(t, y) per anterior / middle / posterior third), event-triggered averages of all of these and of the
kymographs around encounter / rise / fall / forward / reverse onsets with 200 circular-shift nulls (the scalars are
pooled shift by shift across worms; kymographs and the event-averaged fields — `fg.event_fields`: per-pixel mean /
median / fastest vector over the 0–20 s after each event kind — stay per worm because the A-P axis is not registered
across animals), and the release spread (`fg.event_extent`: the flowing region |u| > 0.15 µm/s, its origin, extent
= 90th-percentile distance from the origin, area, median speed vs τ; `fg.time_to_extent`: first τ at which the extent
reaches 10 … 60 µm). Cache `bench_group_stlk_bc.npz` (`fg.load_group`). Figures: `fig_projections_1d` (one worm),
`fig_group_kymos`, `fig_group_summary`, `fig_group_eta`, `fig_eta_kymo_worm`, `fig_event_quivers` (per worm), `fig_event_timeline` (worm001 rises /
falls / encounter at −5 … +30 s, arrows coloured by speed via `quiver_speed`), `fig_flow_extent`, `fig_flow_speed`,
`fig_speed_quiver`. Arrows are pastel green (`ff.ARROW`) with a dark outline; speed-coloured arrows use `ff.SPEED_CMAP`
(mint → green → azure → white). Movies for every worm: `--stages bench-movie --worm worm002 …`.

## Neural reaction-diffusion PDE of the z-projected movie (`neural_pde_20261028.ipynb`)

Question: can release (a source R(x,y,t) ≥ 0), diffusion (D) and first-order clearance (k) explain the ΔR/R₀ movie of
worm001 in the straightened 2-D frame, and which of D, k, λ = √(D/k) does the data actually identify? Code:
`notebooks/neural_pde.py` (input, masked-Laplacian eigenbasis, exact exponential-integrator solver, the model ladder as
`nn.Module`s, multiple-shooting training, blocked-CV forecasts, nulls, synthetic truths, caches),
`notebooks/neural_pde_figures.py` (figures), `run_neural_pde.py` (Slurm stages), `batch/launch_neural_pde_slurm.py` +
`batch/submit_neural_pde.sh` (GPU array), `tests/test_neural_pde.py` (Laplacian spectrum and mass, analytic point source,
agreement with the ADI solver of `diffusion_utils.py`, synthetic round trip, profile minimum, null; ≈ 5 min CPU,
login-node safe).

```bash
uv run --no-sync python batch/launch_neural_pde_slurm.py                  # minimal run on worm001: spectral, ladder, D profile, nulls, max projection, synthetic, pool
uv run --no-sync python batch/launch_neural_pde_slurm.py --stages fit --model lowrank --signal dRR0_mean --D-fixed 150   # one fit
uv run --no-sync python batch/launch_neural_pde_slurm.py --stages pool --after <jobid>
uv run --no-sync python batch/launch_neural_pde_slurm.py --stages kprofile    # k profile (lowrank, D free)
uv run --no-sync python tests/test_neural_pde.py
```

Model: ∂C/∂t = D∇²C − k(x,y)C + R(x,y,t) on the largest connected component of the flow support, zero flux at its edge,
S_obs − b = C with b the fixed pre-encounter per-pixel mean. **Primary input = the valid-voxel z-mean** (`dRR0_mean`
flow cache, `prep.Ss`: σ_xy = 2 px, 0.3 Hz): the column integral obeys the 2-D equation exactly for uniform D and no
z flux, whereas the z-max is a non-linear projection with a +1 ΔR/R₀ floor (run as the secondary signal only). The
σ = 2 px smoothing and the 0.3 Hz low-pass commute with the uniform-D / scalar-k operator, so R is the smoothed,
low-passed release rate and no sensor time constant is fitted. Ladder (`npde.MODELS`): `decay` (D = 0, R = 0),
`source0` (D = 0, low-rank R: in-place change), `lowrank` (D, k, Σ_j a_j(x,y) b_j(t), J = 4, smooth non-negative maps,
TV time courses on knots every 2.1 s, source budget λ₁∫∫R; `--k-map` for a smooth k(x,y)), `neural` (softplus of a separable neural field:
random Fourier features of (x,y) at 5–40 µm × Fourier features of t band-limited to 0.3 Hz, two 3 × 64 MLPs), `closure`
(lowrank + a 3-layer CNN residual of (C, ∇²C); bin 2; diagnostic).

Solver: eigendecomposition of the masked 5-point Neumann Laplacian (N ≈ 4556 pixels, one `eigh`, cached
`lap_<worm>_<signal>_b<bin>.npz`) and the exact frame step c̃ ← e^{μdt} c̃ + (e^{μdt} − 1)/μ · r̃ with μ = Dλ − k:
mass-conserving, stable for any D (explicit Euler would need ≈ 700 substeps per frame at D = 400 µm²/s), exact gradient
in D; k maps and the closure are Strang-split around it. TF32 is disabled. Training: multiple shooting with windows of 40 frames every 10
frames whose initial states are free parameters initialised at the observed frame and tied to it by the data term
(starting from the noisy frame itself biases k upward), all windows in one batch, weighted MSE (1/σ² per pixel from the lag-1 noise map,
eroded support, bad frames 0), Adam with parameter groups + cosine, 4000 steps, a monitored tenth of the windows (no early stopping).
Held-out scoring: 5 blocks of 240 frames with 20-frame guards; from every ok frame in a block the operator forecasts
h = 1, 5, 10, 20, 40 frames under the source rules **R0** (R = 0), **Rf** (frozen at the block edge), **Rt** (lowrank:
b_j refit on the block by NNLS with a_j, D, k fixed), **Rn** (neural field at held-out t); increment R² with the
persistence denominator, moving-block bootstrap CI (60 s). Profile: D fixed on `npde.D_GRID` (0 … 800 µm²/s), optional k
profile. Nulls through the same code: `rfp`, `gfp` (not biology-free), `noise` (AR(1) sequence, `flow_methods.noise_input`,
2 × 600 frames), `shuffle` (pixels permuted inside the domain), `reverse` (frames reversed); procorpus source fraction
f_pro. Model-free check (`--stage spectral`, CPU): per-mode decay rate vs λ from a two-lag ratio → slope D̂, intercept
−k̂; plus the onset lag vs distance (wave ∝ x vs diffusion ∝ x²). Synthetic truths (`--stage synth`, `npde.SYNTH_CASES`):
compact source D = 150 / k = 0.1, broad source D = 0, compact D = 30 / k = 0.02, simulated on the worm001 domain and passed
through σ = 2 px, 0.3 Hz and AR(1) noise with the measured σ map before fitting.

Caches in `notebooks/neural_pde_cache/` (`NPDE_CACHE_DIR`; ≈ 30–60 MB per fit): `fit_<worm>_<signal>_<model>[_kmap]_D<free|value>[_k<value>]_s<seed>_b<bin>.npz`
(full-data fit: D, k, λ, curves, a_j maps / b_j or the mean neural source, k map, ROI traces, rolling in-sample prediction
movie (float16), per-pixel R², ∂S/∂t budget, f_pro; every fold: parameters and the scores per rule × horizon with the
num / den series; `score_table`; synthetic fits carry `truth`), `spectral_<worm>_<signal>_b<bin>.npz`, `lap_*.npz`,
`pool_<worm>.npz` (`table`: one row per fit, `scores`: every fold × rule × horizon; `npde.load_pool`). The notebook reads
only these.

Conventions:
* **Nulls everywhere.** Every sensor curve is drawn next to RFP, GFP, noise, shuffle and reverse; in-sample fit quality
  is never evidence — the held-out increment R² under a *stated* source rule is.
* **Identifiability first.** With ~60-s falls and a 3× A-P contrast over 50 µm, expect a (D, k) ridge: quote λ, and D as a
  bound, unless the profile has a clear optimum that the nulls lack. A low D has three readings (restricted diffusion,
  sensor buffering, broad sources) that this movie cannot separate.
* **Login node.** Fits run on one H100 (`--gpus=h100:1`, 1–5 min per fit, closure ≈ 10 min); the tests and the spectral
  stage are CPU.

## Other tools
* `uv run --no-sync python batch/launch_benchmark_slurm.py --out benchmarks/<name> --control <gfp ctrl nd2s> --sensor <nd2s>`
  (Slurm; or `python -m g5ht_preproc.benchmark` on a compute node) scores
  `ratio` / `regress` / `regress_local` × patch flags on/off. On GFP controls (GFP + RFP, no
  sensor: `20260925 gfprfp worm003`) all remaining variance is artifact, so the best mode minimises
  the per-voxel dR/R0 std and its correlation with the patch ZNCC; on sensor worms the
  nerve-ring post-encounter response must survive and the null region must stay at the floor.
  Results: `benchmarks/<name>/benchmark.csv/.png`.

  **Benchmark 2026-10-06** (`benchmarks/motion_20261006*/`; control = 20260925 gfprfp worm003, sensor =
  worm001; all with the new stage A). `lf_std` = median per-voxel std of `dRR0_filtered`, `|r|` = median
  per-voxel |r| of the high-passed signal with the mean patch ZNCC, `nr` = nerve-ring post-encounter
  response (dR/R0), `null std` = pre-encounter std of the negative-control trace.

  | mode (patch flags on) | control lf_std | control pop std | control \|r\| | sensor nr | sensor null std / r(zncc) |
  |---|---|---|---|---|---|
  | ratio | 0.400 | 0.098 | 0.054 | 5.23 | 0.114 / 0.55 |
  | regress | 0.381 | 0.087 | 0.054 | 5.20 | 0.116 / 0.55 |
  | **regress_local** (default) | **0.373** | **0.073** | **0.053** | 5.17 | **0.107 / 0.54** |

  **Artifact floor (control worm, full dimred run with the defaults, `dimred/default` of 20260925 gfprfp
  worm003):** even with no sensor, the pipeline finds rank 12 (parallel analysis 5), an NMF with K=8 and
  split-half r 0.81 (edge-shaped maps, 4/8 flagged edge-dominated, activations ~4x smaller than worm001's)
  and a reproducible 10-parcel split (ARI 0.50); the global component explains 28 % of the variance (82 % on
  worm001). Reproducibility alone therefore does not prove biology: compare any component against these
  numbers, look at its flags and at where it lives.

  **Benchmark 2026-10-07** (`benchmarks/posture_20261007/`, same worms, group baseline, posture stored;
  `posture r` = median max-|r| per A-P bin between the signal's spatial pattern and the body angles,
  `var` = its variance explained by posture on held-out blocks, `null std` = pre-encounter std of the
  negative-control trace):

  | mode (patch flags on) | control lf_std | control \|r\| zncc | sensor posture r / var | sensor null std | sensor nr |
  |---|---|---|---|---|---|
  | ratio | 0.269 | 0.052 | 0.485 / 24 % | 0.119 | 4.16 |
  | regress | 0.260 | 0.054 | 0.485 / 24 % | 0.120 | 4.15 |
  | regress_local | 0.256 | 0.052 | 0.477 / 23 % | 0.111 | 4.15 |
  | **regress_rfp_modes** (default) | **0.246** | **0.046** | **0.427 / 19 %** | **0.088** | 4.13 |

  The control's own A-P pattern has no posture coupling under any mode (0.12 vs null 0.13: its stripes are
  common-mode frame events, which the RFP modes carry). Posture coupling that survives on the sensor worm
  (pre-encounter 0.89 → the misregistered nose, post 0.42) is reported, flagged per component, and left in
  the data.

  **Posture coupling is not evidence of 5-HT (2026-10-07, second control).** A second GFP/RFP control that
  registers worse than worm001 (20260925 worm005: patch ZNCC 0.67 vs 0.77, 230 dropped frames) comes out of
  the same pipeline with a posture-coupled "signal" at least as strong as the sensor's: coupling index 0.53 vs
  0.43 (null 0.13 / 0.11), 0.44 vs 0.33 after regressing each A-P bin on its own RFP trace, the same
  near-zero-lag correlation with posture PC1, and a GFP-only coupling (0.51) above its RFP coupling (0.44), i.e.
  part of the artifact is specific to the GFP channel and invisible to any RFP-based nuisance model. The
  well-registered control (worm003) has none of it (0.13). The coupling index is a correlation and says nothing
  about amplitude; the amplitude-aware tests (`g5ht_preproc/posture_amplitude.py`, sections 8–11 of
  `notebooks/rfp_modes_story.ipynb`) work in log (fractional) units and ask whether the sensor carries posture-locked
  signal *beyond* the controls: (1) posture-event-triggered averages per normalised A-P bin with bootstrap CIs
  against the control envelope, (2) the conserved-mass test (fluorescence integrated over a dilated ROI is immune
  to displacement; the integrated G/R ratio is the clean quantity), (3) a control-calibrated per-voxel artifact
  model (posture-locked GFP amplitude from the RFP channel's own amplitude, the reference gradients and the ZNCC
  jitter) whose residual on the sensor is the excess map `preprocess/qc/posture_excess.npz`, and (4) a verdict per
  posture-coupled dimred component (`g5ht_dimred/posture_verdict.py`: candidate biology / consistent with artifact /
  undetermined, from the footprint's excess z, its coherence and the A-P envelope margin), shown in the dimred report
  and summary (`posture_verdicts`) and available post hoc with `python -m g5ht_dimred.posture_verdict --nd2 <nd2>`.
  Results (2026-10-08, log units, chance-corrected): the sensor's whole-worm posture-locked change is the same size
  as worm005's (3–5 %) and in both worms it survives the conserved-mass integration while the RFP integral does
  not, i.e. it is a GFP-specific optical effect of posture (scattering / defocus along a changing path), not a
  displacement and not something an RFP-based model can predict (leave-one-worm-out R² ≈ 0.1); the large 5-HT events
  are not posture-locked; the one response beyond the controls is a 15–25 % rise of the isthmus / nerve-ring band
  after negative head-bend onsets (15 events; suggestive). Every posture-coupled dimred component of worm001 is
  *undetermined* by the verdict rule. Consequences: the `posture` flag class in dimred
  marks components that must be compared against a worm005-like control before being read as biology; removing
  the GFP-specific part needs a nuisance template learned from GFP controls, posture-conditioned analyses, or
  explicit posture regression (which removes biology too and is deliberately not the default). The full
  argument with figures is `notebooks/rfp_modes_story.ipynb`.

  **Is a non-ratiometric signal cleaner? (benchmark 2026-10-07, `benchmarks/gfp_only_20261007/`)**
  `ratio_static` (G/R_ref, no correction) and `gfp_nuisance` ((G − nuisance)/R_ref) against the ratio modes:

  | mode (patch flags on) | control lf_std / pop std | control \|r\| zncc | sensor null std | sensor posture r / var | sensor nr | sensor hf noise |
  |---|---|---|---|---|---|---|
  | ratio | 0.269 / 0.053 | 0.052 | 0.119 | 0.485 / 24 % | 4.16 | 0.807 |
  | ratio_static (GFP only, no nuisance) | 0.268 / 0.043 | 0.056 | 0.134 | 0.520 / 31 % | 3.98 | 0.778 |
  | regress_rfp_modes (default) | 0.246 / 0.040 | 0.046 | 0.088 | 0.427 / 19 % | 4.13 | 0.802 |
  | gfp_nuisance (GFP only + nuisance) | 0.247 / 0.038 | 0.045 | 0.090 | 0.441 / 14 % | 4.00 | 0.771 |

  Dropping the RFP denominator changes none of the motion-artifact numbers: with the same nuisance
  regression the two signals are identical within noise on the control and on the sensor's null region and
  posture coupling, and without it the GFP-only signal is as artifact-laden as the plain ratio (worse on the
  sensor: null std 0.134). What removes the motion artifact is the RFP-derived *regression*, not the
  division. The division matters for slow multiplicative changes instead: the GFP-only signal has 4 % less
  shot noise but a 3 % smaller nerve-ring response and a 9 % lower population level, because GFP bleaching
  is no longer cancelled and the RFP bleaching no longer inflates the ratio. `regress_rfp_modes` stays
  the default; `gfp_nuisance` is a robustness check (a component present under both is not a ratio
  artifact) and the right choice when the RFP channel is unusable.

  Patch flags off: control pop std 0.076 vs 0.073 and sensor null std 0.118 vs 0.107 for `regress_local`,
  at the cost of 2 % flagged samples and more dropped frames (134 vs 66 on worm001). The remaining
  pre-encounter null-region variance of worm001 is registration-driven (r 0.54 with the patch ZNCC): the QC
  reports it, and the upper-tail patch threshold now flags those samples rather than analysing them.
* `python -m g5ht_preproc.qc <nd2>` regenerates the QC report for an existing output.
* `notebooks/preprocess_validation.ipynb` (compute-node kernel, `%matplotlib widget`): interactive
  validation of one recording's outputs straight from the zarr stores: a frame scrubber
  (`frame_scrubber`) comparing G/Gref−1 (non-ratiometric), R/Rref−1, plain G/R, the corrected ratio and
  `dRR0_filtered` as one plane or as z-/h-/w-MIPs (max or mean, alone or as orthogonal views; projections
  cached in `preprocess[_tag]/qc/validation_cache/`), one lo/hi colour bar, a mask toggle, bad-sample
  overlays, native raw frames, ±1/±10 frame stepping, a 3-D click cursor (projected-pixel and voxel traces)
  and speed / pumping / ZNCC / posture in separate rows; behaviour stacked over the global ΔR/R
  (`behavior_view`, the old `preprocess_qc_dash` plot from the stored `beh_*` traces); an RFP anatomy
  scrubber with drawn polyline intensity profiles, landmarks, stability over time and JSON save/load
  (`rfp_profile_tool`, to test profile-based rough registration across worms); the kymograph against the
  body-angle kymograph (plotly, hover), exclusion-reason and QC maps,
  baseline checks, frame flags, ROI / null-region traces, the RFP nuisance modes, and a per-plane
  GFP-only-vs-ratio test (`gfp_only_test`). Helpers in `notebooks/validation_utils.py`.
* `notebooks/rfp_modes_story.ipynb` (compute-node kernel; helpers in `notebooks/story_utils.py`): the
  presentation walkthrough of the registration-error / RFP-mode-regression / posture-coupling findings on
  worm001 vs the GFP control: registration quality, the RFP channel's own kymograph against posture, the RFP
  modes, plain ratio vs regression on the same voxels (per-plane recomputation, cached in
  `notebooks/story_cache/`), posture coupling per A-P bin for signal / GFP-only / RFP channel, the sensor's
  coupling after regressing out the RFP channel per bin, encounter response, summary table. Figures are
  saved to `figures/story/` (PNG + SVG).
* `notebooks/preprocess_walkthrough.ipynb` covers loading, baselines, voxel matrices, previewing
  parameters on a few planes, and annotating from Jupyter.
* `legacy/` holds the superseded pipeline (`preprocess.py`, `preprocess_steps/`,
  `validate_preprocessing.py`). `preprocess_methods.py` and `preprocess_tools/` are kept for
  older notebooks.

# Dimensionality reduction: `g5ht_dimred`

Validated low-dimensional descriptions of the volumetric 5-HT signal, used as features for behavior
models and to describe its spatiotemporal dynamics. Input: `g5ht_preproc` output (`dRR0_filtered`).
Output: `<dataset>/dimred/<run>/`:

| path | content |
|---|---|
| `report.html`, `summary.json`, `log.txt` | one report for the whole run (overview + one section per window) |
| `components.h5` | **structured export** (h5py): per window and method, spatial maps as `(k, Z, H, W)` volumes in dR/R0, time courses `(T, k)`, parcel label volumes, coding directions, the global trace, behaviour traces (`behavior/speed|velocity|pumping`), `t_s`, `t_rel_encounter_s`, mask and coordinates. `g5ht_dimred.export.load_h5` reads it without the package. |
| `features.csv` | wide per-frame table: the `all` window unprefixed (`pca_PC1`, `ica_IC1`, `nmf_NMF1`, `parcel_P1`, `coding_pre/post/post_orth`, `global_dRR0`, `resid_*` for the residual variant), other windows prefixed (`post_pca_PC1`, ...) |
| `features_long.csv` | tidy: `frame, t_s, t_rel_encounter_s, window, variant, method, component, value` |
| `rois.csv` | one row per parcel / NMF component / coding direction: centroid (µm), A-P position, size, overlap with each anatomical ROI |
| `<window>/` (`all`, `peri`, `pre`, `post`) | `<method>.npz/.json`, `summary.json`, `validation.json`, ROI/A-P profiles; `all/residual/` holds the decompositions of the global-signal residual |
| `figures/` | every figure of the report (`<window>_<name>.png`) |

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
res = pipeline.load('/path/worm.nd2', window='all')   # res.decs, res.resid, res.summary, res.features, res.features_long, res.h5
from g5ht_dimred.export import load_h5
h = load_h5(res.h5)                                   # {'windows': {'all': {'nmf': {'spatial': (k,Z,H,W), 'temporal': (T,k), ...}}}, 'behavior': ...}
```

Interactive walkthrough: `notebooks/dimred.ipynb` (compute-node kernel).

## Recipe (`g5ht_dimred/pipeline.py`)

| step | method | validation |
|---|---|---|
| scale | **spatial-scale sweep**: NaN-aware 3-D Gaussian smoothing of every frame at σ ∈ `scale_sweep` (0, 1.08, 2.16, 3.24 µm) with automatic pooling (σ ≥ 2 vox → (1,2,2); ≥ 3 → (2,3,3)); the smallest σ whose top-PC split-half r is within 5 % of the best is used (1.08-µm voxels are at the noise floor: GFP ≈ 4 counts above background, median SNR 0.9) | split-half r of the leading PCs, parcel ARI, SVCA shared variance vs σ (`figures/scale_sweep.png`) |
| data | voxels × good frames, each voxel scaled by its noise σ in the fitted band (SNR units; after smoothing the noise is re-estimated from the data's own first differences, floored at the 5th percentile); NaN gaps ≤ `max_fill_s` filled, frames with > 20 % unfillable samples dropped; optional `detrend_s` (running 20th-percentile trend removed → fast, behaviour-locked dynamics); optional `min_coherence` cut on the preprocess coherence map; pre/post epochs; ROI labels from `roi.tif` | — |
| windows | the recipe runs on **`all`**, **`peri`** (`peri_s` = −60…+120 s around the encounter), **`pre`** and **`post`** fit rows (`restrict_rows`); light windows skip DMD, complex PCA and epoch capture | per-window `summary.json` / report section |
| rank | **SVCA**: held-out cross-covariance between two spatially separated voxel halves (checkerboard of 2×6×6 blocks with a 1-voxel guard band, so halves never share binning/resampling noise), jointly, pre and post. A dimension counts if it beats a time-shift null **and** at least half its variance is shared (signal ≥ noise); rank = leading run. **Short epochs** (< `min_epoch_s` 120 s) are capped at min(SVCA rank, parallel-analysis rank on the epoch, frames/10): worm001's 70-s pre-encounter epoch used to add 31 noise dimensions | shuffle-null parallel analysis (within-epoch circular shifts; conservative for slow/oscillatory signals), bi-cross-validated reconstruction vs rank with the SVCA shared-variance ceiling |
| PCA | `epoch_weighting='union'` (default): union of each epoch's own (capped) reliable subspace + the encounter step, rotated to joint axes | epoch capture (held-out, vs epoch-only fits), split-half and block-bootstrap reproducibility |
| ICA | spatial FastICA in the PCA subspace → localized sources | restart stability (ICASSO-like), split-half, bootstrap |
| NMF | `sklearn` NMF of `clip(dR/R0 − per-voxel 5th percentile, 0)`: non-negative unit-norm maps (ROI-like) and non-negative activations | K = largest of `nmf_ks` whose maps reproduce across halves (matched r ≥ 0.7); restart stability, split-half, bootstrap |
| parcels | Ward clustering with 3-D grid connectivity on the PCA-denoised embedding | K = finest parcellation that is split-half reproducible (adjusted Rand ≥ 0.5) **and** predicts held-out voxels within 2 % of the best K; when no K is reproducible the max-ARI K is flagged and a fixed `parcel_fallback_k` (20) parcellation is written too |
| coding | **encounter coding directions** (`all` window): per-voxel mean differences of the noise-scaled signal, `w_pre` = approach window (`pre_window_s` −30…0 s) − baseline (the preprocess baseline window), `w_post` = first seconds on food (`post_onset_s` 0…30 s) − baseline, and `w_post` orthogonalized to `w_pre`; the recording projected on each unit direction gives one time course; angle between the two | split-half spatial r (odd/even frames within the windows), label-shuffle null for each norm (`p_null`) |
| global | weighted-mean population dR/R0 as a rank-1 component; with `remove_global` (default) PCA/ICA/NMF/parcels are also fitted on the **residual** after regressing it out of every voxel (`all/residual/`) | residual VE per method |
| DMD | TLS-DMD in the PCA subspace (optional delays), jointly and per epoch | rank chosen by held-out 5-s-ahead prediction gain over persistence/AR(1) (one step ahead is trivially predicted for slow signals); bootstrap eigenvalues |
| complex PCA | Hilbert-transform PCA → amplitude (where) and lag (when) maps; phase vs A-P is fitted by a **linear wave** (phase = c + kx) and a **radial source** (phase = c − k\|x − x₀\|: spread outward from x₀ in both directions), plus a standing index \|⟨e^{2iφ}⟩\| for anti-phase (see-saw) patterns | circular-linear R per model, spatial-block bootstrap CI on the chosen model's speed |
| screens | high-passed time courses vs artifact QC traces (ZNCC, global RFP, bad-sample and missing fractions; global GFP is the population signal and is info only), edge dominance, spatial similarity to the registration-instability map, drift and high-frequency power | `suspect` flags listed in the report |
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

`signal`, `detrend_s`, `smooth_um` (None = sweep; `scale_sweep`, `auto_pool`), `pool`, `scaling`
(`noise`/`none`/`zscore`, `scale_floor_pct`), `epoch_weighting`, `windows` / `window`, `peri_s`,
`guard_s`, `max_fill_s`, `min_coherence`/`min_snr` (extra voxel cuts on the preprocess maps),
`baseline_s`/`pre_window_s`/`post_onset_s`/`coding_null`,
`remove_global`, `block_s`/`gap_s` (CV blocks), `split_block`/`split_guard`, `min_reliable_frac`,
`max_rank`, `min_epoch_s`, `rank` (fix), `n_shuffles`, `ica_restarts`, `nmf_ks`/`n_nmf`/`nmf_restarts`,
`parcel_ks`/`n_parcels`/`parcel_fallback_k`, `dmd_rank`/`dmd_delays`/`dmd_tls`/`dmd_horizon_s`,
`cpca_band`/`cpca_k`, `n_boot`. Override on the CLI with `--set key=value`; `run_dimred.py` also takes
`--windows all,post`, `--scale 2.16` (skip the sweep) and `--no-sweep`.

Run times are dominated by I/O when the cluster file system is busy. For worm001 on a busy day,
reading the preprocessed signal took about 5 minutes of a 45-minute run, and opening the NIR files
took longer still. Preprocessing therefore now stores per-frame behavior traces (`beh_*`) and
`bad_sample_frac_t` in `preprocessed.zarr`, so analyses never reopen NIR files or 4-D masks.

Tests: `uv run --no-sync python tests/test_dimred.py`. They use synthetic volumes with a known
step, a weak pre-encounter oscillation, a travelling wave of known speed, localized sources and
noise, and check the recovered rank, sources, wave frequency, speed and direction, parcels,
pre/post capture, the noise-component flags, that a short pre-epoch no longer inflates the rank,
that the scale sweep picks smoothing when it helps, NMF source recovery, the coding directions,
the global/residual split and the HDF5 / tidy exports.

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
