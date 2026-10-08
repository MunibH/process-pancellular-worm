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
