# Legacy catalogue

Verbatim copies of the pre-`preprocessed.zarr` analysis code of `g5ht-analysis/` (and three analysis notebooks that
lived in `g5ht-pipeline/`). Nothing here is imported by current code except `diffusion_utils.py` (reference solver
for `tests/test_neural_pde.py`). Each `.py` starts with a 3-line `# ARCHIVED` header; notebooks are valid JSON
(`diffusion_2d` and `diffusion_nerve_ring` were taken from the *valid* copies in `~/code/g5ht-analysis/notebooks/`
— the versions in git are corrupted; `diffusion_nerve_ring_2d` is corrupted in every copy and is kept only as bytes).
No notebook needed its outputs stripped (none exceeds 5 MB).

**Input formats.** `h5` = `processed_data.h5` from the old pipeline's `quantify_voxels.py`; `v1 zarr` =
`preprocess/preprocessed.zarr` schema 1 (`preprocess_tools.io.load_reliable_processed`); `reg tif` = `registered_*/NNNN.tif`
read directly; `roi csv` = `quantified_roi.csv` + `metadata.json`; `v2 zarr` = current `preprocessed.zarr`.

## Python modules

| file | what it does | input | successor | unique bits (no successor) |
|---|---|---|---|---|
| `diffusion_utils.py` | 2-D reaction-diffusion solver (`ReactionDiffusionSolver2D`, ADI/Strang), `SourceModel`, `DiffusionFitter`, synthetic generation, `compare_models_aic`, literature parameter tables, snapshot / R² / residual / sensitivity plots | h5 | `pde/neural_pde.py` (different model, flow-cache input) | **explicit Gaussian-source parametric fits with 1 vs 2 source AIC/BIC and the literature comparison** |
| `load_utils.py` | h5 loader, `normalize_ratio`, `bin_spatial`, `preprocess_ratio`, voxel heatmaps and spatial maps | h5 | `g5ht_processing.preproc.access`, `common/recording.py` | — (needed by the h5 diffusion / ACF notebooks) |
| `behavior_toolkit.py` (= `behavior/analysis.py`) | ROI-first behaviour↔5-HT ridge encoding/decoding toolkit: `Config`, `load_session`, ROI binning, raised-cosine lag basis, blocked CV, shift nulls, ROI/pixel encoding, decoding, coupling, ~20 plots | v2 zarr + nir + roi.tif + roi csv | `spatial/kernel_decode.py`, `behavior/normalization.py`, `common/stats.py`; `load_roi` → `g5ht_processing.preproc.access.load_roi` | pixelwise ridge R² map with FDR (`fit_pixel_encoding`/`to_map`) → ported to `spatial/pixel_maps.py` |
| `run_behavior_analysis.py` | driver of the toolkit | v2 zarr | — | none; it returns after step 4 (ROI-trace validation), steps 5–13 are dead code |
| `behavior_analysis_20260928.py` | nbconvert export of an older `preprocess_qc_dash.ipynb`; prototypes of the ridge helpers | v1 zarr | toolkit / `spatial/kernel_decode.py` | `plot_3d_overlay` (plotly ROI overlay, generated `3d_roi_overlay*.html`) → ported to `viewers/roi3d.py`; onset-normalised reversal ETAs |
| `plot_utils.py` | `CUSTOM_CMAP`, `default_plt_params`, `pretty_plot`, `CenteredPowerNorm`, `scrub_2D_frames_gui`, `scrub_preprocessing_gui` | n/a | `common/style.py`, `viewers/` | the ipywidgets frame scrubbers (superseded by `viewers` FrameScrubber) |
| `preprocess_v1/preprocess_methods.py` | consolidated v1 preprocessing methods + QC plots | registered zarr | `g5ht_processing.preproc` | `otsu_mask`, `adaptive_local_mask` (only GMM was ported); `compute_robust_zscore`, `compute_rolling_baseline_dRR0`; `compare_*_methods` figures; `plot_gmm_threshold_sweep` |
| `preprocess_v1/preprocess_tools/` | v1 reliability layer (`reliability.py`), io, params, figures, `qc_viewer_mpl.VolumeExplorer` (ipympl) | v1 zarr | `preproc.frames/noise/qc`, Preprocess Studio | **VolumeExplorer**: polygon ROI drawing, Z×time heatmap of a pick, Z-projection mode, interpolated-frame ticks, save ROIs/points to JSON; `launch_raw_explorer` |
| `preprocess_v1/legacy/` | first pipeline (`preprocess.py`), the v1 step pipeline (`preprocess_steps/step0-5`), `validate_preprocessing.py` | registered zarr → v1 zarr | `g5ht_processing.preproc.pipeline` | none |
| `dimred_v0/decompose.py` | PCA/ICA/NMF on Z-MIP | v1 zarr | `dimred/methods.py` | none |
| `dimred_v0/cluster.py`, `cluster_v2.py` | **coherence-based spectral clustering** (Ruetten et al. 2026) with split / absorb / merge | v1 zarr / Z-MIP | → ported to `dimred/coherence_clustering.py` | — |
| `nir_qc_app/` (`qc/`, `aggregate.py`, `nir_utils.py`, `params.py`) | the npz-based Dash NIR/confocal QC app (`QCSession`, `NirVideo`, render) and the old NIR loaders | stages `.npz` + nir h5 | Preprocess Studio (`g5ht_processing.preproc.app`), `g5ht_processing.nir.aggregate` | none. **Warning:** `nir_utils.feat_to_stage` carries the velocity sign bug fixed in g5ht-processing |

## Notebooks (`notebooks/`)

| notebook | what it does | input | successor | unique bits |
|---|---|---|---|---|
| `diffusion_2d.ipynb` (valid copy) | synthetic round-trip parameter recovery with `DiffusionFitter`, then 1- and 2-source fits to worm001 with AIC | h5 | `11_neural_pde` | the parametric fits (see `diffusion_utils`) |
| `diffusion_nerve_ring.ipynb` (valid copy) | **finite-difference D estimate**: regress ∂C/∂t on ∇²C over a nerve-ring-masked W-MIP; `nan_gaussian_filter`, smoothing-sensitivity sweep (`estimate_D`), time-resolved D in sliding windows, plotly 3-D view of the nerve-ring ROI | reg tif + roi.tif | `pde/neural_pde.py` profiles D differently | all of it |
| `diffusion_nerve_ring_2d.ipynb.corrupt` | `DiffusionFitter` on a cropped/binned nerve-ring MIP, 1 vs 2 source AIC | h5 | — | corrupted in every copy; bytes only |
| `diffusion_1d.ipynb` | A-P line ratio kymograph with RFP cutoff and baseline z-score | reg tif | `reaction_diffusion_1d_demo`, `spatial/spatiotemporal.py` kymographs | none |
| `learn_diffusion.ipynb` | textbook FTCS / point-source exercises | synthetic | — | pedagogical |
| `reaction_diffusion_1d_demo.ipynb` | drives `pde/reaction_diffusion_1d.py` (geometry-constrained 1-D model) on ADF-TeTx worm005 tifs | reg tif | `pde/reaction_diffusion_1d.py` (kept) | inline `bin_columns`, `build_maps` |
| `mip_viz.ipynb` | synchronized 3-axis MIP GIF; **3-D orthographic animation with MIPs on the box walls** | reg tif (+ roi) | → ported to `viewers/movies.py` | — |
| `voxel_autocorrelation.ipynb` | per-voxel ACF (no FFT), mean ACF with percentile bands, peak-lag histogram, spatial map of the peak-lag timescale | h5 | → ported to `spatial/voxel_acf.py` | — |
| `data_viewer.ipynb` | Z-MIP + **W-MIP (side view)** scrubber; GIF export with RFP panel, NaN black (made `signal_series*.gif`) | v1 zarr | → `viewers/movies.py` | — |
| `preprocess_data.ipynb` | v1 preprocessing; AQuA2 TYX tif export (cell 13); pre/post coding directions (17–25); `create_zslice_animation` (26); ICA/NMF/sparse NMF (37–43); **RFP watershed ROI segmentation + ROI-ROI correlation** (45–48); Ward clustering (52–54) | registered zarr | `g5ht_processing.preproc`, `dimred/` | AQuA2 export; RFP watershed segmentation; z-slice GIF (→ `viewers/movies.py`) |
| `preprocess_qc_dash.ipynb` | launches the Dash QC app; **per-pick and per-pixel onset-latency maps** (9–10); Z-MIP ICA/NMF; speed/pump/angle vs signal (19–36); ridge encoding with raised-cosine basis + **pixelwise R² with FDR + kernel amplitude/lag maps** (38–49); `LABEL_COLORS`, 2-D ROI overlay, **plotly `plot_3d_overlay`** (52–56) | v1 zarr + nir + roi csv | `behavior/`, `reversals/`, `spatial/kernel_decode.py` | onset/FDR maps → `spatial/pixel_maps.py`; 3-D overlay → `viewers/roi3d.py` |
| `preprocess_qc_walkthrough.ipynb` | browses v1 QC PNGs, VolumeExplorer, per-Z ZNCC table, manual ROI review | v1 zarr | Studio + `preproc.qc` | VolumeExplorer features |
| `preprocess_20260908.ipynb` | v1 method comparison + behaviour plots; `draw_dlc_feats` (23), `interactive_spline_intensity` (26), angle-matrix plots (24–25) | v1 zarr + nir | `g5ht_processing.nir.orient_check` / `orient_widget` | none |
| `zmip_roi_ts.ipynb` | polygon ROI labelling queue (5), batch ROI extraction (7), **encounter-aligned mod-5 vs ex-WT group traces** with EWM smoothing and bleach fit (12; hard-codes `popt[0]=1.5e3` for ROI 2 — treat `data/zmip_roi_mean_traces_mod5.csv` with caution), WT vs mod5 nerve-ring plot (16) | registered zarr | → `behavior/groups.py` | — |
| `analysis_20260909.ipynb` | early behaviour sections; RidgeCV lagged features with TimeSeriesSplit + circular-shift null | v1 config + roi csv + nir | `behavior_toolkit`, `behavior/` | per-angle-position correlation plot (cell 24) |
| `coherence_spectral_clustering.ipynb` | drives `dimred_v0/cluster*.py` | v1 zarr | → `dimred/coherence_clustering.py` | — |
| `roi_quantify.ipynb` (g5ht-pipeline) | per-dataset nerve-ring dR/R0; **encounter-aligned group mean ± 95 % CI** on a common grid with `max_gap`; groups is_wt / is_adft / NSM-TeTx / ex_wt / ex_nsmt | roi csv | → `behavior/groups.py` | — |
| `ROI_signal_time_dist.ipynb` (g5ht-pipeline) | baseline check, aligned traces/heatmaps, **dR/R0, velocity and P(reversal) vs distance to food** (food = nose at encounter; correct stage − offset formula) | roi csv + nir h5 | → `behavior/groups.py` | — |
| `gfp_control.ipynb` (g5ht-pipeline) | GFP/RFP motion-artifact analysis on a grid: dR/R vs speed regression / cross-correlation / per-grid map; per-grid ridge regress-out; **reduced-rank ridge regression of movement** across grids (36–42) and 1-D A-P (54–61) with before/after kymographs + rationale (62) | reg tif + sync h5 + roi csv | `artifacts/posture_amplitude.py` (partial) | RRR → `artifacts/rrr.py` |

## `diffusion_notes/`
`1d_diff_request.md`, `3d_diff_request.md`: spec of the geometry-constrained model (D_free = 400, D_eff = 150, sensor
binding, dark-ventricle mask) implemented as `pde/reaction_diffusion_1d.py`; 2-D/3-D versions were never built.
`diffusion_notes.pdf`: the accompanying notes.

## Not archived (outputs, not code)
`3d_roi_overlay*.html` (204 MB), `signal_series*.gif`, `pre/post_volume.gif`, `data/aqua*.tif` (AQuA2 export),
`data/*.csv` (group traces), `archive/dimred_v0/voxel_segmentation.ipynb` (corrupted NMF segmentation notebook).
