# g5ht-spline-validation (`splineval`)

Assessment of improved worm-centerline ("spline") estimation for the g5ht confocal masks, i.e. stage 1
step 7 of `g5ht-processing` (`g5ht_processing/confocal/spline.py`). Nothing in `g5ht-processing` is
changed; the real step-7 functions are imported from `../g5ht-processing` so the baseline is the exact
pipeline.

## The two defects

Step 7 dilates the DeepLab mask by 8 px, erodes by 40 px, skeletonises, deletes junction pixels and
walks the largest remaining path. Two consequences:

1. **End kinks.** The skeleton of a blunt eroded end forks toward the corners and one arm survives
   as a spur (a straight ~45° run of up to ~60 px). Step 9 (`confocal/warp.py`) fits `splprep` to the
   oriented points and extrapolates 100 px past the head, so a kinked last segment throws the
   straightened head off at an angle.
2. **Head endpoint short of the nose.** The 40 px erosion removes ~50 px of the tapered head; the
   centerline should reach the actual tip of the mask.

Techniques are borrowed (copied/adapted, no dependency) from the single-worm tracker
`~/code/swt_ynet_flv/swt_core`: SVD end tangents, trimming the fork region, EDT ridge centring with
end taper, curvature relaxation before fitting, mild weighted `splprep`, and the angle-space
quadratic B-spline fit.

## Setup

```bash
cd g5ht-spline-validation
uv sync --extra dev
uv run python -m ipykernel install --user --name splineval --display-name "Python 3 (splineval)"
uv run pytest -q                       # synthetic only, ~1 min
```

Open `spline_validation.ipynb` with the `splineval` kernel. Datasets are resolved under
`$G5HT_DATA_ROOT` (default `/orcd/data/flavell/001/g5ht/DATA`), the pipeline code under
`$G5HT_PROCESSING_DIR` (default `../g5ht-processing`). Results are cached under `cache/` (per dataset
and method; never inside a dataset directory). Headless, subsampled run:

```bash
SPLINEVAL_SMOKE=1 OMP_NUM_THREADS=1 uv run jupyter nbconvert --to notebook --execute \
    spline_validation.ipynb --output cache/notebook_runs/spline_validation_smoke.ipynb
```

The full batch (3 datasets x 1200 frames x 9 methods, ~0.15 s per frame and method) takes about
20-30 min with 4 workers; run it on a compute node or let the notebook fill the cache over time.

## Layout

| module | what |
|---|---|
| `io.py` | `SplineDataset`: per-frame access to `label.tif`, `dilated.tif`, the RFP MIP, `spline.json`, `oriented.json`, `orient_nose.csv`; `import_pipeline()`; `DEFAULT_DATASETS` |
| `geom.py` | ports from the tracker: `tip_tangent`, `march_to_tip`, `limit_curvature`, `center_on_ridge`, `order_skeleton`, `runmean2`, `interp_arc`, `bs_basis` |
| `stages.py` | composable stages: `prep_mask`, `core_fixed` / `core_collar`, `path_junction` / `path_diameter`, `trim_ends`, `extend_tips` (march) / `extend_tips_geodesic`, `center_and_relax`, `smooth_splprep`, `smooth_anglespace`, `geodesic_path` |
| `methods.py` | the method ladder and registry (`run_method`, `CenterlineResult`) |
| `curves.py` | polyline geometry, `end_kink`, `extrapolate_head` (replica of `warp.initialize_tform`) |
| `metrics.py` | no-ground-truth per-frame metrics, temporal stability, `aggregate` |
| `synthetic.py` | synthetic worms with known centerlines, `truth_error`, `benchmark`, `SyntheticDataset` |
| `batch.py` | parallel runner with parquet/npz cache, `load_results` |
| `viz.py` | overlays, end crops, galleries, ECDFs, synthetic plots, sweep heatmaps, `Browser` |

## Method ladder

Each rung changes one thing so improvements are attributable. All return (N, 2) float (y, x) points,
unoriented (step 8 orients), ~1.2 px apart.

| name | change |
|---|---|
| `m0_baseline` | the exact step-7 code (int output) |
| `m1_diameter` | same skeleton, graph-diameter ordering instead of junction deletion |
| `m2_march` | + trim the fork spur, + the tracker's greedy tangent-cone march to the mask edge |
| `m3_geotip` | + trim, + ridge-centre the trimmed path, + *geodesic* tip extension: EDT-ridge route to the farthest point ahead of the end; at a frame cut, the end's own tangent and curvature are continued to the frame |
| `m4_collar` | *side branch off m3*: core relative to the local half-width (`collar_frac`) instead of the fixed 40 px erosion. Not adopted: the wider blunt end at a frame cut has a longer skeleton fork than the trim removes, which bends the end tangent |
| `m5_relax` | m3 + curvature relaxation (turns > 22° between 1 px samples are relaxed; the path is already ridge-centred by the extension stage) |
| `m6a_splprep` | + weighted cubic B-spline (s = 2N, tip weights 3) + arc-length resample |
| `m6b_angle` | + angle-space quadratic B-spline fit integrated back to a curve (tracker style) |
| `m7_geodesic` | skeleton interior replaced by the EDT-ridge geodesic between the trimmed ends, then m3-m6a |

## Metrics (per frame, per end; `_0/_1/_max/_head`)

| metric | meaning |
|---|---|
| `end_kink_K` | angle between the last K px and the 40 px before them (K = 5, 10, 15) |
| `end_turn_max`, `end_kink_excess` | max 5-px chord turning over the last 30 px, and its excess over the mid-body p95 |
| `tip_shortfall` | px from the endpoint to the mask edge along the end tangent (NaN at a frame cut: `end_censored`) |
| `tip_reach` | farthest mask pixel within a 30° cone ahead of the endpoint |
| `medial_err_mid/end` | EDT ridge peak minus EDT at the curve (0 = on the medial axis) |
| `off_mask_frac`, `coverage` | samples off the mask; arc length / geodesic diameter of the mask |
| `mid_curv_deg_per_px` | mid-body curvature (over-smoothing check) |
| `extrap_angle/in_mask/tip_dist` | the step-9 head extrapolation: its angle to the last 40 px, fraction inside the dilated mask, distance of its nose to the mask tip |
| `nose_end_dist` | distance from the nearest endpoint to the hand-clicked nose (coarse: clicks are orientation hints) |
| `temporal_rms`, `endpoint_jump` | frame-to-frame RMS (64-point, orientation-aligned) and endpoint motion |

Synthetic truth (`synthetic.py`): `tip_err_head/tail`, `end_tangent_err_head/tail`, `mean_dist`,
`hausdorff`, `mean_dist_head50`, `length_ratio`, under `clip` in {tail (realistic: posterior cut by the
frame), both, none} and DeepLab-like boundary noise.
