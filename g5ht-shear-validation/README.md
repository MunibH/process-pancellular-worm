# g5ht-shear-validation (`shearval`)

Validation and comparison of shear-correction methods for g5ht confocal volumes (stage 1, step 1
of `g5ht-processing`: `g5ht_processing/confocal/shear_correct.py`).

Each volume is 41 planes taken 13 ms apart (533 ms per volume). The worm moves during the scan, so
every plane is displaced in-plane relative to the previous one and the stacked volume is sheared.
Correction is a per-plane 2-D warp. This package reads raw volumes straight from the `.nd2`
(exactly as the pipeline does: noise subtraction, clipping, z trimming), runs any number of
correction methods behind one interface, and compares them visually, with no-ground-truth metrics,
and on synthetic shear with known ground truth (including a non-rigid head swing).

## Setup

```bash
cd g5ht-shear-validation
uv sync --extra dev                         # own lightweight venv (no torch)
uv run python -m ipykernel install --user --name shearval --display-name "Python 3 (shearval)"
uv run pytest -q                            # ~20 s, synthetic only (incl. a smoke test of every notebook call)
```

Open `shear_validation.ipynb` with the `shearval` kernel. The `pipeline` method imports the real
stage-1 code from `../g5ht-processing` (override with `$G5HT_PROCESSING_DIR`); recordings are
resolved under `$G5HT_DATA_ROOT` (default `/orcd/data/flavell/001/g5ht/DATA`).

## Layout

| module | what |
|---|---|
| `io.py` | `Recording`: raw volumes from the nd2, pipeline `shear_corrected/` output, elastix failure logs, plane timing |
| `transforms.py` | correction conventions, rigid/field warping, `ShearResult` |
| `pairwise.py` | plane-pair estimators: phase correlation, Euclidean ECC, elastix rigid (pipeline presets) |
| `solve.py` | per-plane trajectory from pairs: `chain` (pipeline-style) or robust smooth least squares over offsets 1..K |
| `methods.py` | method registry (`register_method`, `run_method`) and the built-in methods |
| `metrics.py` | adjacent-plane NCC, MIP sharpness, residual shear, trajectory roughness, comparison table |
| `synthetic.py` | known smooth motion (translation + rotation + head swing) applied to a clean volume; error vs truth |
| `scan.py` | per-volume raw shear and pipeline residual across a recording |
| `viz.py` | XY MIP / XZ / YZ / plane-pair overlays, trajectories, quiver of non-rigid fields, interactive `Browser` |

## Methods

| name | model | estimation |
|---|---|---|
| `pipeline` | rigid | the exact stage-1 function (elastix, chained from brightest plane) |
| `elastix_chain` | rigid | same chain, re-implemented to expose transforms/failures; `preset=pipeline|cog|ncc` |
| `pc_chain` | translation | phase correlation, chained |
| `pc_ls` | translation | phase correlation at offsets 1-3, Huber IRLS + second-difference smoothness |
| `ecc_ls` | rigid | Euclidean ECC at offsets 1-2, same solver (+ small ridge on rotation) |
| `elastix_ls` | rigid | elastix pairs, same solver (slow) |
| `pc_template` | translation | each plane vs a leave-one-out z-smoothed template of its corrected neighbours, iterated |
| `patch_ls` | non-rigid | global `pc_ls`, then `pc_ls` per overlapping tile, blended into a smooth shift field |

Add a method with `@shearval.register_method("name")` (see section 7 of the notebook).
