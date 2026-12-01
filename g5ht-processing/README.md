# g5ht-processing

The data-processing pipeline for whole-head **GRAB-5HT (g5ht)** confocal recordings of freely
moving *C. elegans* with simultaneous NIR behaviour imaging
Most of the code is in a single package, `g5ht_processing`, install with command line (`g5ht`)


```
raw .nd2 + .h5 ──stage1──> MIP/segmentation/spline ──nose annotation──> stage2 ──> registered_elastix/
   ──WHOLISTIC──> registered_finetuned/ ──zarr──> registered_finetuned.zarr
raw NIR .h5 ──nir──> nir/nir_rez.h5 (behaviour: position, velocity, reversals, posture, pumping)
labelme ──roi──> roi.tif      encounter ──> qc/encounter.json
registered zarr + NIR + encounter ──preprocess──> preprocess/preprocessed.zarr (ΔR/R0, masks, QC)
```

* **[GUIDE.md](GUIDE.md)** — step-by-step instructions for running every stage (start here).
* `notebooks/g5ht_data_tour.ipynb` — load a processed dataset and look at every stage's output.
* `g5ht --help` — every command; `g5ht slurm list` — every step that can be submitted as a Slurm array.

## Install

```bash
cd ~/code/g5ht/g5ht-processing
uv sync --frozen                     # python 3.12, numpy 2, zarr 3, torch (cu128), itk-elastix, dash, ...
uv run --no-sync g5ht --help
```

WHOLISTIC fine-tuning lives in its own env (`../wholistic_registration`, CuPy, zarr 2):
can run it from `g5ht wholistic`

## Layout

```
g5ht-processing/
├── GUIDE.md, README.md
├── datasets.txt                 the dataset registry (# SECTION headers, one .nd2 path per line)
├── models/                      segmentation weights in use (DeepLab MIP, U-Net NIR)
├── resources/                   camera noise reference, elastix channel-alignment template
├── slurm/                       submit.sh (+ logs/, manifests/ at run time)
├── notebooks/                   data tour, nose annotation, NIR orientation check, step debugging
├── tests/                       synthetic-data tests (pytest)
└── g5ht_processing/
    ├── cli.py, config.py        `g5ht` entry point; PipelineConfig + <dataset>/processing_params.json
    ├── common/                  paths, Dataset, imaging constants, nd2/tif/image/elastix/metric helpers
    ├── confocal/                steps 1-7 (stage1) and 8-11 (stage2), nose annotator, metadata.json
    ├── registration/            elastix presets, benchmark, automatic selection
    ├── wholistic.py             driver for the external WHOLISTIC env
    ├── export/                  tiff_to_zarr, labelme ROI tools
    ├── nir/                     NIR behaviour pipeline (velocity fix, orientation check, pumping)
    ├── preproc/                 extract -> signal preprocessing, encounter, QC report, Studio app
    ├── qc/                      validation figures/movies, status report
    └── slurm/                   generic array launcher + per-task runner
```
