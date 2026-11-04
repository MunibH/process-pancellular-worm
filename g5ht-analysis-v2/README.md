# g5ht-analysis-v2

Analyses of whole-brain GRAB-5HT (g5ht) recordings, reorganised from `g5ht-analysis/` into one package
`g5ht_analysis` with a shared `common/` layer, one sub-package per study, `scripts/` drivers, one Slurm
launcher, one notebook per study and a `legacy/` catalogue. Data loading comes from `g5ht-processing`
(`g5ht_processing.preproc` / `.nir`), installed as an editable dependency.

* **[GUIDE.md](GUIDE.md)** — every study: the question, inputs, how to run it (locally / Slurm), caches, notebook, figures.
* `notebooks/` — one didactic notebook per study (00 … 13).
* `g5ht-analysis --help`, `g5ht-analysis slurm list`.

```bash
cd ~/code/g5ht/g5ht-analysis-v2 && uv sync            # needs ../g5ht-processing next to it
uv run --no-sync python scripts/import_caches.py --dry-run   # bring the existing caches / figures / movies over
```
