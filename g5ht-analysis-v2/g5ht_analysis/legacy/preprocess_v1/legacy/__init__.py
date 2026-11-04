# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/__init__.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Legacy preprocessing (superseded by g5ht_preproc on 2026-10-02; kept for old notebooks/outputs).

    preprocess.py            original single-module pipeline (used by preprocess_data.ipynb)
    preprocess_steps/        voluseg-style step0-5 pipeline (old run_preprocess.py)
    validate_preprocessing.py method-comparison helpers

Old outputs from preprocess_steps live in <OUT_DIR>/preprocess_legacy/ after the first g5ht_preproc
run and are still readable with g5ht_preproc.load_preprocessed / preprocess_tools.io.
"""
