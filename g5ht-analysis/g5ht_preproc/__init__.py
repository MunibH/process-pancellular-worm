"""g5ht_preproc: two-stage preprocessing of registered g5ht recordings into clean per-voxel dR/R0.

    extract (stage A, heavy)  registered_finetuned.zarr -> preprocess/extract.zarr
    signal  (stage B, light)  extract.zarr -> preprocess/preprocessed.zarr + qc/

Typical use::

    from g5ht_preproc import load_preprocessed
    pp = load_preprocessed('/path/to/worm.nd2')      # lazy; arrays load on first access
    Y = pp.dRR0_filtered                              # (T, Z, H, W), NaN = invalid/bad
    ok = pp.frame_ok                                  # (T,) good frames

See g5ht-analysis/README.md for the CLI, the Studio app and the output schema.
"""
from . import context  # noqa: F401  (sets sys.path for nir / g5ht_common)
from .io import load_preprocessed  # noqa: F401
from .params import PreprocParams, resolve_params  # noqa: F401
