"""preproc: two-stage preprocessing of registered g5ht recordings into clean per-voxel dR/R0.

    extract (stage A, heavy)  <ds>/registered_finetuned.zarr -> <ds>/preprocess/extract.zarr
    signal  (stage B, light)  extract.zarr -> preprocess/preprocessed.zarr + preprocess/qc/

Typical use::

    from g5ht_processing.preproc import load_preprocessed
    pp = load_preprocessed('/path/to/worm.nd2')      # lazy; arrays load on first access
    Y = pp.dRR0_filtered                              # (T, Z, H, W); NaN = invalid voxel or a bad-frame gap
                                                      #   longer than max_fill_s (shorter gaps are interpolated,
                                                      #   see pp.filled); always select rows with pp.frame_ok
    P = pp.pooled_dRR0_filtered                       # (T, H, W) photon-pooled z-projection (ratio of z-sums)
    ok = pp.frame_ok                                  # (T,) good frames

CLI: ``g5ht preprocess``, ``g5ht encounter``, ``g5ht studio`` (see GUIDE.md).
"""
from .io import load_preprocessed  # noqa: F401
from .params import PreprocParams, resolve_params  # noqa: F401
