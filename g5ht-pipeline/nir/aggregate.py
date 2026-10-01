# aggregate.py 
"""Transform NIR-rate behavioural metrics into the confocal timeframe.

NIR frame rate (20 Hz) and then transformed into the confocal timeframe 
by averaging together all NIR frames that fall within each confocal volume 
(using the sync mapping ``confocal_to_nir``).
"""

from __future__ import annotations

import numpy as np


def _circ_mean(a, axis=0):
    """Circular mean of angles (rad), ignoring NaNs."""
    a = np.asarray(a, float)
    s = np.nansum(np.sin(a), axis=axis)
    c = np.nansum(np.cos(a), axis=axis)
    return np.arctan2(s, c)


def aggregate_to_confocal(values, confocal_to_nir, circular: bool = False):
    """Average a NIR-rate metric over the NIR frames of each confocal volume.

    Parameters
    ----------
    values : (n_nir,) or (n_nir, d) array of per-NIR-frame values.
    confocal_to_nir : list of int arrays; entry v holds the NIR-frame indices
                      belonging to confocal volume v (from `sync`).
    circular : if True, use a circular mean (for true angles, e.g. θ_{1,2}).
               Otherwise a plain nan-mean (velocity, curvatures, ang. vel.).

    Returns
    -------
    (n_confocal,) or (n_confocal, d) array; NaN for volumes with no NIR frames
    (or only-NaN values).
    """
    values = np.asarray(values, float)
    n_conf = len(confocal_to_nir)
    out_shape = (n_conf,) if values.ndim == 1 else (n_conf,) + values.shape[1:]
    out = np.full(out_shape, np.nan)

    for i, idx in enumerate(confocal_to_nir):
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        vals = values[idx]
        if not np.isfinite(vals).any():
            continue
        if circular:
            out[i] = _circ_mean(vals, axis=0)
        else:
            with np.errstate(invalid='ignore'):
                out[i] = np.nanmean(vals, axis=0)
    return out