"""Per-voxel autocorrelation of the preprocessed signal and the map of its dominant time scale.

Ported from the legacy ``voxel_autocorrelation.ipynb`` (which read ``processed_data.h5``) onto ``preprocessed.zarr``:
``dRR0_filtered`` (T, Z, H, W) with ``valid_mask`` (Z, H, W), binned voxels. For every voxel the normalised
autocorrelation r(lag) for lags ``min_lag … max_lag`` is computed by direct summation (O(T · max_lag) per voxel,
NaNs zero-filled after centring), the lag of its maximum (``peak lag``, the dominant slow time scale) is kept, and
three views are drawn: the mean ACF across voxels with percentile bands, the histogram of peak-lag times and the
peak-lag map (3-D, shown as a nanmean z-projection).

    out = run(nd2_or_dataset, min_lag_s=25.0, max_lag_s=None, n_voxels=10000)   # most variable voxels first
    fig_acf(out); fig_peak_lag_hist(out); fig_peak_lag_map(out, min_s=100)
"""
from __future__ import annotations

import numpy as np


def compute_voxel_autocorr_no_fft(data, min_lag=None, max_lag=None, nan_policy='zero'):
    """Per-voxel normalised autocorrelation by direct summation.

    Args:
        data: (T, N) time × voxels, may contain NaN / Inf.
        min_lag, max_lag: lag range in frames (defaults 1 and T // 2).
        nan_policy: 'interpolate' (linear in time per voxel) or 'zero' (0 after centring).
    Returns:
        corrs (n_lag, N) in [-1, 1] (constant voxels 0), max_lags (N,) 1-indexed lag of the maximum, lag_axis (n_lag,).
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    T, N = data.shape
    if min_lag is None:
        min_lag = 1
    if max_lag is None:
        max_lag = T // 2
    max_lag = min(int(max_lag), T - 1)
    if N == 0 or T < 2:
        raise ValueError(f"data must have at least 2 time points and 1 voxel, got shape {data.shape}")
    bad = ~np.isfinite(data)
    if bad.any():
        data = data.copy()
        t_idx = np.arange(T, dtype=float)
        for n in range(N):
            col_bad = bad[:, n]
            if not col_bad.any():
                continue
            if col_bad.all():
                data[:, n] = 0.0
                continue
            if nan_policy == 'interpolate':
                data[:, n] = np.interp(t_idx, t_idx[~col_bad], data[~col_bad, n])
            else:
                data[col_bad, n] = 0.0
    data_centered = data - data.mean(axis=0)
    var = data_centered.var(axis=0)
    valid = var > 0
    corrs = np.zeros((max_lag - min_lag + 1, N), dtype=np.float64)
    for lag in range(min_lag, max_lag + 1):
        corrs[lag - min_lag, valid] = np.sum(data_centered[:-lag, valid] * data_centered[lag:, valid], axis=0) / (T - lag)
    corrs[:, valid] /= var[valid]
    corrs[:, ~valid] = 0.0
    lag_axis = np.arange(min_lag, max_lag + 1)
    max_lags = np.argmax(corrs, axis=0) + min_lag
    return corrs, max_lags, lag_axis


def compute_voxel_autocorr(data, max_lag=None, nan_policy='zero'):
    """FFT version (lags 1 … max_lag); same conventions as :func:`compute_voxel_autocorr_no_fft`."""
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, np.newaxis]
    T, N = data.shape
    if max_lag is None:
        max_lag = T // 2
    max_lag = min(int(max_lag), T - 1)
    if N == 0 or T < 2:
        raise ValueError(f"data must have at least 2 time points and 1 voxel, got shape {data.shape}")
    bad = ~np.isfinite(data)
    if bad.any():
        data = data.copy()
        t_idx = np.arange(T, dtype=float)
        for n in range(N):
            col_bad = bad[:, n]
            if not col_bad.any():
                continue
            if col_bad.all():
                data[:, n] = 0.0
                continue
            if nan_policy == 'interpolate':
                data[:, n] = np.interp(t_idx, t_idx[~col_bad], data[~col_bad, n])
            else:
                data[col_bad, n] = 0.0
    data_centered = data - data.mean(axis=0)
    var = data_centered.var(axis=0)
    valid = var > 0
    n_fft = 1 << int(np.ceil(np.log2(2 * T)))
    F = np.fft.rfft(data_centered, n=n_fft, axis=0)
    acf_full = np.fft.irfft(F * np.conj(F), n=n_fft, axis=0)
    acf = acf_full[:max_lag + 1, :] / T
    acf[:, valid] /= var[valid]
    acf[:, ~valid] = 0.0
    corrs = acf[1:, :]
    lag_axis = np.arange(1, max_lag + 1)
    max_lags = np.argmax(corrs, axis=0) + 1
    return corrs, max_lags, lag_axis


def voxel_matrix(pp, signal: str = 'dRR0_filtered'):
    """(T, N) matrix of the valid voxels of a preprocessed recording, the (N, 3) voxel coordinates (z, h, w) and the
    (Z, H, W) shape. ``pp`` is a ``g5ht_processing.preproc.io.Preprocessed``."""
    valid = np.asarray(pp.array('valid_mask'), bool)
    X = np.asarray(pp.array(signal), np.float32)
    coords = np.argwhere(valid)
    return X[:, valid], coords, valid.shape


def run(target, signal: str = 'dRR0_filtered', min_lag_s: float = 25.0, max_lag_s: float = None, n_voxels: int = 10000,
        fps: float = None, pp=None, X=None, coords=None, shape=None) -> dict:
    """Per-voxel ACF of the ``n_voxels`` most variable voxels (lags ``min_lag_s … max_lag_s``, default T/2).

    ``target`` is an nd2 path / dataset dir / Dataset (loaded with ``g5ht_processing.preproc.load_preprocessed``), or
    pass ``X`` (T, N), ``coords`` (N, 3), ``shape`` and ``fps`` directly (tests). Returns corrs, max_lags, lag_axis,
    lag_time_s, peak_lag_s (per analysed voxel), peak_lag_map (Z, H, W; NaN where not analysed), fps, n_voxels."""
    if X is None:
        if pp is None:
            from g5ht_processing.preproc import load_preprocessed
            pp = load_preprocessed(target)
        X, coords, shape = voxel_matrix(pp, signal)
        fps = fps or float(pp.fps)
    T = X.shape[0]
    var = np.nanvar(X, axis=0)
    order = np.argsort(np.nan_to_num(var, nan=-1))[::-1]
    n_show = min(n_voxels, X.shape[1])
    sel = order[:n_show]
    min_lag = max(1, int(round(min_lag_s * fps)))
    max_lag = T // 2 if max_lag_s is None else min(T - 1, int(round(max_lag_s * fps)))
    corrs, max_lags, lag_axis = compute_voxel_autocorr_no_fft(X[:, sel], min_lag=min_lag, max_lag=max_lag)
    peak_map = np.full(shape, np.nan)
    c = coords[sel]
    peak_map[c[:, 0], c[:, 1], c[:, 2]] = max_lags / fps
    return dict(corrs=corrs, max_lags=max_lags, lag_axis=lag_axis, lag_time_s=lag_axis / fps, peak_lag_s=max_lags / fps,
                peak_lag_map=peak_map, fps=fps, n_voxels=n_show, selected=sel)


def fig_acf(out: dict, figsize=(7, 4)):
    """Mean autocorrelation across voxels with the 5–95 and 25–75 percentile bands."""
    import matplotlib.pyplot as plt
    corrs, lag_time = out['corrs'], out['lag_time_s']
    fig, ax = plt.subplots(figsize=figsize)
    ax.fill_between(lag_time, np.percentile(corrs, 5, axis=1), np.percentile(corrs, 95, axis=1), color='steelblue', alpha=0.15, label='5–95th pct')
    ax.fill_between(lag_time, np.percentile(corrs, 25, axis=1), np.percentile(corrs, 75, axis=1), color='steelblue', alpha=0.30, label='25–75th pct')
    ax.plot(lag_time, corrs.mean(axis=1), color='steelblue', lw=2, label='mean')
    ax.axhline(0, color='k', lw=0.75, ls='--', zorder=0)
    ax.set_xlabel('lag (s)'); ax.set_ylabel('autocorrelation')
    ax.set_title(f'N = {corrs.shape[1]:,} voxels'); ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def fig_peak_lag_hist(out: dict, figsize=(6, 4)):
    """Distribution of the peak-lag time (dominant slow time scale) across voxels."""
    import matplotlib.pyplot as plt
    lag_s = out['peak_lag_s']
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(lag_s, bins=50, color='steelblue', edgecolor='none', alpha=0.85)
    med = np.median(lag_s)
    ax.axvline(med, color='k', ls='--', lw=1.5, label=f'median: {med:.1f} s')
    ax.set_xlabel('peak lag (s)'); ax.set_ylabel('voxels'); ax.set_title(f'N = {len(lag_s):,} voxels'); ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def fig_peak_lag_map(out: dict, min_s: float = 100.0, max_s: float = 250.0, figsize=(7, 5)):
    """z-projected (nanmean) map of the peak-lag time, keeping only time scales above ``min_s``."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    m = np.nanmean(out['peak_lag_map'], axis=0)
    m = np.where(m < min_s, np.nan, m)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(m, cmap='plasma', interpolation='nearest', origin='upper', norm=Normalize(vmin=min_s, vmax=max_s))
    fig.colorbar(im, ax=ax, fraction=0.015, pad=0.04).set_label('peak lag (s)')
    ax.set_xlabel('A-P (binned px)'); ax.set_ylabel('D-V (binned px)')
    fig.tight_layout()
    return fig
