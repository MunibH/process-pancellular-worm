"""Per-pixel maps on the z-projection: onset latency after the encounter, and pixelwise ridge encoding of behaviour
with BH-FDR significance and kernel amplitude / peak-lag maps.

Ported from ``preprocess_qc_dash.ipynb`` (cells 9–10 and 44–45, which worked on the v1 processed stages) onto
``preprocessed.zarr``: ``zmip`` (T, H, W) is the max over z of ΔR/R₀.

Onset latency: for every pixel, the time at which its trace first crosses ``rise_frac`` of its own first confident
peak (peak = ``min_snr`` MADs above the pre-encounter baseline), so low- and high-amplitude pixels are compared on
the same footing; reported relative to the encounter.

Pixelwise encoding: every pixel's trace is predicted from lagged behaviour (``n_basis`` raised-cosine lag filters per
behaviour column, lags ``lag_min_s … lag_max_s``; positive lag = behaviour before the signal) by closed-form ridge
in blocked CV (``common.stats.blocked_cv``); per-pixel held-out R², a circular-shift null (``n_shuffle`` shifts,
the same shifts for every pixel), BH-FDR over pixels, and for one behaviour column the kernel's peak weight and
peak lag per pixel.
"""
from __future__ import annotations

import numpy as np

from ..common.signals import fill_short_gaps
from ..common.stats import ALPHAS, bh_fdr, blocked_cv, ridge_coef, shift_idx


# ----------------------------------------------------------------------------- onset latency
def estimate_onset_time_robust(trace, time_s, rise_frac=0.3, baseline_duration=0.5, min_snr=3.0, smooth_sigma=1.5):
    """Amplitude-independent onset time: the time ``trace`` first crosses ``rise_frac`` of its own first confident
    peak (``min_snr`` MADs above the baseline, the samples with ``time_s < baseline_duration``). NaN when the trace
    is invalid or has no confident peak."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    trace = np.asarray(trace, dtype=float)
    if np.sum(~np.isnan(trace)) < 5:
        return np.nan
    baseline_mask = time_s < baseline_duration
    if np.sum(baseline_mask) < 3:
        baseline_mask = np.arange(len(trace)) < max(3, len(trace) // 10)
    baseline_vals = trace[baseline_mask]
    baseline_vals = baseline_vals[~np.isnan(baseline_vals)]
    if len(baseline_vals) < 2:
        return np.nan
    baseline = np.nanmedian(baseline_vals)
    mad = max(np.nanmedian(np.abs(baseline_vals - baseline)) * 1.4826, 1e-6)
    trace_clean = np.where(np.isnan(trace), baseline, trace)
    smooth = gaussian_filter1d(trace_clean, sigma=smooth_sigma, mode='nearest')
    min_height = baseline + min_snr * mad
    peaks, _ = find_peaks(smooth, height=min_height, prominence=min_snr * mad)
    if len(peaks) == 0:
        return np.nan
    peak_idx = int(peaks[0])
    target = baseline + rise_frac * (smooth[peak_idx] - baseline)
    idx = peak_idx
    while idx > 0 and smooth[idx] > target:
        idx -= 1
    if idx == peak_idx:
        return time_s[peak_idx]
    y0, y1 = smooth[idx], smooth[idx + 1]
    t0, t1 = time_s[idx], time_s[idx + 1]
    frac = 0.0 if y1 == y0 else (target - y0) / (y1 - y0)
    return t0 + frac * (t1 - t0)


def onset_latency_map(zmip: np.ndarray, t_s: np.ndarray, t_enc: float, rise_frac: float = 0.3, min_snr: float = 2.5,
                      min_amp: float = 1e-3, min_finite: int = 10) -> np.ndarray:
    """(H, W) onset time of every pixel of ``zmip`` (T, H, W) relative to the encounter ``t_enc`` (s); the baseline
    is everything before the encounter. NaN where the pixel is mostly missing, flat or has no confident peak."""
    T, H, W = zmip.shape
    out = np.full((H, W), np.nan, dtype=np.float32)
    for h in range(H):
        for w in range(W):
            ts = zmip[:, h, w]
            if np.sum(~np.isnan(ts)) < min_finite or np.nanmax(np.abs(ts)) < min_amp:
                continue
            out[h, w] = estimate_onset_time_robust(ts, t_s, rise_frac=rise_frac, baseline_duration=t_enc, min_snr=min_snr)
    return out - t_enc


def fig_onset_latency(onset_rel: np.ndarray, ref: np.ndarray = None, pct=(5, 95), figsize=(9, 4)):
    """Onset-latency map with a diverging colour scale centred on the encounter (0 s); optional anatomy underlay."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import TwoSlopeNorm

    vmin, vmax = np.nanpercentile(onset_rel, pct)
    eps = 1e-3
    vmin, vmax = min(vmin, -eps), max(vmax, eps)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('black')
    fig, ax = plt.subplots(figsize=figsize)
    if ref is not None:
        ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
    ax.imshow(np.ma.masked_invalid(onset_rel), cmap=cmap, norm=norm, origin='upper', aspect='auto')
    ax.axis('off')
    cbar = fig.colorbar(ScalarMappable(cmap=cmap, norm=norm), ax=ax, label='onset time from encounter (s)', pad=0.02)
    cbar.ax.axhline(0, color='white', lw=2, linestyle='--', alpha=0.8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- pixelwise ridge
def raised_cosine_basis(dt: float, lag_min_s: float = -10.0, lag_max_s: float = 30.0, n_basis: int = 7) -> tuple:
    """(lag_times (L,), B (L, n_basis)) raised-cosine lag filters spanning ``lag_min_s … lag_max_s`` (log-spaced in
    the positive part, as the legacy design)."""
    lags = np.arange(int(round(lag_min_s / dt)), int(round(lag_max_s / dt)) + 1)
    lag_times = lags * dt
    centres = np.linspace(lag_times[0], lag_times[-1], n_basis)
    width = 2 * (centres[1] - centres[0]) if n_basis > 1 else (lag_times[-1] - lag_times[0] + dt)
    B = np.zeros((lag_times.size, n_basis))
    for j, c in enumerate(centres):
        u = np.clip((lag_times - c) / width * np.pi, -np.pi, np.pi)
        B[:, j] = 0.5 * (1 + np.cos(u))
    return lag_times, B


def lagged_design(beh: dict, dt: float, lag_times: np.ndarray, B: np.ndarray, max_gap_s: float = 5.0) -> tuple:
    """(X (T, n_cols), groups {name: column indices}) behaviour columns convolved with the basis: column j of
    behaviour b is Σ_L B[L, j]·b(t − lag_L) (positive lag = behaviour before the signal)."""
    cols, groups = [], {}
    lags = np.round(lag_times / dt).astype(int)
    for name, v in beh.items():
        v = fill_short_gaps(np.asarray(v, float), int(round(max_gap_s / dt)))
        T = v.size
        Xb = np.full((T, B.shape[1]), np.nan)
        shifted = np.full((T, lags.size), np.nan)
        for i, L in enumerate(lags):
            if L >= 0:
                shifted[L:, i] = v[:T - L] if L else v
            else:
                shifted[:T + L, i] = v[-L:]
        Xb = shifted @ B
        groups[name] = list(range(len(cols) * 0 + sum(c.shape[1] for c in cols), sum(c.shape[1] for c in cols) + B.shape[1]))
        cols.append(Xb)
    return np.column_stack(cols), groups


def pixel_ridge_maps(zmip: np.ndarray, t_s: np.ndarray, beh: dict, feature: str = None, lag_min_s: float = -10.0,
                     lag_max_s: float = 30.0, n_basis: int = 7, n_shuffle: int = 50, alphas=ALPHAS, q: float = 0.05,
                     min_finite_frac: float = 0.8, seed: int = 0) -> dict:
    """Pixelwise ridge of ``zmip`` (T, H, W) on lagged behaviour. Returns r2_map, p_map, sig_map (BH-FDR at ``q``),
    amp_map / lag_map (peak kernel weight and its lag for ``feature``, significant pixels only), null_r2 (n_shuffle,
    N), lag_times, kernels (N, L) for ``feature``, pixel mask and the per-pixel arrays."""
    T, H, W = zmip.shape
    dt = float(np.nanmedian(np.diff(t_s)))
    lag_times, B = raised_cosine_basis(dt, lag_min_s, lag_max_s, n_basis)
    X, groups = lagged_design(beh, dt, lag_times, B)
    feature = feature or next(iter(beh))
    Y = zmip.reshape(T, -1).astype(float)
    pix_ok = np.isfinite(Y).mean(0) >= min_finite_frac
    Yf = Y[:, pix_ok]
    Yf = np.column_stack([fill_short_gaps(Yf[:, j], int(round(5.0 / dt))) for j in range(Yf.shape[1])]) if Yf.shape[1] else Yf
    row_ok = np.isfinite(X).all(1) & np.isfinite(Yf).all(1)
    Xo, Yo = X[row_ok], Yf[row_ok]
    pred, bid = blocked_cv(Xo, Yo, dt, alphas=alphas)

    def _r2(pred, Yo):
        best = None
        for ia in range(pred.shape[0]):
            ok = bid >= 0
            sse = np.nansum((Yo[ok] - pred[ia][ok]) ** 2, 0)
            sst = np.nansum((Yo[ok] - Yo[ok].mean(0)) ** 2, 0)
            r2 = 1 - sse / np.where(sst > 0, sst, np.nan)
            if best is None or np.nanmedian(r2) > np.nanmedian(best[1]):
                best = (ia, r2)
        return best

    ia, r2 = _r2(pred, Yo)
    rng = np.random.default_rng(seed)
    null = np.full((n_shuffle, Yo.shape[1]), np.nan)
    for i, s in enumerate(shift_idx(len(Yo), dt, n_shuffle, rng)):
        pn, _ = blocked_cv(np.roll(Xo, s, axis=0), Yo, dt, alphas=[alphas[ia]])
        null[i] = _r2(pn, Yo)[1]
    p = (1 + np.sum(null >= r2[None], 0)) / (1 + n_shuffle)
    sig = bh_fdr(p, q)
    coef, _ = ridge_coef(Xo, Yo, alphas[ia])                       # (n_cols, N)
    K = (coef[groups[feature], :].T @ B.T)                          # (N, L)
    amp = K[np.arange(K.shape[0]), np.nanargmax(np.abs(K), 1)]
    lagpk = lag_times[np.nanargmax(np.abs(K), 1)]

    def to_map(vec):
        img = np.full(H * W, np.nan)
        img[pix_ok] = vec
        return img.reshape(H, W)

    return dict(r2_map=to_map(r2), p_map=to_map(p), sig_map=to_map(sig.astype(float)), amp_map=to_map(amp),
                lag_map=to_map(np.where(sig, lagpk, np.nan)), r2=r2, null_r2=null, p=p, sig=sig, kernels=K,
                lag_times=lag_times, pix_ok=pix_ok, feature=feature, alpha=float(alphas[ia]), n_rows=int(row_ok.sum()))


def fig_pixel_ridge(out: dict, ref: np.ndarray = None, lag_lims=None, figsize=(16, 9)):
    """R² map, significant pixels (FDR), kernel peak weight and peak-lag maps, −log10 p, R² vs null histogram,
    kernels across pixels (the 8.4 figure of the legacy notebook)."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    r2_map, sig_map, amp_map, lag_map = out['r2_map'], out['sig_map'], out['amp_map'], out['lag_map']
    cm_r2 = plt.get_cmap('magma').copy(); cm_r2.set_bad('black')
    cm_div = plt.get_cmap('RdBu_r').copy(); cm_div.set_bad('black')
    cm_lag = plt.get_cmap('coolwarm').copy(); cm_lag.set_bad('black')
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    if ref is not None:
        ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
    ax.set_title('anatomy (static channel)'); ax.axis('off')
    ax = fig.add_subplot(gs[0, 1])
    v = np.nanpercentile(np.abs(r2_map[np.isfinite(r2_map)]), 99) if np.isfinite(r2_map).any() else 1e-3
    im = ax.imshow(np.ma.masked_invalid(r2_map), cmap=cm_r2, vmin=0, vmax=max(v, 1e-3))
    ax.set_title('CV R²  (behaviour → pixel ΔR/R₀)'); ax.axis('off'); plt.colorbar(im, ax=ax, fraction=0.046, label='R²')
    ax = fig.add_subplot(gs[0, 2])
    if ref is not None:
        ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
    ov = np.ma.masked_invalid(np.where(sig_map > 0, r2_map, np.nan))
    im = ax.imshow(ov, cmap=cm_r2, vmin=0, vmax=max(v, 1e-3), alpha=0.9)
    ax.contour(np.nan_to_num(sig_map), levels=[0.5], colors='#41AF5B', linewidths=1.0)
    ax.set_title('significant pixels only (FDR)'); ax.axis('off'); plt.colorbar(im, ax=ax, fraction=0.046, label='R²')
    ax = fig.add_subplot(gs[1, 0])
    va = np.nanpercentile(np.abs(amp_map[np.isfinite(amp_map)]), 98) if np.isfinite(amp_map).any() else 1.0
    im = ax.imshow(np.ma.masked_invalid(amp_map), cmap=cm_div, vmin=-va, vmax=va)
    ax.set_title(f"{out['feature']} kernel peak weight"); ax.axis('off'); plt.colorbar(im, ax=ax, fraction=0.046)
    ax = fig.add_subplot(gs[1, 1])
    lims = lag_lims or (out['lag_times'][0], out['lag_times'][-1])
    im = ax.imshow(np.ma.masked_invalid(lag_map), cmap=cm_lag, vmin=lims[0], vmax=lims[1])
    ax.set_title(f"{out['feature']} peak lag (s), significant pixels"); ax.axis('off'); plt.colorbar(im, ax=ax, fraction=0.046, label='lag (s)')
    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(np.ma.masked_invalid(-np.log10(out['p_map'])), cmap='viridis')
    ax.set_title('−log10 p (shift null)'); ax.axis('off'); plt.colorbar(im, ax=ax, fraction=0.046)
    ax = fig.add_subplot(gs[2, 0])
    ax.hist(out['r2'], bins=60, color='#41AF5B', alpha=0.85, label='observed')
    nl = out['null_r2'].ravel()
    ax.hist(nl[np.isfinite(nl)], bins=60, color='0.6', alpha=0.55, weights=np.full(np.isfinite(nl).sum(), 1 / out['null_r2'].shape[0]), label='shift null')
    ax.axvline(0, color='k', lw=0.8); ax.set_xlabel('CV R²'); ax.set_ylabel('pixels'); ax.legend(fontsize=8); ax.set_title('observed vs null R²')
    ax = fig.add_subplot(gs[2, 1])
    K, lt = out['kernels'], out['lag_times']
    top = np.argsort(np.nan_to_num(out['r2']))[::-1][:max(1, int(0.05 * len(out['r2'])))]
    ax.plot(lt, K[top].T, color='0.7', lw=0.5, alpha=0.5)
    ax.plot(lt, np.nanmean(K[top], 0), color='crimson', lw=2.5, label='top-5 % mean')
    ax.plot(lt, np.nanmean(K, 0), color='navy', lw=2, label='all pixels')
    ax.axhline(0, color='k', lw=0.7); ax.axvline(0, color='k', ls='--', lw=0.8)
    ax.set_xlabel('lag (s)  [+ = behaviour leads signal]'); ax.set_ylabel('weight'); ax.legend(fontsize=8); ax.set_title(f"{out['feature']} kernels across pixels")
    ax = fig.add_subplot(gs[2, 2])
    ax.axis('off')
    ax.text(0, 0.8, f"α = {out['alpha']:g}\nframes = {out['n_rows']}\nsignificant pixels = {int(out['sig'].sum())} / {out['sig'].size}", fontsize=10, va='top')
    fig.suptitle('pixelwise encoding model (z-MIP)', fontweight='bold')
    return fig
