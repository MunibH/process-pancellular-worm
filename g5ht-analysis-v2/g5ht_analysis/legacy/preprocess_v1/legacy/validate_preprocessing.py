# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/validate_preprocessing.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
# ==========================================================================
# validate_preprocessing.py
# Quantitative + qualitative comparison of masking / normalization / spatial-
# smoothing method variants (preprocess.py defaults vs preprocess_methods.py
# alternatives), to help pick a method combination before PCA/NMF/behavior
# analyses. Nothing here mutates the inputs; each compare_* fn returns a
# (pandas.DataFrame, matplotlib.figure.Figure) pair.
# ==========================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from legacy import preprocess as pp
import preprocess_methods as ppm


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def snr_baseline_vs_response(trace, baseline_idx, response_idx):
    """
    Ratio of response variance to baseline variance for a 1D trace (e.g. a
    population trace, or one voxel's time series). >1 means the "response"
    epoch has more spread than the quiescent baseline epoch.
    """
    base = trace[baseline_idx]
    resp = trace[response_idx]
    base_var = np.nanvar(base)
    resp_var = np.nanvar(resp)
    return float(resp_var / (base_var + 1e-12))


def spatial_smoothness(vol_zhw, valid_zhw):
    """
    Two smoothness numbers for a single (Z,H,W) frame restricted to valid_zhw:
      - grad_mag  : mean |gradient| magnitude (H,W) within the mask (lower = smoother)
      - autocorr1 : mean lag-1 spatial autocorrelation, H and W directions
                     averaged (higher = smoother)
    """
    vol = np.where(valid_zhw, vol_zhw, np.nan)

    gy, gx = np.gradient(vol, axis=(1, 2))
    grad_mag = np.nanmean(np.sqrt(gy**2 + gx**2))

    def lag1_corr(a, axis):
        a0 = np.take(a, range(a.shape[axis] - 1), axis=axis)
        a1 = np.take(a, range(1, a.shape[axis]), axis=axis)
        m = np.isfinite(a0) & np.isfinite(a1)
        if m.sum() < 2:
            return np.nan
        return float(np.corrcoef(a0[m], a1[m])[0, 1])

    autocorr1 = np.nanmean([lag1_corr(vol, 1), lag1_corr(vol, 2)])
    return float(grad_mag), float(autocorr1)


def _dice(a, b):
    inter = np.logical_and(a, b).sum()
    return 2 * inter / (a.sum() + b.sum() + 1e-12)


def mask_stability_over_time(data, mask2d, cfg, mask_fn, n_windows=3):
    """
    Recompute the valid mask (via mask_fn(mask2d, rfp_ref, cfg)) separately
    over n_windows disjoint time chunks; report pairwise Dice overlap. Low
    pairwise Dice means the mask is sensitive to which frames define the RFP
    reference (e.g. motion, photobleaching drift).
    """
    T = data.shape[0]
    edges = np.linspace(0, T, n_windows + 1).astype(int)
    masks = []
    for i in range(n_windows):
        sub_cfg = pp.PreprocConfig(**{**cfg.__dict__, 't_range': (edges[i], edges[i + 1])})
        arr = pp.load_crop(data, sub_cfg)
        rfp = arr[:, cfg.rfp_chan]
        rfp_ref = pp.reference_volume(rfp, method=cfg.ref_method)
        masks.append(np.asarray(mask_fn(mask2d, rfp_ref, cfg)))

    dice_scores = []
    for i in range(n_windows):
        for j in range(i + 1, n_windows):
            dice_scores.append(_dice(masks[i], masks[j]))
    return float(np.mean(dice_scores)), masks


_PARAM_TO_MASK_METHOD = {'rfp_thresh': 'fixed', 'gmm_prob_thresh': 'gmm'}


def mask_threshold_sensitivity(mask2d, rfp_ref, cfg, param_name, sweep):
    """
    Sweep one threshold-like knob (e.g. 'rfp_thresh' or 'gmm_prob_thresh') and
    report mask size (%) at each value, plus the local slope around the
    configured operating point (flatter = more robust choice of threshold).
    Forces cfg.mask_method to the method that actually uses param_name, so the
    sweep has an effect regardless of cfg's current mask_method.
    """
    forced_method = _PARAM_TO_MASK_METHOD.get(param_name, cfg.mask_method)
    sizes = []
    for val in sweep:
        sub_cfg = pp.PreprocConfig(**{**cfg.__dict__, param_name: val, 'mask_method': forced_method})
        valid = pp.build_valid_mask(mask2d, rfp_ref, sub_cfg)
        sizes.append(valid.mean())
    sizes = np.array(sizes)
    slope = np.gradient(sizes, sweep)
    return pd.DataFrame({param_name: sweep, 'pct_valid': sizes, 'slope': slope})


def plot_gmm_threshold_sweep(mask2d, rfp_ref, cfg, prob_sweep=None, z_slices=3, n_show=5):
    """
    Sweep cfg.gmm_prob_thresh, show (1) pct-valid vs threshold curve with the
    configured operating point marked, and (2) mask contour overlays at a few
    representative thresholds across z_slices Z planes -- pick the threshold
    just past where pct-valid stops falling steeply (the "knee").
    """
    if prob_sweep is None:
        prob_sweep = np.linspace(0.05, 0.95, 19)

    sens_df = mask_threshold_sensitivity(mask2d, rfp_ref, cfg, 'gmm_prob_thresh', prob_sweep)

    show_vals = np.linspace(prob_sweep.min(), prob_sweep.max(), n_show)
    Z = rfp_ref.shape[0]
    z_idx = np.linspace(0, Z - 1, min(z_slices, Z), dtype=int)
    vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])

    fig = plt.figure(figsize=(2.5 * n_show, 2.5 * (1 + len(z_idx))))
    gs = fig.add_gridspec(1 + len(z_idx), n_show, height_ratios=[1.2] + [1] * len(z_idx))

    ax_curve = fig.add_subplot(gs[0, :])
    ax_curve.plot(sens_df['gmm_prob_thresh'], sens_df['pct_valid'], '-o')
    ax_curve.axvline(cfg.gmm_prob_thresh, color='r', ls='--', label=f'current={cfg.gmm_prob_thresh}')
    ax_curve.set_xlabel('gmm_prob_thresh'); ax_curve.set_ylabel('pct valid'); ax_curve.legend()

    for j, val in enumerate(show_vals):
        sub_cfg = pp.PreprocConfig(**{**cfg.__dict__, 'gmm_prob_thresh': val, 'mask_method': 'gmm'})
        valid = pp.build_valid_mask(mask2d, rfp_ref, sub_cfg)
        for i, z in enumerate(z_idx):
            ax = fig.add_subplot(gs[i + 1, j])
            ax.imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
            ax.contour(valid[z], colors='lime', linewidths=1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f'{val:.2f}', fontsize=9)

    plt.tight_layout()
    return sens_df, fig


# --------------------------------------------------------------------------
# Comparisons
# --------------------------------------------------------------------------
def compare_masking_methods(data, mask2d, cfg, methods=('fixed', 'gmm', 'otsu', 'adaptive'),
                             z_slices=3):
    """Run each masking method, return (summary DataFrame, comparison figure)."""
    arr = pp.load_crop(data, cfg)
    rfp = arr[:, cfg.rfp_chan]
    rfp_ref = pp.reference_volume(rfp, method=cfg.ref_method)

    results = {}
    for m in methods:
        if m == 'fixed':
            sub_cfg = pp.PreprocConfig(**{**cfg.__dict__, 'mask_method': 'fixed'})
            valid = pp.build_valid_mask(mask2d, rfp_ref, sub_cfg)
            fn = lambda m2d, ref, c: pp.build_valid_mask(m2d, ref, pp.PreprocConfig(**{**c.__dict__, 'mask_method': 'fixed'}))
        elif m == 'gmm':
            sub_cfg = pp.PreprocConfig(**{**cfg.__dict__, 'mask_method': 'gmm'})
            valid = pp.build_valid_mask(mask2d, rfp_ref, sub_cfg)
            fn = lambda m2d, ref, c: pp.build_valid_mask(m2d, ref, pp.PreprocConfig(**{**c.__dict__, 'mask_method': 'gmm'}))
        elif m == 'otsu':
            valid = ppm.otsu_mask(mask2d, rfp_ref, cfg)
            fn = ppm.otsu_mask
        elif m == 'adaptive':
            valid = ppm.adaptive_local_mask(mask2d, rfp_ref, cfg)
            fn = ppm.adaptive_local_mask
        else:
            raise ValueError(f'unknown masking method {m!r}')

        stability, _ = mask_stability_over_time(data, mask2d, cfg, fn, n_windows=3)
        results[m] = {'valid': valid, 'pct_valid': float(valid.mean()), 'stability_dice': stability}

    ref_mask = results[methods[0]]['valid']
    df = pd.DataFrame({
        'method': methods,
        'pct_valid': [results[m]['pct_valid'] for m in methods],
        'stability_dice': [results[m]['stability_dice'] for m in methods],
        f'dice_vs_{methods[0]}': [_dice(results[m]['valid'], ref_mask) for m in methods],
    })

    Z = rfp_ref.shape[0]
    z_idx = np.linspace(0, Z - 1, min(z_slices, Z), dtype=int)
    fig, axes = plt.subplots(len(z_idx), len(methods), figsize=(3 * len(methods), 3 * len(z_idx)))
    axes = np.atleast_2d(axes)
    vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])
    for j, m in enumerate(methods):
        for i, z in enumerate(z_idx):
            ax = axes[i, j]
            ax.imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
            ax.contour(results[m]['valid'][z], colors='lime', linewidths=1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(m)
    plt.tight_layout()
    return df, fig


def compare_normalization_methods(gfp_b, rfp_b, cfg, methods=('dRR0', 'robust_zscore', 'rolling'),
                                   response_idx=None):
    """Run each normalization method on already-binned gfp/rfp, return (df, figure)."""
    ratio = pp.compute_ratio(gfp_b, rfp_b, cfg)
    base_idx = ppm._baseline_indices(ratio, cfg)
    if response_idx is None:
        response_idx = ~base_idx

    traces, snrs = {}, {}
    for m in methods:
        if m == 'dRR0':
            out = pp.compute_dRR0(ratio, cfg)
        elif m == 'robust_zscore':
            out = ppm.compute_robust_zscore(ratio, cfg) / 5
        elif m == 'rolling':
            out = ppm.compute_rolling_baseline_dRR0(ratio, cfg)
        else:
            raise ValueError(f'unknown normalization method {m!r}')
        trace = pp.population_trace(out)
        traces[m] = trace
        snrs[m] = snr_baseline_vs_response(trace, base_idx, response_idx)

    df = pd.DataFrame({'method': methods, 'snr_response_vs_baseline': [snrs[m] for m in methods]})

    fig, ax = plt.subplots(figsize=(10, 3))
    for m in methods:
        ax.plot(traces[m], label=m)
    ax.set_xlabel('frame'); ax.set_ylabel('population trace'); ax.legend()
    plt.tight_layout()
    return df, fig


def compare_smoothing_methods(gfp_b, rfp_b, valid_b, cfg, frame_idx=None, sigmas=(0.5, 1.0, 2.0), z_slice=None):
    """Compare block-binning (already applied to gfp_b/rfp_b) vs Gaussian smoothing at
    a few sigmas, on the dR/R0 output. Returns (df, figure)."""
    ratio = pp.compute_ratio(gfp_b, rfp_b, cfg)
    dRR0 = pp.compute_dRR0(ratio, cfg)
    z_slice = dRR0.shape[1] // 2 if z_slice is None else z_slice
    frame_idx = dRR0.shape[0] // 2 if frame_idx is None else frame_idx

    rows, frames = [], {}
    frames['binned'] = dRR0[frame_idx, z_slice]
    grad, ac = spatial_smoothness(dRR0[frame_idx], valid_b)
    rows.append({'method': 'binned', 'sigma': 0.0, 'grad_mag': grad, 'autocorr1': ac})

    for s in sigmas:
        smoothed = ppm.gaussian_smooth_spatial(dRR0, valid_b, sigma=(0, s, s))
        frames[f'gaussian_s{s}'] = smoothed[frame_idx, z_slice]
        grad, ac = spatial_smoothness(smoothed[frame_idx], valid_b)
        rows.append({'method': 'gaussian', 'sigma': s, 'grad_mag': grad, 'autocorr1': ac})

    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, len(frames), figsize=(3 * len(frames), 3))
    vmin, vmax = np.nanpercentile(list(frames.values())[0], [2, 98])
    for ax, (name, im) in zip(np.atleast_1d(axes), frames.items()):
        ax.imshow(im, vmin=vmin, vmax=vmax, cmap='coolwarm')
        ax.set_title(name, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    return df, fig


def run_validation_suite(data, mask2d, cfg, out_dir=None):
    """Run all three comparisons with sensible defaults; return dict of (df, fig) pairs.
    Optionally saves figures to out_dir."""
    import os

    results = {}
    results['masking'] = compare_masking_methods(data, mask2d, cfg)

    arr = pp.load_crop(data, cfg)
    gfp = pp.apply_valid_mask(arr[:, cfg.gfp_chan], pp.build_valid_mask(mask2d, pp.reference_volume(arr[:, cfg.rfp_chan], cfg.ref_method), cfg))
    rfp = pp.apply_valid_mask(arr[:, cfg.rfp_chan], pp.build_valid_mask(mask2d, pp.reference_volume(arr[:, cfg.rfp_chan], cfg.ref_method), cfg))
    gfp_b = pp.spatial_bin(gfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
    rfp_b = pp.spatial_bin(rfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
    valid_b = pp.spatial_bin(pp.build_valid_mask(mask2d, pp.reference_volume(arr[:, cfg.rfp_chan], cfg.ref_method), cfg)[None].astype(float),
                              cfg.bin_z, cfg.bin_h, cfg.bin_w)[0] > 0.5

    results['normalization'] = compare_normalization_methods(gfp_b, rfp_b, cfg)
    results['smoothing'] = compare_smoothing_methods(gfp_b, rfp_b, valid_b, cfg)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        for name, (df, fig) in results.items():
            fig.savefig(os.path.join(out_dir, f'{name}_comparison.png'), dpi=150)
            df.to_csv(os.path.join(out_dir, f'{name}_comparison.csv'), index=False)

    return results


def plot_full_qc(proc, rfp_ref=None, behavior_traces=None, n_z=4, frame_idx=None):
    """
    One-stop QC figure combining spatial and temporal views of a
    ProcessedRecording, to sanity-check a chosen preprocessing combo before
    PCA/NMF:
      - Row 1: RFP reference + mask contour, a few Z slices (anatomical QC)
      - Row 2: dRR0_filtered MIPs (Z, H, W projections) at one frame (spatial signal)
      - Row 3: population trace over time (temporal signal, global)
      - Row 4: space-time kymograph (mean over H, Z-MIP'd) -- reveals
               spatiotemporal structure / drift / motion artifact at a glance
      - optional extra rows: any 1D behavior_traces (dict name->array) aligned
        to the same time axis, for by-eye comparison against the pop. trace

    proc            : preprocess.ProcessedRecording
    rfp_ref         : optional (Z,H,W) RFP reference for the anatomical row
    behavior_traces : optional dict {name: (T,) array} plotted below the pop trace
    """
    dRR0 = proc.dRR0_filtered
    valid = proc.valid_mask
    T = dRR0.shape[0]
    frame_idx = T // 2 if frame_idx is None else frame_idx

    n_extra = len(behavior_traces) if behavior_traces else 0
    fig = plt.figure(figsize=(14, 3 + 3 + 2.5 + 2.5 + 2 * n_extra))
    gs = fig.add_gridspec(4 + n_extra, max(n_z, 3), height_ratios=[1, 1, 0.8, 1.2] + [0.8] * n_extra)

    # Row 1: anatomical QC
    if rfp_ref is not None:
        Z = rfp_ref.shape[0]
        z_idx = np.linspace(0, Z - 1, min(n_z, Z), dtype=int)
        vmin, vmax = np.nanpercentile(rfp_ref, [5, 99])
        for i, z in enumerate(z_idx):
            ax = fig.add_subplot(gs[0, i])
            ax.imshow(rfp_ref[z], vmin=vmin, vmax=vmax, cmap='gray')
            ax.contour(valid[min(z, valid.shape[0] - 1)], colors='lime', linewidths=1)
            ax.set_title(f'RFP+mask Z={z}', fontsize=8); ax.set_xticks([]); ax.set_yticks([])

    # Row 2: dRR0 spatial MIPs at one frame
    mipz, miph, mipw = pp.masked_mip(dRR0[frame_idx], valid)
    vmin2, vmax2 = np.nanpercentile(dRR0[frame_idx], [2, 98])
    for i, (name, im) in enumerate(zip(['MIP-Z', 'MIP-H', 'MIP-W'], [mipz, miph, mipw])):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(im, cmap='coolwarm', vmin=vmin2, vmax=vmax2)
        ax.set_title(f'{name} @ t={frame_idx}', fontsize=8); ax.set_xticks([]); ax.set_yticks([])

    # Row 3: population trace
    ax_pop = fig.add_subplot(gs[2, :])
    pop = pp.population_trace(dRR0)
    ax_pop.plot(pop, lw=1)
    ax_pop.axvline(frame_idx, color='r', ls='--', lw=1)
    ax_pop.set_ylabel('pop dR/R0'); ax_pop.set_xlabel('frame')

    # Row 4: space-time kymograph (Z-MIP, then collapse H, keep W vs time)
    zmip = np.nanmax(np.where(valid[None], dRR0, np.nan), axis=1)     # (T, H, W)
    kymo = np.nanmean(zmip, axis=1)                                    # (T, W)
    ax_kymo = fig.add_subplot(gs[3, :])
    im = ax_kymo.imshow(kymo.T, aspect='auto', cmap='plasma',
                         vmin=np.nanpercentile(kymo, 2), vmax=np.nanpercentile(kymo, 98))
    ax_kymo.set_xlabel('frame'); ax_kymo.set_ylabel('W position')
    fig.colorbar(im, ax=ax_kymo, label='dR/R0', fraction=0.02)

    # optional behavior rows, aligned by frame index
    if behavior_traces:
        for k, (name, trace) in enumerate(behavior_traces.items()):
            ax = fig.add_subplot(gs[4 + k, :], sharex=ax_pop)
            ax.plot(trace, lw=1, color='darkorange')
            ax.set_ylabel(name)

    plt.tight_layout()
    return fig
