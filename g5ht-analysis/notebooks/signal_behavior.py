"""Global 5-HT signal vs locomotion: phase plane, cycle phase, event-triggered averages, lagged correlations
(used by ``preprocess_validation.ipynb``, section 3b).

Question: is locomotion locked to the slow oscillation of the global signal S(t)? The observation on worm001 is
that the worm is still at the peaks of S, reverses while S decays, and moves forward around the trough and into the
rise. Everything here works on the per-volume traces (``Session.traces()``), so it is cheap.

    from signal_behavior import prepare, overview, phase_plane, cycle_tuning, event_triggered, lag_correlations
    D = prepare(S.traces(), t_enc=S.t_s[S.enc])      # smoothed S, dS/dt, cycle phase, forward/pause/reverse states
    overview(D); phase_plane(D); cycle_tuning(D); event_triggered(D); lag_correlations(D)

Notes
- Velocity is |speed| signed by the NIR reversal mask, so its sign is meaningless when the worm is still (on food
  about half of the post-encounter volumes have speed < 2 µm/s). The analyses therefore use three states:
  forward (velocity > ``v_thresh``), reverse (velocity < −``v_thresh``) and pause (|velocity| ≤ ``v_thresh``).
- dS/dt is a Savitzky–Golay derivative (``smooth_s`` window); the raw ``np.gradient`` of S is dominated by noise.
  NaN gaps (bad frames) up to ``max_gap_s`` are interpolated; longer gaps split the recording into segments that
  are smoothed and filtered separately.
- Cycle phase: Hilbert phase of S band-passed to ``band_s`` (periods in seconds). Phase 0 = peak, π/2 = decay,
  ±π = trough, −π/2 = rise, so time runs peak → decay → trough → rise → peak as the phase increases.
- Significance: the behaviour trace is circularly shifted against S (shift ≥ ``min_shift_s``) to build a null that
  keeps both autocorrelations. With ~6 cycles per recording, treat p-values as descriptive, not conclusive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATE_NAMES = {1: 'forward', 0: 'pause', -1: 'reverse'}
STATE_COLORS = {'forward': '#2c7bb6', 'pause': '#999999', 'reverse': '#d7191c'}
SPEED_COLOR = '#1b9e77'
PHASE_TICKS = ([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ['trough', 'rise', 'peak', 'decay', 'trough'])


# ----------------------------------------------------------------------------- preparation
def _segments(ok: np.ndarray, min_len: int):
    """(start, stop) of runs of True at least ``min_len`` long."""
    d = np.diff(np.r_[0, ok.astype(int), 0])
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_len]


def _fill_short_gaps(y: np.ndarray, max_gap: int) -> np.ndarray:
    y = y.astype(float).copy()
    bad = ~np.isfinite(y)
    for a, b in _segments(bad, 1):
        if b - a <= max_gap and a > 0 and b < y.size:
            y[a:b] = np.interp(np.arange(a, b), [a - 1, b], [y[a - 1], y[b]])
    return y


def _savgol(y: np.ndarray, win: int, dt: float, deriv: int = 0) -> np.ndarray:
    from scipy.signal import savgol_filter
    out = np.full(y.size, np.nan)
    win = max(5, win | 1)
    for a, b in _segments(np.isfinite(y), win):
        out[a:b] = savgol_filter(y[a:b], win, 2, deriv=deriv, delta=dt)
    return out


def _band_phase(y: np.ndarray, dt: float, band_s: tuple, min_len: int):
    """Hilbert phase and amplitude of ``y`` band-passed to periods ``band_s`` (s), per finite segment."""
    from scipy.signal import butter, hilbert, sosfiltfilt
    lo_s, hi_s = sorted(band_s)
    sos = butter(2, [1.0 / hi_s, 1.0 / lo_s], btype='band', fs=1.0 / dt, output='sos')
    bp, ph, amp = (np.full(y.size, np.nan) for _ in range(3))
    for a, b in _segments(np.isfinite(y), min_len):
        f = sosfiltfilt(sos, y[a:b] - np.mean(y[a:b]))
        h = hilbert(f)
        bp[a:b], ph[a:b], amp[a:b] = f, np.angle(h), np.abs(h)
    return bp, ph, amp


def prepare(tr: pd.DataFrame, t_enc: float | None = None, signal: str = 'global_zmip', window: str = 'post',
            t_skip_s: float = 30.0, smooth_s: float = 8.0, vel_smooth_s: float = 3.0, v_thresh: float = 0.005,
            max_gap_s: float = 5.0, band_s: tuple = (40.0, 250.0)) -> pd.DataFrame:
    """Per-volume table for the coupling analyses.

    ``signal``: a column of ``tr`` (``global_zmip`` | ``population_dRR0`` | ...). ``window``: 'post' (from
    encounter + ``t_skip_s``, skipping the step response at the encounter), 'pre' or 'all'. Smoothing and the
    band-pass run on the whole recording before the window is cut, so edges inside the window are clean.
    Columns: t (s from encounter), S, S_s (smoothed), dS (smoothed dS/dt, per s), S_bp (band-passed),
    phase (rad, 0 = peak), amp, cycle (index, increments at each trough), velocity, vel_s (smoothed), speed,
    state (+1 forward, 0 pause, −1 reverse), is_forward / is_pause / is_reverse."""
    if t_enc is not None and not np.isfinite(t_enc):
        t_enc = None
    if t_enc is None and window != 'all':
        print(f"[prepare] no encounter time: window='{window}' ignored, using the whole recording")
    t_abs = tr['t_s'].to_numpy(float)
    dt = float(np.nanmedian(np.diff(t_abs)))
    t0 = t_enc if t_enc is not None else 0.0
    t = t_abs - t0
    S = tr[signal].to_numpy(float)
    Sf = _fill_short_gaps(S, int(round(max_gap_s / dt)))
    win = int(round(smooth_s / dt))
    S_s = _savgol(Sf, win, dt)
    dS = _savgol(Sf, win, dt, deriv=1)
    bp, ph, amp = _band_phase(Sf, dt, band_s, min_len=int(round(max(band_s) / dt / 2)))
    vel = tr['velocity'].to_numpy(float)
    speed = tr['speed'].to_numpy(float) if 'speed' in tr else np.abs(vel)
    state = np.where(vel > v_thresh, 1, np.where(vel < -v_thresh, -1, 0)).astype(float)
    state[~np.isfinite(vel)] = np.nan
    D = pd.DataFrame({'t': t, 'S': S, 'S_s': S_s, 'dS': dS, 'S_bp': bp, 'phase': ph, 'amp': amp,
                      'velocity': vel, 'vel_s': _savgol(_fill_short_gaps(vel, 3), int(round(vel_smooth_s / dt)), dt),
                      'speed': speed, 'state': state})
    for k, name in STATE_NAMES.items():
        D[f'is_{name}'] = np.where(np.isfinite(state), (state == k).astype(float), np.nan)
    if window == 'post' and t_enc is not None:
        D = D[D.t >= t_skip_s]
    elif window == 'pre' and t_enc is not None:
        D = D[D.t < 0]
    D = D.reset_index(drop=True)
    ph = D.phase.to_numpy()
    with np.errstate(invalid='ignore'):
        wrap = np.r_[False, (ph[:-1] > np.pi / 2) & (ph[1:] < -np.pi / 2)]       # phase passes ±π = a trough
    D['cycle'] = np.cumsum(wrap | np.r_[False, np.isnan(ph[:-1]) & np.isfinite(ph[1:])])
    D.attrs.update(dict(signal=signal, window=window, dt=dt, v_thresh=v_thresh, smooth_s=smooth_s, band_s=band_s,
                        t_enc=t_enc))
    return D


# ----------------------------------------------------------------------------- statistics
def _circ_shifts(n: int, dt: float, n_shuffle: int, min_shift_s: float, rng) -> np.ndarray:
    m = int(round(min_shift_s / dt))
    if n <= 2 * m:
        m = n // 4
    return rng.integers(m, n - m, size=n_shuffle)


def phase_modulation(phase: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """First circular harmonic of ``y`` against ``phase``: (depth, preferred phase). depth = 2|mean((y − ȳ)e^{iφ})|,
    i.e. the peak-to-mean amplitude of the best-fitting cosine; preferred phase = where y is highest."""
    ok = np.isfinite(phase) & np.isfinite(y)
    if ok.sum() < 10:
        return np.nan, np.nan
    z = np.mean((y[ok] - y[ok].mean()) * np.exp(1j * phase[ok]))
    return 2 * np.abs(z), float(np.angle(z))


def phase_tuning_stats(D: pd.DataFrame, cols=('vel_s', 'speed', 'is_forward', 'is_pause', 'is_reverse', 'dS'),
                       n_shuffle: int = 1000, min_shift_s: float = 60.0, seed: int = 0) -> pd.DataFrame:
    """Phase locking of each behaviour column to the S cycle, against a circular-shift null."""
    rng = np.random.default_rng(seed)
    ph = D.phase.to_numpy()
    shifts = _circ_shifts(len(D), D.attrs['dt'], n_shuffle, min_shift_s, rng)
    rows = []
    for c in cols:
        y = D[c].to_numpy(float)
        depth, pref = phase_modulation(ph, y)
        null = np.array([phase_modulation(ph, np.roll(y, s))[0] for s in shifts])
        rows.append({'behaviour': c, 'depth': depth, 'preferred_phase_deg': np.degrees(pref),
                     'preferred_phase': _phase_name(pref), 'null_95': np.nanpercentile(null, 95),
                     'p_shift': (1 + np.sum(null >= depth)) / (1 + null.size)})
    return pd.DataFrame(rows).set_index('behaviour')


def _phase_name(p: float) -> str:
    if not np.isfinite(p):
        return ''
    names = ['peak', 'early decay', 'decay', 'late decay', 'trough', 'early rise', 'rise', 'late rise']
    k = int(np.round(((p + 2 * np.pi) % (2 * np.pi)) / (np.pi / 4))) % 8
    return names[k]


def lagged_corr(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """Pearson r of x(t) with y(t + lag) for lag in [−max_lag, max_lag] (positive lag: y follows x)."""
    out = np.full(2 * max_lag + 1, np.nan)
    for i, L in enumerate(range(-max_lag, max_lag + 1)):
        a, b = (x[:x.size - L], y[L:]) if L >= 0 else (x[-L:], y[:y.size + L])
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 20:
            out[i] = np.corrcoef(a[ok], b[ok])[0, 1]
    return out


def regression_table(D: pd.DataFrame, targets=('vel_s', 'speed', 'is_forward', 'is_reverse', 'is_pause'),
                     lag_s: float = 0.0) -> pd.DataFrame:
    """How much of each behaviour does S, dS/dt or both explain (OLS R², z-scored predictors; behaviour taken
    ``lag_s`` after the signal). Standardised betas show the sign: a positive dS beta = more of it while S rises."""
    L = int(round(lag_s / D.attrs['dt']))
    rows = []
    for tcol in targets:
        y = D[tcol].shift(-L).to_numpy(float)
        X = D[['S_s', 'dS']].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        Xz = (X[ok] - X[ok].mean(0)) / X[ok].std(0)
        yy = y[ok]
        r = {'behaviour': tcol, 'n': int(ok.sum())}
        for name, idx in (('S', [0]), ('dS', [1]), ('S+dS', [0, 1])):
            A = np.c_[np.ones(ok.sum()), Xz[:, idx]]
            beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
            r[f'R2_{name}'] = 1 - np.sum((yy - A @ beta) ** 2) / np.sum((yy - yy.mean()) ** 2)
            if name == 'S+dS':
                r['beta_S'], r['beta_dS'] = beta[1] / yy.std(), beta[2] / yy.std()
        rows.append(r)
    return pd.DataFrame(rows).set_index('behaviour')


def find_events(D: pd.DataFrame, prominence_sd: float = 0.5, min_sep_s: float = 10.0):
    """Peaks and troughs of the smoothed signal: (peak indices, trough indices) into D."""
    from scipy.signal import find_peaks
    y = D.S_s.to_numpy(float)
    yf = np.where(np.isfinite(y), y, np.nanmedian(y))
    kw = dict(prominence=prominence_sd * np.nanstd(y), distance=max(1, int(round(min_sep_s / D.attrs['dt']))))
    pk, _ = find_peaks(yf, **kw)
    tr, _ = find_peaks(-yf, **kw)
    keep = lambda ix: ix[np.isfinite(y[ix])]                       # noqa: E731
    return keep(pk), keep(tr)


# ----------------------------------------------------------------------------- plots
def _title(D, what):
    a = D.attrs
    return (f"{what}   [{a['signal']}, window={a['window']}, smooth={a['smooth_s']:g}s, "
            f"|v|≤{a['v_thresh'] * 1000:g} µm/s = pause]")


def _state_raster(ax, D):
    for k, name in STATE_NAMES.items():
        m = (D.state == k).to_numpy()
        ax.fill_between(D.t, 0, 1, where=m, color=STATE_COLORS[name], lw=0, step='mid', label=name)
    ax.set_yticks([])
    ax.set_ylim(0, 1)


def overview(D: pd.DataFrame, figsize=(14, 7)):
    """S with peaks/troughs, dS/dt, smoothed velocity and the forward/pause/reverse raster on one time axis."""
    import matplotlib.pyplot as plt
    pk, trg = find_events(D)
    fig, ax = plt.subplots(4, 1, figsize=figsize, sharex=True, gridspec_kw={'height_ratios': [2, 1.2, 1.2, 0.4]})
    ax[0].plot(D.t, D.S, c='#41AF5B', lw=0.6, alpha=0.5)
    ax[0].plot(D.t, D.S_s, c='#1b7837', lw=1.6, label='S (smoothed)')
    ax[0].plot(D.t.iloc[pk], D.S_s.iloc[pk], 'v', c='k', label='peaks')
    ax[0].plot(D.t.iloc[trg], D.S_s.iloc[trg], '^', c='0.5', label='troughs')
    ax[0].set_ylabel('S (ΔR/R)')
    ax[0].legend(fontsize=8, loc='upper right', ncol=3)
    ax[1].plot(D.t, D.dS, c='purple', lw=1)
    ax[1].axhline(0, c='gray', lw=0.5)
    ax[1].set_ylabel('dS/dt (1/s)')
    ax[2].plot(D.t, D.velocity, c='0.7', lw=0.5)
    ax[2].plot(D.t, D.vel_s, c='k', lw=1)
    ax[2].axhline(0, c='gray', lw=0.5)
    for s in (-1, 1):
        ax[2].axhline(s * D.attrs['v_thresh'], c='gray', lw=0.5, ls=':')
    ax[2].set_ylabel('velocity (mm/s)')
    _state_raster(ax[3], D)
    ax[3].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.5))
    for a in ax[:3]:
        for i in pk:
            a.axvline(D.t.iloc[i], c='k', lw=0.5, alpha=0.3)
        for i in trg:
            a.axvline(D.t.iloc[i], c='0.5', lw=0.5, ls='--', alpha=0.3)
    ax[-1].set_xlabel('time from encounter (s)' if D.attrs['t_enc'] is not None else 'time (s)')
    fig.suptitle(_title(D, 'signal, derivative and locomotion'), fontsize=10)
    fig.tight_layout()
    return fig


def phase_plane(D: pd.DataFrame, nbins: int = 12, min_count: int = 5, figsize=(16, 8.5)):
    """The (S, dS/dt) phase plane. Top-left: the trajectory coloured by smoothed velocity (arrows show direction of
    time: clockwise loops = S peaks before dS crosses zero downward). Other panels: per-bin mean velocity, mean
    speed and the fraction of volumes forward / pause / reverse (bins with < ``min_count`` volumes blank)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import TwoSlopeNorm
    x, y = D.S_s.to_numpy(float), D.dS.to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    xe = np.linspace(*np.nanpercentile(x, [1, 99]), nbins + 1)
    ye_m = np.nanpercentile(np.abs(y), 99)
    ye = np.linspace(-ye_m, ye_m, nbins + 1)
    vmax = np.nanpercentile(np.abs(D.vel_s), 98)
    vnorm = TwoSlopeNorm(0, -vmax, vmax)

    fig, axes = plt.subplots(2, 3, figsize=figsize)
    ax = axes[0, 0]
    pts = np.c_[x, y]
    seg = np.stack([pts[:-1], pts[1:]], 1)
    good = ok[:-1] & ok[1:]
    lc = LineCollection(seg[good], cmap='coolwarm', norm=vnorm, lw=1.6)
    lc.set_array(D.vel_s.to_numpy(float)[:-1][good])
    ax.add_collection(lc)
    step = max(1, int(round(10 / D.attrs['dt'])))
    for i in range(0, len(D) - 1, step):
        if good[i]:
            ax.annotate('', xy=pts[i + 1], xytext=pts[i], arrowprops=dict(arrowstyle='->', color='k', lw=0.6))
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(ye[0], ye[-1])
    fig.colorbar(lc, ax=ax, label='velocity (mm/s, smoothed)')
    ax.set_title('trajectory (arrows every 10 s)', fontsize=9)

    def binned(ax, v, title, cmap, norm=None, vmin=None, vmax=None, label=''):
        v = np.asarray(v, float)
        m = ok & np.isfinite(v)
        cnt, _, _ = np.histogram2d(x[m], y[m], [xe, ye])
        tot, _, _ = np.histogram2d(x[m], y[m], [xe, ye], weights=v[m])
        with np.errstate(all='ignore'):
            mean = np.where(cnt >= min_count, tot / cnt, np.nan)
        im = ax.pcolormesh(xe, ye, mean.T, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, shading='flat')
        fig.colorbar(im, ax=ax, label=label)
        ax.plot(x, y, c='k', lw=0.3, alpha=0.25)
        ax.set_title(title, fontsize=9)

    binned(axes[0, 1], D.vel_s, 'mean velocity', 'coolwarm', norm=vnorm, label='mm/s')
    binned(axes[0, 2], D.speed, 'mean speed', 'viridis', vmin=0, label='mm/s')
    binned(axes[1, 0], D.is_forward, 'P(forward)', 'Blues', vmin=0, vmax=1)
    binned(axes[1, 1], D.is_pause, 'P(pause)', 'Greys', vmin=0, vmax=1)
    binned(axes[1, 2], D.is_reverse, 'P(reverse)', 'Reds', vmin=0, vmax=1)
    for a in axes.ravel():
        a.axhline(0, c='k', lw=0.6, ls='--')
        a.set_xlabel('S (smoothed)')
        a.set_ylabel('dS/dt (1/s)')
    fig.suptitle(_title(D, 'phase plane (S, dS/dt)  —  upper half = rising, lower half = decaying'), fontsize=10)
    fig.tight_layout()
    return fig


def cycle_tuning(D: pd.DataFrame, nbins: int = 16, n_shuffle: int = 1000, figsize=(15, 7.5)):
    """Behaviour as a function of S's cycle phase (0 = peak, π/2 = decay, ±π = trough, −π/2 = rise): mean ± SEM
    across cycles (each cycle averaged first, so a long cycle does not dominate) for velocity, speed and the
    three state fractions; S and dS/dt on the same axis for reference; a polar plot of the preferred phase of each
    behaviour. Returns (fig, stats) with ``phase_tuning_stats``."""
    import matplotlib.pyplot as plt
    edges = np.linspace(-np.pi, np.pi, nbins + 1)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    b = np.digitize(D.phase, edges) - 1

    def per_cycle(col):
        tab = pd.DataFrame({'c': D.cycle, 'b': b, 'v': D[col]}).dropna()
        tab = tab[(tab.b >= 0) & (tab.b < nbins)]
        m = tab.groupby(['c', 'b']).v.mean().unstack().reindex(columns=range(nbins))
        return m.mean().to_numpy(), m.sem().to_numpy(), m

    stats = phase_tuning_stats(D, n_shuffle=n_shuffle)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3)
    panels = [('S_bp', 'S (band-passed)', 'g'), ('dS', 'dS/dt (1/s)', 'purple'),
              ('vel_s', 'velocity (mm/s)', 'k'), ('speed', 'speed (mm/s)', SPEED_COLOR)]
    for i, (col, lab, c) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        mu, se, m = per_cycle(col)
        for _, row in m.iterrows():
            ax.plot(ctr, row.to_numpy(), c=c, lw=0.5, alpha=0.25)
        ax.fill_between(ctr, mu - se, mu + se, color=c, alpha=0.25, lw=0)
        ax.plot(ctr, mu, c=c, lw=2)
        if col in ('vel_s', 'dS'):
            ax.axhline(0, c='gray', lw=0.5)
        ax.set_ylabel(lab)
        ax.set_xticks(*PHASE_TICKS)
        if col in stats.index:
            s = stats.loc[col]
            ax.set_title(f"modulation {s.depth:.3g} (null95 {s.null_95:.3g}, p={s.p_shift:.3f}), "
                         f"max at {s.preferred_phase}", fontsize=8)
    ax = fig.add_subplot(gs[0, 2])
    for name in STATE_NAMES.values():
        mu, se, _ = per_cycle(f'is_{name}')
        ax.fill_between(ctr, mu - se, mu + se, color=STATE_COLORS[name], alpha=0.2, lw=0)
        s = stats.loc[f'is_{name}']
        ax.plot(ctr, mu, c=STATE_COLORS[name], lw=2, label=f'{name} (p={s.p_shift:.3f})')
    ax.set_ylim(0, 1)
    ax.set_ylabel('probability')
    ax.set_xticks(*PHASE_TICKS)
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2], projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)                       # clockwise: peak (top) → decay (right) → trough → rise
    # cols = {'vel_s': 'k', 'speed': SPEED_COLOR, 'is_forward': STATE_COLORS['forward'],
    #         'is_pause': STATE_COLORS['pause'], 'is_reverse': STATE_COLORS['reverse']}
    cols = {'is_forward': STATE_COLORS['forward'],
            'is_pause': STATE_COLORS['pause'], 'is_reverse': STATE_COLORS['reverse']}
    rmax = 1.0
    for col, c in cols.items():
        s = stats.loc[col]
        r = s.depth / s.null_95 if s.null_95 > 0 else np.nan        # in units of the null's 95th percentile
        if not np.isfinite(r):
            continue
        rmax = max(rmax, r)
        ax.annotate('', xy=(np.radians(s.preferred_phase_deg), r), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', color=c, lw=2))
        ax.text(np.radians(s.preferred_phase_deg), r * 1.12, col.replace('is_', '').replace('vel_s', 'velocity'),
                color=c, fontsize=8, ha='center', va='center')
    ax.set_rlim(0, rmax * 1.3)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(th, np.ones_like(th), c='gray', ls='--', lw=0.8)
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(['peak', 'decay', 'trough', 'rise'])
    ax.set_rlabel_position(180)
    ax.set_title('preferred phase (radius = depth / null 95%;\noutside dashed circle = p<0.05)', fontsize=8)
    n_cyc = D.cycle.nunique()
    fig.suptitle(_title(D, f'behaviour vs cycle phase of S ({n_cyc} cycles, band {D.attrs["band_s"]} s)'),
                 fontsize=10)
    fig.tight_layout()
    return fig, stats


# ----------------------------------------------------------------------------- pooled over worms
def _cycle_table(D: pd.DataFrame, col: str, nbins: int) -> pd.DataFrame:
    """cycles × phase bins: the mean of ``col`` per cycle and bin."""
    edges = np.linspace(-np.pi, np.pi, nbins + 1)
    b = np.digitize(D.phase, edges) - 1
    tab = pd.DataFrame({'c': D.cycle, 'b': b, 'v': D[col]}).dropna()
    tab = tab[(tab.b >= 0) & (tab.b < nbins)]
    return tab.groupby(['c', 'b']).v.mean().unstack().reindex(columns=range(nbins))


def phase_tuning_stats_pooled(Ds: dict, cols=('vel_s', 'speed', 'is_forward', 'is_pause', 'is_reverse', 'dS'),
                              n_shuffle: int = 1000, min_shift_s: float = 60.0, seed: int = 0) -> pd.DataFrame:
    """``phase_tuning_stats`` on all worms concatenated. Null: each worm's behaviour trace is circularly shifted
    against its own S independently, then the pooled modulation is recomputed."""
    rng = np.random.default_rng(seed)
    ph = np.concatenate([D.phase.to_numpy() for D in Ds.values()])
    shifts = {k: _circ_shifts(len(D), D.attrs['dt'], n_shuffle, min_shift_s, rng) for k, D in Ds.items()}
    rows = []
    for c in cols:
        ys = {k: D[c].to_numpy(float) for k, D in Ds.items()}
        depth, pref = phase_modulation(ph, np.concatenate(list(ys.values())))
        null = np.array([phase_modulation(ph, np.concatenate([np.roll(ys[k], shifts[k][i]) for k in Ds]))[0]
                         for i in range(n_shuffle)])
        rows.append({'behaviour': c, 'depth': depth, 'preferred_phase_deg': np.degrees(pref),
                     'preferred_phase': _phase_name(pref), 'null_95': np.nanpercentile(null, 95),
                     'p_shift': (1 + np.sum(null >= depth)) / (1 + null.size)})
    return pd.DataFrame(rows).set_index('behaviour')


def cycle_tuning_pooled(Ds: dict, nbins: int = 16, n_shuffle: int = 1000, figsize=(15, 7.5)):
    """``cycle_tuning`` pooled over worms. ``Ds``: {name: prepare(...) table}. Thin coloured lines = each worm's mean
    over its cycles; thick black = pooled mean ± SEM over all cycles of all worms (each cycle weighted equally).
    S is band-passed and z-scored per worm, since the ΔR/R scale differs between worms. Stats from
    ``phase_tuning_stats_pooled``; per-worm stats from ``phase_tuning_stats``. Returns (fig, pooled stats,
    per-worm stats)."""
    import matplotlib.pyplot as plt
    edges = np.linspace(-np.pi, np.pi, nbins + 1)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    Ds = {k: D.assign(S_bpz=D.S_bp / np.nanstd(D.S_bp)) for k, D in Ds.items()}
    wcol = dict(zip(Ds, plt.get_cmap('tab10').colors))

    def pooled(col):
        tabs = {k: _cycle_table(D, col, nbins) for k, D in Ds.items()}
        m = pd.concat(tabs.values(), ignore_index=True)
        return m.mean().to_numpy(), m.sem().to_numpy(), {k: t.mean().to_numpy() for k, t in tabs.items()}

    stats = phase_tuning_stats_pooled(Ds, n_shuffle=n_shuffle)
    per_worm = pd.concat({k: phase_tuning_stats(D, n_shuffle=n_shuffle) for k, D in Ds.items()}, names=['worm'])
    n_cyc = {k: D.cycle.nunique() for k, D in Ds.items()}
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3)
    panels = [('S_bpz', 'S band-passed (z)'), ('dS', 'dS/dt (1/s)'), ('vel_s', 'velocity (mm/s)'),
              ('speed', 'speed (mm/s)')]
    for i, (col, lab) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        mu, se, worms = pooled(col)
        for k, y in worms.items():
            ax.plot(ctr, y, c=wcol[k], lw=1, alpha=0.8, label=f'{k} ({n_cyc[k]} cyc)')
        ax.fill_between(ctr, mu - se, mu + se, color='k', alpha=0.15, lw=0)
        ax.plot(ctr, mu, c='k', lw=2.2, label='pooled')
        if col in ('vel_s', 'dS'):
            ax.axhline(0, c='gray', lw=0.5)
        ax.set_ylabel(lab)
        ax.set_xticks(*PHASE_TICKS)
        # if i == 0:
        #     ax.legend(fontsize=7)
        if col in stats.index:
            s = stats.loc[col]
            ax.set_title(f"pooled modulation {s.depth:.3g} (null95 {s.null_95:.3g}, p={s.p_shift:.3f}), "
                         f"max at {s.preferred_phase}", fontsize=8)
    ax = fig.add_subplot(gs[0, 2])
    for name in STATE_NAMES.values():
        mu, se, worms = pooled(f'is_{name}')
        # for y in worms.values():
        #     ax.plot(ctr, y, c=STATE_COLORS[name], lw=0.7, alpha=0.4)
        ax.fill_between(ctr, mu - se, mu + se, color=STATE_COLORS[name], alpha=0.2, lw=0)
        ax.plot(ctr, mu, c=STATE_COLORS[name], lw=2.2, label=f'{name} (p={stats.loc[f"is_{name}"].p_shift:.3f})')
    ax.set_ylim(0, 1)
    ax.set_ylabel('probability')
    ax.set_xticks(*PHASE_TICKS)
    # ax.legend(fontsize=8)
    ax.set_title('thin = single worms, thick = pooled', fontsize=8)
    ax = fig.add_subplot(gs[1, 2], projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    rmax = 1.0
    for col in ('is_forward', 'is_pause', 'is_reverse'):
        c = STATE_COLORS[col[3:]]
        for k in Ds:                                   # single worms: thin arrows
            s = per_worm.loc[(k, col)]
            r = s.depth / s.null_95 if s.null_95 > 0 else np.nan
            if np.isfinite(r):
                rmax = max(rmax, r)
                ax.annotate('', xy=(np.radians(s.preferred_phase_deg), r), xytext=(0, 0),
                            arrowprops=dict(arrowstyle='->', color=c, lw=0.8, alpha=0.5))
        s = stats.loc[col]
        r = s.depth / s.null_95 if s.null_95 > 0 else np.nan
        if np.isfinite(r):
            rmax = max(rmax, r)
            ax.annotate('', xy=(np.radians(s.preferred_phase_deg), r), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', color=c, lw=2.5))
            ax.text(np.radians(s.preferred_phase_deg), r * 1.12, col[3:], color=c, fontsize=8, ha='center',
                    va='center')
    ax.set_rlim(0, rmax * 1.3)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(th, np.ones_like(th), c='gray', ls='--', lw=0.8)
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(['peak', 'decay', 'trough', 'rise'])
    ax.set_rlabel_position(180)
    ax.set_title('preferred phase, thick = pooled, thin = worms\n(radius = depth / null 95%)', fontsize=8)
    D0 = next(iter(Ds.values()))
    fig.suptitle(_title(D0, f'behaviour vs cycle phase of S, pooled over {len(Ds)} worms '
                            f'({sum(n_cyc.values())} cycles)'), fontsize=10)
    fig.tight_layout()
    return fig, stats, per_worm


def event_triggered(D: pd.DataFrame, half_s: float = 60.0, state_smooth_s: float = 5.0, figsize=(14, 7.5),
                    **event_kw):
    """Peak- and trough-triggered averages (± ``half_s``) of S, dS/dt, velocity and the state fractions (state
    fractions smoothed over ``state_smooth_s``), with each event as a row of the velocity heatmap so single cycles
    are visible. ``event_kw`` go to ``find_events`` (``prominence_sd``, ``min_sep_s``)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    pk, trg = find_events(D, **event_kw)
    dt = D.attrs['dt']
    h = int(round(half_s / dt))
    lags = np.arange(-h, h + 1) * dt

    def stack(idx, col):
        y = D[col].to_numpy(float)
        out = np.full((len(idx), lags.size), np.nan)
        for r, i in enumerate(idx):
            a, b = max(0, i - h), min(y.size, i + h + 1)
            out[r, a - (i - h):b - (i - h)] = y[a:b]
        return out

    vmax = np.nanpercentile(np.abs(D.vel_s), 98)
    fig, axes = plt.subplots(4, 2, figsize=figsize, sharex=True, gridspec_kw={'height_ratios': [1, 1, 1.4, 1]})
    for j, (idx, name) in enumerate(((pk, 'peak'), (trg, 'trough'))):
        for i, (col, lab, c) in enumerate((('S_s', 'S', 'g'), ('dS', 'dS/dt', 'purple'))):
            ax = axes[i, j]
            m = stack(idx, col)
            ax.plot(lags, m.T, c=c, lw=0.5, alpha=0.3)
            ax.plot(lags, np.nanmean(m, 0), c=c, lw=2)
            ax.set_ylabel(lab)
        ax = axes[2, j]
        m = stack(idx, 'vel_s')
        ax.imshow(m, aspect='auto', cmap='coolwarm', norm=TwoSlopeNorm(0, -vmax, vmax),
                  extent=(lags[0], lags[-1], len(idx) - 0.5, -0.5), interpolation='nearest')
        ax.set_ylabel(f'{name} # (velocity)')
        ax = axes[3, j]
        for st in STATE_NAMES.values():
            frac = pd.Series(np.nanmean(stack(idx, f'is_{st}'), 0)).rolling(
                max(1, int(round(state_smooth_s / dt))), center=True, min_periods=1).mean()
            ax.plot(lags, frac, c=STATE_COLORS[st], lw=1.8, label=st)
        ax.set_ylim(0, 1)
        ax.set_ylabel('fraction')
        ax.set_xlabel(f'time from S {name} (s)')
        axes[0, j].set_title(f'{name}-triggered (n={len(idx)})', fontsize=9)
        for a in axes[:, j]:
            a.axvline(0, c='k', lw=0.6, ls='--')
    axes[3, 0].legend(fontsize=8, loc='upper left')
    for a in axes[1]:
        a.axhline(0, c='gray', lw=0.5)
    fig.suptitle(_title(D, 'event-triggered averages'), fontsize=10)
    fig.tight_layout()
    return fig


def lag_correlations(D: pd.DataFrame, max_lag_s: float = 60.0, n_shuffle: int = 500, min_shift_s: float = 60.0,
                     seed: int = 0, figsize=(14, 4.2)):
    """Lagged Pearson r between {S, dS/dt} and {velocity, speed, P(forward), P(reverse)}; positive lag =
    behaviour follows the signal. Grey band = 95% envelope of the circular-shift null (pointwise)."""
    import matplotlib.pyplot as plt
    dt = D.attrs['dt']
    L = int(round(max_lag_s / dt))
    lags = np.arange(-L, L + 1) * dt
    rng = np.random.default_rng(seed)
    shifts = _circ_shifts(len(D), dt, n_shuffle, min_shift_s, rng)
    beh = [('vel_s', 'velocity', 'k'), ('speed', 'speed', SPEED_COLOR), ('is_forward', 'P(forward)',
           STATE_COLORS['forward']), ('is_reverse', 'P(reverse)', STATE_COLORS['reverse'])]
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    rows = []
    for ax, (sc, slab) in zip(axes, (('S_s', 'S'), ('dS', 'dS/dt'))):
        x = D[sc].to_numpy(float)
        null = np.array([lagged_corr(x, np.roll(D.vel_s.to_numpy(float), s), L) for s in shifts])
        lo, hi = np.nanpercentile(null, [2.5, 97.5], axis=0)
        ax.fill_between(lags, lo, hi, color='0.85', lw=0, label='shift null 95% (velocity)')
        for bc, blab, c in beh:
            r = lagged_corr(x, D[bc].to_numpy(float), L)
            ax.plot(lags, r, c=c, lw=1.6, label=blab)
            i = int(np.nanargmax(np.abs(r)))
            rows.append({'signal': slab, 'behaviour': blab, 'r_at_0': r[L], 'best_lag_s': lags[i], 'r_best': r[i]})
        ax.axhline(0, c='gray', lw=0.5)
        ax.axvline(0, c='gray', lw=0.5)
        ax.set_xlabel(f'lag (s): behaviour after {slab} →')
        ax.set_title(f'corr({slab}(t), behaviour(t + lag))', fontsize=9)
    axes[0].set_ylabel('Pearson r')
    axes[1].legend(fontsize=8, loc='upper right')
    fig.suptitle(_title(D, 'lagged correlations'), fontsize=10)
    fig.tight_layout()
    return fig, pd.DataFrame(rows).set_index(['signal', 'behaviour'])


def state_phase_distribution(Ds, nbins: int = 16, n_boot: int = 1000, seed: int = 0, plot_individuals=False, figsize=(17, 4.4)):
    """P(phase | state): for each state, the distribution of its volumes over the cycle phase of S, so each
    state's curve sums to 1 over phase (``cycle_tuning`` plots P(state | phase), which sums to 1 over states at
    each phase). Dashed grey = P(phase) of all volumes: the Hilbert phase does not spend exactly equal time in each
    bin, so a state is enriched at a phase only where its curve is above the grey one.

    ``Ds``: one ``prepare`` table or {name: table} (pooled: all volumes of all worms; thin lines = single worms).
    Band = 95% bootstrap over cycles (cycles resampled with replacement, within each worm). Returns (fig, table of
    pooled P(phase | state), P(phase) and the enrichment ratio per bin)."""
    import matplotlib.pyplot as plt
    if isinstance(Ds, pd.DataFrame):
        Ds = {'': Ds}
    edges = np.linspace(-np.pi, np.pi, nbins + 1)
    ctr = 0.5 * (edges[1:] + edges[:-1])
    rng = np.random.default_rng(seed)
    states = list(STATE_NAMES.values())

    def counts(D):
        """cycles × (all + states) × bins: volume counts per cycle, so cycles can be resampled."""
        b = np.digitize(D.phase, edges) - 1
        ok = (b >= 0) & (b < nbins) & np.isfinite(D.state.to_numpy())
        cyc = D.cycle.to_numpy()[ok]
        ucyc = np.unique(cyc)
        out = np.zeros((ucyc.size, 1 + len(states), nbins))
        ci = np.searchsorted(ucyc, cyc)
        np.add.at(out, (ci, 0, b[ok]), 1)
        for j, k in enumerate(STATE_NAMES, 1):
            m = D.state.to_numpy()[ok] == k
            np.add.at(out, (ci[m], j, b[ok][m]), 1)
        return out

    def norm(c):                                   # (..., 1 + states, bins) -> distributions over bins
        with np.errstate(invalid='ignore', divide='ignore'):
            return c / c.sum(-1, keepdims=True)

    C = {k: counts(D) for k, D in Ds.items()}
    pooled = norm(sum(c.sum(0) for c in C.values()))
    boot = np.array([norm(sum(c[rng.integers(0, len(c), len(c))].sum(0) for c in C.values()))
                     for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.9])
    ymax = np.nanmax(hi[1:]) * 1.1
    for j, name in enumerate(states, 1):
        ax = fig.add_subplot(gs[0, j - 1])
        c = STATE_COLORS[name]
        if len(Ds) > 1:
            if plot_individuals:
                for k, cw in C.items():
                    ax.plot(ctr, norm(cw.sum(0))[j], c=c, lw=0.7, alpha=0.4)
        ax.fill_between(ctr, lo[j], hi[j], color=c, alpha=0.2, lw=0)
        ax.plot(ctr, pooled[j], c=c, lw=2.2, label=f'P(phase | {name})')
        # ax.plot(ctr, pooled[0], c='gray', lw=1.2, ls='--', label='P(phase), all volumes')
        n = int(sum(c_[:, j].sum() for c_ in C.values()))
        ax.set_title(f'{name} (n = {n} volumes)', fontsize=9)
        ax.set_xticks(*PHASE_TICKS)
        ax.set_ylim(0, ymax)
        if j == 1:
            ax.set_ylabel('fraction of the state\'s volumes per bin')
            ax.legend(fontsize=7, loc='upper left')
    ax = fig.add_subplot(gs[0, 3], projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)                       # clockwise: peak (top) → decay (right) → trough → rise
    th = np.r_[ctr, ctr[:1]]
    for j, name in enumerate(states, 1):
        ax.plot(th, np.r_[pooled[j], pooled[j][:1]], c=STATE_COLORS[name], lw=2, label=name)
    ax.plot(th, np.r_[pooled[0], pooled[0][:1]], c='gray', lw=1, ls='--', label='all')
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(['peak', 'decay', 'trough', 'rise'])
    ax.set_rlabel_position(180)
    ax.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.35, 1.1))
    D0 = next(iter(Ds.values()))
    who = f'pooled over {len(Ds)} worms' if len(Ds) > 1 else ''
    fig.suptitle(_title(D0, f'P(phase | state) {who}; band = 95% bootstrap over cycles'), fontsize=10)
    fig.tight_layout()
    tab = pd.DataFrame({'phase_deg': np.degrees(ctr), 'P(phase)': pooled[0]})
    for j, name in enumerate(states, 1):
        tab[f'P(phase|{name})'] = pooled[j]
        with np.errstate(invalid='ignore', divide='ignore'):
            tab[f'enrich_{name}'] = pooled[j] / pooled[0]
    return fig, tab
