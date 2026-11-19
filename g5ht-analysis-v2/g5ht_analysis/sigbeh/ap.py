"""The A-P kymograph against behaviour.

Plain words
    K(x, t) is the signal at each position x along the head (µm from the nose, anterior -> posterior), in the same
    pooled-SD units as m0 (its A-P mean), each position with its own time mean removed.
    xcorr            r(x, tau) = corr(behaviour(t), K(x, t + tau)): tau > 0 means the signal at x comes AFTER the
                     behaviour. One row per position, one column per lag. Null: the behaviour shifted in time;
                     'fwer' = the 95th percentile of the largest |r| anywhere on a shifted map, so anything beyond
                     it is unlikely anywhere on the map by chance.
    triggered_kymo   K around event rows (each position's pre-event value subtracted), averaged over events; null
                     from random event times.
    local_phase      every position gets its OWN slow-cycle phase: K(x, t) band-passed to prep.band_s and
                     Hilbert-transformed, exactly as S is for D['phase'] (0 = peak, pi/2 = falling, +-pi = trough,
                     -pi/2 = rising). Also how each position's phase sits relative to the phase of S (lead, locking).
    cycle_tuning     mean behaviour in bins of each position's own phase: a (position, phase) map; the 1-D
                     cycle tuning of S (analyses.cycle_tuning) is its reference row. Null: behaviour shifted in time.
    triggered_stack  the single-event maps behind triggered_kymo; compare_kymo = two classes of events (e.g. falls
                     with and without a reversal), their difference, and a label-shuffling null.
    hazard           P(a bout starts within the next few seconds) in bins of each position's own signal: a
                     (position, signal bin) map with S as the reference row (12e).
    phase_kymo       12d2: the kymograph on ONE clock (bins of the phase of S), so all positions are read at the same
                     moments; phase_kymo_split = the same for forward vs reverse moments and their difference.
    With deriv=True both the behaviour and K are differentiated first (moment-to-moment changes; removes slow
    co-drift and sharpens the timing).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.signals import band_phase, fill_short_gaps
from ..common.stats import shift_idx
from ..spatial import spatiotemporal as st


def kymograph(d) -> dict:
    """K (T, B), x (B,) µm, the raw kymograph and its support. Cached in d.extra['sigbeh_kymo']."""
    if 'sigbeh_kymo' in d.extra:
        return d.extra['sigbeh_kymo']
    from ..global1d.data import pooled_sd
    if 'kymo' not in d.extra or d.extra['kymo'] is None:
        raise KeyError("no kymograph in this Data: load with cfg.load.source='cache'")
    ac = d.cfg.ap
    raw = np.asarray(d.extra['kymo'], float)
    sup = st.worm_support(raw, ac.support_frac)
    if ac.coarse:
        K, x = st.coarsen(raw, st.coarse_edges(sup))
    else:
        ix = np.flatnonzero(sup)
        K, x = raw[:, ix], st.ap_um(ix)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        K = (K - np.nanmean(K, 0)) / pooled_sd('m0')
    d.extra['sigbeh_kymo'] = dict(K=K, x=np.asarray(x, float), support=sup)
    return d.extra['sigbeh_kymo']


def _deriv(X: np.ndarray, dt: float, win_s: float) -> np.ndarray:
    from scipy.signal import savgol_filter
    X2 = np.asarray(X, float).reshape(len(X), -1)
    out = np.full(X2.shape, np.nan)
    w = max(5, int(round(win_s / dt)) | 1)
    for j in range(X2.shape[1]):
        x = pd.Series(X2[:, j]).interpolate(limit_area='inside').to_numpy(float)
        ok = np.isfinite(x)
        if ok.sum() > w:
            a, b = np.flatnonzero(ok)[[0, -1]]
            out[a:b + 1, j] = savgol_filter(x[a:b + 1], w, 2, deriv=1, delta=dt)
        out[~np.isfinite(X2[:, j]), j] = np.nan
    return out.reshape(np.shape(X))


def _colcorr(a: np.ndarray, B: np.ndarray, min_n: int = 30) -> np.ndarray:
    A = np.broadcast_to(a[:, None], B.shape) if a.ndim == 1 else a
    ok = np.isfinite(A) & np.isfinite(B)
    n = ok.sum(0)
    with np.errstate(all='ignore'):
        ma, mb = np.where(ok, A, 0).sum(0) / n, np.where(ok, B, 0).sum(0) / n
        Ac, Bc = np.where(ok, A - ma, 0.0), np.where(ok, B - mb, 0.0)
        r = (Ac * Bc).sum(0) / np.sqrt((Ac ** 2).sum(0) * (Bc ** 2).sum(0))
    r[n < min_n] = np.nan
    return r


def lag_map(ref: np.ndarray, K: np.ndarray, L: int) -> np.ndarray:
    """(B, 2L+1): r of ref(t) with K_b(t + lag). ``ref`` (T,) or (T, B)."""
    T, B = K.shape
    out = np.full((B, 2 * L + 1), np.nan)
    for i, lag in enumerate(range(-L, L + 1)):
        a, b = (ref[:T - lag], K[lag:]) if lag >= 0 else (ref[-lag:], K[:T + lag])
        out[:, i] = _colcorr(a, b)
    return out


def reference(d, K: np.ndarray, col: str) -> np.ndarray:
    """'S' | 'm0' (A-P mean of K) | 'm0_lbo' (A-P mean of K without the position itself: no self-correlation) |
    any column of d.D."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        if col == 'm0':
            return np.nanmean(K, 1)
        if col == 'm0_lbo':
            fin = np.isfinite(K)
            return (np.nansum(K, 1, keepdims=True) - np.where(fin, K, 0)) / (fin.sum(1, keepdims=True) - fin)
    if col in d.D:
        return d.D[col].to_numpy(float)
    raise ValueError(f'{col!r}: S | m0 | m0_lbo | a column of d.D')


def xcorr(d, col: str, deriv: bool = False, seed: int = 0) -> dict:
    """The r(x, tau) map of ``col`` against every position, with its null. Returns lags_s, x, r (B, L), null_lo,
    null_hi, fwer, peak_lag (B,), r_peak (B,), sig (B,), at_edge (B,), slope (s per µm of peak lag along the body,
    over the significant positions), col, deriv."""
    ac = d.cfg.ap
    ky = kymograph(d)
    K, x = ky['K'], ky['x']
    ref = reference(d, K, col)
    if deriv:
        K, ref = _deriv(K, d.dt, ac.deriv_s), _deriv(ref, d.dt, ac.deriv_s)
    L = int(round(ac.max_lag_s / d.dt))
    r = lag_map(ref, K, L)
    rng = np.random.default_rng(seed)
    nulls = np.array([lag_map(np.roll(ref, k, axis=0), K, L)
                      for k in shift_idx(len(K), d.dt, ac.n_shift, rng, ac.min_shift_s + ac.max_lag_s)])   # shifts
    # shorter than the lag range would be undone by one of the lags
    lags = np.arange(-L, L + 1) * d.dt
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(nulls, 2.5, 0), np.nanpercentile(nulls, 97.5, 0)
        fwer = float(np.nanpercentile(np.nanmax(np.abs(nulls), axis=(1, 2)), 100 * (1 - ac.alpha)))
    win = np.abs(lags) <= ac.peak_win_s
    rw = np.where(win[None], r, np.nan)
    has = np.isfinite(rw).any(1)
    pk = np.array([np.nanargmax(np.abs(row)) if h else 0 for row, h in zip(rw, has)])
    peak_lag = np.where(has, lags[pk], np.nan)
    r_peak = np.where(has, rw[np.arange(len(rw)), pk], np.nan)
    at_edge = np.abs(np.abs(peak_lag) - lags[win].max()) < d.dt / 2
    sig = np.abs(r_peak) > fwer
    use = sig & ~at_edge & np.isfinite(peak_lag)
    slope = float(np.polyfit(x[use], peak_lag[use], 1)[0]) if use.sum() >= 5 else np.nan
    return dict(lags_s=lags, x=x, r=r, null_lo=lo, null_hi=hi, fwer=fwer, peak_lag=peak_lag, r_peak=r_peak, sig=sig,
                at_edge=at_edge, slope=slope, col=col, deriv=deriv)


def summary(res: dict) -> pd.DataFrame:
    i0 = int(np.argmin(np.abs(res['lags_s'])))
    return pd.DataFrame(dict(x_um=res['x'], r_at_0=res['r'][:, i0], r_peak=res['r_peak'], peak_lag_s=res['peak_lag'],
                             beyond_chance=res['sig'], at_edge=res['at_edge']))


def map_table(maps: dict) -> pd.DataFrame:
    """One row per map: largest |r|, threshold, positions beyond chance, median peak lag, lag slope along the body."""
    rows = []
    for name, r in maps.items():
        s = r['sig'] & ~r['at_edge']
        rows.append(dict(map=name, max_abs_r=float(np.nanmax(np.abs(r['r']))), threshold=r['fwer'],
                         positions_beyond_chance=f'{int(r["sig"].sum())}/{len(r["sig"])}',
                         median_r_peak=float(np.nanmedian(r['r_peak'])),
                         median_peak_lag_s=float(np.nanmedian(r['peak_lag'][s])) if s.any() else np.nan,
                         lag_slope_s_per_100um=r['slope'] * 100))
    return pd.DataFrame(rows).set_index('map')


def triggered_kymo(d, idx, seed: int = 0) -> dict:
    """mean (B, L) of K around the rows ``idx`` (per position, the mean over an.baseline_s subtracted per event);
    pointwise null band and map-wide threshold (fwer) from random event times; n events used."""
    ac, an = d.cfg.ap, d.cfg.an
    ky = kymograph(d)
    K = ky['K']
    dt = d.dt
    pre, post = int(round(an.trig_pre_s / dt)), int(round(an.trig_post_s / dt))
    b0, b1 = (int(round(v / dt)) + pre for v in an.baseline_s)
    lags = np.arange(-pre, post + 1)
    T = len(K)

    def avg(ix):
        ix = np.asarray(ix, int)
        ix = ix[(ix >= pre) & (ix < T - post)]
        if not len(ix):
            return np.full((K.shape[1], lags.size), np.nan), 0
        A = K[ix[:, None] + lags[None, :]]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            A = A - np.nanmean(A[:, max(0, b0):max(1, b1)], axis=1, keepdims=True)
            return np.nanmean(A, 0).T, len(ix)

    mean, n = avg(idx)
    out = dict(t=lags * dt, x=ky['x'], mean=mean, n=n, null_lo=mean, null_hi=mean, fwer=np.nan)
    if n and T - post > pre + 1:
        rng = np.random.default_rng(seed)
        null = np.array([avg(rng.integers(pre, T - post, n))[0] for _ in range(an.n_null)])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            out.update(null_lo=np.nanpercentile(null, 2.5, 0), null_hi=np.nanpercentile(null, 97.5, 0),
                       fwer=float(np.nanpercentile(np.nanmax(np.abs(null), axis=(1, 2)), 100 * (1 - ac.alpha))))
    return out


# ----------------------------------------------------------------------------- 12d. the slow cycle of each position
def _wrap(a):
    return np.angle(np.exp(1j * np.asarray(a, float)))


def _period(ph: np.ndarray, dt: float) -> float:
    """Typical cycle length (s) of a phase trace: 2 pi / its median advance per second."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        w = np.nanmedian(_wrap(np.diff(ph))) / dt
    return float(2 * np.pi / w) if np.isfinite(w) and w > 0 else np.nan


def local_phase(d) -> dict:
    """The slow-cycle phase of every A-P position. Cached in d.extra['sigbeh_phase'].

    phase, amp, bp (T, B)   Hilbert phase / amplitude / band-passed K of each position (prep.band_s)
    ref (T,)                the phase of S (D['phase'], what section 8 uses)
    lead_rad (B,)           circular mean of (phase_x - phase_S): > 0 = the position is AHEAD of S in the cycle
                            (it peaks earlier)
    lead_s (B,)             the same in seconds (x the typical cycle length of S / 2 pi)
    lock (B,)               0-1, how constant that offset is (1 = the position's phase is S's phase plus a fixed
                            offset; 0 = unrelated). lock_null95 = its chance level (S's phase shifted in time): two
                            unrelated slow signals with few cycles lock to ~0.2-0.4 by chance
    amp_med (B,)            median amplitude of the slow oscillation at the position (pooled SD)
    period_s (B,), period_S typical cycle length at each position and of S
    """
    if 'sigbeh_phase' in d.extra:
        return d.extra['sigbeh_phase']
    pc = d.cfg.prep
    ky = kymograph(d)
    K, dt = ky['K'], d.dt
    band = tuple(pc.band_s)
    gap, min_len = int(round(pc.max_gap_s / dt)), int(round(max(band) / dt / 2))
    PH, AMP, BP = (np.full(K.shape, np.nan) for _ in range(3))
    for j in range(K.shape[1]):
        BP[:, j], PH[:, j], AMP[:, j] = band_phase(fill_short_gaps(K[:, j], gap), dt, band, min_len)
    ref = d.D['phase'].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        z = np.nanmean(np.exp(1j * (PH - ref[:, None])), 0)
        amp_med = np.nanmedian(AMP, 0)
    period_S = _period(ref, dt)
    rng = np.random.default_rng(0)                                  # chance level of the locking: S's phase shifted
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        nl = np.array([np.abs(np.nanmean(np.exp(1j * (PH - np.roll(ref, k)[:, None])), 0))
                       for k in shift_idx(len(K), dt, d.cfg.ap.n_shift, rng, d.cfg.ap.min_shift_s)])
        lock_null95 = np.nanpercentile(nl, 95, 0)
    out = dict(lock_null95=lock_null95, phase=PH, amp=AMP, bp=BP, ref=ref, x=ky['x'], lead_rad=np.angle(z), lock=np.abs(z),
               lead_s=np.angle(z) / (2 * np.pi) * period_S, amp_med=amp_med,
               period_s=np.array([_period(PH[:, j], dt) for j in range(K.shape[1])]), period_S=period_S)
    d.extra['sigbeh_phase'] = out
    return out


def phase_table(d) -> pd.DataFrame:
    lp = local_phase(d)
    return pd.DataFrame(dict(x_um=lp['x'], lead_deg=np.degrees(lp['lead_rad']), lead_s=lp['lead_s'], locking=lp['lock'], locking_chance_95=lp['lock_null95'],
                             amplitude=lp['amp_med'], period_s=lp['period_s']))


def cycle_tuning(d, col: str, nbins: int | None = None, seed: int = 0) -> dict:
    """Mean of D[col] in bins of each position's OWN slow-cycle phase (the A-P version of analyses.cycle_tuning).

    phase (nb,) bin centres; x (B,); mean (B, nb), count (B, nb) (cells with < ap.phase_min_count volumes are NaN);
    ref_mean (nb,) = the same against the phase of S (the section-8 curve); diff = mean - ref_mean;
    depth (B,) = max - min along the phase, ref_depth for S; preferred (B,), ref_preferred = phase of the first
    harmonic (where the behaviour is highest);
    null95 (B,) = 95th percentile of the depth with the behaviour shifted in time, p (B,); fwer = 95th percentile
    of the LARGEST depth over positions on a shifted map (beyond it: unlikely at any position by chance);
    sig (B,) = depth > fwer; ref_null95, ref_p for S;
    diff_rms (B,) = RMS of diff along the phase, diff_null95 (B,) its shift null: is the tuning to the position's
    phase different from the tuning to S's phase by more than chance? NOTE: diff also contains the plain time
    offset between the position and S (a position that peaks 5 s before S shows S's tuning shifted along its own
    phase), so a slant in the map shows up in diff even when nothing is position-specific. Use resid for that.

    The "if only S" prediction (12d2): pred (B, nb) = what the map would look like if the behaviour depended on the
    phase of S only. Every volume gets the value of the S curve at its S phase, z_pred(t) = ref_mean[bin(phi_S(t))],
    and z_pred is then averaged in bins of each position's own phase exactly like the data. This carries the real,
    moment-to-moment offset between each position and S (not just its average lead), so it reproduces every slant
    that comes from the offset alone. resid = mean - pred = what the position's own phase adds;
    resid_rms (B,), resid_null95 (B,) (behaviour shifted in time, the whole construction redone), resid_fwer (95th
    percentile of the largest resid_rms at any position), resid_sig (B,) = resid_rms > resid_fwer; pred_preferred
    (B,) = the phase where pred is highest (the ridge the offset alone predicts)."""
    ac = d.cfg.ap
    nb = nbins or ac.phase_bins
    lp = local_phase(d)
    PH = np.column_stack([lp['phase'], lp['ref']])                  # last column = S
    z = d.D[col].to_numpy(float)
    T, B1 = PH.shape
    edges = np.linspace(-np.pi, np.pi, nb + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    fin = np.isfinite(PH)
    flat = np.clip(np.digitize(np.where(fin, PH, 0.0), edges) - 1, 0, nb - 1) + nb * np.arange(B1)[None, :]

    def prof(zz):
        good = fin & np.isfinite(zz)[:, None]
        w = np.broadcast_to(zz[:, None], PH.shape)[good]
        s = np.bincount(flat[good], weights=w, minlength=nb * B1).reshape(B1, nb)
        n = np.bincount(flat[good], minlength=nb * B1).reshape(B1, nb)
        with np.errstate(all='ignore'):
            return np.where(n >= ac.phase_min_count, s / n, np.nan), n

    def stats_(m):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            depth = np.nanmax(m, 1) - np.nanmin(m, 1)
            diff = m[:-1] - m[-1][None]
            return depth, np.sqrt(np.nanmean(diff ** 2, 1))

    kS = np.where(fin[:, -1], flat[:, -1] - nb * (B1 - 1), -1)          # bin of the phase of S per volume

    def resid_of(m):
        """(pred, resid, resid_rms) for a full map m (positions + S row)."""
        zp = np.where(kS >= 0, m[-1][np.clip(kS, 0, nb - 1)], np.nan)
        pr = prof(zp)[0][:-1]
        rs = m[:-1] - pr
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return pr, rs, np.sqrt(np.nanmean(rs ** 2, 1))

    def first_harmonic(m):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.angle(np.nansum((m - np.nanmean(m, 1, keepdims=True)) * np.exp(1j * centres)[None], 1))

    mean, cnt = prof(z)
    depth, drms = stats_(mean)
    pred, resid, rrms = resid_of(mean)
    pref = first_harmonic(mean)
    rng = np.random.default_rng(seed)
    nd, nr, nq = [], [], []
    for k in shift_idx(T, d.dt, ac.n_shift, rng, ac.min_shift_s):
        ms = prof(np.roll(z, k))[0]
        a, b = stats_(ms)
        nd.append(a); nr.append(b); nq.append(resid_of(ms)[2])
    nd, nr, nq = np.array(nd), np.array(nr), np.array(nq)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        null95 = np.nanpercentile(nd, 95, 0)
        p = (1 + (nd >= depth[None]).sum(0)) / (1 + len(nd))
        fwer = float(np.nanpercentile(np.nanmax(nd[:, :-1], 1), 100 * (1 - ac.alpha)))
        diff_null95 = np.nanpercentile(nr, 95, 0)
        resid_null95 = np.nanpercentile(nq, 95, 0)
        resid_fwer = float(np.nanpercentile(np.nanmax(nq, 1), 100 * (1 - ac.alpha)))
    return dict(pred=pred, resid=resid, resid_rms=rrms, resid_null95=resid_null95, resid_fwer=resid_fwer,
                resid_sig=rrms > resid_fwer, pred_preferred=first_harmonic(pred), phase=centres, x=lp['x'], mean=mean[:-1], count=cnt[:-1], ref_mean=mean[-1], diff=mean[:-1] - mean[-1][None],
                depth=depth[:-1], ref_depth=float(depth[-1]), preferred=pref[:-1], ref_preferred=float(pref[-1]),
                null95=null95[:-1], p=p[:-1], fwer=fwer, sig=depth[:-1] > fwer, ref_null95=float(null95[-1]),
                ref_p=float(p[-1]), diff_rms=drms, diff_null95=diff_null95, lock=lp['lock'], lead_rad=lp['lead_rad'],
                col=col)


def cycle_table(res: dict) -> pd.DataFrame:
    """One row per behaviour: the tuning to S's phase (section 8) next to the tuning to each position's phase."""
    rows = []
    for name, r in res.items():
        j = int(np.nanargmax(r['depth'])) if np.isfinite(r['depth']).any() else 0
        rows.append(dict(behaviour=name, depth_S=r['ref_depth'], chance_95_S=r['ref_null95'], p_S=r['ref_p'],
                         depth_median=float(np.nanmedian(r['depth'])), depth_max=float(r['depth'][j]),
                         x_of_max_um=float(r['x'][j]), threshold_any_position=r['fwer'],
                         positions_beyond_chance=f'{int(r["sig"].sum())}/{len(r["sig"])}',
                         positions_differing_from_S=f'{int((r["diff_rms"] > r["diff_null95"]).sum())}/{len(r["x"])}',
                         positions_beyond_S_alone=f'{int(r["resid_sig"].sum())}/{len(r["x"])}' if 'resid_sig' in r else '',
                         preferred_S_deg=np.degrees(r['ref_preferred']),
                         preferred_spread_deg=float(np.degrees(np.sqrt(-2 * np.log(max(1e-12, np.abs(np.nanmean(
                             np.exp(1j * r['preferred'][r['sig']]))))))) if r['sig'].sum() >= 2 else np.nan)))
    return pd.DataFrame(rows).set_index('behaviour')


# ----------------------------------------------------------------------------- 12d2. one clock for every position
def _s_phase_bins(d, nb: int) -> tuple:
    """(k (T,) bin of the phase of S per volume, -1 = none; centres (nb,))."""
    ph = d.D['phase'].to_numpy(float)
    edges = np.linspace(-np.pi, np.pi, nb + 1)
    k = np.where(np.isfinite(ph), np.clip(np.digitize(np.nan_to_num(ph), edges) - 1, 0, nb - 1), -1)
    return k, (edges[:-1] + edges[1:]) / 2


def _kymo_values(d, relative: bool = False, deriv: bool = False) -> np.ndarray:
    """K (T, B), optionally minus its A-P mean at each moment (the shape along the head with S's own level
    removed), optionally differentiated in time (units / s, Savitzky-Golay over prep.smooth_s)."""
    K = kymograph(d)['K']
    if relative:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            K = K - np.nanmean(K, 1, keepdims=True)
    if deriv:
        K = _deriv(K, d.dt, d.cfg.prep.smooth_s)
    return K


def _binned_map(K: np.ndarray, k: np.ndarray, use: np.ndarray, nb: int) -> tuple:
    """Mean of every column of K in bins k over the rows where ``use``: (mean (B, nb), n (nb,))."""
    B = K.shape[1]
    good = use[:, None] & (k >= 0)[:, None] & np.isfinite(K)
    flat = (np.clip(k, 0, nb - 1)[:, None] + nb * np.arange(B)[None, :])[good]
    s = np.bincount(flat, weights=K[good], minlength=nb * B).reshape(B, nb)
    n = np.bincount(flat, minlength=nb * B).reshape(B, nb)
    nv = np.bincount(np.clip(k, 0, nb - 1)[use & (k >= 0)], minlength=nb)
    with np.errstate(all='ignore'):
        return np.where(n > 0, s / n, np.nan), nv


def _row_extremes(M: np.ndarray, centres: np.ndarray, period_S: float) -> dict:
    """Per row: the phase of S at which the row is highest / lowest (first harmonic, so lowest = highest + pi), and
    ahead_s = how many seconds the row's cycle runs ahead of S's (+ = it peaks and bottoms out before S does)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        hi = np.angle(np.nansum((M - np.nanmean(M, 1, keepdims=True)) * np.exp(1j * centres)[None], 1))
    lo = np.angle(np.exp(1j * (hi + np.pi)))
    return dict(hi=hi, lo=lo, ahead_s=-hi / (2 * np.pi) * period_S)


def phase_kymo(d, nbins: int = 24, mask=None, relative: bool = False, deriv: bool = False,
               cols=('vel_um', 'rev')) -> dict:
    """The kymograph on ONE clock: mean K(x, t) in bins of the phase of S (0 = S's peak, pi/2 = falling, +-pi =
    trough, -pi/2 = rising). Every position is read at the same moments, so a row that peaks left of another row
    reaches its peak earlier in S's cycle. (12d puts each row on its OWN clock instead.)

    mean (B, nb), count (nb,), phase (nb,), x (B,); hi / lo (B,) = the S phase where each row is highest / lowest,
    ahead_s (B,) = seconds that row's cycle runs ahead of S's (from the typical cycle length of S); beh = {col: (mean, sem)} of each behaviour column on the same bins.
    deriv=True -> dK/dt: where each position is rising (> 0) or falling (< 0) at each moment of S's cycle.
    relative=True -> K minus its A-P mean at each moment (the shape along the head)."""
    lp = local_phase(d)
    k, centres = _s_phase_bins(d, nbins)
    use = np.ones(len(k), bool) if mask is None else np.asarray(mask, bool)
    M, n = _binned_map(_kymo_values(d, relative, deriv), k, use, nbins)
    M[:, n < d.cfg.ap.phase_min_count] = np.nan
    beh = {}
    for c in cols:
        if c in d.D:
            z = d.D[c].to_numpy(float)
            ok = use & (k >= 0) & np.isfinite(z)
            g = pd.DataFrame(dict(k=k[ok], z=z[ok])).groupby('k').z
            beh[c] = (g.mean().reindex(range(nbins)).to_numpy(float), g.sem().reindex(range(nbins)).to_numpy(float))
    return dict(mean=M, count=n, phase=centres, x=lp['x'], beh=beh, relative=relative, deriv=deriv,
                period_S=lp['period_S'], **_row_extremes(M, centres, lp['period_S']))


def _classes(d, how: str) -> tuple:
    """(a, b, names) boolean masks of the two classes compared in phase_kymo_split."""
    D = d.D
    if how == 'sign':
        v = D['vel_um'].to_numpy(float)
        return v > 0, v < 0, ('moving forward', 'moving backward')
    if how == 'state':
        st_ = D['state'].to_numpy(float)
        return st_ == 1, st_ == -1, ('forward state', 'reverse state')
    if how == 'reversal':
        r = D['rev'].to_numpy(float)
        return r == 0, r == 1, ('not reversing', 'reversing')
    raise ValueError(how)


def phase_kymo_split(d, how: str = 'reversal', nbins: int = 12, relative: bool = True, deriv: bool = False,
                     n_shift: int | None = None, seed: int = 0) -> dict:
    """The one-clock kymograph (phase_kymo) for two classes of moments and their difference: does the pattern along
    the head differ between forward and reverse moments AT THE SAME PHASE OF S?
    how='reversal' (default): outside vs inside reversals (stitched rule); how='sign': velocity > 0 vs < 0;
    how='state': velocity state +1 vs -1 (pauses dropped; the two states sit at almost disjoint phases of S, so
    few bins hold both). Fewer bins than phase_kymo by default, because the classes themselves follow the phase of
    S and need to share bins to be compared.

    a, b (B, nb) the two maps, diff = b - a; n_a, n_b (nb,) volumes per class per bin (cells where either class has
    fewer than ap.phase_min_count are NaN). Null: the class labels shifted in time against the signal (>=
    ap.min_shift_s): diff_lo / diff_hi (B, nb) per cell, fwer = 95th percentile of the largest |diff| anywhere on a
    shifted map; sig = |diff| > fwer (unlikely anywhere on the map by chance)."""
    ac = d.cfg.ap
    lp = local_phase(d)
    k, centres = _s_phase_bins(d, nbins)
    K = _kymo_values(d, relative, deriv)
    A, Bm, names = _classes(d, how)
    mc = ac.phase_min_count

    def one(a, b):
        ma, na = _binned_map(K, k, a, nbins)
        mb, nb_ = _binned_map(K, k, b, nbins)
        bad = (na < mc) | (nb_ < mc)
        ma[:, bad] = np.nan; mb[:, bad] = np.nan
        return ma, mb, na, nb_

    ma, mb, na, nb_ = one(A, Bm)
    diff = mb - ma
    rng = np.random.default_rng(seed)
    N = []
    for s in shift_idx(len(k), d.dt, n_shift or ac.n_shift, rng, ac.min_shift_s):
        x1, x2, _, _ = one(np.roll(A, s), np.roll(Bm, s))
        N.append(x2 - x1)
    N = np.array(N)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(N, 2.5, 0), np.nanpercentile(N, 97.5, 0)
        fwer = float(np.nanpercentile(np.nanmax(np.abs(N).reshape(len(N), -1), 1), 100 * (1 - ac.alpha)))
    return dict(a=ma, b=mb, diff=diff, n_a=na, n_b=nb_, diff_lo=lo, diff_hi=hi, fwer=fwer, sig=np.abs(diff) > fwer,
                phase=centres, x=lp['x'], names=names, how=how, relative=relative, deriv=deriv,
                ext_a=_row_extremes(ma, centres, lp['period_S']), ext_b=_row_extremes(mb, centres, lp['period_S']))


def split_table(sp: dict) -> pd.DataFrame:
    """Per position: how far the row's cycle runs ahead of S's for each class (s), the largest |diff|
    and whether any cell of the row is beyond the map-wide chance level."""
    a, b = sp['names']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mx = np.nanmax(np.abs(sp['diff']), 1)
    return pd.DataFrame({'x_um': sp['x'], f'runs ahead of S, {a} (s)': sp['ext_a']['ahead_s'],
                         f'runs ahead of S, {b} (s)': sp['ext_b']['ahead_s'], 'max |diff|': mx,
                         'chance (any cell)': sp['fwer'], 'beyond chance': sp['sig'].any(1)}).set_index('x_um')


def _cycle_clock(ph: np.ndarray, dt: float, start: str = 'trough', lim_s: tuple | None = None) -> tuple:
    """For one phase trace (T,): (since, length, mark), each (T,).
    since   seconds since the START of the cycle the volume lies in (start = 'trough': phase wraps from +pi to -pi;
            'peak': phase crosses 0 upwards). NaN outside complete cycles: a cycle counts when both of its ends are
            seen, the phase is finite throughout, and its length is within ``lim_s``.
    length  length (s) of that cycle.  mark = seconds from the start to the cycle's half-way landmark (the peak when
            cycles start at the trough, the trough when they start at the peak)."""
    q = _wrap(ph + (np.pi if start == 'peak' else 0.0))
    T = len(q)
    since, length, mark = (np.full(T, np.nan) for _ in range(3))
    with np.errstate(invalid='ignore'):
        w = np.flatnonzero(np.diff(q) < -np.pi) + 1
    for a, b in zip(w[:-1], w[1:]):
        seg = q[a:b]
        L = (b - a) * dt
        if not np.isfinite(seg).all() or (lim_s is not None and not lim_s[0] <= L <= lim_s[1]):
            continue
        since[a:b] = np.arange(b - a) * dt
        length[a:b] = L
        up = np.flatnonzero(seg >= 0)
        mark[a:b] = up[0] * dt if len(up) else np.nan
    return since, length, mark


def cycle_latency(d, onsets, start: str = 'trough', seed: int = 0) -> dict:
    """WHEN in each position's own slow cycle do the onsets happen, in seconds from the start of that cycle?

    Every A-P position has its own phase (``local_phase``), hence its own cycles. A cycle starts at the position's
    trough (``start='trough'``) or peak (``'peak'``). For each onset and each position: latency = time since the
    start of the cycle that position is in. Onsets that fall outside a complete cycle of the position (recording
    edges, gaps, cycles shorter / longer than prep.band_s) are not counted for it.

    x (B,); rows = B positions + S last (``ref_*`` hold S's values on their own)
    lat   list of B arrays: the latencies (s) of the counted onsets at each position; ref_lat for S
    frac  the same as a fraction of the cycle they fall in (0-1); ref_frac
    n (B,), median, q25, q75 (B,)       of the latencies (NaN below 3 onsets)
    period (B,)    median length (s) of the cycles the onsets fall in; mark (B,) median time from the start to the
                   peak (start = 'trough') or the trough (start = 'peak') of those cycles
    null_lo, null_hi, null_med (B,)   2.5 / 97.5 / 50th percentile of the MEDIAN latency when every onset is moved
                   by its own random amount of up to one cycle length of S either way (each onset stays in its part
                   of the recording but loses its place in the cycle). One common shift of all onsets would not do:
                   with a regular cycle, shifted onsets stay as concentrated as the real ones
    p (B,)         two-sided p of the median against that null; spread_p (B,): is the IQR NARROWER than for shifted
                   onsets (onsets concentrated at one time of the cycle)?"""
    ac = d.cfg.ap
    lp = local_phase(d)
    PH = np.column_stack([lp['phase'], lp['ref']])
    T, B1 = PH.shape
    lim = (min(d.cfg.prep.band_s) / 2, max(d.cfg.prep.band_s) * 1.5)
    CL = [_cycle_clock(PH[:, j], d.dt, start, lim) for j in range(B1)]
    since = np.column_stack([c[0] for c in CL])
    length = np.column_stack([c[1] for c in CL])
    mark = np.column_stack([c[2] for c in CL])
    on = np.asarray(onsets, int)
    on = on[(on >= 0) & (on < T)]

    def stats_(rows):
        L = since[rows]                                             # (n, B1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            n = np.isfinite(L).sum(0)
            q = np.nanpercentile(L, [25, 50, 75], axis=0) if len(rows) else np.full((3, B1), np.nan)
        q[:, n < 3] = np.nan
        return n, q

    n, q = stats_(on)
    rng = np.random.default_rng(seed)
    nm, ni = [], []
    half = int(round((lp['period_S'] if np.isfinite(lp['period_S']) else max(d.cfg.prep.band_s) / 2) / d.dt))
    for _ in range(ac.n_shift):                                     # every onset moved by its own random amount
        _, qq = stats_(np.clip(on + rng.integers(-half, half + 1, len(on)), 0, T - 1))
        nm.append(qq[1]); ni.append(qq[2] - qq[0])
    nm, ni = np.array(nm), np.array(ni)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, mid, hi = np.nanpercentile(nm, [2.5, 50, 97.5], axis=0)
        dev = np.abs(nm - mid[None])
        p = (1 + np.nansum(dev >= np.abs(q[1] - mid)[None], 0)) / (1 + np.isfinite(nm).sum(0))
        sp = (1 + np.nansum(ni <= (q[2] - q[0])[None], 0)) / (1 + np.isfinite(ni).sum(0))
        per = np.nanmedian(length[on], 0) if len(on) else np.full(B1, np.nan)
        mk = np.nanmedian(mark[on], 0) if len(on) else np.full(B1, np.nan)
    p[~np.isfinite(q[1])] = np.nan
    sp[~np.isfinite(q[1])] = np.nan
    lat = [since[on, j][np.isfinite(since[on, j])] for j in range(B1)]
    frac = [(since[on, j] / length[on, j])[np.isfinite(since[on, j])] for j in range(B1)]
    out = dict(x=lp['x'], start=start, n_onsets=len(on), lat=lat[:-1], frac=frac[:-1], ref_lat=lat[-1], ref_frac=frac[-1])
    for k, v in (('n', n), ('q25', q[0]), ('median', q[1]), ('q75', q[2]), ('period', per), ('mark', mk), ('null_lo', lo),
                 ('null_med', mid), ('null_hi', hi), ('p', p), ('spread_p', sp)):
        out[k], out['ref_' + k] = v[:-1], v[-1]
    return out


def latency_table(res: dict) -> pd.DataFrame:
    """One row per event set of ``cycle_latency`` results: onsets, the values for S, and along the head the range of
    the median latency, the number of positions whose median / whose spread is beyond chance (per position, 5 %)."""
    rows = {}
    for k, r in res.items():
        ok = np.isfinite(r['median'])
        rows[k] = {'cycle starts at': r['start'], 'onsets': r['n_onsets'], 'S: counted': int(r['ref_n']),
                   'S: median latency (s)': r['ref_median'], 'S: IQR (s)': r['ref_q75'] - r['ref_q25'],
                   'S: chance median (s)': r['ref_null_med'], 'S: p': r['ref_p'], 'S: cycle length (s)': r['ref_period'],
                   'positions': int(ok.sum()),
                   'median latency along the head (s), min–max': (f"{np.nanmin(r['median']):.0f}–{np.nanmax(r['median']):.0f}"
                                                                    if ok.any() else '–'),
                   'positions with p < 0.05': int(np.nansum(r['p'] < 0.05)),
                   'positions with narrow spread (p < 0.05)': int(np.nansum(r['spread_p'] < 0.05))}
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- two classes of events compared
def triggered_stack(d, idx, baseline: bool = True) -> dict:
    """K around every row of ``idx``, one map per event: A (n, L, B), t (L,) s, x (B,), idx (the rows kept: events
    closer than an.trig_pre_s to the start or an.trig_post_s to the end are dropped). With ``baseline`` each
    position's mean over an.baseline_s is subtracted per event."""
    an, dt = d.cfg.an, d.dt
    ky = kymograph(d)
    K = ky['K']
    pre, post = int(round(an.trig_pre_s / dt)), int(round(an.trig_post_s / dt))
    b0, b1 = (int(round(v / dt)) + pre for v in an.baseline_s)
    lags = np.arange(-pre, post + 1)
    ix = np.asarray(idx, int)
    ix = ix[(ix >= pre) & (ix < len(K) - post)]
    A = K[ix[:, None] + lags[None, :]] if len(ix) else np.full((0, lags.size, K.shape[1]), np.nan)
    if baseline and len(ix):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            A = A - np.nanmean(A[:, max(0, b0):max(1, b1)], axis=1, keepdims=True)
    return dict(A=A, t=lags * dt, x=ky['x'], idx=ix)


def _class_diff(A: np.ndarray, lab: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return (np.nanmean(A[lab], 0) - np.nanmean(A[~lab], 0)).T


def compare_kymo(d, idx_a, idx_b, n_perm: int | None = None, seed: int = 0, baseline: bool = True) -> dict:
    """The A-P signal around two classes of events (a, b), and whether they differ.

    mean_a, mean_b (B, L); diff = mean_a - mean_b; null: the class labels are shuffled among the events
    (an.n_perm times), which keeps every event's map intact and asks only whether the split matters.
    z = diff / SD of the shuffled differences; fwer = 95th percentile of the largest |z| anywhere on a shuffled map;
    rms = root-mean-square of diff over the map, with p_rms (fraction of shuffles at least as large).
    A_a, A_b = the single-event maps (n, L, B); n_a, n_b; idx_a, idx_b = the rows used."""
    an = d.cfg.an
    sa, sb = triggered_stack(d, idx_a, baseline), triggered_stack(d, idx_b, baseline)
    A = np.concatenate([sa['A'], sb['A']], 0)
    lab = np.r_[np.ones(len(sa['A']), bool), np.zeros(len(sb['A']), bool)]
    B, L = len(sa['x']), len(sa['t'])
    nanmap = np.full((B, L), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out = dict(t=sa['t'], x=sa['x'], n_a=int(lab.sum()), n_b=int((~lab).sum()), A_a=sa['A'], A_b=sb['A'],
                   idx_a=sa['idx'], idx_b=sb['idx'],
                   mean_a=np.nanmean(sa['A'], 0).T if lab.any() else nanmap,
                   mean_b=np.nanmean(sb['A'], 0).T if (~lab).any() else nanmap,
                   diff=nanmap, z=nanmap, fwer=np.nan, rms=np.nan, p_rms=np.nan)
    if out['n_a'] < 2 or out['n_b'] < 2:
        return out
    rng = np.random.default_rng(seed)
    diff = _class_diff(A, lab)
    null = np.array([_class_diff(A, rng.permutation(lab)) for _ in range(n_perm or an.n_perm)])
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        sd = np.nanstd(null, 0)
        sd = np.where(sd > 0, sd, np.nan)
        rms = lambda m: np.sqrt(np.nanmean(m ** 2, axis=(-2, -1)))            # noqa: E731
        nr = rms(null)
        out.update(diff=diff, z=diff / sd, rms=float(rms(diff)),
                   fwer=float(np.nanpercentile(np.nanmax(np.abs(null / sd), axis=(1, 2)), 100 * (1 - d.cfg.ap.alpha))),
                   p_rms=float((1 + (nr >= rms(diff)).sum()) / (1 + len(nr))))
    return out


# ----------------------------------------------------------------------------- 12e. hazard along the head
def hazard(d, onsets, at_risk=None, deriv: bool = False, horizons_s=None, nbins: int | None = None,
           seed: int = 0) -> dict:
    """The hazard of analyses.hazard, with each A-P position's OWN signal in place of S.

    For every position x the volumes are sorted into ap.hazard_bins equal-count bins of K(x, t) (``deriv``: of its
    slope over ap.deriv_s), and in each bin the fraction followed by an onset within the horizon is taken (over the
    volumes in ``at_risk``). The same is done for S (dS/dt) as the reference row. Horizons: an.hazard_horizons_s.

    horizons_s (nH,); x (B,); p (nH, B, nb); ref_p (nH, nb) for S; chance (nH,);
    z (nH, B, nb) against the onset train shifted in time, fwer_map (nH,) = largest |z| on a shifted map;
    depth (nH, B) = (P in the highest bin - P in the lowest bin) / chance: +1 means 'one chance level more likely
    when the local signal is high than when it is low'; ref_depth (nH,) the same for S;
    depth_null95 (nH, B) per position, depth_fwer (nH,) for the largest |depth| at any position, ref_null95 (nH,);
    diff = p - ref_p; diff_rms (nH, B) and diff_null95: does the position differ from S by more than chance?"""
    ac, an, dt = d.cfg.ap, d.cfg.an, d.dt
    nb = nbins or ac.hazard_bins
    ky = kymograph(d)
    K, x = ky['K'], ky['x']
    ref = d.D['S_s' if 'S_s' in d.D else 'S'].to_numpy(float)
    if deriv:
        K = _deriv(K, dt, ac.deriv_s)
        ref = d.D['dS'].to_numpy(float) if 'dS' in d.D else _deriv(ref, dt, ac.deriv_s)
    V = np.column_stack([K, ref])                                     # last column = S
    T, B1 = V.shape
    hs = np.array(sorted({max(1, int(round(h / dt))) for h in (horizons_s or an.hazard_horizons_s)}))
    risk = np.ones(T, bool) if at_risk is None else np.asarray(at_risk, bool)
    risk = risk.copy()
    risk[max(0, T - hs.max()):] = False
    good = np.isfinite(V) & risk[:, None]
    flat = np.zeros(V.shape, int)
    for j in range(B1):                                               # equal-count bins per position
        g = good[:, j]
        if g.sum() > nb:
            e = np.quantile(V[g, j], np.linspace(0, 1, nb + 1))
            flat[:, j] = np.clip(np.digitize(np.where(np.isfinite(V[:, j]), V[:, j], 0.0), e[1:-1]), 0, nb - 1)
        else:
            good[:, j] = False
    flat = flat + nb * np.arange(B1)[None, :]
    cnt = np.bincount(flat[good], minlength=nb * B1).reshape(B1, nb).astype(float)
    n = T
    onsets = np.asarray(onsets, int)
    train = np.zeros(n)
    train[onsets[(onsets >= 0) & (onsets < n)]] = 1
    i = np.arange(n)

    def maps(tr):
        c = np.r_[0, np.cumsum(tr)]
        out, ch = np.full((len(hs), B1, nb), np.nan), np.full(len(hs), np.nan)
        for q, H in enumerate(hs):
            f = ((c[np.minimum(i + H + 1, n)] - c[np.minimum(i + 1, n)]) > 0).astype(float)
            s = np.bincount(flat[good], weights=np.broadcast_to(f[:, None], V.shape)[good], minlength=nb * B1)
            with np.errstate(all='ignore'):
                out[q] = np.where(cnt > 0, s.reshape(B1, nb) / cnt, np.nan)
            ch[q] = f[risk].mean() if risk.any() else np.nan
        return out, ch

    def stats_(P, ch):
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            depth = (P[:, :, -1] - P[:, :, 0]) / ch[:, None]
            drms = np.sqrt(np.nanmean((P[:, :-1] - P[:, -1:]) ** 2, 2))
        return depth, drms

    P, ch = maps(train)
    depth, drms = stats_(P, ch)
    rng = np.random.default_rng(seed)
    NP, ND, NR = [], [], []
    for s in shift_idx(T, dt, ac.n_shift, rng, ac.min_shift_s + hs.max() * dt):
        p_, c_ = maps(np.roll(train, s))
        a, b = stats_(p_, c_)
        NP.append(p_); ND.append(a); NR.append(b)
    NP, ND, NR = np.array(NP), np.array(ND), np.array(NR)
    q = 100 * (1 - ac.alpha)
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        mu, sd = np.nanmean(NP, 0), np.nanstd(NP, 0)
        sd = np.where(sd > 0, sd, np.nan)
        z, nz = (P - mu) / sd, (NP - mu) / sd
        fwer_map = np.nanpercentile(np.nanmax(np.abs(nz[:, :, :-1]), axis=(2, 3)), q, 0)
        d95 = np.nanpercentile(np.abs(ND), q, 0)
        dfw = np.nanpercentile(np.nanmax(np.abs(ND[:, :, :-1]), 2), q, 0)
        r95 = np.nanpercentile(NR, q, 0)
    return dict(horizons_s=hs * dt, x=x, p=P[:, :-1], ref_p=P[:, -1], chance=ch, z=z[:, :-1], ref_z=z[:, -1],
                fwer_map=fwer_map, depth=depth[:, :-1], ref_depth=depth[:, -1], depth_null95=d95[:, :-1],
                ref_null95=d95[:, -1], depth_fwer=dfw, sig=np.abs(depth[:, :-1]) > dfw[:, None],
                diff=P[:, :-1] - P[:, -1:], diff_rms=drms, diff_null95=r95, n_onsets=int(train.sum()), deriv=deriv,
                nbins=nb)


def hazard_table(res: dict, horizon_s: float | None = None) -> pd.DataFrame:
    """One row per map of ``hazard`` (at the horizon closest to horizon_s; default the middle one)."""
    rows = []
    for name, r in res.items():
        h = int(np.argmin(np.abs(r['horizons_s'] - horizon_s))) if horizon_s else len(r['horizons_s']) // 2
        dp = r['depth'][h]
        j = int(np.nanargmax(np.abs(dp))) if np.isfinite(dp).any() else 0
        rows.append(dict(map=name, horizon_s=r['horizons_s'][h], onsets=r['n_onsets'], chance=r['chance'][h],
                         depth_S=r['ref_depth'][h], chance_95_S=r['ref_null95'][h], depth_median=float(np.nanmedian(dp)),
                         depth_largest=float(dp[j]), x_of_largest_um=float(r['x'][j]),
                         threshold_any_position=r['depth_fwer'][h],
                         positions_beyond_chance=f'{int(r["sig"][h].sum())}/{len(r["x"])}',
                         positions_differing_from_S=f'{int((r["diff_rms"][h] > r["diff_null95"][h]).sum())}/{len(r["x"])}'))
    return pd.DataFrame(rows).set_index('map')
