"""The slow cycles themselves (notebook 26, section 14): how strong, how regular, how long, and how the cycles of
different places relate to each other. No behaviour here.

Works on the bundle ``Bh`` of ``behavior.load`` (same worms, same window after the encounter, same slow band
``beh.band_s``, GFP controls beside the sensor worms) and on two kinds of "place":

    units(Bh, 'pos')    the A-P positions of Part 2 (bins of ``beh.bin_um`` on worm001's axis)
    units(Bh, 'reg')    the regions between neighbouring reference points of notebook 22 (10 regions for 11 points)

    U = {'kind', 'labels', 'x' (centres, um), 'lo', 'hi', 'recs', 'names', 'cfg'}
    U['recs'][i] = {'worm', 'ctrl', 'dt', 't', 'X' (T, n) signal minus its mean, 'bp' band-passed, 'ph' phase,
                    'amp' envelope, 'g_bp', 'g_ph', 'g_amp' whole head, 'period_s' whole-head cycle length}

Per worm (memoised in the record):

    measures(u)   per place: amp (median envelope; peak-to-trough = 2 amp), rel_amp (amp / whole-head amp),
                  period_s (from the phase), peak_period_s + spec (spectrum on ``osc.periods_s``), band_share
                  (variance in the slow band / variance of the detrended signal), rhythm + acf_period_s (height and
                  delay of the first side peak of the autocorrelation of the band-passed signal), cyc_cv (s.d. / mean of the peak-to-peak times), lock
                  and lead_s against the whole-head cycle, p_band / p_rhythm (chance = random drifts, below)
    pairs(u)      per pair of places (n, n): plv (phase locking 0-1), plv_null (95 % level, time shifts), lag_s
                  (delay from the mean phase difference; + = the ROW place is earlier), r_raw / r_band / r_env
                  (correlation of the signals as recorded / band-passed / of the envelopes), xc_peak and xc_lag
                  (largest cross-correlation within +-``osc.xcorr_s`` and its delay; + = the row place is earlier),
                  xc_head (lags, n) cross-correlation of each place with the whole head

Chance level for "is this a rhythm": ``osc.n_sur`` made-up signals per place that drift at random with the same
variance, the same point-to-point correlation (a random drift + measurement noise) and the same gaps, pushed through
the same band-pass and the same measures. Band-passing ANY slow drift gives something that looks like a wave; the
question is whether the real signal is more regular than that.

Across worms: ``pool_measures``, ``pool_pairs`` (mean, number of worms, sign-flip test of the delays),
``distance`` (locking / correlation against the distance between places), ``summary``.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..apalign import data as AD
from ..apalign import mapping as AM
from ..common import signals as S
from . import behavior as BH
from .config import Config

KINDS = ('pos', 'reg')
KIND_LABEL = {'pos': 'A-P position on worm001 (µm)', 'reg': 'region between reference points'}
MEASURES = ('amp', 'rel_amp', 'period_s', 'peak_period_s', 'acf_period_s', 'band_share', 'rhythm', 'cyc_cv', 'lock', 'lead_s',
            'p_band', 'p_rhythm')
PAIRS = ('plv', 'plv_null', 'lag_s', 'r_raw', 'r_band', 'r_env', 'xc_peak', 'xc_lag')


def _nan(fn, a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, **kw)


# ----------------------------------------------------------------------------- places
def region_edges(cfg: Config) -> list:
    """[(label, lo_um, hi_um)] of the regions between neighbouring reference points, anterior first."""
    try:
        ref = AD.load_landmarks(cfg.load.reference, cfg.ap_cfg()) or {}
    except (ValueError, KeyError, OSError):
        ref = {}
    ids = sorted(ref, key=lambda k: ref[k])
    if len(ids) < 2:
        raise ValueError(f'{cfg.load.reference} has fewer than two reference points (notebook 22): no region')
    num = AM.numbers(ref) if hasattr(AM, 'numbers') else {i: i for i in ids}
    return [(f'{num.get(a, a)}-{num.get(b, b)}', ref[a] * AM.PX_UM, ref[b] * AM.PX_UM)
            for a, b in zip(ids[:-1], ids[1:])]


def _region_signal(rec: dict, edges: list, cfg: Config) -> np.ndarray:
    x = AM.col_um()
    Kw = rec['Kw']
    cols = []
    for _, lo, hi in edges:
        c = (x >= lo) & (x < hi)
        if not c.any():
            cols.append(np.full(len(Kw), np.nan))
            continue
        seg = Kw[:, c]
        cols.append(np.where(np.isfinite(seg).mean(1) >= 0.5, _nan(np.nanmean, seg, axis=1), np.nan))
    R = S.fill_gaps_cols(np.column_stack(cols), rec['dt'], cfg.osc.max_gap_s)
    R[:, np.isfinite(R).mean(0) < cfg.osc.min_cover] = np.nan
    return R - _nan(np.nanmean, R, axis=0)


def units(Bh: dict, kind: str = 'pos', edges: list | None = None) -> dict:
    """The bundle ``U`` (module docstring). ``edges`` replaces the reference points for ``kind='reg'``."""
    if kind not in KINDS:
        raise ValueError(f'kind must be one of {KINDS}, not {kind!r}')
    cfg = Bh['cfg']
    if kind == 'pos':
        x = np.asarray(Bh['x'], float)
        w = float(np.median(np.diff(x))) if len(x) > 1 else cfg.beh.bin_um
        lo, hi = x - w / 2, x + w / 2
        labels = [f'{v:.0f}' for v in x]
    else:
        edges = edges if edges is not None else region_edges(cfg)
        labels = [e[0] for e in edges]
        lo, hi = np.array([e[1] for e in edges], float), np.array([e[2] for e in edges], float)
        x = (lo + hi) / 2
    recs = []
    for r in Bh['recs']:
        X = r['X']['raw'] if kind == 'pos' else _region_signal(r, edges, cfg)
        bp, ph, amp = BH.phases(X, r['dt'], cfg)
        recs.append({'worm': r['worm'], 'ctrl': r['ctrl'], 'flag': r.get('flag', ''), 'dt': r['dt'], 't': r['t'],
                     'X': X, 'bp': bp, 'ph': ph, 'amp': amp, 'g_bp': r['g_bp'], 'g_ph': r['g_ph'],
                     'g_amp': r['g_amp'], 'period_s': r['period_s'], 'cfg': cfg, 'clock': r['clock']})
    return {'kind': kind, 'labels': labels, 'x': x, 'lo': lo, 'hi': hi, 'recs': recs,
            'names': [r['worm'] for r in recs], 'cfg': cfg}


def group(U: dict, which: str = 'main') -> list:
    return [r for r in U['recs'] if r['ctrl'] == (which == 'ctrl')]


def rec_of(U: dict, worm: str) -> dict:
    for r in U['recs']:
        if r['worm'] == worm:
            return r
    raise KeyError(f"{worm} is not in the bundle; it holds {U['names']}")


def _memo(rec: dict, key, fn):
    c = rec.setdefault('_memo', {})
    if key not in c:
        c[key] = fn()
    return c[key]


# ----------------------------------------------------------------------------- one trace
def detrend(Y) -> np.ndarray:
    """Columns of ``Y`` (T, n) minus their straight-line fit over the finite samples."""
    Y = np.array(Y, float)
    one = Y.ndim == 1
    Y = Y[:, None] if one else Y
    tt = np.arange(len(Y), dtype=float)
    for j in range(Y.shape[1]):
        ok = np.isfinite(Y[:, j])
        if ok.sum() > 2:
            Y[ok, j] -= np.polyval(np.polyfit(tt[ok], Y[ok, j], 1), tt[ok])
    return Y[:, 0] if one else Y


def periods(cfg: Config) -> np.ndarray:
    lo, hi = cfg.osc.periods_s
    return np.geomspace(lo, hi, cfg.osc.n_period)


def spectrum(y, t, cfg: Config) -> np.ndarray:
    """Share of the variance of the detrended trace at each period of ``periods(cfg)`` (sums to 1). Lomb-Scargle,
    so gaps need no filling."""
    from scipy.signal import lombscargle
    ok = np.isfinite(y)
    P = periods(cfg)
    if ok.sum() < 20:
        return np.full(len(P), np.nan)
    yy = np.ascontiguousarray(y[ok] - y[ok].mean(), dtype=float)
    pw = lombscargle(np.ascontiguousarray(t[ok], dtype=float), yy, 2 * np.pi / P)
    return pw / pw.sum() if pw.sum() > 0 else np.full(len(P), np.nan)


def acf_peak(BP, dt: float, max_lag_s: float) -> tuple:
    """(rhythm, period_s), each (n,): height and delay of the first side peak of the autocorrelation of each column
    of ``BP`` (T, n; NaN = missing). The autocorrelation falls from 1, goes below 0 and comes back up:
    the height of that return is 1 for a perfect rhythm and near 0 when one cycle says nothing about the next.
    NaN when there is no return inside ``max_lag_s`` (or half of the recording)."""
    BP = BP[:, None] if BP.ndim == 1 else BP
    T, n = BP.shape
    M = np.isfinite(BP)
    B0 = np.where(M, BP - _nan(np.nanmean, BP, axis=0), 0.0)
    K = int(min(T // 2, round(max_lag_s / dt)))
    rhy, per = np.full(n, np.nan), np.full(n, np.nan)
    if K < 5:
        return rhy, per
    L = 1 << int(np.ceil(np.log2(2 * T)))
    c = np.fft.irfft(np.abs(np.fft.rfft(B0, L, axis=0)) ** 2, L, axis=0)[:K + 1]
    cnt = np.fft.irfft(np.abs(np.fft.rfft(M.astype(float), L, axis=0)) ** 2, L, axis=0)[:K + 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        a = np.where(cnt >= 20, c / cnt, np.nan)
        a = a / a[0]
    for j in range(n):
        v = a[:, j]
        if not np.isfinite(v).all():
            continue
        neg = np.flatnonzero(v < 0)
        if not len(neg):                                       # never comes down: a drift, not a cycle
            continue
        d = np.diff(v)
        up = np.flatnonzero(d[int(neg[0]):] > 0)               # the first minimum after it went below 0 ...
        if not len(up):
            continue
        m = int(neg[0]) + int(up[0])
        down = np.flatnonzero(d[m:] < 0)                       # ... and the first maximum after that
        if not len(down):                                      # still rising at the edge: no peak inside the range
            continue
        k = m + int(down[0])
        rhy[j], per[j] = v[k], k * dt
    return rhy, per


def rhythm_of(Y, dt: float, cfg: Config) -> tuple:
    """(band_share, rhythm, acf_period_s), each (n,), of the columns of the detrended ``Y`` (T, n)."""
    Y = Y[:, None] if Y.ndim == 1 else Y
    bp, _, _ = BH.phases(Y, dt, cfg)
    ok = np.isfinite(bp)
    with np.errstate(invalid='ignore', divide='ignore'):
        v = _nan(np.nanvar, np.where(ok, Y, np.nan), axis=0)
        share = np.where((ok.sum(0) >= 20) & (v > 0), _nan(np.nanvar, bp, axis=0) / v, np.nan)
    rhy, per = acf_peak(bp, dt, 1.5 * max(cfg.beh.band_s))
    return share, rhy, per


def surrogates(y, n: int, rng) -> np.ndarray:
    """(T, n) made-up traces for the detrended trace ``y``: a random drift (each value = phi x the one before + a
    random step) plus measurement noise, with the variance and the correlations at one and two samples of ``y``,
    and NaN where ``y`` is NaN."""
    from scipy.signal import lfilter
    ok = np.isfinite(y)
    T = len(y)
    out = np.full((T, n), np.nan)
    if ok.sum() < 20:
        return out
    y0 = np.where(ok, y - y[ok].mean(), np.nan)
    var = float(np.nanvar(y0))

    def ac(k):
        p = y0[:-k] * y0[k:]
        return float(np.nanmean(p)) / var if np.isfinite(p).any() and var > 0 else 0.0
    a1, a2 = ac(1), ac(2)
    if a1 <= 0 or a2 <= 0:                                    # no memory at all: white noise
        return np.where(ok[:, None], rng.normal(0, np.sqrt(var), (T, n)), np.nan)
    phi = float(np.clip(a2 / a1, 0.0, 0.9995))
    v_ar = var * float(np.clip(a1 / phi, 0.0, 1.0)) if phi > 0 else 0.0
    e = rng.normal(0, np.sqrt(1 - phi ** 2), (T, n))
    e[0] = rng.normal(0, 1, n)                                 # start inside the stationary distribution
    x = lfilter([1.0], [1.0, -phi], e, axis=0)
    sur = np.sqrt(v_ar) * x + rng.normal(0, np.sqrt(max(var - v_ar, 0.0)), (T, n))
    return np.where(ok[:, None], sur, np.nan)


def peak_times(ph, t) -> list:
    """Lists of peak times (phase passing 0 on the way up), one list per unbroken stretch of the phase."""
    out = []
    for a, b in S.segments(np.isfinite(ph), 3):
        p = ph[a:b]
        i = np.flatnonzero((p[:-1] < 0) & (p[1:] >= 0) & (np.abs(np.diff(p)) < np.pi))
        out.append(t[a:b][i + 1])
    return out


def measures(u: dict, seed: int = 0) -> dict:
    """Per place of one worm (module docstring)."""
    def run():
        cfg, dt, X = u['cfg'], u['dt'], u['X']
        o = cfg.osc
        n = X.shape[1]
        out = {k: np.full(n, np.nan) for k in MEASURES + ('n_peaks',)}
        out['spec'] = np.full((n, o.n_period), np.nan)
        Y = detrend(X)
        out['band_share'], out['rhythm'], out['acf_period_s'] = rhythm_of(Y, dt, cfg)
        share, rhy = out['band_share'], out['rhythm']
        out['amp'] = _nan(np.nanmedian, u['amp'], axis=0)
        g = _nan(np.nanmedian, u['g_amp'])
        out['rel_amp'] = out['amp'] / g if g and np.isfinite(g) and g > 0 else np.full(n, np.nan)
        out['lead_s'], out['lock'] = BH.lead_lock(u['ph'], u['g_ph'], u['period_s'])
        P = periods(cfg)
        inb = (P >= min(cfg.beh.band_s)) & (P <= max(cfg.beh.band_s))
        rng = np.random.default_rng(seed)
        for j in range(n):
            if not np.isfinite(X[:, j]).any():
                out['lead_s'][j] = out['lock'][j] = np.nan
                continue
            out['period_s'][j] = BH.period_of(u['ph'][:, j], dt)
            sp = spectrum(Y[:, j], u['t'], cfg)
            out['spec'][j] = sp
            if np.isfinite(sp).any() and inb.any():
                out['peak_period_s'][j] = P[inb][int(np.nanargmax(sp[inb]))]
            pk = peak_times(u['ph'][:, j], u['t'])
            d = np.concatenate([np.diff(p) for p in pk]) if pk else np.array([])
            out['n_peaks'][j] = sum(len(p) for p in pk)
            if out['n_peaks'][j] >= o.min_peaks and len(d) >= 2:
                out['cyc_cv'][j] = float(np.std(d) / np.mean(d))
            if o.n_sur:
                s_share, s_rhy, _ = rhythm_of(detrend(surrogates(Y[:, j], o.n_sur, rng)), dt, cfg)
                for key, obs, sur in (('p_band', share[j], s_share), ('p_rhythm', rhy[j], s_rhy)):
                    sur = sur[np.isfinite(sur)]
                    if np.isfinite(obs) and len(sur) >= 10:
                        out[key][j] = (1 + (sur >= obs).sum()) / (1 + len(sur))
                        out[key.replace('p_', 'null_')] = out.get(key.replace('p_', 'null_'), np.full(n, np.nan))
                        out[key.replace('p_', 'null_')][j] = float(np.median(sur))
        for k in ('null_band', 'null_rhythm'):
            out.setdefault(k, np.full(n, np.nan))
        return out
    return _memo(u, ('measures', seed), run)


# ----------------------------------------------------------------------------- pairs of places
def pcorr(A, B, min_n: int = 20) -> np.ndarray:
    """(nA, nB) Pearson r between the columns of ``A`` and ``B`` (same T), each pair over its jointly finite
    samples."""
    Ma, Mb = np.isfinite(A), np.isfinite(B)
    A0, B0 = np.where(Ma, A, 0.0), np.where(Mb, B, 0.0)
    fa, fb = Ma.astype(float), Mb.astype(float)
    n = fa.T @ fb
    with np.errstate(invalid='ignore', divide='ignore'):
        sa, sb = A0.T @ fb, fa.T @ B0
        cov = A0.T @ B0 - sa * sb / n
        va = (A0 ** 2).T @ fb - sa ** 2 / n
        vb = fa.T @ (B0 ** 2) - sb ** 2 / n
        r = cov / np.sqrt(va * vb)
    return np.where((n >= min_n) & (va > 0) & (vb > 0), r, np.nan)


def xc_lags(cfg: Config, dt: float) -> np.ndarray:
    k = int(round(cfg.osc.xcorr_s / dt))
    return np.arange(-k, k + 1)


def lagged(A, B, ks) -> np.ndarray:
    """(len(ks), nA, nB): r of column a of ``A`` at time t with column b of ``B`` at time t + k."""
    T = len(A)
    out = []
    for k in ks:
        k = int(k)
        out.append(pcorr(A[:T - k], B[k:]) if k >= 0 else pcorr(A[-k:], B[:T + k]))
    return np.array(out)


def _peak(xc, ks, dt: float) -> tuple:
    """Largest correlation over the lags and where it is (s); the delay is NaN when the peak sits on the edge of the
    range (no peak inside it)."""
    fin = np.isfinite(xc).all(0)
    i = np.argmax(np.where(np.isfinite(xc), xc, -np.inf), axis=0)
    pk = np.take_along_axis(xc, i[None], 0)[0]
    lag = ks[i] * dt
    edge = (i == 0) | (i == len(ks) - 1)
    return np.where(fin, pk, np.nan), np.where(fin & ~edge, lag, np.nan)


def pairs(u: dict, seed: int = 0) -> dict:
    """Per pair of places of one worm (module docstring)."""
    def run():
        cfg, dt = u['cfg'], u['dt']
        o = cfg.osc
        PH = u['ph']
        M = np.isfinite(PH)
        E = np.where(M, np.exp(1j * np.where(M, PH, 0.0)), 0.0)
        Mf = M.astype(float)

        def plv(Eb, Mb):
            n = Mf.T @ Mb
            with np.errstate(invalid='ignore', divide='ignore'):
                return np.where(n >= 20, (E.T @ Eb.conj()) / n, np.nan)
        Z = plv(E, Mf)
        out = {'plv': np.abs(Z), 'lag_s': np.angle(Z) / (2 * np.pi) * u['period_s']}
        T = len(PH)
        lo = int(round(o.min_shift_s / dt))
        if o.n_shift and T > 2 * lo + 2:
            rng = np.random.default_rng(seed)
            sh = rng.integers(lo, T - lo, o.n_shift)
            nul = np.array([np.abs(plv(np.roll(E, s, 0), np.roll(Mf, s, 0))) for s in sh])
            out['plv_null'] = _nan(np.nanpercentile, nul, q=95, axis=0)
        else:
            out['plv_null'] = np.full(Z.shape, np.nan)
        out['r_raw'] = pcorr(u['X'], u['X'])
        out['r_band'] = pcorr(u['bp'], u['bp'])
        out['r_env'] = pcorr(u['amp'], u['amp'])
        ks = xc_lags(cfg, dt)
        src = u['bp'] if o.xcorr_on == 'band' else u['X']
        g = u['g_bp'] if o.xcorr_on == 'band' else None
        out['xc_peak'], out['xc_lag'] = _peak(lagged(src, src, ks), ks, dt)
        if g is None:
            g = _nan(np.nanmean, u['X'], axis=1)
        out['xc_head'] = lagged(g[:, None], src, ks)[:, 0, :]
        out['xc_lags_s'] = ks * dt
        for k in ('lag_s', 'xc_lag'):
            np.fill_diagonal(out[k], np.nan)
        for k in PAIRS:
            dead = ~np.isfinite(u['X']).any(0)
            out[k][dead, :] = np.nan
            out[k][:, dead] = np.nan
        return out
    return _memo(u, ('pairs', seed), run)


# ----------------------------------------------------------------------------- across worms
def _stack(rs, fn, key):
    return np.array([fn(r)[key] for r in rs])


def _mean(X, min_worms: int):
    n = np.isfinite(X).sum(0)
    return np.where(n >= min_worms, _nan(np.nanmean, X, axis=0), np.nan), n


def pool_measures(U: dict, which: str = 'main') -> dict:
    """Every measure stacked over the worms of a group: ``out[key]`` (W, n); ``out['spec']`` (W, n, periods);
    ``frac_band`` / ``frac_rhythm`` (n,) = fraction of worms beyond their own chance level (p < 0.05)."""
    rs = group(U, which)
    n = len(U['labels'])
    if not rs:
        return {'names': [], **{k: np.zeros((0, n)) for k in MEASURES + ('null_band', 'null_rhythm', 'n_peaks')},
                'spec': np.zeros((0, n, U['cfg'].osc.n_period)), 'frac_band': np.full(n, np.nan),
                'frac_rhythm': np.full(n, np.nan), 'periods': periods(U['cfg'])}
    out = {k: _stack(rs, measures, k) for k in MEASURES + ('null_band', 'null_rhythm', 'n_peaks', 'spec')}
    out['names'] = [r['worm'] for r in rs]
    out['periods'] = periods(U['cfg'])
    for k in ('band', 'rhythm'):
        p = out[f'p_{k}']
        nn = np.isfinite(p).sum(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[f'frac_{k}'] = np.where(nn > 0, (p < 0.05).sum(0) / nn, np.nan)
    return out


def pool_pairs(U: dict, which: str = 'main') -> dict:
    """Pair matrices stacked over worms (``out[key]`` (W, n, n)), their across-worm mean (``out['mean'][key]``),
    ``frac_lock`` = fraction of worms whose locking beats their own time-shift level, ``lag_test`` / ``xc_test`` =
    sign-flip test that the delay differs from 0 across worms (``behavior.signflip``), and ``xc_head`` (mean over
    worms, (lags, n)) with ``xc_lags_s``."""
    rs = group(U, which)
    cfg = U['cfg']
    n = len(U['labels'])
    if not rs:
        e = np.zeros((0, n, n))
        nanm = np.full((n, n), np.nan)
        return {'names': [], **{k: e for k in PAIRS}, 'mean': {k: nanm for k in PAIRS}, 'frac_lock': nanm,
                'lag_test': BH.signflip(e), 'xc_test': BH.signflip(e), 'xc_head': np.zeros((0, n)),
                'xc_head_all': np.zeros((0, 0, n)), 'xc_lags_s': np.zeros(0)}
    out = {k: _stack(rs, pairs, k) for k in PAIRS}
    out['names'] = [r['worm'] for r in rs]
    out['mean'] = {k: _mean(out[k], cfg.osc.min_worms)[0] for k in PAIRS}
    with np.errstate(invalid='ignore', divide='ignore'):
        both = np.isfinite(out['plv']) & np.isfinite(out['plv_null'])
        out['frac_lock'] = np.where(both.sum(0) > 0, ((out['plv'] > out['plv_null']) & both).sum(0) / both.sum(0),
                                    np.nan)
    out['lag_test'] = BH.signflip(out['lag_s'], cfg.osc.n_perm, cfg.osc.min_worms)
    out['xc_test'] = BH.signflip(out['xc_lag'], cfg.osc.n_perm, cfg.osc.min_worms)
    # worms differ a little in volume time: put each worm's head cross-correlation on one lag axis
    dt0 = float(np.median([r['dt'] for r in rs]))
    lags = xc_lags(cfg, dt0) * dt0
    H = []
    for r in rs:
        p = pairs(r)
        H.append(np.column_stack([np.interp(lags, p['xc_lags_s'], p['xc_head'][:, j]) for j in range(n)]))
    out['xc_head_all'] = np.array(H)
    out['xc_head'] = _mean(out['xc_head_all'], cfg.osc.min_worms)[0]
    out['xc_lags_s'] = lags
    return out


def head_delay(U: dict, which: str = 'main') -> np.ndarray:
    """(W, n) delay (s; + = the place is LATER than the whole head) at which each place's cross-correlation with the
    whole head is largest; NaN when the peak sits on the edge of the range."""
    P = pool_pairs(U, which)
    if not len(P['xc_head_all']):
        return np.zeros((0, len(U['labels'])))
    H, lags = P['xc_head_all'], P['xc_lags_s']
    i = np.argmax(np.where(np.isfinite(H), H, -np.inf), axis=1)
    ok = np.isfinite(H).all(1) & (i > 0) & (i < len(lags) - 1)
    return np.where(ok, lags[i], np.nan)


def distance(U: dict, which: str = 'main', key: str = 'plv', step_um: float | None = None) -> dict:
    """``key`` of every pair against the distance between the two places: (W, bins) mean per worm and bin."""
    P = pool_pairs(U, which)
    x = U['x']
    d = np.abs(x[:, None] - x[None, :])
    step = step_um or (float(np.median(np.diff(x))) if U['kind'] == 'pos' else 15.0)
    edges = np.arange(step / 2, d.max() + step, step)
    iu = np.triu_indices(len(x), 1)
    out = np.full((len(P[key]), len(edges) - 1), np.nan)
    for w, Mx in enumerate(P[key]):
        v = np.abs(Mx[iu]) if key in ('lag_s', 'xc_lag') else Mx[iu]
        for b in range(len(edges) - 1):
            sel = (d[iu] >= edges[b]) & (d[iu] < edges[b + 1]) & np.isfinite(v)
            if sel.any():
                out[w, b] = v[sel].mean()
    return {'d_um': (edges[:-1] + edges[1:]) / 2, 'per_worm': out, 'names': P['names']}


def summary(U: dict):
    """One row per worm: medians over the places, and how many places beat the random-drift chance level."""
    import pandas as pd
    rows = []
    iu = np.triu_indices(len(U['labels']), 1)
    for r in U['recs']:
        m, p = measures(r), pairs(r)
        fin = np.isfinite(m['amp'])
        rows.append({'worm': r['worm'], 'role': 'control' if r['ctrl'] else 'sensor', 'places': int(fin.sum()),
                     'window_s': float(len(r['t']) * r['dt']),
                     'amp': float(_nan(np.nanmedian, m['amp'])), 'period_s': float(_nan(np.nanmedian, m['period_s'])),
                     'cycle_cv': float(_nan(np.nanmedian, m['cyc_cv'])),
                     'band_share': float(_nan(np.nanmedian, m['band_share'])),
                     'rhythm': float(_nan(np.nanmedian, m['rhythm'])),
                     'rhythm_chance': float(_nan(np.nanmedian, m['null_rhythm'])),
                     'places_rhythmic': int(_nan(np.nansum, m['p_rhythm'] < 0.05)),
                     'places_band': int(_nan(np.nansum, m['p_band'] < 0.05)),
                     'locking': float(_nan(np.nanmedian, p['plv'][iu])),
                     'locking_chance': float(_nan(np.nanmedian, p['plv_null'][iu])),
                     'r_band': float(_nan(np.nanmedian, p['r_band'][iu])),
                     'max_delay_s': float(_nan(np.nanmax, np.abs(p['lag_s'][iu]))) if np.isfinite(p['lag_s'][iu]).any()
                     else np.nan})
    return pd.DataFrame(rows).set_index('worm') if rows else pd.DataFrame()


# ----------------------------------------------------------------------------- single cycles (section 15)
def cycle_bundle(cfg: Config, **kw) -> dict:
    """``behavior.load`` for the single-cycle section: sensor worms only, from ``osc.cyc_from_s`` (before the
    encounter) to the end, and no minimum number of cycles."""
    c = cfg.with_(beh=dict(t_from_s=cfg.osc.cyc_from_s, ctrl_groups=(), min_cycles=0.0))
    return BH.load(c, **kw)


def find_cycles(t, y, cfg: Config) -> tuple:
    """(rows, smoothed): the cycles of one trace ``y`` on times ``t`` (s from the encounter).

    The trace is low-passed (``osc.cyc_lowpass_s``). Peaks = local maxima that stand out by ``osc.cyc_min_prom`` of
    the trace's range; a trough = the lowest point between two neighbouring peaks. The start of the FIRST cycle is
    the foot of the encounter rise: the last moment before the first peak after the encounter at which the trace
    is still within ``osc.cyc_foot`` of the rise above its lowest point (so a flat stretch before the encounter does
    not count as part of the cycle; its size is still measured from that lowest point). One row per peak after the
    encounter:

        k (1 = first), t_start, t_peak, t_end (NaN for the last peak), amp = peak - start trough,
        fall = peak - end trough, duration_s = t_end - t_start, rise_s, fall_s, freq_mhz = 1000 / duration_s"""
    from scipy.signal import find_peaks
    o = cfg.osc
    t = np.asarray(t, float)
    dt = float(np.nanmedian(np.diff(t)))
    ok = np.isfinite(y)
    if ok.sum() < 20:
        return [], np.full(len(t), np.nan)
    ys = S.lowpass(np.interp(t, t[ok], np.asarray(y, float)[ok]), dt, 1.0 / o.cyc_lowpass_s)
    rng_ = float(np.percentile(ys, 95) - np.percentile(ys, 5))
    pk, _ = find_peaks(ys, prominence=o.cyc_min_prom * rng_, distance=max(1, int(round(o.cyc_min_sep_s / dt))))
    pk = pk[t[pk] > 0]
    rows = []
    if not len(pk):
        return rows, ys
    i0 = np.flatnonzero(t >= min(o.cyc_from_s, 0.0))
    lo = int(i0[0]) if len(i0) else 0
    m0 = lo + int(np.argmin(ys[lo:pk[0] + 1]))
    # the foot of the encounter rise: the last moment before the first peak at which the trace is still within
    # ``osc.cyc_foot`` of the rise above its lowest point (the flat stretch before the encounter is not counted)
    below = np.flatnonzero(ys[m0:pk[0] + 1] <= ys[m0] + o.cyc_foot * (ys[pk[0]] - ys[m0]))
    foot = m0 + int(below[-1])
    tr = [foot] + [a + int(np.argmin(ys[a:b + 1])) for a, b in zip(pk[:-1], pk[1:])]
    for k, p in enumerate(pk):
        a = tr[k]
        b = tr[k + 1] if k + 1 < len(tr) else None
        rows.append({'k': k + 1, 'first': k == 0, 't_start': t[a], 't_peak': t[p], 't_end': t[b] if b is not None else np.nan,
                     'amp': ys[p] - (ys[m0] if k == 0 else ys[a]), 'fall': ys[p] - ys[b] if b is not None else np.nan,
                     'duration_s': t[b] - t[a] if b is not None else np.nan, 'rise_s': t[p] - t[a],
                     'fall_s': t[b] - t[p] if b is not None else np.nan,
                     'freq_mhz': 1000.0 / (t[b] - t[a]) if b is not None and t[b] > t[a] else np.nan,
                     'y_start': ys[m0] if k == 0 else ys[a], 'y_peak': ys[p]})
    return rows, ys


def cycles(Bc: dict, place: str = 'head', edges: list | None = None) -> dict:
    """Every cycle of every worm of the bundle ``Bc`` (``cycle_bundle``).

    ``place``: 'head' (mean over the A-P positions) or a landmark region label such as '6-7'.
    Returns {'table': DataFrame (one row per cycle: worm + the columns of ``find_cycles``), 'traces': {worm: (t,
    trace, smoothed)}, 'place', 'cfg'}."""
    import pandas as pd
    cfg = Bc['cfg']
    if place != 'head':
        edges = edges if edges is not None else region_edges(cfg)
        labels = [e[0] for e in edges]
        if place not in labels:
            raise ValueError(f"place must be 'head' or one of {labels}, not {place!r}")
    rows, traces = [], {}
    for r in Bc['recs']:
        if r['ctrl']:
            continue
        y = r['g'] if place == 'head' else _region_signal(r, edges, cfg)[:, labels.index(place)]
        rr, ys = find_cycles(r['t'], y, cfg)
        traces[r['worm']] = (r['t'], y, ys)
        rows += [{'worm': r['worm'], **x} for x in rr]
    cols = ['worm', 'k', 'first', 't_start', 't_peak', 't_end', 'amp', 'fall', 'duration_s', 'rise_s', 'fall_s',
            'freq_mhz', 'y_start', 'y_peak']
    return {'table': pd.DataFrame(rows, columns=cols), 'traces': traces, 'place': place, 'cfg': cfg}


def first_vs_later(C: dict, col: str = 'amp'):
    """Per worm: the first cycle's ``col`` and the median of the later cycles; worms need both."""
    import pandas as pd
    tb = C['table']
    out = []
    for w, g in tb.groupby('worm', sort=False):
        f, l = g[g['first']][col], g[~g['first']][col].dropna()
        if len(f) and np.isfinite(f.iloc[0]) and len(l):
            out.append({'worm': w, 'first': float(f.iloc[0]), 'later': float(l.median()), 'n_later': len(l)})
    return pd.DataFrame(out, columns=['worm', 'first', 'later', 'n_later']).set_index('worm')


def paired_p(d) -> float:
    """Two-sided Wilcoxon signed-rank p that the paired differences ``d`` are centred on 0 (NaN below 5 worms)."""
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    d = d[np.isfinite(d) & (d != 0)]
    return float(wilcoxon(d).pvalue) if len(d) >= 5 else np.nan
