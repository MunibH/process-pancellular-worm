"""Normalising g5HT sensor and GFP control recordings for pooled analyses, and decoding locomotion across groups
(used by ``normalization_decoding_20261022.ipynb``; the fits run in ``run_norm_decode.py`` under Slurm).

Question: after normalisation, how much of the global signal S(t) is related to locomotion in the sensor worms
compared with the GFP controls (where every fluctuation is motion/registration artifact)? Per-worm z-scoring blows
the small GFP fluctuations up to the sensor's variance, so they can look as behaviour-related as the sensor. Each
normalisation here is one (center, scale) per worm, applied to S, dS/dt and the A-P kymograph:

    raw            x − mean_i                                 (ΔR/R units)
    z_worm         (x − mean_i) / sd_i                        (the usual per-worm z-score)
    z_pooled       (x − mean_i) / sqrt(mean_j sd_j²)          (one SD pooled over every worm of both groups)
    robust_pooled  (x − median_i) / sqrt(mean_j mad_j²)       (median / MAD version of z_pooled)
    snr_noise      (x − mean_i) / noise_i                     (units of the worm's own frame-to-frame noise)
    null_ref       (x − mean_i) / sd(null region)_i           (not in METHODS: null region missing on most worms)
    group_pooled   (x − mean_i) / pooled sd of the worm's group   (negative control: equalises the groups)

Decoding: a time-delay embedding of the normalised S_s and dS (``DEC_LAGS_S``, positive lag = signal before
behaviour; the signal follows movement by tens of seconds, so lags reach 60 s the other way) predicts velocity with
ridge (R², r) on two timescales: ``vel_lp`` (low-passed instantaneous velocity, autocorrelation ~2–4 s) and ``vel_int`` (a causal
exponentially weighted mean of velocity over the past ``TAU_INT`` s, matched to the slow signal), plus a sweep over
the integration time (``TAU_SWEEP``). Schemes: g5ht→g5ht and
gfp→gfp leave-one-worm-out, g5ht→gfp and gfp→g5ht train on the whole group and test on each worm of the other.
Hyper-parameters are chosen by inner leave-one-worm-out. Features are standardised with the *training* set's
statistics, so a global constant (raw vs z_pooled) changes nothing, but per-worm rescaling does. Chance: the target
is circularly shifted (≥ 60 s) against the fixed predictions of each test worm.

    worms = load_all()                                  # cached per-worm tables (run_norm_decode.py --stage cache)
    res = pd.read_csv(RESULTS_CSV)                      # run_norm_decode.py --stage fit
    kymo_figure(worms, 'z_pooled'); score_figure(res); kernel_figure(load_kernels(), 'z_pooled', 'vel_lp')

Behaviour variables (``add_behaviour_columns``, all on the volume clock, fs ≈ 1.9 Hz): ``vel_lp`` (velocity low-passed
with a zero-phase Butterworth), ``speed_lp`` = |vel_lp|, ``head_curv_lp`` and ``head_move`` = |d head_curv_lp/dt|
(low-passed again). Forward / pause / reverse states are recomputed from ``vel_lp``.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

CACHE_DIR = os.path.join(HERE, 'norm_decode_cache')
RESULTS_CSV = os.path.join(CACHE_DIR, 'results.csv')
STATS_CSV = os.path.join(CACHE_DIR, 'worm_stats.csv')
PREDS_NPZ = os.path.join(CACHE_DIR, 'predictions.npz')
KERNELS_NPZ = os.path.join(CACHE_DIR, 'kernels.npz')
KSIM_CSV = os.path.join(CACHE_DIR, 'kernel_similarity.csv')

DATA = '/orcd/data/flavell/001/g5ht/DATA'
# the sensor worms of preprocess_validation.ipynb (section 3b, pooled); its worm008 duplicated worm003 and is dropped
SENSOR = {
    'worm001': f'{DATA}/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001.nd2',
    'worm002': f'{DATA}/20260610/date-20260610_strain-ISg5HT_condition-starvedpatch_worm013.nd2',
    'worm003': f'{DATA}/20260701/date-20260701_strain-EXg5HT_condition-starvedpatch_worm002.nd2',
    'worm004': f'{DATA}/20251223/date-20251223_strain-ISg5HT_condition-starvedpatch_worm005.nd2',
    'worm005': f'{DATA}/20260114/date-20260114_strain-ISg5HT_condition-starvedpatch_worm001.nd2',
    'worm006': f'{DATA}/20260610/date-20260610_strain-ISg5HT_condition-starvedpatch_worm008.nd2',
    'worm007': f'{DATA}/20260626/date-20260626_strain-ISg5HT_condition-starvedpatch_worm004.nd2',
    'worm009': f'{DATA}/20260925/date-20260925_strain-EXg5HT_condition-starvedpatch_worm006.nd2',
    'worm010': f'{DATA}/20260925/date-20260925_strain-EXg5HT_condition-starvedpatch_worm009.nd2',
}
CONTROL = {
    'ctrl001': f'{DATA}/20260617/date-20260617_strain-gfprfp_condition-starvedpatch_worm003.nd2',
    'ctrl002': f'{DATA}/20260925/date-20260925_strain-gfprfp_condition-starvedpatch_worm001.nd2',
    'ctrl003': f'{DATA}/20260925/date-20260925_strain-gfprfp_condition-starvedpatch_worm002.nd2',
    'ctrl004': f'{DATA}/20260925/date-20260925_strain-gfprfp_condition-starvedpatch_worm003.nd2',
    'ctrl005': f'{DATA}/20260925/date-20260925_strain-gfprfp_condition-starvedpatch_worm005.nd2',
}
ALL = {**{k: (v, 'g5ht') for k, v in SENSOR.items()}, **{k: (v, 'gfp') for k, v in CONTROL.items()}}
PREP = dict(signal='global_zmip', window='post', t_skip_s=30, smooth_s=20, v_thresh=0.01, band_s=(40, 250))

GROUPS = ('g5ht', 'gfp')
GROUP_COLORS = {'g5ht': '#1b7837', 'gfp': '#762a83'}
# 'null_ref' (scale by the null-region SD) is defined in norm_table but left out: null_region_t is missing for every
# GFP control and 4 of the 9 sensor worms
METHODS = ('raw', 'z_worm', 'z_pooled', 'robust_pooled', 'snr_noise', 'group_pooled')
METHOD_LABELS = {'raw': 'raw ΔR/R (centred)', 'z_worm': 'per-worm z', 'z_pooled': 'own mean / pooled SD',
                 'robust_pooled': 'own median / pooled MAD', 'snr_noise': 'units of own noise',
                 'null_ref': 'units of own null region', 'group_pooled': 'group-pooled SD (neg. ctrl)'}
TAU_INT = 30.0                          # s, integration time of vel_int
TAU_SWEEP = (5.0, 10.0, 20.0, 40.0, 80.0)  # extra integration times for the decoding sweep (0 = vel_lp, 30 = vel_int)
TARGETS = ('vel_lp', 'vel_int')
# low-pass cutoffs (Hz) on the volume clock (fs ≈ 1.9 Hz, Nyquist ≈ 0.95 Hz); justified by lowpass_figure:
# velocity / speed keep changes slower than ~5 s; head curvature keeps the ~0.3–0.5 Hz head swings; head movement is
# the smooth envelope of |d head curvature / dt|
LP_CUTOFF_HZ = {'velocity': 0.2, 'head_curv': 0.5, 'head_move': 0.2}
BEHAVIOUR_VARS = {'vel_lp': 'velocity', 'speed_lp': 'speed', 'head_curv_lp': 'head curvature',
                  'head_move': 'head movement'}
BEHAVIOUR_UNITS = {'vel_lp': 'mm/s', 'speed_lp': 'mm/s', 'head_curv_lp': 'head curv. (a.u.)',
                   'head_move': '|d head curv./dt| (a.u./s)'}
DEC_VARS = tuple(BEHAVIOUR_VARS)


def int_col(var: str) -> str:
    """Name of a variable's leaky integral over TAU_INT (velocity keeps its historical name vel_int)."""
    return 'vel_int' if var == 'vel_lp' else f'{var}_int'


DEC_TARGETS = {v: (v, int_col(v)) for v in DEC_VARS}          # decoding targets per behaviour variable
SWEEP_TARGETS = tuple(f'vel_lt{int(t)}' for t in TAU_SWEEP)
# 'all' = leave-one-worm-out over every worm of both groups: one shared model in shared units, so a worm whose
# signal is small gets small predictions (a scale-sensitive decoding score)
SCHEMES = (('g5ht', 'g5ht'), ('g5ht', 'gfp'), ('gfp', 'gfp'), ('gfp', 'g5ht'), ('all', 'g5ht'), ('all', 'gfp'))
SCHEME_COLORS = {'g5ht>g5ht': '#1b7837', 'g5ht>gfp': '#a6dba0', 'gfp>gfp': '#762a83', 'gfp>g5ht': '#c2a5cf',
                 'all>g5ht': '#e08214', 'all>gfp': '#fdb863'}
LAGS_S = np.arange(-30.0, 30.1, 2.0)
DEC_LAGS_S = np.arange(-60.0, 30.1, 2.0)      # decoding: the signal up to 60 s after, 30 s before the behaviour
FEATURES = ('S_s', 'dS')
ALPHAS = np.logspace(-2, 4, 7)          # ridge
CS = np.logspace(-4, 1, 6)              # logistic
D_COLS = ('t', 'S', 'S_s', 'dS', 'phase', 'velocity', 'vel_s', 'speed', 'state', 'is_forward', 'is_pause', 'is_reverse')
STATE_COLORS = {1: '#2c7bb6', 0: '#dddddd', -1: '#d7191c'}


# ----------------------------------------------------------------------------- cache (run in the Slurm job)
def build_cache(name: str, out_dir: str = CACHE_DIR) -> str:
    """Per-volume tables of one worm in the post-encounter window of ``PREP``: the ``signal_behavior.prepare``
    columns, the A-P kymograph, the NIR body angles and the null-region trace. Reads ``zmip`` once (traces())."""
    import signal_behavior as sb
    from validation_utils import Session
    path, group = ALL[name]
    S = Session(path, tag='', raw=False)
    tr = S.traces()
    t_enc = float(S.t_s[S.enc]) if S.enc is not None else None
    D = sb.prepare(tr, t_enc=t_enc, **PREP)
    t = tr['t_s'].to_numpy(float) - (t_enc if t_enc is not None else 0.0)
    keep = t >= PREP['t_skip_s'] if t_enc is not None else np.ones(t.size, bool)
    assert keep.sum() == len(D), (keep.sum(), len(D))
    pp = S.pp
    with np.errstate(all='ignore'):
        kymo = np.asarray(pp.kymo_ap_t, np.float32)[:S.T][keep]
        ang = np.asarray(pp.beh_posture_angles, np.float32)[:S.T][keep] if pp.has('beh_posture_angles') else \
            np.full((keep.sum(), 100), np.nan, np.float32)
    null = tr['null_region_t'].to_numpy(float)[keep] if 'null_region_t' in tr else np.full(keep.sum(), np.nan)
    head = tr['posture_head_curv'].to_numpy(float)[keep] if 'posture_head_curv' in tr else np.full(keep.sum(), np.nan)
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.join(out_dir, f'{name}.npz')
    np.savez_compressed(f, name=name, group=group, path=path, dt=D.attrs['dt'],
                        t_enc=np.nan if t_enc is None else t_enc, kymo=kymo, angles=ang, null_region=null, head_curv=head,
                        frame_ok=tr['frame_ok'].to_numpy(bool)[keep], **{f'D_{c}': D[c].to_numpy(float) for c in D_COLS})
    print(f'[cache] {name} ({group}) -> {f}: {len(D)} volumes, dt={D.attrs["dt"]:.3f}s, kymo {kymo.shape}, '
          f'encounter={"none" if t_enc is None else f"{t_enc:.1f}s"}')
    return f


def load_worm(name: str, cache_dir: str = CACHE_DIR) -> dict:
    z = np.load(os.path.join(cache_dir, f'{name}.npz'), allow_pickle=False)
    D = pd.DataFrame({c: z[f'D_{c}'] for c in D_COLS})
    D.attrs['dt'] = float(z['dt'])
    head = z['head_curv'] if 'head_curv' in z.files else np.full(len(D), np.nan)
    add_behaviour_columns(D, float(z['dt']), head)
    return dict(name=name, group=str(z['group']), path=str(z['path']), dt=float(z['dt']), t_enc=float(z['t_enc']),
                D=D, kymo=z['kymo'].astype(float), angles=z['angles'].astype(float),
                null_region=z['null_region'].astype(float), frame_ok=z['frame_ok'])


def load_all(names=None, cache_dir: str = CACHE_DIR) -> dict:
    """Every cached worm (sensor first). Missing caches are reported and skipped."""
    out, missing = {}, []
    for n in (names or ALL):
        if os.path.exists(os.path.join(cache_dir, f'{n}.npz')):
            out[n] = load_worm(n, cache_dir)
        else:
            missing.append(n)
    if missing:
        print(f'[load_all] no cache for {missing} (run_norm_decode.py --stage cache failed or not run)')
    return out


def leaky_integral(v: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """Causal exponentially weighted mean of ``v`` with time constant ``tau`` (s): the worm's recent movement,
    in velocity units (a leaky integrator normalised to unit gain). NaN samples are skipped, not zero-filled;
    tau = 0 returns ``v``."""
    v = np.asarray(v, float)
    if tau <= 0:
        return v.copy()
    out = np.array(pd.Series(v).ewm(alpha=1 - np.exp(-dt / tau), adjust=True, ignore_na=True).mean(), float)
    out[:int(np.argmax(np.isfinite(v)))] = np.nan
    return out


def lowpass(x, dt: float, cutoff_hz: float, order: int = 4, max_gap_s: float = 5.0) -> np.ndarray:
    """Zero-phase Butterworth low-pass of ``x`` sampled every ``dt`` s. Gaps ≤ ``max_gap_s`` are interpolated
    first; each remaining finite segment is filtered on its own (sosfiltfilt), so NaN gaps stay NaN and never
    smear into the data. Segments too short to filter are left as they are."""
    from scipy.signal import butter, sosfiltfilt
    from signal_behavior import _fill_short_gaps, _segments
    y = _fill_short_gaps(np.asarray(x, float), int(round(max_gap_s / dt)))
    fs = 1.0 / dt
    if cutoff_hz >= fs / 2:
        return y
    sos = butter(order, cutoff_hz, fs=fs, output='sos')
    pad = 3 * (2 * len(sos) + 1)
    out = y.copy()
    for a, b in _segments(np.isfinite(y), pad + 1):
        out[a:b] = sosfiltfilt(sos, y[a:b])
    return out


def add_behaviour_columns(D: pd.DataFrame, dt: float, head_curv=None):
    """Low-passed behaviour variables (``BEHAVIOUR_VARS``), the states recomputed from vel_lp, vel_int
    (τ = TAU_INT) and the decoding sweep columns vel_lt<τ>."""
    from signal_behavior import _savgol
    D['vel_lp'] = lowpass(D['velocity'].to_numpy(float), dt, LP_CUTOFF_HZ['velocity'])
    D['speed_lp'] = np.abs(D['vel_lp'])
    hc = np.full(len(D), np.nan) if head_curv is None else np.asarray(head_curv, float)[:len(D)]
    D['head_curv'] = hc
    D['head_curv_lp'] = lowpass(hc, dt, LP_CUTOFF_HZ['head_curv'])
    d = _savgol(D['head_curv_lp'].to_numpy(float), int(round(2.0 / dt)), dt, deriv=1)
    D['head_move'] = lowpass(np.abs(d), dt, LP_CUTOFF_HZ['head_move'])
    v = D['vel_lp'].to_numpy(float)
    st = np.where(v > PREP['v_thresh'], 1, np.where(v < -PREP['v_thresh'], -1, 0)).astype(float)
    st[~np.isfinite(v)] = np.nan
    D['state'] = st
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        D[f'is_{name}'] = np.where(np.isfinite(st), (st == k).astype(float), np.nan)
    for var in BEHAVIOUR_VARS:
        D[int_col(var)] = leaky_integral(D[var].to_numpy(float), dt, TAU_INT)
    for tau, c in zip(TAU_SWEEP, SWEEP_TARGETS):
        D[c] = leaky_integral(v, dt, tau)


def sweep_tau(target: str) -> float:
    """Integration time of a decoding target (vel_lp = 0)."""
    return 0.0 if target == 'vel_lp' else TAU_INT if target == 'vel_int' else float(target.replace('vel_lt', ''))


def by_group(worms: dict, group: str) -> list:
    return [n for n, W in worms.items() if W['group'] == group]


# ----------------------------------------------------------------------------- normalisation
def _mad(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def worm_stats(worms: dict, signal: str = 'S') -> pd.DataFrame:
    """Per-worm location and spread of ``signal`` ('S' = global_zmip, 'K' = the kymograph's A-P mean): mean,
    median, SD, MAD, frame-to-frame noise (MAD of the first difference / √2) and the null-region SD."""
    rows = []
    for n, W in worms.items():
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            x = W['D']['S'].to_numpy(float) if signal == 'S' else np.nanmean(W['kymo'], 1)
        f = x[np.isfinite(x)]
        rows.append({'worm': n, 'group': W['group'], 'n': f.size, 'duration_s': f.size * W['dt'],
                     'mean': f.mean(), 'median': np.median(f), 'sd': f.std(), 'mad': _mad(f),
                     'noise': _mad(np.diff(x)) / np.sqrt(2), 'null_sd': np.nanstd(W['null_region'])})
    T = pd.DataFrame(rows).set_index('worm')
    T['sd_over_noise'] = T['sd'] / T['noise']
    T['sd_over_null'] = T['sd'] / T['null_sd']
    return T


def norm_table(stats: pd.DataFrame, method: str) -> pd.DataFrame:
    """(center kind, scale) per worm for one method, from ``worm_stats``."""
    pooled = lambda v: np.sqrt(np.mean(v ** 2))                                   # noqa: E731
    s = {'raw': pd.Series(1.0, index=stats.index),
         'z_worm': stats['sd'],
         'z_pooled': pd.Series(pooled(stats['sd']), index=stats.index),
         'robust_pooled': pd.Series(pooled(stats['mad']), index=stats.index),
         'snr_noise': stats['noise'],
         'null_ref': stats['null_sd'],
         'group_pooled': stats.groupby('group')['sd'].transform(pooled)}[method]
    return pd.DataFrame({'center': stats['median'] if method == 'robust_pooled' else stats['mean'], 'scale': s,
                         'group': stats['group']})


def normalise_worm(W: dict, row, kymo_row=None, robust: bool = False) -> dict:
    """Normalised copies: D (S, S_s centred and scaled, dS scaled) and the kymograph (each A-P column centred on
    its own mean/median, scaled with the kymograph's own (center, scale) row when given)."""
    D = W['D'].copy()
    D['S'] = (D['S'] - row.center) / row.scale
    D['S_s'] = (D['S_s'] - row.center) / row.scale
    D['dS'] = D['dS'] / row.scale
    out = dict(W, D=D)
    if kymo_row is not None:
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            k = W['kymo']
            c = np.nanmedian(k, 0, keepdims=True) if robust else np.nanmean(k, 0, keepdims=True)
            out['kymo'] = (k - c) / kymo_row.scale
    return out


def normalise_all(worms: dict, method: str) -> dict:
    tS = norm_table(worm_stats(worms, 'S'), method)
    tK = norm_table(worm_stats(worms, 'K'), method)
    return {n: normalise_worm(W, tS.loc[n], tK.loc[n], robust=method == 'robust_pooled') for n, W in worms.items()}


# ----------------------------------------------------------------------------- decoding
def lag_design(D: pd.DataFrame, dt: float, cols=FEATURES, lags_s=LAGS_S) -> np.ndarray:
    """(T, len(cols)·len(lags)) time-delay embedding; column j of feature c = c(t − lag_j) (positive lag = the
    signal before the behaviour). Rows reaching outside the recording or into a NaN are NaN."""
    k = np.round(np.asarray(lags_s) / dt).astype(int)
    return np.column_stack([D[c].shift(int(L)).to_numpy(float) for c in cols for L in k])


def _auc(y, p):
    from scipy.stats import rankdata
    pos = y > 0.5
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(p)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _is_clf(target: str) -> bool:
    return target == 'is_reverse'


def metrics(target: str, y: np.ndarray, p: np.ndarray) -> dict:
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if ok.sum() < 20:
        return {'r2': np.nan, 'r': np.nan} if not _is_clf(target) else {'auc': np.nan, 'brier': np.nan}
    if not _is_clf(target):
        sst = np.sum((y - y.mean()) ** 2)
        return {'r2': 1 - np.sum((y - p) ** 2) / sst if sst > 0 else np.nan,
                'r': np.corrcoef(y, p)[0, 1] if p.std() > 0 and y.std() > 0 else np.nan}
    return {'auc': _auc(y, p), 'brier': np.mean((y - p) ** 2)}


class _Primary(dict):
    def __missing__(self, key):
        return ('r2', 'r')


PRIMARY = _Primary(is_reverse=('auc',))      # every velocity target: R² and r


def _make_model(target: str, hp: float):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = LogisticRegression(C=hp, max_iter=2000) if _is_clf(target) else Ridge(alpha=hp)
    return make_pipeline(StandardScaler(), m)


def _predict(model, target: str, X: np.ndarray) -> np.ndarray:
    p = np.full(X.shape[0], np.nan)
    ok = np.isfinite(X).all(1)
    if ok.any():
        p[ok] = model.predict_proba(X[ok])[:, 1] if _is_clf(target) else model.predict(X[ok])
    return p


def _stack(XY: dict, names, target):
    X = np.vstack([XY[n][0] for n in names])
    y = np.concatenate([XY[n][1][target] for n in names])
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    return X[ok], y[ok]


def _fit(XY, names, target, hp):
    X, y = _stack(XY, names, target)
    if y.size < 20 or (_is_clf(target) and np.unique(y).size < 2):
        return None
    return _make_model(target, hp).fit(X, y)


def choose_hp(XY: dict, names: list, target: str) -> float:
    """Inner leave-one-worm-out over ``names``: the hyper-parameter with the best mean held-out R² / AUC."""
    grid = CS if _is_clf(target) else ALPHAS
    if len(names) < 3:
        return float(grid[len(grid) // 2])
    key = 'auc' if _is_clf(target) else 'r2'
    score = []
    for hp in grid:
        s = []
        for held in names:
            m = _fit(XY, [n for n in names if n != held], target, hp)
            if m is not None:
                s.append(metrics(target, XY[held][1][target], _predict(m, target, XY[held][0]))[key])
        score.append(np.nanmean(s) if np.isfinite(s).any() else -np.inf)
    return float(grid[int(np.nanargmax(score))])


def shift_null(target, y, p, dt, n_shift=200, min_shift_s=60.0, rng=None) -> dict:
    """Metrics of fixed predictions against the target circularly shifted by ≥ ``min_shift_s``."""
    rng = rng or np.random.default_rng(0)
    n = y.size
    m = int(round(min_shift_s / dt))
    if n <= 2 * m:
        m = n // 4
    shifts = rng.integers(m, n - m, size=n_shift)
    rows = [metrics(target, np.roll(y, s), p) for s in shifts]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def _design(worms_n: dict, target: str) -> dict:
    return {n: (lag_design(W['D'], W['dt'], lags_s=DEC_LAGS_S), {target: W['D'][target].to_numpy(float)}, W['dt'])
            for n, W in worms_n.items()}


def _row(method, target, train, test, worm, hp, y, p, dt, n_shift, rng):
    r = {'method': method, 'target': target, 'scheme': f'{train}>{test}', 'train': train, 'test': test,
         'worm': worm, 'hp': hp, 'n': int((np.isfinite(y) & np.isfinite(p)).sum())}
    r.update(metrics(target, y, p))
    null = shift_null(target, y, p, dt, n_shift, rng=rng)
    for k in PRIMARY[target]:
        v = null[k][np.isfinite(null[k])]
        r[f'null_mean_{k}'] = v.mean() if v.size else np.nan
        r[f'null_95_{k}'] = np.percentile(v, 95) if v.size else np.nan
        r[f'p_{k}'] = (1 + np.sum(v >= r[k])) / (1 + v.size) if v.size and np.isfinite(r[k]) else np.nan
        r[f'excess_{k}'] = r[k] - r[f'null_95_{k}']           # > 0: above the 95th percentile of chance
    return r


def run_method(worms: dict, method: str, target: str, n_shift: int = 200, n_boot: int = 100, seed: int = 0):
    """Every scheme for one (method, target): rows of results, held-out predictions, and the whole-group kernels
    with their worm bootstraps."""
    rng = np.random.default_rng(seed)
    XY = _design(normalise_all(worms, method), target)
    rows, preds = [], {}
    for train, test in SCHEMES:
        tr_names = list(worms) if train == 'all' else by_group(worms, train)
        te_names = by_group(worms, test)
        if not tr_names or not te_names:
            continue
        if train == test or train == 'all':
            for held in te_names:
                others = [n for n in tr_names if n != held]
                if not others:
                    continue
                hp = choose_hp(XY, others, target)
                m = _fit(XY, others, target, hp)
                p = _predict(m, target, XY[held][0]) if m is not None else np.full(len(XY[held][0]), np.nan)
                preds[f'{method}|{target}|{train}>{test}|{held}'] = p
                rows.append(_row(method, target, train, test, held, hp, XY[held][1][target], p, XY[held][2], n_shift, rng))
        else:
            hp = choose_hp(XY, tr_names, target)
            m = _fit(XY, tr_names, target, hp)
            for held in te_names:
                p = _predict(m, target, XY[held][0]) if m is not None else np.full(len(XY[held][0]), np.nan)
                preds[f'{method}|{target}|{train}>{test}|{held}'] = p
                rows.append(_row(method, target, train, test, held, hp, XY[held][1][target], p, XY[held][2], n_shift, rng))
    kernels = {}
    nf, nl = len(FEATURES), len(DEC_LAGS_S)
    for g in GROUPS:
        names = by_group(worms, g)
        if not names:
            continue
        hp = choose_hp(XY, names, target)
        m = _fit(XY, names, target, hp)
        kernels[f'{method}|{target}|{g}'] = m[-1].coef_.reshape(nf, nl) if m is not None else np.full((nf, nl), np.nan)
        boot = np.full((n_boot, nf, nl), np.nan)
        for b in range(n_boot):
            mb = _fit(XY, list(rng.choice(names, len(names), replace=True)), target, hp)
            if mb is not None:
                boot[b] = mb[-1].coef_.reshape(nf, nl)
        kernels[f'{method}|{target}|{g}|boot'] = boot
    return rows, preds, kernels


def _cos(a, b):
    a, b = a.ravel(), b.ravel()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 and np.isfinite(d) else np.nan


def kernel_similarity(kernels: dict) -> pd.DataFrame:
    """Cosine similarity of the g5ht and gfp readout kernels: whole-group fits, bootstrap 95% interval of
    g5ht-vs-gfp, and the within-group reference (pairs of bootstrap kernels of the same group)."""
    rows = []
    for key in sorted(k for k in kernels if k.endswith('|g5ht')):
        method, target, _ = key.split('|')
        kg, kc = kernels.get(f'{method}|{target}|g5ht'), kernels.get(f'{method}|{target}|gfp')
        if kc is None:
            continue
        bg, bc = kernels[f'{method}|{target}|g5ht|boot'], kernels[f'{method}|{target}|gfp|boot']
        cross = np.array([_cos(a, b) for a, b in zip(bg, bc)])
        wg = np.array([_cos(a, b) for a, b in zip(bg[::2], bg[1::2])])
        wc = np.array([_cos(a, b) for a, b in zip(bc[::2], bc[1::2])])
        q = lambda v, p: np.nanpercentile(v, p) if np.isfinite(v).any() else np.nan   # noqa: E731
        rows.append({'method': method, 'target': target, 'cos_g5ht_gfp': _cos(kg, kc),
                     'cos_boot_lo': q(cross, 2.5), 'cos_boot_hi': q(cross, 97.5),
                     'within_g5ht': np.nanmedian(wg), 'within_gfp': np.nanmedian(wc)})
    return pd.DataFrame(rows)


def save_results(rows, preds, kernels, cache_dir: str = CACHE_DIR):
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(cache_dir, 'results.csv'), index=False)
    np.savez_compressed(os.path.join(cache_dir, 'predictions.npz'), **{k: v.astype(np.float32) for k, v in preds.items()})
    np.savez_compressed(os.path.join(cache_dir, 'kernels.npz'), **kernels)
    kernel_similarity(kernels).to_csv(os.path.join(cache_dir, 'kernel_similarity.csv'), index=False)
    return res


def load_kernels(path: str = KERNELS_NPZ) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def load_predictions(path: str = PREDS_NPZ) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def sanity_checks(res: pd.DataFrame) -> pd.DataFrame:
    """raw and z_pooled differ by a global constant, so every score must agree (the training-set standardisation
    absorbs it); and the circular-shift null should sit at R² ≤ 0, r ≈ 0, AUC ≈ 0.5."""
    key = ['target', 'scheme', 'worm']
    a = res[res.method == 'raw'].set_index(key)
    b = res[res.method == 'z_pooled'].set_index(key)
    rows = []
    for k in ('r2', 'r', 'auc'):
        if k in a and k in b:
            d = (a[k] - b[k]).abs()
            rows.append({'check': f'|raw − z_pooled| {k} (max)', 'value': d.max()})
    for k in ('r2', 'r', 'auc'):
        c = f'null_mean_{k}'
        if c in res:
            rows.append({'check': f'shift-null mean {k}', 'value': res[c].mean()})
    return pd.DataFrame(rows).set_index('check')


def summary_table(res: pd.DataFrame) -> pd.DataFrame:
    """Per method and metric: mean score of each scheme; the sensor-vs-control separation
    (g5ht>g5ht − gfp>gfp, Mann-Whitney p); the transfer drop on sensor test worms (g5ht>g5ht − gfp>g5ht, paired
    Wilcoxon p) and on control test worms (gfp>gfp − g5ht>gfp)."""
    from scipy.stats import mannwhitneyu, wilcoxon
    rows = []
    for (method, target), R in res.groupby(['method', 'target'], sort=False):
        for k in PRIMARY[target]:
            P = R.pivot_table(index='worm', columns='scheme', values=k)
            r = {'method': method, 'target': target, 'metric': k}
            for s in SCHEME_COLORS:
                r[s] = P[s].mean() if s in P else np.nan

            def _p(fn, x, y):
                x, y = np.asarray(x, float), np.asarray(y, float)
                try:
                    return fn(x, y).pvalue
                except ValueError:
                    return np.nan
            if {'g5ht>g5ht', 'gfp>gfp'} <= set(P):
                x, y = P['g5ht>g5ht'].dropna(), P['gfp>gfp'].dropna()
                r['separation'] = x.mean() - y.mean()
                r['p_separation'] = _p(lambda a, b: mannwhitneyu(a, b, alternative='greater'), x, y)
            if {'g5ht>g5ht', 'gfp>g5ht'} <= set(P):
                Q = P[['g5ht>g5ht', 'gfp>g5ht']].dropna()
                r['drop_on_g5ht'] = (Q['g5ht>g5ht'] - Q['gfp>g5ht']).mean()
                r['p_drop_on_g5ht'] = _p(lambda a, b: wilcoxon(a, b, alternative='greater'), Q['g5ht>g5ht'], Q['gfp>g5ht'])
            if {'gfp>gfp', 'g5ht>gfp'} <= set(P):
                Q = P[['gfp>gfp', 'g5ht>gfp']].dropna()
                r['drop_on_gfp'] = (Q['gfp>gfp'] - Q['g5ht>gfp']).mean()
            if {'all>g5ht', 'all>gfp'} <= set(P):                 # one shared model: amplitude-sensitive
                x, y = P['all>g5ht'].dropna(), P['all>gfp'].dropna()
                r['pooled_separation'] = x.mean() - y.mean()
                r['p_pooled_separation'] = _p(lambda a, b: mannwhitneyu(a, b, alternative='greater'), x, y)
            rows.append(r)
    return pd.DataFrame(rows).set_index(['target', 'metric', 'method'])


# ----------------------------------------------------------------------------- plots
def _t(W):
    return W['D']['t'].to_numpy(float)


SHADE = False          # forward / reverse shading behind time series; set nd.SHADE = True (or pass shade=True)


def tight_x(ax, t=None):
    """x-limits at the first and last *finite* data point of the lines drawn on ``ax`` (falls back to ``t``): no
    white space at either end of a time series, even when the trace starts or ends in NaN. Call after plotting."""
    lo, hi = np.inf, -np.inf
    for ln in ax.get_lines():
        x, y = (np.asarray(v, float) for v in ln.get_data())
        if x.size < 3:
            continue
        m = np.isfinite(x) & np.isfinite(y)
        if m.any():
            lo, hi = min(lo, x[m].min()), max(hi, x[m].max())
    if not np.isfinite(lo) and t is not None:
        t = np.asarray(t, float)
        t = t[np.isfinite(t)]
        lo, hi = (t[0], t[-1]) if t.size else (lo, hi)
    if np.isfinite(lo) and hi > lo:
        ax.set_xlim(lo, hi)



def _shade_states(ax, W, alpha=0.35, shade=None):
    """Blue = forward, red = reverse; drawn only when ``shade`` (default: the module flag SHADE) is true."""
    if not (SHADE if shade is None else shade):
        return
    t, st = _t(W), W['D']['state'].to_numpy(float)
    for k in (1, -1):
        ax.fill_between(t, 0, 1, where=st == k, color=STATE_COLORS[k], alpha=alpha, lw=0, step='mid',
                        transform=ax.get_xaxis_transform())


def load_check(worms: dict) -> pd.DataFrame:
    """One row per worm: volumes, duration, NaN fractions, reverse fraction, encounter, kymograph size."""
    rows = []
    for n, W in worms.items():
        D = W['D']
        rows.append({'worm': n, 'group': W['group'], 'file': os.path.basename(W['path']), 'volumes': len(D),
                     'duration_s': round(len(D) * W['dt'], 1), 'encounter_s': W['t_enc'],
                     'nan_S': np.mean(~np.isfinite(D.S)), 'nan_vel': np.mean(~np.isfinite(D.vel_lp)),
                     'nan_head': np.mean(~np.isfinite(D.head_curv)),
                     'bad_frames': np.mean(~W['frame_ok']), 'frac_forward': np.nanmean(D.is_forward),
                     'frac_reverse': np.nanmean(D.is_reverse), 'frac_pause': np.nanmean(D.is_pause),
                     'kymo_cols': W['kymo'].shape[1]})
    return pd.DataFrame(rows).set_index('worm')


def raw_traces_figure(worms: dict, shade=None, figsize=(15, 9)):
    """Raw (centred) S of every worm on one ΔR/R scale (optionally over the forward/reverse raster)."""
    import matplotlib.pyplot as plt
    n = len(worms)
    fig, axes = plt.subplots(n, 1, figsize=figsize, sharey=True)
    for ax, (name, W) in zip(np.atleast_1d(axes), worms.items()):
        D = W['D']
        c = np.nanmean(D.S)
        _shade_states(ax, W, shade=shade)
        ax.plot(_t(W), D.S - c, c=GROUP_COLORS[W['group']], lw=0.4, alpha=0.5)
        ax.plot(_t(W), D.S_s - c, c=GROUP_COLORS[W['group']], lw=1.2)
        tight_x(ax, _t(W))
        ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=8, color=GROUP_COLORS[W['group']])
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel('time from encounter (s)')
    fig.suptitle('global S (ΔR/R, own mean removed), common y-scale', fontsize=10)
    fig.tight_layout(h_pad=0.1)
    return fig


def spread_figure(stats: pd.DataFrame, figsize=(15, 3.6)):
    """Per-worm SD, frame noise, null-region SD and the two ratios, sensor vs control."""
    import matplotlib.pyplot as plt
    cols = [('sd', 'SD of S (ΔR/R)'), ('noise', 'frame noise (ΔR/R)'), ('null_sd', 'null-region SD (ΔR/R)'),
            ('sd_over_noise', 'SD / noise'), ('sd_over_null', 'SD / null SD')]
    fig, axes = plt.subplots(1, len(cols), figsize=figsize)
    for ax, (c, lab) in zip(axes, cols):
        for i, g in enumerate(GROUPS):
            v = stats.loc[stats.group == g, c]
            ax.scatter(np.full(v.size, i) + np.linspace(-0.12, 0.12, v.size), v, c=GROUP_COLORS[g], s=22, zorder=3)
            ax.hlines(v.median(), i - 0.25, i + 0.25, color='k', lw=1.5)
        ax.set_xticks(range(len(GROUPS)), GROUPS)
        ax.set_title(lab, fontsize=9)
        ax.set_xlim(-0.6, len(GROUPS) - 0.4)
    fig.tight_layout()
    return fig


def method_spread_figure(worms: dict, figsize=(15, 3.6)):
    """SD of the normalised S per worm under every method (log scale) and the sensor/control median SD ratio:
    what each method does to the amplitude difference between the groups."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    labels = []
    for j, m in enumerate(METHODS):
        Wn = normalise_all(worms, m)
        sd = pd.Series({n: np.nanstd(W['D'].S) for n, W in Wn.items()})
        g = pd.Series({n: W['group'] for n, W in Wn.items()})
        for i, grp in enumerate(GROUPS):
            v = sd[g == grp].to_numpy()
            x = j + (i - 0.5) * 0.35 + np.linspace(-0.08, 0.08, v.size)
            ax.scatter(x, v, c=GROUP_COLORS[grp], s=16, zorder=3, label=grp if j == 0 else None)
        ratio = sd[g == 'g5ht'].median() / sd[g == 'gfp'].median() if (g == 'gfp').any() else np.nan
        labels.append(f'{METHOD_LABELS[m]}\ng5ht/gfp = {ratio:.2f}')
    ax.set_yscale('log')
    ax.set_xticks(range(len(METHODS)), labels, fontsize=8)
    ax.set_ylabel('SD of normalised S (log)')
    ax.legend(fontsize=8)
    ax.set_title('spread of the normalised signal per worm (each method in its own units: compare the gap '
                 'between groups, not the level)', fontsize=10)
    fig.tight_layout()
    return fig


def kymo_figure(worms: dict, method: str, pct: float = 98.0, names=None, height_per_worm: float = 2.1):
    """For one method: per worm (sensor left, control right) the normalised 5-HT kymograph (A-P column means,
    anterior at top) with ONE colour limit across all worms, the body-angle kymograph (head at top, own mean
    angle removed), and the normalised S_s on a shared y-axis over the forward/reverse raster."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    Wn = normalise_all(worms, method)
    names = list(names or Wn)
    cols = [[n for n in names if Wn[n]['group'] == g] for g in GROUPS]
    nrow = max(len(c) for c in cols)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        kv = np.concatenate([Wn[n]['kymo'][np.isfinite(Wn[n]['kymo'])] for n in names])
        klim = np.nanpercentile(np.abs(kv), pct)
        angs = {n: Wn[n]['angles'] - np.nanmean(Wn[n]['angles'], 1, keepdims=True) for n in names}
        alim = np.nanpercentile(np.abs(np.concatenate([a[np.isfinite(a)] for a in angs.values()])), pct)
        sv = np.concatenate([Wn[n]['D'].S_s.to_numpy() for n in names])
        slo, shi = np.nanpercentile(sv, [0.5, 99.5])
    tmax = max(_t(Wn[n]).max() for n in names)
    tmin = min(_t(Wn[n]).min() for n in names)
    fig = plt.figure(figsize=(18, height_per_worm * nrow + 1))
    gs = GridSpec(3 * nrow, 2, figure=fig, height_ratios=[1.0, 0.7, 0.55] * nrow, hspace=0.08, wspace=0.08,
                  top=1 - 0.6 / fig.get_figheight(), bottom=0.3 / fig.get_figheight(), left=0.06, right=0.88)
    ims = None
    for c, cn in enumerate(cols):
        for r, n in enumerate(cn):
            W = Wn[n]
            t = _t(W)
            ext = [t[0], t[-1]]
            a0, a1, a2 = (fig.add_subplot(gs[3 * r + i, c]) for i in range(3))
            ims = a0.imshow(W['kymo'].T, aspect='auto', cmap='RdBu_r', vmin=-klim, vmax=klim,
                            extent=[*ext, W['kymo'].shape[1], 0], interpolation='nearest')
            ima = a1.imshow(angs[n].T, aspect='auto', cmap='PuOr', vmin=-alim, vmax=alim,
                            extent=[*ext, angs[n].shape[1], 0], interpolation='nearest')
            _shade_states(a2, W)
            a2.plot(t, W['D'].S_s, c=GROUP_COLORS[W['group']], lw=1)
            a2.set_ylim(slo, shi)
            for a in (a0, a1, a2):
                a.set_xlim(t[0], t[-1])                # each worm fills its own axis
                a.tick_params(labelsize=6)
                if a is not a2 or r < len(cn) - 1:
                    a.set_xticklabels([])
            a0.set_yticks([])
            a1.set_yticks([])
            a0.set_ylabel(n, fontsize=8, rotation=0, ha='right', va='center', color=GROUP_COLORS[W['group']])
    fig.colorbar(ims, ax=fig.axes, fraction=0.012, pad=0.01, label=f'normalised dRR0 ({METHOD_LABELS[method]})')
    fig.colorbar(ima, ax=fig.axes, fraction=0.012, pad=0.04, label='body angle − mean (rad)')
    fig.suptitle(f'{METHOD_LABELS[method]}: 5-HT kymograph (one colour scale, ±{klim:.3g}) | body angle | '
                 f'normalised S    [left: g5ht, right: gfp]', fontsize=11, y=0.995)
    return fig


def trace_grid(worms: dict, methods=METHODS, shade=None, figsize=None, axes_fs=12):
    """Methods (rows) × worms (columns): normalised S_s over the forward/reverse raster, y shared within a row."""
    import matplotlib.pyplot as plt
    names = list(worms)
    figsize = figsize or (1.4 * len(names) + 1.5, 1.3 * len(methods) + 0.8)
    fig, axes = plt.subplots(len(methods), len(names), figsize=figsize, sharex='col', squeeze=False)
    for i, m in enumerate(methods):
        Wn = normalise_all(worms, m)
        sv = np.concatenate([W['D'].S_s.to_numpy() for W in Wn.values()])
        lo, hi = np.nanpercentile(sv, [0.5, 99.5])
        for j, n in enumerate(names):
            ax, W = axes[i, j], Wn[n]
            _shade_states(ax, W, alpha=0.3, shade=shade)
            ax.plot(_t(W), W['D'].S_s, c=GROUP_COLORS[W['group']], lw=1.0)
            ax.set_ylim(lo, hi)
            ax.set_xlim((_t(W)[0],_t(W)[-1]))
            ax.tick_params(labelsize=axes_fs)
            if j:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(n, fontsize=10, color=GROUP_COLORS[W['group']])
            if j == 0:
                ax.set_ylabel(METHOD_LABELS[m], fontsize=axes_fs)
    fig.suptitle('normalised S_s per method (rows share y)', fontsize=10)
    fig.tight_layout(h_pad=0.2, w_pad=0.1)
    return fig


TARGET_LABELS = {'is_reverse': 'reversal',
                 **{v: f'{BEHAVIOUR_VARS[v]} (instantaneous, low-passed)' for v in BEHAVIOUR_VARS},
                 **{int_col(v): f'{BEHAVIOUR_VARS[v]} integrated over {TAU_INT:g} s' for v in BEHAVIOUR_VARS}}


def score_figure(res: pd.DataFrame, targets=TARGETS, figsize=None):
    """Held-out scores: one panel per (target, metric), methods on x, the schemes side by side. Bar = mean over
    test worms; grey box = mean shift-null mean … 95th percentile of that scheme (chance); dots = test worms,
    filled when the worm beats its own null (p < 0.05), open otherwise."""
    import matplotlib.pyplot as plt
    panels = [(t, k) for t in targets for k in PRIMARY[t]]
    fig, axes = plt.subplots(len(panels), 1, figsize=figsize or (16, 3.4 * len(panels)), squeeze=False)
    schemes = list(SCHEME_COLORS)
    w = 0.84 / len(schemes)
    for ax, (target, k) in zip(axes[:, 0], panels):
        R = res[res.target == target]
        for j, m in enumerate(METHODS):
            for s_i, s in enumerate(schemes):
                v = R[(R.method == m) & (R.scheme == s)]
                x0 = j + (s_i - (len(schemes) - 1) / 2) * w
                if v.empty:
                    continue
                ax.bar(x0, v[k].mean(), width=0.9 * w, color=SCHEME_COLORS[s], alpha=0.6,
                       label=s if j == 0 else None)
                lo, hi = v[f'null_mean_{k}'].mean(), v[f'null_95_{k}'].mean()
                ax.add_patch(plt.Rectangle((x0 - 0.45 * w, lo), 0.9 * w, hi - lo, color='0.55', alpha=0.45, lw=0,
                                           zorder=2))
                sig = (v[f'p_{k}'] < 0.05).to_numpy()
                ax.scatter(np.full(sig.sum(), x0), v[k][sig], s=10, c='k', zorder=3)
                ax.scatter(np.full((~sig).sum(), x0), v[k][~sig], s=10, facecolors='w', edgecolors='k', lw=0.6,
                           zorder=3)
        ax.axhline(0.5 if k == 'auc' else 0, c='k', lw=0.6)
        if k == 'r2':
            lo = np.nanpercentile(R[k], 2) if R[k].notna().any() else -1
            ax.set_ylim(max(lo - 0.05, -1.0), None)
        ax.set_xticks(range(len(METHODS)), [METHOD_LABELS[m] for m in METHODS], fontsize=8)
        ax.set_ylabel(f"{TARGET_LABELS.get(target, target)}\n{k}", fontsize=8)
        ax.legend(fontsize=7, ncol=len(schemes), loc='upper right', title='train>test', title_fontsize=7)
    fig.suptitle('decoding from global S (lagged S_s, dS), held-out worms. Grey box = chance (shift-null mean … 95th '
                 'pct); filled dot = worm beats its own null (p < 0.05)', fontsize=10)
    fig.tight_layout()
    return fig


def honest_table(res: pd.DataFrame, method: str = 'z_pooled', metric: str = 'r') -> pd.DataFrame:
    """Per target and scheme: mean score, mean shift-null 95th percentile, mean excess over it and the fraction of
    test worms that beat their own null (p < 0.05)."""
    R = res[res.method == method]
    g = R.groupby(['target', 'scheme'], sort=False)
    return pd.DataFrame({metric: g[metric].mean(), 'null95': g[f'null_95_{metric}'].mean(),
                         'excess': g[f'excess_{metric}'].mean(),
                         'frac_sig': g[f'p_{metric}'].apply(lambda p: np.mean(p < 0.05)), 'n_worms': g.size()})


def tau_sweep_figure(res: pd.DataFrame, method: str = 'z_pooled', metric: str = 'r', figsize=(11, 4)):
    """Decoding score vs the integration time of the velocity target (0 = instantaneous): mean ± SEM over test
    worms per scheme, with the mean shift-null 95th percentile dashed."""
    import matplotlib.pyplot as plt
    R = res[(res.method == method) & res.target.str.startswith('vel')].copy()
    R['tau'] = R.target.map(sweep_tau)
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, sch in zip(axes, (('g5ht>g5ht', 'gfp>gfp', 'all>g5ht', 'all>gfp'), ('g5ht>gfp', 'gfp>g5ht'))):
        for s in sch:
            v = R[R.scheme == s].groupby('tau')
            mu, se = v[metric].mean(), v[metric].sem()
            ax.errorbar(mu.index, mu, se, c=SCHEME_COLORS[s], lw=1.6, marker='o', ms=4, capsize=2, label=s)
            ax.plot(mu.index, v[f'null_95_{metric}'].mean(), c=SCHEME_COLORS[s], ls='--', lw=0.9)
        ax.axhline(0, c='k', lw=0.5)
        ax.set_xscale('symlog', linthresh=5)
        ax.set_xticks(sorted(R.tau.unique()), [f'{t:g}' for t in sorted(R.tau.unique())])
        ax.set_xlabel('velocity integration time τ (s); 0 = instantaneous')
        ax.legend(fontsize=7)
    axes[0].set_title('within group and pooled', fontsize=9)
    axes[1].set_title('transfer between groups', fontsize=9)
    axes[0].set_ylabel(f'held-out {metric} (dashed = null 95th pct)')
    fig.suptitle(f'on which timescale does S carry velocity? ({METHOD_LABELS[method]})', fontsize=10)
    fig.tight_layout()
    return fig


def kernel_figure(kernels: dict, method: str, target: str, figsize=(12, 3.6)):
    """Readout kernels (standardised coefficients vs lag) of the whole-group g5ht and gfp fits, with the
    worm-bootstrap 5–95% band. Positive lag = the signal precedes the behaviour."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(FEATURES), figsize=figsize, sharey=True)
    for i, (ax, f) in enumerate(zip(axes, FEATURES)):
        for g in GROUPS:
            k = kernels.get(f'{method}|{target}|{g}')
            if k is None:
                continue
            b = kernels[f'{method}|{target}|{g}|boot'][:, i]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                lo, hi = np.nanpercentile(b, [5, 95], axis=0)
            ax.fill_between(DEC_LAGS_S, lo, hi, color=GROUP_COLORS[g], alpha=0.2, lw=0)
            ax.plot(DEC_LAGS_S, k[i], c=GROUP_COLORS[g], lw=1.6, label=g)
        ax.axhline(0, c='k', lw=0.5)
        ax.axvline(0, c='k', lw=0.5, ls=':')
        ax.set_xlabel('lag (s): ← signal after behaviour | signal before behaviour →')
        ax.set_title(f, fontsize=9)
    axes[0].set_ylabel('standardised coefficient')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'{target} readout kernels, {METHOD_LABELS[method]}', fontsize=10)
    fig.tight_layout()
    return fig


def prediction_figure(worms: dict, preds: dict, method: str, target: str = 'vel_lp', names=None, res=None,
                      shade=None, figsize=None):
    """Actual target (black) and the held-out within-group prediction (solid) on the left axis; the other
    group's model (dashed) on its own right axis, since its scale can be far off and would squash the rest.
    With ``res`` each panel shows the within-group r and its shift-null p."""
    import matplotlib.pyplot as plt
    names = list(names or worms)
    figsize = figsize or (15, 1.8 * len(names) + 0.6)
    fig, axes = plt.subplots(len(names), 1, figsize=figsize, squeeze=False)
    for ax, n in zip(axes[:, 0], names):
        W = worms[n]
        g = W['group']
        o = 'gfp' if g == 'g5ht' else 'g5ht'
        t = _t(W)
        _shade_states(ax, W, alpha=0.25, shade=shade)
        ax.plot(t, W['D'][target], c='k', lw=1, label=f'actual {target}')
        p = preds.get(f'{method}|{target}|{g}>{g}|{n}')
        if p is not None:
            ax.plot(t, p, c=GROUP_COLORS[g], lw=1.4, label=f'{g}-trained (held out)')
        p = preds.get(f'{method}|{target}|{o}>{g}|{n}')
        if p is not None:
            a2 = ax.twinx()
            a2.plot(t, p, c=GROUP_COLORS[o], lw=1.1, ls='--')
            a2.tick_params(labelsize=7, colors=GROUP_COLORS[o])
            a2.set_ylabel(f'{o}-trained', fontsize=7, color=GROUP_COLORS[o])
            ax.plot([], [], c=GROUP_COLORS[o], ls='--', label=f'{o}-trained (right axis)')
        tight_x(ax, t)
        if res is not None:
            r = res[(res.method == method) & (res.target == target) & (res.scheme == f'{g}>{g}') & (res.worm == n)]
            if len(r):
                r = r.iloc[0]
                ax.text(0.005, 0.95, f"within-group r = {r['r']:.2f} (null 95th {r['null_95_r']:.2f}, p = {r['p_r']:.3f})",
                        transform=ax.transAxes, fontsize=7, va='top', bbox=dict(fc='w', ec='none', alpha=0.7))
        ax.set_ylabel(n, fontsize=8, rotation=0, ha='right', va='center', color=GROUP_COLORS[g])
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc='upper right', ncol=3)
    axes[-1, 0].set_xlabel('time from encounter (s)')
    fig.suptitle(f'held-out predictions of {TARGET_LABELS.get(target, target)}, {METHOD_LABELS[method]}', fontsize=10)
    fig.tight_layout(h_pad=0.2)
    return fig


def lowpass_figure(worms: dict, name: str = None, figsize=(17, 9)):
    """Justify the low-pass cutoffs: top row, Welch PSD of each raw variable (thin = worms, thick = group mean)
    with the cutoff dashed; middle row, raw (grey) and filtered (colour) traces of one worm, each variable on its
    own axis; bottom row, the fraction of each worm's variance the filter removes."""
    import matplotlib.pyplot as plt
    from scipy.signal import welch
    raw = {'vel_lp': 'velocity', 'speed_lp': None, 'head_curv_lp': 'head_curv', 'head_move': None}
    cut = {'vel_lp': LP_CUTOFF_HZ['velocity'], 'speed_lp': LP_CUTOFF_HZ['velocity'],
           'head_curv_lp': LP_CUTOFF_HZ['head_curv'], 'head_move': LP_CUTOFF_HZ['head_move']}
    name = name or next(iter(worms))
    V = list(BEHAVIOUR_VARS)
    fig, axes = plt.subplots(3, len(V), figsize=figsize, gridspec_kw={'height_ratios': [1.2, 1, 0.9]})

    def raw_of(D, v):
        if v == 'speed_lp':
            return np.abs(D['velocity'].to_numpy(float))
        if v == 'head_move':
            from signal_behavior import _savgol
            return np.abs(_savgol(D['head_curv'].to_numpy(float), 5, D.attrs['dt'], deriv=1))
        return D[raw[v]].to_numpy(float)

    for j, v in enumerate(V):
        ax = axes[0, j]
        for g in GROUPS:
            P = []
            for n in by_group(worms, g):
                D = worms[n]['D']
                x = raw_of(D, v)
                x = np.nan_to_num(x - np.nanmean(x))
                f, p = welch(x, fs=1 / worms[n]['dt'], nperseg=128)      # one frequency grid for every worm
                P.append(p / p.sum())
                ax.semilogy(f, p / p.sum(), c=GROUP_COLORS[g], lw=0.5, alpha=0.4)
            ax.semilogy(f, np.mean(P, 0), c=GROUP_COLORS[g], lw=2, label=g)
        ax.axvline(cut[v], c='k', ls='--', lw=1, label=f'cutoff {cut[v]:g} Hz')
        ax.set_xlim(f[0], f[-1])
        ax.set_xlabel('frequency (Hz)')
        ax.set_title(f'{BEHAVIOUR_VARS[v]}: power spectrum (raw)', fontsize=9)
        ax.legend(fontsize=7)
        W = worms[name]
        D = W['D']
        t = _t(W)
        ax = axes[1, j]
        ax.plot(t, raw_of(D, v), c='0.65', lw=0.6, label='raw')
        ax.plot(t, D[v], c=GROUP_COLORS[W['group']], lw=1.3, label='filtered')
        tight_x(ax, t)
        ax.set_xlabel('time from encounter (s)')
        ax.set_ylabel(BEHAVIOUR_UNITS[v], fontsize=8)
        ax.set_title(f'{name}', fontsize=9)
        ax.legend(fontsize=7)
        ax = axes[2, j]
        for i, g in enumerate(GROUPS):
            fr = []
            for n in by_group(worms, g):
                D = worms[n]['D']
                x, y = raw_of(D, v), D[v].to_numpy(float)
                m = np.isfinite(x) & np.isfinite(y)
                fr.append(np.var(x[m] - y[m]) / np.var(x[m]) if m.sum() > 10 and np.var(x[m]) > 0 else np.nan)
            ax.scatter(np.full(len(fr), i) + np.linspace(-0.12, 0.12, len(fr)), fr, c=GROUP_COLORS[g], s=18)
        ax.set_xticks(range(len(GROUPS)), GROUPS)
        ax.set_xlim(-0.6, len(GROUPS) - 0.4)
        ax.set_ylim(0, 1)
        ax.set_ylabel('variance removed', fontsize=8)
    axes[0, 0].set_ylabel('relative power')
    fig.suptitle('low-pass filtering of the behaviour variables (zero-phase Butterworth, order 4, on the volume clock '
                 f'fs = {1 / worms[name]["dt"]:.2f} Hz)', fontsize=10)
    fig.tight_layout()
    return fig
