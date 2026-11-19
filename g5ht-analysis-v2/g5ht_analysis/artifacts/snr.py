"""What the preprocess ``snr_map`` measures, and whether it can select / weight voxels downstream (notebook 14).

Definition (``g5ht_processing.preproc.signal``, stage B3, per voxel, whole recording)::

    d  = Q / R0 - 1                     (dRR0: corrected ratio, unfiltered)
    df = lowpass(d, 0.3 Hz, 4th-order zero-phase Butterworth)   (dRR0_filtered)
    snr_map = var(df) / var(d - df)     ("low-passed / residual variance")

So it is a SLOW-TO-FAST POWER RATIO, not a signal-to-noise ratio in the usual sense. With a 1.876 Hz volume
rate (Nyquist 0.94 Hz), white noise puts ~32 % of its variance below 0.3 Hz, so pure noise gives snr ≈ 0.47
(preprocess excludes voxels below 0.6, the ``low_snr`` bit). Anything slow raises it, artifact or not:
5-HT, bleaching / drift, the encounter step, slow motion / posture artifacts, the shared whole-worm level.
If the noise is white with variance ``sigma²`` and the slow part has variance ``S`` (all below the cut),

    snr = (S + f_low sigma²) / (f_high sigma²)   ->   S / sigma² = f_high (snr - snr_null)

with f_low ≈ 0.29, f_high ≈ 0.64 the filter's white-noise fractions (``filter_fractions``; they do not sum to 1
because the zero-phase filter's two parts overlap at the cut) and snr_null = f_low / f_high ≈ 0.45-0.5 (measured
per worm with its own bad-frame gaps: ``f_null``)
which is the "excess" slow power in noise units (``excess_snr`` below; 0 for pure noise).

This module streams ``dRR0`` / ``dRR0_filtered`` one z-plane at a time and stores, per valid voxel:
  * the stored ``snr_map`` and a recomputation (sanity check), split halves (reliability), pre / post encounter
  * the numerator and denominator separately in dR/R0 units (slow SD, fast SD): amplitude-carrying
  * how much of the slow variance is very slow (< 0.01 Hz: drift, bleaching, the encounter step)
  * R² of the slow trace (analysis window) on: drift (t, t², in-sample) and, out-of-fold (blocked CV, fluctuations
    within each held-out block), the whole-worm level, behaviour (velocity, speed and their
    leaky integrals), artifact regressors (RFP temporal modes, posture PCs), and all together
  * per-half speed coupling (r and slope in dR/R0 per mm/s) inside the analysis window, for the selection test
  * mean slow traces of snr-decile voxel bins.

    from g5ht_analysis.artifacts import snr
    snr.build('worm001')                 # -> cache/snr/worm001.npz (Slurm: g5ht-analysis slurm snr --stage cache)
    W = snr.load_all()                   # name -> dict
"""
from __future__ import annotations

import os
import time

import numpy as np
from scipy.signal import lfilter

from ..common.paths import cache_dir
from ..common.registry import ALL

STUDY = 'snr'
LOWBAND_SPLIT_HZ = 0.01          # 'very slow' (< 100 s periods) vs behavioural timescale inside the 0.3 Hz band
TAUS_S = (3.0, 10.0, 30.0)       # leaky-integration times of velocity / speed regressors
SPEED_TAU_S = 5.0                # speed kernel for the per-voxel coupling (memory: tau ≈ 2-5 s fits best)
N_FOLDS = 5
RIDGE = 1.0                      # on standardised regressors
N_POSTURE_PC = 4
N_DECILES = 10
REG_SETS = ('drift', 'global', 'behaviour', 'artifact', 'all')
MAP_KEYS = ('snr_stored', 'snr_recomp', 'snr_A', 'snr_B', 'snr_pre', 'snr_post', 'snr_window', 'sd_slow', 'sd_fast',
            'frac_vslow', 'r_speed_A', 'r_speed_B', 'b_speed_A', 'b_speed_B') + tuple(f'r2_{k}' for k in REG_SETS)


def path(name: str) -> str:
    return os.path.join(cache_dir(STUDY), f'{name}.npz')


# ----------------------------------------------------------------------------- helpers
def white_null(frame_ok: np.ndarray, fps: float, cutoff: float, order: int, max_fill: int, n: int = 400,
               seed: int = 0) -> float:
    """snr of pure white noise pushed through the preprocess path (same bad-frame gaps, gap fill, filter)."""
    from g5ht_processing.preproc.temporal import interpolate_gaps, lowpass

    rng = np.random.default_rng(seed)
    x = rng.standard_normal((frame_ok.size, n)).astype(np.float32)
    x[~frame_ok] = np.nan
    xf, _ = interpolate_gaps(x, max_fill)
    lp = lowpass(xf, fps, cutoff, order)
    with np.errstate(all='ignore'):
        return float(np.nanmedian(np.nanvar(lp, 0) / np.nanvar(x - lp, 0)))


def _var_ratio(df, d, rows):
    """var(df) / var(d - df) over ``rows`` (NaN-aware), per column."""
    if rows.sum() < 20:
        return np.full(df.shape[1], np.nan, np.float32)
    with np.errstate(all='ignore'):
        a, b = df[rows], d[rows] - df[rows]
        return (np.nanvar(a, 0) / np.nanvar(b, 0)).astype(np.float32)


def _leaky(x, tau_s, fps):
    a = np.exp(-1.0 / (tau_s * fps))
    return lfilter([1 - a], [1, -a], np.nan_to_num(x - np.nanmean(x)))


def _lp(x, fps, cutoff, order):
    from g5ht_processing.preproc.temporal import lowpass
    return lowpass(np.asarray(x, np.float32), fps, cutoff, order)


def _blocked_cv_r2(X: np.ndarray, Y: np.ndarray, n_folds: int = N_FOLDS, ridge: float = RIDGE) -> np.ndarray:
    """Out-of-fold R² of the FLUCTUATIONS per column of Y (rows = time, contiguous blocks).

    Each held-out block is scored after removing its own mean from both data and prediction: a slow trace has a
    different level in every block, and a level offset is not what "does X explain the slow variance" asks
    (it would make almost every R² negative). NaN in Y are ignored (not fitted, not scored)."""
    T = Y.shape[0]
    M = np.isfinite(Y)
    ss_res = np.zeros(Y.shape[1]); ss_tot = np.zeros(Y.shape[1])
    edges = np.linspace(0, T, n_folds + 1).astype(int)
    for k in range(n_folds):
        te = np.zeros(T, bool)
        te[edges[k]:edges[k + 1]] = True
        tr = ~te
        mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-12
        Xt = (X[tr] - mx) / sx
        Xe = (X[te] - mx) / sx
        with np.errstate(all='ignore'):
            my = np.nanmean(Y[tr], 0)
        Yt = np.where(M[tr], Y[tr] - my, 0.0)
        B = np.linalg.solve(Xt.T @ Xt + ridge * np.eye(X.shape[1]), Xt.T @ Yt)
        P = Xe @ B
        Me = M[te]
        with np.errstate(all='ignore'):
            ye = Y[te] - np.nanmean(Y[te], 0)
            pe = P - np.where(Me, P, 0).sum(0) / np.maximum(Me.sum(0), 1)
        ss_res += np.where(Me, (ye - pe) ** 2, 0).sum(0)
        ss_tot += np.where(Me, ye ** 2, 0).sum(0)
    with np.errstate(all='ignore'):
        return (1 - ss_res / ss_tot).astype(np.float32)


def _insample_r2(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """In-sample R² (OLS with intercept) per column; for the 2-parameter drift only."""
    M = np.isfinite(Y)
    Xc = np.column_stack([np.ones(len(X)), X])
    with np.errstate(all='ignore'):
        mu = np.nanmean(Y, 0)
        Yf = np.where(M, Y, mu)
        B = np.linalg.lstsq(Xc, Yf, rcond=None)[0]
        res = np.where(M, Yf - Xc @ B, 0)
        return (1 - (res ** 2).sum(0) / np.where(M, (Y - mu) ** 2, 0).sum(0)).astype(np.float32)


def filter_fractions(fps: float, cutoff: float, order: int) -> tuple:
    """White-noise variance fractions in the numerator (|H|^4, zero-phase low-pass) and in the denominator
    ((1 - |H|^2)^2, the residual). They do not sum to 1: filtfilt's low-passed and residual parts overlap at the
    cut. A slow signal of variance S (all below the cut) adds S to the numerator only, so
    snr = (S + f_low sigma²) / (f_high sigma²)  ->  S / sigma² = f_high (snr - snr_null)."""
    from scipy.signal import butter, sosfreqz
    sos = butter(order, cutoff / (fps / 2), output='sos')
    _, h = sosfreqz(sos, worN=8192)
    h2 = np.abs(h) ** 2
    return float(np.mean(h2 ** 2)), float(np.mean((1 - h2) ** 2))


def _slope_r(x, Y):
    """Per-column OLS slope of Y on x and Pearson r (NaN in Y ignored)."""
    M = np.isfinite(Y)
    with np.errstate(all='ignore'):
        n = M.sum(0)
        xm = np.where(M, x[:, None], 0).sum(0) / n
        ym = np.nansum(Y, 0) / n
        xc = np.where(M, x[:, None] - xm, 0)
        yc = np.where(M, Y - ym, 0)
        sxy, sxx, syy = (xc * yc).sum(0), (xc ** 2).sum(0), (yc ** 2).sum(0)
        return (sxy / sxx).astype(np.float32), (sxy / np.sqrt(sxx * syy)).astype(np.float32)


# ----------------------------------------------------------------------------- per worm
def _window(name, t_s, enc):
    """Frames of the analysis window used downstream (prepare.PREP: post-encounter + t_skip; whole recording for
    controls without an encounter) and the per-volume behaviour of that window (cache/worms/<name>.npz)."""
    from ..common.prepare import PREP, load_worm

    W = load_worm(name)
    D = W['D']
    if enc is not None:
        keep = (t_s - t_s[enc]) >= PREP['t_skip_s']
    else:
        keep = np.ones(t_s.size, bool)
    if keep.sum() != len(D):
        raise RuntimeError(f'{name}: window {keep.sum()} frames but the worm cache has {len(D)} rows; rebuild cache/worms')
    return keep, D


def build(name: str, out: str = None, verbose: bool = True) -> str:
    from g5ht_processing.preproc import io
    from g5ht_processing.preproc.params import EXCL

    t0 = time.time()
    w = ALL[name]
    od = io.out_dir_from(w.nd2)
    pp = io.load_preprocessed(od)
    T, Z, H, Wd = pp.shape
    fps = float(pp.fps)
    prm = pp.meta.get('params', {})
    cutoff = float(prm.get('lowpass_hz', 0.3))
    order = int(prm.get('lowpass_order', 4))
    max_fill = int(round(float(prm.get('max_fill_s', 3.0)) * fps))
    t_s = np.asarray(pp.t_s, float)[:T]
    ok = np.asarray(pp.frame_ok, bool)[:T]
    enc = pp.encounter_frame
    valid = np.asarray(pp.valid_mask, bool)
    snr_stored = np.asarray(pp.snr_map, np.float32)
    excl = np.asarray(pp.exclude_reason).astype(np.int64)

    f_null = white_null(ok, fps, cutoff, order, max_fill)
    win, D = _window(name, t_s, enc)
    # rows: whole recording halves; pre / post encounter; analysis window
    okr = np.flatnonzero(ok)
    half_A = np.zeros(T, bool); half_A[okr[: okr.size // 2]] = True
    half_B = ok & ~half_A
    pre = ok & (np.arange(T) < enc) if enc is not None else np.zeros(T, bool)
    post = ok & win if enc is not None else np.zeros(T, bool)
    wrows = ok & win
    wi = np.flatnonzero(wrows)
    wA, wB = wi[: wi.size // 2], wi[wi.size // 2:]

    # regressors on the window rows (the downstream analysis window)
    vel = np.zeros(T); spd = np.zeros(T)
    vel[win] = D['velocity'].to_numpy(float); spd[win] = D['speed'].to_numpy(float)
    vel_w = np.nan_to_num(vel[win]); spd_w = np.nan_to_num(spd[win])
    beh = [_lp(vel_w, fps, cutoff, order), _lp(spd_w, fps, cutoff, order)]
    for tau in TAUS_S:
        beh += [_leaky(vel_w, tau, fps), _leaky(spd_w, tau, fps)]
    beh = np.column_stack(beh)
    spd_k = _leaky(spd_w, SPEED_TAU_S, fps)                              # per-voxel coupling regressor
    tt = (t_s[win] - t_s[win].mean()) / (t_s[win].std() + 1e-12)
    drift = np.column_stack([tt, tt ** 2])
    gsig = np.asarray(pp.global_signal, np.float32)[:T]
    glob = _lp(np.where(np.isfinite(gsig), gsig, np.nan), fps, cutoff, order)[win][:, None]
    art = []
    if pp.has('rfp_mode_t'):
        m = np.asarray(pp.rfp_mode_t, np.float32)[:T]
        m = m if m.shape[0] == T else m.T[:T]
        art.append(_lp(m, fps, cutoff, order)[win])
    if pp.has('beh_posture_pc'):
        pc = np.asarray(pp.beh_posture_pc, np.float32)[:T, :N_POSTURE_PC]
        art.append(_lp(pc, fps, cutoff, order)[win])
    art = np.nan_to_num(np.column_stack(art)) if art else np.zeros((win.sum(), 0))
    glob = np.nan_to_num(glob - np.nanmean(glob))
    XS = {'drift': drift, 'global': glob, 'behaviour': beh, 'artifact': art,
          'all': np.column_stack([drift, glob, beh, art])}
    wsel = wrows[win]                                                     # window rows that are good frames

    # snr deciles over valid voxels (stored map)
    qs = np.nanpercentile(snr_stored[valid], np.linspace(0, 100, N_DECILES + 1))
    dec_sum = np.zeros((N_DECILES, T)); dec_n = np.zeros((N_DECILES, T))

    maps = {k: np.full((Z, H, Wd), np.nan, np.float32) for k in MAP_KEYS}
    maps['snr_stored'] = np.where(valid, snr_stored, np.nan).astype(np.float32)
    A_d, A_f = pp.array('dRR0'), pp.array('dRR0_filtered')
    from g5ht_processing.preproc.temporal import interpolate_gaps, lowpass
    for z in range(Z):
        v = valid[z].reshape(-1)
        if not v.any():
            continue
        d = np.asarray(A_d[:T, z], np.float32).reshape(T, -1)[:, v]
        df = np.asarray(A_f[:T, z], np.float32).reshape(T, -1)[:, v]
        put = lambda k, x: maps[k][z].reshape(-1).__setitem__(v, x)  # noqa: E731
        put('snr_recomp', _var_ratio(df, d, ok))
        put('snr_A', _var_ratio(df, d, half_A))
        put('snr_B', _var_ratio(df, d, half_B))
        put('snr_pre', _var_ratio(df, d, pre))
        put('snr_post', _var_ratio(df, d, post))
        put('snr_window', _var_ratio(df, d, wrows))
        with np.errstate(all='ignore'):
            put('sd_slow', np.nanstd(df[ok], 0))
            put('sd_fast', np.nanstd(d[ok] - df[ok], 0))
            dff, _ = interpolate_gaps(df)
            vs = lowpass(dff, fps, LOWBAND_SPLIT_HZ, 2)
            put('frac_vslow', np.nanvar(np.where(ok[:, None], vs, np.nan), 0) / np.nanvar(df[ok], 0))
        Yw = np.where(wsel[:, None], df[win], np.nan)
        for k, X in XS.items():
            if X.shape[1]:
                put(f'r2_{k}', _insample_r2(X, Yw) if k == 'drift' else _blocked_cv_r2(X, Yw))
        for half, rows in (('A', wA), ('B', wB)):
            j = np.searchsorted(np.flatnonzero(win), rows)
            b, r = _slope_r(spd_k[j], df[rows])
            put(f'b_speed_{half}', b); put(f'r_speed_{half}', r)
        s = snr_stored[z].reshape(-1)[v]
        bi = np.clip(np.searchsorted(qs, s, side='right') - 1, 0, N_DECILES - 1)
        for b_ in range(N_DECILES):
            sel = bi == b_
            if sel.any():
                x = df[:, sel]
                dec_sum[b_] += np.nansum(x, 1); dec_n[b_] += np.isfinite(x).sum(1)
        if verbose and z % 10 == 0:
            print(f'  [{name}] z={z}/{Z}  {time.time() - t0:.0f}s', flush=True)
    with np.errstate(all='ignore'):
        dec_tr = (dec_sum / dec_n).astype(np.float32)

    out = out or path(name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, name=name, group=w.group, fps=fps, cutoff=cutoff, order=order, f_null=f_null,
                        T=T, enc=-1 if enc is None else int(enc), t_s=t_s, frame_ok=ok, window=win,
                        valid=valid, exclude_reason=excl, low_snr_bit=EXCL['low_snr'],
                        snr_all=snr_stored, decile_edges=qs, decile_traces=dec_tr,
                        speed_k=spd_k, global_signal=gsig, n_reg=np.array([XS[k].shape[1] for k in REG_SETS]),
                        **maps)
    if verbose:
        print(f'[snr] {name} ({w.group}) -> {out}  null snr {f_null:.3f}  {time.time() - t0:.0f}s')
    return out


# ----------------------------------------------------------------------------- loading
def load(name: str) -> dict:
    z = np.load(path(name), allow_pickle=False)
    out = {k: z[k] for k in z.files}
    for k in ('name', 'group'):
        out[k] = str(out[k])
    for k in ('fps', 'cutoff', 'f_null'):
        out[k] = float(out[k])
    out['enc'] = None if int(out['enc']) < 0 else int(out['enc'])
    out['f_low'], out['f_high'] = filter_fractions(out['fps'], out['cutoff'], int(out['order']))
    with np.errstate(all='ignore'):    # slow variance in units of the white-noise variance (0 for pure noise)
        out['excess_snr'] = (out['f_high'] * (out['snr_stored'] - out['f_null'])).astype(np.float32)
    return out


def load_all(names=None) -> dict:
    out, missing = {}, []
    for n in (names or ALL):
        if os.path.exists(path(n)):
            out[n] = load(n)
        else:
            missing.append(n)
    if missing:
        print(f'[snr.load_all] no cache for {missing} (g5ht-analysis slurm snr --stage cache)')
    return out
