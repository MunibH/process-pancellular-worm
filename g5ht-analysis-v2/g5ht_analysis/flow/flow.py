"""2-D optical flow of the z-projected g5HT pattern in the straightened worm frame.

Input: the valid-voxel z-projection of ``dRR0_filtered`` (max, the stored ``zmip``, or mean), 1.08 µm pixels, one
frame per volume (dt ≈ 0.533 s); GFP- and RFP-intensity projections through the identical pipeline are the
registration / optical-artifact nulls. Output: dense per-frame displacement fields d(t) between frames (t, t+k) for
the lags ``LAGS`` (px per k frames), converted to µm/s, with a forward-backward reliability mask; derived fields
(speed, direction, divergence, curl, flux, continuity budget), event-triggered fields with circular-shift nulls,
tracer advection and a noise control.

Conventions
    d[t, 0] = dy, d[t, 1] = dx (skimage order; image y points down, x = anterior→posterior, nose at x ≈ 33 px).
    u_x > 0 = posterior-ward, u_y > 0 = down the image.  curl = ∂u_y/∂x − ∂u_x/∂y in image coordinates.
    A lag-k displacement of pair (t, t+k) sits at time t + k·dt/2; ``align(F, k)`` attributes it to volume
    t + k//2 so that every event / state analysis works on volume indices.
    Synthetic calibration (tests/test_flow.py): TV-L1 recovers direction within 15° and speed within ~25 % for
    ≥ 0.25 px/pair, with a systematic ~15 % under-estimate for smooth Gaussian blobs (regularisation); pure noise
    gives a speed ∝ 1/k.
    Normalised signals: each smoothed frame is (S − mean)/scale with ``scale`` = within-support SD low-passed at
    ``SCALE_LP_HZ`` and floored at ``SCALE_FLOOR_MULT`` × noise floor, so a separable rise c(t)·φ(x) (brightness-
    constancy violation → spurious divergence) is removed before the solver; pattern-less frames get ok_frame=False.
    Integration: the data are 0.3 Hz low-passed, so adjacent frames are nearly identical and a 1-s lag sees a
    sub-pixel, noise-dominated change (first run: median speed ≈ the noise control at k = 2 for every smoothing).
    Each lag-k pair therefore compares two ``INTEGRATE[k]``-frame means (W = k/2: for the primary k = 8 → 4.3 s
    between two 2.1-s means), which raises a 0.7 µm/s motion to ≈ 2.8 px while the noise averages down; the
    "speed vs lag" curve then tests the integration itself (flat = motion, ∝ 1/k = noise).
    Display / coherence: the volume-aligned reliable field is averaged over ``WINDOW_S`` (vector mean) and its
    directional coherence C = |⟨u⟩| / ⟨|u|⟩ (1 = steady direction, → 0 random) masks arrows at ``COH_MIN``; the
    null for C is a synthetic noise *sequence* with the data's spatial and temporal correlation (noise_sequence).
    Front velocity: a release that brightens in place has no motion, so for "where does the signal change go" the
    outward-positive normal velocity of the iso-contours v_n = (∂S/∂t)/|∇S| (front_velocity) is computed on the
    raw signal; it is the only motion component brightness data constrain (aperture problem).

Heavy work (flow stages) runs under Slurm via ``g5ht-analysis slurm flow``; notebooks/09_flow_fields.ipynb reads the caches.
"""
from __future__ import annotations

import os
import subprocess
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage

from g5ht_processing.preproc.spatial import nan_gaussian

from ..behavior import scale_metrics as sm
from ..common import io as cio
from ..common import registry
from ..common.paths import REPO_ROOT, cache_dir, movie_dir
from ..common.prepare import add_behaviour_columns
from ..common.signals import fill_short_gaps as _fill_short_gaps, lowpass, savgol as _savgol
from ..common.stats import shift_idx as _shift_idx
from ..common.style import GROUP_COLORS, STATE_COLORS
from ..spatial import spatiotemporal as st

REPO = str(REPO_ROOT)

# ----------------------------------------------------------------------------- constants
CACHE_DIR = cache_dir('flow')                 # cache/flow (or $FLOW_CACHE_DIR)
MOVIE_DIR = movie_dir('flow')                 # movies/flow (or $FLOW_MOVIE_DIR)
PX_UM = 1.08                                  # binned pixel (µm); st.ap_um gives µm from the nose
DEFAULT_WORMS = registry.FLOW_WORMS           # worms.csv flow=1: worm001, worm002, worm004
# signal -> (projection kind of Session.projections, stat, normalise)
SIGNAL_SPEC = {
    'dRR0': ('dRR0_filtered', 'max', True),       # primary: stored zmip, per-frame normalised
    'dRR0_raw': ('dRR0_filtered', 'max', False),  # same frames, un-normalised (amplitude-driven divergence check)
    'dRR0_mean': ('dRR0_filtered', 'mean', True), # valid-voxel mean projection (conserved column integral: continuity)
    'gfp': ('gfp', 'max', True),                  # G/Gref − 1 projection (intensity null)
    'rfp': ('rfp', 'max', True),                  # R/Rref − 1 projection (registration / motion null)
}
SIGNALS = tuple(SIGNAL_SPEC)
SIGNAL_LABELS = {'dRR0': 'ΔR/R₀ (max z, normalised)', 'dRR0_raw': 'ΔR/R₀ (max z, raw)',
                 'dRR0_mean': 'ΔR/R₀ (mean z, normalised)', 'gfp': 'GFP intensity', 'rfp': 'RFP intensity'}
SIGNAL_COLORS = {'dRR0': '#1b7837', 'dRR0_raw': '#5aae61', 'dRR0_mean': '#00441b', 'gfp': '#e08214', 'rfp': '#b2182b',
                 'noise': '0.5'}
LAGS, LAG_PRIMARY = (1, 2, 4, 8, 16), 8       # frames; k = 1 is at the solver's precision floor (≈ 0.15 px measured)
INTEGRATE = {k: max(1, k // 2) for k in LAGS}  # frames averaged at each end of a lag-k pair (W = k/2)
WINDOW_S = 10.0                               # s: vector-mean window of the displayed field and of the coherence
COH_MIN = 0.5                                 # directional coherence needed to draw an arrow / count a pixel coherent
FRONT_SIGMA_T_S, FRONT_GRAD_MULT = 2.0, 2.0   # front velocity: temporal Gaussian (s) for ∂S/∂t, |∇S| threshold (× noise)
SIGMA_XY, SIGMA_T = 2.0, 0.0                  # px, frames (the data are already 0.3 Hz low-passed)
SWEEP_LAGS, SWEEP_XY = (2, 4, 8, 16), (1.0, 2.0, 3.0)   # sweep: lag × integration at σ_xy = 2, then σ_xy at the primary
SUPPORT_FRAC, MIN_Z, ERODE_PX = 0.8, 5, 3
SCALE_LP_HZ, SCALE_FLOOR_MULT = 0.1, 2.0
MIN_FINITE_FRAC = 0.9                         # finite fraction of the support a frame needs
TVL1 = dict(attachment=15.0, tightness=0.3, num_warp=5, num_iter=10, prefilter=False)
ILK = dict(radius=7, num_warp=10, gaussian=True, prefilter=False)
FB_ABS_PX, FB_REL = 0.3, 0.5                  # reliable: fb_err < max(FB_ABS_PX, FB_REL·|d|)
EVENT_WIN_S, EVENT_BASE_S, EVENT_RESP_S = (-10.0, 30.0), (-10.0, -2.0), (0.0, 20.0)
N_SHIFT, MIN_SHIFT_S = 200, 60.0
NOISE_REPS, NOISE_FRAMES = 3, 400
EXCLUDE_POOL = registry.EXCLUDE_POOL          # ctrl001: 72 s recording, no event statistics
STATES = {1: 'forward', 0: 'pause', -1: 'reverse'}
EVENTS = ('encounter', 'rise', 'fall', 'forward_on', 'forward_off', 'reverse_on', 'reverse_off', 'pump_on', 'bend')
EVENT_LABELS = {'encounter': 'food encounter', 'rise': '5-HT rise', 'fall': '5-HT fall', 'forward_on': 'forward onset',
                'forward_off': 'forward offset', 'reverse_on': 'reverse onset', 'reverse_off': 'reverse offset',
                'pump_on': 'pumping bout onset', 'bend': 'head-bend extreme'}
N_DIR_BINS = 16

PARAMS = dict(sigma_xy=SIGMA_XY, sigma_t=SIGMA_T, support_frac=SUPPORT_FRAC, min_z=MIN_Z, erode_px=ERODE_PX,
              scale_lp_hz=SCALE_LP_HZ, floor_mult=SCALE_FLOOR_MULT, lags=list(LAGS), integrate=[INTEGRATE[k] for k in LAGS],
              window_s=WINDOW_S, coh_min=COH_MIN, front_sigma_t_s=FRONT_SIGMA_T_S, front_grad_mult=FRONT_GRAD_MULT,
              method='tvl1', fb_abs_px=FB_ABS_PX, fb_rel=FB_REL, **{f'tvl1_{k}': v for k, v in TVL1.items()})


def git_hash() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return 'unknown'


# ----------------------------------------------------------------------------- loading
def load_fields(name: str, signals=SIGNALS) -> dict:
    """Projections of one worm (``signals`` ⊆ SIGNALS) with the behaviour table on the full volume axis.

    Returns dict(name, group, path, dt, T, t (s from encounter), enc, frame_ok, valid_n (H,W), S {signal: (T,H,W)},
    D (DataFrame: t, t_s, frame_ok, velocity, speed, pumping, head_curv, reversal, global per signal, + the
    norm_decode behaviour columns vel_lp / state / is_* / head_curv_lp / head_move), rois {name: (H,W) bool}).
    Uses common.recording.Recording (one worm per process: it touches G5HT_TAG)."""
    from g5ht_processing.preproc.access import aligned_time, roi_masks

    from ..common.recording import Recording as Session
    w = registry.ALL[name]
    path, group = w.nd2, w.group
    S = Session(path, tag='', raw=False)
    T = S.T
    t = aligned_time(S.pp)[:T]
    dt = float(np.nanmedian(np.diff(S.t_s[:T])))
    fields = {}
    for sig in signals:
        kind, stat, _ = SIGNAL_SPEC[sig]
        P = S.projections(kind)
        fields[sig] = np.asarray(P[(stat, True, 'z')][:T], np.float32)
    tr = S.traces()
    D = pd.DataFrame({'t': t, 't_s': S.t_s[:T], 'frame_ok': S.frame_ok[:T]})
    for c, src in (('velocity', 'velocity'), ('speed', 'speed'), ('pumping', 'pumping'),
                   ('head_curv', 'posture_head_curv'), ('reversal', 'reversal'), ('null_region', 'null_region_t'),
                   ('zncc_patch', 'zncc_patch_mean_t')):
        D[c] = tr[src].to_numpy(float)[:T] if src in tr else np.full(T, np.nan)
    if 'speed' not in tr:
        D['speed'] = np.abs(D['velocity'])
    add_behaviour_columns(D, dt, D['head_curv'].to_numpy(float))
    D.attrs['dt'] = dt
    masks, _, _ = roi_masks(S.out_dir, S.valid.shape, S.bin_hw)
    rois = {k: np.asarray(v).any(0) for k, v in masks.items()}
    return dict(name=name, group=group, path=path, dt=dt, T=T, t=t, enc=None if S.enc is None else int(S.enc),
                frame_ok=np.asarray(S.frame_ok[:T], bool), valid_n=S.valid.sum(0).astype(np.int16), S=fields, D=D,
                rois=rois)


# ----------------------------------------------------------------------------- preprocessing
def support_mask(S: np.ndarray, valid_n=None, frac: float = SUPPORT_FRAC, min_z: int = MIN_Z) -> np.ndarray:
    """(H,W) pixels finite in ≥ ``frac`` of the non-empty frames (and ≥ ``min_z`` valid planes if given)."""
    fin = np.isfinite(S)
    good = fin.reshape(S.shape[0], -1).any(1)
    m = fin[good].mean(0) >= frac if good.any() else np.zeros(S.shape[1:], bool)
    if valid_n is not None:
        m &= np.asarray(valid_n) >= min_z
    return m


def erode(mask: np.ndarray, px: int = ERODE_PX) -> np.ndarray:
    return ndimage.binary_erosion(mask, iterations=int(px)) if px > 0 else mask.copy()


def noise_floor(S: np.ndarray, support: np.ndarray, k: int = 1) -> float:
    """Noise SD of one frame from the lag-``k`` first difference: MAD(S[t+k] − S[t]) / 0.6745 / √2 over the support."""
    d = (S[k:] - S[:-k])[:, support]
    d = d[np.isfinite(d)]
    return float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2)) if d.size else np.nan


def prep_frames(S: np.ndarray, support: np.ndarray, dt: float, frame_ok=None, sigma_xy: float = SIGMA_XY,
                sigma_t: float = SIGMA_T, normalise: bool = True, scale_lp_hz: float = SCALE_LP_HZ,
                floor_mult: float = SCALE_FLOOR_MULT, min_finite: float = MIN_FINITE_FRAC) -> dict:
    """Solver-ready frames.

    NaN-aware Gaussian (σ_t, σ_xy, σ_xy) over the support (holes filled from neighbours), per-frame mean ``mu`` and
    SD inside the support, ``scale`` = low-passed SD floored at ``floor_mult`` × noise floor (normalised) or one
    global constant (raw), ``Sp`` = (Ss − mu)/scale with 0 outside the support and in unfillable holes, and
    ``ok_frame`` = frame_ok & finite fraction ≥ min_finite & (normalised: SD above the floor).
    Returns dict(Sp, Ss (smoothed physical frames, NaN outside support), mu, sd, scale, floor, noise, ok_frame,
    finite_frac)."""
    T = S.shape[0]
    X = np.where(support[None], S, np.nan).astype(np.float32)
    fin_frac = np.isfinite(X[:, support]).mean(1)
    Ss = nan_gaussian(X, (sigma_t, sigma_xy, sigma_xy), min_weight=0.3, keep_nan=False)
    Ss[:, ~support] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu = np.nanmean(Ss[:, support], 1)
        sd = np.nanstd(Ss[:, support], 1)
    noise = noise_floor(Ss, support, 1)
    ok = np.ones(T, bool) if frame_ok is None else np.asarray(frame_ok, bool).copy()
    ok &= fin_frac >= min_finite
    ok &= np.isfinite(mu) & np.isfinite(sd)
    if normalise:
        sd_lp = lowpass(np.where(ok, sd, np.nan), dt, scale_lp_hz)
        floor = floor_mult * noise
        scale = np.where(np.isfinite(sd_lp), np.maximum(sd_lp, floor), floor)
        ok &= np.isfinite(sd_lp) & (sd_lp > floor)
        Sp = (Ss - mu[:, None, None]) / scale[:, None, None]
    else:
        floor = floor_mult * noise
        c = float(np.nanmedian(sd[ok])) if ok.any() else 1.0
        scale = np.full(T, c, np.float32)
        Sp = (Ss - float(np.nanmedian(mu[ok]))) / c
    Sp = np.where(np.isfinite(Sp), Sp, 0.0).astype(np.float32)
    Sp[:, ~support] = 0.0
    return dict(Sp=Sp, Ss=Ss, mu=mu.astype(np.float32), sd=sd.astype(np.float32), scale=scale.astype(np.float32),
                floor=float(floor), noise=noise, ok_frame=ok, finite_frac=fin_frac.astype(np.float32),
                normalise=normalise)


# ----------------------------------------------------------------------------- flow
def flow_pair(a: np.ndarray, b: np.ndarray, method: str = 'tvl1', params: dict | None = None) -> np.ndarray:
    """Displacement (2,H,W) = [dy, dx] taking frame ``a`` (reference) onto ``b`` (moving): a feature at (y, x) in
    ``a`` is at (y + dy, x + dx) in ``b``."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    if method == 'tvl1':
        from skimage.registration import optical_flow_tvl1
        return optical_flow_tvl1(a, b, **(TVL1 if params is None else params)).astype(np.float32)
    if method == 'ilk':
        from skimage.registration import optical_flow_ilk
        return optical_flow_ilk(a, b, **(ILK if params is None else params)).astype(np.float32)
    if method == 'farneback':
        # cv2 ≥ 5 silently returns zeros for float input: quantise ±4 units to uint8
        import cv2
        q = lambda x: np.clip((x + 4.0) / 8.0 * 255.0, 0, 255).astype(np.uint8)  # noqa: E731
        p = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
        p.update(params or {})
        f = cv2.calcOpticalFlowFarneback(q(a), q(b), None, p['pyr_scale'], p['levels'], p['winsize'], p['iterations'],
                                         p['poly_n'], p['poly_sigma'], p['flags'])
        return np.stack([f[..., 1], f[..., 0]]).astype(np.float32)
    raise ValueError(method)


def fb_error(d_fwd: np.ndarray, d_bwd: np.ndarray) -> np.ndarray:
    """|d_fwd(x) + d_bwd(x + d_fwd(x))| (px), bilinear sampling of the backward field."""
    H, W = d_fwd.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    coords = [yy + d_fwd[0], xx + d_fwd[1]]
    bw = np.stack([ndimage.map_coordinates(d_bwd[i], coords, order=1, mode='nearest') for i in range(2)])
    return np.hypot(d_fwd[0] + bw[0], d_fwd[1] + bw[1]).astype(np.float32)


def pair_ok(ok_frame: np.ndarray, k: int) -> np.ndarray:
    """(T,) bool: pair (t, t+k) usable = every frame t..t+k is ok."""
    T = ok_frame.size
    out = np.zeros(T, bool)
    if T > k:
        w = np.lib.stride_tricks.sliding_window_view(ok_frame, k + 1).all(1)
        out[:T - k] = w
    return out


def integrate_frames(Sp: np.ndarray, ok_frame: np.ndarray, w: int) -> tuple:
    """Boxcar mean of ``w`` consecutive solver frames (frames t − w//2 … t + (w − 1)//2 → frame t; the pair
    (t, t + k) of integrated frames keeps its centre at t + k·dt/2 up to half a frame) and the frames whose whole
    window is ok. w ≤ 1 returns the inputs."""
    w = int(w)
    ok = np.asarray(ok_frame, bool)
    if w <= 1:
        return np.asarray(Sp, np.float32), ok
    Si = ndimage.uniform_filter1d(np.asarray(Sp, np.float32), w, axis=0, mode='nearest')
    okw = ndimage.uniform_filter1d(ok.astype(np.float32), w, axis=0, mode='constant', cval=0.0) > 1 - 1e-3
    return Si.astype(np.float32), okw


def running_mean(F: np.ndarray, n: int, min_frac: float = 0.3) -> np.ndarray:
    """Centred running mean over time of a (T, ...) field with NaN treated as missing (NaN where fewer than
    ``min_frac`` of the window is defined)."""
    fin = np.isfinite(F)
    num = ndimage.uniform_filter1d(np.where(fin, F, 0).astype(np.float32), n, axis=0, mode='nearest')
    den = ndimage.uniform_filter1d(fin.astype(np.float32), n, axis=0, mode='nearest')
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > min_frac, num / den, np.nan).astype(np.float32)


def window_mean_flow(u_x: np.ndarray, u_y: np.ndarray, dt: float, window_s: float = WINDOW_S, mask=None,
                     min_frac: float = 0.3) -> dict:
    """Time-integrated field: centred running *vector* mean of volume-aligned (T,H,W) fields over ``window_s``
    (NaN samples = missing, e.g. unreliable pixels), the mean sample speed ⟨|u|⟩ and the directional coherence
    C = |⟨u⟩| / ⟨|u|⟩ (1 = every sample points the same way, → 0 for random directions; a noise field whose
    consecutive pairs share frames is not 0, hence the noise_sequence null). NaN where fewer than ``min_frac`` of
    the window is defined. Returns dict(u_x, u_y, speed = |⟨u⟩|, mean_abs, coh, frac, n)."""
    n = max(3, int(round(window_s / dt)))
    fin = np.isfinite(u_x) & np.isfinite(u_y)
    if mask is not None:
        fin &= np.asarray(mask, bool)[None]

    def f(A):
        return ndimage.uniform_filter1d(np.where(fin, A, 0).astype(np.float32), n, axis=0, mode='nearest')
    den = f(np.ones_like(u_x, np.float32))
    with np.errstate(invalid='ignore', divide='ignore'):
        ux, uy, ma = f(u_x) / den, f(u_y) / den, f(np.hypot(u_x, u_y)) / den
        sp = np.hypot(ux, uy)
        coh = sp / ma
    bad = ~(den >= min_frac)
    for A in (ux, uy, ma, sp, coh):
        A[bad] = np.nan
    return dict(u_x=ux.astype(np.float32), u_y=uy.astype(np.float32), speed=sp.astype(np.float32),
                mean_abs=ma.astype(np.float32), coh=coh.astype(np.float32), frac=den.astype(np.float32), n=int(n))


def _flow_block(Sp, ts, k, method, params, backward):
    out = []
    for t in ts:
        d = flow_pair(Sp[t], Sp[t + k], method, params)
        e = fb_error(d, flow_pair(Sp[t + k], Sp[t], method, params)) if backward else None
        out.append((t, d, e))
    return out


def flow_stack(Sp: np.ndarray, ok_frame: np.ndarray, k: int, method: str = 'tvl1', params: dict | None = None,
               jobs: int = 1, backward: bool = True, block: int = 50, w: int = 1) -> dict:
    """Displacements of every usable pair (t, t+k) of ``w``-frame integrated frames (integrate_frames): dict(d
    (T,2,H,W) float32 px per k frames, NaN where undefined or where any frame of either window is bad; fb_err
    (T,H,W) or None; ok (T,) pair usable; k; w)."""
    Sp, ok_frame = integrate_frames(Sp, ok_frame, w)
    T, H, W = Sp.shape
    ok = pair_ok(ok_frame, k)
    ts = np.flatnonzero(ok)
    d = np.full((T, 2, H, W), np.nan, np.float32)
    e = np.full((T, H, W), np.nan, np.float32) if backward else None
    blocks = [ts[i:i + block] for i in range(0, ts.size, block)]
    if jobs > 1 and len(blocks) > 1:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=jobs)(delayed(_flow_block)(Sp, b, k, method, params, backward) for b in blocks)
    else:
        res = [_flow_block(Sp, b, k, method, params, backward) for b in blocks]
    for blk in res:
        for t, dd, ee in blk:
            d[t] = dd
            if backward:
                e[t] = ee
    return dict(d=d, fb_err=e, ok=ok, k=int(k), w=int(w), method=method)


def reliable(fb_err: np.ndarray, d: np.ndarray, abs_px: float = FB_ABS_PX, rel: float = FB_REL) -> np.ndarray:
    """(T,H,W) bool: forward-backward error below max(abs_px, rel·|d|)."""
    mag = np.hypot(d[:, 0], d[:, 1])
    with np.errstate(invalid='ignore'):
        return np.isfinite(fb_err) & (fb_err < np.maximum(abs_px, rel * mag))


def to_um_s(d: np.ndarray, k: int, dt: float) -> tuple:
    """(u_x, u_y) in µm/s from a (T,2,H,W) displacement in px per k frames."""
    f = PX_UM / (k * dt)
    return d[:, 1] * f, d[:, 0] * f


def align(F: np.ndarray, k: int) -> np.ndarray:
    """Attribute the lag-k pair field F[t] (time t + k·dt/2) to volume t + k//2: A[i] = F[i − k//2], NaN-padded."""
    s = k // 2
    if s == 0:
        return F
    A = np.full_like(F, np.nan)
    A[s:] = F[:-s]
    return A


# ----------------------------------------------------------------------------- derived fields
def _grad(F: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    """Central-difference gradient (per µm) along ``axis`` (1 = y, 2 = x) of a (T,H,W) field, 0-filled outside
    ``mask`` first so NaN holes never propagate; the caller masks the result with the eroded support."""
    Z = np.where(np.isfinite(F) & mask[None], F, 0.0).astype(np.float32)
    return np.gradient(Z, PX_UM, axis=axis).astype(np.float32)


def derived(u_x: np.ndarray, u_y: np.ndarray, Ss: np.ndarray, support: np.ndarray, dt: float, k: int,
            erode_px: int = ERODE_PX, continuity: bool = True) -> dict:
    """Per-pair derived fields on the eroded support (NaN elsewhere), units µm, s and the signal's own unit:
    speed, direction (rad, 0 = posterior-ward, +π/2 = image-down), div (1/s), curl (1/s), and with ``continuity``
    (needs the smoothed physical frames ``Ss``) J_x, J_y (signal·µm/s), dSdt, adv = −∇·(S u), transport = −u·∇S,
    compress = −S ∇·u, resid = dSdt − adv and the per-frame advective R² ``r2_adv_t``."""
    T = u_x.shape[0]
    m = erode(support, erode_px)
    out = {'mask': m}
    out['speed'] = np.where(m[None], np.hypot(u_x, u_y), np.nan).astype(np.float32)
    out['direction'] = np.where(m[None], np.arctan2(u_y, u_x), np.nan).astype(np.float32)
    dux_dx, dux_dy = _grad(u_x, support, 2), _grad(u_x, support, 1)
    duy_dx, duy_dy = _grad(u_y, support, 2), _grad(u_y, support, 1)
    out['div'] = np.where(m[None], dux_dx + duy_dy, np.nan).astype(np.float32)
    out['curl'] = np.where(m[None], duy_dx - dux_dy, np.nan).astype(np.float32)
    valid_t = np.isfinite(u_x).reshape(T, -1).any(1)
    out['ok'] = valid_t
    if continuity and Ss is not None:
        Sm = np.full_like(Ss, np.nan)
        dS = np.full_like(Ss, np.nan)
        Sm[:T - k] = 0.5 * (Ss[k:] + Ss[:-k])
        dS[:T - k] = (Ss[k:] - Ss[:-k]) / (k * dt)
        Jx, Jy = Sm * u_x, Sm * u_y
        adv = -(_grad(Jx, support, 2) + _grad(Jy, support, 1))
        transport = -(u_x * _grad(Sm, support, 2) + u_y * _grad(Sm, support, 1))
        for key, v in (('J_x', Jx), ('J_y', Jy), ('dSdt', dS), ('adv', adv), ('transport', transport),
                       ('compress', -Sm * (dux_dx + duy_dy))):
            out[key] = np.where(m[None], v, np.nan).astype(np.float32)
        out['resid'] = out['dSdt'] - out['adv']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            num = np.nansum(out['resid'][:, m] ** 2, 1)
            den = np.nansum(out['dSdt'][:, m] ** 2, 1)
            r2 = np.where(den > 0, 1 - num / den, np.nan)
        r2[~valid_t] = np.nan
        out['r2_adv_t'] = r2.astype(np.float32)
        out['r2_adv'] = float(1 - np.nansum(num[valid_t]) / np.nansum(den[valid_t])) if valid_t.any() else np.nan
    return out


def grad_noise_rms(noise_sd: float, sigma_xy: float = SIGMA_XY, shape=(66, 166), seed: int = 0) -> float:
    """RMS gradient magnitude (per µm) of a σ_xy-smoothed white field scaled to SD ``noise_sd`` (Monte-Carlo)."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 1, shape).astype(np.float32)
    if sigma_xy > 0:
        e = ndimage.gaussian_filter(e, sigma_xy)
    e *= noise_sd / max(float(e.std()), 1e-12)
    gy, gx = np.gradient(e, PX_UM)
    return float(np.sqrt(np.mean(gx ** 2 + gy ** 2)))


def front_velocity(X: np.ndarray, support: np.ndarray, dt: float, frame_ok=None, sigma_t_s: float = FRONT_SIGMA_T_S,
                   grad_mult: float = FRONT_GRAD_MULT, erode_px: int = ERODE_PX, sigma_xy: float = SIGMA_XY) -> dict:
    """Front (normal) velocity of the iso-contours of the solver frames ``X`` (prep_frames' ``Sp``: the smoothed
    signal, normalised or affinely rescaled — v_n is invariant to a global scale and offset, so only the per-frame
    normalisation matters: it removes the spreading of a pattern that merely brightens) — the motion a brightness
    change *does* define. A contour S = c moves at v = −(∂S/∂t) ∇S/|∇S|²; reported outward-positive along the unit
    down-gradient n̂ = −∇S/|∇S|: v_n = (∂S/∂t)/|∇S| > 0 where a bright region is spreading / growing (its contours
    move toward lower S), < 0 where it recedes; (fx, fy) = v_n · n̂. Only this component exists (aperture problem)
    and it is only defined where |∇S| > ``grad_mult`` × the gradient RMS of smoothed noise (``grad_ok``; noise SD
    from the lag-1 differential of ``X`` divided by √(√π σ_t) for the temporal smoothing, assuming ≈2-frame noise
    correlation). ∂S/∂t from a temporal Gaussian of ``sigma_t_s`` seconds (frames with ``frame_ok`` False are
    filled from their neighbours, then NaN again). Units µm/s.
    Returns dict(v_n, fx, fy, grad_ok, grad_mag, dSdt, St, grad_noise, noise_sd, mask)."""
    T = X.shape[0]
    m = erode(support, erode_px)
    st_ = sigma_t_s / dt
    ok_t = np.ones(T, bool) if frame_ok is None else np.asarray(frame_ok, bool)
    X = np.where(support[None] & ok_t[:, None, None], X, np.nan).astype(np.float32)
    noise_sd = noise_floor(X, support, 1)
    St = nan_gaussian(X, (st_, 0, 0), min_weight=0.3, keep_nan=False) if st_ > 0 else X.copy()
    St = np.where(support[None] & np.isfinite(St), St, 0.0).astype(np.float32)
    dS = np.gradient(St, dt, axis=0).astype(np.float32)
    gx, gy = _grad(St, support, 2), _grad(St, support, 1)
    gm = np.hypot(gx, gy)
    g_noise = grad_noise_rms(noise_sd / np.sqrt(max(1.0, np.sqrt(np.pi) * st_)), sigma_xy, X.shape[1:])
    ok = m[None] & (gm > grad_mult * g_noise) & ok_t[:, None, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        v_n = np.where(ok, dS / gm, np.nan).astype(np.float32)
        fx = np.where(ok, -v_n * gx / gm, np.nan).astype(np.float32)
        fy = np.where(ok, -v_n * gy / gm, np.nan).astype(np.float32)
    St[:, ~support] = np.nan
    return dict(v_n=v_n, fx=fx, fy=fy, grad_ok=ok, grad_mag=np.where(m[None], gm, np.nan).astype(np.float32),
                dSdt=np.where(m[None], dS, np.nan).astype(np.float32), St=St, grad_noise=float(g_noise),
                noise_sd=float(noise_sd), mask=m)


def front_summaries(fr: dict, dt: float, state: np.ndarray, window_s: float = WINDOW_S) -> dict:
    """Cheap per-signal statistics of a front_velocity result: |v_n| table on defined pixels, per-frame mean /
    mean-|.| series, A-P kymographs, time-mean maps, state means, and the window-mean (running_mean) v_n series."""
    m = fr['mask']
    v, ok = fr['v_n'], fr['grad_ok']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        absv = np.abs(v)
        out = dict(abs_speed=speed_table(fr['fx'], fr['fy'], m), defined_frac=float(np.nanmean(ok[:, m])),
                   grad_noise=fr['grad_noise'])
        out['series'] = {'v_n': nanmean_mask(v, m), 'abs_v_n': nanmean_mask(absv, m),
                         'defined_frac': ok[:, m].mean(1).astype(np.float32), 'dSdt': nanmean_mask(fr['dSdt'], m)}
        out['series']['v_n_w'] = running_mean(out['series']['v_n'], max(3, int(round(window_s / dt))))
        out['kymo'] = {'v_n': ap_kymo(v, m), 'abs_v_n': ap_kymo(absv, m), 'fx': ap_kymo(fr['fx'], m), 'dSdt': ap_kymo(fr['dSdt'], m)}
        out['mean_maps'] = {'v_n': np.nanmean(v, 0).astype(np.float32), 'abs_v_n': np.nanmean(absv, 0).astype(np.float32),
                            'defined': np.nanmean(np.where(m[None], ok.astype(np.float32), np.nan), 0),
                            'fx': np.nanmean(fr['fx'], 0).astype(np.float32), 'fy': np.nanmean(fr['fy'], 0).astype(np.float32)}
        out['state_fields'] = state_mean_fields({'v_n': v, 'abs_v_n': absv, 'fx': fr['fx'], 'fy': fr['fy']}, state)
    return out


def nanmean_mask(F: np.ndarray, mask: np.ndarray, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        X = np.where(mask[None] if F.ndim == 3 else mask, F, np.nan)
        return np.nanmean(X, axis=(1, 2) if (axis is None and F.ndim == 3) else axis)


def ap_kymo(F: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(T,W) NaN-mean over y of a (T,H,W) field inside ``mask``."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.where(mask[None], F, np.nan), axis=1).astype(np.float32)


def coarse_ap(K: np.ndarray, x_support: np.ndarray, n: int = st.COARSE) -> tuple:
    """(T,B) coarse A-P bins of a (T,W) kymograph via spatiotemporal.coarsen, and their centres (µm from nose)."""
    starts = st.coarse_edges(x_support, n)
    return st.coarsen(K, starts, n)


def roi_series(fields: dict, rois: dict, mask: np.ndarray) -> pd.DataFrame:
    """Per-frame mean of every (T,H,W) entry of ``fields`` inside each ROI ∩ mask: columns '<roi>:<field>'."""
    cols = {}
    for rn, r in rois.items():
        mm = np.asarray(r, bool) & mask
        if mm.sum() < 5:
            continue
        for fn, F in fields.items():
            cols[f'{rn}:{fn}'] = nanmean_mask(F, mm)
    return pd.DataFrame(cols)


def state_mean_fields(fields: dict, state: np.ndarray) -> dict:
    """Mean of every (T,H,W) field (already aligned to volumes) per locomotor state: {state: {field: (H,W), n}}."""
    out = {}
    for k, nm in STATES.items():
        sel = np.isfinite(state) & (state == k)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            out[nm] = {fn: np.nanmean(F[sel], 0).astype(np.float32) if sel.any() else np.full(F.shape[1:], np.nan, np.float32)
                       for fn, F in fields.items()}
        out[nm]['n'] = int(sel.sum())
    return out


def direction_hist(u_x: np.ndarray, u_y: np.ndarray, mask: np.ndarray, sel=None, n_bins: int = N_DIR_BINS) -> np.ndarray:
    """Speed-weighted histogram of flow direction (bins over [−π, π), 0 = posterior-ward) on ``mask``, frames ``sel``."""
    ux = u_x[sel] if sel is not None else u_x
    uy = u_y[sel] if sel is not None else u_y
    ux, uy = ux[:, mask], uy[:, mask]
    ok = np.isfinite(ux) & np.isfinite(uy)
    ang, w = np.arctan2(uy[ok], ux[ok]), np.hypot(ux[ok], uy[ok])
    h, _ = np.histogram(ang, bins=n_bins, range=(-np.pi, np.pi), weights=w)
    return h.astype(np.float32)


def dir_bin_centres(n_bins: int = N_DIR_BINS) -> np.ndarray:
    e = np.linspace(-np.pi, np.pi, n_bins + 1)
    return 0.5 * (e[1:] + e[:-1])


# ----------------------------------------------------------------------------- noise and agreement
def noise_control(Sp: np.ndarray, ok_frame: np.ndarray, support: np.ndarray, k: int, dt: float,
                  method: str = 'tvl1', params: dict | None = None, n_rep: int = NOISE_REPS,
                  n_frames: int = NOISE_FRAMES, seed: int = 0, erode_px: int = ERODE_PX,
                  sigma_xy: float = SIGMA_XY, noise_lag: int | None = None) -> dict:
    """Pure-noise flow: between frame t + ε₁ and t + ε₂ with independent noise draws that have the same spatial
    correlation (Gaussian σ_xy, as the data were smoothed) and the differential SD measured on ``Sp`` at lag
    ``noise_lag`` (default k) inside the support. At lag k the first difference also contains real change, so the
    lag-k estimate is an upper bound on the noise speed; ``noise_lag`` = 1 (or = the integration width w when
    ``Sp`` holds integrated frames: adjacent non-overlapping windows) gives the lower bound (the two together
    bracket the noise floor). The shared frame anchors the solver, so on pattern-less data the control is low by up
    to ~2× (tests); with a real pattern the shared part is the pattern and the bias vanishes. Returns speed (µm/s)
    quantiles over frames × pixels on the eroded support, and the per-frame median."""
    rng = np.random.default_rng(seed)
    m = erode(support, erode_px)
    sd = noise_floor(Sp, support, k if noise_lag is None else noise_lag)   # per-frame noise: two draws differ by that SD
    ts = np.flatnonzero(ok_frame)
    ts = rng.choice(ts, min(n_frames, ts.size), replace=False) if ts.size else ts

    def draw():
        e = rng.normal(0, 1, Sp.shape[1:]).astype(np.float32)
        if sigma_xy > 0:
            e = ndimage.gaussian_filter(e, sigma_xy)
        e *= sd / max(float(e[support].std()), 1e-12)
        return e * support
    sp, per_frame = [], []
    for t in ts:
        for _ in range(n_rep):
            d = flow_pair(Sp[t] + draw(), Sp[t] + draw(), method, params)
            s = np.hypot(d[0], d[1])[m] * PX_UM / (k * dt)
            sp.append(s)
            per_frame.append(np.median(s))
    sp = np.concatenate(sp) if sp else np.array([np.nan])
    return dict(k=int(k), noise_sd=float(sd), n_frames=int(ts.size), n_rep=int(n_rep), sigma_xy=float(sigma_xy),
                q50=float(np.nanmedian(sp)), q90=float(np.nanpercentile(sp, 90)), q99=float(np.nanpercentile(sp, 99)),
                per_frame=np.array(per_frame, np.float32), frames=ts.astype(np.int32))


def noise_sequence(Sp: np.ndarray, ok_frame: np.ndarray, support: np.ndarray, k: int, dt: float, w: int = 1,
                   method: str = 'tvl1', params: dict | None = None, n_frames: int = 160, n_base: int = 2,
                   window_s: float = WINDOW_S, coh_min: float = COH_MIN, seed: int = 0, erode_px: int = ERODE_PX,
                   sigma_xy: float = SIGMA_XY, jobs: int = 1) -> dict:
    """Null for the time-integrated statistics. ``n_base`` fixed data frames each get an ``n_frames``-long noise
    *sequence* with the data's spatial (Gaussian σ_xy) and temporal correlation — AR(1) with ρ from the lag-1 and
    lag-2 differential SDs of ``Sp`` (d₂²/d₁² = 1 + ρ; per-frame SD σ = d₁/√(1 − ρ)) — then the sequence is
    integrated over ``w`` frames, solved at lag k pair by pair exactly like the data, and window-averaged over
    ``window_s``. Returns the pure-noise speed quantiles pair-wise (q50, q90) and after the window mean (wm_q50,
    wm_q90) and the coherence distribution (coh_q50, coh_q90, coh_frac = fraction ≥ coh_min) on the eroded support.
    Like noise_control, the shared base frame anchors the solver (control low by up to ~2× on pattern-less data)."""
    rng = np.random.default_rng(seed)
    m = erode(support, erode_px)
    d1, d2 = noise_floor(Sp, support, 1), noise_floor(Sp, support, 2)
    rho = float(np.clip(d2 ** 2 / d1 ** 2 - 1.0, 0.0, 0.95)) if np.isfinite(d1) and d1 > 0 else 0.0
    sigma = float(d1 / np.sqrt(1.0 - rho)) if np.isfinite(d1) else 0.0
    ts = np.flatnonzero(ok_frame)
    if ts.size == 0 or not np.isfinite(sigma):
        return dict(k=int(k), w=int(w), rho=rho, sigma=sigma, n_frames=0, n_base=0, q50=np.nan, q90=np.nan,
                    wm_q50=np.nan, wm_q90=np.nan, coh_q50=np.nan, coh_q90=np.nan, coh_frac=np.nan, window_s=window_s)
    bases = ts[np.linspace(0, ts.size - 1, n_base + 2)[1:-1].round().astype(int)] if ts.size > n_base else ts[:n_base]

    def draw():
        e = rng.normal(0, 1, Sp.shape[1:]).astype(np.float32)
        if sigma_xy > 0:
            e = ndimage.gaussian_filter(e, sigma_xy)
        return e / max(float(e[support].std()), 1e-12) * support
    sp, wm_sp, coh = [], [], []
    for b in bases:
        X = np.empty((n_frames,) + Sp.shape[1:], np.float32)
        e = draw()
        for i in range(n_frames):
            if i:
                e = rho * e + np.sqrt(1 - rho ** 2) * draw()
            X[i] = Sp[b] + sigma * e
        f = flow_stack(X, np.ones(n_frames, bool), k, method, params, jobs=jobs, backward=False, w=w)
        ux, uy = to_um_s(f['d'], k, dt)
        ux, uy = np.where(m[None], ux, np.nan), np.where(m[None], uy, np.nan)
        s = np.hypot(ux, uy)[f['ok']][:, m]
        sp.append(s[np.isfinite(s)])
        W_ = window_mean_flow(align(ux, k), align(uy, k), dt, window_s, m)
        good = np.isfinite(W_['coh'][:, m])
        wm_sp.append(W_['speed'][:, m][good])
        coh.append(W_['coh'][:, m][good])
    sp, wm_sp, coh = (np.concatenate(x) if x else np.array([np.nan]) for x in (sp, wm_sp, coh))
    return dict(k=int(k), w=int(w), rho=rho, sigma=sigma, n_frames=int(n_frames), n_base=int(len(bases)),
                q50=float(np.nanmedian(sp)), q90=float(np.nanpercentile(sp, 90)),
                wm_q50=float(np.nanmedian(wm_sp)), wm_q90=float(np.nanpercentile(wm_sp, 90)),
                coh_q50=float(np.nanmedian(coh)), coh_q90=float(np.nanpercentile(coh, 90)),
                coh_frac=float(np.nanmean(coh >= coh_min)), window_s=float(window_s), bases=bases.astype(np.int32))


def speed_table(u_x: np.ndarray, u_y: np.ndarray, mask: np.ndarray, rel=None) -> dict:
    """Median / 90th / mean speed over all (frame, pixel) samples on ``mask`` (∩ rel), and the per-frame median."""
    sp = np.hypot(u_x, u_y)
    sel = mask[None] & np.isfinite(sp) & (rel if rel is not None else True)
    v = sp[sel]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        pf = np.nanmedian(np.where(sel, sp, np.nan).reshape(sp.shape[0], -1), 1)
    return dict(q50=float(np.median(v)) if v.size else np.nan, q90=float(np.percentile(v, 90)) if v.size else np.nan,
                mean=float(v.mean()) if v.size else np.nan, n=int(v.size), per_frame=pf.astype(np.float32))


def coherence(ux_a, uy_a, ux_b, uy_b, mask: np.ndarray) -> np.ndarray:
    """Per-frame cosine similarity between two vector fields on ``mask`` (NaN where either is undefined)."""
    A = np.stack([ux_a[:, mask], uy_a[:, mask]], -1)
    B = np.stack([ux_b[:, mask], uy_b[:, mask]], -1)
    ok = np.isfinite(A).all(-1) & np.isfinite(B).all(-1)
    A, B = np.where(ok[..., None], A, 0), np.where(ok[..., None], B, 0)
    num = (A * B).sum((1, 2))
    den = np.sqrt((A ** 2).sum((1, 2)) * (B ** 2).sum((1, 2)))
    with np.errstate(invalid='ignore', divide='ignore'):
        c = np.where(den > 0, num / den, np.nan)
    c[ok.sum(1) < 10] = np.nan
    return c.astype(np.float32)


# ----------------------------------------------------------------------------- events
def offsets(state: np.ndarray, k: int, dt: float, min_dur_s: float = 1.0, min_sep_s: float = 10.0) -> np.ndarray:
    """First frame after a run of ``state == k`` lasting ≥ min_dur_s (mirror of scale_metrics.onsets)."""
    s = (state == k).astype(int)
    starts = np.flatnonzero(np.diff(np.r_[0, s]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[s, 0]) == -1)
    keep = ends[(ends - starts + 1) >= max(1, int(round(min_dur_s / dt)))] + 1
    keep = keep[keep < state.size]
    out, last = [], -np.inf
    for i in keep:
        if i - last >= min_sep_s / dt:
            out.append(i)
            last = i
    return np.array(out, int)


def global_trace(Ss: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return nanmean_mask(Ss, mask).astype(np.float32)


def rise_fall_events(g: np.ndarray, dt: float, smooth_s: float = 8.0, prominence_sd: float = 1.0,
                     min_sep_s: float = 10.0) -> tuple:
    """Frames of the fastest rises and falls of a global trace: peaks of ±dg/dt (Savitzky-Golay over
    ``smooth_s``), prominence ``prominence_sd`` SDs of dg/dt, ≥ ``min_sep_s`` apart. Returns (rise, fall, dg)."""
    from scipy.signal import find_peaks
    gf = _fill_short_gaps(np.asarray(g, float), int(round(5.0 / dt)))
    dg = _savgol(gf, int(round(smooth_s / dt)), dt, deriv=1)
    y = np.where(np.isfinite(dg), dg, 0.0)
    kw = dict(prominence=prominence_sd * np.nanstd(dg), distance=max(1, int(round(min_sep_s / dt))))
    rise, _ = find_peaks(y, **kw)
    fall, _ = find_peaks(-y, **kw)
    return rise[np.isfinite(dg[rise])], fall[np.isfinite(dg[fall])], dg.astype(np.float32)


def pump_bouts(p: np.ndarray, dt: float, lp_hz: float = 0.2, hi: float = 1.2, lo: float = 0.8) -> np.ndarray:
    """(T,) 0/1 pumping bouts: low-passed rate above hi·median (on) until it drops below lo·median (off)."""
    x = lowpass(np.asarray(p, float), dt, lp_hz)
    med = np.nanmedian(x)
    out = np.zeros(x.size)
    on = False
    for i, v in enumerate(x):
        if not np.isfinite(v):
            out[i] = np.nan
            continue
        on = (v > hi * med) if not on else (v > lo * med)
        out[i] = float(on)
    return out


def event_frames(D: pd.DataFrame, g: np.ndarray, dt: float, enc=None) -> dict:
    """Volume indices of every event type in EVENTS (empty arrays when a type cannot be defined)."""
    from scipy.signal import find_peaks
    state = D['state'].to_numpy(float)
    ev = {'encounter': np.array([enc], int) if enc is not None else np.array([], int)}
    ev['rise'], ev['fall'], _ = rise_fall_events(g, dt)
    ev['forward_on'] = sm.onsets(state, 1, dt)
    ev['reverse_on'] = sm.onsets(state, -1, dt)
    ev['forward_off'] = offsets(state, 1, dt)
    ev['reverse_off'] = offsets(state, -1, dt)
    if 'pumping' in D and np.isfinite(D['pumping']).sum() > 20:
        ev['pump_on'] = sm.onsets(pump_bouts(D['pumping'].to_numpy(float), dt), 1, dt, min_dur_s=2.0)
    else:
        ev['pump_on'] = np.array([], int)
    hc = D['head_curv_lp'].to_numpy(float) if 'head_curv_lp' in D else np.full(len(D), np.nan)
    if np.isfinite(hc).sum() > 20:
        y = np.abs(np.where(np.isfinite(hc), hc, 0.0))
        pk, _ = find_peaks(y, prominence=np.nanstd(hc), distance=max(1, int(round(2.0 / dt))))
        ev['bend'] = pk[np.isfinite(hc[pk])]
    else:
        ev['bend'] = np.array([], int)
    return {k: np.asarray(v, int) for k, v in ev.items()}


def event_table(ev: dict) -> pd.DataFrame:
    return pd.DataFrame({'event': list(ev), 'n': [int(v.size) for v in ev.values()]})


def _win_idx(ons: np.ndarray, T: int, lo: int, hi: int) -> np.ndarray:
    ix = np.asarray(ons, int)[:, None] + np.arange(lo, hi + 1)[None]
    ok = (ix >= 0).all(1) & (ix < T).all(1)
    return ix[ok]


class _WindowMeans:
    """NaN-aware mean of a (T, ...) field over a window of frame offsets, for many start frames at once, via
    cumulative sums: mean(F[t + lo .. t + hi]) for every t in ``starts`` without materialising the windows."""

    def __init__(self, F: np.ndarray):
        fin = np.isfinite(F)
        self.T = F.shape[0]
        self.C = np.concatenate([np.zeros((1,) + F.shape[1:], np.float64), np.cumsum(np.where(fin, F, 0.0), 0, dtype=np.float64)])
        self.N = np.concatenate([np.zeros((1,) + F.shape[1:], np.int32), np.cumsum(fin, 0, dtype=np.int32)])

    def mean(self, starts: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """(n, ...) mean over frames [t + lo, t + hi] (clipped to the recording) for every t in ``starts``."""
        a = np.clip(np.asarray(starts, int) + lo, 0, self.T)
        b = np.clip(np.asarray(starts, int) + hi + 1, 0, self.T)
        num, cnt = self.C[b] - self.C[a], self.N[b] - self.N[a]
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan).astype(np.float32)


def eta_fields(fields: dict, ons: np.ndarray, dt: float, mask: np.ndarray, win_s=EVENT_WIN_S, base_s=EVENT_BASE_S,
               resp_s=EVENT_RESP_S, n_shift: int = N_SHIFT, seed: int = 0, keep_maps: bool = True) -> dict:
    """Event-triggered statistics of volume-aligned (T,H,W) ``fields`` (keys e.g. u_x, u_y, speed, div, S).

    For each field: the mean A-P kymograph (W, L) and the mean trace (L,) over ``mask``; signed fields (everything
    but speed and S) are baseline-subtracted per event over ``base_s``. With ``keep_maps`` the mean 2-D field per
    relative time (L,H,W) and the response-window mean map (H,W) are kept. Null: the onset train circularly shifted
    ``n_shift`` times (≥ MIN_SHIFT_S): traces (n_shift, L), kymograph bands (W, L), and for the response map the
    pixelwise 2.5/97.5 % and the family-wise 95 % max-|.| threshold (window means via cumulative sums, so the null
    costs one (n_events, H, W) gather per shift)."""
    T = next(iter(fields.values())).shape[0]
    lo, hi = int(round(win_s[0] / dt)), int(round(win_s[1] / dt))
    rel = np.arange(lo, hi + 1) * dt
    base = (rel >= base_s[0]) & (rel <= base_s[1])
    resp = (rel >= resp_s[0]) & (rel <= resp_s[1])
    b_lo, b_hi = int(round(base_s[0] / dt)), int(round(base_s[1] / dt))
    r_lo, r_hi = int(round(resp_s[0] / dt)), int(round(resp_s[1] / dt))
    ons = np.asarray(ons, int)
    ok_on = ons[(ons + lo >= 0) & (ons + hi < T)]
    out = dict(rel=rel, n_events=int(ok_on.size), onsets=ons, fields={})
    rng = np.random.default_rng(seed)
    shifts = _shift_idx(T, dt, n_shift, rng) if n_shift else np.array([], int)
    offs = np.arange(lo, hi + 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for fn, F in fields.items():
            signed = fn not in ('speed', 'S')
            Fm = np.where(mask[None], F, np.nan)
            kymo_t = np.nanmean(Fm, 1)                                      # (T, W)
            trace_t = np.nanmean(Fm.reshape(T, -1), 1)                      # (T,)

            def stats(oo):
                k = kymo_t[oo[:, None] + offs[None]]                        # (n, L, W)
                tr = trace_t[oo[:, None] + offs[None]]                      # (n, L)
                if signed:
                    k = k - np.nanmean(k[:, base], 1, keepdims=True)
                    tr = tr - np.nanmean(tr[:, base], 1, keepdims=True)
                return np.nanmean(k, 0).T, np.nanmean(tr, 0), tr
            if ok_on.size == 0:
                out['fields'][fn] = dict(kymo=np.full((F.shape[2], rel.size), np.nan, np.float32),
                                         trace=np.full(rel.size, np.nan, np.float32), per_event=np.empty((0, rel.size), np.float32))
                continue
            K, Tr, per = stats(ok_on)
            d = dict(kymo=K.astype(np.float32), trace=Tr.astype(np.float32), per_event=per.astype(np.float32))
            if keep_maps:
                WM = _WindowMeans(F)
                basemap = WM.mean(ok_on, b_lo, b_hi) if signed else 0.0     # (n, H, W)
                maps = np.empty((rel.size,) + F.shape[1:], np.float32)
                for j, o in enumerate(offs):
                    maps[j] = np.nanmean(F[ok_on + o] - basemap, 0)
                d['maps'] = maps
                d['resp_map'] = np.nanmean(WM.mean(ok_on, r_lo, r_hi) - basemap, 0).astype(np.float32)
                d['resp_amp'] = float(np.nanmean(d['resp_map'][mask]))
            if shifts.size:
                nk, nt, nm = [], [], []
                for sft in shifts:
                    oo = (ons + sft) % T
                    oo = oo[(oo + lo >= 0) & (oo + hi < T)]
                    if oo.size == 0:
                        continue
                    k_, t_, _ = stats(oo)
                    nk.append(k_)
                    nt.append(t_)
                    if keep_maps:
                        bm = WM.mean(oo, b_lo, b_hi) if signed else 0.0
                        nm.append(np.nanmean(WM.mean(oo, r_lo, r_hi) - bm, 0))
                nk, nt = np.array(nk), np.array(nt)
                d['null_kymo_lo'] = np.nanpercentile(nk, 2.5, 0).astype(np.float32)
                d['null_kymo_hi'] = np.nanpercentile(nk, 97.5, 0).astype(np.float32)
                d['null_trace'] = nt.astype(np.float32)
                d['null_trace_lo'] = np.nanpercentile(nt, 2.5, 0).astype(np.float32)
                d['null_trace_hi'] = np.nanpercentile(nt, 97.5, 0).astype(np.float32)
                if keep_maps and nm:
                    nm = np.array(nm)
                    d['null_map_lo'] = np.nanpercentile(nm, 2.5, 0).astype(np.float32)
                    d['null_map_hi'] = np.nanpercentile(nm, 97.5, 0).astype(np.float32)
                    d['null_map_fwer'] = float(np.nanpercentile(np.nanmax(np.abs(nm[:, mask]), 1), 95))
                    d['null_resp_amp'] = np.nanmean(nm[:, mask], 1).astype(np.float32)
            out['fields'][fn] = d
    return out


# ----------------------------------------------------------------------------- tracers
def tracers(u_x: np.ndarray, u_y: np.ndarray, seeds_yx: np.ndarray, t0: int, t1: int, dt: float,
            mask: np.ndarray | None = None) -> np.ndarray:
    """Advect particles from ``seeds_yx`` (n,2) px through the volume-aligned fields u (µm/s) from volume t0 to t1
    (RK2, bilinear sampling, undefined velocity = 0). Returns positions (n, t1 − t0 + 1, 2) px (y, x)."""
    n = len(seeds_yx)
    pos = np.zeros((n, t1 - t0 + 1, 2), np.float32)
    pos[:, 0] = seeds_yx
    f = dt / PX_UM

    def vel(t, p):
        t = min(max(t, 0), u_x.shape[0] - 1)
        ux = np.nan_to_num(u_x[t])
        uy = np.nan_to_num(u_y[t])
        if mask is not None:
            ux, uy = ux * mask, uy * mask
        c = [p[:, 0], p[:, 1]]
        return np.stack([ndimage.map_coordinates(uy, c, order=1, mode='nearest'),
                         ndimage.map_coordinates(ux, c, order=1, mode='nearest')], 1) * f
    for j, t in enumerate(range(t0, t1)):
        p = pos[:, j]
        k1 = vel(t, p)
        k2 = vel(t + 1, p + k1)
        pos[:, j + 1] = p + 0.5 * (k1 + k2)
    return pos


def tracer_null(u_x: np.ndarray, u_y: np.ndarray, seeds_yx: np.ndarray, t0: int, t1: int, dt: float,
                mask=None, n: int = 50, seed: int = 0) -> np.ndarray:
    """Net displacement (n, n_seeds, 2) px of tracers through time-shuffled fields (frames permuted)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        perm = rng.permutation(u_x.shape[0])
        p = tracers(u_x[perm], u_y[perm], seeds_yx, t0, t1, dt, mask)
        out.append(p[:, -1] - p[:, 0])
    return np.array(out, np.float32)


def seed_grid(mask: np.ndarray, step: int = 4) -> np.ndarray:
    yy, xx = np.mgrid[0:mask.shape[0]:step, 0:mask.shape[1]:step]
    sel = mask[yy, xx]
    return np.stack([yy[sel], xx[sel]], 1).astype(np.float32)


# ----------------------------------------------------------------------------- per-worm flow stage
def flow_summaries(flow: dict, prep: dict, support: np.ndarray, dt: float, D: pd.DataFrame, rois: dict,
                   continuity: bool = True, window_s: float = WINDOW_S, coh_min: float = COH_MIN) -> dict:
    """Everything cheap derived from one lag's displacement stack (volume-aligned where it is per-frame), including
    the ``window_s`` vector-mean field and its directional coherence (``wm``)."""
    k = flow['k']
    u_x, u_y = to_um_s(flow['d'], k, dt)
    rel = reliable(flow['fb_err'], flow['d']) if flow.get('fb_err') is not None else np.isfinite(u_x)
    der = derived(u_x, u_y, prep['Ss'], support, dt, k, continuity=continuity)
    m = der['mask']
    out = dict(k=k)
    out['speed'] = speed_table(u_x, u_y, m, rel)
    out['speed_all'] = speed_table(u_x, u_y, m)
    out['rel_frac'] = float(np.nanmean(rel[:, m][flow['ok']])) if flow['ok'].any() else np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out['mean_maps'] = {fn: np.nanmean(np.where(rel, F, np.nan) if fn in ('u_x', 'u_y') else F, 0).astype(np.float32)
                            for fn, F in (('u_x', np.where(m[None], u_x, np.nan)), ('u_y', np.where(m[None], u_y, np.nan)),
                                          ('speed', der['speed']), ('div', der['div']), ('curl', der['curl']))}
        out['mean_maps']['rel'] = np.nanmean(np.where(m[None], rel.astype(np.float32), np.nan), 0)
        out['mean_maps']['S'] = np.nanmean(prep['Ss'], 0).astype(np.float32)
        out['mean_maps']['abs_ux'] = np.nanmean(np.where(m[None], np.abs(u_x), np.nan), 0).astype(np.float32)
    # volume-aligned per-frame series and kymographs
    ux_a, uy_a = align(u_x, k), align(u_y, k)
    kym = {'S': ap_kymo(prep['Ss'], m), 'u_x': ap_kymo(align(np.where(m[None], u_x, np.nan), k), m),
           'u_y': ap_kymo(align(np.where(m[None], u_y, np.nan), k), m), 'speed': ap_kymo(align(der['speed'], k), m),
           'div': ap_kymo(align(der['div'], k), m), 'curl': ap_kymo(align(der['curl'], k), m)}
    series = {'u_x': nanmean_mask(ux_a, m), 'u_y': nanmean_mask(uy_a, m), 'speed': align(out['speed']['per_frame'], k),
              'div': nanmean_mask(align(der['div'], k), m), 'abs_div': nanmean_mask(align(np.abs(der['div']), k), m),
              'curl': nanmean_mask(align(der['curl'], k), m), 'abs_curl': nanmean_mask(align(np.abs(der['curl']), k), m),
              'S': nanmean_mask(prep['Ss'], m)}
    if continuity and 'J_x' in der:
        kym['J_x'] = ap_kymo(align(der['J_x'], k), m)
        kym['resid'] = ap_kymo(align(der['resid'], k), m)
        kym['dSdt'] = ap_kymo(align(der['dSdt'], k), m)
        series['J_x'] = nanmean_mask(align(der['J_x'], k), m)
        series['r2_adv_t'] = align(der['r2_adv_t'], k)
        series['var_dSdt'] = align(np.nanmean(der['dSdt'][:, m] ** 2, 1), k)
        series['var_resid'] = align(np.nanmean(der['resid'][:, m] ** 2, 1), k)
        series['var_transport'] = align(np.nanmean(der['transport'][:, m] ** 2, 1), k)
        series['var_compress'] = align(np.nanmean(der['compress'][:, m] ** 2, 1), k)
        out['r2_adv'] = der['r2_adv']
    out['kymo'] = kym
    out['series'] = {kk: np.asarray(v, np.float32) for kk, v in series.items()}
    state = D['state'].to_numpy(float)
    al = {'u_x': ux_a, 'u_y': uy_a, 'speed': align(der['speed'], k), 'div': align(der['div'], k), 'curl': align(der['curl'], k)}
    out['state_fields'] = state_mean_fields(al, state)
    out['dir_hist'] = {nm: direction_hist(ux_a, uy_a, m, np.isfinite(state) & (state == kk)) for kk, nm in STATES.items()}
    out['dir_hist']['all'] = direction_hist(ux_a, uy_a, m)
    # time-integrated (window-mean) field of the reliable samples and its directional coherence
    rel_a = align(rel.astype(np.float32), k) > 0.5
    wm = window_mean_flow(np.where(rel_a, ux_a, np.nan), np.where(rel_a, uy_a, np.nan), dt, window_s, m)
    coh = wm['coh']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        cm = coh[:, m]
        out['wm'] = dict(window_s=float(window_s), n=wm['n'], coh_min=float(coh_min),
                         speed=speed_table(wm['u_x'], wm['u_y'], m), speed_coh=speed_table(wm['u_x'], wm['u_y'], m, coh >= coh_min),
                         coh_q50=float(np.nanmedian(cm)), coh_q90=float(np.nanpercentile(cm[np.isfinite(cm)], 90)) if np.isfinite(cm).any() else np.nan,
                         coh_frac=float(np.nanmean(cm >= coh_min)),
                         series={'coh_frac': np.nanmean(cm >= coh_min, 1).astype(np.float32), 'coh': np.nanmedian(cm, 1).astype(np.float32),
                                 'speed': np.nanmedian(wm['speed'][:, m], 1).astype(np.float32),
                                 'u_x': nanmean_mask(wm['u_x'], m), 'u_y': nanmean_mask(wm['u_y'], m)},
                         kymo={'u_x': ap_kymo(wm['u_x'], m), 'coh': ap_kymo(coh, m), 'speed': ap_kymo(wm['speed'], m)},
                         mean_maps={'coh': np.nanmean(coh, 0).astype(np.float32), 'speed': np.nanmean(wm['speed'], 0).astype(np.float32),
                                    'u_x': np.nanmean(wm['u_x'], 0).astype(np.float32), 'u_y': np.nanmean(wm['u_y'], 0).astype(np.float32)},
                         state_fields=state_mean_fields({'u_x': wm['u_x'], 'u_y': wm['u_y'], 'speed': wm['speed'], 'coh': coh}, state),
                         dir_hist={nm: direction_hist(wm['u_x'], wm['u_y'], m, np.isfinite(state) & (state == kk)) for kk, nm in STATES.items()})
        out['wm']['dir_hist']['all'] = direction_hist(wm['u_x'], wm['u_y'], m)
        for sv, sn in STATES.items():
            sel = np.isfinite(state) & (state == sv)
            out['wm'][f'coh_frac_{sn}'] = float(np.nanmean(cm[sel] >= coh_min)) if sel.any() else np.nan
    # A-P thirds for a regional direction / speed breakdown
    xs = np.flatnonzero(m.any(0))
    if xs.size:
        edges = np.linspace(xs[0], xs[-1] + 1, 4).astype(int)
        reg = {}
        for i, nm in enumerate(('anterior', 'middle', 'posterior')):
            mm = m.copy()
            mm[:, :edges[i]] = False
            mm[:, edges[i + 1]:] = False
            reg[nm] = mm
        out['region_dir_hist'] = {nm: direction_hist(ux_a, uy_a, mm) for nm, mm in reg.items()}
        out['region_speed'] = {nm: speed_table(u_x, u_y, mm, rel)['q50'] for nm, mm in reg.items()}
        out['region_edges'] = edges
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            out['wm']['region_coh_frac'] = {nm: float(np.nanmean(coh[:, mm] >= coh_min)) for nm, mm in reg.items()}
            out['wm']['region_speed'] = {nm: speed_table(wm['u_x'], wm['u_y'], mm)['q50'] for nm, mm in reg.items()}
            out['wm']['region_dir_hist'] = {nm: direction_hist(wm['u_x'], wm['u_y'], mm) for nm, mm in reg.items()}
    if rois:
        out['roi'] = roi_series({'u_x': ux_a, 'u_y': uy_a, 'speed': al['speed'], 'div': al['div'], 'u_x_w': wm['u_x'],
                                 'speed_w': wm['speed'], 'coh': coh,
                                 **({'J_x': align(der['J_x'], k)} if 'J_x' in der else {})}, rois, m)
    return out


def run_flow_stage(fields: dict, signal: str, method: str = 'tvl1', lags=LAGS, jobs: int = 1, params: dict = PARAMS,
                   log=print) -> dict:
    """The per-worm, per-signal cache content: prep, per-lag (integrated) displacement stacks, summaries, ILK
    agreement at the primary lag, the noise controls (band + sequence) and the front velocity."""
    import time
    t0 = time.time()
    S = fields['S'][signal]
    _, _, normalise = SIGNAL_SPEC[signal]
    support = support_mask(S, fields['valid_n'], params['support_frac'], params['min_z'])
    prep = prep_frames(S, support, fields['dt'], fields['frame_ok'], params['sigma_xy'], params['sigma_t'], normalise,
                       params['scale_lp_hz'], params['floor_mult'])
    log(f"  [{fields['name']}/{signal}] support {support.mean():.2f}, noise {prep['noise']:.3f}, floor {prep['floor']:.3f}, "
        f"ok frames {prep['ok_frame'].mean():.2f}, prep {time.time() - t0:.0f}s")
    tv = {k: v for k, v in params.items() if k.startswith('tvl1_')}
    tv = {k[5:]: v for k, v in tv.items()}
    out = dict(name=fields['name'], group=fields['group'], signal=signal, dt=fields['dt'], T=fields['T'], t=fields['t'],
               enc=fields['enc'], params=dict(params), git=git_hash(), support=support, support_er=erode(support, params['erode_px']),
               prep={k: v for k, v in prep.items() if k != 'Sp'}, D=fields['D'], rois=fields['rois'], lags={}, noise={})
    integ = dict(zip(params['lags'], params.get('integrate', [INTEGRATE.get(k, max(1, k // 2)) for k in params['lags']])))
    tvp = tv if method == 'tvl1' else None
    for k in lags:
        t1 = time.time()
        w = int(integ.get(k, max(1, k // 2)))
        fl = flow_stack(prep['Sp'], prep['ok_frame'], k, method, tvp, jobs=jobs, w=w)
        summ = flow_summaries(fl, prep, support, fields['dt'], fields['D'], fields['rois'],
                              window_s=params['window_s'], coh_min=params['coh_min'])
        out['lags'][f'k{k}'] = dict(d=fl['d'].astype(np.float16), ok=fl['ok'], w=w,
                                   rel=np.packbits(reliable(fl['fb_err'], fl['d']), axis=None),
                                   fb_q50=float(np.nanmedian(fl['fb_err'][fl['ok']])), **summ)
        Si, okw = integrate_frames(prep['Sp'], prep['ok_frame'], w)
        nc = noise_control(Si, okw, support, k, fields['dt'], method, tvp, n_rep=2, sigma_xy=params['sigma_xy'])
        if k > w:                                   # lower bound: differential of adjacent (non-overlapping) integrated frames
            lo = noise_control(Si, okw, support, k, fields['dt'], method, tvp, n_rep=2, sigma_xy=params['sigma_xy'], noise_lag=w)
            nc.update(q50_lo=lo['q50'], q90_lo=lo['q90'], noise_sd_lo=lo['noise_sd'])
        else:
            nc.update(q50_lo=nc['q50'], q90_lo=nc['q90'], noise_sd_lo=nc['noise_sd'])
        nc['w'] = w
        nc['seq'] = noise_sequence(prep['Sp'], prep['ok_frame'], support, k, fields['dt'], w, method, tvp,
                                   window_s=params['window_s'], coh_min=params['coh_min'], sigma_xy=params['sigma_xy'], jobs=jobs)
        out['noise'][f'k{k}'] = nc
        if k == LAG_PRIMARY:
            il = flow_stack(prep['Sp'], prep['ok_frame'], k, 'ilk', None, jobs=jobs, backward=False, w=w)
            ux, uy = to_um_s(fl['d'], k, fields['dt'])
            vx, vy = to_um_s(il['d'], k, fields['dt'])
            m = out['support_er']
            out['ilk'] = dict(cos=coherence(ux, uy, vx, vy, m), speed_ratio=(speed_table(vx, vy, m)['per_frame'] /
                                                                             speed_table(ux, uy, m)['per_frame']),
                              mean_u_x=np.nanmean(np.where(m[None], vx, np.nan), 0).astype(np.float32),
                              mean_u_y=np.nanmean(np.where(m[None], vy, np.nan), 0).astype(np.float32))
        log(f"  [{fields['name']}/{signal}] k={k} w={w}: speed q50 {summ['speed']['q50']:.3f} µm/s (noise {nc['q50_lo']:.3f}–{nc['q50']:.3f}, "
            f"seq {nc['seq']['q50']:.3f}), window-mean {summ['wm']['speed']['q50']:.3f} (seq {nc['seq']['wm_q50']:.3f}), "
            f"coherent {summ['wm']['coh_frac']:.2f} (seq {nc['seq']['coh_frac']:.2f}), rel {summ['rel_frac']:.2f}, "
            f"R²_adv {summ.get('r2_adv', np.nan):.3f}, {time.time() - t1:.0f}s")
    t1 = time.time()
    fr = front_velocity(prep['Sp'], support, fields['dt'], prep['ok_frame'], params['front_sigma_t_s'], params['front_grad_mult'],
                        params['erode_px'], params['sigma_xy'])
    fs = front_summaries(fr, fields['dt'], fields['D']['state'].to_numpy(float), params['window_s'])
    out['front'] = dict(v_n=fr['v_n'].astype(np.float16), fx=fr['fx'].astype(np.float16), fy=fr['fy'].astype(np.float16),
                        grad_ok=np.packbits(fr['grad_ok'], axis=None), sigma_t_s=params['front_sigma_t_s'],
                        grad_mult=params['front_grad_mult'], **fs)
    log(f"  [{fields['name']}/{signal}] front velocity: |v_n| q50 {fs['abs_speed']['q50']:.3f} µm/s on {fs['defined_frac']:.2f} of the "
        f"support, {time.time() - t1:.0f}s")
    out['Ss'] = prep['Ss'].astype(np.float16)
    return out


# ----------------------------------------------------------------------------- cache I/O
def flow_path(name: str, signal: str, cache_dir: str = CACHE_DIR) -> str:
    return os.path.join(cache_dir, f'flow_{name}_{signal}.npz')


def events_path(name: str, cache_dir: str = CACHE_DIR) -> str:
    return os.path.join(cache_dir, f'events_{name}.npz')


def sweep_path(name: str, cache_dir: str = CACHE_DIR) -> str:
    return os.path.join(cache_dir, f'sweep_{name}.npz')


def pooled_path(cache_dir: str = CACHE_DIR) -> str:
    return os.path.join(cache_dir, 'pooled.npz')


save_npz, load_npz = cio.save_npz, cio.load_npz


def _check_params(d: dict, check: bool):
    if not check:
        return
    p = d.get('params', {})
    bad = {k: (p.get(k), v) for k, v in PARAMS.items() if k in p and not np.array_equal(np.asarray(p.get(k)), np.asarray(v))}
    if bad:
        raise ValueError(f'cache {d.get("name")}/{d.get("signal")} was computed with different parameters: {bad}')


def load_flow(name: str, signal: str = 'dRR0', cache_dir: str = CACHE_DIR, check: bool = True, lags=None) -> dict:
    """One flow cache with float32 fields restored for the lags in ``lags`` (default all): lags[k] gain u_x, u_y
    (µm/s, pair-indexed) and rel (T,H,W) bool; other lags keep only their summaries (≈ 130 MB per expanded lag)."""
    d = load_npz(flow_path(name, signal, cache_dir))
    _check_params(d, check)
    H, W = d['support'].shape
    for key, L in d['lags'].items():
        k = int(key[1:])
        if lags is not None and k not in lags:
            L.pop('d', None)
            L.pop('rel', None)
            continue
        dd = np.asarray(L.pop('d'), np.float32)
        L['u_x'], L['u_y'] = to_um_s(dd, k, d['dt'])
        L['rel'] = np.unpackbits(np.asarray(L['rel'], np.uint8))[:dd.shape[0] * H * W].reshape(dd.shape[0], H, W).astype(bool)
    d['Ss'] = np.asarray(d['Ss'], np.float32)
    d['support'], d['support_er'] = np.asarray(d['support'], bool), np.asarray(d['support_er'], bool)
    if 'front' in d:
        fr = d['front']
        T = d['Ss'].shape[0]
        for key in ('v_n', 'fx', 'fy'):
            fr[key] = np.asarray(fr[key], np.float32)
        fr['grad_ok'] = np.unpackbits(np.asarray(fr['grad_ok'], np.uint8))[:T * H * W].reshape(T, H, W).astype(bool)
    return d


def load_flows(name: str, signals=SIGNALS, cache_dir: str = CACHE_DIR, check: bool = True, lags=None) -> dict:
    return {s: load_flow(name, s, cache_dir, check, lags) for s in signals if os.path.exists(flow_path(name, s, cache_dir))}


def load_events(name: str, cache_dir: str = CACHE_DIR) -> dict | None:
    p = events_path(name, cache_dir)
    return load_npz(p) if os.path.exists(p) else None


def load_pooled(cache_dir: str = CACHE_DIR) -> dict | None:
    p = pooled_path(cache_dir)
    return load_npz(p) if os.path.exists(p) else None


def cached_worms(cache_dir: str = CACHE_DIR, signal: str = 'dRR0') -> list:
    return [n for n in registry.ALL if os.path.exists(flow_path(n, signal, cache_dir))]


def lag_fields(F: dict, k: int = LAG_PRIMARY, continuity: bool = True) -> dict:
    """Volume-aligned (T,H,W) fields of one loaded flow cache at lag k: u_x, u_y (reliable only), u_x_all, u_y_all,
    speed, div, curl, S, rel (+ J_x, dSdt, adv, resid with continuity), the window-mean field u_x_w, u_y_w, speed_w
    (|⟨u⟩|) and coherence coh, and the front velocity v_n, fx, fy, grad_ok (lag-independent), masked to the eroded
    support."""
    L = F['lags'][f'k{k}']
    der = derived(L['u_x'], L['u_y'], F['Ss'], F['support'], F['dt'], k, F['params']['erode_px'], continuity)
    m = der['mask']
    out = {'u_x': align(np.where(m[None] & L['rel'], L['u_x'], np.nan), k),
           'u_y': align(np.where(m[None] & L['rel'], L['u_y'], np.nan), k),
           'u_x_all': align(np.where(m[None], L['u_x'], np.nan), k), 'u_y_all': align(np.where(m[None], L['u_y'], np.nan), k),
           'speed': align(der['speed'], k), 'direction': align(der['direction'], k), 'div': align(der['div'], k),
           'curl': align(der['curl'], k), 'S': F['Ss'], 'rel': align(L['rel'].astype(np.float32), k), 'mask': m}
    for key in ('J_x', 'J_y', 'dSdt', 'adv', 'transport', 'compress', 'resid'):
        if key in der:
            out[key] = align(der[key], k)
    if 'r2_adv_t' in der:
        out['r2_adv_t'] = align(der['r2_adv_t'], k)
    wm = window_mean_flow(out['u_x'], out['u_y'], F['dt'], F['params'].get('window_s', WINDOW_S), m)
    out.update(u_x_w=wm['u_x'], u_y_w=wm['u_y'], speed_w=wm['speed'], coh=wm['coh'], window_s=float(F['params'].get('window_s', WINDOW_S)))
    if 'front' in F:
        fr = F['front']
        out.update(v_n=fr['v_n'], fx=fr['fx'], fy=fr['fy'], grad_ok=fr['grad_ok'])
    return out


# ----------------------------------------------------------------------------- events stage
EVENT_LAGS, EVENT_LAG_EXTRA = (2, LAG_PRIMARY), 16    # ETAs at these lags; the extra lag only for encounter / rise / fall


def _eta_one(out: dict, ev: dict, sig: str, k: int, lf: dict, dt: float, n_shift: int, short: bool, log, t0,
             lags=EVENT_LAGS):
    import time
    for evn, ons in ev.items():
        if ons.size == 0 or short:
            continue
        if k not in lags and evn not in ('encounter', 'rise', 'fall'):
            continue
        keep = {'u_x': lf['u_x'], 'u_y': lf['u_y'], 'speed': lf['speed'], 'div': lf['div'], 'S': lf['S']}
        if 'J_x' in lf:
            keep['J_x'] = lf['J_x']
        if k == LAG_PRIMARY:                       # window-mean field, its coherence and the (lag-free) front velocity
            keep.update({'u_x_w': lf['u_x_w'], 'u_y_w': lf['u_y_w'], 'speed_w': lf['speed_w'], 'coh': lf['coh']})
            if 'v_n' in lf and sig in ('dRR0_raw', 'dRR0', 'rfp', 'gfp'):
                keep.update({'v_n': lf['v_n'], 'fx': lf['fx'], 'fy': lf['fy']})
        out['eta'][f'{sig}|k{k}|{evn}'] = eta_fields(keep, ons, dt, lf['mask'], n_shift=n_shift if evn != 'encounter' else 0,
                                                    keep_maps=True)
    log(f'  [{out["name"]}] ETAs {sig} k={k} done ({time.time() - t0:.0f}s)')


def run_events_stage(name: str, cache_dir: str = CACHE_DIR, n_shift: int = N_SHIFT, lags=EVENT_LAGS, log=print) -> dict:
    """Event catalogue, triggered fields for every cached signal × lag (``lags``, plus EVENT_LAG_EXTRA for
    encounter / rise / fall; window-mean, coherence and front-velocity fields at the primary lag), sensor-vs-RFP
    coherence, continuity counterfactuals (u_sensor / u_rfp / 0 on the mean projection) and tracers from the
    encounter and the rises through the instantaneous and the window-mean field."""
    import time
    t0 = time.time()
    flows = load_flows(name, cache_dir=cache_dir)
    if 'dRR0' not in flows:
        raise FileNotFoundError(f'no dRR0 flow cache for {name}')
    F0 = flows['dRR0']
    dt, T, enc = F0['dt'], F0['T'], F0['enc']
    D = F0['D']
    m = F0['support_er']
    g = global_trace(F0['Ss'], m)
    ev = event_frames(D, g, dt, enc)
    out = dict(name=name, group=F0['group'], dt=dt, T=T, t=F0['t'], enc=enc, git=git_hash(), params=F0['params'],
               events={k: v for k, v in ev.items()}, event_table=event_table(ev), global_S=g, D=D, eta={}, support_er=m)
    log(f'  [{name}] events: ' + ', '.join(f'{k}={v.size}' for k, v in ev.items()))
    short = T * dt < 3 * MIN_SHIFT_S
    fields_by = {}                      # only the primary-lag sensor / RFP fields are kept (tracers); the rest is streamed
    for sig, F in flows.items():
        ks = [int(x[1:]) for x in F['lags']]
        for k in [k for k in (*lags, EVENT_LAG_EXTRA) if k in ks]:
            lf = lag_fields(F, k)
            if k == LAG_PRIMARY and sig in ('dRR0', 'rfp'):
                fields_by[(sig, k)] = lf
            _eta_one(out, ev, sig, k, lf, dt, n_shift, short, log, t0, lags)
            del lf
    lf = None
    # coherence sensor vs rfp / gfp / raw, per lag (pair-indexed fields)
    coh = {}
    for sig in ('rfp', 'gfp', 'dRR0_raw', 'dRR0_mean'):
        if sig in flows:
            for key in F0['lags']:
                k = int(key[1:])
                if key in flows[sig]['lags']:
                    a, b = F0['lags'][key], flows[sig]['lags'][key]
                    coh[f'{sig}|{key}'] = align(coherence(a['u_x'], a['u_y'], b['u_x'], b['u_y'], m), k)
    out['coherence'] = coh
    # continuity counterfactuals on the mean projection (conserved column integral)
    cont = {}
    if 'dRR0_mean' in flows:
        Fm = flows['dRR0_mean']
        for key in Fm['lags']:
            k = int(key[1:])
            L = Fm['lags'][key]
            rows = {}
            cands = {'u_sensor': (L['u_x'], L['u_y'])}
            if 'rfp' in flows and key in flows['rfp']['lags']:
                R = flows['rfp']['lags'][key]
                cands['u_rfp'] = (R['u_x'], R['u_y'])
            if 'dRR0' in flows and key in flows['dRR0']['lags']:
                P = flows['dRR0'][ 'lags'][key]
                cands['u_sensor_max'] = (P['u_x'], P['u_y'])
            cands['u_zero'] = (np.zeros_like(L['u_x']), np.zeros_like(L['u_y']))
            for cn, (ux, uy) in cands.items():
                der = derived(ux, uy, Fm['Ss'], Fm['support'], dt, k)
                rows[cn] = dict(r2_adv=der['r2_adv'], r2_adv_t=align(der['r2_adv_t'], k),
                                var_transport=float(np.nanmean(der['transport'][:, der['mask']] ** 2)),
                                var_compress=float(np.nanmean(der['compress'][:, der['mask']] ** 2)),
                                var_dSdt=float(np.nanmean(der['dSdt'][:, der['mask']] ** 2)),
                                var_resid=float(np.nanmean(der['resid'][:, der['mask']] ** 2)),
                                source_map=np.nanmean(der['resid'], 0).astype(np.float32),
                                source_kymo=ap_kymo(align(der['resid'], k), der['mask']))
            cont[key] = rows
    out['continuity'] = cont
    # tracers from the encounter (and from every rise) through the primary flow, with shuffled and RFP nulls
    lf = fields_by.get(('dRR0', LAG_PRIMARY))
    tr = {}
    if lf is not None:
        seeds = seed_grid(lf['mask'], 4)
        span = int(round(60.0 / dt))
        starts = {'encounter': [enc] if enc is not None else []}
        starts['rise'] = list(ev['rise'][:10])
        for evn, ts in starts.items():
            for i, t_ in enumerate(ts):
                t_ = int(t_)
                if t_ + span >= T:
                    continue
                p = tracers(lf['u_x_all'], lf['u_y_all'], seeds, t_, t_ + span, dt, lf['mask'])
                r = dict(t0=t_, seeds=seeds, pos=p, disp=p[:, -1] - p[:, 0],
                         null=tracer_null(lf['u_x_all'], lf['u_y_all'], seeds, t_, t_ + span, dt, lf['mask'], n=30))
                pw = tracers(lf['u_x_w'], lf['u_y_w'], seeds, t_, t_ + span, dt, lf['mask'])
                r.update(pos_w=pw, disp_w=pw[:, -1] - pw[:, 0],
                         null_w=tracer_null(lf['u_x_w'], lf['u_y_w'], seeds, t_, t_ + span, dt, lf['mask'], n=30))
                if ('rfp', LAG_PRIMARY) in fields_by:
                    rf = fields_by[('rfp', LAG_PRIMARY)]
                    pr = tracers(rf['u_x_all'], rf['u_y_all'], seeds, t_, t_ + span, dt, lf['mask'])
                    r['pos_rfp'], r['disp_rfp'] = pr, pr[:, -1] - pr[:, 0]
                    prw = tracers(rf['u_x_w'], rf['u_y_w'], seeds, t_, t_ + span, dt, lf['mask'])
                    r['pos_rfp_w'], r['disp_rfp_w'] = prw, prw[:, -1] - prw[:, 0]
                tr[f'{evn}_{i}'] = r
    out['tracers'] = tr
    log(f'  [{name}] events stage done in {time.time() - t0:.0f}s')
    return out


# ----------------------------------------------------------------------------- sweep stage
def sweep_configs(lags=SWEEP_LAGS, xy=SWEEP_XY) -> list:
    """(k, w, sigma_xy) grid: W ∈ {1, k/4, k/2} per lag at σ_xy = SIGMA_XY, then σ_xy ∈ xy at the primary (k, W)."""
    cfg = []
    for k in lags:
        for w in sorted({1, max(1, k // 4), max(1, k // 2)}):
            cfg.append((int(k), int(w), float(SIGMA_XY)))
    for sx in xy:
        if float(sx) != float(SIGMA_XY):
            cfg.append((int(LAG_PRIMARY), int(INTEGRATE[LAG_PRIMARY]), float(sx)))
    return cfg


def run_sweep_stage(fields: dict, signal: str = 'dRR0', lags=SWEEP_LAGS, xy=SWEEP_XY, jobs: int = 1, log=print,
                    window_s: float = WINDOW_S, coh_min: float = COH_MIN) -> dict:
    """Stability of the flow across lag × frame integration (sweep_configs; forward only): per config the median
    and 90th speed, the noise band (integrated-frame controls, hi / lo), the noise-sequence pair speed, the
    window-mean speed and coherent fraction with their noise-sequence nulls, mean |div|, R²_adv, and the cosine
    with the default config (k = LAG_PRIMARY, W = INTEGRATE[k], σ_xy = SIGMA_XY) on common volumes."""
    S = fields['S'][signal]
    _, _, normalise = SIGNAL_SPEC[signal]
    support = support_mask(S, fields['valid_n'])
    m = erode(support)
    dt = fields['dt']
    preps = {}
    rows, aligned, maps = [], {}, {}
    for k, w, sx in sweep_configs(lags, xy):
        if sx not in preps:
            preps[sx] = prep_frames(S, support, dt, fields['frame_ok'], sx, SIGMA_T, normalise)
        prep = preps[sx]
        fl = flow_stack(prep['Sp'], prep['ok_frame'], k, 'tvl1', None, jobs=jobs, backward=False, w=w)
        ux, uy = to_um_s(fl['d'], k, dt)
        der = derived(ux, uy, prep['Ss'], support, dt, k)
        sp = speed_table(ux, uy, m)
        Si, okw = integrate_frames(prep['Sp'], prep['ok_frame'], w)
        nc = noise_control(Si, okw, support, k, dt, n_frames=100, n_rep=1, sigma_xy=sx)
        lo = noise_control(Si, okw, support, k, dt, n_frames=100, n_rep=1, sigma_xy=sx, noise_lag=w) if k > w else nc
        seq = noise_sequence(prep['Sp'], prep['ok_frame'], support, k, dt, w, n_frames=100, n_base=1, window_s=window_s,
                             coh_min=coh_min, sigma_xy=sx, jobs=jobs)
        ux_a, uy_a = align(np.where(m[None], ux, np.nan), k), align(np.where(m[None], uy, np.nan), k)
        wm = window_mean_flow(ux_a, uy_a, dt, window_s, m)
        key = f'k{k}_w{w}_xy{sx:g}'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            row = dict(k=k, w=w, sigma_xy=sx, lag_s=k * dt, q50=sp['q50'], q90=sp['q90'], noise_q50=nc['q50'], noise_q50_lo=lo['q50'],
                       seq_q50=seq['q50'], wm_q50=speed_table(wm['u_x'], wm['u_y'], m)['q50'], seq_wm_q50=seq['wm_q50'],
                       coh_frac=float(np.nanmean(wm['coh'][:, m] >= coh_min)), seq_coh_frac=seq['coh_frac'],
                       coh_q50=float(np.nanmedian(wm['coh'][:, m])), seq_coh_q50=seq['coh_q50'],
                       abs_div=float(np.nanmean(np.abs(der['div'][:, m]))), r2_adv=der['r2_adv'],
                       ok_pairs=float(fl['ok'].mean()), ok_frames=float(prep['ok_frame'].mean()))
        rows.append(row)
        aligned[key] = (ux_a, uy_a)
        maps[key] = dict(speed_map=np.nanmean(der['speed'], 0).astype(np.float32), coh_map=np.nanmean(wm['coh'], 0).astype(np.float32),
                         series=align(sp['per_frame'], k), series_w=np.nanmedian(wm['speed'][:, m], 1).astype(np.float32),
                         coh_frac_t=np.nanmean(wm['coh'][:, m] >= coh_min, 1).astype(np.float32))
        log(f"  [{fields['name']}] k={k} w={w} σxy={sx:g}: speed q50 {sp['q50']:.3f} (noise {lo['q50']:.3f}–{nc['q50']:.3f}, seq {seq['q50']:.3f}), "
            f"window-mean {row['wm_q50']:.3f} (seq {seq['wm_q50']:.3f}), coherent {row['coh_frac']:.2f} (seq {seq['coh_frac']:.2f}), "
            f"|div| {row['abs_div']:.4f}, R²_adv {row['r2_adv']:.3f}")
    tab = pd.DataFrame(rows)
    ref_key = f'k{LAG_PRIMARY}_w{INTEGRATE[LAG_PRIMARY]}_xy{SIGMA_XY:g}'
    ref = aligned.get(ref_key)
    cos = []
    for r in rows:
        key = f"k{r['k']}_w{r['w']}_xy{r['sigma_xy']:g}"
        c = coherence(aligned[key][0], aligned[key][1], ref[0], ref[1], m) if ref is not None else np.full(S.shape[0], np.nan)
        cos.append(float(np.nanmedian(c)))
    tab['cos_default'] = cos
    return dict(name=fields['name'], signal=signal, table=tab, git=git_hash(), ref_key=ref_key, window_s=float(window_s),
                speed_maps={kk: v['speed_map'] for kk, v in maps.items()}, coh_maps={kk: v['coh_map'] for kk, v in maps.items()},
                series={kk: v['series'] for kk, v in maps.items()}, series_w={kk: v['series_w'] for kk, v in maps.items()},
                coh_frac_t={kk: v['coh_frac_t'] for kk, v in maps.items()})


# ----------------------------------------------------------------------------- pooling
def pool(names, cache_dir: str = CACHE_DIR, log=print) -> dict:
    """Across-worm tables and pooled event-triggered statistics from the per-worm caches.

    tables: speed-vs-lag (worm, group, signal, k, w, q50, q90, noise band, noise-sequence, window-mean speed and
    coherent fraction with their nulls, rel_frac, r2_adv), front velocity per signal (and by state), continuity
    counterfactuals, sensor-vs-RFP coherence medians by state. eta[group][signal|k|event]: mean trace / kymograph / response
    map across worms (pixels with ≥ min(5, n) worms) and the pooled null (shift index j: average of the worms'
    j-th shifted statistic)."""
    rows, cont_rows, coh_rows, front_rows = [], [], [], []
    etas = {}
    for n in names:
        fs = load_flows(n, cache_dir=cache_dir, lags=())
        if not fs:
            continue
        for sig, F in fs.items():
            for key, L in F['lags'].items():
                N = F['noise'][key]
                seq = N.get('seq', {})
                wm = L.get('wm', {})
                rows.append(dict(worm=n, group=F['group'], signal=sig, k=int(key[1:]), w=int(L.get('w', 1)), lag_s=int(key[1:]) * F['dt'],
                                 q50=L['speed']['q50'], q90=L['speed']['q90'],
                                 q50_all=L['speed_all']['q50'], noise_q50=N['q50'], noise_q90=N['q90'],
                                 noise_q50_lo=N.get('q50_lo', N['q50']), seq_q50=seq.get('q50', np.nan),
                                 wm_q50=wm.get('speed', {}).get('q50', np.nan), seq_wm_q50=seq.get('wm_q50', np.nan),
                                 coh_q50=wm.get('coh_q50', np.nan), coh_frac=wm.get('coh_frac', np.nan), seq_coh_frac=seq.get('coh_frac', np.nan),
                                 seq_coh_q50=seq.get('coh_q50', np.nan),
                                 **{f'coh_frac_{sn}': wm.get(f'coh_frac_{sn}', np.nan) for sn in STATES.values()},
                                 rel_frac=L['rel_frac'], r2_adv=L.get('r2_adv', np.nan), fb_q50=L['fb_q50'],
                                 ok_frames=float(F['prep']['ok_frame'].mean()), noise_floor=F['prep']['noise'],
                                 ilk_cos=float(np.nanmedian(F['ilk']['cos'])) if 'ilk' in F and int(key[1:]) == LAG_PRIMARY else np.nan,
                                 **{f'region_{r}': v for r, v in L.get('region_speed', {}).items()},
                                 **{f'region_coh_{r}': v for r, v in wm.get('region_coh_frac', {}).items()}))
            if 'front' in F:
                fr = F['front']
                r = dict(worm=n, group=F['group'], signal=sig, abs_q50=fr['abs_speed']['q50'], abs_q90=fr['abs_speed']['q90'],
                         defined_frac=fr['defined_frac'], grad_noise=fr['grad_noise'], mean_v_n=float(np.nanmean(fr['series']['v_n'])))
                for sn in STATES.values():
                    sf = fr['state_fields'].get(sn, {})
                    r[f'v_n_{sn}'] = float(np.nanmean(sf['v_n'])) if 'v_n' in sf else np.nan
                    r[f'abs_v_n_{sn}'] = float(np.nanmean(sf['abs_v_n'])) if 'abs_v_n' in sf else np.nan
                front_rows.append(r)
        E = load_events(n, cache_dir)
        if E is None or n in EXCLUDE_POOL:
            continue
        D = E['D']
        state = D['state'].to_numpy(float)
        for key, c in E.get('coherence', {}).items():
            sig, kk = key.split('|')
            c = np.asarray(c, float)
            r = dict(worm=n, group=E['group'], signal=sig, k=int(kk[1:]), cos_all=float(np.nanmedian(c)))
            for sv, sn in STATES.items():
                sel = np.isfinite(state) & (state == sv)
                r[f'cos_{sn}'] = float(np.nanmedian(c[sel])) if sel.any() else np.nan
            coh_rows.append(r)
        for kk, rows_k in E.get('continuity', {}).items():
            for cn, v in rows_k.items():
                cont_rows.append(dict(worm=n, group=E['group'], k=int(kk[1:]), field=cn, r2_adv=v['r2_adv'],
                                      var_dSdt=v['var_dSdt'], var_resid=v['var_resid'], var_transport=v['var_transport'],
                                      var_compress=v['var_compress']))
        for key, r in (E.get('eta', {}) or {}).items():
            etas.setdefault(E['group'], {}).setdefault(key, []).append((n, r))
    out = dict(names=list(names), speed=pd.DataFrame(rows), coherence=pd.DataFrame(coh_rows), continuity=pd.DataFrame(cont_rows),
               front=pd.DataFrame(front_rows), eta={}, git=git_hash())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for grp, d in etas.items():
            out['eta'][grp] = {}
            for key, lst in d.items():
                res = dict(worms=[n for n, _ in lst], n_events=int(sum(r['n_events'] for _, r in lst)), rel=lst[0][1]['rel'], fields={})
                for fn in lst[0][1]['fields']:
                    tr = np.array([r['fields'][fn]['trace'] for _, r in lst])
                    ky = np.array([r['fields'][fn]['kymo'] for _, r in lst])
                    f = dict(trace=np.nanmean(tr, 0), trace_worms=tr, kymo=np.nanmean(ky, 0), n_worms=len(lst))
                    nt = [r['fields'][fn]['null_trace'] for _, r in lst if 'null_trace' in r['fields'][fn]]
                    if nt:
                        nmin = min(len(x) for x in nt)
                        nt = np.nanmean(np.array([x[:nmin] for x in nt]), 0)
                        f['null_trace_lo'], f['null_trace_hi'] = np.nanpercentile(nt, 2.5, 0), np.nanpercentile(nt, 97.5, 0)
                    if 'resp_map' in lst[0][1]['fields'][fn]:
                        maps = np.array([r['fields'][fn]['resp_map'] for _, r in lst])
                        cnt = np.isfinite(maps).sum(0)
                        f['resp_map'] = np.where(cnt >= min(5, len(lst)), np.nanmean(maps, 0), np.nan).astype(np.float32)
                        f['resp_amp_worms'] = np.array([r['fields'][fn]['resp_amp'] for _, r in lst])
                        na = [r['fields'][fn]['null_resp_amp'] for _, r in lst if 'null_resp_amp' in r['fields'][fn]]
                        if na:
                            nmin = min(len(x) for x in na)
                            na = np.nanmean(np.array([x[:nmin] for x in na]), 0)
                            f['null_resp_amp_lo'], f['null_resp_amp_hi'] = float(np.nanpercentile(na, 2.5)), float(np.nanpercentile(na, 97.5))
                        mp = [r['fields'][fn]['maps'] for _, r in lst]
                        f['maps'] = np.nanmean(np.array(mp), 0).astype(np.float32)
                    res['fields'][fn] = f
                out['eta'][grp][key] = res
    log(f'[pool] {len(rows)} speed rows, {len(cont_rows)} continuity rows, groups {list(out["eta"])}')
    return out
