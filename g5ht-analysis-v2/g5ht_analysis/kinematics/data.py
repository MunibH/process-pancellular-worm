"""Read the 20 Hz NIR kinematics (Slurm ``extract`` stage) and join them to the global1d per-volume table.

    cache/kinematics/<worm>.npz   written by ``extract`` (one worm per Slurm task; a cold Lustre read of
                                  nir_rez.h5:/per_frame/angles takes minutes, so never on the login node)
        angles (N, 100) rad, valid (N,)          centreline tangent angles, head -> tail; frame has a centreline
        length_um (N,)                           centreline length (for the curvature d theta / ds)
        speed, velocity (N,) mm/s, loco_valid    NIR locomotion (velocity > 0 = forward; format_version 2 only)
        body_curv, head_curv (N,) rad            nir_rez.h5:/posture (Atanas et al. 2023 definitions)
        t_nir (N,) s                             NIR camera clock (derivatives use it)
        t_conf (N,) s                            the same frames on the confocal clock of preprocessed.zarr (t_s)
        vol (N,) int                             confocal volume of each frame (-1 = none), from sync confocal_to_nir
        t_s (T,), t_enc                          volume times and the encounter (same clock as cache/worms)
        own_components (4, 100), own_mean, own_evr   the NIR pipeline's per-recording PCA
        body_angvel (N,) rad/s                   nir_rez.h5:/posture/angular_velocity (rotation of the first body angle)
        splines (N, 101, 2) px                   centreline (row, col) in the raw NIR image, index 0 = nose
        frame_indices (N,), raw_h5               processed frame -> img_nir frame of <dataset>.h5 (for overlays)
        stage_mm (N, 2) mm                       stage position (raw pos_stage_mm re-indexed to the processed frames;
                                                 NaN gaps <= 1 s interpolated on load, as in the NIR locomotion):
                                                 lab frame = stage - ((col, row) - image centre) * mm/px (``lab_xy``)
        kp_px (N, 3, 3)                          DLC keypoints in camera pixels: [x, y, confidence] x [nose, metacorpus,
                                                 grinder] (raw pos_feature re-indexed to the processed frames)

``load(cfg)`` = ``global1d.data.load(cfg)`` + kinematic columns in ``d.D`` + ``d.extra['kin']`` (a ``Kin``):

    v_post   posture velocity, volume mean of the 20 Hz values           rad/s
    curv     mean |d theta / ds| over cfg.kin.curv_region                  rad/mm
    k_speed  NIR speed, volume mean                                      mm/s
    k_vel    NIR velocity, volume mean                                   mm/s
    k_body_curv  nir_rez body curvature (std of body angles)             rad
    kin_frac fraction of the volume's NIR frames with a valid centreline
    a1..aK   eigenworm amplitudes (rad), da1..daK their derivatives (rad/s)

Movement features (20 Hz, then volume means; all >= 0, larger = more movement):
    curv_rate       |d|kappa|/dt|, whole-body bending rate                     rad/mm/s
    body_angvel     |angular velocity| of the first body angle (nir_rez)       rad/s
    head_vpost      RMS over the head (kin.head_um) of d theta/dt               rad/s
    body_vpost      RMS over the rest of the analysed stretch of d theta/dt     rad/s   (head excluded)
    head_curv_rate  |d head curvature / dt| (spline head curvature, nir_rez)    rad/s
    nose_rel_speed  speed of the nose relative to the grinder (DLC; translation of the whole worm cancels)  µm/s
    kp_head_angvel  |d/dt| of the keypoint head angle between nose-metacorpus and metacorpus-grinder      rad/s
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import posture as P
from .config import Config

UM_PER_PX = 1000.0 / 791          # NIR camera (g5ht_processing.nir.params.Params.um_per_px)
IMG_CENTRE_XY = (968 / 2.0, 732 / 2.0)   # px (x = col, y = row): the point the tracking stage keeps on the worm
MOVE_FEATURES = ('curv_rate', 'body_angvel', 'head_vpost', 'body_vpost', 'head_curv_rate', 'nose_rel_speed', 'kp_head_angvel')
FEATURE_COLS = {'speed': 'k_speed', 'v_post': 'v_post', 'curv': 'curv', 'body_curv': 'k_body_curv',
                **{f: f for f in MOVE_FEATURES}}
FEATURE_LABELS = {'speed': 'speed (mm/s)', 'v_post': 'v_posture (rad/s)', 'curv': '|κ| (rad/mm)',
                  'body_curv': 'body curvature (rad)', 'curv_rate': '|d|κ|/dt| (rad/mm/s)',
                  'body_angvel': '|body angular velocity| (rad/s)', 'head_vpost': 'head shape velocity (rad/s)',
                  'body_vpost': 'body shape velocity, head excluded (rad/s)',
                  'head_curv_rate': '|d head curv./dt| (rad/s)', 'nose_rel_speed': 'nose speed rel. grinder (µm/s)',
                  'kp_head_angvel': '|d keypoint head angle/dt| (rad/s)'}
HEAD_FEATURES = ('head_vpost', 'head_curv_rate', 'nose_rel_speed', 'kp_head_angvel')


def kin_path(name: str, cache_dir_: str | None = None) -> str:
    from ..common.paths import cache_dir
    return os.path.join(cache_dir_ or cache_dir('kinematics'), f'{name}.npz')


def dataset_dir(nd2: str) -> str:
    return os.path.splitext(nd2)[0]


def nir_files(nd2: str) -> tuple:
    d = dataset_dir(nd2)
    rez = os.path.join(d, 'nir', 'nir_rez.h5')
    sync = next((p for p in (os.path.join(d, 'nir', 'sync_results.h5'), os.path.join(d, 'sync_results.h5'))
                 if os.path.exists(p)), os.path.join(d, 'nir', 'sync_results.h5'))
    return rez, sync


# ----------------------------------------------------------------------------- extract (Slurm task)
def _frames(raw, fi, N):
    """Raw-camera-indexed array (pos_feature) -> the processed frames (frame_indices), float32; None if absent."""
    if raw is None:
        return None
    raw = np.asarray(raw, np.float32)
    if fi is not None and len(fi) == N and int(np.max(fi)) < len(raw):
        return raw[np.asarray(fi, int)]
    return raw[:N]


def extract(name: str, out_dir: str | None = None, allow_v1: bool = False, nd2: str | None = None) -> str:
    """Read one worm's NIR results once and write cache/kinematics/<worm>.npz (see the module docstring).
    ``nd2``: a recording that is not in worms.csv (``name`` is then only the file name; notebook 25 uses this)."""
    import h5py
    from ..common.recording import Recording

    if nd2 is None:
        from ..common.registry import ALL
        nd2 = ALL[name].nd2
    rez, sync = nir_files(nd2)
    for f in (rez, sync):
        if not os.path.exists(f):
            raise FileNotFoundError(f'{f} missing: run the NIR pipeline (g5ht slurm nir, then nir-locomotion)')
    with h5py.File(rez, 'r') as h:
        fv = int(h.attrs.get('format_version', 1))
        if fv < 2 and not allow_v1:
            raise RuntimeError(f'{rez} has format_version {fv} (velocity sign bug): run `g5ht slurm nir-locomotion` '
                               'on this dataset first (or pass --allow-v1: speed and posture are unaffected)')
        get = lambda k: np.asarray(h[k][...]) if k in h else None          # noqa: E731
        ang = get('per_frame/angles').astype(np.float32)
        N = len(ang)
        valid = get('valid_mask')
        valid = valid.astype(bool) if valid is not None else np.isfinite(ang).all(1)
        spl = get('per_frame/splines')
        length = (np.nansum(np.linalg.norm(np.diff(spl, axis=1), axis=2), axis=1) * UM_PER_PX if spl is not None
                  else np.full(N, np.nan))
        nan = np.full(N, np.nan)
        speed, vel = get('locomotion/speed'), get('locomotion/velocity')
        lv = get('locomotion/valid')
        out = dict(speed=nan if speed is None else speed.astype(float), velocity=nan if vel is None else vel.astype(float),
                   loco_valid=np.isfinite(nan) if lv is None else lv.astype(bool),
                   body_curv=get('posture/body_curvature') if 'posture/body_curvature' in h else nan,
                   head_curv=get('posture/head_curvature') if 'posture/head_curvature' in h else nan,
                   body_angvel=get('posture/angular_velocity') if 'posture/angular_velocity' in h else nan,
                   kp_px=_frames(get('pos_feature'), get('frame_indices'), N),
                   stage_mm=_frames(get('pos_stage_mm'), get('frame_indices'), N),
                   splines=spl.astype(np.float32) if spl is not None else None,
                   frame_indices=get('frame_indices'),
                   kp_conf=get('locomotion/feat_conf').astype(np.float32) if 'locomotion/feat_conf' in h else None,
                   own_components=get('pca/components_'), own_mean=get('pca/mean_'),
                   own_evr=get('pca/explained_variance_ratio_'))
    with h5py.File(sync, 'r') as h:
        c2n = [np.asarray(h['confocal_to_nir'][i], int) for i in range(h['confocal_to_nir'].shape[0])]
        t_nir = np.asarray(h['nir_time_sec'][...], float)[:N]
    R = Recording(nd2, tag='', raw=False)
    t_s, T = np.asarray(R.t_s, float), R.T
    t_enc = float(t_s[R.enc]) if R.enc is not None else np.nan
    vol = np.full(N, -1, int)
    centre = np.full(T, np.nan)
    for i, idx in enumerate(c2n[:T]):
        idx = idx[(idx >= 0) & (idx < N)]
        vol[idx] = i
        if idx.size:
            centre[i] = idx.mean()
    ok = np.isfinite(centre)
    fs = 1.0 / np.median(np.diff(t_nir))
    fr = np.arange(N, dtype=float)
    t_conf = np.interp(fr, centre[ok], t_s[:T][ok])
    lo, hi = centre[ok][0], centre[ok][-1]          # extrapolate outside the first / last volume at the NIR rate
    t_conf[fr < lo] = t_s[:T][ok][0] - (lo - fr[fr < lo]) / fs
    t_conf[fr > hi] = t_s[:T][ok][-1] + (fr[fr > hi] - hi) / fs
    out_dir = out_dir or os.path.dirname(kin_path(name))
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.join(out_dir, f'{name}.npz')
    none = lambda x: np.full((0,), np.nan) if x is None else x      # noqa: E731
    np.savez_compressed(f, name=name, nd2=nd2, raw_h5=os.path.splitext(nd2)[0] + '.h5', format_version=fv, fs=fs, angles=ang, valid=valid,
                        length_um=length.astype(np.float32), t_nir=t_nir, t_conf=t_conf, vol=vol, T=T, t_s=t_s[:T],
                        t_enc=t_enc, **{k: none(v) for k, v in out.items()})
    print(f'[kinematics] {name}: {N} NIR frames ({valid.mean():.0%} valid, {fs:.2f} Hz), {T} volumes, '
          f'format_version {fv} -> {f}')
    return f


# ----------------------------------------------------------------------------- the 20 Hz arrays
@dataclass
class Kin:
    name: str
    fs: float
    t: np.ndarray            # (N,) s from the encounter (confocal clock), like d.t
    t_nir: np.ndarray
    angles: np.ndarray       # (N, 100) rad
    valid: np.ndarray
    vol: np.ndarray
    T: int
    t_vol: np.ndarray        # (T,) s from the encounter
    speed: np.ndarray
    velocity: np.ndarray
    loco_valid: np.ndarray
    body_curv: np.ndarray
    head_curv: np.ndarray
    length_um: np.ndarray
    format_version: int
    own: dict
    body_angvel: np.ndarray = None                    # (N,) rad/s, signed
    kp: np.ndarray = None                             # (N, 3, 3) DLC [x, y, conf] x [nose, metacorpus, grinder], px
    stage: np.ndarray = None                          # (N, 2) stage position, mm
    splines: np.ndarray = None                        # (N, 101, 2) centreline (row, col) px, index 0 = nose
    frame_indices: np.ndarray = None                  # (N,) raw img_nir frame of each processed frame
    raw_h5: str = ''
    angles_nir: np.ndarray = None                     # the NIR pipeline's angles / valid (before kin.arc_um)
    valid_nir: np.ndarray = None
    s_um: np.ndarray = None                           # (n,) µm from the nose of each analysed angle
    own_body: dict = None                             # this worm's own PCA of the analysed angles
    feats: dict = field(default_factory=dict)         # 20 Hz movement features (MOVE_FEATURES)
    basis: dict = field(default_factory=dict)        # the basis in use: components, mean, evr, kind
    alpha: np.ndarray = None                          # (N, K) rad (despiked, kin.despike_frames)
    alpha_raw: np.ndarray = None                      # (N, K) rad, straight projection
    dalpha: np.ndarray = None                         # (N, K) rad/s
    v_post: np.ndarray = None                         # (N,) rad/s
    kappa: np.ndarray = None                          # (N, 99) rad/mm
    curv: np.ndarray = None                           # (N,) rad/mm
    cfg: object = None

    def body(self, kc) -> tuple:
        """(angles (N, n), valid (N,), s_um (n,), ds_mm) of the analysed stretch: kc.arc_um > 0 -> resampled at
        fixed µm from the nose, valid only when long enough and clear of the image edge; 0 -> the NIR fractions."""
        A0, v0 = self.angles_nir, self.valid_nir
        if kc.arc_um:
            A = P.resample_arc(A0, self.length_um, kc.arc_um)
            ok = v0 & np.isfinite(A).all(1)
            if self.splines is not None:
                ok &= P.edge_ok(self.splines, self.length_um, kc.arc_um, kc.edge_px)
            n = A.shape[1]
            return A, ok, (np.arange(n) + 0.5) * kc.arc_um / n, kc.arc_um / n / 1000.0
        n = A0.shape[1]
        L = float(np.nanmedian(self.length_um[v0]))
        return A0, v0 & np.isfinite(A0).all(1), (np.arange(n) + 0.5) * L / n, None

    def compute(self, cfg: Config) -> 'Kin':
        """Body angles, alpha, d alpha/dt, v_posture, kappa, |kappa|, head metrics with ``cfg.kin`` (seconds; re-run
        after changing it). ``angles`` / ``valid`` become those of the analysed stretch (originals in *_nir)."""
        kc = cfg.kin
        if self.angles_nir is None:
            self.angles_nir, self.valid_nir = self.angles, self.valid.copy()
        self.angles, self.valid, self.s_um, ds_mm = self.body(kc)
        ok = self.valid
        self.own_body = _pca(self.angles[ok], 4) if ok.sum() > 100 else None
        if kc.basis == 'pooled':
            from . import basis as B
            b = B.load(arc_um=kc.arc_um or None)
            arc_b = float(b['arc_um']) if 'arc_um' in b else 0.0
            if not np.isclose(arc_b, kc.arc_um or 0.0):
                raise ValueError(f'the pooled basis was fitted with arc_um={arc_b:g}, cfg.kin.arc_um={kc.arc_um:g}: '
                                 f'refit it (g5ht-analysis slurm kinematics --stage basis -- --arc-um {kc.arc_um:g}) '
                                 'or match arc_um')
            self.basis = dict(components=b['components'], mean=b['mean'], evr=b['evr'], kind='pooled')
        elif kc.basis == 'own':
            self.basis = dict(self.own_body, kind='own')
        else:
            raise ValueError(f"kin.basis {kc.basis!r}: pooled | own")
        C = self.basis['components']
        if kc.n_modes > len(C):
            raise ValueError(f'kin.n_modes={kc.n_modes} but the {kc.basis} basis has {len(C)} modes')
        self.alpha_raw = P.project(self.angles, C, self.basis['mean'])
        self.alpha_raw[~ok] = np.nan
        self.alpha = P.despike(self.alpha_raw, ok, kc.despike_frames)
        self.dalpha = P.derivative(self.alpha, ok, self.fs, kc.deriv, kc.sg_window_s, kc.sg_order, kc.max_gap_s)
        self.v_post = P.v_posture(self.dalpha, kc.n_modes)
        A = np.where(ok[:, None], self.angles, np.nan)
        if ds_mm:
            with np.errstate(all='ignore'):
                self.kappa = np.diff(A, axis=1) / ds_mm
        else:
            self.kappa = P.kappa_from_angles(A, self.length_um)
        self.curv = P.curvature_magnitude(self.kappa, kc.curv_region)
        self.feats = self._features(kc)
        self.cfg = cfg
        return self

    def head_index(self, kc) -> np.ndarray:
        """Indices of the analysed angles that lie in kc.head_um."""
        return np.flatnonzero((self.s_um >= kc.head_um[0]) & (self.s_um <= kc.head_um[1]))

    def arc_index(self, k: int) -> np.ndarray:
        """(n_spline_points,) index into the analysed angles of each centreline point of frame k (-1 = beyond)."""
        n = self.splines.shape[1]
        pos = np.arange(n) * self.length_um[k] / (n - 1)
        j = np.searchsorted(self.s_um, pos).clip(0, len(self.s_um) - 1)
        return np.where(pos <= self.s_um[-1] + (self.s_um[1] - self.s_um[0]) / 2, j, -1)

    def _features(self, kc) -> dict:
        d = lambda x, ok: P.derivative(x, ok, self.fs, kc.deriv, kc.sg_window_s, kc.sg_order, kc.max_gap_s)  # noqa: E731
        nan = np.full(len(self.t), np.nan)
        f = {'curv_rate': np.abs(d(self.curv, self.valid & np.isfinite(self.curv)))}
        f['body_angvel'] = np.abs(self.body_angvel) if self.body_angvel is not None and self.body_angvel.size else nan
        h = self.head_index(kc)
        dth = d(P.despike(self.angles[:, h], self.valid, kc.despike_frames), self.valid)
        f['head_vpost'] = np.sqrt(np.mean(dth ** 2, axis=1))
        hc = self.head_curv
        rest = np.flatnonzero(self.s_um > kc.head_um[1])
        if rest.size:
            dtb = d(P.despike(self.angles[:, rest], self.valid, kc.despike_frames), self.valid)
            f['body_vpost'] = np.sqrt(np.mean(dtb ** 2, axis=1))
        else:
            f['body_vpost'] = nan
        f['head_curv_rate'] = np.abs(d(hc, np.isfinite(hc))) if hc.size else nan
        if self.kp is not None and self.kp.size:
            xy = self.kp[:, :2, :].astype(float) * UM_PER_PX            # (N, 2, 3) µm
            ok = (self.kp[:, 2, :] >= kc.kp_min_conf).all(1) & np.isfinite(xy).all((1, 2))
            nose, meta, grind = xy[:, :, 0], xy[:, :, 1], xy[:, :, 2]
            rel = np.where(ok[:, None], nose - grind, np.nan)
            f['nose_rel_speed'] = np.linalg.norm(d(rel, ok), axis=1)
            u, v = nose - meta, meta - grind
            ang = np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))
            ang = np.where(ok, ang, np.nan)
            fin = np.isfinite(ang)
            ang[fin] = np.unwrap(ang[fin])
            f['kp_head_angvel'] = np.abs(d(ang, ok))
            f['_kp_ok'] = ok
        else:
            f['nose_rel_speed'] = f['kp_head_angvel'] = nan
        return f

    def volumes(self) -> pd.DataFrame:
        """(T,) per-volume averages, indexed by volume, with ``t`` in s from the encounter."""
        kc = self.cfg.kin
        agg = lambda x, ok=None: P.to_volumes(x, self.vol, self.T, ok, kc.agg, kc.min_valid_frac)[0]   # noqa: E731
        _, frac = P.to_volumes(self.valid.astype(float), self.vol, self.T, self.valid)
        cols = dict(t=self.t_vol, kin_frac=frac, v_post=agg(self.v_post), curv=agg(self.curv),
                    k_speed=P.to_volumes(self.speed, self.vol, self.T, self.loco_valid, kc.agg)[0],
                    k_vel=P.to_volumes(self.velocity, self.vol, self.T, self.loco_valid, kc.agg)[0],
                    k_body_curv=agg(self.body_curv))
        for k, v in self.feats.items():
            if not k.startswith('_'):
                cols[k] = P.to_volumes(v, self.vol, self.T, None, kc.agg)[0]
        A = agg(self.alpha[:, :kc.n_modes])
        dA = agg(self.dalpha[:, :kc.n_modes])
        for i in range(kc.n_modes):
            cols[f'a{i + 1}'] = A[:, i]
            cols[f'da{i + 1}'] = dA[:, i]
        return pd.DataFrame(cols)

    def images(self, idx) -> np.ndarray:
        """Raw NIR frames (k, 732, 968) uint8 of processed frames ``idx`` (read from <dataset>.h5:/img_nir)."""
        from g5ht_processing.nir.utils import load_img_nir
        if not self.raw_h5 or not os.path.exists(self.raw_h5):
            raise FileNotFoundError(f'raw NIR video {self.raw_h5!r} not found (re-run the extract stage)')
        idx = np.atleast_1d(np.asarray(idx, int))
        fi = self.frame_indices[idx] if self.frame_indices is not None else idx
        return load_img_nir(self.raw_h5, [int(i) for i in fi])

    def lab_xy(self, idx) -> np.ndarray:
        """(k, 101, 2) centreline of frames ``idx`` in lab (stage) coordinates, mm, as (x, y); NaN without a stage
        position. Same transform as the NIR locomotion (g5ht_processing.nir.locomotion.feat_to_world), so the
        nose / metacorpus tracks match locomotion/pos_*_mm. Note the lab frame is mirrored relative to the image."""
        idx = np.atleast_1d(np.asarray(idx, int))
        if self.stage is None or self.splines is None:
            return np.full((len(idx), 101, 2), np.nan)
        px_xy = self.splines[idx][..., ::-1].astype(float)          # (row, col) -> (x, y)
        return self.stage[idx][:, None, :] - (px_xy - np.asarray(IMG_CENTRE_XY)) * (UM_PER_PX / 1000.0)

    def window(self, t0: float, t1: float) -> np.ndarray:
        return (self.t >= t0) & (self.t <= t1)


def _pca(A: np.ndarray, k: int, n_max: int = 20000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if len(A) > n_max:
        A = A[rng.choice(len(A), n_max, replace=False)]
    mu = A.mean(0)
    _, sv, Vt = np.linalg.svd(A - mu, full_matrices=False)
    C = Vt[:k] * np.sign(Vt[:k][np.arange(k), np.abs(Vt[:k]).argmax(1)])[:, None]
    return dict(components=C, mean=mu, evr=(sv ** 2 / (sv ** 2).sum())[:k])


def _stage(z):
    """Stage position per frame, NaN gaps up to Params.stage_max_gap_s (1 s) interpolated as in the NIR locomotion
    (the stage is logged slower than the camera: ~40 % of frames have no reading of their own)."""
    if 'stage_mm' not in z.files or z['stage_mm'].ndim != 2:
        return None
    from g5ht_processing.nir.locomotion import interpolate_gaps
    from g5ht_processing.nir.params import Params
    return interpolate_gaps(z['stage_mm'].astype(float), z['t_nir'], Params().stage_max_gap_s)


def load_kin(name: str, cache_dir_: str | None = None) -> Kin:
    f = kin_path(name, cache_dir_)
    if not os.path.exists(f):
        raise FileNotFoundError(f'{f} missing: g5ht-analysis slurm kinematics --stage extract --worms {name} '
                                '(then --stage basis if eigenworms.npz is missing too)')
    z = np.load(f, allow_pickle=False)
    t_enc = float(z['t_enc'])
    off = t_enc if np.isfinite(t_enc) else 0.0
    own = dict(components=z['own_components'], mean=z['own_mean'], evr=z['own_evr'])
    return Kin(name=name, fs=float(z['fs']), t=z['t_conf'] - off, t_nir=z['t_nir'], angles=z['angles'].astype(float),
               valid=z['valid'].astype(bool), vol=z['vol'].astype(int), T=int(z['T']), t_vol=z['t_s'] - off,
               speed=z['speed'].astype(float), velocity=z['velocity'].astype(float),
               loco_valid=z['loco_valid'].astype(bool), body_curv=z['body_curv'].astype(float),
               head_curv=z['head_curv'].astype(float), length_um=z['length_um'].astype(float),
               format_version=int(z['format_version']), own=own,
               body_angvel=z['body_angvel'].astype(float) if 'body_angvel' in z.files else None,
               kp=z['kp_px'].astype(float) if 'kp_px' in z.files and z['kp_px'].ndim == 3 else None,
               stage=_stage(z),
               splines=z['splines'] if 'splines' in z.files and z['splines'].ndim == 3 else None,
               frame_indices=z['frame_indices'] if 'frame_indices' in z.files and z['frame_indices'].ndim == 1 else None,
               raw_h5=str(z['raw_h5']) if 'raw_h5' in z.files else '')


def align(D: pd.DataFrame, V: pd.DataFrame, dt: float) -> np.ndarray:
    """(len(D),) row of V (per-volume table) for each row of D, matched on t (nearest, within dt/2; -1 = none)."""
    tv = V['t'].to_numpy(float)
    td = D['t'].to_numpy(float)
    j = np.clip(np.searchsorted(tv, td), 1, len(tv) - 1)
    j = np.where(np.abs(tv[j - 1] - td) <= np.abs(tv[j] - td), j - 1, j)
    return np.where(np.abs(tv[j] - td) <= dt / 2, j, -1)


def load(cfg: Config | None = None, **load_overrides):
    """global1d ``Data`` of ``cfg.load.worm`` with the kinematic columns joined to ``d.D`` and the ``Kin`` in
    ``d.extra['kin']``. P(move) is added by ``movement.add``."""
    from ..global1d import data as G
    cfg = Config() if cfg is None else cfg
    if load_overrides:
        cfg = cfg.with_(load=load_overrides)
    d = G.load(cfg)
    kin = load_kin(d.name).compute(cfg)
    attach(d, kin)
    return d


def attach(d, kin: Kin):
    """Join ``kin.volumes()`` to ``d.D`` (re-run after ``kin.compute(new_cfg)``)."""
    V = kin.volumes()
    j = align(d.D, V, d.dt)
    for c in V.columns:
        if c == 't':
            continue
        v = V[c].to_numpy(float)[np.clip(j, 0, None)]
        d.D[c] = np.where(j >= 0, v, np.nan)
    d.extra['kin'] = kin
    d.extra['kin_matched'] = float((j >= 0).mean())
    return d


# ----------------------------------------------------------------------------- availability
def status(names=None) -> pd.DataFrame:
    """One row per worm: worm cache, NIR files and format, kinematics cache, pooled basis; the command to fix each."""
    import h5py
    from ..common.paths import cache_dir
    from ..common.registry import ALL
    from . import basis as B
    rows = []
    has_basis = os.path.exists(B.path())
    for n in (names or list(ALL)):
        nd2 = ALL[n].nd2
        rez, sync = nir_files(nd2)
        fv = None
        if os.path.exists(rez):
            try:
                with h5py.File(rez, 'r') as h:
                    fv = int(h.attrs.get('format_version', 1))
            except OSError:
                fv = -1
        wc = os.path.exists(os.path.join(cache_dir('worms', create=False), f'{n}.npz'))
        kc = os.path.exists(kin_path(n))
        fix = ''
        if not os.path.exists(nd2) and not os.path.isdir(dataset_dir(nd2)):
            fix = 'dataset not reachable from this cluster'
        elif fv is None:
            fix = 'no NIR results: g5ht slurm nir (g5ht-processing GUIDE: NIR), then nir-locomotion'
        elif fv < 2:
            fix = 'velocity sign bug (format_version 1): g5ht slurm nir-locomotion, then preprocess --stages signal'
        elif not wc:
            fix = f'g5ht-analysis slurm normalization --stage cache --worms {n}'
        elif not kc:
            fix = f'g5ht-analysis slurm kinematics --stage extract --worms {n}'
        elif not has_basis:
            fix = 'g5ht-analysis slurm kinematics --stage basis'
        rows.append(dict(worm=n, group=ALL[n].group, worm_cache=wc, nir_format=fv, kin_cache=kc, basis=has_basis,
                         ready=not fix, fix=fix))
    return pd.DataFrame(rows).set_index('worm')
