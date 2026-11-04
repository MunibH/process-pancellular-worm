"""Figures for the "registration errors, RFP-mode regression, posture coupling" story
(``notebooks/01_artifacts_story.ipynb``; was ``notebooks/story_utils.py``): sensor worm vs GFP-control worms,
presentation-quality matplotlib.

All heavy numbers come from the stored ``preprocess/`` outputs; the only recomputation is a per-plane re-run of
the correction step under several modes (``mode_profiles``), cached in ``cache/story/``. Figures are saved to
``figures/story/`` (png + svg) by ``save``; ``make_all`` reproduces the whole figure set of the notebook.

    W = Rec(WORM001, 'sensor worm001'); C = Rec(CONTROL, 'GFP control')
    P = {r.key: mode_profiles(r) for r in (W, C)}            # ~5 min per worm the first time, cached after
    fig_registration_quality([W, C]); fig_rfp_kymographs([W, C]); fig_rfp_modes(W); fig_mode_comparison(W, C, P) ...
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from g5ht_processing.preproc import io
from g5ht_processing.preproc.correction import correct
from g5ht_processing.preproc.frames import voxel_patches
from g5ht_processing.preproc.posture import coupling_index
from g5ht_processing.preproc.temporal import highpass, interpolate_gaps, lowpass, nan_corr

from ..common import style as _style
from ..common.paths import cache_dir, fig_dir
from ..common.style import CONTROL_COLORS, MODE_COLORS, REC_COLORS  # noqa: F401  (one copy, in common.style)

CACHE_DIR = cache_dir('story')
FIG_DIR = fig_dir('story')
MODE_LABELS = {'ratio': 'ratio G/R', 'ratio_static': 'GFP only (G/R$_{ref}$)', 'regress_rfp_modes': 'RFP-mode regression',
               'gfp_nuisance': 'GFP only + regression'}
# the GFP-only correction-mode benchmark the story's panel (d) reads (copied by import_caches from
# g5ht-analysis/benchmarks/); run_benchmark writes new ones next to it
BENCH_CSV = os.path.join(cache_dir('artifacts'), 'benchmarks', 'gfp_only_20261007', 'benchmark.csv')


# ----------------------------------------------------------------------------- style
def set_style():
    """The story preset of ``common.style.set_style``."""
    _style.set_style('story')


def save(fig, name: str, formats=('png', 'svg')):
    """``figures/story/<name>.{png,svg}``."""
    return _style.savefig(fig, name, 'story', formats)


def _pct(x, lo=2, hi=98, sym=False):
    f = np.asarray(x, float)
    f = f[np.isfinite(f)]
    if f.size == 0:
        return (-1, 1) if sym else (0, 1)
    a, b = np.percentile(f, [lo, hi])
    if sym:
        m = max(abs(a), abs(b))
        return -m, m
    return a, b


# ----------------------------------------------------------------------------- recording
class Rec:
    """One recording's stored outputs (lazy) + per-frame traces."""

    def __init__(self, nd2_or_dir: str, label: str, tag: str = ''):
        if tag:
            os.environ['G5HT_TAG'] = tag
        else:
            os.environ.pop('G5HT_TAG', None)
        self.out_dir = io.out_dir_from(nd2_or_dir)
        self.label = label
        self.pp = io.load_preprocessed(self.out_dir)
        self.E = io.load_extract(self.out_dir)
        self.meta = self.pp.meta
        self.params = self.meta['params']
        self.kind = (self.meta.get('baseline') or {}).get('dataset_kind') or ('gfp_control' if 'gfprfp' in self.out_dir else 'sensor')
        self.kind_key = 'control' if self.kind == 'gfp_control' else 'sensor'
        self.key = os.path.basename(self.out_dir)            # unique key for the profile dict P
        self.color = REC_COLORS[self.kind_key]
        if self.kind_key == 'control':
            Rec._n_controls = getattr(Rec, '_n_controls', 0) + 1
            self.color = CONTROL_COLORS[(Rec._n_controls - 1) % len(CONTROL_COLORS)]
        self.T, self.Z, self.H, self.W = self.pp.shape
        self.fps = self.pp.fps
        self.t_s = np.asarray(self.pp.t_s, float)
        self.enc = self.pp.encounter_frame
        self.frame_ok = np.asarray(self.pp.frame_ok, bool)
        self.valid = np.asarray(self.pp.valid_mask, bool)
        self.bin_hw = int(self.params.get('bin_hw', 3))
        self.window = (self.meta.get('baseline') or {}).get('window')
        self._rois = None
        print(f'{label}: {os.path.basename(self.out_dir)}  kind={self.kind}  T={self.T} Z={self.Z}  valid={int(self.valid.sum())}  '
              f'encounter={self.enc}  correction={self.params.get("correction")}')

    @property
    def pre(self) -> np.ndarray:
        return np.arange(self.T) < (self.enc if self.enc is not None else self.T)

    def trace(self, name: str) -> Optional[np.ndarray]:
        if self.pp.has(name):
            return np.asarray(getattr(self.pp, name), float)[:self.T]
        return None

    @property
    def angles(self) -> Optional[np.ndarray]:
        return np.asarray(self.pp.beh_posture_angles, float) if self.pp.has('beh_posture_angles') else None

    @property
    def kymo(self) -> np.ndarray:
        return np.asarray(self.pp.kymo_ap_t, float)

    @property
    def rois(self) -> dict:
        if self._rois is None:
            from g5ht_processing.preproc.access import roi_masks
            m, _, _ = roi_masks(self.out_dir, (self.Z, self.H, self.W), self.bin_hw)
            self._rois = dict(m)
            if self.pp.has('null_mask'):
                self._rois['null_region'] = np.asarray(self.pp.null_mask, bool)
        return self._rois

    def roi_traces(self, signal='dRR0_filtered') -> pd.DataFrame:
        from g5ht_processing.preproc.access import roi_traces
        return roi_traces(self.pp, self.rois, signal=signal)

    def hp(self, x, hz=1 / 60.0):
        return highpass(np.asarray(x, np.float32), self.fps, hz)

    def coupling(self, kymo: np.ndarray, n_null: int = 50) -> dict:
        """Posture coupling of any (T, W) A-P profile (see g5ht_processing.preproc.posture.coupling_index)."""
        if self.angles is None:
            return {}
        return coupling_index(kymo, self.angles, self.fps, self.frame_ok, self.enc, n_null=n_null)

    def ap_axis_um(self) -> np.ndarray:
        return np.arange(self.W) * self.bin_hw * float(self.meta.get('voxel_size_um_zyx', [1.08, 0.36, 0.36])[2])


# ----------------------------------------------------------------------------- per-plane recomputation of the correction
def _plane_inputs(r: Rec, z: int):
    T, H, W = r.T, r.H, r.W
    G = np.asarray(r.E.array('gfp')[:, z], np.float32).reshape(T, -1)
    R = np.asarray(r.E.array('rfp')[:, z], np.float32).reshape(T, -1)
    bad = np.asarray(r.pp.array('bad_sample')[:, z]).reshape(T, -1) > 0
    drop = (~r.frame_ok)[:, None] | np.asarray(r.pp.bad_tz, bool)[:, z][:, None] | bad
    G[drop] = np.nan
    R[drop] = np.nan
    rref = np.asarray(r.pp.rfp_ref, np.float32)[z].ravel()
    _, nearest = voxel_patches(np.asarray(r.E.patch_bounds), np.asarray(r.E.patch_centers), H, W, r.bin_hw)
    Zp = np.asarray(r.E.zncc_patch_tz[:, z], np.float32)[:, nearest]
    return G, R, rref, Zp


def _smooth_rel_rfp(R, rref, H, W, sigma_vox):
    """2-D per-frame Gaussian of the relative RFP (stage B does it in 3-D): the ratio's denominator."""
    from scipy.ndimage import gaussian_filter
    with np.errstate(all='ignore'):
        rel = (R / rref[None]).reshape(-1, H, W)
    ok = np.isfinite(rel)
    num = gaussian_filter(np.where(ok, rel, 0.0), sigma=(0, sigma_vox, sigma_vox))
    den = gaussian_filter(ok.astype(np.float32), sigma=(0, sigma_vox, sigma_vox))
    with np.errstate(all='ignore'):
        sm = np.where(den > 0.3, num / den, np.nan)
    return (sm.reshape(len(R), -1) * rref[None]).astype(np.float32)


def mode_profiles(r: Rec, modes=('ratio', 'regress_rfp_modes', 'gfp_nuisance'), z_step: int = 1, voxel_sub: int = 7,
                  force: bool = False) -> dict:
    """Re-run the correction step on every plane under several modes (same flags, baseline window and
    low-pass as stage B) and reduce to what the figures need:

    * ``profile[mode]`` (T, W): mean dR/R0 over valid voxels per A-P column (kymograph)
    * ``profile['gfp_rel']`` / ``['rfp_rel']``: the same for G/Gref−1 and R/Rref−1 (no correction)
    * ``roi[mode][name]`` (T,): weighted ROI means (nerve ring, null region, ...)
    * ``r_zncc[mode]``: |r| of a voxel subsample's high-passed dR/R0 with the high-passed patch ZNCC
    * ``r_zncc_pre[mode]`` the same on pre-encounter frames; ``var_lf[mode]`` low-frequency variance per voxel
    Cached in ``cache/story/<dataset>_<modes>.npz``.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag = os.environ.get('G5HT_TAG', '')
    cache = os.path.join(CACHE_DIR, f"{os.path.basename(r.out_dir)}{'_' + tag if tag else ''}_{'-'.join(modes)}_z{z_step}.npz")
    if os.path.exists(cache) and not force:
        d = np.load(cache, allow_pickle=True)
        return d['out'].item()
    p = r.params
    T, H, W = r.T, r.H, r.W
    fps = r.fps
    zncc_hp = r.hp(np.where(r.frame_ok, np.asarray(r.pp.zncc_patch_mean_t, float), np.nan))
    modes_t = np.asarray(r.pp.rfp_mode_t, np.float32) if r.pp.has('rfp_mode_t') else None
    g_rfp = np.asarray(r.pp.global_rfp, np.float32)
    weight = np.asarray(r.pp.weight, float)
    rois = r.rois
    sig_vox = float(p.get('rfp_smooth_um', 1.5)) / float(r.meta.get('voxel_size_um_zyx', [1.08, 0.36, 0.36])[1] * r.bin_hw)
    keys = list(modes) + ['gfp_rel', 'rfp_rel']
    S = {k: np.zeros((T, W)) for k in keys}
    N = {k: np.zeros((T, W)) for k in keys}
    roi_num = {k: {n: np.zeros(T) for n in rois} for k in keys}
    roi_den = {k: {n: np.zeros(T) for n in rois} for k in keys}
    r_z = {k: [] for k in keys}
    r_z_pre = {k: [] for k in keys}
    var_lf = {k: [] for k in keys}
    pre = r.pre & r.frame_ok
    for z in range(0, r.Z, z_step):
        v = r.valid[z].ravel()
        if v.sum() < 5:
            continue
        G, R, rref, Zp = _plane_inputs(r, z)
        R_den = _smooth_rel_rfp(R, rref, H, W, sig_vox)
        gref = np.asarray(r.pp.gfp_ref, np.float32)[z].ravel()
        with np.errstate(all='ignore'):
            Q_by = {'gfp_rel': G / gref[None], 'rfp_rel': R / rref[None]}
        for mode in modes:
            if mode in ('regress_rfp_modes', 'gfp_nuisance') and modes_t is None:
                continue
            Q, _, _ = correct(G, R, rref, mode, fps, float(p.get('regress_hp_hz', 0.05)), R_den=R_den, Z_patch=Zp,
                              g_rfp=g_rfp, modes=modes_t)
            Q_by[mode] = Q
        R0_stored = np.asarray(r.pp.R0_primary, np.float32)[z].ravel()[v]       # pooled regional baseline of stage B
        ref_mode = r.params.get('correction', 'regress_rfp_modes')
        if r.window:
            sel = np.zeros(T, bool); sel[int(r.window[0]):int(r.window[1])] = True
            sel &= r.frame_ok
        else:
            sel = r.frame_ok.copy()
        with np.errstate(all='ignore'):
            lev = {k: np.nanmedian(np.where(sel[:, None], Q[:, v], np.nan), 0) for k, Q in Q_by.items()}
        for k, Q in Q_by.items():
            Qv = Q[:, v]
            Qf, _ = interpolate_gaps(Qv, int(round(float(p.get('max_fill_s', 3.0)) * fps)))
            Q_lp = lowpass(Qf, fps, p.get('lowpass_hz', 0.3), int(p.get('lowpass_order', 4)))
            with np.errstate(all='ignore'):
                if k in ('gfp_rel', 'rfp_rel') or ref_mode not in lev:
                    R0 = lev[k]
                else:   # same pooled baseline as stage B, rescaled by this mode's level in the baseline window
                    R0 = R0_stored * np.clip(lev[k] / lev[ref_mode], 0.5, 2.0)
                D = Q_lp / R0[None] - 1.0
            D[~r.frame_ok] = np.nan
            full = np.full((T, H * W), np.nan, np.float32)
            full[:, v] = D
            full = full.reshape(T, H, W)
            fin = np.isfinite(full)
            S[k] += np.where(fin, full, 0).sum(1)
            N[k] += fin.sum(1)
            wz = weight[z].ravel()[v]
            for n, m in rois.items():
                mv = m[z].ravel()[v]
                if mv.any():
                    ok = np.isfinite(D[:, mv])
                    roi_num[k][n] += np.where(ok, D[:, mv] * wz[mv][None], 0).sum(1)
                    roi_den[k][n] += np.where(ok, wz[mv][None], 0).sum(1)
            sub = D[:, ::voxel_sub]
            Dh = r.hp(sub)
            r_z[k].append(np.array([abs(nan_corr(Dh[:, i], zncc_hp)) for i in range(sub.shape[1])]))
            if pre.sum() > 30:
                r_z_pre[k].append(np.array([abs(nan_corr(np.where(pre, Dh[:, i], np.nan), zncc_hp)) for i in range(sub.shape[1])]))
            var_lf[k].append(np.nanvar(Dh, 0))
        print(f'  plane {z + 1}/{r.Z}', end='\r')
    out = {'modes': keys, 'profile': {}, 'roi': {}, 'r_zncc': {}, 'r_zncc_pre': {}, 'var_lf': {}}
    for k in keys:
        if N[k].sum() == 0:
            continue
        with np.errstate(all='ignore'):
            out['profile'][k] = np.where(N[k] >= 10, S[k] / N[k], np.nan).astype(np.float32)
            out['roi'][k] = {n: (roi_num[k][n] / roi_den[k][n]).astype(np.float32) for n in rois}
        out['r_zncc'][k] = np.concatenate(r_z[k]) if r_z[k] else np.array([])
        out['r_zncc_pre'][k] = np.concatenate(r_z_pre[k]) if r_z_pre[k] else np.array([])
        out['var_lf'][k] = np.concatenate(var_lf[k]) if var_lf[k] else np.array([])
    np.savez(cache, out=np.array(out, dtype=object))
    print(f'\n  cached -> {cache}')
    return out


# ----------------------------------------------------------------------------- figures
def _kymo(ax, r: Rec, K, title, cmap='magma', vlim=None, sym=False, cbar_label='dR/R0', fig=None):
    K = np.asarray(K, float)
    if vlim is None:
        vlim = _pct(K, 2, 98, sym=sym)
    im = ax.imshow(K.T, aspect='auto', cmap=cmap, vmin=vlim[0], vmax=vlim[1], extent=[r.t_s[0], r.t_s[-1], K.shape[1], 0])
    if r.enc is not None:
        ax.axvline(r.t_s[r.enc], color='w', ls='--', lw=0.8)
    ax.set_title(title)
    ax.set_ylabel('anterior → posterior (bins)')
    if fig is not None:
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label=cbar_label)
    return im


def _angles(ax, r: Rec, fig=None):
    a = r.angles
    with np.errstate(all='ignore'):
        a = a - np.nanmean(a, 1, keepdims=True)
    lim = float(np.nanpercentile(np.abs(a), 98))
    im = ax.imshow(a.T, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim, extent=[r.t_s[0], r.t_s[-1], a.shape[1], 0])
    if r.enc is not None:
        ax.axvline(r.t_s[r.enc], color='k', ls='--', lw=0.8)
    ax.set_ylabel('spline segment\n(head → tail)')
    ax.set_title('body angle along the NIR spline (posture)')
    if fig is not None:
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label='angle − mean (rad)')


def fig_overview(recs):
    """Reference anatomy (z-MIP of the GFP and RFP references), valid mask, encounter and speed per recording."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(recs), 3, figsize=(15, 3.2 * len(recs)), gridspec_kw={'width_ratios': [1, 1, 1.6]})
    ax = np.atleast_2d(ax)
    for i, r in enumerate(recs):
        for j, (name, cm) in enumerate((('gfp_ref', 'Greens'), ('rfp_ref', 'Reds'))):
            m = np.nanmax(np.where(r.valid, np.asarray(getattr(r.pp, name), float), np.nan), 0)
            ax[i, j].imshow(m, cmap=cm, vmin=0, vmax=np.nanpercentile(m, 99.5))
            ax[i, j].contour(r.valid.any(0), levels=[0.5], colors='k', linewidths=0.4)
            ax[i, j].set_title(f'{r.label}: {name.split("_")[0].upper()} reference (z-MIP, valid voxels)')
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        a = ax[i, 2]
        sp = r.trace('beh_speed')
        if sp is not None:
            a.plot(r.t_s, sp, color=r.color, lw=0.8, label='speed')
        a.set_ylabel('speed')
        a.fill_between(r.t_s, 0, 1, where=~r.frame_ok, transform=a.get_xaxis_transform(), color='k', alpha=0.1, lw=0, label='dropped frames')
        if r.enc is not None:
            a.axvline(r.t_s[r.enc], color='red', ls='--', lw=1, label='food encounter')
        a.set_title(f'{r.label}: locomotion, {int(r.valid.sum())} valid voxels, {int((~r.frame_ok).sum())} dropped frames')
        a.legend(loc='upper right'); a.set_xlabel('time (s)')
    fig.tight_layout()
    return fig


def fig_registration_quality(recs):
    """Registration errors exist: patch ZNCC over time against speed, its distribution pre vs post encounter, and
    where along the body the registration is worst (per-patch median ZNCC)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(recs), 3, figsize=(16, 3.4 * len(recs)), gridspec_kw={'width_ratios': [2.2, 1, 1.3]})
    ax = np.atleast_2d(ax)
    for i, r in enumerate(recs):
        z = np.asarray(r.pp.zncc_patch_mean_t, float)
        a = ax[i, 0]
        a.plot(r.t_s, z, color=r.color, lw=0.8, label='mean patch ZNCC (RFP vs reference)')
        a.set_ylabel('patch ZNCC'); a.set_ylim(min(0.5, np.nanpercentile(z, 1)), 1.0)
        sp = r.trace('beh_speed')
        if sp is not None:
            a2 = a.twinx(); a2.plot(r.t_s, sp, color='k', lw=0.5, alpha=0.5, label='speed'); a2.set_ylabel('speed'); a2.spines['right'].set_visible(True)
        ok = r.frame_ok
        if r.enc is not None:
            a.set_title(f'{r.label}: mean patch ZNCC over time (grey: speed); std pre {np.nanstd(z[ok & r.pre]):.3f} vs post {np.nanstd(z[ok & ~r.pre]):.3f}')
        else:
            a.set_title(f'{r.label}: mean patch ZNCC over time (grey: speed); std {np.nanstd(z[ok]):.3f}')
        if r.enc is not None:
            a.axvline(r.t_s[r.enc], color='red', ls='--', lw=1)
        a.fill_between(r.t_s, 0, 1, where=~r.frame_ok, transform=a.get_xaxis_transform(), color='k', alpha=0.1, lw=0)
        a.legend(loc='lower right'); a.set_xlabel('time (s)')
        zp = np.asarray(r.E.zncc_patch_tz, float)                                  # (T, Z, nP)
        a = ax[i, 1]
        ok = r.frame_ok
        if r.enc is not None:
            a.hist(zp[ok & r.pre].ravel(), bins=60, range=(0, 1), density=True, alpha=0.6, color='tab:orange', label='pre-encounter')
            a.hist(zp[ok & ~r.pre].ravel(), bins=60, range=(0, 1), density=True, alpha=0.6, color=r.color, label='post-encounter')
        else:
            a.hist(zp[ok].ravel(), bins=60, range=(0, 1), density=True, alpha=0.6, color=r.color, label='all frames')
        a.axvline(float(r.params.get('patch_zncc_floor') or 0.9), color='k', ls=':', label='flag floor')
        a.set_xlabel('patch ZNCC'); a.set_ylabel('density'); a.legend(loc='upper left'); a.set_title('per-patch, per-plane ZNCC')
        a = ax[i, 2]
        cen = np.asarray(r.E.patch_centers, float) / r.bin_hw
        med = np.nanmedian(np.nanmedian(zp[ok], 1), 0)                               # (nP,)
        a.imshow(r.valid.any(0), cmap='Greys', alpha=0.25)
        sc = a.scatter(cen[:, 1], cen[:, 0], c=med, s=60, cmap='viridis', vmin=np.nanpercentile(med, 5), vmax=1.0, edgecolor='k', linewidths=0.3)
        fig.colorbar(sc, ax=a, fraction=0.03, label='median patch ZNCC')
        a.set_title('where registration is worst (anterior = left)'); a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    return fig


def fig_rfp_kymographs(recs, P):
    """The RFP channel is static, so its A-P profile over time (R/Rref−1) is a map of registration / defocus
    error alone; next to it the posture kymograph. Common-mode stripes (all bins at once) are frame events;
    structure that follows the angle kymograph is posture-locked deformation."""
    import matplotlib.pyplot as plt
    n = len(recs)
    fig, ax = plt.subplots(2 * n, 1, figsize=(14, 3.0 * 2 * n), sharex=True, gridspec_kw={'height_ratios': [1.3, 1] * n})
    for i, r in enumerate(recs):
        _kymo(ax[2 * i], r, r.hp(P[r.key]['profile']['rfp_rel']), f'{r.label}: RFP channel, R/R$_{{ref}}$ − 1, high-passed 1/60 Hz (registration / defocus only)',
              cmap='RdBu_r', sym=True, cbar_label='R/Rref − 1 (hp)', fig=fig)
        _angles(ax[2 * i + 1], r, fig=fig)
    ax[-1].set_xlabel('time (s)')
    fig.tight_layout()
    return fig


def fig_rfp_modes(r: Rec, n: int = 4):
    """What the RFP temporal modes are: time courses against head curvature and patch ZNCC, their loadings
    (z-MIP) and their correlation with posture / registration / locomotion covariates."""
    import matplotlib.pyplot as plt
    M = np.asarray(r.pp.rfp_mode_t, float)
    L = np.asarray(r.pp.rfp_mode_loading, float)
    k = min(n, M.shape[1])
    var = np.nanvar(M, 0); frac = var / var.sum()
    fig = plt.figure(figsize=(16, 2.2 * k + 3.5))
    gs = fig.add_gridspec(k + 1, 3, width_ratios=[2.4, 1.1, 1.0], height_ratios=[1] * k + [1.4], hspace=0.5, wspace=0.25)
    covs = {}
    for nm, key in (('head curvature', 'beh_posture_head_curv'), ('body curvature', 'beh_posture_body_curv'),
                    ('posture PC1', None), ('posture PC2', None), ('patch ZNCC', 'zncc_patch_mean_t'), ('speed', 'beh_speed'), ('global RFP', 'global_rfp')):
        if key is None:
            pc = np.asarray(r.pp.beh_posture_pc, float) if r.pp.has('beh_posture_pc') else None
            x = None if pc is None else pc[:, int(nm[-1]) - 1]
        else:
            x = r.trace(key)
        if x is not None:
            covs[nm] = r.hp(np.where(r.frame_ok, x, np.nan), 0.05)
    for i in range(k):
        a = fig.add_subplot(gs[i, 0])
        a.plot(r.t_s, M[:, i], color=r.color, lw=0.8)
        a.set_ylabel(f'mode {i + 1}\n({100 * frac[i]:.0f} % of mode var.)')
        if 'head curvature' in covs:
            a2 = a.twinx(); a2.plot(r.t_s, covs['head curvature'], color='tab:purple', lw=0.5, alpha=0.6); a2.set_yticks([])
        if r.enc is not None:
            a.axvline(r.t_s[r.enc], color='red', ls='--', lw=0.8)
        if i == 0:
            a.set_title(f'{r.label}: RFP temporal modes (purple: head curvature)')
        if i == k - 1:
            a.set_xlabel('time (s)')
        a = fig.add_subplot(gs[i, 1])
        m = np.nanmax(np.where(r.valid, np.abs(L[i]), np.nan), 0) * np.sign(np.nansum(np.where(r.valid, L[i], 0), 0))
        lim = np.nanpercentile(np.abs(m), 99)
        a.imshow(m, cmap='RdBu_r', vmin=-lim, vmax=lim); a.set_xticks([]); a.set_yticks([]); a.set_title(f'loading of mode {i + 1} (z-MIP)', fontsize=9)
    a = fig.add_subplot(gs[k, 0])
    a.bar(np.arange(1, M.shape[1] + 1), 100 * frac, color=r.color); a.set_xlabel('mode'); a.set_ylabel('% of mode variance'); a.set_title('mode spectrum')
    a = fig.add_subplot(gs[k, 1:])
    names = list(covs)
    Cm = np.array([[nan_corr(r.hp(M[:, i], 0.05), covs[c]) for c in names] for i in range(M.shape[1])])
    im = a.imshow(Cm, cmap='RdBu_r', vmin=-0.8, vmax=0.8, aspect='auto')
    a.set_xticks(range(len(names))); a.set_xticklabels(names, rotation=30, ha='right'); a.set_yticks(range(M.shape[1])); a.set_yticklabels([f'mode {i + 1}' for i in range(M.shape[1])])
    for i in range(Cm.shape[0]):
        for j in range(Cm.shape[1]):
            a.text(j, i, f'{Cm[i, j]:.2f}', ha='center', va='center', fontsize=7)
    fig.colorbar(im, ax=a, fraction=0.03, label='r (high-passed)'); a.set_title('modes vs posture / registration / locomotion')
    return fig


def fig_mode_kymographs(r: Rec, P, modes=('ratio', 'regress_rfp_modes')):
    """The signal kymograph under the plain ratio and after RFP-mode regression, with posture underneath."""
    import matplotlib.pyplot as plt
    prof = P[r.key]['profile']
    fig, ax = plt.subplots(len(modes) + 1, 1, figsize=(14, 3.0 * (len(modes) + 1)), sharex=True)
    lim = _pct(np.concatenate([prof[m] for m in modes]), 2, 98)
    for a, m in zip(ax, modes):
        _kymo(a, r, prof[m], f'{r.label}: dR/R0 kymograph, {MODE_LABELS[m]}', vlim=lim, fig=fig)
    _angles(ax[-1], r, fig=fig)
    ax[-1].set_xlabel('time (s)')
    fig.tight_layout()
    return fig


def fig_mode_comparison(recs, P, bench_csv: Optional[str] = None, modes=('ratio', 'regress_rfp_modes', 'gfp_nuisance')):
    """RFP-mode regression helps: (a) |r| of every voxel's high-passed dR/R0 with the patch ZNCC per mode,
    (b) low-frequency variance per voxel per mode (control: all artifact), (c) worm001 null-region trace under
    each mode against the ZNCC, (d) the recording-wide benchmark numbers."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(15, 8.5))
    a = ax[0, 0]
    for r in recs:
        for m in modes:
            x = P[r.key]['r_zncc'].get(m)
            if x is None or x.size == 0:
                continue
            a.hist(x, bins=50, range=(0, 0.8), histtype='step', lw=1.6 if m == 'regress_rfp_modes' else 1.1, color=MODE_COLORS[m],
                   ls='-' if r.kind_key == 'sensor' else '--', label=f'{r.label}, {MODE_LABELS[m]} (median {np.nanmedian(x):.3f})', density=True)
    a.set_xlabel('|r| of voxel dR/R0 (high-passed) with patch ZNCC'); a.set_ylabel('density'); a.legend(fontsize=7); a.set_title('(a) how much each voxel follows registration quality')
    a = ax[0, 1]
    for r in recs:
        for m in modes:
            x = P[r.key]['var_lf'].get(m)
            if x is None or x.size == 0:
                continue
            x = np.sqrt(x[np.isfinite(x)])
            a.hist(x, bins=60, range=(0, np.nanpercentile(x, 99)), histtype='step', lw=1.6 if m == 'regress_rfp_modes' else 1.1, color=MODE_COLORS[m],
                   ls='-' if r.kind_key == 'sensor' else '--', label=f'{r.label}, {MODE_LABELS[m]} (median {np.nanmedian(x):.3f})', density=True)
    a.set_xlabel('low-frequency std of dR/R0 per voxel'); a.set_ylabel('density'); a.legend(fontsize=7); a.set_title('(b) residual slow fluctuations (control: all artifact)')
    a = ax[1, 0]
    sens = [r for r in recs if r.kind_key == 'sensor']
    if sens and 'null_region' in P[sens[0].key]['roi'].get(modes[0], {}):
        r = sens[0]
        for m in modes:
            y = P[r.key]['roi'][m]['null_region']
            a.plot(r.t_s, y, color=MODE_COLORS[m], lw=0.9, label=f"{MODE_LABELS[m]} (pre std {np.nanstd(y[r.pre & r.frame_ok]):.3f}, |r| ZNCC {abs(nan_corr(r.hp(np.where(r.pre, y, np.nan)), r.hp(np.asarray(r.pp.zncc_patch_mean_t, float)))):.2f})")
        a2 = a.twinx(); a2.plot(r.t_s, np.asarray(r.pp.zncc_patch_mean_t, float), color='k', lw=0.5, alpha=0.5); a2.set_ylabel('patch ZNCC'); a2.spines['right'].set_visible(True)
        if r.enc is not None:
            a.axvline(r.t_s[r.enc], color='red', ls='--', lw=1)
        a.set_title(f'(c) {r.label}: null region (no release sites) under each mode'); a.set_xlabel('time (s)'); a.set_ylabel('dR/R0'); a.legend(fontsize=7, loc='upper left')
    a = ax[1, 1]
    if bench_csv and os.path.exists(bench_csv):
        df = pd.read_csv(bench_csv)
        df = df[df['patch_flags'] == True] if 'patch_flags' in df else df  # noqa: E712
        rows = []
        for m in modes:
            c = df[(df['kind'] == 'gfp_control') & (df['correction'] == m)]
            s = df[(df['kind'] == 'sensor') & (df['correction'] == m)]
            if len(c) and len(s):
                rows.append({'mode': MODE_LABELS[m], 'control lf std': float(c['lf_std_median'].iloc[0]), 'control |r| ZNCC': float(c['median_abs_r_voxel_zncc'].iloc[0]),
                             'sensor null std': float(s['null_std_pre'].iloc[0]), 'sensor posture r': float(s['posture_r_all'].iloc[0]),
                             'sensor nerve ring': float(s['nr_response'].iloc[0])})
        tab = pd.DataFrame(rows).set_index('mode')
        a.axis('off')
        norm = tab / tab.iloc[0]
        t = a.table(cellText=[[f'{v:.3f}' for v in row] for row in tab.values], rowLabels=tab.index, colLabels=tab.columns, loc='center', cellLoc='center')
        t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.6)
        for (i, j), cell in t.get_celld().items():
            if i > 0 and j >= 0:
                v = norm.values[i - 1, j]
                good = v < 1 if tab.columns[j] != 'sensor nerve ring' else abs(v - 1) < 0.05
                cell.set_facecolor('#dff0d8' if (good and v != 1) else '#ffffff')
        a.set_title('(d) recording-wide benchmark (green = better than ratio)')
    else:
        a.axis('off')
    fig.tight_layout()
    return fig


def fig_posture_coupling(recs, P, n_null: int = 50):
    """Posture coupling per A-P bin (max |r| of the bin's mean-removed, high-passed signal with any body-angle
    segment) for the signal and for the RFP channel of each worm, with the circular-shift null. The control sits
    at its null; the sensor's signal sits above it while its own RFP channel does not."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(recs), figsize=(7.5 * len(recs), 4.2), sharey=True)
    ax = np.atleast_1d(ax)
    summary = []
    for a, r in zip(ax, recs):
        x = r.ap_axis_um()
        for name, K, col, ls in (('5-HT signal (dRR0_filtered)', r.kymo, r.color, '-'), ('RFP channel (R/Rref−1)', P[r.key]['profile']['rfp_rel'], '#d62728', '-'),
                                 ('GFP only (G/Gref−1)', P[r.key]['profile']['gfp_rel'], '#2ca02c', ':')):
            ci = r.coupling(K, n_null=n_null)
            for w, lw in (('all', 1.6), ('post', 1.0)):
                st = ci.get(w)
                if not st:
                    continue
                pb = st['per_bin']
                bins = np.flatnonzero(np.isfinite(K[r.frame_ok]).mean(0) >= 0.8)
                if w == 'all':
                    a.plot(x[bins], pb, color=col, lw=lw, ls=ls, label=f"{name}: median {st['median']:.2f} (null {st['null_median']:.2f})")
                    a.axhline(st['null_p90'], color=col, lw=0.6, ls='--', alpha=0.6)
                summary.append({'recording': r.label, 'signal': name, 'window': w, 'median |r|': st['median'], 'p90 |r|': st['p90'],
                                'null median': st['null_median'], 'null p90': st['null_p90'], 'variance explained by posture': st['frac_variance'], 'n frames': st['n_frames']})
            if 'pre' in ci and ci['pre'] and name.startswith('5-HT'):
                st = ci['pre']
                a.plot(x[bins], st['per_bin'], color=col, lw=0.8, ls='-.', alpha=0.7, label=f"5-HT signal, pre-encounter only: median {st['median']:.2f} (null {st['null_median']:.2f})")
        a.set_xlabel('anterior → posterior (µm)'); a.set_title(f'{r.label}: posture coupling per A-P bin (dashed = null 90th pct)'); a.legend(fontsize=7, loc='upper right')
    ax[0].set_ylabel('max |r| with any body-angle segment')
    fig.tight_layout()
    return fig, pd.DataFrame(summary)


def partial_coupling(r: Rec, K_sig: np.ndarray, K_rfp: np.ndarray, n_null: int = 30) -> dict:
    """Posture coupling of the signal's A-P pattern after removing, bin by bin, what the RFP channel's pattern
    in the same bin explains (least squares on good frames). What survives is not shared with the static channel:
    it is either 5-HT biology or a GFP-specific artifact, but not the registration error the RFP sees."""
    with np.errstate(all='ignore'):
        S = K_sig - np.nanmean(K_sig, 1, keepdims=True)
        Rf = K_rfp - np.nanmean(K_rfp, 1, keepdims=True)
    Sh, Rh = r.hp(S), r.hp(Rf)
    resid = Sh.copy()
    for b in range(S.shape[1]):
        ok = r.frame_ok & np.isfinite(Sh[:, b]) & np.isfinite(Rh[:, b])
        if ok.sum() < 30:
            continue
        den = float(Rh[ok, b] @ Rh[ok, b])
        beta = float(Sh[ok, b] @ Rh[ok, b]) / den if den > 0 else 0.0
        resid[:, b] = Sh[:, b] - beta * Rh[:, b]
    return r.coupling(resid, n_null=n_null), resid


def fig_sensor_posture_real(r: Rec, P, roi='nerve_ring', lag_s: float = 20.0):
    """Why the sensor's posture coupling looks like biology: (a) ROI signal vs head curvature, post encounter;
    (b) cross-correlation vs lag of the signal and of the RFP channel with head curvature / posture PC1 (a
    registration artifact is instantaneous and present in RFP; biology can lag and is absent from RFP);
    (c) the coupling survives removing everything the RFP modes explain (ratio vs regression, per bin)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2), gridspec_kw={'width_ratios': [2, 1.2, 1.2]})
    tr = r.roi_traces()
    hc = r.trace('beh_posture_head_curv')
    pc = np.asarray(r.pp.beh_posture_pc, float)[:, 0] if r.pp.has('beh_posture_pc') else None
    a = ax[0]
    if roi in tr:
        y = tr[roi].to_numpy(); yl = f'{roi} dR/R0'
    else:                                   # no ROIs drawn (controls): the A-P mean of the signal
        y = np.nanmean(r.kymo, 1); yl = 'dR/R0, mean over the worm'
    a.plot(r.t_s, y, color=r.color, lw=0.9, label=yl)
    if 'null_region' in tr and np.isfinite(tr['null_region'].to_numpy()).any():
        a.plot(r.t_s, tr['null_region'].to_numpy(), color='#7f7f7f', lw=0.7, label='null region')
    a.set_ylabel('dR/R0')
    if hc is not None:
        a2 = a.twinx(); a2.plot(r.t_s, hc, color='tab:purple', lw=0.6, alpha=0.7, label='head curvature'); a2.set_ylabel('head curvature (rad)', color='tab:purple'); a2.spines['right'].set_visible(True)
    if r.enc is not None:
        a.axvline(r.t_s[r.enc], color='red', ls='--', lw=1)
    a.legend(loc='upper left'); a.set_xlabel('time (s)'); a.set_title(f'{r.label}: {yl} and head curvature')
    a = ax[1]
    L = int(round(lag_s * r.fps))
    lags = np.arange(-L, L + 1)
    post = (~r.pre if r.enc is not None else np.ones(r.T, bool)) & r.frame_ok
    wlab = 'post-encounter' if r.enc is not None else 'all frames'
    sig = {'5-HT signal (A-P mean)': np.nanmean(r.kymo, 1), 'RFP channel (A-P mean)': np.nanmean(P[r.key]['profile']['rfp_rel'], 1)}
    if roi in tr:
        sig[f'5-HT {roi}'] = tr[roi].to_numpy()
    for (nm, s), col in zip(sig.items(), (r.color, '#d62728', '#2ca02c')):
        for cnm, c, ls in (('head curvature', hc, '-'), ('posture PC1', pc, ':')):
            if c is None:
                continue
            sh = r.hp(np.where(post, s, np.nan)); ch = r.hp(np.where(post, c, np.nan))
            xc = [nan_corr(np.roll(sh, k), ch) for k in lags]
            a.plot(lags / r.fps, xc, color=col, ls=ls, lw=1.2, label=f'{nm} × {cnm}')
    a.axvline(0, color='k', lw=0.5); a.axhline(0, color='k', lw=0.5)
    a.set_xlabel('lag (s): signal shifted later →'); a.set_ylabel(f'r ({wlab}, high-passed)'); a.set_title('cross-correlation with posture'); a.legend(fontsize=6)
    a = ax[2]
    x = r.ap_axis_um()
    Ks = r.kymo
    Kr = P[r.key]['profile']['rfp_rel']
    win = 'post' if r.enc is not None else 'all'
    ci_p, resid = partial_coupling(r, Ks, Kr)
    for name, K, ci, col, ls in (('5-HT signal', Ks, r.coupling(Ks, n_null=30), r.color, '-'),
                                 ('RFP channel', Kr, r.coupling(Kr, n_null=30), '#d62728', '-'),
                                 ('5-HT signal with its RFP bin trace regressed out', resid, ci_p, '#2ca02c', '-')):
        st = ci.get(win) or ci.get('all')
        if not st:
            continue
        bins = np.flatnonzero(np.isfinite(K[r.frame_ok]).mean(0) >= 0.8)      # same bin rule as coupling_index
        a.plot(x[bins], st['per_bin'], color=col, lw=1.3, ls=ls,
               label=f"{name}: median {st['median']:.2f} (null {st['null_median']:.2f}), var. expl. {100 * (st['frac_variance'] or 0):.0f} %")
        a.axhline(st['null_p90'], color=col, lw=0.6, ls='--')
    a.set_xlabel('anterior → posterior (µm)'); a.set_ylabel(f'max |r| with body angles ({win}-encounter)')
    a.set_title('what the RFP channel does not explain'); a.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_encounter(recs, P, rois=('nerve_ring', 'metacorpus', 'terminal_bulb', 'null_region')):
    """Encounter response: ROI traces of the sensor worm (and the null region) vs the control's population trace."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={'width_ratios': [2, 1]})
    for r in recs:
        if r.kind_key == 'sensor':
            tr = r.roi_traces()
            for nm in rois:
                if nm in tr:
                    ax[0].plot(r.t_s, tr[nm], lw=0.9, label=nm, color='#7f7f7f' if nm == 'null_region' else None)
            if r.enc is not None:
                ax[0].axvline(r.t_s[r.enc], color='red', ls='--', lw=1, label='encounter')
            ax[0].set_title(f'{r.label}: ROI responses'); ax[0].legend(); ax[0].set_xlabel('time (s)'); ax[0].set_ylabel('dR/R0')
            w = min(int(round(60 * r.fps)), r.T - (r.enc or 0))
            if r.enc is not None and 'nerve_ring' in tr:
                y = tr['nerve_ring'].to_numpy()
                ax[0].text(0.02, 0.95, f'nerve ring: mean(first 60 s after) − mean(pre) = {np.nanmean(y[r.enc:r.enc + w]) - np.nanmean(y[r.pre & r.frame_ok]):.2f}', transform=ax[0].transAxes, fontsize=8, va='top')
        else:
            y = np.nanmean(r.kymo, 1)
            ax[1].plot(r.t_s, y, color=r.color, lw=0.8, label=f'{r.label} (median {np.nanmedian(y):+.3f}, std {np.nanstd(y):.3f})')
            ax[1].axhline(0, color='k', lw=0.5)
            ax[1].set_title('GFP controls: population dR/R0'); ax[1].set_xlabel('time (s)'); ax[1].set_ylabel('dR/R0'); ax[1].legend(fontsize=8)
            ax[1].set_ylim(-0.5, 0.5)
    fig.tight_layout()
    return fig


def summary_table(recs, P) -> pd.DataFrame:
    rows = []
    for r in recs:
        m = r.meta
        pc = (m.get('posture_coupling') or {})
        nr = ((m.get('null_region') or {}).get('noise_floor') or {})
        z = np.asarray(r.pp.zncc_patch_mean_t, float)
        rows.append({'recording': r.label, 'correction': r.params.get('correction'), 'baseline': (m.get('baseline') or {}).get('source'),
                     'valid voxels': int(r.valid.sum()), 'dropped frames': int((~r.frame_ok).sum()),
                     'patch ZNCC median (pre / post)': f"{np.nanmedian(z[r.pre & r.frame_ok]):.3f} / {np.nanmedian(z[~r.pre & r.frame_ok]):.3f}" if r.enc else f'{np.nanmedian(z[r.frame_ok]):.3f}',
                     'posture coupling median (all / pre / post)': ' / '.join(f"{(pc.get(w) or {}).get('median', float('nan')):.2f}" for w in ('all', 'pre', 'post')),
                     'posture null median': f"{(pc.get('all') or {}).get('null_median', float('nan')):.2f}",
                     'variance explained by posture (all / post)': ' / '.join(f"{100 * ((pc.get(w) or {}).get('frac_variance') or 0):.0f} %" for w in ('all', 'post')),
                     'null region std pre / |r| ZNCC': f"{nr.get('std_pre', float('nan')) or float('nan'):.3f} / {nr.get('r_zncc_pre', float('nan')) or float('nan'):.2f}" if nr.get('std_pre') else 'n/a',
                     'population dR/R0 median': f"{np.nanmedian(np.nanmean(r.kymo, 1)):+.3f}"})
    return pd.DataFrame(rows).set_index('recording').T


# ----------------------------------------------------------------------------- is a control worm a matched control?
def movement_table(recs, P=None) -> pd.DataFrame:
    """How much each worm moves and bends, how well it registers, and how posture-locked its RFP channel is.
    A GFP control is a matched control for the sensor's posture coupling only if its RFP-channel coupling and its
    bending statistics are comparable (needs ``P[r.key]['profile']['rfp_rel']`` from ``mode_profiles`` for the RFP row)."""
    rows = []
    for r in recs:
        ok = r.frame_ok
        z = np.asarray(r.pp.zncc_patch_mean_t, float)
        sp = r.trace('beh_speed')
        hc = r.trace('beh_posture_head_curv')
        ang = r.angles
        row = {'recording': r.label, 'kind': r.kind, 'frames': r.T, 'dropped frames': int((~ok).sum()), 'valid voxels': int(r.valid.sum())}
        if sp is not None:
            row['speed median'] = float(np.nanmedian(sp[ok])); row['speed p90'] = float(np.nanpercentile(sp[ok], 90))
            row['fraction of frames moving (> 0.01)'] = float(np.nanmean(sp[ok] > 0.01))
        if hc is not None:
            row['|head curvature| median'] = float(np.nanmedian(np.abs(hc[ok])))
            row['head curvature hp std'] = float(np.nanstd(r.hp(np.where(ok, hc, np.nan))))
        if ang is not None:
            with np.errstate(all='ignore'):
                a = ang - np.nanmean(ang, 1, keepdims=True)
            row['body angle hp std (rad, over segments)'] = float(np.nanmean(np.nanstd(r.hp(np.where(ok[:, None], a, np.nan)), 0)))
        row['patch ZNCC median'] = float(np.nanmedian(z[ok])); row['patch ZNCC std (hp)'] = float(np.nanstd(r.hp(np.where(ok, z, np.nan))))
        row['patch-flagged samples (median voxel)'] = float(np.nanmedian(np.asarray(r.pp.patch_bad_frac)[r.valid]))
        row['RFP excess noise (median voxel)'] = float(np.nanmedian(np.asarray(r.pp.rfp_excess)[r.valid]))
        pc = (r.meta.get('posture_coupling') or {}).get('all') or {}
        row['signal posture coupling'] = pc.get('median'); row['signal coupling null'] = pc.get('null_median')
        if P is not None and r.key in P and 'rfp_rel' in P[r.key]['profile']:
            ci = r.coupling(P[r.key]['profile']['rfp_rel'], n_null=30).get('all') or {}
            row['RFP-channel posture coupling'] = ci.get('median'); row['RFP coupling null'] = ci.get('null_median')
            row['RFP-channel variance explained by posture'] = ci.get('frac_variance')
        rows.append(row)
    return pd.DataFrame(rows).set_index('recording').T


# ============================================================================= amplitude-aware posture tests
from . import posture_amplitude as PA  # noqa: E402

CLASS_LABELS = {'bend_pos': 'head bend onset (+)', 'bend_neg': 'head bend onset (−)', 'headbend_peak': 'head-curvature peak',
                'move_onset': 'movement onset', 'reversal': 'reversal onset'}


def amplitude_results(recs: list, force: bool = False) -> dict:
    """{r.key: posture_amplitude result} (cached in <preprocess>/qc/posture_amplitude.npz)."""
    return {r.key: PA.run_cached(r.out_dir, force=force) for r in recs}


def _ap_centers():
    return (np.arange(PA.N_AP_BINS) + 0.5) / PA.N_AP_BINS


def fig_zncc_vs_signal(recs: list, roi: str = 'nerve_ring'):
    """What the mean patch ZNCC does and does not tell: its correlation with the signal and with posture (post
    encounter), the pre-encounter nerve-ring ramp against the ZNCC, and the RFP channel's posture coupling, which
    exists whether or not the ZNCC sees it."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2), gridspec_kw={'width_ratios': [2, 1.4, 1.2]})
    W = [r for r in recs if r.kind_key == 'sensor']
    rows = []
    for r in recs:
        z = np.asarray(r.pp.zncc_patch_mean_t, float)
        sel = (~r.pre if r.enc is not None else np.ones(r.T, bool)) & r.frame_ok
        zh = r.hp(np.where(sel, z, np.nan))
        row = {'recording': r.label}
        sig = np.nanmean(r.kymo, 1)
        row['r(ZNCC, population signal)'] = nan_corr(zh, r.hp(np.where(sel, sig, np.nan)))
        if r.kind_key == 'sensor':
            tr = r.roi_traces()
            if roi in tr:
                row[f'r(ZNCC, {roi})'] = nan_corr(zh, r.hp(np.where(sel, tr[roi].to_numpy(), np.nan)))
        hc = r.trace('beh_posture_head_curv'); pc = np.asarray(r.pp.beh_posture_pc, float)[:, 0]
        row['r(ZNCC, head curvature)'] = nan_corr(zh, r.hp(np.where(sel, hc, np.nan)))
        row['r(ZNCC, posture PC1)'] = nan_corr(zh, r.hp(np.where(sel, pc, np.nan)))
        row['r(ZNCC, |head curvature|)'] = nan_corr(zh, r.hp(np.where(sel, np.abs(hc), np.nan)))
        rows.append(row)
    tab = pd.DataFrame(rows).set_index('recording')
    a = ax[0]
    if W:
        r = W[0]; tr = r.roi_traces(); z = np.asarray(r.pp.zncc_patch_mean_t, float)
        if roi in tr:
            a.plot(r.t_s, tr[roi], color=r.color, lw=1.0, label=f'{roi} dR/R0')
        a.set_ylabel('dR/R0')
        a2 = a.twinx(); a2.plot(r.t_s, z, color='tab:green', lw=0.6, alpha=0.8, label='mean patch ZNCC'); a2.set_ylabel('patch ZNCC', color='tab:green'); a2.spines['right'].set_visible(True)
        if r.enc is not None:
            a.axvline(r.t_s[r.enc], color='red', ls='--', lw=1)
        a.set_xlim(0, min(r.t_s[-1], r.t_s[r.enc] + 120) if r.enc is not None else r.t_s[-1])
        a.set_title(f'{r.label}: the pre-encounter {roi} ramp and the registration quality'); a.legend(loc='upper left'); a.set_xlabel('time (s)')
    a = ax[1]
    a.axis('off')
    t = a.table(cellText=[[f'{v:+.2f}' if np.isfinite(v) else '' for v in row] for row in tab.values], rowLabels=tab.index,
                colLabels=[c.replace('r(ZNCC, ', '').rstrip(')') for c in tab.columns], loc='center', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.6)
    a.set_title('r of hp(mean patch ZNCC) with … (post-encounter / all frames)')
    a = ax[2]
    labels, vals, cols = [], [], []
    for r in recs:
        pc = (r.meta.get('posture_coupling') or {}).get('all') or {}
        labels += [f'{r.label}\nsignal', f'{r.label}\nRFP chan']
        vals += [pc.get('median', np.nan), np.nan]
        cols += [r.color, '#d62728']
    a.bar(range(len(vals)), vals, color=cols)
    a.set_xticks(range(len(labels))); a.set_xticklabels(labels, fontsize=7, rotation=30, ha='right')
    a.set_ylabel('posture coupling (median max |r|)'); a.set_title('posture coupling is measured on the channels, not on the ZNCC')
    fig.tight_layout()
    return fig, tab


def fig_pta_bins(recs: list, A: dict, classes=('bend_pos', 'bend_neg', 'headbend_peak', 'move_onset')):
    """Posture-event-triggered response amplitude (log units, response window minus baseline) per normalised A-P
    bin: every worm's mean with its 95 % bootstrap CI over events; the controls form the artifact envelope."""
    import matplotlib.pyplot as plt
    classes = [c for c in classes if all(c in A[r.key]['classes'] for r in recs)]
    fig, ax = plt.subplots(1, len(classes), figsize=(5.2 * len(classes), 4.2), sharey=True)
    ax = np.atleast_1d(ax)
    x = _ap_centers()
    for a, c in zip(ax, classes):
        for r in recs:
            p = PA.pta_amplitude(A[r.key], c, 'bin')
            a.plot(x, p['mean'], color=r.color, lw=1.6, label=f"{r.label} (n = {p['n_events']})")
            a.fill_between(x, p['lo'], p['hi'], color=r.color, alpha=0.18, lw=0)
        a.axhline(0, color='k', lw=0.5)
        a.set_title(CLASS_LABELS.get(c, c)); a.set_xlabel('normalised A-P position (0 = nose)'); a.legend(fontsize=7)
    ax[0].set_ylabel('event-triggered Δ log level (0–10 s after − baseline)')
    fig.tight_layout()
    return fig


def pta_envelope_table(recs: list, A: dict, classes=('bend_pos', 'bend_neg', 'headbend_peak', 'move_onset')) -> pd.DataFrame:
    """Per class: the sensor's |response| per A-P bin vs the max over controls of the upper CI of |response|
    (median over bins of the margin, and the number of bins where the sensor exceeds the control envelope)."""
    rows = []
    sens = [r for r in recs if r.kind_key == 'sensor']
    ctrl = [r for r in recs if r.kind_key == 'control']
    for c in classes:
        if not all(c in A[r.key]['classes'] for r in recs):
            continue
        env = np.nanmax(np.stack([np.maximum(np.abs(PA.pta_amplitude(A[r.key], c, 'bin')['lo']), np.abs(PA.pta_amplitude(A[r.key], c, 'bin')['hi'])) for r in ctrl]), 0)
        for r in sens:
            p = PA.pta_amplitude(A[r.key], c, 'bin')
            lo_abs = np.where(np.sign(p['lo']) == np.sign(p['hi']), np.minimum(np.abs(p['lo']), np.abs(p['hi'])), 0.0)   # CI excludes 0 -> its nearest edge
            margin = lo_abs - env
            rows.append({'class': CLASS_LABELS.get(c, c), 'sensor': r.label, 'n events': p['n_events'],
                         'sensor |response| median': float(np.nanmedian(p['abs_mean'])), 'control envelope median': float(np.nanmedian(env)),
                         'bins above envelope': int(np.nansum(margin > 0)), 'of bins': int(np.isfinite(margin).sum()),
                         'median margin': float(np.nanmedian(margin))})
    return pd.DataFrame(rows)


def pta_excess_ap(recs: list, A: dict, classes=('bend_pos', 'bend_neg', 'headbend_peak', 'move_onset')) -> np.ndarray:
    """(N_AP_BINS,) max over classes of (sensor CI-lower |response| − control envelope); > 0 = above the controls."""
    sens = [r for r in recs if r.kind_key == 'sensor'][0]
    ctrl = [r for r in recs if r.kind_key == 'control']
    out = np.full(PA.N_AP_BINS, -np.inf)
    for c in classes:
        if not all(c in A[r.key]['classes'] for r in recs):
            continue
        env = np.nanmax(np.stack([np.maximum(np.abs(PA.pta_amplitude(A[r.key], c, 'bin')['lo']), np.abs(PA.pta_amplitude(A[r.key], c, 'bin')['hi'])) for r in ctrl]), 0)
        p = PA.pta_amplitude(A[sens.key], c, 'bin')
        lo_abs = np.where(np.sign(p['lo']) == np.sign(p['hi']), np.minimum(np.abs(p['lo']), np.abs(p['hi'])), 0.0)
        out = np.fmax(out, lo_abs - env)
    out[~np.isfinite(out)] = np.nan
    return out


def fig_conserved_mass(recs: list, A: dict, classes=('bend_pos', 'bend_neg', 'headbend_peak', 'move_onset'), rois=None):
    """Conserved-mass test per ROI: the event-triggered |response| of the per-voxel core mean (artifact-prone) vs the
    fluorescence integrated over the dilated ROI (displacement-immune): integrated GFP, integrated RFP (defocus /
    intensity) and their ratio. Bars = mean |response| over event classes with the CI half-width."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(recs), figsize=(6.2 * len(recs), 4.4), sharey=True)
    ax = np.atleast_1d(ax)
    tabs = []
    for a, r in zip(ax, recs):
        res = A[r.key]
        names = [n for n in res['roi_names'] if (rois is None or n in rois)]
        cls = [c for c in classes if c in res['classes']]
        kinds = [('core (per-voxel mean of dR/R0)', lambda c: PA.pta_amplitude(res, c, 'roi'), r.color),
                 ('integrated GFP (dilated ROI)', lambda c: PA.integrated_pta(res, c, 'G'), '#2ca02c'),
                 ('integrated RFP (dilated ROI)', lambda c: PA.integrated_pta(res, c, 'R'), '#d62728'),
                 ('integrated ratio G/R', lambda c: PA.integrated_pta(res, c, 'ratio'), 'k')]
        width = 0.2
        for k, (lab, fn, col) in enumerate(kinds):
            vals = np.stack([fn(c)['abs_mean'] for c in cls])                    # (n_cls, n_roi)
            ci = np.stack([(fn(c)['hi'] - fn(c)['lo']) / 2 for c in cls])
            idx = [res['roi_names'].index(n) for n in names]
            m = np.nanmean(vals[:, idx], 0); e = np.nanmean(ci[:, idx], 0)
            a.bar(np.arange(len(names)) + (k - 1.5) * width, m, width, yerr=e, color=col, label=lab, error_kw={'lw': 0.6})
            for n, mv in zip(names, m):
                tabs.append({'recording': r.label, 'roi': n, 'measure': lab, 'mean |response| over classes': float(mv)})
        a.set_xticks(range(len(names))); a.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        a.set_title(f'{r.label}: event-triggered |Δ log| per ROI'); a.legend(fontsize=7)
    ax[0].set_ylabel('|Δ log level| (mean over event classes)')
    fig.tight_layout()
    return fig, pd.DataFrame(tabs)


def fig_excess(recs: list, A: dict, model: dict, ex: dict, sensor_key: str):
    """Control-calibrated artifact model: measured vs predicted posture-locked amplitude on the controls and the
    sensor, the sensor's excess z map (z-MIP) and the excess distribution per ROI against the controls' residuals."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
    a = fig.add_subplot(gs[0, 0])
    for r in recs:
        f = PA.voxel_features(A[r.key])
        pred = np.column_stack([np.ones(len(f['X'])), f['X']]) @ model['beta']
        sub = np.random.default_rng(0).choice(len(pred), min(4000, len(pred)), replace=False)
        a.scatter(np.exp(pred[sub]), np.exp(f['y'][sub]), s=3, alpha=0.3, color=r.color, label=r.label)
    lim = [1e-3, 1.0]
    a.plot(lim, lim, 'k-', lw=0.8); a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel('predicted posture-locked amplitude (from RFP, gradients, jitter)'); a.set_ylabel('measured A_G (log-level std)')
    a.set_title(f"artifact model fitted on controls: LOWO R² {', '.join(f'{v:.2f}' for v in model['r2_leave_one_worm_out'])}"); a.legend(fontsize=8)
    a = fig.add_subplot(gs[0, 1])
    names = model['names']
    a.barh(range(len(names)), model['beta'], color='#7f7f7f'); a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=8); a.axvline(0, color='k', lw=0.5)
    a.set_title('model coefficients (log-log)')
    a = fig.add_subplot(gs[0, 2])
    sens = [r for r in recs if r.key == sensor_key][0]
    for r in recs:
        f = PA.voxel_features(A[r.key])
        resid = f['y'] - (np.column_stack([np.ones(len(f['X'])), f['X']]) @ model['beta'])
        a.hist(resid / model['resid_std'], bins=80, range=(-4, 4), density=True, histtype='step', lw=1.4, color=r.color,
               label=f'{r.label}: median {np.median(resid) / model["resid_std"]:+.2f}, > 1: {100 * np.mean(resid / model["resid_std"] > 1):.0f} %')
    a.axvline(0, color='k', lw=0.5); a.set_xlabel('excess z = (log A_G − predicted) / control residual std'); a.set_ylabel('density'); a.legend(fontsize=7)
    a.set_title('excess posture-locked amplitude per voxel')
    a = fig.add_subplot(gs[1, :2])
    zmap = ex['z']
    with np.errstate(all='ignore'):
        mip = np.nanmax(np.where(np.isfinite(zmap), zmap, -np.inf), 0); mip[~np.isfinite(mip)] = np.nan
    im = a.imshow(mip, cmap='RdBu_r', vmin=-3, vmax=3); fig.colorbar(im, ax=a, fraction=0.02, label='excess z (max over z)')
    a.set_title(f'{sens.label}: where the posture-locked amplitude exceeds the control model (red)'); a.set_xticks([]); a.set_yticks([])
    a = fig.add_subplot(gs[1, 2])
    rois = PA.rois_for(sens.out_dir, sens.pp)
    summ = PA.excess_summary(ex['z'], rois, sens.valid)
    names = [n for n in rois if n in summ]
    a.barh(range(len(names)), [summ[n]['mean'] for n in names], color=[sens.color if summ[n]['mean'] > 0 else '#7f7f7f' for n in names])
    a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=8); a.axvline(0, color='k', lw=0.5); a.axvline(1, color='k', ls=':', lw=0.8)
    a.set_xlabel('mean excess z over ROI voxels'); a.set_title('excess per ROI (dotted: z = 1)')
    fig.tight_layout()
    return fig, pd.DataFrame(summ).T


def posture_amplitude_table(recs: list, P: dict) -> pd.DataFrame:
    """Amplitude of the posture-locked A-P pattern in dR/R0 and in level-invariant log units: held-out ridge of each
    bin's mean-removed, high-passed trace on the 100 body-angle segments; median over bins of the std of the
    posture-predicted part, next to the total std."""
    rows = []
    for r in recs:
        A = r.angles
        for name, K in (('signal', r.kymo), ('GFP only', P[r.key]['profile']['gfp_rel']), ('RFP channel', P[r.key]['profile']['rfp_rel'])):
            for units, Ku in (('dR/R0', K), ('log level', np.log(np.clip(1 + K, 1e-3, None)))):
                wins = {'all': r.frame_ok}
                if r.enc is not None:
                    wins['pre'] = r.frame_ok & r.pre; wins['post'] = r.frame_ok & ~r.pre
                for w, rows_sel in wins.items():
                    bin_ok = np.isfinite(Ku[rows_sel]).mean(0) >= 0.8
                    Kb = Ku[:, bin_ok]
                    with np.errstate(all='ignore'):
                        Pm = Kb - np.nanmean(Kb, 1, keepdims=True)
                    ok = rows_sel & np.isfinite(Pm).all(1) & np.isfinite(A).all(1)
                    Ph = r.hp(np.where(ok[:, None], Pm, np.nan)); Ah = r.hp(np.where(ok[:, None], A, np.nan))
                    both = np.isfinite(Ph).all(1) & np.isfinite(Ah).all(1)
                    X, Y = Ph[both], Ah[both]
                    if len(X) < 40:
                        continue
                    Yz = (Y - Y.mean(0)) / np.maximum(Y.std(0), 1e-9)
                    a, s, r2, a0 = PA.ridge_amplitude(X, Yz, PA._blocks(len(X), r.fps), n_null=10)
                    rows.append({'recording': r.label, 'window': w, 'signal': name, 'units': units, 'n frames': len(X),
                                 'posture-predicted std (median bin)': float(np.nanmedian(a)), 'chance level (shift null)': float(np.nanmedian(a0)),
                                 'null-corrected': float(np.nanmedian(PA.null_corrected(a, a0))), 'total std': float(np.nanmedian(s)),
                                 'held-out R² (median bin)': float(np.nanmedian(r2))})
    return pd.DataFrame(rows).set_index(['recording', 'window', 'signal', 'units'])


def fig_pta_traces(recs: list, A: dict, classes=('bend_pos', 'bend_neg', 'headbend_peak', 'move_onset'), band=(0.55, 0.75)):
    """THE direct comparison: how much the signal changes around posture events, sensor vs controls, on the same axes.
    Row 1: whole-worm event-triggered mean of the log level (≈ fractional change) with 95 % CI over events.
    Row 2: the same for the A-P band ``band`` (normalised; 0.55–0.75 holds worm001's isthmus and nerve ring).
    Row 3: the conserved-mass version (integrated G/R over the dilated A-P bands, mean over bands), which a
    displacement cannot produce. Right column: the response amplitude (0–10 s after − baseline) per class."""
    import matplotlib.pyplot as plt
    classes = [c for c in classes if all(c in A[r.key]['classes'] for r in recs)]
    fig, ax = plt.subplots(3, len(classes) + 1, figsize=(4.6 * (len(classes) + 1), 10), gridspec_kw={'width_ratios': [1] * len(classes) + [1.1]})
    x_bins = _ap_centers()
    bsel = (x_bins >= band[0]) & (x_bins < band[1])
    rows_spec = [('whole worm', None), (f'A-P band {band[0]:.2f}–{band[1]:.2f} (isthmus / nerve ring)', bsel), ('integrated G/R over dilated bands (displacement-immune)', 'int')]
    amp = {k: {} for k, _ in rows_spec}
    for j, c in enumerate(classes):
        for i, (rname, sel) in enumerate(rows_spec):
            a = ax[i, j]
            for r in recs:
                res = A[r.key]
                t = res['off'] / res['fps']
                if isinstance(sel, str):
                    x = res['int_logG'] - res['int_logR']
                    bands = [k for k, n in enumerate(res['roi_names']) if n.startswith('band_')]
                    T = res['T']; off = res['off']
                    b_sel = (off >= int(round(res['params']['base_s'][0] * res['fps']))) & (off < int(round(res['params']['base_s'][1] * res['fps'])))
                    W = []
                    for e in res['events'][c]:
                        idx = e + off; inside = (idx >= 0) & (idx < T)
                        w = np.full((len(off), x.shape[1]), np.nan); w[inside] = x[idx[inside]]
                        with np.errstate(all='ignore'):
                            W.append(np.nanmean(w[:, bands] - np.nanmean(w[b_sel][:, bands], 0)[None], 1))
                    W = np.asarray(W)
                else:
                    Wb = res['ev_bin'][c]                                        # (n_ev, n_off, bins), baseline-subtracted
                    wts = res['bin_nvox'] * (np.ones(PA.N_AP_BINS) if sel is None else sel.astype(float))
                    with np.errstate(all='ignore'):
                        W = np.nansum(np.nan_to_num(Wb) * wts[None, None], 2) / np.maximum((np.isfinite(Wb) * wts[None, None]).sum(2), 1)
                        W[(np.isfinite(Wb) * wts[None, None]).sum(2) == 0] = np.nan
                n_ev = W.shape[0]
                rng = np.random.default_rng(0)
                with np.errstate(all='ignore'):
                    m = np.nanmean(W, 0)
                    boots = np.stack([np.nanmean(W[rng.integers(0, n_ev, n_ev)], 0) for _ in range(300)])
                    lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
                    resp = np.nanmean(W[:, res['resp_sel']], 1)
                a.plot(t, m, color=r.color, lw=1.6, label=f'{r.label} (n = {n_ev})')
                a.fill_between(t, lo, hi, color=r.color, alpha=0.18, lw=0)
                amp[rname][(c, r.label)] = (float(np.nanmean(resp)), float(np.nanpercentile([np.nanmean(resp[rng.integers(0, n_ev, n_ev)]) for _ in range(300)], 2.5)),
                                            float(np.nanpercentile([np.nanmean(resp[rng.integers(0, n_ev, n_ev)]) for _ in range(300)], 97.5)), r.color)
            a.axvline(0, color='k', lw=0.6); a.axhline(0, color='k', lw=0.5)
            a.axvspan(0, 10, color='k', alpha=0.04, lw=0)
            if i == 0:
                a.set_title(CLASS_LABELS.get(c, c))
            if j == 0:
                a.set_ylabel(f'{rname}\nΔ log level (≈ fractional change)', fontsize=9)
            if i == 2:
                a.set_xlabel('time from event (s)')
            if i == 0 and j == 0:
                a.legend(fontsize=7)
    for i, (rname, _) in enumerate(rows_spec):
        a = ax[i, -1]
        width = 0.8 / len(recs)
        for k, r in enumerate(recs):
            vals = [amp[rname][(c, r.label)] for c in classes]
            xs = np.arange(len(classes)) + (k - (len(recs) - 1) / 2) * width
            a.bar(xs, [v[0] for v in vals], width, yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], color=r.color, label=r.label, error_kw={'lw': 0.7})
        a.axhline(0, color='k', lw=0.5); a.set_xticks(range(len(classes))); a.set_xticklabels([CLASS_LABELS.get(c, c).replace(' onset', '\nonset').replace(' peak', '\npeak') for c in classes], fontsize=7)
        a.set_title('response amplitude (0–10 s after − baseline)', fontsize=9)
        if i == 0:
            a.legend(fontsize=7)
    fig.tight_layout()
    tab = pd.DataFrame([{'row': rn, 'class': CLASS_LABELS.get(c, c), 'recording': lab, 'response': v[0], 'ci_lo': v[1], 'ci_hi': v[2]}
                        for rn, d in amp.items() for (c, lab), v in d.items()])
    return fig, tab


# ============================================================================= notebook-level steps (were cells)
def roi_ap_positions(rec: Rec, A: dict) -> dict:
    """Where the hand-drawn ROIs sit on the normalised A-P axis (0 = anterior tissue edge) of a recording
    (was cell 38 of rfp_modes_story.ipynb)."""
    apn = A[rec.key]['ap_norm']
    return {n: round(float(np.mean(apn[np.flatnonzero(m.any((0, 1)))])), 2)
            for n, m in PA.rois_for(rec.out_dir, rec.pp).items() if not n.startswith('band')}


def fit_and_write_excess(sensor: Rec, controls: list, A: dict, recs: list = None):
    """Fit the control-calibrated artifact model on the controls, apply it to the sensor and WRITE the excess map
    into the sensor dataset (``<preprocess>/qc/posture_excess.npz``), which ``dimred.posture_verdict`` reads.
    Side effect on /orcd/data: this is the one step of the story that writes next to the data (was cell 42).
    Returns (model, excess, path)."""
    recs = recs or [sensor] + list(controls)
    model = PA.fit_artifact_model([A[c.key] for c in controls])
    ex = PA.excess_map(A[sensor.key], model)
    pta_ap = pta_excess_ap(recs, A)
    path = PA.write_excess(sensor.out_dir, ex, model, pta_excess_ap=pta_ap, ap_norm_=A[sensor.key]['ap_norm'],
                           controls=[c.label for c in controls])
    print('model:', dict(zip(model['names'], np.round(model['beta'], 3))), '\nin-sample R²', np.round(model['r2_in_sample'], 2),
          'leave-one-worm-out R²', np.round(model['r2_leave_one_worm_out'], 2), '\nresidual std (control null)',
          round(model['resid_std'], 3), '\n->', path)
    return model, ex, path


def verdict_table(nd2_or_dir: str, run: str = 'default') -> pd.DataFrame:
    """Posture verdict of every posture-coupled component of a saved dimred run (was cell 44)."""
    from ..dimred.posture_verdict import run_saved
    verd = run_saved(nd2_or_dir, run, verbose=False)
    rows = [{'window': w, 'method': m, 'component': v['label'], **{k: v[k] for k in ('verdict', 'z_excess', 'coherent_frac', 'ap_margin')}}
            for w, d in verd.items() for m, vs in d.items() for v in vs if v['verdict'] != 'not posture-coupled']
    return pd.DataFrame(rows)


def make_all(sensor: Rec, controls: list, bench_csv: Optional[str] = None, write_excess: bool = False,
             dimred_run: Optional[str] = 'default', modes=('ratio', 'regress_rfp_modes', 'gfp_nuisance')) -> dict:
    """Every saved figure of the story notebook, in order (01_overview ... 12_excess_model) -> figures/story/.
    ``write_excess`` also runs :func:`fit_and_write_excess` (writes into the sensor dataset). Returns the tables."""
    import matplotlib.pyplot as plt
    set_style()
    recs = [sensor] + list(controls)
    bench_csv = BENCH_CSV if bench_csv is None else bench_csv
    out = {}
    P = {r.key: mode_profiles(r, modes=modes) for r in recs}
    out['movement_table'] = movement_table(recs, P)
    plt.close(save(fig_overview(recs), '01_overview'))
    plt.close(save(fig_registration_quality(recs), '02_registration_quality'))
    plt.close(save(fig_rfp_kymographs(recs, P), '03_rfp_channel_kymographs'))
    for i, r in enumerate(recs):
        tag = 'sensor' if r.kind_key == 'sensor' else f'control{os.path.basename(r.out_dir)[-3:]}'
        plt.close(save(fig_rfp_modes(r), f'04{"abcdefgh"[i]}_rfp_modes_{tag}'))
        plt.close(save(fig_mode_kymographs(r, P), f'05{"abd"[i] if i < 3 else "efgh"[i - 3]}_mode_kymographs_{tag}'))
    plt.close(save(fig_mode_comparison(recs, P, bench_csv=bench_csv), '05c_mode_comparison'))
    fig, out['coupling_table'] = fig_posture_coupling(recs, P)
    plt.close(save(fig, '06_posture_coupling'))
    plt.close(save(fig_sensor_posture_real(sensor, P, roi='nerve_ring'), '07a_sensor_posture_worm001'))
    for i, c in enumerate(controls):
        plt.close(save(fig_sensor_posture_real(c, P, roi='nerve_ring'), f'07{"bcde"[i]}_sensor_posture_{os.path.basename(c.out_dir)[-7:]}'))
    plt.close(save(fig_encounter(recs, P), '08_encounter'))
    out['summary_table'] = summary_table(recs, P)
    fig, out['zncc_table'] = fig_zncc_vs_signal(recs)
    plt.close(save(fig, '09_zncc_vs_signal'))
    out['posture_amplitude_table'] = posture_amplitude_table(recs, P)
    A = amplitude_results(recs)
    fig, out['pta_table'] = fig_pta_traces(recs, A)
    plt.close(save(fig, '10a_pta_traces'))
    plt.close(save(fig_pta_bins(recs, A), '10_pta_bins'))
    out['pta_envelope_table'] = pta_envelope_table(recs, A)
    out['roi_ap_positions'] = roi_ap_positions(sensor, A)
    fig, out['cm_bands'] = fig_conserved_mass(recs, A, rois=[f'band_{i}' for i in range(8)])
    plt.close(save(fig, '11a_conserved_mass_bands'))
    fig, out['cm_rois'] = fig_conserved_mass([sensor], A, rois=['terminal_bulb', 'metacorpus', 'isthmus', 'nerve_ring', 'procorpus', 'null_region'])
    plt.close(save(fig, '11b_conserved_mass_rois'))
    if write_excess:
        model, ex, _ = fit_and_write_excess(sensor, controls, A, recs)
    else:
        model = PA.fit_artifact_model([A[c.key] for c in controls])
        ex = PA.excess_map(A[sensor.key], model)
    fig, out['excess_table'] = fig_excess(recs, A, model, ex, sensor.key)
    plt.close(save(fig, '12_excess_model'))
    if dimred_run:
        try:
            out['verdict_table'] = verdict_table(sensor.out_dir, dimred_run)
        except FileNotFoundError as e:
            print(f'[story] verdict table skipped: {e}')
    return out
