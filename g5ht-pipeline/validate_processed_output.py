#!/usr/bin/env python
"""Validate a single processed g5ht dataset and write outputs to <OUT_DIR>/validation/.

This script replicates every check in validate_processed_output.ipynb, writing the
same text metrics, plots, montages, and movies — without requiring a Jupyter kernel.

Intended to be called by parbatch/run_validation.py (and ultimately from the Slurm
array job submitted by parbatch/launch_validation.py), but can also be run directly:

    # Validate one dataset (manual run):
    cd ~/code/g5ht/g5ht-pipeline
    uv run --no-sync python validate_processed_output.py \\
        --nd2 /orcd/data/flavell/001/g5ht/DATA/20260610/date-20260610_strain-ISg5HT_condition-starvedpatch_worm011.nd2

    # Override stack length (default: 41):
    uv run --no-sync python validate_processed_output.py \\
        --nd2 /path/to/dataset.nd2 --stack-length 41

    # Specify a custom noise file:
    uv run --no-sync python validate_processed_output.py \\
        --nd2 /path/to/dataset.nd2 --noise-path noise/noise_111125.tif

Outputs (all under <OUT_DIR>/validation/):
    summary.csv                       — aggregated pass/warn/fail metrics
    00_inventory.csv                  — artifact presence table
    shear/01_shear_zmontage.png
    shear/01_shear_raw_vs_corrected.png  (only if raw .nd2 is accessible)
    channel/02_channel_alignment.png
    bleach/03_bleach_correction.png
    mip/04_mip_samples.png
    zselection/05_zselection.png
    segment/06_segmentation.png
    segment/06_mask_area.png
    spline/07_spline.png
    orient/08_orient.png
    warp/09_warped.png
    fixed/10_fixed.png
    registration/11_registration.png
    registration/11_fixed_vs_registered.mp4
    finetuned/12_finetuned.png
    finetuned/12_elastix_vs_finetuned.mp4
"""

import argparse
import glob
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — safe on compute nodes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

warnings.filterwarnings('ignore')

# --- optional skimage -----------------------------------------------------------
try:
    from skimage.registration import phase_cross_correlation
    from skimage.measure import label as cc_label
    HAVE_SKIMAGE = True
except Exception:
    HAVE_SKIMAGE = False

# -------------------------------------------------------------------------------
# Global state (populated by run())
# -------------------------------------------------------------------------------
OUT_DIR: Path
VAL_DIR: Path
num_frames: int
N_KEEP: int
z2keep: tuple
HAVE_ND2: bool
INPUT_ND2_PTH: str
STACK_LENGTH: int
NOISE_PTH: str
SUMMARY: list   # collected metrics -> written to validation/summary.csv at the end

height = width = num_channels = None


# -------------------------------------------------------------------------------
# Helpers (mirrors validate_processed_output.ipynb)
# -------------------------------------------------------------------------------

def log_metric(step, name, value, status='info', note=''):
    tag = {'ok': '[ OK ]', 'warn': '[WARN]', 'fail': '[FAIL]', 'info': '[INFO]'}.get(status, '[    ]')
    vs = f'{value:.4g}' if isinstance(value, (int, float, np.floating)) else str(value)
    print(f'  {tag} {name}: {vs}' + (f'  ({note})' if note else ''), flush=True)
    SUMMARY.append(dict(step=step, metric=name, value=value, status=status, note=note))


def save_fig(fig, name, subdir='.'):
    d = VAL_DIR / subdir
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    fig.savefig(p, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved  {p.relative_to(VAL_DIR)}', flush=True)
    return p


def list_tifs(subdir):
    d = Path(OUT_DIR) / subdir
    return sorted(d.glob('*.tif')) if d.is_dir() else []


def frame_num(path):
    stem = Path(path).stem
    return int(stem[:4]) if stem[:4].isdigit() else -1


def read_tif(path):
    return tifffile.imread(str(path))


def has(name):
    p = Path(OUT_DIR) / name
    if p.is_dir():
        return len(list(p.glob('*.tif'))) > 0
    if any(ch in name for ch in '*?['):
        return len(list(Path(OUT_DIR).glob(name))) > 0
    return p.exists()


def mip_z(vol):
    """(Z, C, H, W) -> (C, H, W) max-intensity projection over z."""
    return vol.max(axis=0)


def norm_pct(img, lo=1, hi=99):
    a, b = np.percentile(img, lo), np.percentile(img, hi)
    return np.clip((img.astype(np.float32) - a) / max(b - a, 1e-8), 0, 1)


def rgb_from_mip(mip2, gfp=(6, 99.6), rfp=(1, 99)):
    """(2, H, W) with GFP=ch0, RFP=ch1 -> float RGB (R=RFP, G=GFP)."""
    h, w = mip2.shape[1:]
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[..., 0] = norm_pct(mip2[1], *rfp)
    rgb[..., 1] = norm_pct(mip2[0], *gfp)
    return rgb


def load_mip_series(subdir, channel=None, stride=1, limit=None):
    files = list_tifs(subdir)[::stride]
    if limit:
        files = files[:limit]
    mips, nums = [], []
    for f in files:
        m = mip_z(read_tif(f))
        mips.append(m[channel] if channel is not None else m)
        nums.append(frame_num(f))
    return (np.array(mips) if mips else np.array([])), nums


def ncc(a, b, mask=None):
    a = a.astype(np.float64); b = b.astype(np.float64)
    a = a[mask] if mask is not None else a.ravel()
    b = b[mask] if mask is not None else b.ravel()
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def nmse(a, b, mask=None):
    a = a.astype(np.float64); b = b.astype(np.float64)
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(np.mean((a - b) ** 2) / (np.mean(a ** 2) + 1e-8))


def montage(images, ncols=8, titles=None, cmap=None, scale=1.8, suptitle=None):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * scale, nrows * scale))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(images[i], cmap=cmap)
            if titles is not None:
                ax.set_title(str(titles[i]), fontsize=7)
        ax.axis('off')
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    return fig


def write_movie(frames, name, fps=10, subdir='.'):
    if not len(frames):
        print('  (no frames, movie skipped)', flush=True)
        return None
    d = VAL_DIR / subdir
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    h, w = frames[0].shape[:2]
    try:
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        for f in frames:
            img = f if f.dtype == np.uint8 else (np.clip(f, 0, 1) * 255).astype(np.uint8)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, -1)
            vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        vw.release()
        print(f'  saved movie  {p.relative_to(VAL_DIR)}  ({len(frames)} frames @ {fps}fps)',
              flush=True)
        return p
    except Exception as e:
        print(f'  [WARN] movie writing failed: {e}', flush=True)
        return None


# -------------------------------------------------------------------------------
# Validation steps
# -------------------------------------------------------------------------------

def step0_inventory():
    print('\n== 0 · Inventory & completeness ==', flush=True)
    artifacts = [
        ('1  shear',          'shear_corrected',          'dir'),
        ('2  channel_align',  'channel_aligned',          'dir'),
        ('2  chan_params',    'chan_align_params.csv',    'file'),
        ('3  bleach',         'bleach_corrected',         'dir'),
        ('4  mip',            'mip_bleach_corrected.tif', 'file'),
        ('5  sharpness',      'sharpness.csv',            'file'),
        ('5  z_selection',    'z_selection.csv',          'file'),
        ('6  label',          'label.tif',                'file'),
        ('7  dilated',        'dilated.tif',              'file'),
        ('7  spline',         'spline.json',              'file'),
        ('8  oriented',       'oriented.json',            'file'),
        ('8  oriented_stack', 'oriented_stack.tif',       'file'),
        ('9  warped',         'warped',                   'dir'),
        ('9  masks',          'masks',                    'dir'),
        ('10 fixed',          'fixed_*.tif',              'glob'),
        ('11 reg_elastix',    'registered_elastix',       'dir'),
        ('12 finetuned',      'registered_finetuned',     'dir'),
    ]
    rows = []
    for label, art, typ in artifacts:
        if typ == 'dir':
            d = Path(OUT_DIR) / art
            n = len(list(d.glob('*.tif'))) if d.is_dir() else 0
            rows.append(dict(step=label, artifact=art, present=n > 0, count=n,
                             detail=f'{n}/{num_frames} tif'))
        elif typ == 'glob':
            g = list(Path(OUT_DIR).glob(art))
            rows.append(dict(step=label, artifact=art, present=len(g) > 0, count=len(g),
                             detail=', '.join(p.name for p in g) or '-'))
        else:
            p = Path(OUT_DIR) / art
            rows.append(dict(step=label, artifact=art, present=p.exists(), count=int(p.exists()),
                             detail=f'{p.stat().st_size / 1e6:.1f} MB' if p.exists() else 'missing'))
    inventory = pd.DataFrame(rows)
    inventory.to_csv(VAL_DIR / '00_inventory.csv', index=False)
    n_present = int(inventory.present.sum())
    log_metric('0', 'artifacts_present', f'{n_present}/{len(inventory)}',
               'ok' if n_present == len(inventory) else 'warn')
    print(inventory.to_string(), flush=True)


def step1_shear():
    print('\n== 1 · Shear correction ==', flush=True)
    step = '1'
    files = list_tifs('shear_corrected')
    if not files:
        log_metric(step, 'shear_corrected', 'MISSING', 'fail')
        return
    smp = files[len(files) // 2]
    vol = read_tif(smp)
    log_metric(step, 'shape', str(vol.shape), 'ok' if vol.ndim == 4 else 'fail')
    log_metric(step, 'z_slices_kept', vol.shape[0],
               'ok' if vol.shape[0] == N_KEEP else 'warn', f'expected {N_KEEP}')

    bg_gfp = float(np.percentile(vol[:, 0], 5))
    bg_rfp = float(np.percentile(vol[:, 1], 5))
    log_metric(step, 'bg_GFP_p5', bg_gfp, 'ok' if bg_gfp < 50 else 'warn')
    log_metric(step, 'bg_RFP_p5', bg_rfp, 'ok' if bg_rfp < 50 else 'warn')

    maxes = np.array([read_tif(f)[:, 1].max() for f in files[::max(1, len(files) // 60)]])
    n_blank = int((maxes < 10).sum())
    log_metric(step, 'blank_volumes(sampled)', n_blank, 'ok' if n_blank == 0 else 'warn')

    rfp = vol[:, 1]
    zsel = np.linspace(0, rfp.shape[0] - 1, min(8, rfp.shape[0])).astype(int)
    fig = montage([norm_pct(rfp[z]) for z in zsel], ncols=len(zsel), cmap='magma',
                  titles=[f'z{z}' for z in zsel],
                  suptitle=f'shear_corrected RFP z-planes — frame {frame_num(smp):04d}')
    save_fig(fig, '01_shear_zmontage.png', 'shear')

    if HAVE_ND2:
        import utils as pipeline_utils
        try:
            noise_stack = pipeline_utils.get_noise_stack(NOISE_PTH, STACK_LENGTH)
            raw = pipeline_utils.get_stack_from_nd2(
                INPUT_ND2_PTH, frame_num(smp), noise_stack,
                stack_shape=(STACK_LENGTH, 2, 512, 512),
                trim=0, denoise=False)
            fig, ax = plt.subplots(1, 3, figsize=(13, 4))
            ax[0].imshow(rgb_from_mip(mip_z(raw)));  ax[0].set_title('raw (nd2) MIP');       ax[0].axis('off')
            ax[1].imshow(rgb_from_mip(mip_z(vol)));  ax[1].set_title('shear_corrected MIP'); ax[1].axis('off')
            ax[2].hist(raw[:, 1].ravel(), bins=80, alpha=.6, label='raw RFP',       log=True)
            ax[2].hist(vol[:, 1].ravel(), bins=80, alpha=.6, label='corrected RFP', log=True)
            ax[2].legend(); ax[2].set_title('RFP intensity histogram')
            fig.tight_layout()
            save_fig(fig, '01_shear_raw_vs_corrected.png', 'shear')
        except Exception as e:
            print(f'  raw comparison skipped: {e}', flush=True)


def step2_channel_alignment():
    print('\n== 2 · Channel alignment ==', flush=True)
    step = '2'
    pre  = list_tifs('shear_corrected')
    post = list_tifs('channel_aligned')
    if not post:
        log_metric(step, 'channel_aligned', 'MISSING', 'fail')
    elif not HAVE_SKIMAGE:
        log_metric(step, 'phase_cross_correlation', 'skimage unavailable', 'warn')
    else:
        def gfp_rfp_offset(vol):
            m = mip_z(vol)
            shift, _, _ = phase_cross_correlation(norm_pct(m[1]), norm_pct(m[0]), upsample_factor=10)
            return float(np.hypot(*shift))

        idx = np.linspace(0, len(post) - 1, min(40, len(post))).astype(int)
        off_pre  = np.array([gfp_rfp_offset(read_tif(pre[i]))  for i in idx if i < len(pre)])
        off_post = np.array([gfp_rfp_offset(read_tif(post[i])) for i in idx])
        log_metric(step, 'GFP-RFP offset px (post, mean)', float(off_post.mean()),
                   'ok' if off_post.mean() < 3 else 'warn')
        if len(off_pre):
            log_metric(step, 'GFP-RFP offset px (pre, mean)', float(off_pre.mean()))

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        if len(off_pre):
            ax[0].plot(idx[:len(off_pre)], off_pre, '.-', label='pre (shear)')
        ax[0].plot(idx, off_post, '.-', label='post (aligned)')
        ax[0].set_xlabel('volume'); ax[0].set_ylabel('GFP-RFP offset (px)')
        ax[0].legend(); ax[0].set_title('channel co-registration residual')
        v = read_tif(post[len(post) // 2]); m = mip_z(v)
        ov = np.zeros((*m.shape[1:], 3), np.float32)
        ov[..., 0] = norm_pct(m[1]); ov[..., 2] = norm_pct(m[1]); ov[..., 1] = norm_pct(m[0])
        ax[1].imshow(ov); ax[1].axis('off'); ax[1].set_title('overlay (magenta=RFP, green=GFP)')
        fig.tight_layout()
        save_fig(fig, '02_channel_alignment.png', 'channel')

    csvp = Path(OUT_DIR) / 'chan_align_params.csv'
    if csvp.exists():
        log_metric(step, 'chan_align_params rows', len(pd.read_csv(csvp)))


def step3_bleach():
    print('\n== 3 · Bleach correction ==', flush=True)
    step = '3'
    _stride = max(1, (num_frames // 120) or 1)
    pre_s,  pre_n  = load_mip_series('channel_aligned',  stride=_stride)
    post_s, post_n = load_mip_series('bleach_corrected', stride=_stride)
    if not len(post_s):
        log_metric(step, 'bleach_corrected', 'MISSING', 'fail')
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for ci, (cname, col) in enumerate([('GFP', 'g'), ('RFP', 'r')]):
        if len(pre_s):
            ax[ci].plot(pre_n, pre_s[:, ci].mean(axis=(1, 2)), color=col, alpha=.35, label='pre (aligned)')
        qm = post_s[:, ci].mean(axis=(1, 2))
        ax[ci].plot(post_n, qm, color=col, label='post (bleach corr.)')
        slope = float(np.polyfit(np.arange(len(qm)), qm, 1)[0])
        log_metric(step, f'{cname} residual slope/frame', slope,
                   'ok' if abs(slope) < (qm.mean() * 0.002 + 1) else 'warn')
        ax[ci].set_title(f'{cname} mean intensity'); ax[ci].set_xlabel('volume'); ax[ci].legend()
    fig.tight_layout()
    save_fig(fig, '03_bleach_correction.png', 'bleach')


def step4_mip():
    print('\n== 4 · MIP ==', flush=True)
    step = '4'
    mp = Path(OUT_DIR) / 'mip_bleach_corrected.tif'
    if not mp.exists():
        log_metric(step, 'mip_bleach_corrected.tif', 'MISSING', 'fail')
        return
    mip_stack = read_tif(mp)
    log_metric(step, 'shape', str(mip_stack.shape), 'ok' if mip_stack.shape[1] == 2 else 'warn')
    log_metric(step, 'n_frames vs volumes', f'{mip_stack.shape[0]} / {num_frames}',
               'ok' if abs(mip_stack.shape[0] - num_frames) <= max(2, 0.1 * num_frames) else 'warn')
    fj = Path(OUT_DIR) / 'frames.json'
    if fj.exists():
        log_metric(step, 'frames.json entries', len(json.load(open(fj))))
    sel = np.linspace(0, mip_stack.shape[0] - 1, 6).astype(int)
    fig = montage([rgb_from_mip(mip_stack[i]) for i in sel], ncols=6,
                  titles=[f'f{i}' for i in sel], suptitle='mip_bleach_corrected (RGB)')
    save_fig(fig, '04_mip_samples.png', 'mip')


def step5_zselection():
    print('\n== 5 · Drift estimation & z-slice selection ==', flush=True)
    step = '5'
    sp = Path(OUT_DIR) / 'sharpness.csv'
    zp = Path(OUT_DIR) / 'z_selection.csv'
    if not (sp.exists() and zp.exists()):
        log_metric(step, 'sharpness/z_selection', 'MISSING', 'fail')
        return
    sdf = pd.read_csv(sp); zdf = pd.read_csv(zp)
    zcols = [c for c in sdf.columns if c.startswith('Z')]
    sharp = sdf[zcols].to_numpy()
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    im = ax[0].imshow(sharp.T, aspect='auto', cmap='viridis', origin='lower')
    ax[0].set_ylabel('z slice'); ax[0].set_title('sharpness (Laplacian var) per z')
    if 'focus_tracked' in zdf:
        ax[0].plot(zdf['frame'], zdf['focus_tracked'], color='r', lw=1, label='focus_tracked')
        ax[0].legend(loc='upper right')
    plt.colorbar(im, ax=ax[0], fraction=.02)
    if 'drift' in zdf:
        ax[1].plot(zdf['frame'], zdf['drift']); ax[1].axhline(0, color='k', lw=.5)
        ax[1].set_ylabel('focus drift (z)'); ax[1].set_title('focus drift vs frame 0')
        dr = float(zdf['drift'].max() - zdf['drift'].min())
        log_metric(step, 'focus drift range (z)', dr, 'ok' if dr < 10 else 'warn')
    if 'n_usable' in zdf:
        ax[2].plot(zdf['frame'], zdf['n_usable']); ax[2].set_ylabel('n_usable')
        ax[2].set_xlabel('volume'); ax[2].set_title('usable sharp z-slices')
        log_metric(step, 'n_usable min', int(zdf['n_usable'].min()),
                   'ok' if zdf['n_usable'].min() > 0 else 'fail')
    if 'needs_padding' in zdf:
        npad = int(zdf['needs_padding'].sum())
        log_metric(step, 'frames needing padding', f'{npad}/{len(zdf)}',
                   'ok' if npad < 0.2 * len(zdf) else 'warn')
    fig.tight_layout()
    save_fig(fig, '05_zselection.png', 'zselection')


def step6_segmentation():
    print('\n== 6 · Segmentation ==', flush=True)
    step = '6'
    lp = Path(OUT_DIR) / 'label.tif'
    if not lp.exists():
        log_metric(step, 'label.tif', 'MISSING', 'fail')
        return
    lab = read_tif(lp).astype(bool)
    areas = lab.reshape(lab.shape[0], -1).sum(1)
    n_empty = int((areas == 0).sum())
    log_metric(step, 'empty masks', f'{n_empty}/{len(lab)}', 'ok' if n_empty == 0 else 'fail')
    log_metric(step, 'mean area (px)', float(areas.mean()))
    if HAVE_SKIMAGE:
        ncomp = [cc_label(lab[i]).max()
                 for i in np.linspace(0, len(lab) - 1, min(30, len(lab))).astype(int)]
        frac_multi = float(np.mean(np.array(ncomp) > 1))
        log_metric(step, 'frames w/ >1 component (sampled)', f'{frac_multi * 100:.0f}%',
                   'ok' if frac_multi < 0.1 else 'warn')

    mip_stack = (read_tif(Path(OUT_DIR) / 'mip_bleach_corrected.tif')
                 if has('mip_bleach_corrected.tif') else None)
    sel = np.linspace(0, len(lab) - 1, 6).astype(int)
    imgs = []
    for i in sel:
        base = norm_pct(mip_stack[i, 1]) if mip_stack is not None else lab[i].astype(float)
        rgb = np.stack([base] * 3, -1)
        # create edge, make it thick for visibility
        edge = lab[i] ^ np.roll(lab[i], 1, 0) | lab[i] ^ np.roll(lab[i], -1, 0) \
             | lab[i] ^ np.roll(lab[i], 1, 1) | lab[i] ^ np.roll(lab[i], -1, 1)
        # edge = lab[i] ^ np.roll(lab[i], 1, 0)
        rgb[edge] = [1, 0, 0]
        imgs.append(rgb)
    fig = montage(imgs, ncols=6, titles=[f'f{i}' for i in sel],
                  suptitle='label (red edge) over RFP MIP')
    save_fig(fig, '06_segmentation.png', 'segment')

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(areas); ax.set_xlabel('frame'); ax.set_ylabel('mask area (px)')
    ax.set_title('worm mask area over time')
    save_fig(fig, '06_mask_area.png', 'segment')


def step7_spline():
    print('\n== 7 · Spline (centerline) ==', flush=True)
    step = '7'
    sjp = Path(OUT_DIR) / 'spline.json'
    if not sjp.exists():
        log_metric(step, 'spline.json', 'MISSING', 'fail')
        return
    sj = {int(k): np.array(v) for k, v in json.load(open(sjp)).items()}
    ks = sorted(sj)
    # check for empty entries in sj and remove them
    empty_ks = [k for k in ks if len(sj[k]) == 0]
    if empty_ks:
        log_metric(step, 'empty_splines', f'{len(empty_ks)}/{len(ks)}', 'warn',
                   f'volumes {empty_ks} have empty splines')
        for k in empty_ks:
            del sj[k]
        ks = sorted(sj)
    lengths = np.array([np.linalg.norm(np.diff(sj[k], axis=0), axis=1).sum() for k in ks])
    npts = np.array([len(sj[k]) for k in ks])
    log_metric(step, 'volumes with spline', len(sj), 'ok' if len(sj) >= 0.9 * num_frames else 'warn')
    log_metric(step, 'arc length px (median)', float(np.median(lengths)))
    log_metric(step, 'degenerate splines (<10 pts)', int((npts < 10).sum()),
               'ok' if (npts < 10).sum() == 0 else 'warn')

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ks, lengths); ax[0].set_xlabel('volume'); ax[0].set_ylabel('arc length (px)')
    ax[0].set_title('spline length over time')
    if has('dilated.tif'):
        dil = read_tif(Path(OUT_DIR) / 'dilated.tif').astype(float)
        k0 = ks[len(ks) // 2]
        pos = min(k0, len(dil) - 1)
        ax[1].imshow(dil[pos], cmap='gray')
        s = sj[k0]
        ax[1].plot(s[:, 1], s[:, 0], '-', color='cyan', lw=2)
        ax[1].plot(s[0, 1], s[0, 0], 'go'); ax[1].plot(s[-1, 1], s[-1, 0], 'ro')
        ax[1].set_title(f'spline on dilated mask (vol {k0})'); ax[1].axis('off')
    fig.tight_layout()
    save_fig(fig, '07_spline.png', 'spline')


def step8_orient():
    print('\n== 8 · Orientation ==', flush=True)
    step = '8'
    ojp = Path(OUT_DIR) / 'oriented.json'
    if not ojp.exists():
        log_metric(step, 'oriented.json', 'MISSING', 'fail')
        return
    oj = {int(k): np.array(v) for k, v in json.load(open(ojp)).items()}
    ks = sorted(oj)
    # check for empty entries in oj and remove them
    empty_ks = [k for k in ks if len(oj[k]) == 0]
    if empty_ks:
        log_metric(step, 'empty_oriented', f'{len(empty_ks)}/{len(ks)}', 'warn',
                   f'volumes {empty_ks} have empty oriented data')
        for k in empty_ks:
            del oj[k]
        ks = sorted(oj)
    heads = np.array([oj[k][0]  for k in ks])
    tails = np.array([oj[k][-1] for k in ks])
    jumps = np.linalg.norm(np.diff(heads, axis=0), axis=1)
    span  = float(np.linalg.norm(heads - tails, axis=1).mean())
    n_flip = int((jumps > 0.5 * span).sum())
    log_metric(step, 'suspected orientation flips', n_flip,
               'ok' if n_flip < 0.05 * len(ks) else 'warn', f'span~{span:.0f}px')

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ks[1:], jumps); ax[0].set_xlabel('volume'); ax[0].set_ylabel('head jump (px)')
    ax[0].axhline(0.5 * span, color='r', ls='--', label='flip threshold'); ax[0].legend()
    ax[0].set_title('head endpoint displacement')
    if has('oriented_stack.tif'):
        ost = read_tif(Path(OUT_DIR) / 'oriented_stack.tif')
        ax[1].imshow(ost[len(ost) // 2]); ax[1].axis('off')
        ax[1].set_title('oriented_stack (mid frame)')
    fig.tight_layout()
    save_fig(fig, '08_orient.png', 'orient')


def step9_warp():
    print('\n== 9 · Warp (straightening) ==', flush=True)
    step = '9'
    wfiles = list_tifs('warped')
    mfiles = list_tifs('masks')
    if not wfiles:
        log_metric(step, 'warped', 'MISSING', 'fail')
        return
    v0 = read_tif(wfiles[0])
    log_metric(step, 'warped shape', str(v0.shape), 'ok' if v0.shape[-2:] == (200, 500) else 'warn')
    log_metric(step, 'warped count', f'{len(wfiles)}/{num_frames}')
    if mfiles:
        cover = np.array([read_tif(f).astype(bool).mean()
                          for f in mfiles[::max(1, len(mfiles) // 60)]])
        log_metric(step, 'mask coverage frac (mean)', float(cover.mean()),
                   'ok' if 0.05 < cover.mean() < 0.95 else 'warn')
    sel = np.linspace(0, len(wfiles) - 1, 6).astype(int)
    fig = montage([rgb_from_mip(mip_z(read_tif(wfiles[i]))) for i in sel], ncols=3,
                  titles=[f'f{frame_num(wfiles[i])}' for i in sel],
                  suptitle='warped (straightened) MIP', scale=3)
    save_fig(fig, '09_warped.png', 'warp')


def step10_fixed():
    print('\n== 10 · Reference frame selection ==', flush=True)
    step = '10'
    fx = sorted(Path(OUT_DIR).glob('fixed_[0-9][0-9][0-9][0-9].tif'))
    fm = sorted(Path(OUT_DIR).glob('fixed_mask_[0-9][0-9][0-9][0-9].tif'))
    if not fx:
        log_metric(step, 'fixed frame', 'MISSING', 'fail')
        return
    fixed = read_tif(fx[0]); fixed_num = frame_num(fx[0])
    log_metric(step, 'fixed frame', fx[0].name, 'ok', f'volume {fixed_num}')
    log_metric(step, 'fixed shape', str(fixed.shape), 'ok' if fixed.shape[-2:] == (200, 500) else 'warn')
    if fm:
        fmask = read_tif(fm[0]).astype(bool)
        log_metric(step, 'fixed mask coverage', float(fmask.mean()), 'ok' if fmask.mean() > 0.02 else 'warn')
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].imshow(rgb_from_mip(mip_z(fixed))); ax[0].axis('off')
    ax[0].set_title(f'fixed reference — volume {fixed_num}')
    cand = Path(OUT_DIR) / 'fixed_frame_candidates.csv'
    if cand.exists():
        cdf = pd.read_csv(cand)
        cols = [c for c in ['straightness', 'sharpness', 'zncc', 'n_usable'] if c in cdf.columns]
        if cols:
            cdf.set_index('frame')[cols].plot(kind='bar', ax=ax[1])
            ax[1].set_title('fixed-frame candidate scores')
    else:
        ax[1].axis('off')
    fig.tight_layout()
    save_fig(fig, '10_fixed.png', 'fixed')
    return fx, fm


def step11_registration(fx, fm):
    print('\n== 11 · Registration (elastix) ==', flush=True)
    step = '11'
    rfiles = list_tifs('registered_elastix')
    if not rfiles or not fx:
        log_metric(step, 'registered_elastix',
                   'MISSING' if not rfiles else 'no fixed frame', 'fail')
        return None, None

    fixed_rfp = norm_pct(mip_z(read_tif(fx[0]))[1])
    fmask2d = read_tif(fm[0]).astype(bool) if fm else np.ones_like(fixed_rfp, bool)
    stride = max(1, len(rfiles) // 80)

    def series_sim(files):
        nccs, mses, mips = [], [], []
        for f in files[::stride]:
            rfp = norm_pct(mip_z(read_tif(f))[1])
            nccs.append(ncc(rfp, fixed_rfp, fmask2d))
            mses.append(nmse(rfp, fixed_rfp, fmask2d))
            mips.append(rfp)
        return np.array(nccs), np.array(mses), np.array(mips)

    ncc_reg, mse_reg, mips_reg = series_sim(rfiles)
    tstd_reg = mips_reg.std(axis=0)
    log_metric(step, 'RFP NCC to fixed (elastix, mean)', float(ncc_reg.mean()),
               'ok' if ncc_reg.mean() > 0.6 else 'warn')
    log_metric(step, 'RFP nMSE to fixed (elastix, mean)', float(mse_reg.mean()))
    log_metric(step, 'temporal std in worm (elastix)', float(tstd_reg[fmask2d].mean()), 'ok')

    ncc_w = None
    wfiles = list_tifs('warped')
    if wfiles:
        ncc_w, mse_w, _ = series_sim(wfiles)
        log_metric(step, 'RFP NCC to fixed (warped, mean)', float(ncc_w.mean()))
        log_metric(step, 'NCC improvement (elastix - warped)', float(ncc_reg.mean() - ncc_w.mean()),
                   'ok' if ncc_reg.mean() >= ncc_w.mean() else 'warn')

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    if ncc_w is not None:
        ax[0].plot(ncc_w, alpha=.6, label='warped')
    ax[0].plot(ncc_reg, label='elastix'); ax[0].set_xlabel('frame (sampled)')
    ax[0].set_title('RFP NCC to fixed'); ax[0].legend()
    im = ax[1].imshow(tstd_reg, cmap='inferno'); ax[1].axis('off')
    ax[1].set_title('temporal std (elastix)'); plt.colorbar(im, ax=ax[1], fraction=.03)
    ax[2].imshow(fixed_rfp, cmap='gray'); ax[2].axis('off'); ax[2].set_title('fixed RFP')
    fig.tight_layout()
    save_fig(fig, '11_registration.png', 'registration')

    fixed_rgb = rgb_from_mip(mip_z(read_tif(fx[0])))
    frames = [np.concatenate([fixed_rgb, rgb_from_mip(mip_z(read_tif(f)))], axis=1)
              for f in rfiles[::stride]]
    write_movie(frames, '11_fixed_vs_registered.mp4', fps=8, subdir='registration')
    return ncc_reg, tstd_reg


def step12_finetune(fx, fm, ncc_reg, tstd_reg):
    print('\n== 12 · Wholistic finetune ==', flush=True)
    step = '12'
    ffiles = list_tifs('registered_finetuned')
    if not ffiles or not fx:
        log_metric(step, 'registered_finetuned',
                   'MISSING' if not ffiles else 'no fixed frame',
                   'warn' if not ffiles else 'fail')
        return

    fixed_rfp = norm_pct(mip_z(read_tif(fx[0]))[1])
    fmask2d = read_tif(fm[0]).astype(bool) if fm else np.ones_like(fixed_rfp, bool)
    stride = max(1, len(ffiles) // 80)
    nccs, mips = [], []
    for f in ffiles[::stride]:
        rfp = norm_pct(mip_z(read_tif(f))[1])
        nccs.append(ncc(rfp, fixed_rfp, fmask2d)); mips.append(rfp)
    nccs = np.array(nccs); tstd_ft = np.array(mips).std(axis=0)
    log_metric(step, 'RFP NCC to fixed (finetuned, mean)', float(nccs.mean()),
               'ok' if nccs.mean() > 0.6 else 'warn')
    log_metric(step, 'temporal std in worm (finetuned)', float(tstd_ft[fmask2d].mean()), 'ok')
    if tstd_reg is not None:
        improve = float(tstd_reg[fmask2d].mean() - tstd_ft[fmask2d].mean())
        log_metric(step, 'temporal-std reduction vs elastix', improve,
                   'ok' if improve >= -1e-4 else 'warn')

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    if ncc_reg is not None:
        ax[0].plot(ncc_reg, label='elastix', alpha=.6)
    ax[0].plot(nccs, label='finetuned'); ax[0].legend(); ax[0].set_title('RFP NCC to fixed')
    ax[0].set_xlabel('frame (sampled)')
    im = ax[1].imshow(tstd_ft, cmap='inferno'); ax[1].axis('off')
    ax[1].set_title('temporal std (finetuned)'); plt.colorbar(im, ax=ax[1], fraction=.03)
    if tstd_reg is not None:
        lim = float(tstd_reg.max())
        d = ax[2].imshow(tstd_reg - tstd_ft, cmap='RdBu', vmin=-lim, vmax=lim)
        ax[2].set_title('std reduction (elastix - finetuned)'); plt.colorbar(d, ax=ax[2], fraction=.03)
    ax[2].axis('off')
    fig.tight_layout()
    save_fig(fig, '12_finetuned.png', 'finetuned')

    rfiles = list_tifs('registered_elastix')
    n = min(len(rfiles), len(ffiles))
    movie_frames = []
    for i in range(0, n, stride):
        b = rgb_from_mip(mip_z(read_tif(ffiles[i])))
        a = rgb_from_mip(mip_z(read_tif(rfiles[i]))) if i < len(rfiles) else None
        movie_frames.append(np.concatenate([a, b], axis=1) if a is not None else b)
    write_movie(movie_frames, '12_elastix_vs_finetuned.mp4', fps=8, subdir='finetuned')


def write_summary():
    print('\n== Summary ==', flush=True)
    sdf = pd.DataFrame(SUMMARY)
    if len(sdf):
        sdf.to_csv(VAL_DIR / 'summary.csv', index=False)
        print(f'validation summary written to {VAL_DIR / "summary.csv"}', flush=True)
        counts = sdf['status'].value_counts().to_dict()
        print('status counts:', counts, flush=True)
        for label, sub in [('FAIL', sdf[sdf.status == 'fail']), ('WARN', sdf[sdf.status == 'warn'])]:
            if len(sub):
                print(f'\n{label}:')
                for _, r in sub.iterrows():
                    print(f'  [{r.step}] {r.metric} = {r.value}')

        # ---- overall verdict + suggested reprocessing ----
        n_fail = int((sdf.status == 'fail').sum())
        n_warn = int((sdf.status == 'warn').sum())
        verdict = 'FAIL' if n_fail else ('WARN' if n_warn else 'PASS')

        # Map the leading step number of each failing/warning metric to a reprocess hint.
        def _step_num(s):
            tok = str(s).strip().split()[0]
            return int(tok) if tok.isdigit() else None

        step_hints = {
            1: 'stage1 --steps 1 --force  (shear/denoise)',
            2: 'stage1 --steps 2 --force  (channel alignment)',
            3: 'stage1 --steps 3 --force  (bleach)',
            4: 'stage1 --steps 4 --force  (mip)',
            5: 'stage1 --steps 5 --force  (drift/z-selection)',
            6: 'stage1 --steps 6 --force  (segmentation)',
            7: 'stage1 --steps 7 --force  (spline)',
            8: 'stage2 --steps 8 --force  (orient; check oriented_flips.csv / re-annotate nose)',
            9: 'stage2 --steps 9 --force  (warp)',
            10: 'stage2 --steps 10 --force  (fixed frame; consider pinning via fixed_frame.txt)',
            11: 'stage2 --steps 11 --force  (register)',
            12: 'stage2 --steps 12 --force  (finetune)',
        }
        bad = sdf[sdf.status.isin(['fail', 'warn'])]
        bad_steps = sorted({n for n in (_step_num(s) for s in bad.step) if n is not None})
        suggestions = [step_hints[n] for n in bad_steps if n in step_hints]

        print(f'\n>> OVERALL VERDICT: {verdict}  (fail={n_fail}, warn={n_warn})')
        if suggestions:
            print('   Suggested reprocessing:')
            for s in suggestions:
                print(f'     - {s}')

        # Persist a machine-readable verdict for check_status.py / dashboards.
        with open(VAL_DIR / 'verdict.txt', 'w') as f:
            f.write(f'{verdict}\tfail={n_fail}\twarn={n_warn}\n')
            for s in suggestions:
                f.write(f'suggest\t{s}\n')
    print(flush=True)


# -------------------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------------------

def run(nd2_path: str, stack_length: int = 41,
        noise_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'noise', 'noise_111125.tif')):
    global OUT_DIR, VAL_DIR, num_frames, N_KEEP, z2keep
    global HAVE_ND2, INPUT_ND2_PTH, STACK_LENGTH, NOISE_PTH, SUMMARY
    global height, width, num_channels

    SUMMARY = []
    STACK_LENGTH = stack_length
    NOISE_PTH = noise_path

    import utils as pipeline_utils

    INPUT_ND2_PTH = nd2_path.strip()
    OUT_DIR = Path(pipeline_utils.get_output_dir(INPUT_ND2_PTH))
    VAL_DIR = OUT_DIR / 'validation'
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    date_str = Path(INPUT_ND2_PTH).stem.split('_')[0].split('-')[1]
    date_obj = datetime.strptime(date_str, '%Y%m%d')
    z2keep = (0, STACK_LENGTH - 2) if date_obj < datetime(2025, 12, 1) else (2, STACK_LENGTH)
    N_KEEP = z2keep[1] - z2keep[0]

    HAVE_ND2 = os.path.exists(INPUT_ND2_PTH)
    if HAVE_ND2:
        try:
            num_frames, height, width, num_channels = pipeline_utils.get_range_from_nd2(
                INPUT_ND2_PTH, stack_length=STACK_LENGTH)
        except Exception:
            HAVE_ND2 = False
    if not HAVE_ND2:
        counts = [len(list((OUT_DIR / s).glob('*.tif')))
                  for s in ('shear_corrected', 'channel_aligned', 'bleach_corrected')
                  if (OUT_DIR / s).is_dir()]
        num_frames = max(counts) if counts else 0

    print('=' * 80, flush=True)
    print(f'dataset    : {Path(INPUT_ND2_PTH).name}', flush=True)
    print(f'OUT_DIR    : {OUT_DIR}', flush=True)
    print(f'VAL_DIR    : {VAL_DIR}', flush=True)
    print(f'raw nd2    : {"found" if HAVE_ND2 else "NOT found (raw comparisons skipped)"}', flush=True)
    print(f'num volumes: {num_frames}   z-slices kept: {N_KEEP}  (z2keep={z2keep})', flush=True)
    print(f'skimage    : {HAVE_SKIMAGE}   opencv: {cv2.__version__}', flush=True)
    print('=' * 80, flush=True)

    step0_inventory()
    step1_shear()
    step2_channel_alignment()
    step3_bleach()
    step4_mip()
    step5_zselection()
    step6_segmentation()
    step7_spline()
    step8_orient()
    step9_warp()
    result10 = step10_fixed()
    fx = fm = None
    if result10 is not None:
        fx, fm = result10
    ncc_reg = tstd_reg = None
    if fx:
        ncc_reg, tstd_reg = step11_registration(fx, fm)
        step12_finetune(fx, fm, ncc_reg, tstd_reg)
    write_summary()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--nd2', required=True,
                        help='Absolute path to the .nd2 file to validate.')
    parser.add_argument('--stack-length', type=int, default=41,
                        help='Number of z-slices per volume (default: 41).')
    parser.add_argument('--noise-path',
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'noise', 'noise_111125.tif'),
                        help='Path to the noise reference tif.')
    args = parser.parse_args()

    pipeline_dir = os.path.dirname(os.path.abspath(__file__))
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)

    run(nd2_path=args.nd2, stack_length=args.stack_length, noise_path=args.noise_path)


if __name__ == '__main__':
    main()
