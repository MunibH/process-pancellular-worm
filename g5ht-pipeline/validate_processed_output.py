#!/usr/bin/env python
"""Validate a single processed g5ht dataset and write outputs to <OUT_DIR>/validation/.

This script replicates every check in validate_processed_output.ipynb, writing the
same text metrics, plots, montages, and movies — without requiring a Jupyter kernel.

Intended to be called from the Slurm array job submitted by parbatch/launch_validation.py
(via parbatch/submit_validation.sh), but can also be run directly:

    # Validate one dataset (manual run):
    cd ~/code/g5ht/g5ht-pipeline
    uv run --no-sync python validate_processed_output.py \\
        --nd2 /orcd/data/flavell/001/g5ht/DATA/20260610/date-20260610_strain-ISg5HT_condition-starvedpatch_worm011.nd2

    # Override stack length (default: 41):
    uv run --no-sync python validate_processed_output.py \\
        --nd2 /path/to/dataset.nd2 --stack-length 41

    # Only (re)make the full-length registered_*.mp4 and *_overlay.mp4 movies:
    uv run --no-sync python validate_processed_output.py \\
        --nd2 /path/to/dataset.nd2 --movies-only

    # Specify a custom noise file:
    uv run --no-sync python validate_processed_output.py \\
        --nd2 /path/to/dataset.nd2 --noise-path noise/noise_111125.tif

Registration (steps 11/12) is evaluated on EVERY registered volume (no frame skipping):
each volume is read once, in parallel ($SLURM_CPUS_PER_TASK workers), and that single
pass produces the per-frame NCC/nMSE metrics, the temporal-std map and all full-length
movies. Movie intensity ranges (rmax/gmax) are set per dataset from the fixed frame (99.5th
percentile of the in-mask MIP) and held constant over the movie.

Movies: registered_<x>.mp4 is the GFP/RFP MIP (green/red); registered_<x>_overlay.mp4 is
the fixed-frame RFP MIP in magenta over the registered RFP MIP in green, so well-registered
structure shows white. Both are standalone (one panel), every volume, H.264.

Outputs (all under <OUT_DIR>/validation/, or --val-dir):
    summary.csv                       — aggregated pass/warn/fail metrics
    verdict.txt                       — PASS/WARN/FAIL + reprocess hints (read by check_status.py)
    00_inventory.csv                  — artifact presence table (+ missing volume numbers)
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
    registration/11_worst_frames.png          — fixed/registered overlays of lowest-NCC volumes
    registration/11_fixed_vs_registered.mp4   — fixed | elastix side-by-side, all volumes
    registration/registered_elastix.mp4       — GFP/RFP MIP movie, all volumes
    registration/registered_elastix_overlay.mp4  — fixed (magenta) vs elastix (green), all volumes
    registration/registration_per_frame.csv   — per-volume NCC/nMSE (elastix, finetuned, warped)
    finetuned/12_finetuned.png
    finetuned/12_worst_frames.png
    finetuned/12_elastix_vs_finetuned.mp4     — elastix | finetuned side-by-side, all volumes
    finetuned/registered_finetuned.mp4
    finetuned/registered_finetuned_overlay.mp4
"""

import argparse
import glob
import io
import json
import multiprocessing as mp
import os
import re
import sys
import time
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
RMAX: float     # movie display range, RFP (structural) channel
GMAX: float     # movie display range, GFP channel

height = width = num_channels = None

CONFOCAL_FPS = 1 / 0.533   # volumes per second (for the time stamp burned into movies)
MOVIE_FPS = 10
N_WORKERS = max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', 0) or os.cpu_count() or 1))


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
    """Volume number from a file name: '0042.tif' -> 42, 'fixed_0676.tif' -> 676 (last 4-digit run)."""
    m = re.findall(r'\d{4}', Path(path).stem)
    return int(m[-1]) if m else -1


def get_display_range(nd2_path):
    """Strain-based (rmax, gmax) defaults from pipeline.ipynb — fallback only (see set_display_range)."""
    name = Path(nd2_path).name.lower()
    if 'isg5ht' in name:
        return 850, 150
    if 'exg5ht' in name:
        return 400, 100
    if 'gfp' in name:
        return 1000, 400
    return 850, 150


def read_tif(path):
    """Read a tif with ONE bulk read, then decode from memory.

    On the NFS-mounted /orcd/data, tifffile.imread(path) on our ImageJ hyperstacks issues one
    small read per page (78 pages per volume), which is several times slower than a single
    sequential read and degrades badly with many parallel readers.
    """
    with open(path, 'rb') as f:
        buf = f.read()
    return tifffile.imread(io.BytesIO(buf))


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
    ih, iw = np.shape(images[0])[:2] if n else (1, 1)
    row_h = scale * ih / iw + (0.25 if titles is not None else 0)   # keep panel aspect (e.g. 200x500)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * scale, nrows * row_h + (0.4 if suptitle else 0)))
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


# -------------------------------------------------------------------------------
# Full-length registered-volume scan (one parallel read per volume)
# -------------------------------------------------------------------------------

_W = {}   # per-worker state, set once by _init_reg_worker (avoids re-pickling the fixed frame)


def _init_reg_worker(fixed_rfp_raw, fixed_rfp_norm, fmask2d, rmax, gmax, metrics=True):
    _W.update(fixed_raw=fixed_rfp_raw, fixed_norm=fixed_rfp_norm, mask=fmask2d,
              rmax=float(rmax), gmax=float(gmax), metrics=metrics,
              fixed8=_clip8(fixed_rfp_raw, rmax))


def _label(img, text, sub=None):
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (8, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _clip8(a, hi):
    return (np.clip(a / float(hi), 0, 1) * 255).astype(np.uint8)


def rgb_abs(mip2, rmax, gmax):
    """(2, H, W) MIP -> uint8 RGB with fixed clip values (R=RFP/rmax, G=GFP/gmax), as in pipeline movies."""
    rgb = np.zeros((*mip2.shape[1:], 3), np.uint8)
    rgb[..., 0] = _clip8(mip2[1], rmax)
    rgb[..., 1] = _clip8(mip2[0], gmax)
    return rgb


def set_display_range(fixed_vol, fmask2d=None, pct=99.5):
    """Set the movie clip values RMAX/GMAX from the fixed frame (in-mask MIP percentile).

    Brightness varies ~10x between worms of the same strain (e.g. 20260925 gfprfp worm001 vs
    worm002 RFP), so the strain table in pipeline.ipynb leaves many movies nearly black. The
    range is constant over the whole movie (temporal changes stay visible), and fixed and
    registered RFP share one range so that white in the overlay really means agreement.
    """
    global RMAX, GMAX
    m = mip_z(fixed_vol).astype(np.float32)
    sel = fmask2d if fmask2d is not None and fmask2d.any() else np.ones(m.shape[1:], bool)
    r, g = (float(np.percentile(m[c][sel], pct)) for c in (1, 0))
    fr, fg = get_display_range(INPUT_ND2_PTH)
    RMAX, GMAX = (r if r > 0 else fr), (g if g > 0 else fg)
    print(f'  movie display range (fixed-frame in-mask p{pct}): rmax={RMAX:.0f} gmax={GMAX:.0f}', flush=True)


def _reg_frame_worker(task):
    """Read one registered volume -> metrics + uint8 RGB (GFP/RFP) and overlay frames."""
    idx, path = task
    fn = frame_num(path)
    t = f'vol {fn:04d}  t={(fn if fn >= 0 else idx) / CONFOCAL_FPS:.1f}s'
    try:
        m = mip_z(read_tif(path)).astype(np.float32)   # (C, H, W)
        rgb = rgb_abs(m, _W['rmax'], _W['gmax'])          # red = RFP, green = GFP
        ov = np.zeros_like(rgb)                          # magenta = fixed RFP, green = moving RFP
        f8 = _W['fixed8']
        ov[..., 0] = f8; ov[..., 2] = f8; ov[..., 1] = _clip8(m[1], _W['rmax'])
        rfp_norm, c, e = None, np.nan, np.nan
        if _W['metrics']:
            rfp_norm = norm_pct(m[1])
            c = ncc(rfp_norm, _W['fixed_norm'], _W['mask'])
            e = nmse(rfp_norm, _W['fixed_norm'], _W['mask'])
        return dict(frame=fn, ok=True, error='', ncc=c, nmse=e, rfp_norm=rfp_norm,
                    rgb=_label(rgb, t),
                    overlay=_label(ov, t, 'magenta=fixed  green=registered'))
    except Exception as e:
        return dict(frame=fn, ok=False, error=f'{type(e).__name__}: {e}',
                    ncc=np.nan, nmse=np.nan, rfp_norm=None, rgb=None, overlay=None)


class _MovieWriter:
    """Streaming RGB-uint8 -> .mp4 writer, opened lazily on the first frame.

    Uses H.264 (libx264, yuv420p, CRF 18) through the static ffmpeg bundled with imageio-ffmpeg:
    plays everywhere (browsers/QuickTime/PowerPoint) and encodes in a separate process, so it
    overlaps with volume reading. Falls back to OpenCV's mp4v if imageio-ffmpeg is unavailable.
    Odd frame sizes are padded by one pixel (yuv420p needs even dimensions); frames are never
    rescaled.
    """

    def __init__(self, name, subdir, fps=MOVIE_FPS):
        d = VAL_DIR / subdir
        d.mkdir(parents=True, exist_ok=True)
        self.path, self.fps, self.n, self.shape = d / name, fps, 0, None
        self.gen = self.vw = None

    def _open(self, h, w):
        self.shape = (h, w)
        H, W = h + h % 2, w + w % 2
        try:
            import imageio_ffmpeg
            self.gen = imageio_ffmpeg.write_frames(
                str(self.path), (W, H), pix_fmt_in='rgb24', pix_fmt_out='yuv420p', fps=self.fps,
                codec='libx264', quality=None, macro_block_size=1, ffmpeg_log_level='error',
                output_params=['-crf', '18', '-preset', 'veryfast', '-movflags', '+faststart'])
            self.gen.send(None)
        except Exception as e:
            print(f'  [WARN] imageio-ffmpeg unavailable ({e}); falling back to cv2 mp4v', flush=True)
            self.gen = None
            self.vw = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'),
                                      self.fps, (W, H))
            if not self.vw.isOpened():
                raise RuntimeError(f'cv2.VideoWriter could not open {self.path}')
        self.pad = (H - h, W - w)

    def write(self, rgb):
        if self.shape is None:
            self._open(*rgb.shape[:2])
        if rgb.shape[:2] != self.shape:
            raise ValueError(f'{self.path.name}: frame {rgb.shape[:2]} != movie {self.shape}')
        if any(self.pad):
            rgb = np.pad(rgb, ((0, self.pad[0]), (0, self.pad[1]), (0, 0)))
        if self.gen is not None:
            self.gen.send(np.ascontiguousarray(rgb))
        else:
            self.vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.n += 1

    def close(self):
        if self.gen is not None:
            self.gen.close()
        if self.vw is not None:
            self.vw.release()
        if self.n:
            print(f'  saved movie  {self.path.relative_to(VAL_DIR)}  ({self.n} frames @ {self.fps}fps)',
                  flush=True)


def scan_registered(subdir, fixed_vol, fmask2d, out_subdir, side_by_side=None, keep_rgb=False,
                    metrics=True):
    """Read every volume in OUT_DIR/<subdir> once (in parallel) and write all full-length movies.

    Writes  <out_subdir>/<subdir>.mp4, <out_subdir>/<subdir>_overlay.mp4 and, if given,
    side_by_side=(name, left) where `left` is either an RGB image (static) or a dict
    {frame_num: RGB} (matched by volume number).

    Returns dict(df=per-frame DataFrame[frame, ncc, nmse, ok, error],
                 tstd=temporal std of normalised RFP MIP (H, W), rgb={frame: RGB} if keep_rgb).
    """
    files = list_tifs(subdir)
    fixed_mip = mip_z(fixed_vol).astype(np.float32)
    init = (fixed_mip[1], norm_pct(fixed_mip[1]), fmask2d, RMAX, GMAX, metrics)
    blank = np.zeros((*fixed_mip.shape[1:], 3), np.uint8)

    w_reg = _MovieWriter(f'{subdir}.mp4', out_subdir)
    w_ov = _MovieWriter(f'{subdir}_overlay.mp4', out_subdir)
    w_sbs = _MovieWriter(side_by_side[0], out_subdir) if side_by_side else None

    rows, kept = [], {}
    s1 = s2 = None; n_ok = 0
    tasks = list(enumerate(map(str, files)))
    t0 = time.time()
    print(f'  scanning {len(files)} volumes in {subdir}/ with {N_WORKERS} worker(s)...', flush=True)
    pool = mp.get_context('fork').Pool(N_WORKERS, _init_reg_worker, init) if N_WORKERS > 1 else None
    if pool is None:
        _init_reg_worker(*init)
    it = pool.imap(_reg_frame_worker, tasks, chunksize=2) if pool else map(_reg_frame_worker, tasks)
    try:
        for i, r in enumerate(it):
            rows.append({k: r[k] for k in ('frame', 'ncc', 'nmse', 'ok', 'error')})
            if r['ok']:
                if r['rfp_norm'] is not None:
                    x = r['rfp_norm'].astype(np.float64)
                    s1 = x if s1 is None else s1 + x
                    s2 = x * x if s2 is None else s2 + x * x
                    n_ok += 1
                rgb, ov = r['rgb'], r['overlay']
            else:
                print(f'  [WARN] unreadable {files[i].name}: {r["error"]}', flush=True)
                rgb = _label(blank.copy(), f'vol {r["frame"]:04d}  UNREADABLE')
                ov = rgb
            w_reg.write(rgb); w_ov.write(ov)
            if w_sbs is not None:
                left = side_by_side[1]
                left = left.get(r['frame'], blank) if isinstance(left, dict) else left
                w_sbs.write(np.concatenate([left, rgb], axis=1))
            if keep_rgb:
                kept[r['frame']] = rgb
            if i and i % 200 == 0:
                el = time.time() - t0
                print(f'    {i}/{len(files)}  ({i / el:.1f} vol/s)', flush=True)
    finally:
        if pool is not None:
            pool.close(); pool.join()
        for w in (w_reg, w_ov, w_sbs):
            if w is not None:
                w.close()

    el = time.time() - t0
    print(f'  scanned {len(files)} volumes in {el:.0f}s ({len(files) / max(el, 1e-6):.1f} vol/s)', flush=True)
    tstd = None
    if n_ok:
        mean = s1 / n_ok
        tstd = np.sqrt(np.maximum(s2 / n_ok - mean * mean, 0)).astype(np.float32)
    return dict(df=pd.DataFrame(rows), tstd=tstd, rgb=kept)


def worst_frames_figure(subdir, df, fixed_vol, name, out_subdir, k=8):
    """Montage of fixed (magenta) / registered (green) RFP overlays for the k lowest-NCC volumes."""
    d = df[df.ok].nsmallest(k, 'ncc')
    if not len(d):
        return
    fixed_rfp = norm_pct(mip_z(fixed_vol)[1])
    files = {frame_num(f): f for f in list_tifs(subdir)}
    imgs, titles = [], []
    for _, r in d.iterrows():
        mov = norm_pct(mip_z(read_tif(files[int(r.frame)]))[1])
        imgs.append(np.stack([fixed_rfp, mov, fixed_rfp], -1))
        titles.append(f'vol {int(r.frame)}  NCC={r.ncc:.2f}')
    fig = montage(imgs, ncols=2, titles=titles, scale=4,
                  suptitle=f'{subdir}: lowest-NCC volumes (magenta=fixed, green=registered)')
    save_fig(fig, name, out_subdir)


def log_ncc_outliers(step, label, df):
    """Count of low-NCC volumes (absolute and relative to the series) + worst offenders."""
    d = df[df.ok]
    if not len(d):
        return
    v = d.ncc.to_numpy()
    med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) * 1.4826
    n_low = int((v < 0.5).sum())
    n_out = int((v < med - 5 * max(mad, 0.01)).sum())
    worst = ', '.join(f'{int(f)}({c:.2f})' for f, c in d.nsmallest(5, 'ncc')[['frame', 'ncc']].to_numpy())
    log_metric(step, f'volumes with NCC<0.5 ({label})', f'{n_low}/{len(v)}',
               'ok' if n_low <= 0.02 * len(v) else 'warn', f'worst: {worst}')
    log_metric(step, f'NCC outlier volumes ({label}, <median-5*MAD)', n_out,
               'ok' if n_out <= 0.02 * len(v) else 'warn')
    log_metric(step, f'RFP NCC to fixed ({label}, min)', float(v.min()))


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
            nums = {frame_num(f) for f in list_tifs(art)}
            n = len(nums)
            missing = sorted(set(range(num_frames)) - nums) if n else []
            rows.append(dict(step=label, artifact=art, present=n > 0, count=n,
                             detail=f'{n}/{num_frames} tif',
                             missing=_fmt_ranges(missing)))
            if missing:
                log_metric(label.split()[0], f'{art} missing volumes', len(missing), 'warn',
                           _fmt_ranges(missing)[:200])
        elif typ == 'glob':
            g = list(Path(OUT_DIR).glob(art))
            rows.append(dict(step=label, artifact=art, present=len(g) > 0, count=len(g),
                             detail=', '.join(p.name for p in g) or '-', missing=''))
        else:
            p = Path(OUT_DIR) / art
            rows.append(dict(step=label, artifact=art, present=p.exists(), count=int(p.exists()),
                             detail=f'{p.stat().st_size / 1e6:.1f} MB' if p.exists() else 'missing',
                             missing=''))
    inventory = pd.DataFrame(rows)
    inventory.to_csv(VAL_DIR / '00_inventory.csv', index=False)
    n_present = int(inventory.present.sum())
    log_metric('0', 'artifacts_present', f'{n_present}/{len(inventory)}',
               'ok' if n_present == len(inventory) else 'warn')
    print(inventory.to_string(), flush=True)


def _fmt_ranges(nums):
    """[0,1,2,5,7,8] -> '0-2,5,7-8'."""
    out, nums = [], sorted(nums)
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f'{nums[i]}-{nums[j]}')
        i = j + 1
    return ','.join(out)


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
                trim=0, denoise=False)[z2keep[0]:z2keep[1]]   # same z-range as shear_corrected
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
        slope = float(np.polyfit(post_n, qm, 1)[0])   # per volume (post_n are real volume numbers)
        drift_pct = 100 * abs(slope) * (post_n[-1] - post_n[0]) / max(float(qm.mean()), 1e-8)
        log_metric(step, f'{cname} residual slope/volume', slope)
        log_metric(step, f'{cname} residual linear drift (% of mean)', drift_pct,
                   'ok' if drift_pct < 15 else 'warn', 'fitted change over the recording')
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
    slots = [c for c in zdf.columns if c.startswith('slot_')]
    if 'needs_padding' in zdf:
        npad = int(zdf['needs_padding'].sum())
        log_metric(step, 'frames needing padding', f'{npad}/{len(zdf)}', 'info',
                   'any padded slot counts; see padded slot fraction')
    if slots and 'n_usable' in zdf:
        frac = 1 - zdf['n_usable'].to_numpy() / len(slots)
        log_metric(step, 'padded slot fraction (mean)', float(frac.mean()),
                   'ok' if frac.mean() < 0.25 else 'warn', f'{len(slots)} slots/volume')
        log_metric(step, 'padded slot fraction (max)', float(frac.max()),
                   'ok' if frac.max() < 0.5 else 'warn')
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
    fcsv = Path(OUT_DIR) / 'oriented_flips.csv'
    flagged = []
    if fcsv.exists():
        fdf = pd.read_csv(fcsv)
        if 'flagged' in fdf:
            flagged = fdf.loc[fdf.flagged.astype(bool), 'volume'].astype(int).tolist()
            log_metric(step, 'oriented_flips.csv flagged', f'{len(flagged)}/{len(fdf)}',
                       'ok' if len(flagged) < 0.05 * len(fdf) else 'warn',
                       _fmt_ranges(flagged)[:200])

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ks[1:], jumps); ax[0].set_xlabel('volume'); ax[0].set_ylabel('head jump (px)')
    ax[0].axhline(0.5 * span, color='r', ls='--', label='flip threshold')
    if flagged:
        fj = dict(zip(ks[1:], jumps))
        ax[0].plot(flagged, [fj.get(v, 0) for v in flagged], 'rx', label='flagged (orient)')
    ax[0].legend()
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
        cols = [c for c in ['straightness_norm', 'sharpness_norm', 'zncc_norm', 'n_usable_norm',
                            'temporal_weight_norm', 'composite_score'] if c in cdf.columns]
        if not cols:
            cols = [c for c in ['straightness', 'sharpness', 'zncc', 'n_usable'] if c in cdf.columns]
        if cols:
            cdf.head(10).set_index('frame')[cols].plot(kind='bar', ax=ax[1])
            ax[1].set_title('fixed-frame candidate scores (top 10, normalised)')
            ax[1].legend(fontsize=7, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.18))
        if (Path(OUT_DIR) / 'fixed_frame.txt').exists():
            log_metric(step, 'fixed frame pinned', 'fixed_frame.txt', 'info')
    else:
        ax[1].axis('off')
    fig.tight_layout()
    save_fig(fig, '10_fixed.png', 'fixed')
    return fx, fm


def step11_registration(fx, fm):
    """Elastix registration, evaluated on every volume. Returns the scan result (or None)."""
    print('\n== 11 · Registration (elastix) ==', flush=True)
    step = '11'
    rfiles = list_tifs('registered_elastix')
    if not rfiles or not fx:
        log_metric(step, 'registered_elastix',
                   'MISSING' if not rfiles else 'no fixed frame', 'fail')
        return None

    fixed_vol = read_tif(fx[0])
    fixed_rfp = norm_pct(mip_z(fixed_vol)[1])
    fmask2d = read_tif(fm[0]).astype(bool) if fm else np.ones_like(fixed_rfp, bool)
    set_display_range(fixed_vol, fmask2d)
    log_metric(step, 'movie display range rmax/gmax', f'{RMAX:.0f}/{GMAX:.0f}')
    fixed_rgb = _label(rgb_abs(mip_z(fixed_vol).astype(np.float32), RMAX, GMAX),
                       f'fixed vol {frame_num(fx[0]):04d}')

    res = scan_registered('registered_elastix', fixed_vol, fmask2d, 'registration',
                          side_by_side=('11_fixed_vs_registered.mp4', fixed_rgb), keep_rgb=True)
    df, tstd_reg = res['df'], res['tstd']
    n_bad = int((~df.ok).sum())
    log_metric(step, 'unreadable registered volumes', n_bad, 'ok' if n_bad == 0 else 'fail')
    if tstd_reg is None:
        return None
    d = df[df.ok]
    log_metric(step, 'RFP NCC to fixed (elastix, mean)', float(d.ncc.mean()),
               'ok' if d.ncc.mean() > 0.6 else 'warn', f'all {len(d)} volumes')
    log_metric(step, 'RFP nMSE to fixed (elastix, mean)', float(d.nmse.mean()))
    log_metric(step, 'temporal std in worm (elastix)', float(tstd_reg[fmask2d].mean()), 'ok')
    log_ncc_outliers(step, 'elastix', df)

    # warped (pre-registration) baseline on a sample of volumes; compared at the same volumes
    wfiles = list_tifs('warped')
    df['ncc_warped'] = np.nan
    if wfiles:
        wsel = wfiles[::max(1, len(wfiles) // 80)]
        wncc = {frame_num(f): ncc(norm_pct(mip_z(read_tif(f))[1]), fixed_rfp, fmask2d) for f in wsel}
        df['ncc_warped'] = df.frame.map(wncc)
        both = df[df.ok & df.ncc_warped.notna()]
        if len(both):
            log_metric(step, 'RFP NCC to fixed (warped, mean, sampled)', float(both.ncc_warped.mean()))
            gain = float(both.ncc.mean() - both.ncc_warped.mean())
            log_metric(step, 'NCC improvement (elastix - warped)', gain, 'ok' if gain >= 0 else 'warn',
                       f'{len(both)} matched volumes')

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    if df.ncc_warped.notna().any():
        ax[0].plot(df.frame, df.ncc_warped, '.', ms=3, alpha=.6, label='warped (sampled)')
    ax[0].plot(df.frame, df.ncc, lw=.8, label='elastix')
    ax[0].set_xlabel('volume'); ax[0].set_title('RFP NCC to fixed'); ax[0].legend()
    im = ax[1].imshow(tstd_reg, cmap='inferno'); ax[1].axis('off')
    ax[1].set_title('temporal std (elastix)'); plt.colorbar(im, ax=ax[1], fraction=.03)
    ax[2].imshow(fixed_rfp, cmap='gray'); ax[2].contour(fmask2d, [0.5], colors='c', linewidths=.6)
    ax[2].axis('off'); ax[2].set_title('fixed RFP (cyan = mask used for NCC)')
    fig.tight_layout()
    save_fig(fig, '11_registration.png', 'registration')
    worst_frames_figure('registered_elastix', df, fixed_vol, '11_worst_frames.png', 'registration')
    return dict(df=df, tstd=tstd_reg, rgb=res['rgb'], fixed_vol=fixed_vol, fmask2d=fmask2d)


def step12_finetune(fx, fm, reg):
    """WHOLISTIC finetune, evaluated on every volume. Returns the per-frame DataFrame (or None)."""
    print('\n== 12 · Wholistic finetune ==', flush=True)
    step = '12'
    ffiles = list_tifs('registered_finetuned')
    if not ffiles or not fx:
        log_metric(step, 'registered_finetuned',
                   'MISSING' if not ffiles else 'no fixed frame',
                   'warn' if not ffiles else 'fail')
        return None

    fixed_vol = reg['fixed_vol'] if reg else read_tif(fx[0])
    if reg:
        fmask2d = reg['fmask2d']
    else:
        fmask2d = read_tif(fm[0]).astype(bool) if fm else np.ones(fixed_vol.shape[-2:], bool)
        set_display_range(fixed_vol, fmask2d)
    sbs = ('12_elastix_vs_finetuned.mp4', reg['rgb']) if reg and reg['rgb'] else None
    res = scan_registered('registered_finetuned', fixed_vol, fmask2d, 'finetuned', side_by_side=sbs)
    if reg:
        reg['rgb'] = {}   # release the cached elastix frames
    df, tstd_ft = res['df'], res['tstd']
    n_bad = int((~df.ok).sum())
    log_metric(step, 'unreadable finetuned volumes', n_bad, 'ok' if n_bad == 0 else 'fail')
    if tstd_ft is None:
        return df
    d = df[df.ok]
    log_metric(step, 'RFP NCC to fixed (finetuned, mean)', float(d.ncc.mean()),
               'ok' if d.ncc.mean() > 0.6 else 'warn', f'all {len(d)} volumes')
    log_metric(step, 'RFP nMSE to fixed (finetuned, mean)', float(d.nmse.mean()))
    log_metric(step, 'temporal std in worm (finetuned)', float(tstd_ft[fmask2d].mean()), 'ok')
    log_ncc_outliers(step, 'finetuned', df)

    tstd_reg = reg['tstd'] if reg else None
    if reg:
        m = reg['df'][['frame', 'ncc']].merge(d[['frame', 'ncc']], on='frame', suffixes=('_el', '_ft'))
        m = m.dropna()
        if len(m):
            dn = m.ncc_ft - m.ncc_el
            log_metric(step, 'NCC gain vs elastix (mean)', float(dn.mean()),
                       'ok' if dn.mean() >= 0 else 'warn', f'{len(m)} matched volumes')
            n_worse = int((dn < -0.05).sum())
            log_metric(step, 'volumes worse than elastix (dNCC<-0.05)', f'{n_worse}/{len(m)}',
                       'ok' if n_worse <= 0.05 * len(m) else 'warn')
    if tstd_reg is not None:
        improve = float(tstd_reg[fmask2d].mean() - tstd_ft[fmask2d].mean())
        log_metric(step, 'temporal-std reduction vs elastix', improve,
                   'ok' if improve >= -1e-4 else 'warn')

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    if reg:
        ax[0].plot(reg['df'].frame, reg['df'].ncc, lw=.8, label='elastix', alpha=.6)
    ax[0].plot(df.frame, df.ncc, lw=.8, label='finetuned'); ax[0].legend()
    ax[0].set_title('RFP NCC to fixed'); ax[0].set_xlabel('volume')
    im = ax[1].imshow(tstd_ft, cmap='inferno'); ax[1].axis('off')
    ax[1].set_title('temporal std (finetuned)'); plt.colorbar(im, ax=ax[1], fraction=.03)
    if tstd_reg is not None:
        lim = float(tstd_reg.max())
        dd = ax[2].imshow(tstd_reg - tstd_ft, cmap='RdBu', vmin=-lim, vmax=lim)
        ax[2].set_title('std reduction (elastix - finetuned)'); plt.colorbar(dd, ax=ax[2], fraction=.03)
    ax[2].axis('off')
    fig.tight_layout()
    save_fig(fig, '12_finetuned.png', 'finetuned')
    worst_frames_figure('registered_finetuned', df, fixed_vol, '12_worst_frames.png', 'finetuned')
    return df


def write_per_frame_csv(reg, ft_df):
    """registration/registration_per_frame.csv — one row per volume, elastix/finetuned/warped."""
    parts = []
    if reg is not None:
        parts.append(reg['df'][['frame', 'ncc', 'nmse', 'ncc_warped']]
                     .rename(columns={'ncc': 'ncc_elastix', 'nmse': 'nmse_elastix'}))
    if ft_df is not None and len(ft_df):
        parts.append(ft_df[['frame', 'ncc', 'nmse']]
                     .rename(columns={'ncc': 'ncc_finetuned', 'nmse': 'nmse_finetuned'}))
    if not parts:
        return
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on='frame', how='outer')
    d = VAL_DIR / 'registration'
    d.mkdir(parents=True, exist_ok=True)
    out.sort_values('frame').to_csv(d / 'registration_per_frame.csv', index=False)
    print(f'  saved  registration/registration_per_frame.csv  ({len(out)} rows)', flush=True)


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

MOVIE_DIRS = {'registered_elastix': 'registration', 'registered_finetuned': 'finetuned'}


def run_movies_only():
    """Only write the standalone full-length registered_*.mp4 / registered_*_overlay.mp4 movies.

    No metrics, figures, summary.csv or verdict.txt are touched.
    """
    print('\n== Movies only ==', flush=True)
    fx = sorted(Path(OUT_DIR).glob('fixed_[0-9][0-9][0-9][0-9].tif'))
    if not fx:
        print(f'  [FAIL] no fixed_####.tif in {OUT_DIR}; overlay movies need the fixed frame', flush=True)
        return 1
    fixed_vol = read_tif(fx[0])
    print(f'  fixed frame: {fx[0].name}', flush=True)
    fm = sorted(Path(OUT_DIR).glob('fixed_mask_[0-9][0-9][0-9][0-9].tif'))
    set_display_range(fixed_vol, read_tif(fm[0]).astype(bool) if fm else None)
    n_done = 0
    for subdir, out_subdir in MOVIE_DIRS.items():
        if not list_tifs(subdir):
            print(f'  {subdir}/ missing or empty — skipped', flush=True)
            continue
        res = scan_registered(subdir, fixed_vol, np.ones(fixed_vol.shape[-2:], bool), out_subdir,
                              metrics=False)
        n_bad = int((~res['df'].ok).sum())
        if n_bad:
            print(f'  [WARN] {n_bad} unreadable volume(s) in {subdir}/ (written as black frames)', flush=True)
        n_done += 1
    return 0 if n_done else 1


def run(nd2_path: str, stack_length: int = 41,
        noise_path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'noise', 'noise_111125.tif'),
        movies_only: bool = False, val_dir: str = None):
    """Validate one dataset (or, with movies_only, just write the registered movies).

    val_dir overrides the output folder (default <OUT_DIR>/validation). Returns an exit code.
    """
    global OUT_DIR, VAL_DIR, num_frames, N_KEEP, z2keep
    global HAVE_ND2, INPUT_ND2_PTH, STACK_LENGTH, NOISE_PTH, SUMMARY, RMAX, GMAX
    global height, width, num_channels

    SUMMARY = []
    STACK_LENGTH = stack_length
    NOISE_PTH = noise_path

    import utils as pipeline_utils

    INPUT_ND2_PTH = nd2_path.strip()
    RMAX, GMAX = get_display_range(INPUT_ND2_PTH)
    OUT_DIR = Path(pipeline_utils.get_output_dir(INPUT_ND2_PTH))
    VAL_DIR = Path(val_dir) if val_dir else OUT_DIR / 'validation'
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    if movies_only:
        print('=' * 80, flush=True)
        print(f'dataset    : {Path(INPUT_ND2_PTH).name}', flush=True)
        print(f'OUT_DIR    : {OUT_DIR}', flush=True)
        print(f'VAL_DIR    : {VAL_DIR}', flush=True)
        print(f'workers    : {N_WORKERS}', flush=True)
        print('=' * 80, flush=True)
        return run_movies_only()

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
    print(f'workers    : {N_WORKERS}', flush=True)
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
    reg = ft_df = None
    if fx:
        reg = step11_registration(fx, fm)
        ft_df = step12_finetune(fx, fm, reg)
        write_per_frame_csv(reg, ft_df)
    write_summary()
    return 0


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
    parser.add_argument('--movies-only', action='store_true',
                        help='Only write the full-length registered_*.mp4 and registered_*_overlay.mp4 '
                             'movies (no metrics/figures/summary).')
    parser.add_argument('--val-dir', default=None,
                        help='Write outputs here instead of <OUT_DIR>/validation (e.g. for testing).')
    args = parser.parse_args()

    pipeline_dir = os.path.dirname(os.path.abspath(__file__))
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)

    return run(nd2_path=args.nd2, stack_length=args.stack_length, noise_path=args.noise_path,
               movies_only=args.movies_only, val_dir=args.val_dir)


if __name__ == '__main__':
    raise SystemExit(main())
